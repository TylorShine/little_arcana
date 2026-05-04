import os
import json
from datetime import datetime, timezone
from typing import List, Dict, Any, Tuple
import numpy as np

import torch
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from .config import LittleArcanaConfig, ReflectionResult
from .memory import TieredMemoryOrchestrator
from .models import GriffinTSHCModel, NoveltyClassifier
from utils.web_search import WebSearcher

class LittleArcanaAgent:
    """他のプロジェクトから呼び出すためのメイン・ファサードクラス"""
    def __init__(self, config: LittleArcanaConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.orchestrator = TieredMemoryOrchestrator(config)
        self.llm = OpenAI(api_key=config.openai_api_key, base_url=config.openai_base_url)
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.web_searcher = WebSearcher(self.llm, config)
        
        # Load custom PyTorch Models
        self.tshc_model = GriffinTSHCModel(hidden_dim=128).to(self.device)
        self.classifier = NoveltyClassifier().to(self.device)
        self._load_weights()

    def _load_weights(self):
        tshc_path = os.path.join(self.config.models_dir, "tshc_v4.pth")
        clf_path = os.path.join(self.config.models_dir, "clf_v4.pth")
        if os.path.exists(tshc_path) and os.path.exists(clf_path):
            self.tshc_model.load_state_dict(torch.load(tshc_path, map_location=self.device, weights_only=True))
            self.classifier.load_state_dict(torch.load(clf_path, map_location=self.device, weights_only=True))
            self.tshc_model.eval()
            self.classifier.eval()
        else:
            print("[Warning] Trained models not found. System will use untrained weights.")

    def _encode(self, text: str) -> List[float]:
        with torch.no_grad():
            base_vec = self.embedder.encode(text)
            x = torch.tensor(np.array([base_vec])).unsqueeze(0).float().to(self.device)
            compressed_vec, _ = self.tshc_model(x)
            return compressed_vec.squeeze().cpu().tolist()

    def remember(self, text: str, namespace: str = "default", source_text: str = "", history: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """入力された情報を評価し、必要であれば記憶に保存する"""
        vector = self._encode(text)
        top_vec, sim, top_payload = self.orchestrator.get_nearest_neighbor(vector, namespace)
        
        if top_vec is not None and isinstance(top_vec, list):
            v_curr = torch.tensor([vector]).float().to(self.device)
            v_top = torch.tensor([top_vec]).float().to(self.device)
            sim_t = torch.tensor([[sim]]).float().to(self.device)
            
            with torch.no_grad():
                novelty = torch.sigmoid(self.classifier(torch.abs(v_curr - v_top), sim_t)).item()
        else:
            novelty, sim = 1.0, 0.0

        l2_load = self.orchestrator.get_l2_count(namespace)
        action = "DISCARD"

        if novelty > self.config.novelty_threshold:
            if sim >= self.config.similarity_threshold and top_payload:
                # Update existing memory (Versioning)
                old_text = top_payload.get("text")
                old_history = top_payload.get("history", [])
                
                self.orchestrator.delete_l2_memory(old_text, namespace)
                
                new_history = old_history + [{"text": old_text, "timestamp": top_payload.get("timestamp", datetime.now(timezone.utc).timestamp())}]
                self.orchestrator.store_l2(vector, text, namespace, source_text, new_history)
                action = "UPDATE MEMORY"
            else:
                if l2_load >= self.config.l2_capacity_per_namespace:
                    self.orchestrator.archive_oldest_l2(namespace)
                    action = "PRIORITIZE PRUNING & WRITE"
                else:
                    action = "WRITE TO L2"
                
                self.orchestrator.store_l2(vector, text, namespace, source_text, history)
        elif sim > 0.8:
            action = "CACHE REINFORCE"

        return {"action": action, "novelty_score": round(novelty, 2), "similarity": round(sim, 2), "namespace": namespace}
    
    def learn_from_output(self, user_input: str, llm_response: str, local_ns: str, global_ns: str = "global_insights", prompt_template: str = "en_default", use_shared_knowledge: bool = False, custom_prompts: dict = None) -> List[Dict[str, Any]]:
        """LLMの出力から「残すべき記憶」を自律的に抽出し、保存先を判断して記憶する (Structured Output Mode)"""
        
        prompts = custom_prompts if custom_prompts else self._get_prompts(prompt_template)
        reflection_prompt = prompts["reflection_prompt"].format(prompt=user_input, response=llm_response)
        
        if use_shared_knowledge:
            shared_instruction = prompts.get("shared_knowledge_instruction", "\nAdditionally, if you find general facts, user preferences, or corrections that are safe to share across ALL projects (not specific to this story), use [SHARED].")
            reflection_prompt += shared_instruction

        try:
            # Use OpenAI Structured Output
            completion = self.llm.chat.completions.parse(
                model=self.config.model_name,
                messages=[
                    {"role": "system", "content": "You are a memory extraction specialist. Extract key facts into the specified JSON structure."},
                    {"role": "user", "content": reflection_prompt}
                ],
                response_format=ReflectionResult,
                temperature=0.1
            )
            
            reflection_result = completion.choices[0].message.parsed
            decisions = []
            
            for item in reflection_result.facts:
                fact_text = item.fact
                fact_type = item.type
                source_text = item.source
                
                if fact_type == "SHARED" and not use_shared_knowledge:
                    continue
                
                target_ns = local_ns
                if fact_type == "GLOBAL":
                    target_ns = global_ns
                elif fact_type == "SHARED":
                    target_ns = "shared_general_knowledge"
                
                decision = self.remember(fact_text, namespace=target_ns, source_text=source_text)
                decisions.append({"fact": fact_text, "decision": decision, "type": fact_type})
                print(f"  -> [Self-Reflection] {fact_type} memory evaluated: {fact_text}")
                
            return decisions
                    
        except Exception as e:
            print(f"Reflection Error: {str(e)}")
            return []
            
    def _get_prompts(self, template_name: str = "en_default") -> dict:
        import os, json
        # Adjust base_dir to point to the root of python_app
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        prompt_path = os.path.join(base_dir, "prompts", f"{template_name}.json")
        
        default_prompts = {
            "system_message": "You are an AI with a dynamic memory. Answer based ONLY on the provided context if available, while maintaining conversational continuity.",
            "context_format": "Context from Memory:\n{context}\n\nQuestion:\n{question}",
            "reflection_prompt": "Analyze the following conversation and extract key facts, events, or character details.\nFor each fact, specify its type: 'LOCAL' (story-specific), 'GLOBAL' (world-building), or 'SHARED' (user preferences/general facts).\nAlso extract the exact quote or context as 'source'.\n\nConversation:\nUser: {prompt}\nAI: {response}"
        }
        
        if not os.path.exists(prompt_path):
            return default_prompts
            
        try:
            with open(prompt_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading prompt {template_name}: {e}")
            return default_prompts

    def ask(self, question: str, namespaces: List[str] = ["default"], history: List[Dict[str, Any]] = None, prompt_template: str = "en_default", use_search: bool = False, image_data: str = None, generation_params: dict = None, custom_prompts: dict = None) -> Tuple[str, str]:
        """複数の記憶空間を同時に参照して質問に答える (Tool Calling & Multimodal Support)"""
        prompts = custom_prompts if custom_prompts else self._get_prompts(prompt_template)
        
        # Retrieve Context from Memory
        vector = self._encode(question)
        context = self.orchestrator.retrieve(vector, namespaces=namespaces, limit=self.config.context_limit)
        
        # Prepare Messages
        messages = [{"role": "system", "content": prompts["system_message"]}]
        
        # L1 Memory: Conversation History
        if history:
            for msg in history[-self.config.max_history:]:
                if msg.get("image_data"):
                    content = []
                    if msg.get("content"):
                        content.append({"type": "text", "text": msg.get("content")})
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{msg.get('image_data')}"}
                    })
                    messages.append({"role": msg.get("role", "user"), "content": content})
                else:
                    messages.append({"role": msg.get("role", "user"), "content": msg.get("content", "")})
        
        # Current Prompt with Context
        user_content = []
        if context:
            user_content.append({"type": "text", "text": f"Context from Memory:\n{context}\n\n"})
        
        user_content.append({"type": "text", "text": f"Question: {question}"})
        
        if image_data:
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}
            })
            
        messages.append({"role": "user", "content": user_content})
        
        # Define Tools
        tools = []
        if use_search:
            # Encourage the LLM to use the read_url tool
            messages[0]["content"] += "\n\nYou have access to web search and URL reading tools. If you need to answer a question, first search the web. If the search snippets do not contain enough detail, ALWAYS use the read_url tool to read the full content of the most promising URLs before answering. Do not guess if you can read the source."
            
            tools.append({
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the web for current information. Returns titles, snippets, and URLs.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "The search query."}
                        },
                        "required": ["query"]
                    }
                }
            })
            tools.append({
                "type": "function",
                "function": {
                    "name": "read_url",
                    "description": "Fetch and read the text content of a webpage. Target specific information by providing a user_goal.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "The URL of the webpage to read."
                            },
                            "user_goal": {
                                "type": "string", 
                                "description": "A brief description of the specific information you are looking for on this page (e.g., 'Find product pricing and reviews')."
                            }
                        },
                        "required": ["url"]
                    }
                }
            })

        try:
            max_iterations = 5
            
            # Default generation params
            temperature = 0.3
            max_tokens = None
            if generation_params:
                temperature = generation_params.get("temperature", temperature)
                max_tokens = generation_params.get("max_tokens", max_tokens)
                
            for i in range(max_iterations):
                kwargs = {
                    "model": self.config.model_name,
                    "messages": messages,
                    "tools": tools if tools else None,
                    "temperature": temperature
                }
                if max_tokens:
                    kwargs["max_tokens"] = max_tokens
                    
                res = self.llm.chat.completions.create(**kwargs)
                
                message = res.choices[0].message
                
                # Handle Tool Calls
                if message.tool_calls:
                    messages.append(message)
                    for tool_call in message.tool_calls:
                        if tool_call.function.name == "web_search":
                            args = json.loads(tool_call.function.arguments)
                            search_results = self.web_searcher.web_search(args["query"])
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": search_results
                            })
                        elif tool_call.function.name == "read_url":
                            args = json.loads(tool_call.function.arguments)
                            page_content = self.web_searcher.read_url(args["url"], args.get("user_goal", ""))
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": page_content
                            })
                    continue # Loop back to let LLM process tool results
                
                return message.content, context
                
            return "I reached the maximum number of tool iterations and couldn't finish.", context
            
        except Exception as e:
            return f"LLM Error: {str(e)}", context

    def get_memory(self, namespace: str) -> List[Dict[str, str]]:
        return self.orchestrator.get_l2_memory(namespace)

    def delete_memory(self, text: str, namespace: str):
        self.orchestrator.delete_l2_memory(text, namespace)

    def edit_memory(self, old_text: str, new_text: str, namespace: str, source_text: str = ""):
        old_record = self.orchestrator.get_memory_by_text(old_text, namespace)
        history = []
        if old_record:
            history = old_record.payload.get("history", [])
            history.append({
                "text": old_text,
                "timestamp": old_record.payload.get("timestamp", datetime.now(timezone.utc).timestamp())
            })
        
        self.delete_memory(old_text, namespace)
        
        # Store directly to L2 since this is a manual edit
        vector = self._encode(new_text)
        self.orchestrator.store_l2(vector, new_text, namespace, source_text, history)
