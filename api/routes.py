import os
from flask import Blueprint, request, jsonify, current_app
from core.agent import LittleArcanaAgent

api_bp = Blueprint('api', __name__)

def get_agent() -> LittleArcanaAgent:
    return current_app.config.get('AGENT')

@api_bp.route('/prompts', methods=['GET'])
def get_prompts():
    prompts_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'prompts')
    if not os.path.exists(prompts_dir):
        return jsonify({"prompts": ["en_default"]})
    
    files = [f.replace('.json', '') for f in os.listdir(prompts_dir) if f.endswith('.json')]
    return jsonify({"prompts": files})

@api_bp.route('/prompts/<template_name>', methods=['GET'])
def get_prompt_details(template_name):
    agent = get_agent()
    if not agent:
        return jsonify({"error": "Agent not initialized."}), 500
    prompts = agent._get_prompts(template_name)
    return jsonify(prompts)

@api_bp.route('/chat', methods=['POST'])
def chat():
    agent = get_agent()
    if not agent:
        return jsonify({"error": "Agent not initialized. Check API keys."}), 500
        
    data = request.json
    prompt = data.get('message')
    project_id = data.get('project_id', 'default_project')
    history = data.get('history', [])
    prompt_template = data.get('prompt_template', 'en_default')
    use_shared_knowledge = data.get('use_shared_knowledge', False)
    use_search = data.get('use_search', False)
    image_data = data.get('image_data') # Base64 string
    generation_params = data.get('generation_params', {})
    custom_prompts = data.get('custom_prompts')
    
    local_namespace = f"{project_id}_local"
    global_namespace = f"{project_id}_global"
    
    namespaces = [local_namespace, global_namespace]
    if use_shared_knowledge:
        namespaces.append("shared_general_knowledge")
    
    try:
        # Ask with L1 Memory (history) and L2/L3 Memory (namespaces)
        response, context = agent.ask(
            prompt, 
            namespaces, 
            history=history, 
            prompt_template=prompt_template,
            use_search=use_search,
            image_data=image_data,
            generation_params=generation_params,
            custom_prompts=custom_prompts
        )
        
        # Learn (Structured Output Mode)
        decisions = agent.learn_from_output(
            prompt, 
            response, 
            local_namespace, 
            global_namespace, 
            prompt_template=prompt_template, 
            use_shared_knowledge=use_shared_knowledge,
            custom_prompts=custom_prompts
        )
        
        # Get updated memory
        memories = agent.get_memory(local_namespace)
        
        logs = [{
            "fact": d["fact"],
            "action": d["decision"]["action"],
            "novelty": d["decision"]["novelty_score"],
            "type": d.get("type", "LOCAL")
        } for d in decisions]
        
        return jsonify({
            "response": response,
            "logs": logs,
            "memories": memories
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@api_bp.route('/memory/<project_id>', methods=['GET'])
def get_memory(project_id):
    agent = get_agent()
    if not agent:
        return jsonify({"error": "Agent not initialized."}), 500
    try:
        # Search query if provided
        query = request.args.get('q', '')
        local_namespace = f"{project_id}_local"
        
        if query:
            # If query is provided, search memory
            vector = agent._encode(query)
            context = agent.orchestrator.retrieve(vector, namespaces=[local_namespace], limit=10)
            # Retrieve returns a formatted string, but we want structured data for the UI
            # Let's use the underlying query_points
            q_filter = agent.orchestrator._get_namespace_filter([local_namespace])
            l2_res = agent.orchestrator.client.query_points(collection_name=agent.orchestrator.l2_col, query=vector, query_filter=q_filter, limit=10).points
            l3_res = agent.orchestrator.client.query_points(collection_name=agent.orchestrator.l3_col, query=vector, query_filter=q_filter, limit=10).points
            
            results = []
            for r in l2_res:
                results.append({"text": r.payload["text"], "source_text": r.payload.get("source_text", ""), "tier": "L2", "score": r.score})
            for r in l3_res:
                results.append({"text": r.payload["text"], "source_text": r.payload.get("source_text", ""), "tier": "L3", "score": r.score})
                
            results.sort(key=lambda x: x["score"], reverse=True)
            return jsonify({"memories": results})
        else:
            memories = agent.get_memory(local_namespace)
            return jsonify({"memories": memories})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/memory/<project_id>', methods=['DELETE'])
def delete_memory(project_id):
    agent = get_agent()
    if not agent:
        return jsonify({"error": "Agent not initialized."}), 500
    try:
        data = request.json
        text = data.get('text')
        if not text:
            return jsonify({"error": "Text is required"}), 400
            
        local_namespace = f"{project_id}_local"
        agent.delete_memory(text, local_namespace)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/memory/<project_id>', methods=['PUT'])
def edit_memory(project_id):
    agent = get_agent()
    if not agent:
        return jsonify({"error": "Agent not initialized."}), 500
    try:
        data = request.json
        old_text = data.get('old_text')
        new_text = data.get('new_text')
        source_text = data.get('source_text', '')
        if not old_text or not new_text:
            return jsonify({"error": "old_text and new_text are required"}), 400
            
        local_namespace = f"{project_id}_local"
        agent.edit_memory(old_text, new_text, local_namespace, source_text)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/extract_manuscript', methods=['POST'])
def extract_manuscript():
    agent = get_agent()
    if not agent:
        return jsonify({"error": "Agent not initialized."}), 500
    
    data = request.json
    manuscript = data.get('manuscript', '')
    project_id = data.get('project_id', 'default_project')
    prompt_template = data.get('prompt_template', 'en_default')
    use_shared_knowledge = data.get('use_shared_knowledge', False)
    custom_prompts = data.get('custom_prompts')
    
    if not manuscript.strip():
        return jsonify({"logs": [], "memories": agent.get_memory(f"{project_id}_local")})
    
    local_namespace = f"{project_id}_local"
    global_namespace = f"{project_id}_global"
    
    try:
        dummy_prompt = "Please analyze the current state of the story manuscript and extract any important facts."
        decisions = agent.learn_from_output(
            dummy_prompt, 
            manuscript, 
            local_namespace, 
            global_namespace, 
            prompt_template=prompt_template, 
            use_shared_knowledge=use_shared_knowledge,
            custom_prompts=custom_prompts
        )
        
        memories = agent.get_memory(local_namespace)
        
        logs = [{
            "fact": d["fact"],
            "action": d["decision"]["action"],
            "novelty": d["decision"]["novelty_score"],
            "type": d.get("type", "LOCAL")
        } for d in decisions]
        
        return jsonify({
            "logs": logs,
            "memories": memories
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
