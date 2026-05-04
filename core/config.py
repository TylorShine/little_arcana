import os
from dataclasses import dataclass
from typing import List, Optional
from pydantic import BaseModel, Field

@dataclass
class LittleArcanaConfig:
    openai_api_key: str
    openai_base_url: Optional[str] = None
    model_name: str = "gpt-4o-mini"
    embedding_model_name: str = "text-embedding-3-small"
    l2_capacity_per_namespace: int = 20
    novelty_threshold: float = 0.6
    similarity_threshold: float = 0.7
    decay_rate: float = 0.005             # 記憶の減衰率
    qdrant_path: str = "./little_arcana_db"
    models_dir: str = "./models"
    device: str = "cpu"
    max_history: int = 20
    context_limit: int = 5
    
# Structured Output Models
class ExtractedFact(BaseModel):
    fact: str = Field(description="The factual statement extracted from the conversation.")
    type: str = Field(description="The type of fact: 'LOCAL' (story-specific), 'GLOBAL' (world-building), or 'SHARED' (general preference).")
    source: str = Field(description="The exact quote or context from the conversation that supports this fact.")

class ReflectionResult(BaseModel):
    facts: List[ExtractedFact] = Field(default_factory=list, description="List of extracted facts. Empty list if no facts found.")
    
class CSSSelectorList(BaseModel):
    queries: List[str] = Field(
        description="A list of CSS selectors (for document.querySelectorAll) targeting the specific elements requested by the user."
    )
