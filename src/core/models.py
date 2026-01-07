# src/core/models.py
from pydantic import BaseModel
from typing import List, Dict, Any

class Doc(BaseModel):
    id: str
    text: str
    meta: Dict[str, Any] = {}

class AgentResponse(BaseModel):
    answer: str
    sources: List[str] = []
    meta: Dict[str, Any] = {}
