from typing import TypedDict, Optional, List, Dict, Any
from pydantic import BaseModel, Field

class CognitiveTraceEntry(BaseModel):
    node: str
    action: str
    content: str

class MonitorDecision(BaseModel):
    reasoning: str = Field(description="Reasoning for whether the query is a trick question or there is uncertainty.")
    decision: str = Field(description="Must be exactly either 'INTERVENE' or 'ACCEPT_DRAFT'.")

class GraphState(TypedDict):
    """
    TypedDict representing the internal state of the LangGraph multi-agent cognitive flow.
    """
    query: str
    system_1_draft: Optional[str]
    monitor_evaluation: Optional[str]
    monitor_reasoning: Optional[str]
    system_2_steps: Optional[List[str]]
    final_answer: Optional[str]
    cognitive_trace: List[Dict[str, Any]]
