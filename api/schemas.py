from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class QueryRequest(BaseModel):
    query: str = Field(..., description="The user question or technical query.")
    session_id: str = Field(default="default-session", description="Unique session identifier for memory tiering.")
    top_k: Optional[int] = Field(default=None, description="Custom number of chunks to rerank and pass to LLM.")
    bypass_cache: bool = Field(default=False, description="Force re-retrieval without conversation cache.")


class Citation(BaseModel):
    document_name: str
    page_number: int
    content_snippet: str
    score: float
    has_chart_context: bool = False


class LatencyBreakdown(BaseModel):
    routing_ms: float
    retrieval_ms: float
    rerank_ms: float
    llm_generation_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    answer: str
    session_id: str
    route_taken: str  # e.g., "DIRECT_ANSWER", "HYBRID_RAG", "AGENTIC_MULTIHOP"
    routing_confidence: float
    citations: List[Citation] = []
    latency: LatencyBreakdown
    speculative_draft_tokens: Optional[int] = None
    speculative_accepted_tokens: Optional[int] = None
    speculative_acceptance_rate: Optional[float] = None


class IngestionResponse(BaseModel):
    document_name: str
    total_pages: int
    text_chunks_indexed: int
    charts_extracted: int
    message: str


class HealthStatus(BaseModel):
    status: str
    active_sessions: int
    vram_budget_gb: float
    models_configured: Dict[str, str]
    session_timeout_seconds: int


class NaiveResult(BaseModel):
    answer: str
    route_taken: str
    citations: List[Citation] = []
    latency_ms: float


class CompareResponse(BaseModel):
    proposed: QueryResponse
    naive: NaiveResult
