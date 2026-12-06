from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import List


class Settings(BaseSettings):
    """
    Central Configuration for RAG System.
    Designed specifically with strict 8GB RTX 4060 VRAM budgeting.
    """
    # Project Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    STORAGE_DIR: Path = BASE_DIR / "storage"
    UPLOAD_DIR: Path = STORAGE_DIR / "uploads"
    INDEX_DIR: Path = STORAGE_DIR / "indices"

    # API & Multi-User Throttling
    API_TITLE: str = "Enterprise Multimodal Technical RAG"
    API_VERSION: str = "1.0.0"
    API_KEY_HEADER: str = "X-API-Key"
    VALID_API_KEYS: List[str] = Field(
        default=["dev-admin-key", "user-analyst-key", "test-benchmark-key"]
    )
    RATE_LIMIT_PER_MINUTE: int = 30
    MAX_CONCURRENT_INFERENCE_REQUESTS: int = 3  # Protects 8GB VRAM from OOM

    # Memory Tiering & Session Eviction
    SESSION_INACTIVITY_TIMEOUT_SECONDS: int = 60  # Evict session after 60s idle
    CACHE_CLEANUP_INTERVAL_SECONDS: int = 15

    # Target & Speculative Models (Shared tiktoken vocabulary)
    TARGET_MODEL_ID: str = "Qwen/Qwen2.5-7B-Instruct-AWQ"
    DRAFT_MODEL_ID: str = "Qwen/Qwen2.5-0.5B-Instruct"
    VLLM_BASE_URL: str = "http://localhost:8000/v1"
    VLLM_API_KEY: str = "EMPTY"

    # CPU-Offloaded Auxiliary Models (Preserves full 8GB GPU for vLLM)
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DEVICE: str = "cpu"
    RERANKER_MODEL_NAME: str = "BAAI/bge-reranker-base"
    RERANKER_DEVICE: str = "cpu"

    # Ingestion & Vision-LLM Settings
    VISION_LLM_PROVIDER: str = "vllm"  # or 'gemini', 'ollama'
    MAX_IMAGE_DIMENSION: int = 1024
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    # Two-Tier Semantic Routing Thresholds (Cosine Distance)
    # Cosine distance = 1 - cosine_similarity. Lower = closer.
    # route_distance < HIGH_CONFIDENCE -> direct dispatch
    # HIGH_CONFIDENCE <= route_distance <= AMBIGUOUS_THRESHOLD -> trigger LLM fallback
    ROUTER_DISTANCE_HIGH_CONFIDENCE: float = 0.35
    ROUTER_DISTANCE_AMBIGUOUS_THRESHOLD: float = 0.55

    # Hybrid Search Weights (Reciprocal Rank Fusion k)
    RRF_K: int = 60
    TOP_K_RETRIEVAL: int = 20
    TOP_K_RERANKED: int = 5

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
