import logging
from typing import Dict, List, Tuple, Optional
import numpy as np
from config.settings import settings

logger = logging.getLogger("rag.router")

# Route Definitions
ROUTE_DIRECT_ANSWER = "DIRECT_ANSWER"
ROUTE_HYBRID_RAG = "HYBRID_RAG"
ROUTE_AGENTIC_MULTIHOP = "AGENTIC_MULTIHOP"

# Reference exemplars for embedding-based centroid matching
ROUTE_EXEMPLARS: Dict[str, List[str]] = {
    ROUTE_DIRECT_ANSWER: [
        "hello",
        "hi there",
        "who are you and what can you do?",
        "thank you very much for your help",
        "can you summarize what we just discussed in the previous question?",
        "what did you say earlier about the latency?",
        "good morning, how does this tool work?",
        "repeat that again",
    ],
    ROUTE_HYBRID_RAG: [
        "what is the API signature for process_query?",
        "how to install the dependencies on windows?",
        "what are the configuration parameters for memory tiering?",
        "explain the difference between dense and sparse search in this project",
        "what error code is returned when the API key is missing?",
        "where is the settings.py file located?",
        "how does the session eviction mechanism work?",
        "what is the chunk size used for indexing?",
    ],
    ROUTE_AGENTIC_MULTIHOP: [
        "compare the accuracy in the chart on page 4 with the table on page 8",
        "synthesize the performance tradeoffs between Figure 2 and Figure 5",
        "calculate the percentage improvement from the ablation graph compared to baseline",
        "cross-reference the memory consumption plot with the throughput numbers in section 3",
        "analyze both documents to determine if the architecture outperforms gemma on all benchmarks",
        "find all charts showing latency and evaluate if they correlate with the hardware specs",
    ],
}


class SemanticRouter:
    """
    Tier-1 Front Door: Fast bi-encoder embedding matching.
    Runs in ~5-15ms on CPU without hitting the GPU.
    """
    def __init__(self):
        self._model = None
        self._route_centroids: Dict[str, np.ndarray] = {}
        self._initialized = False

    def _ensure_initialized(self):
        if self._initialized:
            return
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading router bi-encoder: {settings.EMBEDDING_MODEL_NAME} on {settings.EMBEDDING_DEVICE}...")
            self._model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME, device=settings.EMBEDDING_DEVICE)
            
            # Precompute route centroids
            for route_name, exemplars in ROUTE_EXEMPLARS.items():
                embeddings = self._model.encode(exemplars, normalize_embeddings=True)
                centroid = np.mean(embeddings, axis=0)
                # Re-normalize centroid vector
                self._route_centroids[route_name] = centroid / np.linalg.norm(centroid)
            self._initialized = True
            logger.info("SemanticRouter centroids precomputed successfully.")
        except Exception as e:
            logger.warning(f"Could not load SentenceTransformer for router ({e}). Using lexical fallback.")
            self._initialized = True

    def route_query(self, query: str, conversation_history: Optional[List[Dict[str, str]]] = None) -> Tuple[str, float, bool]:
        """
        Determines the routing decision:
        Returns: (route_name, confidence, is_ambiguous)
        """
        # Step 0: Check conversational context (Self-Routing from history)
        if conversation_history and len(conversation_history) > 0:
            query_lower = query.lower()
            context_cues = ["you said", "previous", "earlier", "repeat", "above", "as mentioned", "summarize our"]
            if any(cue in query_lower for cue in context_cues):
                return ROUTE_DIRECT_ANSWER, 0.95, False

        self._ensure_initialized()

        if self._model is None:
            # Simple keyword heuristic fallback if model not yet downloaded
            return self._heuristic_fallback(query)

        # Compute query embedding
        query_emb = self._model.encode([query], normalize_embeddings=True)[0]

        # Calculate cosine distance to each route centroid (distance = 1 - cosine_similarity)
        distances: Dict[str, float] = {}
        for route_name, centroid in self._route_centroids.items():
            cosine_sim = float(np.dot(query_emb, centroid))
            distances[route_name] = max(0.0, 1.0 - cosine_sim)

        sorted_routes = sorted(distances.items(), key=lambda x: x[1])
        best_route, best_distance = sorted_routes[0]
        second_route, second_distance = sorted_routes[1]

        # Confidence metric (normalized to [0, 1])
        confidence = float(np.clip(1.0 - best_distance, 0.0, 1.0))

        # Check for ambiguity
        margin = second_distance - best_distance
        is_ambiguous = (
            best_distance > settings.ROUTER_DISTANCE_HIGH_CONFIDENCE
            or margin < 0.08
        )

        return best_route, confidence, is_ambiguous

    def _heuristic_fallback(self, query: str) -> Tuple[str, float, bool]:
        q = query.lower()
        if any(w in q for w in ["hello", "hi", "who are you", "thanks"]):
            return ROUTE_DIRECT_ANSWER, 0.90, False
        if any(w in q for w in ["compare", "chart", "graph", "figure", "table", "cross-reference", "ablation"]):
            return ROUTE_AGENTIC_MULTIHOP, 0.85, False
        return ROUTE_HYBRID_RAG, 0.80, False


semantic_router = SemanticRouter()
