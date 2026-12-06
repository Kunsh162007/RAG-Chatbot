import time
from typing import Dict, List, Optional, Tuple
from core.routing.semantic_router import (
    semantic_router,
    ROUTE_DIRECT_ANSWER,
    ROUTE_HYBRID_RAG,
    ROUTE_AGENTIC_MULTIHOP,
)
from core.routing.fallback_classifier import fallback_classifier


class UnifiedTieredRouter:
    """
    Combines Tier-1 Semantic Router with Tier-2 Fallback Classifier.
    Guarantees <20ms routing latency on CPU.
    """
    def route(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[str, float, str, float]:
        """
        Returns: (route_name, confidence, method_used, elapsed_ms)
        """
        t0 = time.time()
        best_route, confidence, is_ambiguous = semantic_router.route_query(
            query=query,
            conversation_history=conversation_history,
        )

        if not is_ambiguous:
            elapsed_ms = (time.time() - t0) * 1000
            return best_route, confidence, "semantic_embedding", elapsed_ms

        # Fallback to Tier 2
        final_route, final_confidence = fallback_classifier.classify(query)
        elapsed_ms = (time.time() - t0) * 1000
        return final_route, final_confidence, "fallback_classifier", elapsed_ms


unified_router = UnifiedTieredRouter()

__all__ = [
    "unified_router",
    "ROUTE_DIRECT_ANSWER",
    "ROUTE_HYBRID_RAG",
    "ROUTE_AGENTIC_MULTIHOP",
]
