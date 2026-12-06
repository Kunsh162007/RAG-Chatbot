import logging
import re
from typing import Tuple
from core.routing.semantic_router import (
    ROUTE_DIRECT_ANSWER,
    ROUTE_HYBRID_RAG,
    ROUTE_AGENTIC_MULTIHOP,
)

logger = logging.getLogger("rag.fallback_classifier")


class LightweightFallbackClassifier:
    """
    Tier-2 Ambiguity Resolver:
    When semantic distance is in the ambiguous threshold, this classifier
    inspects linguistic patterns, syntax, and multimodal indicators
    to make an accurate final routing decision.
    """
    def __init__(self):
        # Patterns signaling complex multi-hop or multimodal figure reasoning
        self.multihop_patterns = [
            r"\b(compare|contrast|difference between|versus|vs\.?)\b",
            r"\b(chart|graph|figure|plot|diagram|table|curve|ablation)\b",
            r"\b(trend|correlation|trade-?off|across all|overall)\b",
            r"\b(calculate|compute|ratio|percentage increase)\b",
        ]
        # Patterns signaling pure conversational / parametric / meta queries
        self.direct_patterns = [
            r"^(hi|hello|hey|greetings|good morning|good evening)\b",
            r"^(what can you do|who are you|help me with|how do i use this)\b",
            r"\b(thank you|thanks|goodbye|bye)\b",
        ]

    def classify(self, query: str) -> Tuple[str, float]:
        """
        Returns (route_name, confidence)
        """
        q = query.strip().lower()

        # Check for direct answer patterns
        for pattern in self.direct_patterns:
            if re.search(pattern, q):
                logger.info(f"Fallback classifier: '{query}' -> {ROUTE_DIRECT_ANSWER}")
                return ROUTE_DIRECT_ANSWER, 0.88

        # Check for multi-hop / visual chart indicators
        matches = sum(1 for pattern in self.multihop_patterns if re.search(pattern, q))
        if matches >= 2:
            logger.info(f"Fallback classifier (strong multihop signal): '{query}' -> {ROUTE_AGENTIC_MULTIHOP}")
            return ROUTE_AGENTIC_MULTIHOP, 0.91
        elif matches == 1:
            # Single cue: check query length and complexity
            if len(q.split()) > 10:
                logger.info(f"Fallback classifier (complex query with chart/comparison): '{query}' -> {ROUTE_AGENTIC_MULTIHOP}")
                return ROUTE_AGENTIC_MULTIHOP, 0.82

        # Default fallback for technical queries
        logger.info(f"Fallback classifier: '{query}' -> {ROUTE_HYBRID_RAG}")
        return ROUTE_HYBRID_RAG, 0.85


fallback_classifier = LightweightFallbackClassifier()
