import logging
from typing import List, Tuple, Any
from config.settings import settings
from core.ingestion.chunker import DocumentChunk

logger = logging.getLogger("rag.reranker")


class CrossEncoderReranker:
    """
    Precision Reranker:
    Uses a full cross-attention transformer (e.g. BAAI/bge-reranker-base)
    running on CPU to re-score candidate pairs (Query, Chunk).
    """
    def __init__(self):
        self._reranker = None

    def _get_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading Cross-Encoder reranker: {settings.RERANKER_MODEL_NAME} on {settings.RERANKER_DEVICE}...")
            self._reranker = CrossEncoder(
                settings.RERANKER_MODEL_NAME,
                device=settings.RERANKER_DEVICE,
            )
        return self._reranker

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[DocumentChunk, float]],
        top_k: int = settings.TOP_K_RERANKED,
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        Reranks candidate chunks with cross-attention and returns top_k most relevant chunks.
        """
        if not candidates:
            return []

        chunks = [c[0] for c in candidates]
        pairs = [[query, chunk.text] for chunk in chunks]

        reranker = self._get_reranker()
        scores = reranker.predict(pairs, show_progress_bar=False)

        # Pair chunks with cross-encoder scores and sort descending
        scored_chunks = list(zip(chunks, [float(s) for s in scores]))
        scored_chunks.sort(key=lambda x: x[1], reverse=True)

        return scored_chunks[:top_k]

    def build_citations(self, reranked_chunks: List[Tuple[DocumentChunk, float]]) -> List[Any]:
        """Converts top reranked chunks into structured API citations."""
        from api.schemas import Citation
        citations = []
        for chunk, score in reranked_chunks:
            citations.append(
                Citation(
                    document_name=chunk.document_name,
                    page_number=chunk.page_number,
                    content_snippet=chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text,
                    score=round(float(score), 4),
                    has_chart_context=chunk.has_chart_context,
                )
            )
        return citations


cross_encoder_reranker = CrossEncoderReranker()
