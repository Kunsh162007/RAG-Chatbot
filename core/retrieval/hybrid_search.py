import logging
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
from config.settings import settings
from core.ingestion.chunker import DocumentChunk

logger = logging.getLogger("rag.hybrid_search")


class HybridSearchIndex:
    """
    Combines:
    1. Sparse Retrieval: BM25 (token-based exact keyword match)
    2. Dense Retrieval: Bi-Encoder Embeddings (semantic vector similarity)
    3. Fusion: Reciprocal Rank Fusion (RRF)
    """
    def __init__(self):
        self.chunks: List[DocumentChunk] = []
        self.dense_embeddings: Optional[np.ndarray] = None
        self.bm25_model = None
        self._embedder = None

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL_NAME} on {settings.EMBEDDING_DEVICE}")
            self._embedder = SentenceTransformer(
                settings.EMBEDDING_MODEL_NAME,
                device=settings.EMBEDDING_DEVICE
            )
        return self._embedder

    def index_chunks(self, new_chunks: List[DocumentChunk]):
        """Indexes a list of DocumentChunks into BM25 and Dense Vector stores."""
        if not new_chunks:
            return

        from rank_bm25 import BM25Okapi

        self.chunks.extend(new_chunks)
        logger.info(f"Indexing {len(self.chunks)} total chunks...")

        # 1. Sparse BM25 Index
        tokenized_corpus = [c.text.lower().split() for c in self.chunks]
        self.bm25_model = BM25Okapi(tokenized_corpus)

        # 2. Dense Embeddings
        embedder = self._get_embedder()
        texts = [c.text for c in self.chunks]
        embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        self.dense_embeddings = np.array(embeddings, dtype=np.float32)

        logger.info(f"Hybrid index updated. Total corpus size: {len(self.chunks)} chunks.")

    def search(self, query: str, top_k: int = settings.TOP_K_RETRIEVAL) -> List[Tuple[DocumentChunk, float]]:
        """
        Executes parallel sparse and dense searches, fusing ranks via Reciprocal Rank Fusion (RRF).
        RRF Score(d) = 1 / (k + rank_dense) + 1 / (k + rank_sparse)
        """
        if not self.chunks or self.dense_embeddings is None or self.bm25_model is None:
            logger.warning("Search called on empty index.")
            return []

        num_docs = len(self.chunks)
        effective_k = min(top_k * 2, num_docs)

        # 1. Sparse Search
        query_tokens = query.lower().split()
        bm25_scores = self.bm25_model.get_scores(query_tokens)
        sparse_ranked_indices = np.argsort(bm25_scores)[::-1][:effective_k]

        # 2. Dense Search
        embedder = self._get_embedder()
        query_emb = embedder.encode([query], normalize_embeddings=True)[0]
        dense_scores = np.dot(self.dense_embeddings, query_emb)
        dense_ranked_indices = np.argsort(dense_scores)[::-1][:effective_k]

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_k = settings.RRF_K
        rrf_scores: Dict[int, float] = {}

        for rank, idx in enumerate(sparse_ranked_indices):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (rrf_k + rank + 1))

        for rank, idx in enumerate(dense_ranked_indices):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (rrf_k + rank + 1))

        # Sort combined results by RRF score descending
        sorted_indices = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = [(self.chunks[idx], score) for idx, score in sorted_indices]
        return results

    def search_naive_text_only(self, query: str, top_k: int = 3) -> List[Tuple[DocumentChunk, float]]:
        """
        Naive RAG baseline search: dense-vector only on text-only chunks (ignores chart contexts, no BM25/RRF).
        """
        if not self.chunks or self.dense_embeddings is None:
            return []

        embedder = self._get_embedder()
        query_emb = embedder.encode([query], normalize_embeddings=True)[0]
        dense_scores = np.dot(self.dense_embeddings, query_emb)

        text_only_indices = [i for i, c in enumerate(self.chunks) if not c.has_chart_context]
        if not text_only_indices:
            return []

        text_only_indices.sort(key=lambda i: float(dense_scores[i]), reverse=True)
        return [(self.chunks[i], float(dense_scores[i])) for i in text_only_indices[:top_k]]

    def save(self, filepath: Path):
        with open(filepath, "wb") as f:
            pickle.dump((self.chunks, self.dense_embeddings, self.bm25_model), f)
        logger.info(f"Saved hybrid index to {filepath}")

    def load(self, filepath: Path):
        if filepath.exists():
            with open(filepath, "rb") as f:
                self.chunks, self.dense_embeddings, self.bm25_model = pickle.load(f)
            logger.info(f"Loaded hybrid index from {filepath} ({len(self.chunks)} chunks)")


hybrid_index = HybridSearchIndex()
