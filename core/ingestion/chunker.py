from dataclasses import dataclass, field
from typing import List, Dict, Any
from config.settings import settings


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    document_name: str
    page_number: int
    has_chart_context: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class DocumentChunker:
    """
    Splits text blocks into overlapping chunks while preserving
    structural markers and chart context blocks intact.
    """
    def __init__(self, chunk_size: int = settings.CHUNK_SIZE, chunk_overlap: int = settings.CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_page_content(
        self,
        document_name: str,
        page_number: int,
        page_text: str,
        chart_contexts: List[str],
    ) -> List[DocumentChunk]:
        chunks: List[DocumentChunk] = []

        # First, add distinct chunks for each extracted chart context
        # This guarantees that complex visual data has dedicated index slots
        for idx, chart_ctx in enumerate(chart_contexts):
            chunk_id = f"{document_name}_p{page_number}_chart_{idx+1}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=chart_ctx.strip(),
                    document_name=document_name,
                    page_number=page_number,
                    has_chart_context=True,
                    metadata={"type": "chart_summary", "figure_index": idx + 1},
                )
            )

        # Next, chunk standard textual content
        clean_text = page_text.strip()
        if not clean_text:
            return chunks

        words = clean_text.split()
        if not words:
            return chunks

        # Simple sliding window chunker by word count (~1.3 tokens per word)
        # Using word counts prevents splitting words in half
        word_chunk_size = max(50, self.chunk_size // 5)
        word_overlap = max(10, self.chunk_overlap // 5)

        start = 0
        chunk_idx = 1
        while start < len(words):
            end = min(len(words), start + word_chunk_size)
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            chunk_id = f"{document_name}_p{page_number}_text_{chunk_idx}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    document_name=document_name,
                    page_number=page_number,
                    has_chart_context=False,
                    metadata={"type": "body_text"},
                )
            )

            chunk_idx += 1
            if end >= len(words):
                break
            start += (word_chunk_size - word_overlap)

        return chunks


document_chunker = DocumentChunker()
