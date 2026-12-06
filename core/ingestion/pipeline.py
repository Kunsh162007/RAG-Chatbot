import asyncio
import logging
from pathlib import Path
from typing import List
from core.ingestion.pdf_parser import pdf_parser
from core.ingestion.vision_summarizer import vision_summarizer
from core.ingestion.chunker import document_chunker, DocumentChunk

logger = logging.getLogger("rag.ingestion_pipeline")


class IngestionPipeline:
    """
    Coordinates PDF layout parsing, async chart visual analysis,
    and structured chunk production.
    """
    async def process_pdf(self, pdf_path: Path) -> List[DocumentChunk]:
        logger.info(f"Starting ingestion pipeline for: {pdf_path.name}")
        pages = pdf_parser.parse_pdf(pdf_path)
        all_chunks: List[DocumentChunk] = []

        for page in pages:
            # Analyze all figures/charts on this page asynchronously
            chart_tasks = []
            for img_info in page.images:
                task = vision_summarizer.summarize_chart(
                    image_bytes=img_info["image_bytes"],
                    page_number=page.page_number,
                    figure_index=img_info["index"] + 1,
                    document_name=pdf_path.name,
                )
                chart_tasks.append(task)

            chart_contexts = []
            if chart_tasks:
                chart_contexts = await asyncio.gather(*chart_tasks)

            # Chunk page text and attach chart contexts
            page_chunks = document_chunker.chunk_page_content(
                document_name=pdf_path.name,
                page_number=page.page_number,
                page_text=page.text,
                chart_contexts=chart_contexts,
            )
            all_chunks.extend(page_chunks)

        logger.info(f"Pipeline complete for '{pdf_path.name}'. Generated {len(all_chunks)} chunks.")
        return all_chunks


ingestion_pipeline = IngestionPipeline()
