import base64
import logging
from typing import Optional, Dict, Any
import httpx
from config.settings import settings

logger = logging.getLogger("rag.vision_summarizer")

VISION_PROMPT = """You are an expert technical document analyst. Analyze this technical chart, diagram, or graph in detail.
Provide a structured analysis in the following format:
- **Title / Subject**: (Identify the chart title or main subject)
- **Type**: (e.g., Bar chart, Line graph, Scatter plot, Architecture diagram, Table)
- **Axes / Metrics**: (X-axis, Y-axis, units, legends)
- **Key Data Points & Values**: (List exact numerical values, percentages, or milestones shown)
- **Core Findings & Trend**: (What is the key takeaway or conclusion?)

Be precise and retain all exact numbers, labels, and comparisons.
"""


class VisionChartSummarizer:
    """
    Summarizes figures, charts, and architectural diagrams extracted from PDFs.
    Produces dense markdown summaries tagged for indexing in hybrid search.
    """
    def __init__(self, endpoint_url: Optional[str] = None):
        self.endpoint_url = endpoint_url or f"{settings.VLLM_BASE_URL}/chat/completions"

    async def summarize_chart(
        self,
        image_bytes: bytes,
        page_number: int,
        figure_index: int,
        document_name: str,
    ) -> str:
        """
        Sends base64 encoded image to Vision-LLM endpoint.
        Returns formatted chart context string.
        """
        b64_image = base64.b64encode(image_bytes).decode("utf-8")

        try:
            async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
                payload = {
                    "model": "Qwen/Qwen2-VL-7B-Instruct",  # Or available vision model
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": VISION_PROMPT},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64_image}"},
                                },
                            ],
                        }
                    ],
                    "max_tokens": 512,
                    "temperature": 0.2,
                }
                response = await client.post(
                    self.endpoint_url,
                    json=payload,
                    headers={"Authorization": f"Bearer {settings.VLLM_API_KEY}"},
                )
                if response.status_code == 200:
                    data = response.json()
                    summary_text = data["choices"][0]["message"]["content"].strip()
                    logger.info(f"Generated vision summary for Doc: {document_name}, Page: {page_number}, Fig: {figure_index}")
                    return (
                        f"\n\n[CHART_CONTEXT | Document: {document_name} | Page: {page_number} | Figure: {figure_index}]\n"
                        f"{summary_text}\n[END_CHART_CONTEXT]\n\n"
                    )
        except Exception as e:
            logger.warning(
                f"Vision-LLM endpoint unreachable or failed ({e}). "
                f"Using structural chart descriptor for Doc: {document_name}, Page: {page_number}."
            )

        # Fallback descriptor to keep pipeline functioning deterministically
        return (
            f"\n\n[CHART_CONTEXT | Document: {document_name} | Page: {page_number} | Figure: {figure_index}]\n"
            f"Technical figure detected on page {page_number}. Visual chart/graph component indexed.\n"
            f"[END_CHART_CONTEXT]\n\n"
        )


vision_summarizer = VisionChartSummarizer()
