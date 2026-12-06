import time
import logging
from typing import List, Dict, Any, Optional, Tuple
import httpx
from config.settings import settings

logger = logging.getLogger("rag.vllm_client")

# Static prefix so vLLM's prefix cache can be reused across requests
SYSTEM_PREFIX = """You are a Principal AI Technical Analyst.
You analyze complex technical documentation, system architectures, charts, graphs, and performance metrics.
Strictly adhere to the following rules:
1. Always base your response directly on the provided Ground Truth Context and Figure Analyses.
2. If the context contains [CHART_CONTEXT] tags, interpret the numerical axes, trends, and conclusions accurately.
3. If an answer cannot be determined strictly from the context, explicitly state what is missing rather than hallucinating.
4. Maintain a clear, concise, and structured engineering tone.
"""


class LLMUnavailableError(RuntimeError):
    """Raised when the vLLM server cannot be reached or returns an error."""


class VLLMClient:
    """
    Async client for a vLLM OpenAI-compatible server.
    Only reports metrics that are actually measured (token counts from the server's
    `usage` field and wall-clock time). No simulated values and no silent fallback.
    """
    def __init__(self, base_url: Optional[str] = None):
        self.base_url = base_url or settings.VLLM_BASE_URL
        self.endpoint = f"{self.base_url}/chat/completions"

    async def generate_rag_answer(
        self,
        query: str,
        retrieved_contexts: List[str],
        conversation_history: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 256,
    ) -> Tuple[str, Dict[str, Any]]:
        context_str = "\n\n---\n\n".join(retrieved_contexts)
        user_prompt = f"Ground Truth Context:\n{context_str}\n\nUser Question:\n{query}"

        messages = [{"role": "system", "content": SYSTEM_PREFIX}]
        if conversation_history:
            messages.extend(conversation_history[-4:])
        messages.append({"role": "user", "content": user_prompt})

        t0 = time.time()
        try:
            # trust_env=False: ignore system HTTP proxies for local server traffic
            async with httpx.AsyncClient(timeout=180.0, trust_env=False) as client:
                response = await client.post(
                    self.endpoint,
                    json={
                        "model": settings.TARGET_MODEL_ID,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    },
                    headers={"Authorization": f"Bearer {settings.VLLM_API_KEY}"},
                )
        except Exception as e:
            raise LLMUnavailableError(f"vLLM server unreachable at {self.endpoint}: {e}") from e

        if response.status_code != 200:
            raise LLMUnavailableError(f"vLLM returned HTTP {response.status_code}: {response.text[:300]}")

        data = response.json()
        answer = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        elapsed = time.time() - t0
        completion_tokens = usage.get("completion_tokens", 0)

        metrics = {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": completion_tokens,
            "generation_seconds": elapsed,
            # End-to-end (includes prefill), so this is a conservative throughput number
            "tokens_per_second": completion_tokens / max(elapsed, 0.001),
            # vLLM does not return per-request speculative stats in `usage`
            "speculative_draft_tokens": None,
            "speculative_accepted_tokens": None,
            "acceptance_rate": None,
        }
        return answer, metrics


vllm_client = VLLMClient()
