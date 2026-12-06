import asyncio
import subprocess
import time
import logging
from typing import List, Dict, Any, Optional
from rich.console import Console
from rich.table import Table

from config.settings import settings
from evaluation.golden_dataset.sample_data import SAMPLE_CORPUS, BENCHMARK_QUERIES
from core.ingestion.chunker import DocumentChunk
from core.retrieval import hybrid_index, cross_encoder_reranker
from core.routing import unified_router, ROUTE_DIRECT_ANSWER
from core.engine.vllm_client import vllm_client

logger = logging.getLogger("rag.benchmark")
console = Console()


def setup_index():
    """Index the sample corpus. Chart chunks are flagged so the naive baseline can exclude them."""
    chunks: List[DocumentChunk] = []
    for item in SAMPLE_CORPUS:
        doc_name, page_num = item["doc_name"], item["page_number"]
        chunks.append(DocumentChunk(
            chunk_id=f"{doc_name}_p{page_num}_text", text=item["text"].strip(),
            document_name=doc_name, page_number=page_num, has_chart_context=False,
        ))
        if item.get("has_chart") and item.get("chart_context"):
            chunks.append(DocumentChunk(
                chunk_id=f"{doc_name}_p{page_num}_chart", text=item["chart_context"].strip(),
                document_name=doc_name, page_number=page_num, has_chart_context=True,
            ))
    hybrid_index.index_chunks(chunks)


def cue_recall(answer: str, cues: List[str]) -> float:
    """Fraction of expected cues present in the FINAL ANSWER. Same metric for both systems."""
    a = answer.lower()
    return sum(1 for c in cues if c.lower() in a) / max(len(cues), 1)


def gpu_memory_used_gb() -> Optional[float]:
    """Total GPU memory in use right now (whole device, includes Windows desktop)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()[0]
        return round(float(out) / 1024, 2)
    except Exception:
        return None


async def run_naive(query: str) -> Dict[str, Any]:
    """Naive RAG: no routing, dense-vector top-3 over text-only chunks, no reranker. Real LLM call."""
    t0 = time.time()
    hits = hybrid_index.search_naive_text_only(query, top_k=3)
    contexts = [h[0].text for h in hits] or ["No text-only context matched."]
    answer, m = await vllm_client.generate_rag_answer(query=query, retrieved_contexts=contexts)
    return {"answer": answer, "latency_ms": (time.time() - t0) * 1000, "tps": m["tokens_per_second"]}


async def run_proposed(query: str) -> Dict[str, Any]:
    t0 = time.time()
    route, _conf, _method, _ms = unified_router.route(query)
    if route == ROUTE_DIRECT_ANSWER:
        contexts = ["Answer directly from general capabilities and conversation memory."]
    else:
        candidates = hybrid_index.search(query, top_k=6)
        reranked = cross_encoder_reranker.rerank(query, candidates, top_k=3)
        contexts = [c[0].text for c in reranked]
    answer, m = await vllm_client.generate_rag_answer(query=query, retrieved_contexts=contexts)
    return {"answer": answer, "route": route, "latency_ms": (time.time() - t0) * 1000, "tps": m["tokens_per_second"]}


async def run_full_benchmark() -> str:
    console.print("\n[bold cyan]RAG BENCHMARK: NAIVE RAG vs PROPOSED SYSTEM (live vLLM)[/bold cyan]\n")
    setup_index()

    table = Table(title="Benchmark (answer cue recall, same metric for both)")
    for col in ["Query", "Type", "Naive recall", "Proposed recall", "Naive ms", "Proposed ms", "Route"]:
        table.add_column(col)

    rows = []
    peak_gpu = 0.0
    for item in BENCHMARK_QUERIES:
        naive = await run_naive(item["query"])
        prop = await run_proposed(item["query"])
        used = gpu_memory_used_gb()
        if used:
            peak_gpu = max(peak_gpu, used)
        n_rec = cue_recall(naive["answer"], item["expected_answer_cues"])
        p_rec = cue_recall(prop["answer"], item["expected_answer_cues"])
        rows.append({**item, "n_rec": n_rec, "p_rec": p_rec, "naive": naive, "prop": prop})
        table.add_row(item["id"], item["category"], f"{n_rec:.0%}", f"{p_rec:.0%}",
                      f"{naive['latency_ms']:.0f}", f"{prop['latency_ms']:.0f}", prop["route"])
    console.print(table)

    def avg(xs):
        return sum(xs) / max(len(xs), 1)

    chart_rows = [r for r in rows if r.get("requires_chart")]
    n_chart, p_chart = avg([r["n_rec"] for r in chart_rows]), avg([r["p_rec"] for r in chart_rows])
    n_all, p_all = avg([r["n_rec"] for r in rows]), avg([r["p_rec"] for r in rows])
    n_tps, p_tps = avg([r["naive"]["tps"] for r in rows]), avg([r["prop"]["tps"] for r in rows])
    n_lat, p_lat = avg([r["naive"]["latency_ms"] for r in rows]), avg([r["prop"]["latency_ms"] for r in rows])

    report = f"""# Benchmark Report: Proposed Pipeline vs. Naive RAG (live vLLM run)

**Hardware:** NVIDIA RTX 4060 Laptop (8GB) | **LLM:** Qwen2.5-7B-Instruct-AWQ on vLLM 0.31.0 (WSL2)
**vLLM flags:** N-gram speculative decoding (k=5), prefix caching, `--cpu-offload-gb 1`, `--max-model-len 2048`
**Both systems call the same live server and are scored with the same metric** (fraction of expected cues found in the final answer).

## Results ({len(rows)} queries)

| Metric | Naive RAG | Proposed |
| :--- | :--- | :--- |
| Chart-question cue recall ({len(chart_rows)} queries) | {n_chart:.0%} | {p_chart:.0%} |
| Overall cue recall | {n_all:.0%} | {p_all:.0%} |
| Mean end-to-end latency | {n_lat:.0f} ms | {p_lat:.0f} ms |
| Mean end-to-end throughput (completion tokens / wall time) | {n_tps:.1f} tok/s | {p_tps:.1f} tok/s |
| Peak whole-GPU memory observed (nvidia-smi, incl. desktop) | n/a | {peak_gpu:.2f} GB |

## Per-query

| Query | Category | Naive recall | Proposed recall | Route | Naive ms | Proposed ms |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""
    for r in rows:
        report += (f"| `{r['id']}` | {r['category']} | {r['n_rec']:.0%} | {r['p_rec']:.0%} | "
                   f"`{r['prop']['route']}` | {r['naive']['latency_ms']:.0f} | {r['prop']['latency_ms']:.0f} |\n")

    report += """
## Read this before quoting the numbers

- **Tiny, hand-written dataset.** 5 queries over a 3-page sample corpus written for this project. This is a smoke test, not a benchmark of general quality.
- **Chart advantage is by construction.** The sample corpus contains hand-written `[CHART_CONTEXT]` text for the figures; the naive baseline is defined as text-only and never sees it. The result shows the pipeline *uses* chart context when present. It does not show that the vision model extracts charts well. The vision ingestion step was not run against a real vision-language model.
- **Metric is substring recall** on the final answer, not a semantic correctness judgement. LLM sampling is not seeded, so single-run numbers can vary.
- **Speculative decoding effect is not isolated.** Both systems ran on the same server with N-gram speculation enabled. There is no with/without-speculation comparison and no measured acceptance rate.
- **Throughput is low** partly because 1 GiB of weights are offloaded to CPU to fit the KV cache in 8GB, and the figure includes prefill time.
"""
    path = settings.BASE_DIR / "evaluation" / "benchmark_report.md"
    path.write_text(report, encoding="utf-8")
    console.print(f"\n[green]Report written to {path}[/green]\n")
    return report


if __name__ == "__main__":
    asyncio.run(run_full_benchmark())
