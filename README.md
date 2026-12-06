# Multimodal Technical RAG on an 8GB GPU

A RAG system for technical PDFs (including charts/figures) built to run on a single **RTX 4060 Laptop (8GB VRAM)**. It combines a two-tier query router, hybrid retrieval (BM25 + dense + RRF), a cross-encoder reranker, and a 7B AWQ model served by **vLLM** (PagedAttention, prefix caching, N-gram speculative decoding), behind a FastAPI gateway with API keys, rate limiting, concurrency limits and session eviction. A web UI can show the pipeline's answer next to a Naive RAG baseline.

> **Status: working prototype, not a validated product.** See [Limitations](#limitations-read-first) for exactly what is and isn't proven.

## Architecture

```
Client / Web UI
      │
FastAPI gateway  (API key auth, token-bucket rate limit, asyncio semaphore, 60s idle session eviction)
      │
Two-tier router
  Tier 1: bge-small bi-encoder, cosine distance to route centroids
  Tier 2: regex/complexity fallback classifier for ambiguous queries
      ├─ DIRECT_ANSWER     → skip retrieval
      ├─ HYBRID_RAG        → retrieval + rerank
      └─ AGENTIC_MULTIHOP  → same retrieval path (label only, see Limitations)
      │
Hybrid retrieval: BM25 + dense (bge-small, CPU) fused with Reciprocal Rank Fusion (k=60)
      │
Cross-encoder rerank: bge-reranker-base (CPU)
      │
vLLM 0.31.0 (WSL2): Qwen2.5-7B-Instruct-AWQ, PagedAttention, prefix caching,
                    N-gram speculative decoding (k=5), --cpu-offload-gb 1
```

## What was measured

Live run on the RTX 4060 Laptop, vLLM 0.31.0 in WSL2, `Qwen2.5-7B-Instruct-AWQ`. **Both systems call the same server and are scored the same way** (fraction of expected cues found in the final answer). Full output: [`evaluation/benchmark_report.md`](evaluation/benchmark_report.md).

| Metric | Naive RAG | Proposed |
| :--- | :--- | :--- |
| Chart-question cue recall (2 queries) | 17% | 83% |
| Overall cue recall (5 queries) | 53% | 80% |
| Mean end-to-end latency | 16.3 s | 11.3 s |
| Mean end-to-end throughput | 8.4 tok/s | 7.8 tok/s |
| Peak whole-GPU memory seen (`nvidia-smi`, includes Windows desktop) | n/a | 7.34 GB |

vLLM startup log: 4.25 GiB of weights on GPU + 1.01 GiB offloaded to CPU, 0.91 GiB KV cache = 17,088 tokens.

**How to read this:** latency and throughput differences between the two systems are within run-to-run noise on this setup (one query took 26 s on the naive side vs 8 s, mostly queueing/warm-up effects). The meaningful signal is the chart-question recall, and see below for why that is partly by design.

## Limitations (read first)

- **Tiny, self-written dataset.** 5 queries over a 3-page sample corpus written for this project. It is a smoke test, not a quality benchmark.
- **The chart advantage is partly by construction.** The sample corpus has hand-written `[CHART_CONTEXT]` text for the figures, and the naive baseline is defined as text-only, so it never sees them. The result shows the pipeline uses chart context when it exists. It does **not** show that chart extraction from real PDFs works.
- **Vision ingestion is untested against a real vision model.** `vision_summarizer.py` calls a vision-language model endpoint, but only the text-only Qwen2.5-7B is served. With no vision model available, ingested PDFs get a placeholder for each figure rather than a real description.
- **Metric is substring recall**, not semantic correctness, and generation isn't seeded, so single runs vary.
- **Speculative decoding benefit is not measured.** Both systems ran with N-gram speculation on; there is no with/without comparison and no acceptance rate. A neural draft (Qwen2.5-0.5B) was tried first but vLLM rejects it: the 7B model's vocab size is 152,064 vs 151,936 for the 0.5B.
- **Throughput is low (~8 tok/s)** because 1 GiB of weights are offloaded to CPU to fit a KV cache in 8GB, and the figure includes prefill time.
- **"Memory tiering" here means** CPU offload of model weights plus eviction of idle *conversation sessions* after 60 s. KV-cache blocks are **not** moved to CPU after idle time.
- **`AGENTIC_MULTIHOP` is a routing label only.** There is no separate multi-agent or multi-hop execution.
- **Not implemented:** multi-head latent attention, hybrid sparse/linear attention (these are model-architecture properties, not something the serving layer adds), and evaluation on external datasets (Chart-MRAG/CHARGE was downloaded but never scored).
- Context window is 2,048 tokens on this hardware.

## Quickstart

Requirements: Python 3.11+, NVIDIA GPU with ~8GB, WSL2/Linux with vLLM for the model server.

```bash
pip install -r requirements.txt
```

1. Start vLLM (WSL2/Linux), edit the model cache path in the script first:
   ```bash
   bash scripts/launch_vllm_wsl.sh
   ```
2. Start the gateway and UI (use the WSL IP; bypass any local proxy):
   ```powershell
   $env:VLLM_BASE_URL = "http://<WSL_IP>:8000/v1"
   python main.py serve --port 8080
   ```
   UI: http://127.0.0.1:8080/ (tick "Compare vs. Naive RAG"). API docs: `/docs`. If vLLM is down the API returns HTTP 503 rather than a fake answer.
3. Reproduce the benchmark:
   ```powershell
   python main.py benchmark
   ```

Default API keys are placeholders in `config/settings.py`; change them before exposing the service.

## Project structure

```text
config/settings.py          Hardware limits, thresholds, model names
core/ingestion/             PDF parse (PyMuPDF), vision summarizer, chunker, pipeline
core/routing/               Semantic router, fallback classifier, unified router
core/retrieval/             Hybrid BM25+dense+RRF index, naive baseline search, reranker
core/engine/                vLLM client (measured metrics only), session manager
api/                        FastAPI app: /query, /compare, /ingest, /health, auth
web/index.html              Test UI with side-by-side Naive RAG comparison
evaluation/                 Sample corpus + queries, benchmark runner, generated report
scripts/launch_vllm_wsl.sh  vLLM launch flags for 8GB
main.py                     CLI: serve | benchmark
```
