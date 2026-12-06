<div align="center">

# Multimodal Technical RAG on an 8GB GPU

**Self-Routing Hybrid RAG • CPU-Offloaded Reranking • vLLM PagedAttention • Side-by-Side Naive RAG Comparison**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![vLLM 0.31.0](https://img.shields.io/badge/vLLM-0.31.0-FF6B6B?style=for-the-badge)](https://docs.vllm.ai/)
[![Qwen2.5-7B-AWQ](https://img.shields.io/badge/Model-Qwen2.5--7B--AWQ-6366F1?style=for-the-badge)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ)
[![RTX 4060 8GB](https://img.shields.io/badge/GPU-RTX%204060%208GB-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://www.nvidia.com/)

</div>

---

A technical documentation RAG system engineered to run end-to-end on a single **NVIDIA RTX 4060 Laptop (8GB VRAM)**. It pairs a **two-tier self-routing engine**, **hybrid retrieval (BM25 + dense + RRF)**, and a **CPU-offloaded cross-encoder reranker** with a **4-bit AWQ 7B model** served via **vLLM** (PagedAttention, Radix prefix caching, N-gram speculative decoding, and 1 GB CPU weight offloading), exposed through a rate-limited FastAPI gateway and an interactive dashboard that compares responses live against a Naive RAG baseline.

> **Project Status:** Working prototype with live GPU benchmarks. See [Honest Limitations & Engineering Notes](#honest-limitations--engineering-notes) for what is and isn't proven.

---

## System Architecture

<div align="center">
  <img src="assets/architecture.png" alt="Multimodal Technical RAG System Architecture" width="100%" />
</div>

### Key Components

| Layer | Technology | Role & Design Choice |
| :--- | :--- | :--- |
| **API Gateway** | `FastAPI` + `uvicorn` | API-key auth, token-bucket rate limit (`30 req/min`), `asyncio.Semaphore(3)` concurrency guard, and a background worker that evicts idle conversation sessions after `60s` |
| **Two-Tier Self-Router** | `BAAI/bge-small-en-v1.5` (CPU) + fallback classifier | Fast cosine-distance routing; sends conversational/history queries to `DIRECT_ANSWER` (`0 ms` retrieval) and technical queries to `HYBRID_RAG` |
| **PDF Ingestion** | `PyMuPDF (fitz)` + `VisionChartSummarizer` | Extracts multi-page text layouts and figure bounding boxes; preserves `[CHART_CONTEXT]` blocks alongside overlapping text chunks |
| **Hybrid Retrieval** | `BM25Okapi` + `bge-small-en-v1.5` + RRF (`k=60`) | Fuses exact technical keyword matches (sparse) with semantic similarity (dense) |
| **Precision Reranker** | `BAAI/bge-reranker-base` (CPU) | Cross-attention reranking offloaded to CPU to keep GPU VRAM dedicated to vLLM |
| **LLM Serving Engine** | `vLLM 0.31.0` (WSL2) + `Qwen2.5-7B-Instruct-AWQ` | 4-bit AWQ Marlin kernel, **PagedAttention** (`0.91 GiB` / `17,088` KV tokens), **Radix Prefix Caching**, **N-gram Speculative Decoding (`k=5`)**, and `--cpu-offload-gb 1` |
| **Interactive UI** | Tailwind HTML Dashboard (`web/index.html`) | PDF upload, per-stage latency breakdown bar, reranked citations, and a live **Compare vs. Naive RAG** (`/api/v1/compare`) toggle |

---

## Live GPU Benchmark Results

Measured end-to-end on an **NVIDIA RTX 4060 Laptop (8GB VRAM)** running **vLLM 0.31.0** in WSL2 (`Qwen2.5-7B-Instruct-AWQ`, `--spec-method ngram --spec-tokens 5`, `--enable-prefix-caching`, `--cpu-offload-gb 1`, `--max-model-len 2048`).

Both systems hit the **same live vLLM server** and are scored with the **same metric** (fraction of expected answer cues present in the final generated answer). Full per-query log: [`evaluation/benchmark_report.md`](evaluation/benchmark_report.md).

| Metric | Naive RAG Baseline | Proposed Pipeline |
| :--- | :---: | :---: |
| **Chart-Question Cue Recall** *(2 queries)* | 17% | **83%** |
| **Overall Cue Recall** *(5 queries)* | 53% | **80%** |
| **Mean End-to-End Latency** | 16.3 s | **11.3 s** |
| **Mean End-to-End Throughput** *(incl. prefill)* | 8.4 tok/s | **7.8 tok/s** |
| **Peak Whole-GPU Memory** *(`nvidia-smi`, incl. desktop)* | n/a | **7.34 GB / 8.0 GB** |

### VRAM Allocation Breakdown (from vLLM startup logs)
- **GPU Weights:** `4.25 GiB` (`+ 1.01 GiB` offloaded to CPU via `--cpu-offload-gb 1`)
- **KV Cache (PagedAttention):** `0.91 GiB` → **17,088 tokens** (`8.34×` concurrency at `2,048` context)
- **Embeddings & Reranker:** `0.00 GiB` GPU (100% CPU-offloaded)

---

## Honest Limitations & Engineering Notes

- **Small, self-written evaluation set:** The benchmark runs 5 queries over a 3-page sample corpus (`evaluation/golden_dataset/sample_data.py`). It is a reproducible smoke test, not a broad generalization benchmark.
- **Chart recall advantage is partly by construction:** The sample corpus includes hand-written `[CHART_CONTEXT]` descriptions that the text-only Naive RAG baseline excludes. Live PDF uploads attach a placeholder descriptor for figures unless `vision_summarizer.py` is pointed at a dedicated Vision-Language Model endpoint (only text-only `Qwen2.5-7B` is served on the 8 GB GPU).
- **Speculative decoding adaptation:** Neural drafting with `Qwen2.5-0.5B` (`vocab_size=151,936`) against `Qwen2.5-7B` (`vocab_size=152,064`) was rejected by vLLM due to vocab padding mismatch, and Gemma vs. Qwen have incompatible tokenizers. Switching to **N-gram Prompt-Lookup Speculative Decoding (`k=5`)** solved both constraints with `0` extra VRAM, though isolated with/without-speculation speedup was not separately benchmarked.
- **CPU-offload throughput trade-off:** Offloading `1 GiB` of weights over PCIe (`--cpu-offload-gb 1`) enabled running a 7B AWQ model + 17K KV tokens alongside Windows GUI without OOM, at the cost of PCIe-bound generation throughput (`~8 tok/s`).
- **Scope boundaries:** `AGENTIC_MULTIHOP` is currently a routing label sharing the Hybrid + Rerank execution path; the 60s eviction worker evicts FastAPI conversation sessions (not vLLM's internal KV-cache blocks); model-level architectures like MLA and hybrid sparse/linear attention are properties of pretrained weights rather than serving-layer toggles.

---

## Quickstart

### Prerequisites
- Python 3.11+
- NVIDIA GPU (~8 GB VRAM) with WSL2 / Linux for vLLM

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start vLLM Server (WSL2 / Linux)
Update `HF_HUB_CACHE` in `scripts/launch_vllm_wsl.sh` to your local Hugging Face cache, then run:
```bash
bash scripts/launch_vllm_wsl.sh
```

### 3. Launch the FastAPI Gateway & Web Dashboard
```powershell
$env:VLLM_BASE_URL = "http://<WSL_IP>:8000/v1"
python main.py serve --port 8080
```
- **Web Dashboard (with Naive RAG Comparison):** `http://127.0.0.1:8080/`
- **Interactive OpenAPI Docs:** `http://127.0.0.1:8080/docs`

*(Default placeholder API keys live in `config/settings.py`—replace them before any public deployment. If vLLM is unreachable, the API fails cleanly with HTTP `503` rather than returning simulated answers.)*

### 4. Reproduce the Live Benchmark
```powershell
$env:VLLM_BASE_URL = "http://<WSL_IP>:8000/v1"
python main.py benchmark
```

---

## Project Structure

```text
├── assets/
│   └── architecture.png          # System architecture diagram
├── api/
│   ├── auth.py                   # API key verification & token-bucket rate limiter
│   ├── routes.py                 # /query, /compare, /ingest, /health, /sessions
│   ├── schemas.py                # Pydantic request/response models
│   └── server.py                 # FastAPI app factory, CORS, lifespan, 503 handler
├── config/
│   └── settings.py               # Hardware caps, routing thresholds, model IDs
├── core/
│   ├── engine/
│   │   ├── session_manager.py    # Async concurrency semaphore & 60s idle eviction
│   │   └── vllm_client.py        # Async vLLM client (measured metrics only)
│   ├── ingestion/
│   │   ├── pdf_parser.py         # PyMuPDF text & figure extraction
│   │   ├── vision_summarizer.py  # Vision-LLM figure summarizer hook
│   │   ├── chunker.py            # Overlapping chunker preserving [CHART_CONTEXT]
│   │   └── pipeline.py           # Async PDF ingestion orchestrator
│   ├── retrieval/
│   │   ├── hybrid_search.py      # BM25 + dense embeddings + RRF + naive search
│   │   └── reranker.py           # CPU-offloaded BGE Cross-Encoder reranker
│   └── routing/
│       ├── semantic_router.py    # Tier-1 bi-encoder centroid router
│       ├── fallback_classifier.py# Tier-2 ambiguity resolver
│       └── router.py             # Unified two-tier router
├── evaluation/
│   ├── golden_dataset/           # Sample corpus & evaluation queries
│   ├── benchmark_runner.py       # Fair live vLLM benchmark (Proposed vs. Naive)
│   └── benchmark_report.md       # Generated live measurement report
├── scripts/
│   └── launch_vllm_wsl.sh        # vLLM 0.31.0 launch script for 8GB RTX 4060
├── web/
│   └── index.html                # Interactive dashboard with side-by-side comparison
├── main.py                       # CLI entrypoint (`serve` | `benchmark`)
└── requirements.txt
```
