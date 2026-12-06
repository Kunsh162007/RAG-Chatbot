# Benchmark Report: Proposed Pipeline vs. Naive RAG (live vLLM run)

**Hardware:** NVIDIA RTX 4060 Laptop (8GB) | **LLM:** Qwen2.5-7B-Instruct-AWQ on vLLM 0.31.0 (WSL2)
**vLLM flags:** N-gram speculative decoding (k=5), prefix caching, `--cpu-offload-gb 1`, `--max-model-len 2048`
**Both systems call the same live server and are scored with the same metric** (fraction of expected cues found in the final answer).

## Results (5 queries)

| Metric | Naive RAG | Proposed |
| :--- | :--- | :--- |
| Chart-question cue recall (2 queries) | 17% | 83% |
| Overall cue recall | 53% | 80% |
| Mean end-to-end latency | 16305 ms | 11341 ms |
| Mean end-to-end throughput (completion tokens / wall time) | 8.4 tok/s | 7.8 tok/s |
| Peak whole-GPU memory observed (nvidia-smi, incl. desktop) | n/a | 7.34 GB |

## Per-query

| Query | Category | Naive recall | Proposed recall | Route | Naive ms | Proposed ms |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `q1_chart_numerical` | CHART_MULTIMODAL | 0% | 67% | `AGENTIC_MULTIHOP` | 14761 | 13814 |
| `q2_chart_comparison` | CHART_MULTIMODAL | 33% | 100% | `AGENTIC_MULTIHOP` | 21145 | 17555 |
| `q3_text_architecture` | TECHNICAL_TEXT | 100% | 100% | `HYBRID_RAG` | 4640 | 5463 |
| `q4_tokenizer_compatibility` | TECHNICAL_TEXT | 100% | 100% | `HYBRID_RAG` | 14470 | 11815 |
| `q5_conversational_routing` | DIRECT_ROUTING | 33% | 33% | `DIRECT_ANSWER` | 26508 | 8057 |

## Read this before quoting the numbers

- **Tiny, hand-written dataset.** 5 queries over a 3-page sample corpus written for this project. This is a smoke test, not a benchmark of general quality.
- **Chart advantage is by construction.** The sample corpus contains hand-written `[CHART_CONTEXT]` text for the figures; the naive baseline is defined as text-only and never sees it. The result shows the pipeline *uses* chart context when present. It does not show that the vision model extracts charts well. The vision ingestion step was not run against a real vision-language model.
- **Metric is substring recall** on the final answer, not a semantic correctness judgement. LLM sampling is not seeded, so single-run numbers can vary.
- **Speculative decoding effect is not isolated.** Both systems ran on the same server with N-gram speculation enabled. There is no with/without-speculation comparison and no measured acceptance rate.
- **Throughput is low** partly because 1 GiB of weights are offloaded to CPU to fit the KV cache in 8GB, and the figure includes prefill time.
