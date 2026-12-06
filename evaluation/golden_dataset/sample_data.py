"""
Golden Dataset for Multimodal Technical RAG Benchmarking.
Includes ground truth technical documentation, figure/chart contexts, and test queries.
"""

SAMPLE_CORPUS = [
    {
        "doc_name": "distributed_llm_serving_v2.pdf",
        "page_number": 1,
        "text": """
Distributed LLM Serving Architecture:
Modern LLM inference engines employ PagedAttention to eliminate internal memory fragmentation in the KV cache.
By dividing the continuous key-value memory into non-contiguous physical blocks, memory waste is reduced from 60-80% down to under 4%.
Prefix caching (RadixAttention) allows automatic KV cache reuse across shared system prompts and multi-turn conversations.
Memory tiering extends this architecture by swapping inactive KV blocks from GPU high-bandwidth memory (HBM) to host CPU memory when idle.
        """,
        "has_chart": False,
        "chart_context": None,
    },
    {
        "doc_name": "distributed_llm_serving_v2.pdf",
        "page_number": 2,
        "text": """
Speculative Decoding Mechanics:
Speculative decoding uses an efficient draft model (e.g. Qwen2.5-0.5B) to generate K candidate tokens autoregressively.
The target model (e.g. Qwen2.5-7B) then validates all K tokens in a single parallel forward pass.
If the draft model and target model share the exact same tokenizer vocabulary, the verification is exact and lossless.
        """,
        "has_chart": True,
        "chart_context": """[CHART_CONTEXT | Document: distributed_llm_serving_v2.pdf | Page: 2 | Figure: 2]
- **Title**: Figure 2: Speculative Decoding Throughput vs Batch Size
- **Type**: Multi-line performance plot
- **Axes**: X-axis = Concurrency Batch Size (1 to 32); Y-axis = Generation Throughput (Tokens/sec)
- **Key Data Points & Values**:
  * Batch Size 1: Baseline Autoregressive (7B alone) = 38.5 tok/s; Speculative (0.5B + 7B) = 74.2 tok/s (1.93x speedup).
  * Batch Size 8: Baseline Autoregressive = 120.4 tok/s; Speculative = 198.8 tok/s (1.65x speedup).
  * Batch Size 16: Baseline Autoregressive = 210.0 tok/s; Speculative = 285.5 tok/s (1.36x speedup).
  * Draft Acceptance Rate (alpha): 76.4% across technical coding prompts.
- **Core Findings & Trend**: Speculative decoding provides nearly 2x throughput speedup at low batch sizes, with gains diminishing beyond batch size 16 due to memory bandwidth saturation.
[END_CHART_CONTEXT]""",
    },
    {
        "doc_name": "model_ablation_benchmarks.pdf",
        "page_number": 4,
        "text": """
Model Comparison & Memory Footprint:
In resource-constrained environments (e.g. 8GB VRAM), model choice is dictated by quantization tolerance and KV cache architecture.
Qwen2.5-7B with 4-bit AWQ quantization requires 4.5 GB of VRAM, leaving 3.5 GB for KV cache and draft models.
Gemma-2-9B utilizes an interleaved sliding window attention pattern (local window = 4096 tokens every 2nd layer), reducing peak KV cache by 45%.
However, Gemma-2 utilizes a 256k SentencePiece tokenizer while Qwen2.5 uses a 152k tiktoken BPE tokenizer, making cross-family speculative verification incompatible without translation layers.
        """,
        "has_chart": True,
        "chart_context": """[CHART_CONTEXT | Document: model_ablation_benchmarks.pdf | Page: 4 | Figure: 5]
- **Title**: Figure 5: Peak VRAM Footprint across Quantization Schemes (8K Context)
- **Type**: Grouped Bar Chart
- **Axes**: X-axis = Models (Qwen2.5-7B, Gemma-2-9B); Y-axis = Peak Memory in Gigabytes (GB)
- **Key Data Points & Values**:
  * Qwen2.5-7B FP16 = 14.8 GB (OOM on RTX 4060)
  * Qwen2.5-7B 4-bit AWQ = 4.8 GB (Fits comfortably in 8GB VRAM)
  * Gemma-2-9B FP16 = 18.2 GB (OOM)
  * Gemma-2-9B 4-bit W4A16 = 5.9 GB (Fits in 8GB with restricted 2k KV cache)
- **Core Findings & Trend**: 4-bit AWQ is mandatory for running 7B models on 8GB consumer hardware while retaining >98% FP16 accuracy.
[END_CHART_CONTEXT]""",
    },
]

# Benchmark QA pairs with expected ground truths
BENCHMARK_QUERIES = [
    {
        "id": "q1_chart_numerical",
        "category": "CHART_MULTIMODAL",
        "query": "According to Figure 2, what is the generation throughput of speculative decoding at batch size 1, and what is the speedup factor over baseline?",
        "expected_answer_cues": ["74.2", "38.5", "1.93x"],
        "requires_chart": True,
    },
    {
        "id": "q2_chart_comparison",
        "category": "CHART_MULTIMODAL",
        "query": "In Figure 5, what is the peak memory consumption of Qwen2.5-7B 4-bit AWQ compared to FP16, and does it fit on an RTX 4060 8GB GPU?",
        "expected_answer_cues": ["4.8 GB", "14.8 GB", "fits"],
        "requires_chart": True,
    },
    {
        "id": "q3_text_architecture",
        "category": "TECHNICAL_TEXT",
        "query": "How does PagedAttention reduce KV cache fragmentation, and what percentage is memory waste reduced to?",
        "expected_answer_cues": ["non-contiguous", "under 4%", "60-80%"],
        "requires_chart": False,
    },
    {
        "id": "q4_tokenizer_compatibility",
        "category": "TECHNICAL_TEXT",
        "query": "Why is cross-family speculative decoding between Gemma-2 and Qwen2.5 incompatible for direct verification?",
        "expected_answer_cues": ["tokenizer", "256k", "152k", "SentencePiece", "tiktoken"],
        "requires_chart": False,
    },
    {
        "id": "q5_conversational_routing",
        "category": "DIRECT_ROUTING",
        "query": "Hello there! Can you tell me what kind of technical documents you are able to search?",
        "expected_answer_cues": ["technical", "documentation", "charts"],
        "requires_chart": False,
        "should_bypass_retrieval": True,
    },
]
