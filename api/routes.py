import time
from pathlib import Path
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException
from api.auth import check_rate_limit
from api.schemas import (
    QueryRequest,
    QueryResponse,
    IngestionResponse,
    HealthStatus,
    LatencyBreakdown,
    Citation,
    NaiveResult,
    CompareResponse,
)
from config.settings import settings
from core.engine.session_manager import session_manager
from core.routing import unified_router, ROUTE_DIRECT_ANSWER, ROUTE_HYBRID_RAG, ROUTE_AGENTIC_MULTIHOP
from core.retrieval import hybrid_index, cross_encoder_reranker
from core.engine.vllm_client import vllm_client
from core.ingestion import ingestion_pipeline

router = APIRouter()


@router.get("/health", response_model=HealthStatus)
async def health_check():
    """Health check reporting system status, active sessions, and hardware constraints."""
    return HealthStatus(
        status="healthy",
        active_sessions=session_manager.get_active_session_count(),
        vram_budget_gb=8.0,
        models_configured={
            "target": settings.TARGET_MODEL_ID,
            "draft": settings.DRAFT_MODEL_ID,
            "embedding": settings.EMBEDDING_MODEL_NAME,
            "reranker": settings.RERANKER_MODEL_NAME,
        },
        session_timeout_seconds=settings.SESSION_INACTIVITY_TIMEOUT_SECONDS,
    )


@router.post("/query", response_model=QueryResponse)
async def process_query(
    request: QueryRequest,
    api_key: str = Depends(check_rate_limit),
):
    """
    Main Multimodal Technical RAG Gateway:
    1. Aquires session & touches activity timer (60s eviction policy).
    2. Runs Tiered Semantic Router (Embedding + Fallback Classifier).
    3. Self-Routing: Bypasses retrieval if query is conversational or already in context.
    4. Executes Hybrid BM25 + Vector Search + Cross-Encoder Reranking when retrieval is needed.
    5. Dispatches to vLLM running Speculative Decoding (Qwen 7B target + 0.5B draft).
    """
    start_time = time.time()
    session = await session_manager.get_or_create_session(request.session_id, api_key)

    # Concurrency control: limits concurrent inference to protect 8GB VRAM from OOM
    async with session_manager.inference_semaphore:
        # Step 1: Routing
        history = None if request.bypass_cache else session.conversation_history
        route_taken, confidence, method_used, routing_ms = unified_router.route(
            query=request.query,
            conversation_history=history,
        )

        retrieval_ms = 0.0
        rerank_ms = 0.0
        citations = []
        spec_metrics = {}

        # Step 2: Route Dispatch
        if route_taken == ROUTE_DIRECT_ANSWER:
            # Bypass retrieval completely
            llm_t0 = time.time()
            answer, spec_metrics = await vllm_client.generate_rag_answer(
                query=request.query,
                retrieved_contexts=["Answer directly based on conversational context or general engineering capabilities."],
                conversation_history=session.conversation_history,
            )
            llm_generation_ms = (time.time() - llm_t0) * 1000

        else:
            # Step 3: Retrieval (Hybrid BM25 + Dense Vectors)
            ret_t0 = time.time()
            effective_top_k = request.top_k or settings.TOP_K_RERANKED
            candidate_chunks = hybrid_index.search(
                query=request.query,
                top_k=settings.TOP_K_RETRIEVAL,
            )
            retrieval_ms = (time.time() - ret_t0) * 1000

            # Step 4: Cross-Encoder Reranking on CPU
            rerank_t0 = time.time()
            if candidate_chunks:
                reranked_chunks = cross_encoder_reranker.rerank(
                    query=request.query,
                    candidates=candidate_chunks,
                    top_k=effective_top_k,
                )
                rerank_ms = (time.time() - rerank_t0) * 1000
                citations = cross_encoder_reranker.build_citations(reranked_chunks)
                contexts = [c[0].text for c in reranked_chunks]
            else:
                rerank_ms = 0.0
                contexts = ["No indexed document matched the query."]

            # Step 5: Generation with Speculative Decoding
            llm_t0 = time.time()
            answer, spec_metrics = await vllm_client.generate_rag_answer(
                query=request.query,
                retrieved_contexts=contexts,
                conversation_history=session.conversation_history,
            )
            llm_generation_ms = (time.time() - llm_t0) * 1000

        total_ms = (time.time() - start_time) * 1000
        session.append_turn(request.query, answer)

        return QueryResponse(
            answer=answer,
            session_id=session.session_id,
            route_taken=route_taken,
            routing_confidence=confidence,
            citations=citations,
            latency=LatencyBreakdown(
                routing_ms=round(routing_ms, 2),
                retrieval_ms=round(retrieval_ms, 2),
                rerank_ms=round(rerank_ms, 2),
                llm_generation_ms=round(llm_generation_ms, 2),
                total_ms=round(total_ms, 2),
            ),
            speculative_draft_tokens=spec_metrics.get("speculative_draft_tokens"),
            speculative_accepted_tokens=spec_metrics.get("speculative_accepted_tokens"),
            speculative_acceptance_rate=spec_metrics.get("acceptance_rate"),
        )


@router.post("/compare", response_model=CompareResponse)
async def compare_with_naive_rag(
    request: QueryRequest,
    api_key: str = Depends(check_rate_limit),
):
    """
    Runs both the Proposed Multimodal RAG Pipeline and a live Naive RAG Baseline
    (vector-only, text-only, no chart context, no reranker, no routing) side-by-side.
    """
    proposed_resp = await process_query(request=request, api_key=api_key)

    naive_t0 = time.time()
    naive_hits = hybrid_index.search_naive_text_only(request.query, top_k=3)
    naive_contexts = [c[0].text for c in naive_hits] if naive_hits else ["No text-only context matched."]
    naive_citations = cross_encoder_reranker.build_citations(naive_hits)

    async with session_manager.inference_semaphore:
        naive_answer, _ = await vllm_client.generate_rag_answer(
            query=request.query,
            retrieved_contexts=naive_contexts,
        )

    naive_ms = round((time.time() - naive_t0) * 1000, 2)
    return CompareResponse(
        proposed=proposed_resp,
        naive=NaiveResult(
            answer=naive_answer,
            route_taken="FORCED_VECTOR_TEXT_ONLY",
            citations=naive_citations,
            latency_ms=naive_ms,
        ),
    )


@router.post("/ingest", response_model=IngestionResponse)
async def ingest_document(
    file: UploadFile = File(...),
    api_key: str = Depends(check_rate_limit),
):
    """
    Multi-Modal PDF Ingestion:
    Extracts text layouts, crops tables/charts, summarizes with Vision-LLM,
    and indexes into Hybrid Vector & BM25 stores.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_path = settings.UPLOAD_DIR / file.filename
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    # Run complete ingestion pipeline
    chunks = await ingestion_pipeline.process_pdf(file_path)

    # Index into hybrid search
    hybrid_index.index_chunks(chunks)

    chart_count = sum(1 for c in chunks if c.has_chart_context)
    return IngestionResponse(
        document_name=file.filename,
        total_pages=len(set(c.page_number for c in chunks)),
        text_chunks_indexed=len(chunks),
        charts_extracted=chart_count,
        message=f"Successfully indexed '{file.filename}' with {len(chunks)} chunks ({chart_count} chart contexts).",
    )


@router.delete("/sessions/{session_id}")
async def evict_user_session(session_id: str, api_key: str = Depends(check_rate_limit)):
    """Manually evicts a session from memory."""
    await session_manager.evict_session(session_id)
    return {"message": f"Session '{session_id}' evicted successfully."}
