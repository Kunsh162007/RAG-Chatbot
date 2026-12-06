import logging
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from core.engine.vllm_client import LLMUnavailableError
from fastapi.staticfiles import StaticFiles
from config.settings import settings
from core.engine.session_manager import session_manager
from api.routes import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rag.server")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager: starts background eviction task on startup, cleans up on shutdown."""
    logger.info("Initializing RAG Server & Memory Tiering engine...")
    await session_manager.start()
    yield
    logger.info("Shutting down RAG Server...")
    await session_manager.stop()


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.API_TITLE,
        version=settings.API_VERSION,
        description="High-Performance Multimodal Technical RAG with Speculative Decoding & Memory Tiering",
        lifespan=lifespan,
    )

    # CORS configuration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(LLMUnavailableError)
    async def llm_unavailable_handler(request: Request, exc: LLMUnavailableError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    app.include_router(router, prefix="/api/v1")

    # Serve Web UI at root
    web_dir = settings.BASE_DIR / "web"
    if web_dir.exists():
        @app.get("/", include_in_schema=False)
        async def serve_index():
            return FileResponse(web_dir / "index.html")

    return app


app = create_app()
