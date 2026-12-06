import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
import argparse
import asyncio
import uvicorn
from config.settings import settings


def run_server(host: str = "127.0.0.1", port: int = 8000, reload: bool = False):
    """Launches the FastAPI Gateway."""
    print(f"\n[RAG Gateway] Starting server on http://{host}:{port}")
    print(f"[RAG Gateway] Web Dashboard accessible at: http://{host}:{port}/")
    print(f"[RAG Gateway] API Docs accessible at: http://{host}:{port}/docs\n")
    uvicorn.run("api.server:app", host=host, port=port, reload=reload)


def run_benchmark():
    """Runs the full evaluation benchmark comparing Naive RAG vs Proposed Advanced System."""
    from evaluation.benchmark_runner import run_full_benchmark
    asyncio.run(run_full_benchmark())


def main():
    parser = argparse.ArgumentParser(
        description="Multimodal Technical RAG with Speculative Decoding & Memory Tiering"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Serve command
    serve_parser = subparsers.add_parser("serve", help="Run the FastAPI API & Web Gateway")
    serve_parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface")
    serve_parser.add_argument("--port", type=int, default=8000, help="Port number")
    serve_parser.add_argument("--reload", action="store_true", help="Enable auto-reload")

    # Benchmark command
    subparsers.add_parser("benchmark", help="Run comparative benchmark vs Naive RAG")

    args = parser.parse_args()

    if args.command == "serve":
        run_server(host=args.host, port=args.port, reload=args.reload)
    elif args.command == "benchmark":
        run_benchmark()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
