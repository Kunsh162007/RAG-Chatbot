import asyncio
import time
import logging
from typing import Dict, Any, Optional
from config.settings import settings

logger = logging.getLogger("rag.session_manager")


class UserSession:
    """Represents a stateful user session with memory tracking."""
    def __init__(self, session_id: str, api_key: str):
        self.session_id: str = session_id
        self.api_key: str = api_key
        self.created_at: float = time.time()
        self.last_active_at: float = time.time()
        self.conversation_history: list = []
        self.cached_context: Optional[str] = None
        self.query_count: int = 0

    def touch(self):
        """Update last active timestamp to prevent eviction."""
        self.last_active_at = time.time()
        self.query_count += 1

    def append_turn(self, user_query: str, assistant_reply: str):
        self.conversation_history.append({"role": "user", "content": user_query})
        self.conversation_history.append({"role": "assistant", "content": assistant_reply})
        # Keep maximum 10 recent messages in memory to constrain context size
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]
        self.touch()


class TieredSessionManager:
    """
    Manages active client sessions with an automatic eviction policy.
    Implements:
    1. 60-second inactivity timeout: Sweeps idle sessions from memory.
    2. Concurrency Semaphore: Restricts simultaneous LLM calls to prevent 8GB VRAM OOM.
    3. Prefix Cache Invalidation hooks.
    """
    def __init__(self):
        self._sessions: Dict[str, UserSession] = {}
        self._lock = asyncio.Lock()
        self.inference_semaphore = asyncio.Semaphore(
            settings.MAX_CONCURRENT_INFERENCE_REQUESTS
        )
        self._cleanup_task: Optional[asyncio.Task] = None
        self._running: bool = False

    async def start(self):
        """Starts the background eviction worker."""
        self._running = True
        self._cleanup_task = asyncio.create_task(self._eviction_loop())
        logger.info(
            f"SessionManager started. Eviction timeout: {settings.SESSION_INACTIVITY_TIMEOUT_SECONDS}s, "
            f"Concurrency cap: {settings.MAX_CONCURRENT_INFERENCE_REQUESTS}"
        )

    async def stop(self):
        """Gracefully halts the eviction worker."""
        self._running = False
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
        logger.info("SessionManager stopped.")

    async def get_or_create_session(self, session_id: str, api_key: str) -> UserSession:
        async with self._lock:
            if session_id not in self._sessions:
                logger.info(f"Allocating new session '{session_id}' for API key: {api_key[:6]}...")
                self._sessions[session_id] = UserSession(session_id, api_key)
            else:
                self._sessions[session_id].touch()
            return self._sessions[session_id]

    async def get_session(self, session_id: str) -> Optional[UserSession]:
        async with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.touch()
            return session

    async def evict_session(self, session_id: str):
        async with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                logger.info(f"Evicted session '{session_id}' from memory.")

    async def _eviction_loop(self):
        """Background coroutine that sweeps for expired sessions every interval."""
        while self._running:
            try:
                await asyncio.sleep(settings.CACHE_CLEANUP_INTERVAL_SECONDS)
                now = time.time()
                expired = []

                async with self._lock:
                    for sid, session in self._sessions.items():
                        idle_time = now - session.last_active_at
                        if idle_time > settings.SESSION_INACTIVITY_TIMEOUT_SECONDS:
                            expired.append((sid, idle_time))

                    for sid, idle_time in expired:
                        del self._sessions[sid]
                        logger.info(
                            f"[Memory Tiering] Evicted idle session '{sid}' "
                            f"(idle for {idle_time:.1f}s > {settings.SESSION_INACTIVITY_TIMEOUT_SECONDS}s). "
                            f"Host memory reclaimed."
                        )

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in eviction loop: {e}", exc_info=True)

    def get_active_session_count(self) -> int:
        return len(self._sessions)


# Global singleton instance
session_manager = TieredSessionManager()
