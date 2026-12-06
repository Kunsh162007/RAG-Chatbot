import time
from typing import Dict, Tuple
from fastapi import Security, HTTPException, status
from fastapi.security import APIKeyHeader
from config.settings import settings

api_key_header = APIKeyHeader(name=settings.API_KEY_HEADER, auto_error=False)

# Rate Limiter state: api_key -> (tokens_remaining, last_refill_timestamp)
_rate_limit_state: Dict[str, Tuple[float, float]] = {}


def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    """
    Validates API key from request headers.
    Ensures unauthorized users cannot trigger heavy inference.
    """
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Missing API Key header '{settings.API_KEY_HEADER}'.",
        )
    if api_key not in settings.VALID_API_KEYS:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or revoked API Key.",
        )
    return api_key


def check_rate_limit(api_key: str = Security(verify_api_key)) -> str:
    """
    Token-bucket rate limiter per API Key.
    Default: 30 requests/minute, refills smoothly over time.
    """
    capacity = float(settings.RATE_LIMIT_PER_MINUTE)
    refill_rate = capacity / 60.0  # tokens added per second
    now = time.time()

    if api_key not in _rate_limit_state:
        _rate_limit_state[api_key] = (capacity - 1.0, now)
        return api_key

    tokens, last_refill = _rate_limit_state[api_key]
    elapsed = now - last_refill
    # Refill tokens capped at capacity
    tokens = min(capacity, tokens + (elapsed * refill_rate))

    if tokens < 1.0:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded ({settings.RATE_LIMIT_PER_MINUTE} req/min). Please back off.",
        )

    _rate_limit_state[api_key] = (tokens - 1.0, now)
    return api_key
