"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _parse_origins(raw: str) -> tuple[str, ...]:
    return tuple(origin.strip() for origin in raw.split(",") if origin.strip())


def _parse_non_negative_int(raw: str, name: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


@dataclass(frozen=True)
class Settings:
    """Application settings. Read once at import time from the environment."""

    env: str = "development"
    log_level: str = "INFO"
    cors_origins: tuple[str, ...] = ("*",)
    api_key: str | None = None
    rate_limit_per_minute: int = 600
    cache_dir: str | None = ".cache/market_data"


def load_settings() -> Settings:
    cache_raw = os.getenv("OPENALADDIN_CACHE_DIR", ".cache/market_data").strip()
    api_key = os.getenv("OPENALADDIN_API_KEY", "").strip()
    return Settings(
        env=os.getenv("OPENALADDIN_ENV", "development"),
        log_level=os.getenv("OPENALADDIN_LOG_LEVEL", "INFO"),
        cors_origins=_parse_origins(os.getenv("OPENALADDIN_CORS_ORIGINS", "*")),
        api_key=api_key or None,
        rate_limit_per_minute=_parse_non_negative_int(
            os.getenv("OPENALADDIN_RATE_LIMIT_PER_MINUTE", "600"),
            "OPENALADDIN_RATE_LIMIT_PER_MINUTE",
        ),
        cache_dir=cache_raw or None,
    )


settings = load_settings()
