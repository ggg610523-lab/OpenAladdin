from __future__ import annotations

import pytest

from openaladdin.config import load_settings


def test_settings_defaults_and_env_parsing(monkeypatch):
    for key in (
        "OPENALADDIN_ENV",
        "OPENALADDIN_LOG_LEVEL",
        "OPENALADDIN_CORS_ORIGINS",
        "OPENALADDIN_API_KEY",
        "OPENALADDIN_RATE_LIMIT_PER_MINUTE",
        "OPENALADDIN_CACHE_DIR",
    ):
        monkeypatch.delenv(key, raising=False)
    defaults = load_settings()
    assert defaults.env == "development"
    assert defaults.api_key is None
    assert defaults.rate_limit_per_minute == 600
    assert defaults.cache_dir == ".cache/market_data"
    assert defaults.cors_origins == ("*",)

    monkeypatch.setenv("OPENALADDIN_ENV", "production")
    monkeypatch.setenv("OPENALADDIN_CORS_ORIGINS", "https://a.example, https://b.example ,")
    monkeypatch.setenv("OPENALADDIN_API_KEY", " secret ")
    monkeypatch.setenv("OPENALADDIN_RATE_LIMIT_PER_MINUTE", "30")
    monkeypatch.setenv("OPENALADDIN_CACHE_DIR", "  ")
    custom = load_settings()
    assert custom.env == "production"
    assert custom.cors_origins == ("https://a.example", "https://b.example")
    assert custom.api_key == "secret"
    assert custom.rate_limit_per_minute == 30
    assert custom.cache_dir is None


@pytest.mark.parametrize("raw", ["-1", "abc", "1.5"])
def test_settings_reject_invalid_rate_limit(monkeypatch, raw):
    monkeypatch.setenv("OPENALADDIN_RATE_LIMIT_PER_MINUTE", raw)
    with pytest.raises(ValueError):
        load_settings()
