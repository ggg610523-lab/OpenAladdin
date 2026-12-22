from __future__ import annotations

import importlib
from dataclasses import replace

from fastapi.testclient import TestClient

from openaladdin.api.app import app, reset_rate_limiter
from openaladdin.config import settings

app_module = importlib.import_module("openaladdin.api.app")
client = TestClient(app)


def test_api_key_auth_optional_and_protects_api_routes(monkeypatch):
    monkeypatch.setattr(app_module, "settings", replace(settings, api_key="s3cret"))
    # Health and UI stay public; API requires the key.
    assert client.get("/health").status_code == 200
    assert client.get("/ui/").status_code == 200
    unauth = client.get("/api/v1/info")
    assert unauth.status_code == 401
    assert "WWW-Authenticate" in unauth.headers
    assert client.get("/api/v1/info", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/v1/info", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/api/v1/info", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    # Non-API routes remain reachable.
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_api_is_open_when_no_key_configured():
    assert settings.api_key is None
    assert client.get("/api/v1/info").status_code == 200


def test_rate_limit_returns_429_for_api_only(monkeypatch):
    reset_rate_limiter()
    monkeypatch.setattr(app_module, "settings", replace(settings, rate_limit_per_minute=3))
    try:
        for _ in range(3):
            assert client.get("/api/v1/info").status_code == 200
        limited = client.get("/api/v1/info")
        assert limited.status_code == 429
        assert int(limited.headers["Retry-After"]) >= 1
        assert "rate limit" in limited.json()["detail"].lower()
        # Health/UI are not rate limited by the API limiter.
        assert client.get("/health").status_code == 200
        assert client.get("/ui/").status_code == 200
    finally:
        reset_rate_limiter()


def test_rate_limit_zero_disables_limiting(monkeypatch):
    reset_rate_limiter()
    monkeypatch.setattr(app_module, "settings", replace(settings, rate_limit_per_minute=0))
    for _ in range(8):
        assert client.get("/api/v1/info").status_code == 200
    reset_rate_limiter()


def test_audit_log_records_api_requests_only(caplog):
    caplog.set_level("INFO", logger="openaladdin.api.audit")
    caplog.clear()
    assert client.get("/api/v1/info").status_code == 200
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "method=GET" in message and "path=/api/v1/info" in message and "status=200" in message
        for message in messages
    )
    assert any("duration_ms=" in message for message in messages)

    caplog.clear()
    assert client.get("/health").status_code == 200
    assert client.get("/ui/").status_code == 200
    assert caplog.records == []


def test_audit_log_records_rejected_requests(monkeypatch, caplog):
    caplog.set_level("INFO", logger="openaladdin.api.audit")
    monkeypatch.setattr(app_module, "settings", replace(settings, api_key="s3cret"))
    caplog.clear()
    assert client.get("/api/v1/info").status_code == 401
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "path=/api/v1/info" in message and "status=401" in message for message in messages
    )
