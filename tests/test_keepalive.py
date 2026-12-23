"""Unit and integration tests for Render Free Tier keep-alive worker and config."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.main import create_app
from app.services.keepalive_service import KeepAliveWorker


def _make_settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (True, "true"),
        (False, "false"),
        ("true", "true"),
        ("TRUE", "true"),
        ("1", "true"),
        ("yes", "true"),
        ("On", "true"),
        ("false", "false"),
        ("FALSE", "false"),
        ("0", "false"),
        ("no", "false"),
        ("Off", "false"),
        ("", "auto"),
        ("  auto  ", "auto"),
        ("AUTO", "auto"),
    ],
)
def test_keepalive_enabled_normalization(raw_value, expected):
    settings = _make_settings(keepalive_enabled=raw_value)
    assert settings.keepalive_enabled == expected


@pytest.mark.parametrize("invalid_value", ["maybe", "enabled", "2", "disabled"])
def test_keepalive_enabled_invalid_raises(invalid_value):
    with pytest.raises(ValidationError):
        _make_settings(keepalive_enabled=invalid_value)


def test_keepalive_validation_bounds():
    with pytest.raises(ValidationError):
        _make_settings(keepalive_interval_seconds=29)
    with pytest.raises(ValidationError):
        _make_settings(keepalive_timeout_seconds=0)
    with pytest.raises(ValidationError):
        _make_settings(keepalive_timeout_seconds=-1.0)
    with pytest.raises(ValidationError):
        _make_settings(keepalive_retry_delay_seconds=-0.1)

    valid = _make_settings(
        keepalive_interval_seconds=30,
        keepalive_timeout_seconds=0.5,
        keepalive_retry_delay_seconds=0.0,
    )
    assert valid.keepalive_interval_seconds == 30
    assert valid.keepalive_timeout_seconds == 0.5
    assert valid.keepalive_retry_delay_seconds == 0.0


def test_resolved_keepalive_url():
    assert _make_settings().resolved_keepalive_url() == ""
    assert (
        _make_settings(render_external_url="https://dt-chatbot-api.onrender.com").resolved_keepalive_url()
        == "https://dt-chatbot-api.onrender.com/health"
    )
    assert (
        _make_settings(render_external_url="https://dt-chatbot-api.onrender.com/").resolved_keepalive_url()
        == "https://dt-chatbot-api.onrender.com/health"
    )
    assert (
        _make_settings(
            render_external_url="https://dt-chatbot-api.onrender.com/health"
        ).resolved_keepalive_url()
        == "https://dt-chatbot-api.onrender.com/health"
    )
    assert (
        _make_settings(
            render_external_url="https://dt-chatbot-api.onrender.com",
            keepalive_path="health/ready",
        ).resolved_keepalive_url()
        == "https://dt-chatbot-api.onrender.com/health/ready"
    )
    assert (
        _make_settings(
            render_external_url="https://dt-chatbot-api.onrender.com",
            keepalive_url="https://override.example.com/custom-ping",
        ).resolved_keepalive_url()
        == "https://override.example.com/custom-ping"
    )
    assert (
        _make_settings(
            render_external_url="https://dt-chatbot-api.onrender.com",
            keepalive_url="  https://override.example.com/  ",
        ).resolved_keepalive_url()
        == "https://override.example.com/health"
    )


def test_should_enable_keepalive():
    # Disabled in test env regardless of explicit true / URL.
    assert not _make_settings(
        app_env="test",
        keepalive_enabled="true",
        render_external_url="https://dt-chatbot-api.onrender.com",
    ).should_enable_keepalive()

    # Disabled explicitly.
    assert not _make_settings(
        app_env="production",
        keepalive_enabled="false",
        render_external_url="https://dt-chatbot-api.onrender.com",
    ).should_enable_keepalive()

    # Disabled when URL is empty or invalid scheme/host.
    assert not _make_settings(app_env="production", keepalive_enabled="auto").should_enable_keepalive()
    assert not _make_settings(
        app_env="production",
        keepalive_enabled="true",
        keepalive_url="ftp://dt-chatbot-api.onrender.com/health",
    ).should_enable_keepalive()
    assert not _make_settings(
        app_env="production",
        keepalive_enabled="true",
        keepalive_url="not-a-valid-url",
    ).should_enable_keepalive()

    # Auto mode disables loopback hosts.
    for host in ("localhost", "127.0.0.1", "0.0.0.0", "[::1]"):
        assert not _make_settings(
            app_env="production",
            keepalive_enabled="auto",
            keepalive_url=f"http://{host}:8000",
        ).should_enable_keepalive()

    # Auto mode enables for Render URL.
    assert _make_settings(
        app_env="production",
        keepalive_enabled="auto",
        render_external_url="https://dt-chatbot-api.onrender.com",
    ).should_enable_keepalive()

    # Explicit true enables even on localhost.
    assert _make_settings(
        app_env="production",
        keepalive_enabled="true",
        keepalive_url="http://127.0.0.1:8000",
    ).should_enable_keepalive()


def test_worker_ping_success_updates_stats_and_logs_info(caplog):
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        return httpx.Response(200, json={"status": "ok"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    worker = KeepAliveWorker(
        "https://dt-chatbot-api.onrender.com/health",
        interval_seconds=60.0,
        retry_delay_seconds=0.0,
        client=client,
    )
    try:
        with caplog.at_level(logging.INFO, logger="app.services.keepalive_service"):
            assert worker.ping_once() is True
    finally:
        worker.stop()
        client.close()

    status = worker.status()
    assert status["total_pings"] == 1
    assert status["consecutive_failures"] == 0
    assert status["last_status_code"] == 200
    assert status["last_error"] is None
    assert status["last_ping_at"] is not None
    assert seen_headers[0]["user-agent"] == "dt-chatbot-keepalive/1.0"
    assert any(r.levelno == logging.INFO for r in caplog.records)
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)


@pytest.mark.parametrize("failure_mode", ["status_503", "connect_error"])
def test_worker_retries_once_and_succeeds(failure_mode):
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            if failure_mode == "status_503":
                return httpx.Response(503, text="starting")
            raise httpx.ConnectError("connection reset", request=request)
        return httpx.Response(200, json={"status": "ok"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    worker = KeepAliveWorker(
        "https://dt-chatbot-api.onrender.com/health",
        interval_seconds=60.0,
        retry_delay_seconds=0.0,
        max_retries=1,
        client=client,
    )
    try:
        assert worker.ping_once() is True
    finally:
        worker.stop()
        client.close()

    assert attempts == 2
    status = worker.status()
    assert status["total_pings"] == 1
    assert status["consecutive_failures"] == 0
    assert status["last_status_code"] == 200
    assert status["last_error"] is None


def test_worker_persistent_failure_increments_and_logs_warning(caplog):
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, text="boom")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    worker = KeepAliveWorker(
        "https://dt-chatbot-api.onrender.com/health",
        interval_seconds=60.0,
        retry_delay_seconds=0.0,
        max_retries=1,
        client=client,
    )
    try:
        with caplog.at_level(logging.WARNING, logger="app.services.keepalive_service"):
            assert worker.ping_once() is False
            assert worker.ping_once() is False
    finally:
        worker.stop()
        client.close()

    assert attempts == 4
    status = worker.status()
    assert status["total_pings"] == 2
    assert status["consecutive_failures"] == 2
    assert status["last_status_code"] == 500
    assert status["last_error"] == "HTTP 500"
    warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warning_records) == 2


def test_worker_start_waits_interval_and_stops_promptly():
    pings: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        pings.append(time.monotonic())
        return httpx.Response(200, json={"status": "ok"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    worker = KeepAliveWorker(
        "https://dt-chatbot-api.onrender.com/health",
        interval_seconds=0.08,
        retry_delay_seconds=0.0,
        client=client,
    )
    try:
        started_at = time.monotonic()
        worker.start()
        worker.start()  # idempotent
        assert worker.is_running() is True
        # No immediate ping at t=0.
        assert pings == []

        deadline = time.monotonic() + 2.0
        while not pings and time.monotonic() < deadline:
            time.sleep(0.02)

        assert len(pings) >= 1
        assert pings[0] - started_at >= 0.05
    finally:
        stop_started = time.monotonic()
        worker.stop(timeout_seconds=2.0)
        stop_elapsed = time.monotonic() - stop_started
        client.close()

    assert worker.is_running() is False
    assert stop_elapsed < 1.0


def test_health_endpoints_and_readiness(client):
    get_resp = client.get("/health")
    assert get_resp.status_code == 200
    assert get_resp.json() == {"status": "ok"}

    head_resp = client.head("/health")
    assert head_resp.status_code == 200
    assert head_resp.content == b""

    ready_resp = client.get("/health/ready")
    assert ready_resp.status_code == 200
    body = ready_resp.json()
    assert body["checks"]["workers"]["keepalive_running"] is False
    expected_keys = {
        "running",
        "configured",
        "interval_seconds",
        "last_ping_at",
        "last_status_code",
        "last_error",
        "consecutive_failures",
        "total_pings",
    }
    assert expected_keys.issubset(body["checks"]["keepalive"].keys())
    assert body["checks"]["keepalive"]["running"] is False


def test_lifespan_starts_and_stops_keepalive_worker(tmp_path: Path, fake_embeddings, fake_llm):
    storage_dir = tmp_path / "prod_storage"
    data_dir = tmp_path / "prod_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    settings = _make_settings(
        app_env="production",
        render_external_url="https://dt-chatbot-api.onrender.com",
        seed_on_startup=False,
        warmup_on_startup=False,
        keepalive_interval_seconds=600,
        storage_dir=str(storage_dir),
        db_path=str(storage_dir / "chatbot.db"),
        faiss_dir=str(storage_dir / "faiss"),
        data_dir=str(data_dir),
        embedding_provider="none",
        enable_messenger=False,
        enable_google_sheet=False,
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=fake_llm)

    with TestClient(app) as test_client:
        worker = app.state.keepalive_worker
        assert worker.target_url == "https://dt-chatbot-api.onrender.com/health"
        assert worker.is_running() is True
        assert worker.status()["total_pings"] == 0

        ready_resp = test_client.get("/health/ready")
        ready_body = ready_resp.json()
        assert ready_body["checks"]["workers"]["keepalive_running"] is True
        keepalive_check = ready_body["checks"]["keepalive"]
        expected_keys = {
            "running",
            "configured",
            "interval_seconds",
            "last_ping_at",
            "last_status_code",
            "last_error",
            "consecutive_failures",
            "total_pings",
        }
        assert expected_keys.issubset(keepalive_check.keys())
        assert keepalive_check["running"] is True
        assert keepalive_check["configured"] is True

    assert app.state.keepalive_worker.is_running() is False
