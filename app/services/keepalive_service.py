"""Background keep-alive worker for preventing idle spin-down on Render Free Tier."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import threading
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_KEEPALIVE_USER_AGENT = "dt-chatbot-keepalive/1.0"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class KeepAliveWorker:
    """Periodically sends HTTP GET pings to a target URL from a daemon thread."""

    def __init__(
        self,
        target_url: str,
        *,
        interval_seconds: float = 600.0,
        timeout_seconds: float = 10.0,
        retry_delay_seconds: float = 3.0,
        max_retries: int = 1,
        client: httpx.Client | None = None,
    ) -> None:
        self.target_url = (target_url or "").strip()
        self.interval_seconds = max(0.05, float(interval_seconds))
        self.timeout_seconds = max(0.5, float(timeout_seconds))
        self.retry_delay_seconds = max(0.0, float(retry_delay_seconds))
        self.max_retries = max(0, int(max_retries))
        self._client: httpx.Client | None = client
        self._owns_client = client is None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last_ping_at: str | None = None
        self._last_status_code: int | None = None
        self._last_error: str | None = None
        self._consecutive_failures: int = 0
        self._total_pings: int = 0

    def status(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of worker state and ping statistics."""
        with self._lock:
            return {
                "running": self.is_running(),
                "target_url": self.target_url,
                "interval_seconds": self.interval_seconds,
                "last_ping_at": self._last_ping_at,
                "last_status_code": self._last_status_code,
                "last_error": self._last_error,
                "consecutive_failures": self._consecutive_failures,
                "total_pings": self._total_pings,
            }

    def start(self) -> None:
        """Start the daemon ping loop if not already running and target URL is configured."""
        if not self.target_url or self.is_running():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="KeepAliveWorker",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout_seconds: float = 5.0) -> None:
        """Signal the worker to stop, join the thread, and close any owned HTTP client."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_seconds)
        self._thread = None
        client_to_close: httpx.Client | None = None
        with self._lock:
            if self._owns_client and self._client is not None:
                client_to_close = self._client
                self._client = None
        if client_to_close is not None:
            client_to_close.close()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _get_client(self) -> httpx.Client:
        with self._lock:
            if self._client is None:
                self._client = httpx.Client()
                self._owns_client = True
            return self._client

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            # Wait before the first ping so Uvicorn finishes binding first.
            if self._stop_event.wait(self.interval_seconds):
                break
            try:
                self.ping_once()
            except Exception:
                logger.exception("KeepAliveWorker loop error")

    def ping_once(self) -> bool:
        """Send one keep-alive GET request with retry on transient errors or non-2xx/3xx status."""
        if not self.target_url:
            return False

        client = self._get_client()
        attempts = self.max_retries + 1
        last_status_code: int | None = None
        last_error: str | None = None

        for attempt in range(attempts):
            try:
                response = client.get(
                    self.target_url,
                    headers={"User-Agent": _KEEPALIVE_USER_AGENT},
                    timeout=self.timeout_seconds,
                    follow_redirects=True,
                )
                last_status_code = response.status_code
                if 200 <= response.status_code < 400:
                    with self._lock:
                        self._last_ping_at = _utc_now_iso()
                        self._last_status_code = response.status_code
                        self._last_error = None
                        self._consecutive_failures = 0
                        self._total_pings += 1
                        total_pings = self._total_pings
                    logger.info(
                        "KeepAliveWorker ping succeeded: url=%s status=%s total_pings=%s",
                        self.target_url,
                        response.status_code,
                        total_pings,
                    )
                    return True
                last_error = f"HTTP {response.status_code}"
            except Exception as exc:
                last_status_code = None
                last_error = f"{type(exc).__name__}: {exc}"

            if attempt < attempts - 1 and self._stop_event.wait(self.retry_delay_seconds):
                break

        with self._lock:
            self._last_ping_at = _utc_now_iso()
            self._last_status_code = last_status_code
            self._last_error = last_error
            self._consecutive_failures += 1
            self._total_pings += 1
            failures = self._consecutive_failures
        logger.warning(
            "KeepAliveWorker ping failed: url=%s status=%s error=%s consecutive_failures=%s",
            self.target_url,
            last_status_code,
            last_error,
            failures,
        )
        return False
