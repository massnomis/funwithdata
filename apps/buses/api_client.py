"""
Stride API client.

A thin, typed wrapper around the Open Bus Stride API. Centralizes:
    * connection pooling and retry/backoff
    * cursor-based pagination for `*/list` endpoints
    * concurrent fan-out for "fetch N routes' details in parallel" patterns
    * structured exceptions so the UI layer can decide how to surface errors

The client is intentionally Streamlit-agnostic. Streamlit caching wrappers
live in `data_processor.py` / `ui_components.py` so this layer remains
unit-testable in isolation.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import requests
from config import (
    API_BASE_URL,
    BATCH_SIZE,
    CIRCUIT_FAILURES,
    CIRCUIT_OPEN_SEC,
    HARD_PAGE_LIMIT,
    LIST_DEADLINE_SEC,
    REQUEST_DEADLINE_SEC,
    REQUEST_TIMEOUT_SEC,
)
from requests.adapters import HTTPAdapter

log = logging.getLogger(__name__)

JSON = dict[str, Any]
Params = Mapping[str, Any]


# ---------------------------------------------------------------------------
# Exception hierarchy — let callers distinguish transient from fatal
# ---------------------------------------------------------------------------


class StrideAPIError(Exception):
    """Base error for all client failures."""


class StrideTimeoutError(StrideAPIError):
    """Server didn't respond in time. Usually transient — retry with smaller window."""


class StrideValidationError(StrideAPIError):
    """HTTP 422 — the request shape itself is wrong."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.details = details


class StrideServerError(StrideAPIError):
    """5xx after exhausting retries, or the circuit breaker is open."""


# ---------------------------------------------------------------------------
# Health probe result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HealthStatus:
    ok: bool
    latency_ms: float | None
    detail: str


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class StrideClient:
    """Connection-pooled HTTP client for the Stride API.

    Lifecycle: instantiate once per process. Streamlit users should wrap
    construction in `@st.cache_resource` so a single client persists across
    reruns instead of opening a fresh socket pool every interaction.
    """

    def __init__(
        self,
        base_url: str = API_BASE_URL,
        timeout: float = REQUEST_TIMEOUT_SEC,
        max_pool: int = 50,
        deadline: float = REQUEST_DEADLINE_SEC,
        circuit_failures: int = CIRCUIT_FAILURES,
        circuit_open_sec: float = CIRCUIT_OPEN_SEC,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.deadline = deadline
        self._circuit_failures = max(1, circuit_failures)
        self._circuit_open_sec = circuit_open_sec
        self._circuit_lock = threading.Lock()
        self._failures = 0
        self._open_until = 0.0
        self._trial_in_flight = False
        self._session = self._build_session(max_pool)

    @staticmethod
    def _build_session(max_pool: int) -> requests.Session:
        session = requests.Session()
        # No adapter-level retries: get() retries itself, so every attempt
        # and pause is charged against one total deadline. Adapter retries
        # with a per-attempt timeout could wait minutes in total.
        adapter = HTTPAdapter(
            max_retries=0,
            pool_connections=max_pool,
            pool_maxsize=max_pool,
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update({"Accept": "application/json"})
        return session

    # ------------------------------------------------------------------
    # Public surface
    # ------------------------------------------------------------------

    # At most this many attempts per logical GET (the first try plus two
    # retries), and only while the total deadline still has room.
    MAX_ATTEMPTS = 3

    def _circuit_admit(self, endpoint: str) -> bool:
        """True if this call is the half-open trial. Raises while open."""
        now = time.monotonic()
        with self._circuit_lock:
            if now < self._open_until:
                raise StrideServerError(
                    f"{endpoint}: Stride is failing; pausing calls for "
                    f"{self._open_until - now:.0f}s instead of retrying it"
                )
            if self._failures >= self._circuit_failures:
                if self._trial_in_flight:
                    raise StrideServerError(
                        f"{endpoint}: Stride is failing; one trial call is already running"
                    )
                self._trial_in_flight = True
                return True
            return False

    def _circuit_note(self, trial: bool, ok: bool | None) -> None:
        with self._circuit_lock:
            if trial:
                self._trial_in_flight = False
            if ok is None:
                return
            if ok:
                self._failures = 0
                self._open_until = 0.0
            else:
                self._failures += 1
                if self._failures >= self._circuit_failures:
                    self._open_until = time.monotonic() + self._circuit_open_sec

    def get(
        self,
        endpoint: str,
        params: Params | None = None,
        *,
        deadline: float | None = None,
    ) -> Any:
        """Single GET. Returns parsed JSON. Raises a `StrideAPIError` subclass on failure.

        Retries a dropped connection or a 429/5xx twice, but the attempts and
        the pauses between them share one total deadline (20s by default), so
        a slow Stride cannot hold a page for minutes. After repeated failures
        the circuit opens and calls fail at once for a short spell.
        """
        params = self._clean_params(params)
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        budget = self.deadline if deadline is None else deadline
        trial = self._circuit_admit(endpoint)
        started = time.monotonic()
        last_error: StrideAPIError | None = None
        try:
            for attempt in range(self.MAX_ATTEMPTS):
                remaining = budget - (time.monotonic() - started)
                if remaining <= 0:
                    raise StrideTimeoutError(
                        f"{endpoint} gave up after {budget:.0f}s (total deadline)"
                    )
                try:
                    resp = self._session.get(
                        url,
                        params=params,
                        timeout=(min(3.0, remaining), min(self.timeout, remaining)),
                    )
                except requests.exceptions.ReadTimeout as e:
                    last_error = StrideTimeoutError(
                        f"{endpoint} timed out after {min(self.timeout, remaining):.0f}s"
                    )
                    last_error.__cause__ = e
                except requests.exceptions.RequestException as e:
                    last_error = StrideAPIError(f"{endpoint} request failed: {e}")
                    last_error.__cause__ = e
                else:
                    if resp.status_code == 422:
                        details: Any = None
                        try:
                            details = resp.json()
                        except ValueError:
                            details = resp.text
                        # Our request was wrong, not Stride: do not trip the circuit.
                        self._circuit_note(trial, ok=None)
                        raise StrideValidationError(f"{endpoint}: invalid parameters", details)
                    if resp.status_code == 429 or resp.status_code >= 500:
                        last_error = StrideServerError(
                            f"{endpoint}: {resp.status_code} {resp.reason}"
                        )
                    elif not resp.ok:
                        self._circuit_note(trial, ok=None)
                        raise StrideAPIError(f"{endpoint}: {resp.status_code} {resp.reason}")
                    else:
                        try:
                            data = resp.json()
                        except ValueError as e:
                            last_error = StrideAPIError(f"{endpoint}: response was not valid JSON")
                            last_error.__cause__ = e
                        else:
                            self._circuit_note(trial, ok=True)
                            return data
                if attempt == self.MAX_ATTEMPTS - 1:
                    break
                pause = 0.4 * (2**attempt)
                if budget - (time.monotonic() - started) <= pause:
                    break
                time.sleep(pause)
        except StrideTimeoutError:
            self._circuit_note(trial, ok=False)
            raise
        except StrideAPIError:
            raise  # validation / non-retryable paths already noted the circuit
        self._circuit_note(trial, ok=False)
        assert last_error is not None
        raise last_error

    def list_all(
        self,
        endpoint: str,
        params: Params | None = None,
        *,
        page_size: int = BATCH_SIZE,
        on_progress: Callable[[int], None] | None = None,
        deadline: float = LIST_DEADLINE_SEC,
    ) -> list[JSON]:
        """List endpoint with auto-pagination.

        Stride rejects `limit > 15000` with HTTP 500, so callers cannot bypass
        pagination with a "give me everything" sentinel — we always page.

        Args:
            endpoint: The `gtfs_*/list` or `siri_*/list` endpoint.
            params: Query parameters (any `None` values are dropped).
            page_size: Rows per request. Must stay under the server-side abuse cap.
            on_progress: Optional `(records_so_far: int) -> None` for progress bars.
        """
        out: list[JSON] = []
        offset = 0
        started = time.monotonic()
        for _ in range(HARD_PAGE_LIMIT):
            remaining = deadline - (time.monotonic() - started)
            if remaining <= 0:
                raise StrideTimeoutError(
                    f"{endpoint} gave up after {deadline:.0f}s (list deadline, {len(out)} rows read)"
                )
            page_params = dict(params or {})
            page_params["offset"] = offset
            page_params["limit"] = page_size

            chunk = self.get(endpoint, page_params, deadline=min(self.deadline, remaining))
            if not isinstance(chunk, list):
                raise StrideAPIError(f"{endpoint}: answer was not a list")
            if not chunk:
                break
            rows = [row for row in chunk if isinstance(row, dict)]
            if len(rows) != len(chunk):
                log.warning(
                    "list_all(%s) got %d non-object rows; dropped them.",
                    endpoint,
                    len(chunk) - len(rows),
                )
            out.extend(rows)
            if on_progress is not None:
                on_progress(len(out))
            if len(chunk) < page_size:
                break
            offset += page_size
        else:
            # Partial rows presented as the whole answer would silently skew
            # every count built on them; fail loudly instead.
            raise StrideAPIError(
                f"{endpoint}: more than {HARD_PAGE_LIMIT * page_size} rows; "
                "refusing a partial answer"
            )
        return out

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def health(self) -> HealthStatus:
        """Cheap liveness probe — 1-row routes list."""
        t0 = time.perf_counter()
        try:
            self.get("gtfs_routes/list", {"limit": 1})
        except StrideAPIError as e:
            return HealthStatus(ok=False, latency_ms=None, detail=str(e))
        latency_ms = (time.perf_counter() - t0) * 1000
        return HealthStatus(ok=True, latency_ms=latency_ms, detail="OK")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_params(params: Params | None) -> dict[str, Any]:
        """Drop None values so they don't become literal 'None' in the URL."""
        if not params:
            return {}
        return {k: v for k, v in params.items() if v is not None}
