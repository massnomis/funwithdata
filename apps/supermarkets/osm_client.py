"""
A small, pooled, retrying client for the Open Israeli Supermarkets API.

The token never leaves the server: it is read from the OSM_API_TOKEN
environment variable or from .streamlit/secrets.toml (gitignored).
"""

from __future__ import annotations

import logging
import os
import threading
import tomllib
from typing import Any

import requests
from config import (
    API_BASE,
    APP_DIR,
    CONNECT_TIMEOUT_SEC,
    GATE_WAIT_SEC,
    MAX_PARALLEL_REQUESTS,
    READ_TIMEOUT_SEC,
    RETRY_AFTER_CAP_SEC,
)
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger(__name__)


class OSMError(RuntimeError):
    """The API failed or timed out."""

    def __init__(self, message: str, *, status: int | None = None, path: str = ""):
        super().__init__(message)
        self.status = status
        self.path = path


class OSMNotFound(OSMError):
    """404: nothing under that key (e.g. an unknown barcode)."""


def load_token() -> str:
    token = os.environ.get("OSM_API_TOKEN", "").strip()
    if token:
        return token
    secrets = os.path.join(APP_DIR, ".streamlit", "secrets.toml")
    if os.path.exists(secrets):
        with open(secrets, "rb") as f:
            token = str(tomllib.load(f).get("OSM_API_TOKEN", "")).strip()
    if not token:
        raise OSMError(
            "No API token: set OSM_API_TOKEN or add it to supermarkets/.streamlit/secrets.toml"
        )
    return token


class _CappedRetry(Retry):
    """A Retry-After of minutes must not hold a request slot for minutes."""

    def get_retry_after(self, response):
        seconds = super().get_retry_after(response)
        return None if seconds is None else min(seconds, RETRY_AFTER_CAP_SEC)


class OSMClient:
    def __init__(
        self,
        token: str | None = None,
        base: str = API_BASE,
        max_parallel: int = MAX_PARALLEL_REQUESTS,
    ):
        self.base = base.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {token or load_token()}",
                "Accept": "application/json",
                "User-Agent": "supermarket-explorer/1.0",
            }
        )
        retry = _CappedRetry(
            total=3,
            connect=3,
            read=1,
            backoff_factor=0.8,
            status_forcelist=(429, 502, 503, 504),
            allowed_methods=("GET",),
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=max_parallel * 2)
        self.session.mount("https://", adapter)
        self._gate = threading.BoundedSemaphore(max_parallel)

    def get(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        read_timeout: float = READ_TIMEOUT_SEC,
        accept: tuple[int, ...] = (),
    ) -> Any:
        url = f"{self.base}{path}"
        clean = {k: v for k, v in (params or {}).items() if v is not None and v != ""}
        if not self._gate.acquire(timeout=GATE_WAIT_SEC):
            log.warning("GET %s: no free request slot after %ss", path, GATE_WAIT_SEC)
            raise OSMError("The price service is busy", path=path)
        try:
            resp = self.session.get(url, params=clean, timeout=(CONNECT_TIMEOUT_SEC, read_timeout))
        except requests.RequestException as exc:
            log.warning("GET %s failed: %s", path, exc)
            raise OSMError(f"Network error: {exc.__class__.__name__}", path=path) from exc
        finally:
            self._gate.release()
        if resp.status_code == 404:
            raise OSMNotFound("Not found", status=404, path=path)
        if resp.status_code >= 400 and resp.status_code not in accept:
            log.warning("GET %s -> %s %s", path, resp.status_code, resp.text[:200])
            raise OSMError(f"HTTP {resp.status_code}", status=resp.status_code, path=path)
        try:
            return resp.json()
        except ValueError as exc:
            raise OSMError("Response was not JSON", status=resp.status_code, path=path) from exc

    # --- endpoints -------------------------------------------------------
    def chains(self, *, stores: bool = False, stats: bool = False) -> list[dict]:
        params = {
            "includeStores": "true" if stores else None,
            "includeStats": "true" if stats else None,
        }
        return self.get("/chains/", params).get("chains", [])

    def search(
        self,
        query: str,
        *,
        limit: int = 100,
        offset: int = 0,
        store_id: str | None = None,
        chain_id: str | None = None,
    ) -> dict:
        return self.get(
            "/products/search",
            {
                "query": query,
                "limit": limit,
                "offset": offset,
                "store_id": store_id,
                "chain_id": chain_id,
            },
        )

    def barcode(self, barcode: int | str) -> dict:
        return self.get(f"/products/barcode/{barcode}").get("product") or {}

    def cross_chain(self, barcode: int | str, *, current_only: bool = True) -> dict:
        return self.get(
            f"/analytics/price-comparison/cross-chain/{barcode}",
            {"current_only": "true" if current_only else "false"},
        )

    def compare_prices(self, product_ids: list[str], *, current_only: bool = True) -> dict:
        """Prices for up to 20 product records (by record id, not barcode):
        the way to price chain-internal codes such as loose produce."""
        return self.get(
            "/products/compare-prices",
            {
                "product_ids": list(product_ids)[:20],
                "current_only": "true" if current_only else "false",
            },
        )

    def promotions(
        self, barcode: int | str, *, chain_id: str | None = None, store_id: str | None = None
    ) -> dict:
        return self.get(
            f"/analytics/promotions/product/{barcode}",
            {"chain_id": chain_id, "store_id": store_id, "current_only": "true"},
        )

    def pipeline(self) -> dict:
        # A "degraded" pipeline answers 503 with the full health report.
        return self.get("/health/pipeline", accept=(503,))

    def processing_timeline(self, start: str, end: str, bucket_minutes: int) -> dict:
        return self.get(
            "/health/processing-timeline",
            {"start_time": start, "end_time": end, "bucket_minutes": bucket_minutes},
        )

    def row_timeline(self, start: str, end: str, bucket_minutes: int) -> dict:
        return self.get(
            "/health/row-processing-timeline",
            {"start_time": start, "end_time": end, "bucket_minutes": bucket_minutes},
        )

    def ready(self) -> dict:
        return self.get("/health/ready", read_timeout=15)
