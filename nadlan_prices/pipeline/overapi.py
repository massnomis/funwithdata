"""A small, polite client for over.org.il's public GET endpoints.

over.org.il documents its GET endpoints as open: no key, no sign-in. It asks callers to
cache what they fetch and to keep under each endpoint's rate limit (30 to 300 requests a
minute depending on the endpoint). This client waits `interval` seconds between requests,
honours Retry-After on 429, and retries a few times on network errors and 5xx.

Nothing here should run inside a web page: the apps read files these pipelines write, or
call the API from the Streamlit server, never from the user's browser.
"""

from __future__ import annotations

import time

import requests

BASE = "https://www.over.org.il"
USER_AGENT = "funwithdata-israel-open-data/1.0 (ziondata.link)"


class Client:
    def __init__(
        self,
        interval: float = 2.0,
        max_attempts: int = 6,
        session: requests.Session | None = None,
        sleep=time.sleep,
    ):
        self.interval = interval
        self.max_attempts = max_attempts
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", USER_AGENT)
        self._sleep = sleep
        self._last = 0.0

    def _wait(self) -> None:
        gap = time.monotonic() - self._last
        if self._last and gap < self.interval:
            self._sleep(self.interval - gap)
        self._last = time.monotonic()

    def get_json(self, path: str, params: dict | None = None, timeout: float = 60):
        """GET BASE+path and return the parsed JSON, or None on 404."""
        url = path if path.startswith("http") else BASE + path
        last_error = None
        for attempt in range(self.max_attempts):
            self._wait()
            try:
                resp = self.session.get(url, params=params, timeout=timeout)
            except requests.RequestException as exc:
                last_error = exc
                self._sleep(min(60, 2**attempt))
                continue
            if resp.status_code == 404:
                return None
            if resp.status_code == 429:
                retry = resp.headers.get("Retry-After", "")
                self._sleep(float(retry) if retry.replace(".", "", 1).isdigit() else 30)
                continue
            if resp.status_code >= 500:
                last_error = RuntimeError(f"HTTP {resp.status_code} from {url}")
                self._sleep(min(60, 2**attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"gave up on {url}: {last_error}")
