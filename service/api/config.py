"""Settings for the nadlan2 read-only API, all taken from environment variables.

Nothing here is needed for the static site. The site works without the API, and the API
works without Redis (it then runs without caching, rate limiting or saved searches).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent          # service/api
SERVICE = HERE.parent                            # service/
REPO = SERVICE.parent                            # repo root (the site lives in nadlan2/)


@dataclass(frozen=True)
class Settings:
    db_path: Path          # the deal database, opened read-only
    prices_dir: Path       # the pipeline folder, for its business rules (deals.py)
    redis_url: str | None  # e.g. redis://127.0.0.1:6379/0; None disables Redis
    cache_ttl: int         # seconds a cached GET response is kept
    rate_limit: int        # requests per client per window; 0 turns rate limiting off
    rate_window: int       # window length in seconds
    trust_proxy: bool      # read the client address from CF-Connecting-IP (behind a tunnel)
    cors_origins: tuple[str, ...]
    saved_days: int        # how long a saved search is kept


def load_settings(env: dict | None = None) -> Settings:
    env = os.environ if env is None else env
    prices = Path(env.get("NADLAN_PRICES", REPO / "nadlan_prices"))
    return Settings(
        db_path=Path(env.get("NADLAN_DB", prices / "data" / "nadlan.sqlite")),
        prices_dir=prices,
        redis_url=env.get("NADLAN_REDIS_URL") or None,
        cache_ttl=int(env.get("NADLAN_CACHE_TTL", "3600")),
        rate_limit=int(env.get("NADLAN_RATE_LIMIT", "60")),
        rate_window=int(env.get("NADLAN_RATE_WINDOW", "60")),
        trust_proxy=env.get("NADLAN_TRUST_PROXY", "") in ("1", "true", "yes"),
        cors_origins=tuple(o.strip() for o in env.get("NADLAN_CORS_ORIGINS", "").split(",") if o.strip()),
        saved_days=int(env.get("NADLAN_SAVED_DAYS", "180")),
    )
