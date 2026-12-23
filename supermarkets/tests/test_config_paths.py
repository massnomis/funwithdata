"""Runtime paths: the cache folder can be moved out of the code with an environment variable."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _cache_dir(env_value):
    env = {k: v for k, v in os.environ.items() if k != "SUPERMARKETS_CACHE_DIR"}
    if env_value is not None:
        env["SUPERMARKETS_CACHE_DIR"] = env_value
    out = subprocess.run(
        [sys.executable, "-c", "import config; print(config.CACHE_DIR)"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def test_cache_defaults_to_the_app_folder():
    assert _cache_dir(None) == str(ROOT / "cache")


def test_cache_dir_can_be_moved_by_environment():
    assert _cache_dir("/data/cache") == "/data/cache"


def test_blank_environment_value_falls_back_to_default():
    assert _cache_dir("   ") == str(ROOT / "cache")
