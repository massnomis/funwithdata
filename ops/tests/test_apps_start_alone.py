"""Each app must find the shared folders by itself, started the way the servers start it.

pytest puts the repository root on sys.path, which hides an app that looks for ``sky/`` or
``shared/`` in the wrong place. These tests import the entry modules in a fresh Python whose
path holds only the app's own folder. That is how Sky Radar broke on 23 December 2026.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULES = [
    ("flight_radar", "adsb"),
    ("flight_radar", "api"),
    ("flight_radar", "israel"),
    ("flight_radar", "world_feed"),
    ("planes", "feeds"),
    ("planes", "world_feed"),
    ("planes", "server"),
    ("hub", "serve"),
    ("buses", "gtfs_feed"),
    ("supermarkets", "config"),
    ("supermarkets", "shapes"),
    ("mapping_aliyah", "mapdata"),
    ("nadlan_prices", "db"),
    ("nadlan2_service", "api.store"),
]


@pytest.mark.parametrize(("app", "module"), MODULES)
def test_module_imports_without_the_root_on_the_path(app, module):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    run = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        cwd=ROOT / "apps" / app,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr[-800:]


def test_shared_flight_code_looks_for_the_register_in_the_planes_app():
    from sky import israel

    assert israel.LOCAL_REGISTRY.parents[1] == ROOT / "apps" / "planes"
