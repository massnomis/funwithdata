"""The share-link Host allowlists must name the public site and Bus2's own dev port.

Both planner pages build share links from the request's Host header, accepted only
when it is in `_SHARE_HOSTS`. The lists drifted once (route_planner kept the
supermarkets' 8501 ports after Bus2 moved to 8720); this pins both files together.
"""

import re
from pathlib import Path

BUSES = Path(__file__).resolve().parents[1]
EXPECTED = {"bus.ziondata.link", "localhost:8720", "127.0.0.1:8720"}


def _share_hosts(module_name: str) -> set[str]:
    text = (BUSES / "modes" / module_name).read_text(encoding="utf-8")
    match = re.search(r"_SHARE_HOSTS = \{([^}]*)\}", text)
    assert match, f"no _SHARE_HOSTS literal in modes/{module_name}"
    return {
        part.strip().strip('"').strip("'") for part in match.group(1).split(",") if part.strip()
    }


def test_route_planner_share_hosts():
    assert _share_hosts("route_planner.py") == EXPECTED


def test_transfer_planner_share_hosts():
    assert _share_hosts("transfer_planner.py") == EXPECTED
