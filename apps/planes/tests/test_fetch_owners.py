"""The owners tool: honest identity, 403 is a stop, no addresses stored."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_owners", ROOT / "tools" / "fetch_owners.py")
fetch_owners = importlib.util.module_from_spec(spec)
sys.modules["fetch_owners"] = fetch_owners
spec.loader.exec_module(fetch_owners)

PAGE = """<!-- Owner Info --><table>
<tr><td>Owner</td><td>Example Airlines Ltd</td></tr>
<tr><td>Address</td><td>1 Private Street, Tel Aviv, Israel</td></tr>
</table>"""


def test_parse_page_keeps_owner_and_country_not_address():
    parsed = fetch_owners.parse_page(PAGE)
    assert parsed == {"owner": "Example Airlines Ltd", "country": "Israel"}


def test_user_agent_identifies_the_app():
    assert "Mozilla" not in fetch_owners.UA
    assert "ziondata" in fetch_owners.UA


def test_blocked_is_a_stop_not_a_retry():
    assert not hasattr(fetch_owners, "BLOCK_WAIT_S")
