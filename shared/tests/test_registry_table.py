"""The canonical/legacy registry table keeps its shape.

REGISTRY.md is the one place a maintainer checks "which copy is the real
one". It agrees on a seven-column table (Topic, Canonical copy, Legacy /
other copy, Deployed from, Duplicate modules, Retire / redirect status,
Approval state) and every row fills all seven cells, so no site loses
its deploy or approval state to an edit. Text-only; imports nothing.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT = (ROOT / "REGISTRY.md").read_text(encoding="utf-8")

COLUMNS = (
    "Topic",
    "Canonical copy (live)",
    "Legacy / other copy (live)",
    "Deployed from",
    "Duplicate modules",
    "Retire / redirect status",
    "Approval state",
)


def _table_lines():
    lines = TEXT.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| Topic |"))
    end = start
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    return lines[start:end]


def _cells(row: str) -> list[str]:
    return [cell.strip() for cell in row.strip().strip("|").split("|")]


def test_registry_table_has_the_seven_agreed_columns():
    rows = _table_lines()
    assert tuple(_cells(rows[0])) == COLUMNS
    assert len(COLUMNS) == 7


def test_every_registry_row_fills_seven_cells():
    rows = _table_lines()
    assert set(rows[1].replace("|", "").strip()) <= {"-", ":"}
    for row in rows[2:]:
        cells = _cells(row)
        assert len(cells) == 7, row
        assert all(cells), row  # no blank cell: "—" is the honest empty, not nothing


def test_registry_names_every_known_dormant_or_stale_piece():
    for name in (
        "apps/bus_map_prototype/",
        "apps/nadlan2_service/",
        "docker-compose.yml",
        "deploy/Caddyfile",
    ):
        assert name in TEXT, name
    assert "Dormant and optional pieces" in TEXT
    assert "not approved" in TEXT.lower()


def test_duplicate_module_note_pins_the_canonical_shared_files():
    # The copies rule: edit shared/ and re-copy; never edit one copy alone.
    assert "shared/tests/test_copies.py" in TEXT
    for name in ("site_polish.py", "freshness.py"):
        assert name in TEXT, name
