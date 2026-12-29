#!/usr/bin/env python3
"""Validate ops/DATA-SOURCES.md + ops/OPS-EXPLAINED.md.

Run from the repo root: python3 ops/validate_register.py
Defaults resolve beside this file, so any working directory works.

Fails (exit 1) if: a register row has a blank cell; a licence status does
not start with verified/unverified/blocked; a required column is missing;
or a threshold-table row in OPS-EXPLAINED.md lacks a file:line citation.
Standard library only, no network.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LICENCE_OK = ("verified", "unverified", "blocked")
REGISTER_COLUMNS = ["Source", "Collected what", "Cadence",
                    "Redistribution surface", "Attribution",
                    "Licence status", "Evidence"]
CITATION = re.compile(r"[\w./-]+\.(?:py|md|sh|service|timer):\d+")


def table_rows(text: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue  # separator row
            rows.append(cells)
    return rows


def validate_register(text: str) -> list[str]:
    errors: list[str] = []
    rows = table_rows(text)
    if not rows:
        return ["DATA-SOURCES.md: no table found"]
    header, body = rows[0], rows[1:]
    if header != REGISTER_COLUMNS:
        errors.append(f"DATA-SOURCES.md: header {header} != {REGISTER_COLUMNS}")
    if not body:
        errors.append("DATA-SOURCES.md: no source rows")
    seen = set()
    for i, cells in enumerate(body, start=1):
        if len(cells) != len(REGISTER_COLUMNS):
            errors.append(f"row {i}: {len(cells)} cells, want {len(REGISTER_COLUMNS)}")
            continue
        for col, cell in zip(REGISTER_COLUMNS, cells):
            if not cell:
                errors.append(f"row {i} ({cells[0] or '?'}): blank {col} cell")
        licence = cells[REGISTER_COLUMNS.index("Licence status")].lower()
        if licence and not licence.startswith(LICENCE_OK):
            errors.append(f"row {i} ({cells[0]}): licence status must start "
                          f"with one of {LICENCE_OK}, got {cells[5]!r}")
        if cells[0] in seen:
            errors.append(f"row {i}: duplicate source {cells[0]!r}")
        seen.add(cells[0])
    return errors


def validate_thresholds(text: str) -> list[str]:
    errors: list[str] = []
    rows = [r for r in table_rows(text) if len(r) == 4 and r[0] != "Site / surface"]
    if not rows:
        return ["OPS-EXPLAINED.md: no threshold rows found"]
    for cells in rows:
        if any(not c for c in cells):
            errors.append(f"threshold row {cells[0]!r}: blank cell")
        if not CITATION.search(cells[3]):
            errors.append(f"threshold row {cells[0]!r}: citation lacks file:line")
    return errors


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    register = Path(argv[0]) if len(argv) > 0 else HERE / "DATA-SOURCES.md"
    ops = Path(argv[1]) if len(argv) > 1 else HERE / "OPS-EXPLAINED.md"
    errors = (validate_register(register.read_text())
              + validate_thresholds(ops.read_text()))
    for e in errors:
        print(f"FAIL {e}")
    print(f"{'OK' if not errors else 'INVALID'}: "
          f"{len(table_rows(register.read_text())) - 1} source rows, "
          f"{len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
