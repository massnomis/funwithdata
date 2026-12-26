"""Gutted feed answers must be refused, not stored as fresh/empty."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import macro  # noqa: E402
import source  # noqa: E402
from pipeline import fetch as archive_fetch  # noqa: E402


def test_nadlan_page_without_series_is_refused():
    with pytest.raises(ValueError):
        source.parse_page("settlement", "buy", {"settlementID": 1, "trends": {}})


def test_archive_row_count_contract(tmp_path):
    p = tmp_path / "archive.csv"
    p.write_text("a,b\n1,2\n3,4\n")
    archive_fetch._check_archive(p, {"total": 2})
    with pytest.raises(RuntimeError):
        archive_fetch._check_archive(p, {"total": 100000})
    with pytest.raises(RuntimeError):
        archive_fetch._check_archive(p, {})


def test_cpi_missing_percent_is_not_flat():
    df = pd.DataFrame({"date": pd.to_datetime(["2026-01-01", "2026-02-01"]),
                       "value": [100.0, 101.0], "pct": [0.5, None]})
    with pytest.raises(ValueError):
        macro.chain_cpi(df)
