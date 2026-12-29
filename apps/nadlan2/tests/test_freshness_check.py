"""Contract for tools/check_freshness.py: deals-through age, exit codes.

Dates are pinned relative to a fixed "today" so the suite does not rot
as the bundled snapshot ages; the real meta.json is only checked for
shape, never for being fresh on the day the tests run.
"""

import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1]
TODAY = date(2026, 12, 29)


def _load():
    spec = importlib.util.spec_from_file_location(
        "check_freshness", SITE / "tools" / "check_freshness.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fresh = _load()


def test_fresh_within_limit():
    result = fresh.check({"deals_through": "2026-09-17"}, TODAY)
    assert result["ok"] is True
    assert result["age_days"] == 103
    assert result["max_age_days"] == 120


def test_boundary_and_stale():
    assert fresh.check({"deals_through": "2026-08-31"}, TODAY)["ok"] is True  # 120 days
    result = fresh.check({"deals_through": "2026-08-30"}, TODAY)
    assert result["ok"] is False and result["age_days"] == 121


def test_custom_limit():
    assert fresh.check({"deals_through": "2026-09-17"}, TODAY, 90)["ok"] is False


@pytest.mark.parametrize(
    "meta",
    [{}, {"deals_through": None}, {"deals_through": "17/09/2026"},
     {"deals_through": "2027-01-01"}],
)
def test_impossible_meta_raises(meta):
    with pytest.raises(ValueError):
        fresh.check(meta, TODAY)


def test_cli_exit_codes(tmp_path, capsys):
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"deals_through": "2026-09-17"}), encoding="utf-8")
    assert fresh.main(["--meta", str(meta), "--today", "2026-12-29"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert fresh.main(["--meta", str(meta), "--today", "2027-03-01"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert fresh.main(["--meta", str(tmp_path / "missing.json")]) == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_bundled_meta_has_the_fields_the_check_reads():
    meta = json.loads((SITE / "data" / "meta.json").read_text(encoding="utf-8"))
    result = fresh.check(meta, date.fromisoformat(meta["deals_through"]))
    assert result["age_days"] == 0 and result["ok"] is True
    assert result["archive_retrieved"] == meta["archive_retrieved"]
