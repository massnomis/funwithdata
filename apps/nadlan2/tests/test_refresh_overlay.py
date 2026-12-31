"""Weekly-refresh overlay: serve.py prefers ~/run-data/nadlan2 when present.

The refresh script publishes a rebuilt shell + data there instead of
writing into the git checkout (mapping-refresh pattern). Absent overlay,
the committed snapshot serves exactly as before.
"""

import importlib.util
import json
from datetime import date
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("nadlan2_serve_overlay", SITE / "serve.py")
serve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(serve)


def _overlay(tmp_path, monkeypatch, meta=None, shell=None):
    root = tmp_path / "overlay"
    (root / "data").mkdir(parents=True)
    if meta is not None:
        (root / "data" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if shell is not None:
        (root / "index.html").write_text(shell, encoding="utf-8")
    monkeypatch.setattr(serve, "OVERLAY", root)
    return root


def test_absent_overlay_serves_committed_snapshot(tmp_path, monkeypatch):
    _overlay(tmp_path, monkeypatch)
    assert serve.public_file("/") == (SITE / "index.html").resolve()
    assert serve.public_file("/data/meta.json") == (SITE / "data" / "meta.json").resolve()


def test_overlay_shell_and_data_win(tmp_path, monkeypatch):
    root = _overlay(tmp_path, monkeypatch, meta={"deals_through": "2026-10-01"},
                    shell="<html>refreshed</html>")
    assert serve.public_file("/") == (root / "index.html").resolve()
    assert serve.public_file("/data/meta.json") == (root / "data" / "meta.json").resolve()
    # Files the overlay does not carry still come from the checkout.
    assert serve.public_file("/data/towns.json") == (SITE / "data" / "towns.json").resolve()


def test_health_reads_overlay_meta(tmp_path, monkeypatch):
    _overlay(tmp_path, monkeypatch, meta={"deals_through": "2026-10-01"})
    payload = serve.health_payload(date(2026, 12, 31))
    assert payload["deals_through"] == "2026-10-01"
    assert payload["stale"] is False


def test_overlay_cannot_escape_or_serve_dotfiles(tmp_path, monkeypatch):
    root = _overlay(tmp_path, monkeypatch, meta={"deals_through": "2026-10-01"})
    (root / "data" / ".hidden.json").write_text("{}", encoding="utf-8")
    assert serve.public_file("/data/.hidden.json") is None
    assert serve.public_file("/data/../serve.py") is None
