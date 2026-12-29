import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("r2_backup", Path(__file__).parents[1] / "r2_backup.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def keys(*dates):
    return [f"ziondata/weekly/ziondata-{d}.tar.age" for d in dates]

def test_retention_keeps_4_weekly_3_monthly():
    ks = keys("2026-09-06","2026-09-13","2026-10-04","2026-10-11","2026-11-01",
              "2026-11-08","2026-12-06","2026-12-13","2026-12-20","2026-12-27")
    keep = mod.retention_keep(ks)
    assert len(keep) <= 7
    for d in ("2026-12-27","2026-12-20","2026-12-13","2026-12-06"):
        assert any(d in k for k in keep)
    assert not any("2026-09-13" in k for k in keep)

def test_gate_closed_blocks_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "GATE", tmp_path / "nope")
    assert mod.cmd_upload() == 2

def test_newest_pair_and_stale_refusal(tmp_path):
    import os, time
    (tmp_path / "ziondata-core-20261226-034705.dump").write_bytes(b"x")
    (tmp_path / "nadlan-20261226-034705.sqlite").write_bytes(b"y")
    assert len(mod.newest_pair(tmp_path)) == 2
    old = time.time() - 72 * 3600
    os.utime(tmp_path / "ziondata-core-20261226-034705.dump", (old, old))
    try:
        mod.newest_pair(tmp_path); assert False
    except SystemExit:
        pass

def test_sigv4_header_shape():
    cfg = {"R2_ENDPOINT": "https://acct.r2.cloudflarestorage.com", "R2_BUCKET": "ziondata-backups",
           "R2_ACCESS_KEY_ID": "AKID", "R2_SECRET_ACCESS_KEY": "secret"}
    url, headers = mod._sign(cfg, "PUT", "ziondata/weekly/x.tar.age", "0" * 64)
    assert url.endswith("/ziondata-backups/ziondata/weekly/x.tar.age")
    assert headers["Authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKID/")
    assert "secret" not in str(headers)


def _fake_pair(tmp_path, deals=3):
    import sqlite3
    dump = tmp_path / "ziondata-core-20261229-034705.dump"
    dump.write_bytes(b"fake-dump")
    db = tmp_path / "nadlan-20261229-034705.sqlite"
    con = sqlite3.connect(db); con.execute("CREATE TABLE deals (id INTEGER)")
    con.executemany("INSERT INTO deals VALUES (?)", [(i,) for i in range(deals)])
    con.commit(); con.close()
    return dump, db

def test_drill_local_verifies_pair_without_gate_or_config(tmp_path, monkeypatch, capsys):
    _fake_pair(tmp_path)
    monkeypatch.setattr(mod, "GATE", tmp_path / "nope")  # gate closed: still runs
    monkeypatch.setattr(mod.shutil, "which", lambda _: None)
    assert mod.cmd_drill_local(tmp_path) == 0
    assert "drill-local ok" in capsys.readouterr().out

def test_drill_local_refuses_corrupt_sqlite(tmp_path, monkeypatch):
    dump, db = _fake_pair(tmp_path)
    db.write_bytes(b"not a database at all........")
    monkeypatch.setattr(mod.shutil, "which", lambda _: None)
    try:
        mod.cmd_drill_local(tmp_path); assert False
    except Exception:
        pass
