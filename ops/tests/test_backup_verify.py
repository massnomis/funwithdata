"""Fixtures only: fake dump + scratch SQLite, no live backup or DB touched."""
import hashlib, os, sqlite3, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backup_verify as bv

def _sidecar(p):
    p.with_name(p.name + ".sha256").write_text(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")

def _fixture(root):
    dump = root / "ziondata-core-20261229-034000.dump"
    dump.write_bytes(b"PGDMP" + b"\x00" * 64); _sidecar(dump)
    db = root / "nadlan-20261229-034000.sqlite"
    con = sqlite3.connect(db); con.execute("CREATE TABLE t (x)"); con.execute("INSERT INTO t VALUES (1)")
    con.commit(); con.close(); _sidecar(db)
    return dump, db

def test_good_pair_passes(tmp_path):
    _fixture(tmp_path)
    assert bv.main(["--root", str(tmp_path)]) == 0

def test_tampered_file_fails(tmp_path):
    dump, _ = _fixture(tmp_path)
    dump.write_bytes(b"PGDMP" + b"\x01" * 64)  # sidecar now stale
    assert bv.main(["--root", str(tmp_path)]) == 1

def test_missing_sidecar_and_missing_pair_fail(tmp_path):
    assert bv.main(["--root", str(tmp_path)]) == 1
    dump, _ = _fixture(tmp_path)
    dump.with_name(dump.name + ".sha256").unlink()
    assert bv.main(["--root", str(tmp_path)]) == 1

def test_stale_backup_fails_age_gate(tmp_path):
    dump, db = _fixture(tmp_path)
    old = time.time() - 100 * 3600
    for p in (dump, db): os.utime(p, (old, old))
    assert bv.main(["--root", str(tmp_path), "--max-age-hours", "48"]) == 1
    assert bv.main(["--root", str(tmp_path), "--max-age-hours", "0"]) == 0

def test_bad_magic_and_corrupt_sqlite_fail(tmp_path):
    dump, db = _fixture(tmp_path)
    dump.write_bytes(b"NOPE!" + b"\x00" * 64); _sidecar(dump)
    db.write_bytes(b"not a database at all........"); _sidecar(db)
    assert bv.main(["--root", str(tmp_path)]) == 1

def test_negative_max_age_rejected(tmp_path):
    _fixture(tmp_path)
    try:
        bv.main(["--root", str(tmp_path), "--max-age-hours", "-1"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("negative --max-age-hours was accepted")

def test_root_path_with_question_mark(tmp_path):
    root = tmp_path / "back?ups"
    root.mkdir()
    _fixture(root)
    assert bv.main(["--root", str(root)]) == 0

def test_malformed_sidecar_fails_cleanly(tmp_path):
    dump, _ = _fixture(tmp_path)
    dump.with_name(dump.name + ".sha256").write_bytes(b"\xff\xfe not utf-8")
    assert bv.main(["--root", str(tmp_path)]) == 1
