#!/usr/bin/env python3
"""Read-only verification of the newest ziondata backups (restore drill step 1).

Checks, without writing, deleting or restoring anything:
  * newest ziondata-core-*.dump and nadlan-*.sqlite in the backup root exist
    and are non-empty;
  * each has a .sha256 sidecar whose hash matches the file;
  * the dump starts with the pg_dump custom-format magic (PGDMP);
  * the SQLite copy passes PRAGMA integrity_check opened read-only;
  * optionally, neither file is older than --max-age-hours.

Exit 0 only if every check passes. This proves the backup files are intact
and readable; it does not replace an off-PC copy or a full restore into a
scratch database (see ops/runbooks/backup-verify.md).
"""
import argparse, hashlib, json, os, sqlite3, sys, time
from pathlib import Path

PATTERNS = [("core", "ziondata-core-*.dump"), ("nadlan", "nadlan-*.sqlite")]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def check_one(root, label, pattern, max_age_hours, now):
    problems, info = [], {"label": label}
    files = sorted(p for p in root.glob(pattern) if p.is_file())
    if not files:
        return [f"{label}: no file matching {pattern} in {root}"], info
    path = files[-1]  # timestamped names sort chronologically
    info.update(file=path.name, bytes=path.stat().st_size)
    if info["bytes"] == 0:
        problems.append(f"{label}: {path.name} is empty")
    sidecar = path.with_name(path.name + ".sha256")
    if not sidecar.is_file():
        problems.append(f"{label}: missing sidecar {sidecar.name}")
    else:
        parts = sidecar.read_text().split()
        expected = parts[0].lower() if parts else ""
        if expected != sha256(path):
            problems.append(f"{label}: sha256 mismatch for {path.name}")
    if label == "core" and info["bytes"]:
        with open(path, "rb") as fh:
            if fh.read(5) != b"PGDMP":
                problems.append(f"{label}: {path.name} lacks PGDMP magic (not a pg_dump -Fc archive)")
    if label == "nadlan" and info["bytes"]:
        try:
            con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                result = con.execute("PRAGMA integrity_check").fetchone()[0]
            finally:
                con.close()
            if result != "ok":
                problems.append(f"{label}: integrity_check returned {result!r}")
        except sqlite3.Error as exc:
            problems.append(f"{label}: cannot open read-only: {exc}")
    age_h = (now - path.stat().st_mtime) / 3600
    info["age_hours"] = round(age_h, 2)
    if max_age_hours is not None and age_h > max_age_hours:
        problems.append(f"{label}: newest backup is {age_h:.1f}h old (limit {max_age_hours}h)")
    return problems, info

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.environ.get("BACKUP_ROOT", "/mnt/d/ziondata-backups/daily"))
    ap.add_argument("--max-age-hours", type=float, default=48.0,
                    help="fail if newest backup older than this (default 48; 0 disables)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.max_age_hours < 0:
        ap.error("--max-age-hours must be >= 0 (0 disables the age gate)")
    root = Path(args.root)
    max_age = args.max_age_hours or None
    problems, infos = [], []
    if not root.is_dir():
        problems.append(f"backup root not found: {root}")
    else:
        for label, pattern in PATTERNS:
            try:
                p, info = check_one(root, label, pattern, max_age, time.time())
            except (OSError, UnicodeDecodeError) as exc:
                p, info = [f"{label}: cannot read backup files: {exc}"], {"label": label}
            problems += p; infos.append(info)
    if args.json:
        print(json.dumps({"ok": not problems, "files": infos, "problems": problems}, indent=2))
    else:
        for info in infos:
            print(f"{info['label']}: {info.get('file','-')} {info.get('bytes','-')} bytes age={info.get('age_hours','-')}h")
        for p in problems:
            print(f"FAIL {p}")
        print("backup verify: OK" if not problems else f"backup verify: {len(problems)} problem(s)")
    return 0 if not problems else 1

if __name__ == "__main__":
    sys.exit(main())
