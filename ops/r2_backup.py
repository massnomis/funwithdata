#!/usr/bin/env python3
"""Weekly encrypted off-PC backup to Cloudflare R2 (S3-compatible), stdlib only.

Flow: newest daily backup pair on D: -> tar -> age encrypt (recipient public
key) -> SigV4 PUT to R2. Bucket only ever holds ciphertext.
Retention: keep 4 weekly + 3 monthly objects (pruned after upload).
Monthly drill: download newest, decrypt with private key, verify tar members
and sha256 sidecars, pg_restore --list the core dump, sqlite integrity_check.
`drill-local` runs the same verification on the newest local daily pair with
no gate, config or network, so restore-readiness is proven before (and
independently of) the off-PC setup; it never uploads or decrypts anything.

Gates (all must hold before any upload):
  - config file ~/.config/ziondata/r2-backup.env (mode 600) with endpoint,
    bucket, access key id/secret, age recipient
  - gate file ~/.config/ziondata/r2-upload-enabled exists, created by Samuel
    only after copying the age private key to his password manager
Clinic data is never included: sources are the ziondata daily backup dir only.
Secrets are never printed or logged.
"""
import argparse, hashlib, hmac, os, re, shutil, sqlite3, subprocess, sys, tarfile, tempfile, time, urllib.request, urllib.error
from datetime import datetime, timezone
from pathlib import Path

CONFIG = Path.home() / ".config/ziondata/r2-backup.env"
GATE = Path.home() / ".config/ziondata/r2-upload-enabled"
IDENTITY = Path.home() / ".config/ziondata/age-identity.txt"
HC_PING = Path.home() / ".config/ziondata/healthchecks-r2-url"
ALERT_HOOK = Path(os.environ.get("ALERT_HOOK", Path.home() / "run-logs" / "alert-hook.sh"))
SOURCE_DIR = Path(os.environ.get("R2_SOURCE_DIR", "/mnt/d/ziondata-backups/daily"))
PREFIX = "ziondata/weekly/"

def load_config():
    cfg = {}
    if CONFIG.exists():
        if CONFIG.stat().st_mode & 0o077:
            raise SystemExit(f"refusing: {CONFIG} must be mode 600")
        for line in CONFIG.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
    for k in ("R2_ENDPOINT", "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "AGE_RECIPIENT"):
        if not cfg.get(k) or "<" in cfg[k]:
            raise SystemExit(f"missing/placeholder {k} in {CONFIG}")
    if cfg["R2_BUCKET"] != "ziondata-backups":
        raise SystemExit("refusing: R2_BUCKET must be ziondata-backups (clinic separation)")
    if IDENTITY.exists():
        derived = subprocess.run(["age-keygen", "-y", str(IDENTITY)], capture_output=True, text=True)
        if derived.returncode == 0 and derived.stdout.strip() != cfg["AGE_RECIPIENT"]:
            raise SystemExit("AGE_RECIPIENT does not match age-identity.txt; refusing dead-key encryption")
    return cfg

def alert(event, msg):
    if ALERT_HOOK.exists():
        subprocess.run([str(ALERT_HOOK), event, "ziondata-r2-backup", msg], timeout=20, check=False)

def hc_ping(ok=True):
    if HC_PING.exists():
        url = HC_PING.read_text().strip() + ("" if ok else "/fail")
        try:
            urllib.request.urlopen(url, timeout=10).read()
        except Exception:
            pass

# --- SigV4 S3 client (R2: region auto, service s3) ---
def _sign(cfg, method, key, payload_hash, extra_headers=None):
    now = datetime.now(timezone.utc)
    amzdate, datestamp = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    host = cfg["R2_ENDPOINT"].split("://", 1)[1].strip("/")
    uri = f"/{cfg['R2_BUCKET']}/{key}" if key else f"/{cfg['R2_BUCKET']}"
    headers = {"host": host, "x-amz-content-sha256": payload_hash, "x-amz-date": amzdate}
    if extra_headers:
        headers.update(extra_headers)
    signed = ";".join(sorted(headers))
    canon = "\n".join([method, uri, "", "".join(f"{k}:{headers[k]}\n" for k in sorted(headers)), signed, payload_hash])
    scope = f"{datestamp}/auto/s3/aws4_request"
    to_sign = f"AWS4-HMAC-SHA256\n{amzdate}\n{scope}\n{hashlib.sha256(canon.encode()).hexdigest()}"
    def h(key_bytes, msg):
        return hmac.new(key_bytes, msg.encode(), hashlib.sha256).digest()
    k = h(h(h(h(("AWS4" + cfg["R2_SECRET_ACCESS_KEY"]).encode(), datestamp), "auto"), "s3"), "aws4_request")
    sig = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
    headers["Authorization"] = (f"AWS4-HMAC-SHA256 Credential={cfg['R2_ACCESS_KEY_ID']}/{scope}, "
                                f"SignedHeaders={signed}, Signature={sig}")
    return f"{cfg['R2_ENDPOINT'].rstrip('/')}{uri}", headers

def s3_put(cfg, key, path):
    data_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    url, headers = _sign(cfg, "PUT", key, data_hash)
    req = urllib.request.Request(url, data=path.read_bytes(), headers=headers, method="PUT")
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.status

def s3_get(cfg, key, dest):
    url, headers = _sign(cfg, "GET", key, hashlib.sha256(b"").hexdigest())
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)

def s3_list(cfg, prefix=PREFIX):
    # ListObjectsV2 needs query signing; use V1 list with prefix via canonical query
    now = datetime.now(timezone.utc)
    amzdate, datestamp = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    host = cfg["R2_ENDPOINT"].split("://", 1)[1].strip("/")
    query = f"list-type=2&prefix={urllib.request.quote(prefix, safe='')}"
    payload_hash = hashlib.sha256(b"").hexdigest()
    headers = {"host": host, "x-amz-content-sha256": payload_hash, "x-amz-date": amzdate}
    signed = ";".join(sorted(headers))
    canon = "\n".join(["GET", f"/{cfg['R2_BUCKET']}", query,
                       "".join(f"{k}:{headers[k]}\n" for k in sorted(headers)), signed, payload_hash])
    scope = f"{datestamp}/auto/s3/aws4_request"
    to_sign = f"AWS4-HMAC-SHA256\n{amzdate}\n{scope}\n{hashlib.sha256(canon.encode()).hexdigest()}"
    def h(kb, m):
        return hmac.new(kb, m.encode(), hashlib.sha256).digest()
    k = h(h(h(h(("AWS4" + cfg["R2_SECRET_ACCESS_KEY"]).encode(), datestamp), "auto"), "s3"), "aws4_request")
    headers["Authorization"] = (f"AWS4-HMAC-SHA256 Credential={cfg['R2_ACCESS_KEY_ID']}/{scope}, "
        f"SignedHeaders={signed}, Signature={hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()}")
    req = urllib.request.Request(f"{cfg['R2_ENDPOINT'].rstrip('/')}/{cfg['R2_BUCKET']}?{query}", headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        xml = r.read().decode()
    return re.findall(r"<Key>([^<]+)</Key>", xml)

def s3_delete(cfg, key):
    url, headers = _sign(cfg, "DELETE", key, hashlib.sha256(b"").hexdigest())
    req = urllib.request.Request(url, headers=headers, method="DELETE")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status

# --- retention: 4 weekly + 3 monthly (first object of each month kept) ---
def retention_keep(keys):
    dated = []
    for k in keys:
        m = re.search(r"(\d{4})-(\d{2})-(\d{2})", k)
        if m:
            dated.append((m.group(0), k))
    dated.sort(reverse=True)
    keep = {k for _, k in dated[:4]}
    months = {}
    for date, k in dated:  # newest first; last write per month = earliest that month
        months[date[:7]] = k
    keep.update(list(months.values())[:3])
    keep.update(k for k in keys if not re.search(r"\d{4}-\d{2}-\d{2}", k))  # never prune undated/manual objects
    return keep

def newest_pair(source=SOURCE_DIR):
    dumps = sorted(source.glob("ziondata-core-*.dump"))
    sqlites = sorted(source.glob("nadlan-*.sqlite"))
    if not dumps or not sqlites:
        raise SystemExit(f"no daily backup pair in {source}")
    files = [dumps[-1], sqlites[-1]]
    files += [Path(str(f) + ".sha256") for f in files if Path(str(f) + ".sha256").exists()]
    for f in (dumps[-1], sqlites[-1]):
        age_h = (time.time() - f.stat().st_mtime) / 3600
        if age_h > 48:
            raise SystemExit(f"{f.name} is {age_h:.0f}h old; refusing stale upload")
        side = Path(str(f) + ".sha256")
        if side.exists():
            want = side.read_text().split()[0]
            got = hashlib.sha256(f.read_bytes()).hexdigest()
            if want != got:
                raise SystemExit(f"sha256 mismatch for {f.name}; refusing corrupt upload")
    return files

def cmd_upload(dry_run=False):
    if not GATE.exists():
        print("gate closed: create", GATE, "after copying age private key to password manager")
        return 2
    cfg = load_config()
    files = newest_pair()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d-%H%M%S")
    key = f"{PREFIX}ziondata-{stamp}.tar.age"
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "backup.tar"
        with tarfile.open(tar_path, "w") as tar:
            for f in files:
                tar.add(f, arcname=f.name)
        enc = Path(td) / "backup.tar.age"
        subprocess.run(["age", "-r", cfg["AGE_RECIPIENT"], "-o", str(enc), str(tar_path)],
                       check=True, timeout=900)
        print(f"encrypted {enc.stat().st_size} bytes -> {key}")
        if dry_run:
            print("dry-run: not uploading")
            return 0
        s3_put(cfg, key, enc)
        back = Path(td) / "readback.age"
        s3_get(cfg, key, back)
        if hashlib.sha256(back.read_bytes()).hexdigest() != hashlib.sha256(enc.read_bytes()).hexdigest():
            raise SystemExit("read-back hash mismatch after upload; not pruning")
        print("read-back verified")
    keys = s3_list(cfg)
    keep = retention_keep(keys)
    for k in keys:
        if k not in keep:
            s3_delete(cfg, k)
            print("pruned", k)
    hc_ping(True)
    print("upload ok:", key)
    return 0


def verify_pair(files):
    """Restore-readiness of a backup pair: sha256 sidecars (via newest_pair),
    sqlite integrity_check + deals count, pg_restore --list when available."""
    dump = next(f for f in files if f.name.startswith("ziondata-core-"))
    sqlite = next(f for f in files if f.name.startswith("nadlan-"))
    con = sqlite3.connect(f"file:{sqlite}?mode=ro", uri=True)
    ok = con.execute("PRAGMA integrity_check").fetchone()[0]
    deals = con.execute("SELECT count(*) FROM deals").fetchone()[0]
    con.close()
    if ok != "ok":
        raise SystemExit(f"sqlite integrity_check: {ok}")
    pg = "skipped (pg_restore not installed)"
    if shutil.which("pg_restore"):
        subprocess.run(["pg_restore", "--list", str(dump)], check=True,
                       stdout=subprocess.DEVNULL, timeout=300)
        pg = "ok"
    return {"dump": dump.name, "sqlite": sqlite.name, "deals": deals, "pg_restore": pg}

def cmd_drill_local(source=SOURCE_DIR):
    """Verify newest local pair is restorable. No gate/config/network."""
    result = verify_pair(newest_pair(source))
    print(f"drill-local ok: {result['dump']} + {result['sqlite']} "
          f"deals={result['deals']} pg_restore={result['pg_restore']}")
    return 0

def cmd_drill():
    if not GATE.exists():
        print("gate closed: drill skipped until setup complete")
        return 2
    cfg = load_config()
    keys = sorted(s3_list(cfg))
    if not keys:
        raise SystemExit("no objects in bucket")
    key = keys[-1]
    with tempfile.TemporaryDirectory() as td:
        enc, tar_path = Path(td) / "b.tar.age", Path(td) / "b.tar"
        s3_get(cfg, key, enc)
        subprocess.run(["age", "-d", "-i", str(IDENTITY), "-o", str(tar_path), str(enc)],
                       check=True, timeout=900)
        with tarfile.open(tar_path) as tar:
            names = tar.getnames()
            tar.extractall(td, filter="data")
        for side in Path(td).glob("*.sha256"):
            target = Path(td) / side.name[:-7]
            if target.exists() and side.read_text().split()[0] != hashlib.sha256(target.read_bytes()).hexdigest():
                raise SystemExit(f"drill sha256 mismatch: {target.name}")
        dump = next(Path(td).glob("ziondata-core-*.dump"))
        sqlite = next(Path(td).glob("nadlan-*.sqlite"))
        subprocess.run(["pg_restore", "--list", str(dump)], check=True,
                       stdout=subprocess.DEVNULL, timeout=300)
        con = sqlite3.connect(f"file:{sqlite}?mode=ro", uri=True)
        ok = con.execute("PRAGMA integrity_check").fetchone()[0]
        deals = con.execute("SELECT count(*) FROM deals").fetchone()[0]
        con.close()
        if ok != "ok":
            raise SystemExit(f"sqlite integrity_check: {ok}")
        print(f"drill ok: {key} members={names} deals={deals}")
    return 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["upload", "drill", "drill-local"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    try:
        return (cmd_upload(a.dry_run) if a.command == "upload"
                else cmd_drill_local() if a.command == "drill-local" else cmd_drill())
    except Exception as e:
        alert("backup-failed", f"R2 {a.command} failed: {type(e).__name__}: {e}")
        if a.command == "upload":
            hc_ping(False)
        print("FAILED:", e, file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())
