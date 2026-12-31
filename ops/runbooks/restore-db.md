# Runbook: restore a database from backup

Daily local backups are written by `ops/ziondata-backup.sh` (timer:
`ziondata-backup.timer`) to `/mnt/d/ziondata-backups/daily/`:

- `ziondata-core-YYYYMMDD-HHMMSS.dump` (+ `.sha256`) — Postgres, custom format
- `nadlan-YYYYMMDD-HHMMSS.sqlite` (+ `.sha256`) — nadlan SQLite database

This is a same-PC backup: it protects against a bad deploy, a corrupt
file, or an accidental delete — not against losing the PC. Restoring
overwrites current data, so work slowly and keep the current copy.

## 0. Before touching anything

```bash
ls -lt /mnt/d/ziondata-backups/daily/ | head
tail -n 5 ~/run-logs/ziondata-backup.log     # when did the last good backup run?
```

Pick the newest backup from **before** the problem started. Verify it:

```bash
cd /mnt/d/ziondata-backups/daily
sha256sum -c nadlan-YYYYMMDD-HHMMSS.sqlite.sha256
sha256sum -c ziondata-core-YYYYMMDD-HHMMSS.dump.sha256
```

If a checksum fails, do not restore that file; try the previous set.

## 1. Restore the nadlan SQLite database

The database runs in WAL mode, so the current database is the
`nadlan.sqlite` file **plus** its `-wal` and `-shm` sidecars: copying
only the `.sqlite` file can lose the newest committed data, and leaving
the old `-wal` next to a restored file can make SQLite replay the old
database's journal into the restored one. Preserve and remove them as a
set, as below.

```bash
# Stop only the nadlan unit so nothing writes during the swap.
systemctl --user stop nadlan

# Keep the current database set, whatever state it is in: the .sqlite
# file and its -wal / -shm sidecars together, under one timestamp.
ts="$(date +%Y%m%d-%H%M%S)"
db=~/funwithdata/apps/nadlan_prices/data/nadlan.sqlite
cp -a "$db" "$db.before-restore-$ts"
[ -e "$db-wal" ] && cp -a "$db-wal" "$db.before-restore-$ts-wal"
[ -e "$db-shm" ] && cp -a "$db-shm" "$db.before-restore-$ts-shm"

# Remove the old sidecars before putting the backup in place, so the
# old journal can never be replayed into the restored file. (The copies
# above are the preserved set; these are the live paths.)
rm -f "$db-wal" "$db-shm"

# Put the backup in place (copy, never move: the backup set stays intact).
cp -a /mnt/d/ziondata-backups/daily/nadlan-YYYYMMDD-HHMMSS.sqlite "$db"
```

Now the integrity gate. Run this on its own and read the result before
starting anything:

```bash
python3 - <<'PYEOF'
import sqlite3, sys
from pathlib import Path
path = Path.home() / "funwithdata/apps/nadlan_prices/data/nadlan.sqlite"
con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
result = con.execute("PRAGMA integrity_check").fetchone()[0]
con.close()
print(result)
sys.exit(0 if result == "ok" else 1)
PYEOF
echo "integrity exit code: $?"
```

**STOP if the result is anything other than `ok`, or the exit code is
not 0. Do not start nadlan on a database that failed the integrity
check.** Put the preserved set back instead — the `.sqlite` copy and
its `-wal` / `-shm` copies together, removing any sidecars the failed
attempt created first — then try an older backup set, checksum and
integrity check first, before swapping anything:

```bash
# Only on integrity failure: restore the preserved set as a set.
rm -f "$db-wal" "$db-shm"
cp -a "$db.before-restore-$ts" "$db"
[ -e "$db.before-restore-$ts-wal" ] && cp -a "$db.before-restore-$ts-wal" "$db-wal"
[ -e "$db.before-restore-$ts-shm" ] && cp -a "$db.before-restore-$ts-shm" "$db-shm"
```

Only when the integrity check printed `ok` with exit code 0, start the
site and verify it:

```bash
systemctl --user start nadlan
sleep 5
curl -fsS http://127.0.0.1:8760/_stcore/health
curl -fsS https://nadlan.ziondata.link/_stcore/health
```

## 2. Restore the ziondata-core Postgres database

The database runs in Docker (compose project `ziondata-core`, service
`db`). Credentials live in that container's own environment — use them
inside the container, never print them or put them on a command line.

```bash
# Find the db container.
cid="$(docker ps -q --filter label=com.docker.compose.project=ziondata-core \
                     --filter label=com.docker.compose.service=db | head -n 1)"
echo "$cid"

# Confirm the dump is listable before restoring anything.
docker exec -i "$cid" pg_restore --list \
  < /mnt/d/ziondata-backups/daily/ziondata-core-YYYYMMDD-HHMMSS.dump > /dev/null \
  && echo "dump is readable"
```

Take a fresh dump of the current (broken) state first, so the restore is
reversible, then restore. Stop the app/collector containers that write to
the database while restoring; leave `db` running. The exact container
names are in the compose project — list them, stop only the writers:

```bash
docker ps --filter label=com.docker.compose.project=ziondata-core \
          --format '{{.Names}}  {{.Label "com.docker.compose.service"}}'
# docker stop <api-and-collector-container-names>

docker exec "$cid" sh -c 'exec pg_dump -Fc -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
  > /mnt/d/ziondata-backups/daily/ziondata-core-before-restore-$(date +%Y%m%d-%H%M%S).dump

docker exec -i "$cid" sh -c \
  'exec pg_restore --clean --if-exists --no-owner --exit-on-error --single-transaction -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
  < /mnt/d/ziondata-backups/daily/ziondata-core-YYYYMMDD-HHMMSS.dump
echo "pg_restore exit code: $?"
```

`pg_restore --clean` drops existing objects before recreating them.
`--exit-on-error` stops at the first real error instead of ploughing on
and leaving a half-restored database that looks finished, and
`--single-transaction` wraps the whole restore in one transaction, so
on any error nothing is committed and the database is left as it was
before the restore. **If the exit code is not 0, STOP: do not restart
the writer containers against a restore that did not complete.** Read
the first error, fix the cause (or pick the previous backup set), and
re-run the restore from the top. Only on exit code 0, restart the
writer containers you stopped and check the sites that depend on the
core data, locally and publicly ([README.md](README.md) table).

## 3. After any restore

- Open the affected public site(s) and confirm the data looks right and
  its freshness timestamp makes sense for the backup's age.
- Run one backup by hand to prove the backup path still works:
  `~/funwithdata/ops/ziondata-backup.sh` and check
  `tail ~/run-logs/ziondata-backup.log`.
- Keep the `.before-restore-*` set (`.sqlite` plus its `-wal` / `-shm`
  copies) until you are sure the restore is good, then delete the whole
  set deliberately.
- If the restore was needed because of a bad deploy, roll the code back
  too ([site-down.md](site-down.md) step 4) so code and data match.

## 4. Isolated drill (quarterly, proven 2026-12-31)

Restore into a throwaway PostGIS container, never production:
`docker run -d --name zd-drill-scratch --network none -e POSTGRES_PASSWORD=drillonly -e POSTGRES_DB=drill postgis/postgis:16-3.6`,
wait for the PostGIS init restart to settle (first pg_isready can precede
it; restoring then fails with "terminating connection due to administrator
command"), then pre-create roles `ziondata`, `ziondata_migrator`,
`ziondata_writer`, `ziondata_api` — the dump GRANTs to them and
`--exit-on-error` stops without them. Then
`pg_restore --no-owner --exit-on-error` the newest daily dump.
Proven 2026-12-31: exit 0 in ~3s, 30 public tables, row counts sane
(supermarket_prices 373,743; spatial_ref_sys 8,500 — the old
spatial_ref_sys COPY failure was restoring into a DB where PostGIS
already owned it; a fresh DB restores clean). Remove the scratch
container after. RTO target: core DB back within 1h of deciding;
RPO: 24h local daily, 7d off-PC weekly once R2 gate opens.
