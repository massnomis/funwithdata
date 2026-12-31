# Backup verify (monthly restore drill, step 1)

Read-only check that the newest backups are intact. It never writes,
deletes or restores anything, and never touches a live database.

    python3 ops/backup_verify.py            # default root /mnt/d/ziondata-backups/daily
    python3 ops/backup_verify.py --json     # machine-readable

Exit 0 means: newest `ziondata-core-*.dump` and `nadlan-*.sqlite` exist,
are non-empty, match their `.sha256` sidecars, the dump is a pg_dump
custom-format archive (PGDMP magic), the SQLite copy passes
`PRAGMA integrity_check` read-only, and neither is older than 48h
(`--max-age-hours 0` disables the age gate).

Record the date of each run here after a real run: last verified: 2026-12-31 (ok, core+nadlan age 8.5h).

Limits, stated plainly: this proves the files on this PC are intact. It
does not prove a full restore works, and it is not an off-PC copy. The
full drill (restore dump into a scratch Postgres, open the SQLite copy)
and the off-PC copy remain separate steps.
