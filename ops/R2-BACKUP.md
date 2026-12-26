# Off-PC backup: Cloudflare R2 (ziondata only)

Weekly, the newest daily backup pair (core dump + nadlan SQLite, ~510 MB)
is tarred, age-encrypted on the PC, and uploaded to R2 bucket
`ziondata-backups`. The bucket holds ciphertext only. Retention in-script:
4 weekly + 3 monthly (~3.6 GB, inside R2's 10 GB free tier; restore
downloads are free). Monthly drill downloads the newest object, decrypts,
runs `pg_restore --list` and SQLite `integrity_check`, alerts via ntfy hook
on failure. Clinic data never enters this bucket or key — separate bucket
(`leahmass-backups`) and separate custody.

## Safety gates
- Upload refuses to run until `~/.config/ziondata/r2-upload-enabled` exists.
  Samuel creates it only after copying `~/.config/ziondata/age-identity.txt`
  (private key, mode 600) into his password manager. PC loss without that
  copy = unreadable backup, so the copy comes first.
- Config `~/.config/ziondata/r2-backup.env` mode 600, token scoped to this
  bucket only (Object Read & Write). Secrets never in repo/chat/logs.
- Stale source (>48h) refuses upload. Failures ping ntfy + healthchecks /fail.

## Samuel setup steps (once)
1. Cloudflare dashboard -> R2: confirm enabled (already on, 2026-12-26;
   card on file for overage). Create bucket `ziondata-backups`.
2. R2 -> Manage API tokens -> Create token: Object Read & Write, scoped to
   bucket `ziondata-backups` only. Put Access Key ID + Secret + endpoint
   `https://<account-id>.r2.cloudflarestorage.com` into
   `~/.config/ziondata/r2-backup.env` on the PC (template written by
   install script). Never paste the secret in chat.
3. healthchecks.io free account: create check "ziondata-r2-backup"
   (period 7 days, grace 1 day); save its ping URL to
   `~/.config/ziondata/healthchecks-r2-url` (mode 600).
4. Copy age private key to password manager, then
   `touch ~/.config/ziondata/r2-upload-enabled`.
5. First run by hand: `python3 ops/r2_backup.py upload`, then
   `python3 ops/r2_backup.py drill`. Timers take over after that
   (Sun 04:45 upload, 1st 05:30 drill).

## Restore (real disaster)
Download object, `age -d -i age-identity.txt`, untar, restore core dump
with pg_restore into a fresh Postgres (superuser bootstrap for PostGIS),
nadlan SQLite back in place. Drill proves this monthly.
