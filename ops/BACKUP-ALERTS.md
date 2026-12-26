# Off-PC backup + phone alerts — checked options (2026-12-26)

## What exists today
Daily local backup (`ziondata-backup.timer`, ~03:47 IST, 14-day retention)
to `D:\ziondata-backups\daily`: nadlan SQLite ~507 MB + core dump ~3 MB
≈ **510 MB/day, ~7 GB for 14 days** (measured 2026-12-26: daily folder
1,459 MB / 12 files). All on the same PC: disk death, theft or fire loses
everything. Alerts append to `~/run-logs/alerts.log`; no phone route yet.

## Off-PC backup options (prices checked 2026-12-26)
Keep it small: upload a **weekly** encrypted set (nadlan + core, ~510 MB)
plus keep 4 weekly + 3 monthly ≈ **3.6 GB stored**. Or daily × 14 ≈ 7 GB.
Either fits both free tiers below.

| | Cloudflare R2 | Backblaze B2 | AWS S3 |
|---|---|---|---|
| Free | 10 GB-mo, 1M writes, 10M reads /mo | first 10 GB, API calls free | none (12-mo trial only) |
| Storage after free | $0.015/GB-mo ($0.0185 from 2027) | $6.95/TB-mo (~$0.007/GB) | $0.023/GB-mo |
| Egress (restore) | free | free to 3× stored, then $0.01/GB | $0.09/GB after 100 GB |
| Cost at 3.6–7 GB | **$0/mo** | **$0/mo** | ~$0.10–0.20/mo |
| Cost at 50 GB | ~$0.60–0.75/mo | ~$0.28/mo | ~$1.15/mo + egress |
| Signup | existing Cloudflare account; R2 needs enabling + card on file | new account, no card for free tier | AWS account + card |

**Recommendation: R2.** Samuel already has Cloudflare (tunnels/DNS), egress
is free so restore drills cost nothing, and 10 GB free covers the set.
B2 is the fallback if adding a card to Cloudflare is unwanted.
Clinic data is **not** in this backup and must never share this bucket,
key or credentials (separate programme, separate decision).

### Design (implement after owner picks)
- Encrypt on the PC before upload: `age` (or restic, which also dedupes —
  nadlan SQLite changes little day to day, so restic could shrink uploads
  to a few MB). Bucket only ever holds ciphertext.
- Key custody: age private key generated on PC, mode 600, **plus a copy in
  Samuel's password manager** — without it, PC loss = unreadable backup.
  This is the one step only Samuel can do; do it before first upload.
- Upload-only credentials where the provider allows (R2 API token scoped
  to the one bucket); lifecycle rule deletes beyond retention server-side
  so a compromised PC cannot delete history quickly. Consider Object Lock.
- Restore drill (monthly, automated): download latest set to a scratch
  folder, decrypt, `pg_restore --list` + restore core into a throwaway DB
  and count boundaries/sites; SQLite `integrity_check` + deal count.
  Alert via ntfy on drill failure. A backup never restored is a hope.
- Nothing leaves the PC until Samuel approves the destination and the
  key-custody step is done.

## Phone alerts (implemented in this PR, free, no signup)
ntfy.sh public server: no account, 250 messages/day per IP, 12 h cache.
Topic is a long random secret generated on the PC
(`ops/install-alerts.sh`), stored mode 600, never in repo/chat/logs.
Anyone who learns the topic can read/post — alert text carries no secrets
or personal data, only site names and ages. Paid reserved topics start
~$5–6/mo if that ever matters; self-hosting removes it but a dead PC
cannot alert about itself, so hosted is the right default here.

Wired: health failure/restart/recovery, data-stale, and backup failure
all call `~/run-logs/alert-hook.sh` → ntfy with priority by event.

## External dead-man check (design; needs one free signup)
A dead PC cannot send its own alert. Add an outside watcher:
- **healthchecks.io** free plan (20 checks): PC pings a check URL every
  15 min from the health timer; if pings stop for >30 min, it alerts
  (email, or webhook → same ntfy topic). Also one daily check pinged by
  the backup job on success, so a silently dead backup timer alerts too.
- Alternative: UptimeRobot free (public URL checks every 5 min) — watches
  the sites through the tunnel, catches PC/tunnel death, no PC change.
- Recommendation: healthchecks.io (watches jobs, not just sites) once
  Samuel approves the free signup; ping URLs are secrets, stored like
  the ntfy topic. Until then, ntfy covers everything except total PC death.
