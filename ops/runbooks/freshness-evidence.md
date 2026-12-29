# Freshness + health-cycle evidence capture

`ops/freshness_evidence.py` answers, from evidence rather than memory:
how old is each site's data right now, in plain words, and is the
health/freshness capture cycle keeping up with its 3-minute budget?

It is read-only: it fetches loopback URLs only (127.0.0.1 / localhost),
writes nothing unless `--output` is given, and restarts nothing.
A site is called **fresh** only when a usable data timestamp exists,
a per-site limit was supplied, and the age is within that limit.
Missing/unparseable/future timestamps, fetch failures, and missing
limits are all reported **unknown** — never fresh. Stale is named
STALE with the age and the limit.

## One-off capture on the PC

Create a site list with each site's local data document and a limit
taken from that site's real update cadence (example shape only —
set real limits before trusting a "fresh"):

```json
{"sites": [
  {"name": "nadlan2", "url": "http://127.0.0.1:8785/data/meta.json",
   "limit_hours": 24}
]}
```

```bash
cd ~/funwithdata
~/funwithdata/.venv/bin/python ops/freshness_evidence.py \
  --input /tmp/freshness-sites.json
```

Exit code 0 means every site fresh and the capture within the
180-second cycle budget; 1 means something stale/unknown or the
cycle over budget; 2 means bad input. Add `--json` for machine
output, `--output FILE` to keep the evidence, and
`--health-started-at` / `--health-finished-at` (ISO 8601, from the
health log) to time a real health run instead of the capture itself.

## Limits of this evidence

- It measures the local services on the PC, not what a visitor gets
  through the public tunnel.
- Data age is only as honest as the timestamp each site publishes;
  a site with no timestamp field reports unknown until it publishes
  one. That unknown is the finding, not a tool failure.
- Last verified live: not yet run on the PC.
