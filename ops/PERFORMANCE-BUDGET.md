# Performance latency budget — ziondata public path (2026-12-29)

Staged analysis only. Nothing shipped, no DNS/Cloudflare/tunnel change,
no unit restarted. Hardware (ethernet/UPS) already decided by Samuel —
not re-recommended here; everything below is software/config only.

## Budget (cold connection, public path, homepage shell)

| surface | TTFB budget | total budget | why |
|---|---|---|---|
| hub (ziondata.link) | 400 ms | 800 ms | static shell; should be edge-cacheable, tightest bar |
| canonical apps (bus2, supermarket2, nadlan2, flights, mappingaliya, other) | 600 ms | 1,200 ms | visitor-facing; shell + first paint must feel instant on a phone |
| legacy apps (bus, supermarkets, nadlan, planes) | 600 ms | 1,200 ms | same bar, lower fix priority than canonical |
| internal (core, flights-api, osrm) | 200 ms | 400 ms | loopback/tailnet only; not measured from outside |

Verdict rule (in `ops/perf_measure.py`): pass ≤ budget, warn ≤ 1.5×, fail > 1.5×,
judged on the worse of TTFB/total medians. Budgets are for the HTML shell
response, not full app interactivity (Streamlit websocket/data load is a
separate, larger budget that needs browser measurement).

## Current vs budget — evidence in hand

### A. Ops summary 2026-12-29 08:42 IST (single sample per site, method = health rollup)

Public latency (presumed total) vs local latency, from
the 2026-12-29 08:42 IST ops summary:

| site | tier | local ms | public ms | vs total budget |
|---|---|---|---|---|
| hub | canonical | 99 | 904 | warn (budget 800) |
| bus2 | canonical | 102 | 924 | pass |
| bus | legacy | 95 | 970 | pass |
| supermarket2 | canonical | 97 | 920 | pass |
| supermarkets | legacy | 104 | 1,347 | warn |
| nadlan2 | canonical | 100 | 860 | pass |
| nadlan | legacy | 86 | 916 | pass |
| flights | canonical | 90 | 861 | pass |
| planes | legacy | 1 | 911 | pass |
| mappingaliya | canonical | 2 | 841 | pass |
| other | canonical | 3 | 904 | pass |

Reading: local origin answers in 1–104 ms; the public path adds a fairly
uniform ~800–900 ms regardless of app. That uniformity points at the
shared path (tunnel + home uplink + TLS to edge), not per-app code.
Single-sample numbers — treat as indicative, not a trend.

### B. Fresh detailed run 2026-12-29 07:36–07:46 UTC

3 sequential cold-connection GET / per site from this cloud VM.
**10 of 11 sites timed out at the TLS handshake from this VM** and the
run's approval timed out; per instructions the network part was not
retried. This is **not** evidence those sites are down (08:42 rollup:
14/14 up, all public 200) — most likely an egress/approval gate in this
sandbox. A full re-run needs Samuel's approval; running
`ops/perf_measure.py` from the PC is preferred for the baseline.

The one site that answered, nadlan2, 3/3 × 200, medians (small-sample):

| phase | median ms |
|---|---|
| DNS | 3.0 |
| TCP connect | 4.9 |
| TLS handshake | 429.8 |
| TTFB after TLS | 578.3 |
| **total** | **1,085.1** (budget 1,200 → pass, thin margin) |

Body: 2,360 bytes shell. `Content-Encoding: br` (compression on),
`Server: cloudflare`, `CF-Cache-Status: EXPIRED / EXPIRED / REVALIDATED`,
**no `Cache-Control` header, no `Age`, no `ETag`** from origin.

Reading: even a 2.4 KB shell spends ~430 ms in TLS and ~580 ms waiting
for first byte after that. Compression and payload are not the problem;
connection setup + origin/edge revalidation on the shared path are.
Note this VM's vantage point inflates TLS vs an Israeli phone — do not
quote 430 ms as visitor experience; the shape (setup ≫ payload) is the
signal.

## Software-only fixes, ranked

1. **Origin cache headers on static shells** (evidence: nadlan2 sends no
   `Cache-Control`/`ETag`; edge status EXPIRED/REVALIDATED means the edge
   revalidates with origin through the tunnel instead of serving fresh).
   Set `Cache-Control: public, max-age=120, stale-while-revalidate=600`
   + `ETag` on HTML shells (aligns with the existing 120 s edge rule for
   canonical hosts; extends the same treatment deliberately, per host,
   with Samuel approval since it touches Cloudflare-adjacent behaviour).
   Expected: repeat/edge-hit TTFB drops to edge-local; tunnel only sees
   revalidations. Never apply to `/api/` or freshness-bearing JSON.
2. **Budget check inside the existing health rollup** (no new service):
   record public TTFB/total per site each run (already records public
   latency), compare to the table above, alert only on 2 consecutive
   warn/fail runs to avoid single-sample paging. This turns the budget
   from a document into a guardrail, measured from the PC vantage point
   that already works.
3. **Connection reuse on the visitor path**: verify HTTP/2 (and HTTP/3)
   is actually negotiated browser↔edge for all hosts and that shells
   carry `preconnect` hints for their own API origin; each avoided
   TLS handshake is worth more than any payload trim at these sizes.
   Verification needs a browser capture — not done here.
4. **Shell weight discipline**: nadlan2's 2.4 KB br shell is the model;
   audit canonical shells for inline JS/CSS creep and keep first paint
   server-rendered text (already the fix-wave direction). Payload is
   currently not the bottleneck — this is prevention, ranked accordingly.
5. **Stale-while-revalidate for labelled-freshness API GETs** (only where
   the response already carries honest as-of/freshness metadata): short
   `s-maxage` + SWR at edge so a slow origin poll never blocks a visitor,
   with the freshness label doing the honesty work. Per-endpoint decision,
   Samuel approval; never for live bus positions without the age label.

Explicitly not proposed: ethernet/UPS (decided), new CDN/service/spending,
caching live data without freshness labels.
