#!/usr/bin/env python3
"""Gentle public-path latency measurement for Samuel's ziondata sites.

Stdlib only. Sequential GET / per site, hard cap 3 samples/site.
Times DNS / TCP connect / TLS / TTFB / total separately (fresh connection
each sample, so numbers are cold-connection, not keep-alive reuse).
Captures Cache-Control / Content-Encoding / cf-cache-status / Age / ETag
presence as cache+compression evidence. No auth, no API paths.
"""
import argparse, json, socket, ssl, statistics, sys, time
from datetime import datetime, timezone
from urllib.parse import urlparse

MAX_SAMPLES = 3
MAX_BODY = 5_000_000

# Latency budgets (ms), cold connection, public path.
# See ops/PERFORMANCE-BUDGET.md.
# hub: static shell, should be edge-cacheable -> tightest.
# canonical: visitor-facing apps. legacy: same bar, lower priority to fix.
BUDGETS = {
    "hub":       {"ttfb_ms": 400, "total_ms": 800},
    "canonical": {"ttfb_ms": 600, "total_ms": 1200},
    "legacy":    {"ttfb_ms": 600, "total_ms": 1200},
    "internal":  {"ttfb_ms": 200, "total_ms": 400},
}


def parse_sites(ops):
    """Extract public sites from ops-summary JSON (tolerates wrappers)."""
    if isinstance(ops, dict) and "structuredContent" in ops:
        ops = ops["structuredContent"]
    if isinstance(ops, dict) and "content" in ops:  # MCP text wrapper
        ops = json.loads(ops["content"][0]["text"])
    sites = ops["detail"]["sites"]
    return [s for s in sites if s.get("public_url")]


def budget_for(site):
    if site["name"] in BUDGETS:
        return BUDGETS[site["name"]]
    return BUDGETS.get(site.get("tier", "canonical"), BUDGETS["canonical"])


def verdict(site, median_ttfb, median_total):
    """pass / warn (within 1.5x) / fail against budget. None-safe."""
    if median_ttfb is None or median_total is None:
        return "no-data"
    b = budget_for(site)
    ratio = max(median_ttfb / b["ttfb_ms"], median_total / b["total_ms"])
    if ratio <= 1.0:
        return "pass"
    if ratio <= 1.5:
        return "warn"
    return "fail"


def parse_headers(raw):
    """Parse an HTTP response head (bytes) -> (status, {lower-name: value})."""
    text = raw.decode("iso-8859-1", "replace")
    lines = text.split("\r\n")
    status = int(lines[0].split()[1]) if len(lines[0].split()) > 1 else None
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status, headers


def cache_evidence(headers):
    cc = headers.get("cache-control", "")
    return {
        "cache_control": cc or None,
        "cacheable": bool(cc) and "no-store" not in cc and "no-cache" not in cc
                     and "private" not in cc,
        "content_encoding": headers.get("content-encoding"),
        "cf_cache_status": headers.get("cf-cache-status"),
        "age": headers.get("age"),
        "etag_present": "etag" in headers,
        "server": headers.get("server"),
        "content_type": headers.get("content-type"),
    }


def measure_once(url, timeout=20):
    u = urlparse(url)
    host, port = u.hostname, u.port or 443
    path = u.path or "/"
    t0 = time.perf_counter()
    infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    t_dns = time.perf_counter()
    sock = socket.create_connection(infos[0][4], timeout=timeout)
    t_conn = time.perf_counter()
    ctx = ssl.create_default_context()
    ssock = ctx.wrap_socket(sock, server_hostname=host)
    t_tls = time.perf_counter()
    req = (f"GET {path} HTTP/1.1\r\nHost: {host}\r\n"
           "User-Agent: ziondata-perf-measure/1.0 (owner ops check)\r\n"
           "Accept: text/html\r\nAccept-Encoding: gzip, br\r\n"
           "Connection: close\r\n\r\n")
    ssock.sendall(req.encode())
    buf = b""
    t_first = None
    while b"\r\n\r\n" not in buf:
        chunk = ssock.recv(65536)
        if not chunk:
            break
        if t_first is None:
            t_first = time.perf_counter()
        buf += chunk
    head, _, body = buf.partition(b"\r\n\r\n")
    status, headers = parse_headers(head)
    truncated = False
    # Chunked or content-length: just drain to close, capped.
    while len(body) < MAX_BODY:
        chunk = ssock.recv(65536)
        if not chunk:
            break
        body += chunk
    else:
        truncated = True
    t_end = time.perf_counter()
    ssock.close()
    ms = lambda a, b: round((a - b) * 1000, 1)
    return {
        "status": status,
        "dns_ms": ms(t_dns, t0),
        "connect_ms": ms(t_conn, t_dns),
        "tls_ms": ms(t_tls, t_conn),
        "ttfb_ms": ms(t_first, t_tls) if t_first else None,
        "total_ms": ms(t_end, t0),
        "body_bytes": len(body),
        "body_truncated": truncated,
        **cache_evidence(headers),
    }


def summarise(site, samples):
    ok = [s for s in samples if s.get("status")]
    med = lambda k: round(statistics.median([s[k] for s in ok]), 1) if ok else None
    m_ttfb, m_total = med("ttfb_ms"), med("total_ms")
    return {
        "name": site["name"], "tier": site.get("tier"),
        "url": site["public_url"],
        "local_latency_ms_0842": site.get("local_latency_ms"),
        "public_latency_ms_0842": site.get("public_latency_ms"),
        "samples": samples,
        "median": {"dns_ms": med("dns_ms"), "connect_ms": med("connect_ms"),
                   "tls_ms": med("tls_ms"), "ttfb_ms": m_ttfb,
                   "total_ms": m_total},
        "budget": budget_for(site),
        "verdict": verdict(site, m_ttfb, m_total),
    }


def table(results):
    rows = ["| site | tier | status | dns | conn | tls | ttfb | total | body KB | enc | cf-cache | cache-control | verdict |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        s = r["samples"][-1] if r["samples"] else {}
        m = r["median"]
        rows.append(
            f"| {r['name']} | {r['tier']} | {s.get('status')} | {m['dns_ms']} | "
            f"{m['connect_ms']} | {m['tls_ms']} | {m['ttfb_ms']} | {m['total_ms']} | "
            f"{round(s.get('body_bytes',0)/1024)} | {s.get('content_encoding')} | "
            f"{s.get('cf_cache_status')} | {s.get('cache_control')} | {r['verdict']} |")
    return "\n".join(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", required=True)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if not 1 <= args.samples <= MAX_SAMPLES:
        ap.error(f"samples must be 1..{MAX_SAMPLES} (gentle-check cap)")
    with open(args.ops) as f:
        sites = parse_sites(json.load(f))
    results = []
    for site in sites:  # sequential, one site at a time
        samples = []
        for _ in range(args.samples):
            try:
                samples.append(measure_once(site["public_url"]))
            except Exception as e:  # record, never crash the run
                samples.append({"status": None, "error": f"{type(e).__name__}: {e}"})
        results.append(summarise(site, samples))
        print(f"{site['name']}: {results[-1]['median']} {results[-1]['verdict']}",
              flush=True)
    doc = {
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "method": f"{args.samples} sequential cold-connection GET / per site, "
                  "fresh DNS+TCP+TLS each sample; small-sample, one run only",
        "source_sites": args.ops,
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=2)
    print("\n" + table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
