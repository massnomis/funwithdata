#!/usr/bin/env python3
"""Fixture tests for ops/perf_measure.py parsing / budget verdicts.

No network. Run: python3 ops/tests/test_perf_measure.py (or pytest)."""
import json, sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from perf_measure import (parse_sites, budget_for, verdict, parse_headers,
                     cache_evidence, summarise, table, MAX_SAMPLES)

OPS = {"detail": {"sites": [
    {"name": "hub", "tier": "canonical", "public_url": "https://ziondata.link",
     "local_latency_ms": 99, "public_latency_ms": 904},
    {"name": "core", "tier": "internal", "local_latency_ms": 15},
    {"name": "bus", "tier": "legacy", "public_url": "https://bus.ziondata.link",
     "local_latency_ms": 95, "public_latency_ms": 970},
]}}


class TestParse(unittest.TestCase):
    def test_public_only(self):
        names = [s["name"] for s in parse_sites(OPS)]
        self.assertEqual(names, ["hub", "bus"])  # internal core excluded

    def test_structured_wrapper(self):
        self.assertEqual(len(parse_sites({"structuredContent": OPS})), 2)

    def test_mcp_text_wrapper(self):
        wrapped = {"content": [{"type": "text", "text": json.dumps(OPS)}]}
        self.assertEqual(len(parse_sites(wrapped)), 2)

    def test_headers(self):
        raw = (b"HTTP/1.1 200 OK\r\nCache-Control: public, max-age=120\r\n"
               b"Content-Encoding: br\r\nCF-Cache-Status: HIT\r\nAge: 42\r\n"
               b"ETag: \"abc\"\r\nServer: cloudflare\r\n")
        status, h = parse_headers(raw)
        self.assertEqual(status, 200)
        ev = cache_evidence(h)
        self.assertTrue(ev["cacheable"])
        self.assertEqual(ev["content_encoding"], "br")
        self.assertEqual(ev["cf_cache_status"], "HIT")
        self.assertTrue(ev["etag_present"])

    def test_no_store_not_cacheable(self):
        ev = cache_evidence({"cache-control": "no-store"})
        self.assertFalse(ev["cacheable"])
        self.assertIsNone(ev["content_encoding"])


class TestBudget(unittest.TestCase):
    def test_hub_tightest(self):
        self.assertLess(budget_for({"name": "hub", "tier": "canonical"})["ttfb_ms"],
                        budget_for({"name": "bus2", "tier": "canonical"})["ttfb_ms"])

    def test_verdicts(self):
        hub = {"name": "hub", "tier": "canonical"}      # 400/800
        self.assertEqual(verdict(hub, 300, 700), "pass")
        self.assertEqual(verdict(hub, 500, 700), "warn")   # 1.25x ttfb
        self.assertEqual(verdict(hub, 900, 700), "fail")   # 2.25x ttfb
        self.assertEqual(verdict(hub, None, None), "no-data")

    def test_sample_cap(self):
        self.assertEqual(MAX_SAMPLES, 3)


class TestSummarise(unittest.TestCase):
    def test_median_and_table(self):
        site = OPS["detail"]["sites"][0]
        mk = lambda ttfb, total: {"status": 200, "dns_ms": 5, "connect_ms": 10,
                                  "tls_ms": 20, "ttfb_ms": ttfb, "total_ms": total,
                                  "body_bytes": 2048, "content_encoding": "gzip",
                                  "cf_cache_status": "HIT",
                                  "cache_control": "public, max-age=120"}
        r = summarise(site, [mk(100, 300), mk(900, 1500), mk(200, 500)])
        self.assertEqual(r["median"]["ttfb_ms"], 200)   # median kills outlier
        self.assertEqual(r["median"]["total_ms"], 500)
        self.assertEqual(r["verdict"], "pass")
        self.assertIn("| hub |", table([r]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
