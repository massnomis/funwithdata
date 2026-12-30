"""GovMap ops/docs/compliance contract (static, no network).

Pins the honesty rules a future edit must not quietly break: no
specific licence is claimed for the open layers (none is named in the
repo or on the page — only the official GovMap API documentation /
token-registration terms are linked, beside the citation), the domain
token is pending approval (never stated as approved or issued), and
the README runbook documents what /api/health and /api/status actually
mean, plus when a restart is and is not needed.
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = (ROOT / "index.html").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")
SERVER = (ROOT / "server.py").read_text(encoding="utf-8")


class ComplianceTest(unittest.TestCase):
    def test_terms_note_sits_beside_the_citation(self):
        # Citation (limit5) -> terms note -> status list, in that order.
        self.assertLess(INDEX.index('data-i18n="limit5"'),
                        INDEX.index('data-i18n="termsNote"'))
        self.assertLess(INDEX.index('data-i18n="termsNote"'),
                        INDEX.index('id="status-list"'))
        # The only terms route linked is the official API site already
        # referenced by the page and README.
        self.assertIn(
            '<a href="https://api.govmap.gov.il" target="_blank" '
            'rel="noopener" data-i18n="apiDocs">',
            INDEX,
        )

    def test_no_specific_licence_is_claimed_in_either_language(self):
        self.assertIn("no specific licence for the open layers is named",
                      INDEX)
        self.assertIn("לא נקוב כאן רישיון ספציפי לשכבות הפתוחות", INDEX)
        self.assertEqual(len(re.findall(r"\btermsNote:", INDEX)), 2)
        self.assertIn("no specific licence for the open layers is named",
                      README)
        # No invented licence names for the GovMap data.
        for invented in ("Creative Commons", "CC BY", "ODbL", "CC0"):
            self.assertNotIn(invented, INDEX)
            self.assertNotIn(invented, README)

    def test_token_is_pending_never_approved_or_issued(self):
        self.assertIn("pending approval", README)
        self.assertIn("no token has been issued", README)
        for claim in ("token approved", "approved token", "token issued"):
            self.assertNotIn(claim, README.lower())
            self.assertNotIn(claim, INDEX.lower())
        # The page still says pending in both languages.
        self.assertIn("which is still pending", INDEX)
        self.assertIn("שטרם הונפק", INDEX)
        self.assertIn('"state": "token_pending"', SERVER)


class RunbookTest(unittest.TestCase):
    def test_health_and_status_semantics_documented(self):
        # Health is process-only; status is the upstream probe document.
        self.assertIn("/api/health", README)
        self.assertIn("process is up", README)
        self.assertIn("does not probe", README)
        self.assertIn("/api/status", README)
        # Monitors must read `ok`, not the HTTP code.
        self.assertIn("HTTP 200 even when", README)
        self.assertIn("`ok` is true only when both", README)
        # checked_at (probe time) is not `at` (last all-live time).
        self.assertIn("`checked_at`", README)
        self.assertIn("last time both open services answered", README)
        self.assertIn("token_pending", README)
        self.assertIn("rate_limited", README)

    def test_api_section_documents_the_proxy_routes(self):
        api = README.split("\n## API\n", 1)[1].split("\n## ", 1)[0]
        for route in ("health", "layers", "status", "wms", "wfs", "search"):
            self.assertIn(f"/api/{route}", api)
        for text in ("max-age=60", "{error", "token_pending"):
            self.assertIn(text, api)

    def test_documented_numbers_match_server_constants(self):
        ttl = re.search(r"STATUS_TTL_S = ([\d.]+)", SERVER).group(1)
        stale = re.search(r"STATUS_STALE_AFTER_S = (\d+)", SERVER).group(1)
        self.assertEqual(float(ttl), 300.0)
        self.assertEqual(int(stale), 900)
        self.assertIn("cached for 5 minutes", README)
        self.assertIn("`stale_after_s` is 900", README)

    def test_deploy_restart_and_verify_runbook(self):
        self.assertIn("ops/deploy.sh govmap", README)
        self.assertNotIn("once the DNS/tunnel hostname exists", README)
        # Page-only change: no restart (index.html read per request),
        # but the 5-minute page cache applies.
        self.assertIn("no restart is needed", README)
        self.assertIn("max-age=300", README)
        # Server change: restart the unit.
        self.assertIn("ziondata-govmap.service", README)
        self.assertIn("restart", README.lower())
        # Verify like a visitor, not just a status code.
        self.assertIn("390", README)
        self.assertIn("עברית", README)


if __name__ == "__main__":
    unittest.main()
