"""Fixture tests for ops/alert_dedup.py. No network, no live state."""

import hashlib
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import alert_dedup as ad  # noqa: E402

T0 = 1_800_000_000


def ev(status="firing", at=T0, severity="critical", service="ziondata-buses",
       check="health-endpoint", event_id=None):
    e = {"service": service, "check": check, "severity": severity,
         "status": status, "observed_at": at}
    if event_id is not None:
        e["event_id"] = event_id
    return e


class AlertDedupTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.state = os.path.join(self.dir.name, "state.json")

    def tearDown(self):
        self.dir.cleanup()

    def run_events(self, events, **kw):
        return ad.evaluate_events(events, self.state, **kw)

    def test_first_firing_sends_once_then_duplicates_suppressed(self):
        d = self.run_events([ev(at=T0), ev(at=T0 + 180), ev(at=T0 + 360)])
        self.assertEqual([x["action"] for x in d],
                         ["send", "suppress", "suppress"])
        self.assertEqual(d[0]["reason"], "first_firing")
        self.assertEqual(d[1]["reason"], "duplicate_within_cooldown")
        self.assertIsNotNone(d[0]["idempotency_key"])
        self.assertIsNone(d[1]["idempotency_key"])

    def test_reminder_after_cooldown_with_new_key(self):
        d = self.run_events([ev(at=T0), ev(at=T0 + 3599), ev(at=T0 + 3600)])
        self.assertEqual([x["action"] for x in d],
                         ["send", "suppress", "send"])
        self.assertEqual(d[2]["reason"], "reminder_after_cooldown")
        self.assertEqual(d[2]["escalations"], 1)
        self.assertNotEqual(d[0]["idempotency_key"], d[2]["idempotency_key"])
        self.assertEqual(d[2]["episode_age_s"], 3600)

    def test_severity_escalation_bypasses_cooldown(self):
        d = self.run_events([ev(at=T0, severity="warning"),
                             ev(at=T0 + 60, severity="critical"),
                             ev(at=T0 + 120, severity="warning")])
        self.assertEqual([x["action"] for x in d],
                         ["send", "send", "suppress"])
        self.assertEqual(d[1]["reason"], "severity_escalation")

    def test_resolved_sent_once_then_duplicate_and_unknown_suppressed(self):
        d = self.run_events([ev(at=T0), ev(status="resolved", at=T0 + 600),
                             ev(status="resolved", at=T0 + 700)])
        self.assertEqual([x["action"] for x in d],
                         ["send", "send", "suppress"])
        self.assertEqual(d[1]["reason"], "resolved")
        self.assertEqual(d[2]["reason"], "duplicate_resolved")
        d2 = self.run_events([ev(status="resolved", at=T0 + 800,
                                  service="ziondata-hub")])
        self.assertEqual(d2[0]["reason"], "unknown_resolved")
        self.assertEqual(d2[0]["action"], "suppress")

    def test_refire_within_flap_window_sends_and_counts_flap(self):
        d = self.run_events([ev(at=T0), ev(status="resolved", at=T0 + 300),
                             ev(at=T0 + 600)])
        self.assertEqual(d[2]["action"], "send")
        self.assertEqual(d[2]["reason"], "refire_flapping")
        self.assertEqual(d[2]["flap_count"], 1)

    def test_refire_after_flap_window_is_plain_first_firing(self):
        d = self.run_events([ev(at=T0), ev(status="resolved", at=T0 + 300),
                             ev(at=T0 + 300 + 901)])
        self.assertEqual(d[2]["reason"], "first_firing")
        self.assertEqual(d[2]["flap_count"], 0)

    def test_stale_event_suppressed_and_does_not_rewind_episode(self):
        d = self.run_events([ev(at=T0 + 1000), ev(at=T0),
                             ev(status="resolved", at=T0 + 500)])
        self.assertEqual([x["reason"] for x in d],
                         ["first_firing", "stale_event", "stale_event"])
        # Episode still open: a later duplicate is still a duplicate.
        d2 = self.run_events([ev(at=T0 + 1100)])
        self.assertEqual(d2[0]["reason"], "duplicate_within_cooldown")

    def test_replayed_event_id_suppressed_even_after_resolve(self):
        d = self.run_events([ev(at=T0, event_id="evt-1"),
                             ev(status="resolved", at=T0 + 300),
                             ev(at=T0 + 400, event_id="evt-1")])
        self.assertEqual([x["action"] for x in d],
                         ["send", "send", "suppress"])
        self.assertEqual(d[2]["reason"], "replay_event_id")

    def test_exactly_once_across_restarts_via_persisted_state(self):
        first = self.run_events([ev(at=T0)])
        # Simulate a checker restart: fresh process would reload this file.
        second = self.run_events([ev(at=T0 + 180)])
        self.assertEqual(first[0]["action"], "send")
        self.assertEqual(second[0]["action"], "suppress")

    def test_dry_run_writes_nothing(self):
        d = self.run_events([ev(at=T0)], dry_run=True)
        self.assertEqual(d[0]["action"], "send")
        self.assertFalse(os.path.exists(self.state))
        self.run_events([ev(at=T0)])
        with open(self.state, "rb") as fh:
            before = hashlib.sha256(fh.read()).hexdigest()
        d = self.run_events([ev(at=T0 + 7200)], dry_run=True)
        self.assertEqual(d[0]["reason"], "reminder_after_cooldown")
        with open(self.state, "rb") as fh:
            after = hashlib.sha256(fh.read()).hexdigest()
        self.assertEqual(before, after)

    def test_corrupt_state_fails_closed(self):
        with open(self.state, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        with self.assertRaises(ad.AlertStateError):
            self.run_events([ev(at=T0)])
        with open(self.state, "w", encoding="utf-8") as fh:
            json.dump({"version": 99, "episodes": {}, "tombstones": {},
                       "seen_event_ids": []}, fh)
        with self.assertRaises(ad.AlertStateError):
            self.run_events([ev(at=T0)])

    def test_invalid_event_rejected_before_any_persist(self):
        bad = ev(at=T0)
        bad["severity"] = "page-me-maybe"
        with self.assertRaises(ad.AlertEventError):
            self.run_events([ev(at=T0), bad])
        self.assertFalse(os.path.exists(self.state))

    def test_distinct_checks_are_distinct_episodes(self):
        d = self.run_events([ev(at=T0, check="health-endpoint"),
                             ev(at=T0, check="data-freshness")])
        self.assertEqual([x["action"] for x in d], ["send", "send"])
        self.assertNotEqual(d[0]["fingerprint"], d[1]["fingerprint"])

    def test_cli_dry_run_exit_zero_and_corrupt_state_exit_two(self):
        events_path = os.path.join(self.dir.name, "events.json")
        with open(events_path, "w", encoding="utf-8") as fh:
            json.dump([ev(at=T0)], fh)
        rc = ad.main(["--events", events_path, "--state", self.state,
                      "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertFalse(os.path.exists(self.state))
        with open(self.state, "w", encoding="utf-8") as fh:
            fh.write("garbage")
        rc = ad.main(["--events", events_path, "--state", self.state])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
