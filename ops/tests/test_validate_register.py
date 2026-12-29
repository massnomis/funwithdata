#!/usr/bin/env python3
"""Tests for ops/validate_register.py.

Run: python3 ops/tests/test_validate_register.py (or pytest)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from validate_register import validate_register, validate_thresholds  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
HEADER = ("| Source | Collected what | Cadence | Redistribution surface "
          "| Attribution | Licence status | Evidence |\n"
          "|---|---|---|---|---|---|---|\n")
GOOD_ROW = "| X | things | daily | site | meta.source | unverified — not seen | DO row |\n"


class RegisterTests(unittest.TestCase):
    def test_real_register_valid(self):
        self.assertEqual(validate_register((HERE / "DATA-SOURCES.md").read_text()), [])

    def test_good_minimal_register(self):
        self.assertEqual(validate_register(HEADER + GOOD_ROW), [])

    def test_blank_licence_cell_fails(self):
        bad = HEADER + "| X | things | daily | site | credit |  | DO row |\n"
        self.assertTrue(any("blank Licence" in e for e in validate_register(bad)))

    def test_blank_any_cell_fails(self):
        bad = HEADER + "| X |  | daily | site | credit | blocked — held | DO |\n"
        self.assertTrue(any("blank Collected" in e for e in validate_register(bad)))

    def test_licence_status_must_be_known_word(self):
        bad = HEADER + GOOD_ROW.replace("unverified — not seen", "probably fine")
        self.assertTrue(any("licence status" in e for e in validate_register(bad)))

    def test_verified_and_blocked_accepted(self):
        rows = (GOOD_ROW.replace("unverified — not seen", "verified — ODbL in doc")
                + GOOD_ROW.replace("| X |", "| Y |")
                          .replace("unverified — not seen", "blocked — held"))
        self.assertEqual(validate_register(HEADER + rows), [])

    def test_duplicate_source_fails(self):
        self.assertTrue(any("duplicate" in e
                            for e in validate_register(HEADER + GOOD_ROW + GOOD_ROW)))

    def test_missing_table_fails(self):
        self.assertTrue(validate_register("# no table\n"))


class ThresholdTests(unittest.TestCase):
    def test_real_ops_doc_valid(self):
        self.assertEqual(validate_thresholds((HERE / "OPS-EXPLAINED.md").read_text()), [])

    def test_row_without_citation_fails(self):
        text = ("| Site / surface | Stale after | Judged on | Citation |\n"
                "|---|---|---|---|\n| buses | 10 min | newest | somewhere |\n")
        self.assertTrue(any("file:line" in e for e in validate_thresholds(text)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
