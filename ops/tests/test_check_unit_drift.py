"""Tests for ops/check_unit_drift.py — fixture dirs only, no systemd, no PC."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import check_unit_drift as guard

UNIT = """[Unit]
Description=example
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=exec
WorkingDirectory=%h/example
Environment=EXAMPLE_HOST=127.0.0.1 EXAMPLE_PORT=8830
EnvironmentFile=%h/.config/example.env
ExecStart=/usr/bin/python3 server.py
Restart=always

[Install]
WantedBy=default.target
"""


class DriftGuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.installed = root / "installed"
        self.repo = root / "repo" / "ops" / "systemd"
        self.installed.mkdir(parents=True)
        self.repo.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, directory, name, text=UNIT):
        (directory / name).write_text(text)

    def test_matching_unit_is_ok(self):
        self.put(self.installed, "ziondata-example.service")
        self.put(self.repo, "ziondata-example.service")
        problems, secrets, ok = guard.check(self.installed, [self.repo])
        self.assertEqual((problems, secrets, ok), ([], [], 1))

    def test_installed_missing_in_repo_fails(self):
        # The borsa case: installed + enabled, no repo copy.
        self.put(self.installed, "ziondata-borsa-internal.service")
        problems, secrets, ok = guard.check(self.installed, [self.repo])
        self.assertEqual(problems, ["MISSING-IN-REPO ziondata-borsa-internal.service"])
        self.assertEqual((secrets, ok), ([], 0))

    def test_differing_contents_fail(self):
        self.put(self.installed, "ziondata-example.service")
        self.put(self.repo, "ziondata-example.service", UNIT.replace("8830", "8831"))
        problems, _, _ = guard.check(self.installed, [self.repo])
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith("DIFFERS ziondata-example.service"))

    def test_repo_unit_not_installed_fails_unless_template_only(self):
        self.put(self.repo, "ziondata-example.service")
        self.put(self.repo, "ziondata-deps-audit.service")
        problems, _, _ = guard.check(self.installed, [self.repo])
        self.assertEqual(problems,
                         ["MISSING-INSTALLED ziondata-example.service (in repo, not installed)"])

    def test_secret_bearing_reported_by_name_only(self):
        bad = UNIT.replace("EnvironmentFile=%h/.config/example.env",
                           "Environment=EXAMPLE_TOKEN=hunter2-not-a-real-secret")
        self.put(self.installed, "ziondata-example.service", bad)
        self.put(self.repo, "ziondata-example.service", bad)
        problems, secrets, _ = guard.check(self.installed, [self.repo])
        self.assertEqual(secrets, ["ziondata-example.service"])
        self.assertNotIn("hunter2", " ".join(problems))

    def test_environment_file_reference_is_not_secret(self):
        self.assertFalse(guard.looks_secret(UNIT))

    def test_clinic_units_never_read(self):
        # Even secret-looking clinic content must not be read or reported.
        self.put(self.installed, "leahmass-example.service",
                 "Environment=EXAMPLE_TOKEN=hunter2-not-a-real-secret\n")
        problems, secrets, ok = guard.check(self.installed, [self.repo])
        self.assertEqual((problems, secrets, ok), ([], [], 0))

    def test_dropin_is_drift(self):
        self.put(self.installed, "ziondata-example.service")
        self.put(self.repo, "ziondata-example.service")
        dropin = self.installed / "ziondata-example.service.d"
        dropin.mkdir()
        (dropin / "override.conf").write_text("[Service]\nMemoryMax=1G\n")
        problems, _, _ = guard.check(self.installed, [self.repo])
        self.assertEqual(problems,
                         ["DROPIN ziondata-example.service/override.conf (fold into base unit)"])

    def test_repo_only_accepts_wellformed_and_rejects_malformed(self):
        self.put(self.repo, "ziondata-example.service")
        self.assertEqual(guard.check_repo_only(self.repo), ([], []))
        self.put(self.repo, "ziondata-broken.service", "[Unit]\nDescription=x\n")
        problems, _ = guard.check_repo_only(self.repo)
        self.assertTrue(any(p.startswith("MALFORMED ziondata-broken.service")
                            for p in problems))

    def test_discover_repo_dirs_finds_ops_and_apps(self):
        root = self.repo.parent.parent
        app_units = root / "apps" / "nadlan_prices" / "ops" / "systemd"
        app_units.mkdir(parents=True)
        self.assertEqual(guard.discover_repo_dirs(root),
                         [self.repo, app_units])
        self.assertEqual(guard.discover_repo_dirs(root / "nope"), [])

    def test_repo_root_scope_covers_other_checkout_units(self):
        # Import units owned by the core checkout must not read as
        # missing when both checkouts are in scope.
        root = self.repo.parent.parent
        core = Path(self.tmp.name) / "core"
        core_units = core / "ops" / "systemd"
        core_units.mkdir(parents=True)
        self.put(self.installed, "ziondata-supermarkets-import.service")
        self.put(core_units, "ziondata-supermarkets-import.service")
        narrow, _, _ = guard.check(self.installed, [self.repo])
        self.assertEqual(narrow,
                         ["MISSING-IN-REPO ziondata-supermarkets-import.service"])
        argv = ["--installed", str(self.installed),
                "--repo-root", str(root), "--repo-root", str(core)]
        self.assertEqual(guard.main(argv), 0)

    def test_duplicate_repo_unit_with_different_content_fails(self):
        other = Path(self.tmp.name) / "other" / "ops" / "systemd"
        other.mkdir(parents=True)
        self.put(self.installed, "ziondata-example.service")
        self.put(self.repo, "ziondata-example.service")
        self.put(other, "ziondata-example.service", UNIT.replace("8830", "8831"))
        problems, _, _ = guard.check(self.installed, [self.repo, other])
        self.assertTrue(any(p.startswith("DUPLICATE-REPO-UNIT")
                            for p in problems))

    def test_main_exit_codes(self):
        self.put(self.installed, "ziondata-borsa-internal.service")
        argv = ["--installed", str(self.installed), "--repo", str(self.repo)]
        self.assertEqual(guard.main(argv), 1)
        self.put(self.repo, "ziondata-borsa-internal.service")
        self.assertEqual(guard.main(argv), 0)


if __name__ == "__main__":
    unittest.main()
