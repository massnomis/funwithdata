"""Memory caps and core switches folded into the base units (B7),
logrotate allowlist, the OSRM unit pin, and drift-check.sh behaviour.

Since B7 (2026-12-28) there are no systemd drop-ins: MemoryHigh/MemoryMax
and the ziondata-core SOURCE switches live in the unit files themselves,
and ops/drift-check.sh flags any drop-in that reappears.
"""

import os
import re
import subprocess
from pathlib import Path

OPS = Path(__file__).resolve().parents[1]
REPO = OPS.parent

# MemoryMax per unit, from measurements on 2026-12-26 (MiB).
EXPECTED_MAX_MIB = {
    "nadlan.service": 3072,
    "ziondata-buses.service": 768,
    "ziondata-busmap.service": 768,
    "ziondata-flights-api.service": 256,
    "ziondata-flights.service": 256,
    "ziondata-hub.service": 128,
    "ziondata-mapping-aliyah.service": 512,
    "ziondata-nadlan2.service": 256,
    "ziondata-planes.service": 256,
    "ziondata-govmap.service": 256,
    "ziondata-weather.service": 256,
    "ziondata-nachalot.service": 256,
    "ziondata-weather-streamlit.service": 512,
    "ziondata-supermarket2.service": 768,
    "ziondata-supermarkets.service": 1280,
    "ziondata-tunnel.service": 128,
    "ziondata-osrm.service": 128,
}


def _unit_text(unit: str) -> str:
    for d in (OPS / "systemd", REPO / "apps/nadlan_prices/ops/systemd"):
        f = d / unit
        if f.is_file():
            return f.read_text()
    raise AssertionError(f"no repo unit file for {unit}")


def _mib(value: str) -> int:
    m = re.fullmatch(r"(\d+)([MG])", value)
    assert m, f"unexpected size {value!r}"
    return int(m.group(1)) * (1024 if m.group(2) == "G" else 1)


def test_memory_caps_folded_into_base_units():
    for unit, max_mib in EXPECTED_MAX_MIB.items():
        values = dict(
            re.findall(r"^(MemoryHigh|MemoryMax)=(\S+)$", _unit_text(unit), re.M)
        )
        assert set(values) == {"MemoryHigh", "MemoryMax"}, unit
        assert _mib(values["MemoryMax"]) == max_mib, unit
        high = _mib(values["MemoryHigh"])
        assert abs(high - round(max_mib * 0.8)) <= 1, unit
        assert high < max_mib, unit


def test_no_dropins_or_installer_left_in_repo():
    assert not (OPS / "systemd-dropins").exists()
    assert not (OPS / "install-memory-limits.sh").exists()
    for unit in EXPECTED_MAX_MIB:
        assert "systemd-dropins" not in _unit_text(unit), unit


def test_core_switches_folded_into_base_units():
    # Installed values at B7 time: every switched unit serves core, with
    # the token only ever referenced via the private core.env file.
    expected = {
        "ziondata-supermarket2.service": [
            "Environment=ZIONDATA_TOWNS_SOURCE=core",
            "Environment=ZIONDATA_STORES_SOURCE=core",
            "Environment=ZIONDATA_CLIENT_CACHE_DIR=%h/.cache/ziondata-client",
        ],
        "ziondata-buses.service": ["Environment=ZIONDATA_BUSES_SOURCE=core"],
        # Bus Map flipped to core at B7 after a clean shadow compare.
        "ziondata-busmap.service": [
            "Environment=ZIONDATA_BUSES_SOURCE=core",
            "Environment=PYTHONPATH=%h/funwithdata",
        ],
        "ziondata-planes.service": [
            "Environment=ZIONDATA_AIRCRAFT_SOURCE=core",
            "Environment=ZIONDATA_AIRCRAFT_LIVE_MAX_AGE_S=600",
        ],
        "ziondata-flights.service": [
            "Environment=ZIONDATA_AIRCRAFT_SOURCE=core",
            "Environment=ZIONDATA_AIRCRAFT_LIVE_MAX_AGE_S=600",
        ],
        "ziondata-flights-api.service": [
            "Environment=ZIONDATA_AIRCRAFT_SOURCE=core",
            "Environment=ZIONDATA_AIRCRAFT_LIVE_MAX_AGE_S=600",
        ],
    }
    for unit, lines in expected.items():
        text = _unit_text(unit)
        for line in lines:
            assert line in text, (unit, line)
        assert text.count("EnvironmentFile=-%h/.config/funwithdata/core.env") == 1
        # No token value, and no TOKEN= pattern for the drift secret scan.
        assert not re.search(r"TOKEN\s*=", text), unit


def _run_drift(tmp_path, installed: dict, core_units: dict | None = None):
    unit_dir = tmp_path / "units"
    unit_dir.mkdir(parents=True, exist_ok=True)
    for name, text in installed.items():
        f = unit_dir / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    core = tmp_path / "core"
    (core / "ops/systemd").mkdir(parents=True, exist_ok=True)
    for name, text in (core_units or {}).items():
        (core / "ops/systemd" / name).write_text(text)
    env = {**os.environ, "UNIT_DIR": str(unit_dir), "CORE_REPO": str(core)}
    return subprocess.run(
        ["bash", str(OPS / "drift-check.sh"), str(REPO)],
        capture_output=True, text=True, env=env,
    )


def test_drift_check_clean_when_installed_matches_repo(tmp_path):
    installed = {}
    for d in (OPS / "systemd", REPO / "apps/nadlan_prices/ops/systemd"):
        for f in sorted(d.glob("ziondata-*")) + sorted(d.glob("nadlan*")):
            if f.name.startswith("ziondata-deps-audit"):
                continue  # template-only: deliberately not installed
            installed[f.name] = f.read_text()
    proc = _run_drift(tmp_path, installed)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "drift=0 secret_flag=0" in proc.stdout
    assert "TEMPLATE-ONLY ziondata-deps-audit.service" in proc.stdout


def test_drift_check_flags_dropin_and_secret_and_core_units(tmp_path):
    hub = _unit_text("ziondata-hub.service")
    proc = _run_drift(
        tmp_path,
        {
            "ziondata-hub.service": hub,
            "ziondata-hub.service.d/memory.conf": "[Service]\nMemoryMax=128M\n",
            "ziondata-supermarkets-import.service": (
                "[Service]\nExecStart=/usr/bin/docker compose run supermarkets-import\n"
            ),
        },
        core_units={
            "ziondata-supermarkets-import.service": (
                "[Service]\nExecStart=/usr/bin/docker compose run supermarkets-import\n"
            )
        },
    )
    assert "DROPIN ziondata-hub.service/memory.conf" in proc.stdout
    assert "MISSING-IN-REPO ziondata-supermarkets-import" not in proc.stdout
    assert proc.returncode == 1  # drift (drop-in + other units missing), no secret

    secret = _run_drift(
        tmp_path / "s",
        {"ziondata-hub.service": hub + "Environment=ZION_API_TOKEN=hunter2\n"},
    )
    assert secret.returncode == 2
    assert "SECRET-BEARING ziondata-hub.service" in secret.stdout
    assert "hunter2" not in secret.stdout


def test_readme_records_measurements_and_rollout_warnings():
    readme = (OPS / "README.md").read_text()
    # Measurement table: snapshot, understated peaks, older peaks, caps.
    for needle in [
        "2026-12-26 20:49 IST", "MemoryCurrent", "MemoryPeak",
        "understate", "1.92G", "0.90G", "0.28G",
        "489MiB", "af5d4a83", "2021-07-21", "6e654e0e",
    ]:
        assert needle in readme, needle
    for unit, max_mib in EXPECTED_MAX_MIB.items():
        assert f"`{unit.removesuffix('.service')}`" in readme, unit
    # Wholesale-copy staging, crash-loop and cgroup verification warnings.
    for needle in [
        "wholesale copy", "ziondata-osrm.service",
        "ziondata-logrotate.{service,timer}",
        "Crash-loop", "StartLimitBurst", "reset-failed",
        "memory.max", "memory.high", "ControlGroup", "not delegated",
    ]:
        assert needle in readme, needle


EXPECTED_LOGS = {
    "hub.log", "buses.log", "bus-map.log", "supermarkets.log",
    "supermarket2-api.log", "mapping.log", "planes.log", "govmap.log", "nadlan.log",
    "weather.log", "weather-streamlit.log", "nachalot.log",
    "nadlan2.log", "nadlan-health.log", "nadlan-refresh.log", "flights.log",
    "flights-api.log", "tunnel-funwithdata.log", "ziondata-health.log",
    "ziondata-freshness.log", "ziondata-backup.log", "alerts.log",
    "alert-hook.log",
}


def test_logrotate_is_an_explicit_allowlist_with_staged_policy():
    text = (OPS / "logrotate" / "ziondata-run-logs.conf").read_text()
    paths = re.findall(r"^(/home/USER/run-logs/\S+)$", text, re.M)
    assert {Path(p).name for p in paths} == EXPECTED_LOGS
    assert len(paths) == len(EXPECTED_LOGS)
    body = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    assert "*" not in body  # no globs: nothing unlisted is ever rotated
    assert "leahmass" not in body and "clinic" not in body
    for directive in [
        "daily", "rotate 14", "maxsize 10M", "compress", "delaycompress",
        "copytruncate", "missingok", "notifempty", "dateext",
    ]:
        assert re.search(rf"^\s*{re.escape(directive)}\s*$", text, re.M), directive


def test_logrotate_timer_runs_daily_as_user_unit():
    service = (OPS / "systemd" / "ziondata-logrotate.service").read_text()
    timer = (OPS / "systemd" / "ziondata-logrotate.timer").read_text()
    assert "logrotate --state %h/.local/state/ziondata/logrotate.state" in service
    assert "%h/.config/ziondata/ziondata-run-logs.conf" in service
    assert "Type=oneshot" in service
    # Placeholder guard: fail visibly if the installed config is missing
    # or still has the repo copy's /home/USER paths.
    guard = next(
        line for line in service.splitlines()
        if line.startswith("ExecStartPre=") and "/home/USER" in line
    )
    assert "test -f %h/.config/ziondata/ziondata-run-logs.conf" in guard
    assert service.index(guard) < service.index("ExecStart=/usr/sbin/logrotate")
    assert re.search(r"^OnCalendar=.*Asia/Jerusalem$", timer, re.M)
    assert "Persistent=true" in timer
    assert "WantedBy=timers.target" in timer


def test_osrm_image_pinned_and_container_capped():
    text = (OPS / "systemd" / "ziondata-osrm.service").read_text()
    exec_start = next(
        line for line in text.splitlines() if line.startswith("ExecStart=")
    )
    assert (
        "osrm/osrm-backend@sha256:"
        "af5d4a83fb90086a43b1ae2ca22872e6768766ad5fcbb07a29ff90ec644ee409"
    ) in exec_start
    assert ":latest" not in exec_start
    for flag in [
        "--rm", "--memory=1g", "--memory-swap=1g",
        "--log-opt max-size=10m", "--log-opt max-file=3",
    ]:
        assert flag in exec_start, flag
    # No Docker restart policy (conflicts with --rm); systemd supervises.
    assert "--restart" not in exec_start
    assert re.search(r"^Restart=on-failure$", text, re.M)
