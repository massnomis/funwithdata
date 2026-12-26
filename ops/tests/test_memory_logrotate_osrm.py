"""Memory-limit drop-ins, logrotate allowlist and the OSRM unit pin.

The install script is exercised with a stubbed systemctl (SYSTEMCTL_BIN)
and a temp unit dir, so nothing here touches a real systemd.
"""

import os
import re
import subprocess
from pathlib import Path

OPS = Path(__file__).resolve().parents[1]
DROPINS = OPS / "systemd-dropins"
INSTALL = OPS / "install-memory-limits.sh"

# Staged MemoryMax per unit, from measurements on 2026-12-26 (MiB).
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
    "ziondata-supermarket2.service": 768,
    "ziondata-supermarkets.service": 1280,
    "ziondata-tunnel.service": 128,
    "ziondata-osrm.service": 128,
}


def _mib(value: str) -> int:
    m = re.fullmatch(r"(\d+)([MG])", value)
    assert m, f"unexpected size {value!r}"
    return int(m.group(1)) * (1024 if m.group(2) == "G" else 1)


def _dropin_values(unit: str) -> dict:
    text = (DROPINS / f"{unit}.d" / "memory.conf").read_text()
    assert "[Service]" in text
    return dict(re.findall(r"^(MemoryHigh|MemoryMax)=(\S+)$", text, re.M))


def test_every_staged_unit_has_a_dropin_and_no_extras():
    found = {p.name.removesuffix(".d") for p in DROPINS.glob("*.service.d")}
    assert found == set(EXPECTED_MAX_MIB)
    for unit in found:
        assert (DROPINS / f"{unit}.d" / "memory.conf").is_file()


def test_memory_max_values_and_high_is_80_percent():
    for unit, max_mib in EXPECTED_MAX_MIB.items():
        values = _dropin_values(unit)
        assert _mib(values["MemoryMax"]) == max_mib, unit
        high = _mib(values["MemoryHigh"])
        assert abs(high - round(max_mib * 0.8)) <= 1, unit
        assert high < max_mib, unit


def _run_install(tmp_path, *args, fail_on=None, dropin_dir=None):
    """Run the installer with a stub systemctl that logs its arguments.

    fail_on: substring of the systemctl arguments that should exit 1
    (e.g. "cat" for an unknown unit, "daemon-reload", "restart").
    """
    calls = tmp_path / "systemctl-calls.log"
    stub = tmp_path / "systemctl-stub"
    stub.write_text(
        "#!/bin/sh\n"
        f'echo "$@" >> "{calls}"\n'
        f'case "$*" in *"{fail_on}"*) exit 1;; esac\n'
        if fail_on
        else f'#!/bin/sh\necho "$@" >> "{calls}"\n'
    )
    stub.chmod(0o755)
    env = {
        **os.environ,
        "SYSTEMD_USER_DIR": str(tmp_path / "units"),
        "SYSTEMCTL_BIN": str(stub),
    }
    if dropin_dir is not None:
        env["MEMORY_DROPIN_DIR"] = str(dropin_dir)
    proc = subprocess.run(
        ["bash", str(INSTALL), *args], capture_output=True, text=True, env=env
    )
    logged = calls.read_text().splitlines() if calls.exists() else []
    return proc, logged, tmp_path / "units"


def test_install_dry_run_by_default_changes_nothing(tmp_path):
    proc, logged, unit_dir = _run_install(tmp_path, "ziondata-hub.service")
    assert proc.returncode == 0, proc.stderr
    assert "dry-run" in proc.stdout
    # Only the read-only unit-exists check; nothing is changed.
    assert logged == ["--user cat ziondata-hub.service"]
    assert not unit_dir.exists()


def test_install_apply_copies_and_reloads_without_restart(tmp_path):
    proc, logged, unit_dir = _run_install(
        tmp_path, "--apply", "ziondata-hub.service"
    )
    assert proc.returncode == 0, proc.stderr
    dest = unit_dir / "ziondata-hub.service.d" / "memory.conf"
    assert dest.read_text() == (
        DROPINS / "ziondata-hub.service.d" / "memory.conf"
    ).read_text()
    assert logged == [
        "--user cat ziondata-hub.service",
        "--user daemon-reload",
    ]


def test_install_restart_only_with_flag(tmp_path):
    proc, logged, _ = _run_install(
        tmp_path, "--apply", "--restart", "nadlan.service"
    )
    assert proc.returncode == 0, proc.stderr
    assert logged == [
        "--user cat nadlan.service",
        "--user daemon-reload",
        "--user restart nadlan.service",
    ]


def test_install_keeps_previous_dropin_as_backup(tmp_path):
    dest_dir = tmp_path / "units" / "ziondata-hub.service.d"
    dest_dir.mkdir(parents=True)
    (dest_dir / "memory.conf").write_text("[Service]\nMemoryMax=64M\n")
    proc, _, _ = _run_install(tmp_path, "--apply", "ziondata-hub.service")
    assert proc.returncode == 0, proc.stderr
    assert (dest_dir / "memory.conf.bak").read_text().endswith("MemoryMax=64M\n")
    assert "MemoryMax=128M" in (dest_dir / "memory.conf").read_text()


def test_install_refuses_unknown_clinic_and_multiple_units(tmp_path):
    for args in [
        ("leahmass-dash.service",),
        ("ziondata-dash.service",),
        ("../ziondata-hub.service",),
        ("ziondata-hub.service", "ziondata-buses.service"),
        (),
    ]:
        proc, logged, unit_dir = _run_install(tmp_path, "--apply", *args)
        assert proc.returncode == 2, args
        assert logged == [], args
        assert not unit_dir.exists(), args


def test_install_restart_requires_apply(tmp_path):
    for args in [
        ("--restart", "ziondata-hub.service"),
        ("--apply", "--dry-run", "--restart", "ziondata-hub.service"),
    ]:
        proc, logged, unit_dir = _run_install(tmp_path, *args)
        assert proc.returncode == 2, args
        assert "--restart requires --apply" in proc.stderr
        assert logged == [], args
        assert not unit_dir.exists(), args


def test_install_refuses_unit_systemd_does_not_know(tmp_path):
    proc, logged, unit_dir = _run_install(
        tmp_path, "--apply", "ziondata-hub.service", fail_on="cat"
    )
    assert proc.returncode == 2
    assert "not a known user unit" in proc.stderr
    assert logged == ["--user cat ziondata-hub.service"]
    assert not unit_dir.exists()


def test_install_refuses_symlinked_dest_dir_and_file(tmp_path):
    # Symlinked destination directory: must not be followed.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    unit_dir = tmp_path / "units"
    unit_dir.mkdir()
    (unit_dir / "ziondata-hub.service.d").symlink_to(elsewhere)
    proc, logged, _ = _run_install(
        tmp_path, "--apply", "ziondata-hub.service"
    )
    assert proc.returncode == 2
    assert "is a symlink" in proc.stderr
    assert not (elsewhere / "memory.conf").exists()
    assert "--user daemon-reload" not in logged

    # Symlinked destination file: the link target must stay untouched.
    (unit_dir / "ziondata-hub.service.d").unlink()
    dest_dir = unit_dir / "ziondata-hub.service.d"
    dest_dir.mkdir()
    target = tmp_path / "target.conf"
    target.write_text("original\n")
    (dest_dir / "memory.conf").symlink_to(target)
    proc, logged, _ = _run_install(
        tmp_path, "--apply", "ziondata-hub.service"
    )
    assert proc.returncode == 2
    assert "is a symlink" in proc.stderr
    assert target.read_text() == "original\n"
    assert "--user daemon-reload" not in logged


def test_install_refuses_dest_that_is_a_directory(tmp_path):
    # cp onto a directory would copy into it and falsely report success.
    dest = tmp_path / "units" / "ziondata-hub.service.d" / "memory.conf"
    dest.mkdir(parents=True)
    proc, logged, _ = _run_install(
        tmp_path, "--apply", "ziondata-hub.service"
    )
    assert proc.returncode == 2
    assert "not a regular file" in proc.stderr
    assert list(dest.iterdir()) == []
    assert "--user daemon-reload" not in logged


def test_install_validates_only_memory_high_and_max(tmp_path):
    dropins = tmp_path / "dropins" / "ziondata-hub.service.d"
    dropins.mkdir(parents=True)
    bad = [
        "[Service]\nMemoryHigh=102M\nMemoryMax=128M\nExecStart=/bin/true\n",
        "[Service]\nMemoryMax=128M\n",  # missing MemoryHigh
        "[Service]\nMemoryHigh=102M\nMemoryHigh=103M\nMemoryMax=128M\n",
        "[Service]\nMemoryHigh=256M\nMemoryMax=128M\n",  # High above Max
        "[Service]\nMemoryHigh=lots\nMemoryMax=128M\n",
        "MemoryHigh=102M\nMemoryMax=128M\n",  # no [Service]
    ]
    for text in bad:
        (dropins / "memory.conf").write_text(text)
        proc, logged, unit_dir = _run_install(
            tmp_path, "--apply", "ziondata-hub.service",
            dropin_dir=tmp_path / "dropins",
        )
        assert proc.returncode == 2, text
        assert logged == [], text
        assert not unit_dir.exists(), text


def test_install_reports_partial_state_on_reload_failure(tmp_path):
    proc, logged, unit_dir = _run_install(
        tmp_path, "--apply", "ziondata-hub.service",
        fail_on="daemon-reload",
    )
    assert proc.returncode == 1
    assert "PARTIAL" in proc.stderr
    assert "daemon-reload FAILED" in proc.stderr
    # The drop-in really is on disk; the message must not claim success.
    dest = unit_dir / "ziondata-hub.service.d" / "memory.conf"
    assert dest.is_file()
    assert "installed and daemon-reloaded" not in proc.stdout
    assert logged[-1] == "--user daemon-reload"


def test_install_reports_partial_state_on_restart_failure(tmp_path):
    proc, logged, unit_dir = _run_install(
        tmp_path, "--apply", "--restart", "ziondata-hub.service",
        fail_on="restart",
    )
    assert proc.returncode == 1
    assert "PARTIAL" in proc.stderr
    assert "restarting ziondata-hub.service FAILED" in proc.stderr
    assert (unit_dir / "ziondata-hub.service.d" / "memory.conf").is_file()
    assert logged == [
        "--user cat ziondata-hub.service",
        "--user daemon-reload",
        "--user restart ziondata-hub.service",
    ]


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
    "supermarket2-api.log", "mapping.log", "planes.log", "nadlan.log",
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
