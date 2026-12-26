"""alert-ntfy.sh: sends to the topic from a private file, never prints it."""
import os
import stat
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "alert-ntfy.sh"


def run(tmp_path, event="failure", topic="ziondata-testsecret"):
    topic_file = tmp_path / "ntfy-topic"
    topic_file.write_text(topic + "\n")
    topic_file.chmod(0o600)
    seen = tmp_path / "curl-args"
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    curl = fakebin / "curl"
    curl.write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" > {seen}\n')
    curl.chmod(0o755)
    env = {**os.environ, "NTFY_TOPIC_FILE": str(topic_file),
           "PATH": f"{fakebin}:{os.environ['PATH']}"}
    r = subprocess.run([str(SCRIPT), event, "buses", "down 3 checks"],
                       input="{}", text=True, capture_output=True, env=env)
    return r, seen.read_text() if seen.exists() else ""


def test_failure_is_urgent_and_topic_only_in_url(tmp_path):
    r, args = run(tmp_path)
    assert r.returncode == 0
    assert "Priority: 5" in args and "down 3 checks" in args
    assert args.strip().endswith("https://ntfy.sh/ziondata-testsecret")
    assert "testsecret" not in r.stdout + r.stderr


def test_recovery_is_quiet(tmp_path):
    _, args = run(tmp_path, event="recovery")
    assert "Priority: 2" in args


def test_missing_topic_file_never_breaks_checker(tmp_path):
    env = {**os.environ, "NTFY_TOPIC_FILE": str(tmp_path / "nope")}
    r = subprocess.run([str(SCRIPT), "failure", "x", "y"], input="{}",
                       text=True, capture_output=True, env=env)
    assert r.returncode == 0 and "missing" in r.stderr
