#!/usr/bin/env python3
"""check_unit_drift.py — installed ziondata units must exist in the repo.

Python twin of ops/drift-check.sh for CI / fixture testing (stdlib only,
no systemd calls). The shell script stays the on-PC authority; this guard
fails when an installed ziondata-*.service/.timer has no repo copy in
ops/systemd (or the other repo unit dirs), when contents differ, when a
drop-in exists (settings belong in the base unit), or when a unit looks
secret-bearing (reported by name only, contents never printed).

Clinic/leahmass units are metadata-only: listed, contents never read.
Template-only repo units (deliberately not installed) are not drift.

Usage:
  check_unit_drift.py --installed DIR --repo-root DIR [--repo-root DIR ...]
  check_unit_drift.py --installed DIR --repo DIR [--repo DIR ...]
  check_unit_drift.py --repo-only DIR   # sanity-check repo units alone

--repo-root discovers every unit dir under a checkout (ops/systemd and
apps/*/ops/systemd), matching ops/drift-check.sh scope. Pass it once per
checkout (site repo + core repo): checking only one ops/systemd dir
reports units owned by the other checkout as missing.
Exit: 0 = no drift, 1 = drift, 2 = secret-bearing unit found.
"""
import argparse
import re
import sys
from pathlib import Path

CLINIC_RE = re.compile(r"^(leahmass-|ziondata-dash|ziondata-website|ziondata-leahmass-)")
SECRET_RE = re.compile(
    r"(token|password|passwd|secret|api[_-]?key|credential|private[_-]?key|bearer)"
    r"[A-Za-z0-9_-]*\s*=|://[^/@\s]+:[^/@\s]+@",
    re.IGNORECASE,
)
TEMPLATE_ONLY = {"ziondata-deps-audit.service", "ziondata-deps-audit.timer"}
UNIT_GLOBS = ("ziondata-*.service", "ziondata-*.timer",
              "nadlan*.service", "nadlan*.timer",
              "leahmass-*.service", "leahmass-*.timer")


def looks_secret(text):
    """Key names only — never return or print values."""
    if SECRET_RE.search(text):
        return True
    stripped = re.sub(r"sha256:[0-9a-f]{64}", "", text)
    stripped = re.sub(r"Environment=[A-Z][A-Z0-9_]*=[A-Za-z0-9_.\/-]+", "", stripped)
    stripped = re.sub(r"HEALTH_CONTAINER=ziondata-[a-z0-9-]+", "", stripped)
    for tok in re.findall(r"[A-Za-z0-9+/=_-]{40,}", stripped):
        if tok.startswith(("/home/", "ziondata-")) or "funwithdata" in tok:
            continue
        if re.fullmatch(r"[a-z0-9._-]+(/[a-z0-9._-]+)+", tok):
            continue
        return True
    return False


def _units(directory):
    found = {}
    for pattern in UNIT_GLOBS:
        for path in sorted(Path(directory).glob(pattern)):
            if path.is_file():
                found[path.name] = path
    return found


def discover_repo_dirs(root):
    """Unit dirs under a checkout: ops/systemd + apps/*/ops/systemd."""
    root = Path(root)
    found = []
    for candidate in [root / "ops" / "systemd",
                      *sorted(root.glob("apps/*/ops/systemd"))]:
        if candidate.is_dir():
            found.append(candidate)
    return found


def check(installed_dir, repo_dirs):
    """Return (problems, secret_names, ok_count). Problems are strings."""
    problems, secrets, ok = [], [], 0
    installed = _units(installed_dir)
    repo = {}
    for d in repo_dirs:
        for name, path in _units(d).items():
            if name in repo and repo[name].read_bytes() != path.read_bytes():
                problems.append(
                    f"DUPLICATE-REPO-UNIT {name} ({repo[name]} vs {path})")
            else:
                repo[name] = path
    for name, path in sorted(installed.items()):
        if CLINIC_RE.match(name):
            continue  # metadata-only, contents never read
        text = path.read_text(errors="replace")
        if looks_secret(text):
            secrets.append(name)
            problems.append(f"SECRET-BEARING {name} (name only; do not commit)")
            continue
        if name not in repo:
            problems.append(f"MISSING-IN-REPO {name}")
        elif path.read_bytes() == repo[name].read_bytes():
            ok += 1
        else:
            problems.append(f"DIFFERS {name} (installed vs {repo[name]})")
    for name in sorted(repo):
        if name not in installed and name not in TEMPLATE_ONLY:
            problems.append(f"MISSING-INSTALLED {name} (in repo, not installed)")
    for dropin in sorted(Path(installed_dir).glob("ziondata-*.service.d/*.conf")):
        unit = dropin.parent.name[:-2]
        if not CLINIC_RE.match(unit):
            problems.append(f"DROPIN {unit}/{dropin.name} (fold into base unit)")
    return problems, secrets, ok


def check_repo_only(repo_dir):
    """Every repo unit: parses as sections, service has ExecStart, no secrets."""
    problems, secrets = [], []
    for name, path in sorted(_units(repo_dir).items()):
        text = path.read_text(errors="replace")
        if looks_secret(text):
            secrets.append(name)
            problems.append(f"SECRET-BEARING {name} (name only; do not commit)")
            continue
        # Timer-driven oneshot services legitimately have no [Install].
        if "[Unit]" not in text:
            problems.append(f"MALFORMED {name} (missing [Unit])")
        if name.endswith(".service") and "ExecStart=" not in text:
            problems.append(f"MALFORMED {name} (service without ExecStart)")
    return problems, secrets


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--installed", help="installed units dir (~/.config/systemd/user)")
    ap.add_argument("--repo", action="append", default=[],
                    help="repo unit dir (repeatable), e.g. ops/systemd")
    ap.add_argument("--repo-root", action="append", default=[],
                    help="checkout root (repeatable); discovers ops/systemd "
                         "and apps/*/ops/systemd under it")
    ap.add_argument("--repo-only", help="sanity-check one repo unit dir, no installed side")
    args = ap.parse_args(argv)
    if args.repo_only:
        problems, secrets = check_repo_only(args.repo_only)
        ok = len(_units(args.repo_only)) - len(problems)
    elif args.installed and (args.repo or args.repo_root):
        repo_dirs = list(args.repo)
        for root in args.repo_root:
            discovered = discover_repo_dirs(root)
            if not discovered:
                ap.error(f"no unit dirs found under --repo-root {root}")
            repo_dirs.extend(discovered)
        problems, secrets, ok = check(args.installed, repo_dirs)
    else:
        ap.error("give --repo-only DIR, or --installed DIR with --repo-root/--repo")
    for problem in problems:
        print(problem)
    print(f"ok={ok} drift={1 if problems else 0} secret_flag={1 if secrets else 0}")
    if secrets:
        return 2
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
