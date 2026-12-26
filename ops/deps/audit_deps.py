#!/usr/bin/env python3
"""Weekly dependency audit for ziondata (funwithdata).

Three checks, one exit code:

1. pip-audit over every requirements*.txt in the repo (runtime, dev and
   build files; Dependabot only reads requirements.txt, this covers all).
2. npm audit in apps/supermarket2/web (the real npm app) and ops/deps/cdn
   (the tracking manifest that pins the CDN library versions).
3. CDN drift: every unpkg/jsDelivr URL in the repo's HTML must match
   ops/deps/cdn-manifest.json (name, version, SRI where recorded), every
   manifest library must still be used, and the tracking package.json pins
   must equal the manifest versions. This is the check that would have
   caught MapLibre 4.7.1 sitting two majors behind with a CVSS-10 advisory.

Stdlib only. pip-audit / npm are used when present; a missing tool or a
blocked registry is reported as ERROR, never as clean.

Exit codes: 0 = clean, 1 = findings (vulnerabilities or drift),
2 = a check could not run (tool missing / registry error).

Usage:
    python3 ops/deps/audit_deps.py              # everything
    python3 ops/deps/audit_deps.py --cdn-only   # offline drift check only
    python3 ops/deps/audit_deps.py --json report.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "ops" / "deps" / "cdn-manifest.json"
CDN_PACKAGE = REPO / "ops" / "deps" / "cdn" / "package.json"
NPM_DIRS = [REPO / "apps" / "supermarket2" / "web", REPO / "ops" / "deps" / "cdn"]
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist"}

# https://unpkg.com/<pkg>@<version>/... and
# https://cdn.jsdelivr.net/npm/<pkg>@<version>/...  (pkg may be @scope/name)
CDN_RE = re.compile(
    r"https://(?:unpkg\.com|cdn\.jsdelivr\.net/npm)/"
    r"(?P<name>@[\w.-]+/[\w.-]+|[\w.-]+)@(?P<version>[\w.+-]+)/[^\s\"'<>]*"
)
INTEGRITY_RE = re.compile(r'integrity="(?P<sri>[^"]+)"')


def find_files(pattern: str) -> list[Path]:
    return sorted(
        p
        for p in REPO.rglob(pattern)
        if not SKIP_DIRS.intersection(p.relative_to(REPO).parts)
    )


# ---------------------------------------------------------------- CDN drift
def scan_html_cdn(root: Path) -> dict[str, list[dict]]:
    """Map package name -> [{version, url, sri, file}] found in HTML under root."""
    found: dict[str, list[dict]] = {}
    for html in sorted(root.rglob("*.html")):
        if SKIP_DIRS.intersection(html.relative_to(root).parts):
            continue
        text = html.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            for match in CDN_RE.finditer(line):
                sri_match = INTEGRITY_RE.search(line)
                found.setdefault(match.group("name"), []).append(
                    {
                        "version": match.group("version"),
                        "url": match.group(0),
                        "sri": sri_match.group("sri") if sri_match else None,
                        "file": str(html.relative_to(root)),
                    }
                )
    return found


def check_cdn(root: Path = REPO, manifest_path: Path = MANIFEST,
              package_path: Path = CDN_PACKAGE) -> list[str]:
    """Return a list of drift problems (empty = manifest and HTML agree)."""
    problems: list[str] = []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    libraries = {lib["name"]: lib for lib in manifest["libraries"]}
    found = scan_html_cdn(root)

    for name, uses in sorted(found.items()):
        lib = libraries.get(name)
        if lib is None:
            problems.append(
                f"{name}: loaded from CDN in {uses[0]['file']} but missing "
                f"from cdn-manifest.json"
            )
            continue
        recorded_sri = {a["url"]: a.get("sri") for a in lib["assets"]}
        for use in uses:
            if use["version"] != lib["version"]:
                problems.append(
                    f"{name}: {use['file']} loads {use['version']}, "
                    f"manifest says {lib['version']}"
                )
            expected_sri = recorded_sri.get(use["url"])
            if expected_sri and use["sri"] != expected_sri:
                problems.append(
                    f"{name}: {use['file']} SRI for {use['url']} is "
                    f"{use['sri']!r}, manifest says {expected_sri!r}"
                )
            if use["url"] not in recorded_sri:
                problems.append(
                    f"{name}: {use['file']} loads unrecorded asset {use['url']}"
                )

    for name, lib in sorted(libraries.items()):
        if name not in found:
            problems.append(
                f"{name}: in cdn-manifest.json but no HTML in this repo loads "
                f"it (remove it, or it moved to another repo)"
            )

    if package_path.exists():
        pins = json.loads(package_path.read_text(encoding="utf-8")).get(
            "dependencies", {}
        )
        for name, lib in sorted(libraries.items()):
            if pins.get(name) != lib["version"]:
                problems.append(
                    f"{name}: ops/deps/cdn/package.json pins "
                    f"{pins.get(name)!r}, manifest says {lib['version']!r} "
                    f"(update both, and regenerate the lockfile)"
                )
        for name in sorted(set(pins) - set(libraries)):
            problems.append(
                f"{name}: pinned in ops/deps/cdn/package.json but missing "
                f"from cdn-manifest.json"
            )
    return problems


# ------------------------------------------------------------------- pip
def check_pip() -> tuple[list[str], list[str]]:
    """Return (findings, errors)."""
    findings, errors = [], []
    pip_audit = shutil.which("pip-audit")
    if not pip_audit:
        return [], [
            "pip-audit not installed (pip install pip-audit==2.10.1); "
            "Python check did not run"
        ]
    for req in find_files("requirements*.txt"):
        rel = req.relative_to(REPO)
        proc = subprocess.run(
            [pip_audit, "-r", str(req), "--progress-spinner", "off",
             "--format", "json"],
            capture_output=True, text=True, timeout=600,
        )
        try:
            report = json.loads(proc.stdout)
        except (json.JSONDecodeError, ValueError):
            errors.append(
                f"{rel}: pip-audit failed (exit {proc.returncode}): "
                f"{(proc.stderr or proc.stdout).strip()[-300:]}"
            )
            continue
        for dep in report.get("dependencies", []):
            for vuln in dep.get("vulns", []):
                fixes = ", ".join(vuln.get("fix_versions") or []) or "no fix yet"
                findings.append(
                    f"{rel}: {dep['name']} {dep['version']} "
                    f"{vuln['id']} (fix: {fixes})"
                )
    return findings, errors


# ------------------------------------------------------------------- npm
def check_npm() -> tuple[list[str], list[str]]:
    findings, errors = [], []
    if not shutil.which("npm"):
        return [], ["npm not installed; JS check did not run"]
    for directory in NPM_DIRS:
        rel = directory.relative_to(REPO)
        if not (directory / "package-lock.json").exists():
            errors.append(f"{rel}: no package-lock.json, npm audit cannot run")
            continue
        proc = subprocess.run(
            ["npm", "audit", "--json"], cwd=directory,
            capture_output=True, text=True, timeout=300,
        )
        try:
            report = json.loads(proc.stdout)
        except (json.JSONDecodeError, ValueError):
            errors.append(f"{rel}: npm audit returned no JSON "
                          f"(exit {proc.returncode})")
            continue
        if "vulnerabilities" not in report:
            # e.g. registry audit endpoint blocked (403 policy_denied in
            # some sandboxes). That is an error, not a clean result.
            message = str(report.get("message") or report.get("error") or "")[:200]
            errors.append(f"{rel}: npm audit could not run: {message}")
            continue
        for name, vuln in sorted(report["vulnerabilities"].items()):
            findings.append(
                f"{rel}: {name} severity={vuln.get('severity')} "
                f"range={vuln.get('range')} fix={vuln.get('fixAvailable')}"
            )
    return findings, errors


# ------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cdn-only", action="store_true",
                        help="only the offline CDN drift check")
    parser.add_argument("--skip-pip", action="store_true")
    parser.add_argument("--skip-npm", action="store_true")
    parser.add_argument("--json", metavar="PATH", help="also write a JSON report")
    args = parser.parse_args(argv)

    findings: list[str] = []
    errors: list[str] = []

    drift = check_cdn()
    findings += [f"cdn-drift: {p}" for p in drift]
    print(f"[cdn] {'OK' if not drift else f'{len(drift)} drift problem(s)'}")
    for problem in drift:
        print(f"  {problem}")

    if not args.cdn_only and not args.skip_pip:
        pip_findings, pip_errors = check_pip()
        findings += pip_findings
        errors += pip_errors
        print(f"[pip] {len(pip_findings)} vulnerable package(s), "
              f"{len(pip_errors)} error(s)")
        for line in pip_findings + pip_errors:
            print(f"  {line}")

    if not args.cdn_only and not args.skip_npm:
        npm_findings, npm_errors = check_npm()
        findings += npm_findings
        errors += npm_errors
        print(f"[npm] {len(npm_findings)} vulnerable package(s), "
              f"{len(npm_errors)} error(s)")
        for line in npm_findings + npm_errors:
            print(f"  {line}")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"findings": findings, "errors": errors}, indent=2) + "\n",
            encoding="utf-8")

    if findings:
        print(f"RESULT: {len(findings)} finding(s) need attention")
        return 1
    if errors:
        print(f"RESULT: no findings, but {len(errors)} check(s) could not run")
        return 2
    print("RESULT: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
