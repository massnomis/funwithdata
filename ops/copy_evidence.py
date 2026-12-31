"""Per-copy runtime/traffic evidence for retire/redirect decisions.

Read-only. For every copy listed in REGISTRY.md it reports, from files
only: whether a systemd unit in ops/systemd/ references the copy's path,
whether the hub catalogue (apps/hub/sites.json) lists its hostname, how
many repo text files reference the copy's folder, and -- when log files
are supplied with --log -- how many log lines mention its hostname.

It never starts, stops, deletes or edits anything, and writes only to
stdout. The output is evidence for a human decision; retiring or
redirecting any copy still needs Samuel's explicit approval per site
(see REGISTRY.md). A copy with no unit, no hub entry, no references and
no log lines is a *candidate* for that conversation, not proof it is
safe to delete: runtime config outside this repo is not inspected.

Usage:
    python3 ops/copy_evidence.py [--root .] [--log FILE ...] [--json]
    journalctl --user -u ziondata-hub --since '7 days ago' > /tmp/hub.log
    python3 ops/copy_evidence.py --log /tmp/hub.log
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# (folder or None for outside-repo, status label, hostname or None)
COPIES = [
    ("apps/buses", "legacy explorer", "bus.ziondata.link"),
    (None, "canonical (private bus-map-prototype repo)", "bus2.ziondata.link"),
    ("apps/bus_map_prototype", "prototype/stale copy", None),
    ("apps/supermarkets", "legacy explorer", "supermarkets.ziondata.link"),
    ("apps/supermarket2", "canonical", "supermarket2.ziondata.link"),
    ("apps/nadlan_prices", "legacy explorer", "nadlan.ziondata.link"),
    ("apps/nadlan2", "canonical", "nadlan2.ziondata.link"),
    ("apps/nadlan2_service", "dormant/optional", None),
    ("apps/flight_radar", "canonical", "flights.ziondata.link"),
    ("apps/planes", "canonical", "planes.ziondata.link"),
    ("apps/mapping_aliyah", "canonical", "mappingaliya.ziondata.link"),
    ("apps/govmap", "canonical", "govmap.ziondata.link"),
    ("apps/other_open_data", "canonical", "other.ziondata.link"),
    ("apps/weather", "canonical", "weather.ziondata.link"),
    ("apps/nachalot", "canonical", "nachalot.ziondata.link"),
    ("apps/weather_streamlit", "canonical", "weather-app.ziondata.link"),
    ("apps/hub", "canonical", "ziondata.link"),
]
TEXT_SUFFIXES = {".py", ".md", ".json", ".toml", ".yml", ".yaml", ".sh", ".html", ".js", ".ts", ".tsx"}
SKIP_DIRS = {".git", "__pycache__", "node_modules", "dist"}


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _repo_references(root: Path, folder: str) -> int:
    needle = folder.rsplit("/", 1)[-1]
    count = 0
    for path in root.rglob("*"):
        if path.suffix not in TEXT_SUFFIXES or SKIP_DIRS & set(path.parts):
            continue
        if folder in str(path.relative_to(root)):
            continue  # the copy referencing itself is not evidence
        if needle in _read(path):
            count += 1
    return count


def collect(root: Path, log_texts: list[str]) -> list[dict]:
    units = {p.name: _read(p) for p in (root / "ops" / "systemd").glob("*.service")}
    hub = _read(root / "apps" / "hub" / "sites.json")
    rows = []
    for folder, status, host in COPIES:
        rows.append(
            {
                "copy": folder or "(outside repo)",
                "status": status,
                "hostname": host,
                "units_referencing_path": sorted(
                    name for name, text in units.items() if folder and folder in text
                ),
                "in_hub_catalogue": bool(host and host in hub),
                "repo_files_referencing": _repo_references(root, folder) if folder else None,
                "log_lines_mentioning_host": (
                    sum(text.count(host) for text in log_texts) if host and log_texts else None
                ),
            }
        )
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=".", help="repo root (default: cwd)")
    parser.add_argument("--log", action="append", default=[], help="log file to count hostname mentions in (repeatable)")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    args = parser.parse_args(argv)
    rows = collect(Path(args.root), [_read(Path(p)) for p in args.log])
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    print("| Copy | Status | Host | Units | Hub | Repo refs | Log lines |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['copy']} | {r['status']} | {r['hostname'] or '-'} | "
            f"{', '.join(r['units_referencing_path']) or 'none'} | "
            f"{'yes' if r['in_hub_catalogue'] else 'no'} | "
            f"{r['repo_files_referencing']} | {r['log_lines_mentioning_host']} |"
        )
    print("\nEvidence only: retire/redirect still needs Samuel's approval per site (REGISTRY.md).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
