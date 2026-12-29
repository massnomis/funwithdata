"""Every app README carries one standard status label, and the root/apps
READMEs list every app folder -- so a maintainer can tell canonical from
legacy/dormant without programme notes. Labels are defined in REGISTRY.md.
Text-only; imports nothing from the apps."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABELS = ("canonical", "legacy explorer", "dormant/optional", "prototype/stale copy")
STATUS = re.compile(r"\*\*Status: ([^*]+)\*\*")


def _apps():
    return sorted(p for p in (ROOT / "apps").iterdir() if p.is_dir() and not p.name.startswith((".", "_")))


def test_every_app_readme_has_one_standard_status_label():
    for app in _apps():
        readme = app / "README.md"
        assert readme.exists(), f"apps/{app.name} has no README.md with a status label"
        found = STATUS.findall(readme.read_text(encoding="utf-8"))
        assert len(found) == 1, f"apps/{app.name}/README.md: expected one Status label, got {found}"
        assert found[0].strip() in LABELS, f"apps/{app.name}: unknown status label {found[0]!r}"


def test_root_and_apps_readme_list_every_app():
    for rel in ("README.md", "apps/README.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        for app in _apps():
            assert app.name in text, f"{rel} does not mention apps/{app.name}"
