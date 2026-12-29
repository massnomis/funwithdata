"""Top-level ops/*.sh entry points must be executable in a fresh checkout.

alert-ntfy.sh is executed directly by its tests, deploy.sh and
ziondata-backup.sh are invoked directly in the runbooks, and the
installers/drift-check are shebang entry points run by hand. If the
executable bit is lost in git (mode 100644), a fresh checkout/worktree
cannot run them without a manual chmod.
"""
import os
import stat
from pathlib import Path

OPS = Path(__file__).resolve().parents[1]
SCRIPTS = [
    "alert-ntfy.sh",
    "deploy.sh",
    "drift-check.sh",
    "install-alerts.sh",
    "install-r2-backup.sh",
    "ziondata-backup.sh",
]


def test_ops_entry_point_scripts_are_executable():
    not_executable = [
        name for name in SCRIPTS
        if not (OPS / name).stat().st_mode & stat.S_IXUSR
        or not os.access(OPS / name, os.X_OK)
    ]
    assert not_executable == [], (
        f"ops scripts missing executable bit in checkout: {not_executable} "
        "(git mode must be 100755, not 100644)"
    )
