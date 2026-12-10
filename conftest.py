"""Make `pytest` from the repository root collect every project.

Projects share top-level module names (`config`, `geo`, `app`, `deals`, …) and each
test inserts its own folder on `sys.path`. Cached modules from an earlier project
would otherwise be reused. This drops those modules before the next test file is
imported. Running pytest inside one project does not load this file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent


def _isolate(module_path: Path) -> None:
    try:
        rel = module_path.resolve().relative_to(ROOT)
    except ValueError:
        return
    if not rel.parts:
        return
    project = ROOT / rel.parts[0]
    for name, mod in list(sys.modules.items()):
        file = getattr(mod, "__file__", None)
        if not file:
            continue
        try:
            path = Path(file).resolve()
        except OSError:
            continue
        if ROOT not in path.parents:
            continue
        if project == path or project in path.parents:
            continue
        del sys.modules[name]
    folder = str(project)
    sys.path[:] = [entry for entry in sys.path if not str(entry).startswith(str(ROOT) + "/")]
    if folder not in sys.path:
        sys.path.insert(0, folder)


@pytest.hookimpl(hookwrapper=True)
def pytest_pycollect_makemodule(module_path, parent):  # noqa: ARG001
    _isolate(Path(str(module_path)))
    yield
