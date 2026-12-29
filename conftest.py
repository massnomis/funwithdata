"""Make `pytest` from the repository root collect every project.

Projects share top-level module names (`config`, `geo`, `app`, `deals`, …) and each
test inserts its own folder on `sys.path`. Cached modules from an earlier project
would otherwise be reused. This drops those modules before the next test file is
imported, and again before each test runs. A test file's own imports are put back,
so a monkeypatch and a later ``import`` inside the code under test see one module.
Running pytest inside one project does not load this file.

The interpreter's own environment is not a project. The production venv lives
inside the checkout (``.venv/``), so its site-packages sits under the root:
evicting its modules (pytest itself) or stripping it from ``sys.path`` breaks
collection in the live checkout, while a worktree — whose root does not contain
the venv — works. Environment paths are exempt from both.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent


def _is_environment(path: Path) -> bool:
    """True if `path` belongs to a Python environment inside the checkout.

    Covers the running interpreter's prefix wherever it sits, plus the
    environment folder names this repo gitignores (``.venv``, ``.venv-ui``,
    ``venv``) in case tests run under a different interpreter than the
    in-checkout one.
    """
    prefix = Path(sys.prefix).resolve()
    if path == prefix or prefix in path.parents:
        return True
    try:
        rel = path.resolve().relative_to(ROOT)
    except ValueError:
        return False
    return bool(rel.parts) and (rel.parts[0] == "venv" or rel.parts[0].startswith(".venv"))


def _project_of(module_path: Path) -> Path | None:
    try:
        rel = module_path.resolve().relative_to(ROOT)
    except ValueError:
        return None
    if not rel.parts or _is_environment(module_path):
        return None
    if rel.parts[0] == "apps" and len(rel.parts) > 2:
        return ROOT / "apps" / rel.parts[1]
    return ROOT / rel.parts[0]


def _in_project(path: Path, project: Path) -> bool:
    return path == project or project in path.parents


def _evict_other_projects(project: Path) -> None:
    for name, mod in list(sys.modules.items()):
        file = getattr(mod, "__file__", None)
        if not file:
            continue
        try:
            path = Path(file).resolve()
        except OSError:
            continue
        if ROOT not in path.parents or _in_project(path, project) or _is_environment(path):
            continue
        del sys.modules[name]


def _prefer_project(project: Path) -> None:
    folder = str(project)

    def keep(entry: object) -> bool:
        text = str(entry)
        if not text.startswith(str(ROOT) + "/"):
            return True
        return _is_environment(Path(text))

    sys.path[:] = [entry for entry in sys.path if keep(entry)]
    if folder not in sys.path:
        sys.path.insert(0, folder)


def _isolate(module_path: Path) -> None:
    project = _project_of(module_path)
    if project is None:
        return
    _evict_other_projects(project)
    _prefer_project(project)


@pytest.hookimpl(hookwrapper=True)
def pytest_pycollect_makemodule(module_path, parent):  # noqa: ARG001
    _isolate(Path(str(module_path)))
    yield


def pytest_runtest_setup(item) -> None:
    path = getattr(item, "path", None) or getattr(item, "fspath", None)
    if path is None:
        return
    project = _project_of(Path(str(path)))
    if project is None:
        return
    _evict_other_projects(project)
    _prefer_project(project)
    for obj in vars(item.module).values():
        if not inspect.ismodule(obj):
            continue
        file = getattr(obj, "__file__", None)
        if not file:
            continue
        try:
            mod_path = Path(file).resolve()
        except OSError:
            continue
        if _in_project(mod_path, project):
            sys.modules[obj.__name__] = obj
