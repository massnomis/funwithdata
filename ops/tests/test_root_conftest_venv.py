"""Root conftest must not evict the interpreter's own environment.

The production venv lives inside the checkout (``<root>/.venv``), so its
site-packages is under the repo root. The root conftest's project isolation
used to treat it as another project: it deleted pytest's own modules from
``sys.modules`` and stripped site-packages from ``sys.path``, so collection
from the live checkout failed with ``No module named '_pytest'`` while the
identical tree passed from a worktree (venv outside the worktree root).

These tests build a checkout-shaped temp tree and drive the conftest's
isolation directly. They run under pytest and under plain unittest.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

CONFTEST = Path(__file__).resolve().parents[2] / "conftest.py"


def _load_conftest():
    # conftest.py imports pytest; on a bare interpreter (unittest proof runs)
    # a stub with the one decorator it uses is enough.
    if "pytest" not in sys.modules:
        try:
            import pytest  # noqa: F401
        except ImportError:
            stub = types.ModuleType("pytest")
            stub.hookimpl = lambda *a, **k: (lambda fn: fn)  # noqa: ARG005
            sys.modules["pytest"] = stub
    spec = importlib.util.spec_from_file_location("root_conftest_under_test", CONFTEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_module(name: str, file: Path) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__file__ = str(file)
    return module


class RootConftestVenvTest(unittest.TestCase):
    def setUp(self) -> None:
        self.conftest = _load_conftest()
        self._saved_path = list(sys.path)
        self._saved_modules = dict(sys.modules)
        self._saved_prefix = sys.prefix
        self._saved_root = self.conftest.ROOT
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.conftest.ROOT = self.root
        # Checkout shape: ops project, another app project, in-repo venv.
        self.site_packages = self.root / ".venv" / "lib" / "python3.12" / "site-packages"
        self.site_packages.mkdir(parents=True)
        (self.root / "ops" / "tests").mkdir(parents=True)
        (self.root / "apps" / "other").mkdir(parents=True)

    def tearDown(self) -> None:
        sys.path[:] = self._saved_path
        sys.modules.clear()
        sys.modules.update(self._saved_modules)
        sys.prefix = self._saved_prefix
        self.conftest.ROOT = self._saved_root
        self._tmp.cleanup()

    def _isolate_ops(self) -> None:
        self.conftest._isolate(self.root / "ops" / "tests" / "test_sample.py")

    def test_in_repo_venv_survives_isolation(self) -> None:
        venv_mod = _fake_module("fake_pytest_pkg", self.site_packages / "_pytest" / "__init__.py")
        other_mod = _fake_module("config", self.root / "apps" / "other" / "config.py")
        own_mod = _fake_module("ops_helper", self.root / "ops" / "ops_helper.py")
        sys.modules.update(
            {"fake_pytest_pkg": venv_mod, "config": other_mod, "ops_helper": own_mod}
        )
        sys.path[:] = [
            str(self.site_packages),
            str(self.root / "apps" / "other"),
            "/usr/lib/python3.12",
        ]

        self._isolate_ops()

        # Environment: module kept, site-packages kept on sys.path.
        self.assertIs(sys.modules.get("fake_pytest_pkg"), venv_mod)
        self.assertIn(str(self.site_packages), sys.path)
        # Isolation intent unchanged: other project evicted + path stripped,
        # own project kept and preferred first.
        self.assertNotIn("config", sys.modules)
        self.assertNotIn(str(self.root / "apps" / "other"), sys.path)
        self.assertIs(sys.modules.get("ops_helper"), own_mod)
        self.assertEqual(sys.path[0], str(self.root / "ops"))
        self.assertIn("/usr/lib/python3.12", sys.path)

    def test_running_prefix_survives_whatever_its_name(self) -> None:
        custom_env = self.root / "custom-env"
        packages = custom_env / "lib" / "python3.12" / "site-packages"
        packages.mkdir(parents=True)
        sys.prefix = str(custom_env)
        venv_mod = _fake_module("fake_pkg2", packages / "fake_pkg2" / "__init__.py")
        sys.modules["fake_pkg2"] = venv_mod
        sys.path[:] = [str(packages)]

        self._isolate_ops()

        self.assertIs(sys.modules.get("fake_pkg2"), venv_mod)
        self.assertIn(str(packages), sys.path)

    def test_venv_ui_folder_is_environment_not_project(self) -> None:
        ui_packages = self.root / ".venv-ui" / "lib" / "python3.12" / "site-packages"
        ui_packages.mkdir(parents=True)
        ui_mod = _fake_module("fake_ui_pkg", ui_packages / "fake_ui_pkg.py")
        sys.modules["fake_ui_pkg"] = ui_mod
        sys.path[:] = [str(ui_packages)]

        self._isolate_ops()

        self.assertIs(sys.modules.get("fake_ui_pkg"), ui_mod)
        self.assertIn(str(ui_packages), sys.path)
        # A file inside an environment folder has no project.
        self.assertIsNone(self.conftest._project_of(ui_packages / "test_x.py"))


if __name__ == "__main__":
    unittest.main()
