"""Compatibility imports for the former ``pgofp`` package.

Every legacy submodule resolves to the canonical rlharness module, so registries,
exception classes and checkpoint types retain identity when both names are used.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys

import rlharness

__path__ = rlharness.__path__


class _LegacyLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return importlib.import_module("rlharness" + spec.name[len("pgofp"):])

    def exec_module(self, module):
        pass

    def get_code(self, fullname):
        # Support the legacy `python -m pgofp.cli` command as well.
        if fullname == "pgofp.cli":
            return compile("from rlharness.cli import main\nraise SystemExit(main())\n", fullname, "exec")
        return None


class _LegacyFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "pgofp.__main__" or not fullname.startswith("pgofp."):
            return None
        canonical = importlib.import_module("rlharness" + fullname[len("pgofp"):])
        # Alias an already initialized module; there is only one registry / class.
        return importlib.util.spec_from_loader(fullname, _LegacyLoader(),
                                               is_package=hasattr(canonical, "__path__"))


sys.meta_path.insert(0, _LegacyFinder())
