"""Legacy imports must share registries, exception classes and model types."""
import importlib


def test_legacy_modules_are_the_canonical_modules():
    for name in ("core.types", "core.registry", "core.exceptions", "algorithms.registry", "training.runner"):
        legacy = importlib.import_module(f"pgofp.{name}")
        canonical = importlib.import_module(f"rlharness.{name}")
        assert legacy is canonical
    from pgofp.core.exceptions import PGOFPError
    from rlharness.api import HarnessError

    assert PGOFPError is HarnessError
