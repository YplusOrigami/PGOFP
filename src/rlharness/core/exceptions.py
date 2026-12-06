"""Explicit exception types; failures that must never be silently swallowed."""


class HarnessError(Exception):
    """Base class."""


# Compatibility name for existing integrations.
PGOFPError = HarnessError


class ConfigError(HarnessError):
    """Incompatible / invalid configuration combination."""


class PriorUnavailableError(HarnessError):
    """Prior artifact missing, mismatched or invalid."""


class NumericalError(HarnessError):
    """NaN/Inf or failed numerical invariant inside an update."""


class ResumeIncompatibleError(HarnessError):
    """Checkpoint cannot be resumed with the current configuration."""


class BackendUnavailableError(HarnessError):
    """External backend (e.g. HFM SDK) is not installed or not verified."""


class UnsupportedCombinationError(HarnessError):
    """Task/prior/algorithm combination that is intentionally not supported."""
