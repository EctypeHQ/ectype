"""Exception hierarchy. Every error raised to users should be actionable."""

from __future__ import annotations


class EctypeError(Exception):
    """Base class for all library errors."""


class FingerprintError(EctypeError):
    """A fingerprint is invalid, corrupt, tampered with or unsupported."""


class IntegrityError(FingerprintError):
    """Checksum or cross-reference validation failed while loading a fingerprint."""


class VersionError(FingerprintError):
    """The fingerprint format version is not supported by this engine."""


class ExpressionError(EctypeError):
    """An expression failed to parse, type-check or reference valid columns."""


class ConstraintError(EctypeError):
    """Constraints are contradictory or cannot be satisfied within budget."""


class GenerationError(EctypeError):
    """Generation could not produce the requested output."""


class ProfilingError(EctypeError):
    """Profiling failed on the supplied data."""


class PolicyError(EctypeError):
    """A disclosure policy is invalid or would be violated."""


class ScenarioError(EctypeError):
    """A requested scenario/mutation is infeasible or invalid."""
