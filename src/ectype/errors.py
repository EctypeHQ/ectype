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


class UnsupportedFeatureError(VersionError):
    """The fingerprint requires features this engine does not know (``manifest.requires``,
    ADR-0028): read it with the engine version that wrote it, or later."""

    def __init__(self, message: str, *, features: list[str], written_by: str | None,
                 format_version: str | None, name: str | None = None) -> None:
        super().__init__(message)
        self.features = features
        self.written_by = written_by
        self.format_version = format_version
        self.name = name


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
    """A requested scenario/mutation is infeasible or invalid.

    The message names columns, rules and the request; it never quotes a value, a label or a
    statistic of the fingerprint's data (ADR-0025, section 7). What a caller may want to show
    for a fingerprint it is allowed to describe (the smallest gap the model generates, the
    nearest valid correlation, the share of rows a change breaks) is in ``details``, a dict
    that is empty when there is nothing more to say."""

    def __init__(self, message: str = "", *, details: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.details: dict[str, object] = dict(details or {})
