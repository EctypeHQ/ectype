"""ectype: statistical fingerprinting, reconstruction and simulation for tables.

Typical use::

    import ectype

    fp = ectype.fit(df)                                   # learn a fingerprint
    fp.save("data.dfp")                                   # portable, declarative artifact

    gen = ectype.Generator.from_fingerprint("data.dfp")   # no source data needed
    synthetic = gen.generate(100_000, seed=42)

    report = ectype.validate(fp, synthetic, holdout=real_holdout)
    print(report.summary())

    drift = ectype.compare(ectype.load("jan.dfp"), ectype.load("feb.dfp"))
    ectype.report("data.dfp").to_html("data-report.html")  # one-page profile report
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ectype._version import FORMAT_VERSION, __version__
from ectype.errors import (
    ConstraintError,
    EctypeError,
    ExpressionError,
    FingerprintError,
    GenerationError,
    IntegrityError,
    PolicyError,
    ProfilingError,
    ScenarioError,
    UnsupportedFeatureError,
    VersionError,
)
from ectype.fingerprint.core import Fingerprint

if TYPE_CHECKING:  # pragma: no cover
    from ectype.fingerprint.comparison import DriftReport, compare
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler, fit
    from ectype.reporting import ProfileReport, report
    from ectype.validation.report import ValidationReport
    from ectype.validation.validator import validate

_LAZY = {
    "Profiler": ("ectype.profiler", "Profiler"),
    "fit": ("ectype.profiler", "fit"),
    "Generator": ("ectype.generation.generator", "Generator"),
    "validate": ("ectype.validation.validator", "validate"),
    "ValidationReport": ("ectype.validation.report", "ValidationReport"),
    "compare": ("ectype.fingerprint.comparison", "compare"),
    "DriftReport": ("ectype.fingerprint.comparison", "DriftReport"),
    "manifest_json_schema": ("ectype.fingerprint.schema", "manifest_json_schema"),
    "read_table": ("ectype.io", "read_table"),
    "RelationalSchema": ("ectype.relational", "RelationalSchema"),
    "Relationship": ("ectype.relational", "Relationship"),
    "RelationalProfiler": ("ectype.relational", "RelationalProfiler"),
    "RelationalGenerator": ("ectype.relational", "RelationalGenerator"),
    "RelationalFingerprint": ("ectype.relational", "RelationalFingerprint"),
    "validate_relational": ("ectype.relational", "validate_relational"),
    "calibrate": ("ectype.calibration", "calibrate"),
    "mutate": ("ectype.scenarios", "mutate"),
    "merge": ("ectype.scenarios", "merge"),
    "interpolate": ("ectype.scenarios", "interpolate"),
    "FingerprintBuilder": ("ectype.authoring", "FingerprintBuilder"),
    "generate_temporal": ("ectype.temporal.pipeline", "generate_temporal"),
    "validate_temporal": ("ectype.temporal.pipeline", "validate_temporal"),
    "run_privacy_suite": ("ectype.privacy", "run_privacy_suite"),
    "write_table": ("ectype.io", "write_table"),
    "report": ("ectype.reporting", "report"),
    "ProfileReport": ("ectype.reporting", "ProfileReport"),
}


def __getattr__(name: str) -> Any:
    """Lazy imports keep ``import ectype`` fast and side-effect free."""
    try:
        module, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module 'ectype' has no attribute {name!r}") from None
    import importlib

    value = getattr(importlib.import_module(module), attr)
    globals()[name] = value
    return value


def load(path: str) -> Fingerprint:
    """Load and fully validate a ``.dfp`` fingerprint."""
    return Fingerprint.load(path)


__all__ = [
    "FORMAT_VERSION",
    "FingerprintBuilder",
    "RelationalFingerprint",
    "RelationalGenerator",
    "RelationalProfiler",
    "RelationalSchema",
    "Relationship",
    "calibrate",
    "generate_temporal",
    "interpolate",
    "merge",
    "mutate",
    "run_privacy_suite",
    "validate_relational",
    "validate_temporal",
    "ConstraintError",
    "DriftReport",
    "ExpressionError",
    "Fingerprint",
    "FingerprintError",
    "GenerationError",
    "Generator",
    "IntegrityError",
    "PolicyError",
    "ProfileReport",
    "Profiler",
    "ProfilingError",
    "ScenarioError",
    "EctypeError",
    "UnsupportedFeatureError",
    "ValidationReport",
    "VersionError",
    "__version__",
    "compare",
    "fit",
    "load",
    "manifest_json_schema",
    "read_table",
    "report",
    "validate",
    "write_table",
]
