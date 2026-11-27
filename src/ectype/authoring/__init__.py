"""Schema-driven authoring (M27): build fingerprints from stated distributions, relationships
and rules, with no source data."""

from ectype.authoring.builder import FingerprintBuilder
from ectype.authoring.spec import (
    AuthoringError,
    build_from_spec,
    compile_spec,
    normalize_spec,
)

__all__ = ["AuthoringError", "FingerprintBuilder", "build_from_spec", "compile_spec",
           "normalize_spec"]
