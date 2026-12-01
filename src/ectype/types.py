"""Shared vocabulary used across profiling, models, fingerprint and generation."""

from __future__ import annotations

from enum import StrEnum


class LogicalType(StrEnum):
    CONTINUOUS = "continuous"      # real-valued numeric
    DISCRETE = "discrete"          # integer-valued numeric (counts, ordinal ints)
    BOOLEAN = "boolean"
    CATEGORICAL = "categorical"    # nominal, low/moderate cardinality
    DATETIME = "datetime"          # timestamps / dates (cross-sectional: modeled as epoch)
    STRING = "string"              # structured strings (codes) - pattern model (Phase 2)
    TEXT = "text"                  # free text - excluded with diagnostic


class Role(StrEnum):
    FEATURE = "feature"            # modeled statistically
    IDENTIFIER = "identifier"      # regenerated, never copied
    PSEUDONYM = "pseudonym"        # modeled as a categorical; labels replaced by stand-in tokens
    REFERENCE = "reference"        # a repeating key: modeled by its group sizes, regenerated
    CONSTANT = "constant"          # single value: in every row, or, with an empty-cell indicator (ADR-0031), in the rows it leaves filled
    DERIVED = "derived"            # computed from an expression
    EXCLUDED = "excluded"          # not generated (e.g. free text); reported in diagnostics


#: roles whose columns are fitted by the statistical model (marginal, encoding, joint model,
#: targets). A ``PSEUDONYM`` column is modeled exactly like a categorical ``FEATURE``, on a frame
#: in which its labels have already been replaced by tokens (``profiling.pseudonym``, ADR-0010).
#: A ``REFERENCE`` column (ADR-0013) is modeled as a discrete number, on a frame in which each key
#: has been replaced by the number of rows that share it (``profiling.reference``).
MODELED_ROLES = frozenset({Role.FEATURE, Role.PSEUDONYM, Role.REFERENCE})


class Severity(StrEnum):
    HARD = "hard"
    SOFT = "soft"


class Enforcement(StrEnum):
    SUPPORT = "support"            # guaranteed by model support
    DERIVATION = "derivation"      # column computed from prerequisites
    REJECTION = "rejection"        # violating rows resampled
    REPAIR = "repair"              # minimal adjustment
    NONE = "none"                  # measured only (soft)
