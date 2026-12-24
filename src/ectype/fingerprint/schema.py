"""Pydantic models for the fingerprint manifest (the canonical ``manifest.json``).

This module *is* the format contract. Any change here is a format change: it requires an ADR,
a regenerated JSON Schema (``docs/format/manifest.schema.json``) and a FORMAT_VERSION bump.

Design rules
------------
* Everything is JSON-safe. Numeric arrays live in the container's ``arrays/`` directory and are
  referenced by relative path through ``ModelSpec.arrays`` / ``ArrayRef``.
* Model specs are generic (``kind`` + ``params`` + ``arrays``) so plug-ins extend the format
  without schema changes. ``kind`` must resolve through a registry at load time.
* Sections for later stages (temporal, population, relational) are reserved now so that adding
  them later is a minor, not a major, format change.
"""

from __future__ import annotations

import warnings
from datetime import UTC, datetime
from typing import Any, Final, Literal, TypeVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from ectype._version import FORMAT_VERSION, __version__
from ectype.types import Enforcement, LogicalType, Role, Severity

JSONScalar = str | int | float | bool | None
JSONValue = Any  # recursive JSON values; validated as JSON-serialisable on save


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, use_enum_values=False)


class _OpenModel(BaseModel):
    """Used for sections where unknown minor-version fields must be tolerated."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)


# ---------------------------------------------------------------------------------------------
# Dataset and schema
# ---------------------------------------------------------------------------------------------


class DatasetInfo(_Model):
    name: str = "dataset"
    source_records: int = Field(ge=0)
    source_columns: int = Field(ge=0)
    grain: str | None = None
    description: str | None = None


class ColumnSchema(_Model):
    """Inferred (or user-overridden) structural facts about one source column."""

    name: str
    logical_type: LogicalType
    #: ``pseudonym`` (format 0.4, ADR-0010): a categorical whose stored and generated labels are
    #: stand-in tokens; no source label of the column is in the fingerprint.
    role: Role = Role.FEATURE
    physical_dtype: str                       # polars dtype string of the source column
    nullable: bool = False
    null_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    n_unique: int | None = None               # may be coarsened by disclosure policy
    decimals: int | None = None               # detected rounding precision for numerics
    min_value: float | None = None            # support bounds (policy-clipped)
    max_value: float | None = None
    integer_valued: bool = False
    datetime_unit: str | None = None          # "us", "ms", "ns", "d" (dates)
    timezone: str | None = None
    is_date: bool = False                     # pl.Date (vs Datetime)
    pattern: str | None = None                # structured-string pattern (diagnostic in v0.1)
    #: Source spellings of a string-coded boolean, as ``(false_label, true_label)`` (e.g.
    #: ``("N", "Y")``), so generated values decode to the source vocabulary. ``None`` for
    #: native booleans, numeric 0/1 flags and fingerprints written before format 0.2.
    bool_labels: tuple[str, str] | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    overridden: bool = False
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------------------------
# Disclosure policy (mandatory)
# ---------------------------------------------------------------------------------------------


#: the name of the level between ``standard`` and ``strict`` that counts a known entity
#: (ADR-0029, the dial). A working name: the one place it is spelled (the ``Literal`` below
#: repeats it for the JSON Schema, and a test checks that the two agree).
ENTITY_LEVEL: Final = "entity"


class DisclosurePolicySpec(_Model):
    profile: Literal["strict", "entity", "standard", "research", "custom"] = "standard"
    min_category_support: int = Field(default=10, ge=1)
    quantile_resolution: int = Field(default=100, ge=2)
    tail_clip: tuple[float, float] = (0.005, 0.995)
    rare_cell_min: int = Field(default=10, ge=1)
    significant_digits: int = Field(default=6, ge=1)
    identifiers: Literal["regenerate"] = "regenerate"
    sensitive: bool = False                   # True for the research profile

    @field_validator("tail_clip")
    @classmethod
    def _check_clip(cls, v: tuple[float, float]) -> tuple[float, float]:
        lo, hi = v
        if not (0.0 <= lo < hi <= 1.0):
            raise ValueError("tail_clip must satisfy 0 <= lo < hi <= 1")
        return v


class DisclosureDiagnostics(_OpenModel):
    smallest_stored_support: int | None = None
    max_quantiles_per_row: float | None = None     # stored quantiles / rows
    pooled_categories: dict[str, int] = Field(default_factory=dict)
    nn_distance_ratio: float | None = None         # filled after a test generation
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------


class ModelSpec(_Model):
    """Generic serialised model. ``kind`` resolves through a registry; arrays are refs."""

    kind: str
    params: dict[str, JSONValue] = Field(default_factory=dict)
    arrays: dict[str, str] = Field(default_factory=dict)  # logical name -> "arrays/<file>"


class DerivedSpec(_Model):
    column: str
    expression: str


class TransformSpec(_Model):
    """A structural relationship modeled in value space (format 0.3, ADR-0005).

    ``kind`` is ``"difference"`` (``target = inputs[0] + sign * delta``; the hidden latent
    ``params["latent"]`` is modeled in place of the target) or ``"identity"``
    (``target = inputs[0] op inputs[1]``, derived and rounded to ``params["decimals"]``). The
    parameters of each kind are closed: a reader that does not understand one rejects the
    fingerprint at compile time (``profiling.structure.check_transforms``).
    """

    kind: str
    target: str
    inputs: list[str]
    params: dict[str, JSONValue] = Field(default_factory=dict)


class OrderingSpec(_Model):
    """An ordering enforced on generated rows without a transform (format 0.4, ADR-0009).

    ``target`` is at least every ``lower`` column and at most every ``upper`` column. The target
    keeps its own marginal and its slot in the joint model; a generated row that breaks the
    ordering gets a new target value from that marginal truncated to the allowed side of the
    bound (``method``; see ``profiling.structure.redraw``). ``strict`` excludes ties.
    ``source`` and ``constraints`` are informational: where the ordering came from and the
    confirmed constraints or suggestions that state it. A reader that does not know
    ``method`` rejects the fingerprint at compile time.
    """

    target: str
    lower: list[str] = Field(default_factory=list)
    upper: list[str] = Field(default_factory=list)
    method: str = "reflect"
    strict: bool = False
    source: str | None = None
    constraints: list[str] = Field(default_factory=list)


class CalendarSpec(_Model):
    """The weekly pattern of a date column, restored on generated rows (format 0.4, ADR-0012).

    ``column`` is a generated date, timestamp or whole-number column whose values are days
    (``unit``: ``"d"`` for dates, ``"us"`` for timestamps, read as whole UTC days, ``"num"``
    for day numbers). The *slot* of a value is its day number modulo ``period`` (7; day 0 is
    1970-01-01, a Thursday). Right after decoding, transforms and orderings, a row is moved
    by whole days to a slot drawn from row ``slot`` of ``kernel``, a ``period`` x ``period``
    table of probabilities (``method``; see ``profiling.calendar.snap``). ``profile`` is the
    share of rows per slot the kernel aims at. ``anchors`` are the columns the value is tied
    to: a row that equals an anchor before the move equals it afterwards, and a row that is
    before (after) an anchor stays before (after) it. ``base`` is the anchor the value was
    computed from (the base of its ``difference`` transform): the value first takes that
    column's move along, so their gap is kept. A spec without a kernel only follows its
    anchors. Specs run in the listed order, an anchor before the columns tied to it. A reader
    that does not know ``method`` or ``period`` rejects the fingerprint at compile time.
    """

    column: str
    period: int = 7
    unit: str = "d"
    method: str = "transport"
    profile: list[float] = Field(default_factory=list)
    kernel: list[list[float]] = Field(default_factory=list)
    anchors: list[str] = Field(default_factory=list)
    base: str | None = None


class IntradaySpec(_Model):
    """The time of day of a timestamp column, restored on generated rows (ADR-0018).

    ``column`` is a generated timestamp (``unit`` ``"us"``: epoch microseconds, read in UTC
    days; naive or UTC columns only) or a whole-number column that writes a time as
    ``HHMM`` (``unit`` ``"hhmm"``). Values are read as a day and a time of day (microseconds
    since midnight, or minutes since midnight for ``"hhmm"``). Right after the calendars, the
    time of day of each row is replaced, the day is kept:

    * ``model`` and ``profile`` (both or neither): per weekday slot (``slots`` is 1 or 7; slot
      ``j`` holds the days with day number ``j`` modulo 7), ``model`` is a quantile grid of
      the fitted model's time of day (seconds, or minutes, at evenly spaced levels from 0 to
      1) and ``profile`` the source's share of rows in each of ``bins`` equal parts of the day.
      A row at model level ``u`` moves to the profile's quantile at ``u``.
    * ``levels``: heaping, ``[level, weight]`` pairs. With probability ``weight`` the time is
      rounded to the nearest multiple of ``level`` (in the unit of the time of day); a level of
      a whole day means midnight. The rest stays at ``step``.
    * ``step``: every generated time of day is a multiple of it (floored). A ``step`` of a
      whole day means a date stored as a timestamp: every value is at midnight.

    ``anchors`` and ``base`` are those of a calendar: a row equal to an anchor equals it
    afterwards, a row before (after) an anchor stays before (after) it, and a value computed
    from ``base`` first takes that column's move along. A spec without ``model`` keeps the
    time of day as generated (after that move) and only applies ``levels`` and ``step``.
    Specs run in the listed order, an anchor before the columns tied to it. A reader that
    does not know ``method`` or ``unit`` rejects the fingerprint at compile time.
    """

    column: str
    unit: str = "us"
    method: str = "transport"
    step: int = 1
    levels: list[list[float]] = Field(default_factory=list)
    slots: int = 1
    bins: int = 0
    profile: list[list[float]] = Field(default_factory=list)
    model: list[list[float]] = Field(default_factory=list)
    anchors: list[str] = Field(default_factory=list)
    base: str | None = None


class EntityAttribute(_Model):
    """One attribute of an entity group (:class:`EntitySpec`).

    ``values`` and ``state`` name two arrays aligned with the group's ``keys``: for key ``i``,
    ``state[i]`` is ``1`` when the attribute is ``values[i]``, ``2`` when it is empty (null) and
    ``0`` when the table has no entry. ``missing_state`` / ``missing_value`` are the same pair
    for a row whose key is empty.

    A row without an entry keeps the value the model generated when that value is one the
    source rows without an entry hold: a label in ``rest_levels`` (a text array), or an empty
    cell when ``rest_null`` is positive. Any other value belongs to entities that have an
    entry, and is replaced by a draw from ``rest_levels`` with the probabilities
    ``rest_probs`` (an aligned array; with ``rest_null`` they sum to 1). Without
    ``rest_levels`` the generated value is always kept.
    """

    column: str
    values: str
    state: str
    missing_state: int = Field(default=0, ge=0, le=2)
    missing_value: str | None = None
    rest_levels: str | None = None
    rest_probs: str | None = None
    rest_null: float = Field(default=0.0, ge=0.0, le=1.0)


class EntityAnchor(_Model):
    """The column the key of an entity group follows (:class:`EntitySpec`).

    ``values`` and ``state`` are the anchor's value per key, as for an attribute. The anchor
    is not overwritten: a generated row whose key has an entry for *another* anchor value than
    the row holds gets a key drawn among the keys of its own anchor value, by their
    frequencies in the key's marginal (the pooled key ``"__other__"`` when no key has that
    value). Only where the anchor says nothing is it filled in: a row whose anchor is empty
    while its key has a value for it (and no key has an empty one) takes the key's entry, and
    a row whose key is empty takes ``missing_value`` or an empty cell when ``missing_state``
    says so, as an attribute does.
    """

    column: str
    values: str
    state: str
    missing_state: int = Field(default=0, ge=0, le=2)
    missing_value: str | None = None


class EntitySpec(_Model):
    """A key column and the columns that are attributes of the entity it names (format 0.4,
    ADR-0013): each value of ``key`` has one value of each attribute.

    Every column of a group is generated by the model as it would be without the group. The
    group is a step after decoding: the key is made to agree with the ``anchor`` (when there
    is one), then each attribute of a row is replaced by the entry of its key in the group's
    table (``keys`` is a text array of key labels; see :class:`EntityAttribute`), and a row
    without an entry is kept from carrying a value of an entity that has one. Specs are
    listed in the order they run: the key of a group may be an attribute of an earlier one.
    ``method`` is closed: a reader that does not know it rejects the fingerprint at compile
    time.
    """

    key: str
    keys: str
    attributes: list[EntityAttribute] = Field(default_factory=list)
    anchor: EntityAnchor | None = None
    method: str = "lookup"
    source: str | None = None


class SumSpec(_Model):
    """A total and the parts that add up to it (format 0.4, ADR-0014).

    ``total`` is a column, or ``None`` when the parts add up to ``constant`` (shares that sum
    to 1, percentages that sum to 100). ``mode`` says what is computed after decoding
    (``profiling.sums.apply_sums``):

    ``"split"``
        The parts are computed from the total and a composition. Each part with a latent
        (``latents``, hidden columns named ``__share__<part>``) has its share of the total
        modeled in place of itself: the latent has the marginal, the encoding and the slot in
        the joint model, the part has none. With one part there is no latent (the part is a
        copy of the total); with two, only the first part has one and the second is the
        remainder; with more, every part has one and the shares are scaled to add up to 1.
    ``"scale"``
        The parts are modeled columns (they keep their marginals), and their decoded values
        are scaled to add up to the total: the weight of a part is its own decoded value.
    ``"sum"``
        The total is computed as ``sum(signs[i] * parts[i])`` (``signs`` empty: all ``+1``)
        and rounded to ``decimals``; it has no marginal of its own.
    ``"ratio"``
        Nothing adds up: the one part is the total times its hidden ratio (``latents``, one
        column named ``__ratio__<part>``), which is modeled in place of the part (ADR-0023,
        replicate weights). A total of zero gives a part of zero.

    In the first two modes ``rounding`` ``"exact"`` allocates the total in units of
    ``10 ** -decimals`` by the largest-remainder rule, so the parts add up exactly;
    ``"independent"`` rounds each part on its own, as published percentages are, and the sum
    holds within ``tolerance``. ``fallback`` holds the mean share of each part: the weights of
    a row whose own weights are all zero, and the share of the total a missing part takes
    with it.

    ``zero_as_null`` lists the columns of the sum in which an empty cell stands for zero: a
    null input counts as 0 and a computed 0 is written as null. ``tolerance`` is the largest
    ``abs(total - sum)`` that counts as holding when the sum is checked. ``source`` and
    ``constraint`` are informational. A reader that does not know ``mode`` or ``rounding``
    rejects the fingerprint at compile time (``profiling.sums.check_sums``).
    """

    total: str | None = None
    constant: float | None = None
    parts: list[str]
    signs: list[int] = Field(default_factory=list)
    mode: str = "split"
    latents: list[str] = Field(default_factory=list)
    decimals: int | None = None
    rounding: str = "exact"
    tolerance: float = 0.0
    zero_as_null: list[str] = Field(default_factory=list)
    fallback: list[float] = Field(default_factory=list)
    source: str = "detected"
    constraint: str | None = None


class CoordinateSpec(_Model):
    """Two columns that are the halves of a location, modelled as one place (ADR-0017).

    ``latitude`` and ``longitude`` are the two columns (for ``kind="projected"`` the northing
    and the easting, or any planar pair; ``"geographic"`` pairs are in degrees and scale
    east-west distances by the cosine of the latitude). Neither has a marginal, an encoding or
    a slot in the joint model: ``latent`` (``__place__<latitude>``) has them instead, a hidden
    column on ``[0, 1)`` whose value names a cell of the pair's tiling and a position in it.

    ``arrays`` holds the tiling (``method`` ``"cells"``, the only one): the tree (``axis`` per
    node, ``-1`` for a leaf; ``cut``; ``left``, the first child, the second being
    ``left + 1``; ``cell``, the cell of a leaf) and per cell its ``share`` of the rows, the
    ``mean`` and the standard deviations ``sd`` of its density (with ``smoothing``, the
    factor on the rows' variance, and the source precision already applied), their
    correlation ``corr``, and ``atom_share`` and ``atom``: the share of the cell's points
    placed exactly on one location that at least ``min_category_support`` source rows share
    (0: none), and that location. ``bounds`` is the box the cells tile,
    ``[lo, hi]`` of the first column then of the second. Right after decoding, each row's
    place picks a cell, the point is drawn from the cell's normal density truncated to the
    cell, and each coordinate is rounded to its ``decimals`` (``None``: not rounded).
    ``source`` is informational (``"detected"`` or ``"declared"``). A reader that does not know
    ``method`` or ``kind`` rejects the fingerprint at compile time
    (``profiling.coordinates.check_coordinates``).
    """

    latitude: str
    longitude: str
    latent: str
    kind: str = "geographic"
    method: str = "cells"
    decimals: list[int | None] = Field(default_factory=lambda: list[int | None]([None, None]))
    bounds: list[float] = Field(default_factory=list)
    smoothing: float = 1.0
    arrays: dict[str, str] = Field(default_factory=dict)
    source: str = "detected"


class ModelSection(_Model):
    marginals: dict[str, ModelSpec] = Field(default_factory=dict)
    encodings: dict[str, ModelSpec] = Field(default_factory=dict)
    joint: ModelSpec | None = None
    conditional: dict[str, ModelSpec] = Field(default_factory=dict)   # Phase 2
    missingness: dict[str, ModelSpec] = Field(default_factory=dict)
    identifiers: dict[str, ModelSpec] = Field(default_factory=dict)
    constants: dict[str, JSONValue] = Field(default_factory=dict)
    derived: list[DerivedSpec] = Field(default_factory=list)
    #: Structural transforms, in topological order (format 0.3). Empty for older files.
    transforms: list[TransformSpec] = Field(default_factory=list)
    #: Orderings enforced by a truncated redraw of their target (format 0.4). Empty for older
    #: files.
    orderings: list[OrderingSpec] = Field(default_factory=list)
    #: Weekly patterns of date columns, restored after decoding (format 0.4, ADR-0012), in
    #: the order they run. Empty for older files.
    calendars: list[CalendarSpec] = Field(default_factory=list)
    #: Time of day of timestamp columns, restored after the calendars (format 0.5,
    #: ADR-0018), in the order they run. Optional: omitted from the manifest when empty.
    #: Empty for older files.
    intraday: list[IntradaySpec] = Field(default_factory=list)
    #: Entity groups (format 0.4, ADR-0013): attribute columns looked up from a key column, in
    #: the order they run. Empty for older files.
    entities: list[EntitySpec] = Field(default_factory=list)
    #: Reference keys (format 0.4, ADR-0013): how the surrogate values of each ``reference``
    #: column are written. Empty for older files.
    references: dict[str, ModelSpec] = Field(default_factory=dict)
    #: Totals and their parts (format 0.4, ADR-0014), in the order they run after decoding.
    #: Empty for older files.
    sums: list[SumSpec] = Field(default_factory=list)
    #: Coordinate pairs modelled as one place (format 0.5, ADR-0017), decoded first after
    #: the joint model. Optional: omitted from the manifest when empty, so fingerprints without a pair
    #: are unchanged. Empty for older files.
    coordinates: list[CoordinateSpec] = Field(default_factory=list)
    #: Fresh stand-ins for the pooled rows of pseudonymised columns (format 0.5, ADR-0019):
    #: column to a ``rare_pool`` spec. Optional: omitted from the manifest when empty. Empty
    #: for older files and for fits with ``rare_stand_ins="pool"``.
    stand_ins: dict[str, ModelSpec] = Field(default_factory=dict)
    #: Date columns written as whole numbers ``YYYYMMDD`` (format 0.5, ADR-0022): modeled as
    #: dates (the column's ``pattern`` is ``"%Y%m%d"``) and written back as numbers.
    #: Optional: omitted from the manifest when empty, so fingerprints without such a column
    #: are unchanged. A reader that does not know the field refuses a file of its own minor
    #: version that has it; from a newer minor version it drops the field with a warning and
    #: writes day numbers (an engine before 0.2 does).
    date_numbers: list[str] = Field(default_factory=list)
    column_order: list[str] = Field(default_factory=list)
    generation_order: list[str] = Field(
        default_factory=lambda: ["joint", "transforms", "conditional", "identifiers",
                                 "derived", "missingness", "constraints"]
    )

    @model_serializer(mode="wrap")
    def _drop_empty_sections(self, handler: SerializerFunctionWrapHandler) -> Any:
        """The sections added in format 0.5 are written only when they are not empty: a
        fingerprint that uses none of them has the model section of format 0.4, and an
        engine before 0.2 that reads it warns about no field it would not use."""
        out = handler(self)
        if isinstance(out, dict):
            for key in ("intraday", "coordinates", "stand_ins", "date_numbers"):
                if not out.get(key):
                    out.pop(key, None)
        return out


# ---------------------------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------------------------


class ConstraintSpec(_Model):
    id: str
    expression: str
    severity: Severity = Severity.HARD
    enforcement: Enforcement = Enforcement.REJECTION
    tolerance: float = 0.0
    source: Literal["user", "confirmed_suggestion"] = "user"
    description: str | None = None


class SuggestedConstraint(_Model):
    id: str
    expression: str
    family: str                                # "ordering", "bound", "identity", "fd", ...
    support: int
    violations: int = 0
    candidates_screened: int = 1
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_label: Literal["low", "medium", "high"] = "low"
    evidence: dict[str, JSONValue] = Field(default_factory=dict)


class ConstraintsSection(_Model):
    confirmed: list[ConstraintSpec] = Field(default_factory=list)
    suggested: list[SuggestedConstraint] = Field(default_factory=list)


# ---------------------------------------------------------------------------------------------
# Targets (stored in targets/*.json, summarised here)
# ---------------------------------------------------------------------------------------------


class Target(_Model):
    """One measured property of the source, with uncertainty and tolerance."""

    id: str
    metric: str                                # registry key, e.g. "univariate.wasserstein"
    columns: list[str]
    value: JSONValue                           # scalar, list or dict depending on metric
    ci: tuple[float, float] | None = None
    tolerance: float | None = None
    params: dict[str, JSONValue] = Field(default_factory=dict)
    family: str = ""                           # partition unit, e.g. "bivariate.spearman"


class TargetSet(_Model):
    kind: Literal["calibration", "sealed"]
    targets: list[Target] = Field(default_factory=list)


CALIBRATION_REF: Final = "targets/calibration.json"
SEALED_REF: Final = "targets/sealed.json"


class TargetsSection(_Model):
    # Fixed paths: a manifest cannot redirect calibration to the sealed file (or vice versa).
    calibration_ref: Literal["targets/calibration.json"] = CALIBRATION_REF
    sealed_ref: Literal["targets/sealed.json"] = SEALED_REF
    seal_hash: str                             # sha256 of sealed.json bytes, committed at fit
    n_calibration: int = 0
    n_sealed: int = 0
    sealed_families: list[str] = Field(default_factory=list)
    sealed_fraction: float = Field(default=0.3, ge=0.0, le=1.0)
    partition_seed: int = 0


# ---------------------------------------------------------------------------------------------
# Provenance / generation defaults / reserved sections
# ---------------------------------------------------------------------------------------------


def _utcnow() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class Provenance(_OpenModel):
    created_at: str = Field(default_factory=_utcnow)
    engine_version: str = __version__
    dependencies: dict[str, str] = Field(default_factory=dict)
    config: dict[str, JSONValue] = Field(default_factory=dict)
    config_hash: str | None = None
    fit_seed: int | None = None
    lineage: list[dict[str, JSONValue]] = Field(default_factory=list)   # mutate/merge parents


class GenerationDefaults(_Model):
    default_seed: int = 42
    chunk_size: int = 100_000
    max_rejection_rounds: int = 50


class ReservedSection(_OpenModel):
    """Placeholder for stage-2+ sections (temporal, population, relational)."""

    enabled: bool = False

    # Declared so type checkers accept the extra (``extra="allow"``) fields; pydantic's
    # synthesized signature only lists ``enabled``.
    def __init__(self, /, **data: Any) -> None:
        super().__init__(**data)


#: first format version with ``model.transforms`` (ADR-0005)
TRANSFORMS_SINCE: Final = (0, 3)
#: first format version with ``model.orderings`` and signed ``difference`` latents (ADR-0009)
ORDERINGS_SINCE: Final = (0, 4)
#: first format version with ``model.calendars`` (ADR-0012)
CALENDARS_SINCE: Final = (0, 4)
#: first format version with the ``pseudonym`` column role (ADR-0010)
PSEUDONYM_SINCE: Final = (0, 4)
#: first format version with ``model.entities``, ``model.references`` and the ``reference``
#: column role (ADR-0013)
ENTITIES_SINCE: Final = (0, 4)
#: first format version with ``model.sums`` (ADR-0014)
SUMS_SINCE: Final = (0, 4)
#: first format version with ``model.intraday`` (ADR-0018)
INTRADAY_SINCE: Final = (0, 5)
#: first format version with ``model.coordinates`` (ADR-0017)
COORDINATES_SINCE: Final = (0, 5)
#: first format version with ``model.stand_ins`` (ADR-0019)
STAND_INS_SINCE: Final = (0, 5)
#: first format version with ``model.date_numbers`` (ADR-0022)
DATE_NUMBERS_SINCE: Final = (0, 5)
#: first format version with the ``copy`` transform kind, near-copies (ADR-0021)
COPIES_SINCE: Final = (0, 5)
#: first format version with the sum mode ``ratio``, replicate weights (ADR-0023)
RATIOS_SINCE: Final = (0, 5)
#: first format version with section format 2 of a ``panel`` temporal section (ADR-0026)
PANEL_FORMAT_2_SINCE: Final = (0, 5)
#: first format version with ``requires``, the features a reader must know (ADR-0028)
REQUIRES_SINCE: Final = (0, 5)


def _version_tuple(version: str) -> tuple[int, int] | None:
    parts = str(version).split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        return None
    return int(parts[0]), int(parts[1])


class Manifest(_Model):
    fingerprint_version: str = FORMAT_VERSION
    #: The features a reader must know to generate from this file (format 0.5, ADR-0028),
    #: sorted. Computed from the content whenever the manifest is serialised
    #: (``ectype.fingerprint.features.required_features``) and written only when not empty.
    requires: list[str] = Field(default_factory=list)
    dataset: DatasetInfo
    columns: list[ColumnSchema]
    disclosure_policy: DisclosurePolicySpec
    disclosure_diagnostics: DisclosureDiagnostics = Field(default_factory=DisclosureDiagnostics)
    model: ModelSection = Field(default_factory=ModelSection)
    constraints: ConstraintsSection = Field(default_factory=ConstraintsSection)
    targets: TargetsSection
    diagnostics: dict[str, JSONValue] = Field(default_factory=dict)
    provenance: Provenance = Field(default_factory=Provenance)
    generation: GenerationDefaults = Field(default_factory=GenerationDefaults)
    temporal: ReservedSection | None = None
    population: ReservedSection | None = None
    relational: ReservedSection | None = None
    extensions: dict[str, JSONValue] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def _write_requires(self, handler: SerializerFunctionWrapHandler) -> Any:
        """``requires`` is what the content needs (ADR-0028), written only when not empty."""
        from ectype.fingerprint.features import required_features

        out = handler(self)
        if isinstance(out, dict):
            names = sorted(set(self.requires) | set(required_features(self)))
            if names:
                out["requires"] = names
            else:
                out.pop("requires", None)
        return out

    @model_validator(mode="after")
    def _features_need_their_version(self) -> Manifest:
        """A manifest may not use a feature newer than the version it declares: a reader of
        that version would reject it, so the file is mislabeled. (Unparsable versions are
        reported by the container's version check.)"""
        parsed = _version_tuple(self.fingerprint_version)
        if parsed is None:
            return self
        if self.requires and parsed < REQUIRES_SINCE:
            raise ValueError(
                f"the field 'requires' requires fingerprint_version >= "
                f"{'.'.join(map(str, REQUIRES_SINCE))} (the manifest declares "
                f"{self.fingerprint_version})")
        if self.model.transforms and parsed < TRANSFORMS_SINCE:
            raise ValueError(
                f"model.transforms requires fingerprint_version >= "
                f"{'.'.join(map(str, TRANSFORMS_SINCE))} (the manifest declares "
                f"{self.fingerprint_version})")
        if parsed < ORDERINGS_SINCE:
            since = ".".join(map(str, ORDERINGS_SINCE))
            if self.model.orderings:
                raise ValueError(
                    f"model.orderings requires fingerprint_version >= {since} (the manifest "
                    f"declares {self.fingerprint_version})")
            if any(t.params.get("signed") for t in self.model.transforms):
                raise ValueError(
                    f"a signed difference transform requires fingerprint_version >= {since} "
                    f"(the manifest declares {self.fingerprint_version})")
        if self.model.calendars and parsed < CALENDARS_SINCE:
            raise ValueError(
                f"model.calendars requires fingerprint_version >= "
                f"{'.'.join(map(str, CALENDARS_SINCE))} (the manifest declares "
                f"{self.fingerprint_version})")
        if self.model.intraday and parsed < INTRADAY_SINCE:
            raise ValueError(
                f"model.intraday requires fingerprint_version >= "
                f"{'.'.join(map(str, INTRADAY_SINCE))} (the manifest declares "
                f"{self.fingerprint_version})")
        if self.model.sums and parsed < SUMS_SINCE:
            raise ValueError(
                f"model.sums requires fingerprint_version >= "
                f"{'.'.join(map(str, SUMS_SINCE))} (the manifest declares "
                f"{self.fingerprint_version})")
        if self.model.coordinates and parsed < COORDINATES_SINCE:
            raise ValueError(
                f"model.coordinates requires fingerprint_version >= "
                f"{'.'.join(map(str, COORDINATES_SINCE))} (the manifest declares "
                f"{self.fingerprint_version})")
        if self.model.stand_ins and parsed < STAND_INS_SINCE:
            raise ValueError(
                f"model.stand_ins requires fingerprint_version >= "
                f"{'.'.join(map(str, STAND_INS_SINCE))} (the manifest declares "
                f"{self.fingerprint_version})")
        if self.model.date_numbers and parsed < DATE_NUMBERS_SINCE:
            raise ValueError(
                f"model.date_numbers requires fingerprint_version >= "
                f"{'.'.join(map(str, DATE_NUMBERS_SINCE))} (the manifest declares "
                f"{self.fingerprint_version})")
        if any(t.kind == "copy" for t in self.model.transforms) and parsed < COPIES_SINCE:
            raise ValueError(
                f"a copy transform requires fingerprint_version >= "
                f"{'.'.join(map(str, COPIES_SINCE))} (the manifest declares "
                f"{self.fingerprint_version})")
        if any(x.mode == "ratio" for x in self.model.sums) and parsed < RATIOS_SINCE:
            raise ValueError(
                f"a sum of mode 'ratio' requires fingerprint_version >= "
                f"{'.'.join(map(str, RATIOS_SINCE))} (the manifest declares "
                f"{self.fingerprint_version})")
        temporal = (self.temporal.model_extra or {}) if self.temporal is not None else {}
        panel_format = temporal.get("format")
        if (temporal.get("kind") == "panel" and isinstance(panel_format, int)
                and panel_format >= 2 and parsed < PANEL_FORMAT_2_SINCE):
            raise ValueError(
                f"a panel section of format {panel_format} requires fingerprint_version >= "
                f"{'.'.join(map(str, PANEL_FORMAT_2_SINCE))} (the manifest declares "
                f"{self.fingerprint_version})")
        pseudonyms = [c.name for c in self.columns if c.role == Role.PSEUDONYM]
        if pseudonyms and parsed < PSEUDONYM_SINCE:
            raise ValueError(
                f"the 'pseudonym' column role (column(s) {pseudonyms}) requires "
                f"fingerprint_version >= {'.'.join(map(str, PSEUDONYM_SINCE))} (the "
                f"manifest declares {self.fingerprint_version})")
        references = [c.name for c in self.columns if c.role == Role.REFERENCE]
        if parsed < ENTITIES_SINCE:
            since = ".".join(map(str, ENTITIES_SINCE))
            if self.model.entities or self.model.references:
                raise ValueError(
                    f"model.entities and model.references require fingerprint_version >= "
                    f"{since} (the manifest declares {self.fingerprint_version})")
            if references:
                raise ValueError(
                    f"the 'reference' column role (column(s) {references}) requires "
                    f"fingerprint_version >= {since} (the manifest declares "
                    f"{self.fingerprint_version})")
        return self

    @model_validator(mode="after")
    def _references_are_counts(self) -> Manifest:
        """A reference column is modeled by the number of rows that share its value
        (ADR-0013): a discrete column with a surrogate-key spec."""
        bad = [c.name for c in self.columns if c.role == Role.REFERENCE
               and c.logical_type != LogicalType.DISCRETE]
        if bad:
            raise ValueError(f"reference column(s) {bad} must have logical_type 'discrete'")
        roles = {c.name: c.role for c in self.columns}
        stray = sorted(c for c in self.model.references if roles.get(c) != Role.REFERENCE)
        if stray:
            raise ValueError(f"model.references names column(s) {stray} that do not have the "
                             f"role 'reference'")
        return self

    @model_validator(mode="after")
    def _pseudonyms_are_categorical(self) -> Manifest:
        """A pseudonym is a categorical whose labels are tokens (ADR-0010)."""
        bad = [c.name for c in self.columns if c.role == Role.PSEUDONYM
               and c.logical_type != LogicalType.CATEGORICAL]
        if bad:
            raise ValueError(f"pseudonym column(s) {bad} must have logical_type "
                             f"'categorical'")
        return self

    def column(self, name: str) -> ColumnSchema:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


_M = TypeVar("_M", bound=BaseModel)
_MAX_STRIP_ROUNDS = 32


def validate_lenient(model: type[_M], raw: Any, *, lenient: bool, what: str) -> _M:
    """Validate ``raw`` against ``model``.

    Strict unless ``lenient`` (a newer *minor* format version, design section 4.4): then keys
    the model does not know are stripped (recursively) before validation and reported with
    ``warnings.warn``. Any other validation problem raises ``FingerprintError``.
    """
    from ectype.errors import FingerprintError

    stripped: list[str] = []
    for _ in range(_MAX_STRIP_ROUNDS):
        try:
            obj = model.model_validate(raw)
            break
        except ValidationError as e:
            extra = [err["loc"] for err in e.errors() if err["type"] == "extra_forbidden"]
            if not lenient or not extra or len(extra) != len(e.errors()):
                raise FingerprintError(f"{what} failed schema validation:\n{e}") from None
            for loc in extra:
                if _drop_path(raw, loc):
                    stripped.append(".".join(str(x) for x in loc))
    else:  # pragma: no cover - pathological nesting
        raise FingerprintError(f"{what} failed schema validation: too many unknown fields")
    if stripped:
        warnings.warn(
            f"{what} was written by a newer minor format version; ignoring unknown "
            f"field(s): {', '.join(sorted(stripped))}", UserWarning, stacklevel=3)
    return obj


def _drop_path(raw: Any, loc: tuple[int | str, ...]) -> bool:
    node = raw
    for key in loc[:-1]:
        if isinstance(node, dict) and key in node:
            node = node[key]
        elif isinstance(node, list) and isinstance(key, int) and 0 <= key < len(node):
            node = node[key]
        else:
            return False
    if isinstance(node, dict) and loc and loc[-1] in node:
        del node[loc[-1]]
        return True
    return False


def manifest_json_schema() -> dict[str, Any]:
    """The published JSON Schema for ``manifest.json``."""
    schema = Manifest.model_json_schema()
    schema["$id"] = f"urn:ectype:manifest:{FORMAT_VERSION}"
    schema["title"] = "ectype fingerprint manifest"
    return schema
