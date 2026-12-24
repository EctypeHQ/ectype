"""The profile report's own view of a fingerprint: plain data, no engine types.

This module is the contract between the two halves of the report (ADR-0016):

* :mod:`ectype.reporting.adapter` is the only module that knows the fingerprint: manifest
  field names, model kinds, array names, diagnostics. It turns a fingerprint into a
  :class:`ReportView`.
* :mod:`ectype.reporting.findings`, :mod:`ectype.reporting.charts` and
  :mod:`ectype.reporting.render` only ever see a :class:`ReportView`. They import nothing from
  the engine (``tests/report/test_report_boundary.py`` enforces it).

Rules for everything in this file
---------------------------------
* Standard library only. Every field is a ``str``, ``int``, ``float``, ``bool``, ``None``, a
  list of those, or another dataclass of this module, so a view converts to JSON with
  :func:`dataclasses.asdict` and can be written by hand in a test.
* Every field has a default, and "not known" is always representable (``None`` or empty): the
  adapter fills what it could read and the renderer must cope with anything missing.
* Strings that come from the fingerprint (column names, labels, notes, expressions, kinds) are
  carried verbatim. They are untrusted: the renderer escapes all of them.
* Raw vocabulary (a role, a logical type, a model kind, a measure) is carried as the string the
  fingerprint holds. The renderer has friendly names for the ones it knows and shows any other
  as it is, so a new kind never needs a change here.
* Shares are fractions in ``[0, 1]``. Dates and durations are numbers in a stated unit.

Adding a field is free. Renaming or removing one, or changing its meaning, needs
:data:`VIEW_VERSION` raised and the renderer updated in the same change.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

#: version of this view model (not of the fingerprint format, which the report never changes)
VIEW_VERSION = 1

# -- vocabulary the adapter normalises to (anything else is passed through as found) ----------

#: how a column is produced, in the report's words (:attr:`ColumnView.handling`)
HANDLINGS = (
    "modeled",        # has a fitted column model of its own
    "computed",       # a formula of another column (a derived column or an identity)
    "offset",         # another column plus or minus a modeled gap (a difference)
    "share",          # a modeled share of a total (a part of a split sum)
    "total",          # the sum of its parts
    "identifier",     # unique key: regenerated, nothing of it is stored
    "reference",      # repeating key: its group sizes are modeled, values are issued fresh
    "pseudonym",      # modeled, labels replaced by stand-in tokens
    "constant",       # one value
    "excluded",       # left out of the model (free text, structured strings)
    "unknown",        # a role or arrangement this version of the report does not know
)

#: what a histogram's axis measures (:attr:`Histogram.axis`)
AXES = ("number", "date", "duration", "share")


# -- small pieces -----------------------------------------------------------------------------


@dataclass
class Fact:
    """One labelled value, already worded by the adapter only where the value is a raw string
    of the fingerprint (a version, a policy name); numbers stay numbers in ``number``."""

    label: str = ""
    text: str = ""                    # the value as text, when it is text
    number: float | None = None       # the value as a number, when it is one
    unit: str = ""                    # "", "share", "rows", "columns", "date:<unit>", ...
    note: str = ""


@dataclass
class Unread:
    """Something in the fingerprint the adapter did not interpret.

    The page lists every one of these ("a section this version of the report does not
    describe"), so nothing is dropped silently. ``where`` is a dotted location such as
    ``model.marginals.price`` or ``model.widgets``; ``what`` says what was found there
    (``"unknown model kind 'beta_prime'"``, ``"unknown section"``); ``entries`` is how many
    items it holds when that is countable; ``reason`` is the error text when reading failed.
    """

    where: str = ""
    what: str = ""
    entries: int | None = None
    reason: str = ""
    column: str | None = None


# -- distributions ----------------------------------------------------------------------------


@dataclass
class Atom:
    """A point mass: one exact value that holds ``share`` of the non-missing rows."""

    value: float = 0.0
    share: float = 0.0


@dataclass
class Histogram:
    """A numeric, date or duration distribution rebuilt from the fitted column model.

    ``edges`` has one more entry than ``shares``. Bins are evenly spaced in ``edges`` on a
    linear scale, or in ``log10(edges)`` when ``scale == "log"`` (all edges positive then).
    ``shares`` are shares of the non-missing rows *excluding* the ``atoms``, which are drawn as
    separate marks; the shares and the atoms together add up to about 1. ``quantiles`` are
    ``(probability, value)`` pairs of the whole distribution, atoms included, and always
    contain 0.05, 0.25, 0.5, 0.75 and 0.95 when the model could be evaluated.

    ``axis`` says what the values are: ``"number"``; ``"date"`` (epoch values in ``unit``:
    ``"d"`` days, ``"ms"``, ``"us"`` or ``"ns"``); ``"duration"`` (a length of time in
    ``unit``); ``"share"`` (a fraction of a total). ``low`` and ``high`` are the ends of the
    stored range; with ``clipped`` they are the policy's clip points, not the true extremes.

    A column whose model holds a single value has no bins: ``edges`` and ``shares`` are empty
    and ``atoms`` is that one value with share 1.
    """

    edges: list[float] = field(default_factory=list)
    shares: list[float] = field(default_factory=list)
    scale: str = "linear"
    axis: str = "number"
    unit: str = ""
    atoms: list[Atom] = field(default_factory=list)
    n_atoms: int = 0                         # all point masses the model holds (atoms: largest)
    heap_steps: list[float] = field(default_factory=list)   # values heap on multiples of these
    quantiles: list[list[float]] = field(default_factory=list)
    mean: float | None = None
    sd: float | None = None
    low: float | None = None
    high: float | None = None
    clipped: bool = False
    integer: bool = False
    decimals: int | None = None


@dataclass
class Level:
    """One bar of a :class:`Levels` chart. ``kind`` is ``"level"`` (a value of the column),
    ``"pooled"`` (the bucket the policy pooled rare values into) or ``"rest"`` (the levels the
    page does not list one by one, added up)."""

    label: str = ""
    share: float = 0.0
    kind: str = "level"
    count: int | None = None                 # "rest": how many levels are added up


@dataclass
class Levels:
    """A distribution over labelled values: categories, booleans, integers with few values.

    ``bars`` are the largest levels first (or in value order when ``ordered``), then a
    ``"rest"`` bar when there are more, then the ``"pooled"`` bar when the policy pooled rare
    values. ``n_levels`` counts the stored levels without the pooled bucket; ``n_pooled`` is
    how many source values were pooled (``None`` when not recorded). With ``stand_ins`` the
    labels are stand-in tokens, not source values.
    """

    bars: list[Level] = field(default_factory=list)
    n_levels: int | None = None
    n_pooled: int | None = None
    pooled_share: float | None = None
    ordered: bool = False
    stand_ins: bool = False


# -- columns ----------------------------------------------------------------------------------


@dataclass
class TimeOfDay:
    """The time of day of a timestamp column, or of a number that writes a time as ``HHMM``
    (``clock`` ``"timestamp"`` or ``"hhmm"``), as the engine restores it on generated rows.

    ``step`` is the resolution every value is on, in seconds (``86400`` for a date stored as a
    timestamp, then ``date_only``). ``heaping`` lists ``(level in seconds, share of rows)``:
    rows rounded to a coarser time (a level of ``86400`` is midnight). ``hour_shares`` is the
    share of rows per hour of the day, 0 to 23 (empty when no shape is stored); with
    ``by_weekday`` the engine keeps a shape per weekday and these are their mean. ``follows``
    names the column whose time of day this one takes along instead of a shape of its own.
    """

    clock: str = "timestamp"
    step: float | None = None
    date_only: bool = False
    heaping: list[list[float]] = field(default_factory=list)
    hour_shares: list[float] = field(default_factory=list)
    by_weekday: bool = False
    follows: str | None = None


@dataclass
class ColumnView:
    """One source column.

    At most one of ``histogram`` and ``levels`` is set; both are ``None`` when the fingerprint
    holds no distribution for the column (an identifier, a constant, a computed or excluded
    column, a model kind the adapter cannot evaluate). ``chart_of`` says what the chart shows
    when it is not the column's own values: ``"gap"`` (the gap to ``inputs[0]`` of an
    ``offset`` column), ``"share"`` (the share of ``inputs[0]``, its total) or ``"group
    sizes"`` (rows per key of a ``reference`` column). ``chart_note`` is a caveat about the
    chart, in a sentence (for example that the model kind is unknown and the chart was drawn
    from stored quantiles).
    """

    name: str = ""
    index: int = 0                            # position in the source table, from 0
    logical_type: str = ""                    # as stored: "continuous", "categorical", ...
    role: str = ""                            # as stored: "feature", "pseudonym", ...
    handling: str = "unknown"                 # one of HANDLINGS
    dtype: str = ""                           # physical type of the source column
    missing: float | None = None              # share of rows that are empty
    distinct: int | None = None               # approximate (the policy may coarsen it)
    model_kind: str | None = None             # kind of the fitted column model, as stored
    slab_kind: str | None = None              # for a mixed model: the kind of its smooth part
    histogram: Histogram | None = None
    levels: Levels | None = None
    chart_of: str = ""                        # "", "gap", "share", "group sizes"
    chart_note: str = ""
    formula: str = ""                         # computed / offset / total: how it is computed
    inputs: list[str] = field(default_factory=list)      # columns it is computed from
    gap_sign: int = 0                         # offset: +1 (input + gap) or -1 (input - gap)
    constant: str | None = None               # the single value of a constant column
    conditional_on: str | None = None         # modeled given this column (a tree of tables)
    low: float | None = None                  # stored range (policy-clipped), numbers and dates
    high: float | None = None
    unit: str = ""                            # epoch unit of a date column
    is_date: bool = False                     # a date without a time of day
    integer: bool = False
    decimals: int | None = None
    pattern: str | None = None                # shape of a structured string, e.g. "99-AAA"
    confidence: float | None = None           # of the inferred type and role
    overridden: bool = False                  # type or role set by the user
    personal: bool = False                    # the engine judged it personal-looking
    stand_in_style: str | None = None         # how a pseudonym's tokens are built, as stored
    notes: list[str] = field(default_factory=list)       # the engine's notes, verbatim
    unread: list[Unread] = field(default_factory=list)   # what could not be read about it
    time_of_day: TimeOfDay | None = None      # ADR-0018: how its time of day is restored


# -- relationships ----------------------------------------------------------------------------


@dataclass
class Pair:
    """Association between two columns. ``strength`` is in ``[0, 1]`` on ``measure`` (as
    stored: ``"spearman"``, ``"cramers_v"``, ``"correlation_ratio"``, ...). ``sign`` is +1 or
    -1 when the direction is known (rank correlations), else 0. ``explained_by`` names a
    structure the engine found that accounts for the pair (``"sum"``, ``"computed"``,
    ``"offset"``, ``"entity"``, ``"ordering"``), or is empty."""

    a: str = ""
    b: str = ""
    measure: str = ""
    strength: float = 0.0
    sign: int = 0
    explained_by: str = ""
    #: index into :attr:`Relationships.groups` when ``a`` (``b``) stands for a group of
    #: near-identical columns: the pair is then the strongest between the two sides
    a_group: int | None = None
    b_group: int | None = None
    collapsed: int = 0                        # weaker pairs between the same two sides, left out


@dataclass
class ColumnGroup:
    """Columns that carry almost the same information: every measured pair among them is at
    least ``weakest`` strong. The page states the group once instead of each of its pairs.
    ``explained_by`` is set when one structure accounts for all of it (see :class:`Pair`)."""

    columns: list[str] = field(default_factory=list)
    weakest: float | None = None
    measure: str = ""                         # the measure of its pairs when they share one
    explained_by: str = ""


@dataclass
class Matrix:
    """Pairwise association strengths of a few columns (``values[i][j]`` for
    ``columns[i]``, ``columns[j]``; symmetric, diagonal 1). The adapter caps its size."""

    columns: list[str] = field(default_factory=list)
    values: list[list[float]] = field(default_factory=list)


@dataclass
class Relationships:
    #: strongest first, capped; pairs inside one of ``groups`` are left out, and of the pairs
    #: between two groups (or a group and a column) only the strongest is kept
    pairs: list[Pair] = field(default_factory=list)
    groups: list[ColumnGroup] = field(default_factory=list)
    n_pairs: int | None = None                # pairs the engine measured in all
    n_columns: int | None = None              # columns that took part
    n_notable: int | None = None              # pairs above the engine's own threshold
    threshold: float | None = None
    matrix: Matrix | None = None
    joint_kind: str | None = None             # model of how columns move together, as stored
    joint_columns: int | None = None
    joint_facts: list[Fact] = field(default_factory=list)
    #: why the engine fitted this model, in the engine's own words (``diagnostics["joint"]``)
    joint_reason: str | None = None
    #: what the engine limited to keep the fit short, in its own words; None when nothing was
    joint_limit: str | None = None
    #: columns left out of the association screen, with the engine's reason category
    left_out: list[str] = field(default_factory=list)


# -- structure --------------------------------------------------------------------------------


@dataclass
class Ordering:
    """``lower <= target <= upper`` on every generated row. ``how`` is ``"gap"`` (the target
    is ``base`` plus or minus a modeled gap; ``gap`` then holds the gap's distribution),
    ``"redraw"`` (the target keeps its own model and a row that breaks the order is drawn
    again) or the method string found. ``exceptions`` is the share of source rows that break
    it, when recorded; ``signed`` says those rows are reproduced rather than ruled out."""

    target: str = ""
    lower: list[str] = field(default_factory=list)
    upper: list[str] = field(default_factory=list)
    strict: bool = False
    how: str = ""
    base: str | None = None
    gap: Histogram | None = None
    signed: bool = False
    exceptions: float | None = None
    source: str = ""                          # "detected", "suggested", "confirmed", "user"
    constraint: str | None = None


@dataclass
class Computed:
    """A column that is a formula of others. ``family`` is the engine's name for the kind of
    function (``"calendar"``, ``"step"``, ``"periodic"``, ``"identity"``, ``"declared"``)."""

    column: str = ""
    formula: str = ""
    inputs: list[str] = field(default_factory=list)
    family: str = ""
    exceptions: float | None = None           # share of source rows that do not follow it
    segments: int | None = None               # step functions: number of bands
    source: str = ""


@dataclass
class SumRule:
    """A total and its parts. ``total`` is a column, or ``None`` when the parts add up to
    ``constant``. ``mode`` is as stored (``"split"``, ``"scale"``, ``"sum"``); ``mean_shares``
    is each part's mean share of the total, aligned with ``parts`` (empty when not stored)."""

    total: str | None = None
    constant: float | None = None
    parts: list[str] = field(default_factory=list)
    signs: list[int] = field(default_factory=list)
    mode: str = ""
    rounding: str = ""
    mean_shares: list[float] = field(default_factory=list)
    exceptions: float | None = None
    tolerance: float | None = None
    source: str = ""


@dataclass
class EntityAttribute:
    column: str = ""
    entries: int | None = None                # keys that have a value for it
    exceptions: float | None = None           # share of source rows that disagree with their key
    anchor: bool = False                      # the column the key follows, not a looked-up one


@dataclass
class EntityGroup:
    """A key column and the columns that are attributes of the entity it names."""

    key: str = ""
    n_keys: int | None = None
    attributes: list[EntityAttribute] = field(default_factory=list)
    source: str = ""
    key_stand_ins: bool = False


@dataclass
class ReferenceKey:
    """A key that repeats: rows per key are modeled, key values are issued fresh."""

    column: str = ""
    mean_group: float | None = None           # mean rows per key
    max_group: float | None = None
    singletons: float | None = None           # share of keys that occur once
    facts: list[Fact] = field(default_factory=list)


@dataclass
class WeeklyPattern:
    """Share of rows per weekday of a date column, Monday first (seven numbers), or empty when
    the column only follows the columns in ``tied_to``."""

    column: str = ""
    weekday_shares: list[float] = field(default_factory=list)
    tied_to: list[str] = field(default_factory=list)
    period: int = 7


@dataclass
class Constraint:
    """A rule over rows. ``status`` is ``"confirmed"`` (enforced) or ``"suggested"`` (found by
    the engine, not enforced until confirmed)."""

    id: str = ""
    expression: str = ""
    status: str = "suggested"
    family: str = ""
    description: str = ""
    confidence: str = ""                      # "low", "medium", "high"
    support: int | None = None
    violations: int | None = None
    enforcement: str = ""
    #: readable alias of the id, derived from the rule (``ectype.fingerprint.aliases``)
    alias: str = ""


@dataclass
class TemporalSuggestion:
    """A panel, per-entity event sequences or a series the engine found and did not apply
    (``shape`` as stored: ``"panel"``, ``"events"``, ``"series"``)."""

    id: str = ""
    shape: str = ""
    time_col: str = ""
    entity_col: str = ""
    spacing: str = ""                         # "regular" or "irregular", as stored
    cadence: str = ""                         # a duration such as "1d", as stored
    n_entities: int | None = None
    rows_per_entity: list[float] = field(default_factory=list)   # 10th, 50th, 90th percentile
    attributes: int | None = None             # value columns that passed the entity test
    order_columns: int | None = None          # value columns that passed the order test
    confirm: str = ""                         # the profile option that confirms it
    grid: str = ""                            # what each path does to a (entity, period) grid


@dataclass
class NotApplied:
    """A structure the engine considered and turned down, with its reason (verbatim)."""

    kind: str = ""          # "ordering", "computed", "sum", "entity", "weekly", "copy"
    subject: str = ""                         # the columns or expression concerned
    reason: str = ""


@dataclass
class Structure:
    orderings: list[Ordering] = field(default_factory=list)
    #: what a confirmed panel fit found and did (``temporal.panel.describe_panel``)
    panel: list[str] = field(default_factory=list)
    computed: list[Computed] = field(default_factory=list)
    sums: list[SumRule] = field(default_factory=list)
    entities: list[EntityGroup] = field(default_factory=list)
    references: list[ReferenceKey] = field(default_factory=list)
    weekly: list[WeeklyPattern] = field(default_factory=list)
    confirmed: list[Constraint] = field(default_factory=list)
    suggested: list[Constraint] = field(default_factory=list)      # capped; see n_suggested
    n_suggested: int = 0
    suggested_families: list[Fact] = field(default_factory=list)   # family -> count
    temporal: list[TemporalSuggestion] = field(default_factory=list)   # suggested, not applied
    not_applied: list[NotApplied] = field(default_factory=list)    # capped; see n_not_applied
    n_not_applied: int = 0
    mode: str = ""                            # the profiler's structure setting, as stored


# -- privacy ----------------------------------------------------------------------------------


@dataclass
class PersonalColumn:
    """A column the engine treats as personal or as a key. ``handling`` is one of
    ``"pseudonym"``, ``"identifier"``, ``"reference"``, ``"excluded"``."""

    column: str = ""
    handling: str = ""
    style: str = ""                           # stand-in style, as stored ("indexed", "shape")
    reason: str = ""                          # the engine's note on why, verbatim


@dataclass
class PooledColumn:
    column: str = ""
    n_pooled: int | None = None               # source values pooled into the bucket
    share: float | None = None                # share of rows in the bucket


@dataclass
class Privacy:
    policy: str = ""                          # profile name, as stored
    sensitive: bool = False                   # the policy marks the fingerprint as sensitive
    min_category_support: int | None = None
    quantile_resolution: int | None = None
    tail_clip: list[float] = field(default_factory=list)   # [low, high] probabilities
    rare_cell_min: int | None = None
    significant_digits: int | None = None
    identifiers: str = ""                     # identifier rule, as stored ("regenerate")
    smallest_stored_support: int | None = None
    #: what the minimum counts when not rows (ADR-0029): "distinct values of 'store_id'"
    unit: str = ""
    #: what the level protects, and what it does not count (ADR-0029), in sentences
    level: list[str] = field(default_factory=list)
    personal: list[PersonalColumn] = field(default_factory=list)
    pooled: list[PooledColumn] = field(default_factory=list)
    coarse_columns: list[str] = field(default_factory=list)   # stored as mean and spread only
    warnings: list[str] = field(default_factory=list)         # the engine's, verbatim
    other_facts: list[Fact] = field(default_factory=list)     # policy fields not known above


# -- data quality (ADR-0027) ------------------------------------------------------------------


@dataclass
class QualityFinding:
    """One finding of the data quality analysis, as the fingerprint stores it. ``count`` is
    ``None`` when the policy stores it as "fewer than ``below``"; ``share`` is then ``None``
    too. ``text`` is the engine's sentence (column names in backticks). ``weight`` 0 marks a
    finding that is stated and not scored."""

    pillar: str = ""
    check: str = ""
    label: str = ""
    basis: str = ""                           # "cells", "rows", "periods", "entities", ...
    weight: float = 0.0
    columns: list[str] = field(default_factory=list)
    count: int | None = None
    below: int | None = None
    of: int | None = None
    share: float | None = None
    points: float = 0.0
    text: str = ""
    rows: str = "all"                         # "all" or "fit": the rows the check saw


@dataclass
class QualityCheck:
    """A named check: its pillar, what it flags, whether it ran (``"ran"``,
    ``"not_applicable"``, ``"not_run"``) and why not."""

    check: str = ""
    pillar: str = ""
    label: str = ""
    about: str = ""
    basis: str = ""
    weight: float = 0.0
    status: str = ""
    reason: str = ""
    rows: str = "all"


@dataclass
class QualityPillar:
    """One pillar: ``score`` 0 to 100, or ``None`` with ``status`` ``"not_applicable"`` or
    ``"not_measured"`` and the ``reason``. ``R``, ``C``, ``E``, ``K`` are the inputs of the
    score (rows, cells, entities flagged; columns examined)."""

    name: str = ""
    title: str = ""
    question: str = ""
    status: str = ""
    score: int | None = None
    reason: str = ""
    R: float | None = None
    C: float | None = None
    E: float | None = None
    K: int | None = None
    n_findings: int = 0
    n_stated: int = 0


@dataclass
class Quality:
    """The data quality analysis of the source table (``None`` on the view when the
    fingerprint holds none). ``findings`` are in the order the engine stored them: by pillar,
    most points first."""

    pillars: list[QualityPillar] = field(default_factory=list)
    findings: list[QualityFinding] = field(default_factory=list)
    checks: list[QualityCheck] = field(default_factory=list)
    rows: int | None = None
    rows_fit: int | None = None
    min_count: int | None = None
    lowest: str = ""                          # name of the lowest scored pillar
    not_listed: int = 0
    cannot: str = ""                          # what no analysis of a table can see
    error: str = ""                           # the analysis failed at fit time: why


# -- the whole report -------------------------------------------------------------------------


@dataclass
class Overview:
    name: str = ""
    description: str = ""
    rows: int | None = None
    columns: int | None = None                # columns of the source table
    format_version: str = ""
    engine_version: str = ""
    created: str = ""                         # ISO timestamp, as stored
    content_id: str = ""                      # short identity of the fingerprint's content
    policy: str = ""
    fit_seed: int | None = None
    lineage: list[str] = field(default_factory=list)   # operations that produced it, in order
    targets_calibration: int | None = None
    targets_sealed: int | None = None
    older_format: bool = False                # written by an older format than the reader's
    newer_format: bool = False                # written by a newer one (fields may be ignored)
    reader_format: str = ""                   # format version of the engine that read it
    reader_engine: str = ""                   # version of the engine that built the view


@dataclass
class ReportView:
    """Everything the page shows about one fingerprint."""

    view_version: int = VIEW_VERSION
    overview: Overview = field(default_factory=Overview)
    columns: list[ColumnView] = field(default_factory=list)
    relationships: Relationships = field(default_factory=Relationships)
    structure: Structure = field(default_factory=Structure)
    privacy: Privacy = field(default_factory=Privacy)
    #: what the adapter found and did not interpret (never dropped silently)
    unread: list[Unread] = field(default_factory=list)
    #: temporal / population / relational sections that are present, by name
    extra_sections: list[str] = field(default_factory=list)
    #: the data quality analysis of the source table (ADR-0027), when the fingerprint has one
    quality: Quality | None = None

    def column(self, name: str) -> ColumnView | None:
        for c in self.columns:
            if c.name == name:
                return c
        return None

    def all_unread(self) -> list[Unread]:
        """Table-level and column-level unread items together."""
        return [*self.unread, *(u for c in self.columns for u in c.unread)]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# -- comparison of two fingerprints ------------------------------------------------------------


@dataclass
class DriftColumn:
    """One column in a comparison of two fingerprints (``a`` the reference, ``b`` the
    candidate). ``status`` is ``"drifted"`` (some measured property moved by more than
    sampling noise explains), ``"changed"`` (its type, role or category set differs),
    ``"added"`` (only in ``b``), ``"removed"`` (only in ``a``) or ``"steady"``. ``score`` is
    the engine's ranking score (0 when steady); ``worst_metric`` and ``worst_ratio`` describe
    the drifted target furthest beyond its decision threshold (ratio = distance / threshold).
    ``changes`` are sentences about schema changes, ready to print."""

    name: str = ""
    status: str = "steady"
    score: float = 0.0
    n_drifted: int = 0
    worst_metric: str = ""
    worst_ratio: float | None = None
    changes: list[str] = field(default_factory=list)


@dataclass
class DriftPair:
    """A pair of columns whose joint behaviour moved, with the engine's ranking score."""

    a: str = ""
    b: str = ""
    score: float = 0.0
    n_drifted: int = 0
    worst_metric: str = ""


@dataclass
class DriftView:
    """Everything the comparison page shows. ``a`` and ``b`` are the full views of the two
    fingerprints; ``columns`` lists every column of either, most changed first."""

    view_version: int = VIEW_VERSION
    verdict: str = ""                         # "drift", "none" or "inconclusive"
    a: ReportView = field(default_factory=ReportView)
    b: ReportView = field(default_factory=ReportView)
    sensitivity: str = ""                     # as given: "strict", "standard", "lenient", a number
    q: float | None = None                    # false-discovery rate of the decision
    n_targets: int | None = None              # measured properties compared
    n_drifted: int | None = None              # of which drifted
    n_errors: int = 0                         # properties that could not be compared
    only_a: int = 0                           # properties measured only in a
    only_b: int = 0                           # properties measured only in b
    columns: list[DriftColumn] = field(default_factory=list)
    pairs: list[DriftPair] = field(default_factory=list)       # capped; see n_pairs
    n_pairs: int = 0                          # drifted pairs in all
    notes: list[str] = field(default_factory=list)             # the engine's schema notes
    policy_warnings: list[str] = field(default_factory=list)   # verbatim
    unread: list[Unread] = field(default_factory=list)

    def column(self, name: str) -> DriftColumn | None:
        for c in self.columns:
            if c.name == name:
                return c
        return None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "AXES", "HANDLINGS", "VIEW_VERSION", "Atom", "ColumnGroup", "ColumnView", "Computed",
    "Constraint", "DriftColumn", "DriftPair", "DriftView", "EntityAttribute", "EntityGroup",
    "Fact", "Histogram", "Level", "Levels", "Matrix", "NotApplied", "Ordering", "Overview",
    "Pair", "PersonalColumn", "PooledColumn", "Privacy", "Quality", "QualityCheck",
    "QualityFinding", "QualityPillar", "ReferenceKey", "Relationships",
    "ReportView", "Structure", "SumRule", "TimeOfDay", "Unread", "WeeklyPattern",
]
