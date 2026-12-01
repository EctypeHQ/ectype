"""Panel, per-entity event and series suggestions (ADR-0020).

``suggest_temporal`` looks at a table that is about to be fitted as a flat table and says
whether it looks like a *panel* (many rows per entity, ordered in time), a set of per-entity
*event* sequences, or one regular *series*. It never changes the fit: what it finds is written
to ``manifest.diagnostics["temporal"]`` as suggestions, and a suggestion is used only when the
user confirms it by fitting again with ``Profiler(temporal=suggestion)``, exactly as an
inferred constraint becomes binding only when it is confirmed.

Evidence for "``entity_col`` and ``time_col`` make a panel", all of it required:

1. **The key repeats.** At least :data:`MIN_ENTITIES` keys, and at least the policy's
   ``min_category_support`` (the panel model stores summaries over all entities; this keeps
   every one of them backed by as many entities as a category label needs); the median key holds at least
   :data:`MIN_ROWS_PER_ENTITY` rows, and keys with that many rows hold at least
   :data:`MIN_REPEAT_SHARE` of the keyed rows; the key and the time are both filled on at
   least :data:`MIN_FILLED` of the rows.
2. **One row per entity per time.** At most :data:`MAX_DUPLICATE_SHARE` of the rows share
   their (key, time) with another row. A category repeated on many rows of the same day (a
   sales channel, a state) fails here.
3. **The entity carries information that time does not** (the *entity test*). Rows are
   sorted by key and time, and for each value column the mean squared step between
   consecutive rows of a key (on ranks, so a heavy tail does not dominate) is compared with
   the same statistic after the keys are shuffled among rows close in time: blocks of
   :data:`BIN_ROWS` rows in time order, so each shuffled key keeps the real key's spacing
   and only loses which rows are its own. A trend, a season or a table sorted by date gives
   consecutive rows similar values whatever the key; the shuffle keeps all of that and so
   discounts it. A column passes when the real statistic is at most :data:`MAX_RATIO` of the
   shuffled mean and below it by at least :data:`MIN_Z` shuffled standard deviations
   (:data:`N_SHUFFLES` shuffles). For a categorical column the statistic is the share of
   consecutive pairs that differ.
4. **Order within the entity matters, or there are many entities** (the *order test*).
   The same statistic against a shuffle of the order of each key's rows (levels kept) shows
   whether a row follows the previous one, not only its entity's level. With fewer than
   :data:`MIN_ENTITIES_LEVEL_ONLY` keys an order effect is required: a key of a few levels
   with its own level and no history is a category, which the flat model already ties to
   the other columns (ADR-0013 draws the same line at 30 levels). Irregular timestamps
   (events per entity) always need an order effect: rows of a key that share a level but do
   not follow one another are what the flat model and entity groups already describe.

Columns constant within nearly every key (:data:`ATTRIBUTE_SHARE`) are attributes of the
entity (ADR-0013): they are left out of both tests and listed in the reasons.

The shape and the spacing are then those ``detect_temporal_shape(df, time_col, entity_col)``
reports, so a confirmed suggestion fits exactly what was offered: ``"panel"`` (each entity a
regular series, cadence given) or ``"events"`` (irregular timestamps per entity). A table
with no repeating key whose single time column is a regular series with order dependence is
suggested as a ``"series"``.

Nothing about a row or a key is stored: column names, counts of rows and keys (coarsened by
the policy), the cadence, and the test statistics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, cast

import numpy as np
import polars as pl

from ectype.errors import ProfilingError
from ectype.fingerprint.disclosure import coarsen, distinct_kept
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.rng import stream
from ectype.temporal.detect import epoch_us, is_temporal_dtype
from ectype.types import LogicalType, Role

#: evidence thresholds (module docstring)
MIN_ENTITIES = 3
MIN_ENTITIES_LEVEL_ONLY = 30
MIN_ROWS_PER_ENTITY = 3
MIN_REPEAT_SHARE = 0.5
MIN_FILLED = 0.5
MAX_DUPLICATE_SHARE = 0.2
MAX_RATIO = 0.8
MIN_Z = 4.0
N_SHUFFLES = 8
BIN_ROWS = 32
#: a column constant within this share of the keys is an attribute of the entity
ATTRIBUTE_SHARE = 0.9
#: work limits: candidate keys examined, value columns per test, rows per test
MAX_KEY_CANDIDATES = 24
MAX_NUMERIC_VALUES = 16
MAX_CATEGORICAL_VALUES = 8
MAX_CATEGORICAL_LEVELS = 64
MAX_TEST_ROWS = 200_000
#: suggestions kept, and near misses listed
MAX_SUGGESTIONS = 3
MAX_NOT_SELECTED = 10
#: series: at least this many rows, and the detector's confidence
SERIES_MIN_ROWS = 24
SERIES_MIN_CONFIDENCE = 0.9

_NUMERIC = (LogicalType.CONTINUOUS, LogicalType.DISCRETE)
_CATEGORY = (LogicalType.CATEGORICAL, LogicalType.BOOLEAN)


@dataclass
class ColumnEvidence:
    """One value column's test: the real statistic, the shuffled mean and spread, and the
    ratio and z score of the real against the shuffled."""

    column: str
    kind: str                         # "numeric" (ranks) or "categorical" (share changed)
    observed: float
    shuffled: float
    shuffled_sd: float
    ratio: float
    z: float
    passed: bool


@dataclass
class TemporalSuggestion:
    """A detected temporal shape, offered and not applied. Confirm it with
    ``Profiler(temporal=suggestion)`` (or ``temporal=suggestion.option()``)."""

    id: str
    shape: str                        # "panel", "events" or "series"
    time_col: str
    entity_col: str | None
    spacing: str                      # "regular" or "irregular"
    cadence: str | None               # polars duration of a regular shape ("1d", "1mo")
    regularity: float                 # share of steps one cadence apart
    n_rows: int
    n_entities: int | None
    rows_per_entity: list[float] = field(default_factory=list)   # 10th, 50th, 90th percentile
    duplicate_share: float = 0.0      # rows that share (entity, time) with another row
    entity_test: list[ColumnEvidence] = field(default_factory=list)
    order_test: list[ColumnEvidence] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def option(self) -> dict[str, Any]:
        """The ``Profiler(temporal=...)`` value that confirms this suggestion."""
        out: dict[str, Any] = {"time_col": self.time_col}
        if self.entity_col is not None:
            out["entity_col"] = self.entity_col
        return out

    def cli_option(self) -> str:
        """The ``ectype profile --temporal`` value that confirms this suggestion."""
        opt = self.option()
        return ",".join(f"{k.removesuffix('_col')}={opt[k]}" for k in ("time_col", "entity_col")
                        if k in opt)

    def summary(self) -> str:
        what = {"panel": "a panel", "events": "event sequences per entity",
                "series": "one time series"}.get(self.shape, self.shape)
        parts = [f"looks like {what}: time {self.time_col!r}"]
        if self.entity_col is not None:
            parts.append(f"entity {self.entity_col!r} ({self.n_entities} entities, "
                         f"median {self.rows_per_entity[1]:g} rows each)"
                         if len(self.rows_per_entity) == 3 else f"entity {self.entity_col!r}")
        parts.append(f"{self.spacing} spacing" + (f", every {self.cadence}"
                                                   if self.cadence else ""))
        return ", ".join(parts)

    def what_for(self, fit: str = "--temporal") -> str:
        """What confirming the suggestion is for, in plain words (ADR-0020, addendum): what the
        temporal model gives and that nothing changes otherwise, with no claim that it is
        better. ``fit`` is the command or option the ``--temporal`` value follows."""
        per = " per entity" if self.entity_col is not None else ""
        return (f"For time-ordered output{per}, fit with {fit} {self.cli_option()} (then "
                f"generate with `ectype timeseries`). The table model is unchanged if you do "
                f"nothing.")

    def grid_note(self, data: str = "DATA") -> str | None:
        """For a regular panel whose source has one row per (entity, period): what ordinary
        generation does to that grid and the exact options that keep it (ADR-0026, D).
        ``None`` for other suggestions. ``data`` names the table in the command line."""
        if self.shape != "panel" or self.entity_col is None or self.duplicate_share > 0:
            return None
        return grid_note(self.entity_col, self.time_col, self.cadence, self.cli_option(),
                         data)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        note = self.grid_note()
        if note:
            out["grid"] = note            # read by the profile report (ADR-0026, D)
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TemporalSuggestion:
        known = set(cls.__dataclass_fields__)
        args = {k: v for k, v in d.items() if k in known}
        for key in ("entity_test", "order_test"):
            args[key] = [ColumnEvidence(**{k: v for k, v in e.items()
                                           if k in ColumnEvidence.__dataclass_fields__})
                         for e in args.get(key, [])]
        return cls(**args)


# ---------------------------------------------------------------------------------------------
# the two shuffle tests
# ---------------------------------------------------------------------------------------------


#: the name of one period at a cadence
PERIOD_NAMES = {"1d": "day", "7d": "week", "1w": "week", "1mo": "month", "3mo": "quarter",
                "6mo": "half-year", "1y": "year", "1h": "hour", "1m": "minute"}


def grid_note(entity_col: str, time_col: str, cadence: str | None, cli_option: str,
              data: str = "DATA") -> str:
    """The plain statement of what each path guarantees for a table with one row per
    (entity, period) (ADR-0026, D)."""
    period = PERIOD_NAMES.get(cadence or "", f"{time_col} (every {cadence})" if cadence
                              else time_col)
    return (f"This table has one row per {entity_col} per {period}. Ordinary generation "
            f"(Generator.generate, `ectype generate`) draws rows independently and will "
            f"produce duplicate and missing {entity_col}-{period} pairs. To keep one row per "
            f"{entity_col} per {period}: in Python, fit with "
            f"ectype.Profiler(temporal=fp.temporal_suggestions[0]) and generate with "
            f"ectype.generate_temporal(fp); on the command line, ectype profile {data} -o "
            f"OUT.dfp --temporal {cli_option}, then ectype timeseries OUT.dfp -o "
            f"OUT.parquet. The panel model keeps the grid and each {entity_col}'s course over "
            f"time, models only the time, entity and numeric value columns, and its rows are "
            f"easier to tell from real rows than ordinary generation's; run ectype validate "
            f"on the output.")


@dataclass
class _Values:
    names: list[str]
    kinds: list[str]
    x: np.ndarray                     # rows x columns: ranks in [0, 1] or category codes; NaN


def _value_matrix(df: pl.DataFrame, numeric: Sequence[str], categorical: Sequence[str]
                  ) -> _Values:
    cols, kinds = [], []
    for c in numeric:
        s = df[c].cast(pl.Float64)
        r = s.rank("average")
        n = s.drop_nulls().len()
        if n < 2:
            continue
        cols.append((r / n).fill_null(float("nan")).to_numpy().astype(np.float64))
        kinds.append("numeric")
    names = [c for c in numeric if df[c].drop_nulls().len() >= 2]
    for c in categorical:
        codes = df[c].cast(pl.String).rank("dense").cast(pl.Float64)
        cols.append(codes.fill_null(float("nan")).to_numpy().astype(np.float64))
        kinds.append("categorical")
        names.append(c)
    x = np.column_stack(cols) if cols else np.zeros((df.height, 0))
    return _Values(names, kinds, x)


def _step_stat(x: np.ndarray, kinds: Sequence[str], same: np.ndarray) -> np.ndarray:
    """Per column, over consecutive rows of one entity (``same[i]``: row i+1 follows row i in
    its entity): mean squared rank step, or the share of category changes."""
    a, b = x[:-1][same], x[1:][same]
    ok = np.isfinite(a) & np.isfinite(b)
    out = np.full(x.shape[1], np.nan)
    for j, k in enumerate(kinds):
        m = ok[:, j]
        if m.sum() < 10:
            continue
        d = a[m, j] - b[m, j]
        out[j] = float(np.mean(d * d)) if k == "numeric" else float(np.mean(d != 0))
    return out


def _ordered_stat(key: np.ndarray, sort_key: np.ndarray, x: np.ndarray,
                  kinds: Sequence[str]) -> np.ndarray:
    order = np.lexsort((sort_key, key))
    k = key[order]
    return _step_stat(x[order], kinds, k[1:] == k[:-1])


def _evidence(names: Sequence[str], kinds: Sequence[str], obs: np.ndarray,
              shuffled: np.ndarray) -> list[ColumnEvidence]:
    out = []
    for j, name in enumerate(names):
        o = float(obs[j])
        sh = shuffled[:, j]
        sh = sh[np.isfinite(sh)]
        if not np.isfinite(o) or sh.size < 2:
            continue
        mu, sd = float(sh.mean()), float(sh.std(ddof=1))
        if mu <= 0:
            continue
        ratio = o / mu
        z = (mu - o) / sd if sd > 0 else (np.inf if o < mu else 0.0)
        out.append(ColumnEvidence(name, kinds[j], round(o, 6), round(mu, 6), round(sd, 6),
                                  round(ratio, 4), round(float(min(z, 1e6)), 2),
                                  bool(ratio <= MAX_RATIO and z >= MIN_Z)))
    return out


def shuffle_tests(key: np.ndarray, t: np.ndarray, values: _Values, rng: np.random.Generator,
                  n_shuffles: int = N_SHUFFLES
                  ) -> tuple[list[ColumnEvidence], list[ColumnEvidence]]:
    """The entity test and the order test (module docstring) for integer keys ``key``,
    times ``t`` and the value matrix. Rows with a missing key or time are left out by the
    caller."""
    x, kinds = values.x, values.kinds
    obs = _ordered_stat(key, t, x, kinds)
    # entity test: keys shuffled within blocks of rows close in time
    by_time = np.lexsort((rng.random(t.size), t))
    block = np.arange(t.size) // BIN_ROWS
    ent = np.empty((n_shuffles, x.shape[1]))
    for s in range(n_shuffles):
        k2 = key.copy()
        perm = np.lexsort((rng.random(t.size), block))       # random order within each block
        k2[by_time] = key[by_time][perm]
        ent[s] = _ordered_stat(k2, t, x, kinds)
    # order test: each entity's rows in random order (its level kept)
    ordr = np.empty((n_shuffles, x.shape[1]))
    for s in range(n_shuffles):
        ordr[s] = _ordered_stat(key, rng.random(t.size), x, kinds)
    return (_evidence(values.names, kinds, obs, ent),
            _evidence(values.names, kinds, obs, ordr))


# ---------------------------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------------------------


def _time_candidates(df: pl.DataFrame, by_name: Mapping[str, ColumnSchema]) -> list[str]:
    out = []
    for c in df.columns:
        cs = by_name.get(c)
        if cs is not None and cs.role in (Role.CONSTANT, Role.EXCLUDED, Role.DERIVED):
            continue
        if is_temporal_dtype(df.schema[c]) and df[c].n_unique() >= 3:
            out.append(c)
    return out


def _distinct(s: pl.Series, policy: DisclosurePolicySpec | None) -> int:
    """The number of distinct values of ``s`` as a limit reads it (ADR-0031, R3 and R4): with
    the policy's ``m - 1`` rows taken away, the rarest values first (``distinct_kept``; as it
    is under ``research`` and without a policy)."""
    if policy is None:
        return int(s.n_unique())
    return distinct_kept(s.value_counts(name="__n")["__n"].to_numpy(), policy)


def _key_candidates(df: pl.DataFrame, by_name: Mapping[str, ColumnSchema],
                    exclude: set[str], policy: DisclosurePolicySpec | None = None) -> list[str]:
    out = []
    n = df.height
    for c in df.columns:
        if c in exclude:
            continue
        cs = by_name.get(c)
        if cs is not None and (cs.role in (Role.CONSTANT, Role.DERIVED)
                               or cs.logical_type == LogicalType.CONTINUOUS):
            continue
        dt = df.schema[c]
        if not (dt in (pl.String, pl.Categorical) or isinstance(dt, pl.Enum)
                or dt.is_integer()):
            continue
        k = _distinct(df[c], policy)
        if MIN_ENTITIES <= k <= n // MIN_ROWS_PER_ENTITY:
            out.append(c)
    return out


def _value_columns(columns: Sequence[ColumnSchema], df: pl.DataFrame, skip: set[str],
                   policy: DisclosurePolicySpec | None = None) -> tuple[list[str], list[str]]:
    numeric: list[str] = []
    categorical: list[str] = []
    for c in columns:
        if c.name in skip or c.name not in df.columns or c.role != Role.FEATURE:
            continue
        if c.logical_type in _NUMERIC and df.schema[c.name].is_numeric():
            if len(numeric) < MAX_NUMERIC_VALUES:
                numeric.append(c.name)
        elif c.logical_type in _CATEGORY and len(categorical) < MAX_CATEGORICAL_VALUES:
            if 2 <= _distinct(df[c.name], policy) <= MAX_CATEGORICAL_LEVELS:
                categorical.append(c.name)
    return numeric, categorical


def _repeat_stats(df: pl.DataFrame, key: str, time: str,
                  policy: DisclosurePolicySpec | None = None) -> dict[str, float]:
    """Repeat statistics of a (key, time) pair. With a policy, every count and share is a
    stored count (ADR-0031: none below the minimum, multiples of it) and the 10th and 90th
    percentiles of rows per entity are taken at levels with at least the minimum of entities
    at or beyond them; what is decided from them, and what the suggestion and its reasons
    say, follows these numbers."""
    from ectype.fingerprint.disclosure import extreme_level, stored_count

    d = df.select(pl.col(key).alias("k"), pl.col(time).alias("t"))
    filled = d.drop_nulls()
    n = df.height
    sizes = filled.group_by("k").len()["len"].to_numpy()
    if sizes.size == 0:
        return {"filled": 0.0, "n_entities": 0, "median": 0.0, "repeat_share": 0.0,
                "duplicate_share": 1.0}
    from ectype.fingerprint.disclosure import count_minimum

    groups = filled.group_by("k", "t").len().filter(pl.col("len") > 1)["len"]
    # under a minimum above 1, the rows beyond the first of each (key, time), so that k
    # repeated rows count as k: the stored-count rule then treats fewer than the minimum of
    # them as none (ADR-0031); without a policy and under research every row of a repeated
    # (key, time), as in 0.3.0
    ruled = policy is not None and count_minimum(policy) > 1
    dup = int(groups.sum() - groups.len()) if ruled else int(groups.sum())
    rows, keyed = int(filled.height), int(sizes.sum())
    repeated = int(sizes[sizes >= MIN_ROWS_PER_ENTITY].sum())
    entities = int(sizes.size)
    levels = (0.1, 0.5, 0.9)
    if policy is not None:
        rows = stored_count(rows, n, policy)
        repeated = stored_count(repeated, keyed, policy)
        dup = stored_count(dup, int(filled.height), policy)
        # entities held by fewer rows than the minimum are counted as a stored count, the
        # others one by one (as distinct values are, ADR-0031)
        short = int((sizes < count_minimum(policy)).sum())
        entities = int(sizes.size) - short + stored_count(short, int(filled.height), policy)
        levels = (extreme_level(0.1, int(sizes.size), policy), 0.5,
                  extreme_level(0.9, int(sizes.size), policy))
    return {"filled": rows / n if n else 0.0, "n_entities": entities,
            "median": float(np.median(sizes)),
            "repeat_share": float(repeated) / float(keyed),
            "duplicate_share": float(dup) / filled.height if filled.height else 1.0,
            "q": [float(np.quantile(sizes, q)) for q in levels]}  # type: ignore[dict-item]


def _stored_regularity(regularity: float, steps: int, policy: DisclosurePolicySpec) -> float:
    """The share of steps one cadence apart, with the rows off the grid as a stored count
    (ADR-0031): fewer than the minimum of them are none. A row off the grid breaks the step
    before it and the one after it, so the rows are counted as half the steps (rounded up).
    Under research (a minimum of 1) the regularity is stored as 0.3.0 stores it."""
    from ectype.fingerprint.disclosure import count_minimum, stored_count

    if steps <= 0 or count_minimum(policy) <= 1:
        return round(regularity, 3)
    off_steps = int(round((1.0 - regularity) * steps))
    rows = stored_count((off_steps + 1) // 2, steps, policy)
    return round(max(1.0 - 2.0 * rows / steps, 0.0), 3) if rows else 1.0


def _sample_entities(d: pl.DataFrame, seed: int) -> pl.DataFrame:
    """At most :data:`MAX_TEST_ROWS` rows, whole entities (by a seeded hash of the key)."""
    if d.height <= MAX_TEST_ROWS:
        return d
    keep = MAX_TEST_ROWS / d.height
    h = d["k"].hash(seed=seed % (2**32)).to_numpy()
    return d.filter(pl.Series((h % 1_000_003) < keep * 1_000_003))


# ---------------------------------------------------------------------------------------------
# the suggester
# ---------------------------------------------------------------------------------------------


def suggest_temporal(df: pl.DataFrame, columns: Sequence[ColumnSchema],
                     policy: DisclosurePolicySpec, seed: int = 0) -> dict[str, Any]:
    """``{"suggested": [...], "not_selected": [...]}`` (dictionaries of
    :class:`TemporalSuggestion` and of near misses with their reason). Empty lists when the
    table has no time column. Nothing here changes the fit."""
    from ectype.temporal.detect import detect_temporal_shape

    by_name = {c.name: c for c in columns}
    times = _time_candidates(df, by_name)
    found: list[tuple[float, TemporalSuggestion]] = []
    refused: list[dict[str, Any]] = []        # pairs that failed a test
    screened_out: list[dict[str, Any]] = []   # pairs that failed the repeat screen
    if not times or df.height < MIN_ROWS_PER_ENTITY * MIN_ENTITIES:
        return {"suggested": [], "not_selected": []}

    def coarse(x: float) -> float:
        return float(coarsen(float(x), policy))

    # every stored summary of entity effects stands for all the entities: as many as a
    # category label needs under the policy
    min_keys = max(MIN_ENTITIES, int(policy.min_category_support))

    for t in times:
        keys = _key_candidates(df, by_name, set(times), policy)
        screened = []
        for k in keys:
            st = _repeat_stats(df, k, t, policy)
            why = None
            if st["filled"] < MIN_FILLED:
                why = (f"key and time filled together on {st['filled']:.0%} of the rows "
                       f"(needs {MIN_FILLED:.0%})")
            elif st["median"] < MIN_ROWS_PER_ENTITY or st["repeat_share"] < MIN_REPEAT_SHARE:
                why = (f"the key barely repeats: median {st['median']:g} rows per key, "
                       f"{st['repeat_share']:.0%} of the rows on keys with "
                       f"{MIN_ROWS_PER_ENTITY} or more")
            elif st["n_entities"] < min_keys:
                why = (f"{st['n_entities']} keys: the panel model summarises its entities "
                       f"together, and the {policy.profile} policy asks for at least "
                       f"{min_keys} behind every stored summary")
            elif st["duplicate_share"] > MAX_DUPLICATE_SHARE:
                why = (f"{st['duplicate_share']:.0%} of the rows share their key and time "
                       f"with another row (at most {MAX_DUPLICATE_SHARE:.0%}): a category "
                       f"repeated within a time step, not an entity observed over time")
            if why is not None:
                if st["n_entities"] >= MIN_ENTITIES and st["median"] >= 2:
                    screened_out.append({"time_col": t, "entity_col": k, "reason": why})
                continue
            screened.append((st["duplicate_share"], -st["n_entities"], k, st))
        screened.sort(key=lambda r: (r[0], r[1]))
        for _, _, k, st in screened[:MAX_KEY_CANDIDATES]:
            shape = detect_temporal_shape(df, time_col=t, entity_col=k)
            if shape.shape not in ("panel", "events"):
                refused.append({"time_col": t, "entity_col": k,
                                "reason": f"the time shape is {shape.shape!r}"})
                continue
            sugg, why = _test_pair(df, columns, t, k, st, policy, seed, shape.shape)
            if sugg is None:
                refused.append({"time_col": t, "entity_col": k, "reason": why})
                continue
            sugg.shape = shape.shape
            sugg.spacing = "regular" if shape.shape == "panel" else "irregular"
            sugg.cadence = shape.cadence if shape.shape == "panel" else None
            sugg.regularity = _stored_regularity(float(shape.regularity),
                                                 int(df.height) - int(st["n_entities"]), policy)
            sugg.n_entities = int(coarse(st["n_entities"]))
            sugg.rows_per_entity = [coarse(v) for v in st["q"]]  # type: ignore[attr-defined]
            sugg.duplicate_share = round(st["duplicate_share"], 4)
            score = float(np.mean([e.ratio for e in sugg.entity_test if e.passed]))
            found.append((score + st["duplicate_share"], sugg))

    if not found:
        s = _series_suggestion(df, columns, times, policy, seed)
        if s is not None:
            found.append((0.0, s))

    found.sort(key=lambda r: r[0])
    out: list[TemporalSuggestion] = []
    used: set[tuple[str, str | None]] = set()
    for _, s in found:
        if (s.time_col, s.entity_col) in used:
            continue
        used.add((s.time_col, s.entity_col))
        out.append(s)
    for i, s in enumerate(out[:MAX_SUGGESTIONS]):
        s.id = f"t_{i + 1:04d}"
    extra = [{"time_col": s.time_col, "entity_col": s.entity_col,
              "reason": f"a weaker candidate than the suggestions above ({s.summary()})"}
             for s in out[MAX_SUGGESTIONS:]]
    return {"suggested": [s.to_dict() for s in out[:MAX_SUGGESTIONS]],
            "not_selected": (refused + extra + screened_out)[:MAX_NOT_SELECTED]}


def _attributes(d: pl.DataFrame, cols: Sequence[str]) -> list[str]:
    """Columns constant (one value, nulls aside) on at least :data:`ATTRIBUTE_SHARE` of the
    keys that have two or more filled rows."""
    if not cols:
        return []
    g = d.group_by("k").agg([pl.col(c).drop_nulls().n_unique().alias(c) for c in cols]
                            + [pl.col(c).drop_nulls().len().alias(f"{c}__n") for c in cols])
    out = []
    for c in cols:
        multi = g.filter(pl.col(f"{c}__n") >= 2)
        if multi.height and float(cast(float, (multi[c] <= 1).mean()) or 0.0) >= ATTRIBUTE_SHARE:
            out.append(c)
    return out


def _test_pair(df: pl.DataFrame, columns: Sequence[ColumnSchema], t: str, k: str,
               st: Mapping[str, Any], policy: DisclosurePolicySpec, seed: int,
               shape_hint: str) -> tuple[TemporalSuggestion | None, str]:
    numeric, categorical = _value_columns(columns, df, {t, k}, policy)
    if not numeric and not categorical:
        return None, "no value column to test"
    d = df.select(pl.col(k).alias("k"), pl.col(t).alias("t"), *numeric, *categorical)
    d = _sample_entities(d.drop_nulls(["k", "t"]), seed)
    key = d["k"].cast(pl.String).rank("dense").cast(pl.Int64).to_numpy()
    tt = epoch_us(d["t"]).astype(np.float64)
    # a column constant within nearly every entity is an attribute of the entity (ADR-0013),
    # not a measurement over time: it proves the key and says nothing about the time order
    attributes = _attributes(d, [*numeric, *categorical])
    numeric = [c for c in numeric if c not in attributes]
    categorical = [c for c in categorical if c not in attributes]
    if shape_hint == "panel" and not numeric:
        return None, ("no numeric column varies within the key: the panel model models "
                      "numeric measurements over time")
    if not numeric and not categorical:
        return None, (f"every value column is constant within its key ({len(attributes)} "
                      f"attribute(s)): an entity group, not a series per entity")
    values = _value_matrix(d, numeric, categorical)
    rng = stream(seed, "temporal", "suggest", t, k)
    ent, order = shuffle_tests(key, tt, values, rng)
    ent_pass = [e for e in ent if e.passed]
    order_pass = [e for e in order if e.passed]
    if not ent_pass:
        best = min(ent, key=lambda e: e.ratio) if ent else None
        return None, ("the key says nothing that time does not: consecutive rows of a key "
                      "are no more alike than rows of a key shuffled among rows close in time"
                      + (f" (best: {best.column!r}, ratio {best.ratio:.2f}, z {best.z:.1f})"
                         if best else ""))
    if not order_pass and st["n_entities"] < MIN_ENTITIES_LEVEL_ONLY:
        return None, (f"{st['n_entities']} keys with a level of their own but no order "
                      f"within the key: a category, which the flat model ties to the other "
                      f"columns (a panel needs order dependence or at least "
                      f"{MIN_ENTITIES_LEVEL_ONLY} keys)")
    if not order_pass and shape_hint == "events":
        return None, ("irregular timestamps and no order within the key: rows of a key share "
                      "a level but do not follow one another, which the flat model and "
                      "entity groups describe")
    reasons = [f"{len(ent_pass)} of {len(ent)} value columns: consecutive rows of an entity "
               f"are more alike than under the time-matched key shuffle",
               f"{len(order_pass)} of {len(order)} value columns: a row depends on the "
               f"previous row of its entity, beyond the entity's level"]
    if attributes:
        reasons.append(f"{len(attributes)} column(s) constant within each entity: "
                       f"{', '.join(attributes[:5])}" + (" ..." if len(attributes) > 5 else ""))
    return TemporalSuggestion(
        id="", shape="", time_col=t, entity_col=k, spacing="", cadence=None, regularity=0.0,
        n_rows=int(coarsen(float(df.height), policy)), n_entities=None,
        entity_test=ent, order_test=order, reasons=reasons), ""


def _series_suggestion(df: pl.DataFrame, columns: Sequence[ColumnSchema], times: list[str],
                       policy: DisclosurePolicySpec, seed: int) -> TemporalSuggestion | None:
    from ectype.temporal.detect import detect_temporal_shape

    if df.height < SERIES_MIN_ROWS:
        return None
    shape = detect_temporal_shape(df)
    if (shape.shape != "series" or shape.time_col is None
            or shape.confidence < SERIES_MIN_CONFIDENCE):
        return None
    t = shape.time_col
    numeric, _ = _value_columns(columns, df, {t}, policy)
    if not numeric:
        return None
    d = df.select(pl.col(t).alias("t"), *numeric).drop_nulls(["t"])
    tt = epoch_us(d["t"]).astype(np.float64)
    values = _value_matrix(d, numeric, [])
    rng = stream(seed, "temporal", "suggest", t)
    key = np.zeros(d.height, dtype=np.int64)
    obs = _ordered_stat(key, tt, values.x, values.kinds)
    sh = np.stack([_ordered_stat(key, rng.random(tt.size), values.x, values.kinds)
                   for _ in range(N_SHUFFLES)])
    order = _evidence(values.names, values.kinds, obs, sh)
    if not any(e.passed for e in order):
        return None
    return TemporalSuggestion(
        id="", shape="series", time_col=t, entity_col=None, spacing="regular",
        cadence=shape.cadence,
        regularity=_stored_regularity(float(shape.regularity), int(df.height) - 1, policy),
        n_rows=int(coarsen(float(df.height), policy)), n_entities=None,
        order_test=order,
        reasons=[f"{sum(e.passed for e in order)} of {len(order)} value columns: a row depends "
                 f"on the previous one"])


def suggestions_from(diagnostics: Mapping[str, Any]) -> list[TemporalSuggestion]:
    """The suggestions stored in a manifest's ``diagnostics`` (``[]`` if none)."""
    sec = diagnostics.get("temporal") if isinstance(diagnostics, Mapping) else None
    if not isinstance(sec, Mapping):
        return []
    return [TemporalSuggestion.from_dict(s) for s in sec.get("suggested", [])
            if isinstance(s, Mapping)]


def as_option(temporal: Any) -> Any:
    """``Profiler(temporal=...)`` accepts a :class:`TemporalSuggestion`: its option dict."""
    if isinstance(temporal, TemporalSuggestion):
        return temporal.option()
    return temporal


def parse_cli_option(text: str) -> dict[str, str]:
    """``"time=date,entity=station"`` (CLI ``--temporal``) as a ``temporal=`` dict."""
    if text.strip() == "auto":
        return {}
    out: dict[str, str] = {}
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        name, sep, value = part.partition("=")
        name = name.strip()
        if not sep or name not in ("time", "entity") or not value.strip():
            raise ProfilingError(f"--temporal {text!r}: expected time=COLUMN[,entity=COLUMN] "
                                 f"or auto")
        out[f"{name}_col"] = value.strip()
    if "time_col" not in out:
        raise ProfilingError(f"--temporal {text!r}: the time column is missing (time=COLUMN)")
    return out
