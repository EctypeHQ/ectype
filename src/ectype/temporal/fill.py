"""Panels built grid first, then filled from the table model (ADR-0030, plan step 4).

A panel section of format 3 (``temporal={..., "model": "fill"}``). The skeleton (cadence,
window, entity slots, lifetimes, gaps, column windows) is constructed, as in the 0.2 panel
model (``temporal/skeleton.py``); the cells are filled by two ordinary table-model fits:

* the **entity component**: one row per entity with at least ``MIN_LEVEL_PERIODS`` periods,
  its attributes (declared, and every value column constant within each entity) and, per
  free continuous series column ``c``, its level ``lvl_<c>`` (the entity mean), shrunk
  towards the mean level by the sampling variance of an entity mean of persistent values
  (:func:`shrunk_levels`, section 7.5). New entities are drawn from it. On an entity table
  too small for a quantile grid, a value held by at least ``m`` entities is kept as an atom
  (:func:`atoms_of`, review point 4).
* the **fill component**: the table model fitted on a row frame (one row per source cell)
  whose first columns in the chain are the *conditioning* columns: the season position of
  the cadence, the entity's attributes and levels, a start flag and lag 1 of every value
  column (F2rb; ``lag=False`` is F1rb, the one ablation), then the row's free columns, the
  continuous series ones relative to the entity's level (``y / level`` for a column without
  negative values, ``y - level`` otherwise). Discrete states, categorical and boolean
  columns are never made relative (review point 5).

Before the relative step, the row columns are planned on their raw values
(:mod:`ectype.temporal.fill_plan`): a column that a structural step computes is not filled
but computed after the back-transform.

**What is counted.** Both components and the plan count the panel's *entities* at every
level except ``research`` (the support layer of ADR-0029, ``Profiler._fit(units=...)``):
every stored category, quantile interval, clip bound, leaf, cell and breakpoint stands for at
least ``min_category_support`` distinct entities. The entity component has one row per
entity, so its rows are entities. Under ``research`` (minimum 1) rows are counted.

**Generation** (:meth:`FillModel.generate`) is sequential over periods and vectorised over
the entities alive in each; within a period the entity slots are cut into blocks of
``FILL_BLOCK`` and each block draws from streams of its own,
``stream(seed, "panel", "fill", k, b, "encode" | "joint" | "decode")``, so a block's rows do
not depend on the number of blocks or on who draws them: serial and parallel runs are byte
for byte the same. Per block: encode the conditioning values, draw the rest of the chain
given them (``ChainCopula.sample_given``), decode, back-transform, compute the planned
columns, round, clip to the stored range, blank the cells outside a column window, and draw
again the rows a rule rejects (at most ``REDRAW_ROUNDS``; the rest are kept and counted).

Nothing per entity is stored: the levels, starts and courses are inputs of the fits only;
generated entities get fresh keys.
"""

from __future__ import annotations

import datetime as dt
import functools
import math
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any, ClassVar, cast

import numpy as np
import polars as pl

from ectype.errors import GenerationError, ProfilingError
from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.disclosure import (
    coarsen,
    count_minimum,
    needs_coarse_summary,
    resolve_policy,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.rng import stream
from ectype.temporal._counting import ENTITIES, ROWS, counting
from ectype.temporal.contract import TemporalRequest
from ectype.temporal.detect import duration_us, is_calendar
from ectype.temporal.fill_plan import RowPlan, broken, compute, plan_row_columns
from ectype.temporal.panel_parts import discrete_state, is_whole
from ectype.temporal.regular import RegularSeriesModel, _iso, _parse_time
from ectype.temporal.skeleton import (
    ColumnWindow,
    Grid,
    TooFewAlive,
    alive_cells,
    column_windows,
    draw_lifetimes,
    fit_grid,
    lifetimes_and_gaps,
    output_keys,
)
from ectype.types import Role

SECTION_KIND = "panel"
#: format 3: the fill of ADR-0030 (format 2 is the 0.2 panel model, ``temporal/panel.py``)
SECTION_FORMAT = 3
MODEL_NAME = "fill"
#: entity slots per block of a period (a constant of the section format, as ``chunk_size``
#: is for rows): the rows of a block never depend on how many blocks there are
FILL_BLOCK = 256
#: draws of a row that a rule rejects, before it is kept and counted
REDRAW_ROUNDS = 20
#: an entity enters the entity table with at least this many periods
MIN_LEVEL_PERIODS = 3
#: the random streams of the fill
FILL_STREAM = ("panel", "fill")
#: the prefix of a level, a lag, an atom flag and the start flag
LEVEL, LAG, ATOM, START = "lvl_", "lag_", "__atom__", "cal_start"
#: the prefix of a column's window flag: 1 inside the column's stored window, 0 outside
#: (constructed from the stored window, like the season; never sampled)
WIN = "win_"
REST = "__rest__"
_CELL = "__cell__"


# -- the parts of the fit ----------------------------------------------------------------------

def season_columns(dates: pl.Series, cadence: str) -> dict[str, np.ndarray]:
    """The season position of each date for the cadence (constructed, never stored, and
    defined beyond the window): the month for a calendar cadence below a year, the ISO week
    for a weekly one, the weekday and the day of the year for a daily one, the hour and the
    weekday below a day; nothing for a yearly cadence."""
    if is_calendar(cadence):
        return {} if cadence == "1y" else {"cal_moy": dates.dt.month().cast(pl.Int64).to_numpy()}
    days = duration_us(cadence) / 86_400e6
    if days < 1:
        return {"cal_hour": dates.dt.hour().cast(pl.Int64).to_numpy(),
                "cal_dow": dates.dt.weekday().cast(pl.Int64).to_numpy()}
    if days < 7:
        return {"cal_dow": dates.dt.weekday().cast(pl.Int64).to_numpy(),
                "cal_doy": dates.dt.ordinal_day().clip(1, 365).cast(pl.Int64).to_numpy()}
    return {"cal_woy": dates.dt.week().clip(1, 52).cast(pl.Int64).to_numpy()}


def shrunk_levels(level: np.ndarray, R: np.ndarray, ratio: bool, m: int
                  ) -> tuple[np.ndarray, dict[str, float]]:
    """Entity levels moved towards their mean by ``sqrt(tau2 / (tau2 + v_i))`` (section 7.5):
    ``v_i`` the sampling variance of entity ``i``'s mean under an AR(1) by moments of its
    relative series ``R`` (entities x periods, NaN where empty) with the period effects common
    to all entities taken out, ``tau2`` the variance of the (log, for a ratio column) levels
    minus the mean ``v_i``, so that the shrunk levels have the between-entity variance
    ``tau2``. With fewer than ``m`` entities nothing about the spread is used: every entity
    gets the pooled level. Inputs of the entity table's fit; nothing per entity is stored."""
    from ectype.temporal.panel import _ar1_mean_var, _moment_ar1

    L = np.log(level) if ratio else level.astype(np.float64)
    mu = float(np.mean(L))
    if L.size < max(int(m), 2):
        return (np.full(L.size, math.exp(mu) if ratio else mu), {"tau2": 0.0, "factor": 0.0})
    with np.errstate(all="ignore"):
        R = R - np.nanmean(R, axis=0, keepdims=True)
    phi, s2 = _moment_ar1(R, stationary=True)
    v = _ar1_mean_var(phi, s2, np.isfinite(R).sum(axis=1))
    tau2 = max(float(np.var(L)) - float(np.mean(v)), 0.0)
    B = np.sqrt(tau2 / (tau2 + v)) if tau2 > 0 else np.zeros_like(v)
    Ls = mu + B * (L - mu)
    return (np.exp(Ls) if ratio else Ls), {"phi": float(phi), "tau2": tau2,
                                           "factor": float(np.mean(B))}


def atoms_of(values: np.ndarray, policy: DisclosurePolicySpec) -> tuple[list[float], bool]:
    """On an entity table too small for a quantile grid (``needs_coarse_summary``), the values
    of a numeric column held by at least ``m`` entities (atoms), and whether the rest (the
    entities at no atom) has at least ``m`` entities to be summarised (review point 4: a rest
    below ``m`` is dropped and the atoms' shares are the whole). ``([], False)`` when no atom
    is kept or the table is large enough for the table model's own rules."""
    m = int(policy.min_category_support)
    v = values[np.isfinite(values)]
    if m <= 1 or not needs_coarse_summary(v.size, policy):
        return [], False
    vals, counts = np.unique(v, return_counts=True)
    atoms = [float(x) for x, k in zip(vals, counts) if k >= m]
    if not atoms:
        return [], False
    rest = int(v.size - sum(int(k) for k in counts if k >= m))
    return atoms, rest >= m


def _withdraw_bounds(fp: Fingerprint, etab: pl.DataFrame, policy: DisclosurePolicySpec
                     ) -> Fingerprint:
    """The entity component's column bounds (``min_value``, ``max_value``) kept only with at
    least ``m`` entities at or beyond each: on an entity table of fewer than about ``2 m``
    rows the table model's clip levels lie inside the body, at one entity's value (the
    remainder rule of ADR-0031 changes that for the table model; here it is confined to the
    entity component). A withdrawn bound clips nothing; the marginal keeps its own.

    A stopgap (ruling of 2026-11-28): the shared rule for stored bounds of ADR-0031 is built
    on the branch ``below-minimum-remainders``; when it is in ``integ-0.4`` the entity
    component uses it and this helper goes."""
    m = int(policy.min_category_support)
    if m <= 1:
        return fp
    rel = 10.0 ** (1 - int(policy.significant_digits))      # (a coarsened bound's step)
    cols = []
    for c in fp.manifest.columns:
        upd: dict[str, Any] = {}
        if c.name in etab.columns and etab.schema[c.name].is_numeric():
            v = etab[c.name].cast(pl.Float64).drop_nulls().to_numpy()
            lo, hi = c.min_value, c.max_value
            if lo is not None and int(np.sum(v <= lo + abs(lo) * rel)) < m:
                upd["min_value"] = None
            if hi is not None and int(np.sum(v >= hi - abs(hi) * rel)) < m:
                upd["max_value"] = None
        cols.append(c.model_copy(update=upd) if upd else c)
    man = fp.manifest.model_copy(update={"columns": cols})
    return Fingerprint(manifest=man, arrays=fp.arrays, calibration=fp.calibration,
                       _sealed_bytes=fp._sealed_bytes)


def _between_units(fp: Fingerprint, etab: pl.DataFrame, columns: list[str],
                   policy: DisclosurePolicySpec) -> Fingerprint:
    """For the unit-level columns of the entity component (``columns``: the levels and the
    continuous attributes, one value per entity), every stored number that is one entity's
    value (a quantile of the grid, a bound or the location of the marginal, a column bound) is moved to the
    midpoint of the two neighbouring entities' values, coarsened (ruling of 2026-11-28: no
    stored number equals one entity's level). The probability levels of a grid and its point
    masses held by ``m`` entities or more are left as they are; a grid stays monotone."""
    from ectype.fingerprint.disclosure import coarsen as _coarsen
    from ectype.fingerprint.schema import ModelSpec

    m = int(policy.min_category_support)
    arrays = fp.arrays.as_dict()
    margs = dict(fp.manifest.model.marginals)
    cols = {c.name: c for c in fp.manifest.columns}
    for name in columns:
        if name not in etab.columns or name not in margs:
            continue
        v = np.sort(etab[name].cast(pl.Float64).drop_nulls().to_numpy())
        u, k = np.unique(v, return_counts=True)
        single = {_coarsen(float(x), policy) for x, n in zip(u, k) if n < m}
        if not single:
            continue

        def move(x: float, u: np.ndarray = u, single: set[float] = single) -> float:
            if _coarsen(float(x), policy) not in single and float(x) not in single:
                return float(x)
            i = int(np.searchsorted(u, x, side="left"))
            lo = u[max(i - 1, 0)] if i > 0 else u[0]
            hi = u[min(i + 1, u.size - 1)]
            near = u[min(i, u.size - 1)]
            other = hi if i == 0 or (i + 1 < u.size and abs(hi - near) <= abs(near - lo)) \
                else lo
            return _coarsen(0.5 * (float(near) + float(other)), policy)

        spec = margs[name]
        def place(loc: float, vals: np.ndarray = u,
                  logs: bool = bool(spec.params.get("log_scale"))) -> float:
            # a summary's location is one entity's value when the ranks leave one value
            if not logs:
                return move(loc)
            of = [float(x) for x in vals if x > 0
                  and _coarsen(math.log(float(x)), policy) == _coarsen(loc, policy)]
            return _coarsen(math.log(move(of[0])), policy) if of else loc

        params = {p: (move(val) if isinstance(val, float) and p.endswith("bound") else
                      place(val) if isinstance(val, float) and p == "loc" else val)
                  for p, val in spec.params.items()}
        for key, ref in spec.arrays.items():
            if key in ("levels", "probs") or ref not in arrays:
                continue
            a = np.asarray(arrays[ref], dtype=np.float64)
            moved = np.maximum.accumulate(np.array([move(x) for x in a.ravel()]))
            arrays[ref] = moved.reshape(a.shape).astype(arrays[ref].dtype)
        margs[name] = ModelSpec(kind=spec.kind, params=params, arrays=dict(spec.arrays))
        c = cols.get(name)
        if c is not None:
            cols[name] = c.model_copy(update={
                "min_value": None if c.min_value is None else move(c.min_value),
                "max_value": None if c.max_value is None else move(c.max_value)})
    model = fp.manifest.model.model_copy(update={"marginals": margs})
    man = fp.manifest.model_copy(update={"model": model, "columns": [
        cols[c.name] for c in fp.manifest.columns]})
    return Fingerprint(manifest=man, arrays=ArrayStore(arrays), calibration=fp.calibration,
                       _sealed_bytes=fp._sealed_bytes)


def _gap_rate_in_entities(grid: Any, gap_rate: float, policy: DisclosurePolicySpec
                          ) -> float:
    """The gap rate of :func:`~ectype.temporal.skeleton.lifetimes_and_gaps` (stored there with
    ``m`` missing periods, the rule of format 2) kept only when its missing periods come from
    at least the minimum of distinct entities, counted by the support layer with the entity
    as the unit (one entity can hold every missing period); else 0. Under ``research`` rows
    count, as before."""
    from ectype.fingerprint.support import Support

    if gap_rate <= 0.0:
        return gap_rate
    k = np.arange(grid.n_steps)[None, :]
    inside = (k >= grid.first[:, None]) & (k <= grid.last[:, None])
    holders = np.nonzero(inside & ~grid.present)[0]
    sup = Support(policy, units=holders)
    return gap_rate if sup.unit_count(np.ones(holders.size, dtype=bool)) >= sup.minimum else 0.0


def fill_ranges(schemas: dict[str, ColumnSchema], numeric: list[str]
                ) -> dict[str, tuple[float | None, float | None]]:
    """The range the fill clips each numeric row column to: the fingerprint's own column
    bounds (``min_value``, ``max_value`` of its column schemas), at whatever level the fit
    ran, read from that one place at the fit and when a fingerprint is read (ruling of
    2026-11-28: the section stores no copy of them)."""
    return {c: (sch.min_value, sch.max_value) for c in numeric
            if (sch := schemas.get(c)) is not None}


def _store_component(fp: Fingerprint, store: ArrayStore, prefix: str) -> dict[str, Any]:
    """A fitted table model as a block of the section (the shape of ``manifest.model``: the
    column schemas, the model, the confirmed constraints), its arrays put in ``store`` under
    ``prefix`` (ADR-0030, section 11). Notes, diagnostics, targets and suggestions are not
    stored."""
    from ectype.fingerprint.container import referenced_arrays

    man = fp.manifest
    refs = {r for r in referenced_arrays(man) if r in fp.arrays}
    mapping = {r: store.put(f"{prefix}{r.removeprefix('arrays/').removesuffix('.npy')}",
                            fp.arrays.get(r)) for r in sorted(refs)}

    def remap(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: remap(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [remap(v) for v in obj]
        return mapping.get(obj, obj) if isinstance(obj, str) else obj

    cols = [c.model_copy(update={"notes": []}).model_dump(mode="json") for c in man.columns]
    return remap({"columns": cols, "model": man.model.model_dump(mode="json"),
                  "constraints": {"confirmed": [c.model_dump(mode="json")
                                                for c in man.constraints.confirmed]},
                  "rows": int(man.dataset.source_records)})


def _load_component(block: dict[str, Any], store: ArrayStore,
                    policy: DisclosurePolicySpec) -> Any:
    """The generator of a component block (:func:`_store_component`)."""
    from ectype.fingerprint.schema import (
        ConstraintsSection,
        DatasetInfo,
        Manifest,
        ModelSection,
        TargetsSection,
    )
    from ectype.generation.generator import Generator

    cols = [ColumnSchema.model_validate(c) for c in block["columns"]]
    man = Manifest(dataset=DatasetInfo(source_records=int(block.get("rows", 0)),
                                       source_columns=len(cols)),
                   columns=cols, disclosure_policy=policy,
                   model=ModelSection.model_validate(block["model"]),
                   constraints=ConstraintsSection.model_validate(block.get("constraints") or {}),
                   targets=TargetsSection(seal_hash=""))
    return Generator(Fingerprint(manifest=man, arrays=store))


# -- the model ---------------------------------------------------------------------------------

class FillModel:
    """A panel section of format 3 (see the module doc)."""

    kind: ClassVar[str] = SECTION_KIND

    def __init__(self) -> None:
        self.section_format = SECTION_FORMAT
        self.time_col = ""
        self.entity_col = ""
        self.entity_dtype = "String"
        self.clock = RegularSeriesModel()
        self.n_steps = 0
        self.n_entities = 0
        self.value_cols: list[str] = []
        self.attributes: list[str] = []
        self.row_cols: list[str] = []
        self.dtypes: dict[str, str] = {}
        self.whole: set[str] = set()
        self.ranges: dict[str, tuple[float | None, float | None]] = {}
        self.lifetimes: dict[str, Any] = {}
        self.gap_rate = 0.0
        self.windows: dict[str, ColumnWindow] = {}
        self.lag = True
        self.relative: dict[str, str] = {}
        #: the series columns with a level (``lvl_<c>``); the relative ones are among them
        self.levels: list[str] = []
        self.season: list[str] = []
        self.conditioning: list[str] = []
        self.roles: dict[str, str] = {}
        self.prefix: list[str] = []
        self.plan = RowPlan()
        self.atoms: dict[str, dict[str, Any]] = {}
        self.counted = "entities"
        self.policy = resolve_policy("standard")
        self.entity_block: dict[str, Any] | None = None
        self.fill_block: dict[str, Any] = {}
        self.diagnostics: dict[str, Any] = {}
        self.assumptions: list[str] = []
        self.last_generation: dict[str, Any] = {}
        #: what the fit was made on, for the support audit of the tests; never serialised
        self.fit_frames: dict[str, Any] = {}
        self._store: ArrayStore | None = None
        self._gens: dict[str, Any] = {}
        #: the conditioning columns given as normal scores under the entity component
        self.scores: list[str] = []
        self._marginals: dict[str, Any] = {}
        #: declared attributes the entity component does not draw (left out of the output)
        self.not_drawn: list[str] = []

    # -- fit ---------------------------------------------------------------------------------
    def fit(self, df: pl.DataFrame, time_col: str, entity_col: str, value_cols: list[str],
            policy: DisclosurePolicySpec | str | None = None, seed: int = 0, *,
            attributes: list[str] | None = None,
            schemas: dict[str, ColumnSchema] | None = None, lag: bool = True,
            relative: bool = True, effort: str = "balanced",
            keep_fit_state: bool = False) -> FillModel:
        """Fit on a long panel ``df``. ``value_cols``: the row columns and attributes (every
        column constant within each entity becomes an attribute); ``attributes``: declared
        attributes; ``lag=False``: the fill without the lag (F1rb); ``relative=False``: a raw
        fill (internal, for the runaway test); ``schemas``: the fingerprint's column schemas
        (whole numbers, stored ranges, dtypes)."""
        from ectype.temporal.pipeline import _constant_within

        pol = resolve_policy(policy)
        self.policy = pol
        m = int(pol.min_category_support)
        self.counted = "entities" if m > 1 or int(pol.rare_cell_min) > 1 else "rows"
        schemas = dict(schemas or {})
        for c, what in ((time_col, "time"), (entity_col, "entity")):
            if c not in df.columns:
                raise ProfilingError(f"{what} column {c!r} not found")
        cols = [c for c in dict.fromkeys([*(attributes or []), *value_cols])
                if c not in (time_col, entity_col)]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ProfilingError(f"value columns not found: {missing}")
        if not cols:
            raise ProfilingError("the fill needs at least one value column")
        self.time_col, self.entity_col, self.lag = time_col, entity_col, bool(lag)
        self.entity_dtype = "Int64" if df.schema[entity_col].is_integer() else "String"
        self.dtypes = {c: str(df.schema[c]) for c in cols}

        # 1. the grid: one row per (entity, period); the source's first row of a repeated cell
        src = (df.filter(pl.col(time_col).is_not_null() & pl.col(entity_col).is_not_null())
               .unique([entity_col, time_col], keep="first", maintain_order=True)
               .sort([entity_col, time_col]))
        marks = [f"__has__{c}" for c in cols]
        gdf = src.with_columns(pl.lit(1.0).alias(_CELL),
                               *[pl.when(pl.col(c).is_not_null()).then(1.0).otherwise(None)
                                 .alias(h) for c, h in zip(cols, marks)])
        # (the fill counts in entities at every level, ADR-0030: so do the grid's guards of
        # ADR-0031, its window among them: the periods in which the minimum of entities live)
        def on(what: str) -> Grid:
            with counting(what):
                g = fit_grid(gdf, time_col, entity_col, [_CELL, *marks], self.clock, pol)
                self.lifetimes, self.gap_rate = lifetimes_and_gaps(g, pol)
            return g

        window_counts: dict[str, Any] = {}
        try:
            grid = on(ENTITIES)
        except TooFewAlive:
            # a panel of so few entities keeps its fill (ADR-0029, section 8: a table of
            # fewer units than the minimum keeps coarse summaries): the grid's guards then
            # count rows, as the panel model's do, and the section says so
            grid = on(ROWS)
            window_counts = {"window_counts": "rows"}
        if grid.kept.size < src.height:
            src = src[grid.kept]
        self.n_steps, self.n_entities = grid.n_steps, grid.n_entities
        e, k = grid.entity_codes, grid.steps
        # 2. lifetimes, gaps, column windows
        self.gap_rate = _gap_rate_in_entities(grid, self.gap_rate, pol)
        wins = column_windows(grid, [_CELL, *marks], self.clock, pol)
        self.windows = {c: ColumnWindow(c, w.first, w.last, w.first_date, w.last_date)
                        for c, h in zip(cols, marks) if (w := wins.get(h)) is not None}

        # 3. attributes: declared, and every column constant within each entity
        const = _constant_within(src, entity_col, cols)
        self.attributes = [c for c in cols if c in (attributes or []) or c in const]
        self.row_cols = [c for c in cols if c not in self.attributes]
        if not self.row_cols:
            raise ProfilingError("every value column is constant within each entity; the fill "
                                 "has no column to fill")
        self.value_cols = list(cols)
        numeric = [c for c in self.row_cols if src.schema[c].is_numeric()
                   and src.schema[c] != pl.Boolean]
        for c in cols:
            sch = schemas.get(c)
            vals = src[c].cast(pl.Float64, strict=False).to_numpy() if c in numeric else None
            if c in numeric and (src.schema[c].is_integer() or (sch is not None and (
                    sch.integer_valued)) or (vals is not None and is_whole(vals))):
                self.whole.add(c)
        self.ranges = fill_ranges(schemas, numeric)
        units = np.asarray(e, dtype=np.int64)

        # 4. the plan of the row columns on their raw values
        self.plan = plan_row_columns(src.select(self.row_cols), numeric, pol, seed, units,
                                     effort="fast")
        computed = set(self.plan.computed_columns)
        free = [c for c in self.row_cols if c not in computed]
        states = set()
        for c in numeric:
            v = src[c].cast(pl.Float64).drop_nulls().to_numpy()
            if discrete_state(v, c in self.whole, pol) is not None:
                states.add(c)
        series = [c for c in free if c in numeric and c not in states]
        lvl_raw: dict[str, np.ndarray] = {}
        n_rows = np.bincount(e, minlength=self.n_entities)
        for c in series:
            y = src[c].cast(pl.Float64).to_numpy()
            ok = np.isfinite(y)
            s = np.bincount(e[ok], weights=y[ok], minlength=self.n_entities)
            n = np.bincount(e[ok], minlength=self.n_entities)
            with np.errstate(all="ignore"):
                lv = s / n
            mean_all = float(np.nanmean(y)) if ok.any() else 0.0
            lv = np.where(n > 0, lv, mean_all)
            lvl_raw[c] = lv
            self.levels.append(c)
            if relative:
                pos = float(np.nanmin(y)) >= 0 if ok.any() else True
                self.relative[c] = "ratio" if pos and bool(np.all(lv[n > 0] > 0)) else "diff"
        self.diagnostics = {**window_counts, "computed": self.plan.computed_columns, "rules": self.plan.rules,
                            "states": sorted(states), "relative": dict(self.relative),
                            "counted": self.counted, "lag": self.lag}

        # 5-6. the entity table and its fit (the entity component)
        big = np.flatnonzero(n_rows >= MIN_LEVEL_PERIODS)
        ent = (src.with_columns(pl.Series("__e", e))
               .group_by("__e").agg([pl.col(a).drop_nulls().first() for a in self.attributes])
               .sort("__e"))
        ent_cols: dict[str, Any] = {a: ent[a] for a in self.attributes}
        shrink: dict[str, Any] = {}
        for c in lvl_raw:
            if c not in self.relative:
                ent_cols[f"{LEVEL}{c}"] = pl.Series(f"{LEVEL}{c}", lvl_raw[c])
                continue
            R = np.full((self.n_entities, self.n_steps), np.nan)
            y = src[c].cast(pl.Float64).to_numpy()
            lv = lvl_raw[c]
            R[e, k] = (y / lv[e] - 1.0) if self.relative[c] == "ratio" else (y - lv[e])
            sl, info = shrunk_levels(lv[big], R[big], self.relative[c] == "ratio", m)
            full = lv.copy()
            full[big] = sl
            ent_cols[f"{LEVEL}{c}"] = pl.Series(f"{LEVEL}{c}", full)
            shrink[c] = {k2: coarsen(float(v2), pol) for k2, v2 in info.items()}
        self.diagnostics["shrinkage"] = shrink
        etab = (pl.DataFrame(ent_cols).with_row_index("__i")
                .filter(pl.col("__i").is_in(big.tolist())).drop("__i")
                if ent_cols else pl.DataFrame())
        etab = self._atoms_in(etab, pol, seed)
        if etab.width:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from ectype.profiler import Profiler
                # an attribute keeps the fingerprint's own column type: on one row per
                # entity, a column of many labels (a county per facility) would otherwise
                # be typed as free text and left out, while the fill conditions on it
                types = {a: {"logical_type": schemas[a].logical_type.value}
                         for a in self.attributes if a in etab.columns and a in schemas
                         and self._conditions_on(src, a, schemas)}
                efp = Profiler(policy=pol, seed=seed, suggest_temporal=False, effort=effort,
                               quality="off", overrides=types or None).fit(etab)
            efp = _withdraw_bounds(efp, etab, pol)
            if m > 1:
                model_json = efp.manifest.model.model_dump(mode="json")
                unit_level = [c for c in etab.columns
                              if _entity_marginal(model_json, efp.arrays, c) is not None]
                efp = _between_units(efp, etab, unit_level, pol)
            self.fit_frames["entities"] = (efp, etab, None)
        else:
            efp = None

        # 7. the row frame
        dates = self.clock._index(cast("dt.date | dt.datetime", self.clock.start),
                                  self.n_steps, None)
        season = season_columns(dates, self.clock.cadence)
        parts: dict[str, pl.Series] = {name: pl.Series(name, v[k])
                                       for name, v in season.items()}
        roles = {name: "season" for name in season}
        # a column's window as a conditioning column: the rows outside it are empty in the
        # source and blanked at generation, and without the flag the fill learns their
        # emptiness as the column's missingness inside the window too
        for c, w in self.windows.items():
            parts[f"{WIN}{c}"] = pl.Series(f"{WIN}{c}", (~w.outside(k)).astype(np.int64))
            roles[f"{WIN}{c}"] = "window"
        # (an attribute the entity component does not draw cannot be given to the fill)
        from ectype.profiler import MODELED_TYPES

        drawn = ({c.name for c in efp.manifest.columns if c.role == Role.CONSTANT
                  or (c.role == Role.FEATURE and c.logical_type in MODELED_TYPES)}
                 if efp is not None else set())
        given_attr = [a for a in self.attributes if self._conditions_on(src, a, schemas)
                      and a in drawn]
        # (said by name, not silent: such an attribute is left out of the output, so that
        # a caller sees it missing; integrator's condition of 2026-11-28)
        self.not_drawn = [a for a in self.attributes if self._conditions_on(src, a, schemas)
                          and a not in drawn]
        if self.not_drawn:
            self.diagnostics["attributes_not_drawn"] = list(self.not_drawn)
        for a in given_attr:
            parts[a] = ent[a].gather(e.tolist()).alias(a)
            roles[a] = "attribute"
        for c in self.levels:
            parts[f"{LEVEL}{c}"] = pl.Series(f"{LEVEL}{c}", lvl_raw[c][e])
            roles[f"{LEVEL}{c}"] = "level"
        rel = {c: self._to_rel(c, src[c].cast(pl.Float64).to_numpy(), lvl_raw[c][e])
               for c in self.relative}
        if self.lag:
            prev = np.r_[-1, k[:-1]]
            same = np.r_[False, e[1:] == e[:-1]]
            ok = same & (prev == k - 1)
            parts[START] = pl.Series(START, (~ok).astype(np.int64))
            roles[START] = "start"
            idx = np.r_[0, np.arange(len(k) - 1)]
            for c in self.row_cols:
                name = f"{LAG}{c}"
                if c in rel:
                    v = rel[c][idx]
                    start = 0.0 if self.relative[c] == "diff" else 1.0
                    parts[name] = pl.Series(name, np.where(ok & np.isfinite(v), v, start))
                elif c in lvl_raw:
                    v = src[c].cast(pl.Float64).to_numpy()[idx]
                    parts[name] = pl.Series(name, np.where(ok & np.isfinite(v), v,
                                                           lvl_raw[c][e]))
                    if c in self.whole:
                        parts[name] = parts[name].round(0)
                else:
                    col = src[c]
                    parts[name] = pl.select(pl.when(pl.Series(ok)).then(
                        col.gather(idx.tolist())).otherwise(None)).to_series().alias(name)
                roles[name] = "lag"
        # one value per entity, modelled where the entity is the row: a level or a continuous
        # attribute is given to the fill as its normal score under the entity component's
        # marginal, and the fill stores no marginal of it (ruling of 2026-11-28: on the row
        # frame a level is a block of identical rows, and a quantile lands inside one block)
        self.scores = []
        for name in list(parts):
            if roles[name] in ("level", "attribute") and efp is not None:
                marg = _entity_marginal(efp.manifest.model.model_dump(mode="json"),
                                        efp.arrays, name)
                if marg is not None:
                    parts[name] = pl.Series(name, _score(marg, parts[name]))
                    self.scores.append(name)
        frame = pl.DataFrame(list(parts.values()))
        # a conditioning column with one value only carries nothing (and a fit refuses it)
        # (nor one whose other values are few in the rows the size rule leaves the fit)
        from ectype.fingerprint.support import size_trim

        sized = frame.filter(pl.Series(size_trim(units, count_minimum(pol), seed, keys=[units])))
        self.conditioning = [c for c in frame.columns if _varies(sized[c], pol)]
        frame = frame.select(self.conditioning)
        self.roles = {c: roles[c] for c in self.conditioning}
        self.scores = [c for c in self.scores if c in self.conditioning]
        self.season = [c for c in self.conditioning if roles[c] == "season"]
        for c in free:
            frame = frame.with_columns((pl.Series(c, rel[c]) if c in rel else src[c]).alias(c))
        self.diagnostics["conditioning"] = list(self.conditioning)

        # 8-9. the fill component: the table model given the conditioning columns
        from ectype.profiler import Profiler
        from ectype.profiling.tolerance import fit_minimum
        with warnings.catch_warnings(), fit_minimum(count_minimum(pol)):
            warnings.simplefilter("ignore")
            ffp = Profiler(policy=pol, seed=seed, suggest_temporal=False, effort=effort,
                           joint="chain_copula", quality="off")._fit(
                frame, conditioning=self.conditioning, scores=self.scores, units=units,
                keep_fit_state=keep_fit_state, targets=False)
        joint = ffp.manifest.model.joint
        assert joint is not None
        self.prefix = [str(c) for c in joint.params.get("conditioning", [])]
        self.fit_frames["fill"] = (ffp, frame, units)
        self.free = free
        self._components = (efp, ffp)
        self._levels_raw = lvl_raw
        self.assumptions = [
            "periods are filled in order; each row is drawn from the table model given the "
            "entity, its attributes and levels, the season position and (with the lag) its "
            "previous period",
            f"stored objects count {self.counted} (ADR-0029's support layer)"]
        if self.not_drawn:
            self.assumptions.append(
                "attributes the entity component does not draw, left out of the output: "
                + ", ".join(self.not_drawn))
        return self

    def _conditions_on(self, src: pl.DataFrame, a: str,
                       schemas: dict[str, ColumnSchema]) -> bool:
        """Ruling 3: pseudonyms, reference keys, identifiers and constants are drawn with the
        entity table and are not conditioning inputs."""
        from ectype.types import Role
        sch = schemas.get(a)
        return sch is None or sch.role == Role.FEATURE

    def _atoms_in(self, etab: pl.DataFrame, pol: DisclosurePolicySpec, seed: int
                  ) -> pl.DataFrame:
        """Review point 4 on the entity table (see :func:`atoms_of`): an atom flag column
        ``__atom__<c>`` (the atom's value, or ``__rest__``) with ``c`` empty at the atoms when
        the rest is summarised; ``c`` set to the atoms alone (the rest's entities drawn to the
        atoms by their shares, a seeded draw) when the rest is dropped."""
        self.atoms = {}
        for c in list(etab.columns):
            if c.startswith(LEVEL) or not etab.schema[c].is_numeric() \
                    or etab.schema[c] == pl.Boolean:
                continue
            x = etab[c].cast(pl.Float64).to_numpy()
            atoms, keep_rest = atoms_of(x, pol)
            if not atoms:
                continue
            at = np.isin(x, atoms)
            if keep_rest:
                lab = np.where(at, np.asarray([repr(float(v)) for v in x], dtype=object), REST)
                etab = etab.with_columns(pl.Series(f"{ATOM}{c}", lab.tolist(), dtype=pl.String),
                                         pl.when(pl.Series(at)).then(None)
                                         .otherwise(pl.col(c)).alias(c))
                self.atoms[c] = {"values": atoms, "rest": True}
            else:
                counts = np.array([float(np.sum(x == v)) for v in atoms])
                rng = stream(seed, *FILL_STREAM, "atoms", c)
                draw = np.asarray(atoms)[rng.choice(len(atoms), int((~at).sum()),
                                                    p=counts / counts.sum())]
                y = x.copy()
                y[~at] = draw
                etab = etab.with_columns(pl.Series(c, y).cast(etab.schema[c]))
                self.atoms[c] = {"values": atoms, "rest": False}
        return etab

    def numeric_row_columns(self) -> list[str]:
        """The row columns with a numeric dtype (the ones a range clips)."""
        return [c for c in self.row_cols
                if (d := _dtype(self.dtypes.get(c))) is not None and d.is_numeric()
                and d != pl.Boolean]

    def _to_rel(self, c: str, y: np.ndarray, lvl: np.ndarray) -> np.ndarray:
        if self.relative[c] == "diff":
            return y - lvl
        return y / np.maximum(lvl, 1e-9)

    def _from_rel(self, c: str, r: np.ndarray, lvl: np.ndarray) -> np.ndarray:
        if self.relative[c] == "diff":
            return r + lvl
        return r * np.maximum(lvl, 1e-9)

    # -- section -----------------------------------------------------------------------------
    def to_section(self, store: ArrayStore, prefix: str = "temporal.") -> dict[str, Any]:
        efp, ffp = self._components
        self.entity_block = (_store_component(efp, store, f"{prefix}entities.")
                             if efp is not None else None)
        self.fill_block = _store_component(ffp, store, f"{prefix}fill.")
        ck = self.clock
        lt: dict[str, Any] = {"shares": dict(self.lifetimes.get("shares", {}))}
        for key in ("start_levels", "start_q", "length_levels", "length_q"):
            if self.lifetimes.get(key) is not None:
                lt[key] = store.put(f"{prefix}lifetimes.{key}",
                                    np.asarray(self.lifetimes[key], dtype=np.float64))
        return {
            "kind": SECTION_KIND, "format": SECTION_FORMAT, "model": MODEL_NAME,
            "enabled": True, "time_col": self.time_col, "entity_col": self.entity_col,
            "entity_dtype": self.entity_dtype,
            "time_dtype": {"kind": ck.time_kind, "time_unit": ck.time_unit,
                           "time_zone": ck.time_zone},
            "cadence": ck.cadence, "start": _iso(ck.start), "end": _iso(ck.end),
            "n_steps": self.n_steps, "n_entities": self.n_entities,
            "value_cols": list(self.value_cols), "attributes": list(self.attributes),
            "row_columns": list(self.row_cols), "dtypes": dict(self.dtypes),
            "whole": sorted(self.whole),
            "lifetimes": lt, "gap_rate": self.gap_rate,
            "column_windows": [w.to_dict() for w in self.windows.values()],
            "lag": self.lag, "relative": dict(self.relative), "levels": list(self.levels),
            "conditioning": {"columns": list(self.conditioning), "roles": dict(self.roles),
                             "prefix": list(self.prefix), "scores": list(self.scores)},
            "plan": self.plan.to_dict(), "atoms": dict(self.atoms),
            "counted": self.counted, "fill_block": FILL_BLOCK,
            "redraw_rounds": REDRAW_ROUNDS,
            "entity_component": self.entity_block, "fill_component": self.fill_block,
            "assumptions": list(self.assumptions), "diagnostics": dict(self.diagnostics),
        }

    @classmethod
    def from_section(cls, section: dict[str, Any], store: ArrayStore,
                     policy: DisclosurePolicySpec | None = None) -> FillModel:
        if section.get("kind") != SECTION_KIND or int(section.get("format", 0)) != SECTION_FORMAT:
            raise GenerationError(f"not a {SECTION_KIND} section of format {SECTION_FORMAT}")
        m = cls()
        ck = m.clock
        m.time_col, m.entity_col = str(section["time_col"]), str(section["entity_col"])
        m.entity_dtype = str(section.get("entity_dtype", "String"))
        td = section["time_dtype"]
        ck.time_kind, ck.time_unit, ck.time_zone = td["kind"], td["time_unit"], td["time_zone"]
        ck.cadence = str(section["cadence"])
        ck.start = _parse_time(section["start"], ck.time_kind)
        ck.end = _parse_time(section["end"], ck.time_kind)
        m.n_steps = ck.n_steps = int(section["n_steps"])
        m.n_entities = int(section["n_entities"])
        m.value_cols = [str(c) for c in section["value_cols"]]
        m.attributes = [str(c) for c in section.get("attributes", [])]
        m.row_cols = [str(c) for c in section.get("row_columns", [])]
        m.dtypes = {str(k): str(v) for k, v in section.get("dtypes", {}).items()}
        m.whole = {str(c) for c in section.get("whole", [])}
        # (the ranges are the fingerprint's own column bounds: set from its column schemas
        # when the model is read from a fingerprint, ``pipeline._model_from_fp``)
        m.ranges = {}
        lt = section["lifetimes"]
        m.lifetimes = {"shares": dict(lt.get("shares", {}))}
        for key in ("start_levels", "start_q", "length_levels", "length_q"):
            if lt.get(key) is not None:
                m.lifetimes[key] = np.asarray(store.get(lt[key]), dtype=np.float64)
        m.gap_rate = float(section.get("gap_rate", 0.0))
        m.windows = {}
        for w in section.get("column_windows", []):
            cw = ColumnWindow.from_dict(w, ck)
            m.windows[cw.column] = cw
        m.lag = bool(section.get("lag", True))
        m.relative = {str(k): str(v) for k, v in (section.get("relative") or {}).items()}
        m.levels = [str(c) for c in section.get("levels", [])]
        cond = section.get("conditioning") or {}
        m.conditioning = [str(c) for c in cond.get("columns", [])]
        m.roles = {str(k): str(v) for k, v in (cond.get("roles") or {}).items()}
        m.prefix = [str(c) for c in cond.get("prefix", [])]
        m.scores = [str(c) for c in cond.get("scores", [])]
        m.season = [c for c in m.conditioning if m.roles.get(c) == "season"]
        m.plan = RowPlan.from_dict(section.get("plan"))
        m.atoms = dict(section.get("atoms") or {})
        m.counted = str(section.get("counted", "entities"))
        m.entity_block = section.get("entity_component")
        m.fill_block = section["fill_component"]
        m.assumptions = [str(a) for a in section.get("assumptions", [])]
        m.diagnostics = dict(section.get("diagnostics", {}))
        m.free = [c for c in m.row_cols if c not in set(m.plan.computed_columns)]
        m._store = store
        if policy is not None:
            m.policy = policy
        return m

    # -- generation --------------------------------------------------------------------------
    def _generators(self) -> tuple[Any, Any]:
        if "fill" not in self._gens:
            if self._store is None:
                raise GenerationError("a fill model generates from its section; save or load "
                                      "the fingerprint first")
            self._gens["entities"] = (_load_component(self.entity_block, self._store,
                                                      self.policy)
                                      if self.entity_block is not None else None)
            self._gens["fill"] = _load_component(self.fill_block, self._store, self.policy)
        return self._gens["entities"], self._gens["fill"]

    def _window(self, request: TemporalRequest) -> tuple[pl.Series, np.ndarray]:
        ck = self.clock
        assert self.start is not None and self.end is not None
        if request.mode == "new_period":
            start = request.start or ck._index(self.end, 2, None)[1]
            idx = ck._index(start, None if request.end is not None
                            else request.n_periods(), request.end)
        else:
            start = request.start or self.start
            n = request.n_periods()
            idx = (ck._index(start, None, request.end) if request.end is not None
                   else ck._index(start, n, None) if n is not None
                   else ck._index(start, None, self.end))
        if idx.len() == 0:
            raise GenerationError("the requested window contains no time steps")
        steps = ck._steps(idx)
        if not np.allclose(steps, np.round(steps)) or float(np.min(steps)) < 0:
            raise GenerationError(f"start {start} is not a period of the fitted cadence "
                                  f"{self.cadence!r} from {self.start} (a fill starts at the "
                                  f"fitted window's start or later)")
        return idx, np.round(steps).astype(np.int64)

    @property
    def cadence(self) -> str:
        return self.clock.cadence

    @property
    def start(self) -> dt.date | dt.datetime | None:
        return self.clock.start

    @property
    def end(self) -> dt.date | dt.datetime | None:
        return self.clock.end

    def generate(self, request: TemporalRequest, seed: int, *,
                 workers: int | None = None) -> pl.DataFrame:
        """One row per alive (entity, period) cell of the request (see the module doc).
        ``workers``: threads that fill the blocks of a period (the output does not depend on
        it). Periods before the requested window are filled (from the fitted window's start)
        and left out; periods after the fitted window continue the entities alive at its
        end."""
        request = request.with_entities(self.n_entities, model="this panel fill")
        if request.freq is not None and request.freq != self.cadence:
            raise GenerationError(f"this model was fitted at cadence {self.cadence!r}; it cannot "
                                  f"generate at freq {request.freq!r}")
        idx, steps = self._window(request)
        gen_e, gen_f = self._generators()
        T, n_ent = self.n_steps, int(request.n_entities or 1)
        K = int(max(T, int(steps.max()) + 1))
        first, length = draw_lifetimes(self.lifetimes, request, T, n_ent, seed,
                                       key=FILL_STREAM)
        _, alive = alive_cells(first, length, T, self.gap_rate, request, seed, key=FILL_STREAM)
        if K > T:
            alive = np.concatenate([alive, np.repeat(alive[:, -1:], K - T, axis=1)], axis=1)
        ent = self._entities(gen_e, n_ent, seed)
        # (the table model writes a text column it does not model as empty cells: left out)
        ent = ent.drop(self.diagnostics.get("attributes_not_drawn") or [], strict=False)
        self._ent_np: dict[str, Any] = {}
        all_dates = self.clock._index(cast("dt.date | dt.datetime", self.start), K, None)
        season = season_columns(all_dates, self.cadence)
        vals: dict[str, np.ndarray] = {c: np.full((n_ent, K), None, dtype=object)
                                       for c in self.row_cols}
        rels: dict[str, np.ndarray] = {c: np.full((n_ent, K), np.nan) for c in self.relative}
        stats = {"kept_breaking": 0, "redrawn": 0}
        n_blocks = (n_ent + FILL_BLOCK - 1) // FILL_BLOCK
        pool = ThreadPoolExecutor(int(workers)) if workers and workers > 1 else None
        try:
            for k in range(int(steps.max()) + 1):
                jobs = []
                for b in range(n_blocks):
                    ids = np.flatnonzero(alive[b * FILL_BLOCK:(b + 1) * FILL_BLOCK, k]) \
                        + b * FILL_BLOCK
                    if ids.size:
                        jobs.append((b, ids))
                args = [(gen_f, ent, season, alive, vals, rels, k, b, ids, seed)
                        for b, ids in jobs]
                results = (list(pool.map(lambda a: self._fill_block(*a), args))
                           if pool is not None else [self._fill_block(*a) for a in args])
                for (_b, ids), (frame, kept, redrawn) in zip(jobs, results):
                    for c in self.row_cols:
                        vals[c][ids, k] = np.asarray(frame[c].to_list(), dtype=object)
                    for c in self.relative:
                        rels[c][ids, k] = frame[f"__rel__{c}"].to_numpy()
                    stats["kept_breaking"] += kept
                    stats["redrawn"] += redrawn
        finally:
            if pool is not None:
                pool.shutdown()
        # the requested periods only
        lo = int(steps.min())
        out_alive = alive[:, lo:int(steps.max()) + 1]
        ei, ki, cols = output_keys(out_alive, idx, self.entity_col, self.time_col,
                                   self.entity_dtype)
        out: dict[str, Any] = dict(cols)
        for c in self.value_cols:
            if c in self.attributes:
                if c not in ent.columns:            # not drawn: left out (see the fit)
                    continue
                s = ent[c].gather(ei.tolist())
            else:
                s = pl.Series(c, vals[c][ei, ki + lo].tolist())
            out[c] = _cast(s.alias(c), self.dtypes.get(c))
        self.last_generation = {"mode": request.mode, "n_rows": int(ei.size),
                                "n_entities": n_ent, "blocks": n_blocks,
                                "trend_extrapolated": bool(K > T), **stats}
        return pl.DataFrame(out)

    def _entities(self, gen_e: Any, n_ent: int, seed: int) -> pl.DataFrame:
        """``n_ent`` entities from the entity component (levels as the fit's pooled level
        when there is none), with the atoms of review point 4 put back."""
        if gen_e is None:
            return pl.DataFrame({"__slot": np.arange(n_ent)})
        s = int(stream(seed, *FILL_STREAM, "entities").integers(0, 2 ** 31 - 1))
        ent = gen_e.generate(n_ent, seed=s)
        for c, a in self.atoms.items():
            flag = f"{ATOM}{c}"
            if a.get("rest") and flag in ent.columns:
                lab = ent[flag].cast(pl.String)
                v = pl.Series([None if x is None or x == REST else float(x)
                               for x in lab.to_list()], dtype=pl.Float64)
                ent = ent.with_columns(pl.when(v.is_not_null()).then(v)
                                       .otherwise(pl.col(c).cast(pl.Float64)).alias(c))
        return ent

    def _conditioning_frame(self, ent: pl.DataFrame, season: dict[str, np.ndarray],
                            alive: np.ndarray, vals: dict[str, np.ndarray],
                            rels: dict[str, np.ndarray], k: int, ids: np.ndarray,
                            schema: dict[str, Any]) -> pl.DataFrame:
        was = alive[ids, k - 1] if k > 0 else np.zeros(ids.size, dtype=bool)
        cols: dict[str, Any] = {}
        for c in self.conditioning:
            role = self.roles.get(c)
            if role == "season":
                cols[c] = pl.Series(c, np.full(ids.size, season[c][k]))
            elif role in ("attribute", "level"):
                cols[c] = ent[c].gather(ids.tolist())
                if c in self.scores:
                    marg = self._marginals.get(c)
                    if marg is None and self.entity_block is not None:
                        assert self._store is not None
                        marg = self._marginals[c] = _entity_marginal(
                            self.entity_block["model"], self._store, c)
                    cols[c] = pl.Series(c, _score(marg, cols[c]))
            elif role == "start":
                cols[c] = pl.Series(c, (~was).astype(np.int64))
            elif role == "window":
                w = self.windows[c[len(WIN):]]
                cols[c] = pl.Series(c, np.full(ids.size, int(not w.outside(np.array([k]))[0]),
                                               dtype=np.int64))
            elif role == "lag":
                base = c[len(LAG):]
                if base in self.relative:
                    start = 0.0 if self.relative[base] == "diff" else 1.0
                    prev = rels[base][ids, k - 1] if k > 0 else np.full(ids.size, np.nan)
                    cols[c] = pl.Series(c, np.where(was & np.isfinite(prev), prev, start))
                elif base in self.levels:
                    prev = (np.asarray([np.nan if p is None else float(p)
                                        for p in vals[base][ids, k - 1]])
                            if k > 0 else np.full(ids.size, np.nan))
                    lvl = self._ent_floats(ent, f"{LEVEL}{base}")[ids]
                    if base in self.whole:
                        lvl = np.round(lvl)
                    cols[c] = pl.Series(c, np.where(was & np.isfinite(prev), prev, lvl))
                else:
                    prev = vals[base][ids, k - 1] if k > 0 else np.full(ids.size, None)
                    cols[c] = pl.Series(c, [p if w else None for p, w in zip(prev, was)])
            dt_ = schema.get(c)
            if dt_ is not None:
                cols[c] = cols[c].cast(dt_, strict=False)
        return pl.DataFrame(cols)

    def _fill_block(self, gen: Any, ent: pl.DataFrame, season: dict[str, np.ndarray],
                    alive: np.ndarray, vals: dict[str, np.ndarray],
                    rels: dict[str, np.ndarray], k: int, b: int, ids: np.ndarray,
                    seed: int) -> tuple[pl.DataFrame, int, int]:
        from ectype.generation.generator import _ROW, _RunStats

        schema = {c.name: _dtype(c.physical_dtype) for c in gen.fingerprint.manifest.columns}
        cond = self._conditioning_frame(ent, season, alive, vals, rels, k, ids, schema)
        zp = gen.encoder.encode_columns(cond, self.prefix,
                                        stream(seed, *FILL_STREAM, k, b, "encode"))
        jr = stream(seed, *FILL_STREAM, k, b, "joint")
        dr = stream(seed, *FILL_STREAM, k, b, "decode")
        stats = _RunStats()

        def draw(rows: np.ndarray) -> pl.DataFrame:
            z = gen.joint.sample_given(self.prefix, zp[rows], jr)
            if gen._perm is not None:
                z = z[:, gen._perm]
            feats = gen.encoder.decode(z, dr)
            df = pl.DataFrame({_ROW: np.zeros(feats.height, dtype=np.int8)})
            df = gen._complete(df.hstack(gen._normalize(feats, stats)), stats)
            return self._finish_rows(df, ent, ids[rows], k)

        everyone = np.arange(ids.size)
        frame = draw(everyone)
        redrawn = kept = 0
        for _ in range(REDRAW_ROUNDS):
            bad = broken(frame, self.plan.rules)
            if not bad.any():
                break
            rows = np.flatnonzero(bad)
            redrawn += int(rows.size)
            again = draw(rows)
            frame = pl.concat([frame.with_row_index("__i").filter(~pl.Series(bad)),
                               again.with_row_index("__i").with_columns(
                                   pl.Series("__i", rows, dtype=pl.UInt32))],
                              how="vertical").sort("__i").drop("__i")
        else:
            kept = int(broken(frame, self.plan.rules).sum())
        return frame, kept, redrawn

    def _ent_floats(self, ent: pl.DataFrame, c: str) -> np.ndarray:
        """Column ``c`` of the generated entities as float64 (null: NaN), made once per
        generation (a gather of a few rows per draw cost a query each)."""
        cache = self.__dict__.setdefault("_ent_np", {})
        out = cache.get(c)
        if out is None:
            out = cache[c] = ent.get_column(c).cast(pl.Float64).to_numpy()
        return out

    def _finish_rows(self, df: pl.DataFrame, ent: pl.DataFrame, ids: np.ndarray, k: int
                     ) -> pl.DataFrame:
        """Back-transform the relative columns, compute the planned columns, round, clip to
        the stored range, blank the cells outside a column window; keep the relative value
        of each relative column for the next period's lag."""
        out: dict[str, pl.Series] = {}
        for c in self.free:
            s = df.get_column(c)
            if c in self.relative:
                lvl = self._ent_floats(ent, f"{LEVEL}{c}")[ids]
                r = s.cast(pl.Float64).to_numpy()
                # (a cell the fill leaves empty stays null, not NaN)
                s = pl.Series(c, self._from_rel(c, r, lvl), nan_to_null=True)
            if s.dtype.is_numeric() and s.dtype != pl.Boolean:
                lo, hi = self.ranges.get(c, (None, None))
                s = _round_clip(s.cast(pl.Float64), c in self.whole, lo, hi)
            out[c] = _cast(s.alias(c), self.dtypes.get(c))
        frame = compute(pl.DataFrame(out), self.plan,
                        {c: _dtype(self.dtypes.get(c)) for c in self.plan.computed_columns})
        cols = []
        for c in self.row_cols:
            s = frame.get_column(c)
            w = self.windows.get(c)
            if w is not None and bool(w.outside(np.array([k]))[0]):
                s = pl.repeat(None, s.len(), dtype=s.dtype, eager=True)
            cols.append(_cast(s.alias(c), self.dtypes.get(c)))
        frame = pl.DataFrame(cols)
        for c in self.relative:
            lvl = self._ent_floats(ent, f"{LEVEL}{c}")[ids]
            y = frame.get_column(c).cast(pl.Float64).to_numpy()
            frame = frame.with_columns(pl.Series(f"__rel__{c}", self._to_rel(c, y, lvl)))
        return frame


def _entity_marginal(model: dict[str, Any], store: ArrayStore, name: str) -> Any:
    """The entity component's marginal of a continuous column ``name`` (``None`` for a
    discrete or categorical column, or one the component does not model)."""
    from ectype.fingerprint.schema import ModelSpec
    from ectype.models.base import marginal_from_spec

    spec = (model.get("marginals") or {}).get(name)
    if spec is None:
        return None
    marg = marginal_from_spec(ModelSpec.model_validate(spec), store)
    return None if getattr(marg, "discrete", False) or spec.get("kind") == "categorical" \
        else marg


def _varies(s: pl.Series, policy: DisclosurePolicySpec) -> bool:
    """Whether a conditioning column has more than one value as the table's schema counts them:
    one value beside others of fewer rows than the minimum in all is a constant (ADR-0031,
    ``profiling.structural``), and a constant conditions nothing."""
    n = s.drop_nulls().rename("v").value_counts(name="n")["n"].to_numpy()
    if n.size <= 1:
        return False
    return not (n.max() >= count_minimum(policy) > int(n.sum() - n.max()))


def _score(marg: Any, values: pl.Series) -> np.ndarray:
    """The normal scores of ``values`` under the marginal ``marg`` (a missing value: 0)."""
    from scipy import special

    x = values.cast(pl.Float64).to_numpy()
    ok = np.isfinite(x)
    out = np.zeros(x.size)
    if ok.any():
        u = np.clip(np.asarray(marg.cdf(x[ok]), dtype=np.float64), 1e-9, 1 - 1e-9)
        out[ok] = special.ndtri(u)
    return out


@functools.lru_cache(maxsize=256)
def _dtype(s: str | None) -> Any:
    from ectype.generation.enforce import dtype_from_string
    return dtype_from_string(s)


def _round_clip(x: pl.Series, whole: bool, lo: float | None, hi: float | None) -> pl.Series:
    """``x`` (float) rounded half to even when ``whole`` and clipped to ``[lo, hi]``: the
    values of ``x.round(0).clip(lo, hi)``, on NumPy when the only NaNs are the nulls (a
    one-column polars query per operation cost about 0.1 ms per draw), else on polars."""
    if not whole and lo is None and hi is None:
        return x
    a = x.to_numpy()
    if int(np.isnan(a).sum()) != x.null_count():   # a NaN that is a value: polars keeps it
        if whole:
            x = x.round(0)
        return x.clip(lo, hi) if lo is not None or hi is not None else x
    if whole:
        a = np.round(a)
    if lo is not None or hi is not None:
        a = np.clip(a, lo, hi)
    return pl.Series(x.name, a, dtype=x.dtype, nan_to_null=True)


def _cast(s: pl.Series, dtype: str | None) -> pl.Series:
    """``s`` as the source dtype (whole numbers rounded for an integer dtype)."""
    from ectype.generation.enforce import cast_to

    target = _dtype(dtype)
    if target is None:
        return s
    if target.is_integer() and s.dtype.is_float():
        # cast_to's own path for a float to an integer dtype (round, then cast)
        return _round_clip(s, True, None, None).cast(target, strict=False)
    return cast_to(s, target)


def describe_fill(section: dict[str, Any], policy: str | None = None) -> list[str]:
    """What a fill section holds, in words (for the profile output and the report)."""
    m = section.get("counted", "entities")
    lines = [
        f"Panel built grid first, then filled from the table model (section format 3, "
        f"ADR-0030): {section.get('n_entities')} entities over {section.get('n_steps')} "
        f"periods of {section.get('cadence')}, one row per entity and period.",
        f"Every stored object of the fill counts {m}"
        + ("" if m == "rows" else " (the panel's entities, ADR-0029)") + "."]
    if (section.get("diagnostics") or {}).get("window_counts") == "rows":
        lines.append("Fewer entities than the policy's minimum are alive together: the first "
                     "and last period count rows, not entities.")
    if section.get("attributes"):
        lines.append(f"Drawn once per entity: {', '.join(section['attributes'])}.")
    rel = section.get("relative") or {}
    if rel:
        lines.append(f"Filled relative to the entity's level: {', '.join(rel)}.")
    comp = [c["column"] for c in (section.get("plan") or {}).get("computed", [])]
    if comp:
        lines.append(f"Computed from the other columns after the fill: {', '.join(comp)}.")
    lines.append("Each period is drawn given the previous one (lag 1)." if section.get("lag")
                 else "Periods are drawn without the previous period (no lag).")
    return lines


__all__ = ["FILL_BLOCK", "MODEL_NAME", "REDRAW_ROUNDS", "SECTION_FORMAT", "FillModel",
           "atoms_of", "describe_fill", "season_columns", "shrunk_levels"]
