"""Grid first, then fill from the table model: the feasibility prototype of ADR-0030.

Fabricated panels only. Nothing under ``src/ectype`` is changed; private functions of the
package are used where the real implementation would add public ones (named in the ADR).

Fit (:meth:`GridFill.fit`), on a long panel ``df`` (entity, time, value columns, attributes):

1. **Skeleton parameters**, as the 0.2 panel section stores them: the cadence (median step in
   days; the prototype handles daily and weekly fixtures only), the window, the number of
   entities, lifetimes (``panel_parts.lifetime_summary``: late and early shares, quantiles
   with ``3m`` such entities) and the gap rate (stored with ``m`` missing periods).
2. **The entity table**: one row per entity, its attributes (columns constant within it) and
   ``lvl_<c>``, the entity's mean of each numeric value column. The ordinary table model is
   fitted on it (``Profiler(seed=1)``), so every threshold counts entities.
3. **The row frame**: one row per source row with the conditioning columns of the variant and
   the value columns. Conditioning columns: calendar (``cal_t`` the position in the window,
   ``cal_woy`` the ISO week for a weekly panel, ``cal_dow`` and ``cal_doy`` for a daily one),
   or ``glob_<c>`` (variant F3: the 0.2 panel model's global component on its model scale);
   attributes and levels (F1 and later); ``lag_<c>`` (F2, F3, F2n): the entity's value one
   period earlier, null at its first period and after a gap. The ordinary table model is
   fitted on it with the conditioning columns first in the chain
   (``joint_options={"first": [...]}``).

Generate (:meth:`GridFill.generate`): draw entities from the entity table's model and their
lifetimes and gaps like the 0.2 panel model; then for each period in turn, for the entities
alive in it, encode their conditioning columns (calendar, attributes, level, last period's
generated values), draw the other latent columns from the chain given them
(:func:`condchain.sample_given`), decode through the fingerprint's encoder (structure, sums,
whole numbers), and redraw rows a hard rule rejects (at most ``REDRAW_ROUNDS`` times, then
kept and counted). Streams: ``stream(seed, "gridfill", <part>, period)``.

Variants: ``F0`` calendar; ``F1`` + attributes and level; ``F2`` + lag 1; ``F3`` global
component in place of calendar, + attributes, level, lag 1; ``F2n`` calendar + attributes +
lag 1 without the level (the "forgets who it is" check); ``F2s`` F2 with the season position
only (no ``cal_t``): tests whether level and absolute position together let the trees learn
one entity's course (added after the first run showed F1 with a lag-1 of 0.77); ``F2sl`` F2s
with a start flag and the level as the lag at a start (added for the two-kind start jumps);
``F2r`` F2sl filling numeric columns relative to the level (added for the runaway values of raw
fills); ``F2rb`` F2r with the entity table's levels shrunk by their sampling variance (added for
F2r's spread). See ``FEATURES``.

Also: a value column constant within every entity becomes an attribute (drawn once per entity,
written to the output); daily, weekly and monthly cadences; ``generate(seed, extra=N)`` adds N
periods after the window (the forecasting check). Known gaps against ADR-0030's design: the
relative fill also applies to discrete states, structure is not planned on raw columns before
the relative step, there are no column windows and no year of the window, generation uses one
stream per period (not entity blocks).
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator
from typing import Any

import condchain
import numpy as np
import polars as pl

import ectype
from ectype.fingerprint.disclosure import resolve_policy
from ectype.generation.enforce import violation_masks
from ectype.generation.generator import _ROW, Generator, _RunStats
from ectype.models.encoding import _jitter, _ndtri
from ectype.rng import stream
from ectype.temporal.panel_parts import lifetime_summary

#: what each variant conditions on (the season position of the cadence is always there,
#: except in F3 where the global component replaces the calendar): ``t`` the position in the
#: window, ``glob`` the 0.2 global component, ``attr`` entity attributes, ``level`` the
#: entity level, ``lag`` lag 1 of every value column, ``start`` a start flag with the lag at
#: an entity's first period (and after a gap) set to its level instead of left empty,
#: ``relative`` the numeric value columns filled relative to the level (y / level, or
#: y - level for a column with negative values; the lag likewise)
FEATURES: dict[str, frozenset[str]] = {
    "F0": frozenset({"t"}),
    "F1": frozenset({"t", "attr", "level"}),
    "F2": frozenset({"t", "attr", "level", "lag"}),
    "F3": frozenset({"glob", "attr", "level", "lag"}),
    "F2n": frozenset({"t", "attr", "lag"}),
    "F2s": frozenset({"attr", "level", "lag"}),
    "F2sl": frozenset({"attr", "level", "lag", "start"}),
    "F2r": frozenset({"attr", "level", "lag", "start", "relative"}),
    # + the levels the entity table is fitted on shrunk by the sampling variance of an
    # entity mean of persistent values (ADR-0026's correction, as an input of the fit only)
    "F2rb": frozenset({"attr", "level", "lag", "start", "relative", "shrink"}),
}
VARIANTS = tuple(FEATURES)
REDRAW_ROUNDS = 20
MISSING = "__missing__"


@contextlib.contextmanager
def conditioning_inputs(cols: list[str]) -> Iterator[None]:
    """While fitting the row frame: the conditioning columns are inputs. They are never
    computed by a structural step (a function, a sum, a ratio, a copy), because the fill draws
    the other columns *given* them. Without this, every column that is constant within an
    entity is a step function of any other such column (one value per entity), and the
    functional detector computes one level from another with breakpoints at entity levels.
    The same holds for orderings: on a daily panel that starts on 1 January the day of the
    year is the position plus one, and an ordering between them becomes a difference
    transform whose target is a conditioning column. The real implementation passes them to
    the detectors as excluded targets; here the detectors are wrapped (suggestions that name
    a conditioning column are kept away from the structure planner)."""
    import re

    from ectype.profiling import copies, functional, ratios, structure, sums
    saved = (functional.detect_functions, sums.plan_sums, ratios.plan_ratios,
             copies.detect_copies, structure.plan_structure)
    names = re.compile(r"\b(" + "|".join(re.escape(c) for c in cols) + r")\b")

    def fn(df: Any, columns: Any, policy: Any = None, *, exclude: Any = (), **kw: Any) -> Any:
        return saved[0](df, columns, policy, exclude=[*exclude, *cols], **kw)

    def ps(*a: Any, exclude: Any = (), **kw: Any) -> Any:
        return saved[1](*a, exclude=[*exclude, *cols], **kw)

    def pr(*a: Any, exclude: Any = (), **kw: Any) -> Any:
        return saved[2](*a, exclude=[*exclude, *cols], **kw)

    def dc(*a: Any, not_targets: Any = (), **kw: Any) -> Any:
        return saved[3](*a, not_targets=sorted({*not_targets, *cols}), **kw)

    def st(df: Any, columns: Any, policy: Any, confirmed: Any, suggestions: Any,
           *a: Any, **kw: Any) -> Any:
        keep = None if suggestions is None else [
            x for x in suggestions if not names.search(str(getattr(x, "expression", "")))]
        return saved[4](df, columns, policy, confirmed, keep, *a, **kw)

    functional.detect_functions, sums.plan_sums, ratios.plan_ratios = fn, ps, pr
    copies.detect_copies, structure.plan_structure = dc, st
    try:
        yield
    finally:
        (functional.detect_functions, sums.plan_sums, ratios.plan_ratios,
         copies.detect_copies, structure.plan_structure) = saved


def _innermost(enc: Any) -> Any:
    while hasattr(enc, "inner") and enc.inner is not enc:
        enc = enc.inner
    return enc


class GridFill:
    def __init__(self, variant: str, *, policy: str = "standard", fit_seed: int = 1,
                 profiler_kwargs: dict[str, Any] | None = None) -> None:
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.has = FEATURES[variant]
        self.policy = resolve_policy(policy)
        self.fit_seed = fit_seed
        self.profiler_kwargs = dict(profiler_kwargs or {})
        self.timings: dict[str, float] = {}
        self.notes: list[str] = []

    # ------------------------------------------------------------------------------ fit
    def fit(self, df: pl.DataFrame, time_col: str, entity_col: str, value_cols: list[str],
            attributes: list[str] | None = None) -> GridFill:
        t0 = time.perf_counter()
        self.time_col, self.entity_col = time_col, entity_col
        self.value_cols = list(value_cols)
        self.attributes = list(attributes or [])
        # a value column constant within every entity is an attribute: drawn once per
        # entity from the entity table, never per row (BASELINE-0.2 finding A)
        k = df.group_by(entity_col).agg([pl.col(c).drop_nulls().n_unique().alias(c)
                                          for c in self.value_cols])
        moved = [c for c in self.value_cols if int(k[c].max() or 0) <= 1]
        if moved and len(moved) < len(self.value_cols):
            self.attributes += moved
            self.value_cols = [c for c in self.value_cols if c not in moved]
            self.notes.append(f"constant within every entity, made attributes: {moved}")
        self.dtypes = {c: df.schema[c] for c in [*self.value_cols, *self.attributes]}
        self.entity_dtype = df.schema[entity_col]
        self.numeric = [c for c in self.value_cols if df.schema[c].is_numeric()]
        self.whole = {c: bool(np.all(np.mod(df[c].drop_nulls().cast(pl.Float64).to_numpy(),
                                            1.0) == 0)) for c in self.numeric}
        d = df.sort(entity_col, time_col)
        times = d[time_col].unique().sort()
        day = times.cast(pl.Date).cast(pl.Int64).to_numpy()
        gap = int(np.median(np.diff(day)))
        #: a monthly panel: every period on the 1st, about a month apart
        self.monthly = bool(np.all(times.cast(pl.Date).dt.day().to_numpy() == 1)) and \
            28 <= gap <= 31
        self.step_days = 30 if self.monthly else gap
        if not self.monthly and self.step_days not in (1, 7):
            raise ValueError("the prototype handles daily, weekly and monthly panels only")
        self.start = times.min()
        self._day0 = int(day[0])
        idx = self._index(d[time_col])
        d = d.with_columns(_idx=idx.cast(pl.Int64))
        self.T = int(d["_idx"].max()) + 1
        codes = d[entity_col].rank("dense").cast(pl.Int64).to_numpy() - 1
        d = d.with_columns(_e=pl.Series(codes))
        self.n_entities = int(codes.max()) + 1
        first = d.group_by("_e").agg(pl.col("_idx").min()).sort("_e")["_idx"].to_numpy()
        last = d.group_by("_e").agg(pl.col("_idx").max()).sort("_e")["_idx"].to_numpy()
        self.lifetimes = lifetime_summary(first, last, self.T, self.policy)
        m = max(1, self.policy.min_category_support)
        span = int((last - first + 1).sum())
        gaps = span - d.height
        self.gap_rate = gaps / span if gaps >= m else 0.0

        # the 0.2 global component, for F3
        self.global_: dict[str, Any] = {}
        if "glob" in self.has:
            from ectype.temporal.panel import PanelModel
            pm = PanelModel().fit(df, time_col, entity_col, self.numeric, self.policy,
                                  seed=self.fit_seed)
            self.global_ = {c: pm.global_[c] for c in pm.series_cols}

        # the entity table
        uses_level = "level" in self.has
        ent = d.group_by("_e").agg(
            *[pl.col(a).first() for a in self.attributes],
            *[pl.col(c).cast(pl.Float64).mean().alias(f"lvl_{c}") for c in self.numeric]
        ).sort("_e")
        self.ent_cols = [*self.attributes, *([f"lvl_{c}" for c in self.numeric]
                                             if uses_level else [])]
        self.fp_entities = None
        ent_fit = ent
        if "shrink" in self.has:
            ent_fit = ent.with_columns([pl.Series(f"lvl_{c}", self._shrunk(df, d, ent, c))
                                        for c in self.numeric])
        if self.ent_cols:
            t1 = time.perf_counter()
            self.fp_entities = ectype.Profiler(
                policy=self.policy, seed=self.fit_seed, suggest_temporal=False,
                **self.profiler_kwargs).fit(ent_fit.select(self.ent_cols))
            self.timings["fit_entities"] = time.perf_counter() - t1

        # the row frame
        rf = (d.join(ent.select("_e", *[f"lvl_{c}" for c in self.numeric]), on="_e")
              .sort("_e", "_idx"))      # the lags below need each entity's rows in time order
        rf = rf.with_columns(self._calendar(rf["_idx"].to_numpy()))
        # relative fill: a numeric value column becomes its ratio to (or, with negative
        # values, its difference from) the entity's level
        self.rel_mode: dict[str, str] = {}
        if "relative" in self.has:
            for c in self.numeric:
                self.rel_mode[c] = "diff" if float(df[c].min()) < 0 else "ratio"
            rf = rf.with_columns([self._to_rel(c, pl.col(c), pl.col(f"lvl_{c}")).alias(c)
                                  for c in self.numeric])
        lags = []
        if "lag" in self.has:
            ok = (pl.col("_idx") - pl.col("_idx").shift(1).over("_e")) == 1
            for c in self.value_cols:
                prev = pl.col(c).shift(1).over("_e")
                lag = pl.when(ok).then(prev).otherwise(None)
                if "start" in self.has and c in self.numeric:
                    # at a start the lag is the entity's level (neutral on the relative scale)
                    lag = lag.fill_null(self._start_lag(c, pl.col(f"lvl_{c}")))
                lags.append(lag.alias(f"lag_{c}"))
            if "start" in self.has:
                lags.append(pl.when(ok).then(0).otherwise(1).cast(pl.Int64).alias("cal_start"))
            rf = rf.with_columns(lags)
        self.cond_cols = self._cond_columns()
        self.row_frame = rf.select(*self.cond_cols, *self.value_cols)
        self.row_entity = rf["_e"].to_numpy()
        first_cols = list(self.cond_cols)
        t1 = time.perf_counter()
        prof_kwargs = {"joint": "chain_copula", **self.profiler_kwargs}
        jo = dict(prof_kwargs.pop("joint_options", {}) or {})
        jo["first"] = first_cols + [f"{MISSING}{c}" for c in first_cols]
        with conditioning_inputs(self.cond_cols):
            self.fp = ectype.Profiler(policy=self.policy, seed=self.fit_seed,
                                      suggest_temporal=False, joint_options=jo,
                                      **prof_kwargs).fit(self.row_frame)
        self.timings["fit_rows"] = time.perf_counter() - t1
        self.gen = Generator(self.fp)
        self.gen_entities = Generator(self.fp_entities) if self.fp_entities is not None else None
        cc = self.gen.joint
        inner = _innermost(self.gen.encoder)
        lost = [c for c in self.cond_cols if c not in cc.columns]
        if lost:
            raise RuntimeError(f"conditioning columns that are not latent columns of the "
                               f"chain (taken by a structural step): {lost}; diagnostics: "
                               f"{self.structure_summary()}")
        self.prefix = [c for c in cc.columns if c in self.cond_cols
                       or (c.startswith(MISSING) and c[len(MISSING):] in self.cond_cols)]
        self.prefix_k = condchain.prefix_length(cc, self.prefix)
        self.codecs = {c.col.name: c for c in inner._codecs}
        for c in self.cond_cols:
            par = getattr(self.codecs[c], "parent", None)
            if par is not None and par not in self.cond_cols:
                raise RuntimeError(f"{c} is encoded conditionally on {par}, a row column")
        self.missing_rates = dict(inner.missing_rates)
        self.timings["fit_total"] = time.perf_counter() - t0
        return self

    def _shrunk(self, df: pl.DataFrame, d: pl.DataFrame, ent: pl.DataFrame, c: str
                ) -> np.ndarray:
        """Entity levels of ``c`` shrunk towards their mean by ``sqrt(tau2 / (tau2 + v_i))``, with
        ``v_i`` the sampling variance of entity ``i``'s mean of AR(1) values over its own
        periods (the 0.2 model's AR(1) by moments on the relative scale) and ``tau2`` the
        variance of the levels minus the mean ``v_i``: the spread between entities without the
        noise their own means carry, which the fill adds back. Log levels for a positive
        column. Inputs of the entity table's fit; nothing per entity is stored."""
        from ectype.temporal.panel import _ar1_mean_var, _moment_ar1
        lvl = ent[f"lvl_{c}"].cast(pl.Float64).to_numpy()
        ratio = float(df[c].min()) >= 0 and bool(np.all(lvl > 0))
        e, k = d["_e"].to_numpy(), d["_idx"].to_numpy()
        y = d[c].cast(pl.Float64).to_numpy()
        R = np.full((self.n_entities, self.T), np.nan)
        R[e, k] = (y / lvl[e] - 1.0) if ratio else (y - lvl[e])
        # the period effects common to all entities (a season, a trend) are not noise of an
        # entity's mean: taken out before the moments, as the 0.2 model takes out its global
        # component (on a relative scale, period means of the ratios)
        with np.errstate(all="ignore"):
            R = R - np.nanmean(R, axis=0, keepdims=True)
        phi, s2 = _moment_ar1(R, stationary=True)
        v = _ar1_mean_var(phi, s2, np.isfinite(R).sum(axis=1))
        L = np.log(lvl) if ratio else lvl
        tau2 = max(float(np.var(L)) - float(np.mean(v)), 0.0)
        # variance-matching: the deviations scaled by sqrt(tau2 / (tau2 + v_i)), so the
        # levels have the between-entity variance tau2 (the posterior means would have less)
        B = np.sqrt(tau2 / (tau2 + v)) if tau2 > 0 else np.zeros_like(v)
        Ls = float(np.mean(L)) + B * (L - float(np.mean(L)))
        self.notes.append(f"{c}: shrink phi {phi:.3f}, mean sd factor {float(np.mean(B)):.3f}")
        return np.exp(Ls) if ratio else Ls

    def _to_rel(self, c: str, y: Any, lvl: Any) -> Any:
        if self.rel_mode[c] == "diff":
            return y.cast(pl.Float64) - lvl
        return y.cast(pl.Float64) / pl.max_horizontal(lvl, pl.lit(1e-9))

    def _start_lag(self, c: str, lvl: Any) -> Any:
        if c in self.rel_mode:
            return pl.lit(0.0 if self.rel_mode[c] == "diff" else 1.0)
        return lvl.cast(self.dtypes[c]) if self.dtypes[c].is_integer() else lvl

    def _from_rel(self, c: str, r: np.ndarray, lvl: np.ndarray) -> np.ndarray:
        y = r + lvl if self.rel_mode[c] == "diff" else r * np.maximum(lvl, 1e-9)
        if self.dtypes[c].is_integer() or self.whole.get(c, False):
            y = np.round(y)
        return y

    def _index(self, t: pl.Series) -> pl.Series:
        """Position of each time value in the window (periods of the cadence)."""
        t = t.cast(pl.Date)
        if self.monthly:
            s = pl.Series([self.start]).cast(pl.Date)
            m0 = int(s.dt.year()[0]) * 12 + int(s.dt.month()[0]) - 1
            return (t.dt.year().cast(pl.Int64) * 12 + t.dt.month().cast(pl.Int64) - 1 - m0)
        return (t.cast(pl.Int64) - self._day0) // self.step_days

    def _dates(self, idx: np.ndarray) -> pl.Series:
        """The date of each position in the window."""
        idx = np.asarray(idx, dtype=np.int64)
        if self.monthly:
            s = pl.Series([self.start]).cast(pl.Date)
            total = int(s.dt.year()[0]) * 12 + int(s.dt.month()[0]) - 1 + idx
            return pl.select(pl.date(pl.Series(total // 12), pl.Series(total % 12 + 1), 1)
                             ).to_series()
        return pl.select(pl.lit(self.start) + pl.duration(
            days=pl.Series(idx * self.step_days, dtype=pl.Int64))).to_series()

    def _calendar(self, idx: np.ndarray) -> list[pl.Series]:
        if "glob" in self.has:
            out = []
            for c, g in self.global_.items():
                out.append(pl.Series(f"glob_{c}", np.asarray(g(idx.astype(np.float64)))))
            return out
        date = self._dates(idx)
        out = [pl.Series("cal_t", idx.astype(np.int64))]
        if self.monthly:
            out.append(date.dt.month().cast(pl.Int64).alias("cal_moy"))
        elif self.step_days == 7:
            out.append(date.dt.week().clip(1, 52).cast(pl.Int64).alias("cal_woy"))
        else:
            out.append(date.dt.weekday().cast(pl.Int64).alias("cal_dow"))
            out.append(date.dt.ordinal_day().clip(1, 365).cast(pl.Int64).alias("cal_doy"))
        return out

    def _cond_columns(self) -> list[str]:
        if "glob" in self.has:
            cal = [f"glob_{c}" for c in self.global_]
        else:
            cal = (["cal_t", "cal_moy"] if self.monthly else ["cal_t", "cal_woy"]
                   if self.step_days == 7 else ["cal_t", "cal_dow", "cal_doy"])
            if "t" not in self.has:
                cal = cal[1:]
        out = list(cal)
        if "attr" in self.has:
            out += self.attributes
        if "level" in self.has:
            out += [f"lvl_{c}" for c in self.numeric]
        if "start" in self.has:
            out.append("cal_start")
        if "lag" in self.has:
            out += [f"lag_{c}" for c in self.value_cols]
        return out

    def structure_summary(self) -> dict[str, Any]:
        dg = self.fp.manifest.diagnostics
        return {k: dg.get(k) for k in ("structure", "copies", "sums", "functions", "entities")
                if dg.get(k)}

    # ------------------------------------------------------------------------- generate
    def _encode_prefix(self, cond: pl.DataFrame, rng: np.random.Generator) -> np.ndarray:
        n = cond.height
        out = np.empty((n, len(self.prefix)))
        for i, name in enumerate(self.prefix):
            if name.startswith(MISSING) and name[len(MISSING):] in self.cond_cols:
                base = name[len(MISSING):]
                rate = self.missing_rates[base]
                miss = cond[base].is_null().to_numpy()
                lo = np.where(miss, 1.0 - rate, 0.0)
                hi = np.where(miss, 1.0, 1.0 - rate)
                out[:, i] = _ndtri(_jitter(lo, hi, rng))
                continue
            codec = self.codecs[name]
            v = codec.values(cond[name].cast(self.row_frame.schema[name]))
            par = getattr(codec, "parent", None)
            zj = (codec.encode(v, rng, parent=self.codecs[par].values(cond[par]))
                  if par is not None else codec.encode(v, rng))
            bad = ~np.isfinite(zj)
            if bad.any():
                zj[bad] = rng.standard_normal(int(bad.sum()))
            out[:, i] = zj
        return out

    def _decode(self, z: np.ndarray, rng: np.random.Generator, stats: _RunStats
                ) -> pl.DataFrame:
        gen = self.gen
        if gen._perm is not None:
            z = z[:, gen._perm]
        feats = gen.encoder.decode(z, rng)
        df = pl.DataFrame({_ROW: np.zeros(feats.height, dtype=np.int8)})
        df = df.hstack(gen._normalize(feats, stats))
        return gen._complete(df, stats)

    def _fill(self, cond: pl.DataFrame, seed: int, k: int, stats: _RunStats
              ) -> pl.DataFrame:
        cc = self.gen.joint
        zp = self._encode_prefix(cond, stream(seed, "gridfill", "encode", k))
        jr = stream(seed, "gridfill", "joint", k)
        dr = stream(seed, "gridfill", "decode", k)
        frame = self._decode(condchain.sample_given(cc, self.prefix, zp, jr), dr, stats)
        cons = self.gen.plan.constraints
        if cons:
            for _ in range(REDRAW_ROUNDS):
                bad = np.zeros(frame.height, dtype=bool)
                for cid, mk in violation_masks(frame, cons).items():
                    stats.violations[cid] = stats.violations.get(cid, 0) + int(mk.sum())
                    bad |= mk
                if not bad.any():
                    break
                rows = np.flatnonzero(bad)
                again = self._decode(condchain.sample_given(cc, self.prefix, zp[rows], jr),
                                     dr, stats)
                frame = pl.concat([frame.with_row_index("_i").filter(~pl.Series(bad)),
                                   again.with_row_index("_i").with_columns(
                                       pl.Series("_i", rows, dtype=pl.UInt32))],
                                  how="vertical").sort("_i").drop("_i")
            else:
                self.kept_violating = getattr(self, "kept_violating", 0) + int(bad.sum())
        return frame

    def _skeleton(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Lifetimes and gaps exactly as the 0.2 panel model draws them (format 2)."""
        K, n_ent = self.T, self.n_entities
        rl = stream(seed, "gridfill", "lifetimes")
        sh = self.lifetimes.get("shares", {})
        u = rl.random((n_ent, 4))
        late = u[:, 2] < float(sh.get("late", 0.0))
        early = u[:, 3] < float(sh.get("early", 0.0))
        sq, sl = self.lifetimes.get("start_q"), self.lifetimes.get("start_levels")
        sf = np.interp(u[:, 0], np.asarray(sl), np.asarray(sq)) if sq is not None else u[:, 0]
        first = np.where(late, np.clip(np.floor(sf * K), 1, K - 1), 0).astype(np.int64)
        lq, ll = self.lifetimes.get("length_q"), self.lifetimes.get("length_levels")
        lf = np.interp(u[:, 1], np.asarray(ll), np.asarray(lq)) if lq is not None else u[:, 1]
        rem = K - first
        length = np.where(early, np.clip(np.round(lf * rem), 1, np.maximum(rem - 1, 1)),
                          rem).astype(np.int64)
        last = first + length - 1
        k_idx = np.arange(K)
        alive = (k_idx[None, :] >= first[:, None]) & (k_idx[None, :] <= last[:, None])
        if self.gap_rate > 0:
            rg = stream(seed, "gridfill", "gaps")
            inner = alive & (k_idx[None, :] > first[:, None]) & (k_idx[None, :] < last[:, None])
            alive &= ~(inner & (rg.random(alive.shape) < self.gap_rate))
        return alive, first

    def generate(self, seed: int, extra: int = 0) -> pl.DataFrame:
        """The source's shape; ``extra`` periods more after the window (the forecasting
        mode): the entities alive in the window's last period continue, without exits or
        gaps in the added periods."""
        t0 = time.perf_counter()
        stats = _RunStats()
        self.kept_violating = 0
        alive, _ = self._skeleton(seed)
        if extra > 0:
            alive = np.concatenate([alive, np.repeat(alive[:, -1:], int(extra), axis=1)],
                                   axis=1)
        n_ent, K = alive.shape
        ent = (self.gen_entities.generate(n_ent, seed=seed)
               if self.gen_entities is not None else pl.DataFrame())
        cal = pl.DataFrame(self._calendar(np.arange(K)))
        vals: dict[str, list[Any]] = {c: [None] * (n_ent * K) for c in self.value_cols}
        out_e, out_k = [], []
        for k in range(K):
            ids = np.flatnonzero(alive[:, k])
            if not ids.size:
                continue
            parts: dict[str, Any] = {c: pl.Series(c, [cal[c][k]] * ids.size,
                                                   dtype=cal.schema[c])
                                     for c in cal.columns if c in self.cond_cols}
            for c in self.ent_cols:
                if c in self.cond_cols:
                    parts[c] = ent[c].gather(ids)
            was = alive[ids, k - 1] if k > 0 else np.zeros(ids.size, dtype=bool)
            if "cal_start" in self.cond_cols:
                parts["cal_start"] = pl.Series("cal_start", (~was).astype(np.int64))
            for c in self.value_cols:
                lc = f"lag_{c}"
                if lc not in self.cond_cols:
                    continue
                pv = [vals[c][i * K + k - 1] if w else None for i, w in zip(ids, was)]
                s = pl.Series(lc, pv, dtype=pl.Float64 if c in self.numeric else None)
                if "start" in self.has and c in self.numeric:
                    lv = ent[f"lvl_{c}"].gather(ids)
                    fill = (pl.Series(np.full(ids.size, 0.0 if self.rel_mode[c] == "diff"
                                              else 1.0)) if c in self.rel_mode else lv)
                    # as in the fit: the level wherever the previous value is empty (a
                    # start, a gap, or an empty cell of the column)
                    have = was & s.is_not_null().to_numpy()
                    s = pl.Series(lc, np.where(have, s.fill_null(0.0).to_numpy(),
                                               fill.cast(pl.Float64).to_numpy()))
                parts[lc] = s.cast(self.row_frame.schema[lc])
            cond = pl.DataFrame([parts[c] for c in self.cond_cols])
            frame = self._fill(cond, seed, k, stats)
            for c in self.value_cols:
                col = frame[c].to_list()
                for i, v in zip(ids, col):
                    vals[c][i * K + k] = v
            out_e.append(ids)
            out_k.append(np.full(ids.size, k))
        e = np.concatenate(out_e)
        kk = np.concatenate(out_k)
        order = np.lexsort((kk, e))
        e, kk = e[order], kk[order]
        width = max(6, len(str(n_ent)))
        ids_s = (pl.Series(self.entity_col, e + 1, dtype=pl.Int64)
                 if self.entity_dtype.is_integer()
                 else pl.Series(self.entity_col, [f"entity_{i + 1:0{width}d}" for i in e]))
        dates = self._dates(kk)
        cols = [ids_s, dates.alias(self.time_col)]
        for c in self.attributes:
            cols.append(ent[c].gather(e).alias(c).cast(self.dtypes[c]))
        for c in self.value_cols:
            s = pl.Series(c, [vals[c][i * K + j] for i, j in zip(e, kk)])
            if c in self.rel_mode:
                lvl = ent[f"lvl_{c}"].cast(pl.Float64).to_numpy()[e]
                empty = s.is_null().to_numpy()
                y = self._from_rel(c, s.cast(pl.Float64).fill_null(0.0).to_numpy(), lvl)
                s = pl.Series(c, y).scatter(np.flatnonzero(empty), None) if empty.any() \
                    else pl.Series(c, y)
            cols.append(s.cast(self.dtypes[c]))
        out = pl.DataFrame(cols)
        self.last = {"seconds": time.perf_counter() - t0, "violations": dict(stats.violations),
                     "kept_violating": self.kept_violating}
        return out


def fit_02(df: pl.DataFrame, time_col: str, entity_col: str, values: list[str]) -> Any:
    """The 0.2 panel model as ``panel_checks.fit_panel`` fits it (numeric columns only)."""
    return ectype.Profiler(seed=1, effort="fast", suggest_temporal=False,
                           temporal={"time_col": time_col, "entity_col": entity_col,
                                     "value_cols": values}).fit(df)


def generate_02(fp: Any, seed: int) -> pl.DataFrame:
    return ectype.generate_temporal(fp, mode="resample", count_policy="natural", seed=seed)


__all__ = ["VARIANTS", "GridFill", "fit_02", "generate_02"]
