"""Constraint inference (M16): candidate constraints as *confirmable suggestions*.

``suggest_constraints`` screens a set of candidate relationships and returns
:class:`~ectype.fingerprint.schema.SuggestedConstraint` entries. Nothing returned here
is binding: a suggestion becomes a hard constraint only through ``Fingerprint.confirm_constraint``
or a manifest edit (design doc section 3.6).

Candidate families (``family``)
-------------------------------
* ``ordering``    ``a <= b`` / ``a < b`` for numeric-numeric or same-kind temporal pairs.
* ``bound``       ``col >= 0``, ``col > 0``, ``col >= 1``, ``col <= 1``, ``col <= 100``: round
  "natural" bounds only. Observed extremes are never emitted.
* ``identity``    ``c == a + b`` and ``c == a * b`` over numeric triples (subtraction is covered:
  ``c == a - b`` is the same relation as ``a == b + c``), with a tolerance derived from the
  detected decimals. Triples are limited to compatible scales and screened on a row sample
  before the full check.
* ``nullability`` ``is_not_null(a) implies is_not_null(b)``, and for low-cardinality
  categoricals ``x == 'v' implies is_not_null(y)`` and ``is_not_null(y) implies x == 'v'``.
* ``fd``          functional dependency between categoricals (``city -> region``). The mapping
  itself is never stored (only its size); it is not expressible in the v0.1 grammar, so the
  expression is the no-op ``true`` and ``evidence["expressible"]`` is ``False``.
* ``unique``      a uniqueness candidate, evidence only (expression ``true``).

Multiplicity-aware confidence
-----------------------------
For each candidate the number of violations ``v`` on ``n`` supporting rows is compared with a
simple null model giving a per-row violation probability ``p0``:

* ordering / identity: a permutation estimate (the partner column is shuffled a few times);
* bound: the values in a band just inside the bound, extrapolated past it with an exponential
  tail model (``_tail_continuation``): if the support continued past the bound, about that
  fraction of rows would fall on the other side;
* nullability: independence of the two null / value indicators;
* fd: a permutation estimate of the non-modal rate within determinant groups;
* unique: a birthday bound over a coarse estimate of the value range.

``p_chance = P(Binomial(n, p0) <= v)`` is the probability that the relationship would hold this
well by chance. A Bonferroni correction over ``candidates_screened`` (all candidates of all
families) gives ``p_adj = min(1, m * p_chance)`` and ``confidence = 1 - p_adj``. Labels:
``high`` for confidence >= 0.99, ``medium`` >= 0.9, else ``low``. Relationships with a small
violation rate (<= 0.1 %) are kept as *soft* suggestions: their violations are recorded and
their label is capped at ``medium``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import combinations, permutations
from typing import Any, cast

import numpy as np
import polars as pl
from scipy import stats

from ectype.fingerprint.disclosure import (
    coarsen,
    count_minimum,
    distinct_kept,
    few,
    rank_only,
    resolve_policy,
    stored_count,
)
from ectype.fingerprint.expressions import (
    Binary,
    Call,
    Column,
    Literal,
    Node,
    check,
    unparse,
)
from ectype.fingerprint.schema import (
    ColumnSchema,
    DisclosurePolicySpec,
    SuggestedConstraint,
)
from ectype.io.values import category_labels, column_to_values
from ectype.rng import stream
from ectype.types import LogicalType, Role

__all__ = ["suggest_constraints", "MAX_SUGGESTIONS", "SOFT_VIOLATION_RATE"]

MAX_SUGGESTIONS = 50
SOFT_VIOLATION_RATE = 0.001          # at most 0.1 % violations for a "soft" suggestion
MIN_CONFIDENCE = 0.5                 # suggestions below this are dropped
HIGH_CONFIDENCE = 0.99
MEDIUM_CONFIDENCE = 0.9
SOFT_CONFIDENCE_CAP = 0.98           # soft suggestions never reach the "high" label
N_SHUFFLES = 3
MIN_SUPPORT = 20
IDENTITY_SCREEN_ROWS = 256
MAX_LOW_CARDINALITY = 20
MAX_FD_LEVELS = 1000
BOUND_BAND_FRACTION = 0.1            # band width as a fraction of the 10-90 % spread
BOUND_TAIL_MIN_K = 10                # the bound tail model uses the max(10, sqrt(n)) nearest values
UNIQUE_MIN_ROWS = 50
# beyond the candidate budget (``_beyond_budget``): the sample of the vectorised look, the
# rows above the soft rate it lets an ordering break on, the sample of the identity look,
# and the most candidates it hands to the full check
PRESCREEN_ROWS = 2000
PRESCREEN_SLACK = 2
PRESCREEN_IDENTITY_ROWS = 16
MAX_PRESCREENED = 20_000

_RELATIONAL_ROLES = (Role.FEATURE, Role.DERIVED)
_FAMILY_ORDER = {"identity": 0, "ordering": 1, "nullability": 2, "bound": 3, "fd": 4, "unique": 5}


# ---------------------------------------------------------------------------------------------
# Internal records
# ---------------------------------------------------------------------------------------------


@dataclass
class _Raw:
    family: str
    expression: str
    support: int
    violations: int
    log_p: float                      # natural log of the chance probability (unadjusted)
    description: str
    evidence: dict[str, Any] = field(default_factory=dict)
    expressible: bool = True
    #: the chance rate and the rows ``log_p`` was computed with: ``log_p`` is computed again
    #: from the stored counts (ADR-0031), so that it does not give back the exact violations
    p0: float | None = None
    trials: int | None = None


@dataclass
class _Num:
    values: np.ndarray                # float64, NaN for null (temporal: common unit)
    kind: str                         # "num" | "date" | "datetime"
    tz: str | None
    col: ColumnSchema
    #: ``values`` with the ``m - 1`` most extreme on each side brought in by rank
    #: (:func:`_ranked`): what every chance probability, scale and range is computed on, so
    #: that how far out those values lie decides nothing (ADR-0031, fourth form); violations
    #: are counted on ``values``
    ranked: np.ndarray = field(default_factory=lambda: np.empty(0))


@dataclass
class _Ctx:
    df: pl.DataFrame
    n: int
    policy: DisclosurePolicySpec
    seed: int
    by_name: dict[str, ColumnSchema]
    nums: dict[str, _Num]
    cats: dict[str, tuple[np.ndarray, list[str]]]   # name -> (codes with -1 for null, labels)
    nulls: dict[str, np.ndarray]
    soft_max: int
    #: :func:`_scale` of each numeric column, computed once (an identity check needs three)
    scales: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def _col(name: str) -> Column:
    return Column(name)


def _text(node: Node) -> str:
    return unparse(node)


def _allowed_violations(n: int) -> int:
    return int(math.floor(SOFT_VIOLATION_RATE * n))


def _log_chance(v: int, n: int, p0: float) -> float:
    """ln P(Binomial(n, p0) <= v)."""
    p0 = float(min(max(p0, 1e-300), 1.0))
    if p0 >= 1.0:
        return 0.0 if v >= n else -math.inf
    return float(min(0.0, stats.binom.logcdf(v, n, p0)))


def _rate(hits: float, trials: float) -> float:
    """Violation-rate estimate with a half pseudo-count (never exactly 0 or 1)."""
    return (hits + 0.5) / (trials + 1.0)


def _c(x: float, policy: DisclosurePolicySpec) -> float:
    return coarsen(float(x), policy) if math.isfinite(x) else float(x)


def _is_numeric_dtype(dt: pl.DataType) -> bool:
    return dt.is_numeric() and dt != pl.Boolean


def _ranked(v: np.ndarray, policy: DisclosurePolicySpec) -> np.ndarray:
    """:func:`~ectype.fingerprint.disclosure.rank_only` of the finite values of ``v``, NaN kept
    where ``v`` is NaN (under ``research`` ``v`` itself)."""
    ok = np.isfinite(v)
    if count_minimum(policy) <= 1 or not ok.any():
        return v
    out = v.copy()
    out[ok] = rank_only(v[ok], policy)
    return out


def _prepare(df: pl.DataFrame, columns: list[ColumnSchema], policy: DisclosurePolicySpec,
             seed: int) -> _Ctx:
    n = df.height
    by_name = {c.name: c for c in columns if c.name in df.columns}
    nums: dict[str, _Num] = {}
    cats: dict[str, tuple[np.ndarray, list[str]]] = {}
    nulls: dict[str, np.ndarray] = {}
    for name, col in by_name.items():
        s = df.get_column(name)
        if col.role == Role.EXCLUDED:
            continue
        nulls[name] = s.is_null().to_numpy()
        if col.role not in _RELATIONAL_ROLES:
            continue
        lt = col.logical_type
        dt = s.dtype
        if lt in (LogicalType.CONTINUOUS, LogicalType.DISCRETE) and _is_numeric_dtype(dt):
            v = column_to_values(s, col)
            nums[name] = _Num(v, "num", None, col, _ranked(v, policy))
        elif lt == LogicalType.DATETIME and (dt == pl.Date or isinstance(dt, pl.Datetime)):
            v = column_to_values(s, col)
            kind = "date" if dt == pl.Date else "datetime"
            tz = getattr(dt, "time_zone", None)
            nums[name] = _Num(v, kind, tz, col, _ranked(v, policy))
        elif lt == LogicalType.CATEGORICAL:
            labels = category_labels(s)
            uniq = labels.drop_nulls().unique().sort().to_list()
            # (the labels left with m - 1 rows taken away, the rarest first: ADR-0031, R3/R4)
            # (under fixed names: a user's column may be named "__n__")
            kept = distinct_kept(labels.drop_nulls().rename("value").value_counts(name="n")
                                 ["n"].to_numpy(), policy)
            if 2 <= kept <= MAX_FD_LEVELS:
                lookup = {u: i for i, u in enumerate(uniq)}
                codes = labels.replace_strict(lookup, return_dtype=pl.Int64).fill_null(-1) \
                    .to_numpy().astype(np.int64)
                cats[name] = (codes, [str(u) for u in uniq])
    return _Ctx(df=df, n=n, policy=policy, seed=seed, by_name=by_name, nums=nums, cats=cats,
                # fewer violations than the minimum are none (ADR-0031): such a rule is a
                # candidate whatever the soft limit
                nulls=nulls, soft_max=max(_allowed_violations(n), count_minimum(policy) - 1))


# ---------------------------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------------------------


def _ordering(ctx: _Ctx, a: str, b: str) -> list[_Raw]:
    """``a <= b`` / ``a < b`` and the reverse direction (4 candidates)."""
    x, y = ctx.nums[a].values, ctx.nums[b].values
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < MIN_SUPPORT:
        return []
    x, y = x[ok], y[ok]
    # the chance rate from rank-only values (ADR-0031): rows far beyond the partner's range
    # break the ordering in the shuffles as rows at the m-th most extreme value would
    xr, yr = ctx.nums[a].ranked[ok], ctx.nums[b].ranked[ok]
    # Every value is finite here, so ``y > x`` is ``not x >= y``: two passes count all four
    # comparisons, and the shuffles are drawn only when a direction holds (they come from
    # this pair's own stream, so leaving them out changes nothing else).
    x_gt = int(np.count_nonzero(x > y))
    x_ge = int(np.count_nonzero(x >= y))
    counts = {"x": (x_gt, x_ge), "y": (n - x_ge, n - x_gt)}
    shuffled: list[tuple[int, int]] = []

    def shuffles() -> tuple[int, int]:
        """``sum(x > p)`` and ``sum(x >= p)`` over the shuffles ``p`` of ``y``."""
        if not shuffled:
            rng = stream(ctx.seed, "constraints", "ordering", a, b)
            perms = [yr[rng.permutation(n)] for _ in range(N_SHUFFLES)]
            shuffled.append((sum(int(np.count_nonzero(xr > p)) for p in perms),
                             sum(int(np.count_nonzero(xr >= p)) for p in perms)))
        return shuffled[0]

    trials = n * N_SHUFFLES
    out: list[_Raw] = []
    for lo_name, hi_name, side in ((a, b, "x"), (b, a, "y")):
        gt, ge = counts[side]
        if gt > ctx.soft_max:
            continue
        s_gt, s_ge = shuffles()
        if side == "x":
            p_gt = _rate(s_gt, trials)
            p_ge = _rate(s_ge, trials)
        else:
            p_gt = _rate(trials - s_ge, trials)
            p_ge = _rate(trials - s_gt, trials)
        if ge <= ctx.soft_max:
            op, v, p0 = "<", ge, p_ge
        else:
            op, v, p0 = "<=", gt, p_gt
        expr = _text(Binary(op, _col(lo_name), _col(hi_name)))
        out.append(_Raw(
            family="ordering", expression=expr, support=n, violations=v,
            log_p=_log_chance(v, n, p0), p0=p0, trials=n,
            description=f"{lo_name} {op} {hi_name}",
            evidence={"method": "permutation", "shuffles": N_SHUFFLES,
                      "null_violation_rate": _c(p0, ctx.policy)},
        ))
    return out


_LOWER = ((1.0, ">="), (0.0, ">"), (0.0, ">="))   # strongest first
_UPPER = ((1.0, "<="), (100.0, "<="))


def _bound(ctx: _Ctx, name: str) -> list[_Raw]:
    """Round natural bounds; at most one lower and one upper bound per column."""
    v = ctx.nums[name].values
    ok = np.isfinite(v)
    v, vr = v[ok], ctx.nums[name].ranked[ok]
    n = int(v.size)
    if n < MIN_SUPPORT:
        return []
    # violations are counted on the values; the spread and the density near the bound, which
    # give the chance rate, on rank-only values (ADR-0031)
    q10, q90 = np.quantile(vr, [0.1, 0.9])
    h = BOUND_BAND_FRACTION * float(q90 - q10)
    if not h > 0:
        return []
    out: list[_Raw] = []
    for cands, side in ((_LOWER, "lower"), (_UPPER, "upper")):
        best: _Raw | None = None
        for rank, (b, op) in enumerate(cands):
            if op == ">=":
                viol = int(np.sum(v < b))
                inside = vr[(vr >= b) & (vr <= b + h)] - b
            elif op == ">":
                viol = int(np.sum(v <= b))
                inside = vr[(vr > b) & (vr <= b + h)] - b
            else:
                viol = int(np.sum(v > b))
                inside = b - vr[(vr <= b) & (vr >= b - h)]
            band = int(inside.size)
            if viol > ctx.soft_max or band == 0:
                continue
            near = np.sort(inside)[:max(BOUND_TAIL_MIN_K, math.ceil(math.sqrt(n)))]
            p0 = _rate(near.size * _tail_continuation(near), n)
            lit = Literal(int(b), "int")
            expr = _text(Binary(op, _col(name), lit))
            raw = _Raw(
                family="bound", expression=expr, support=n, violations=viol,
                log_p=_log_chance(viol, n, p0), p0=p0, trials=n,
                description=f"{side} bound {name} {op} {int(b)}",
                evidence={"method": "boundary_density", "side": side,
                          "null_violation_rate": _c(p0, ctx.policy), "strength_rank": rank},
            )
            if best is None or raw.log_p < best.log_p - 1e-9:
                best = raw
        if best is not None:
            out.append(best)
    return out


def _tail_continuation(dist: np.ndarray) -> float:
    """Share of the band mass expected beyond the bound if the support continued past it.

    ``dist`` are the distances from the bound (>= 0) of the ``k`` values nearest to it
    (``k = max(BOUND_TAIL_MIN_K, sqrt(n))``, within the band). The tail is modelled as
    exponential towards the bound: conditional on lying below the band edge ``d_max`` the
    distance ``d_max - d`` is exponential with MLE scale ``beta = mean(d_max - d)``, so the mass
    beyond the bound is ``k * exp(-d_max / beta)``. A tail that thins out before the bound
    (e.g. a lognormal near 1) gives little mass beyond it, so a bound the data merely has not
    reached yet is not reported with high confidence; mass piled up at the bound gives ~1.
    """
    d = np.asarray(dist, dtype=float)
    if d.size == 0:
        return 0.0
    d_max = float(d.max())
    if d_max <= 0.0:
        return 1.0                       # everything sits on the bound
    beta = float(np.mean(d_max - d))
    if beta <= 0.0:
        return 0.0
    return float(math.exp(-d_max / beta))


def _scale(v: np.ndarray) -> float:
    a = np.abs(v[np.isfinite(v)])
    if a.size == 0:
        return 0.0
    return float(np.median(a)) or float(np.mean(a))


def _identity_tolerance(c: ColumnSchema, a: ColumnSchema, b: ColumnSchema
                        ) -> tuple[str, float, float]:
    """Return (mode, abs_tol, rel_tol). mode: "exact" | "abs" | "rel"."""
    if all(col.integer_valued or col.decimals == 0 for col in (a, b, c)):
        return "exact", 0.0, 0.0
    if c.decimals is not None and c.decimals <= 6:
        return "abs", float(10.0 ** -c.decimals), 0.0
    return "rel", 1e-9, 1e-6


def _identity_node(op: str, c: str, a: str, b: str, mode: str, atol: float, rtol: float) -> Node:
    rhs = Binary(op, _col(a), _col(b))
    if mode == "exact":
        return Binary("==", _col(c), rhs)
    diff = Call("abs", (Binary("-", _col(c), rhs),))
    if mode == "abs":
        return Binary("<=", diff, Literal(atol, "float"))
    tol = Binary("+", Binary("*", Literal(rtol, "float"), Call("abs", (_col(c),))),
                 Literal(atol, "float"))
    return Binary("<=", diff, tol)


def _col_scale(ctx: _Ctx, name: str) -> float:
    if name not in ctx.scales:
        ctx.scales[name] = _scale(ctx.nums[name].ranked)
    return ctx.scales[name]


def _identity(ctx: _Ctx, op: str, c: str, a: str, b: str, screen_idx: np.ndarray) -> list[_Raw]:
    nc, na, nb = ctx.nums[c], ctx.nums[a], ctx.nums[b]
    sc, sa, sb = _col_scale(ctx, c), _col_scale(ctx, a), _col_scale(ctx, b)
    if min(sc, sa, sb) <= 0:
        return []
    if op == "+":
        if abs(math.log10(sc) - math.log10(max(sa, sb))) > 1.0:
            return []
    elif abs(math.log10(sc) - (math.log10(sa) + math.log10(sb))) > 1.5:
        return []
    mode, atol, rtol = _identity_tolerance(nc.col, na.col, nb.col)

    def resid(cv: np.ndarray, av: np.ndarray, bv: np.ndarray) -> np.ndarray:
        f = av + bv if op == "+" else av * bv
        return np.abs(cv - f) - (atol + rtol * np.abs(cv)) * (1 + 1e-9)

    # fast screen on a row sample
    cs, as_, bs = nc.values[screen_idx], na.values[screen_idx], nb.values[screen_idx]
    ok = np.isfinite(cs) & np.isfinite(as_) & np.isfinite(bs)
    # (fewer than m breaking rows refuse nothing in the screen either, as in the full check
    # below: ADR-0031, R1)
    if ok.sum() < min(MIN_SUPPORT, len(screen_idx)) or \
            int(np.sum(resid(cs[ok], as_[ok], bs[ok]) > 0)) > \
            max(1, count_minimum(ctx.policy) - 1):
        return []
    ok = np.isfinite(nc.values) & np.isfinite(na.values) & np.isfinite(nb.values)
    n = int(ok.sum())
    if n < MIN_SUPPORT:
        return []
    cv, av, bv = nc.values[ok], na.values[ok], nb.values[ok]
    v = int(np.sum(resid(cv, av, bv) > 0))           # exact arithmetic on the values
    if v > ctx.soft_max:
        return []
    # the chance rate from shuffles of rank-only values (ADR-0031)
    cr, ar, br = nc.ranked[ok], na.ranked[ok], nb.ranked[ok]
    rng = stream(ctx.seed, "constraints", "identity", op, c, a, b)
    hits = sum(int(np.sum(resid(cr[rng.permutation(n)], ar, br) > 0)) for _ in range(N_SHUFFLES))
    p0 = _rate(hits, n * N_SHUFFLES)
    node = _identity_node(op, c, a, b, mode, atol, rtol)
    return [_Raw(
        family="identity", expression=_text(node), support=n, violations=v,
        log_p=_log_chance(v, n, p0), p0=p0, trials=n,
        description=f"{c} == {a} {op} {b}",
        evidence={"method": "permutation", "shuffles": N_SHUFFLES,
                  "null_violation_rate": _c(p0, ctx.policy), "tolerance_mode": mode,
                  "abs_tolerance": atol, "rel_tolerance": rtol},
    )]


def _null_implies(ctx: _Ctx, a: str, b: str) -> list[_Raw]:
    """``is_not_null(a) implies is_not_null(b)``."""
    na, nb = ctx.nulls[a], ctx.nulls[b]
    n = ctx.n
    v = int(np.sum(~na & nb))
    if v > ctx.soft_max:
        return []
    p0 = float(np.mean(~na)) * float(np.mean(nb))
    expr = _text(Binary("implies", Call("is_not_null", (_col(a),)),
                        Call("is_not_null", (_col(b),))))
    return [_Raw(
        family="nullability", expression=expr, support=n, violations=v,
        log_p=_log_chance(v, n, p0), p0=p0, trials=n,
        description=f"{b} is present whenever {a} is present",
        evidence={"method": "independence", "null_violation_rate": _c(p0, ctx.policy)},
    )]


def _value_literal(ctx: _Ctx, x: str, label: str) -> Literal | None:
    dt = ctx.df.schema[x]
    if dt == pl.String or isinstance(dt, pl.Categorical | pl.Enum):
        return Literal(label, "str")
    if dt.is_integer():
        try:
            return Literal(int(label), "int")
        except ValueError:
            return None
    return None


def _value_implies(ctx: _Ctx, x: str, code: int, y: str) -> list[_Raw]:
    """``x == 'v' implies is_not_null(y)`` and ``is_not_null(y) implies x == 'v'``."""
    codes, labels = ctx.cats[x]
    lit = _value_literal(ctx, x, labels[code])
    if lit is None:
        return []
    n = ctx.n
    is_v = codes == code
    ynull = ctx.nulls[y]
    eq = Binary("==", _col(x), lit)
    notnull_y = Call("is_not_null", (_col(y),))
    out: list[_Raw] = []
    # x == v  implies  y not null
    v1 = int(np.sum(is_v & ynull))
    if v1 <= ctx.soft_max:
        p0 = float(np.mean(is_v)) * float(np.mean(ynull))
        out.append(_Raw(
            family="nullability", expression=_text(Binary("implies", eq, notnull_y)),
            support=n, violations=v1, log_p=_log_chance(v1, n, p0), p0=p0, trials=n,
            description=f"{y} is present whenever {x} == {labels[code]!r}",
            evidence={"method": "independence", "null_violation_rate": _c(p0, ctx.policy)},
        ))
    # y not null  implies  x == v
    v2 = int(np.sum(~ynull & ~is_v))
    if v2 <= ctx.soft_max:
        p0 = float(np.mean(~ynull)) * float(np.mean(~is_v))
        out.append(_Raw(
            family="nullability", expression=_text(Binary("implies", notnull_y, eq)),
            support=n, violations=v2, log_p=_log_chance(v2, n, p0), p0=p0, trials=n,
            description=f"{y} is present only when {x} == {labels[code]!r}",
            evidence={"method": "independence", "null_violation_rate": _c(p0, ctx.policy)},
        ))
    return out


def _fd_violations(xc: np.ndarray, yc: np.ndarray, ky: int, kx: int) -> int:
    joint = np.bincount(xc * ky + yc, minlength=kx * ky).reshape(kx, ky)
    return int(joint.sum() - joint.max(axis=1).sum())


def _fd(ctx: _Ctx, x: str, y: str) -> list[_Raw]:
    xc, xl = ctx.cats[x]
    yc, yl = ctx.cats[y]
    ok = (xc >= 0) & (yc >= 0)
    n = int(ok.sum())
    kx, ky = len(xl), len(yl)
    # (the labels left with m - 1 rows taken away decide the gate: ADR-0031, R4; under
    # research the label counts as released)
    gx, gy = kx, ky
    if count_minimum(ctx.policy) > 1:
        gx = distinct_kept(np.bincount(xc[ok], minlength=kx), ctx.policy)
        gy = distinct_kept(np.bincount(yc[ok], minlength=ky), ctx.policy)
    if n < MIN_SUPPORT or gx < gy or gx > n // 2:
        return []
    xc, yc = xc[ok], yc[ok]
    v = _fd_violations(xc, yc, ky, kx)
    if v > ctx.soft_max:
        return []
    present = int(np.unique(xc).size)
    eff = n - present                        # the first row of each group cannot violate
    if eff <= 0:
        return []
    rng = stream(ctx.seed, "constraints", "fd", x, y)
    hits = sum(_fd_violations(xc, yc[rng.permutation(n)], ky, kx) for _ in range(N_SHUFFLES))
    p0 = _rate(hits, eff * N_SHUFFLES)
    desc = f"{x} -> {y}"
    return [_Raw(
        family="fd", expression="true", support=n, violations=v,
        log_p=_log_chance(v, eff, p0), p0=p0, trials=eff, description=desc, expressible=False,
        evidence={"method": "permutation", "shuffles": N_SHUFFLES,
                  "null_violation_rate": _c(p0, ctx.policy), "determinant": x,
                  "dependent": y,
                  # the determinant's values with m - 1 rows taken away (ADR-0031, R4)
                  "mapping_size": distinct_kept(np.bincount(xc), ctx.policy),
                  "enforcement": "functional dependencies are not expressible in the v0.1 "
                                 "expression grammar; measured only"},
    )]


def _unique(ctx: _Ctx, name: str) -> list[_Raw]:
    col = ctx.by_name[name]
    s = ctx.df.get_column(name).drop_nulls()
    n = s.len()
    # unique but for fewer rows in excess than the minimum (ADR-0031, R1; n is at least
    # UNIQUE_MIN_ROWS, more than m - 1 + m, so the support side holds)
    if n < UNIQUE_MIN_ROWS or not few(n - s.n_unique(), ctx.policy):
        return []
    lt = col.logical_type
    if lt in (LogicalType.CONTINUOUS, LogicalType.DISCRETE, LogicalType.CATEGORICAL) and \
            _is_numeric_dtype(s.dtype):
        if not (col.integer_valued or s.dtype.is_integer()):
            return []                        # real-valued uniqueness is trivial
        # the value range of the birthday bound from rank-only values (ADR-0031)
        q01, q99 = np.quantile(rank_only(s.cast(pl.Float64).to_numpy(), ctx.policy),
                               [0.01, 0.99])
        span = float(q99 - q01) / 0.98 + 1.0
    elif s.dtype == pl.String and count_minimum(ctx.policy) > 1:
        # every value, and a character only when at least the minimum of values hold it
        # (ADR-0031, R2: the first 1,000 values and every character of them let one value
        # with a new character, or one empty cell among them, move the stored bound)
        held = (s.str.split("").list.unique().explode().drop_nulls().rename("char")
                .value_counts(name="n"))
        alphabet = int((held["n"] >= count_minimum(ctx.policy)).sum()) or 1
        length = float(cast(float, s.str.len_chars().median() or 1.0))
        span = float(min(alphabet ** length, 1e18))
    elif s.dtype == pl.String:
        sample = s.head(1000)
        alphabet = len(set("".join(sample.to_list()))) or 1
        length = float(cast(float, sample.str.len_chars().median() or 1.0))
        span = float(min(alphabet ** length, 1e18))
    else:
        return []
    if count_minimum(ctx.policy) > 1:
        # the bound counts the filled rows as stored (ADR-0031): the exact count, with the
        # table's row count, gave the number of empty cells back
        n = stored_count(n, ctx.df.height, ctx.policy) or n
    log_p = -n * (n - 1) / (2.0 * max(span, 1.0))     # birthday bound on "no collisions"
    return [_Raw(
        family="unique", expression="true", support=n, violations=0, log_p=log_p,
        description=f"{name} is unique", expressible=False,
        evidence={"method": "birthday",
                  "enforcement": "uniqueness is not expressible in the v0.1 expression "
                                 "grammar; evidence only"},
    )]


# ---------------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------------


def _id_for(raw: _Raw) -> str:
    key = raw.expression if raw.expressible else f"{raw.family}|{raw.description}"
    return "c_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _label(conf: float) -> str:
    if conf >= HIGH_CONFIDENCE:
        return "high"
    if conf >= MEDIUM_CONFIDENCE:
        return "medium"
    return "low"


class _IdentityTasks:
    """The identity candidates ``c == a op b`` over the numeric columns, the last family of
    :func:`_tasks`, enumerated lazily (a table of 280 numeric columns has 21 million of them,
    and building them all took most of the time of a wide table's suggestions). Iterating
    gives the tasks in the order the list used to hold them."""

    def __init__(self, ctx: _Ctx, names: list[str], screen_idx: np.ndarray) -> None:
        self.ctx, self.names, self.screen_idx = ctx, names, screen_idx

    def __len__(self) -> int:
        n = len(self.names)
        return 6 * (n * (n - 1) * (n - 2) // 6)

    def keys(self) -> Iterator[tuple[str, str, str, str]]:
        """``(op, c, a, b)`` in task order."""
        for trio in combinations(self.names, 3):
            for c in trio:
                a, b = (t for t in trio if t != c)
                for op in ("+", "*"):
                    yield op, c, a, b

    def __iter__(self) -> Iterator[tuple[int, Callable[[], list[_Raw]]]]:
        for op, c, a, b in self.keys():
            yield 1, partial(_identity, self.ctx, op, c, a, b, self.screen_idx)


def _tasks(ctx: _Ctx, seed: int) -> tuple[list[tuple[int, Callable[[], list[_Raw]]]],
                                          _IdentityTasks | None]:
    """Candidate tasks in priority order as (number of candidates, thunk): every family but
    the identities as a list, and the identities, which come last, lazily (or None)."""
    tasks: list[tuple[int, Callable[[], list[_Raw]]]] = []
    num_names = [k for k, v in ctx.nums.items() if v.kind == "num"]
    names = list(ctx.nums)
    # bounds
    for name in num_names:
        tasks.append((len(_LOWER) + len(_UPPER), partial(_bound, ctx, name)))
    # ordering
    for a, b in combinations(names, 2):
        na, nb = ctx.nums[a], ctx.nums[b]
        if na.kind == nb.kind and na.tz == nb.tz:
            tasks.append((4, partial(_ordering, ctx, a, b)))
    # nullability
    # fewer empty cells than the minimum are none (ADR-0031): no nullability candidate
    with_nulls = [k for k, m in ctx.nulls.items()
                  if int(m.sum()) >= count_minimum(ctx.policy)]
    for a, b in permutations(with_nulls, 2):
        tasks.append((1, partial(_null_implies, ctx, a, b)))
    min_support = max(ctx.policy.min_category_support, ctx.policy.rare_cell_min)
    for x, (codes, labels) in ctx.cats.items():
        counts = np.bincount(codes[codes >= 0], minlength=len(labels))
        # (the labels left with m - 1 rows taken away, the rarest first: a label of fewer
        # rows refuses nothing; ADR-0031, R4. Under research the plain count.)
        if distinct_kept(counts, ctx.policy) > MAX_LOW_CARDINALITY:
            continue
        for code in range(len(labels)):
            if counts[code] < min_support:
                continue
            for y in with_nulls:
                if y != x:
                    tasks.append((2, partial(_value_implies, ctx, x, code, y)))
    # functional dependencies
    for x, y in permutations(ctx.cats, 2):
        tasks.append((1, partial(_fd, ctx, x, y)))
    # uniqueness
    for name in ctx.nulls:
        tasks.append((1, partial(_unique, ctx, name)))
    # identities (last: the most numerous family)
    idents = None
    if num_names and ctx.n > 0:
        rng = stream(seed, "constraints", "identity_screen")
        k = min(ctx.n, IDENTITY_SCREEN_ROWS)
        screen_idx = np.sort(rng.choice(ctx.n, size=k, replace=False))
        idents = _IdentityTasks(ctx, num_names, screen_idx)
    return tasks, idents


def _prescreen_rows(ctx: _Ctx, seed: int, k: int) -> np.ndarray:
    rng = stream(seed, "constraints", "prescreen")
    return np.sort(rng.choice(ctx.n, size=min(ctx.n, k), replace=False))


def _orderings_that_may_hold(ctx: _Ctx, pairs: list[tuple[str, str]], seed: int
                             ) -> list[tuple[str, str]]:
    """The pairs of ``pairs`` whose ordering, in one direction or the other, breaks on at
    most ``PRESCREEN_SLACK`` more rows of a :data:`PRESCREEN_ROWS` sample than the soft rate
    allows (rows with both values present; at least ``MIN_SUPPORT`` of them, or the pair is
    kept for the full check). A vectorised look at every pair: the full test
    (:func:`_ordering`) runs only on these."""
    if not pairs:
        return []
    idx = _prescreen_rows(ctx, seed, PRESCREEN_ROWS)
    names = sorted({x for p in pairs for x in p})
    pos = {c: i for i, c in enumerate(names)}
    X = np.column_stack([ctx.nums[c].values[idx] for c in names])
    ok = np.isfinite(X)
    # fewer breaking rows than the minimum are none (ADR-0031, third form): as in the full
    # check (``soft_max``), they do not rule a pair out
    allow = max(_allowed_violations(len(idx)), count_minimum(ctx.policy) - 1) + PRESCREEN_SLACK
    keep: list[tuple[str, str]] = []
    by_first: dict[str, list[str]] = {}
    for a, b in pairs:
        by_first.setdefault(a, []).append(b)
    for a, partners in by_first.items():
        i = pos[a]
        js = np.array([pos[b] for b in partners], dtype=np.int64)
        both = ok[:, [i]] & ok[:, js]
        with np.errstate(invalid="ignore"):
            gt = ((X[:, [i]] > X[:, js]) & both).sum(axis=0)
            lt = ((X[:, [i]] < X[:, js]) & both).sum(axis=0)
        n = both.sum(axis=0)
        hold = (n < MIN_SUPPORT) | (gt <= allow) | (lt <= allow)
        keep += [(a, partners[t]) for t in np.flatnonzero(hold)]
    return keep


def _identities_that_may_hold(ctx: _Ctx, idents: _IdentityTasks,
                              done: set[tuple[str, str, str, str]], seed: int
                              ) -> list[tuple[str, str, str, str]]:
    """The candidates ``(op, c, a, b)`` of ``wanted`` (``c == a op b``) that hold, within a
    tolerance looser than any of :func:`_identity_tolerance`, on all but one of the
    complete rows of a :data:`PRESCREEN_IDENTITY_ROWS` sample (at least half of them complete);
    under a minimum ``m`` above 1, on all but ``m - 1`` of a sample ``m`` times as large.
    One pass over every pair ``(a, b)`` against every column ``c``: the per-candidate check
    (:func:`_identity`) runs only on what passes. The candidates are those of ``idents`` that
    are not in ``done`` (screened within the budget)."""
    order = {c: i for i, c in enumerate(idents.names)}

    def wanted(key: tuple[str, str, str, str]) -> bool:
        _, c, a, b = key
        return (len({a, b, c}) == 3 and order[a] < order[b] and key not in done)

    names = sorted(idents.names)
    # under a minimum above 1 the sample has 16 m rows, and up to m - 1 of them may break the
    # candidate (the shares of 1 and 8 of 16): fewer rows than the minimum drop nothing here
    # either (ADR-0031, R1 / R3). ``research``: the released 16 rows and one row.
    m = count_minimum(ctx.policy)
    idx = _prescreen_rows(ctx, seed, PRESCREEN_IDENTITY_ROWS * max(m, 1))
    X = np.column_stack([ctx.nums[c].values[idx] for c in names])
    ok = np.isfinite(X)
    def unit(c: str) -> float:
        dec = ctx.nums[c].col.decimals
        return 10.0 ** -int(dec) if dec is not None and 0 <= int(dec) <= 12 else 0.0

    atol = np.array([unit(c) for c in names])
    need = max(len(idx) // 2, 1)
    allow = max(1, m - 1)
    found: list[tuple[str, str, str, str]] = []
    p = len(names)
    for i in range(p):
        js = np.arange(i + 1, p)
        if js.size == 0:
            continue
        for op in ("+", "*"):
            with np.errstate(all="ignore"):
                f = X[:, [i]] + X[:, js] if op == "+" else X[:, [i]] * X[:, js]
                okf = ok[:, [i]] & ok[:, js]
                # (rows, pairs, columns): does c equal a op b on this row?
                diff = np.abs(f[:, :, None] - X[:, None, :])
                tol = atol[None, None, :] + 1e-6 * np.abs(X[:, None, :]) + 1e-9
                both = okf[:, :, None] & ok[:, None, :]
                bad = ((diff > tol) & both).sum(axis=0)
                n = both.sum(axis=0)
            hits = np.argwhere((n >= need) & (bad <= allow))
            for t, c in hits:
                j = int(js[t])
                if c == i or c == j:
                    continue
                a, b, cc = names[i], names[j], names[c]
                for key in ((op, cc, a, b), (op, cc, b, a)):
                    if wanted(key):
                        found.append(key)
                        break
    return found


def _beyond_budget(ctx: _Ctx, rest: list[tuple[int, Callable[[], list[_Raw]]]], seed: int,
                   idents: _IdentityTasks | None = None,
                   done: set[tuple[str, str, str, str]] | None = None
                   ) -> tuple[list[_Raw], int, int]:
    """The orderings and identities among ``rest``, the tasks the candidate budget did not
    reach, that a vectorised look on a row sample does not rule out, checked in full (at
    most :data:`MAX_PRESCREENED` of them). Returns their results, the number of candidates
    the look considered (they count towards the Bonferroni multiplicity: each was tested),
    and the number checked in full. Other families stay unscreened, as before."""
    orders: list[tuple[str, str]] = []
    considered = 0
    for cost, thunk in rest:
        fn = getattr(thunk, "func", None)
        args: tuple[Any, ...] = tuple(getattr(thunk, "args", ()))
        if fn is _ordering:
            orders.append((args[1], args[2]))
            considered += cost
    done = done or set()
    n_idents = (len(idents) - len(done)) if idents is not None else 0
    considered += n_idents
    if not orders and not n_idents:
        return [], 0, 0
    keep_o = _orderings_that_may_hold(ctx, orders, seed)
    keep_i = (_identities_that_may_hold(ctx, idents, done, seed)
              if idents is not None and n_idents else [])
    # the identity's own screen rows, as :func:`_tasks` draws them
    rng = stream(seed, "constraints", "identity_screen")
    k = min(ctx.n, IDENTITY_SCREEN_ROWS)
    screen_idx = np.sort(rng.choice(ctx.n, size=k, replace=False))
    out: list[_Raw] = []
    checked = 0
    for a, b in keep_o:
        if checked >= MAX_PRESCREENED:
            break
        out.extend(_ordering(ctx, a, b))
        checked += 1
    for op, c, a, b in keep_i:
        if checked >= MAX_PRESCREENED:
            break
        out.extend(_identity(ctx, op, c, a, b, screen_idx))
        checked += 1
    return out, considered, checked


def suggest_constraints(df: pl.DataFrame, columns: list[ColumnSchema],
                        policy: DisclosurePolicySpec | str | None = None, *,
                        max_candidates: int = 5000, seed: int = 0,
                        min_confidence: float = MIN_CONFIDENCE,
                        limit: int | None = MAX_SUGGESTIONS) -> list[SuggestedConstraint]:
    """Screen candidate constraints and return confirmable suggestions.

    Returns at most ``limit`` suggestions (:data:`MAX_SUGGESTIONS`; ``None``: all) sorted by
    confidence (descending), each with support, violations, the number of candidates screened
    (the Bonferroni multiplicity) and a confidence in [0, 1]. Every expression type-checks
    against ``columns``. Suggestions are never binding; see ``Fingerprint.confirm_constraint``.

    The candidates are screened in a fixed order of families until ``max_candidates`` have
    been. On a wide table that budget is spent before the later orderings and every identity
    are reached; those are then looked at all at once on a row sample, and the ones the
    sample does not rule out are screened in full (:func:`_beyond_budget`). On a table within
    the budget nothing of that runs.
    """
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    pol = resolve_policy(policy)
    if df.height == 0 or not columns:
        return []
    ctx = _prepare(df, columns, pol, seed)

    screened = 0
    raws: list[_Raw] = []
    tasks, idents = _tasks(ctx, seed)
    stopped = False
    for i, (cost, thunk) in enumerate(tasks):
        if screened + cost > max_candidates:
            extra, considered, _ = _beyond_budget(ctx, tasks[i:], seed, idents, set())
            raws.extend(extra)
            screened += considered
            stopped = True
            break
        screened += cost
        raws.extend(thunk())
    if not stopped and idents is not None:
        done: set[tuple[str, str, str, str]] = set()
        for key in idents.keys():
            if screened + 1 > max_candidates:
                extra, considered, _ = _beyond_budget(ctx, [], seed, idents, done)
                raws.extend(extra)
                screened += considered
                break
            screened += 1
            done.add(key)
            raws.extend(_identity(ctx, *key, idents.screen_idx))
    m = max(screened, 1)
    schema_map = {c.name: c for c in columns}

    def scored(r: _Raw) -> tuple[float, float, bool]:
        log_adj = min(0.0, math.log(m) + r.log_p)
        conf = float(-math.expm1(log_adj)) if log_adj > -745 else 1.0
        soft = r.violations > 0
        if soft:
            conf = min(conf, SOFT_CONFIDENCE_CAP)
        return log_adj, min(max(conf, 0.0), 1.0), soft

    def stored(r: _Raw) -> _Raw:
        """``r`` with its support and violations as stored counts (ADR-0031): fewer violations
        than the minimum are none, and the chance probability is computed again from the
        stored counts, so that no stored number gives the exact violations back."""
        n_s = stored_count(r.support, ctx.n, pol)
        v_s = stored_count(r.violations, r.support, pol)
        if (n_s, v_s) == (r.support, r.violations) and count_minimum(pol) <= 1:
            return r
        log_p = r.log_p
        if r.p0 is not None and r.trials is not None:
            trials = max(int(r.trials) - (int(r.support) - n_s), 1)
            # fewer violating rows than the minimum are none (ADR-0031, third form): the
            # rule reads as exact, and its text says it may have fewer than the minimum
            log_p = _log_chance(min(v_s, trials), trials, r.p0)
        return replace(r, support=max(n_s, 1), violations=v_s, log_p=log_p)

    out: list[tuple[float, int, str, SuggestedConstraint]] = []
    for r in raws:
        # which rules are suggested, and what is stored of them, follow the stored counts
        r = stored(r)
        log_adj, conf, soft = scored(r)
        if conf < min_confidence:
            continue
        check(r.expression, schema_map)       # every expression must type-check
        evidence = {
            "description": r.description + (
                f"; holds on all rows, or on all but fewer than {count_minimum(pol)}"
                if r.violations == 0 and count_minimum(pol) > 1 else ""),
            "expressible": r.expressible,
            "soft": soft,
            "violation_rate": _c(r.violations / r.support, pol) if r.support else 0.0,
            "log10_p_chance": _c(r.log_p / math.log(10), pol),
            "log10_p_adjusted": _c(log_adj / math.log(10), pol),
            "correction": "bonferroni",
            **r.evidence,
        }
        sc = SuggestedConstraint(
            id=_id_for(r), expression=r.expression, family=r.family, support=r.support,
            violations=r.violations, candidates_screened=m, confidence=conf,
            confidence_label=_label(conf),  # type: ignore[arg-type]
            evidence=evidence,
        )
        out.append((-conf, _FAMILY_ORDER.get(r.family, 9), sc.id, sc))
    out.sort(key=lambda t: (t[0], t[1], t[2]))
    seen: set[str] = set()
    result: list[SuggestedConstraint] = []
    for *_, sc in out:
        if sc.id in seen:
            continue
        seen.add(sc.id)
        result.append(sc)
        if limit is not None and len(result) >= limit:
            break
    return result
