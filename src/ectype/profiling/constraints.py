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
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from itertools import combinations, permutations
from typing import Any, cast

import numpy as np
import polars as pl
from scipy import stats

from ectype.fingerprint.disclosure import coarsen, resolve_policy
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


@dataclass
class _Num:
    values: np.ndarray                # float64, NaN for null (temporal: common unit)
    kind: str                         # "num" | "date" | "datetime"
    tz: str | None
    col: ColumnSchema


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
            nums[name] = _Num(v, "num", None, col)
        elif lt == LogicalType.DATETIME and (dt == pl.Date or isinstance(dt, pl.Datetime)):
            v = column_to_values(s, col)
            kind = "date" if dt == pl.Date else "datetime"
            tz = getattr(dt, "time_zone", None)
            nums[name] = _Num(v, kind, tz, col)
        elif lt == LogicalType.CATEGORICAL:
            labels = category_labels(s)
            uniq = labels.drop_nulls().unique().sort().to_list()
            if 2 <= len(uniq) <= MAX_FD_LEVELS:
                lookup = {u: i for i, u in enumerate(uniq)}
                codes = np.array([-1 if x is None else lookup[x] for x in labels.to_list()],
                                 dtype=np.int64)
                cats[name] = (codes, [str(u) for u in uniq])
    return _Ctx(df=df, n=n, policy=policy, seed=seed, by_name=by_name, nums=nums, cats=cats,
                nulls=nulls, soft_max=_allowed_violations(n))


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
    rng = stream(ctx.seed, "constraints", "ordering", a, b)
    perms = [y[rng.permutation(n)] for _ in range(N_SHUFFLES)]
    trials = n * N_SHUFFLES
    out: list[_Raw] = []
    for lo, hi, lo_name, hi_name in ((x, y, a, b), (y, x, b, a)):
        gt = int(np.sum(lo > hi))
        ge = int(np.sum(lo >= hi))
        if gt > ctx.soft_max:
            continue
        if lo is x:
            p_gt = _rate(sum(int(np.sum(x > p)) for p in perms), trials)
            p_ge = _rate(sum(int(np.sum(x >= p)) for p in perms), trials)
        else:
            p_gt = _rate(sum(int(np.sum(p > x)) for p in perms), trials)
            p_ge = _rate(sum(int(np.sum(p >= x)) for p in perms), trials)
        if ge <= ctx.soft_max:
            op, v, p0 = "<", ge, p_ge
        else:
            op, v, p0 = "<=", gt, p_gt
        expr = _text(Binary(op, _col(lo_name), _col(hi_name)))
        out.append(_Raw(
            family="ordering", expression=expr, support=n, violations=v,
            log_p=_log_chance(v, n, p0),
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
    v = v[np.isfinite(v)]
    n = int(v.size)
    if n < MIN_SUPPORT:
        return []
    q10, q90 = np.quantile(v, [0.1, 0.9])
    h = BOUND_BAND_FRACTION * float(q90 - q10)
    if not h > 0:
        return []
    out: list[_Raw] = []
    for cands, side in ((_LOWER, "lower"), (_UPPER, "upper")):
        best: _Raw | None = None
        for rank, (b, op) in enumerate(cands):
            if op == ">=":
                viol = int(np.sum(v < b))
                inside = v[(v >= b) & (v <= b + h)] - b
            elif op == ">":
                viol = int(np.sum(v <= b))
                inside = v[(v > b) & (v <= b + h)] - b
            else:
                viol = int(np.sum(v > b))
                inside = b - v[(v <= b) & (v >= b - h)]
            band = int(inside.size)
            if viol > ctx.soft_max or band == 0:
                continue
            near = np.sort(inside)[:max(BOUND_TAIL_MIN_K, math.ceil(math.sqrt(n)))]
            p0 = _rate(near.size * _tail_continuation(near), n)
            lit = Literal(int(b), "int")
            expr = _text(Binary(op, _col(name), lit))
            raw = _Raw(
                family="bound", expression=expr, support=n, violations=viol,
                log_p=_log_chance(viol, n, p0),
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


def _identity(ctx: _Ctx, op: str, c: str, a: str, b: str, screen_idx: np.ndarray) -> list[_Raw]:
    nc, na, nb = ctx.nums[c], ctx.nums[a], ctx.nums[b]
    sc, sa, sb = _scale(nc.values), _scale(na.values), _scale(nb.values)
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
    if ok.sum() < min(MIN_SUPPORT, len(screen_idx)) or \
            int(np.sum(resid(cs[ok], as_[ok], bs[ok]) > 0)) > 1:
        return []
    ok = np.isfinite(nc.values) & np.isfinite(na.values) & np.isfinite(nb.values)
    n = int(ok.sum())
    if n < MIN_SUPPORT:
        return []
    cv, av, bv = nc.values[ok], na.values[ok], nb.values[ok]
    v = int(np.sum(resid(cv, av, bv) > 0))
    if v > ctx.soft_max:
        return []
    rng = stream(ctx.seed, "constraints", "identity", op, c, a, b)
    hits = sum(int(np.sum(resid(cv[rng.permutation(n)], av, bv) > 0)) for _ in range(N_SHUFFLES))
    p0 = _rate(hits, n * N_SHUFFLES)
    node = _identity_node(op, c, a, b, mode, atol, rtol)
    return [_Raw(
        family="identity", expression=_text(node), support=n, violations=v,
        log_p=_log_chance(v, n, p0),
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
        log_p=_log_chance(v, n, p0),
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
            support=n, violations=v1, log_p=_log_chance(v1, n, p0),
            description=f"{y} is present whenever {x} == {labels[code]!r}",
            evidence={"method": "independence", "null_violation_rate": _c(p0, ctx.policy)},
        ))
    # y not null  implies  x == v
    v2 = int(np.sum(~ynull & ~is_v))
    if v2 <= ctx.soft_max:
        p0 = float(np.mean(~ynull)) * float(np.mean(~is_v))
        out.append(_Raw(
            family="nullability", expression=_text(Binary("implies", notnull_y, eq)),
            support=n, violations=v2, log_p=_log_chance(v2, n, p0),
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
    if n < MIN_SUPPORT or kx < ky or kx > n // 2:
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
        log_p=_log_chance(v, eff, p0), description=desc, expressible=False,
        evidence={"method": "permutation", "shuffles": N_SHUFFLES,
                  "null_violation_rate": _c(p0, ctx.policy), "determinant": x,
                  "dependent": y, "mapping_size": present,
                  "enforcement": "functional dependencies are not expressible in the v0.1 "
                                 "expression grammar; measured only"},
    )]


def _unique(ctx: _Ctx, name: str) -> list[_Raw]:
    col = ctx.by_name[name]
    s = ctx.df.get_column(name).drop_nulls()
    n = s.len()
    if n < UNIQUE_MIN_ROWS or s.n_unique() != n:
        return []
    lt = col.logical_type
    if lt in (LogicalType.CONTINUOUS, LogicalType.DISCRETE, LogicalType.CATEGORICAL) and \
            _is_numeric_dtype(s.dtype):
        if not (col.integer_valued or s.dtype.is_integer()):
            return []                        # real-valued uniqueness is trivial
        q01, q99 = np.quantile(s.cast(pl.Float64).to_numpy(), [0.01, 0.99])
        span = float(q99 - q01) / 0.98 + 1.0
    elif s.dtype == pl.String:
        sample = s.head(1000)
        alphabet = len(set("".join(sample.to_list()))) or 1
        length = float(cast(float, sample.str.len_chars().median() or 1.0))
        span = float(min(alphabet ** length, 1e18))
    else:
        return []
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


def _tasks(ctx: _Ctx, seed: int) -> list[tuple[int, Callable[[], list[_Raw]]]]:
    """Candidate tasks in priority order as (number of candidates, thunk)."""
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
    with_nulls = [k for k, m in ctx.nulls.items() if m.any()]
    for a, b in permutations(with_nulls, 2):
        tasks.append((1, partial(_null_implies, ctx, a, b)))
    min_support = max(ctx.policy.min_category_support, ctx.policy.rare_cell_min)
    for x, (codes, labels) in ctx.cats.items():
        if len(labels) > MAX_LOW_CARDINALITY:
            continue
        counts = np.bincount(codes[codes >= 0], minlength=len(labels))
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
    if num_names and ctx.n > 0:
        rng = stream(seed, "constraints", "identity_screen")
        k = min(ctx.n, IDENTITY_SCREEN_ROWS)
        screen_idx = np.sort(rng.choice(ctx.n, size=k, replace=False))
        for trio in combinations(num_names, 3):
            for c in trio:
                a, b = (t for t in trio if t != c)
                for op in ("+", "*"):
                    tasks.append((1, partial(_identity, ctx, op, c, a, b, screen_idx)))
    return tasks


def suggest_constraints(df: pl.DataFrame, columns: list[ColumnSchema],
                        policy: DisclosurePolicySpec | str | None = None, *,
                        max_candidates: int = 5000, seed: int = 0,
                        min_confidence: float = MIN_CONFIDENCE) -> list[SuggestedConstraint]:
    """Screen candidate constraints and return confirmable suggestions.

    Returns at most :data:`MAX_SUGGESTIONS` suggestions sorted by confidence (descending), each
    with support, violations, the number of candidates screened (the Bonferroni multiplicity)
    and a confidence in [0, 1]. Every expression type-checks against ``columns``. Suggestions
    are never binding; see ``Fingerprint.confirm_constraint``.
    """
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    pol = resolve_policy(policy)
    if df.height == 0 or not columns:
        return []
    ctx = _prepare(df, columns, pol, seed)

    screened = 0
    raws: list[_Raw] = []
    for cost, thunk in _tasks(ctx, seed):
        if screened + cost > max_candidates:
            break
        screened += cost
        raws.extend(thunk())
    m = max(screened, 1)
    schema_map = {c.name: c for c in columns}

    out: list[tuple[float, int, str, SuggestedConstraint]] = []
    for r in raws:
        log_adj = min(0.0, math.log(m) + r.log_p)
        conf = float(-math.expm1(log_adj)) if log_adj > -745 else 1.0
        soft = r.violations > 0
        if soft:
            conf = min(conf, SOFT_CONFIDENCE_CAP)
        conf = min(max(conf, 0.0), 1.0)
        if conf < min_confidence:
            continue
        check(r.expression, schema_map)       # every expression must type-check
        evidence = {
            "description": r.description,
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
        if len(result) >= MAX_SUGGESTIONS:
            break
    return result
