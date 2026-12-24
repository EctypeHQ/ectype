"""Univariate marginal models (M7).

Every model is registered in ``MARGINALS`` and round-trips through ``ModelSpec`` + ``ArrayStore``.
All stored scalars and arrays are coarsened with the disclosure policy. Quantile functions are
deterministic math (``scipy.special`` / ``scipy.stats.*.ppf``), never library samplers, so
``sample(n, rng) == ppf(rng.random(n))`` is stable within an engine version.

Value domains follow the engine conventions: continuous/discrete/datetime models work on float64 in
the natural scale; ``categorical`` works on integer codes ``0..k-1``.

``mixed`` (ADR-0007) is the spike-and-slab model for columns that are neither a handful of values
nor smooth: point masses ("atoms": zeros, heaped round numbers) over a policy-limited quantile
slab whose draws are rounded to the column's granularity.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any, ClassVar

import numpy as np
from scipy import optimize, special, stats
from scipy.optimize import minimize_scalar

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import (
    OTHER,
    clip_bounds,
    coarse_summary,
    coarsen,
    coarsen_array,
    count_minimum,
    few,
    holds_on_all_but_few,
    needs_coarse_summary,
    pool_categories,
    quantile_levels,
    rank_only,
    resolve_policy,
    stored_count,
    support_clip_levels,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, ModelSpec
from ectype.fingerprint.support import Support
from ectype.models.base import MARGINALS, MarginalModel
from ectype.types import LogicalType

U_MIN = 1e-12
U_MAX = 1.0 - 1e-12

__all__ = [
    "NormalMarginal", "LognormalMarginal", "GammaMarginal", "BetaMarginal", "UniformMarginal",
    "EmpiricalMarginal", "PoissonMarginal", "NegBinomMarginal", "DiscreteEmpiricalMarginal",
    "CategoricalMarginal", "SummaryMarginal", "MixedMarginal", "PARAMETRIC_KINDS",
    "detect_granularity", "point_masses",
]

#: Kinds subject to goodness-of-fit rejection during selection (the rest are fallbacks).
PARAMETRIC_KINDS = frozenset({"normal", "lognormal", "gamma", "beta", "uniform", "poisson",
                              "negbinom"})

#: the stated range of a parameter that must be above 0
POSITIVE = (math.ulp(0.0), math.inf)
#: the negative binomial's ``log r`` is fitted within these bounds (released)
NB_LOG_R_BOUNDS = (-6.0, 14.0)
#: a censored count refit whose log mean ends this close to a bound (or beyond it) is no fit
CENSORED_BOUND_TOL = 1e-3
#: the reason a negative binomial whose censored refit ends at a bound is no candidate
CENSORED_UNSETTLED = "the censored fit did not settle inside its range"


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def _clip_u(u: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(u, dtype=np.float64), U_MIN, U_MAX)


def _as_x(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _clean(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        raise ValueError("cannot fit a marginal to an empty array")
    return a


def _c(x: float, policy: DisclosurePolicySpec) -> float:
    return float(coarsen(float(x), policy))


def _opt(x: float) -> float | None:
    """JSON-safe float: infinities become None."""
    return float(x) if math.isfinite(x) else None


def _from_opt(x: Any, default: float) -> float:
    return default if x is None else float(x)


def _by_units(support: Support | None) -> bool:
    """Whether ``support`` counts privacy units (ADR-0029)."""
    return support is not None and support.counts_units


def _ranked(a: np.ndarray, pol: DisclosurePolicySpec, support: Support | None) -> np.ndarray:
    """``rank_only(a)``, in privacy units where ``support`` (aligned with ``a``) counts them."""
    return (support.rank_only(a) if support is not None and support.counts_units
            else rank_only(a, pol))


def _shift_grid(x: np.ndarray, policy: DisclosurePolicySpec,
                support: Support | None = None) -> list[float]:
    """Candidate location shifts for 3-parameter families.

    The grid is anchored at the policy clip quantile (never at the exact data minimum, which a
    fitted shift just below it would reveal); the caller rejects candidates that are not below
    the minimum. On non-negative data shifts stay >= 0 so the model's support stays non-negative
    (with an exact zero in the data no valid shift exists and the family is not used).
    """
    lo = float(x.min())
    ref = float((support.clip_bounds(x) if support is not None
                 else clip_bounds(x, policy))[0])
    s = float(x.std()) or max(abs(ref), 1.0)
    grid = [ref - s * f for f in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)]
    if lo >= 0.0:
        grid = [g for g in grid if g >= 0.0]
        if lo > 0.0:
            grid.append(0.0)
    return grid


#: ``(values, counted)`` while the marginal selection fits ``values`` filled values whose
#: grids are sized by ``counted`` rows: the stored count of the filled rows of a column or of
#: its training split (``profiling.univariate``), and for a mixed model's slab its rows with
#: the column's withheld empty cells counted in (:func:`counted_rows`; ADR-0031)
ROWS_OF_VALUES: ContextVar[tuple[int, int] | None] = ContextVar("ectype_rows_of_values",
                                                                default=None)


def values_counted(n: int, rows: int, policy: DisclosurePolicySpec) -> tuple[int, int]:
    """The :data:`ROWS_OF_VALUES` entry for ``n`` filled values among ``rows`` rows: the
    stored count of ``n`` against ``rows``."""
    return int(n), stored_count(int(n), int(rows), policy)


def counted_rows(n: int, policy: DisclosurePolicySpec) -> int:
    """The number of rows from which a fit of ``n`` values derives a length, a size or a
    choice between a grid and a summary (ADR-0031: a length derived from a count of rows is
    derived from the stored count): under a minimum above 1, while :data:`ROWS_OF_VALUES`
    names these ``n`` values, the count it gives; otherwise ``n``, as released. Values of
    another number (a sub-array) keep their own count."""
    ctx = ROWS_OF_VALUES.get()
    if ctx is None or int(n) != ctx[0] or count_minimum(policy) <= 1:
        return int(n)
    return int(ctx[1])


#: the column's own verdict on its stored ``(min_value, max_value)``, set while candidates are
#: fitted on a training split of it, so that the split decides nothing about them (ADR-0031)
BOUND_VERDICT: ContextVar[tuple[bool, bool] | None] = ContextVar("ectype_bound_verdict",
                                                                 default=None)


def bound_holds(a: np.ndarray, column: ColumnSchema, *, upper: bool,
                policy: DisclosurePolicySpec | None, support: Support | None = None) -> bool:
    """Whether a column's stored bound (``max_value`` if ``upper``, else ``min_value``) is a
    hard edge of the values ``a``: fewer rows than the policy's count minimum beyond it, and at
    least the minimum holding the bound itself (a heap at the edge, such as ages capped at 90).
    The stored bounds are clip bounds with the minimum of rows beyond them by rank, so without
    the heap the count beyond sits at the minimum and one row more or less would decide
    (ADR-0031). A bound the user declared (``overridden``) needs no heap. The bound is read in
    the column's precision: a ``Float32`` column's values at 1.1 are 1.10000002 as float64.
    Without a policy, and under a minimum of 1, a bound is hard when no row lies beyond it, as
    before. With a ``support`` aligned with ``a`` that counts privacy units, rows of fewer
    units than the minimum are none on either side of the question (ADR-0029)."""
    told = BOUND_VERDICT.get()
    if told is not None:
        return told[1] if upper else told[0]
    bound = column.max_value if upper else column.min_value
    if bound is None:
        return False
    declared = bool(column.overridden)
    a = np.asarray(a, dtype=float)
    m = 1 if policy is None else count_minimum(policy)
    if m <= 1:                                # as released (research): read as float64
        return not bool(np.any(a > bound if upper else a < bound))
    if column.physical_dtype == "Float32":
        bound = float(np.float32(bound))
    beyond = a > bound if upper else a < bound
    if support is not None and support.counts_units:
        return support.few(beyond) and (declared or not support.few(a == bound))
    if declared:
        return holds_on_all_but_few(beyond, policy)   # the user's bound: no heap needed
    return holds_on_all_but_few(beyond, policy) and int(np.count_nonzero(a == bound)) >= m


def hard_bounds(model: MarginalModel) -> tuple[float, float] | None:
    """The bounds a marginal's generated values never pass (its ``lower_bound`` and
    ``upper_bound``: a truncated normal, a quantile grid, a coarse summary), or ``None`` when
    it stores none. The column's codec rounds inward at them (``io.values.inward``)."""
    lo = float(getattr(model, "lower_bound", -math.inf))
    hi = float(getattr(model, "upper_bound", math.inf))
    if not (math.isfinite(lo) or math.isfinite(hi)) or lo > hi:
        return None
    return lo, hi


def _bound_stands(outside: np.ndarray, inside: np.ndarray,
                  policy: DisclosurePolicySpec | None) -> bool:
    """Whether a natural bound stands (ADR-0031, R1 with its support side): no value lies
    outside it, or fewer than the policy's count minimum do and at least the minimum lie
    inside it. Where neither side holds the minimum, the raw decision: it stands only if no
    value lies outside. Under a minimum of 1, and without a policy, no value outside."""
    k = int(np.count_nonzero(outside))
    return k == 0 or (few(k, policy) and not few(int(np.count_nonzero(inside)), policy))


def natural_bounds(a: np.ndarray, policy: DisclosurePolicySpec | None = None
                   ) -> tuple[float, float]:
    """Natural support of a column's values: ``[0, inf)`` for non-negative data, ``[0, 1]`` for
    data in the unit interval, otherwise unbounded. Every ``ppf`` stays within it. With a
    policy, fewer rows than its count minimum outside a bound do not remove it when at least
    the minimum lie inside it (ADR-0031, R1 and its support side: ``_bound_stands``)."""
    a = np.asarray(a, dtype=float)
    lo = 0.0 if _bound_stands(a < 0.0, a >= 0.0, policy) else -math.inf
    hi = (1.0 if lo == 0.0 and _bound_stands(a > 1.0, (a >= 0.0) & (a <= 1.0), policy)
          else math.inf)
    return lo, hi


class _Parametric(MarginalModel):
    """Shared to_spec/from_spec for models whose state is a handful of named scalars."""

    _params: ClassVar[tuple[str, ...]] = ()
    #: each parameter's stated range (closed); a parameter not named here may be any finite
    #: number. ``(lo, hi)`` pairs of a support are checked by ``_ordered``.
    _ranges: ClassVar[dict[str, tuple[float, float]]] = {}
    _ordered: ClassVar[tuple[str, str] | None] = None

    def __init__(self, **params: float) -> None:
        for name in self._params:
            setattr(self, name, float(params[name]))

    def parameter_problem(self) -> str | None:
        """Why the parameters are no model (a parameter not finite, or outside its stated
        range), or ``None``. The selection rejects such a candidate before any quantile is
        asked of it (ADR-0031: a quantile at degenerate parameters can fail to return). The
        text names the parameter, never its value."""
        for name in self._params:
            v = float(getattr(self, name))
            if not math.isfinite(v):
                return f"parameter {name} is not finite"
            lo, hi = self._ranges.get(name, (-math.inf, math.inf))
            if not lo <= v <= hi:
                return f"parameter {name} is outside its range"
        if self._ordered is not None:
            a, b = (float(getattr(self, k)) for k in self._ordered)
            if not b > a:
                return f"parameter {self._ordered[1]} is not above {self._ordered[0]}"
        return None

    @property
    def n_parameters(self) -> int:
        return len(self._params)

    def params(self) -> dict[str, float]:
        return {k: float(getattr(self, k)) for k in self._params}

    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        return ModelSpec(kind=self.kind, params=self.params())

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> MarginalModel:
        return cls(**{k: float(spec.params[k]) for k in cls._params})

    def __repr__(self) -> str:
        inner = ", ".join(f"{k}={v:.6g}" for k, v in self.params().items())
        return f"{type(self).__name__}({inner})"


# ---------------------------------------------------------------------------------------------
# continuous parametric
# ---------------------------------------------------------------------------------------------


@MARGINALS.register()
class NormalMarginal(_Parametric):
    kind = "normal"
    _params = ("mu", "sigma")
    _ranges = {"sigma": POSITIVE}
    mu: float
    sigma: float

    #: natural support (see ``natural_bounds``); the mass beyond it is placed on the bound
    lower_bound: float = -math.inf
    upper_bound: float = math.inf

    def __init__(self, *, lower_bound: float | None = None, upper_bound: float | None = None,
                 **params: float) -> None:
        super().__init__(**params)
        self.lower_bound = -math.inf if lower_bound is None else float(lower_bound)
        self.upper_bound = math.inf if upper_bound is None else float(upper_bound)

    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None) -> NormalMarginal:
        pol = resolve_policy(policy)
        a = _clean(x)
        sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
        sd = max(sd, 1e-12 * max(1.0, abs(float(a.mean()))))
        lo, hi = natural_bounds(a, pol)
        return cls(mu=_c(a.mean(), pol), sigma=_c(sd, pol), lower_bound=_opt(lo),
                   upper_bound=_opt(hi))

    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        params: dict[str, Any] = dict(self.params())
        if math.isfinite(self.lower_bound):
            params["lower_bound"] = self.lower_bound
        if math.isfinite(self.upper_bound):
            params["upper_bound"] = self.upper_bound
        return ModelSpec(kind=self.kind, params=params)

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> NormalMarginal:
        p = spec.params
        return cls(mu=float(p["mu"]), sigma=float(p["sigma"]),
                   lower_bound=p.get("lower_bound"), upper_bound=p.get("upper_bound"))

    def cdf(self, x):
        xx = _as_x(x)
        out = special.ndtr((xx - self.mu) / self.sigma)
        return np.where(xx < self.lower_bound, 0.0, np.where(xx >= self.upper_bound, 1.0, out))

    def ppf(self, u):
        return np.clip(self.mu + self.sigma * special.ndtri(_clip_u(u)),
                       self.lower_bound, self.upper_bound)

    def logpdf(self, x):
        xx = _as_x(x)
        z = (xx - self.mu) / self.sigma
        lp = -0.5 * z * z - math.log(self.sigma) - 0.5 * math.log(2 * math.pi)
        ok = (xx >= self.lower_bound) & (xx <= self.upper_bound)
        return np.where(ok, lp, -np.inf)


@MARGINALS.register()
class LognormalMarginal(_Parametric):
    """``shift + exp(N(mu, sigma))``."""

    kind = "lognormal"
    _params = ("shift", "mu", "sigma")
    _ranges = {"sigma": POSITIVE}
    shift: float
    mu: float
    sigma: float

    @staticmethod
    def _fit_at(a: np.ndarray, shift: float) -> tuple[float, float, float]:
        y = np.log(a - shift)
        mu, sd = float(y.mean()), max(float(y.std()), 1e-12)
        ll = float(np.sum(-0.5 * ((y - mu) / sd) ** 2 - math.log(sd) - y)) - a.size * 0.5 * math.log(
            2 * math.pi)
        return mu, sd, ll

    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None, support=None) -> LognormalMarginal:
        pol = resolve_policy(policy)
        a = _clean(x)
        best = None
        for shift in _shift_grid(a, pol, support):
            shift = _c(shift, pol)
            if not np.all(a > shift):
                continue
            mu, sd, ll = cls._fit_at(a, shift)
            if best is None or ll > best[3]:
                best = (shift, mu, sd, ll)
        if best is None:
            raise ValueError("lognormal: no valid shift")
        return cls(shift=best[0], mu=_c(best[1], pol), sigma=_c(best[2], pol))

    def cdf(self, x):
        y = _as_x(x) - self.shift
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (np.log(np.where(y > 0, y, 1.0)) - self.mu) / self.sigma
        return np.where(y > 0, special.ndtr(z), 0.0)

    def ppf(self, u):
        return self.shift + np.exp(self.mu + self.sigma * special.ndtri(_clip_u(u)))

    def logpdf(self, x):
        y = _as_x(x) - self.shift
        ok = y > 0
        ly = np.log(np.where(ok, y, 1.0))
        z = (ly - self.mu) / self.sigma
        lp = -0.5 * z * z - math.log(self.sigma) - 0.5 * math.log(2 * math.pi) - ly
        return np.where(ok, lp, -np.inf)


@MARGINALS.register()
class GammaMarginal(_Parametric):
    """``loc + Gamma(shape=a, scale)``."""

    kind = "gamma"
    _params = ("loc", "a", "scale")
    _ranges = {"a": POSITIVE, "scale": POSITIVE}
    loc: float
    a: float
    scale: float

    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None, support=None) -> GammaMarginal:
        pol = resolve_policy(policy)
        d = _clean(x)
        best = None
        for loc in _shift_grid(d, pol, support):
            loc = _c(loc, pol)
            y = d - loc
            if not np.all(y > 0):
                continue
            # closed-form-ish MLE for the shape (Minka's approximation + Newton steps)
            m = float(y.mean())
            s = math.log(m) - float(np.log(y).mean())
            if s <= 0:
                continue
            k = (3 - s + math.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
            for _ in range(5):
                k_new = k - (math.log(k) - special.digamma(k) - s) / (1 / k - special.polygamma(1, k))
                k = k_new if k_new > 0 else k / 2
            k = min(max(k, 1e-3), 1e7)
            scale = m / k
            ll = float(np.sum(stats.gamma.logpdf(y, k, scale=scale)))
            if best is None or ll > best[3]:
                best = (loc, k, scale, ll)
        if best is None:
            raise ValueError("gamma: no valid location")
        return cls(loc=best[0], a=_c(best[1], pol), scale=_c(best[2], pol))

    def cdf(self, x):
        y = np.maximum((_as_x(x) - self.loc) / self.scale, 0.0)
        return special.gammainc(self.a, y)

    def ppf(self, u):
        return self.loc + self.scale * special.gammaincinv(self.a, _clip_u(u))

    def logpdf(self, x):
        y = (_as_x(x) - self.loc) / self.scale
        ok = y > 0
        yy = np.where(ok, y, 1.0)
        lp = (self.a - 1) * np.log(yy) - yy - special.gammaln(self.a) - math.log(self.scale)
        return np.where(ok, lp, -np.inf)


def _beta_support(a: np.ndarray, column: ColumnSchema | None,
                  pol: DisclosurePolicySpec) -> tuple[float, float]:
    lo_d, hi_d = float(a.min()), float(a.max())
    if (column is not None and column.min_value is not None and column.max_value is not None
            and bound_holds(a, column, upper=False, policy=pol)
            and bound_holds(a, column, upper=True, policy=pol)
            and column.max_value > column.min_value):
        return float(column.min_value), float(column.max_value)
    if natural_bounds(a, pol) == (0.0, 1.0):
        return 0.0, 1.0
    pad = 0.01 * max(hi_d - lo_d, 1e-12)
    lo, hi = _c(lo_d - pad, pol), _c(hi_d + pad, pol)
    if lo_d >= 0.0:
        lo = max(lo, 0.0)          # natural support of non-negative data
    return lo, hi


def is_bounded(x: np.ndarray, column: ColumnSchema | None,
               policy: DisclosurePolicySpec | None = None) -> bool:
    """Whether a beta (bounded-support) candidate is appropriate. With a policy, fewer rows
    than its count minimum outside the bounds do not decide it (ADR-0031)."""
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return False
    if natural_bounds(a, policy) == (0.0, 1.0):
        return True
    return bool(column is not None and column.min_value is not None
                and column.max_value is not None and column.max_value > column.min_value
                and bound_holds(a, column, upper=False, policy=policy)
                and bound_holds(a, column, upper=True, policy=policy))


#: how far inside its bounds a beta's density is read for a value on a bound
BETA_EDGE = 1e-6
#: set by the marginal selection under a minimum of 1 (``research``): the beta's support is
#: open, as released (a value on a bound has no density), so that research selects as 0.3.0
#: did; under a minimum above 1 the support is closed (ADR-0031)
OPEN_BETA_SUPPORT: ContextVar[bool] = ContextVar("ectype_open_beta_support", default=False)


@MARGINALS.register()
class BetaMarginal(_Parametric):
    """``lo + (hi - lo) * Beta(a, b)``."""

    kind = "beta"
    _params = ("lo", "hi", "a", "b")
    _ranges = {"a": POSITIVE, "b": POSITIVE}
    _ordered = ("lo", "hi")
    lo: float
    hi: float
    a: float
    b: float

    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None) -> BetaMarginal:
        pol = resolve_policy(policy)
        d = _clean(x)
        lo, hi = _beta_support(d, column, pol)
        y = np.clip((d - lo) / (hi - lo), 1e-6, 1 - 1e-6)
        m, v = float(y.mean()), float(y.var())
        common = m * (1 - m) / max(v, 1e-12) - 1
        a0, b0 = max(m * common, 1e-2), max((1 - m) * common, 1e-2)
        la, lb = np.log(y).sum(), np.log1p(-y).sum()
        n = y.size

        def nll(t: np.ndarray) -> float:
            a, b = math.exp(t[0]), math.exp(t[1])
            return -((a - 1) * la + (b - 1) * lb - n * special.betaln(a, b))

        from scipy.optimize import minimize

        res = minimize(nll, np.log([a0, b0]), method="Nelder-Mead",
                       options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 400})
        a, b = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
        return cls(lo=_c(lo, pol), hi=_c(hi, pol), a=_c(a, pol), b=_c(b, pol))

    def _y(self, x):
        return (_as_x(x) - self.lo) / (self.hi - self.lo)

    def cdf(self, x):
        return special.betainc(self.a, self.b, np.clip(self._y(x), 0.0, 1.0))

    def ppf(self, u):
        return self.lo + (self.hi - self.lo) * special.betaincinv(self.a, self.b, _clip_u(u))

    def logpdf(self, x):
        y = self._y(x)
        # the support is closed: a value on a bound (a whole number at the column's stored
        # edge) is in it, with the density just inside the bound
        if OPEN_BETA_SUPPORT.get():
            ok = (y > 0) & (y < 1)
            yy = np.where(ok, y, 0.5)
        else:
            ok = (y >= 0) & (y <= 1)
            yy = np.clip(np.where(ok, y, 0.5), BETA_EDGE, 1.0 - BETA_EDGE)
        lp = ((self.a - 1) * np.log(yy) + (self.b - 1) * np.log1p(-yy)
              - special.betaln(self.a, self.b) - math.log(self.hi - self.lo))
        return np.where(ok, lp, -np.inf)


@MARGINALS.register()
class UniformMarginal(_Parametric):
    kind = "uniform"
    _params = ("lo", "hi")
    _ordered = ("lo", "hi")
    lo: float
    hi: float

    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None, support=None) -> UniformMarginal:
        pol = resolve_policy(policy)
        d = _clean(x)
        # (the levels and the pad from the stored count of the filled rows; ADR-0031)
        counted = counted_rows(d.size, pol)
        plo, phi = (support.clip_levels(d, rows=counted) if support is not None
                    else support_clip_levels(counted, pol))
        qlo, qhi = np.quantile(d, [plo, phi])
        # extrapolate the support from the policy clip quantiles (no exact extremes stored)
        width = max(float(qhi - qlo) / (phi - plo), 1e-12)
        lo = float(qlo) - plo * width
        hi = float(qhi) + (1 - phi) * width
        # pad by ~3 s.e. of the clip quantiles so held-out values rarely fall outside
        n = max(counted, 1)
        pad = width * (1.0 / n + 3.0 * math.sqrt(max(plo, 1 - phi, 1.0 / n) / n))
        nat_lo, nat_hi = natural_bounds(d, pol)
        return cls(lo=max(_c(lo - pad, pol), nat_lo), hi=min(_c(hi + pad, pol), nat_hi))

    def cdf(self, x):
        return np.clip((_as_x(x) - self.lo) / (self.hi - self.lo), 0.0, 1.0)

    def ppf(self, u):
        return self.lo + (self.hi - self.lo) * _clip_u(u)

    def logpdf(self, x):
        xx = _as_x(x)
        ok = (xx >= self.lo) & (xx <= self.hi)
        return np.where(ok, -math.log(self.hi - self.lo), -np.inf)


# ---------------------------------------------------------------------------------------------
# empirical (policy-limited quantile grid + exponential tails)
# ---------------------------------------------------------------------------------------------


#: datetime tails end this many exponential tail scales beyond the clip quantile (at least the
#: uniform-tail extrapolation), so synthetic dates stay near the source range
DATETIME_TAIL_SCALES = 2.0


def _datetime_tail_pads(levels: np.ndarray, q: np.ndarray) -> tuple[float, float]:
    """Distances beyond the outer stored quantiles at which datetime tails are truncated. Only
    stored (policy-safe) quantiles are used: the larger of the uniform-tail extrapolation
    ``p0 * (qk - q0) / (pk - p0)`` and ``DATETIME_TAIL_SCALES`` exponential tail scales."""
    plo, phi = float(levels[0]), float(levels[-1])
    w = float(q[-1] - q[0]) / max(phi - plo, 1e-12)
    lo_pad, hi_pad = plo * w, (1.0 - phi) * w
    if q.size >= 2 and plo > 0 and levels[1] > plo:
        lo_pad = max(lo_pad, DATETIME_TAIL_SCALES * float(q[1] - q[0])
                     / math.log(float(levels[1]) / plo))
    if q.size >= 2 and phi < 1 and levels[-2] < phi:
        hi_pad = max(hi_pad, DATETIME_TAIL_SCALES * float(q[-1] - q[-2])
                     / math.log((1.0 - float(levels[-2])) / (1.0 - phi)))
    return lo_pad, hi_pad


#: a power tail is fitted to the rows beyond the outer quantile, but to no fewer than this many
#: times the policy's minimum (a minimum below ``TAIL_FIT_MINIMUM`` counts as that), and never to
#: more than this share of the rows
TAIL_FIT_SUPPORTS = 10
TAIL_FIT_MINIMUM = 10
TAIL_FIT_SHARE = 0.02
#: twice the gain in log-likelihood over an exponential tail from which a power tail is kept
TAIL_FIT_GAIN = 12.0
#: smallest and largest shape kept (a shape of 1 has no mean, one near 0 is the exponential)
TAIL_SHAPE_RANGE = (0.1, 0.8)


def _power_tail(a: np.ndarray, edge: float, tail: float, pol: DisclosurePolicySpec
                ) -> tuple[float, float]:
    """``(scale, shape)`` of a generalised Pareto tail beyond ``edge``, the outer stored
    quantile, which leaves the share ``tail`` of the rows ``a`` beyond it; ``(0, 0)`` keeps the
    exponential tail. The ``min_category_support`` largest rows enter by their number only
    (censored at the smallest of them), so how far they lie decides nothing (ADR-0031)."""
    m, n = max(int(pol.min_category_support), 1), int(a.size)
    k = max(round(tail * n), TAIL_FIT_SUPPORTS * max(m, TAIL_FIT_MINIMUM))
    if k > TAIL_FIT_SHARE * n:
        return 0.0, 0.0
    top = np.sort(np.partition(a, n - k - 1)[n - k - 1:])
    start, far = float(top[0]), float(top[-m])
    d = top[1:-m] - start
    c, r = far - start, int(d.size)
    if not (c > 0 and math.isfinite(c)) or np.unique(d).size < TAIL_FIT_SUPPORTS:
        return 0.0, 0.0
    d = d / c                                     # in units of the censoring point

    def fitted(log_theta: float) -> tuple[float, float]:
        """(log-likelihood, shape) at ``theta = shape / scale``, the shape at its best."""
        theta = math.exp(log_theta)
        inner = float(np.log1p(theta * d).sum())
        shape = (inner + m * math.log1p(theta)) / r
        return -r * math.log(shape / theta) - inner - r, shape

    flat = -r * math.log((float(d.sum()) + m) / r) - r
    grid = np.linspace(-7.0, 9.0, 65)
    best = int(np.argmax([fitted(float(t))[0] for t in grid]))
    lo, hi = float(grid[max(best - 1, 0)]), float(grid[min(best + 1, grid.size - 1)])
    for _ in range(40):
        t1, t2 = lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0
        if fitted(t1)[0] < fitted(t2)[0]:
            lo = t1
        else:
            hi = t2
    theta = 0.5 * (lo + hi)
    gain, shape = fitted(theta)
    if 2.0 * (gain - flat) < TAIL_FIT_GAIN or shape < TAIL_SHAPE_RANGE[0]:
        return 0.0, 0.0
    shape = min(shape, TAIL_SHAPE_RANGE[1])
    # beyond a point further out the tail has the same shape and a scale that grew with it
    return shape * (c / math.exp(theta) + max(edge - start, 0.0)), shape


def _tail_reach(d: np.ndarray, scale: float, shape: float) -> np.ndarray:
    """``-log`` of the share of a tail that lies further than ``d`` beyond its start."""
    if shape > 0:
        return np.log1p(shape * np.maximum(d, 0.0) / scale) / shape
    return np.maximum(d / scale, 0.0)


def _tail_distance(e: np.ndarray, scale: float, shape: float) -> np.ndarray:
    """The inverse of ``_tail_reach``."""
    return scale * np.expm1(shape * e) / shape if shape > 0 else scale * e


@MARGINALS.register()
class EmpiricalMarginal(MarginalModel):
    """Quantile grid at ``disclosure.quantile_levels`` with linear interpolation inside and
    (optionally truncated) exponential tails beyond the tail-clip levels.

    Lower tail (``x < q0``, level ``p0``): ``F(x) = p0 (e^{(x-q0)/b} - c) / (1 - c)`` with
    ``c = e^{(L-q0)/b}`` for a known lower bound ``L`` (``c = 0`` if unbounded). The scale ``b``
    is fitted from the clip quantile and the adjacent spacing: ``b = (q1-q0)/log(p1/p0)``.
    The upper tail mirrors this.

    With a shape ``s > 0`` a tail is a power (generalised Pareto) tail: ``(x-q0)/b`` above is
    replaced by ``log(1 + s (x-q0)/b) / s``. It is fitted where the rows beyond the clip level
    clearly fall off more slowly than an exponential (``_power_tail``).
    """

    kind = "empirical"

    def __init__(self, levels: np.ndarray, quantiles: np.ndarray, lower_scale: float = 0.0,
                 upper_scale: float = 0.0, lower_bound: float = -math.inf,
                 upper_bound: float = math.inf, lower_shape: float = 0.0,
                 upper_shape: float = 0.0) -> None:
        self.levels = np.asarray(levels, dtype=np.float64)
        self.quantiles = np.maximum.accumulate(np.asarray(quantiles, dtype=np.float64))
        if self.levels.size < 2 or self.levels.size != self.quantiles.size:
            raise ValueError("empirical: need >= 2 levels and matching quantiles")
        self.lower_scale = float(lower_scale)
        self.upper_scale = float(upper_scale)
        self.lower_shape = float(lower_shape)
        self.upper_shape = float(upper_shape)
        self.lower_bound = float(min(lower_bound, self.quantiles[0]))
        self.upper_bound = float(max(upper_bound, self.quantiles[-1]))

    # -- fitting -----------------------------------------------------------------------------
    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None, support=None) -> MarginalModel:
        """Fit the grid; on a column with too few rows (or privacy units) for a safe grid
        (``disclosure.needs_coarse_summary``) return a ``SummaryMarginal`` instead."""
        pol = resolve_policy(policy)
        a = _clean(x)
        counted = counted_rows(a.size, pol)
        if (support.needs_coarse_summary(a, rows=counted) if support is not None
                else needs_coarse_summary(counted, pol)):
            return SummaryMarginal.fit(a, column=column, policy=pol, rng=rng, support=support)
        return cls._fit_grid(a, column, pol, support=support)

    @classmethod
    def _fit_grid(cls, a: np.ndarray, column: ColumnSchema | None, pol: DisclosurePolicySpec,
                  *, quantiles: Callable[[np.ndarray], np.ndarray] | None = None,
                  pad: float = 0.0, floor: float = -math.inf,
                  cap: float = math.inf, support: Support | None = None) -> EmpiricalMarginal:
        """The grid for the values ``a``. The keywords serve the mixed model, which fits its
        slab to rows spread over their rounding cells (``_fit_slab``): ``quantiles`` replaces
        the sample quantiles of ``a`` (a function of the grid levels), ``floor`` and ``cap``
        are further bounds on the values, and ``pad`` moves every finite bound outwards (the
        spread rows reach half a step beyond the recorded values). With a ``support``
        aligned with ``a`` the grid's levels are thinned to privacy units (ADR-0029)."""
        counted = counted_rows(a.size, pol)
        levels = (support.quantile_levels(a, rows=counted) if support is not None
                  else quantile_levels(counted, pol))
        # (the natural bounds: with units, those of the unit-ranked values, which rows of fewer
        # than the minimum of units do not move)
        seen = _ranked(a, pol, support) if _by_units(support) else a
        raw = np.quantile(a, levels) if quantiles is None else quantiles(levels)
        q = np.maximum.accumulate(coarsen_array(raw, pol))
        lower, upper = -math.inf, math.inf
        if column is not None:
            # fewer rows than the minimum beyond a bound or below zero do not remove it: the
            # bound is hard and they are not generated (ADR-0031)
            if (column.logical_type in (LogicalType.CONTINUOUS, LogicalType.DISCRETE)
                    and natural_bounds(seen, pol)[0] == 0.0):
                lower = 0.0
            if column.min_value is not None and bound_holds(a, column, upper=False, policy=pol):
                lower = max(lower, float(column.min_value))
            if column.max_value is not None and bound_holds(a, column, upper=True, policy=pol):
                upper = float(column.max_value)
            if is_bounded(seen, column, pol):
                nat_lo, nat_hi = natural_bounds(seen, pol)     # e.g. [0, 1] for shares
                lower, upper = max(lower, nat_lo), min(upper, nat_hi)
            if column.logical_type == LogicalType.DATETIME:
                lo_pad, hi_pad = _datetime_tail_pads(levels, q)
                if (pol.min_category_support > 1 and column.min_value is not None
                        and column.max_value is not None):
                    # dates keep within the column's stored bounds and a pad of stored size
                    # (ADR-0031): the tails reach at most the pads (from the spacing of the
                    # stored outer quantiles) beyond the clip bounds, which have the minimum
                    # of rows beyond them, so a far date of fewer rows decides nothing
                    lower = max(lower, _c(float(column.min_value) - lo_pad, pol))
                    upper = min(upper, _c(float(column.max_value) + hi_pad, pol))
                else:
                    lower = max(lower, _c(q[0] - lo_pad, pol))
                    upper = min(upper, _c(q[-1] + hi_pad, pol))
                from ectype.io.values import datetime_value_range

                t_lo, t_hi = datetime_value_range(column)     # and what the type can hold
                lower, upper = max(lower, t_lo), min(upper, t_hi)
        elif natural_bounds(seen, pol)[0] == 0.0:
            lower = 0.0
        lower, upper = max(lower, floor), min(upper, cap)
        if pad > 0:
            # a draw of exactly ``bound - pad`` would round to the step below the bound
            if math.isfinite(lower):
                lower = float(np.nextafter(lower - pad, math.inf))
            if math.isfinite(upper):
                upper = upper + pad
            q = np.clip(q, lower, upper)             # coarsening can move a quantile past them
        lower, upper = min(lower, q[0]), max(upper, q[-1])
        b_lo = b_hi = 0.0
        # a tail wherever the bound lies beyond the outer quantile: only a hard bound (a heap
        # at it, a declared one, a natural one) has none, on either side alike. Its scale is
        # that of the outermost segment that is not tied (ties of the outer quantiles left the
        # mass beyond the outer level piled on one value, ADR-0031)
        if levels[0] > 0 and q[0] > lower:
            j = int(np.searchsorted(q, q[0], side="right"))
            if 0 < j < q.size:
                b_lo = (q[j] - q[0]) / math.log(levels[j] / levels[0])
        if levels[-1] < 1 and q[-1] < upper:
            j = int(np.searchsorted(q, q[-1], side="left")) - 1
            if 0 <= j < q.size - 1:
                b_hi = (q[-1] - q[j]) / math.log((1 - levels[j]) / (1 - levels[-1]))
        s_lo = s_hi = 0.0
        end_lo = end_hi = False
        # (none where privacy units are counted: the fit censors rows, and the rows of one unit
        # could make most of a tail; ADR-0032)
        if ((column is None or column.logical_type != LogicalType.DATETIME)
                and not _by_units(support)):
            # a grid that runs to the extreme values themselves (a policy that clips nothing):
            # a straight line from the last inner quantile to the largest value holds far too
            # many large values. Where the rows ask for a power tail, that stretch is one,
            # and it still ends at the extreme value
            if levels[-1] >= 1.0 and q.size > 4 and q[-1] > q[-2]:
                b, s = _power_tail(a, float(q[-2]), 1.0 - float(levels[-2]), pol)
                if s > 0:
                    b_hi, s_hi, upper, end_hi = b, s, float(q[-1]), True
                    levels, q = levels[:-1], q[:-1]
            if levels[0] <= 0.0 and q.size > 4 and q[1] > q[0]:
                b, s = _power_tail(-a, -float(q[1]), float(levels[1]), pol)
                if s > 0:
                    b_lo, s_lo, lower, end_lo = b, s, float(q[0]), True
                    levels, q = levels[1:], q[1:]
            if b_lo > 0 and not end_lo:
                b, s_lo = _power_tail(-a, -float(q[0]), float(levels[0]), pol)
                b_lo = b if s_lo > 0 else b_lo
            if b_hi > 0 and not end_hi:
                b, s_hi = _power_tail(a, float(q[-1]), 1.0 - float(levels[-1]), pol)
                b_hi = b if s_hi > 0 else b_hi
        # a power tail ends where less than one row of a table of this size is expected: drawn
        # without an end, a single row could carry more than the rest of the tail
        if s_lo > 0 and not end_lo:
            reach = _tail_distance(np.asarray(math.log(float(levels[0]) * a.size)), b_lo, s_lo)
            lower = max(lower, _c(float(q[0]) - float(reach), pol))
        if s_hi > 0 and not end_hi:
            reach = _tail_distance(np.asarray(math.log((1.0 - float(levels[-1])) * a.size)),
                                   b_hi, s_hi)
            upper = min(upper, _c(float(q[-1]) + float(reach), pol))
        return cls(levels, q, _c(b_lo, pol), _c(b_hi, pol), lower, upper, _c(s_lo, pol),
                   _c(s_hi, pol))

    # -- tails ------------------------------------------------------------------------------
    def _edge_scales(self) -> tuple[float, float]:
        """Exponential scales of the first/last grid segments. When a tail is active, these
        segments are interpolated exponentially (log-linear in the tail probability) instead of
        linearly: the curve passes through both segment end points and joins the tail smoothly,
        which matters for heavy tails where the outer grid spacing is wide."""
        lv, q = self.levels, self.quantiles
        b0 = b1 = 0.0
        if q.size >= 4:
            if self.lower_scale > 0 and lv[0] > 0 and q[1] > q[0]:
                b0 = float((q[1] - q[0]) / math.log(lv[1] / lv[0]))
            if self.upper_scale > 0 and lv[-1] < 1 and q[-1] > q[-2]:
                b1 = float((q[-1] - q[-2]) / math.log((1 - lv[-2]) / (1 - lv[-1])))
        return b0, b1

    def _lower_c(self) -> float:
        b, q0 = self.lower_scale, self.quantiles[0]
        if self.lower_shape > 0 and math.isfinite(self.lower_bound):
            return float(np.exp(-_tail_reach(np.asarray(q0 - self.lower_bound), b,
                                             self.lower_shape)))
        return math.exp((self.lower_bound - q0) / b) if math.isfinite(self.lower_bound) else 0.0

    def _upper_c(self) -> float:
        b, qk = self.upper_scale, self.quantiles[-1]
        if self.upper_shape > 0 and math.isfinite(self.upper_bound):
            return float(np.exp(-_tail_reach(np.asarray(self.upper_bound - qk), b,
                                             self.upper_shape)))
        return math.exp((qk - self.upper_bound) / b) if math.isfinite(self.upper_bound) else 0.0

    def cdf(self, x):
        x = _as_x(x)
        lv, q = self.levels, self.quantiles
        k = q.size - 1
        i = np.clip(np.searchsorted(q, x, side="right") - 1, 0, k - 1)
        dq = q[i + 1] - q[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(dq > 0, (x - q[i]) / np.where(dq > 0, dq, 1.0), 1.0)
        out = lv[i] + np.clip(frac, 0.0, 1.0) * (lv[i + 1] - lv[i])
        p0, pk = lv[0], lv[-1]
        e0, e1 = self._edge_scales()
        if e0 > 0:
            seg = (x >= q[0]) & (x < q[1])
            out[seg] = p0 * np.exp((x[seg] - q[0]) / e0)
        if e1 > 0:
            seg = (x > q[-2]) & (x <= q[-1])
            out[seg] = 1 - (1 - pk) * np.exp((q[-1] - x[seg]) / e1)
        below, above = x < q[0], x > q[-1]
        if not (self.upper_scale > 0 and pk < 1):
            # no upper tail: ppf puts the mass beyond pk at q[-1]
            out[x >= q[-1]] = 1.0
        if below.any():
            if self.lower_scale > 0 and p0 > 0:
                b, c = self.lower_scale, self._lower_c()
                e = (np.exp(-_tail_reach(q[0] - x[below], b, self.lower_shape))
                     if self.lower_shape > 0 else np.exp(np.minimum((x[below] - q[0]) / b, 0.0)))
                t = np.clip((e - c) / (1 - c), 0.0, 1.0)
                out[below] = p0 * t
            else:
                out[below] = 0.0
        if above.any():
            if self.upper_scale > 0 and pk < 1:
                b, c = self.upper_scale, self._upper_c()
                e = (np.exp(-_tail_reach(x[above] - q[-1], b, self.upper_shape))
                     if self.upper_shape > 0 else np.exp(np.minimum((q[-1] - x[above]) / b, 0.0)))
                t = np.clip((e - c) / (1 - c), 0.0, 1.0)
                out[above] = 1 - (1 - pk) * t
            else:
                out[above] = 1.0
        return out

    def cdf_left(self, x):
        """``P(X < x)``: the grid CDF is continuous except where quantiles repeat (a plateau
        ``q[j] = ... = q[l]`` is an atom of mass ``lv[l] - lv[j]``), at a lower bound carrying
        the whole lower tail, and at ``q[-1]`` without an upper tail. Randomized PIT needs
        these jumps to spread tied values (e.g. a zero-inflated integer column)."""
        x = _as_x(x)
        out = np.asarray(self.cdf(x), dtype=np.float64).copy()
        lv, q = self.levels, self.quantiles
        j = np.searchsorted(q, x, side="left")
        hit = j < q.size
        hit[hit] = q[j[hit]] == x[hit]
        if hit.any():
            jj = j[hit]
            first = 0.0
            if self.lower_scale > 0 and lv[0] > 0 and self._lower_c() < 1.0:
                first = float(lv[0])
            out[hit] = np.minimum(out[hit], np.where(jj == 0, first, lv[jj]))
        return out

    def ppf(self, u):
        u = _clip_u(u)
        lv, q = self.levels, self.quantiles
        out = np.interp(u, lv, q)
        p0, pk = lv[0], lv[-1]
        e0, e1 = self._edge_scales()
        if e0 > 0:
            seg = (u >= p0) & (u < lv[1])
            out[seg] = q[0] + e0 * np.log(u[seg] / p0)
        if e1 > 0:
            seg = (u > lv[-2]) & (u <= pk)
            out[seg] = q[-1] - e1 * np.log((1 - u[seg]) / (1 - pk))
        lo, hi = u < p0, u > pk
        if lo.any() and self.lower_scale > 0:
            c = self._lower_c()
            t = u[lo] / p0
            e = np.log(c + t * (1 - c))
            out[lo] = (q[0] - _tail_distance(-e, self.lower_scale, self.lower_shape)
                       if self.lower_shape > 0 else q[0] + self.lower_scale * e)
        elif lo.any():
            out[lo] = q[0]
        if hi.any() and self.upper_scale > 0:
            c = self._upper_c()
            t = (1 - u[hi]) / (1 - pk)
            e = np.log(c + t * (1 - c))
            out[hi] = (q[-1] + _tail_distance(-e, self.upper_scale, self.upper_shape)
                       if self.upper_shape > 0 else q[-1] - self.upper_scale * e)
        elif hi.any():
            out[hi] = q[-1]
        return np.clip(out, self.lower_bound, self.upper_bound)

    def logpdf(self, x):
        x = _as_x(x)
        lv, q = self.levels, self.quantiles
        k = q.size - 1
        span = max(q[-1] - q[0], 1e-12)
        i = np.clip(np.searchsorted(q, x, side="right") - 1, 0, k - 1)
        dq = np.maximum(q[i + 1] - q[i], 1e-9 * span)
        dens = (lv[i + 1] - lv[i]) / dq
        p0, pk = lv[0], lv[-1]
        e0, e1 = self._edge_scales()
        if e0 > 0:
            seg = (x >= q[0]) & (x < q[1])
            dens[seg] = p0 / e0 * np.exp((x[seg] - q[0]) / e0)
        if e1 > 0:
            seg = (x > q[-2]) & (x <= q[-1])
            dens[seg] = (1 - pk) / e1 * np.exp((q[-1] - x[seg]) / e1)
        below, above = x < q[0], x > q[-1]
        if below.any():
            if self.lower_scale > 0 and p0 > 0:
                b, c = self.lower_scale, self._lower_c()
                ok = x[below] >= self.lower_bound
                if self.lower_shape > 0:
                    y, sh = np.maximum(q[0] - x[below], 0.0), self.lower_shape
                    d = p0 / b * np.exp(-(1 + sh) * _tail_reach(y, b, sh)) / (1 - c)
                else:
                    d = p0 / b * np.exp((x[below] - q[0]) / b) / (1 - c)
                dens[below] = np.where(ok, d, 0.0)
            else:
                dens[below] = 0.0
        if above.any():
            if self.upper_scale > 0 and pk < 1:
                b, c = self.upper_scale, self._upper_c()
                ok = x[above] <= self.upper_bound
                if self.upper_shape > 0:
                    y, sh = np.maximum(x[above] - q[-1], 0.0), self.upper_shape
                    d = (1 - pk) / b * np.exp(-(1 + sh) * _tail_reach(y, b, sh)) / (1 - c)
                else:
                    d = (1 - pk) / b * np.exp((q[-1] - x[above]) / b) / (1 - c)
                dens[above] = np.where(ok, d, 0.0)
            else:
                dens[above] = 0.0
        with np.errstate(divide="ignore"):
            return np.log(dens)

    @property
    def n_parameters(self) -> int:
        return int(self.quantiles.size + 4)

    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        # the shapes are written only where there is one: other files stay as they were
        shapes = {k: v for k, v in (("lower_shape", self.lower_shape),
                                    ("upper_shape", self.upper_shape)) if v > 0}
        return ModelSpec(
            kind=self.kind,
            params={"lower_scale": self.lower_scale, "upper_scale": self.upper_scale,
                    "lower_bound": _opt(self.lower_bound), "upper_bound": _opt(self.upper_bound),
                    **shapes},
            arrays={"levels": store.put(f"{prefix}levels", self.levels),
                    "quantiles": store.put(f"{prefix}quantiles", self.quantiles)},
        )

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> EmpiricalMarginal:
        p = spec.params
        return cls(store.get(spec.arrays["levels"]), store.get(spec.arrays["quantiles"]),
                   float(p.get("lower_scale", 0.0)), float(p.get("upper_scale", 0.0)),
                   _from_opt(p.get("lower_bound"), -math.inf),
                   _from_opt(p.get("upper_bound"), math.inf),
                   float(p.get("lower_shape", 0.0)), float(p.get("upper_shape", 0.0)))


# ---------------------------------------------------------------------------------------------
# small tables: coarse location/scale summary
# ---------------------------------------------------------------------------------------------


#: a positive column whose sample skewness exceeds this is summarised on the log scale
SUMMARY_LOG_SKEW = 1.0


@functools.lru_cache(maxsize=256)
def _winsorised_sd_factor(n: int, m: int, low: bool = True, high: bool = True) -> float:
    """The mean standard deviation (``ddof=1``) of ``n`` standard normal values after
    ``rank_only`` (their ``m - 1`` most extreme on each side at the ``m``-th), by a fixed
    simulation of ``WINSOR_DRAWS`` samples: the exact finite-sample factor (the asymptotic one
    of a winsorised variance is 11% low at 25 rows). ``low`` and ``high`` say which sides were
    brought in (``_rank_only_open_sides``): the same simulation, brought in on those sides
    only; on neither the factor is 1."""
    if not (low or high):
        return 1.0
    z = np.sort(np.random.default_rng([n, m, 31]).standard_normal((WINSOR_DRAWS, n)), axis=1)
    w = np.clip(z, z[:, m - 1:m] if low else None, z[:, n - m:n - m + 1] if high else None)
    return round(float(np.mean(np.std(w, axis=1, ddof=1))), 3)


def _rank_only_open_sides(a: np.ndarray, pol: DisclosurePolicySpec,
                          support: Support | None = None) -> tuple[bool, bool]:
    """Which ends of ``rank_only(a)`` stand for values brought in, low and high: an end whose
    ``m``-th value is held by fewer than ``m`` rows of ``a`` (the cleaned values, not rank-only
    ones). Where at least ``m`` rows hold it, fewer than ``m`` rows lie beyond it, which the
    rule reads as none (the reading of ``bound_holds``): bringing them in took nothing away on
    that side (ADR-0031). Far rows and their tail controls give the same answer: both lie
    beyond the ``m``-th value."""
    m = count_minimum(pol)
    v = np.asarray(a, dtype=np.float64)
    if m <= 1 or v.size < 2 * m - 1:
        return True, True
    if support is not None and support.counts_units:
        r = support.rank_only(v)               # (the m-th unit's values, held by m units or not)
        return support.few(v == r.min()), support.few(v == r.max())
    s = np.sort(v)
    lo, hi = s[m - 1], s[v.size - m]
    return bool(np.count_nonzero(v == lo) < m), bool(np.count_nonzero(v == hi) < m)


@functools.lru_cache(maxsize=256)
def _rank_only_normal_skew(n: int, m: int) -> float:
    """The 96th percentile of the skew of ``n`` standard normal values after ``rank_only``,
    by a fixed simulation of ``WINSOR_DRAWS`` samples (rounded to 3 decimals): the limit above
    which a summary marginal's rank-only values are read as skewed."""
    z = np.sort(np.random.default_rng([n, m, 37]).standard_normal((WINSOR_DRAWS, n)), axis=1)
    w = np.clip(z, z[:, m - 1:m], z[:, n - m:n - m + 1])
    sk = stats.skew(w, axis=1)
    sk = sk[np.isfinite(sk)]
    return round(float(np.quantile(sk, 0.96)), 3) if sk.size else SUMMARY_LOG_SKEW


#: samples of the simulation of ``_winsorised_sd_factor``
WINSOR_DRAWS = 4000


def _winsorised_scale(scale: float, n: int, pol: DisclosurePolicySpec,
                      sides: tuple[bool, bool] = (True, True)) -> float:
    """The standard deviation of values whose ``m - 1`` most extreme on each side were brought
    in to the ``m``-th (``rank_only``), corrected to estimate the standard deviation of the
    values: divided by the mean such standard deviation of ``n`` standard normal values
    (``_winsorised_sd_factor``), so that on normal data it is unbiased. ``sides``
    (``_rank_only_open_sides``): the sides corrected, low and high; a side whose end is a heap
    is not. Rounded to 3 significant digits, as ``coarse_summary`` does. One estimate with two
    users: the scale a summary stores and the yardstick of a finite support's switch to a
    summary."""
    m = count_minimum(pol)
    if m <= 1 or n < 2 * m - 1 or not scale > 0:
        return scale
    factor = _winsorised_sd_factor(int(n), int(m), bool(sides[0]), bool(sides[1]))
    if not factor > 0:
        return scale
    three = pol.model_copy(update={"significant_digits": min(pol.significant_digits, 3)})
    return coarsen(scale / factor, three)


@MARGINALS.register()
class SummaryMarginal(MarginalModel):
    """Coarse location/scale summary for columns with too few rows to store a quantile grid
    (``disclosure.needs_coarse_summary``): a normal with the stored mean and standard deviation
    (``disclosure.coarse_summary``), on the log scale for strongly right-skewed positive data,
    truncated to the column's natural support (``natural_bounds``: ``[0, inf)`` for
    non-negative data, ``[0, 1]`` for shares). No quantile or extreme of the data is stored.
    Discrete columns are rounded on output by their codec.
    """

    kind = "summary"

    def __init__(self, loc: float, scale: float, log_scale: bool = False,
                 lower_bound: float = -math.inf, upper_bound: float = math.inf) -> None:
        self.loc = float(loc)
        self.scale = max(float(scale), 1e-12 * max(1.0, abs(float(loc))))
        self.log_scale = bool(log_scale)
        self.lower_bound = float(lower_bound)
        self.upper_bound = float(upper_bound)
        if self.log_scale:
            self.lower_bound = max(self.lower_bound, 0.0)
        z = self._z(np.array([self.lower_bound, self.upper_bound]))
        self._p_lo = float(special.ndtr(z[0])) if math.isfinite(self.lower_bound) else 0.0
        self._p_hi = float(special.ndtr(z[1])) if math.isfinite(self.upper_bound) else 1.0
        if not self._p_hi > self._p_lo:      # support far out in a tail: drop the truncation
            self._p_lo, self._p_hi = 0.0, 1.0

    def _z(self, x: np.ndarray) -> np.ndarray:
        x = _as_x(x)
        if self.log_scale:
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), -np.inf)
        return (x - self.loc) / self.scale

    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None,
            sides: tuple[bool, bool] | None = None,
            support: Support | None = None) -> SummaryMarginal:
        """``sides``: the sides whose scale is corrected (``_rank_only_open_sides``), when the
        caller has brought values in before (a slab clipped to its column's range); by
        default read on ``x``."""
        pol = resolve_policy(policy)
        # a location and a scale of magnitudes: the most extreme values by rank only (ADR-0031)
        clean = _clean(x)
        a = _ranked(clean, pol, support)
        lo, hi = natural_bounds(a, pol)
        if column is not None and column.logical_type == LogicalType.DATETIME:
            # a date column keeps within its stored bounds and a pad (ADR-0031): a normal on
            # day numbers has no natural end, and its tail would reach dates no date can
            # hold. The pad extends the stored bounds as a uniform tail would: the minimum of
            # rows beyond each, the others between them
            m = count_minimum(pol)
            pad = 0.0
            if (column.min_value is not None and column.max_value is not None
                    and a.size > 2 * m):
                pad = (float(column.max_value) - float(column.min_value)) * m / (a.size - 2 * m)
            if column.min_value is not None:
                lo = max(lo, float(column.min_value) - pad)
            if column.max_value is not None:
                hi = min(hi, float(column.max_value) + pad)
            from ectype.io.values import datetime_value_range

            t_lo, t_hi = datetime_value_range(column)
            lo, hi = max(lo, t_lo), min(hi, t_hi)
        log_scale = False
        if a.size >= 3 and float(a.min()) > 0.0 and float(a.std()) > 0.0:
            m = count_minimum(pol)
            # by rank only the most extreme values carry no magnitude, which takes much of a
            # skew away: the skew is compared with what rank-only normal values of this size
            # show (their 96th percentile), so that it reads the ranks' own evidence (ADR-0031)
            limit = (_rank_only_normal_skew(int(a.size), int(m))
                     if m > 1 and a.size >= 2 * m - 1 else SUMMARY_LOG_SKEW)
            log_scale = bool(stats.skew(a) > limit)
        loc, scale = coarse_summary(a, pol, log_scale=log_scale)
        if sides is None:
            sides = _rank_only_open_sides(clean, pol, support)
        scale = _winsorised_scale(scale, a.size, pol, sides)
        return cls(loc, scale, log_scale, lo, hi)

    def cdf(self, x):
        xx = _as_x(x)
        p = special.ndtr(self._z(xx))
        out = (np.clip(p, self._p_lo, self._p_hi) - self._p_lo) / (self._p_hi - self._p_lo)
        return np.where(xx < self.lower_bound, 0.0, np.where(xx >= self.upper_bound, 1.0, out))

    def ppf(self, u):
        p = self._p_lo + _clip_u(u) * (self._p_hi - self._p_lo)
        y = self.loc + self.scale * special.ndtri(_clip_u(p))
        if self.log_scale:
            y = np.exp(y)
        return np.clip(y, self.lower_bound, self.upper_bound)

    def logpdf(self, x):
        xx = _as_x(x)
        z = self._z(xx)
        with np.errstate(invalid="ignore"):
            lp = (-0.5 * z * z - math.log(self.scale) - 0.5 * math.log(2 * math.pi)
                  - math.log(self._p_hi - self._p_lo))
        ok = (xx >= self.lower_bound) & (xx <= self.upper_bound)
        if self.log_scale:
            ok &= xx > 0
            lp = lp - np.log(np.where(xx > 0, xx, 1.0))
        return np.where(ok, lp, -np.inf)

    @property
    def n_parameters(self) -> int:
        return 2

    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        return ModelSpec(kind=self.kind, params={
            "loc": self.loc, "scale": self.scale, "log_scale": self.log_scale,
            "lower_bound": _opt(self.lower_bound), "upper_bound": _opt(self.upper_bound)})

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> SummaryMarginal:
        p = spec.params
        return cls(float(p["loc"]), float(p["scale"]), bool(p.get("log_scale", False)),
                   _from_opt(p.get("lower_bound"), -math.inf),
                   _from_opt(p.get("upper_bound"), math.inf))

    def __repr__(self) -> str:
        return (f"SummaryMarginal(loc={self.loc:.6g}, scale={self.scale:.6g}, "
                f"log_scale={self.log_scale})")


# ---------------------------------------------------------------------------------------------
# discrete
# ---------------------------------------------------------------------------------------------


def _check_integer(a: np.ndarray, kind: str) -> None:
    if not np.all(a == np.round(a)):
        raise ValueError(f"{kind}: data must be integer-valued")


@MARGINALS.register()
class PoissonMarginal(_Parametric):
    kind = "poisson"
    discrete = True
    _params = ("lam",)
    _ranges = {"lam": POSITIVE}
    lam: float

    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None) -> PoissonMarginal:
        pol = resolve_policy(policy)
        a = _clean(x)
        _check_integer(a, cls.kind)
        if a.min() < 0:
            raise ValueError("poisson: data must be non-negative")
        lam = max(float(a.mean()), 1e-9)
        ends = _censored_ends_of(a, 0.0) if count_minimum(pol) > 1 else None
        if ends is not None:
            # under the fourth form the values are rank-only: the rows at the two ends are the
            # rows at or beyond the m-th values, and count as the mass there (ADR-0031)
            def nll(log_lam: float) -> float:
                return -_poisson_censored(math.exp(log_lam), ends)

            span = math.log(max(float(a.max()), 1.0)) + 3.0
            res = minimize_scalar(nll, bounds=(math.log(lam) - span, math.log(lam) + span),
                                  method="bounded", options={"xatol": 1e-9})
            lam = math.exp(float(res.x))
        return cls(lam=_c(lam, pol))

    def censored_loglik(self, a: np.ndarray) -> float:
        """Log-likelihood of ``a`` censored at its own range (see
        :meth:`NegBinomMarginal.censored_loglik`)."""
        ends = _censored_ends_of(np.asarray(a, dtype=np.float64), 0.0)
        if ends is None:
            return float(np.sum(stats.poisson.logpmf(a, self.lam)))
        return _poisson_censored(self.lam, ends)

    def cdf(self, x):
        k = np.floor(_as_x(x))
        return np.where(k >= 0, special.pdtr(np.maximum(k, 0.0), self.lam), 0.0)

    def cdf_left(self, x):
        return self.cdf(np.ceil(_as_x(x)) - 1.0)

    def ppf(self, u):
        return np.asarray(stats.poisson.ppf(_clip_u(u), self.lam), dtype=np.float64)

    def logpdf(self, x):
        return stats.poisson.logpmf(_as_x(x), self.lam)


#: the most origins a shifted count is fitted at under a minimum above 1: all multiples of the
#: coarse grid's step from 0 to the coarse shift up to this many, else the two ends
COUNT_ORIGIN_MAX_CANDIDATES = 64


def _censored_ends_of(a: np.ndarray, shift: float
                      ) -> tuple[float, float, int, int, np.ndarray, np.ndarray] | None:
    """The pieces of the likelihood of ``a - shift`` censored at the range of ``a`` (ADR-0031):
    ``(k_lo, k_hi, rows at the lowest value, rows at the highest, body values, their counts)``;
    ``None`` when all values are one."""
    lo, hi = float(a.min()), float(a.max())
    if not hi > lo:
        return None
    vals, counts = np.unique(a[(a > lo) & (a < hi)], return_counts=True)
    return (lo - shift, hi - shift, int(np.count_nonzero(a == lo)),
            int(np.count_nonzero(a == hi)), vals - shift, counts.astype(np.float64))


def _poisson_censored(lam: float, ends: tuple) -> float:
    k_lo, k_hi, n_lo, n_hi, body, w = ends
    with np.errstate(divide="ignore"):
        return (float(np.sum(w * stats.poisson.logpmf(body, lam)))
                + n_lo * float(stats.poisson.logcdf(k_lo, lam))
                + n_hi * float(stats.poisson.logsf(k_hi - 1.0, lam)))


def _nbinom_censored(r: float, p: float, ends: tuple) -> float:
    k_lo, k_hi, n_lo, n_hi, body, w = ends
    with np.errstate(divide="ignore"):
        return (float(np.sum(w * stats.nbinom.logpmf(body, r, p)))
                + n_lo * float(stats.nbinom.logcdf(k_lo, r, p))
                + n_hi * float(stats.nbinom.logsf(k_hi - 1.0, r, p)))


def _count_grid(a: np.ndarray, policy: DisclosurePolicySpec,
                support: Support | None = None) -> tuple[float, float]:
    """``(shift, step)``: :func:`_count_shift` and the step of its coarse grid."""
    # (the levels from the stored count of the filled rows; ADR-0031)
    counted = counted_rows(a.size, policy)
    plo, phi = (support.clip_levels(a, rows=counted) if support is not None
                else support_clip_levels(counted, policy))
    lo, hi = (float(q) for q in np.quantile(a, [plo, phi]))
    amin = float(a.min())
    step = 10.0 ** max(0, math.floor(math.log10(max(hi - lo, 1.0))))
    if lo != 0.0:
        digits = math.floor(math.log10(abs(lo))) - policy.significant_digits + 1
        step = max(step, 10.0 ** max(0, digits))
    shift = math.floor(lo / step) * step
    if shift > amin:
        shift -= math.ceil((shift - amin) / step) * step
    if amin >= 0.0:
        shift = max(shift, 0.0)
    return float(shift), float(step)


def _count_shift(a: np.ndarray, policy: DisclosurePolicySpec,
                 support: Support | None = None) -> float:
    """Integer origin for shifted counts that does not reveal the exact minimum: the policy clip
    quantile rounded down to a coarse power-of-ten grid (sized by the clip spread, and never
    finer than the policy's significant digits), stepped further down until it is at or below
    every value. Counts that start near 0 get 0."""
    return _count_grid(a, policy, support)[0]


#: Where the library's negative binomial quantile (scipy's ``nbinom.ppf``, boost's search) was
#: measured not to return (rented machine, scipy 1.18.1: 226 of 6,006 calls on a grid of r,
#: p and u did not return within 20 s): p below ``NB_OWN_P_MAX`` and either u above
#: ``NB_OWN_U_TAIL``, or a mean of at least ``NB_OWN_MEAN_MIN`` with u inside
#: ``NB_OWN_U_BODY``. The condition covers all 226 and 368 of the 5,780 calls that returned.
NB_OWN_P_MAX = 1e-9
NB_OWN_U_TAIL = 1.0 - 1e-7
NB_OWN_MEAN_MIN = 1e16
NB_OWN_U_BODY = (0.01, 0.99)
#: the most cdf evaluations (bracket and bisection together) the own quantile may take
NB_OWN_STEPS = 400
_TWO53 = 2 ** 53
_B53 = int(np.array([float(_TWO53)]).view(np.int64)[0])


def nb_quantile_region(u, r: float, p: float) -> np.ndarray:
    """Whether a negative binomial quantile at ``u`` (array) with ``(r, p)`` lies in the region
    where the library's search was measured not to return (``NB_OWN_*``)."""
    u = np.asarray(u, dtype=np.float64)
    if not p < NB_OWN_P_MAX:
        return np.zeros(u.shape, dtype=bool)
    tail = u > NB_OWN_U_TAIL
    if r * (1.0 - p) / p >= NB_OWN_MEAN_MIN:
        tail = tail | ((u > NB_OWN_U_BODY[0]) & (u < NB_OWN_U_BODY[1]))
    return tail


def _int_index(x: np.ndarray) -> np.ndarray:
    """Integral floats ``>= 0`` to a dense integer index (every float above 2^53 is integral:
    one index per float there), so bisection on the index visits integral floats only."""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros(x.shape, dtype=np.int64)
    big = x > _TWO53
    out[~big] = x[~big].astype(np.int64)
    out[big] = _TWO53 + (x[big].view(np.int64) - _B53)
    return out


def _index_float(i: np.ndarray) -> np.ndarray:
    i = np.asarray(i, dtype=np.int64)
    out = np.zeros(i.shape, dtype=np.float64)
    big = i > _TWO53
    out[~big] = i[~big].astype(np.float64)
    out[big] = (_B53 + (i[big] - _TWO53)).view(np.float64)
    return out


def nb_own_quantile(u, r: float, p: float) -> np.ndarray:
    """The smallest integral ``k`` whose ``nbinom.cdf(k, r, p)`` reaches ``u`` (array): a
    bracket by doubling from the mean, then bisection on integral floats. Raises
    ArithmeticError, naming the parameters, if it takes more than ``NB_OWN_STEPS`` evaluations.
    Used only inside :func:`nb_quantile_region`, on fits where the minimum is above 1."""
    u = np.asarray(u, dtype=np.float64)
    out = np.zeros(u.shape, dtype=np.float64)
    todo = float(stats.nbinom.cdf(0.0, r, p)) < u
    if not todo.any():
        return out
    uu = u[todo]

    def fail(what: str) -> ArithmeticError:
        return ArithmeticError(f"negbinom quantile: {what} after {NB_OWN_STEPS} steps "
                               f"(r={r!r}, p={p!r}, u in [{uu.min()!r}, {uu.max()!r}])")

    hi = np.full(uu.shape, max(float(math.ceil(r * (1.0 - p) / p)), 1.0))
    lo_i = np.zeros(uu.shape, dtype=np.int64)
    steps = 1
    need = stats.nbinom.cdf(hi, r, p) < uu
    while need.any():
        steps += 1
        if steps > NB_OWN_STEPS or not np.all(np.isfinite(hi[need] * 2.0)):
            raise fail("no bracket")
        lo_i[need] = _int_index(hi[need])
        hi[need] = hi[need] * 2.0
        need = need & (stats.nbinom.cdf(hi, r, p) < uu)
    hi_i = _int_index(hi)
    gap = hi_i - lo_i > 1
    while gap.any():
        steps += 1
        if steps > NB_OWN_STEPS:
            raise fail("no bisection")
        mid = lo_i + (hi_i - lo_i) // 2
        reached = stats.nbinom.cdf(_index_float(mid), r, p) >= uu
        hi_i = np.where(gap & reached, mid, hi_i)
        lo_i = np.where(gap & ~reached, mid, lo_i)
        gap = hi_i - lo_i > 1
    out[todo] = _index_float(hi_i)
    return out


@MARGINALS.register()
class NegBinomMarginal(_Parametric):
    """``shift + NB(r, mean=mu)``: ``P(Y=k) = C(k+r-1, k) p^r (1-p)^k`` with ``p = r/(r+mu)``.

    Parameterised by the mean (not ``p``) so coarsening keeps the mean accurate when ``r`` is
    large (the near-Poisson limit). ``shift`` is an integer.
    """

    kind = "negbinom"
    discrete = True
    _params = ("shift", "r", "mu")
    #: r within the fit's bounds (stored to the policy's digits: a little slack)
    _ranges = {"r": (math.exp(NB_LOG_R_BOUNDS[0]) * (1.0 - 1e-3),
                     math.exp(NB_LOG_R_BOUNDS[1]) * (1.0 + 1e-3)), "mu": POSITIVE}
    shift: float
    r: float
    mu: float
    #: the own quantile inside ``nb_quantile_region`` (a fit where the minimum is above 1,
    #: stored as ``own_quantile`` only where p is in the region's range); else the library's
    own_quantile: bool = False

    @property
    def p(self) -> float:
        return self.r / (self.r + self.mu)

    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        params: dict[str, Any] = dict(self.params())
        if self.own_quantile:
            params["own_quantile"] = True
        return ModelSpec(kind=self.kind, params=params)

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> NegBinomMarginal:
        m = cls(**{k: float(spec.params[k]) for k in cls._params})
        m.own_quantile = bool(spec.params.get("own_quantile", False))
        return m

    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None, support=None) -> NegBinomMarginal:
        pol = resolve_policy(policy)
        a = _clean(x)
        _check_integer(a, cls.kind)
        shift, step = _count_grid(a, pol, support)
        if count_minimum(pol) <= 1:
            return cls._fit_at(a, shift, pol)
        # under the fourth form the values are rank-only (ADR-0031): their minimum is the m-th
        # lowest value, and an origin there would never generate the values below it. A lower
        # bound that holds as hard (at least m rows on it, fewer below) is the origin; else the
        # origin is a multiple of the coarse grid's step from 0 to the coarse shift, and 0 is
        # kept unless the best shifted fit is better by more than 0.5 ln(n) in the likelihood
        # censored at the rank-only range, the one every fit here maximises
        if (column is not None and column.min_value is not None
                and float(column.min_value) == math.floor(float(column.min_value))
                and float(column.min_value) <= float(a.min())
                and bound_holds(a, column, upper=False, policy=pol)):
            return cls._fit_at(a, float(column.min_value), pol)
        if not (shift > 0.0 and float(a.min()) >= 0.0):
            return cls._fit_at(a, shift, pol)
        k = int(round(shift / step))
        origins = ([j * step for j in range(k + 1)] if k + 1 <= COUNT_ORIGIN_MAX_CANDIDATES
                   else [0.0, shift])
        at_zero = cls._fit_at(a, 0.0, pol)
        best, best_ll = at_zero, -math.inf
        for o in origins[1:]:
            f = cls._fit_at(a, float(o), pol)
            ll = f.censored_loglik(a)
            if ll > best_ll:
                best, best_ll = f, ll
        gain = best_ll - at_zero.censored_loglik(a)
        return best if gain > 0.5 * math.log(max(a.size, 2)) else at_zero

    @classmethod
    def _fit_at(cls, a: np.ndarray, shift: float, pol: DisclosurePolicySpec) -> NegBinomMarginal:
        y: np.ndarray = a - shift
        m = max(float(y.mean()), 1e-9)

        def nll(log_r: float) -> float:
            r = math.exp(log_r)
            return -float(np.sum(stats.nbinom.logpmf(y, r, r / (r + m))))

        res = minimize_scalar(nll, bounds=NB_LOG_R_BOUNDS, method="bounded",
                              options={"xatol": 1e-4})
        r = math.exp(res.x)
        ends = _censored_ends_of(a, shift) if count_minimum(pol) > 1 else None
        if ends is not None:
            # r and mu by the likelihood censored at the rank-only range (ADR-0031), from the
            # plain fit; log r within the plain fit's bounds, log mu within the bounds of the
            # Poisson's censored fit (log of the mean +/- (log of the largest value + 3)). A
            # refit whose log mu ends at a bound is no fit: on values piled at two ends far
            # apart the censored likelihood keeps rising as r reaches its floor and the mean
            # grows without bound, and a quantile at such parameters can fail to return
            r_lo, r_hi = NB_LOG_R_BOUNDS
            span = math.log(max(float(y.max()), 1.0)) + 3.0
            mu_lo, mu_hi = math.log(m) - span, math.log(m) + span

            def cnll(t: np.ndarray) -> float:
                rr = math.exp(min(max(float(t[0]), r_lo), r_hi))
                mu = math.exp(min(max(float(t[1]), mu_lo), mu_hi))
                v = _nbinom_censored(rr, rr / (rr + mu), ends)
                return -v if math.isfinite(v) else 1e300

            out = optimize.minimize(cnll, x0=np.array([res.x, math.log(m)]),
                                    method="Nelder-Mead",
                                    options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000})
            t_mu = float(out.x[1])
            if not (mu_lo + CENSORED_BOUND_TOL < t_mu < mu_hi - CENSORED_BOUND_TOL):
                raise ValueError(f"negbinom: {CENSORED_UNSETTLED}")
            r = math.exp(min(max(float(out.x[0]), r_lo), r_hi))
            m = math.exp(t_mu)
        model = cls(shift=shift, r=_c(r, pol), mu=_c(m, pol))
        # the own quantile where the library's does not return: only where the minimum is
        # above 1 (research keeps the released quantile, its hang included)
        model.own_quantile = count_minimum(pol) > 1 and model.p < NB_OWN_P_MAX
        return model

    def censored_loglik(self, a: np.ndarray) -> float:
        """Log-likelihood of the values ``a`` censored at their own range: rows at the lowest
        value count as ``P(X <= lo)``, rows at the highest as ``P(X >= hi)``, the others by
        the mass function. On rank-only values (ADR-0031) the piles at the ends are the rows at
        or beyond the ``m``-th values, not point masses."""
        a = np.asarray(a, dtype=np.float64)
        ends = _censored_ends_of(a, self.shift)
        if ends is None:
            with np.errstate(divide="ignore"):
                return a.size * float(stats.nbinom.logcdf(float(a[0]) - self.shift, self.r,
                                                          self.p))
        return _nbinom_censored(self.r, self.p, ends)

    def cdf(self, x):
        k = np.floor(_as_x(x) - self.shift)
        return np.where(k >= 0, special.betainc(self.r, np.maximum(k, 0.0) + 1.0, self.p), 0.0)

    def cdf_left(self, x):
        return self.cdf(np.ceil(_as_x(x)) - 1.0)

    def ppf(self, u):
        q = _clip_u(u)
        if self.own_quantile:
            inside = nb_quantile_region(q, self.r, self.p)
            if inside.any():
                flat, at = q.reshape(-1), inside.reshape(-1)
                k = np.empty(flat.shape, dtype=np.float64)
                k[at] = nb_own_quantile(flat[at], self.r, self.p)
                if not at.all():
                    k[~at] = np.asarray(stats.nbinom.ppf(flat[~at], self.r, self.p),
                                        dtype=np.float64)
                return self.shift + k.reshape(q.shape)
        return self.shift + np.asarray(stats.nbinom.ppf(q, self.r, self.p),
                                       dtype=np.float64)

    def logpdf(self, x):
        return stats.nbinom.logpmf(_as_x(x) - self.shift, self.r, self.p)


class _FiniteSupport(MarginalModel):
    """Shared math for a pmf over sorted support ``values`` with probabilities ``probs``."""

    discrete = True
    values: np.ndarray
    probs: np.ndarray

    def _setup(self, values: np.ndarray, probs: np.ndarray) -> None:
        self.values = np.asarray(values, dtype=np.float64)
        self.probs = np.asarray(probs, dtype=np.float64)
        cum = np.cumsum(self.probs)
        self._cum = cum / cum[-1]
        self._cum[-1] = 1.0

    def cdf(self, x):
        i = np.searchsorted(self.values, _as_x(x), side="right")
        return np.where(i > 0, self._cum[np.maximum(i - 1, 0)], 0.0)

    def cdf_left(self, x):
        i = np.searchsorted(self.values, _as_x(x), side="left")
        return np.where(i > 0, self._cum[np.maximum(i - 1, 0)], 0.0)

    def ppf(self, u):
        j = np.searchsorted(self._cum, _clip_u(u), side="left")
        return self.values[np.minimum(j, self.values.size - 1)]

    def _pmf_normalized(self) -> np.ndarray:
        return self.probs / self.probs.sum()


@MARGINALS.register()
class DiscreteEmpiricalMarginal(_FiniteSupport):
    """Support values and probabilities. Values seen fewer than ``min_category_support`` times
    are merged into the nearest kept value; the number of values is capped by
    ``len(quantile_levels(n, policy))``."""

    kind = "discrete_empirical"

    def __init__(self, values: np.ndarray, probs: np.ndarray) -> None:
        v = np.asarray(values, dtype=np.float64)
        order = np.argsort(v, kind="stable")
        self._setup(v[order], np.asarray(probs, dtype=np.float64)[order])

    #: on a small table (``disclosure.needs_coarse_summary``) the merged support is replaced by
    #: a ``SummaryMarginal`` when its standard deviation falls below this share of the scale the
    #: summary would store (``_winsorised_scale``)
    SUMMARY_MIN_SPREAD = 0.8

    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None, support=None) -> MarginalModel:
        """Fit the support; on a small table where merging rare values collapses the spread,
        return a ``SummaryMarginal`` instead (rounded on output by the discrete codec)."""
        pol = resolve_policy(policy)
        a = _clean(x)
        # by rank only (ADR-0031): the value of a merged group, and the spread the support is
        # compared with, the scale the summary would store (the rank-only standard deviation
        # corrected on the sides without a heap, ``_winsorised_scale``)
        ranked = _ranked(a, pol, support)
        counted = counted_rows(a.size, pol)
        model = cls._fit_support(a, pol, (float(ranked.min()), float(ranked.max())), support)
        if (support.needs_coarse_summary(a, rows=counted) if support is not None
                else needs_coarse_summary(counted, pol)) and a.size > 1:
            p = model._pmf_normalized()
            mean = float(np.dot(p, model.values))
            sd = math.sqrt(max(float(np.dot(p, (model.values - mean) ** 2)), 0.0))
            spread = _winsorised_scale(float(ranked.std(ddof=1)), int(a.size), pol,
                                       _rank_only_open_sides(a, pol, support))
            if sd < cls.SUMMARY_MIN_SPREAD * spread:
                return SummaryMarginal.fit(a, column=column, policy=pol, rng=rng, support=support)
        return model

    @classmethod
    def _fit_support(cls, a: np.ndarray, pol: DisclosurePolicySpec,
                     within: tuple[float, float] | None = None,
                     support: Support | None = None) -> DiscreteEmpiricalMarginal:
        vals, counts = np.unique(a, return_counts=True)
        m = pol.min_category_support
        max_k = len(quantile_levels(counted_rows(a.size, pol), pol))
        keep = counts >= m
        units = support is not None and support.counts_units
        if units:
            # a value is kept only when the minimum of privacy units hold it (ADR-0029)
            assert support is not None
            held = support.eligible_values(a)[1]
            support.tally("discrete_values", int((keep & ~held).sum()))
            keep = keep & held
        if keep.sum() > max_k:
            order = sorted(range(vals.size), key=lambda i: (-counts[i], vals[i]))[:max_k]
            keep = np.zeros(vals.size, dtype=bool)
            keep[order] = True
        if keep.any():
            kv = vals[keep]
            # nearest kept value (ties go to the lower neighbour)
            j = np.clip(np.searchsorted(kv, vals), 0, kv.size - 1)
            jl = np.maximum(j - 1, 0)
            use_lower = np.abs(vals - kv[jl]) <= np.abs(kv[j] - vals)
            target = np.where(use_lower, jl, j)
            kc = np.bincount(target, weights=counts, minlength=kv.size)
            out_v = kv
        else:
            # nothing reaches the support threshold: aggregate consecutive values into groups
            # of >= m rows, each represented by its (rounded) weighted mean
            integer = bool(np.all(vals == np.round(vals)))
            groups: list[list[int]] = [[]]
            if units:
                assert support is not None
                groups = support.consecutive_groups(a, vals)
            else:
                acc = 0
                for i, c in enumerate(counts):
                    groups[-1].append(i)
                    acc += int(c)
                    if acc >= m:
                        groups.append([])
                        acc = 0
                if not groups[-1]:
                    groups.pop()
                if len(groups) > 1 and counts[groups[-1]].sum() < m:
                    last = groups.pop()
                    groups[-1].extend(last)
            reps, kc_list = [], []
            # a group's value is the mean of its rows' rank-only values (``within``: the
            # column's rank-only range), so the m - 1 most extreme rows count at the m-th
            mags = vals if within is None else np.clip(vals, within[0], within[1])
            for g in groups:
                w = counts[g].astype(float)
                rep = float(np.dot(mags[g], w) / w.sum())
                reps.append(round(rep) if integer else rep)
                kc_list.append(w.sum())
            out_v, kc = np.asarray(reps, dtype=float), np.asarray(kc_list)
        out_v = coarsen_array(out_v, pol)
        # coarsening can collide values; merge duplicates
        uv, inv = np.unique(out_v, return_inverse=True)
        pc = np.bincount(inv, weights=kc, minlength=uv.size)
        probs = coarsen_array(pc / pc.sum(), pol)
        return cls(uv, probs)

    @classmethod
    def fit_exact(cls, x: np.ndarray, policy: DisclosurePolicySpec | str | None,
                  min_count: int, max_values: int,
                  support: Support | None = None) -> DiscreteEmpiricalMarginal:
        """A finite support of values kept exactly as recorded: the values held by at least
        ``min_count`` rows (at most ``max_values`` of them, the most frequent), every other row
        merged into the nearest kept value. Unlike :meth:`fit` the values are not coarsened to
        the policy's significant digits: it serves values that are labels of a kind (the few
        times a batch export was stamped with, ADR-0022), stored under the rule of a category
        label, so ``min_count`` is never below the policy's ``min_category_support``. The
        probabilities are coarsened as usual."""
        pol = resolve_policy(policy)
        a = _clean(x)
        vals, counts = np.unique(a, return_counts=True)
        m = max(int(min_count), int(pol.min_category_support), 1)
        held = (support.eligible_values(a)[1] if support is not None
                else np.ones(vals.size, dtype=bool))
        order = sorted((i for i in range(vals.size) if counts[i] >= m and held[i]),
                       key=lambda i: (-counts[i], vals[i]))[:max(int(max_values), 1)]
        if not order:
            raise ValueError("fit_exact: no value is held by enough rows")
        kv = np.sort(vals[order])
        j = np.clip(np.searchsorted(kv, vals), 0, kv.size - 1)
        jl = np.maximum(j - 1, 0)
        target = np.where(np.abs(vals - kv[jl]) <= np.abs(kv[j] - vals), jl, j)
        kc = np.bincount(target, weights=counts, minlength=kv.size)
        probs = coarsen_array(kc / kc.sum(), pol)
        return cls(kv, probs)

    def logpdf_at(self, x):
        """The log probability of each value where it is: a value off the stored support has
        none. What the selection scores a finite support with when values held by fewer rows
        than the minimum are not stored (ADR-0031): scored at the value they merge into, the
        held-out values would be collapsed by the model's own storage rule."""
        x = _as_x(x)
        v = self.values
        j = np.clip(np.searchsorted(v, x), 0, v.size - 1)
        on = v[j] == x
        p = np.where(on, self._pmf_normalized()[j], 0.0)
        with np.errstate(divide="ignore"):
            return np.log(p)

    def logpdf(self, x):
        # held-out values outside the stored support are scored at the value they merge into
        x = _as_x(x)
        v = self.values
        j = np.clip(np.searchsorted(v, x), 0, v.size - 1)
        jl = np.maximum(j - 1, 0)
        idx = np.where(np.abs(x - v[jl]) <= np.abs(v[j] - x), jl, j)
        with np.errstate(divide="ignore"):
            return np.log(self._pmf_normalized()[idx])

    @property
    def n_parameters(self) -> int:
        return int(2 * self.values.size)

    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        return ModelSpec(kind=self.kind, params={},
                         arrays={"values": store.put(f"{prefix}values", self.values),
                                 "probs": store.put(f"{prefix}probs", self.probs)})

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> DiscreteEmpiricalMarginal:
        return cls(store.get(spec.arrays["values"]), store.get(spec.arrays["probs"]))


@MARGINALS.register()
class CategoricalMarginal(_FiniteSupport):
    """Probabilities over codes ``0..k-1``; ``labels[i]`` is the label of code ``i``. A pooled
    ``"__other__"`` bucket, if present, is last."""

    kind = "categorical"
    #: fit diagnostic (not serialised): source labels pooled into ``__other__`` (or, for
    #: booleans, rare levels whose stored support was raised to the policy minimum)
    n_pooled: int = 0

    def __init__(self, labels: np.ndarray, probs: np.ndarray) -> None:
        self.labels = np.asarray(labels).astype(str)
        p = np.asarray(probs, dtype=np.float64)
        if self.labels.size == 0 or self.labels.size != p.size:
            raise ValueError("categorical: labels and probs must be non-empty and equal length")
        self._setup(np.arange(p.size, dtype=np.float64), p)

    @classmethod
    def from_counts(cls, labels: np.ndarray, counts: np.ndarray,
                    policy: DisclosurePolicySpec | str | None) -> CategoricalMarginal:
        pol = resolve_policy(policy)
        c = np.asarray(counts, dtype=np.float64)
        # (every stored count none: no share of it, the uniform one below; c / 0 was NaN)
        probs = coarsen_array(c / c.sum(), pol) if c.sum() > 0 else np.zeros(c.size)
        if probs.sum() <= 0:
            probs = np.full(c.size, 1.0 / c.size)
        return cls(np.asarray(labels).astype(str), probs)

    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None, support=None
            ) -> CategoricalMarginal:
        """Fit from integer codes when labels are not available; labels become the code
        strings and rare codes are pooled. Prefer ``profiling.univariate.fit_categorical``."""
        pol = resolve_policy(policy)
        a = _clean(x)
        vals, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
        labels = np.array([str(int(v)) if v == round(v) else str(v) for v in vals])
        if support is not None and support.counts_units:
            labels, counts, n_pooled = support.pool_categories(
                labels, counts, row_labels=labels[inv.ravel()])
        else:
            labels, counts, n_pooled = pool_categories(labels, counts, pol)
        model = cls.from_counts(labels, counts, pol)
        model.n_pooled = int(n_pooled)
        return model

    @property
    def has_other(self) -> bool:
        return bool(self.labels.size and self.labels[-1] == OTHER)

    def logpdf(self, x):
        x = _as_x(x)
        k = self.labels.size
        idx = np.rint(x).astype(np.int64)
        ok = (idx >= 0) & (idx < k)
        pmf = self._pmf_normalized()
        with np.errstate(divide="ignore"):
            return np.where(ok, np.log(pmf[np.clip(idx, 0, k - 1)]), -np.inf)

    @property
    def n_parameters(self) -> int:
        return int(self.labels.size)

    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        return ModelSpec(kind=self.kind, params={},
                         arrays={"labels": store.put(f"{prefix}labels", self.labels),
                                 "probs": store.put(f"{prefix}probs", self.probs)})

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> CategoricalMarginal:
        return cls(store.get(spec.arrays["labels"]), store.get(spec.arrays["probs"]))


# ---------------------------------------------------------------------------------------------
# mixed spike-and-slab (ADR-0007)
# ---------------------------------------------------------------------------------------------


#: microseconds in a day: the lattice of a date stored as a timestamp
US_PER_DAY = 86_400_000_000
#: finest decimal resolution treated as a lattice; values with more decimals are continuous
LATTICE_MAX_DECIMALS = 6
#: largest ``|x| / step`` for which the lattice arithmetic is exact in float64
LATTICE_MAX_INDEX = 1e11
#: slack, in lattice steps, when a float is mapped to its lattice index
_LATTICE_EPS = 1e-4
_INDEX_LIMIT = 2.0 ** 62
#: "nearly all": the granularity may ignore fewer than ``min_category_support`` rows, and no more
#: than this share of the non-zero rows
GRANULARITY_MAX_EXCEPTIONS = 0.01
#: a step other than the decimal unit needs this many distinct non-zero values behind it
GRANULARITY_MIN_DISTINCT = 10
#: an atom needs this many rows whatever the policy (a point mass, not a chance tie)
ATOM_MIN_COUNT = 5
#: level of the "count clearly above the smooth remainder" test (Poisson upper tail)
ATOM_ALPHA = 0.01
#: lattice neighbours on each side whose median count is a value's smooth baseline ...
ATOM_WINDOW = 3
#: ... and the wider window whose rare values give the baseline a floor on a sparse lattice
ATOM_WIDE_WINDOW = 100
#: atoms kept per marginal, as a multiple of the policy's quantile resolution
ATOM_CAP_FACTOR = 10
#: passes of "fit the slab, drop the atoms it already explains"
ATOM_PASSES = 6
#: a magnitude band needs this many rows to get its own rounding-level weights
LEVEL_BAND_MIN_ROWS = 30
#: likelihood-ratio statistic (chi-square, 1 d.o.f., p = 0.001) a rounding level must reach
LEVEL_CHI2 = 10.83
#: a rounding level is not used in a band where more than this share of its cells are atoms
LEVEL_MAX_CENSORED = 0.999
#: magnitude bands (decades) with their own rounding-level weights
LEVEL_MAX_BANDS = 12
_ATOM_CHUNK = 50_000
#: most breakpoints the quantile table of a mixed marginal may hold (more: bisection)
_TABLE_MAX = 1_000_000
#: a level this close above the top of a jump of the CDF still belongs to the jump, so mapping
#: a value to its CDF and back (PIT encoding) returns the value despite float rounding (the
#: normal CDF and its inverse are a few 1e-16 apart)
_PPF_SLACK = 1e-14
#: two ways of evaluating the CDF of a mixed marginal (the quantile table's closed form and the
#: sum over levels) agree to well within this; a comparison closer than this is settled by the
#: second, so the table and the bisection return the same quantile. Smaller than _PPF_SLACK.
_CDF_NOISE = 4e-15
_SLAB_KINDS = frozenset({"empirical", "summary"})


class _Lattice:
    """The points ``k * step`` with ``step = g * 10^-decimals`` (``g`` a positive integer)."""

    def __init__(self, step: float, decimals: int) -> None:
        self.decimals = int(decimals)
        self.scale = 10.0 ** self.decimals
        self.g = max(int(round(float(step) * self.scale)), 1)
        self.step = self.g / self.scale

    def _coord(self, x: np.ndarray) -> np.ndarray:
        t = np.asarray(x, dtype=np.float64) * self.scale / self.g
        return np.clip(np.nan_to_num(t, nan=0.0, posinf=_INDEX_LIMIT, neginf=-_INDEX_LIMIT),
                       -_INDEX_LIMIT, _INDEX_LIMIT)

    def floor(self, x: np.ndarray) -> np.ndarray:
        """Index of the largest lattice point ``<= x``."""
        return np.floor(self._coord(x) + _LATTICE_EPS).astype(np.int64)

    def ceil(self, x: np.ndarray) -> np.ndarray:
        """Index of the smallest lattice point ``>= x``."""
        return np.ceil(self._coord(x) - _LATTICE_EPS).astype(np.int64)

    def nearest(self, x: np.ndarray) -> np.ndarray:
        return np.rint(self._coord(x)).astype(np.int64)

    def value(self, k: np.ndarray) -> np.ndarray:
        v = np.asarray(k, dtype=np.float64) * self.g
        return v if self.decimals == 0 else np.round(v / self.scale, self.decimals)


def _decimals_of(vals: np.ndarray, counts: np.ndarray | None = None,
                 few_rows: int = 0) -> int | None:
    """Fewest decimal places ``d <= LATTICE_MAX_DECIMALS`` at which every value is a multiple of
    ``10^-d``, apart from at most ``few_rows`` rows (``counts`` per value; ADR-0031: fewer rows
    than the policy's minimum off a lattice do not decide it); ``None`` when there is no such
    ``d`` (a continuous column)."""
    v = vals
    c = np.ones(v.size, dtype=np.int64) if counts is None else np.asarray(counts)
    if v.size > 20_000:
        pick = np.linspace(0, v.size - 1, 20_000).round().astype(np.int64)
        v, c = v[pick], c[pick]
    for d in range(LATTICE_MAX_DECIMALS + 1):
        s = v * (10.0 ** d)
        off = np.abs(s - np.rint(s)) > 1e-6 + 1e-12 * np.abs(s)
        if int(c[off].sum()) <= few_rows:
            return d
    return None


def lattice_voters(a: np.ndarray, policy: DisclosurePolicySpec,
                   support: Support | None = None) -> np.ndarray:
    """The values that decide a column's lattice properties (decimals, step, rounding levels;
    ADR-0031): under a minimum ``m`` above 1 those from the ``m``-th lowest to the ``m``-th
    highest in sorted order, so the ``m - 1`` most extreme on each side, whose values enter by
    rank only, abstain (fewer than ``2 m - 1`` values: the middle one). Under a minimum of 1,
    all values. With a ``support`` that counts privacy units, the values beyond the range the
    minimum of units reach (``Support.rank_only``) abstain as well (ADR-0029)."""
    m = count_minimum(policy)
    v = np.asarray(a, dtype=np.float64)
    if m > 1 and v.size and support is not None and support.counts_units:
        within = support.rank_only(v)
        inside = lattice_voters(v, policy)
        inside = inside[(inside >= within.min()) & (inside <= within.max())]
        return inside if inside.size else within[:1]
    if m <= 1 or v.size == 0:
        return v
    srt = np.sort(v)
    if srt.size < 2 * m - 1:
        mid = (srt.size - 1) // 2
        return srt[mid:mid + 1]
    return srt[m - 1:srt.size - m + 1]


def _divisors(h: int) -> np.ndarray:
    """The divisors of the positive integer ``h`` (at most ``LATTICE_MAX_INDEX``), falling."""
    t = np.arange(1, math.isqrt(h) + 1, dtype=np.int64)
    low = t[h % t == 0]
    return np.unique(np.concatenate([low, h // low]))[::-1]


def _smallest_prime_factor(s: int) -> int:
    """The smallest prime factor of the integer ``s >= 2``."""
    if s % 2 == 0:
        return 2
    f = 3
    while f * f <= s:
        if s % f == 0:
            return f
        f += 2
    return s


@functools.cache
def coarse_step_support(minimum: int, p: int) -> int:
    """Non-zero voters a step coarser than the decimal unit needs on it (ADR-0031), when its
    smallest prime factor in units of the decimal unit is ``p``: at least ``minimum`` and the
    fewest ``on`` with ``P(Binomial(on + minimum - 1, 1 - 1/p) <= minimum - 1)`` below
    ``SPIKE_MAX_PVALUE``. The least favourable alternative is a lattice of the step over ``p``,
    on which one value in ``p`` falls on the step by chance: with the ``minimum - 1`` rows the
    rule lets be off it, ``on`` rows on it are then no coincidence. About ``3 m`` for ``p = 2``
    (29 under ``standard``, 45 under ``strict``), about ``m`` for 5 and above."""
    from ectype.profiling.univariate import SPIKE_MAX_PVALUE

    m = max(int(minimum), 1)
    on = m
    while float(stats.binom.cdf(m - 1, on + m - 1, 1.0 - 1.0 / p)) >= SPIKE_MAX_PVALUE:
        on += 1
    return on


def _largest_step(kk: np.ndarray, cc: np.ndarray, allowed: int,
                  support: Callable[[int], int]) -> int:
    """The largest positive integer ``s`` such that at most ``allowed`` of the rows (``cc``
    rows hold each distinct non-zero lattice index ``kk``) are off it and, for ``s > 1``, at
    least ``support(s)`` are on it (ADR-0031: under a minimum above 1 no single row has a veto).

    Exact, on the integer indices. The distinct values in order of falling row count (then
    rising value) are taken until their rows exceed ``allowed``: a step that qualifies has at
    most ``allowed`` rows off it, so it divides one of these anchors ``v``. It also divides
    ``gcd(v, w)`` for every value ``w`` whose group of rows with that same ``gcd(v, w)`` exceeds
    ``allowed`` (those rows are all on it or all off it), so the candidates for ``v`` are the
    divisors of ``h``, the greatest common divisor of ``v`` and of those groups. Each candidate
    is tested by its rows on and off; the largest over the anchors is verified once more by
    counting the rows off it directly. Cost: one ``gcd`` over the distinct values per anchor
    (at most ``allowed + 1`` anchors) and a test of the divisors of ``h`` (at most a few
    thousand below ``LATTICE_MAX_INDEX``) against the distinct gcds."""
    if kk.size == 0 or allowed < 0:
        return 1
    total = int(cc.sum())
    order = np.lexsort((kk, -cc))
    upto = int(np.searchsorted(np.cumsum(cc[order]), allowed, side="right")) + 1
    best = 1
    for v in kk[order[:upto]].tolist():
        if v <= best:
            continue
        gv = np.gcd(kk, np.int64(v))
        dv, inv = np.unique(gv, return_inverse=True)
        rv = np.bincount(inv.ravel(), weights=cc).astype(np.int64)
        h = math.gcd(v, *dv[rv > allowed].tolist())
        cand = _divisors(h)
        cand = cand[cand > best]
        for start in range(0, cand.size, 256):
            c = cand[start:start + 256]
            on = ((dv[None, :] % c[:, None]) == 0).astype(np.int64) @ rv
            ok = [j for j in np.flatnonzero(total - on <= allowed).tolist()
                  if on[j] >= support(int(c[j]))]
            if ok:
                best = int(c[ok[0]])
                break
    if best > 1:
        on = kk % best == 0
        if int(cc[~on].sum()) > allowed or int(cc[on].sum()) < support(best):
            return 1           # never reached: every adopted step is verified by its rows
    return best


def detect_granularity(x: np.ndarray, *, min_support: int = 1,
                       coarse_min_rows: int = 0, coarse_minimum: int = 0) -> tuple[float, int]:
    """Granularity of a column: ``(step, decimals)`` with ``step`` the greatest
    ``g * 10^-decimals`` such that (nearly) all values are multiples of it, e.g. ``(1.0, 0)``
    for integers, ``(100.0, 0)`` for amounts in hundreds, ``(0.01, 2)`` for prices in cents and
    ``(0.25, 2)`` for quarters. ``(0.0, 0)`` when the values are on no decimal lattice of at
    most ``LATTICE_MAX_DECIMALS`` places (or are too large for exact lattice arithmetic).

    "Nearly all": fewer than ``min_support`` rows, and at most ``GRANULARITY_MAX_EXCEPTIONS``
    of the non-zero rows, may be off the step; those rows cannot be told apart from a rare
    category and are rounded onto it. Under a ``min_support`` above 1 the step is the largest
    whole multiple of the decimal unit with fewer than ``min_support`` rows off it
    (:func:`_largest_step`; ADR-0031: no single row has a veto). Otherwise it is the largest
    that qualifies among the exact
    greatest common divisor of the values and the round numbers ``{1, 2, 5, 25} x 10^e``
    (times one or times that divisor). A step coarser than the decimal unit needs
    ``GRANULARITY_MIN_DISTINCT`` distinct non-zero values, so a handful of values that happen
    to share a divisor do not define a lattice. With ``coarse_min_rows``, a step coarser than
    the decimal unit also needs that many non-zero rows on it (zeros are on every step); with
    ``coarse_minimum`` (a minimum above 1) also :func:`coarse_step_support` of that minimum
    and of the step's smallest prime factor.
    """
    a = _clean(x)
    vals, counts = np.unique(a, return_counts=True)
    d = _decimals_of(vals, counts, max(int(min_support) - 1, 0))
    if d is None:
        return 0.0, 0
    scale = 10.0 ** d
    if float(np.max(np.abs(vals))) * scale > LATTICE_MAX_INDEX:
        return 0.0, 0
    k = np.abs(np.rint(vals * scale).astype(np.int64))
    nz = k != 0
    if int(nz.sum()) < GRANULARITY_MIN_DISTINCT:
        return 1.0 / scale, d
    kk, cc = k[nz], counts[nz]
    if int(min_support) > 1:
        # with a minimum above 1, fewer rows than it decide nothing (ADR-0031): the allowance
        # is the minimum less one, whatever share of the rows that is, for every step; a row
        # off the decimal unit is off every step
        sv = scale * vals
        on_unit = np.abs(sv - np.rint(sv)) <= 1e-6 + 1e-12 * np.abs(sv)
        use = nz & on_unit
        def support(c: int) -> int:
            if int(coarse_minimum) <= 1:
                return int(coarse_min_rows)
            return max(int(coarse_min_rows),
                       coarse_step_support(int(coarse_minimum), _smallest_prime_factor(c)))

        best = _largest_step(k[use], counts[use], int(min_support) - 1
                             - int(counts[~on_unit].sum()), support)
        return best / scale, d
    allowed = min(int(min_support) - 1, int(GRANULARITY_MAX_EXCEPTIONS * int(cc.sum())))
    g0 = math.gcd(*kk.tolist())
    top = int(kk.max())
    cands = {g0}
    for base in {1, g0}:
        for mant in (1, 2, 5, 25):
            s = base * mant
            while s <= top:
                cands.add(s)
                s *= 10
    def backed(s: int) -> bool:
        return s == 1 or int(cc[kk % s == 0].sum()) >= int(coarse_min_rows)

    best = g0 if backed(g0) else 1
    for s in sorted(cands):
        if s > best and int(cc[kk % s != 0].sum()) <= allowed and backed(s):
            best = s
    return best / scale, d


def _unit_granularity(a: np.ndarray, voters: np.ndarray, support: Support,
                      bounded: int) -> tuple[float, int]:
    """:func:`detect_granularity` of ``voters`` (values of ``a``, whose rows ``support`` counts
    in privacy units): the step may leave off it any number of rows that fewer than the minimum
    of units hold, and none that more hold. ``bounded``: the bounded minimum, the most rows
    fewer than the minimum of units can hold, plus one; the allowance falls from there until
    the rows off the step found are those of few units (ADR-0029)."""
    low, high = float(np.min(voters)), float(np.max(voters))
    allowed = int(bounded) - 1
    while True:
        step, decimals = detect_granularity(
            voters, min_support=allowed + 1, coarse_minimum=int(bounded))
        if step <= 0:
            return step, decimals
        s = a / step
        off = (a >= low) & (a <= high) & (np.abs(s - np.rint(s)) > 1e-6 + 1e-12 * np.abs(s))
        if support.few(off) or allowed <= 0:
            return step, decimals
        allowed = min(allowed, int(np.count_nonzero(off))) - 1


def _smooth_baseline(idx: np.ndarray, counts: np.ndarray, k_min: int) -> np.ndarray:
    """Count each well-supported lattice value would have if the column were locally smooth:
    the median count of its ``ATOM_WINDOW`` lattice neighbours on each side (lattice points the
    data never takes count 0), but at least the mean count per lattice point of the rare
    values (below ``k_min`` rows) within ``ATOM_WIDE_WINDOW`` steps, which keeps the baseline
    positive on a sparse lattice. Zero for values with fewer than ``k_min`` rows."""
    out = np.zeros(idx.size, dtype=np.float64)
    pos = np.flatnonzero(counts >= k_min)
    if pos.size == 0:
        return out
    w = ATOM_WINDOW
    offs = np.concatenate([np.arange(-w, 0), np.arange(1, w + 1)])
    rare = np.concatenate([[0], np.cumsum(np.where(counts < k_min, counts, 0))])
    for start in range(0, pos.size, _ATOM_CHUNK):
        p = pos[start:start + _ATOM_CHUNK]
        nb = p[:, None] + offs[None, :]
        nbc = np.clip(nb, 0, idx.size - 1)
        near = (nb >= 0) & (nb < idx.size) & (np.abs(idx[nbc] - idx[p][:, None]) <= w)
        med = np.median(np.where(near, counts[nbc], 0), axis=1)
        lo = np.searchsorted(idx, idx[p] - ATOM_WIDE_WINDOW, side="left")
        hi = np.searchsorted(idx, idx[p] + ATOM_WIDE_WINDOW, side="right")
        out[p] = np.maximum(med, (rare[hi] - rare[lo]) / (2.0 * ATOM_WIDE_WINDOW))
    return out


def point_masses(idx: np.ndarray | None, counts: np.ndarray,
                 min_support: int, ranked: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    """``(is_point_mass, baseline)`` for the distinct values of a column, given as sorted
    lattice indices ``idx`` (``None`` for values on no lattice) held by ``counts`` rows each.

    A point mass is a value with real mass of its own, a zero or a heaped round number: it is
    held by at least ``max(min_support, ATOM_MIN_COUNT)`` rows, by at least that many more than
    its smooth ``baseline`` (``_smooth_baseline``; 0 without a lattice, where every tie is
    mass a continuous distribution cannot have), and its count is in the upper ``ATOM_ALPHA``
    tail of a Poisson distribution with that baseline. A value of a smooth count distribution
    is not a point mass however many rows hold it.

    ``ranked``: the lattice indices of the column's rows by rank only (``rank_only``, ADR-0031).
    The baseline is then read from them: the counts of a value's neighbours, and the density
    of the rare values around it, see the ``m - 1`` most extreme rows on each side at the
    ``m``-th value, not where they are (a far value and its tail control give the same
    baseline). A value beyond the ``m``-th has fewer than ``m`` rows and no baseline.
    """
    k_min = max(int(min_support), ATOM_MIN_COUNT)
    counts = np.asarray(counts)
    if idx is None:
        base = np.zeros(counts.size, dtype=np.float64)
    elif ranked is None:
        base = _smooth_baseline(np.asarray(idx), counts, k_min)
    else:
        ri, rc = np.unique(np.asarray(ranked), return_counts=True)
        rb = _smooth_baseline(ri, rc, k_min)
        at = np.clip(np.searchsorted(ri, np.asarray(idx)), 0, ri.size - 1)
        base = np.where(ri[at] == np.asarray(idx), rb[at], 0.0)
    is_mass = (counts >= k_min) & (counts - base >= k_min) \
        & (stats.poisson.sf(counts - 1, base) <= ATOM_ALPHA)
    return is_mass, base


def _nice_levels(g: int, top_index: int) -> np.ndarray:
    """Rounding levels as whole multiples of the lattice step ``g`` (in decimal units): the
    step itself, then every round number ``{1, 5} x 10^e`` that is a larger whole multiple of
    it, up to ``top_index`` steps. Each level divides the next."""
    out = [1]
    s = 1
    while s <= g * max(top_index, 1):
        for mant in (1, 5):
            v = mant * s
            if v > g and v % g == 0 and v // g <= top_index:
                out.append(v // g)
        s *= 10
    return np.asarray(sorted(set(out)), dtype=np.int64)


def _band_layout(band_start: float, n_bands: int) -> tuple[np.ndarray, np.ndarray]:
    """``(cuts, band_of)``: the points ``+-band_start * 10^b`` that cut the real line into
    ``2 n_bands - 1`` intervals, and the magnitude band of each interval."""
    if n_bands <= 1 or band_start <= 0:
        return np.zeros(0, dtype=np.float64), np.zeros(1, dtype=np.int64)
    pos = band_start * 10.0 ** np.arange(n_bands - 1, dtype=np.float64)
    band_of = np.concatenate([np.arange(n_bands - 1, 0, -1), [0], np.arange(1, n_bands)])
    return np.concatenate([-pos[::-1], pos]), band_of.astype(np.int64)


def _atom_cell_shares(lat: _Lattice, slab: MarginalModel, atom_idx: np.ndarray,
                      mults: np.ndarray, band_start: float, n_bands: int) -> np.ndarray:
    """``shares[b, j]``: share of the slab's mass in magnitude band ``b`` that lies in a
    level-``j`` rounding cell centred on an atom (``mults[j]`` lattice steps wide)."""
    out = np.zeros((n_bands, mults.size), dtype=np.float64)
    if atom_idx.size == 0:
        return out
    cuts, band_of = _band_layout(band_start, n_bands)
    s_cut = np.asarray(slab.cdf(cuts), dtype=np.float64) if cuts.size else np.zeros(0)
    s_lo, s_hi = np.concatenate([[0.0], s_cut]), np.concatenate([s_cut, [1.0]])
    mass = np.zeros(n_bands, dtype=np.float64)
    np.add.at(mass, band_of, np.clip(s_hi - s_lo, 0.0, None))
    centre = atom_idx.astype(np.float64) * lat.step
    for j, m in enumerate(mults.tolist()):
        on = centre[atom_idx % m == 0]
        if on.size == 0:
            continue
        half = 0.5 * m * lat.step
        a = np.asarray(slab.cdf(on - half), dtype=np.float64)
        b = np.asarray(slab.cdf(on + half), dtype=np.float64)
        for i in range(band_of.size):                 # the part of each cell in interval i
            part = np.minimum(b, s_hi[i]) - np.maximum(a, s_lo[i])
            out[band_of[i], j] += float(np.clip(part, 0.0, None).sum())
    return np.clip(np.where(mass[:, None] > 0, out / np.where(mass > 0, mass, 1.0)[:, None],
                            0.0), 0.0, 1.0)


def _em_levels(idx: np.ndarray, counts: np.ndarray, mults: np.ndarray, hidden: np.ndarray,
               min_rows: int) -> np.ndarray:
    """Maximum-likelihood weights of the rounding levels ``mults`` for the lattice values
    ``idx`` (with ``counts`` rows each) of one magnitude band; the values are those that are
    not atoms.

    Under a locally smooth slab a draw rounded at level ``m`` lands on a multiple of ``m`` with
    ``m`` times the mass of one base cell, so the likelihood of a value depends only on which
    levels divide it. ``hidden[j]`` is the share of level ``j``'s cells that are atoms: a
    coarse level spreads its draws over its other multiples only (each gets ``1 / (1 -
    hidden)`` times more), while the base level's draws on an atom are part of that atom's rows
    and so missing from ``idx`` (EM for a truncated component). Levels are removed backwards:
    first those the data attribute fewer than ``min_rows`` rows to (the support rule; this can
    remove the finest level, whose few rows are then rounded), then those whose
    likelihood-ratio statistic is below ``LEVEL_CHI2``.
    """
    weights = np.zeros(mults.size, dtype=np.float64)
    divides = idx[:, None] % mults[None, :] == 0
    pats, inv = np.unique(divides, axis=0, return_inverse=True)
    n_pat = np.bincount(np.ravel(inv), weights=counts, minlength=pats.shape[0])
    base = mults == 1
    spread = np.where(base, 1.0, 1.0 / (1.0 - np.clip(hidden, 0.0, LEVEL_MAX_CENSORED)))
    like = pats * (mults * spread)[None, :]
    censored = np.where(base, np.clip(hidden, 0.0, LEVEL_MAX_CENSORED), 0.0)

    def run(mask: np.ndarray, start: np.ndarray | None = None
            ) -> tuple[np.ndarray, float, np.ndarray]:
        cols = np.flatnonzero(mask)
        c, q = like[:, cols], censored[cols]
        ok = c.sum(axis=1) > 0
        c, npk = c[ok], n_pat[ok]
        total = float(npk.sum())
        pi = np.full(cols.size, 1.0 / cols.size)
        if total <= 0:
            return pi, 0.0, np.zeros(cols.size)
        if start is not None and float(start[cols].sum()) > 0:
            pi = np.maximum(start[cols], 1e-9)
            pi = pi / pi.sum()
        scaled = (npk[:, None] * c).T / total
        for it in range(400):
            new = pi * (scaled @ (1.0 / (c @ pi))) * (1.0 - float(q @ pi)) + pi * q
            new = new / new.sum()
            done = it % 4 == 3 and float(np.max(np.abs(new - pi))) < 1e-9
            pi = new
            if done:
                break
        mix = c @ pi
        ll = float(npk @ np.log(mix)) - total * math.log(1.0 - float(q @ pi))
        return pi, ll, total * pi * (scaled @ (1.0 / mix))

    def full(pi: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = np.zeros(mults.size, dtype=np.float64)
        out[np.flatnonzero(mask)] = pi
        return out

    keep = np.ones(mults.size, dtype=bool)
    pi, ll, obs = run(keep)
    while int(keep.sum()) > 1:
        cols = np.flatnonzero(keep)
        weak = np.flatnonzero(obs < min_rows)
        if weak.size:
            drop = int(cols[weak[np.argmin(obs[weak])]])
        else:
            stat, drop = math.inf, -1
            for c in cols[1:]:                       # the finest kept level is never tested
                trial = keep.copy()
                trial[c] = False
                s = 2.0 * (ll - run(trial, full(pi, keep))[1])
                if s < stat:
                    stat, drop = s, int(c)
            if stat >= LEVEL_CHI2:
                break
        start = full(pi, keep)
        keep[drop] = False
        pi, ll, obs = run(keep, start)
    weights[np.flatnonzero(keep)] = pi
    return weights


def _fit_levels(lat: _Lattice, slab: MarginalModel, idx: np.ndarray, counts: np.ndarray,
                is_atom: np.ndarray, min_rows: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Rounding levels of the slab: ``(multipliers, weights, band_start)``.

    ``weights[b, j]`` is the probability that a slab draw in magnitude band ``b`` is rounded to
    ``multipliers[j]`` lattice steps. Band 0 is ``|x| < band_start`` and band ``b >= 1`` the
    decade ``[band_start * 10^(b-1), band_start * 10^b)``; the last stored band also covers
    everything above it. A level is eligible in a band when it is no larger than the band's
    lower edge (rounding keeps at least one significant digit, and never creates a zero), so
    band 0 always uses the lattice step, and when not all of its cells there are atoms. A band
    is fitted on its rows that are not atoms (``_em_levels``); with fewer than
    ``LEVEL_BAND_MIN_ROWS`` of those, on all its rows; with fewer than that in all it inherits
    the nearest fitted band below.
    """
    e_g = len(str(lat.g)) - 1
    band_start = 10.0 ** (e_g + 1 - lat.decimals)
    top = int(np.max(np.abs(idx))) if idx.size else 0
    mults = _nice_levels(lat.g, top)
    if mults.size == 1:
        return mults, np.ones((1, 1), dtype=np.float64), band_start
    units = np.abs(idx).astype(np.float64) * lat.g
    edges = 10.0 ** (e_g + 1 + np.arange(LEVEL_MAX_BANDS - 1, dtype=np.float64))
    band = np.searchsorted(edges, units, side="right")
    n_bands = int(np.max(band)) + 1
    hidden = _atom_cell_shares(lat, slab, idx[is_atom], mults, band_start, n_bands)
    probs = np.zeros((n_bands, mults.size), dtype=np.float64)
    probs[:, 0] = 1.0
    fitted = np.zeros(n_bands, dtype=bool)
    level_units = mults.astype(np.float64) * lat.g
    for b in range(1, n_bands):
        elig = (level_units <= edges[b - 1] * (1.0 + 1e-12)) \
            & ((mults == 1) | (hidden[b] <= LEVEL_MAX_CENSORED))
        if int(elig.sum()) < 2:
            continue
        in_b = band == b
        free = in_b & ~is_atom
        if int(counts[free].sum()) >= LEVEL_BAND_MIN_ROWS:
            rows, hid = free, hidden[b, elig]
        elif int(counts[in_b].sum()) >= LEVEL_BAND_MIN_ROWS:
            rows, hid = in_b, np.zeros(int(elig.sum()), dtype=np.float64)
        else:
            continue
        probs[b, elig] = _em_levels(idx[rows], counts[rows], mults[elig], hid, min_rows)
        probs[b, ~elig] = 0.0
        fitted[b] = True
    last = 0
    for b in range(1, n_bands):
        if fitted[b]:
            last = b
        else:
            probs[b] = probs[last]
    probs = probs[:last + 1]                          # bands above inherit the last fitted one
    active = probs.sum(axis=0) > 0
    mults, probs = mults[active], probs[:, active]
    if np.all(probs == probs[0]):
        probs = probs[:1]
    return mults, probs, band_start


def _fit_slab_on_column(a: np.ndarray, vals: np.ndarray, rows: np.ndarray, counts: np.ndarray,
                        lat: _Lattice | None, column: ColumnSchema | None,
                        pol: DisclosurePolicySpec, rng: np.random.Generator | None,
                        support: Support | None = None, inv: np.ndarray | None = None,
                        held: np.ndarray | None = None) -> MarginalModel:
    """:func:`_fit_slab` with the column's stored bounds judged on the column's values ``a``
    (:func:`bound_holds`), not on the slab's rows: an atom at a bound keeps only the rows a
    smooth baseline puts there in the slab, so the heap that makes the bound hard (ADR-0031)
    is not among them. A verdict already set (a selection split's) is kept. With a ``support``
    that counts units (aligned with ``a``; ``inv``: each row's position in ``vals``) the range
    and the verdict count units, and the slab gets the support of its own rows (ADR-0029)."""
    # the column's rank-only range (ADR-0031): a slab of few rows is summarised by magnitudes
    # within it, so the m - 1 most extreme rows of the column, not of the slab, count by rank;
    # read on the column's values as the slab holds them (``vals``, on the lattice where there
    # is one), so that a row off the step at the m-th value, which the lattice puts on the
    # step, does not move the range (the no-veto plant of the lattice)
    slab_support = None
    if support is not None and support.counts_units and inv is not None:
        ranked = support.rank_only(vals[inv])
        slab_support = _slab_support(support, inv, counts, rows)
    else:
        support = None
        ranked = rank_only(np.repeat(vals, counts), pol)
    within = (float(ranked.min()), float(ranked.max())) if ranked.size else None
    if column is None or BOUND_VERDICT.get() is not None:
        return _fit_slab(vals, rows, counts, lat, column, pol, rng, within,
                         slab_support, held)
    told = (column.min_value is not None
            and bound_holds(a, column, upper=False, policy=pol, support=support),
            column.max_value is not None
            and bound_holds(a, column, upper=True, policy=pol, support=support))
    token = BOUND_VERDICT.set(told)
    try:
        return _fit_slab(vals, rows, counts, lat, column, pol, rng, within,
                         slab_support, held)
    finally:
        BOUND_VERDICT.reset(token)


def _slab_support(support: Support, inv: np.ndarray, counts: np.ndarray,
                  rows: np.ndarray) -> Support:
    """The support aligned with the slab's data, ``np.repeat(vals, rows)``: for each value, the
    units of the first ``rows`` of the rows that hold it (all of them for a value that is not
    an atom; as many as the slab keeps for an atom)."""
    order = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    g = inv[order]
    rank = np.arange(order.size) - starts[g]
    return support.take(order[rank < np.asarray(rows)[g]])


def _fit_slab(vals: np.ndarray, rows: np.ndarray, counts: np.ndarray, lat: _Lattice | None,
              column: ColumnSchema | None, pol: DisclosurePolicySpec,
              rng: np.random.Generator | None,
              within: tuple[float, float] | None = None, support: Support | None = None,
              held: np.ndarray | None = None) -> MarginalModel:
    """The slab for the sorted values ``vals``, of which ``rows`` rows each are left to it
    (``counts`` rows hold each value in all).

    On a lattice the slab is the distribution of the value *before* rounding, so its quantile
    grid is that of the rows spread evenly over their rounding cells (uniform dequantisation):
    the ``i``-th of the ``r`` rows of a value ``v`` sits at ``v + step ((i + 1/2) / r - 1/2)``.
    The slab's mass in a cell is then the share of the rows on its value wherever the grid
    resolves the cell, and the grid error is spread within a cell, not across values. Fitted
    to the recorded values themselves, a grid of 1% steps places each cell edge half-way
    between two grid levels, and so puts up to 0.5% of the rows on the wrong side of it. A
    value held by one row stays where it is, so where the values are sparse the grid is the
    one the plain quantile model would store.

    The slab's tails then start inside a cell, so they need the bounds the recorded values
    used to give them: the smallest and the largest value bound the slab when at least
    ``max(min_category_support, ATOM_MIN_COUNT)`` rows hold them (a well-supported extreme is
    a floor or a cap, not the thin end of a tail, and may be stored like a category).
    """
    data = np.repeat(vals, rows)
    # (with privacy units, ``support`` is aligned with ``data`` and ``held`` says which values
    # the minimum of units hold, ADR-0029)
    counted = counted_rows(data.size, pol)
    coarse = (support.needs_coarse_summary(data, rows=counted) if support is not None
              else needs_coarse_summary(counted, pol))
    if lat is None or coarse:
        if within is not None and coarse:
            # a coarse summary of the slab's rows reads magnitudes: those of the column's
            # m - 1 most extreme rows at its m-th values (``within``, the column's rank-only
            # range), as the summary of the whole column would (ADR-0031); whether an end
            # of the slab is a heap is read on its rows' own values, before the clip
            sides = _rank_only_open_sides(data, pol, support)
            data = np.clip(data, within[0], within[1])
            return SummaryMarginal.fit(data, column=column, policy=pol, rng=rng, sides=sides,
                                       support=support)
        return EmpiricalMarginal.fit(data, column=column, policy=pol, rng=rng, support=support)
    ends_ok = (np.ones(vals.size, dtype=bool) if held is None
               else np.asarray(held, dtype=bool))
    held = rows > 0
    # float64 throughout: np.bincount with weights returns float64 (numpy 2.4's stub says intp)
    r: np.ndarray
    v, r = vals[held], rows[held].astype(np.float64)
    if within is not None:
        # the spread rows by rank only (ADR-0031): the rows beyond the column's m-th values sit
        # with the m-th value's rows in its cell, so that far rows, rows just beyond and rows
        # tied with the m-th value spread alike (the count on the raw m-th value is not read)
        v, inv = np.unique(np.clip(v, within[0], within[1]), return_inverse=True)
        r = np.bincount(inv, weights=r, minlength=v.size)
    cum = np.cumsum(r)
    step, last = lat.step, float(cum[-1]) - 1.0
    k_min = max(int(pol.min_category_support), ATOM_MIN_COUNT)

    def point(rank: np.ndarray) -> np.ndarray:
        """The spread row of the given 0-based rank."""
        j = np.minimum(np.searchsorted(cum, rank, side="right"), v.size - 1)
        return v[j] + step * ((rank - (cum[j] - r[j]) + 0.5) / r[j] - 0.5)

    def spread_quantiles(levels: np.ndarray) -> np.ndarray:
        """``np.quantile(spread rows, levels)`` without laying the rows out."""
        h = np.asarray(levels, dtype=np.float64) * last
        lo = np.floor(h)
        a, b = point(lo), point(np.minimum(lo + 1.0, last))
        return a + (h - lo) * (b - a)

    return EmpiricalMarginal._fit_grid(
        data, column, pol, quantiles=spread_quantiles, pad=0.5 * step,
        floor=float(vals[0]) if counts[0] >= k_min and ends_ok[0] else -math.inf,
        cap=float(vals[-1]) if counts[-1] >= k_min and ends_ok[-1] else math.inf,
        support=support)


@MARGINALS.register()
class MixedMarginal(MarginalModel):
    """Spike-and-slab marginal (ADR-0007): point masses over a rounded continuous slab.

    With probability ``atom_probs[i]`` the value is the atom ``atoms[i]``. Otherwise a value
    ``Y`` is drawn from the continuous ``slab`` (the policy-limited ``empirical`` quantile
    model with parametric tails, or its small-table ``summary``) and, when the column has a
    ``granularity``, rounded to a multiple of one of the ``level_steps``. The level is drawn
    with the probabilities ``level_probs[b]`` of the magnitude band ``b`` that ``Y`` lies in
    (``_fit_levels``). A column whose values all share one step has a single level, the
    granularity itself; a column with mixed granularity (most amounts in thousands, some not)
    has several. A level coarser than the granularity only produces values that are not
    atoms: within its band its draws are spread over its other multiples (a draw that would
    land on an atom is redrawn), so the atoms and the coarse levels never compete for the same
    mass. Draws at the granularity itself do land on atoms: the slab runs under the spikes,
    and an atom stores only the mass above it.

    The output is therefore discrete on the lattice of the granularity, and ``cdf`` /
    ``cdf_left`` / ``ppf`` / ``logpdf`` are exact for it. Rounding ``Y`` to a multiple of ``L``
    gives a value ``<= x`` exactly when ``Y <= (floor(x / L) + 1/2) L``, so

        ``F(x) = sum_{a <= x} p_a + w [sum_j G_j((floor(x / L_j) + 1/2) L_j) - R(x)] / T``

    with ``G_j(t) = int_{y <= t} q_j(band(y)) dS(y)``, ``q_j`` the level weights (those of a
    coarse level divided by the share of its cells that are not atoms), ``R(x)`` the mass of
    the coarse cells of the atoms ``<= x`` and ``T`` the total (1 up to rounding). ``ppf`` is
    the generalised inverse: between two consecutive points where an atom sits or a coarse
    level jumps only the finest level moves, which gives a closed form (``_table``); bisection
    on ``F`` is the fallback. Without a granularity (``granularity == 0``: more than
    ``LATTICE_MAX_DECIMALS`` decimals) the slab is not rounded and
    ``F(x) = sum_{a <= x} p_a + w S(x)``.

    Disclosure: an atom is a value held by at least ``max(min_category_support,
    ATOM_MIN_COUNT)`` rows whose stored mass (its rows beyond what the slab puts there) is
    itself at least that many rows (the category rule); the slab obeys the
    quantile-resolution and tail-clip rules of ``EmpiricalMarginal`` (on a lattice its grid
    is that of the rows spread over their rounding cells, and an extreme value bounds it only
    when that many rows hold it: ``_fit_slab``); every level weight is a share of at least
    ``min_category_support`` rows of a band of at least ``LEVEL_BAND_MIN_ROWS``. Values below
    the support threshold are never stored: they are represented by the slab.
    """

    kind = "mixed"

    def __init__(self, slab: MarginalModel | None, slab_weight: float,
                 atoms: np.ndarray | None = None, atom_probs: np.ndarray | None = None, *,
                 granularity: float = 0.0, decimals: int = 0,
                 level_steps: np.ndarray | None = None,
                 level_probs: np.ndarray | None = None, band_start: float = 0.0) -> None:
        a = np.asarray([] if atoms is None else atoms, dtype=np.float64).ravel()
        p = np.asarray([] if atom_probs is None else atom_probs, dtype=np.float64).ravel()
        if a.size != p.size:
            raise ValueError("mixed: atoms and atom_probs must have the same length")
        order = np.argsort(a, kind="stable")
        self.atoms = a[order]
        self.atom_probs = np.clip(p[order], 0.0, None)
        self.slab = slab
        self.slab_weight = max(float(slab_weight), 0.0) if slab is not None else 0.0
        total = self.slab_weight + float(self.atom_probs.sum())
        if not (math.isfinite(total) and total > 0):
            raise ValueError("mixed: the atoms and the slab carry no mass")
        self._w = self.slab_weight / total
        self._cum = np.concatenate([[0.0], np.cumsum(self.atom_probs / total)])
        if self._w <= 0:
            self._cum[-1] = 1.0
        self.granularity = float(granularity) if granularity and granularity > 0 else 0.0
        self.decimals = int(decimals) if self.granularity > 0 else 0
        self._lat = _Lattice(self.granularity, self.decimals) if self.granularity > 0 else None
        self.discrete = self._lat is not None
        self.band_start = float(band_start)
        self._tab: tuple[np.ndarray, ...] | None = None    # quantile table, built on first use
        self._tab_built = False
        if self._lat is None:
            self.level_steps = np.zeros(0, dtype=np.float64)
            self.level_probs = np.zeros((0, 0), dtype=np.float64)
        else:
            self.granularity = self._lat.step
            self._atom_idx = self._lat.nearest(self.atoms)
            self._setup_levels(level_steps, level_probs)
        if self.slab is not None and self.atoms.size:
            hi = np.asarray(self.slab.cdf(self.atoms), dtype=np.float64)
            lo = np.minimum(np.asarray(self.slab.cdf_left(self.atoms), dtype=np.float64), hi)
            self._fc_hi = np.maximum.accumulate(self._w * hi + self._cum[1:])
            self._fc_lo = self._w * lo + self._cum[:-1]

    def _setup_levels(self, level_steps: np.ndarray | None,
                      level_probs: np.ndarray | None) -> None:
        lat = self._lat
        assert lat is not None
        if level_steps is None or np.size(level_steps) == 0:
            steps = np.array([lat.step])
            probs = np.ones((1, 1), dtype=np.float64)
        else:
            steps = np.asarray(level_steps, dtype=np.float64).ravel()
            probs = np.clip(np.atleast_2d(np.asarray(level_probs, dtype=np.float64)), 0.0, None)
            if probs.shape[1] != steps.size or probs.shape[0] < 1:
                raise ValueError("mixed: level_probs must have one column per level step")
        mults = np.maximum(np.rint(steps / lat.step), 1.0).astype(np.int64)
        if np.any(np.diff(mults) <= 0):
            raise ValueError("mixed: level steps must be increasing multiples of the "
                             "granularity")
        if self.band_start <= 0 or self.slab is None:
            probs = probs[:1]
        self.level_steps = mults.astype(np.float64) * lat.step
        self.level_probs = probs                      # as stored; rows are normalised below
        sums = probs.sum(axis=1, keepdims=True)
        first = np.zeros_like(probs)
        first[:, 0] = 1.0
        probs = np.where(sums > 0, probs / np.where(sums > 0, sums, 1.0), first)
        self._mults = mults
        self._n_bands = n_bands = probs.shape[0]
        self._removed: np.ndarray | None = None
        self._slab_total = 1.0
        if self.slab is None:
            return
        # a coarse level spreads its draws over the multiples that are not atoms
        eff = probs.copy()
        coarse = mults > 1
        if self.atoms.size and coarse.any():
            hidden = _atom_cell_shares(lat, self.slab, self._atom_idx, mults, self.band_start,
                                       n_bands)
            eff[:, coarse] /= 1.0 - np.minimum(hidden[:, coarse], 1.0 - 1e-6)
        self._eff = eff
        if n_bands > 1:
            cuts, band_of = _band_layout(self.band_start, n_bands)
            self._neg_edges, self._pos_edges = cuts[:n_bands - 1], cuts[n_bands - 1:]
            s_edges = np.concatenate([
                np.asarray(self.slab.cdf(self._neg_edges), dtype=np.float64),
                np.asarray(self.slab.cdf_left(self._pos_edges), dtype=np.float64)])
            s_edges = np.maximum.accumulate(np.clip(s_edges, 0.0, 1.0))
            self._s_lo = np.concatenate([[0.0], s_edges])
            self._ds = np.concatenate([s_edges, [1.0]]) - self._s_lo
            self._iprob = eff[band_of]
            below = np.cumsum(self._iprob * self._ds[:, None], axis=0)
            self._below = np.concatenate([np.zeros((1, steps.size)), below[:-1]])
            total = float(below[-1].sum())
        else:
            total = float(eff[0].sum())
        if self.atoms.size and coarse.any():
            gone = np.zeros(self.atoms.size, dtype=np.float64)
            centre = self._atom_idx.astype(np.float64) * lat.step
            for j in np.flatnonzero(coarse & (eff.sum(axis=0) > 0)).tolist():
                on = np.flatnonzero(self._atom_idx % int(mults[j]) == 0)
                if on.size:
                    half = 0.5 * float(mults[j]) * lat.step
                    gone[on] += np.clip(self._level_cdf(j, centre[on] + half)
                                        - self._level_cdf(j, centre[on] - half), 0.0, None)
            self._removed = np.concatenate([[0.0], np.cumsum(gone)])
            total -= float(gone.sum())
        self._slab_total = total if total > 0 else 1.0

    def _level_cdf(self, j: int, y: np.ndarray) -> np.ndarray:
        """``G_j(y)``: mass of the slab draws ``<= y`` that are rounded at level ``j``."""
        slab = self.slab
        assert slab is not None
        if self._n_bands == 1:
            return self._eff[0, j] * np.asarray(slab.cdf(y), dtype=np.float64)
        i = (np.searchsorted(self._neg_edges, y, side="left")
             + np.searchsorted(self._pos_edges, y, side="right"))
        out = self._below[i, j].copy()
        w = self._iprob[i, j]
        use = w > 0
        if use.any():
            iu = i[use]
            part = np.asarray(slab.cdf(y[use]), dtype=np.float64) - self._s_lo[iu]
            out[use] += w[use] * np.clip(part, 0.0, self._ds[iu])
        return out

    # -- fitting -----------------------------------------------------------------------------
    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None, support=None) -> MixedMarginal:
        pol = resolve_policy(policy)
        a = _clean(x)
        n = a.size
        k_min = max(int(pol.min_category_support), ATOM_MIN_COUNT)
        # the lattice (decimals, step, rounding levels) is decided by the voters only: the
        # m - 1 most extreme values on each side enter by rank only and abstain (ADR-0031)
        m_min = count_minimum(pol)
        voters = lattice_voters(a, pol, support)
        units = support is not None and support.counts_units
        # (with privacy units the lattice ignores the rows off it that fewer than the minimum of
        # units hold, however many; a level band needs the bounded minimum of rows, ADR-0029)
        band_min = (int(support.bounded_policy().min_category_support) if units
                    else int(pol.min_category_support))
        if units:
            step, decimals = _unit_granularity(a, voters, support, band_min)
        else:
            step, decimals = detect_granularity(voters, min_support=band_min,
                                                coarse_minimum=m_min if m_min > 1 else 0)
        if (step == 0 and column is not None and column.logical_type == LogicalType.DATETIME
                and voters.size and holds_on_all_but_few(np.mod(voters, US_PER_DAY) != 0, pol)):
            # a date stored as a timestamp (ADR-0022): its lattice is the day, so a spike is
            # a day clearly above its neighbours, not every day many rows share; fewer voters
            # than the minimum with a time of day are none (ADR-0031)
            step, decimals = float(US_PER_DAY), 0
        lat = _Lattice(step, decimals) if step > 0 else None
        if lat is not None:
            idx, inv, counts = np.unique(lat.nearest(a), return_inverse=True,
                                         return_counts=True)
            vals = lat.value(idx)
            if m_min > 1:
                # the voters' lattice values, a subset of the column's (for the levels)
                v_idx, v_counts = np.unique(lat.nearest(voters), return_counts=True)
                v_pos = np.searchsorted(idx, v_idx)
        else:
            vals, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
            idx = np.arange(vals.size, dtype=np.int64)
        inv = inv.ravel()
        # atoms: the point masses, i.e. counts clearly above the smooth baseline around them
        is_atom, expected = point_masses(idx if lat is not None else None, counts,
                                         pol.min_category_support,
                                         ranked=(None if lat is None else
                                                 lat.nearest(_ranked(a, pol, support))))
        held = np.ones(vals.size, dtype=bool)
        if units:
            # an atom (and a floor or cap of the slab) is a value the minimum of units hold
            held = support.per_code(inv, vals.size) >= support.minimum
            support.tally("atoms", int((is_atom & ~held).sum()))
            is_atom = is_atom & held
        cap = ATOM_CAP_FACTOR * int(pol.quantile_resolution)
        if int(is_atom.sum()) > cap:
            excess = np.where(is_atom, counts - expected, -np.inf)
            order = sorted(range(vals.size), key=lambda i: (-excess[i], vals[i]))[:cap]
            is_atom = np.zeros(vals.size, dtype=bool)
            is_atom[order] = True

        slab: MarginalModel | None = None
        levels: tuple[np.ndarray, np.ndarray, float] | None = None
        weight, probs = 1.0, np.zeros(0, dtype=np.float64)
        col_rows = ROWS_OF_VALUES.get()
        if col_rows is not None and (col_rows[0] != n or m_min <= 1):
            col_rows = None
        for attempt in range(ATOM_PASSES):
            rows = np.where(is_atom, np.minimum(np.rint(expected), counts), counts)
            rows = rows.astype(np.int64)
            if is_atom.any() and int(rows.sum()) < max(int(pol.min_category_support), 1):
                slab, levels = None, None       # too few rows for a slab: nearest atom
                kv, kc = vals[is_atom], counts[is_atom].astype(np.float64)
                rest = np.flatnonzero(~is_atom)
                j = np.clip(np.searchsorted(kv, vals[rest]), 0, kv.size - 1)
                jl = np.maximum(j - 1, 0)
                near = np.where(np.abs(vals[rest] - kv[jl]) <= np.abs(kv[j] - vals[rest]),
                                jl, j)
                weight = 0.0
                probs = (kc + np.bincount(near, weights=counts[rest], minlength=kv.size)) / n
                break
            # where the column's grid follows the stored count of its filled rows, the slab's
            # counts the column's withheld empty cells in as the column does: its rows plus
            # the stored count's difference from the filled values (ADR-0031), so that fewer
            # than m empty cells move no slab grid
            slab_n = int(rows.sum())
            slab_rows = (ROWS_OF_VALUES.set((slab_n, max(slab_n + col_rows[1] - n, 0)))
                         if col_rows is not None else None)
            try:
                slab = _fit_slab_on_column(a, vals, rows, counts, lat, column, pol, rng,
                                           support if units else None, inv,
                                           held if units else None)
            finally:
                if slab_rows is not None:
                    ROWS_OF_VALUES.reset(slab_rows)
            if lat is None:
                levels = None
            elif m_min > 1:
                levels = _fit_levels(lat, slab, v_idx, v_counts, is_atom[v_pos],
                                     band_min)
            else:
                levels = _fit_levels(lat, slab, idx, counts, is_atom,
                                     band_min)
            if not is_atom.any():
                weight, probs = 1.0, np.zeros(0, dtype=np.float64)
                break
            shell = cls._build(slab, 1.0, vals[is_atom], np.zeros(int(is_atom.sum())), lat,
                               levels)
            own = shell._slab_mass(vals[is_atom])    # what the slab puts on each atom value
            share = counts[is_atom] / n
            weight = min(max((1.0 - float(share.sum())) / max(1.0 - float(own.sum()), 1e-9),
                             0.0), 1.0)
            probs = share - weight * own
            tail = stats.poisson.sf(counts[is_atom] - 1, n * weight * own)
            clear = (probs * n >= k_min - 1e-9) & (tail <= ATOM_ALPHA)
            if units:
                clear &= held[is_atom]
            if clear.all():
                break
            is_atom[np.flatnonzero(is_atom)[~clear]] = False
            if attempt == ATOM_PASSES - 1:           # not settled: the slab takes their mass
                probs = probs[clear]
                weight = 1.0 - float(probs.sum())
        return cls._finalize(slab, weight, vals[is_atom], probs, lat, levels, pol)

    @classmethod
    def _build(cls, slab: MarginalModel | None, weight: float, atoms: np.ndarray | None,
               probs: np.ndarray | None, lat: _Lattice | None,
               levels: tuple[np.ndarray, np.ndarray, float] | None) -> MixedMarginal:
        if lat is None:
            return cls(slab, weight, atoms, probs)
        if levels is None:
            return cls(slab, weight, atoms, probs, granularity=lat.step, decimals=lat.decimals)
        mults, lprobs, start = levels
        return cls(slab, weight, atoms, probs, granularity=lat.step, decimals=lat.decimals,
                   level_steps=mults.astype(np.float64) * lat.step, level_probs=lprobs,
                   band_start=start)

    @classmethod
    def _finalize(cls, slab: MarginalModel | None, weight: float, atoms: np.ndarray,
                  probs: np.ndarray, lat: _Lattice | None,
                  levels: tuple[np.ndarray, np.ndarray, float] | None,
                  pol: DisclosurePolicySpec) -> MixedMarginal:
        """Coarsen the stored masses and weights. Atom values are stored as they are: like a
        category label, an atom is a value shared by at least ``min_category_support`` rows,
        and rounding it would move the point mass off the value that defines it."""
        if atoms.size:
            probs = coarsen_array(probs, pol)
        if levels is not None:
            mults, lprobs, start = levels
            levels = (mults, coarsen_array(lprobs, pol), start)
        return cls._build(slab, _c(weight, pol) if slab is not None else 0.0, atoms, probs,
                          lat, levels)

    # -- distribution ------------------------------------------------------------------------
    @property
    def has_atoms(self) -> bool:
        """Whether the model stores point masses (its CDF then jumps even without a
        granularity)."""
        return bool(self.atoms.size)

    def _slab_index_cdf(self, k: np.ndarray) -> np.ndarray:
        """``P(slab output <= k * granularity)`` for lattice indices ``k``."""
        lat = self._lat
        assert lat is not None
        acc = np.zeros(k.shape, dtype=np.float64)
        if self._removed is not None:
            acc -= self._removed[np.searchsorted(self._atom_idx, k, side="right")]
        for j, m in enumerate(self._mults.tolist()):
            if self._n_bands == 1 and self._eff[0, j] <= 0:
                continue
            edge = (np.floor_divide(k, m).astype(np.float64) + 0.5) * (m * lat.step)
            acc += self._level_cdf(j, edge)
        return acc / self._slab_total

    def _index_cdf(self, k: np.ndarray) -> np.ndarray:
        out = self._cum[np.searchsorted(self._atom_idx, k, side="right")]
        if self._w > 0:
            out = out + self._w * self._slab_index_cdf(k)
        return np.clip(out, 0.0, 1.0)

    def _slab_mass(self, values: np.ndarray) -> np.ndarray:
        """Probability the slab alone gives each of ``values``."""
        if self.slab is None:
            return np.zeros(np.shape(values), dtype=np.float64)
        if self._lat is None:
            hi = np.asarray(self.slab.cdf(values), dtype=np.float64)
            return np.clip(hi - np.asarray(self.slab.cdf_left(values), dtype=np.float64),
                           0.0, 1.0)
        k = self._lat.nearest(values)
        return np.clip(self._slab_index_cdf(k) - self._slab_index_cdf(k - 1), 0.0, 1.0)

    @staticmethod
    def _finish(out: np.ndarray, x: np.ndarray) -> np.ndarray:
        out = np.where(np.isposinf(x), 1.0, np.where(np.isneginf(x), 0.0, out))
        return np.where(np.isnan(x), np.nan, out)

    def cdf(self, x):
        x = _as_x(x)
        flat = np.atleast_1d(x).ravel()
        if self._lat is not None:
            out = self._index_cdf(self._lat.floor(flat))
        else:
            out = self._cum[np.searchsorted(self.atoms, flat, side="right")]
            if self._w > 0:
                out = out + self._w * np.asarray(self.slab.cdf(flat), dtype=np.float64)
            out = np.clip(out, 0.0, 1.0)
        return self._finish(out, flat).reshape(np.shape(x))

    def cdf_left(self, x):
        x = _as_x(x)
        flat = np.atleast_1d(x).ravel()
        if self._lat is not None:
            out = self._index_cdf(self._lat.ceil(flat) - 1)
        else:
            out = self._cum[np.searchsorted(self.atoms, flat, side="left")]
            if self._w > 0:
                out = out + self._w * np.asarray(self.slab.cdf_left(flat), dtype=np.float64)
            out = np.clip(out, 0.0, 1.0)
        return self._finish(out, flat).reshape(np.shape(x))

    def _unrounded_ppf(self, u: np.ndarray) -> np.ndarray:
        """Quantiles of the atoms plus the *unrounded* slab (exact without a granularity)."""
        n_atoms = self.atoms.size
        if self.slab is None or self._w <= 0:
            j = np.searchsorted(self._cum[1:], u, side="left")
            return self.atoms[np.minimum(j, n_atoms - 1)]
        if n_atoms == 0:
            return np.asarray(self.slab.ppf(u), dtype=np.float64)
        i = np.searchsorted(self._fc_hi, u, side="left")
        on_atom = (i < n_atoms) & (u > self._fc_lo[np.minimum(i, n_atoms - 1)])
        out = np.asarray(self.slab.ppf(_clip_u((u - self._cum[i]) / self._w)),
                         dtype=np.float64)
        out[on_atom] = self.atoms[i[on_atom]]
        return out

    def ppf(self, u):
        u = _clip_u(u)
        # the quantile of a level a hair lower (see _PPF_SLACK)
        flat = np.maximum(np.atleast_1d(u).ravel() - _PPF_SLACK, 0.5 * U_MIN)
        lat = self._lat
        if lat is None or self.slab is None or self._w <= 0:
            return self._unrounded_ppf(flat).reshape(np.shape(u))
        table = self._table()
        if table is None:
            return lat.value(self._bisect_ppf(flat)).reshape(np.shape(u))
        bp, f_lo, f_hi, f0, s0, coef = table
        pos = np.searchsorted(f_hi, flat, side="left")        # first breakpoint with F >= u
        at = np.minimum(pos, bp.size - 1)
        on_bp = (pos < bp.size) & ((flat > f_lo[at]) | (coef[pos] <= 0))
        k = np.where(on_bp, bp[at], 0)
        todo = ~on_bp & ((pos >= bp.size) | (pos == 0))       # outside the table: bisection
        inside = np.flatnonzero(~on_bp & (pos > 0) & (pos < bp.size))
        if inside.size:
            # between two breakpoints only the base level moves: F(k) = F0 + coef (S(e_k) - S0)
            st = pos[inside]
            c, base, fb, target = coef[st], s0[st], f0[st], flat[inside]
            y = np.asarray(self.slab.ppf(_clip_u(base + (target - fb) / c)), dtype=np.float64)
            ki = np.clip(lat.ceil(y - 0.5 * lat.step), bp[st - 1] + 1, bp[st] - 1)

            def stretch_cdf(kk, sel=slice(None)):
                edge = (kk.astype(np.float64) + 0.5) * lat.step
                part = np.asarray(self.slab.cdf(edge), dtype=np.float64) - base[sel]
                return fb[sel] + c[sel] * part

            f_k = stretch_cdf(ki)
            up = f_k < target
            ki = ki + up                                      # one step of polish each way
            f_below = stretch_cdf(ki - 1)
            down = f_below >= target
            ki = ki - down
            # k is the quantile when F(k - 1) < u <= F(k). The polish leaves one of the two
            # unchecked for a k it moved; a comparison within the float noise of F, or one
            # that fails (the closed form was more than a step off), goes to the bisection
            f_k = np.where(down, f_below, f_k)
            moved = np.flatnonzero(up & ~down)
            f_k[moved] = stretch_cdf(ki[moved], moved)
            moved = np.flatnonzero(down)
            f_below[moved] = stretch_cdf(ki[moved] - 1, moved)
            unsure = (f_k < target + _CDF_NOISE) | (f_below > target - _CDF_NOISE)
            k[inside] = ki
            todo[inside[unsure | (ki >= bp[st]) | (ki <= bp[st - 1])]] = True
        if todo.any():
            k[todo] = self._bisect_ppf(flat[todo])
        return lat.value(k).reshape(np.shape(u))

    def _table(self) -> tuple[np.ndarray, ...] | None:
        """Breakpoints of the lattice CDF, built on first use: every lattice index where an
        atom sits or a coarse rounding level (or the band of the base level) changes. Between
        two consecutive breakpoints only the base level moves, so the quantile there has a
        closed form. Returns ``(bp, F(bp - 1), F(bp), f0, s0, coef)`` where entry ``s`` of the
        last three describes the stretch *below* breakpoint ``s``:
        ``F(k) = f0 + coef (S((k + 1/2) step) - s0)``. ``None`` (``ppf`` then bisects) when the
        table would exceed ``_TABLE_MAX`` breakpoints. Which of the two is used depends on the
        model alone, never on the batch, so a quantile is the same in any chunking."""
        if self._tab_built:
            return self._tab
        self._tab_built = True
        lat, slab = self._lat, self.slab
        assert lat is not None and slab is not None
        mults = self._mults
        top = int(np.max(mults))
        # the range that holds all but 1e-12 of the slab; its two ends are breakpoints too, so
        # everything between them is in a stretch (quantiles beyond are found by bisection)
        k_lo = int(lat.floor(np.asarray(slab.ppf(np.array([U_MIN]))))[0]) - top - 2
        k_hi = int(lat.ceil(np.asarray(slab.ppf(np.array([U_MAX]))))[0]) + top + 2
        base_j = int(np.flatnonzero(mults == 1)[0]) if (mults == 1).any() else -1
        pieces = [self._atom_idx, np.array([k_lo, k_hi], dtype=np.int64)]
        if self._n_bands == 1:
            spans = [(k_lo, k_hi, self._eff[0])]
        else:
            cuts = np.concatenate([self._neg_edges, self._pos_edges]) / lat.step
            lows = np.concatenate([[float(k_lo)], cuts])
            highs = np.concatenate([cuts, [float(k_hi)]])
            spans = [(max(int(math.floor(lows[i])), k_lo), min(int(math.ceil(highs[i])), k_hi),
                      self._iprob[i]) for i in range(lows.size) if self._ds[i] > 0]
            near = np.floor(cuts - 0.5).astype(np.int64)
            pieces.append((near[:, None] + np.arange(-1, 3)[None, :]).ravel())
        ranges = [((lo - m) // m, (hi + m) // m + 1, m) for lo, hi, probs in spans
                  for j, m in enumerate(mults.tolist()) if m > 1 and probs[j] > 0 and hi >= lo]
        size = int(self._atom_idx.size) + sum(last - first + 1 for first, last, _ in ranges)
        if size > _TABLE_MAX:
            return None
        pieces += [np.arange(first, last + 1, dtype=np.int64) * m for first, last, m in ranges]
        bp = np.sort(np.concatenate(pieces))
        bp = bp[np.concatenate([[True], bp[1:] != bp[:-1]])]
        f_hi = np.maximum.accumulate(self._index_cdf(bp))
        f_lo = np.minimum(self._index_cdf(bp - 1), f_hi)
        # stretch below breakpoint s starts just above breakpoint s - 1
        start = np.concatenate([[bp[0] - 1], bp])                  # index the stretch starts after
        edge = (start.astype(np.float64) + 0.5) * lat.step
        s0 = np.asarray(slab.cdf(edge), dtype=np.float64)
        f0 = np.concatenate([[0.0], f_hi])
        if base_j < 0:
            coef = np.zeros(start.size, dtype=np.float64)
        elif self._n_bands == 1:
            coef = np.full(start.size, self._w * self._eff[0, base_j] / self._slab_total)
        else:
            nxt = edge + lat.step
            i = (np.searchsorted(self._neg_edges, nxt, side="left")
                 + np.searchsorted(self._pos_edges, nxt, side="right"))
            coef = self._w * self._iprob[i, base_j] / self._slab_total
        self._tab = (bp, f_lo, f_hi, f0, s0, coef)
        return self._tab

    def _bisect_ppf(self, flat: np.ndarray) -> np.ndarray:
        """Lattice index of the quantile by bisection on the exact CDF (the rounded quantile is
        within half the coarsest level of the unrounded one; the bracket is verified)."""
        lat = self._lat
        assert lat is not None
        centre = lat.floor(self._unrounded_ppf(flat))
        half = int(np.max(self._mults)) // 2 + 1
        lo, hi = centre - half - 1, centre + half + 1
        grow = np.full(flat.shape, half + 1, dtype=np.int64)
        for _ in range(64):                           # guarantee F(lo) < u <= F(hi)
            short = self._index_cdf(hi) < flat
            if not short.any():
                break
            lo[short] = hi[short]
            hi[short] += grow[short]
            grow[short] *= 2
        grow[:] = half + 1
        for _ in range(64):
            over = self._index_cdf(lo) >= flat
            if not over.any():
                break
            hi[over] = lo[over]
            lo[over] -= grow[over]
            grow[over] *= 2
        while True:
            act = np.flatnonzero(hi - lo > 1)
            if act.size == 0:
                break
            mid = lo[act] + (hi[act] - lo[act]) // 2
            ge = self._index_cdf(mid) >= flat[act]
            hi[act] = np.where(ge, mid, hi[act])
            lo[act] = np.where(ge, lo[act], mid)
        return hi

    def logpdf(self, x):
        """Log probability mass on the lattice of the granularity (a value off it is scored at
        the lattice point it rounds to). Without a granularity: the log mass of an atom, and
        ``log(w) + `` the slab's log density elsewhere."""
        x = _as_x(x)
        flat = np.atleast_1d(x).ravel()
        with np.errstate(divide="ignore"):
            if self._lat is not None:
                k = self._lat.nearest(flat)
                out = np.log(np.clip(self._index_cdf(k) - self._index_cdf(k - 1), 0.0, None))
            else:
                j = np.clip(np.searchsorted(self.atoms, flat), 0, max(self.atoms.size - 1, 0))
                hit = (self.atoms[j] == flat) if self.atoms.size else np.zeros(flat.size, bool)
                out = np.full(flat.shape, -np.inf)
                if self._w > 0:
                    lp = self.slab.logpdf(flat)
                    if lp is None:
                        return None
                    out = math.log(self._w) + np.asarray(lp, dtype=np.float64)
                if hit.any():
                    out[hit] = np.log(np.diff(self._cum)[j[hit]])
        return out.reshape(np.shape(x))

    @property
    def n_parameters(self) -> int:
        slab = self.slab.n_parameters if self.slab is not None else 0
        return int(2 * self.atoms.size + slab + np.count_nonzero(self.level_probs) + 2)

    # -- serialisation -----------------------------------------------------------------------
    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        params: dict[str, Any] = {"granularity": self.granularity, "decimals": self.decimals,
                                  "slab_weight": self.slab_weight,
                                  "band_start": self.band_start, "slab": None}
        arrays: dict[str, str] = {}
        if self.atoms.size:
            arrays["atoms"] = store.put(f"{prefix}atoms", self.atoms)
            arrays["atom_probs"] = store.put(f"{prefix}atom_probs", self.atom_probs)
        if self.level_steps.size:
            arrays["level_steps"] = store.put(f"{prefix}level_steps", self.level_steps)
            arrays["level_probs"] = store.put(f"{prefix}level_probs", self.level_probs)
        if self.slab is not None:
            inner = self.slab.to_spec(store, f"{prefix}slab.")
            params["slab"] = {"kind": inner.kind, "params": dict(inner.params)}
            arrays.update({f"slab.{k}": v for k, v in inner.arrays.items()})
        return ModelSpec(kind=self.kind, params=params, arrays=arrays)

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> MixedMarginal:
        p = spec.params
        slab = None
        inner = p.get("slab")
        if inner is not None:
            if not isinstance(inner, dict) or str(inner.get("kind")) not in _SLAB_KINDS:
                raise ValueError("mixed: the slab must be an 'empirical' or 'summary' marginal")
            ispec = ModelSpec(kind=str(inner["kind"]), params=dict(inner.get("params") or {}),
                              arrays={k[len("slab."):]: v for k, v in spec.arrays.items()
                                      if k.startswith("slab.")})
            slab = MARGINALS.get(ispec.kind).from_spec(ispec, store)

        def arr(name: str) -> np.ndarray | None:
            return store.get(spec.arrays[name]) if name in spec.arrays else None

        return cls(slab, float(p.get("slab_weight", 0.0)), arr("atoms"), arr("atom_probs"),
                   granularity=float(p.get("granularity") or 0.0),
                   decimals=int(p.get("decimals") or 0), level_steps=arr("level_steps"),
                   level_probs=arr("level_probs"), band_start=float(p.get("band_start") or 0.0))

    def __repr__(self) -> str:
        return (f"MixedMarginal(atoms={self.atoms.size}, slab_weight={self.slab_weight:.6g}, "
                f"granularity={self.granularity:.6g}, levels={self.level_steps.size})")
