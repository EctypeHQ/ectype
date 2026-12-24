"""Mixed-type encoding between table columns and a latent standard-normal space (§3.9).

``MixedEncoder`` maps every modelled column to one latent normal score and adds one latent
missingness indicator per column with nulls:

* **continuous / datetime** -- ``u = F(x)`` (clipped to ``[eps, 1 - eps]``), ``z = Phi^-1(u)``;
  spec kind ``"pit"``.
* **discrete** -- randomized PIT ``u ~ Uniform(F(x-), F(x))``; spec kind ``"randomized_pit"``.
  Decoding is ``ppf(Phi(z))``.
* **categorical / boolean** -- frequency-interval encoding, i.e. a randomized PIT over the
  category codes laid out in a recorded order (``category_order``). Each category owns an
  interval of ``[0, 1]`` proportional to its marginal probability; ``u`` is uniform within it.
  Decoding is interval lookup. Spec kind ``"frequency_interval"``. The order is data-informed
  by default (see :func:`order_categories_by`); the categorical marginal itself is not changed,
  the encoder keeps its own interval table built from the marginal's labels and probabilities.
* **conditional categoricals (M17, default)** -- a single latent per nominal column cannot
  carry an arbitrary contingency table, so :meth:`MixedEncoder.fit` (``conditional=True``)
  learns a Chow-Liu forest over the categorical/boolean columns
  (:mod:`ectype.profiling.conditional`) and stores ``P(child | parent)`` for every
  non-root column. A child is then encoded by a randomized PIT within the *conditional*
  interval of its value given the observed parent value (same data-informed category order as
  the marginal intervals; rows with a null parent use the marginal intervals). The copula is
  fitted on these conditional scores, so it carries only the residual dependence (mostly with
  numerics). Decoding runs in tree order (parents first) and maps ``Phi(z_child)`` through the
  conditional intervals of the *decoded* parent value (marginal intervals when it is null).
  This is a Rosenblatt-style conditional decode. Roots and columns outside the forest keep
  marginal intervals. The table lives in the child's own ``"frequency_interval"`` spec:
  ``params["conditional"] = {"kind": "cpt_tree", "parent": ..., ...}`` and
  ``arrays = {"cpt", "cpt_parent_labels", "cpt_child_labels"}`` (see :meth:`to_specs`), so the
  tree is the union of the children's parent links and travels with the encodings.
* **missingness** -- for each column with ``null_fraction > 0`` (or nulls seen at fit time) a
  latent ``"__missing__<col>"`` column holds a Bernoulli(rate) indicator, encoded by randomized
  PIT with "observed" on ``[0, 1 - rate)`` and "missing" on ``[1 - rate, 1)``. Decoding sets the
  value to null where ``z_ind > Phi^-1(1 - rate)``. Spec kind ``"bernoulli_indicator"`` with the
  policy-coarsened ``rate``.

  **Imputation note:** when a value is missing its own latent score carries no information, so
  ``encode`` imputes it with an independent ``N(0, 1)`` draw. This keeps the latent matrix
  complete for the joint fit but slightly attenuates the correlations that involve columns
  with missing values (by roughly the observed fraction). The value itself is modelled on
  observed rows only, per the marginal contract.

**Attenuation.** Jittering inside a CDF jump (and imputing missing scores) makes the latent
score ``z'`` noisier than the underlying Gaussian score ``z``. Under joint normality,
``corr(w, z') = rho * a`` with ``a = (1 - missing_rate) * Var(E[z | value])``, where
``E[z | value]`` is the truncated-normal mean over the value's interval (``a = 1`` for
continuous columns). :attr:`MixedEncoder.latent_attenuation` gives ``a`` per latent column;
``GaussianCopula.fit(..., attenuation=...)`` divides pairwise correlations by ``a_i * a_j``
(a polyserial-style correction), so decoded associations match the source instead of being
attenuated. The factors are stored (coarsened) in the specs. For a conditionally encoded
child ``a`` is recomputed from the conditional intervals actually used for each observed row,
``a = mean(E[z | interval]^2)``. This treats the conditional score as the Gaussian score of a
latent variable that is (approximately) independent of the parent -- the Rosenblatt
assumption -- and is an approximation when the residual dependence is non-Gaussian.

Latent column order: the encoded data columns in ``columns`` order, then the indicators in the
same order.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import polars as pl
from scipy import special, stats

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import (
    coarsen,
    count_minimum,
    count_without,
    rank_only,
    stored_share,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, ModelSpec
from ectype.io.values import category_codes, column_to_values, values_to_column
from ectype.models.base import MarginalModel
from ectype.models.marginals import hard_bounds
from ectype.profiling.conditional import (
    KIND_CPT_TREE,
    MAX_PARENT_LEVELS,
    MIN_MI,
    PSEUDO_COUNT,
    fit_cpt_tree,
    tree_order,
)
from ectype.types import LogicalType

MISSING_PREFIX = "__missing__"
EPS = 1e-9          # clip for u before Phi^-1 (|z| <= ~6)
_INNER = 1e-9       # relative inner margin when jittering inside an interval
HERMITE_TERMS = 30  # Mehler-series terms for the latent-correlation inversion
MAX_TREE_ORDINAL_LEVELS = 15        # tied ordinals that may join the CPT tree ...
MIN_TREE_ORDINAL_TOP_SHARE = 0.2    # ... when their modal value has at least this share

KIND_PIT = "pit"
KIND_RANDOMIZED = "randomized_pit"
KIND_FREQUENCY = "frequency_interval"
KIND_MISSING = "bernoulli_indicator"

_CONTINUOUS = (LogicalType.CONTINUOUS, LogicalType.DATETIME)
_CATEGORY = (LogicalType.CATEGORICAL, LogicalType.BOOLEAN)
_NUMERIC = (LogicalType.CONTINUOUS, LogicalType.DISCRETE, LogicalType.DATETIME)


def missing_name(column: str) -> str:
    return f"{MISSING_PREFIX}{column}"


def _ndtri(u: np.ndarray) -> np.ndarray:
    return special.ndtri(np.clip(u, EPS, 1.0 - EPS))


def _ndtr(z: np.ndarray) -> np.ndarray:
    return np.clip(special.ndtr(z), EPS, 1.0 - EPS)


def _truncated_mean(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """E[Z | Phi(Z) in [lo, hi]] for a standard normal Z (point masses -> Phi^-1(lo))."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    w = hi - lo
    dens = stats.norm.pdf(special.ndtri(lo)) - stats.norm.pdf(special.ndtri(hi))
    wide = w > 1e-12
    out = np.asarray(special.ndtri(np.clip(0.5 * (lo + hi), EPS, 1 - EPS)), dtype=float)
    out[wide] = dens[wide] / w[wide]
    return out


def _interval_factor(lo: np.ndarray, hi: np.ndarray) -> float:
    """Var(E[Z | interval]) for a partition of [0, 1] into intervals [lo, hi]."""
    m = _truncated_mean(lo, hi)
    p = np.asarray(hi, dtype=float) - np.asarray(lo, dtype=float)
    total = p.sum()
    if total <= 0:
        return 1.0
    return float(np.clip(np.sum(p * m * m) / total, 1e-6, 1.0))


def _hermite_integrals(lo: np.ndarray, hi: np.ndarray, terms: int) -> np.ndarray:
    """``I[:, j] = integral of h_j(z) phi(z) dz`` over ``[Phi^-1(lo), Phi^-1(hi)]``, ``j = 0..terms``
    (normalised Hermite ``h_j = He_j / sqrt(j!)``; ``I_j = -(h_{j-1} phi)|_a^b / sqrt(j)``)."""
    za = np.clip(special.ndtri(lo), -37.0, 37.0)
    zb = np.clip(special.ndtri(hi), -37.0, 37.0)
    pa, pb = stats.norm.pdf(za), stats.norm.pdf(zb)
    out = np.empty((lo.size, terms + 1))
    out[:, 0] = hi - lo
    ha_prev, ha = np.zeros_like(za), np.ones_like(za)
    hb_prev, hb = np.zeros_like(zb), np.ones_like(zb)
    for j in range(1, terms + 1):
        out[:, j] = (ha * pa - hb * pb) / np.sqrt(j)
        ha_prev, ha = ha, (za * ha - np.sqrt(j - 1) * ha_prev) / np.sqrt(j)
        hb_prev, hb = hb, (zb * hb - np.sqrt(j - 1) * hb_prev) / np.sqrt(j)
    return out


_GRID_Z = np.linspace(-8.5, 8.5, 17001)
_GRID_CACHE: dict[int, np.ndarray] = {}


def _grid_hermite(terms: int) -> np.ndarray:
    """``h_k(z) phi(z) dz`` trapezoid weights on ``_GRID_Z``, ``k = 1..terms`` (cached)."""
    if terms not in _GRID_CACHE:
        z = _GRID_Z
        w = stats.norm.pdf(z) * np.gradient(z)
        w[0] *= 0.5
        w[-1] *= 0.5
        out = np.empty((terms, z.size))
        prev, cur = np.ones_like(z), z.copy()
        for k in range(1, terms + 1):
            out[k - 1] = cur * w
            prev, cur = cur, (z * cur - np.sqrt(k) * prev) / np.sqrt(k + 1)
        _GRID_CACHE[terms] = out
    return _GRID_CACHE[terms]


def rank_moments(lo: np.ndarray, hi: np.ndarray, terms: int = HERMITE_TERMS, *,
                 partition: bool = True) -> np.ndarray:
    """Hermite coefficients ``gamma_k = E[g(Z) h_k(Z)]``, ``k = 1..terms``, of the mid-rank
    step function ``g(z) = (lo + hi) / 2`` of the latent interval containing ``Phi(z)``
    (``g(z) = Phi(z)`` outside every interval), where ``h_k = He_k / sqrt(k!)`` are the
    normalised probabilists' Hermite polynomials and ``[lo, hi]`` are the observed rows'
    latent intervals on the ``u`` scale. ``g`` is the column's mid-rank (``F(x-) + F(x)) / 2``
    in the source data, the score Spearman's rho with ties is computed from.

    ``partition=True`` (an unconditional codec): the distinct non-degenerate intervals are
    the atoms of one fixed partition (model probability = width); the coefficients are
    integrated on a fine grid. ``partition=False`` (conditional intervals that vary by row):
    each row's interval is weighted equally, ``gamma_k = mean(mid * E[h_k | interval])``.

    By Mehler's formula, for ``(Z_i, Z_j)`` bivariate normal with correlation ``rho``,
    ``cov(g_i, g_j) = sum_k gamma_ik gamma_jk rho^k`` -- the tie-aware generalisation of
    ``rho_S = (6 / pi) arcsin(rho / 2)`` (see ``copulas.rank_invert``).
    """
    lo = np.clip(np.asarray(lo, dtype=float), 0.0, 1.0)
    hi = np.clip(np.asarray(hi, dtype=float), 0.0, 1.0)
    wide = (hi - lo) > 1e-12
    if not partition:
        out = np.zeros(terms)
        if not wide.any():
            return out
        lo, hi = lo[wide], hi[wide]
        ints = _hermite_integrals(lo, hi, terms)
        mid = 0.5 * (lo + hi)
        out[:] = (mid[:, None] * ints[:, 1:] / (hi - lo)[:, None]).mean(axis=0) * wide.mean()
        return out
    u = special.ndtr(_GRID_Z)
    g = u.copy()
    if wide.any():
        # the distinct (lo, hi) pairs in lexicographic order: as complex numbers, which sort
        # by real part and then imaginary part (far faster than unique rows of a 2-column
        # array)
        pairs = np.empty(int(wide.sum()), dtype=np.complex128)
        pairs.real = np.round(lo[wide], 12)
        pairs.imag = np.round(hi[wide], 12)
        pairs = np.unique(pairs)
        alo, ahi = pairs.real.copy(), pairs.imag.copy()
        j = np.searchsorted(alo, u, side="right") - 1
        ok = j >= 0
        inside = np.zeros_like(ok)
        inside[ok] = u[ok] < ahi[j[ok]]
        g[inside] = 0.5 * (alo[j[inside]] + ahi[j[inside]])
    return _grid_hermite(terms) @ g


def mid_ranks(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Per-row mid-rank ``(lo + hi) / 2`` of the latent intervals."""
    return 0.5 * (np.asarray(lo, dtype=float) + np.asarray(hi, dtype=float))


def _jitter(lo: np.ndarray, hi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uniform draw in ``[lo, hi]`` kept a hair inside the interval (robust lookups)."""
    w = hi - lo
    v = rng.random(lo.shape[0])
    return lo + w * (_INNER + (1.0 - 2.0 * _INNER) * v)


def null_mask(s: pl.Series) -> np.ndarray:
    """Missing entries: nulls, plus NaN in float columns (NaN-coded missingness)."""
    m = s.is_null()
    if s.dtype.is_float():
        m = m | s.is_nan().fill_null(True)
    return np.asarray(m.to_numpy(), dtype=bool)


class LatentMoments:
    """Rank moments of the fit data for the copula's latent-correlation estimate.

    ``coef[i]`` are column ``i``'s mid-rank Hermite coefficients (:func:`rank_moments`),
    scaled by its observed fraction; ``target[i, j]`` is the observed mean product of centred
    mid-ranks (missing entries contribute 0). Under a Gaussian copula with latent correlation
    ``rho_ij``, ``target_ij ~= sum_k coef_ik coef_jk rho_ij^k``; inverting that per pair is a
    tie-aware Spearman (polychoric / polyserial-type) estimate. Unlike the jittered normal
    scores, mid-ranks carry no jitter noise, so a column whose intervals are nearly ``[0, 1]``
    (a near-deterministic CPT child) has tiny coefficients *and* tiny covariances instead of
    an attenuation factor near zero dividing noise.
    """

    def __init__(self, coef: np.ndarray, target: np.ndarray) -> None:
        self.coef = np.asarray(coef, dtype=np.float64)
        self.target = np.asarray(target, dtype=np.float64)


class AttenuationFactors(np.ndarray):
    """``latent_attenuation`` array that also carries ``moments`` (or ``None``)."""

    moments: LatentMoments | None = None

    def __array_finalize__(self, obj: Any) -> None:
        self.moments = getattr(obj, "moments", None)


def _kept_cells(child: np.ndarray, parent: np.ndarray, kc: int, policy: DisclosurePolicySpec,
                name: str, support: Any = None) -> np.ndarray:
    """``child`` codes with the rows of a dropped remainder (``fit_cpt``: a parent level of at
    least ``rare_cell_min`` rows whose cells below it hold fewer than ``rare_cell_min`` rows
    together) given a kept cell of their level instead, in proportion to the kept counts (a
    seeded stream of the column). Nothing changes where no such remainder exists. ``support``
    (aligned with the rows) withholds the cells and pools too few privacy units hold, as
    ``fit_cpt`` does (ADR-0029)."""
    from ectype.rng import stream

    rare = float(policy.rare_cell_min)
    c = np.asarray(child, dtype=np.float64).copy()
    p = np.asarray(parent, dtype=np.float64)
    ok = np.isfinite(c) & np.isfinite(p)
    if rare <= 1 or not ok.any():
        return c
    ci, pi = c[ok].astype(np.int64), p[ok].astype(np.int64)
    rng = None
    idx = np.flatnonzero(ok)
    if count_minimum(policy) > 1:
        # the stored partition ``fit_cpt`` forms the level's row from (ADR-0031, R6; place
        # 10): rows of a cell or pool it withholds are encoded as rows of its kept cells, in
        # proportion to their stored counts
        from ectype.profiling.conditional import level_units, stored_level

        units = level_units(support, p, c, int(np.max(pi)) + 1, kc)
        for level in np.unique(pi):
            at = pi == level
            counts = np.bincount(ci[at], minlength=kc).astype(np.float64)
            if count_without(int(counts.sum()), policy) < rare or (
                    units is not None and count_without(int(units[1][level]), policy) < rare):
                continue
            small = counts < rare if units is None else (counts < rare) | (units[0][level] < rare)
            kept, pool = stored_level(counts, float(ok.sum()), policy, small=small,
                                      pool_held=(units is None
                                                 or units[2](int(level), small) >= rare))
            drop = (counts > 0) & np.where(small, pool <= 0, kept <= 0)
            if not drop.any() or kept.sum() <= 0:
                continue
            rows = idx[at][drop[ci[at]]]
            if rng is None:
                rng = stream(0, "dropped cells", name)
            c[rows] = rng.choice(kc, size=rows.size, p=kept / kept.sum())
        return c
    for level in np.unique(pi):
        at = pi == level
        counts = np.bincount(ci[at], minlength=kc).astype(np.float64)
        small = counts < rare
        pooled = counts[small].sum()
        # (the level's own row as ``fit_cpt`` reads it: R3 on its rows, ADR-0031)
        if count_without(int(counts.sum()), policy) < rare or pooled <= 0 or pooled >= rare:
            continue
        kept = np.where(small, 0.0, counts)
        rows = idx[at][small[ci[at]]]
        if rng is None:
            rng = stream(0, "dropped cells", name)
        c[rows] = rng.choice(kc, size=rows.size, p=kept / kept.sum())
    return c


class LatentAtoms(NamedTuple):
    """The tied values of one latent column as latent ``u``-intervals: a read-only view for
    joint models that treat ties as atoms instead of jittered scores (``models.chain``).

    ``lower`` / ``upper`` have shape ``(rows, atoms)`` with the atoms in latent order. An
    unconditional column has one row. A conditionally encoded child (``parent`` names its
    parent's latent column) has one row per parent atom, in the parent's latent order, followed
    by its marginal intervals, which apply when the parent value is missing. ``nominal`` is
    true for categories and missingness indicators, whose latent order carries no distance.
    """

    lower: np.ndarray
    upper: np.ndarray
    nominal: bool
    parent: str | None = None


# ---------------------------------------------------------------------------------------------
# Category helpers
# ---------------------------------------------------------------------------------------------


def _marginal_labels(marginal: MarginalModel) -> np.ndarray | None:
    for name in ("labels", "categories"):
        lab = getattr(marginal, name, None)
        if lab is not None:
            return np.asarray(lab).astype(str)
    return None


def _category_table(marginal: MarginalModel, col: ColumnSchema) -> tuple[np.ndarray | None,
                                                                         np.ndarray]:
    """(labels or None, probabilities per code 0..k-1) of a categorical/boolean marginal."""
    labels = _marginal_labels(marginal)
    if labels is not None:
        k = len(labels)
    elif col.logical_type == LogicalType.BOOLEAN:
        k = 2
    else:
        raise ValueError(f"categorical marginal for {col.name!r} exposes no labels")
    probs = None
    for name in ("probabilities", "probs", "p"):
        p = getattr(marginal, name, None)
        if p is not None and np.size(p) == k:
            probs = np.asarray(p, dtype=float)
            break
    if probs is None:
        codes = np.arange(k, dtype=float)
        probs = np.diff(np.concatenate([[0.0], np.asarray(marginal.cdf(codes), dtype=float)]))
    probs = np.clip(probs, 0.0, None)
    total = probs.sum()
    if not np.isfinite(total) or total <= 0:
        probs = np.full(k, 1.0 / k)
    else:
        probs = probs / total
    return labels, probs


def order_categories_by(df: pl.DataFrame, cat_col: str, numeric_cols: list[str], *,
                        categories: np.ndarray | None = None,
                        return_column: bool = False, return_strength: bool = False,
                        cache: dict[Any, Any] | None = None) -> Any:
    """Data-informed category order for frequency-interval encoding.

    Picks the numeric column most associated with ``cat_col`` (largest correlation ratio
    eta^2 of its ranks across categories) and orders the categories by the mean rank of that
    column, so the frequency intervals are monotone in the strongest numeric relation.

    Returns ``perm``, an integer array where ``perm[j]`` is the code (index into
    ``categories``) placed at interval position ``j``. ``categories`` defaults to the sorted
    unique non-null labels of the column. Unobserved categories get the overall mean rank; ties
    keep code order. With ``return_column=True`` returns ``(perm, chosen_column_or_None)``;
    ``return_strength=True`` appends the chosen column's eta^2 (0 when none) to the tuple.
    ``cache`` (a dict the caller keeps for one frame) holds each numeric column's values and,
    for categories without nulls, its ranks, so that ordering several categorical columns of
    the same frame ranks every numeric column once.
    """
    s = df.get_column(cat_col)
    if categories is None:
        if s.dtype == pl.Boolean:
            categories = np.array(["False", "True"])
        else:
            categories = np.array(sorted(s.drop_nulls().cast(pl.String).unique().to_list()))
    categories = np.asarray(categories).astype(str)
    k = len(categories)
    identity = np.arange(k, dtype=np.int64)
    codes = category_codes(s, categories)
    complete = bool(np.isfinite(codes).all())
    memo: dict[Any, Any] = cache if cache is not None else {}
    best: tuple[float, str | None, np.ndarray | None] = (-1.0, None, None)
    for name in numeric_cols:
        if name == cat_col or name not in df.columns:
            continue
        if ("x", name) not in memo:
            num = df.get_column(name)
            if num.dtype == pl.Boolean:
                num = num.cast(pl.Int8)
            if num.dtype.is_temporal():
                num = num.to_physical()
            memo[("x", name)] = num.cast(pl.Float64, strict=False).fill_null(np.nan)                 .to_numpy().astype(float)
        x = memo[("x", name)]
        ok = np.isfinite(codes) & np.isfinite(x)
        if ok.sum() < 3:
            continue
        if complete:
            # (every row has a category: the rows used are those where x is finite)
            if ("rank", name) not in memo:
                memo[("rank", name)] = stats.rankdata(x[ok])
            r = memo[("rank", name)]
        else:
            r = stats.rankdata(x[ok])
        c = codes[ok].astype(np.int64)
        tot = r.var()
        if tot <= 0:
            continue
        cnt = np.bincount(c, minlength=k).astype(float)
        sums = np.bincount(c, weights=r, minlength=k)
        means = np.where(cnt > 0, sums / np.maximum(cnt, 1.0), r.mean())
        eta2 = float(np.sum(cnt * (means - r.mean()) ** 2) / (len(r) * tot))
        if eta2 > best[0]:
            best = (eta2, name, means)
    if best[2] is None:
        perm = identity
    else:
        perm = np.argsort(best[2], kind="stable").astype(np.int64)
    out: tuple[Any, ...] = (perm,)
    if return_column:
        out += (best[1],)
    if return_strength:
        out += (max(best[0], 0.0),)
    return out if len(out) > 1 else perm


# ---------------------------------------------------------------------------------------------
# Per-column codecs
# ---------------------------------------------------------------------------------------------


class _Codec:
    kind: str

    #: rounding to the column's step keeps within the marginal's hard bounds
    #: (``io.values.inward``). Set by a fit under a minimum above 1 and stored as
    #: ``params["inward"]``; an encoding without it (a file written by an earlier engine, or a
    #: ``research`` fit) is decoded as before (ADR-0031: a file written earlier keeps the
    #: numbers it was written with; ``research`` stays bit for bit)
    inward: bool = False

    def __init__(self, col: ColumnSchema, marginal: MarginalModel) -> None:
        self.col = col
        self.marginal = marginal
        self.factor = 1.0   # Var(E[z | value]); 1 for continuous columns

    def estimate_factor(self, v: np.ndarray) -> None:
        """Set :attr:`factor` from observed values (no-op for continuous columns)."""

    def intervals(self, v: np.ndarray, parent: np.ndarray | None = None
                  ) -> tuple[np.ndarray, np.ndarray] | None:
        """Latent ``u``-intervals ``(lo, hi)`` of the finite entries of ``v``; ``None`` for a
        continuous codec (every interval has zero width)."""
        return None

    def values(self, s: pl.Series) -> np.ndarray:
        return column_to_values(s, self.col)

    def encode(self, v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Normal scores for non-NaN ``v`` (NaN entries returned as NaN)."""
        raise NotImplementedError

    def decode(self, z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def to_series(self, v: np.ndarray) -> pl.Series:
        return values_to_column(v, self.col,
                                bounds=hard_bounds(self.marginal) if self.inward else None)

    def params(self) -> dict[str, Any]:
        p: dict[str, Any] = {"column": self.col.name, "logical_type": str(self.col.logical_type),
                             "eps": EPS, "attenuation": self.factor}
        if self.inward:
            p["inward"] = True
        return p


class _PitCodec(_Codec):
    kind = KIND_PIT

    def encode(self, v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = np.full(v.shape[0], np.nan)
        ok = np.isfinite(v)
        out[ok] = _ndtri(np.asarray(self.marginal.cdf(v[ok]), dtype=float))
        return out

    def decode(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(self.marginal.ppf(_ndtr(z)), dtype=float)

    def intervals(self, v: np.ndarray, parent: np.ndarray | None = None
                  ) -> tuple[np.ndarray, np.ndarray] | None:
        x = v[np.isfinite(v)]
        hi = np.asarray(self.marginal.cdf(x), dtype=float)
        lo = np.minimum(np.asarray(self.marginal.cdf_left(x), dtype=float), hi)
        return lo, hi


def snap_to_support(x: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Each value at the nearest value of a sorted finite ``support`` (ties to the lower one),
    the value a finite-support marginal gives its rows to (``DiscreteEmpiricalMarginal``)."""
    v = np.asarray(support, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    j = np.clip(np.searchsorted(v, x), 0, v.size - 1)
    jl = np.maximum(j - 1, 0)
    return np.where(np.abs(x - v[jl]) <= np.abs(v[j] - x), v[jl], v[j])


class _RandomizedPitCodec(_PitCodec):
    kind = KIND_RANDOMIZED

    #: set by ``MixedEncoder.fit`` under a minimum above 1 for a finite-support marginal: the
    #: rows of a value it does not store are encoded at the value it gives them to (ADR-0031)
    snap_support: np.ndarray | None = None

    def encode(self, v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = np.full(v.shape[0], np.nan)
        ok = np.isfinite(v)
        x = v[ok]
        if self.snap_support is not None and x.size:
            x = snap_to_support(x, self.snap_support)
        hi = np.asarray(self.marginal.cdf(x), dtype=float)
        lo = np.minimum(np.asarray(self.marginal.cdf_left(x), dtype=float), hi)
        out[ok] = _ndtri(_jitter(lo, hi, rng))
        return out

    def intervals(self, v: np.ndarray, parent: np.ndarray | None = None
                  ) -> tuple[np.ndarray, np.ndarray] | None:
        x = v[np.isfinite(v)]
        hi = np.asarray(self.marginal.cdf(x), dtype=float)
        lo = np.minimum(np.asarray(self.marginal.cdf_left(x), dtype=float), hi)
        return lo, hi

    def estimate_factor(self, v: np.ndarray) -> None:
        if not np.isfinite(v).any():
            return
        lo, hi = self.intervals(v)  # type: ignore[misc]
        m = _truncated_mean(lo, hi)
        self.factor = float(np.clip(np.mean(m * m), 1e-6, 1.0))


class _FrequencyCodec(_Codec):
    kind = KIND_FREQUENCY

    def __init__(self, col: ColumnSchema, marginal: MarginalModel,
                 order: np.ndarray | None = None, order_by: str | None = None) -> None:
        super().__init__(col, marginal)
        self.labels, self.probs = self._table()
        k = len(self.probs)
        order = np.arange(k, dtype=np.int64) if order is None else np.asarray(order, np.int64)
        if sorted(order.tolist()) != list(range(k)):
            raise ValueError(f"category_order for {col.name!r} is not a permutation of 0..{k - 1}")
        self.order = order
        self.order_by = order_by
        self.order_strength = 0.0   # eta^2 of order_by (root priority for the Chow-Liu forest)
        self.position = np.empty(k, dtype=np.int64)
        self.position[order] = np.arange(k)
        p_perm = self.probs[order]
        self.upper = np.cumsum(p_perm)
        self.upper[-1] = 1.0
        self.lower = np.concatenate([[0.0], self.upper[:-1]])
        self.factor = _interval_factor(self.lower, self.upper)
        # conditional decode (set by set_conditional)
        self.parent: str | None = None
        self.cpt: np.ndarray | None = None
        self.parent_labels: np.ndarray | None = None
        self.cond_meta: dict[str, Any] = {}

    def label_array(self) -> np.ndarray:
        if self.labels is not None:
            return np.asarray(self.labels).astype(str)
        if len(self.probs) == 2:
            return np.array(["False", "True"])
        return np.arange(len(self.probs)).astype(str)

    def set_conditional(self, parent: str, cpt: np.ndarray, parent_labels: np.ndarray,
                        meta: dict[str, Any] | None = None) -> None:
        """Encode/decode conditionally on ``parent``: ``cpt[p, c] = P(self = c | parent = p)``
        over marginal codes. Conditional intervals use the same category order."""
        cpt = np.clip(np.asarray(cpt, dtype=float), 0.0, None)
        if cpt.ndim != 2 or cpt.shape[1] != len(self.probs):
            raise ValueError(f"conditional table for {self.col.name!r} has shape {cpt.shape}, "
                             f"expected (k_parent, {len(self.probs)})")
        sums = cpt.sum(axis=1, keepdims=True)
        cpt = np.where(sums > 0, cpt / np.where(sums > 0, sums, 1.0), self.probs)
        self.parent = parent
        self.cpt = cpt
        self.parent_labels = np.asarray(parent_labels).astype(str)
        self.cond_meta = dict(meta or {})
        upper = np.cumsum(cpt[:, self.order], axis=1)
        upper[:, -1] = 1.0
        self.cond_upper = upper
        self.cond_lower = np.concatenate([np.zeros((upper.shape[0], 1)), upper[:, :-1]], axis=1)

    def values(self, s: pl.Series) -> np.ndarray:
        return column_to_values(s, self.col, self.labels)

    def _parent_index(self, parent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pc = np.asarray(parent, dtype=float)
        okp = np.isfinite(pc)
        assert self.cpt is not None
        pi = np.clip(np.rint(pc[okp]), 0, self.cpt.shape[0] - 1).astype(np.int64)
        return okp, pi

    def _bounds(self, codes: np.ndarray, parent: np.ndarray | None
                ) -> tuple[np.ndarray, np.ndarray]:
        """Interval ``[lo, hi]`` per row of integer ``codes`` (conditional where the parent is
        observed, marginal otherwise)."""
        pos = self.position[codes]
        lo, hi = self.lower[pos].copy(), self.upper[pos].copy()
        if self.cpt is not None and parent is not None:
            okp, pi = self._parent_index(parent)
            lo[okp] = self.cond_lower[pi, pos[okp]]
            hi[okp] = self.cond_upper[pi, pos[okp]]
        return lo, hi

    def encode(self, v: np.ndarray, rng: np.random.Generator,
               parent: np.ndarray | None = None) -> np.ndarray:
        out = np.full(v.shape[0], np.nan)
        ok = np.isfinite(v)
        k = len(self.probs)
        codes = np.clip(np.rint(v[ok]), 0, k - 1).astype(np.int64)
        lo, hi = self._bounds(codes, None if parent is None else np.asarray(parent)[ok])
        out[ok] = _ndtri(_jitter(lo, hi, rng))
        return out

    def intervals(self, v: np.ndarray, parent: np.ndarray | None = None
                  ) -> tuple[np.ndarray, np.ndarray] | None:
        ok = np.isfinite(v)
        codes = np.clip(np.rint(v[ok]), 0, len(self.probs) - 1).astype(np.int64)
        par = None if parent is None or self.cpt is None else np.asarray(parent, float)[ok]
        return self._bounds(codes, par)

    def estimate_conditional_factor(self, v: np.ndarray, parent: np.ndarray) -> None:
        """Attenuation ``mean(E[z | interval]^2)`` over the intervals actually used."""
        ok = np.isfinite(v)
        if self.cpt is None or not ok.any():
            return
        codes = np.clip(np.rint(v[ok]), 0, len(self.probs) - 1).astype(np.int64)
        lo, hi = self._bounds(codes, np.asarray(parent, dtype=float)[ok])
        m = _truncated_mean(lo, hi)
        self.factor = float(np.clip(np.mean(m * m), 1e-6, 1.0))

    def decode(self, z: np.ndarray, parent: np.ndarray | None = None) -> np.ndarray:
        u = _ndtr(z)
        last = len(self.order) - 1
        pos = np.clip(np.searchsorted(self.upper, u, side="right"), 0, last)
        if self.cpt is not None and parent is not None:
            okp, pi = self._parent_index(parent)
            # per-row searchsorted(side="right"): number of upper bounds <= u
            cnt = np.sum(self.cond_upper[pi] <= u[okp, None], axis=1)
            pos[okp] = np.clip(cnt, 0, last)
        return self.order[pos].astype(float)

    def to_series(self, v: np.ndarray) -> pl.Series:
        return values_to_column(v, self.col, self.labels)

    def params(self) -> dict[str, Any]:
        p = super().params()
        p["n_categories"] = len(self.order)
        p["category_order"] = [int(i) for i in self.order]
        if self.order_by is not None:
            p["order_by"] = self.order_by
        if self.parent is not None:
            p["conditional"] = {"kind": KIND_CPT_TREE, "parent": self.parent, **self.cond_meta}
        return p

    def _table(self) -> tuple[np.ndarray | None, np.ndarray]:
        return _category_table(self.marginal, self.col)


def _finite_support(marginal: MarginalModel) -> tuple[np.ndarray, np.ndarray] | None:
    """``(values, probabilities)`` of a finite-support marginal, else ``None``."""
    vals = getattr(marginal, "values", None)
    probs = getattr(marginal, "probs", None)
    if vals is None or probs is None or np.size(vals) != np.size(probs) or np.size(vals) < 2:
        return None
    p = np.clip(np.asarray(probs, dtype=float), 0.0, None)
    if not np.isfinite(p.sum()) or p.sum() <= 0:
        return None
    return np.asarray(vals, dtype=float), p / p.sum()


#: quantile levels probed for the CDF jumps of a marginal without a finite support
ATOM_PROBE_LEVELS = 2049
#: narrowest latent interval reported as an atom
MIN_ATOM_WIDTH = 1e-9
#: latent levels at which ``MixedEncoder.latent_values`` tabulates a quantile function
VALUE_LEVELS = 1025


def marginal_atoms(marginal: MarginalModel) -> tuple[np.ndarray, np.ndarray] | None:
    """``(lower, upper)`` latent ``u``-intervals of the values a numeric marginal ties (the
    jumps ``[F(x-), F(x)]`` of its CDF), in increasing order; ``None`` when it has none. A
    finite-support marginal gives every support value. Any other marginal is probed at
    ``ATOM_PROBE_LEVELS`` quantile levels, which finds every jump wider than their spacing
    (a plateau of a quantile grid, the spike of a zero-inflated amount)."""
    fs = _finite_support(marginal)
    if fs is not None:
        x = np.unique(fs[0])
    else:
        u = (np.arange(ATOM_PROBE_LEVELS) + 0.5) / ATOM_PROBE_LEVELS
        x = np.unique(np.asarray(marginal.ppf(u), dtype=float))
    x = x[np.isfinite(x)]
    if not x.size:
        return None
    hi = np.clip(np.asarray(marginal.cdf(x), dtype=float), 0.0, 1.0)
    lo = np.clip(np.minimum(np.asarray(marginal.cdf_left(x), dtype=float), hi), 0.0, 1.0)
    lo = np.maximum(lo, np.concatenate([[0.0], np.maximum.accumulate(hi)[:-1]]))
    keep = hi - lo > MIN_ATOM_WIDTH
    return (lo[keep], hi[keep]) if keep.any() else None


def merge_beyond(atoms: tuple[np.ndarray, np.ndarray], marginal: MarginalModel,
                 edges: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """The atoms ``(lower, upper)`` of a count column with those beyond its ``m``-th lowest and
    ``m``-th highest value (``edges``) made one atom with the value at the edge (ADR-0031).
    The latent scores see the ``m - 1`` most extreme values on each side by rank only, at the
    ``m``-th: no row is encoded beyond it, and a joint model that stores a share per atom
    (``models.chain``) would never generate the marginal's values there. The merged atom is
    "the ``m``-th value or beyond"; where in it a draw lies, the marginal decides."""
    lower, upper = (np.asarray(a, dtype=np.float64) for a in atoms)
    if lower.size < 2:
        return lower, upper
    u_lo = float(np.asarray(marginal.cdf_left(np.array([float(edges[0])])), dtype=float)[0])
    u_hi = float(np.asarray(marginal.cdf(np.array([float(edges[1])])), dtype=float)[0])
    tol = 1e-12
    first = int(np.searchsorted(upper, u_lo + tol, side="right"))   # first atom a row reaches
    last = int(np.searchsorted(lower, u_hi - tol, side="left")) - 1  # last atom a row reaches
    first = min(max(first, 0), lower.size - 1)
    last = min(max(last, 0), lower.size - 1)
    if last < first:
        return lower, upper
    lo = np.concatenate([[lower[0]], lower[first + 1:last + 1]])
    hi = np.concatenate([upper[first:last], [upper[-1]]])
    if last == first:
        lo, hi = lower[:1], upper[-1:]
    return lo, hi


def is_tree_ordinal(col: ColumnSchema, marginal: MarginalModel) -> bool:
    """A heavily tied low-cardinality ordinal: a discrete column with a finite-support marginal
    of at most ``MAX_TREE_ORDINAL_LEVELS`` values whose most frequent value has at least
    ``MIN_TREE_ORDINAL_TOP_SHARE`` of the mass (e.g. repayment-status codes)."""
    if col.logical_type != LogicalType.DISCRETE:
        return False
    fs = _finite_support(marginal)
    return fs is not None and fs[0].size <= MAX_TREE_ORDINAL_LEVELS \
        and float(fs[1].max()) >= MIN_TREE_ORDINAL_TOP_SHARE


class _OrdinalCodec(_FrequencyCodec):
    """A tied low-cardinality discrete column encoded as frequency intervals over its finite
    support in natural (numeric) order. Unconditionally these are exactly the randomized-PIT
    intervals ``[F(x-), F(x)]``; the point is that the column can join the Chow-Liu forest and
    be decoded through ``P(child | parent)``, which carries the heavily tied, often
    non-monotone contingency structure a single Gaussian latent cannot. Internally values are
    support codes (``values``/``decode``); ``to_series`` maps them back to numbers. Spec kind
    stays ``"randomized_pit"`` with ``params["ordinal_tree"] = True``."""

    kind = KIND_RANDOMIZED

    def __init__(self, col: ColumnSchema, marginal: MarginalModel) -> None:
        fs = _finite_support(marginal)
        if fs is None:
            raise ValueError(f"ordinal tree encoding for {col.name!r} needs a finite-support "
                             f"marginal")
        self.support = fs[0]
        super().__init__(col, marginal)

    def _table(self) -> tuple[np.ndarray | None, np.ndarray]:
        fs = _finite_support(self.marginal)
        assert fs is not None
        labels = np.array([str(int(v)) if float(v).is_integer() else repr(float(v))
                           for v in fs[0]])
        return labels, fs[1]

    def values(self, s: pl.Series) -> np.ndarray:
        x = column_to_values(s, self.col)
        out = np.full(x.shape[0], np.nan)
        ok = np.isfinite(x)
        sup = self.support
        j = np.clip(np.searchsorted(sup, x[ok]), 1, sup.size - 1)
        nearer_left = np.abs(x[ok] - sup[j - 1]) <= np.abs(sup[j] - x[ok])
        out[ok] = np.where(nearer_left, j - 1, j)
        return out

    def to_series(self, v: np.ndarray) -> pl.Series:
        ok = np.isfinite(v)
        x = np.full(v.shape[0], np.nan)
        x[ok] = self.support[np.clip(np.rint(v[ok]), 0, self.support.size - 1).astype(np.int64)]
        return values_to_column(x, self.col)

    def params(self) -> dict[str, Any]:
        p = super().params()
        p["ordinal_tree"] = True
        return p


def _codec_class(col: ColumnSchema) -> type[_Codec]:
    lt = col.logical_type
    if lt in _CONTINUOUS:
        return _PitCodec
    if lt == LogicalType.DISCRETE:
        return _RandomizedPitCodec
    if lt in _CATEGORY:
        return _FrequencyCodec
    raise ValueError(f"column {col.name!r} has logical type {lt!s}, which is not encodable")


# ---------------------------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------------------------


class MixedEncoder:
    """Bidirectional map between a mixed-type table and latent normal scores (see module doc)."""

    latent_columns: list[str]

    def __init__(self, codecs: list[_Codec], missing_rates: dict[str, float]) -> None:
        self._codecs = codecs
        self._moments: LatentMoments | None = None
        self.columns = [c.col.name for c in codecs]
        self.missing_rates = dict(missing_rates)
        self.missing_columns = [n for n in self.columns if n in self.missing_rates]
        self.latent_columns = self.columns + [missing_name(n) for n in self.missing_columns]
        by_name = {c.col.name: c for c in codecs}
        for child, parent in self.conditional_parents.items():
            if parent not in by_name:
                raise ValueError(f"conditional parent {parent!r} of {child!r} is not an "
                                 f"encoded column")
        pos = {n: j for j, n in enumerate(self.columns)}
        self._decode_order = [pos[n] for n in tree_order(self.columns,
                                                         self.conditional_parents)]

    @property
    def marginals(self) -> dict[str, MarginalModel]:
        """The marginal model of every encoded column."""
        return {c.col.name: c.marginal for c in self._codecs}

    @property
    def inward_bounds(self) -> dict[str, tuple[float, float] | None]:
        """The hard bounds that rounding keeps within, for the columns whose encoding is
        marked ``inward`` (:attr:`_Codec.inward`)."""
        return {c.col.name: hard_bounds(c.marginal) for c in self._codecs if c.inward}

    @property
    def conditional_parents(self) -> dict[str, str]:
        """``{child: parent}`` of the conditional (Chow-Liu) forest; empty when off."""
        return {c.col.name: c.parent for c in self._codecs
                if isinstance(c, _FrequencyCodec) and c.parent is not None}

    @property
    def latent_attenuation(self) -> np.ndarray:
        """Per-latent-column attenuation factors ``a`` (see module doc), for
        ``GaussianCopula.fit(..., attenuation=...)``. On an encoder built by :meth:`fit` the
        returned array also carries the rank moments (``.moments``, a :class:`LatentMoments`),
        which the copula then uses instead of the first-order product correction."""
        out = [c.factor * (1.0 - self.missing_rates.get(c.col.name, 0.0)) for c in self._codecs]
        for name in self.missing_columns:
            r = self.missing_rates[name]
            out.append(_interval_factor(np.array([0.0, 1.0 - r]), np.array([1.0 - r, 1.0])))
        arr = np.asarray(out, dtype=float).view(AttenuationFactors)
        arr.moments = self._moments
        return arr

    @property
    def latent_hermite(self) -> LatentMoments | None:
        """The :class:`LatentMoments` of the fit data (``None`` after :meth:`from_specs`), for
        ``GaussianCopula.fit(..., hermite=...)``."""
        return self._moments

    @property
    def latent_atoms(self) -> dict[str, LatentAtoms]:
        """The tied values of each latent column as latent intervals (:class:`LatentAtoms`),
        keyed by latent column name; a column without ties is absent. Read-only: everything
        comes from the marginals, conditional tables and missing rates the encoder already
        holds, so it is the same after :meth:`from_specs`."""
        out: dict[str, LatentAtoms] = {}
        by_name = {c.col.name: c for c in self._codecs}
        for codec in self._codecs:
            name = codec.col.name
            if isinstance(codec, _FrequencyCodec):
                lower, upper = codec.lower[None, :], codec.upper[None, :]
                parent = by_name.get(codec.parent) if codec.parent is not None else None
                if codec.cpt is not None and isinstance(parent, _FrequencyCodec):
                    # conditional rows are stored by parent code; list them in latent order
                    lower = np.vstack([codec.cond_lower[parent.order], lower])
                    upper = np.vstack([codec.cond_upper[parent.order], upper])
                out[name] = LatentAtoms(lower.copy(), upper.copy(),
                                        not isinstance(codec, _OrdinalCodec),
                                        codec.parent if lower.shape[0] > 1 else None)
            else:
                found = marginal_atoms(codec.marginal)
                if found is not None:
                    out[name] = LatentAtoms(found[0][None, :], found[1][None, :], False)
        for name in self.missing_columns:
            r = self.missing_rates[name]
            out[missing_name(name)] = LatentAtoms(np.array([[0.0, 1.0 - r]]),
                                                  np.array([[1.0 - r, 1.0]]), True)
        return out

    @property
    def fitted_atoms(self) -> dict[str, LatentAtoms]:
        """:attr:`latent_atoms` as the scores of the fit data hold them, for a joint model fitted
        on those scores (``models.chain``): under a minimum above 1 the scores of a count
        column see its ``m - 1`` most extreme values on each side at the ``m``-th (ADR-0031),
        so the atoms beyond the ``m``-th value are one atom with it (:func:`merge_beyond`).
        Only on an encoder built by :meth:`fit`; after :meth:`from_specs`, and under
        ``research``, it is :attr:`latent_atoms`."""
        out = self.latent_atoms
        for codec in self._codecs:
            edges = getattr(codec, "rank_edges", None)
            a = out.get(codec.col.name)
            if edges is None or a is None or a.lower.shape[0] != 1:
                continue
            lo, hi = merge_beyond((a.lower[0], a.upper[0]), codec.marginal, edges)
            out[codec.col.name] = LatentAtoms(lo[None, :], hi[None, :], a.nominal, a.parent)
        return out

    @property
    def latent_values(self) -> dict[str, np.ndarray]:
        """The quantile function of each numeric latent column at ``VALUE_LEVELS`` evenly
        spaced latent levels ``(k + 1/2) / n``: the data value a latent ``u`` decodes to.
        Read-only and a function of the marginals alone. It lets a joint model relate columns
        on their common scale (``models.chain`` finds rows where one column equals another).
        Categories, tied ordinals in the conditional forest and indicators are absent."""
        u = (np.arange(VALUE_LEVELS) + 0.5) / VALUE_LEVELS
        return {c.col.name: np.asarray(c.marginal.ppf(u), dtype=float) for c in self._codecs
                if not isinstance(c, _FrequencyCodec)}

    def _fit_moments(self, df: pl.DataFrame) -> LatentMoments | None:
        """Mid-rank Hermite coefficients and observed mid-rank covariances (see
        :class:`LatentMoments`). Missing rows contribute zero (centred) mid-rank, and each
        column's coefficients are scaled by its observed fraction to match."""
        if not self._codecs or df.height == 0                 or any(c.col.name not in df.columns for c in self._codecs):
            return None
        n = df.height
        coefs: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        values = {c.col.name: c.values(df.get_column(c.col.name)) for c in self._codecs}
        for codec in self._codecs:
            v = values[codec.col.name]
            parent = None
            if isinstance(codec, _FrequencyCodec) and codec.parent is not None:
                parent = values[codec.parent]
            ok = np.isfinite(v)
            g = np.zeros(n)
            gamma = np.zeros(HERMITE_TERMS)
            if ok.any():
                lo, hi = codec.intervals(v, parent)  # type: ignore[misc]
                g[ok] = mid_ranks(lo, hi) - 0.5
                gamma = rank_moments(lo, hi, partition=parent is None) * float(ok.mean())
            coefs.append(gamma)
            cols.append(g)
        for name in self.missing_columns:
            r = self.missing_rates[name]
            miss = null_mask(df.get_column(name))
            lo, hi = np.where(miss, 1.0 - r, 0.0), np.where(miss, 1.0, 1.0 - r)
            coefs.append(rank_moments(lo, hi))
            cols.append(mid_ranks(lo, hi) - 0.5)
        g_all = np.column_stack(cols)
        return LatentMoments(np.vstack(coefs), g_all.T @ g_all / n)

    @property
    def category_orders(self) -> dict[str, list[int]]:
        return {c.col.name: [int(i) for i in c.order] for c in self._codecs
                if isinstance(c, _FrequencyCodec) and not isinstance(c, _OrdinalCodec)}

    # -- construction --------------------------------------------------------------------
    @classmethod
    def fit(cls, df: pl.DataFrame, columns: list[ColumnSchema],
            marginals: dict[str, MarginalModel], policy: DisclosurePolicySpec,
            rng: np.random.Generator, *, order_categories: bool = True,
            conditional: bool = True, max_parent_levels: int = MAX_PARENT_LEVELS,
            min_mi: float = MIN_MI, pseudo_count: float = PSEUDO_COUNT,
            tree_ordinals: bool = False, separate: tuple[str, ...] | list[str] = (),
            support: Any = None) -> MixedEncoder:
        """Build the encoder for the columns in ``columns`` that have a marginal.

        With ``conditional=True`` (default) categorical/boolean columns get a Chow-Liu forest
        and conditional-interval encoding (see the module doc); ``max_parent_levels``,
        ``min_mi`` (nats, above the plug-in bias) and ``pseudo_count`` tune it.
        ``tree_ordinals=True`` (opt-in) also lets heavily tied low-cardinality discrete
        columns (:func:`is_tree_ordinal`) join that forest; those left outside it keep the
        plain randomized PIT. On UCI credit-default it reproduces the PAY_* contingency
        tables (mutual information) but the Rosenblatt children lose rank dependence with
        the numeric columns, so it is off by default. ``conditional=False`` keeps the plain frequency-interval
        encoding. ``rng`` is accepted for interface symmetry; fitting is deterministic.
        ``separate`` names columns whose conditional forest is learned apart from the other
        columns': none of them is the parent or the child of a column outside it (the
        conditioning columns of a panel fill, which are given at generation and so may not
        be encoded given a column that is drawn, ADR-0030).
        """
        used = [c for c in columns if c.name in marginals]
        numeric = [c.name for c in used if c.logical_type in _NUMERIC]
        ranked: dict[Any, Any] = {}     # numeric columns of df, ranked once for every order
        codecs: list[_Codec] = []
        rates: dict[str, float] = {}
        for col in used:
            m = marginals[col.name]
            klass = _codec_class(col)
            if klass is _FrequencyCodec:
                order, by, eta2 = None, None, 0.0
                if order_categories and col.logical_type == LogicalType.CATEGORICAL \
                        and col.name in df.columns:
                    labels, _ = _category_table(m, col)
                    order, by, eta2 = order_categories_by(df, col.name, numeric,
                                                          categories=labels, return_column=True,
                                                          return_strength=True, cache=ranked)
                codecs.append(_FrequencyCodec(col, m, order, by))
                codecs[-1].order_strength = float(eta2)  # type: ignore[attr-defined]
            elif conditional and tree_ordinals and is_tree_ordinal(col, m)                     and col.name in df.columns:
                oc = _OrdinalCodec(col, m)
                _, _, eta2 = order_categories_by(df, col.name, numeric, categories=oc.labels,
                                                 return_column=True, return_strength=True)
                oc.order_strength = float(eta2)
                codecs.append(oc)
            else:
                codecs.append(klass(col, m))
            if col.name in df.columns:
                codecs[-1].estimate_factor(codecs[-1].values(df.get_column(col.name)))
                if (count_minimum(policy) > 1 and bool(getattr(m, "discrete", False))
                        and not isinstance(codecs[-1], _FrequencyCodec)):
                    # a count column's m-th lowest and highest values, the edges the latent
                    # scores bring the most extreme rows to (ADR-0031; ``latent_atoms``)
                    v = codecs[-1].values(df.get_column(col.name))
                    v = v[np.isfinite(v)]
                    fs = _finite_support(m)
                    if fs is not None and isinstance(codecs[-1], _RandomizedPitCodec):
                        # a value the support does not store is encoded where its rows go
                        codecs[-1].snap_support = np.sort(fs[0])
                        v = snap_to_support(v, codecs[-1].snap_support)
                    if support is not None and support.counts_units:
                        at = np.isfinite(codecs[-1].values(df.get_column(col.name)))
                        r = support.take(at).rank_only(v)
                    else:
                        r = rank_only(v, policy)
                    if r.size:
                        codecs[-1].rank_edges = (float(r.min()), float(r.max()))  # type: ignore[attr-defined]
            codecs[-1].factor = coarsen(codecs[-1].factor, policy)
            if (count_minimum(policy) > 1 and hard_bounds(m) is not None
                    and type(codecs[-1]).to_series is _Codec.to_series):
                codecs[-1].inward = True
            observed = 0.0
            if col.name in df.columns and df.height > 0:
                # the stored-count rule (ADR-0031): none below the minimum, multiples of it
                empty = null_mask(df.get_column(col.name))
                observed = (support.stored_share(empty, df.height)
                            if support is not None and support.counts_units
                            else stored_share(int(empty.sum()), df.height, policy))
            # a share of empty cells below the minimum is none: no indicator (ADR-0031)
            nf = col.null_fraction if col.null_fraction * max(df.height, 1) >=                 count_minimum(policy) else 0.0
            if support is not None and support.counts_units and col.name in df.columns:
                # (ADR-0029: the empty cells of few privacy units are none, whatever share of
                # the rows the schema counted)
                nf = 0.0
            if nf > 0 or observed > 0:
                rate = observed if observed > 0 else nf
                rate = float(np.clip(coarsen(float(rate), policy), 1e-12, 1.0 - 1e-12))
                rates[col.name] = rate
        if conditional:
            apart = set(separate)
            for group in ([c for c in codecs if c.col.name in apart],
                          [c for c in codecs if c.col.name not in apart]) if apart else (codecs,):
                _attach_tree(group, df, policy, max_parent_levels=max_parent_levels,
                             min_mi=min_mi, pseudo_count=pseudo_count, support=support)
            _untree_ordinals(codecs, df, policy)
        enc = cls(codecs, rates)
        enc._moments = enc._fit_moments(df)
        return enc

    # -- encode / decode -----------------------------------------------------------------
    def encode(self, df: pl.DataFrame, rng: np.random.Generator,
               policy: DisclosurePolicySpec | None = None, support: Any = None
               ) -> np.ndarray:
        """(n, d) latent normal scores in ``latent_columns`` order.

        Missing values get an independent ``N(0, 1)`` latent score (see module doc). With a
        ``policy`` (the fit), the rows of a conditionally encoded child whose cell the
        conditional table dropped (fewer rows than the minimum in the level's suppressed
        cells together, ADR-0031) are encoded as rows of the level's kept cells, drawn in
        proportion to their counts: the table counts them there, and the joint model fitted
        on these scores then sees nothing of the dropped cells either. ``support`` (the fit's,
        aligned with ``df``) drops the cells too few privacy units hold too (ADR-0029).
        """
        n = df.height
        z = np.empty((n, len(self.latent_columns)), dtype=np.float64)
        null_masks: dict[str, np.ndarray] = {}
        values = {c.col.name: c.values(df.get_column(c.col.name)) for c in self._codecs}
        for j, codec in enumerate(self._codecs):
            s = df.get_column(codec.col.name)
            v = values[codec.col.name]
            if isinstance(codec, _FrequencyCodec) and codec.parent is not None:
                if policy is not None:
                    v = _kept_cells(v, values[codec.parent], len(codec.probs), policy,
                                    codec.col.name, support)
                zj = codec.encode(v, rng, parent=values[codec.parent])
            else:
                zj = codec.encode(v, rng)
            bad = ~np.isfinite(zj)
            if bad.any():
                zj[bad] = rng.standard_normal(int(bad.sum()))
            z[:, j] = zj
            null_masks[codec.col.name] = null_mask(s)
        base = len(self._codecs)
        for i, name in enumerate(self.missing_columns):
            rate = self.missing_rates[name]
            miss = null_masks[name]
            lo = np.where(miss, 1.0 - rate, 0.0)
            hi = np.where(miss, 1.0, 1.0 - rate)
            z[:, base + i] = _ndtri(_jitter(lo, hi, rng))
        return z

    def encode_columns(self, df: pl.DataFrame, names: list[str] | tuple[str, ...],
                       rng: np.random.Generator) -> np.ndarray:
        """(n, ``len(names)``) latent scores of the latent columns ``names``, in that order,
        as :meth:`encode` gives them: the same codecs, the same ``N(0, 1)`` score for a
        missing value, the same jitter inside a missingness indicator's interval, drawn from
        ``rng`` in the order :meth:`encode` draws them (encoded columns in latent order, then
        the indicators), so ``encode_columns(df, latent_columns, rng)`` is ``encode(df, rng)``.

        ``df`` needs every column named and, for an indicator ``"__missing__<col>"``, the
        column ``<col>``. A conditionally encoded column is refused unless its parent is among
        ``names``: its interval depends on the parent's value, which would not be given (the
        conditioning columns of a conditional draw, ADR-0030)."""
        names = [str(c) for c in names]
        unknown = [c for c in names if c not in self.latent_columns]
        if unknown:
            raise ValueError(f"not latent columns of the encoder: {unknown}")
        if len(set(names)) != len(names):
            raise ValueError(f"a column is named more than once: {names}")
        want = set(names)
        parents = self.conditional_parents
        outside = {c: parents[c] for c in names if c in parents and parents[c] not in want}
        if outside:
            raise ValueError(f"encoded conditionally on a column that is not among the columns "
                             f"given: {outside}")
        out: dict[str, np.ndarray] = {}
        values = {c.col.name: c.values(df.get_column(c.col.name)) for c in self._codecs
                  if c.col.name in want}
        for codec in self._codecs:
            name = codec.col.name
            if name not in want:
                continue
            v = values[name]
            if isinstance(codec, _FrequencyCodec) and codec.parent is not None:
                zj = codec.encode(v, rng, parent=values[codec.parent])
            else:
                zj = codec.encode(v, rng)
            bad = ~np.isfinite(zj)
            if bad.any():
                zj[bad] = rng.standard_normal(int(bad.sum()))
            out[name] = zj
        for name in self.missing_columns:
            if missing_name(name) not in want:
                continue
            rate = self.missing_rates[name]
            miss = null_mask(df.get_column(name))
            lo = np.where(miss, 1.0 - rate, 0.0)
            hi = np.where(miss, 1.0, 1.0 - rate)
            out[missing_name(name)] = _ndtri(_jitter(lo, hi, rng))
        if not names:
            return np.empty((df.height, 0), dtype=np.float64)
        return np.column_stack([out[c] for c in names]).astype(np.float64, copy=False)

    def decode(self, z: np.ndarray, rng: np.random.Generator | None = None) -> pl.DataFrame:
        """Latent scores -> table in source dtypes, with nulls applied from the indicators.

        ``rng`` is accepted for interface symmetry; decoding is deterministic.
        """
        z = np.asarray(z, dtype=np.float64)
        if z.ndim != 2 or z.shape[1] != len(self.latent_columns):
            raise ValueError(f"expected latent array of shape (n, {len(self.latent_columns)}), "
                             f"got {z.shape}")
        idx = {name: j for j, name in enumerate(self.latent_columns)}
        decoded: dict[str, np.ndarray] = {}
        for j in self._decode_order:      # parents before children
            codec = self._codecs[j]
            if isinstance(codec, _FrequencyCodec) and codec.parent is not None:
                v = codec.decode(z[:, j], parent=decoded[codec.parent])
            else:
                v = codec.decode(z[:, j])
            name = codec.col.name
            if name in self.missing_rates:
                thr = special.ndtri(1.0 - self.missing_rates[name])
                v = np.where(z[:, idx[missing_name(name)]] > thr, np.nan, v)
            decoded[name] = v
        return pl.DataFrame([c.to_series(decoded[c.col.name]) for c in self._codecs])

    # -- serialisation -------------------------------------------------------------------
    def to_specs(self, store: ArrayStore) -> dict[str, ModelSpec]:
        """Encoding specs keyed by column name, plus missingness specs keyed by
        ``"__missing__<col>"`` (each spec's ``params["column"]`` names the source column, so
        callers can file them under ``manifest.model.missingness[<col>]``; see
        :func:`split_specs`).

        A conditionally encoded child keeps kind ``"frequency_interval"`` and adds
        ``params["conditional"] = {"kind": "cpt_tree", "parent", "pseudo_count",
        "mutual_information", "backed_off_levels"}`` plus three arrays written to ``store``:
        ``cpt`` (float64 ``(k_parent, k_child)``, ``P(child | parent)`` over marginal codes),
        ``cpt_parent_labels`` and ``cpt_child_labels`` (the marginal labels both axes align
        with, including ``"__other__"``). The forest is the union of the children's parent
        links, so it round-trips through ``manifest.model.encodings`` and the container.
        Unconditional encodings write no arrays."""
        specs: dict[str, ModelSpec] = {}
        for codec in self._codecs:
            arrays: dict[str, str] = {}
            if isinstance(codec, _FrequencyCodec) and codec.cpt is not None:
                base = f"encoding.{codec.col.name}"
                arrays = {
                    "cpt": store.put(f"{base}.cpt", codec.cpt),
                    "cpt_parent_labels": store.put(f"{base}.cpt_parent_labels",
                                                   np.asarray(codec.parent_labels, dtype=str)),
                    "cpt_child_labels": store.put(f"{base}.cpt_child_labels",
                                                  codec.label_array()),
                }
            specs[codec.col.name] = ModelSpec(kind=codec.kind, params=codec.params(),
                                              arrays=arrays)
        for name in self.missing_columns:
            specs[missing_name(name)] = ModelSpec(
                kind=KIND_MISSING,
                params={"column": name, "rate": float(self.missing_rates[name]),
                        "latent_column": missing_name(name)})
        return specs

    @classmethod
    def from_specs(cls, specs: dict[str, ModelSpec], marginals: dict[str, MarginalModel],
                   columns: list[ColumnSchema], store: ArrayStore | None = None) -> MixedEncoder:
        """Restore from specs. Specs are matched by ``kind`` and ``params["column"]``, so
        either the merged dict from :meth:`to_specs` or ``{**encodings, **missingness}`` with
        missingness re-keyed works; ``list(specs.values())`` order does not matter."""
        enc: dict[str, ModelSpec] = {}
        miss: dict[str, ModelSpec] = {}
        for key, spec in specs.items():
            target = str(spec.params.get("column", key))
            if spec.kind == KIND_MISSING:
                miss[target] = spec
            else:
                enc[target] = spec
        codecs: list[_Codec] = []
        for col in columns:
            cspec = enc.get(col.name)
            if cspec is None:
                continue
            if col.name not in marginals:
                raise ValueError(f"no marginal for encoded column {col.name!r}")
            m = marginals[col.name]
            if cspec.kind == KIND_PIT:
                codecs.append(_PitCodec(col, m))
            elif cspec.kind == KIND_RANDOMIZED and cspec.params.get("ordinal_tree"):
                codecs.append(_OrdinalCodec(col, m))
            elif cspec.kind == KIND_RANDOMIZED:
                codecs.append(_RandomizedPitCodec(col, m))
            elif cspec.kind == KIND_FREQUENCY:
                order = cspec.params.get("category_order")
                by = cspec.params.get("order_by")
                codecs.append(_FrequencyCodec(col, m, None if order is None else
                                              np.asarray(order, dtype=np.int64),
                                              None if by is None else str(by)))
            else:
                raise ValueError(f"unknown encoding kind {cspec.kind!r} for {col.name!r}")
            if "attenuation" in cspec.params:
                codecs[-1].factor = float(cspec.params["attenuation"])  # type: ignore[arg-type]
            codecs[-1].inward = bool(cspec.params.get("inward", False))
        _restore_tree(codecs, enc, store)
        names = {c.col.name for c in codecs}
        rates = {c: float(s.params["rate"]) for c, s in miss.items() if c in names}
        return cls(codecs, rates)


def _attach_tree(codecs: list[_Codec], df: pl.DataFrame, policy: DisclosurePolicySpec, *,
                 max_parent_levels: int, min_mi: float, pseudo_count: float,
                 support: Any = None) -> None:
    """Learn the Chow-Liu forest over the categorical codecs and make children conditional."""
    cats = [c for c in codecs if isinstance(c, _FrequencyCodec) and c.col.name in df.columns]
    if len(cats) < 2 or df.height == 0:
        return
    codes = {c.col.name: c.values(df.get_column(c.col.name)) for c in cats}
    probs = {c.col.name: c.probs for c in cats}
    priority = {c.col.name: c.order_strength for c in cats}
    tables = fit_cpt_tree(codes, probs, policy, max_parent_levels=max_parent_levels,
                          min_mi=min_mi, pseudo_count=pseudo_count, root_priority=priority,
                          support=support)
    by_name = {c.col.name: c for c in cats}
    for child, t in tables.items():
        codec, parent = by_name[child], by_name[t.parent]
        codec.set_conditional(t.parent, t.probs, parent.label_array(), {
            "pseudo_count": float(t.pseudo_count),
            "mutual_information": float(t.mutual_information),
            "backed_off_levels": int(t.backed_off.sum())})
        codec.estimate_conditional_factor(codes[child], codes[t.parent])
        codec.factor = coarsen(codec.factor, policy)


def _untree_ordinals(codecs: list[_Codec], df: pl.DataFrame,
                     policy: DisclosurePolicySpec) -> None:
    """Ordinal codecs that ended up outside the forest revert to the plain randomized PIT
    (identical intervals, unchanged spec)."""
    linked = {c.parent for c in codecs if isinstance(c, _FrequencyCodec) and c.parent}
    for i, c in enumerate(codecs):
        if isinstance(c, _OrdinalCodec) and c.parent is None and c.col.name not in linked:
            plain = _RandomizedPitCodec(c.col, c.marginal)
            plain.estimate_factor(plain.values(df.get_column(c.col.name)))
            plain.factor = coarsen(plain.factor, policy)
            codecs[i] = plain


def _restore_tree(codecs: list[_Codec], enc: dict[str, ModelSpec],
                  store: ArrayStore | None) -> None:
    """Re-attach conditional tables recorded in the children's encoding specs."""
    by_name = {c.col.name: c for c in codecs}
    for codec in codecs:
        spec = enc[codec.col.name]
        cond = spec.params.get("conditional")
        if not isinstance(codec, _FrequencyCodec) or not isinstance(cond, dict):
            continue
        name = codec.col.name
        if cond.get("kind", KIND_CPT_TREE) != KIND_CPT_TREE:
            raise ValueError(f"unknown conditional kind {cond.get('kind')!r} for {name!r}")
        if store is None:
            raise ValueError(f"encoding for {name!r} is conditional; an ArrayStore is required")
        parent = str(cond["parent"])
        pcodec = by_name.get(parent)
        if not isinstance(pcodec, _FrequencyCodec):
            raise ValueError(f"conditional parent {parent!r} of {name!r} is not an encoded "
                             f"categorical column")
        cpt = np.asarray(store.get(spec.arrays["cpt"]), dtype=float)
        plabels = np.asarray(store.get(spec.arrays["cpt_parent_labels"])).astype(str)
        clabels = np.asarray(store.get(spec.arrays["cpt_child_labels"])).astype(str)
        if list(plabels) != list(pcodec.label_array()) \
                or list(clabels) != list(codec.label_array()):
            raise ValueError(f"conditional table labels for {name!r} do not match the "
                             f"marginal labels")
        meta = {k: v for k, v in cond.items() if k not in ("kind", "parent")}
        codec.set_conditional(parent, cpt, plabels, meta)


def split_specs(specs: dict[str, ModelSpec]) -> tuple[dict[str, ModelSpec],
                                                       dict[str, ModelSpec]]:
    """Split :meth:`MixedEncoder.to_specs` output into ``(encodings, missingness)`` both keyed
    by source column name (for ``manifest.model.encodings`` / ``.missingness``)."""
    enc: dict[str, ModelSpec] = {}
    miss: dict[str, ModelSpec] = {}
    for key, spec in specs.items():
        col = str(spec.params.get("column", key))
        (miss if spec.kind == KIND_MISSING else enc)[col] = spec
    return enc, miss
