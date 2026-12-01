from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest
from scipy import special, stats

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import OTHER, coarsen, quantile_levels, resolve_policy
from ectype.fingerprint.schema import ColumnSchema, ModelSpec
from ectype.io.values import category_codes
from ectype.models.base import MARGINALS, marginal_from_spec
from ectype.models.marginals import (
    CategoricalMarginal,
    DiscreteEmpiricalMarginal,
    EmpiricalMarginal,
    MixedMarginal,
    NegBinomMarginal,
    PoissonMarginal,
    detect_granularity,
)
from ectype.profiling.univariate import fit_categorical, fit_marginal
from ectype.rng import stream
from ectype.types import LogicalType

CONT = ColumnSchema(name="x", logical_type=LogicalType.CONTINUOUS, physical_dtype="Float64")
DISC = ColumnSchema(name="k", logical_type=LogicalType.DISCRETE, physical_dtype="Int64",
                    integer_valued=True)
STD = resolve_policy("standard")

CONTINUOUS_DATA = {
    "normal": lambda r: r.normal(3.0, 2.0, 2000),
    "lognormal": lambda r: r.lognormal(0.5, 0.7, 2000),
    "gamma": lambda r: r.gamma(2.0, 1.5, 2000),
    "beta": lambda r: r.beta(2.0, 3.0, 2000),
    "uniform": lambda r: r.uniform(-1.0, 4.0, 2000),
    "empirical": lambda r: np.r_[r.normal(0, 1, 1000), r.exponential(2.0, 1000) + 4],
}
DISCRETE_DATA = {
    "poisson": lambda r: r.poisson(3.5, 2000).astype(float),
    "negbinom": lambda r: r.negative_binomial(2, 0.3, 2000).astype(float),
    "discrete_empirical": lambda r: r.poisson(6, 2000).astype(float),
}


def fitted(kind: str, policy=STD):
    rng = stream(0, "unit", kind)
    if kind in CONTINUOUS_DATA:
        x, col = CONTINUOUS_DATA[kind](rng), CONT
    else:
        x, col = DISCRETE_DATA[kind](rng), DISC
    return MARGINALS.get(kind).fit(x, column=col, policy=policy, rng=rng), x


def roundtrip(model):
    store = ArrayStore()
    spec = model.to_spec(store, "col_x.")
    spec2 = ModelSpec.model_validate_json(spec.model_dump_json())   # JSON-safe params
    return marginal_from_spec(spec2, store)


def test_all_kinds_registered():
    expected = {"normal", "lognormal", "gamma", "beta", "uniform", "empirical", "poisson",
                "negbinom", "discrete_empirical", "categorical", "mixed"}
    assert expected <= set(MARGINALS)


@pytest.mark.parametrize("kind", sorted(CONTINUOUS_DATA))
def test_continuous_cdf_ppf_inverse(kind):
    m, x = fitted(kind)
    u = np.linspace(0.001, 0.999, 199)
    assert np.allclose(m.cdf(m.ppf(u)), u, atol=1e-6)
    xs = np.quantile(x, np.linspace(0.05, 0.95, 37))
    assert np.allclose(m.ppf(m.cdf(xs)), xs, rtol=1e-5, atol=1e-6)
    assert np.all(np.diff(m.ppf(u)) >= 0)
    # cdf_left == cdf for continuous models
    assert np.allclose(m.cdf_left(xs), m.cdf(xs))
    lp = m.logpdf(xs)
    assert lp is not None and np.all(np.isfinite(lp))


@pytest.mark.parametrize("kind", sorted(CONTINUOUS_DATA) + sorted(DISCRETE_DATA))
def test_ppf_clips_u(kind):
    m, _ = fitted(kind)
    out = m.ppf(np.array([0.0, 1.0, -0.5, 1.5]))
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("kind", sorted(DISCRETE_DATA))
def test_discrete_cdf_left_and_quantile_definition(kind):
    m, x = fitted(kind)
    assert m.discrete
    k = np.arange(-2, 40, dtype=float)
    assert np.allclose(m.cdf_left(k), m.cdf(k - 1))
    assert np.all(m.cdf_left(k) <= m.cdf(k) + 1e-15)
    # non-integer points: P(X < 2.5) == P(X <= 2)
    assert np.allclose(m.cdf_left(k + 0.5), m.cdf(k))
    u = np.linspace(0.001, 0.999, 301)
    q = m.ppf(u)
    assert np.all(q == np.round(q))
    assert np.all(m.cdf(q) >= u - 1e-9)          # F(q) >= u
    assert np.all(m.cdf_left(q) <= u + 1e-9)     # P(X < q) <= u (q is the smallest such value)


def test_negbinom_shift_and_poisson_support():
    x = stream(3, "nb").negative_binomial(3, 0.4, 3000).astype(float) - 5
    m = NegBinomMarginal.fit(x, column=DISC, policy=STD, rng=None)
    # the shift is a coarse grid point at or below the minimum, never the exact minimum
    assert m.shift <= x.min() and m.shift % 10 == 0
    assert m.ppf(np.array([1e-12]))[0] >= m.shift
    assert abs(m.ppf(np.array([0.5]))[0] - np.median(x)) <= 1
    with pytest.raises(ValueError):
        PoissonMarginal.fit(x, column=DISC, policy=STD, rng=None)
    with pytest.raises(ValueError):
        PoissonMarginal.fit(np.array([0.5, 1.0, 2.0]), column=DISC, policy=STD, rng=None)


@pytest.mark.parametrize("kind", sorted(CONTINUOUS_DATA) + sorted(DISCRETE_DATA))
def test_roundtrip_and_determinism(kind):
    m, _ = fitted(kind)
    m2 = roundtrip(m)
    assert type(m2) is type(m)
    u = np.linspace(0.0005, 0.9995, 101)
    assert np.array_equal(m.ppf(u), m2.ppf(u))
    s1 = m.sample(500, stream(7, "sample", kind))
    s2 = m2.sample(500, stream(7, "sample", kind))
    s3 = m.sample(500, stream(7, "sample", kind))
    assert np.array_equal(s1, s2) and np.array_equal(s1, s3)
    assert not np.array_equal(s1, m.sample(500, stream(8, "sample", kind)))


@pytest.mark.parametrize("kind", ["normal", "lognormal", "gamma", "beta", "uniform", "poisson",
                                  "negbinom"])
def test_parametric_params_are_coarsened(kind):
    pol = resolve_policy("strict")
    m, _ = fitted(kind, pol)
    spec = m.to_spec(ArrayStore(), "p.")
    for v in spec.params.values():
        assert v == coarsen(v, pol)


# -- empirical ----------------------------------------------------------------------------------


@pytest.mark.parametrize("policy,n", [("strict", 250), ("strict", 5000), ("standard", 300),
                                      ("standard", 20000), ("research", 3000)])
def test_empirical_respects_quantile_levels(policy, n):
    pol = resolve_policy(policy)
    x = stream(1, "emp", n).lognormal(0, 1, n)
    m = EmpiricalMarginal.fit(x, column=CONT, policy=pol, rng=None)
    allowed = quantile_levels(n, pol)
    assert m.quantiles.size <= allowed.size
    assert np.allclose(m.levels, allowed)
    store = ArrayStore()
    spec = m.to_spec(store, "e.")
    q = store.get(spec.arrays["quantiles"])
    assert all(v == coarsen(v, pol) for v in q)
    assert np.all(np.diff(q) >= 0)


def test_empirical_tails_exponential_and_bounded():
    x = stream(2, "tails").exponential(3.0, 4000)
    m = EmpiricalMarginal.fit(x, column=CONT, policy=STD, rng=None)
    assert m.lower_bound == 0.0                       # non-negative source -> clamp at 0
    assert m.lower_scale > 0 and m.upper_scale > 0
    u = np.array([1e-12, 1e-8, 1e-4, 0.001, 0.004, 0.996, 0.999, 1 - 1e-8, 1 - 1e-12])
    q = m.ppf(u)
    assert np.all(q >= 0) and np.all(np.diff(q) > 0)
    assert np.allclose(m.cdf(q), u, rtol=1e-6, atol=1e-12)
    # exponential upper tail roughly tracks the true exponential tail
    true_q999 = -3.0 * math.log(0.001)
    assert abs(q[6] - true_q999) / true_q999 < 0.25
    assert m.cdf(np.array([-1.0]))[0] == 0.0
    # density integrates to ~1
    grid = np.linspace(0, m.ppf(np.array([1 - 1e-9]))[0], 200001)
    dens = np.exp(m.logpdf(grid))
    assert abs(np.trapezoid(dens, grid) - 1) < 0.01


def test_empirical_unbounded_and_known_bounds():
    x = stream(4, "unb").normal(0, 1, 3000)
    m = EmpiricalMarginal.fit(x, column=CONT, policy=STD, rng=None)
    assert m.lower_bound == -math.inf and m.upper_bound == math.inf
    assert m.ppf(np.array([1e-12]))[0] < m.quantiles[0]
    col = CONT.model_copy(update={"min_value": -10.0, "max_value": 10.0, "overridden": True})
    mb = EmpiricalMarginal.fit(x, column=col, policy=STD, rng=None)
    q = mb.ppf(np.array([1e-12, 1 - 1e-12]))
    assert q[0] >= -10.0 and q[1] <= 10.0
    m2 = roundtrip(mb)
    assert m2.lower_bound == -10.0 and m2.upper_bound == 10.0


def test_empirical_point_masses_and_constant():
    x = np.r_[np.zeros(3000), stream(5, "zi").gamma(2, 1, 1000)]
    m = EmpiricalMarginal.fit(x, column=CONT, policy=STD, rng=None)
    assert m.cdf(np.array([0.0]))[0] >= 0.74
    assert np.all(m.ppf(np.linspace(0.01, 0.7, 20)) == 0.0)
    c = EmpiricalMarginal.fit(np.full(100, 2.5), column=CONT, policy=STD, rng=None)
    assert np.all(c.ppf(np.linspace(0, 1, 11)) == 2.5)
    assert c.cdf(np.array([2.4, 2.5]))[0] == 0.0 and c.cdf(np.array([2.5]))[0] == 1.0


# -- discrete empirical ---------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["strict", "standard"])
def test_discrete_empirical_merges_rare_values(policy):
    pol = resolve_policy(policy)
    r = stream(6, "de")
    x = np.r_[r.poisson(5, 1000), [40, 41, 77]].astype(float)   # rare extreme values
    m = DiscreteEmpiricalMarginal.fit(x, column=DISC, policy=pol, rng=None)
    n = x.size
    assert not {40.0, 41.0, 77.0} & set(m.values.tolist())
    # every stored value summarises >= min_category_support rows (up to coarsening)
    assert np.all(m.probs * n >= pol.min_category_support - 0.5)
    assert m.values.size <= quantile_levels(n, pol).size
    assert abs(m.probs.sum() - 1) < 1e-3


def test_discrete_empirical_all_rare_groups():
    x = np.arange(100, dtype=float)            # every value unique
    m = DiscreteEmpiricalMarginal.fit(x, column=DISC, policy=STD, rng=None)
    assert m.values.size == 10
    assert np.all(m.probs >= 0.1 - 1e-9)
    assert np.all(m.values == np.round(m.values))


# -- categorical ----------------------------------------------------------------------------


def test_categorical_pools_rare_labels():
    labels = pl.Series("c", ["a"] * 50 + ["b"] * 25 + ["c"] * 13 + ["d"] * 7 + ["e"] * 5
                       + [None] * 4)
    col = ColumnSchema(name="c", logical_type=LogicalType.CATEGORICAL, physical_dtype="String")
    m = fit_categorical(labels, col, STD)
    assert m.labels.tolist() == ["a", "b", "c", OTHER]
    assert m.has_other
    # the counts as a partition of the stored count of filled rows, in multiples of the
    # minimum (ADR-0031): 4 empty cells are fewer than the minimum, so the 100 filled rows are
    # stored as all 104; 50, 25, 13 and 12 become 54, 30, 10 and 10 (the largest part holds
    # the remainder of 104 modulo 10)
    assert np.allclose(m.probs, np.array([54, 30, 10, 10]) / 104, atol=1e-6)
    codes = category_codes(labels.drop_nulls(), m.labels)
    assert set(np.unique(codes)) == {0.0, 1.0, 2.0, 3.0}
    m2 = roundtrip(m)
    assert m2.labels.tolist() == m.labels.tolist()
    s = m2.sample(1000, stream(1, "cat"))
    assert set(np.unique(s)) <= {0.0, 1.0, 2.0, 3.0}
    assert np.array_equal(s, m.sample(1000, stream(1, "cat")))
    # cdf_left over codes
    assert np.allclose(m.cdf_left(np.arange(4.0)), np.r_[0, np.cumsum(m.probs)[:-1]])


def test_categorical_never_stores_rare_label():
    pol = resolve_policy("strict")
    r = stream(2, "rare")
    labels = pl.Series("c", [f"L{int(v)}" for v in r.zipf(1.6, 3000) if v < 500])
    col = ColumnSchema(name="c", logical_type=LogicalType.CATEGORICAL, physical_dtype="String")
    m = fit_categorical(labels, col, pol)
    counts = dict(zip(*np.unique(labels.to_numpy().astype(str), return_counts=True)))
    for lab in m.labels:
        if lab != OTHER:
            assert counts[lab] >= pol.min_category_support


def test_boolean_codes_match_values_convention():
    """Four filled rows (3 True, 1 False): under ``standard`` neither level holds the minimum
    (10), so the Boolean is stored as equal shares, 0.5 / 0.5, whatever the split, and no level
    is counted as withheld (``n_pooled`` 0): the release review's decision on cee3623 (ADR-0031, R1
    with its support side). Under ``research`` (minimum 1) the released 0.3.0 expectation is
    kept: the exact shares, nothing pooled."""
    s = pl.Series("b", [True, False, True, True, None])
    col = ColumnSchema(name="b", logical_type=LogicalType.BOOLEAN, physical_dtype="Boolean")
    m = fit_categorical(s, col, STD)
    assert m.labels.tolist() == ["False", "True"]
    assert np.allclose(m.probs, [0.5, 0.5]) and m.n_pooled == 0
    r = fit_categorical(s, col, resolve_policy("research"))
    assert r.labels.tolist() == ["False", "True"]
    assert np.allclose(r.probs, [0.25, 0.75]) and r.n_pooled == 0
    big = fit_categorical(pl.Series("b", [True, False, True, True] * 10), col, STD)
    assert np.allclose(big.probs, [0.25, 0.75]) and big.n_pooled == 0
    codes = category_codes(s, m.labels)
    assert codes[:4].tolist() == [1.0, 0.0, 1.0, 1.0]
    # all-True column still has code 0 = False
    m1 = fit_categorical(pl.Series("b", [True] * 30), col, STD)
    assert m1.labels.tolist() == ["False", "True"] and m1.probs.tolist() == [0.0, 1.0]
    assert np.all(m1.sample(50, stream(0, "b")) == 1.0)


def test_categorical_labels_follow_canonical_rule():
    s = pl.Series("c", [1.0] * 30 + [2.0] * 20 + [None] * 3)
    col = ColumnSchema(name="c", logical_type=LogicalType.CATEGORICAL, physical_dtype="Float64")
    m = fit_categorical(s, col, STD)
    assert m.labels.tolist() == ["1", "2"]
    assert category_codes(s, m.labels)[:50].tolist() == [0.0] * 30 + [1.0] * 20
    b = pl.Series("b", [0, 1, 1, 1] * 5)
    colb = ColumnSchema(name="b", logical_type=LogicalType.BOOLEAN, physical_dtype="Int64")
    mb = fit_categorical(b, colb, STD)
    assert mb.labels.tolist() == ["0", "1"]
    assert np.array_equal(category_codes(b, mb.labels), b.to_numpy().astype(float))


def test_categorical_fit_from_codes():
    x = np.r_[np.zeros(60), np.ones(30), np.full(3, 2.0), np.full(4, 3.0), np.full(5, 4.0)]
    m = CategoricalMarginal.fit(x, column=None, policy=STD, rng=None)
    assert m.labels.tolist() == ["0", "1", OTHER]
    # a pool below the minimum is not stored (ADR-0031)
    small = CategoricalMarginal.fit(np.r_[np.zeros(60), np.ones(30), np.full(3, 2.0)],
                                    column=None, policy=STD, rng=None)
    assert small.labels.tolist() == ["0", "1"]


# -- fit_marginal plumbing ------------------------------------------------------------------


def test_fit_marginal_diagnostics_and_datetime():
    x = stream(0, "fm").normal(10, 3, 1500)
    m, d = fit_marginal(x, CONT, STD, stream(0, "sel"))
    assert d["chosen"] == m.kind
    assert d["reason"]
    assert set(d["candidates"]) == {"normal", "lognormal", "gamma", "uniform", "empirical"}
    for r in d["candidates"].values():
        assert {"score", "passed", "reject_reasons"} <= set(r)
    dt = ColumnSchema(name="t", logical_type=LogicalType.DATETIME, physical_dtype="Date",
                      datetime_unit="d", is_date=True)
    days = np.floor(stream(0, "dt").uniform(18000, 19000, 800))
    m2, d2 = fit_marginal(days, dt, STD, stream(0, "sel2"))
    assert m2.kind == "empirical" and d2["chosen"] == "empirical"


def test_fit_marginal_beta_only_when_bounded_and_small_n_fallback():
    _, d = fit_marginal(stream(1, "b").beta(2, 2, 600), CONT, STD, stream(1, "s"))
    assert "beta" in d["candidates"]
    _, d = fit_marginal(stream(1, "n").normal(0, 1, 600), CONT, STD, stream(1, "s"))
    assert "beta" not in d["candidates"]
    m, d = fit_marginal(np.array([1.0, 2.0, 3.5]), CONT, STD, stream(1, "s"))
    assert m.kind == "summary" and "fallback" in d["reason"]  # too few rows for a grid
    m, d = fit_marginal(np.array([1.0, 2.0, 2.0, 3.0] * 5), DISC, STD, stream(1, "s"))
    # by rank only every value is 2 (ADR-0031): the finite support of the single value 2, which
    # generates the constant the summary of 1 and 3 merged into 2 generated before
    assert m.kind == "discrete_empirical" and m.values.tolist() == [2.0]
    assert np.all(m.sample(1000, stream(1, "g")) == 2.0)


def test_fit_marginal_deterministic():
    x = stream(9, "det").gamma(3, 2, 2000)
    a, da = fit_marginal(x, CONT, STD, stream(9, "sel"))
    b, db = fit_marginal(x, CONT, STD, stream(9, "sel"))
    assert da["chosen"] == db["chosen"]
    u = np.linspace(0.01, 0.99, 50)
    assert np.array_equal(a.ppf(u), b.ppf(u))


def test_fit_marginal_explicit_candidates():
    x = stream(2, "c").normal(0, 1, 1000)
    m, d = fit_marginal(x, CONT, STD, stream(2, "s"), candidates=["uniform"])
    assert m.kind == "empirical"                   # uniform rejected -> fallback
    assert d["candidates"]["uniform"]["passed"] is False
    m, d = fit_marginal(x, CONT, STD, stream(2, "s"), candidates=["normal", "uniform"])
    assert "empirical" in d["candidates"]          # fallback always evaluated
    assert m.kind == "normal"


# -- mixed spike-and-slab (ADR-0007) --------------------------------------------------------


def heaped_amounts(r: np.random.Generator, n: int) -> np.ndarray:
    """Zero-inflated, heaped, heavy-tailed integer amounts (a payment column): 18% zeros, 22%
    on six round numbers, 10% rounded to hundreds, the rest arbitrary integers."""
    x = np.rint(r.lognormal(7.6, 1.2, n))
    kind = r.random(n)
    heap = (kind >= 0.18) & (kind < 0.40)
    x[heap] = r.choice([1000.0, 1500.0, 2000.0, 3000.0, 5000.0, 10000.0], int(heap.sum()),
                       p=[0.15, 0.10, 0.30, 0.20, 0.15, 0.10])
    hundreds = (kind >= 0.40) & (kind < 0.50)
    x[hundreds] = np.rint(x[hundreds] / 100.0) * 100.0
    x[kind < 0.18] = 0.0
    return x


def simulate_mixed(m: MixedMarginal, n: int, r: np.random.Generator) -> np.ndarray:
    """The generative story of ``MixedMarginal`` from its public attributes: an atom, else a
    slab draw rounded (half down) at a level drawn from the weights of the magnitude band of
    the draw; a draw at a level coarser than the granularity that lands on an atom is redrawn
    within its band."""
    total = m.slab_weight + m.atom_probs.sum()
    cum = np.cumsum(m.atom_probs) / total
    pick = r.random(n)
    on_atom = pick < (cum[-1] if cum.size else 0.0)
    out = np.empty(n)
    out[on_atom] = m.atoms[np.searchsorted(cum, pick[on_atom], side="right")]
    k = int((~on_atom).sum())
    y = np.asarray(m.slab.ppf(r.random(k)), dtype=float)
    if m.granularity == 0:
        out[~on_atom] = y
        return out
    n_bands = m.level_probs.shape[0]
    edges = m.band_start * 10.0 ** np.arange(n_bands - 1)

    def band(v):
        return np.searchsorted(edges, np.abs(v), side="right")

    b = band(y)
    cdf = np.cumsum(m.level_probs[b], axis=1)
    level = np.minimum((r.random(k)[:, None] > cdf).sum(axis=1), m.level_steps.size - 1)
    step = m.level_steps[level]
    x = np.ceil(y / step - 0.5) * step
    coarse = step > m.granularity
    for _ in range(1000):
        again = np.flatnonzero(coarse & np.isin(x, m.atoms))
        if again.size == 0:
            break
        fresh = np.asarray(m.slab.ppf(r.random(again.size)), dtype=float)
        ok = band(fresh) == b[again]                  # a redraw stays in its band
        x[again[ok]] = np.ceil(fresh[ok] / step[again[ok]] - 0.5) * step[again[ok]]
    out[~on_atom] = x
    return out


@pytest.mark.parametrize("make,expected", [
    (lambda r: r.integers(1, 10**6, 5000).astype(float), (1.0, 0)),
    (lambda r: r.integers(1, 10**5, 5000) * 10.0, (10.0, 0)),
    (lambda r: r.integers(1, 10**4, 5000) * 100.0, (100.0, 0)),
    (lambda r: r.integers(1, 2000, 5000) * 1000.0, (1000.0, 0)),
    (lambda r: np.round(r.lognormal(3, 1, 5000), 2), (0.01, 2)),
    (lambda r: r.integers(1, 4000, 5000) * 0.25, (0.25, 2)),
    (lambda r: r.integers(1, 4000, 5000) * 12.0, (12.0, 0)),
    (lambda r: r.normal(0, 1, 5000), (0.0, 0)),
    (lambda r: r.choice([0.0, 300.0, 600.0], 5000), (1.0, 0)),     # too few values to tell
])
def test_detect_granularity(make, expected):
    step, decimals = detect_granularity(make(stream(0, "granularity")), min_support=10)
    assert (step, decimals) == pytest.approx(expected)


def test_detect_granularity_ignores_a_few_exceptions_only():
    r = stream(1, "granularity")
    x = np.r_[r.integers(1, 10**4, 5000) * 100.0, [1233.0, 77.0, 5551.0, 901.0]]
    assert detect_granularity(x, min_support=10) == (100.0, 0)      # 4 rows < support 10
    assert detect_granularity(x, min_support=1) == (1.0, 0)         # every row counts
    many = np.r_[x, r.integers(1, 10**6, 200).astype(float)]        # 200 rows are no exception
    assert detect_granularity(many, min_support=10) == (1.0, 0)
    few = np.r_[r.integers(1, 10**4, 300) * 100.0, [1233.0, 77.0, 5551.0, 901.0]]
    # 4 rows are more than 1% of 304, and fewer than the minimum: they decide nothing
    # (ADR-0031; before, more than 1% of the rows off the step removed it)
    assert detect_granularity(few, min_support=10) == (100.0, 0)


def test_mixed_is_an_exact_distribution_on_the_lattice():
    x = heaped_amounts(stream(0, "mixed"), 20000)
    m = MixedMarginal.fit(x, column=DISC, policy=STD, rng=None)
    assert m.kind == "mixed" and m.discrete and m.granularity == 1.0
    assert {0.0, 2000.0, 3000.0, 5000.0} <= set(m.atoms.tolist())
    u = stream(1, "u").random(20000)
    q = m.ppf(u)
    assert np.all(q == np.round(q)) and np.all(q >= 0)
    assert np.all(m.cdf(q) >= u - 1e-9)             # F(q) >= u ...
    assert np.all(m.cdf_left(q) <= u + 1e-9)        # ... and P(X < q) <= u: q is the quantile
    assert np.all(np.diff(q[np.argsort(u)]) >= 0)
    # an atom's value carries exactly its share of the rows: stored mass plus the slab's
    jump = m.cdf(m.atoms) - m.cdf_left(m.atoms)
    assert np.all(jump >= m.atom_probs / (m.atom_probs.sum() + m.slab_weight) - 1e-12)
    for v in (0.0, 2000.0, 5000.0):
        mass = float(m.cdf(np.array([v]))[0] - m.cdf_left(np.array([v]))[0])
        assert mass == pytest.approx(np.mean(x == v), abs=2e-5)
    # the masses of the lattice points add up to the CDF
    k = np.arange(0.0, 60000.0)
    assert np.exp(m.logpdf(k)).sum() == pytest.approx(float(m.cdf(k[-1:])[0]), abs=1e-9)
    assert np.allclose(m.cdf_left(k[1:]), m.cdf(k[:-1]))
    assert np.allclose(m.cdf(k + 0.5), m.cdf(k)) and np.allclose(m.cdf_left(k + 0.5), m.cdf(k))
    assert m.cdf(np.array([-1.0, np.inf, -np.inf])).tolist() == [0.0, 1.0, 0.0]


def test_mixed_quantile_table_matches_bisection():
    from ectype.models.marginals import _PPF_SLACK

    x = heaped_amounts(stream(2, "mixed"), 20000)
    m = MixedMarginal.fit(x, column=DISC, policy=STD, rng=None)
    assert m.level_steps.size > 1 and m._table() is not None        # several rounding levels
    u = np.r_[stream(3, "u").random(50000), [1e-12, 1e-9, 1 - 1e-9, 1 - 1e-12]]
    by_bisection = m._lat.value(m._bisect_ppf(np.maximum(u - _PPF_SLACK, 5e-13)))
    assert np.array_equal(m.ppf(u), by_bisection)
    assert np.array_equal(m.ppf(u[:7]), m.ppf(u)[:7])               # the same in any batch


@pytest.mark.parametrize("make", [
    lambda r: heaped_amounts(r, 20000),
    lambda r: np.rint(r.normal(0, 30, 20000)),                      # dense, signed, no atoms
    lambda r: np.round(r.lognormal(1.0, 0.6, 20000), 2),            # cents
    lambda r: r.zipf(2.2, 20000).astype(float),
])
def test_mixed_quantile_table_matches_bisection_where_the_cdf_is_flat(make):
    """In the far tails a step of the lattice carries less mass than a float resolves, and at
    the levels a PIT round trip produces (``u = F(x)`` exactly) the quantile sits on the edge
    of a jump. The table leaves such comparisons to the exact CDF, so both paths agree."""
    from ectype.models.marginals import _PPF_SLACK

    for seed in range(3):
        x = make(stream(seed, "flat"))
        m = MixedMarginal.fit(x, column=DISC, policy=STD, rng=None)
        assert m._table() is not None
        tails = 10.0 ** -np.arange(4.0, 12.5, 0.25)
        seen = np.unique(x)
        u = np.r_[tails, 1.0 - tails, m.cdf(seen), m.cdf_left(seen[1:]),
                  stream(seed, "u").random(2000)]
        got = m.ppf(u)
        by_bisection = m._lat.value(m._bisect_ppf(np.maximum(np.clip(u, 1e-12, 1 - 1e-12)
                                                             - _PPF_SLACK, 5e-13)))
        assert np.array_equal(got, by_bisection)
        own = seen[m.cdf(seen) - m.cdf_left(seen) > 1e-13]          # values the model produces
        assert own.size > 0.9 * seen.size
        assert np.array_equal(m.ppf(m.cdf(own)), own)               # value -> F -> value


def test_mixed_slab_is_fitted_to_the_rows_spread_over_their_cells():
    """A dense lattice with no point mass: the slab carries every value. Its quantile grid has
    1% steps, yet each value gets its share, because the grid is that of the rows spread over
    their rounding cells and its error stays inside a cell. (A grid of the recorded values puts
    each cell edge half-way between two levels: errors of 0.7 to 1 point per value here, 5 to
    11% of the mass on the wrong value.)"""
    n = 50000
    cases = [lambda r: np.rint(r.normal(0, 30, n)), lambda r: r.binomial(400, 0.3, n) * 1.0,
             lambda r: 18.0 + r.poisson(60, n), lambda r: np.rint(r.gamma(2.0, 40.0, n))]
    for seed, make in enumerate(cases):
        x = make(stream(seed, "dense"))
        m = MixedMarginal.fit(x, column=DISC, policy=STD, rng=None)
        vals, counts = np.unique(x, return_counts=True)
        err = np.abs(m.cdf(vals) - m.cdf_left(vals) - counts / n)
        assert err.max() < 0.004, (seed, err.max())
        assert 0.5 * err.sum() < 0.03, (seed, err.sum())            # total variation
        knots = m.slab.quantiles
        assert np.mean(knots != np.round(knots)) > 0.9              # inside the cells
        s = m.sample(n, stream(seed, "sample"))
        assert np.all(s == np.round(s))
        assert stats.ks_2samp(x, s).statistic < 0.012


def test_mixed_slab_grid_is_the_quantile_grid_of_the_spread_rows():
    from ectype.models.marginals import _fit_slab, _Lattice

    for seed, (step, decimals) in enumerate([(1.0, 0), (1.0, 0), (0.25, 2)]):
        r = stream(seed, "grid")
        x = np.r_[r.binomial(60, 0.4, 5000), [200, 200, 231, 260, 290],
                  r.integers(300, 10**5, 300)] * step * (-1.0 if seed == 1 else 1.0)
        vals, counts = np.unique(x, return_counts=True)
        slab = _fit_slab(vals, counts, counts, _Lattice(step, decimals), DISC, STD, None)
        assert np.array_equal(slab.levels, quantile_levels(x.size, STD))    # the policy's grid
        rows = np.concatenate([v + step * ((np.arange(c) + 0.5) / c - 0.5)
                               for v, c in zip(vals, counts, strict=True)])
        expected = np.clip(np.quantile(rows, slab.levels), slab.lower_bound, slab.upper_bound)
        assert np.allclose(slab.quantiles, expected, rtol=1e-5, atol=0)     # 6 significant digits
    # where every value is held by one row the grid is that of the plain quantile model
    x = np.sort(stream(9, "grid").choice(10**6, 3000, replace=False)).astype(float)
    slab = _fit_slab(x, np.ones(x.size, dtype=np.int64), np.ones(x.size, dtype=np.int64),
                     _Lattice(1.0, 0), DISC, STD, None)
    plain = EmpiricalMarginal.fit(x, column=DISC, policy=STD, rng=None)
    assert np.array_equal(slab.quantiles, plain.quantiles)
    assert slab.lower_bound == pytest.approx(-0.5) and slab.lower_bound > -0.5   # padded
    # too few rows for a grid: the coarse summary of the recorded values, as before
    small = _fit_slab(x[:20], np.ones(20, dtype=np.int64), np.ones(20, dtype=np.int64),
                      _Lattice(1.0, 0), DISC, STD, None)
    assert small.kind == "summary"


def test_mixed_slab_keeps_well_supported_extremes_as_bounds():
    n = 50000
    r = stream(5, "bounds")
    zipf = r.zipf(2.2, n).astype(float)                 # 60% of the rows on the minimum, 1
    m = MixedMarginal.fit(zipf, column=DISC, policy=STD, rng=None)
    assert m.slab.lower_bound == pytest.approx(0.5) and m.slab.lower_bound > 0.5
    assert m.ppf(np.array([0.0, 1e-12, 1e-6])).tolist() == [1.0, 1.0, 1.0]
    assert m.sample(200000, stream(6, "s")).min() == 1.0
    assert m.cdf(np.array([0.0, 0.999])).tolist() == [0.0, 0.0]
    capped = np.clip(np.rint(r.normal(215, 25, n)), 0, 254)         # 6% on the cap
    m = MixedMarginal.fit(capped, column=DISC, policy=STD, rng=None)
    assert m.slab.upper_bound == 254.5
    assert np.mean(m.sample(200000, stream(6, "s")) > 254) < 0.001  # live rounding levels only
    inflated = np.rint(r.gamma(2.0, 40.0, n))
    inflated[r.random(n) < 0.2] = 0.0
    m = MixedMarginal.fit(inflated, column=DISC, policy=STD, rng=None)
    assert m.ppf(np.array([0.0, 1e-12])).tolist() == [0.0, 0.0]
    assert float(m.cdf(np.array([-1.0]))[0]) == 0.0
    # an extreme held by a row or two is the end of a tail, not a bound
    wide = np.rint(r.normal(0, 30, n))
    m = MixedMarginal.fit(wide, column=DISC, policy=STD, rng=None)
    assert m.slab.lower_bound == -math.inf and m.slab.upper_bound == math.inf
    assert m.ppf(np.array([1e-9]))[0] < wide.min() and m.ppf(np.array([1 - 1e-9]))[0] > wide.max()


def test_mixed_sampling_follows_the_documented_generative_story():
    r = stream(4, "story")
    slab = EmpiricalMarginal.fit(r.lognormal(6.0, 1.5, 20000), column=CONT, policy=STD, rng=None)
    m = MixedMarginal(slab, 0.7, atoms=np.array([0.0, 500.0, 1000.0, 20000.0]),
                      atom_probs=np.array([0.15, 0.05, 0.07, 0.03]), granularity=1.0,
                      level_steps=np.array([1.0, 10.0, 100.0, 1000.0]), band_start=10.0,
                      level_probs=np.array([[1.0, 0.0, 0.0, 0.0], [0.8, 0.2, 0.0, 0.0],
                                            [0.5, 0.2, 0.3, 0.0], [0.4, 0.1, 0.2, 0.3],
                                            [0.2, 0.0, 0.3, 0.5]]))
    n = 200_000
    a = m.sample(n, stream(5, "ppf"))
    b = simulate_mixed(m, n, stream(6, "story"))
    values = np.union1d(a, b)
    pa = np.bincount(np.searchsorted(values, a), minlength=values.size) / n
    pb = np.bincount(np.searchsorted(values, b), minlength=values.size) / n
    assert np.max(np.abs(np.cumsum(pa) - np.cumsum(pb))) < 0.006     # two-sample KS
    big = (pa + pb) > 1e-3                                           # atoms and popular heaps
    assert big.sum() > 20
    assert np.all(np.abs(pa - pb)[big] < 5 * np.sqrt((pa + pb)[big] / n))
    for step in (10.0, 100.0, 1000.0):                               # the same round shares
        assert np.mean(a % step == 0) == pytest.approx(np.mean(b % step == 0), abs=0.004)
    assert np.mean(a == 1000.0) == pytest.approx(0.07, abs=0.004)    # nothing coarse on an atom


def test_mixed_roundtrip_and_determinism():
    x = heaped_amounts(stream(7, "mixed"), 8000)
    m = MixedMarginal.fit(x, column=DISC, policy=STD, rng=None)
    m2 = roundtrip(m)
    assert type(m2) is MixedMarginal and m2.slab.kind == m.slab.kind == "empirical"
    assert np.array_equal(m2.atoms, m.atoms) and m2.granularity == m.granularity
    u = np.linspace(0.0005, 0.9995, 2001)
    assert np.array_equal(m.ppf(u), m2.ppf(u))
    assert np.array_equal(m.cdf(x[:500]), m2.cdf(x[:500]))
    s1, s2 = (mm.sample(500, stream(8, "s")) for mm in (m, m2))
    assert np.array_equal(s1, s2) and not np.array_equal(s1, m.sample(500, stream(9, "s")))
    spec = m.to_spec(ArrayStore(), "p.")
    with pytest.raises(ValueError):                  # the slab can only be a quantile model
        MixedMarginal.from_spec(spec.model_copy(update={"params": {
            **spec.params, "slab": {"kind": "normal", "params": {"mu": 0, "sigma": 1}}}}),
            ArrayStore())


@pytest.mark.parametrize("policy", ["strict", "standard", "research"])
def test_mixed_atoms_obey_the_support_rule(policy):
    pol = resolve_policy(policy)
    k = max(pol.min_category_support, 5)
    r = stream(10, "privacy")
    rare = np.r_[np.full(k - 1, 4242.0), np.full(3, 777777.0), [123456789.0]]
    x = np.r_[heaped_amounts(r, 12000), rare]
    m = MixedMarginal.fit(x, column=DISC, policy=pol, rng=None)
    values, counts = np.unique(x, return_counts=True)
    support = dict(zip(values.tolist(), counts.tolist()))
    assert m.atoms.size > 3
    # no atom is a value held by fewer rows than the policy minimum ...
    assert all(support[a] >= k for a in m.atoms.tolist())
    # ... and no stored atom mass stands for fewer rows than that either
    assert np.all(m.atom_probs * x.size >= k - 0.5)
    assert not {4242.0, 777777.0, 123456789.0} & set(m.atoms.tolist())
    store = ArrayStore()
    spec = m.to_spec(store, "p.")
    stored = np.concatenate([np.ravel(store.get(ref)) for ref in spec.arrays.values()])
    if policy != "research":                         # research does not clip its tails
        assert not np.isin([777777.0, 123456789.0], stored).any()   # rare extremes never stored
    assert all(v == coarsen(v, pol) for v in m.atom_probs)
    assert all(v == coarsen(v, pol) for v in m.level_probs.ravel())
    # the rare value is still generated - by the slab, not as a spike
    s = m.sample(200_000, stream(11, "s"))
    assert np.mean(s == 4242.0) < 5 * (k / x.size)


def test_mixed_on_a_continuous_column_with_point_masses():
    r = stream(12, "zeros")
    x = np.where(r.random(20000) < 0.3, 0.0, r.lognormal(0.0, 1.0, 20000))
    x[:400] = 2.5                                    # a second, smaller spike
    m = MixedMarginal.fit(x, column=CONT, policy=STD, rng=None)
    assert m.granularity == 0.0 and not m.discrete and m.has_atoms
    assert m.atoms.tolist() == [0.0, 2.5] and m.level_steps.size == 0
    zero = np.array([0.0])
    assert m.cdf_left(zero)[0] == 0.0 and m.cdf(zero)[0] == pytest.approx(np.mean(x == 0), abs=1e-6)
    assert np.all(m.ppf(np.linspace(0.01, 0.27, 14)) == 0.0)
    s = m.sample(50000, stream(13, "s"))
    assert np.mean(s == 0.0) == pytest.approx(0.3, abs=0.01)
    assert np.mean(s == 2.5) == pytest.approx(0.02, abs=0.004)
    rest = s[(s != 0.0) & (s != 2.5)]
    assert np.unique(rest).size == rest.size         # the slab is continuous
    # mapping a value to its CDF and back returns it: exactly for the spikes
    back = m.ppf(m.cdf(x[:2000]))
    spike = (x[:2000] == 0.0) | (x[:2000] == 2.5)
    assert np.array_equal(back[spike], x[:2000][spike])
    assert np.allclose(back[~spike], x[:2000][~spike], rtol=1e-5, atol=1e-6)
    assert roundtrip(m).atoms.tolist() == [0.0, 2.5]


def test_mixed_decimal_lattice_and_pit_round_trip():
    r = stream(14, "prices")
    x = np.round(r.lognormal(3.0, 1.0, 20000), 2)
    whole = r.random(20000) < 0.3
    x[whole] = np.round(x[whole])                    # a third of the prices are whole numbers
    x[r.random(20000) < 0.1] = 0.0
    col = CONT.model_copy(update={"decimals": 2})
    m = MixedMarginal.fit(x, column=col, policy=STD, rng=None)
    assert (m.granularity, m.decimals) == (0.01, 2) and 0.0 in m.atoms
    assert 1.0 in m.level_steps                      # the whole numbers are a rounding level
    s = m.sample(50000, stream(15, "s"))
    assert np.array_equal(np.round(s, 2), s)
    assert np.mean(s == np.round(s)) == pytest.approx(np.mean(x == np.round(x)), abs=0.03)
    # PIT encoding of a continuous column: value -> F(value) -> value, despite float rounding
    seen = np.unique(x)
    seen = seen[seen <= np.quantile(x, 0.999)]       # (the encoder clips the far tail itself)
    assert np.array_equal(m.ppf(m.cdf(seen)), seen)
    wobble = special.ndtr(special.ndtri(m.cdf(seen)))          # what the encoder does
    assert np.array_equal(m.ppf(wobble), seen)


def test_mixed_granularity_levels_reproduce_round_values():
    """Most values are multiples of 1000, some are not, and almost none is frequent enough to be
    an atom: the rounding levels of the slab carry the structure."""
    r = stream(16, "levels")
    n = 4000
    x = np.rint(r.lognormal(15.0, 1.2, n))
    in_thousands = r.random(n) < 0.7
    x[in_thousands] = np.rint(x[in_thousands] / 1000.0) * 1000.0
    m = MixedMarginal.fit(x, column=DISC, policy=STD, rng=None)
    assert m.granularity == 1.0 and 1000.0 in m.level_steps
    assert m.atom_probs.sum() < 0.1                  # the round values are individually rare
    s = m.sample(40000, stream(17, "s"))
    assert np.mean(s % 1000 == 0) == pytest.approx(np.mean(x % 1000 == 0), abs=0.04)
    assert np.mean(s % 10 != 0) == pytest.approx(np.mean(x % 10 != 0), abs=0.04)
    assert np.unique(s[:n]).size == pytest.approx(np.unique(x).size, rel=0.15)
    # the same atoms and slab rounded to the granularity alone lose it
    flat = MixedMarginal(m.slab, m.slab_weight, m.atoms, m.atom_probs, granularity=1.0)
    lost = flat.sample(40000, stream(17, "s"))
    assert np.mean(lost % 1000 == 0) < 0.05 < 0.6 < np.mean(x % 1000 == 0)


def test_mixed_rounds_a_few_exceptions_onto_the_granularity():
    r = stream(18, "hundreds")
    x = np.r_[np.rint(r.lognormal(9.0, 1.0, 6000) / 100.0) * 100.0, [1234.0, 77.0, 5551.0]]
    m = MixedMarginal.fit(x, column=DISC, policy=STD, rng=None)
    assert m.granularity == 100.0
    s = m.sample(50000, stream(19, "s"))
    assert np.all(s % 100 == 0)
    assert stats.ks_2samp(x, s).statistic < 0.03
    assert np.all(np.isfinite(m.logpdf(x)))          # an exception is scored where it rounds to


def test_mixed_degenerate_inputs():
    const = MixedMarginal.fit(np.full(40, 7.0), column=DISC, policy=STD, rng=None)
    assert const.atoms.tolist() == [7.0] and const.slab is None
    assert np.all(const.ppf(np.linspace(0, 1, 11)) == 7.0)
    assert const.cdf(np.array([6.0, 7.0])).tolist() == [0.0, 1.0]
    assert np.all(roundtrip(const).ppf(np.array([0.2, 0.9])) == 7.0)
    tiny = MixedMarginal.fit(np.array([1.0, 2.0, 3.5]), column=CONT, policy=STD, rng=None)
    assert tiny.atoms.size == 0 and tiny.slab.kind == "summary"
    assert np.all(np.isfinite(tiny.ppf(np.array([0.0, 0.5, 1.0]))))
    # a few rare rows next to heavy atoms: too few for a slab, merged into the nearest atom
    x = np.r_[np.zeros(300), np.full(200, 10.0), [3.0, 4.0, 9.0]]
    two = MixedMarginal.fit(x, column=DISC, policy=STD, rng=None)
    assert two.atoms.tolist() == [0.0, 10.0] and two.slab is None
    assert two.atom_probs == pytest.approx([302 / 503, 201 / 503], rel=1e-5)
    # negative and positive values on a lattice
    r = stream(20, "signed")
    signed = np.rint(r.normal(0, 3000, 5000) / 10.0) * 10.0
    signed[:600] = 0.0
    neg = MixedMarginal.fit(signed, column=DISC, policy=STD, rng=None)
    assert neg.granularity == 10.0 and 0.0 in neg.atoms
    s = neg.sample(20000, stream(21, "s"))
    assert np.all(s % 10 == 0) and s.min() < -3000 and s.max() > 3000
    assert np.mean(s == 0) == pytest.approx(np.mean(signed == 0), abs=0.01)


def test_mixed_works_with_the_encoder_unchanged():
    """The encoder picks its codec from the column type: randomized PIT for a discrete column
    (uniform within the CDF jump of the value), plain PIT for a continuous one."""
    from ectype.models.encoding import KIND_PIT, KIND_RANDOMIZED, MixedEncoder

    r = stream(22, "encoder")
    n = 6000
    amount = heaped_amounts(r, n)
    ratio = np.where(r.random(n) < 0.4, 0.0, r.lognormal(0.0, 1.0, n))
    df = pl.DataFrame({"amount": amount.astype(np.int64), "ratio": ratio})
    cols = [DISC.model_copy(update={"name": "amount"}), CONT.model_copy(update={"name": "ratio"})]
    margs = {"amount": MixedMarginal.fit(amount, column=cols[0], policy=STD, rng=None),
             "ratio": MixedMarginal.fit(ratio, column=cols[1], policy=STD, rng=None)}
    enc = MixedEncoder.fit(df, cols, margs, STD, stream(23, "enc"))
    specs = enc.to_specs(ArrayStore())
    assert specs["amount"].kind == KIND_RANDOMIZED and specs["ratio"].kind == KIND_PIT
    z = enc.encode(df, stream(24, "z"))
    # jittering inside each jump makes the latent score of the discrete column exactly normal
    assert stats.kstest(z[:, 0], "norm").pvalue > 0.01
    back = enc.decode(z)
    assert back["amount"].to_list() == df["amount"].to_list()
    out = back["ratio"].to_numpy()
    assert np.array_equal(out == 0.0, ratio == 0.0)             # the zeros come back as zeros
    assert np.allclose(out, ratio, rtol=1e-5, atol=1e-6)
    lo, hi = enc._codecs[1].intervals(ratio)                    # the copula sees the tie
    assert np.all((hi - lo)[ratio == 0.0] > 0.35) and np.all((hi - lo)[ratio != 0.0] == 0.0)


def test_mixed_marginals_through_profile_save_load_generate_validate(tmp_path):
    """The whole path: the profiler picks ``mixed`` for a heaped amount and a zero-inflated
    ratio, the fingerprint survives its container, and the sealed granularity targets pass."""
    from ectype.fingerprint.core import Fingerprint
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler
    from ectype.validation.validator import validate

    r = stream(30, "e2e")
    n = 6000
    amount = heaped_amounts(r, n)
    ratio = np.where(r.random(n) < 0.4, 0.0, r.lognormal(0.0, 1.0, n))
    df = pl.DataFrame({"amount": amount.astype(np.int64), "ratio": ratio,
                       "group": r.choice(["a", "b", "c"], n)})
    fp = Profiler(seed=0).fit(df)
    kinds = {c: s.kind for c, s in fp.manifest.model.marginals.items()}
    assert kinds["amount"] == kinds["ratio"] == "mixed"
    assert fp.manifest.model.encodings["amount"].kind == "randomized_pit"
    loaded = Fingerprint.load(fp.save(tmp_path / "m.dfp"))
    assert loaded.content_hash() == fp.content_hash()
    syn = Generator.from_fingerprint(loaded).generate(n, seed=3)
    assert syn.equals(Generator.from_fingerprint(fp).generate(n, seed=3))
    out = syn["amount"].to_numpy()
    assert syn["amount"].dtype == pl.Int64 and out.min() >= 0
    assert np.mean(out == 0) == pytest.approx(np.mean(amount == 0), abs=0.02)
    assert np.mean(out == 2000) == pytest.approx(np.mean(amount == 2000), abs=0.015)
    assert np.unique(out).size == pytest.approx(np.unique(amount).size, rel=0.25)
    assert np.mean(syn["ratio"].to_numpy() == 0.0) == pytest.approx(np.mean(ratio == 0), abs=0.02)
    rep = validate(fp, syn)
    gran = [t for t in rep.sealed.results if t.metric == "univariate.granularity"]
    assert sorted(t.columns[0] for t in gran) == ["amount", "ratio"]
    assert all(t.passed for t in gran), [(t.id, t.distance, t.tolerance) for t in gran]
