"""Statistical checks of marginal selection: known families are recovered (or an acceptable
equivalent is chosen), heavy-tailed / multimodal data falls back to the empirical model, and
tail quantiles stay close to the truth. Columns with point masses, heaping or a granularity of
their own get the mixed spike-and-slab model (ADR-0007); low-cardinality discrete columns keep
a discrete one. Fixed seeds; n = 5000 per draw unless stated."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.models.base import MARGINALS
from ectype.profiling.univariate import (
    discrete_merge_loss,
    fit_marginal,
    treat_discrete_as_continuous,
)
from ectype.rng import stream
from ectype.types import LogicalType

N = 5000
SEEDS = range(6)
MIN_HITS = 5            # out of len(SEEDS)
POLICY = resolve_policy("standard")

CONT = ColumnSchema(name="x", logical_type=LogicalType.CONTINUOUS, physical_dtype="Float64")
DISC = ColumnSchema(name="k", logical_type=LogicalType.DISCRETE, physical_dtype="Int64",
                    integer_valued=True)

# family -> (generator, true distribution, column, acceptable selections)
CASES = {
    "normal": (lambda r: r.normal(5, 2, N), stats.norm(5, 2), CONT,
               {"normal", "lognormal", "gamma"}),       # shifted lognormal/gamma ~ normal
    "lognormal": (lambda r: r.lognormal(1, 0.6, N), stats.lognorm(0.6, scale=np.e), CONT,
                  {"lognormal"}),
    "gamma": (lambda r: r.gamma(2.5, 3, N), stats.gamma(2.5, scale=3), CONT,
              {"gamma", "lognormal"}),
    "beta": (lambda r: r.beta(2, 5, N), stats.beta(2, 5), CONT, {"beta", "gamma"}),
    "uniform": (lambda r: r.uniform(-3, 7, N), stats.uniform(-3, 10), CONT, {"uniform"}),
    "poisson": (lambda r: r.poisson(4, N).astype(float), stats.poisson(4), DISC,
                {"poisson", "negbinom"}),
    "negbinom": (lambda r: r.negative_binomial(3, 0.3, N).astype(float), stats.nbinom(3, 0.3),
                 DISC, {"negbinom"}),
}


def _select(gen, col, seed):
    x = gen(stream(seed, "data"))
    return fit_marginal(x, col, POLICY, stream(seed, "select"))


@pytest.mark.parametrize("family", sorted(CASES))
def test_family_recovered(family):
    gen, true, col, ok = CASES[family]
    chosen = []
    for seed in SEEDS:
        model, diag = _select(gen, col, seed)
        chosen.append(model.kind)
        assert diag["chosen"] == model.kind
        # whatever is chosen, its tails match the truth (relative to the q01..q99 range)
        span = true.ppf(0.99) - true.ppf(0.01)
        err = np.abs(model.ppf(np.array([0.01, 0.5, 0.99])) - true.ppf([0.01, 0.5, 0.99]))
        tol = 1.0 / span + 0.06 if col is DISC else 0.06
        assert np.all(err / span < tol), (family, seed, model.kind, err / span)
    hits = sum(k in ok for k in chosen)
    assert hits >= MIN_HITS, (family, chosen)
    # the exact family itself is the most common choice
    assert chosen.count(family) >= len(SEEDS) // 2, (family, chosen)


@pytest.mark.parametrize("name,gen,true,ok", [
    ("student_t2", lambda r: r.standard_t(2, N), stats.t(2), {"empirical"}),
    ("bimodal", lambda r: np.r_[r.normal(0, 1, N // 2), r.normal(6, 1, N // 2)], None,
     {"empirical"}),
    # a shifted lognormal occasionally passes every check on Pareto(1.5) data; that is sensible
    ("pareto", lambda r: r.pareto(1.5, N) + 1, stats.pareto(1.5), {"empirical", "lognormal"}),
])
def test_heavy_tailed_and_multimodal_fall_back(name, gen, true, ok):
    kinds = []
    for seed in SEEDS[:4]:
        x = gen(stream(seed, name))
        model, diag = fit_marginal(x, CONT, POLICY, stream(seed, "select"))
        kinds.append(model.kind)
        assert model.kind in ok, (name, seed, diag["reason"])
        if model.kind == "empirical":
            assert "fallback" in diag["reason"]
            assert all(not r["passed"] for r in diag["candidates"].values() if r["parametric"])
        # inside the grid the model reproduces the source quantiles (incl. q01/q99) ...
        u = np.array([0.01, 0.25, 0.5, 0.75, 0.99])
        ref = np.quantile(x, u)
        span = ref[-1] - ref[0]
        rel = np.abs(model.ppf(u) - ref) / span
        assert np.all(rel[1:-1] < 0.01), (name, seed, rel)
        # q01/q99 sit between wide outer grid points; power-law tails bend more than the
        # exponential edge interpolation, so allow a bounded error there
        assert np.all(rel[[0, -1]] < 0.15), (name, seed, rel)
        if true is not None:   # ... and the truth in the body (tails are too noisy at n=5000)
            t = true.ppf(u)
            assert np.all(np.abs(model.ppf(u) - t)[1:-1] / (t[-1] - t[0]) < 0.05), (name, seed)
        # extrapolated tails are finite, ordered and the right order of magnitude
        far = model.ppf(np.array([1e-6, 0.001, 0.999, 1 - 1e-6]))
        assert np.all(np.isfinite(far)) and np.all(np.diff(far) > 0)
        if true is not None:
            q999 = true.ppf(0.999)
            assert 0.4 * q999 < far[2] < 2.5 * q999, (name, seed, far[2], q999)
    assert kinds.count("empirical") >= 3, (name, kinds)


def test_heavy_tailed_counts_fall_back():
    """Zipf counts: no parametric family fits. A finite support stops at its largest
    well-supported value (about 15 to 20 here) and leaves 2% of the rows beyond its range, so
    the mixed model, whose slab carries the tail, is the fallback."""
    for seed in SEEDS[:4]:
        x = stream(seed, "zipf").zipf(2.2, N).astype(float)
        model, diag = fit_marginal(x, DISC, POLICY, stream(seed, "select"))
        assert model.kind == "mixed", (seed, diag["reason"])
        assert "fallback" in diag["reason"]
        assert all(not r["passed"] for r in diag["candidates"].values() if r["parametric"])
        finite = diag["candidates"]["discrete_empirical"]
        assert finite["outside_range"] > 0.01 and finite["violation"] > 1
        assert diag["candidates"]["mixed"]["outside_range"] == 0.0
        assert abs(model.ppf(np.array([0.5]))[0] - np.median(x)) <= 1
        q99 = np.quantile(x, 0.99)
        assert abs(model.ppf(np.array([0.99]))[0] - q99) <= 0.15 * q99
        s = model.sample(N, stream(seed, "sample"))
        assert s.max() > 5 * q99 and np.all(s == np.round(s)) and s.min() >= 1
        assert np.unique(s).size == pytest.approx(np.unique(x).size, rel=0.3)


def test_samples_match_source_distribution():
    """Sampling the selected model reproduces the source (two-sample KS)."""
    for family in ("lognormal", "gamma", "uniform"):
        gen, _, col, _ = CASES[family]
        x = gen(stream(11, "data"))
        model, _ = fit_marginal(x, col, POLICY, stream(11, "select"))
        s = model.sample(N, stream(11, "sample"))
        assert stats.ks_2samp(x, s).pvalue > 0.001, family


# -- point masses, heaping and granularity (ADR-0007) -----------------------------------------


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


def recurring_gains(r: np.random.Generator, n: int) -> np.ndarray:
    """Mostly zero, otherwise one of 60 recurring amounts, plus a few one-off amounts."""
    amounts = np.unique(r.integers(100, 50000, 60)).astype(float)
    x = np.zeros(n)
    hit = r.random(n) < 0.08
    x[hit] = r.choice(amounts, int(hit.sum()))
    odd = r.random(n) < 0.004
    x[odd] = r.integers(100, 50000, int(odd.sum()))
    return x


def test_zero_inflated_heaped_amounts_get_the_mixed_model():
    n = 20000
    for seed in SEEDS[:3]:
        x = heaped_amounts(stream(seed, "amounts"), n)
        model, diag = fit_marginal(x, DISC, POLICY, stream(seed, "select"))
        assert model.kind == "mixed", (seed, diag["reason"])
        assert diag["chosen"] == "mixed" and diag["atoms"] >= 7 and diag["granularity"] == 1.0
        assert "discrete_empirical" not in diag["candidates"]        # many-valued
        s = model.sample(n, stream(seed, "sample"))
        d_x = np.unique(x).size
        assert d_x > 3000
        assert abs(np.unique(s).size - d_x) <= 0.25 * d_x            # the distinct values
        assert abs(np.mean(s == 0) - np.mean(x == 0)) < 0.01         # the zero share
        for v in (1000.0, 2000.0, 3000.0, 5000.0):                   # the heaps
            assert abs(np.mean(s == v) - np.mean(x == v)) < 0.01, (seed, v)
        assert abs(np.mean(s % 100 == 0) - np.mean(x % 100 == 0)) < 0.03
        assert stats.ks_2samp(x, s).statistic < 0.02
        # what a finite support does to this column: about a hundred values
        finite = MARGINALS.get("discrete_empirical").fit(x, column=DISC, policy=POLICY, rng=None)
        assert np.unique(finite.sample(n, stream(seed, "sample"))).size < 0.05 * d_x


def test_many_valued_rule():
    r = stream(0, "rule")
    amounts = heaped_amounts(r, 20000)
    # heavy point masses do not make a column discrete: most rows sit on rare values
    assert discrete_merge_loss(amounts, 10, 101) > 0.3
    assert treat_discrete_as_continuous(amounts, 10, 101)
    codes = r.choice(np.arange(-2.0, 9.0), 20000)
    assert not treat_discrete_as_continuous(codes, 10, 101)
    gains = recurring_gains(r, 20000)
    assert np.unique(gains).size > 50 and discrete_merge_loss(gains, 10, 101) < 0.02
    assert not treat_discrete_as_continuous(gains, 10, 101)
    # every value is well supported, but there are more of them than a finite support stores
    dense = r.integers(0, 600, 60000).astype(float)
    assert discrete_merge_loss(dense, 10) == 0.0
    assert treat_discrete_as_continuous(dense, 10, 101)
    assert not treat_discrete_as_continuous(dense, 10)


@pytest.mark.parametrize("name,gen", [
    ("codes", lambda r: r.choice(np.arange(-2.0, 9.0), N,
                                 p=[.09, .19, .49, .12, .09, .01, .004, .002, .002, .001, .001])),
    ("heaped_hours", lambda r: np.where(r.random(N) < 0.55, r.choice([20.0, 35, 40, 45, 50, 60], N,
                                                                     p=[.05, .05, .7, .08, .08, .04]),
                                        np.clip(np.rint(r.normal(40, 12, N)), 15, 65))),
    ("recurring_gains", lambda r: recurring_gains(r, 4 * N)),
    ("small_counts", lambda r: r.poisson(2.5, N).astype(float)),
])
def test_low_cardinality_discrete_columns_keep_a_discrete_model(name, gen):
    for seed in SEEDS[:3]:
        x = gen(stream(seed, name))
        model, diag = fit_marginal(x, DISC, POLICY, stream(seed, "select"))
        assert model.kind in {"poisson", "negbinom", "discrete_empirical"}, (name, seed,
                                                                           diag["reason"])
        s = model.sample(x.size, stream(seed, "sample"))
        top = np.argsort(-np.unique(x, return_counts=True)[1])[:3]
        for v in np.unique(x)[top]:
            assert abs(np.mean(s == v) - np.mean(x == v)) < 0.03, (name, seed, v)


def test_continuous_column_with_point_masses_gets_the_mixed_model():
    for seed in SEEDS[:3]:
        r = stream(seed, "zero_inflated")
        x = np.where(r.random(N) < 0.3, 0.0, r.lognormal(1.0, 0.8, N))
        model, diag = fit_marginal(x, CONT, POLICY, stream(seed, "select"))
        assert model.kind == "mixed", (seed, diag["reason"])
        assert model.atoms.tolist() == [0.0] and model.granularity == 0.0
        for kind in ("lognormal", "gamma", "normal"):               # no family has a spike
            assert not diag["candidates"][kind]["passed"]
        s = model.sample(N, stream(seed, "sample"))
        assert abs(np.mean(s == 0.0) - np.mean(x == 0.0)) < 0.01
        assert stats.ks_2samp(x[x > 0], s[s > 0]).pvalue > 0.001
    # a column without ties is not offered the mixed model at all
    plain = stream(0, "plain").lognormal(1.0, 0.8, N)
    _, diag = fit_marginal(plain, CONT, POLICY, stream(0, "select"))
    assert "mixed" not in diag["candidates"]


def test_point_mass_check_rejects_a_family_that_misses_a_spike():
    """A spike too small for the KS check to see: 1.5% of the rows hold one exact value. The
    right family passes KS and tails, and would generate that value never."""
    n = 50000
    for seed in SEEDS[:2]:
        r = stream(seed, "spike")
        x = r.lognormal(1.0, 0.5, n)
        x[r.random(n) < 0.015] = 3.0
        model, diag = fit_marginal(x, CONT, POLICY, stream(seed, "select"))
        lognormal = diag["candidates"]["lognormal"]
        assert lognormal["ks_statistic"] < 0.03 and lognormal["tail_error"] <= lognormal[
            "tail_allowed"]
        assert not lognormal["passed"] and len(lognormal["reject_reasons"]) == 1
        assert "point-mass" in lognormal["reject_reasons"][0]
        assert lognormal["atom_error"] == pytest.approx(0.015, abs=0.003)
        # a family rejected by KS or tails is not put through the granularity checks
        assert "atom_error" not in diag["candidates"]["normal"]
        assert model.kind == "mixed" and model.atoms.tolist() == [3.0], (seed, diag["reason"])
        s = model.sample(n, stream(seed, "sample"))
        assert np.mean(s == 3.0) == pytest.approx(0.015, abs=0.003)


def test_granularity_check_rejects_a_family_that_ignores_rounding():
    """Amounts recorded in hundreds: a normal distribution passes the KS and tail checks, but
    its integer-rounded draws would show thousands of values the source never takes."""
    for seed in SEEDS[:3]:
        x = np.rint(stream(seed, "hundreds").normal(50000, 9000, N) / 100.0) * 100.0
        model, diag = fit_marginal(x, DISC, POLICY, stream(seed, "select"))
        normal = diag["candidates"]["normal"]
        assert normal["ks_pvalue"] > 0.01 and normal["tail_error"] <= normal["tail_allowed"]
        assert not normal["passed"] and len(normal["reject_reasons"]) == 1
        assert "distinct values" in normal["reject_reasons"][0]
        assert model.kind == "mixed" and model.granularity == 100.0, (seed, diag["reason"])
        s = model.sample(N, stream(seed, "sample"))
        assert np.all(s % 100 == 0)
        assert np.unique(s).size == pytest.approx(np.unique(x).size, rel=0.25)
        assert stats.ks_2samp(x, s).statistic < 0.03


def _two_humps(r: np.random.Generator, n: int) -> np.ndarray:
    return np.where(r.random(n) < 0.5, r.lognormal(3.0, 0.5, n), r.lognormal(5.3, 0.3, n))


def _thousandths(v: np.ndarray) -> np.ndarray:
    return np.abs(v * 1000.0 - np.rint(v * 1000.0)) < 1e-6


def test_rounding_that_depends_on_the_magnitude_gets_the_mixed_model():
    """A continuous column recorded to six significant digits: four decimals below 100, three
    above. No value repeats, so it has no point mass and its distinct count says nothing; the
    mixed model is still offered (the column sits on a decimal lattice) and finds the rounding
    level of each magnitude band."""
    col = ColumnSchema(name="x", logical_type=LogicalType.CONTINUOUS, physical_dtype="Float64",
                       decimals=4)
    n = 20000
    for seed in SEEDS[:3]:
        x = _two_humps(stream(seed, "digits"), n)
        x = np.where(x >= 100.0, np.round(x, 3), np.round(x, 4))
        assert np.unique(x, return_counts=True)[1].max() < 10
        model, diag = fit_marginal(x, col, POLICY, stream(seed, "select"))
        assert model.kind == "mixed", (seed, diag["reason"])
        assert model.atoms.size == 0
        assert model.level_steps.tolist() == pytest.approx([1e-4, 1e-3])
        s = model.sample(n, stream(seed, "sample"))
        big = s >= 100.0
        assert np.mean(_thousandths(s[big])) > 0.98         # three decimals above 100 ...
        assert np.mean(_thousandths(s[~big])) < 0.15        # ... four below (1 in 10 by chance)
        assert np.mean(_thousandths(x[x < 100.0])) < 0.15
        assert stats.ks_2samp(x, s).statistic < 0.02
        # the plain quantile model rounds every draw to the column's four decimals
        plain = np.round(MARGINALS.get("empirical").fit(x, column=col, policy=POLICY, rng=None)
                         .sample(n, stream(seed, "sample")), 4)
        assert np.mean(_thousandths(plain[plain >= 100.0])) < 0.15
    # four decimals throughout: the mixed model has nothing to add and is set aside
    x = np.round(_two_humps(stream(0, "digits"), n), 4)
    model, diag = fit_marginal(x, col, POLICY, stream(0, "select"))
    assert model.kind == "empirical"
    assert "same as empirical" in diag["candidates"]["mixed"]["reject_reasons"][0]


COUNT_SEEDS = range(12)


@pytest.mark.xfail(strict=True, reason="under a minimum above 1 the family and the observed "
                   "shares are compared on the brought-in held-out values without a margin: "
                   "8 of the 12 mixed-rate tables keep the finite support (9 asked), the others "
                   "get a negative binomial whose shares of 0, 1 and 4 miss by points")
def test_count_family_must_fit_as_well_as_the_observed_shares():
    """Two rates mixed in one count column (3% of rows at rate 6, the rest at 1.2). A negative
    binomial passes the KS and tail checks on a 1,000-row holdout and misses the shares of 0,
    1 and 4 by two to three points, which a validator sees. The observed shares fit the
    held-out values better with the parameter penalty counted, so the finite support is used.
    """
    def gen(r):
        return r.poisson(np.where(r.random(N) < 0.03, 6.0, 1.2)).astype(float)

    kinds = []
    for seed in COUNT_SEEDS:
        model, diag = _select(gen, DISC, seed)
        kinds.append(model.kind)
        if model.kind == "discrete_empirical":
            x = gen(stream(seed, "data"))
            drawn = model.ppf((np.arange(100_000) + 0.5) / 100_000)
            for v in range(5):
                assert abs(np.mean(drawn == v) - np.mean(x == v)) < 0.005, (seed, v)
            rejected = [r for c in ("poisson", "negbinom")
                        for r in diag["candidates"][c]["reject_reasons"]]
            assert rejected and all("KS" in r or "tail" in r or "observed shares" in r
                                    or "body check" in r for r in rejected), rejected
    assert kinds.count("discrete_empirical") >= 9, kinds


@pytest.mark.parametrize("name,gen", [
    ("poisson", lambda r: r.poisson(1.3, N).astype(float)),
    ("negbinom", lambda r: r.negative_binomial(2, 0.6, N).astype(float)),
    ("geometric", lambda r: (r.geometric(0.3, N) - 1).astype(float)),
])
def test_a_true_count_family_keeps_its_family(name, gen):
    """The rule above does not turn every count column into stored shares: when the data
    does follow a count family, the family's fewer parameters win the held-out comparison."""
    kinds = [_select(gen, DISC, seed)[0].kind for seed in COUNT_SEEDS]
    assert sum(k in ("poisson", "negbinom") for k in kinds) >= 10, (name, kinds)
