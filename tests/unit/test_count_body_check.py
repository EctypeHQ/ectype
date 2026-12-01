"""The body of a count family, where the observed shares cannot be compared (ADR-0031).

Under the fourth form a count family is judged only up to the column's ``m``-th values, and
the comparison with the observed shares needs a usable finite support. A zero-heavy column
(70% zeros, else 1 + Poisson(4)) has neither: too many rows on values held by fewer than ``m``
rows, and a hold-out KS of 20 rows with no power. A negative binomial, monotone on a column
peaked at 4 to 5, was chosen in 23 to 40 of 40 tables and overshot the source's spread by
1.24 to 1.37. Now (a) a count family refitted on all rows must pass a G test of its body on
all rank-only values (p-value below ``SPIKE_MAX_PVALUE`` and a lattice distance above
``KS_STAT_MAX`` to reject), and (b) the mixed model is offered to a discrete column whose
finite support cannot hold its rows.
"""

from __future__ import annotations

import numpy as np
import polars as pl

import ectype
from ectype.fingerprint.disclosure import rank_only, resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.models.marginals import NegBinomMarginal, PoissonMarginal
from ectype.profiling.univariate import default_candidates
from ectype.types import LogicalType, Role


def _col() -> ColumnSchema:
    return ColumnSchema(name="k", logical_type=LogicalType.DISCRETE, role=Role.FEATURE,
                        physical_dtype="Int64", integer_valued=True)


def _zero_heavy(n: int, seed: int) -> np.ndarray:
    r = np.random.default_rng([n, seed, 13, 10])
    r.normal(100, 15, n)
    return np.where(r.random(n) < 0.7, 0, r.poisson(4, n) + 1).astype(float)


def test_the_body_check_refuses_a_monotone_family_on_a_humped_count():
    from ectype.profiling.univariate import KS_STAT_MAX, SPIKE_MAX_PVALUE, _body_check

    a = rank_only(_zero_heavy(400, 0), resolve_policy("standard"))
    p, d = _body_check(NegBinomMarginal.fit(a, policy="standard"), a)
    assert p < SPIKE_MAX_PVALUE and d > KS_STAT_MAX, (p, d)
    v = rank_only(np.random.default_rng(1).poisson(5, 400).astype(float),
                  resolve_policy("standard"))
    p, d = _body_check(PoissonMarginal.fit(v, policy="standard"), v)
    assert p > SPIKE_MAX_PVALUE, (p, d)


def test_mixed_is_offered_where_the_finite_support_cannot_hold_the_rows():
    x = _zero_heavy(100, 0)
    assert np.unique(x).size <= 50                         # not by the number of values
    assert "mixed" in default_candidates(x, _col(), 10, 101)
    # a column the finite support holds keeps its candidates
    y = np.random.default_rng(2).poisson(5, 2000).astype(float)
    assert default_candidates(y, _col(), 10, 101) == ["poisson", "negbinom",
                                                      "discrete_empirical"]


def test_a_zero_heavy_column_of_400_rows_gets_no_count_family():
    """400 rows, standard: where the observed shares cannot be compared, the negative
    binomial was chosen and generated 1.56 times the source's spread.

    The negative binomial must be refused by the body check or by the tail check (the tail
    check reads the piles of the clipped held-out values, 07935c0, and refuses it first on
    these seeds); the test fails when neither refuses it on any seed."""
    refused = 0
    for seed in range(8):
        r = np.random.default_rng([400, seed, 13, 10])
        x = r.normal(100, 15, 400)
        k = np.where(r.random(400) < 0.7, 0, r.poisson(4, 400) + 1).astype(np.int64)
        fp = ectype.Profiler("standard", seed=0).fit(pl.DataFrame({"x": x, "k": k}))
        assert fp.manifest.model.marginals["k"].kind not in ("poisson", "negbinom"), seed
        cands = fp.diagnostics["marginal_selection"]["k"]["candidates"]
        refused += any("body check" in r or "tail error" in r
                       for r in cands["negbinom"]["reject_reasons"])
    assert refused >= 1


def test_a_mixed_integer_column_is_generated_with_its_tails():
    """The chain copula's atoms beyond the m-th values (5fadb0e) do not truncate a mixed
    integer column: its mass beyond them is generated."""
    r = np.random.default_rng([400, 2, 13, 10])
    x = r.normal(100, 15, 400)
    k = np.where(r.random(400) < 0.7, 0, r.poisson(4, 400) + 1)
    df = pl.DataFrame({"x": x, "k": k.astype(np.int64)})
    fp = ectype.Profiler("standard", seed=0).fit(df)
    spec = fp.manifest.model.marginals["k"]
    assert spec.kind == "mixed", spec.kind                 # the fixture's premise
    from ectype.models.base import marginal_from_spec
    marginal = marginal_from_spec(spec, fp.arrays)
    edge = float(rank_only(k.astype(float), resolve_policy("standard")).max())
    beyond = 1.0 - float(marginal.cdf(np.array([edge]))[0])
    n_gen = 40_000
    g = ectype.Generator(fp).generate(n_gen, seed=1)["k"].to_numpy().astype(float)
    out = float(np.mean(g > edge))
    assert beyond > 0.002                                  # the premise: a tail beyond
    assert abs(out - beyond) < 5 * np.sqrt(beyond * (1 - beyond) / n_gen) + 1e-3, (out, beyond)
