"""A count column keeps its family's tails in the chain copula (ADR-0031, count columns).

The latent scores see the ``m - 1`` most extreme values on each side by rank only: they are
encoded at the ``m``-th (the fourth form). The chain copula models a count column's values as
atoms of the encoder's intervals and stores a leaf's share of each, so the atoms beyond the
``m``-th value held no row and were never generated: a Poisson(5) column of 400 rows with a
Poisson marginal of rate 5.1 was generated on 1 to 10 only (generated over source standard
deviation 0.889, against 0.966 on the base engine and 0.959 with the Gaussian copula). Now the
atoms beyond the ``m``-th value on each side are one atom with it: the leaves store the share
of "the ``m``-th value or beyond", and the marginal decides where in it a draw lies. Under
``research`` nothing is brought in and the atoms are the marginal's, as before.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.disclosure import rank_only, resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.models.base import marginal_from_spec
from ectype.models.encoding import MixedEncoder, marginal_atoms
from ectype.models.marginals import NegBinomMarginal, PoissonMarginal, bound_holds
from ectype.types import LogicalType, Role


def _poisson_table(seed: int, n: int = 400) -> pl.DataFrame:
    r = np.random.default_rng([n, seed, 13, 7])
    return pl.DataFrame({"x": r.normal(100, 15, n), "k": r.poisson(5, n).astype(np.int64)})


@pytest.mark.parametrize("policy,seed", [("standard", 1), ("strict", 4)])
def test_a_poisson_column_is_generated_with_its_tails(policy, seed):
    df = _poisson_table(seed)
    fp = ectype.Profiler(policy, seed=0).fit(df)
    spec = fp.manifest.model.marginals["k"]
    # the fixture's premise (restated by the release review's word): a count family; where the
    # column's lower bound holds as hard above 0 (fewer than m rows below it, at least m on
    # it) the model is a negative binomial whose origin is that bound (decision (ii), ADR-0031)
    assert spec.kind in ("poisson", "negbinom")
    pol = resolve_policy(policy)
    k = df["k"].to_numpy().astype(float)
    col = next(c for c in fp.manifest.columns if c.name == "k")
    if (col.min_value is not None and float(col.min_value) > 0
            and bound_holds(k, col, upper=False, policy=pol)):
        assert spec.kind == "negbinom" and float(spec.params["shift"]) == float(col.min_value)
    assert fp.manifest.model.joint.kind == "chain_copula"
    model = marginal_from_spec(spec, fp.arrays)
    grid = np.arange(0.0, 400.0)
    mass = np.diff(np.concatenate([[0.0], np.asarray(model.cdf(grid), dtype=float)]))
    sd = float(np.sqrt(np.dot(mass, (grid - np.dot(mass, grid)) ** 2)))
    edges = rank_only(k, pol)
    lo, hi = float(edges.min()), float(edges.max())
    beyond = float(model.cdf(np.array([lo - 1]))[0] + 1.0 - model.cdf(np.array([hi]))[0])
    n_gen = 40_000
    g = ectype.Generator(fp).generate(n_gen, seed=1)["k"].to_numpy().astype(float)
    out = float(np.mean((g < lo) | (g > hi)))
    # the marginal's mass beyond the m-th values is generated (within 5 binomial sd)
    assert abs(out - beyond) < 5 * np.sqrt(beyond * (1 - beyond) / n_gen) + 1e-4, (out, beyond)
    # and the spread is the marginal's
    assert abs(g.std() / sd - 1) < 0.03, (g.std(), sd)


def _col() -> ColumnSchema:
    return ColumnSchema(name="k", logical_type=LogicalType.DISCRETE, role=Role.FEATURE,
                        physical_dtype="Int64", integer_valued=True)


@pytest.mark.parametrize("marginal", [PoissonMarginal(lam=5.0),
                                      NegBinomMarginal(shift=0.0, r=2.0, mu=6.0)])
@pytest.mark.parametrize("policy", ["standard", "strict", "research"])
def test_the_atoms_beyond_the_mth_values_are_one_atom_with_them(marginal, policy):
    pol = resolve_policy(policy)
    v = np.random.default_rng(3).poisson(5, 400).astype(float)
    df = pl.DataFrame({"k": v.astype(np.int64)})
    enc = MixedEncoder.fit(df, [_col()], {"k": marginal}, pol, np.random.default_rng(0))
    atoms = enc.fitted_atoms["k"]
    lo_m, hi_m = marginal_atoms(marginal)
    if policy == "research":                     # nothing is brought in: the marginal's atoms
        assert np.array_equal(atoms.lower[0], lo_m) and np.array_equal(atoms.upper[0], hi_m)
        return
    r = rank_only(v, pol)
    e_lo, e_hi = float(r.min()), float(r.max())
    lower, upper = atoms.lower[0], atoms.upper[0]
    # the first atom runs from the marginal's own start to the m-th lowest value's end, the
    # last from the m-th highest value's start to the marginal's own end
    assert lower[0] == lo_m[0] and upper[-1] == hi_m[-1]
    assert np.isclose(upper[0], float(marginal.cdf(np.array([e_lo]))[0]))
    assert np.isclose(lower[-1], float(marginal.cdf_left(np.array([e_hi]))[0]))
    # the atoms between are the marginal's
    inner = (lo_m >= upper[0] - 1e-12) & (hi_m <= lower[-1] + 1e-12)
    assert np.array_equal(lower[1:-1], lo_m[inner]) and np.array_equal(upper[1:-1], hi_m[inner])


def test_the_merged_atoms_are_the_same_for_a_far_value_and_its_tail_control():
    """The edges are the m-th values: a few rows far out and the same rows just beyond the
    others' extreme give the same atoms (fourth form)."""
    pol = resolve_policy("standard")
    base = np.random.default_rng(5).poisson(5, 400).astype(float)
    out = []
    for far in (True, False):
        v = base.copy()
        v[:9] = 1000.0 if far else base[9:].max() + 1
        df = pl.DataFrame({"k": v.astype(np.int64)})
        enc = MixedEncoder.fit(df, [_col()], {"k": PoissonMarginal(lam=5.0)}, pol,
                               np.random.default_rng(0))
        a = enc.fitted_atoms["k"]
        out.append((a.lower.tobytes(), a.upper.tobytes()))
    assert out[0] == out[1]


def test_a_finite_support_on_a_small_table_keeps_its_values_and_its_dependence():
    """40 rows: the rows of the values the finite support does not store are encoded at the
    value the support gives them to; encoded at their own values they sat between its atoms,
    and the chain either never generated the outer values (0.716 of the source's spread) or,
    with the atoms beyond the m-th values merged, saw one atom and lost the column's
    dependence (0.02). The fixture (changed by the release review's decision of 2026-11-28) has three
    values held by 10 rows or more (4, 5, 6: 10, 19, 11 rows): a small column in which no value
    holds 10 rows is now a summary, its group values and its spread read by rank only."""
    r = np.random.default_rng([40, 41, 99])
    z = r.normal(size=40)
    k = np.clip(np.round(5 + 0.8 * z + r.normal(0, 0.3, 40)), 0, None).astype(np.int64)
    df = pl.DataFrame({"x": 100 + 15 * z, "k": k})
    fp = ectype.Profiler("standard", seed=0).fit(df)
    assert fp.manifest.model.marginals["k"].kind == "discrete_empirical"   # the premise
    g = ectype.Generator(fp).generate(5000, seed=1)
    assert np.corrcoef(g["x"], g["k"])[0, 1] > 0.7
    assert g["k"].std() / df["k"].std() > 0.9


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("offset", [0, 50])
def test_the_origin_and_the_censored_score_are_the_same_for_a_far_value_and_its_tail_control(
        policy, offset):
    """The origin choice of a shifted count and the censored hold-out score see the rank-only
    values over all rows (ADR-0031): ``m - 1`` rows far out and the same rows just beyond the
    others' extreme give the same chosen model and parameters."""
    from ectype.fingerprint.core import ArrayStore
    from ectype.profiling.univariate import fit_marginal

    pol = resolve_policy(policy)
    k = pol.min_category_support - 1
    base = offset + np.random.default_rng(11).poisson(5, 400).astype(float)
    chosen = []
    for side in ("high", "low"):
        for far in (True, False):
            v = base.copy()
            if side == "high":
                v[:k] = 1000.0 + offset if far else base[k:].max() + 1
            else:
                v[:k] = 0.0 if far else max(base[k:].min() - 1, 0.0)
            if side == "low" and offset == 0:
                continue                      # a count at 0 has no room below
            model, diag = fit_marginal(v, _col(), pol, np.random.default_rng(0))
            spec = model.to_spec(ArrayStore(), "k")
            chosen.append((side, far, diag["chosen"], spec.params, spec.arrays))
    for j in range(0, len(chosen), 2):
        assert chosen[j][2:] == chosen[j + 1][2:], (chosen[j], chosen[j + 1])


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_the_body_check_is_the_same_for_a_far_value_and_its_tail_control(policy):
    """The body check of a count family where the observed shares cannot be compared sees the
    rank-only values over all rows: on a zero-heavy column, ``m - 1`` rows far out and the
    same rows just beyond the others' maximum give the same decision and model."""
    from ectype.fingerprint.core import ArrayStore
    from ectype.profiling.univariate import fit_marginal

    pol = resolve_policy(policy)
    k = pol.min_category_support - 1
    r = np.random.default_rng([400, 3, 13, 10])
    base = np.where(r.random(400) < 0.7, 0, r.poisson(4, 400) + 1).astype(float)
    got = []
    for far in (True, False):
        v = base.copy()
        v[:k] = 1000.0 if far else base[k:].max() + 1
        model, diag = fit_marginal(v, _col(), pol, np.random.default_rng(5))
        spec = model.to_spec(ArrayStore(), "k")
        body = {c: (d.get("body_pvalue"), d.get("body_distance"))
                for c, d in diag["candidates"].items()}
        got.append((diag["chosen"], body, spec.params, spec.arrays))
    assert got[0] == got[1]


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("n", [60, 400])
def test_the_mixed_model_is_the_same_for_a_far_value_and_its_tail_control(policy, n):
    """The mixed model of a zero-heavy count. Under strict, 19 rows far out moved the stored
    slab (400 rows: location 1.702 against 1.698): the zero atom's smooth baseline counted the
    rare rows around it where they were, and a slab of few rows was summarised on its own
    rank-only values, of which the far rows were most. Now the baseline reads the column's
    rows by rank only, and a coarse slab reads magnitudes within the column's rank-only range."""
    from ectype.fingerprint.core import ArrayStore
    from ectype.models.marginals import MixedMarginal

    pol = resolve_policy(policy)
    k = pol.min_category_support - 1
    r = np.random.default_rng([n, 3, 13, 10])
    base = np.where(r.random(n) < 0.7, 0, r.poisson(4, n) + 1).astype(float)
    got = []
    for far in (True, False):
        v = base.copy()
        v[:k] = 1000.0 if far else base[k:].max() + 1
        m = MixedMarginal.fit(v, column=_col(), policy=pol, rng=np.random.default_rng(0))
        spec = m.to_spec(ArrayStore(), "k")
        got.append((spec.params, spec.arrays))
    assert got[0] == got[1]
