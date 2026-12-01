"""What marginal selection scores are computed on (ADR-0031, fourth form).

Every candidate is fitted on the training split and scored on the hold-out, both brought to the
training split's own rank-only range (its ``m - 1`` most extreme values on each side at the
level of its ``m``-th); a schema bound is hard for a training fit only if it is hard for the
full column (fewer than the minimum of the column's rows beyond it). Before, the hold-out was
clipped to the full column's rank-only range while a grid model fitted on the split took the
schema bound as hard whenever the split had fewer than the minimum beyond it: the grid model
then scored ``-inf`` on hold-out values between the two, and for a discrete column the check
that a family fits at least as well as the observed shares was skipped.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ectype.fingerprint.disclosure import resolve_policy
from ectype.profiling.structural import profile_structure
from ectype.profiling.univariate import fit_marginal

GRID = ("empirical", "discrete_empirical")


def _column(values: np.ndarray, policy: str):
    import polars as pl

    [col] = profile_structure(pl.DataFrame({"v": values}), policy=policy)
    return col


def _scores(values: np.ndarray, policy: str, seed: int) -> dict:
    col = _column(values, policy)
    _, diag = fit_marginal(values, col, resolve_policy(policy), np.random.default_rng(seed))
    return diag["candidates"]


def test_a_split_with_few_rows_beyond_a_schema_bound_scores_the_grid_models():
    """Lognormal prices, 400 rows: the schema bounds have at least the minimum of rows beyond
    them on the column; a training split of 320 rows often has fewer."""
    v = np.round(np.random.default_rng(3).lognormal(3.0, 0.5, 400), 2)
    for seed in range(8):
        got = _scores(v, "standard", seed)
        assert math.isfinite(got["empirical"]["score"]), (seed, got["empirical"])


def test_the_observed_shares_check_runs_for_a_count_column():
    """A count column, 2,000 rows: the observed shares are scored on every split, so the check
    that a count family fits at least as well as they do runs."""
    v = np.random.default_rng(4).poisson(4, 2000).astype(float)
    ran = 0
    for seed in range(8):
        got = _scores(v, "standard", seed)
        shares = got["discrete_empirical"]
        assert math.isfinite(shares["score"]), (seed, shares)
        ran += shares["violation"] <= 1.0
    # (the check also needs the shares to pass the range check: a value the training split
    # holds fewer than the minimum times is merged into a neighbour, and a hold-out value there
    # is then outside the finite support, which happens on some splits; listed in ADR-0031)
    assert ran >= 4, ran


def _fixtures(n: int) -> dict[str, np.ndarray]:
    r = np.random.default_rng(n)
    return {
        "normal": np.round(r.normal(50, 10, n), 2),
        "lognormal": np.round(r.lognormal(3, 0.6, n), 2),
        "exponential": np.round(r.exponential(5, n), 3),
        "share": np.round(r.beta(2, 5, n), 4),
        "uniform": np.round(r.uniform(10, 20, n), 2),
        "age": r.integers(18, 90, n).astype(float),
        "count": r.poisson(3, n).astype(float),
        "heavy": np.round(r.standard_t(3, n) * 10 + 100, 2),
    }


def _off_support(values: np.ndarray, policy: str, seed: int) -> int:
    """Held-out values off the training split's finite support, as ``fit_marginal`` splits
    and brings in (the hold-out at the split's rank-only range)."""
    from ectype.fingerprint.disclosure import rank_only
    from ectype.models.marginals import DiscreteEmpiricalMarginal

    pol = resolve_policy(policy)
    perm = np.random.default_rng(seed).permutation(values.size)
    n_hold = int(round(values.size * 0.2))
    hold, train = values[perm[:n_hold]], values[perm[n_hold:]]
    ranked = rank_only(train, pol)
    hold = np.clip(hold, ranked.min(), ranked.max())
    model = DiscreteEmpiricalMarginal.fit(train, column=_column(values, policy), policy=pol,
                                          rng=np.random.default_rng(0))
    return int(np.count_nonzero(~np.isin(hold, model.values)))


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("n", [300, 1200])
def test_no_score_is_nan_and_the_grid_models_score_on_every_fixture(policy, n):
    """Restated (release review, 2026-11-28): a finite support that leaves at least ``m``
    held-out values off its stored support has zero likelihood there, and minus infinity is
    the honest score, as for a family with a support mismatch (``4a9ad41``). Claims: no score
    is NaN; a grid model's score is finite unless at least ``m`` held-out values lie off its
    stored support; the model chosen for ``age`` generates over the column's rank-only range
    (not a support collapsed onto a few values)."""
    from ectype.fingerprint.disclosure import count_minimum, rank_only

    pol = resolve_policy(policy)
    m = count_minimum(pol)
    for name, v in _fixtures(n).items():
        got = _scores(v, policy, 0)
        for kind, r in got.items():
            assert not math.isnan(r["score"]), (name, kind)
        for kind in GRID:
            if kind in got and got[kind].get("reject_reasons") == []:
                if math.isfinite(got[kind]["score"]):
                    continue
                assert kind == "discrete_empirical", (name, kind, got[kind])
                assert _off_support(v, policy, 0) >= m, (name, kind, got[kind])
    v = _fixtures(n)["age"]
    model, _ = fit_marginal(v, _column(v, policy), pol, np.random.default_rng(0))
    g = np.rint(np.asarray(model.ppf((np.arange(4000) + 0.5) / 4000), dtype=float))
    ranked = rank_only(v, pol)
    assert g.min() <= ranked.min() and g.max() >= ranked.max(), (g.min(), g.max())
    assert np.unique(g[(g >= ranked.min()) & (g <= ranked.max())]).size >=         0.9 * np.unique(ranked).size
