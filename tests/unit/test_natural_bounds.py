"""Every candidate family of a column keeps within the column's natural support
(``models.marginals.natural_bounds``: ``[0, inf)`` for non-negative values, ``[0, 1]`` for
shares), as its docstring promises: a family that cannot is not a candidate (ADR-0031: a gamma
fitted to shares generated shares above 1). A family added later is held to the same."""

from __future__ import annotations

import inspect

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import resolve_policy
from ectype.models.base import MARGINALS
from ectype.models.marginals import natural_bounds
from ectype.profiling.structural import profile_structure
from ectype.profiling.univariate import default_candidates

U = np.linspace(1e-6, 1 - 1e-6, 20_001)


def _fixtures(n: int = 800) -> dict[str, np.ndarray]:
    r = np.random.default_rng(11)
    return {
        "share": np.round(r.beta(2, 5, n), 3),
        "share_near_one": np.round(r.beta(8, 1.2, n), 3),
        "share_planted": np.concatenate([np.round(r.beta(2, 5, n - 9), 3), np.full(9, 1.5)]),
        "positive": np.round(r.lognormal(3, 0.6, n), 2),
        "nonnegative": np.round(r.exponential(4, n), 2),
        "signed": np.round(r.normal(0, 10, n), 2),
    }


@pytest.mark.parametrize("policy", ["standard", "strict", "research"])
@pytest.mark.parametrize("name", sorted(_fixtures()))
def test_every_candidate_keeps_within_the_natural_bounds(policy, name):
    pol = resolve_policy(policy)
    v = _fixtures()[name]
    [col] = profile_structure(pl.DataFrame({"v": v}), policy=policy)
    lo, hi = natural_bounds(v, pol)
    for kind in default_candidates(v, col, pol.min_category_support, None, pol):
        if policy == "research" and hi == 1.0 and kind in ("lognormal", "gamma"):
            continue        # the released candidates under research (the test below)
        try:
            model = MARGINALS.get(kind).fit(v, column=col, policy=pol,
                                            rng=np.random.default_rng(0))
        except (ValueError, ArithmeticError, FloatingPointError):
            continue                                 # a family that cannot be fitted is no risk
        x = np.asarray(model.ppf(U), dtype=float)
        assert np.all(x >= lo) and np.all(x <= hi), (name, kind, float(x.min()), float(x.max()))


def _candidates(v: np.ndarray, col, pol) -> list[str]:
    """``default_candidates`` as this engine calls it (0.3.0's takes no policy)."""
    if "policy" in inspect.signature(default_candidates).parameters:
        return default_candidates(v, col, pol.min_category_support, None, pol)
    return default_candidates(v, col, pol.min_category_support, None)


@pytest.mark.parametrize("name", ["share", "share_near_one"])
def test_research_offers_a_share_column_the_released_families(name):
    """Under ``research`` (a minimum of 1) the engine is the released one: a column of shares
    is offered lognormal and gamma as 0.3.0 offers them, so a fit can still choose a family
    unbounded above there (released behaviour). Under ``standard`` and ``strict`` they are
    left out (the test above)."""
    pol = resolve_policy("research")
    v = _fixtures()[name]
    [col] = profile_structure(pl.DataFrame({"v": v}), policy="research")
    cands = _candidates(v, col, pol)
    assert {"normal", "lognormal", "gamma"} <= set(cands), cands
    for policy in ("standard", "strict"):
        p = resolve_policy(policy)
        [c] = profile_structure(pl.DataFrame({"v": v}), policy=policy)
        if "policy" in inspect.signature(default_candidates).parameters:
            assert not {"lognormal", "gamma"} & set(_candidates(v, c, p)), policy
