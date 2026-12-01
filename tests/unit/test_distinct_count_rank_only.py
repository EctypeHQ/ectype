"""The distinct count of a discrete column on rank-only values (ADR-0031, fourth form).

Whether a discrete column is many-valued (``treat_discrete_as_continuous``), whether the mixed
model joins its candidates (``DISCRETE_MAX_LEVELS`` in ``default_candidates``) and whether
selection runs at all (``n_unique``) read the column's distinct count. The ``m - 1`` most
extreme rows on m - 1 distinct values added m - 1 values of their own, the same rows on one
value one: near the threshold of 50 levels the far rows decided the family. Now the count is
taken on rank-only values, where those rows sit at the ``m``-th value; the counts of rows per
value (point masses, the merge loss) are still read on the values, where fewer than the
minimum on a value are none (the third form).
"""

from __future__ import annotations

import numpy as np
import pytest

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.types import LogicalType, Role

_COL = ColumnSchema(name="k", logical_type=LogicalType.DISCRETE, role=Role.FEATURE,
                    physical_dtype="Int64", integer_valued=True)


def _chosen(v, pol):
    from ectype.profiling.univariate import fit_marginal

    model, diag = fit_marginal(v, _COL, pol, np.random.default_rng(0))
    store = ArrayStore()
    spec = model.to_spec(store, "x")
    return (diag["chosen"], spec.kind, spec.params,
            {a: store.get(ref).tolist() for a, ref in spec.arrays.items()})


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_far_rows_on_distinct_values_do_not_cross_the_level_threshold(policy):
    """45 levels in the body: the ``m - 1`` far rows on one value gave 46 levels (a finite
    support and the count families), on ``m - 1`` distinct values 54 or 64 (continuous
    families). Far on one value, far on distinct values, and their tail controls just beyond
    the body (one value, distinct values) give the same chosen kind and stored model."""
    pol = resolve_policy(policy)
    k = pol.min_category_support - 1
    n = 400
    base = np.random.default_rng([n, 45]).integers(0, 45, n).astype(float)
    top = float(np.sort(base[k:])[-1])
    tables = []
    for start, distinct in ((1000.0, False), (1000.0, True), (top + 1, False), (top + 1, True)):
        v = base.copy()
        v[:k] = start + (np.arange(k) if distinct else 0.0)
        tables.append(v)
    seen = [_chosen(v, pol) for v in tables]
    assert all(s == seen[0] for s in seen[1:]), [s[0] for s in seen]


def _profiled(v: np.ndarray, pol):
    import polars as pl

    from ectype.profiling.structural import profile_structure
    return profile_structure(pl.DataFrame({"k": v.astype(np.int64)}), policy=pol)[0]


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("k_of_m", ["one", "m - 1"])
def test_rows_on_new_values_inside_the_range_do_not_cross_the_level_threshold(policy, k_of_m):
    """50 values (0, 2, ..., 98) of 30 rows each: ``k`` rows moved to new odd values inside the
    range gave 50 + k levels and the mixed model a place among the candidates (a probe of the
    lattice, there with 20 rows each). The limit refuses only by
    ``m`` rows (decision R4): it is compared with the fewest distinct values left when ``m - 1``
    rows are taken away, the smallest groups first, on the rank-only values. With 20 rows a
    value, ``strict`` sits at its minimum: the rows moved away leave values with 19 rows,
    which are none by the third form (a table exactly at a threshold, outside by design)."""
    from ectype.profiling.univariate import fit_marginal

    pol = resolve_policy(policy)
    k = 1 if k_of_m == "one" else pol.min_category_support - 1
    base = np.repeat(np.arange(0, 100, 2), 30).astype(float)
    rows = np.sort(np.random.default_rng(5).permutation(base.size)[:k])
    planted = base.copy()
    planted[rows] = 1 + 2 * np.arange(k)
    got = []
    for v in (base, planted):
        _, diag = fit_marginal(v, _profiled(v, pol), pol, np.random.default_rng(0))
        got.append((diag["chosen"], sorted(diag["candidates"])))
    assert got[0] == got[1], got


@pytest.mark.parametrize("policy,seed", [("standard", 3), ("strict", 5)])
def test_a_column_in_the_band_is_few_valued_only_if_its_finite_support_holds_its_rows(
        policy, seed):
    """The band (the release review's decision after ``ca66a5b``): at most ``DISCRETE_MAX_LEVELS``
    values left when ``m - 1`` rows are taken away, more on the rank-only values. There the
    ``m - 1`` rows decide neither way, and the column is few-valued only if its finite support,
    fitted as the rule fits it, keeps the rank-only rows within its range (the selection's
    range check). A Zipf(2.2) column of 5,000 rows (51 to 59 rank-only values) leaves about 2%
    of its rows beyond its finite support: it gets the mixed model, whose slab carries the
    tail, as it did before the reduced count. Its ``m - 1`` highest rows far away on distinct
    values, far on one value, and their tail controls give the same kind and stored model."""
    from ectype.rng import stream

    pol = resolve_policy(policy)
    k = pol.min_category_support - 1
    x = stream(seed, "band-zipf2.2-5000").zipf(2.2, 5000).astype(float)
    top_rows = np.argsort(x, kind="stable")[-k:]
    body_max = float(np.max(np.delete(x, top_rows)))
    tables = []
    for start, distinct in ((1e6, True), (1e6, False), (body_max + 1, True),
                            (body_max + 1, False)):
        v = x.copy()
        v[top_rows] = start + (np.arange(k) if distinct else 0.0)
        tables.append(v)
    seen = [_chosen(v, pol) for v in tables]
    assert seen[0][0] == "mixed", seen[0][0]
    assert all(s == seen[0] for s in seen[1:]), [s[0] for s in seen]
