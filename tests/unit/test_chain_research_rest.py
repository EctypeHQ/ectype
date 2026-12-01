"""Under ``research`` the chain copula's leaves keep the released rest (ADR-0031: ``research``
stays bit for bit with the released 0.3.0, tag ``released-0.3.0``).

The chain's cell minimum is ``max(leaf floor, rare_cell_min)``: under ``research`` it is the
leaf floor (5), not the policy's minimum of 1. The family's stage-1 rule (a rest below
``cell_min`` is dropped, ``ff798db``) is a rule for a policy with a minimum above 1; under
``research`` the released rule holds: a rest of fewer than ``cell_min / 2`` rows is dropped,
a larger one below ``cell_min`` is counted as ``cell_min``. Found by the ``research`` probe
(``benchmarks/tools/below_minimum_probes.py research``): the lines ``400 poisson 0`` and
``400 poisson 1`` differed from the tag's.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.disclosure import POLICIES
from ectype.models.base import joint_from_spec
from ectype.models.chain import STORE_BITS, _pool


def _probe_table(seed: int) -> pl.DataFrame:
    """The ``research`` probe's 400-row Poisson table (``below_minimum_probes.research``)."""
    n, kind = 400, "poisson"
    r = np.random.default_rng([n, seed, 13, len(kind)])
    return pl.DataFrame({"x": r.normal(100, 15, n), "k": r.poisson(5, n).astype(np.int64)})


@pytest.mark.parametrize("seed, rest_rows", [(0, 4), (1, 3)])
def test_research_leaf_rest_is_stored_as_released(seed, rest_rows):
    df = _probe_table(seed)
    counts = df["k"].value_counts()["count"].to_numpy()
    assert int(counts[counts < 5].sum()) == rest_rows          # the table is what it was
    fp = ectype.Profiler("research", seed=0).fit(df)
    spec = fp.manifest.model.joint
    assert spec.kind == "chain_copula"
    joint = joint_from_spec(spec, fp.arrays)
    cell_min = int(joint.info["cell_min"])
    assert cell_min == 5                                      # the leaf floor, not m = 1
    j = joint.columns.index("k")
    ds = joint.dists
    # one leaf per column here (400 rows, no split): the dist row of k is its root's
    lo, hi = int(joint.col_dists[j]), int(joint.col_dists[j + 1])
    assert hi - lo == 1
    rest = float(ds.rest[lo])
    # released decision: a rest of cell_min / 2 rows or more below cell_min counts as cell_min
    kept = 400 - rest_rows
    want = cell_min / (kept + cell_min)
    assert rest == pytest.approx(want, rel=2.0 ** -STORE_BITS)
    cells = ds.cell_prob[int(ds.cell_offsets[lo]):int(ds.cell_offsets[lo + 1])]
    assert float(cells.sum()) + rest == pytest.approx(1.0, abs=2.0 ** -(STORE_BITS - 4))


@pytest.mark.parametrize("profile, cell_min", [("standard", 10), ("strict", 20)])
def test_rest_below_the_cell_minimum_is_dropped_above_research(profile, cell_min):
    """The family's rule stays for a minimum above 1: a rest below ``cell_min`` is dropped, a
    rest of ``cell_min`` rows or more is kept as it is."""
    counts = np.array([[100.0, 50.0, 0.0], [100.0, 50.0, 0.0]])
    total = np.array([150.0 + cell_min - 1, 150.0 + cell_min])
    _, share, rest = _pool(counts, total, cell_min, POLICIES[profile])
    assert rest[0] == 0.0
    np.testing.assert_allclose(share[0], [100 / 150, 50 / 150, 0.0])
    assert rest[1] == pytest.approx(cell_min / (150.0 + cell_min))


def test_rest_under_research_is_dropped_below_half_and_rounded_up_from_half():
    """The released ``_pool`` under ``research`` (cell minimum 5)."""
    counts = np.array([[100.0, 50.0, 0.0]] * 4)
    total = 150.0 + np.array([2.0, 3.0, 4.0, 6.0])
    _, share, rest = _pool(counts, total, 5, POLICIES["research"])
    assert rest[0] == 0.0
    np.testing.assert_allclose(rest[1:], [5 / 155, 5 / 155, 6 / 156])
    np.testing.assert_allclose(share[1], [100 / 155, 50 / 155, 0.0])
