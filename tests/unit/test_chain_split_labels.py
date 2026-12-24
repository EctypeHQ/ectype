"""A label held by the policy's minimum of rows is generated even where the chain copula's tree
splits its rows over leaves that each hold fewer (ADR-0031).

Two ways a stored label was generated in no row: every leaf that holds rows of it dropped them
with its rest (``chain.py::_pool``), or its leaves are reached by no row the model draws. The
first is repaired at the first node that holds the minimum of its rows (``_split_cells``), the
second by the label's marginal share in every leaf (``_add_cells``). ``research`` keeps the
released rule.

Fabricated tables only.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.models.chain import KIND_NOMINAL, _add_cells, _Dists, _root_dists, _split_cells, _Tree

M = 10
COLUMNS = ("a", "b", "c", "d", "e")


def _tree() -> _Tree:
    """0 -> (1, 2); 2 -> (3, 4): the leaves are 1, 3 and 4."""
    return _Tree(np.array([0, -1, 0, -1, -1]), np.array([5, -1, 8, -1, -1]),
                 np.array([1, -1, 3, -1, -1]), np.array([2, -1, 4, -1, -1]))


def _split(leaves: dict[int, list[float]]) -> tuple[np.ndarray, np.ndarray]:
    counts = np.zeros((5, len(leaves[1])))
    for v, c in leaves.items():
        counts[v] = c
    counts[2] = counts[3] + counts[4]
    counts[0] = counts[1] + counts[2]
    total = counts.sum(axis=1)
    big = counts >= M
    rest = np.where(big, 0.0, counts).sum(axis=1)
    rest = np.where(rest < M, 0.0, rest) / total
    return _split_cells(_tree(), counts, total, big, rest, False), total


def test_a_split_label_gets_the_share_of_the_first_node_with_the_minimum():
    # label 1: 6 + 6 rows below node 2; label 2: 4 + 3 + 4 rows, together only at the root
    out, total = _split({1: [100, 0, 4], 3: [50, 6, 3], 4: [70, 6, 0]})
    assert out[3, 1] == out[4, 1] == pytest.approx(12 / total[2])
    assert out[1, 1] == 0.0
    assert not out[:, [0, 2]].any()                      # 7 rows of label 2: below the minimum
    out, total = _split({1: [100, 0, 4], 3: [50, 0, 3], 4: [70, 0, 4]})
    assert out[1, 2] == out[3, 2] == out[4, 2] == pytest.approx(11 / total[0])


def test_a_label_that_a_leaf_can_draw_is_left_alone():
    out, _ = _split({1: [100, 12], 3: [50, 6], 4: [70, 6]})
    assert not out.any()


def test_the_leaf_that_holds_the_rows_does_not_show():
    """Which leaf holds how many of the rows is a fact about fewer rows than the minimum."""
    a, _ = _split({1: [100, 0], 3: [94, 6], 4: [94, 6]})
    b, _ = _split({1: [100, 0], 3: [91, 9], 4: [97, 3]})
    assert np.array_equal(a, b)


def test_added_cells_keep_the_cells_a_row_has():
    ds = _root_dists(KIND_NOMINAL)._replace(
        rest=np.zeros(2), parent=np.array([-1, -1]), line_col=np.array([-1, -1]),
        line_slope=np.zeros(2), cell_offsets=np.array([0, 2, 3]),
        cell_atom=np.array([0, 3, 0]), cell_prob=np.array([0.7, 0.3, 1.0]),
        mean_offsets=np.zeros(3, dtype=np.int64))
    out = _add_cells(ds, np.array([1, 3]), np.array([0.01, 0.02]))
    assert isinstance(out, _Dists)
    assert out.cell_offsets.tolist() == [0, 3, 6]
    assert out.cell_atom.tolist() == [0, 1, 3, 0, 1, 3]
    assert out.cell_prob.tolist() == [0.7, 0.01, 0.3, 1.0, 0.01, 0.02]


def _rare_beside_groups(seed: int, k: int) -> pl.DataFrame:
    """1,000 rows: a number, five columns of three common labels, and in each of them one
    label held by ``k`` rows; most of those rows are the same in all five columns."""
    r = np.random.default_rng(seed)
    n = 1000
    shared = r.permutation(n)[:k]
    cols: dict[str, list[str]] = {}
    for c in COLUMNS:
        lab = [f"{c}{x}" for x in r.integers(0, 3, n)]
        own = np.setdiff1d(r.permutation(n), shared, assume_unique=True)[:3]
        for t in np.concatenate([shared[r.permutation(k)[3:]], own]):
            lab[t] = f"{c}_rare"
        cols[c] = lab
    return pl.DataFrame({"x": r.normal(0, 1, n), **cols})


@pytest.mark.parametrize("policy, k", [("standard", 10), ("strict", 20)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_stored_label_is_generated(policy, k, seed):
    df = _rare_beside_groups(seed, k)
    fp = ectype.Profiler(policy, seed=0).fit(df)
    g = ectype.Generator(fp).generate(20_000, seed=1)
    never = {c: sorted(set(df[c]) - set(g[c])) for c in COLUMNS}
    assert not any(never.values()), never
