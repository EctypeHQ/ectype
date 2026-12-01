"""The encoder's conditional tables (``profiling/conditional.py::fit_cpt``, mirrored by
``models/encoding.py::_kept_cells``) under ADR-0031's R6 (place 10).

A parent level's own row of ``P(child | parent)`` was ``(kept + pseudo_count * marginal) /
(n + pseudo_count)`` with ``n`` the level's exact number of rows with a child, so
``marginal[j] / row[j] - 1`` read ``n`` back from the stored arrays, and two children of one
parent read back the number of one child's empty cells in a level (k = 1 to m - 1), which
``null_fraction`` stores as none. Under a minimum above 1 the row is now formed from stored
counts only: the level's cells as the stored partition of the level's stored count, and the
pseudo-count weight over that stored count. Under ``research`` the row is as released.

The level is planted inside one rounding step of the stored count, away from the edge
(``c = 3 m + m / 2 - 1`` rows: ``c - (m - 1)`` and ``c`` round to the same multiple of ``m``,
and both hold the level's own row with ``m - 1`` rows taken away), as the decision's edge asks.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum_b import POLICIES, fit, generated, ks, minimum

N = 3000
#: table seeds whose child marginal sits away from its stored partition's edge for k = 1 and
#: m - 1 (the marginal is the 0.3.2 development line's; on most seeds k = m - 1 empty cells move one of its
#: stored counts by a multiple of m, which moves every row through the pseudo-count)
SEEDS = {"standard": 13, "strict": 11}


def _table(c: int, k: int, planted: bool, seed: int = 11) -> pl.DataFrame:
    """Parent A / B / C and a level P of ``c`` rows; children ``u`` and ``w`` x / y / z depend
    on it (P: always z). Plant: ``k`` of P's ``w`` cells empty; control: those cells z."""
    r = np.random.default_rng(seed)
    parent = r.choice(["A", "B", "C"], N - c, p=[0.5, 0.3, 0.2]).tolist() + ["P"] * c
    shares = {"A": [0.7, 0.2, 0.1], "B": [0.1, 0.7, 0.2], "C": [0.2, 0.1, 0.7],
              "P": [0.0, 0.0, 1.0]}
    u = [str(r.choice(["x", "y", "z"], p=shares[p])) for p in parent]
    w: list[str | None] = [str(r.choice(["x", "y", "z"], p=shares[p])) for p in parent]
    if planted:
        for i in range(N - c, N - c + k):
            w[i] = None
    return pl.DataFrame({"parent": parent, "u": u, "w": w})


def _arrays(fp) -> dict[str, np.ndarray]:
    return {ref.split("/")[-1].rsplit("-", 1)[0]: np.asarray(a)
            for ref, a in fp._live_arrays().items()}


def _conditional(fp, child: str) -> tuple:
    a = _arrays(fp)
    cond = dict(fp.manifest.model_dump(mode="json")["model"]["encodings"][child]["params"][
        "conditional"])
    # the mutual information is a statistic over all rows (moves by about k / n: outside by
    # the decision's last section), coarsened; everything else of the table is compared
    cond.pop("mutual_information", None)
    return (cond, a[f"encoding.{child}.cpt"].tolist(),
            a[f"encoding.{child}.cpt_parent_labels"].tolist(),
            a[f"encoding.{child}.cpt_child_labels"].tolist())


def _read_back(fp, child: str, level: str = "P") -> float:
    """The level's rows with a child as its stored row gives them back through the
    pseudo-count: ``marginal[x] / row[x] - pseudo_count``."""
    a = _arrays(fp)
    plab = [str(x) for x in a[f"encoding.{child}.cpt_parent_labels"]]
    clab = [str(x) for x in a[f"encoding.{child}.cpt_child_labels"]]
    row = a[f"encoding.{child}.cpt"][plab.index(level)]
    j = clab.index("x")
    pc = _conditional(fp, child)[0]["pseudo_count"]
    return float(a[f"marginal.{child}probs"][j] / row[j] - pc)


def _c(policy: str) -> int:
    m = minimum(policy)
    return 3 * m + m // 2 - 1


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_a_few_empty_cells_of_one_child_leave_its_row_as_the_control_s(policy, which):
    k = ks(policy)[0 if which == "one" else 1]
    fp = fit(policy, _table(_c(policy), k, True, SEEDS[policy]))
    fc = fit(policy, _table(_c(policy), k, False, SEEDS[policy]))
    assert _conditional(fp, "w")[0]["parent"] == "parent"
    assert _conditional(fp, "w") == _conditional(fc, "w")
    gp, gc = generated(fp), generated(fc)
    assert gp.equals(gc)


@pytest.mark.parametrize("policy", POLICIES)
def test_enough_empty_cells_change_the_row(policy):
    """Counter-test: ``2 m`` empty cells of ``w`` in P do change its row."""
    m = minimum(policy)
    fp = fit(policy, _table(_c(policy), 2 * m, True))
    fc = fit(policy, _table(_c(policy), 2 * m, False))
    assert _conditional(fp, "w")[1] != _conditional(fc, "w")[1]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("c", ["3m+m/2-1", "2m+3"])
def test_a_row_gives_back_a_stored_count_not_the_level_s_count(policy, c):
    m = minimum(policy)
    rows = {"3m+m/2-1": 3 * m + m // 2 - 1, "2m+3": 2 * m + 3}[c]
    fp = fit(policy, _table(rows, 0, False))
    for child in ("u", "w"):
        back = _read_back(fp, child)
        assert abs(back - rows) > 0.5, (child, back)
        assert abs(back / m - round(back / m)) < 0.01, (child, back)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_level_split_near_half_keeps_both_cells(policy):
    """A level of ``2 m + 1`` rows with a child, ``m + 1`` x and ``m`` y: its stored count is
    ``2 m`` and both cells are kept (each a multiple of ``m``). The first build gave the whole
    level to x (the partition's rule for a part whose complement is below ``m`` read the
    stored count against the raw cells): on the development tables rows of 0.51 / 0.49 were
    stored as 1.0 / 0.0."""
    m = minimum(policy)
    r = np.random.default_rng(5)
    parent = r.choice(["A", "B"], N - 2 * m - 1).tolist() + ["P"] * (2 * m + 1)
    shares = {"A": [0.7, 0.2, 0.1], "B": [0.1, 0.2, 0.7]}
    child = [str(r.choice(["x", "y", "z"], p=shares[p])) for p in parent[:N - 2 * m - 1]]
    child += ["x"] * (m + 1) + ["y"] * m
    fp = fit(policy, pl.DataFrame({"parent": parent, "child": child}))
    a = _arrays(fp)
    plab = [str(x) for x in a["encoding.child.cpt_parent_labels"]]
    clab = [str(x) for x in a["encoding.child.cpt_child_labels"]]
    row = a["encoding.child.cpt"][plab.index("P")]
    assert abs(row[clab.index("x")] - 0.5) < 0.05 and abs(row[clab.index("y")] - 0.5) < 0.05, row


def test_research_rows_are_as_released():
    """Under ``research`` the row still gives back the level's exact count (as released)."""
    fp = fit("research", _table(37, 0, False))
    assert abs(_read_back(fp, "u") - 37) < 0.01
    fp = fit("research", _table(37, 3, True))
    assert abs(_read_back(fp, "w") - 34) < 0.01
