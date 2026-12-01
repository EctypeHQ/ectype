"""The encoder's conditional tables (``profiling/conditional.py::fit_cpt``, mirrored by
``models/encoding.py::_kept_cells``) under ADR-0031's detectors' readings (place 7).

R3: a parent level gets its own row of ``P(child | parent)`` when its rows with a child hold
``rare_cell_min`` with ``m - 1`` of them taken away; fewer than ``m`` empty child cells no
longer back a level off to the child's marginal (one did: ``backed_off_levels`` 1 against 0,
another stored row). Under ``research`` the threshold is as released.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum_b import POLICIES, fit, ks, minimum

N = 3000


def _table(policy: str, k: int, planted: bool, c: int | None = None) -> pl.DataFrame:
    """``parent`` A / B / C and a level ``P`` of ``c`` rows (default ``m``); ``child`` x / y / z
    depends on it. Plant: ``k`` child cells of ``P`` empty (control: none)."""
    c = minimum(policy) if c is None else c
    r = np.random.default_rng(11)
    parent = r.choice(["A", "B", "C"], N - c, p=[0.5, 0.3, 0.2]).tolist() + ["P"] * c
    shares = {"A": [0.7, 0.2, 0.1], "B": [0.1, 0.7, 0.2], "C": [0.2, 0.1, 0.7],
              "P": [0.0, 0.0, 1.0]}
    child: list[str | None] = [str(r.choice(["x", "y", "z"], p=shares[p])) for p in parent]
    if planted:
        for i in range(N - c, N - c + k):
            child[i] = None
    return pl.DataFrame({"parent": parent, "child": child})


def _backed_off(fp) -> int | None:
    enc = fp.manifest.model_dump(mode="json")["model"].get("encodings") or {}
    cond = (enc.get("child") or {}).get("params", {}).get("conditional")
    return None if cond is None else cond["backed_off_levels"]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_a_few_empty_child_cells_back_no_level_off(policy, which):
    k = ks(policy)[0 if which == "one" else 1]
    plant = _backed_off(fit(policy, _table(policy, k, True)))
    control = _backed_off(fit(policy, _table(policy, k, False)))
    assert plant is not None and plant == control


@pytest.mark.parametrize("policy", POLICIES)
def test_a_level_of_2m_rows_keeps_its_row(policy):
    """Counter-test: a level of ``2 m`` rows holds the threshold with ``m - 1`` taken away."""
    assert _backed_off(fit(policy, _table(policy, 0, False, c=2 * minimum(policy)))) == 0


@pytest.mark.parametrize("policy", POLICIES)
def test_enough_empty_child_cells_back_a_level_off(policy):
    """Counter-test: ``m + 2`` empty cells of a level of ``2 m`` rows back it off."""
    m = minimum(policy)
    assert _backed_off(fit(policy, _table(policy, m + 2, True, c=2 * m))) == 1
