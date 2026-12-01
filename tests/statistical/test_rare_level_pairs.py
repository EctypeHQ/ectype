"""A few rows decide no pair target (ADR-0031, third form).

Before, ``fingerprint.targets.rare_level_columns`` left out of the pair targets (and of the
association diagnostics) every column with a level held by 1 to ``m - 1`` rows: a boolean true
on a few rows, a label pool below the minimum, a code value held by a few rows. Which pair
targets a fingerprint holds then told that such rows exist. Now a few rows are none for the
pair metrics: a label pool below the minimum has no code (its rows are left out of the pair
statistics, as the frequencies leave them out), a boolean level below the minimum is the
constant the column is stored as, and a rare code value beyond the others enters by rank only.
The set of targets is the same for 0 to ``m - 1`` planted rows.

Fabricated table: 5,000 rows, ``flag`` all False, ``lab`` in a/b/c, ``lvl`` 1 to 5, ``x``; ``k``
rows get ``flag=True``, ``k`` other rows ``lab="zz"``, ``k`` other rows ``lvl=40``.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from ectype import Profiler

N = 5000
MINIMUM = {"standard": 10, "strict": 20}


def _table(k: int, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    lab = rng.choice(np.array(["a", "b", "c"], dtype=object), N, p=[0.5, 0.3, 0.2])
    lvl = rng.integers(1, 6, N)
    x = rng.normal(0, 1, N) + (lab == "b") * 0.8 + 0.3 * lvl
    flag = np.zeros(N, dtype=bool)
    if k:
        rows = rng.choice(N, 3 * k, replace=False)
        flag[rows[:k]] = True
        lab[rows[k:2 * k]] = "zz"
        lvl[rows[2 * k:]] = 40
    return pl.DataFrame({"flag": flag, "lab": lab.tolist(), "lvl": lvl, "x": x})


def _facts(policy: str, k: int) -> tuple[list, list, list, dict]:
    fp = Profiler(policy=policy, seed=0).fit(_table(k))
    t = fp.manifest.targets
    cal = sorted((x.metric, tuple(x.columns)) for x in fp.calibration.targets)
    sealed = sorted((x.metric, tuple(x.columns)) for x in fp.open_seal().targets)
    assoc = fp.diagnostics.get("associations") or {}
    pairs = sorted(json.dumps(p.get("columns", p), sort_keys=True, default=str)
                   for p in assoc.get("pairs", []))
    counts = {"n_calibration": t.n_calibration, "n_sealed": t.n_sealed,
              "sealed_families": sorted(getattr(t, "sealed_families", []) or [])}
    return cal, sealed, pairs, {**counts, "excluded": assoc.get("excluded_rare_level_columns")}


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_the_set_of_pair_targets_does_not_depend_on_a_few_rows(policy):
    m = MINIMUM[policy]
    base = _facts(policy, 0)
    assert base[3]["excluded"] is None
    for k in (1, m - 1):
        got = _facts(policy, k)
        assert got[3] == base[3], (k, got[3], base[3])
        assert got[1] == base[1], k                      # the sealed targets, by family/columns
        assert got[0] == base[0], k
        assert got[2] == base[2], k                      # the association diagnostics' pairs


def test_at_the_minimum_the_levels_are_stored_and_have_pair_targets():
    few = _facts("standard", 9)[3]
    enough = _facts("standard", 10)[3]
    assert enough["n_calibration"] + enough["n_sealed"] > few["n_calibration"] + few["n_sealed"]
