"""A declared pseudonym on a nearly constant column under ADR-0031 (place 11; the static
check's line ``targets._feature_columns`` ``n_unique() <= 1`` for PSEUDONYM / REFERENCE).

A column "a" on every row but ``k`` rows of "b" (k = 1 to m - 1) is the constant "a" by the
third form: the structural profile says so, and a feature column becomes that constant. A
column declared ``pseudonym`` kept its role, and two things still read the ``k`` rows: the
targets (``_feature_columns`` counted the raw distinct values, so the column got a frequency
target and pair targets that its control has not), and the stand-in tokens (the token stream
was seeded from a digest of every value with its exact count, the rare ones included, so the
stored token changed). Under a minimum above 1 the targets read the column's other values as
none when they hold fewer than ``m`` rows, and the token stream is seeded from the levels of
at least ``min_category_support`` rows with their stored counts. Under ``research`` both are
as released.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum_b import POLICIES, assert_plant_is_control, fit, ks, minimum, rand_rows

N = 2000
DECLARED = {"overrides": {"g": {"role": "pseudonym"}}}


def _table(k: int, planted: bool) -> pl.DataFrame:
    """``g``: "a" on every row; plant: ``k`` rows of "b" (control: those rows "a")."""
    r = np.random.default_rng(3)
    g = np.array(["a"] * N, dtype=object)
    if planted:
        g[rand_rows(N, k)] = "b"
    return pl.DataFrame({"g": g.tolist(), "h": r.choice(["p", "q"], N).tolist(),
                         "x": r.normal(0, 1, N), "y": r.choice(["x", "y", "z"], N)})


def _labels(fp) -> list[str]:
    for ref, a in fp._live_arrays().items():
        if "marginal.glabels" in ref:
            return [str(v) for v in np.asarray(a)]
    return []


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_a_few_other_values_of_a_declared_pseudonym_decide_nothing(policy, which):
    k = ks(policy)[0 if which == "one" else 1]
    fc = assert_plant_is_control(policy, _table(k, True), _table(k, False), **DECLARED)
    assert {c.name: c.role for c in fc.manifest.columns}["g"] == "pseudonym"


@pytest.mark.parametrize("policy", POLICIES)
def test_enough_rows_of_another_value_make_a_second_stand_in(policy):
    """Counter-test: ``2 m`` rows of "b" are a level of their own."""
    fp = fit(policy, _table(2 * minimum(policy), True), **DECLARED)
    assert len(_labels(fp)) == 2
    ids = [t.id for t in fp.calibration.targets]
    assert "univariate.frequencies:g" in ids


def test_research_reads_the_rows_as_released():
    """Under ``research`` the token still follows every value and count (as released)."""
    fp = fit("research", _table(1, True), **DECLARED)
    fc = fit("research", _table(1, False), **DECLARED)
    assert _labels(fp) != _labels(fc)
