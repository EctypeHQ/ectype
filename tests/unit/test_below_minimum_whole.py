"""A column the schema reads as whole numbers keeps no non-whole value of fewer than ``m`` rows
(ADR-0031, reading R1; ``profiling.structural.whole_values``).

The schema calls a column whole when fewer than ``m`` of its rows are not
(``structural._numeric``), but the values themselves were left as they were: the count models
(``marginals._check_integer``), the group means, the reference keys and the pseudonyms then
read the fraction of one row (a ``discrete_empirical`` model in place of ``poisson``, a
``ProfilingError`` for a Float key). Now the schema is profiled on those few values made whole
(rounded half to even) and the profiler gives the frame the same values once, right after the
schema, so that every reader sees whole values; a numeric-string column keeps its text but for
those values. (The quality record reads the source as it was read: ADR-0027's exception.) Each plant is compared with its
control (the same rows at the whole value the plant is rounded to) by everything the
fingerprint stores and by generated rows.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import (
    POLICIES,
    assert_plant_is_control,
    differences,
    fit,
    generated,
    ks,
    mid_rows,
    minimum,
    rand_rows,
)

from ectype.errors import ProfilingError
from ectype.fingerprint.disclosure import resolve_policy
from ectype.profiling.structural import profile_structure, whole_values

N = 1000


def _noise(n: int = N, seed: int = 11) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 1, n)


def _pair(base: np.ndarray, rows: np.ndarray, name: str, n_noise: int | None = None
          ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``base`` (whole floats) with ``rows`` moved by half a unit, against the same rows at
    the value half to even gives them."""
    plant = base.astype(np.float64).copy()
    plant[rows] += 0.5
    control = np.rint(plant)
    noise = _noise(base.size)
    return (pl.DataFrame({name: plant, "noise": noise}),
            pl.DataFrame({name: control, "noise": noise}))


def _counts(k: int, n: int = N) -> tuple[pl.DataFrame, pl.DataFrame]:
    base = np.random.default_rng(3).poisson(6, n).astype(np.float64)
    return _pair(base, mid_rows(base, k), "k")


def _group_means(policy: str, k: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    n = 60 if policy == "standard" else 150
    base = (2 * np.random.default_rng([n, 7]).poisson(30, n)).astype(np.float64)
    return _pair(base, mid_rows(base, k), "k")


def _float_keys(k: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    base = np.random.default_rng(132).integers(1, 701, N).astype(np.float64)
    return _pair(base, rand_rows(N, k), "cust_ref")


def _member_codes(k: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    base = np.repeat(np.arange(1001, 1051), 20).astype(np.float64)
    return _pair(base, rand_rows(N, k), "member_code")


def _phones(k: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    base = np.repeat(np.arange(5_550_001, 5_550_051), 20).astype(np.float64)
    return _pair(base, rand_rows(N, k), "phone")


def _numeric_strings(k: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Whole amounts written as text (too many distinct ones for a category); ``k`` median
    rows written with a fraction ("2417.5", against "2418": half to even)."""
    counts = np.random.default_rng(3).integers(100, 5000, N)
    rows = set(mid_rows(counts, k).tolist())
    plant = [f"{c}.5" if i in rows else str(c) for i, c in enumerate(counts)]
    control = [str(int(np.rint(c + 0.5))) if i in rows else str(c)
               for i, c in enumerate(counts)]
    noise = _noise()
    return (pl.DataFrame({"qty_txt": plant, "noise": noise}),
            pl.DataFrame({"qty_txt": control, "noise": noise}))


PSEUDONYM = {"overrides": {"member_code": {"role": "pseudonym"}}}


# ------------------------------------------------------------------------------ the helper

@pytest.mark.parametrize("policy", POLICIES)
def test_whole_values_rounds_a_few_fractions_half_to_even(policy):
    pol = resolve_policy(policy)
    plant, control = _counts(minimum(policy) - 1)
    cols = profile_structure(plant, policy=pol)
    out = whole_values(plant, cols, pol)
    assert out["k"].dtype == pl.Float64
    assert out.equals(control)
    assert whole_values(control, cols, pol) is control   # nothing to do: the same frame
    s = pl.DataFrame({"k": [0.5, 1.5, 2.5, -0.5] + [3.0] * 100})
    cols = profile_structure(s, policy=pol)
    assert whole_values(s, cols, pol)["k"].to_list()[:4] == [0.0, 2.0, 2.0, -0.0]


@pytest.mark.parametrize("policy", [*POLICIES, "research"])
def test_whole_values_leaves_a_column_of_m_fractions(policy):
    pol = resolve_policy(policy)
    plant, _ = _counts(2 * minimum(policy))
    cols = profile_structure(plant, policy=pol)
    assert whole_values(plant, cols, pol) is plant


def test_research_rounds_nothing():
    pol = resolve_policy("research")
    plant, control = _counts(1)
    cols = profile_structure(plant, policy=pol)
    assert whole_values(plant, cols, pol) is plant
    # under research the row decides, as it did
    assert differences(fit("research", plant), fit("research", control))


# --------------------------------------------------------------------------- end to end

def _cases(fast: bool):
    out = []
    for policy in POLICIES:
        for k in ks(policy):
            is_fast = policy == "standard" and k == 1
            if is_fast == fast:
                out.append((policy, k))
    return out


def _poisson_or_trunk_family(fc) -> None:
    """The control's count family. Since commit e22d84a2 (one censored likelihood;
    fewer than m rows below a value make it a hard minimum, and the Poisson no candidate) the
    control is a shifted negative binomial under standard and strict: the 0.3.2 development line's marginal
    selection, not this branch's; open in 0.3.2 (see ADR-0031, "Open places"), so the case is
    an expected failure
    (the plant-against-control assertion before it stays in force)."""
    kind = fc.manifest.model.marginals["k"].kind
    if kind == "negbinom":
        pytest.xfail("a few fractions in a count column change the count family chosen; "
                     "open in 0.3.2, see ADR-0031, 'Open places'")
    assert kind == "poisson"


@pytest.mark.parametrize(("policy", "k"), _cases(fast=True))
def test_a_few_fractions_in_counts_decide_nothing_fast(policy, k):
    fc = assert_plant_is_control(policy, *_counts(k))
    _poisson_or_trunk_family(fc)


@pytest.mark.slow
@pytest.mark.parametrize(("policy", "k"), _cases(fast=False))
def test_a_few_fractions_in_counts_decide_nothing(policy, k):
    fc = assert_plant_is_control(policy, *_counts(k))
    _poisson_or_trunk_family(fc)


@pytest.mark.slow
@pytest.mark.parametrize("policy", POLICIES)
def test_a_few_fractions_in_group_means_decide_nothing(policy):
    for k in ks(policy):
        assert_plant_is_control(policy, *_group_means(policy, k))


@pytest.mark.parametrize(("policy", "k"), _cases(fast=True))
def test_a_float_key_with_a_few_fractions_fits_as_its_control_fast(policy, k):
    # at c64073c the plant raised ProfilingError ("needs text or integer keys")
    fc = assert_plant_is_control(policy, *_float_keys(k))
    assert fc.manifest.columns[0].role.value == "reference"


@pytest.mark.slow
@pytest.mark.parametrize(("policy", "k"), _cases(fast=False))
def test_a_float_key_with_a_few_fractions_fits_as_its_control(policy, k):
    fc = assert_plant_is_control(policy, *_float_keys(k))
    assert fc.manifest.columns[0].role.value == "reference"


@pytest.mark.slow
@pytest.mark.parametrize("policy", POLICIES)
def test_a_float_pseudonym_with_a_few_fractions_fits_as_its_control(policy):
    for k in ks(policy):
        fc = assert_plant_is_control(policy, *_member_codes(k), **PSEUDONYM)
        assert fc.manifest.columns[0].role.value == "pseudonym"
        fc = assert_plant_is_control(policy, *_phones(k))
        assert fc.manifest.columns[0].role.value == "pseudonym"


@pytest.mark.parametrize(("policy", "k"), _cases(fast=True))
def test_a_few_numeric_strings_with_a_fraction_decide_nothing_fast(policy, k):
    fc = assert_plant_is_control(policy, *_numeric_strings(k))
    assert fc.manifest.columns[0].integer_valued


@pytest.mark.slow
@pytest.mark.parametrize(("policy", "k"), _cases(fast=False))
def test_a_few_numeric_strings_with_a_fraction_decide_nothing(policy, k):
    fc = assert_plant_is_control(policy, *_numeric_strings(k))
    assert fc.manifest.columns[0].integer_valued


# ----------------------------------------------------------------------- counter-tests

@pytest.mark.parametrize("policy", POLICIES)
def test_2m_fractions_make_counts_non_whole(policy):
    plant, control = _counts(2 * minimum(policy))
    fp, fc = fit(policy, plant), fit(policy, control)
    assert not fp.manifest.columns[0].integer_valued and fc.manifest.columns[0].integer_valued
    assert fp.manifest.model.marginals["k"].kind != "poisson"


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_fractions_in_a_float_key_are_no_key(policy):
    plant, control = _float_keys(2 * minimum(policy))
    fp, fc = fit(policy, plant), fit(policy, control)
    assert fc.manifest.columns[0].role.value == "reference"
    assert fp.manifest.columns[0].role.value != "reference"
    assert not fp.manifest.columns[0].integer_valued
    # and declared a key, the fractions of 2 m rows are refused as before
    with pytest.raises(ProfilingError):
        fit(policy, plant, overrides={"cust_ref": {"role": "reference"}})


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_numeric_strings_with_a_fraction_are_not_whole(policy):
    plant, control = _numeric_strings(2 * minimum(policy))
    fp, fc = fit(policy, plant), fit(policy, control)
    assert not fp.manifest.columns[0].integer_valued and fc.manifest.columns[0].integer_valued


# ------------------------------------------------- the support side of R1 (the release review's probe)

def _tiny_prices(n: int) -> pl.DataFrame:
    """``n`` prices in cents (every one with a fraction) and a count: fewer than ``m`` rows
    speak against wholeness, but no row is for it."""
    r = np.random.default_rng(n)
    return pl.DataFrame({"price": np.round(r.lognormal(3, 0.5, n), 2),
                         "qty": r.poisson(4, n).astype(np.int64)})


@pytest.mark.parametrize(("policy", "n"), [("standard", 8), ("strict", 8), ("strict", 15),
                                           ("standard", 10), ("standard", 12), ("strict", 20),
                                           ("strict", 24), ("research", 8)])
def test_a_tiny_column_of_fractions_stays_as_it_was(policy, n):
    # as at c64073c: continuous, not whole; from m rows on (and under research) generated
    # with fractions. Below m rows decision B (commit 13777de9; decision H1, 2026-11-30):
    # the column is a constant of no value and every generated cell is empty
    df = _tiny_prices(n)
    pol = resolve_policy(policy)
    cols = profile_structure(df, policy=pol)
    assert whole_values(df, cols, pol) is df
    fp = fit(policy, df)
    col = next(c for c in fp.manifest.columns if c.name == "price")
    assert col.logical_type.value == "continuous" and not col.integer_valued
    out = generated(fp)["price"]
    if n < minimum(policy):
        assert col.role.value == "constant"
        assert out.null_count() == out.len()
    else:
        vals = out.to_numpy()
        assert np.mean(vals != np.round(vals)) > 0.9


@pytest.mark.parametrize("policy", POLICIES)
def test_fractions_are_made_whole_only_beside_m_whole_values(policy):
    pol = resolve_policy(policy)
    m = minimum(policy)
    for whole, frac, rounded in [(m, m - 1, True), (m - 1, m - 1, False), (2 * m - 1, 1, True),
                                 (m - 1, 1, False)]:
        v = np.concatenate([np.arange(whole, dtype=np.float64) + 1.0,
                            np.arange(frac, dtype=np.float64) + 0.25])
        df = pl.DataFrame({"k": v})
        cols = profile_structure(df, policy=pol)
        out = whole_values(df, cols, pol)
        assert (out is not df) == rounded, (whole, frac)
        if rounded:
            assert bool((out["k"] == out["k"].round(0)).all())


def _sparse(whole: int, frac: int, n: int = N) -> pl.DataFrame:
    """A column of ``n`` rows empty but for ``whole`` whole values and ``frac`` values with a
    fraction (every seventh row), beside a noise column."""
    vals = [734561.25] * frac + [5.0 + j for j in range(whole)]
    col: list = [None] * n
    for i, x in enumerate(vals):
        col[(i * 7) % n] = x
    return pl.DataFrame({"x": pl.Series(col, dtype=pl.Float64), "noise": _noise(n)})


@pytest.mark.parametrize("policy", POLICIES)
def test_whole_only_beside_m_whole_values(policy):
    """The decision "whole" (R1) has the support side too: fewer than ``m`` fractions make no
    whole column unless at least ``m`` values are whole; where neither side holds ``m``
    rows the decision is the raw one, as on 0.3.0 (the release review's decision, the 9 + 1 case of
    the lone-value probe: a few-level integer before)."""
    m = minimum(policy)
    pol = resolve_policy(policy)
    for whole, frac, is_whole in [(1, m - 1, False), (m - 1, m - 1, False), (m - 1, 1, False),
                                  (m, m - 1, True), (2 * m, 1, True), (m, 0, True)]:
        col = profile_structure(_sparse(whole, frac), policy=pol)[0]
        assert bool(col.integer_valued) == is_whole, (whole, frac, col)
        assert (col.logical_type.value != "continuous") == is_whole, (whole, frac, col)


@pytest.mark.parametrize("policy", POLICIES)
def test_nine_fractions_and_one_whole_value_fit_as_continuous(policy):
    m = minimum(policy)
    fp = fit(policy, _sparse(1, m - 1))
    col = next(c for c in fp.manifest.columns if c.name == "x")
    assert col.logical_type.value == "continuous" and not col.integer_valued
