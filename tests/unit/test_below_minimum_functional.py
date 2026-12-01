"""Functional dependencies (``profiling/functional.py``) under ADR-0031's detectors' readings.

R1: fewer than ``m`` base values that are not whole (or too large to be), beside at least ``m``
that are, no longer remove a periodic lookup (``lookup(day_no % 7)``); they have no residue and
are none for it (fewer than ``m`` exceptions are exact, ``tolerance.judge``), and the derived
column is computed from the generated base for every row. The detector's early limit of
exceptions is never below ``m - 1``. R3: the distinct base values, overall and per residue,
hold with ``m - 1`` rows taken away (``distinct_kept``).

Place 3, the rest (0.3.2): the calendar's early limit of exceptions is never below ``m - 1``
(probed: same, by 680db17); R4 on the key-count limit of a lookup (``MAX_KEYS``: a 65th year
of fewer than ``m`` rows removed the lookup by year) and on the target's limit of distinct
values (``MAX_SEGMENTS``: fewer than ``m`` rows of new values removed a step of 150 levels);
R3 on the target's "at least two values" (probed: same, the second value's rows are never a
kept key or segment).

The plant changes the base column's own values (``x + 0.5`` against ``x``): its marginal moves
by k / n as any values inside its body do. The lookup, the derived column's entries and the
generated weekdays are compared.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum_b import POLICIES, fit, generated, ks, minimum, rand_rows

N = 1000
_DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _table(k: int, planted: bool, n: int = N) -> pl.DataFrame:
    r = np.random.default_rng(91)
    d = r.choice(np.arange(3000), n, replace=False)
    wday = [_DAYS[int(x) % 7] for x in d]
    v = d.astype(float)
    if planted:
        v[rand_rows(n, k)] += 0.5
    noise = np.random.default_rng(11).normal(0, 1, n)
    return pl.DataFrame({"day_no": v, "wday": wday, "noise": noise})


def _lookup(fp) -> tuple:
    m = fp.manifest.model_dump(mode="json")
    derived = [d for d in m["model"]["derived"] if d["column"] == "wday"]
    col = [c for c in m["columns"] if c["name"] == "wday"]
    return derived, col, m["model"]["encodings"].get("wday")


def _mismatches(g: pl.DataFrame) -> int:
    x = g["day_no"].cast(pl.Float64).to_numpy()
    ok = np.isfinite(x)
    exp = np.array([_DAYS[int(np.floor(t)) % 7] if np.isfinite(t) else None for t in x])
    got = np.array(g["wday"].cast(pl.String).to_list())
    return int((exp[ok] != got[ok]).sum())


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_a_few_fractional_base_values_leave_the_periodic_lookup(policy, which):
    k = ks(policy)[0 if which == "one" else 1]
    fp, fc = fit(policy, _table(k, True)), fit(policy, _table(k, False))
    assert _lookup(fp) == _lookup(fc)
    assert "lookup(day_no % 7" in _lookup(fc)[0][0]["expression"]
    assert _mismatches(generated(fp)) == 0


@pytest.mark.parametrize("policy", POLICIES)
def test_two_m_fractional_base_values_remove_it(policy):
    m = minimum(policy)
    derived, _, _ = _lookup(fit(policy, _table(2 * m, True)))
    assert not any("% 7" in d["expression"] for d in derived)


def _residues(k: int, planted: bool) -> pl.DataFrame:
    """Base values in 0..2999 whose residue 6 (mod 7) is held by only 2 distinct values of 30
    rows each (MIN_CYCLES = 3); ``k`` rows moved to a third value of residue 6 (plant) or to a
    value of residue 0 (control)."""
    r = np.random.default_rng(5)
    base = r.choice(np.array([v for v in range(3000) if v % 7 != 6]), 940, replace=False)
    v = np.concatenate([base, np.repeat([6, 13], 30)]).astype(float)
    rows = rand_rows(v.size - 60, k)
    v[rows] = 20.0 if planted else 21.0
    wday = [_DAYS[int(x) % 7] for x in v]
    return pl.DataFrame({"day_no": v, "wday": wday})


@pytest.mark.parametrize("policy", POLICIES)
def test_a_residue_value_of_fewer_than_m_rows_is_no_cycle(policy):
    for k in ks(policy):
        derived_p = _lookup(fit(policy, _residues(k, True)))[0]
        derived_c = _lookup(fit(policy, _residues(k, False)))[0]
        assert [d["expression"] for d in derived_p] == [d["expression"] for d in derived_c]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("n", ["below m", "m to 2m - 1"])
def test_the_support_side_a_small_table_decides_as_before(policy, n):
    """Fewer than m rows, or m to 2m - 1: no periodic lookup, as at c64073c (it needs 30
    distinct base values beside the residues' cycles), with or without a fraction."""
    m = minimum(policy)
    size = m - 1 if n == "below m" else 2 * m - 1
    for planted in (True, False):
        derived, _, _ = _lookup(fit(policy, _table(1, planted)[:size]))
        assert not any("% 7" in d["expression"] for d in derived)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_residue_value_of_two_m_rows_is_a_cycle(policy):
    m = minimum(policy)
    derived = _lookup(fit(policy, _residues(2 * m, True)))[0]
    assert any("% 7" in d["expression"] for d in derived)


# -- place 3, the rest: the calendar's exception limit, the key-count limit (R4), the target's
#    distinct-count gates (R3 / R4) ------------------------------------------------------------


def _derived(fp, column: str) -> list:
    m = fp.manifest.model_dump(mode="json")
    return [d["expression"] for d in m["model"]["derived"] if d["column"] == column]


def _functions(fp) -> dict:
    """What the function detector stored: the derived columns and its diagnostics."""
    m = fp.manifest.model_dump(mode="json")
    return {"derived": m["model"]["derived"],
            "functions": (m.get("diagnostics") or {}).get("functions")}


def _months(k: int, planted: bool, n: int = 300) -> pl.DataFrame:
    """``month = month(d)`` on 300 rows (a stray limit of 1 row, a dirty limit of 6), ``k``
    rows with the month one off (plant) or right (control)."""
    r = np.random.default_rng(31)
    d = np.datetime64("2021-01-01") + r.choice(1000, n, replace=False).astype("timedelta64[D]")
    month = (d.astype("datetime64[M]").astype(np.int64) % 12 + 1).astype(np.int64)
    if planted:
        rows = rand_rows(n, k)
        month[rows] = month[rows] % 12 + 1
    return pl.DataFrame({"d": d, "month": month, "noise": r.normal(0, 1, n)})


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_fewer_than_m_rows_off_a_calendar_part_leave_it(policy, which):
    k = ks(policy)[0 if which == "one" else 1]
    fp, fc = fit(policy, _months(k, True)), fit(policy, _months(k, False))
    assert _functions(fp) == _functions(fc)
    assert _derived(fc, "month") == ["month(d)"]


@pytest.mark.parametrize("policy", POLICIES)
def test_two_m_rows_off_a_calendar_part_remove_it(policy):
    assert _derived(fit(policy, _months(2 * minimum(policy), True)), "month") == []


_YEARS = [y for y in range(1950, 2015) if y != 1980]          # MAX_KEYS = 64 years


def _years(k: int, planted: bool, per: int = 30) -> pl.DataFrame:
    """``decade = lookup(year(d))`` over the 64 years 1950 to 2014 but 1980; ``k`` rows moved
    into 1980, a 65th year (plant), or into 1981 (control), same month and day."""
    r = np.random.default_rng(41)
    days = np.concatenate([np.datetime64(f"{y}-01-01") + r.choice(365, per, replace=False)
                           .astype("timedelta64[D]") for y in _YEARS])
    rows = rand_rows(days.size, k)
    year = days.astype("datetime64[Y]").astype(np.int64) + 1970
    shift = np.where(np.isin(np.arange(days.size), rows),
                     (1980 if planted else 1981) - year, 0)
    d = np.array([np.datetime64(f"{y + s}-{str(x)[5:10]}") if s else x
                  for x, y, s in zip(days.astype("datetime64[D]"), year, shift, strict=True)])
    decade = [f"{(int(str(x)[:4]) // 10) * 10}s" for x in d]
    return pl.DataFrame({"d": d.astype("datetime64[D]"), "decade": decade,
                         "noise": r.normal(0, 1, days.size)})


def _decade_mismatches(g: pl.DataFrame) -> int:
    """Generated rows of a year of the lookup (a generated date in 1980 or outside 1950 to
    2014 has no key, in plant and control alike) whose decade is not their year's."""
    years = g["d"].dt.year().to_numpy()
    want = np.array([f"{(int(y) // 10) * 10}s" for y in years])
    keyed = np.isin(years, _YEARS)
    got = np.array(g["decade"].cast(pl.String).to_list())
    return int((want[keyed] != got[keyed]).sum())


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_a_key_of_fewer_than_m_rows_does_not_exceed_the_key_limit(policy, which):
    """R4: 65 years of which one is held by fewer than m rows are 64 keys; the lookup stands
    without the rare year (its rows are fewer than m exceptions, none for it)."""
    k = ks(policy)[0 if which == "one" else 1]
    fp, fc = fit(policy, _years(k, True)), fit(policy, _years(k, False))
    assert _derived(fc, "decade") and "lookup(year(d)" in _derived(fc, "decade")[0]
    assert _functions(fp) == _functions(fc)
    assert _decade_mismatches(generated(fp)) == 0


@pytest.mark.parametrize("policy", POLICIES)
def test_a_65th_key_of_two_m_rows_exceeds_it(policy):
    derived = _derived(fit(policy, _years(2 * minimum(policy), True)), "decade")
    assert not any("lookup(year(d)" in e for e in derived)


def _levels(k: int, planted: bool, n: int = 9000) -> pl.DataFrame:
    """``t = step(x)`` with 150 levels (``MAX_SEGMENTS``, the target's limit); ``k`` rows of
    ``t`` set to new values of one row each (plant) or kept (control)."""
    r = np.random.default_rng(51)
    x = r.choice(150_000, n, replace=False).astype(np.int64)
    t = (x // 1000).astype(np.int64)
    if planted:
        t[rand_rows(n, k)] = 1000 + np.arange(k)
    return pl.DataFrame({"x": x, "t": t})


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_values_of_fewer_than_m_rows_do_not_exceed_the_targets_limit(policy, which):
    k = ks(policy)[0 if which == "one" else 1]
    fp, fc = fit(policy, _levels(k, True)), fit(policy, _levels(k, False))
    assert _derived(fc, "t") and _derived(fc, "t")[0].startswith("step(x"), _functions(fc)
    assert _derived(fp, "t") == _derived(fc, "t")


def _constant(k: int, planted: bool, n: int = 1000) -> pl.DataFrame:
    """``yr`` is 2024 on every row, as ``year(d)`` is (control); ``k`` rows of 2023 (plant)."""
    r = np.random.default_rng(61)
    d = np.datetime64("2024-01-01") + r.integers(0, 366, n).astype("timedelta64[D]")
    yr = np.full(n, 2024, dtype=np.int64)
    if planted:
        yr[rand_rows(n, k)] = 2023
    return pl.DataFrame({"d": d, "yr": yr, "noise": r.normal(0, 1, n)})


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_a_second_value_of_fewer_than_m_rows_makes_no_target(policy, which):
    """R3: a column with one value beside fewer than m rows of another has fewer than two
    values for the function detector, as the constant control has."""
    k = ks(policy)[0 if which == "one" else 1]
    fp, fc = fit(policy, _constant(k, True)), fit(policy, _constant(k, False))
    assert _derived(fp, "yr") == _derived(fc, "yr")


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("n", ["below m", "m to 2m - 1"])
def test_the_support_side_small_tables_of_keys_and_levels_decide_as_before(policy, n):
    """Tables of fewer than m rows, or of m to 2m - 1: no lookup by year and no step, as at
    c64073c (the detector needs 30 distinct base values and m rows per key or segment)."""
    m = minimum(policy)
    size = m - 1 if n == "below m" else 2 * m - 1
    for planted in (True, False):
        assert _derived(fit(policy, _years(1, planted)[:size]), "decade") == []
        assert _derived(fit(policy, _levels(1, planted)[:size]), "t") == []
