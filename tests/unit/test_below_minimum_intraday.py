"""Times written as HHMM (``profiling/intraday.py``) under ADR-0031's detectors' readings.

R1: fewer than ``m`` values that write no valid time (a minute of 75, a value above 2359, a
fraction), beside at least ``m`` that do, no longer remove the clock-time form. They are none
for it: the time-of-day fit leaves them out, and the column is generated as valid times only
(the value itself stays a value of the column, inside its body). R3: the minimums of rows, of
distinct values and of hours (``_is_hhmm``, ``detect_column``) and the row minimums of the
shape of the day hold with ``m - 1`` rows taken away.

Against the *empty* control (the same rows empty: what the time-of-day fit reads the plant as)
the time-of-day model, its diagnostics and the column's notes are equal; against the ordinary
control (the rows keep their own valid time) the decision is equal.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum_b import POLICIES, fit, generated, ks, minimum, rand_rows

N = 1000


def _times(n: int = N, seed: int = 81) -> np.ndarray:
    r = np.random.default_rng(seed)
    h = r.integers(8, 18, n)
    mm = np.where(r.random(n) < 0.4, r.choice([0, 30], n), r.integers(0, 60, n))
    return (h * 100 + mm).astype(np.float64)


def _table(k: int, how: str, n: int = N) -> pl.DataFrame:
    v = _times(n)
    rows = rand_rows(n, k)
    if how == "minute75":
        v[rows] = np.floor(v[rows] / 100) * 100 + 75
    elif how == "empty":
        v[rows] = np.nan
    noise = np.random.default_rng(11).normal(0, 1, n)
    return pl.DataFrame({"start_hhmm": v, "noise": noise}).with_columns(
        pl.col("start_hhmm").fill_nan(None).cast(pl.Int64))


def _clock(fp) -> list[dict]:
    m = fp.manifest.model_dump(mode="json")
    return [s for s in (m["model"].get("intraday") or []) if s["column"] == "start_hhmm"]


#: what the time-of-day detection stores (``detect_column``); the transport fitted after it
#: (``model``, ``levels_applied``, ``moved``, ``mapped``, the notes' shares) is fitted on rows
#: simulated from the joint model, whose marginal of the column holds the plant's value inside
#: its body (one value among many) where the empty control has none
_DETECTED = ("column", "unit", "method", "step", "levels", "slots", "bins", "profile", "rows",
             "hour_tv", "weekday_tv", "date_only")


def _stored(fp) -> tuple:
    m = fp.manifest.model_dump(mode="json")
    spec = [{k: v for k, v in s.items() if k in _DETECTED} for s in _clock(fp)]
    diag = [{k: v for k, v in r.items() if k in _DETECTED}
            for r in m["diagnostics"]["intraday"]["applied"]]
    return spec, diag, m["diagnostics"]["intraday"]["not_selected"]


def _late_minutes(g: pl.DataFrame) -> int:
    v = g["start_hhmm"].cast(pl.Float64).drop_nulls().to_numpy()
    return int((np.mod(v, 100) >= 60).sum())


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_a_few_minutes_of_75_leave_the_clock_time(policy, which):
    k = ks(policy)[0 if which == "one" else 1]
    fp = fit(policy, _table(k, "minute75"))
    fe, fo = fit(policy, _table(k, "empty")), fit(policy, _table(k, "none"))
    assert _stored(fp) == _stored(fe)
    assert [s["unit"] for s in _clock(fp)] == [s["unit"] for s in _clock(fo)] == ["hhmm"]
    assert _late_minutes(generated(fp)) == 0


@pytest.mark.parametrize("policy", POLICIES)
def test_two_m_minutes_of_75_remove_the_clock_time(policy):
    m = minimum(policy)
    assert _clock(fit(policy, _table(2 * m, "minute75"))) == []


def _at_the_row_minimum(k: int, planted: bool) -> pl.DataFrame:
    """499 valid times (one short of the minimum of the heaping and the shape of the day) and
    ``k`` more: times (plant) or empty (control)."""
    v = np.concatenate([_times(499), _times(max(k, 1), seed=3)[:k]])
    if not planted:
        v[499:] = np.nan
    return pl.DataFrame({"start_hhmm": v}).with_columns(
        pl.col("start_hhmm").fill_nan(None).cast(pl.Int64))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_fewer_than_m_rows_over_the_row_minimum_add_nothing(policy, which):
    k = ks(policy)[0 if which == "one" else 1]
    fp, fc = fit(policy, _at_the_row_minimum(k, True)), fit(policy, _at_the_row_minimum(k,
                                                                                          False))
    assert _clock(fp) == _clock(fc) == []


@pytest.mark.parametrize("policy", POLICIES)
def test_two_m_rows_over_the_row_minimum_add_the_clock_time(policy):
    m = minimum(policy)
    fp = fit(policy, _at_the_row_minimum(500 - 499 + 2 * m, True))
    assert [s["unit"] for s in _clock(fp)] == ["hhmm"]


def _hours(k: int, planted: bool) -> np.ndarray:
    """30 distinct valid times in 5 hours (8 to 12), 25 rows each; ``k`` rows moved to a sixth
    hour (13:05, plant) or kept (control)."""
    v = np.repeat(np.array([h * 100 + mm for h in range(8, 13) for mm in (0, 10, 20, 30, 40,
                                                                             50)], float), 25)
    if planted:
        v[rand_rows(v.size, k)] = 1305
    return v


@pytest.mark.parametrize("policy", POLICIES)
def test_a_sixth_hour_of_fewer_than_m_rows_is_no_variety(policy):
    """R3 on the hours (and the values): five hours and a sixth of fewer than m rows are five."""
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.profiling.intraday import _is_hhmm

    pol = resolve_policy(policy)
    m = minimum(policy)
    for k in ks(policy):
        assert _is_hhmm(_hours(k, True), pol) == _is_hhmm(_hours(k, False), pol) is False
    assert _is_hhmm(_hours(2 * m, True), pol) is True
    assert _is_hhmm(_hours(1, True), resolve_policy("research")) is True


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("n", ["below m", "m to 2m - 1"])
def test_the_support_side_a_small_table_decides_as_before(policy, n):
    """Fewer than m rows, or m to 2m - 1: no clock time, as at c64073c (the form needs 500
    rows of shape or heaping), and nothing generated beyond the source's values."""
    m = minimum(policy)
    size = m - 1 if n == "below m" else 2 * m - 1
    df = _table(1, "minute75")[:size]
    assert _clock(fit(policy, df)) == []
