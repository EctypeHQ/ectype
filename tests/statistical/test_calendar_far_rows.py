"""The rows whose values enter by rank only abstain from every calendar property (ADR-0031).

The weekly detector read every row's day number: its slot, its week and the column's range.
So the ``m - 1`` most extreme rows decided by their residues modulo 7 what was stored about
the week. Found in the release review on amounts in hundreds (401 rows, ``strict``, 19 rows at
1e6 against the same rows at the others' maximum + 100): the calendar diagnostics of the
column (agreement -0.9705 against -0.9792, deviation 0.05243 against 0.04536, the p-values
and the reason) differed while every model section was the same; where a calendar is
detected, the stored profile and the kernel took the far rows' slots as well.

Now, under a minimum above 1, the detection tests, the profile (and so the kernel) and every
diagnostic about them read the voters only (``marginals.lattice_voters``: the ``m``-th lowest
to the ``m``-th highest value). A column with far rows stores what its tail controls store:
far values, and values just beyond the others' extreme in several residues, compared by the
content of the manifest and the arrays, diagnostics included.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

import ectype

MINIMUM = {"standard": 10, "strict": 20}


def _weekly_days(n: int) -> np.ndarray:
    """Day numbers over two years with few weekend days (slots 2 and 3)."""
    r = np.random.default_rng([n, 13])
    days = 19_000 + r.integers(0, 700, 3 * n)
    weekend = np.isin(np.mod(days, 7), (2, 3))
    keep = ~weekend | (r.random(days.size) < 0.15)
    return days[keep][:n].astype(np.int64)


def _hundreds(n: int) -> np.ndarray:
    r = np.random.default_rng([0, 5])
    return (100 * np.round(r.lognormal(2, 0.6, n))).astype(np.int64)


#: table -> (values, as a date, far values, tail-control offsets beyond the others' maximum)
_TABLES = {
    "weekly_numbers": (lambda: _weekly_days(1000), False, (1_000_000, 1_000_001), (1, 3)),
    "weekly_dates": (lambda: _weekly_days(1000), True, (40_000, 40_001), (1, 3)),
    "hundreds": (lambda: _hundreds(401), False, (1_000_000, 1_000_001), (100, 101)),
}


def _flat(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _flat(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _flat(v, f"{path}[{i}]")
    else:
        yield path, o


def _stored(v: np.ndarray, dated: bool, policy: str) -> tuple[dict, dict]:
    col = pl.Series("v", v)
    if dated:
        col = col.cast(pl.Int32).cast(pl.Date)
    noise = np.random.default_rng(3).normal(0, 1, v.size)
    fp = ectype.Profiler(policy, seed=0).fit(pl.DataFrame({"v": col, "noise": noise}))
    man = {k: json.dumps(x, default=str) for k, x in _flat(fp.manifest.model_dump(mode="json"))
           if "provenance" not in k and "created" not in k and "hash" not in k}
    return man, {k: a.tolist() for k, a in fp.arrays.as_dict().items()}


@pytest.mark.slow
@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("table", list(_TABLES))
def test_far_rows_store_what_their_tail_controls_store(table, policy):
    make, dated, fars, offsets = _TABLES[table]
    base = make()
    k = MINIMUM[policy] - 1
    top = int(np.sort(base[k:])[-1])
    seen = []
    for value in [*fars, *(top + o for o in offsets)]:
        v = base.copy()
        v[:k] = value
        seen.append(_stored(v, dated, policy))
    first_m, first_a = seen[0]
    for man, arr in seen[1:]:
        differ = sorted(p for p in set(first_m) | set(man) if first_m.get(p) != man.get(p))
        assert not differ, differ[:10]
        assert arr == first_a


def test_a_weekly_column_keeps_its_calendar():
    """The fixture of the test above has a calendar (a guard on the fixture)."""
    v = _weekly_days(1000)
    fp = ectype.Profiler("standard", seed=0).fit(pl.DataFrame({"v": v}))
    assert [c.column for c in fp.manifest.model.calendars] == ["v"]


def _weeks_table(n_weeks: int, gap: int | None, n: int = 1000) -> np.ndarray:
    """Day numbers over ``n_weeks`` epoch weeks from day 19,600 (a week start), weekdays five
    times as frequent as slots 5 and 6; ``gap``: a week with no row."""
    r = np.random.default_rng([n_weeks, 161])
    days = np.arange(19_600, 19_600 + 7 * n_weeks)
    if gap is not None:
        days = days[(days - 19_600) // 7 != gap]
    wts = np.array([1, 1, 1, 1, 1, 0.2, 0.2])[days % 7]
    return r.choice(days, n, p=wts / wts.sum()).astype(np.int64)


def _plant_weeks(v: np.ndarray, k: int, planted: bool, day: int, control: int) -> np.ndarray:
    out = v.copy()
    out[np.sort(np.random.default_rng(7).permutation(v.size)[:k])] = day if planted else control
    return out


@pytest.mark.slow
@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("where", ["beyond", "gap"])
def test_a_few_rows_in_one_more_week_decide_no_calendar(policy, where):
    """At least 26 distinct weeks must hold with ``m - 1`` rows taken away (smallest weeks
    first). 25 weeks with ``k`` rows in a 26th (one beyond the last week, or a week left empty
    inside the range) store what the same rows in a week already held store, for 1 and ``m -
    1`` rows, in everything stored about the week (calendar paths and arrays: the marginal's
    upper tail for a plant beyond the last day is the residual of the fourth form, read by its
    own tests): before, the plant had a calendar and the control none (weekend share of the
    generated dates 0.072 against 0.169, the source about 0.074)."""
    if where == "beyond":
        base, day = _weeks_table(25, None), 19_600 + 177        # week 25 (the 26th)
    else:
        base, day = _weeks_table(26, 12), 19_600 + 7 * 12 + 2   # the empty week 12
    for k in (1, MINIMUM[policy] - 1):
        plant = _stored(_plant_weeks(base, k, True, day, 19_602), True, policy)
        control = _stored(_plant_weeks(base, k, False, day, 19_602), True, policy)
        # what is stored about the week; the marginal's upper tail moves with a plant beyond
        # the last day as with any new extreme: the residual of the fourth form, read by its
        # own tests, not a calendar property
        differ = sorted(p for p in set(plant[0]) | set(control[0])
                        if "calendar" in p and plant[0].get(p) != control[0].get(p))
        assert not differ, (k, differ[:10])
        assert ({a: x for a, x in plant[1].items() if "calendar" in a}
                == {a: x for a, x in control[1].items() if "calendar" in a}), k


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_clearly_enough_weeks_keep_the_calendar(policy):
    v = _weeks_table(40, None)
    col = pl.Series("v", v).cast(pl.Int32).cast(pl.Date)
    fp = ectype.Profiler(policy, seed=0).fit(pl.DataFrame({"v": col}))
    assert [c.column for c in fp.manifest.model.calendars] == ["v"]


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_recorded_rows_and_weeks_are_stored_counts(policy):
    """The calendar record's ``rows`` and ``weeks`` are stored counts (ADR-0031): ``k`` rows on a
    day of a week the column does not use (1 and ``m - 1`` more distinct weeks, far above the
    26 needed) record what the same rows on a day already used record. (The table is chosen so
    that its exact counts lie away from a rounding edge of the stored count: there, as for every
    stored count, ``m - 1`` rows can cross it.)"""
    m = MINIMUM[policy]
    r = np.random.default_rng(29)
    days = np.arange(19_600, 19_600 + 7 * 138)
    days = days[((days - 19_600) // 7) % 10 != 5]                 # every tenth week empty
    wts = np.array([1, 1, 1, 1, 1, 0.2, 0.2])[days % 7]
    base = r.choice(days, 1500, p=wts / wts.sum()).astype(np.int64)
    empty = [19_600 + 7 * (10 * j + 5) for j in range(m)]          # slot 0 of empty weeks
    for k in (1, m - 1):
        recs = []
        for planted in (True, False):
            v = base.copy()
            rows = np.sort(np.random.default_rng(7).permutation(v.size)[:k])
            v[rows] = np.array(empty[:k]) if planted else 19_600 + 7 * 20   # slot 0, used
            col = pl.Series("v", v).cast(pl.Int32).cast(pl.Date)
            fp = ectype.Profiler(policy, seed=0).fit(pl.DataFrame({"v": col}))
            cal = fp.manifest.diagnostics["calendars"]
            rec = (cal["applied"] + cal["not_selected"])[0]
            recs.append((rec["rows"], rec["weeks"]))
        assert recs[0] == recs[1], (k, recs)
        rows, weeks = recs[0]
        assert rows in (1500, 1500 // m * m) and weeks % m == 0, recs
