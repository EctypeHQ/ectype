"""ADR-0031, panel stage, rows counted: the lifetimes of an event model, counted bin by bin.

An entity with fewer than ``m`` events never counts one by one in the stored lifetime
quantiles (start and length fractions of the window): the short entities of one bin of a
fraction (ten equal bins) count only when at least ``m`` of them are in it, and then as the
stored count of their number (``panel_parts.counted_sample``). Their events still count
where events are pooled (the calendar, the gaps); the plants' events fall one a day at
random times of day, inside the body of the source's gaps and hours, so that the control,
the table without the short customers, differs from the plant by the short customers'
lifetimes alone.

Plants on the event table of ``floor_events.py`` (41 customers over 120 days, each alive
from its first days): ``k`` short customers of 5 events each, all starting late (from day
110: the start fraction's last bin), and ``m - 1`` such customers in each of two bins
(together more than ``m``, fewer in each bin). Counter-test: ``m`` and ``2 m`` short
customers in one bin are stored and generated.
"""

from __future__ import annotations

import datetime as dt
import functools

import numpy as np
import polars as pl
import pytest
from floor_events import EV_ENTITY, EV_TIME, T0, event_table
from section_view import decisions, differing, rows_policy

import ectype
from ectype.temporal import _counting
from ectype.temporal._counting import ROWS

pytestmark = pytest.mark.slow

M = {"standard": 10, "strict": 20}
POLICY_NAMES = ("standard", "strict")
_EV = event_table()
OPT = {"time_col": EV_TIME, "entity_col": EV_ENTITY, "value_cols": ["kind", "amount"]}
N_EVENTS = 5


def _short(k: int, day0: float, tag: str) -> pl.DataFrame:
    """``k`` customers of ``N_EVENTS`` events each, one a day from ``day0``, each at a
    random time of its day (so that the events add no hour of their own to the calendar)."""
    rng = np.random.default_rng([k, int(day0)])
    rows = []
    for i in range(k):
        t = (day0 + np.arange(N_EVENTS) + rng.random(N_EVENTS)) * 86_400.0
        rows.append(pl.DataFrame({
            EV_ENTITY: [f"{tag}{int(day0):03d}{i:02d}"] * N_EVENTS,
            EV_TIME: [T0 + dt.timedelta(seconds=float(x)) for x in t],
            "kind": ["B"] * N_EVENTS,
            "amount": np.round(np.exp(3.0 + 0.5 * rng.standard_normal(N_EVENTS)), 2)}))
    return pl.concat(rows)


def _planted(groups: tuple[tuple[int, float], ...]) -> pl.DataFrame:
    """The table with the short customers of ``groups`` (``(k, first day)`` each)."""
    extra = [_short(k, day0, "S") for k, day0 in groups if k]
    return pl.concat([_EV, *extra]).sort(EV_ENTITY, EV_TIME) if extra else _EV


@functools.cache
def _fit(groups: tuple[tuple[int, float], ...], policy: str) -> ectype.Fingerprint:
    assert _counting.counted_over_entities() == ROWS
    return ectype.Profiler(policy=rows_policy(policy), seed=0, effort="fast", suggest_temporal=False,
                           quality="off", temporal=OPT).fit(_planted(groups))


def _control(policy: str) -> ectype.Fingerprint:
    return _fit((), policy)


def _lifetimes(fp: ectype.Fingerprint) -> dict[str, np.ndarray]:
    lt = fp.manifest.temporal.model_dump(mode="json")["entities"]["lifetimes"]
    return {k: np.asarray(fp.arrays.get(v)) for k, v in lt.items()}


def _same(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> bool:
    return a.keys() == b.keys() and all(
        a[k].shape == b[k].shape and np.array_equal(a[k], b[k]) for k in a)


def _late_starters(out: pl.DataFrame, fp: ectype.Fingerprint) -> int:
    """Generated customers whose first event lies in the last tenth of the stored window."""
    lo, hi = fp.manifest.temporal.model_dump(mode="json")["window_us"]
    first = out.group_by(EV_ENTITY).agg(pl.col(EV_TIME).min().dt.epoch("us"))[EV_TIME]
    return int((first.to_numpy() >= lo + 0.9 * (hi - lo)).sum())


def _late_generated(fp: ectype.Fingerprint) -> int:
    return max(_late_starters(ectype.generate_temporal(fp, seed=s, mode="resample",
                                                       count_policy="natural"), fp)
               for s in range(20))


def _ks(policy: str) -> list[int]:
    return [1, 3, M[policy] - 1]


LATE = 110.0     # start fraction above 0.9: the last bin
MID = 60.0       # start fraction about 0.5


@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICY_NAMES for k in _ks(p)])
def test_short_late_customers_below_the_minimum_store_no_lifetime(policy, k):
    """``k`` < ``m`` short customers in the start fraction's last bin: the stored lifetime
    quantiles are the control's, byte for byte, and so are the section's decisions
    (``n_entities`` and ``n_events`` stated as known)."""
    groups = ((k, LATE),)
    assert _same(_lifetimes(_fit(groups, policy)), _lifetimes(_control(policy)))
    diffs = differing(decisions(_control(policy).manifest.temporal.model_dump(mode="json")),
                      decisions(_fit(groups, policy).manifest.temporal.model_dump(mode="json")))
    assert not [d for d in diffs if not d.startswith(".n_events")], diffs[:20]


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_short_customers_count_bin_by_bin_not_together(policy):
    """``m - 1`` short customers in each of two bins of the start fraction (``2 m - 2`` in
    all, more than ``m``): neither bin holds ``m``, so none of them counts; the stored
    quantiles are the control's."""
    m = M[policy]
    groups = ((m - 1, LATE), (m - 1, 100.0))
    assert _same(_lifetimes(_fit(groups, policy)), _lifetimes(_control(policy)))


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_short_late_customers_below_the_minimum_generate_no_late_starter(policy):
    """``m - 1`` short late customers: no generated customer starts in the last tenth of the
    window more often than in the control (20 seeds)."""
    groups = ((M[policy] - 1, LATE),)
    assert _late_generated(_fit(groups, policy)) <= _late_generated(
        _control(policy))


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("times", [1, 2])
def test_the_minimum_of_short_customers_in_one_bin_counts(policy, times):
    """Counter-test: ``m`` (``2 m``) short customers in one bin count as a group: the stored
    start quantiles differ from the control's; with ``2 m`` the top quantile is in the last
    bin and late starters are generated (none in the control)."""
    k = times * M[policy]
    groups = ((k, LATE),)
    got, ctl = _lifetimes(_fit(groups, policy)), _lifetimes(_control(policy))
    assert not _same(got, ctl)
    assert float(got["start_fraction"].max()) > float(ctl["start_fraction"].max())
    if times == 2:
        assert float(got["start_fraction"].max()) >= 0.9
        assert _late_generated(_fit(groups, policy)) > 0
        assert _late_generated(_control(policy)) == 0


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_short_customers_in_the_middle_bin_count_the_same_way(policy):
    """The same rule at a start fraction of about 0.5: ``m - 1`` none, ``2 m`` counted."""
    m = M[policy]
    few, many = ((m - 1, MID),), ((2 * m, MID),)
    assert _same(_lifetimes(_fit(few, policy)), _lifetimes(_control(policy)))
    assert not _same(_lifetimes(_fit(many, policy)), _lifetimes(_control(policy)))
