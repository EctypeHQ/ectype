"""ADR-0031, panel stage, with rows counted (the default): event models and single series.

Event table and daily series of ``floor_events.py``. Events: the window runs from the
``m``-th earliest event to the ``m``-th latest (rows, not entities' first and last events);
the plants of the first round decide nothing and generate nothing at ``k`` = 1, 3, ``m - 1``;
events far before the others give the same file as the same events near. A single series:
no row is left out; its ``m - 1`` earliest and latest rows enter by rank (a row further than
one step from its neighbour towards the middle is placed one step from it), so a regular
series keeps its window and a row far before the others gives the file of the row one step
before them.
"""

from __future__ import annotations

import datetime as dt
import functools
import json
import re

import numpy as np
import polars as pl
import pytest
from floor_events import EV_ENTITY, EV_TIME, EVENT_PLANTS, SR_TIME, daily_series, event_table
from section_view import decisions, differing, rows_policy

import ectype
from ectype.temporal import _counting
from ectype.temporal._counting import ROWS

pytestmark = pytest.mark.slow

M = {"standard": 10, "strict": 20}
POLICY_NAMES = ("standard", "strict")
_EV = event_table()
_SR = daily_series()
OPT_EV = {"time_col": EV_TIME, "entity_col": EV_ENTITY, "value_cols": ["kind", "amount"]}
OPT_SR = {"time_col": SR_TIME, "value_cols": ["visits"]}
_HASH = re.compile(r"-[0-9a-f]{12}\.npy")


def _fit(df: pl.DataFrame, opt: dict, policy: str) -> ectype.Fingerprint:
    assert _counting.counted_over_entities() == ROWS
    return ectype.Profiler(policy=rows_policy(policy), seed=0, effort="fast", suggest_temporal=False,
                           quality="off", temporal=opt).fit(df)


def _section(fp: ectype.Fingerprint) -> tuple[str, dict[str, bytes]]:
    sec = json.dumps(fp.manifest.temporal.model_dump(mode="json"), sort_keys=True)
    arrays = {_HASH.sub(".npy", n): np.asarray(fp.arrays.get(n)).tobytes()
              for n in fp.arrays.as_dict() if n.startswith("arrays/temporal.")}
    return _HASH.sub(".npy", sec), arrays


def _early_in_one(df: pl.DataFrame, k: int, days: float = 30.0) -> pl.DataFrame:
    """``k`` events of one customer (its first ``k``) moved ``days`` before every other
    event: an early stretch of rows."""
    ent = df[EV_ENTITY].unique().sort().to_list()[-1]
    df = df.with_row_index("__i")
    pick = df.filter(pl.col(EV_ENTITY) == ent).head(k)["__i"]
    t0 = df[EV_TIME].min()
    first = df.filter(pl.col("__i").is_in(pick.implode()))[EV_TIME].min()
    shift = (first - t0) + dt.timedelta(days=days)
    return df.with_columns(pl.when(pl.col("__i").is_in(pick.implode()))
                           .then(pl.col(EV_TIME) - shift)
                           .otherwise(pl.col(EV_TIME)).alias(EV_TIME)).drop("__i")


def _early_each(df: pl.DataFrame, k: int, days: float = 30.0) -> pl.DataFrame:
    """The first event of each of ``k`` customers moved ``days`` before every other event."""
    df = df.with_row_index("__i")
    g = df.group_by(EV_ENTITY).agg(pl.col("__i").min())
    ents = df[EV_ENTITY].unique().sort().to_list()[-k:]
    pick = g.filter(pl.col(EV_ENTITY).is_in(ents))["__i"]
    t0 = df[EV_TIME].min()
    return df.with_columns(pl.when(pl.col("__i").is_in(pick.implode()))
                           .then(pl.lit(t0) - pl.duration(days=days))
                           .otherwise(pl.col(EV_TIME)).alias(EV_TIME)).drop("__i")


PLANTS = {**EVENT_PLANTS, "early_in_one": _early_in_one}


@functools.cache
def _ev(plant: str | None, k: int, policy: str) -> ectype.Fingerprint:
    return _fit(_EV if plant is None else PLANTS[plant](_EV, k), OPT_EV, policy)


def _view(fp: ectype.Fingerprint) -> dict:
    return decisions(fp.manifest.temporal.model_dump(mode="json"))


def _ks(policy: str) -> list[int]:
    return [1, 3, M[policy] - 1]


@pytest.mark.parametrize(("plant", "policy", "k"),
                         [(p, pol, k) for pol in POLICY_NAMES for p in PLANTS
                          for k in _ks(pol)])
def test_an_event_plant_below_the_minimum_decides_nothing(plant, policy, k):
    diffs = differing(_view(_ev(None, 0, policy)), _view(_ev(plant, k, policy)))
    diffs = [d for d in diffs if not d.startswith(".n_events")]      # the row count: known
    assert not diffs, "\n".join(diffs[:20])


def _a_to_c(out: pl.DataFrame) -> int:
    out = out.sort(EV_ENTITY, EV_TIME)
    k, e = out["kind"].to_list(), out[EV_ENTITY].to_list()
    return sum(1 for i in range(1, len(k)) if e[i] == e[i - 1] and k[i - 1] == "A"
               and k[i] == "C")


def _before(out: pl.DataFrame) -> int:
    return int((out[EV_TIME] < _EV[EV_TIME].min()).sum())


EV_PROPERTY = {
    "rare_type": lambda out: int((out["kind"] == "Z").sum()),
    "rare_transition": _a_to_c, "early_event": _before, "early_in_one": _before,
    "far_amount": lambda out: int((out["amount"] > 10 * _EV["amount"].max()).sum()),
    "far_gap": lambda out: int((out[EV_TIME] > _EV[EV_TIME].max()).sum()),
}


@pytest.mark.parametrize(("plant", "policy"),
                         [(p, pol) for pol in POLICY_NAMES for p in PLANTS])
def test_nothing_planted_is_generated_from_events(plant, policy):
    prop = EV_PROPERTY[plant]
    gen = functools.partial(ectype.generate_temporal, mode="resample")
    none = max(prop(gen(_ev(None, 0, policy), seed=s)) for s in range(20))
    fp = _ev(plant, M[policy] - 1, policy)
    assert max(prop(gen(fp, seed=s)) for s in range(20)) <= none


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("kind", ["one", "three", "m-1"])
@pytest.mark.parametrize("plant", [_early_each, _early_in_one], ids=["each", "in_one"])
def test_early_events_near_and_far_give_the_same_file(policy, kind, plant):
    """``k`` events 30 or 3,000 days before every other event: the same section, byte for
    byte (the window from the m-th earliest event; the gaps by rank)."""
    k = {"one": 1, "three": 3, "m-1": M[policy] - 1}[kind]
    near = _section(_fit(plant(_EV, k, 30.0), OPT_EV, policy))
    far = _section(_fit(plant(_EV, k, 3000.0), OPT_EV, policy))
    assert near == far


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_the_event_window_counts_rows(policy):
    """The stored window starts at the m-th earliest event and ends at the m-th latest."""
    fp = _ev(None, 0, policy)
    sec = fp.manifest.temporal.model_dump(mode="json")
    t = np.sort(_EV[EV_TIME].dt.epoch("us").to_numpy())
    m = M[policy]
    lo, hi = sec["window_us"]
    assert abs(lo - t[m - 1]) <= 1 and abs(hi - t[t.size - m]) <= 1


# ---- a single series ---------------------------------------------------------------------


def _sr_shift(df: pl.DataFrame, k: int, days: int, side: str) -> pl.DataFrame:
    """``k`` rows before (after) the series, the nearest ``days`` days out, one day apart,
    with ordinary values."""
    if side == "before":
        row = df.head(1)
        t0 = df[SR_TIME].min()
        extra = [row.with_columns(pl.lit(t0 - dt.timedelta(days=days + i)).alias(SR_TIME))
                 for i in range(k)]
    else:
        row = df.tail(1)
        t1 = df[SR_TIME].max()
        extra = [row.with_columns(pl.lit(t1 + dt.timedelta(days=days + i)).alias(SR_TIME))
                 for i in range(k)]
    return pl.concat([*extra, df]).sort(SR_TIME)


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_a_regular_series_keeps_its_window(policy):
    sec = _fit(_SR, OPT_SR, policy).manifest.temporal.model_dump(mode="json")
    assert sec["start"] == _SR[SR_TIME].min().isoformat()
    assert sec["end"] == _SR[SR_TIME].max().isoformat()
    assert sec["n_steps"] == _SR.height


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize("kind", ["one", "three", "m-1"])
def test_a_row_far_from_a_series_counts_as_the_row_one_step_from_it(policy, side, kind):
    """One row a day before (after) the series and the same row 100 days out: the same file
    (its tail control); ``start``, ``end`` and ``n_steps`` follow the row one step out."""
    k = {"one": 1, "three": 3, "m-1": M[policy] - 1}[kind]
    near = _fit(_sr_shift(_SR, k, 1, side), OPT_SR, policy)
    far = _fit(_sr_shift(_SR, k, 100, side), OPT_SR, policy)
    assert _section(near) == _section(far)
    sec = near.manifest.temporal.model_dump(mode="json")
    assert sec["n_steps"] == _SR.height + k
    if side == "before":
        assert sec["start"] == (_SR[SR_TIME].min() - dt.timedelta(days=k)).isoformat()
    else:
        assert sec["end"] == (_SR[SR_TIME].max() + dt.timedelta(days=k)).isoformat()


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_a_far_row_of_a_series_generates_nothing_far(policy):
    fp = _fit(_sr_shift(_SR, 1, 100, "before"), OPT_SR, policy)
    lo = (_SR[SR_TIME].min() - dt.timedelta(days=1))
    for s in range(5):
        out = ectype.generate_temporal(fp, seed=s, mode="resample")
        assert out[SR_TIME].min() >= lo
