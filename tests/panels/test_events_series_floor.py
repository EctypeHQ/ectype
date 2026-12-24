"""ADR-0031, panel stage: event models and single series fitted with ``temporal=``.

Plants of ``floor_events.py`` on a fabricated event table (41 customers, 120 days, a type and
an amount) and a daily series (400 days). For ``k`` = 1, 3 and ``m - 1`` what the section
decides (``section_view.decisions``) is what the fit without the plant decides, and no
generated event has the planted property; far values and gaps enter by rank only (the same
section, bit for bit, as the same rows set to the most extreme value the others hold).

Not here: the window of a single series (its first and last period), listed as an exception
in the design record.
"""

from __future__ import annotations

import functools
import json
import re

import numpy as np
import polars as pl
import pytest
from floor_events import (
    EV_ENTITY,
    EV_TIME,
    EVENT_PLANTS,
    SR_TIME,
    daily_series,
    event_table,
    far_amount,
    sr_duplicated,
    sr_far,
    sr_missing,
)
from section_view import decisions, differing, rows_policy

import ectype

#: every fit here counts entities: the internal switch at ``entities`` (the first round
#: of the panel stage, kept whole for a later release's level; ``_counting.py``)
pytestmark = [pytest.mark.slow, pytest.mark.usefixtures("entities_counted")]

M = {"standard": 10, "strict": 20}
POLICY_NAMES = ("standard", "strict")
_EV = event_table()
_SR = daily_series()
OPT_EV = {"time_col": EV_TIME, "entity_col": EV_ENTITY, "value_cols": ["kind", "amount"]}
OPT_SR = {"time_col": SR_TIME, "value_cols": ["visits"]}
_HASH = re.compile(r"-[0-9a-f]{12}\.npy")


def _fit(df: pl.DataFrame, opt: dict, policy: str) -> ectype.Fingerprint:
    return ectype.Profiler(policy=policy, seed=0, effort="fast", suggest_temporal=False,
                           quality="off", temporal=opt).fit(df)


@functools.cache
def _ev(plant: str | None, k: int, policy: str) -> ectype.Fingerprint:
    df = _EV if plant is None else EVENT_PLANTS[plant](_EV, k)
    return _fit(df, OPT_EV, policy)


SR_PLANTS = {"missing": sr_missing, "duplicated": sr_duplicated, "far": sr_far}


@functools.cache
def _sr(plant: str | None, k: int, policy: str) -> ectype.Fingerprint:
    df = _SR if plant is None else SR_PLANTS[plant](_SR, k)
    return _fit(df, OPT_SR, policy)


def _view(fp: ectype.Fingerprint) -> dict:
    return decisions(fp.manifest.temporal.model_dump(mode="json"))


def _ks(policy: str) -> list[int]:
    return [1, 3, M[policy] - 1]


@pytest.mark.parametrize(("plant", "policy", "k"),
                         [(p, pol, k) for pol in POLICY_NAMES for p in EVENT_PLANTS
                          for k in _ks(pol)])
def test_an_event_plant_below_the_minimum_decides_nothing(plant, policy, k):
    diffs = differing(_view(_ev(None, 0, policy)), _view(_ev(plant, k, policy)))
    # the number of events is the table's row count, treated as known
    diffs = [d for d in diffs if not d.startswith(".n_events")]
    assert not diffs, "\n".join(diffs[:20])


def _a_to_c(out: pl.DataFrame) -> int:
    out = out.sort(EV_ENTITY, EV_TIME)
    k, e = out["kind"].to_list(), out[EV_ENTITY].to_list()
    return sum(1 for i in range(1, len(k)) if e[i] == e[i - 1] and k[i - 1] == "A"
               and k[i] == "C")


EV_PROPERTY = {
    "rare_type": lambda out: int((out["kind"] == "Z").sum()),
    "rare_transition": _a_to_c,
    "early_event": lambda out: int((out[EV_TIME] < _EV[EV_TIME].min()).sum()),
    "far_amount": lambda out: int((out["amount"] > 10 * _EV["amount"].max()).sum()),
    "far_gap": lambda out: int((out[EV_TIME] > _EV[EV_TIME].max()).sum()),
}


@pytest.mark.parametrize(("plant", "policy"),
                         [(p, pol) for pol in POLICY_NAMES for p in EVENT_PLANTS])
def test_nothing_planted_is_generated_from_events(plant, policy):
    _nothing_planted_is_generated(plant, policy, functools.partial(
        _fit, opt=OPT_EV, policy=rows_policy(policy)))


def test_the_size_rule_makes_no_transition_the_source_does_not_have():
    """At the level ``strict`` itself the confirmed entity is the privacy unit, so the size
    rule cuts the largest sequences (19 of them here, 575 of 3,150 events)."""
    _nothing_planted_is_generated("rare_transition", "strict", functools.partial(
        _fit, opt=OPT_EV, policy="strict"))


def _nothing_planted_is_generated(plant, policy, fit):
    prop = EV_PROPERTY[plant]
    gen = functools.partial(ectype.generate_temporal, mode="resample")
    base = fit(_EV)
    none = max(prop(gen(base, seed=s)) for s in range(20))
    fp = fit(EVENT_PLANTS[plant](_EV, M[policy] - 1))
    assert max(prop(gen(fp, seed=s)) for s in range(20)) <= none


def _section(fp: ectype.Fingerprint) -> tuple[str, dict[str, bytes]]:
    sec = json.dumps(fp.manifest.temporal.model_dump(mode="json"), sort_keys=True)
    arrays = {_HASH.sub(".npy", n): np.asarray(fp.arrays.get(n)).tobytes()
              for n in fp.arrays.as_dict() if n.startswith("arrays/temporal.")}
    return _HASH.sub(".npy", sec), arrays


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("kind", ["one", "m-1"])
def test_far_amounts_and_gaps_enter_by_rank_only(policy, kind):
    k = 1 if kind == "one" else M[policy] - 1
    # far amounts against the same events set to the largest amount the others hold
    picked = far_amount(_EV, k)["amount"] != _EV["amount"]
    top = float(_EV.filter(~picked)["amount"].max())
    ref = _EV.with_columns(pl.when(picked).then(pl.lit(top)).otherwise(pl.col("amount"))
                           .alias("amount"))
    want = _section(_fit(ref, OPT_EV, policy))
    for factor in (1e6, 1e12):
        far = _EV.with_columns(pl.when(picked).then(pl.col("amount") * factor)
                               .otherwise(pl.col("amount")).alias("amount"))
        assert _section(_fit(far, OPT_EV, policy)) == want, factor


def _moved(df: pl.DataFrame, k: int, first: bool, days: float) -> pl.DataFrame:
    """The first (last) event of ``k`` customers moved ``days`` earlier (later)."""
    df = df.with_row_index("__i")
    g = df.group_by(EV_ENTITY).agg(pl.col("__i").min() if first else pl.col("__i").max())
    ents = df[EV_ENTITY].unique().sort().to_list()[-k:]
    pick = g.filter(pl.col(EV_ENTITY).is_in(ents))["__i"]
    d = pl.duration(days=-days if first else days)
    return df.with_columns(pl.when(pl.col("__i").is_in(pick)).then(pl.col(EV_TIME) + d)
                           .otherwise(pl.col(EV_TIME)).alias(EV_TIME)).drop("__i")


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("kind", ["one", "m-1"])
@pytest.mark.parametrize("first", [True, False], ids=["early", "late"])
def test_far_events_and_the_window_enter_by_rank_only(policy, kind, first):
    """An entity's first event far before all others (its last event far after them) gives
    the same section whether it is 30 or 3,000 days out: the window's ends are the m-th
    earliest first and m-th latest last events, the gaps enter by rank only."""
    k = 1 if kind == "one" else M[policy] - 1
    near = _section(_fit(_moved(_EV, k, first, 30.0), OPT_EV, policy))
    far = _section(_fit(_moved(_EV, k, first, 3000.0), OPT_EV, policy))
    assert near == far


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("k", [1, 10, 20])
def test_far_events_generate_inside_the_stored_window(policy, k):
    fp = _fit(_moved(_EV, k, True, 3000.0), OPT_EV, policy)
    sec = fp.manifest.temporal.model_dump(mode="json")
    lo, hi = sec["window_us"]
    for s in range(5):
        out = ectype.generate_temporal(fp, seed=s, mode="resample")
        us = out[EV_TIME].dt.epoch("us").to_numpy()
        assert us.size and us.min() >= lo and us.max() < hi


@pytest.mark.parametrize(("plant", "policy", "k"),
                         [(p, pol, k) for pol in POLICY_NAMES for p in SR_PLANTS
                          for k in _ks(pol)])
def test_a_series_plant_below_the_minimum_decides_nothing(plant, policy, k):
    diffs = differing(_view(_sr(None, 0, policy)), _view(_sr(plant, k, policy)))
    assert not diffs, "\n".join(diffs[:20])


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("kind", ["one", "m-1"])
def test_far_values_of_a_series_enter_by_rank_only(policy, kind):
    k = 1 if kind == "one" else M[policy] - 1
    picked = sr_far(_SR, k)["visits"] != _SR["visits"]
    top = float(_SR.filter(~picked)["visits"].max())
    ref = _SR.with_columns(pl.when(picked).then(pl.lit(top)).otherwise(pl.col("visits"))
                           .alias("visits"))
    want = _section(_fit(ref, OPT_SR, policy))
    for factor in (1e6, 1e12):
        far = _SR.with_columns(pl.when(picked).then(pl.col("visits") * factor)
                               .otherwise(pl.col("visits")).alias("visits"))
        assert _section(_fit(far, OPT_SR, policy)) == want, factor


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_nothing_far_is_generated_from_a_series(policy):
    fp = _sr("far", M[policy] - 1, policy)
    hi = float(_SR["visits"].max())
    worst = max(int((ectype.generate_temporal(fp, seed=s, mode="resample")["visits"]
                     > 2 * hi).sum()) for s in range(20))
    assert worst == 0
