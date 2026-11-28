"""Panel, event and series suggestions (ADR-0020): what is suggested, and the false positives
that are not."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from ectype.errors import ProfilingError
from ectype.fingerprint.disclosure import resolve_policy
from ectype.profiling.structural import profile_structure
from ectype.temporal.suggest import (
    TemporalSuggestion,
    as_option,
    parse_cli_option,
    suggest_temporal,
    suggestions_from,
)

D0 = dt.date(2023, 1, 1)


def _suggest(df: pl.DataFrame, policy: str = "standard") -> dict:
    pol = resolve_policy(policy)
    return suggest_temporal(df, profile_structure(df, policy=pol), pol, seed=1)


def _ar(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = phi * e[i - 1] + rng.normal()
    return e


def station_panel(n_stations: int = 40, n_days: int = 150, seed: int = 0) -> pl.DataFrame:
    """One row per station per day: a level per station, a shared season, AR(1) noise, and a
    region that is an attribute of the station."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_stations):
        level = rng.normal(50, 10)
        region = ["north", "south", "east"][s % 3]
        noise = _ar(rng, n_days, 0.8)
        for d in range(n_days):
            rows.append((f"ST{s:03d}", D0 + dt.timedelta(days=d), region,
                         level + 5 * np.sin(2 * np.pi * d / 7) + 3 * noise[d]))
    return pl.DataFrame(rows, schema=["station", "date", "region", "reading"], orient="row")


def test_panel_is_suggested_with_entity_time_and_cadence():
    out = _suggest(station_panel())
    assert out["suggested"], out["not_selected"]
    s = TemporalSuggestion.from_dict(out["suggested"][0])
    assert (s.shape, s.entity_col, s.time_col) == ("panel", "station", "date")
    assert s.spacing == "regular" and s.cadence == "1d"
    assert s.n_entities == 40 and s.rows_per_entity[1] == 150
    assert s.duplicate_share == 0
    reading = {e.column: e for e in s.entity_test}["reading"]
    assert reading.passed and reading.ratio < 0.5
    assert {e.column: e for e in s.order_test}["reading"].passed
    # the region is constant within each station: an attribute, not a measurement over time
    assert all(e.column != "region" for e in s.entity_test)
    assert any("constant within each entity" in r for r in s.reasons)
    assert s.option() == {"time_col": "date", "entity_col": "station"}
    assert s.cli_option() == "time=date,entity=station"
    assert as_option(s) == s.option()


def test_suggestion_round_trips_through_diagnostics():
    out = _suggest(station_panel())
    back = suggestions_from({"temporal": out})
    assert [x.to_dict() for x in back] == out["suggested"]
    assert suggestions_from({}) == [] and suggestions_from({"temporal": "?"}) == []


def test_sorted_by_date_with_a_low_cardinality_category_is_not_a_panel():
    """False positive 1: transactions sorted by date, many per day, a sales channel of four
    levels with a level of its own, and a trend in the amounts. The channel repeats and the
    rows are in time order, but it is a category repeated within each day."""
    rng = np.random.default_rng(1)
    n_days, per_day = 300, 20
    days = np.repeat(np.arange(n_days), per_day)
    channel = rng.choice(["web", "store", "phone", "partner"], days.size)
    shift = {"web": 0.0, "store": 5.0, "phone": -3.0, "partner": 8.0}
    amount = 20 + 0.05 * days + np.array([shift[c] for c in channel]) + rng.normal(0, 4,
                                                                                    days.size)
    df = pl.DataFrame({"date": [D0 + dt.timedelta(days=int(d)) for d in days],
                       "channel": channel, "amount": amount})
    assert _suggest(df)["suggested"] == []
    # (under standard four levels are too few keys anyway; research reaches the evidence)
    out = _suggest(df, "research")
    assert out["suggested"] == []
    assert any(r["entity_col"] == "channel" and "share their key and time" in r["reason"]
               for r in out["not_selected"])


def test_one_row_per_day_with_a_rotating_category_and_a_trend_is_not_a_panel():
    """False positive 1b: one row per day, sorted, with a category of five levels that carries
    nothing, and a strong trend. Consecutive rows of a level are close in time, so they are
    alike; the time-matched key shuffle keeps that and discounts it."""
    rng = np.random.default_rng(2)
    n = 1500
    df = pl.DataFrame({"date": [D0 + dt.timedelta(days=i) for i in range(n)],
                       "shift": rng.choice(list("ABCDE"), n),
                       "load": 100 + 0.2 * np.arange(n) + rng.normal(0, 5, n)})
    assert all(s["entity_col"] != "shift" for s in _suggest(df)["suggested"])
    out = _suggest(df, "research")
    assert all(s["entity_col"] != "shift" for s in out["suggested"])
    assert any(r["entity_col"] == "shift" and "says nothing that time does not" in r["reason"]
               for r in out["not_selected"])


def test_an_id_that_repeats_by_accident_is_not_a_key():
    """False positive 2: a ticket number reused at random (about four rows each), rows sorted
    by date, values with a trend and a season and no relation to the number."""
    rng = np.random.default_rng(3)
    n = 6000
    days = np.sort(rng.integers(0, 720, n))
    df = pl.DataFrame({
        "ticket_no": rng.integers(1, 1500, n),
        "opened": [D0 + dt.timedelta(days=int(d)) for d in days],
        "minutes": 30 + 0.05 * days + 10 * np.sin(2 * np.pi * days / 365) + rng.normal(0, 6, n),
        "priority": rng.choice(["low", "mid", "high"], n)})
    out = _suggest(df)
    assert all(s["entity_col"] != "ticket_no" for s in out["suggested"])
    assert any(r["entity_col"] == "ticket_no" for r in out["not_selected"])


def test_a_key_whose_rows_only_share_attributes_is_an_entity_group_not_a_panel():
    """A customer key with a region on every row and purchases on random dates whose amounts
    have nothing to do with the customer."""
    rng = np.random.default_rng(4)
    n_cust, n = 400, 6000
    cust = rng.integers(0, n_cust, n)
    region = np.array(["n", "s", "e", "w"])[np.arange(n_cust) % 4]
    df = pl.DataFrame({
        "customer": [f"C{c:04d}" for c in cust], "region": region[cust],
        "bought": [D0 + dt.timedelta(days=int(d)) for d in rng.integers(0, 365, n)],
        "amount": rng.gamma(2.0, 20.0, n)})
    out = _suggest(df)
    assert out["suggested"] == []


def test_irregular_events_per_entity_need_order_within_the_entity():
    rng = np.random.default_rng(5)
    rows = []
    for c in range(300):
        level = rng.normal(100, 30)
        k = int(rng.integers(6, 16))
        days = np.sort(rng.choice(np.arange(2000), k, replace=False))
        y = level + 15 * _ar(rng, k, 0.9)
        rows += [(f"K{c:04d}", D0 + dt.timedelta(days=int(d)), float(v))
                 for d, v in zip(days, y, strict=True)]
    df = pl.DataFrame(rows, schema=["contract", "action_date", "amount"], orient="row")
    out = _suggest(df)
    assert out["suggested"]
    s = out["suggested"][0]
    assert (s["shape"], s["entity_col"], s["spacing"]) == ("events", "contract", "irregular")
    assert s["cadence"] is None


def test_a_single_regular_series_is_suggested_as_a_series():
    rng = np.random.default_rng(6)
    n = 400
    df = pl.DataFrame({"day": [D0 + dt.timedelta(days=i) for i in range(n)],
                       "sales": 50 + _ar(rng, n, 0.7) * 4})
    out = _suggest(df)
    assert [(s["shape"], s["time_col"], s["entity_col"]) for s in out["suggested"]] == [
        ("series", "day", None)]


def test_no_time_column_no_suggestion():
    rng = np.random.default_rng(7)
    df = pl.DataFrame({"k": rng.choice(list("abcdefghij"), 500), "x": rng.normal(size=500)})
    assert _suggest(df) == {"suggested": [], "not_selected": []}


def test_too_few_entities_for_the_policy():
    """Eight stations: a panel under research (support 1), not under standard (10) or strict
    (20), where every stored summary of entity effects must stand for that many entities."""
    df = station_panel(n_stations=8, n_days=200)
    assert _suggest(df, "research")["suggested"][0]["entity_col"] == "station"
    for policy in ("standard", "strict"):
        out = _suggest(df, policy)
        assert all(s.get("entity_col") != "station" for s in out["suggested"])
        assert any(r["entity_col"] == "station" and "policy" in r["reason"]
                   for r in out["not_selected"])


def test_suggestion_stores_no_key_value_and_is_deterministic():
    df = station_panel()
    a, b = _suggest(df), _suggest(df)
    assert a == b
    text = repr(a)
    assert "ST0" not in text


def test_cli_option_parsing():
    assert parse_cli_option("time=date,entity=station") == {"time_col": "date",
                                                            "entity_col": "station"}
    assert parse_cli_option("time=d") == {"time_col": "d"}
    assert parse_cli_option("auto") == {}
    for bad in ("entity=station", "date", "time=", "when=date"):
        with pytest.raises(ProfilingError):
            parse_cli_option(bad)
