"""Validation of fill output (ADR-0030 section 6, plan step 5).

``validate`` recognises format-3 panel output (the entity, the time and every column the fill
returns), checks its structure (one value per entity of each attribute among the checks),
measures the panel targets of format 3 recorded at fit time, and the fingerprint's own
table-model targets on the output's rows. Every stored panel target is counted in the
panel's entities at every level except ``research``; a share whose rows come from fewer than
``m`` entities is stored as 0 (or 1) in the same form as when none do (rulings of 2026-11-28).
"""

from __future__ import annotations

import datetime as dt
import warnings
from typing import Any

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.disclosure import resolve_policy
from ectype.validation.panel import stored_entity_share


def census(n_ent: int = 60, n_weeks: int = 40, seed: int = 0, holes: int = 0
           ) -> pl.DataFrame:
    """Whole-number beds (zero runs on half of the entities) and the free ones (empty
    for every entity in the first 8 weeks: a column window; and in week 20 on ``holes``
    entities), a status label that changes now and then, two attributes."""
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_ent):
        beds = int(rng.integers(40, 200))
        closed = (int(rng.integers(5, 30)), int(rng.integers(3, 8))) if e % 2 == 0 else None
        for k in range(n_weeks):
            if rng.random() < 0.05:
                beds += int(rng.integers(-2, 3))
            b = 0 if closed and closed[0] <= k < closed[0] + closed[1] else beds
            status = "review" if rng.random() < 0.15 else "open"
            free = None if k < 8 or (e < holes and k == 20) else int(rng.binomial(b, 0.1))
            rows.append((f"F{e:03d}", dt.date(2023, 1, 7) + dt.timedelta(weeks=k),
                         f"C{e % 12}", f"O{e % 3}", b, free, status))
    return pl.DataFrame(rows, orient="row", schema={
        "entity": pl.String, "week": pl.Date, "county": pl.String, "office": pl.String,
        "beds": pl.Int64, "beds_free": pl.Int64, "status": pl.String})


def fit(df: pl.DataFrame, policy: str = "standard") -> ectype.Fingerprint:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ectype.Profiler(seed=1, effort="fast", suggest_temporal=False, policy=policy,
                               temporal={"time_col": "week", "entity_col": "entity",
                                         "value_cols": ["beds", "beds_free", "status"],
                                         "attributes": ["county", "office"],
                                         "model": "fill"}).fit(df)


def targets(fp: ectype.Fingerprint) -> dict[str, dict[str, Any]]:
    sec = fp.manifest.temporal.model_dump(mode="json")
    return {t["id"]: t for t in sec["panel_targets"]["targets"]}


@pytest.fixture(scope="module")
def fitted() -> tuple[ectype.Fingerprint, pl.DataFrame]:
    fp = fit(census())
    return fp, ectype.generate_temporal(fp, seed=0)


def test_fill_output_is_recognised_and_its_targets_measured(fitted) -> None:
    fp, out = fitted
    rep = ectype.validate(fp, out)
    assert rep.header.get("panel") is True
    ids = [r.id for r in rep.sealed.results]
    assert any(i.startswith("panel.lag1:beds") for i in ids)
    assert any(i.startswith("panel.zero_runs:beds") for i in ids)
    assert "panel.switch:status" in ids
    assert any(i.startswith("panel.total_lag1:") for i in ids)
    # the fingerprint's own table-model targets on the rows (ruling Q1)
    assert any(not i.startswith("panel.") for i in ids)
    assert rep.calibration.results
    checks = {c.name: c for c in rep.structural}
    assert checks["constant"].passed and checks["grid"].passed
    assert ectype.validate(fp, out, output="panel").header.get("panel") is True


def test_an_attribute_varying_within_an_entity_fails_the_structure(fitted) -> None:
    fp, out = fitted
    first = out["entity"][0]
    bad = out.with_columns(pl.when((pl.col("entity") == first)
                                   & (pl.col("week") == out["week"].max()))
                           .then(pl.lit("C99")).otherwise(pl.col("county")).alias("county"))
    checks = {c.name: c for c in ectype.validate(fp, bad).structural}
    assert not checks["constant"].passed


def test_every_stored_panel_target_is_counted_in_entities(fitted) -> None:
    fp, _ = fitted
    pt = fp.manifest.temporal.model_dump(mode="json")["panel_targets"]
    assert pt["counted"] == "entities"
    assert {t["counted"] for t in pt["targets"]} == {"entities"}
    for t in pt["targets"]:
        assert t["n"] >= 10


def test_the_share_rule() -> None:
    pol = resolve_policy("standard")                       # m = 10
    units = np.repeat(np.arange(40), 10)
    den = np.ones(units.size, dtype=bool)
    none = np.zeros(units.size, dtype=bool)
    few = np.isin(units, [0, 1, 2]) & (np.arange(units.size) % 10 < 4)     # 3 entities
    assert stored_entity_share(none, den, units, pol) == 0.0
    assert stored_entity_share(few, den, units, pol) == 0.0
    assert stored_entity_share(~few, den, units, pol) == 1.0
    assert stored_entity_share(~none, den, units, pol) == 1.0
    assert stored_entity_share(few, np.isin(units, range(5)), units, pol) is None  # 5 < m
    spread = np.arange(units.size) % 10 == 0                  # one row of every entity
    assert stored_entity_share(spread, den, units, pol) == pytest.approx(0.1)
    # 9 entities (m - 1) hold more than half of the numerator's rows: left out
    heavy = (units < 9) | ((units < 12) & (np.arange(units.size) % 10 == 0))
    assert stored_entity_share(heavy, den, units, pol) is None
    research = resolve_policy("research")
    assert stored_entity_share(few, den, units, research) == pytest.approx(12 / 400)


WIN_IN = "panel.window:beds_free:in"


def test_a_share_of_fewer_than_m_entities_is_stored_as_none_are(fitted) -> None:
    """Plants: an empty cell inside the column window on 3 entities (fewer than m = 10)
    against none give the same stored target and the same verdict on the same output."""
    fp0, out = fitted
    fp3 = fit(census(holes=3))
    t0, t3 = targets(fp0)[WIN_IN], targets(fp3)[WIN_IN]
    assert t0 == t3 and t0["value"] == 0.0 and t0["sd"] == 0.0
    r0 = {r.id: r for r in ectype.validate(fp0, out).sealed.results}[WIN_IN]
    r3 = {r.id: r for r in ectype.validate(fp3, out).sealed.results}[WIN_IN]
    assert (r0.passed, r0.distance, r0.tolerance) == (r3.passed, r3.distance, r3.tolerance)
    # with 30 entities (one cell each: the 9 largest hold under half) the share is the share
    t30 = targets(fit(census(holes=30)))[WIN_IN]
    assert 0.0 < t30["value"] < 1.0


def test_research_counts_rows() -> None:
    t = targets(fit(census(holes=3), policy="research"))[WIN_IN]
    assert t["counted"] == "rows" and t["value"] > 0.0
