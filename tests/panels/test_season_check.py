"""The panel checks see a lost season (0.3.3): ``panel.season`` in ``validate`` and in
``validate_temporal``. Up to 0.3.2 both passed panel output without its yearly season on the
short-lag autocorrelation and the trend alone."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.temporal.pipeline import validate_temporal

WEEKS = 207
W = np.arange(WEEKS) % 52
HOLIDAY = np.exp(-0.5 * ((W - 49) / 1.5) ** 2)
SPRING = 0.9 * np.exp(-0.5 * ((W - 23) / 6) ** 2)
SPEC = {"time_col": "week", "entity_col": "store", "value_cols": ["sales"]}


def _panel(kind: str, n: int = 80, weeks: int = WEEKS) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    days = [dt.date(2022, 1, 3) + dt.timedelta(weeks=i) for i in range(weeks)]
    out = []
    for e in range(n):
        noise = rng.normal(0, 0.3, weeks)
        for i in range(1, weeks):
            noise[i] += 0.4 * noise[i - 1]
        season = {"none": 0.0 * W, "one": HOLIDAY, "two": SPRING if e % 2 else HOLIDAY}[kind]
        out.append(pl.DataFrame({"store": [f"S{e:03d}"] * weeks, "week": days,
                                 "sales": np.exp(rng.normal(7.8, 1.0) + season[:weeks]
                                                 + noise).round(2)}))
    return pl.concat(out)


def _fit(df: pl.DataFrame, **more: object) -> ectype.Fingerprint:
    return ectype.Profiler(seed=1, temporal={**SPEC, **more}).fit(df)


def _again(fp: ectype.Fingerprint) -> pl.DataFrame:
    return ectype.generate_temporal(fp, mode="resample", count_policy="natural", seed=3)


def _season(fp: ectype.Fingerprint, df: pl.DataFrame) -> bool:
    row = [r for r in validate_temporal(fp, df)["results"] if r.get("metric") == "panel.season"]
    failed = ectype.validate(fp, df).sealed_decision["failed"]
    assert len(row) == 1 and row[0]["passed"] == ("panel.season:sales:52" not in failed)
    return bool(row[0]["passed"])


@pytest.fixture(scope="module")
def holiday() -> tuple[pl.DataFrame, ectype.Fingerprint]:
    df = _panel("one")
    return df, _fit(df)


def test_a_kept_season_passes(holiday: tuple[pl.DataFrame, ectype.Fingerprint]) -> None:
    df, fp = holiday
    assert _season(fp, df) and _season(fp, _again(fp))
    assert validate_temporal(fp, _again(fp))["passed"]


def test_a_lost_season_fails(holiday: tuple[pl.DataFrame, ectype.Fingerprint]) -> None:
    df, fp = holiday
    flat = _again(_fit(df, periods=[]))
    assert not _season(fp, flat)
    assert not validate_temporal(fp, flat)["passed"]


def test_a_season_the_fit_did_not_model_fails_its_own_check() -> None:
    """The target is read at the calendar's cycle, not at the periods the fit found."""
    fp = _fit(_panel("one"), periods=[])
    assert not _season(fp, _again(fp))


def test_groups_with_seasons_of_their_own_are_reported() -> None:
    """One seasonal shape is fitted for all entities (a stated limit): the check says so."""
    fp = _fit(_panel("two"))
    assert not _season(fp, _again(fp))


def test_no_season_passes_without_one() -> None:
    fp = _fit(_panel("none"))
    assert _season(fp, _again(fp))


def test_a_short_history_or_output_is_not_assessed(
        holiday: tuple[pl.DataFrame, ectype.Fingerprint]) -> None:
    short = _fit(_panel("one", weeks=80))
    st = short.manifest.temporal.model_dump()["season_targets"]
    assert st == {"targets": [], "not_assessed": [52]}
    _, fp = holiday
    out = ectype.generate_temporal(fp, mode="new_period", periods=13, n_entities=40, seed=1)
    assert validate_temporal(fp, out)["season_not_assessed"] == [52]
    rep = ectype.validate(fp, out)
    assert "panel.season:sales:52" not in rep.sealed_decision["failed"]
    assert any("Season not assessed at 52 steps" in n for n in rep.sealed.notes)


def test_few_entities_store_no_season_statistic() -> None:
    fp = _fit(_panel("one", n=6))
    assert fp.manifest.temporal.model_dump()["season_targets"]["targets"] == []


def test_the_target_does_not_depend_on_the_order_of_the_rows(
        holiday: tuple[pl.DataFrame, ectype.Fingerprint]) -> None:
    df, fp = holiday
    other = _fit(df.sample(fraction=1.0, shuffle=True, seed=4))
    assert (other.manifest.temporal.model_dump()["season_targets"]
            == fp.manifest.temporal.model_dump()["season_targets"])
