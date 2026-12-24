"""The fill of ADR-0030 (plan step 4): ``temporal={..., "model": "fill"}`` on the fabricated
panels of ``panel_tables.py`` and ``fill_tables.py``.

The requirements of section 9 as the review (section 16) reads them: one row per entity and
period on every fixture and seed, no period outside the calendar (finding D); an
entity-constant column stays constant, and on a small entity table its zero mass follows the
stored-count rule (finding A: under ``standard`` every entity at zero, under ``research``
the source's share kept); an identity between measures holds on every row (finding B); a
block of empty periods shared by all entities is kept (finding C). Generation is the same for
the same seed, serial or parallel, and after a save and load."""

from __future__ import annotations

import datetime as dt
import warnings
from functools import cache
from typing import Any

import numpy as np
import polars as pl
import pytest
from fill_tables import FINDINGS, finding
from panel_tables import PANELS, retail_panel

import ectype
from ectype.temporal.fill import FillModel
from ectype.temporal.pipeline import _model_from_fp

SEEDS = (0, 1, 2)


def fit_fill(df: pl.DataFrame, time_col: str, entity_col: str, values: list[str], *,
             policy: str = "standard", **kw: Any) -> ectype.Fingerprint:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ectype.Profiler(seed=1, effort="fast", suggest_temporal=False, policy=policy,
                               temporal={"time_col": time_col, "entity_col": entity_col,
                                         "value_cols": values, "model": "fill", **kw}
                               ).fit(df)


@cache
def panel_fp(name: str) -> ectype.Fingerprint:
    build, t, e, v = PANELS[name]
    return fit_fill(build(0), t, e, v)


@cache
def finding_fp(name: str, policy: str = "standard") -> ectype.Fingerprint:
    df, values = finding(name)
    return fit_fill(df, "period", "entity", values, policy=policy)


def _gen(fp: ectype.Fingerprint, seed: int, **kw: Any) -> pl.DataFrame:
    return ectype.generate_temporal(fp, seed=seed, **kw)


def _grid(out: pl.DataFrame, src: pl.DataFrame, e: str, t: str) -> tuple[int, float]:
    dup = out.height - out.select(e, t).unique().height
    cal = src[t].unique()
    return dup, float((~out[t].is_in(cal.implode())).mean())


# --- the grid -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(PANELS))
def test_one_row_per_entity_and_period_on_every_panel_and_seed(name: str) -> None:
    build, t, e, v = PANELS[name]
    src = build(0)
    fp = panel_fp(name)
    assert fp.manifest.temporal.model_dump()["format"] == 3
    for s in SEEDS:
        out = _gen(fp, s)
        assert _grid(out, src, e, t) == (0, 0.0)
        assert out[e].n_unique() == src[e].n_unique()
        assert set(v) <= set(out.columns)


@pytest.mark.parametrize("name", FINDINGS)
def test_one_row_per_entity_and_period_on_the_findings(name: str) -> None:
    src, _ = finding(name)
    fp = finding_fp(name)
    for s in SEEDS:
        assert _grid(_gen(fp, s), src, "entity", "period") == (0, 0.0)


# --- the findings -------------------------------------------------------------------------


def _vent(out: pl.DataFrame) -> tuple[float, float]:
    g = out.group_by("entity").agg(pl.col("vent").n_unique().alias("k"),
                                   (pl.col("vent") > 0).any().alias("nz"))
    return float((g["k"] > 1).mean()), float(g["nz"].mean())


def test_finding_a_constant_and_its_zero_mass_under_standard() -> None:
    fp = finding_fp("A")
    for s in SEEDS:
        more, nonzero = _vent(_gen(fp, s))
        assert more == 0.0
        # 54 entities at zero, six others with one value each: the rest is below the
        # minimum of entities, so the atom is the whole (review point 4)
        assert nonzero == 0.0


def test_finding_a_research_keeps_the_nonzero_share() -> None:
    fp = finding_fp("A", "research")
    shares = []
    for s in SEEDS:
        more, nonzero = _vent(_gen(fp, s))
        assert more == 0.0
        shares.append(nonzero)
    assert 0.02 <= float(np.mean(shares)) <= 0.25        # (source 0.10, 60 entities)


def test_finding_b_the_identity_holds_on_every_row() -> None:
    fp = finding_fp("B")
    sec = fp.manifest.temporal.model_dump()
    assert len(sec["plan"]["computed"]) >= 1
    for s in SEEDS:
        out = _gen(fp, s)
        assert int((out["total"] != out["acc"] + out["sen"]).sum()) == 0


def test_finding_c_the_block_of_empty_periods_is_kept() -> None:
    fp = finding_fp("C")
    for s in SEEDS:
        out = _gen(fp, s)
        early = out.filter(pl.col("period") < dt.date(2019, 1, 1))
        late = out.filter(pl.col("period") >= dt.date(2019, 1, 1))
        assert float(early["retailers"].is_null().mean()) == 1.0
        assert float(late["retailers"].is_null().mean()) == 0.0


# --- reproducibility ------------------------------------------------------------------------


def test_same_seed_same_rows_and_another_seed_other_rows(tmp_path) -> None:
    fp = panel_fp("retail")
    a, b = _gen(fp, 3), _gen(fp, 3)
    assert a.equals(b)
    assert not a.equals(_gen(fp, 4))
    path = fp.save(tmp_path / "fill.dfp")
    again = ectype.Fingerprint.load(path)
    assert _gen(again, 3).equals(a)


def test_serial_and_parallel_are_byte_identical() -> None:
    fp = panel_fp("retail")
    model = _model_from_fp(fp)
    req = ectype.temporal.TemporalRequest(mode="resample", count_policy="natural",
                                          n_entities=600)
    serial = model.generate(req, 5, workers=1)
    assert model.last_generation["blocks"] == 3
    parallel = model.generate(req, 5, workers=3)
    assert serial.write_csv() == parallel.write_csv()


# --- what is filled how ---------------------------------------------------------------------


def test_a_discrete_state_is_never_filled_relative() -> None:
    sec = panel_fp("retail").manifest.temporal.model_dump()
    assert "traffic_days" in sec["diagnostics"]["states"]
    assert set(sec["relative"]) == {"traffic"}
    roles = sec["conditioning"]["roles"]
    # no conditioning column is a transform of one entity's own summary of a state
    assert not [c for c in roles if c.startswith("lvl_traffic_days")]


def test_the_fill_counts_entities_except_under_research() -> None:
    assert panel_fp("retail").manifest.temporal.model_dump()["counted"] == "entities"
    assert finding_fp("A", "research").manifest.temporal.model_dump()["counted"] == "rows"


def test_without_the_lag_there_is_no_lag_input() -> None:
    build, t, e, v = PANELS["branch"]
    fp = fit_fill(build(0), t, e, v, lag=False)
    roles = fp.manifest.temporal.model_dump()["conditioning"]["roles"]
    assert "lag" not in roles.values() and "start" not in roles.values()
    assert "level" in roles.values()
    out = _gen(fp, 0)
    assert _grid(out, build(0), e, t) == (0, 0.0)


def test_the_default_model_is_still_the_0_2_panel_model() -> None:
    df = retail_panel(0, n_stores=20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(seed=1, effort="fast", suggest_temporal=False,
                             temporal={"time_col": "week", "entity_col": "store",
                                       "value_cols": ["traffic"]}).fit(df)
    sec = fp.manifest.temporal.model_dump()
    assert sec["format"] == 2 and "model" not in sec
    assert not isinstance(_model_from_fp(fp), FillModel)


def test_an_unknown_panel_model_is_refused() -> None:
    df = retail_panel(0, n_stores=20)
    with pytest.raises(ectype.errors.ProfilingError, match="unknown panel model"):
        fit_fill(df, "week", "store", ["traffic"], model="gru")


# --- format ---------------------------------------------------------------------------------


def test_format_3_requires_its_feature_and_an_older_engine_refuses_it(tmp_path, monkeypatch
                                                                      ) -> None:
    from ectype.errors import UnsupportedFeatureError
    from ectype.fingerprint import features

    fp = panel_fp("branch")
    path = fp.save(tmp_path / "fill.dfp")
    raw = fp.manifest.model_dump(mode="json")
    assert "panel_format_3" in raw["requires"]
    known = {k: v for k, v in features.KNOWN_FEATURES.items() if k != "panel_format_3"}
    monkeypatch.setattr(features, "KNOWN_FEATURES", known)
    with pytest.raises(UnsupportedFeatureError, match="panel_format_3"):
        ectype.Fingerprint.load(path)
