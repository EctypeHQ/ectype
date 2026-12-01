"""The robust panel model (ADR-0026) on the fabricated panels of ``panel_tables.py``."""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from panel_tables import PANELS, retail_panel, tickets_panel

import ectype
from ectype.fingerprint.disclosure import resolve_policy
from ectype.temporal.panel import PanelModel
from ectype.temporal.pipeline import _model_from_fp, default_request

POL = resolve_policy("standard")
FIXTURES = Path(__file__).parent / "fixtures"


def _fit(name: str, **kw) -> ectype.Fingerprint:
    if name == "retail_late":
        # the retail fixture with 12 long stores opening late instead of 7
        return ectype.Profiler(seed=1, effort="fast", suggest_temporal=False,
                               temporal={"time_col": "week", "entity_col": "store",
                                         "value_cols": ["traffic", "traffic_days"], **kw}
                               ).fit(retail_panel(0, n_late=12))
    build, t, e, v = PANELS[name]
    return ectype.Profiler(seed=1, effort="fast", suggest_temporal=False,
                           temporal={"time_col": t, "entity_col": e, "value_cols": v, **kw}
                           ).fit(build(0))


@pytest.fixture(scope="module")
def fps() -> dict[str, ectype.Fingerprint]:
    return {name: _fit(name) for name in PANELS}


def _max_over_median(df: pl.DataFrame, e: str, c: str, signed: bool) -> float:
    d = df.select(e, pl.col(c).cast(pl.Float64).alias("y"))
    g = d.group_by(e).agg(med=pl.col("y").median(), n=pl.len(), sd=pl.col("y").std())
    d = d.join(g.filter(pl.col("n") >= 3), on=e)
    if signed:
        within = float(np.sqrt(np.mean((d["y"] - d["med"]).to_numpy() ** 2)))
        return float(np.max(np.abs((d["y"] - d["med"]).to_numpy())) / within)
    d = d.filter(pl.col("med") > 0)
    return float((d["y"] / d["med"]).max())


# --- A: the grid -------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(PANELS))
def test_one_row_per_entity_and_period_and_source_shape(fps, name):
    build, t, e, v = PANELS[name]
    src = build(0)
    fp = fps[name]
    for seed in range(5):
        out = ectype.generate_temporal(fp, seed=seed)      # no window, no size: the source's
        assert out.height == out.select(e, t).unique().height, (name, seed)
        assert out[e].n_unique() == src[e].n_unique()
        assert out[t].min() == src[t].min() and out[t].max() == src[t].max()
        # no missing period inside an entity's lifetime (the sources have none)
        span = out.group_by(e).agg(n=pl.len(), lo=pl.col(t).min(), hi=pl.col(t).max())
        step = np.median(np.diff(src[t].unique().sort().cast(pl.Int64).to_numpy()))
        days = (span["hi"] - span["lo"]).dt.total_days().to_numpy()
        assert np.all(span["n"].to_numpy() == np.round(days / step) + 1), (name, seed)
        assert out.columns == [e, t, *v]


def test_default_request_is_the_source_shape(fps):
    m = _model_from_fp(fps["retail"])
    r = default_request(m, {})
    assert r.mode == "resample" and r.count_policy == "natural" and r.n_entities is None
    r = default_request(m, {"n_entities": 20})
    assert r.mode == "resample" and r.n_entities == 20
    # a stated window or size is taken as stated
    r = default_request(m, {"periods": 10})
    assert r.mode == "new_period" and r.count_policy == "fixed"


def test_balanced_source_gives_a_balanced_panel(fps):
    out = ectype.generate_temporal(fps["temperature"], seed=1)
    assert out.height == 30 * 800
    assert (out.group_by("station").len()["len"] == 800).all()


def _late_openers(fp: ectype.Fingerprint, seed: int) -> int:
    out = ectype.generate_temporal(fp, seed=seed)
    first = out.group_by("store").agg(pl.col("week").min())["week"]
    return int((first > out["week"].min()).sum())


def test_retail_lifetimes_have_late_openers(fps):
    # (restated, ruled: ADR-0031 panel stage) 10 of the 111 stores start late, 2 of them the
    # short stores of 4 and 9 rows, which count only as a group (of 2: none); the 8 long
    # late stores are below 0.3.0's guard of min_category_support, so no late share is stored
    # and none is generated, and no sentence speaks of late starters. Late openers are still
    # generated where at least the minimum of long stores open late (the next test).
    sec = fps["retail"].manifest.temporal.model_dump(mode="json")
    assert sec["lifetimes"]["shares"]["late"] == 0.0
    assert not [x for x in sec["description"] + sec["assumptions"]
                if re.search(r"late", x)]
    assert _late_openers(fps["retail"], 0) == 0


def test_lifetimes_have_late_openers_with_the_minimum_of_long_late_stores():
    """The original claim of the test above, on a fabricated panel where 12 stores of many
    rows (and the 15-row store) open late: 3 to 25 late openers are generated."""
    fp = _fit("retail_late")
    assert fp.manifest.temporal.model_dump(mode="json")["lifetimes"]["shares"]["late"] > 0
    assert 3 <= _late_openers(fp, 0) <= 25


# --- items 1 and 2: scale, whole numbers, ranges, states ----------------------------------


def test_scale_rule_on_the_fixtures(fps):
    scales = {}
    for name, fp in fps.items():
        m = _model_from_fp(fp)
        for c in m.series_cols:
            scales[c] = (m.plans[c].scale, m.plans[c].offset)
    assert scales["traffic"] == ("log", 0.0)
    assert scales["transactions"] == ("log", 0.0)
    assert scales["temp"][0] == "identity"
    assert scales["tickets"] == ("log", 1.0)            # zeros are ordinary: log(y + 1)
    assert scales["revenue"][0] == "log"
    assert scales["profit"][0] == "identity"


def test_whole_numbers_ranges_and_states(fps):
    out = ectype.generate_temporal(fps["retail"], seed=3)
    assert out.schema["traffic"] == pl.Int64 and out.schema["traffic_days"] == pl.Float64
    assert int((out["traffic"] < 0).sum()) == 0
    days = out["traffic_days"].to_numpy()
    # a discrete state: the dominant 7; the six rarer values (18 rows) are pooled away
    # under the standard policy (fewer than 10 rows each)
    assert set(np.unique(days).tolist()) == {7.0}
    m = _model_from_fp(fps["retail"])
    assert m.plans["traffic_days"].kind == "state"
    st = m.diagnostics["states"]["traffic_days"]
    # stored counts (ADR-0031): 6 values are fewer than the minimum (stored as none), their
    # 18 rows a multiple of it
    assert st["n_pooled_values"] == 0 and st["pooled_rows"] == 20
    tick = ectype.generate_temporal(fps["tickets"], seed=0)
    assert int((tick["tickets"] < 0).sum()) == 0
    assert tick.schema["tickets"] == pl.Int64


def test_research_policy_keeps_rare_state_values():
    df = retail_panel(0)
    fp = ectype.Profiler(seed=1, effort="fast", suggest_temporal=False, policy="research",
                         temporal={"time_col": "week", "entity_col": "store",
                                   "value_cols": ["traffic", "traffic_days"]}).fit(df)
    m = _model_from_fp(fp)
    assert sorted(m.plans["traffic_days"].state.values) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    out = ectype.generate_temporal(fp, seed=0)
    assert set(np.unique(out["traffic_days"].to_numpy())) <= {1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
                                                               7.0}


def test_bound_rules_apply_to_panel_output(fps):
    from ectype.temporal.pipeline import enforce_rules

    fp = fps["retail"]
    bad = pl.DataFrame({"store": ["a", "a"], "week": [dt.date(2023, 1, 7)] * 2,
                        "traffic": [-5, 10], "traffic_days": [7.0, 7.0]})
    fixed, counts = enforce_rules(fp, bad)
    assert fixed["traffic"].to_list() == [0, 10]
    assert sum(counts.values()) >= 1


# --- item 3: short histories -------------------------------------------------------------


def _clean_retail() -> pl.DataFrame:
    df = retail_panel(0, outage_share=0.0, n_partial=0)
    return df.filter(~pl.col("store").is_in(["S000", "S001", "S002"]))


@pytest.mark.parametrize("rows", [2, 9])
@pytest.mark.parametrize("trend", [False, True])
def test_one_absurd_short_entity_barely_moves_the_effects(rows, trend):
    df = _clean_retail()
    base = PanelModel().fit(df, "week", "store", ["traffic"], POL, seed=0,
                            entity_trend=trend)
    weeks = sorted(df["week"].unique().to_list())[-rows:]
    # +150% a week, from a tenth of the typical level
    vals = [int(800 * 2.5 ** i) for i in range(rows)]
    extra = pl.DataFrame({"store": ["SX"] * rows, "week": weeks, "traffic": vals,
                          "traffic_days": [7.0] * rows}).cast(df.schema)
    m = PanelModel().fit(pl.concat([df, extra]), "week", "store", ["traffic"], POL, seed=0,
                         entity_trend=trend)
    assert m.param_names == base.param_names
    sd0, sd1 = np.sqrt(np.diag(base.effect_cov)), np.sqrt(np.diag(m.effect_cov))
    # the stated bound: level mean within 0.02 (log units), every sd within 5%
    assert abs(m.effect_mean[0] - base.effect_mean[0]) < 0.02
    assert np.all(np.abs(sd1 / sd0 - 1) < 0.05), (sd0, sd1)
    assert abs(m.global_["traffic"].slope - base.global_["traffic"].slope) < 2e-4


# --- item 4: outages ----------------------------------------------------------------------


def test_outages_found_on_retail_and_not_on_tickets(fps):
    d = _model_from_fp(fps["retail"]).diagnostics
    # stored counts (ADR-0031): 79 outage periods and 18 partial periods
    assert d["outages"]["traffic"]["periods"] == 80
    assert d["partial_periods"]["traffic"]["periods"] == 20
    for seed in range(5):
        m = PanelModel().fit(tickets_panel(seed), "day", "team", ["tickets"], POL, seed=0)
        assert m.diagnostics["outages"] == {}, seed


# --- item 5: no runaway values ------------------------------------------------------------

#: the stated factor: over 20 seeds, the largest value over its entity's median stays
#: within this factor of the source's (for a signed column: the largest deviation from the
#: entity median over the pooled within-entity deviation)
MAX_OVER_MEDIAN_FACTOR = 2.0


@pytest.mark.parametrize("name", list(PANELS))
def test_max_over_entity_median_bounded_over_20_seeds(fps, name):
    build, t, e, v = PANELS[name]
    src = build(0)
    m = _model_from_fp(fps[name])
    for c in m.series_cols:
        signed = m.plans[c].scale == "identity" and float(src[c].min()) < 0
        ref = _max_over_median(src, e, c, signed)
        worst = max(_max_over_median(ectype.generate_temporal(fps[name], seed=s), e, c,
                                     signed) for s in range(20))
        assert worst <= MAX_OVER_MEDIAN_FACTOR * ref, (name, c, ref, worst)


# --- older fingerprints -------------------------------------------------------------------


def test_0_1_1_panel_fingerprint_loads_and_generates_with_guards():
    fp = ectype.load(str(FIXTURES / "retail-panel-0.1.1.dfp"))
    assert fp.manifest.temporal.model_dump()["format"] == 1
    out = ectype.generate_temporal(fp, seed=0)
    assert out.height == out.select("store", "week").unique().height
    assert int((out["traffic"] < 0).sum()) == 0
    m = _model_from_fp(fp)
    assert m.section_format == 1


# --- item 6: validation of panel output ---------------------------------------------------


@pytest.mark.parametrize("name", list(PANELS))
def test_fixed_model_passes_panel_validation(fps, name):
    fp = fps[name]
    for seed in range(3):
        rep = ectype.validate(fp, ectype.generate_temporal(fp, seed=seed))
        assert rep.header.get("panel") is True
        if (name, seed) == ("retail_tx", 1):
            # (ruled, ADR-0031 panel stage) panel.lag1:transactions: generated 0.936 against a
            # reference of 0.901 (0.878 before the stage), tolerance 0.024 (0.047 before): the
            # two short stores no longer contribute their own lag-1, so the reference moved
            # towards the generated value and its tolerance tightened; the generated value is
            # what it was. The released panel model's persistence is too high on this
            # fixture; the panel model of the next release is measured on exactly this.
            assert not rep.passed
            assert {r.id for r in rep.sealed_failures} == {"panel.lag1:transactions"}
            assert not rep.hard_violations and all(c.passed for c in rep.structural)
        else:
            assert rep.passed, (name, seed, rep.failure_reasons())
        assert {r.metric for r in rep.sealed.results} >= {"panel.spread", "panel.lag1",
                                                         "panel.step", "panel.within",
                                                         "panel.peak"}


def test_0_1_1_behaviour_fails_validation_loudly(fps):
    from ectype.temporal.contract import TemporalRequest

    old = _model_from_fp(ectype.load(str(FIXTURES / "retail-panel-0.1.1.dfp")))
    old.ranges = {}                                     # without the new guards: 0.1.1
    out = old.generate(TemporalRequest(mode="resample", count_policy="natural"), 0)
    rep = ectype.validate(fps["retail"], out)
    assert not rep.passed
    failed = {c.name for c in rep.structural if not c.passed}
    assert {"sign", "whole_numbers"} <= failed
    assert len(rep.sealed_failures) >= 3
    text = rep.summary()
    assert "FAILED" in text


def test_old_fingerprint_output_gets_structural_panel_checks():
    fp = ectype.load(str(FIXTURES / "retail-panel-0.1.1.dfp"))
    rep = ectype.validate(fp, ectype.generate_temporal(fp, seed=1))
    assert rep.header.get("panel") is True
    assert rep.sealed.n == 0 and "no panel targets" in " ".join(rep.sealed.notes)
    assert {c.name for c in rep.structural} >= {"grid", "sign", "whole_numbers"}


def test_validate_output_option(fps):
    fp = fps["retail_tx"]
    out = ectype.generate_temporal(fp, seed=0)
    assert ectype.validate(fp, out, output="panel").header.get("panel") is True
    with pytest.raises(ValueError):
        ectype.validate(fp, out, output="nope")


# --- D and item 7: what the user is told --------------------------------------------------


@pytest.fixture(scope="module")
def flat_retail() -> ectype.Fingerprint:
    return ectype.Profiler(seed=1, effort="fast").fit(retail_panel(0))


def test_grid_statement_names_the_consequence_and_the_fix(flat_retail):
    s = flat_retail.temporal_suggestions[0]
    note = s.grid_note("retail.parquet")
    assert note.startswith("This table has one row per store per week.")
    assert "will produce duplicate and missing store-week pairs" in note
    assert "ectype.Profiler(temporal=fp.temporal_suggestions[0])" in note
    assert "ectype.generate_temporal(fp)" in note
    assert ("ectype profile retail.parquet -o OUT.dfp --temporal time=week,entity=store, "
            "then ectype timeseries OUT.dfp -o OUT.parquet") in note
    # the trade, stated (and no ranking word, ADR-0020's addendum)
    assert ("The panel model keeps the grid and each store's course over time, models only "
            "the time, entity and numeric value columns, and its rows are easier to tell from "
            "real rows than ordinary generation's; run ectype validate on the output.") in note
    assert not [w for w in ("better", "recommend", "improv", "should", "more realistic")
                if w in note.lower()]
    html = ectype.report(flat_retail).to_html_string()
    assert "This table has one row per store per week." in html


def test_row_level_validation_reports_broken_grid(flat_retail):
    rows = ectype.Generator(flat_retail).generate(5000, seed=1)
    rep = ectype.validate(flat_retail, rows, include_multivariate=False)
    grid = [c for c in rep.structural if c.name == "grid"]
    assert grid and grid[0].passed and grid[0].details["duplicate_rows"] > 0
    assert "repeat a (store, week) pair" in rep.summary()


def test_panel_fit_is_described_in_words(fps):
    sec = fps["retail"].manifest.temporal.model_dump(mode="json")
    text = " ".join(sec["description"])
    assert "traffic: modelled on a log scale" in text
    assert "traffic_days: a discrete state, 7 on most rows" in text
    # (stored counts, ADR-0031: 6 values, fewer than the minimum, are not counted)
    assert "rarer values on 20 rows" in text and 'policy="research"' in text
    assert "80 periods on 30 entities" in text
    assert "20 rows where traffic_days is below its usual value" in text
    assert "Seasonality: could not be assessed" in text and "2.82 cycles" in text
    assert "S0" not in text                              # no entity is named
    html = ectype.report(fps["retail"]).to_html_string()
    assert "The panel model" in html and "could not be assessed" in html
    assert "temporal section, which this page does not cover" not in html


# --- privacy: what the panel section stores (ADR-0026) ------------------------------------


def _outage_counts_from_the_support_up(d: dict) -> None:
    for o in d["outages"].values():
        for v in o.values():
            assert isinstance(v, str) or v == 0 or v >= POL.min_category_support


@pytest.mark.parametrize("k", [12, 27])
def test_outages_on_fewer_entities_than_the_support(k):
    """(added, ruled: ADR-0031 panel stage) an outage of 12 zero rows on 4 shops and of 27
    rows on 9 shops (fewer long entities than the support, rows enough): its periods are a
    stored count, its entities and runs are none (0, not counted); the sentence names its
    periods and reads "fewer than 10 entities", never "0" (ruled); generation does not fail
    and generates no outage (no zero sales), as 0.3.0 did in the same case."""
    from floor_rows import BASES, outage
    from floor_tables import option

    fp = ectype.Profiler(policy="standard", seed=0, effort="fast", suggest_temporal=False,
                         quality="off", temporal=option()).fit(outage(BASES[79], k))
    sec = fp.manifest.temporal.model_dump(mode="json")
    d = sec["diagnostics"]
    o = d["outages"]["sales"]
    assert o["periods"] >= POL.min_category_support and o["entities"] == 0 and o["runs"] == 0
    _outage_counts_from_the_support_up(d)
    line = [x for x in sec["description"] if "outage" in x]
    assert len(line) == 1 and f"{o['periods']} periods on fewer than 10 entities" in line[0]
    assert " 0 entities" not in line[0] and " 0 runs" not in line[0]
    for s in range(5):
        assert int((ectype.generate_temporal(fp, seed=s)["sales"] <= 0).sum()) == 0


def _walk_numbers(x, out):
    if isinstance(x, dict):
        for v in x.values():
            _walk_numbers(v, out)
    elif isinstance(x, list):
        for v in x:
            _walk_numbers(v, out)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        out.append(float(x))


@pytest.mark.parametrize("n_stores", [3, 10, 111])
def test_panel_section_stores_nothing_about_one_entity(n_stores):
    from ectype.fingerprint.disclosure import coarsen

    df = retail_panel(0, n_stores=n_stores, n_late=min(7, max(0, n_stores - 3)))
    fp = ectype.Profiler(seed=1, effort="fast", suggest_temporal=False,
                         temporal={"time_col": "week", "entity_col": "store",
                                   "value_cols": ["traffic", "traffic_days"]}).fit(df)
    sec = fp.manifest.temporal.model_dump(mode="json")
    # no entity key, no entity's first or last week in the section
    assert "S0" not in repr(sec)
    firsts = df.group_by("store").agg(pl.col("week").min())["week"].to_list()
    assert not [d for d in firsts if d.isoformat() in repr(sec)
                and d.isoformat() not in (sec["start"], sec["end"])]
    # no entity's mean (or log mean) level, no single row's exact maximum
    nums: list[float] = []
    _walk_numbers(sec, nums)
    for name in fp.arrays.as_dict():
        if name.startswith("arrays/temporal."):
            nums += np.asarray(fp.arrays.get(name), dtype=np.float64).ravel().tolist()
    means = df.filter(pl.col("traffic") > 0).group_by("store").agg(
        pl.col("traffic").mean(), pl.col("traffic").log().mean().alias("lm"))
    secret = {coarsen(float(v), POL) for v in [*means["traffic"], *means["lm"]]}
    secret.add(float(df["traffic"].max()))
    assert not [v for v in nums if v != 0 and v in secret]
    ee = sec["entity_effects"]
    cov = np.asarray(fp.arrays.get(ee["covariance"]))
    d = sec["diagnostics"]
    if d["n_entities_with_effects"] < POL.min_category_support:
        # fewer entities than the policy's support: no spread between them is stored, no
        # statistic over entities is a panel target, no lifetime category is stored
        assert d["entity_spread_stored"] is False and np.all(cov == 0)
        assert not [t for t in sec["panel_targets"]["targets"]
                    if t["metric"] in ("panel.spread", "panel.within", "panel.step",
                                       "panel.lag1", "panel.peak")]
        assert all(v == 0 for v in sec["lifetimes"]["shares"].values())
        out = ectype.generate_temporal(fp, seed=0)
        assert out["store"].n_unique() == n_stores
    else:
        assert d["entity_spread_stored"] is True and float(cov[0, 0]) > 0
    # counts of outage periods, entities and runs are stored only from the support up, or
    # as none (restated, ruled: ADR-0031 stores none as 0; see the outage test below)
    _outage_counts_from_the_support_up(d)
