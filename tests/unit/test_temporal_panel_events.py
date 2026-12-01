"""Panel and event temporal models: API, section round-trip, determinism, dispatcher, metrics."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import polars as pl
import pytest

from ectype.errors import GenerationError, ProfilingError
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.temporal import (
    EventModel,
    PanelModel,
    RegularSeriesModel,
    TemporalModel,
    TemporalRequest,
    detect_temporal_shape,
    fit_temporal,
    temporal_model_from_section,
)
from ectype.temporal.events import (
    Process,
    simulate_fixed,
    simulate_process,
    transition_matrix,
)
from ectype.temporal.panel import detect_level_shifts, fit_pooled_ar
from ectype.types import LogicalType
from ectype.validation.metrics.base import METRICS
from ectype.validation.metrics.temporal import (
    BurstinessMetric,
    InterarrivalMetric,
    TransitionMetric,
    burstiness,
)

POL = resolve_policy("standard")
T0_US = 1_704_067_200_000_000          # 2024-01-01T00:00:00 UTC
TS = ColumnSchema(name="ts", logical_type=LogicalType.DATETIME, physical_dtype="Datetime")
KIND = ColumnSchema(name="kind", logical_type=LogicalType.CATEGORICAL, physical_dtype="String")


def small_panel(n_ent: int = 30, n_t: int = 80, seed: int = 0, int_ids: bool = False,
                two_cols: bool = False) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows: dict[str, list] = {"id": [], "date": [], "y": [], "z": []}
    for i in range(n_ent):
        a, b = rng.normal(0, 2), rng.normal(0, 0.05)
        f = int(rng.integers(0, n_t // 4))
        for k in range(f, n_t):
            rows["id"].append(i + 100 if int_ids else f"e{i}")
            rows["date"].append(dt.date(2021, 1, 1) + dt.timedelta(days=k))
            e = rng.normal()
            rows["y"].append(5 + 0.03 * k + a + b * (k - n_t / 2) + np.sin(k * 2 * np.pi / 7) + e)
            rows["z"].append(2 * a + 0.5 * e + rng.normal())
    df = pl.DataFrame(rows)
    return df if two_cols else df.drop("z")


def event_frame(n: int = 600, seed: int = 0, entities: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    sec = np.cumsum(rng.exponential(120.0, n))
    df = pl.DataFrame({
        "ts": pl.Series((T0_US + sec * 1e6).astype(np.int64)).cast(pl.Datetime("us")),
        "kind": rng.choice(["a", "b", "c"], n, p=[0.6, 0.3, 0.1]),
        "amount": rng.gamma(2.0, 5.0, n),
    })
    if entities:
        df = df.with_columns(user=pl.Series(rng.integers(0, entities, n)))
    return df


@pytest.fixture(scope="module")
def panel_model() -> PanelModel:
    return PanelModel().fit(small_panel(), "date", "id", "y", POL, seed=1)


@pytest.fixture(scope="module")
def event_model() -> EventModel:
    return EventModel().fit(event_frame(), "ts", None, ["kind", "amount"], POL, seed=1)


def _roundtrip(model: TemporalModel) -> TemporalModel:
    store = ArrayStore()
    sec = json.loads(json.dumps(model.to_section(store)))
    return temporal_model_from_section(sec, store)


# ---------------------------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------------------------


def test_panel_section_format_and_roundtrip(panel_model: PanelModel) -> None:
    store = ArrayStore()
    sec = panel_model.to_section(store)
    assert sec["kind"] == "panel" and sec["format"] == 2
    assert sec["entity_effects"]["distribution"] == "truncated_normal"
    assert set(sec) >= {"global", "entity_effects", "lifetimes", "residual", "time_col",
                        "entity_col", "cadence", "assumptions"}
    m2 = _roundtrip(panel_model)
    assert isinstance(m2, PanelModel)
    req = TemporalRequest(mode="resample", n_entities=7, count_policy="natural")
    assert panel_model.generate(req, seed=3).equals(m2.generate(req, seed=3))


def test_panel_deterministic_and_seed_dependent(panel_model: PanelModel) -> None:
    req = TemporalRequest(periods=20, n_entities=5)
    a, b = panel_model.generate(req, seed=1), panel_model.generate(req, seed=1)
    assert a.equals(b)
    assert not a.equals(panel_model.generate(req, seed=2))


def test_panel_fixed_count_new_ids_and_window(panel_model: PanelModel) -> None:
    out = panel_model.generate(TemporalRequest(periods=20, n_entities=5), seed=0)
    assert out.height == 100
    assert out.columns == ["id", "date", "y"]
    assert out["id"].n_unique() == 5
    assert not set(out["id"].to_list()) & {f"e{i}" for i in range(30)}
    assert out["date"].min() == panel_model.end + dt.timedelta(days=1)
    assert panel_model.last_generation["trend_extrapolated"]
    nat = panel_model.generate(TemporalRequest(mode="resample", n_entities=40,
                                               count_policy="natural"), seed=0)
    per = nat.group_by("id").len()["len"]
    assert per.min() < per.max() <= panel_model.n_steps


def test_panel_integer_ids_two_columns() -> None:
    df = small_panel(int_ids=True, two_cols=True)
    m = PanelModel().fit(df, "date", "id", ["y", "z"], POL, seed=0)
    assert m.copula is not None
    assert "y|z" in m.lagged_xcorr and len(m.lagged_xcorr["y|z"]) == 4
    assert m.param_names[:2] == ["y.level", "z.level"]
    out = m.generate(TemporalRequest(mode="resample", n_entities=60), seed=0)
    assert out["id"].dtype == pl.Int64
    # the entity-level correlation between y and z intercepts is carried over
    agg = out.group_by("id").agg(pl.col("y").mean(), pl.col("z").mean())
    assert np.corrcoef(agg["y"], agg["z"])[0, 1] > 0.5
    m2 = _roundtrip(m)
    req = TemporalRequest(mode="resample", n_entities=4)
    assert m.generate(req, seed=9).equals(m2.generate(req, seed=9))


def test_panel_errors(panel_model: PanelModel) -> None:
    with pytest.raises(GenerationError):
        panel_model.generate(TemporalRequest(periods=5, freq="1h"), seed=0)
    with pytest.raises(ProfilingError):
        PanelModel().fit(small_panel(n_ent=2), "date", "id", "y")
    with pytest.raises(ProfilingError):
        PanelModel().fit(small_panel(), "date", "id", "nope")


def test_level_shift_detection_and_pooled_ar() -> None:
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(120), np.full(80, 3.0)] + rng.normal(0, 1, 200)
    assert detect_level_shifts(y) == [pytest.approx(120, abs=6)]
    assert detect_level_shifts(rng.normal(0, 1, 200)) == []
    r = np.zeros((10, 200))
    e = rng.normal(size=(10, 200))
    for k in range(1, 200):
        r[:, k] = 0.7 * r[:, k - 1] + e[:, k]
    phi, _ = fit_pooled_ar(r)
    assert phi[0] == pytest.approx(0.7, abs=0.06)


# ---------------------------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------------------------


def test_event_section_format_and_roundtrip(event_model: EventModel) -> None:
    store = ArrayStore()
    sec = event_model.to_section(store)
    assert sec["kind"] == "events" and sec["format"] == 1
    assert sec["process"]["kind"] in ("poisson", "gamma", "hawkes")
    assert set(sec["marks"]["categorical"]) == {"kind"}
    assert sec["marks"]["numeric"]["amount"]["by"] == "kind"
    m2 = _roundtrip(event_model)
    assert isinstance(m2, EventModel)
    req = TemporalRequest(mode="resample", count_policy="natural")
    a = event_model.generate(req, seed=4)
    assert a.equals(m2.generate(req, seed=4))
    assert a.equals(event_model.generate(req, seed=4))
    assert not a.equals(event_model.generate(req, seed=5))
    assert a.columns == ["ts", "kind", "amount"]
    assert set(a["kind"].unique().to_list()) <= {"a", "b", "c"}


def test_event_count_policies(event_model: EventModel) -> None:
    start, end = dt.datetime(2025, 1, 1), dt.datetime(2025, 1, 3)
    fixed = event_model.generate(TemporalRequest(start=start, end=end, n_rows=500,
                                                 count_policy="fixed"), seed=0)
    assert fixed.height == 500
    assert fixed["ts"].min() >= start and fixed["ts"].max() < end + dt.timedelta(days=1)
    assert fixed["ts"].is_sorted()
    nat = [event_model.generate(TemporalRequest(start=start, end=end,
                                                count_policy="natural"), seed=s).height
           for s in range(3)]
    expected = 2 * 86400 / 120.0          # a datetime end is an instant
    assert all(abs(n - expected) < 0.25 * expected for n in nat)
    assert len(set(nat)) > 1
    open_end = event_model.generate(TemporalRequest(n_rows=50), seed=0)
    assert open_end.height == 50 and open_end["ts"].min() >= event_model.end
    with pytest.raises(GenerationError):
        event_model.generate(TemporalRequest(periods=5), seed=0)


def test_event_entities_and_date_times() -> None:
    df = event_frame(n=900, entities=12)
    m = EventModel().fit(df, "ts", "user", ["kind"], POL, seed=0)
    assert m.n_entities == 12
    out = m.generate(TemporalRequest(mode="resample", n_entities=4, n_rows=200), seed=0)
    assert out.height == 200 and out["user"].n_unique() == 4
    assert out.group_by("user").len()["len"].to_list() == [50] * 4
    assert out["user"].dtype == pl.Int64
    dd = df.with_columns(pl.col("ts").dt.date())
    md = EventModel().fit(dd, "ts", None, [], POL, seed=0)
    od = md.generate(TemporalRequest(mode="resample", count_policy="natural"), seed=0)
    assert od["ts"].dtype == pl.Date
    assert od.height == pytest.approx(dd.height, rel=0.2)


def test_transition_backoff_to_marginal() -> None:
    seq = np.array([0, 1] * 50 + [0, 2])
    marg = np.array([0.5, 0.4, 0.1])
    p, cnt = transition_matrix([seq], 3, marg, rare_cell_min=5)
    assert cnt[0, 2] == 1
    # row 0: the rare 0->2 cell is below the minimum and so is the row's whole remainder: it
    # is dropped (ADR-0031), as if no transition went there; row 2 (one transition) becomes
    # the marginal
    assert p[0, 2] == 0.0 and p[0, 1] == 1.0
    assert np.allclose(p[2], marg)
    assert np.allclose(p.sum(axis=1), 1.0)


@pytest.mark.parametrize("rare", [5, 10, 20])
def test_transition_remainder_below_the_minimum_leaves_no_trace(rare: int) -> None:
    """Protocol 0.4-F1: transitions out of a state into cells below the minimum are dropped
    while they are fewer than the minimum together; from the minimum they are spread over the
    suppressed cells by the marginal, whichever cell holds them."""
    marg = np.array([0.4, 0.3, 0.1, 0.1, 0.1])

    def row0(plant: tuple[int, ...]) -> np.ndarray:
        seq = [0, 1] * 60
        for state, c in zip((2, 3, 4), plant):
            seq += [0, state] * c
        return transition_matrix([np.array(seq)], 5, marg, rare)[0][0]

    none = row0(())
    for plant in [(1,), (rare - 1,), (1, 1, 1), (rare // 2, rare // 2 - 1)]:
        np.testing.assert_array_equal(row0(plant), none, err_msg=str(plant))
    for total in (rare, rare + 2):
        parts = (total - 2 * (total // 3), total // 3, total // 3)     # each below rare
        a, b = row0(parts), row0(parts[::-1])
        np.testing.assert_allclose(a, b)
        # the remainder, the rows' own, over every suppressed cell (0 -> 0 included)
        assert a[[0, 2, 3, 4]].sum() == pytest.approx(total / (60 + total))


def test_process_simulation_deterministic() -> None:
    for proc in (Process("poisson", {"rate": 1.0}), Process("gamma", {"shape": 0.5,
                                                                      "scale": 2.0}),
                 Process("hawkes", {"mu": 0.5, "alpha": 0.5, "beta": 2.0})):
        a = simulate_process(proc, 0, 500, np.random.default_rng(1))
        b = simulate_process(proc, 0, 500, np.random.default_rng(1))
        assert np.array_equal(a, b) and np.all(np.diff(a) >= 0)
        assert a.size == pytest.approx(500 * proc.rate, rel=0.3)
        t, nxt = simulate_fixed(proc, 0.0, 100, np.random.default_rng(2))
        assert t.size == 100 and nxt >= t[-1]


# ---------------------------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------------------------


def test_dispatcher_by_shape() -> None:
    panel = small_panel()
    shape = detect_temporal_shape(panel)
    assert shape.shape == "panel"
    assert isinstance(fit_temporal(panel, shape, ["y"], POL, 0), PanelModel)

    ev = event_frame()
    shape = detect_temporal_shape(ev)
    assert shape.shape == "events"
    m = fit_temporal(ev, shape, ["kind"], POL, 0)
    assert isinstance(m, EventModel) and isinstance(m, TemporalModel)

    n = 120
    series = pl.DataFrame({"d": pl.date_range(dt.date(2020, 1, 1),
                                              dt.date(2020, 1, 1) + dt.timedelta(days=n - 1),
                                              "1d", eager=True),
                           "v": np.random.default_rng(0).normal(size=n).cumsum()})
    shape = detect_temporal_shape(series)
    rs = fit_temporal(series, shape, "v", POL, 0, decomposition="fourier")
    assert isinstance(rs, RegularSeriesModel)
    assert isinstance(_roundtrip(rs), RegularSeriesModel)

    cross = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ProfilingError):
        fit_temporal(cross, detect_temporal_shape(cross), ["x"])
    with pytest.raises(GenerationError):
        temporal_model_from_section({"kind": "nope"}, ArrayStore())


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------


def test_event_metrics_registered_and_behave() -> None:
    for k in ("temporal.interarrival", "temporal.burstiness", "temporal.transition"):
        assert METRICS.get(k) is not None
    df = event_frame(n=800)
    im, bm, tm = (InterarrivalMetric(time_col="ts"), BurstinessMetric(time_col="ts"),
                  TransitionMetric(time_col="ts"))
    assert im.applies_to((TS,)) and not InterarrivalMetric().applies_to((TS,))
    assert tm.applies_to((KIND,)) and not tm.applies_to((TS,))
    for met, col in ((im, TS), (bm, TS), (tm, KIND)):
        ref = met.measure(df, [col], POL)
        json.dumps(ref)
        assert met.distance(ref, ref) == 0.0
        nf = met.noise_floor(df, [col], POL, np.random.default_rng(0), n_boot=10)
        assert 0.0 <= nf < 0.3
    b = bm.measure(df, [TS], POL)["B"]
    assert abs(b) < 0.1                          # Poisson gaps: B close to 0
    assert burstiness(np.ones(10)) == -1.0
    slow = df.with_columns((pl.col("ts").dt.epoch("us") * 2).cast(pl.Datetime("us")))
    assert im.distance(im.measure(df, [TS], POL), im.measure(slow, [TS], POL)) > 0.5
    shuffled = df.with_columns(pl.col("kind").sort())
    assert tm.distance(tm.measure(df, [KIND], POL), tm.measure(shuffled, [KIND], POL)) > 0.3


def test_transition_metric_within_entities() -> None:
    alt = (["a", "b"] * 8)[:15]                 # each entity: a, b, a, ..., a
    df = pl.DataFrame({"u": [1] * 15 + [2] * 15,
                       "ts": pl.Series(np.arange(30) * 1_000_000).cast(pl.Datetime("us")),
                       "kind": alt + alt})
    pol = resolve_policy({"profile": "research"})
    tm = TransitionMetric(time_col="ts", entity_col="u")
    s = tm.measure(df, [KIND], pol)
    assert s["labels"] == ["a", "b"] or s["labels"] == ["b", "a"]
    ia = s["labels"].index("a")
    assert s["matrix"][ia][s["labels"].index("b")] == 1.0
    pooled = TransitionMetric(time_col="ts").measure(df, [KIND], pol)
    assert pooled["matrix"][pooled["labels"].index("a")][pooled["labels"].index("a")] > 0
