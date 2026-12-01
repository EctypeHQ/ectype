"""Panel (M20) and event (M21) temporal models: recovery of the planted structure."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl
import pytest
from scipy.signal import lfilter

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import coarsen, resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.temporal.contract import TemporalRequest
from ectype.temporal.events import EventModel
from ectype.temporal.panel import PanelModel, fit_garch
from ectype.types import LogicalType
from ectype.validation.metrics.temporal import (
    BurstinessMetric,
    InterarrivalMetric,
    TransitionMetric,
    burstiness,
)

POL = resolve_policy("standard")
T0_US = 1_704_067_200_000_000          # 2024-01-01T00:00:00 UTC

# ---------------------------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------------------------

N_ENT, T_STEPS, CP, SHIFT = 150, 300, 180, 4.0
SLOPE_SD, INTERCEPT_SD, SCALE_SD = 0.05, 3.0, 0.3


def panel_truth(seed: int = 1) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    t = np.arange(T_STEPS)
    seas = 2.0 * np.cos(2 * np.pi * t / 7)
    g = 10 + 0.02 * t + seas + SHIFT * (t >= CP)
    a = rng.normal(0, INTERCEPT_SD, N_ENT)
    b = rng.normal(0, SLOPE_SD, N_ENT)
    s = rng.normal(1, SCALE_SD, N_ENT)
    first = rng.integers(0, T_STEPS // 3, N_ENT)
    length = rng.integers(T_STEPS // 3, T_STEPS, N_ENT)
    ents, days, ys = [], [], []
    for i in range(N_ENT):
        f, last = first[i], min(T_STEPS - 1, first[i] + length[i] - 1)
        tt = t[f: last + 1]
        mid = 0.5 * (f + last)
        r = lfilter([1.0], [1.0, -0.5], rng.normal(size=tt.size + 50))[50:]
        ys.append(g[tt] + a[i] + b[i] * (tt - mid) + (s[i] - 1) * seas[tt] + r)
        ents += [f"store_{i}"] * tt.size
        days.append(tt)
    day0 = (dt.date(2020, 1, 1) - dt.date(1970, 1, 1)).days
    df = pl.DataFrame({"store": ents,
                       "date": pl.Series(day0 + np.concatenate(days)).cast(pl.Int32)
                       .cast(pl.Date),
                       "sales": np.concatenate(ys)})
    return df, {"a": a, "b": b, "s": s}


@pytest.fixture(scope="module")
def panel() -> tuple[pl.DataFrame, dict[str, np.ndarray], PanelModel]:
    df, truth = panel_truth()
    # entity trends are an option since ADR-0026; this panel plants them
    return df, truth, PanelModel().fit(df, "date", "store", ["sales"], POL, seed=0,
                                       entity_trend=True)


def _entity_slopes(df: pl.DataFrame, ent: str, val: str) -> np.ndarray:
    out = []
    for _, g in df.group_by(ent, maintain_order=True):
        x = g["date"].cast(pl.Int32).to_numpy().astype(float)
        if x.size >= 20:
            out.append(np.polyfit(x, g[val].to_numpy(), 1)[0])
    return np.asarray(out)


def test_panel_entity_heterogeneity_recovered(panel) -> None:
    _, truth, m = panel
    sd = np.sqrt(np.diag(m.effect_cov))
    names = m.param_names
    assert names[0] == "sales.level" and names[-1] == "sales.slope"
    # (a seasonal scale per entity is no longer fitted, ADR-0026; the planted one makes
    # some entities noisier around the shared season, which the noise scale may take up)
    assert sd[-1] == pytest.approx(truth["b"].std(), rel=0.2)
    assert sd[0] == pytest.approx(truth["a"].std(), rel=0.2)


def test_panel_regime_shift_detected(panel) -> None:
    _, _, m = panel
    shifts = m.global_["sales"].regimes[1:]
    assert len(shifts) >= 1
    starts = [r.start_step for r in shifts]
    best = min(starts, key=lambda s: abs(s - CP))
    assert abs(best - CP) <= 0.05 * T_STEPS
    lvl = next(r.level for r in shifts if r.start_step == best)
    assert lvl == pytest.approx(SHIFT, rel=0.2)
    assert m.periods == [7.0]


def test_panel_stores_no_source_entity_parameters(panel) -> None:
    df, truth, m = panel
    store = ArrayStore()
    sec = m.to_section(store)
    stored: list[float] = []

    def walk(x: object) -> None:
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, float):
            stored.append(x)

    walk(sec)
    for arr in store.as_dict().values():
        a = np.asarray(arr)
        assert a.size < N_ENT, "an array the size of the entity count is stored"
        if a.dtype.kind == "f":
            stored.extend(a.ravel().tolist())
    secret = np.concatenate([truth["a"], truth["b"], truth["s"],
                             _entity_slopes(df, "store", "sales"),
                             df.group_by("store").agg(pl.col("sales").mean())["sales"]
                             .to_numpy()])
    secret_c = {coarsen(float(v), POL) for v in secret}
    hits = [v for v in stored if v != 0 and v in secret_c]
    assert not hits
    assert "store_" not in str(sec)          # no source entity ids


def test_panel_generation_between_entity_variance(panel) -> None:
    df, _, m = panel
    out = m.generate(TemporalRequest(mode="resample", n_entities=150,
                                     count_policy="natural"), seed=5)
    src = _entity_slopes(df, "store", "sales")
    syn = _entity_slopes(out, "store", "sales")
    assert syn.std() == pytest.approx(src.std(), rel=0.25)
    src_lvl = df.group_by("store").agg(pl.col("sales").mean())["sales"].std()
    syn_lvl = out.group_by("store").agg(pl.col("sales").mean())["sales"].std()
    assert syn_lvl == pytest.approx(src_lvl, rel=0.25)
    # the planted regime shift is reproduced in the cross-sectional mean, read by date (the
    # generated window need not start at the source's first day: ADR-0031, its window starts
    # at the period of the m-th earliest row)
    mean = out.group_by("date").agg(pl.col("sales").mean())
    cp, days = dt.date(2020, 1, 1) + dt.timedelta(days=CP), dt.timedelta(days=30)

    def _mean(lo: dt.date, hi: dt.date) -> float:
        return float(mean.filter((pl.col("date") >= lo) & (pl.col("date") < hi))["sales"]
                     .mean())

    jump = _mean(cp, cp + days) - _mean(cp - days, cp)
    assert jump == pytest.approx(SHIFT + 0.02 * 30, abs=1.2)


def test_garch_recovered_and_gated() -> None:
    rng = np.random.default_rng(3)
    n_ent, n = 20, 500
    om, al, be = 0.05, 0.1, 0.85
    e = np.zeros((n_ent, n))
    s2 = np.full(n_ent, om / (1 - al - be))
    z = rng.standard_normal((n_ent, n))
    for k in range(n):
        if k:
            s2 = om + al * e[:, k - 1] ** 2 + be * s2
        e[:, k] = np.sqrt(s2) * z[:, k]
    g, diag = fit_garch(e)
    assert g is not None
    assert g.alpha + g.beta == pytest.approx(al + be, abs=0.05)
    assert g.alpha == pytest.approx(al, abs=0.05)
    g0, d0 = fit_garch(rng.standard_normal((n_ent, n)))
    assert g0 is None and d0["aic_garch"] > d0["aic_constant"] - 2.0


# ---------------------------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------------------------


def hawkes_times(mu: float, alpha: float, beta: float, horizon: float, seed: int) -> np.ndarray:
    """Independent cluster-representation simulator (numpy Generator draws)."""
    rng = np.random.default_rng(seed)
    gen = np.sort(rng.uniform(0, horizon, rng.poisson(mu * horizon)))
    out = [gen]
    while gen.size:
        k = rng.poisson(alpha, gen.size)
        child = np.repeat(gen, k) + rng.exponential(1 / beta, int(k.sum()))
        gen = child[child < horizon]
        out.append(gen)
    return np.sort(np.concatenate(out))


def events_frame(sec: np.ndarray, **marks: np.ndarray) -> pl.DataFrame:
    ts = pl.Series("ts", (T0_US + np.round(sec * 1e6)).astype(np.int64)).cast(
        pl.Datetime("us"))
    return pl.DataFrame({"ts": ts, **marks})


TS = ColumnSchema(name="ts", logical_type=LogicalType.DATETIME, physical_dtype="Datetime")


def test_poisson_rate_recovered() -> None:
    rate = 1 / 60.0
    rng = np.random.default_rng(7)
    sec = np.cumsum(rng.exponential(1 / rate, 5000))
    m = EventModel().fit(events_frame(sec), "ts", policy=POL, seed=0)
    assert m.process.kind in ("poisson", "gamma")
    fitted = m.process.rate / m.scale_s
    assert fitted == pytest.approx(rate, rel=0.05)
    out = m.generate(TemporalRequest(mode="resample", count_policy="natural"), seed=1)
    span = (out["ts"].max() - out["ts"].min()).total_seconds()
    assert out.height / span == pytest.approx(rate, rel=0.05)
    assert not m.calendar.active


@pytest.fixture(scope="module")
def hawkes_data() -> tuple[pl.DataFrame, EventModel]:
    sec = hawkes_times(0.002, 0.6, 0.02, 1.0e6, seed=11)
    rng = np.random.default_rng(12)
    p = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2], [0.25, 0.25, 0.5]])
    st = np.zeros(sec.size, dtype=int)
    u = rng.random(sec.size)
    for i in range(1, sec.size):
        st[i] = min(int(np.searchsorted(np.cumsum(p[st[i - 1]]), u[i])), 2)
    amount = np.where(st == 0, rng.lognormal(3, 0.5, sec.size), rng.gamma(2, 10, sec.size))
    df = events_frame(sec, kind=np.array(["buy", "view", "cart"])[st], amount=amount)
    return df, EventModel().fit(df, "ts", None, ["kind", "amount"], POL, seed=0)


def test_hawkes_branching_ratio_recovered(hawkes_data) -> None:
    df, m = hawkes_data
    assert 4000 <= df.height <= 6500
    assert m.process.kind == "hawkes"
    assert m.process.params["alpha"] == pytest.approx(0.6, abs=0.1)
    assert m.process.params["beta"] / m.scale_s == pytest.approx(0.02, rel=0.3)


def test_burstiness_and_interarrival_match(hawkes_data) -> None:
    df, m = hawkes_data
    out = m.generate(TemporalRequest(mode="resample", count_policy="natural"), seed=2)
    assert out.height == pytest.approx(df.height, rel=0.2)
    bm, im = BurstinessMetric(time_col="ts"), InterarrivalMetric(time_col="ts")
    b_ref, b_syn = bm.measure(df, [TS], POL), bm.measure(out, [TS], POL)
    assert b_ref["B"] > 0.2                       # genuinely bursty
    assert bm.distance(b_ref, b_syn) < 0.05
    assert im.distance(im.measure(df, [TS], POL), im.measure(out, [TS], POL)) < 0.2
    # a Poisson process with the same rate would not match
    pois = np.cumsum(np.random.default_rng(0).exponential(
        df.height and (df["ts"].max() - df["ts"].min()).total_seconds() / df.height, 5000))
    assert abs(burstiness(np.diff(pois)) - b_ref["B"]) > 0.15


def test_transition_matrix_recovered(hawkes_data) -> None:
    df, m = hawkes_data
    out = m.generate(TemporalRequest(mode="resample", n_rows=20_000), seed=3)
    assert out.height == 20_000
    kind = ColumnSchema(name="kind", logical_type=LogicalType.CATEGORICAL,
                        physical_dtype="String")
    tm = TransitionMetric(time_col="ts")
    d = tm.distance(tm.measure(df, [kind], POL), tm.measure(out, [kind], POL))
    assert d < 0.05
    # numeric marks keep their per-type distribution
    for k in ("buy", "view"):
        a = df.filter(pl.col("kind") == k)["amount"].median()
        b = out.filter(pl.col("kind") == k)["amount"].median()
        assert b == pytest.approx(a, rel=0.15)


def test_calendar_profile_recovered() -> None:
    rng = np.random.default_rng(5)
    hours = 24 * 60
    prof = 0.3 + 1.7 * np.exp(-0.5 * ((np.arange(24) - 14) / 3.0) ** 2)
    lam = np.tile(prof, hours // 24) * 6.0             # events per hour
    cnt = rng.poisson(lam)
    sec = np.sort(np.concatenate([(h + rng.random(c)) * 3600.0 for h, c in enumerate(cnt)]))
    df = events_frame(sec)
    m = EventModel().fit(df, "ts", policy=POL, seed=0)
    assert m.calendar.hour is not None
    assert np.corrcoef(m.calendar.hour, prof)[0, 1] > 0.95
    out = m.generate(TemporalRequest(mode="resample", count_policy="natural"), seed=4)
    hs = np.bincount(out["ts"].dt.hour().to_numpy(), minlength=24).astype(float)
    hr = np.bincount(df["ts"].dt.hour().to_numpy(), minlength=24).astype(float)
    assert np.corrcoef(hs, hr)[0, 1] > 0.95
    assert out.height == pytest.approx(df.height, rel=0.05)
    assert math.isclose(sum(m.calendar.hour) / 24, 1.0, rel_tol=0.05)
