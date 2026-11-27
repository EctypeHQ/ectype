"""Regular single-series temporal model (M19): recovery, determinism, round-trip, metrics."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import polars as pl
import pytest
from scipy.signal import lfilter

from ectype.errors import GenerationError, ProfilingError
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.temporal.contract import TemporalRequest
from ectype.temporal.regular import RegularSeriesModel, fit_ar
from ectype.types import LogicalType
from ectype.validation.metrics.base import METRICS
from ectype.validation.metrics.temporal import (
    ACFMetric,
    SeasonalProfileMetric,
    SpectrumMetric,
    TrendMetric,
)

START = dt.date(2020, 1, 1)
N = 1096                    # 3 years of daily data
SLOPE = 0.05
WEEKLY_AMP, WEEKLY_PEAK = 3.0, 2.0          # peak 2 days after the training start
YEARLY_AMP = 8.0
PHI = (0.6, 0.2)
EPOCH_DAY0 = (START - dt.date(1970, 1, 1)).days
#: weekly peak position measured from the Unix epoch (what the metrics and helpers report)
WEEKLY_PHASE_ABS = (EPOCH_DAY0 + WEEKLY_PEAK) % 7
POL = resolve_policy("standard")


def truth_df(seed: int = 11, n: int = N) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    r = lfilter([1.0], [1.0, -PHI[0], -PHI[1]], rng.normal(size=n + 300))[300:]
    y = (50.0 + SLOPE * t + WEEKLY_AMP * np.cos(2 * np.pi * (t - WEEKLY_PEAK) / 7)
         + YEARLY_AMP * np.sin(2 * np.pi * t / 365.25) + r)
    return pl.DataFrame({"date": pl.date_range(START, START + dt.timedelta(days=n - 1), "1d",
                                               eager=True), "y": y})


def decompose(df: pl.DataFrame, col: str = "y") -> dict[str, float]:
    """Independent estimate on a frame: joint OLS of trend + weekly + yearly Fourier terms,
    then AR(2) on the residual. Times are measured in days from the Unix epoch."""
    day = (df["date"].cast(pl.Int64).to_numpy()).astype(float)
    y = df[col].to_numpy()
    tc = day - day.mean()
    cols = [np.ones_like(tc), tc]
    for p, k in ((7.0, 3), (365.25, 3)):
        for j in range(1, k + 1):
            cols += [np.cos(2 * np.pi * j * day / p), np.sin(2 * np.pi * j * day / p)]
    x = np.column_stack(cols)
    b, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ b
    a, s = b[2], b[3]
    phi, _ = fit_ar(resid, max_order=2)
    phi = np.r_[phi, np.zeros(2 - phi.size)]
    xr = resid - resid.mean()
    return {"slope": float(b[1]), "weekly_amp": float(np.hypot(a, s)),
            "weekly_phase": float((np.arctan2(s, a) * 7 / (2 * np.pi)) % 7),
            "phi1": float(phi[0]), "phi2": float(phi[1]),
            "rho1": float(np.dot(xr[:-1], xr[1:]) / np.dot(xr, xr))}


def _phase_err(a: float, b: float, p: float = 7.0) -> float:
    d = abs(a - b) % p
    return min(d, p - d)


@pytest.fixture(scope="module")
def data() -> pl.DataFrame:
    return truth_df()


@pytest.fixture(scope="module")
def model(data: pl.DataFrame) -> RegularSeriesModel:
    return RegularSeriesModel().fit(data, "date", ["y"], policy="standard", seed=3)


@pytest.fixture(scope="module")
def generated(model: RegularSeriesModel) -> pl.DataFrame:
    return model.generate(TemporalRequest(periods=N), seed=21)


# ---------------------------------------------------------------------------------------------
# recovery
# ---------------------------------------------------------------------------------------------


def test_fitted_components(model: RegularSeriesModel) -> None:
    assert model.cadence == "1d" and model.n_steps == N
    assert model.periods == [7.0, 365.25]                     # FFT-detected and snapped
    c = model.components["y"]
    assert c.trend.kind == "linear"
    assert abs(c.trend.slope - SLOPE) <= 0.1 * SLOPE
    weekly = c.seasonal[0]
    assert abs(weekly.amplitude - WEEKLY_AMP) <= 0.15 * WEEKLY_AMP
    assert _phase_err(weekly.phase, WEEKLY_PEAK) <= 0.5      # relative to the training start
    assert abs(c.seasonal[1].amplitude - YEARLY_AMP) <= 0.15 * YEARLY_AMP
    assert c.phi.size >= 1 and abs(c.phi[0] - PHI[0]) <= 0.1


def test_new_period_recovers_truth(data: pl.DataFrame, generated: pl.DataFrame) -> None:
    assert generated.height == N
    assert generated["date"][0] == START + dt.timedelta(days=N)      # right after the history
    assert generated["date"].dtype == pl.Date
    g = decompose(generated)
    assert abs(g["slope"] - SLOPE) <= 0.1 * SLOPE, g
    assert abs(g["weekly_amp"] - WEEKLY_AMP) <= 0.15 * WEEKLY_AMP, g
    assert _phase_err(g["weekly_phase"], WEEKLY_PHASE_ABS) <= 0.5, g
    assert abs(g["phi1"] - PHI[0]) <= 0.1, g
    # the lag-1 residual autocorrelation also matches the source's
    assert abs(g["rho1"] - decompose(data)["rho1"]) <= 0.1, g
    # the series continues the level: no jump at the boundary beyond noise + seasonality
    last_level = 50 + SLOPE * (N - 1)
    assert abs(float(generated["y"].head(60).mean()) - last_level) < 8.0


def test_fourier_decomposition_recovers_truth(data: pl.DataFrame) -> None:
    m = RegularSeriesModel().fit(data, "date", "y", seed=3, periods=[7, 365.25],
                                 decomposition="fourier")
    assert m.decomposition == "fourier"
    g = decompose(m.generate(TemporalRequest(periods=N), seed=5))
    assert abs(g["slope"] - SLOPE) <= 0.1 * SLOPE, g
    assert abs(g["weekly_amp"] - WEEKLY_AMP) <= 0.15 * WEEKLY_AMP, g
    assert _phase_err(g["weekly_phase"], WEEKLY_PHASE_ABS) <= 0.5, g
    assert abs(g["phi1"] - PHI[0]) <= 0.1, g


def test_piecewise_trend_selected_on_changepoint() -> None:
    rng = np.random.default_rng(2)
    n = 600
    t = np.arange(n, dtype=float)
    y = 10 + 0.02 * t + 0.1 * np.maximum(0, t - 400) + rng.normal(0, 1, n)
    df = pl.DataFrame({"date": pl.date_range(START, START + dt.timedelta(days=n - 1), "1d",
                                             eager=True), "y": y})
    m = RegularSeriesModel().fit(df, "date", "y", seed=0, periods=[])
    tr = m.components["y"].trend
    assert tr.kind == "piecewise"
    assert any(abs(c - 400) < 40 for c in tr.changepoints)
    assert abs(tr.final_slope() - 0.12) < 0.02


def test_multivariate_innovations_correlated() -> None:
    rng = np.random.default_rng(5)
    n = 800
    e = rng.multivariate_normal([0, 0], [[1, 0.7], [0.7, 1]], size=n + 200)
    a = lfilter([1.0], [1.0, -0.5], e[:, 0])[200:]
    b = lfilter([1.0], [1.0, -0.3], e[:, 1])[200:]
    df = pl.DataFrame({"date": pl.date_range(START, START + dt.timedelta(days=n - 1), "1d",
                                             eager=True),
                       "a": 5 + a, "b": pl.Series(np.round(20 + 3 * b)).cast(pl.Int64)})
    m = RegularSeriesModel().fit(df, "date", ["a", "b"], seed=1, periods=[])
    assert m.copula is not None and abs(m.copula.corr[0, 1] - 0.7) < 0.1
    g = m.generate(TemporalRequest(periods=3000), seed=2)
    assert g.schema["b"] == pl.Int64
    steps = m._steps(g["date"])
    assert steps[0] == n
    ra = g["a"].to_numpy() - m.components["a"].mean(steps)
    rb = g["b"].to_numpy() - m.components["b"].mean(steps)
    ia = ra[1:] - m.components["a"].phi[0] * ra[:-1]
    ib = rb[1:] - (m.components["b"].phi[0] if m.components["b"].phi.size else 0) * rb[:-1]
    assert abs(np.corrcoef(ia, ib)[0, 1] - 0.7) < 0.1


# ---------------------------------------------------------------------------------------------
# determinism, windows, round-trip
# ---------------------------------------------------------------------------------------------


def test_deterministic(model: RegularSeriesModel, generated: pl.DataFrame) -> None:
    again = model.generate(TemporalRequest(periods=N), seed=21)
    assert again.equals(generated)
    other = model.generate(TemporalRequest(periods=N), seed=22)
    assert not other.equals(generated)


def test_fit_is_deterministic(data: pl.DataFrame, model: RegularSeriesModel) -> None:
    m2 = RegularSeriesModel().fit(data, "date", ["y"], policy="standard", seed=3)
    s1, s2 = ArrayStore(), ArrayStore()
    assert json.dumps(model.to_section(s1), sort_keys=True) == \
        json.dumps(m2.to_section(s2), sort_keys=True)


def test_windows(model: RegularSeriesModel) -> None:
    g = model.generate(TemporalRequest(start=dt.date(2024, 3, 1), end=dt.date(2024, 3, 31)),
                       seed=1)
    assert g.height == 31 and g["date"][0] == dt.date(2024, 3, 1)
    g = model.generate(TemporalRequest(n_rows=10, warmup_periods=100), seed=1)
    assert g.height == 10
    r = model.generate(TemporalRequest(mode="resample"), seed=1)
    assert r.height == N and r["date"][0] == START and r["date"][-1] == model.end
    r = model.generate(TemporalRequest(mode="resample", start=dt.date(2021, 1, 1), periods=5),
                       seed=1)
    assert r["date"].to_list()[0] == dt.date(2021, 1, 1) and r.height == 5


def test_generation_errors(model: RegularSeriesModel) -> None:
    with pytest.raises(GenerationError, match="cadence"):
        model.generate(TemporalRequest(periods=5, freq="1h"), seed=1)
    with pytest.raises(GenerationError, match="panel"):
        model.generate(TemporalRequest(periods=5, n_entities=2), seed=1)
    with pytest.raises(GenerationError, match="not fitted"):
        RegularSeriesModel().generate(TemporalRequest(periods=5), seed=1)


def test_fit_errors() -> None:
    df = truth_df(n=20)
    with pytest.raises(ProfilingError, match="regular series"):
        RegularSeriesModel().fit(df, "date", "y")
    with pytest.raises(ProfilingError, match="Date or pl.Datetime"):
        RegularSeriesModel().fit(df, "y", "y")


def test_section_round_trip(model: RegularSeriesModel, generated: pl.DataFrame) -> None:
    store = ArrayStore()
    sec = model.to_section(store)
    text = json.dumps(sec)                                     # JSON-safe
    sec2 = json.loads(text)
    assert sec2["kind"] == "regular_series" and sec2["cadence"] == "1d"
    assert sec2["columns"]["y"]["trend"]["kind"] == "linear"
    assert sec2["columns"]["y"]["seasonal"][0]["coefficients"].startswith("arrays/")
    assert any("extrapolates" in a and "not a verified forecast" in a
               for a in sec2["assumptions"])
    assert all(ref in store for s in sec2["columns"]["y"]["seasonal"]
               for ref in [s["coefficients"]])
    # no raw points: arrays are only Fourier coefficients and the innovation marginal
    assert all(v.size <= 2 * 10 or "innovation" in k for k, v in store.as_dict().items())
    m2 = RegularSeriesModel.from_section(sec2, store)
    assert m2.generate(TemporalRequest(periods=N), seed=21).equals(generated)
    # works as the manifest's open temporal section
    from ectype.fingerprint.schema import ReservedSection
    rs = ReservedSection.model_validate(sec2)
    assert rs.enabled is True


def test_datetime_hourly_with_gaps() -> None:
    rng = np.random.default_rng(8)
    n = 24 * 60
    t = np.arange(n, dtype=float)
    y = 10 + 2 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.3, n)
    ts = pl.datetime_range(dt.datetime(2023, 1, 1), dt.datetime(2023, 1, 1) +
                           dt.timedelta(hours=n - 1), "1h", eager=True, time_zone="UTC")
    df = pl.DataFrame({"ts": ts, "load": y}).filter(pl.Series(np.arange(n) % 97 != 5))
    m = RegularSeriesModel().fit(df, "ts", "load", seed=0)
    assert m.cadence == "1h" and 24.0 in m.periods
    assert m.components["load"].diagnostics["n_filled"] > 0
    g = m.generate(TemporalRequest(periods=48), seed=0)
    assert g.schema["ts"] == pl.Datetime("us", "UTC")
    assert g["ts"][0] == ts[-1] + dt.timedelta(hours=1)
    sec = m.to_section(ArrayStore())
    assert sec["time_dtype"]["time_zone"] == "UTC"


# ---------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------

YCOL = ColumnSchema(name="y", logical_type=LogicalType.CONTINUOUS, physical_dtype="Float64")
KINDS = ["temporal.acf", "temporal.seasonal_profile", "temporal.spectrum", "temporal.trend"]


def test_metrics_registered_and_opt_in() -> None:
    for k in KINDS:
        assert k in METRICS
        cls = METRICS.get(k)
        assert not cls().applies_to((YCOL,))                 # generic target builder skips
        assert cls(time_col="date").applies_to((YCOL,))


@pytest.mark.parametrize("cls", [ACFMetric, SeasonalProfileMetric, SpectrumMetric, TrendMetric])
def test_metric_generated_close_noise_far(cls: type, data: pl.DataFrame,
                                          generated: pl.DataFrame) -> None:
    m = cls(time_col="date")
    ref = m.measure(data, [YCOL], POL)
    json.dumps(ref)
    assert m.distance(ref, ref) == 0.0
    d_gen = m.distance(ref, m.measure(generated, [YCOL], POL))
    rng = np.random.default_rng(0)
    noise = data.with_columns(y=pl.Series(rng.normal(float(data["y"].mean()),
                                                     float(data["y"].std()), N)))
    d_noise = m.distance(ref, m.measure(noise, [YCOL], POL))
    assert d_gen < d_noise, (cls.kind, d_gen, d_noise)
    assert d_gen <= 2 * cls.default_tolerance, (cls.kind, d_gen)


def test_metric_row_order_and_time_col(data: pl.DataFrame) -> None:
    shuffled = data.sample(fraction=1.0, shuffle=True, seed=1)
    m = ACFMetric(time_col="date")
    assert m.measure(shuffled, [YCOL], POL) == m.measure(data, [YCOL], POL)
    # without time_col the single datetime column is used
    assert ACFMetric().measure(shuffled, [YCOL], POL) == m.measure(data, [YCOL], POL)


def test_seasonal_profile_values(data: pl.DataFrame) -> None:
    v = SeasonalProfileMetric(time_col="date").measure(data, [YCOL], POL)
    per = {p["period"]: p for p in v["periods"]}
    assert set(per) == {7.0, 365.25}
    assert abs(per[7.0]["amplitude"] - WEEKLY_AMP) < 0.3
    assert _phase_err(per[7.0]["phase"], WEEKLY_PHASE_ABS) < 0.3
    strict = SeasonalProfileMetric(time_col="date").measure(data, [YCOL], resolve_policy("strict"))
    assert all(len(repr(p["amplitude"]).replace(".", "").strip("0")) <= 4
               for p in strict["periods"])


def test_trend_metric_slope(data: pl.DataFrame) -> None:
    v = TrendMetric(time_col="date").measure(data, [YCOL], POL)
    assert v["unit"] == "per_day" and abs(v["slope"] - SLOPE) < 0.01


def test_block_noise_floor(data: pl.DataFrame) -> None:
    for cls in (ACFMetric, TrendMetric):
        nf = cls(time_col="date").noise_floor(data, [YCOL], POL, np.random.default_rng(0),
                                              n_boot=5)
        assert 0.0 <= nf < 1.0


def test_without_statsmodels_falls_back(monkeypatch: pytest.MonkeyPatch,
                                        data: pl.DataFrame) -> None:
    from ectype.temporal import regular

    monkeypatch.setattr(regular, "has_statsmodels", lambda: False)
    m = RegularSeriesModel().fit(data, "date", "y", seed=3, periods=[7, 365.25])
    assert m.decomposition == "fourier"
    with pytest.raises(ImportError, match=r"pip install ectype-data\[temporal\]"):
        RegularSeriesModel().fit(data, "date", "y", decomposition="mstl")
