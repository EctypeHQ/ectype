# Time series

When rows are ordered in time, a table has properties that a cross-sectional model ignores:
trend, seasonality, autocorrelation, bursts of events. Ectype can add a **temporal
section** to a fingerprint and generate time-ordered output from it. This page covers detection,
fitting, generation, validation, the `timeseries` command and the assumptions behind the models.

Install the `temporal` extra for MSTL decomposition of regular series; without it, seasonality
falls back to a Fourier fit.

## Three shapes

| Shape | Looks like | Model |
| --- | --- | --- |
| `series` | One regular, ordered series: unique timestamps on a fixed cadence (daily sales). | Trend + seasonal profiles + an AR residual process. |
| `panel` | One regular series per entity (daily sales per store). | Hierarchical: entity-level levels and seasonality, changepoints and volatility. |
| `events` | Irregular timestamps in time order (transactions, logs), optionally per entity. | An arrival process (Poisson, renewal or Hawkes, with calendar effects) plus Markov transitions for categorical marks. |

Anything else is `cross_sectional`: dates that carry no ordering get no temporal section.

```python
import datetime as dt
import numpy as np
import polars as pl
import ectype
from ectype.temporal import detect_temporal_shape

rng = np.random.default_rng(0)
n = 730
t = np.arange(n)
ar = np.zeros(n)
for i in range(1, n):
    ar[i] = 0.6 * ar[i - 1] + rng.normal()
sales = pl.DataFrame({
    "date": pl.date_range(dt.date(2022, 1, 1), dt.date(2023, 12, 31), eager=True),
    "sales": 10 + 0.02 * t + 3 * np.sin(2 * np.pi * t / 7) + ar,
})

shape = detect_temporal_shape(sales)
print(shape.shape, shape.time_col, shape.cadence, shape.regularity, shape.confidence)
```

```text
series date 1d 1.0 1.0
```

Detection also reports gaps, duplicate timestamps, monotonicity and the candidates it
considered, so you can see why it chose a column.

## Fit a temporal section

Pass `temporal="auto"` to detect the shape, or a dict to name the columns yourself:

| Key | Meaning |
| --- | --- |
| `time_col` | The timestamp column. |
| `entity_col` | The entity key for panels and per-entity events. |
| `value_cols` | The columns to model over time (default: the modeled numeric and categorical columns). |

```python
fp = ectype.Profiler(temporal="auto").fit(sales)
sec = fp.manifest.temporal
print(sec.kind, sec.model_dump()["periods"], sec.model_dump()["decomposition"])
```

```text
regular_series [7.0] mstl
```

The fingerprint still has its ordinary cross-sectional model and targets, so `Generator`,
`validate` and `compare` work as usual. `Generator.generate` ignores time order, though: use
`generate_temporal` for time-ordered output.

## Generate time-ordered output

`generate_temporal(fp, request, seed)` takes a `TemporalRequest` (or its fields as keyword
arguments). Generating "N rows" does not define a simulation, so the request states the window,
cadence, entities and count policy explicitly.

| Field | Default | Meaning |
| --- | --- | --- |
| `mode` | `"new_period"` | `"new_period"` simulates time after the fitted history; `"resample"` re-simulates the historical window. |
| `start`, `end` | `None` | The window. Give `end` or `periods`. Defaults to right after the history. |
| `periods` | `None` | Number of steps at the cadence. |
| `freq` | `None` | A Polars duration (`"1d"`, `"1h"`); `None` uses the fitted cadence. |
| `count_policy` | `"fixed"` | `"fixed"`: exactly `periods × n_entities` rows (or `n_rows`). `"natural"`: event models sample the count. |
| `n_rows` | `None` | Fixed row count, for event models. |
| `n_entities` | 1 | Entities to simulate (panels and events). |
| `warmup_periods` | 0 | Extra burn-in steps simulated and discarded before the first output step. |

Inconsistent requests raise `ScenarioError`.

```python
from ectype.temporal import TemporalRequest

future = ectype.generate_temporal(fp, start="2024-01-01", periods=90, freq="1d", seed=3)
print(future.head(3))

history = ectype.generate_temporal(fp, TemporalRequest(mode="resample"), seed=1)
print(history.height, history["date"].min(), history["date"].max())
```

```text
shape: (3, 2)
┌────────────┬───────────┐
│ date       ┆ sales     │
│ ---        ┆ ---       │
│ date       ┆ f64       │
╞════════════╪═══════════╡
│ 2024-01-01 ┆ 26.236752 │
│ 2024-01-02 ┆ 23.820422 │
│ 2024-01-03 ┆ 22.638794 │
└────────────┴───────────┘
730 2022-01-01 2023-12-31
```

Output is deterministic for a seed, like cross-sectional generation.

### Panels

```python
rows = []
for s in range(5):
    level = rng.normal(100, 20)
    for d in range(120):
        rows.append((f"store_{s}", dt.date(2023, 1, 1) + dt.timedelta(days=d),
                     level + 5 * np.sin(2 * np.pi * d / 7) + rng.normal()))
panel = pl.DataFrame(rows, schema=["store", "date", "sales"], orient="row")

fp_panel = ectype.Profiler(temporal={"time_col": "date", "entity_col": "store"}).fit(panel)
stores = ectype.generate_temporal(fp_panel, periods=30, n_entities=3, seed=1)
print(fp_panel.manifest.temporal.kind, stores.shape, stores["store"].unique().sort().to_list())
```

```text
panel (90, 3) ['entity_000001', 'entity_000002', 'entity_000003']
```

Entity keys are regenerated, never copied, like any identifier.

### Events

```python
gaps = rng.exponential(3600, 1500)          # about one event an hour
events = pl.DataFrame({
    "ts": pl.Series((np.cumsum(gaps) * 1e6).astype("int64")).cast(pl.Datetime("us")),
    "kind": rng.choice(["view", "click", "buy"], 1500, p=[0.7, 0.25, 0.05]),
})
fp_events = ectype.Profiler(temporal={"time_col": "ts"}).fit(events)
week = ectype.generate_temporal(fp_events, start="2030-01-01", end="2030-01-08",
                            count_policy="natural", seed=1)
print(fp_events.manifest.temporal.kind, week.height)
```

```text
events 158
```

With `count_policy="natural"` the number of events is sampled (here about 168 for a week at one
an hour); with `"fixed"` you set it with `n_rows`.

## Validate temporal behaviour

Temporal targets (autocorrelation, seasonal profile, spectrum, trend, interarrival times,
burstiness, transitions) are stored in the temporal section, not in the calibration and sealed
sets, because they only make sense for time-ordered output. The calibrator never adjusts
temporal models, so these targets are evaluation-only evidence.

```python
rep = ectype.validate_temporal(fp, future)
print(rep["n_passed"], "of", rep["n_targets"], "passed")
for r in rep["results"]:
    print(f"  {r['id']:<34} d={r['distance']:.3f} tol={r['tolerance']:.3f} {r['passed']}")
```

```text
4 of 4 passed
  temporal.acf:sales                 d=0.180 tol=1.054 True
  temporal.seasonal_profile:sales    d=0.004 tol=1.500 True
  temporal.spectrum:sales            d=0.395 tol=0.887 True
  temporal.trend:sales               d=0.033 tol=0.250 True
```

## Stated assumptions

Every temporal model records the assumptions it makes, and `validate_temporal` returns them with
the results. Read them before using generated periods for planning:

```python
for a in rep["assumptions"]:
    print("-", a)
print(fp_events.manifest.temporal.model_dump()["assumptions"])
```

```text
- new_period generation extrapolates the fitted linear trend of 'sales' beyond the training window (2022-01-01 .. 2023-12-31); this is a modeling assumption, not a verified forecast
- seasonal profiles (periods [7.0] steps of 1d) are assumed stable over time
- the AR residual process is assumed stationary; innovations are i.i.d. draws from the fitted marginal
['event arrivals follow a stationary poisson process in calendar-adjusted operational time', 'categorical marks follow first-order Markov chains within each sequence']
```

In short: a generated future period is a simulation under these assumptions, not a forecast.
Lagged associations in the output reflect what the model stored, not causal effects.

To change seasonal strength for a scenario, use `mutate(fp, seasonality_strength={"sales": 0.5})`
(see [Scenarios](09-scenarios-and-authoring.md#every-option)). For an explicit future-period
simulation that returns the assumptions with the data, see
[extrapolate](09-scenarios-and-authoring.md#extrapolate).

## The `timeseries` command

```python
fp.save("sales.dfp")
fp_events.save("events.dfp")
```

```bash
ectype timeseries sales.dfp -o sales-2024.parquet --start 2024-01-01 --periods 90 --freq 1d --seed 3
ectype timeseries events.dfp -o events-week.csv --start 2030-01-01 --end 2030-01-08 --count-policy natural --seed 1
```

```text
wrote 90 rows to …/sales-2024.parquet
wrote 158 rows to …/events-week.csv
```

The command prints the absolute output path (shortened here).

`--rows` sets a fixed row count and `--entities` the number of entities. Fit the temporal section
in Python; the `profile` command does not take a temporal option.

Next: [Multi-table](11-multi-table.md).
