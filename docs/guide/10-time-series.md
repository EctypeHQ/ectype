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
| `panel` | One regular series per entity (daily sales per store). | Hierarchical: a level per entity, a shared trend, season and level shifts, persistent noise, on a log or the column's own scale; one row per entity per period. |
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

## Suggested panels

A table with one row per station per day, or one row per contract action and many actions per
contract, is profiled as a table unless you ask for a temporal model. An ordinary fit looks for
that shape and **suggests** it, so that you know the temporal model is available. A
suggestion changes nothing: the fit and the generated rows are exactly what they are without
it, until you confirm it.

What confirming gives, and what it does not: the panel model generates time-ordered rows per
entity, one row per entity per period, each following on from the entity's previous row, and
on three public tables its output scored lower in membership tests than the table model's on
the same columns. Its output has only the entity, the time and the numeric value columns, and
its rows are easier to tell from real ones than the table model's (the measurements are in
[ADR-0020](../adr/0020-panel-suggestions.md), and again with this version's panel model in
[ADR-0026](../adr/0026-panel-robustness.md#public-panels)). It is for when you need sequences per entity;
see [Fit a temporal section](#fit-a-temporal-section) and
[Generate time-ordered output](#generate-time-ordered-output).

```python
r = np.random.default_rng(1)
rows = []
for s in range(40):
    level, e = r.normal(50, 10), 0.0
    for d in range(120):
        e = 0.8 * e + r.normal()
        rows.append((f"ST{s:03d}", dt.date(2023, 1, 1) + dt.timedelta(days=d),
                     ["north", "south", "east"][s % 3], level + 3 * e))
readings = pl.DataFrame(rows, schema=["station", "date", "region", "pm25"], orient="row")

fp_flat = ectype.Profiler(seed=1).fit(readings)
for s in fp_flat.temporal_suggestions:
    print(s.id, s.summary())
    print(s.option())
```

```text
t_0001 looks like a panel: time 'date', entity 'station' (40 entities, median 120 rows each), regular spacing, every 1d
{'time_col': 'date', 'entity_col': 'station'}
```

The evidence is stored with the suggestion (`s.entity_test`, `s.order_test`, `s.reasons`):

- **the key repeats**, with one row per entity per time step (a category repeated on many
  rows of the same day is not an entity);
- **the entity carries what time does not**: consecutive rows of a station are compared with
  rows whose station label was shuffled among rows close in time. A trend, a season, or a
  table sorted by date makes neighbouring rows alike whatever the key; the shuffle keeps all
  of that, so only what belongs to the station counts;
- **a row follows the previous one** of its entity, compared with the entity's rows in random
  order. With fewer than 30 entities, or with irregular timestamps, this is required;
- at least as many entities as the disclosure policy's `min_category_support`, because the
  panel model stores summaries over all entities.

Columns that are constant within each entity (the region here) are attributes of the entity,
not measurements over time; they are left out of the tests and of the panel model.

For time-ordered output per entity, fit again with the suggestion, then generate
time-ordered rows:

```python
fp_conf = ectype.Profiler(seed=1, temporal=fp_flat.temporal_suggestions[0]).fit(readings)
sim = ectype.generate_temporal(fp_conf, mode="resample", count_policy="natural", seed=3)
print(fp_conf.manifest.temporal.kind, sim.columns, sim["station"].n_unique())
```

```text
panel ['station', 'date', 'pm25'] 40
```

The output of `generate_temporal` has the entity, the time and the measured columns; the other
columns of the table (attributes, categories) are not part of the panel model. `Generator`
still generates the flat table from the same fingerprint.

To decline, do nothing; `Profiler(suggest_temporal=False)` (CLI `--no-temporal-suggestions`)
skips the search. On the command line the suggestion is printed after `profile` and by
`inspect`, and `--temporal` confirms it:

```python
readings.write_parquet("readings.parquet")
```

```bash
ectype profile readings.parquet -o readings.dfp --seed 1
ectype profile readings.parquet -o readings-panel.dfp --seed 1 --temporal time=date,entity=station
ectype timeseries readings-panel.dfp -o readings-30d.parquet --periods 30 --seed 3
```

```text
wrote readings.dfp
  name: dataset (give the fingerprint a name with --name readings)
  4800 rows x 4 columns, policy=standard, targets=16 calibration + 14 sealed
  joint model: chain_copula (effort="balanced", the default)
  1 suggested constraints (review with: ectype constraints readings.dfp --list)
  entity group: station -> (no looked-up attribute) (anchor: region)
  suggested (t_0001): looks like a panel: time 'date', entity 'station' (40 entities, median 120 rows each), regular spacing, every 1d (not applied)
    This table has one row per station per day. Ordinary generation (Generator.generate, `ectype generate`) draws rows independently and will produce duplicate and missing station-day pairs. To keep one row per station per day: in Python, fit with ectype.Profiler(temporal=fp.temporal_suggestions[0]) and generate with ectype.generate_temporal(fp); on the command line, ectype profile readings.parquet -o OUT.dfp --temporal time=date,entity=station, then ectype timeseries OUT.dfp -o OUT.parquet. The panel model keeps the grid and each station's course over time, models only the time, entity and numeric value columns, and its rows are easier to tell from real rows than ordinary generation's; run ectype validate on the output.
    For time-ordered output per entity, fit with ectype profile readings.parquet -o OUT.dfp --temporal time=date,entity=station (then generate with `ectype timeseries`). The table model is unchanged if you do nothing.
wrote readings-panel.dfp
  name: dataset (give the fingerprint a name with --name readings)
  ...
  temporal model: panel (time 'date', entity 'station'; generate with: ectype timeseries readings-panel.dfp -o OUT --periods N)
wrote 1200 rows to …/readings-30d.parquet
```

The profile report shows the suggestion in its *Structure* section. How the evidence is weighed
and the cases it is meant to refuse are in
[ADR-0020](../adr/0020-panel-suggestions.md).

## Fit a temporal section

Pass `temporal="auto"` to detect the shape, or a dict to name the columns yourself:

| Key | Meaning |
| --- | --- |
| `time_col` | The timestamp column. |
| `entity_col` | The entity key for panels and per-entity events. |
| `value_cols` | The columns to model over time (default: the modeled numeric and categorical columns). |
| `entity_trend` | Panels: `True` gives every entity a slope of its own (default `False`). |
| `volatility` | Panels: `"auto"` adds GARCH(1,1) volatility when it wins on fitted and held-out periods (default `"off"`). |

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

Output is deterministic for a seed, like cross-sectional generation (on one platform with the
same versions and thread count).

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

#### What panel output keeps

- **One row per entity per period**, never a duplicate pair. The ordinary row-level path
  (`Generator.generate`, `ectype generate`) draws rows independently, so on a table with one
  row per store per week it produces duplicate and missing store-week pairs; the profile
  output says so when it finds such a table, and `validate` reports the repeated pairs of
  row-level output as information.
- **The source's shape by default.** `generate_temporal(fp)` (or `ectype timeseries FP -o OUT`)
  with no window and no size re-simulates the fitted window at the fitted cadence, with as
  many new entities as the source and lifetimes drawn like the source's (complete entities,
  and late starters and early enders when there are at least as many of them as the policy's
  `min_category_support`). A stated window or size is taken as stated: `periods=N` simulates
  N periods after the history for every entity (`count_policy="fixed"`), and `n_rows` must
  be a multiple of the number of entities.
- **The columns' kind.** Whole-number columns come out as whole numbers in their stored type.
  A column that is never negative in the source is never negative in the output. A
  whole-number column with few values and one value on 95% of the rows (days open in a week)
  is a discrete state, drawn per row; its rarer values are kept when each has at least
  `min_category_support` rows and are otherwise pooled away (`policy="research"` keeps them).
  Bound rules (`col >= 0` and the like, confirmed or suggested and holding on every source
  row) are applied as in ordinary generation.

#### What the fit decides

For each value column the fit chooses a scale. A column with any negative value is modelled
on its own scale. A non-negative column is modelled on a log scale when its spread within an
entity grows with the entity's level and the log makes it more symmetric (the rule and the
measurements are in [ADR-0026](../adr/0026-panel-robustness.md)); entity levels and noise are
then multiplicative. Zeros in such a column are handled in one of two ways. Runs of zeros on
entities whose values are otherwise far from zero (a counter outage, a closure) are left out
of the fit. In a count with ordinary zeros (tickets per day), the log of the value plus one
is modelled. Partial periods are left out of the fit too: rows where a days-open column is
below its usual value and the measure is proportionally lower.

Each entity gets a level of its own. Levels are summarised over the entities with
precision weights, so an entity with a few periods cannot widen the stored spread. Entities
share the global trend, season and level shifts; `entity_trend=True` gives each entity a
slope of its own, with its drift bounded by what the source's entities show. The noise is a
persistent process whose variation within an entity and change from one period to the next
match the source's. Generated values are bounded by stored guards, so no seed produces values
far beyond what the source shows. `volatility="auto"` adds GARCH(1,1) volatility only when
it beats constant variance both on the fitted periods and on held-out periods.

`ectype profile` prints what was found, and so does the profile report under *Structure*:
the scale of each column and why, the entities with a short history (a count), outage
periods and partial periods (counts, never which entities), and whether seasonality was
found. A history shorter than three cycles of the natural period (52 weeks for weekly data)
is reported as "could not be assessed", not as "none".

#### Validate panel output

`validate` recognises panel output (a frame with exactly the panel's entity, time and value
columns, or `output="panel"`) and checks it against panel targets recorded at fit time:
between-entity spread, within-entity variation, period-to-period change, lag-1 correlation,
the largest values against the entity's level, the share outside the stored range, and state
shares. The structural checks (one row per entity and period, whole numbers, no values below
zero where the source has none) are absolute. See [Validating](06-validating.md#panel-output).

```python
rep = ectype.validate(fp_conf, ectype.generate_temporal(fp_conf, seed=2))
print(rep.passed, [r.metric for r in rep.sealed.results][:3])
```

```text
True ['panel.spread', 'panel.within', 'panel.step']
```

#### Two measures at one grain

When a second measure lives in another table at the same grain (transactions per store per
week next to traffic per store per week), join the two tables on the entity and the period,
fit the joined table with both value columns, generate, and select each table's columns back
out. Measured on a fabricated store panel: the output keeps one row per store per week, each
measure's level, spread and course, and the correlation of the two measures' levels and
period-to-period noise. It does not hold a bound on their ratio: about 1% of the generated
rows had a transactions-to-traffic ratio outside the range of the source's rows. Linked
tables are later roadmap work.

#### The fill, a second panel model

`temporal={"time_col": ..., "entity_col": ..., "model": "fill"}` (0.4) builds the grid of entities
and periods first and then draws each row from the table model, given the entity's attributes and
level, the season and the row before. Without `model`, the panel model above is fitted.

Take it when the entities differ in kind or the output needs every column:

- the output has the text columns and the entities' attributes; the panel model writes numbers only;
- entities of different seasons stay apart. In a fabricated panel of stores with a holiday peak
  and stores with a summer season, the panel model blends the two in about three stores of ten,
  the fill in none. It needs a column that tells the groups apart (any label);
- runs of zeros (closed weeks, outages) come out closer to the source.

It is not the default. On seven public panels it held 7 of the 15 conditions fixed before the
run ([ADR-0030](../adr/0030-panels-grid-then-fill.md)). Against the panel model, the step from one
period to the next, the autocorrelation at several lags and the levels of the entities were worse
on three to five of the seven, and a fit took 1.4 to 6.4 times as long. Fit both and compare them with
`validate` when the course over time matters most.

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

In short: a generated future period is a simulation under these assumptions, not a forecast. For
planning, use a forecast; the same week last year is a baseline to beat first.

A panel has one seasonal shape for all its entities (an entity may have a strength of its own).
Where groups of entities peak at different times of the year, the total keeps its season and
the single entities lose part of theirs; the `panel.season` check reports it.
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
in Python with `temporal=`, or with `ectype profile --temporal time=COL[,entity=COL]` (or
`--temporal auto`).

Next: [Multi-table](11-multi-table.md).
