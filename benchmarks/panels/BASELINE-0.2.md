# Panel benchmark: baseline of Ectype 0.2.0

Seven public business panels (one row per entity and period), three ways 0.2.0 can generate a
panel, three seeds each. The protocol was frozen and committed before the run:
`benchmarks/panels/PROTOCOL.md`, SHA-256
`814933415e51caeddd0d3e92f8df22726724e11dce31c9962449d542dfb2f7c6` (recorded in every result
line of `results-panelbench-0.2.jsonl`, with the hashes of the preparation, measure and run
code). All 84 result lines carry the same hashes. The tables below come from
`bench_report.py`, which applies the protocol's sections 6 and 7 and was written after the
protocol, without changing it.

Every score is shown next to the same score for **real holdout entities against the real
training entities** (*real holdout* rows): what a fresh draw of real entities gets. Several
panels are easy to tell apart even from themselves. A row classifier separates unseen real
facilities from the training ones at an AUC of 1.000 on ct-prison, 0.95 on ny-nursing and
ebrp-library and 0.79 to 0.86 on fdic-banks. So a score is judged by its excess over that
reference, not by its distance from 0.5.

## Summary

**Where 0.2.0 stands.** Neither path makes a panel that passes for real. The panel model
(and the engine's own suggestion, which picks the same model and columns on all seven tables)
keeps the shape of a panel: the grid is exact, lifetimes and gaps match, and persistence
within an entity is close on most tables. But its rows are easier to detect than real rows
on five of seven tables, and it breaks the rules that tie measures together. The table model
gives rows that look real one at a time and keeps the rules, but it has no panel. 58% to 64%
of its rows repeat an (entity, period) cell, it has no persistence within an entity, and on
the smallest table 96% of its periods are not possible months. Sequences are detectable
under every method: a detector on windows of consecutive periods scores a median of 0.44
(panel model) and 0.45 (table model) above the real-holdout reference.

**Best method overall: the panel model** (the suggestion is the same model): mean rank 1.84
against 2.31 for the table model over the headline measures (protocol section 7). Where each
path wins, by paired comparison over seeds (tables better / worse / unchanged, panel model
against table model):

| The panel model wins | The table model wins | Neither |
|---|---|---|
| grid 7/0/0, missing periods 7/0/0, lifetimes 6/0/1, autocorrelation 6/0/0, period-over-period change 6/0/1, between-entity share of variance 4/0/3, seasonality 3/1/3, row membership 3/0/4 | row realism (stricter detector) 0/5/2, rules 0/4/0 (4 tables with rules), outages 0/2/5, attributes kept (table model 100%, panel model 0%), fit time 0/7/0 (panel fit 1.5 to 3.8 times longer) | sequence-aware window detector 2/1/4 (both far above the reference), entity-summary detector 1/0/4, entity membership 0/0/7 (all within the permutation band) |

## Ranked gaps for a store-by-week kind of table

Such a table has several measures per entity and period, measures that must agree, closures
and outage weeks, and an application that needs exactly one row per cell. Ranked by how much
each gap would break that use:

1. **Measures that must agree do not agree in panel output.** Share of generated rows that
   break a rule holding on at least 99% of real rows (real: 0 to 0.1%): ct-prison
   total = accused + sentenced **99.4%**; ny-nursing available <= capacity **22.2%**;
   co-retail retailers <= returns **20.2%**; fdic-banks four balance-sheet rules **17.9%**
   (mean). The table model breaks them on 0% to 1.2%. Reproduced on a fabricated panel with
   an exact sum (27% broken).
2. **Sequences give the output away.** The window detector (8 consecutive weeks of one
   entity, folds grouped by entity) reaches 0.984 on the weekly ny-nursing panel against a
   real-holdout reference of 0.499. Across tables the panel model's window AUC is 0.78 to
   1.00 against references of 0.50 to 0.66. The table model is no better (0.84 to 1.00).
3. **Outages and zero runs disappear.** The panel model generates no runs of zeros. The share
   of entities with a run of at least three zero periods is off by **0.31** on ny-nursing
   and **0.31** on tx-beverage (real holdout: 0.03 and 0.02). This is documented behaviour
   ("generated panels have no outages"), and it is the commonest feature of a store panel.
4. **Structure inside a column is lost.** A block of empty cells by period (co-retail counts
   are empty before 2025) comes out filled. This drives the panel model's row AUC to
   **0.996** against a reference of 0.631. A capacity column that is constant within a
   facility comes out varying: ny-nursing ventilator beds have lag-1 autocorrelation **0.01**
   in the output against 0.95 in real data. Both are reproduced on fabricated panels (see
   *Engine findings*).
5. **The two paths split what a user needs.** The panel model drops every entity attribute
   (coverage 0%) and is detected on rows more often (stricter detector 0.98 to 1.00 on
   fdic-banks, ny-nursing and co-retail against references of 0.86, 0.95 and 0.63). The table
   model keeps attributes and row realism, but 58% to 64% of its rows repeat a cell. Its rows
   also sit closer to the training entities than fresh real rows do: on ct-prison the row
   membership AUC is **0.960** for the table model against 0.553 for the panel model.

## Engine findings (minimal fabricated reproductions)

Each was run on a fabricated panel with `Profiler(seed=1, temporal={...})` and
`generate_temporal(fp, mode="resample", count_policy="natural", seed=1)`, unless stated;
the script is `engine_findings_0.2.py` (fabricated data only, about 20 seconds):

- **A. An entity-constant value column varies within entities in panel output.** 60 entities
  by 120 months. `vent` is 0 on 54 entities and a fixed whole number on 6, with `beds` next
  to it. In the output, 62% of entities have more than one `vent` value. Likely cause: the
  discrete-state handling draws the state per row. Real effect: the ny-nursing autocorrelation
  above.
- **B. An exact identity between value columns is not kept** (total = a + b: broken on 27%
  of output rows). Tied value columns are known parked work (ADR-0026); recorded as a gap,
  not a defect.
- **C. A column empty for every entity before a fixed period has no empty cells in panel
  output** (source: 100% empty before the period; output: 0%). Nothing in the profile says
  so.
- **D. The table model generates off-cadence dates on a small monthly panel.** 10 entities by
  120 months: 97% of generated periods are not the 1st of a month. With 40 entities: 0%.
  Likely the minimum-support rule for exact values (each month has only 10 rows), but the
  output is a monthly table with impossible months, and the grid note does not mention it
  (ebrp-library: 96% impossible periods).

No method failed on any table or seed.

## What the benchmark cannot see

- One table at a time: no two tables at one grain (traffic in one table, transactions in
  another), no hierarchy (city totals, country and region), no period totals across
  entities, no tie across rows (eurostat's residence total was dropped in preparation).
- What the preparation dropped: the co-retail "Total" rows, flags and units other than
  nights in eurostat, outreach and digital columns in ebrp-library, most bed categories in
  ny-nursing, all history before 2019 (ct-prison) and 2023 (ny-nursing), and entities outside
  the 60,000-row samples of three tables.
- Forecasting (`mode="new_period"`), `entity_trend` and `volatility` options, scenario tools
  and other options: only the documented default shape was measured.
- Small panels give weak references: ebrp-library has 5 holdout branches and ct-prison 8
  holdout facilities, so the entity-summary detector is not scored there and the entity
  membership band is wide (half-width 0.36 and 0.28).
- Detectors are of two families: gradient-boosted trees on rows, and on windows or entity
  summaries. A detector that compares many entities at once, or a model fitted to forecast,
  might find more. Three seeds give a coarse noise estimate. The median seed standard
  deviation is 0.004 (row detector) and 0.007 (window detector), but up to 0.25 for the window
  detector on the 10-branch table.
- Times are for one desktop with 3 threads.

## Tables

`n/a`: not scored. The entity detector needs 20 entities a side. Autocorrelation needs pairs
of consecutive periods, and the table model has none on ebrp-library. Rules are scored only
where they hold on 99% of training rows. Values are means over seeds 0, 1 and 2. Detector
sample sizes per seed: rows = holdout rows (685 to 20,303); windows = holdout windows
(83 to 4,721).

### Row realism (AUC)

| Table | Method | row_lgbm | row_hgb | row_lgbm_all |
|---|---|---|---|---|
| co-retail | *real holdout* | 0.631 | 0.631 | 0.996 |
| co-retail | table | 0.505 | 0.504 | 0.505 |
| co-retail | panel | 0.996 | 0.996 | 0.996 |
| co-retail | suggestion | 0.996 | 0.996 | 0.996 |
| ct-prison | *real holdout* | 1.000 | 1.000 | 1.000 |
| ct-prison | table | 0.646 | 0.730 | 0.646 |
| ct-prison | panel | 0.998 | 1.000 | 0.998 |
| ct-prison | suggestion | 0.998 | 1.000 | 0.998 |
| ebrp-library | *real holdout* | 0.949 | 0.951 | 0.949 |
| ebrp-library | table | 0.565 | 0.546 | 0.565 |
| ebrp-library | panel | 0.845 | 0.848 | 0.845 |
| ebrp-library | suggestion | 0.845 | 0.848 | 0.845 |
| eurostat-nights | *real holdout* | 0.528 | 0.530 | 0.772 |
| eurostat-nights | table | 0.495 | 0.497 | 0.546 |
| eurostat-nights | panel | 0.557 | 0.561 | 0.557 |
| eurostat-nights | suggestion | 0.557 | 0.561 | 0.557 |
| fdic-banks | *real holdout* | 0.786 | 0.864 | 0.887 |
| fdic-banks | table | 0.712 | 0.775 | 0.731 |
| fdic-banks | panel | 0.999 | 1.000 | 0.999 |
| fdic-banks | suggestion | 0.999 | 1.000 | 0.999 |
| ny-nursing | *real holdout* | 0.948 | 0.951 | 0.995 |
| ny-nursing | table | 0.698 | 0.729 | 0.782 |
| ny-nursing | panel | 0.999 | 0.999 | 0.999 |
| ny-nursing | suggestion | 0.999 | 0.999 | 0.999 |
| tx-beverage | *real holdout* | 0.561 | 0.561 | 0.810 |
| tx-beverage | table | 0.516 | 0.512 | 0.596 |
| tx-beverage | panel | 0.965 | 0.975 | 0.965 |
| tx-beverage | suggestion | 0.965 | 0.975 | 0.965 |

### Sequence-aware detectors (AUC)

| Table | Method | window | entity |
|---|---|---|---|
| co-retail | *real holdout* | 0.509 | 0.487 |
| co-retail | table | 0.975 | 0.999 |
| co-retail | panel | 1.000 | 1.000 |
| co-retail | suggestion | 1.000 | 1.000 |
| ct-prison | *real holdout* | 0.582 | n/a |
| ct-prison | table | 0.844 | n/a |
| ct-prison | panel | 0.834 | n/a |
| ct-prison | suggestion | 0.834 | n/a |
| ebrp-library | *real holdout* | 0.662 | n/a |
| ebrp-library | table | 1.000 | n/a |
| ebrp-library | panel | 0.782 | n/a |
| ebrp-library | suggestion | 0.782 | n/a |
| eurostat-nights | *real holdout* | 0.504 | 0.517 |
| eurostat-nights | table | 0.977 | 1.000 |
| eurostat-nights | panel | 0.869 | 0.905 |
| eurostat-nights | suggestion | 0.869 | 0.905 |
| fdic-banks | *real holdout* | 0.495 | 0.503 |
| fdic-banks | table | 1.000 | 1.000 |
| fdic-banks | panel | 1.000 | 1.000 |
| fdic-banks | suggestion | 1.000 | 1.000 |
| ny-nursing | *real holdout* | 0.499 | 0.520 |
| ny-nursing | table | 0.950 | 0.998 |
| ny-nursing | panel | 0.984 | 0.999 |
| ny-nursing | suggestion | 0.984 | 0.999 |
| tx-beverage | *real holdout* | 0.517 | 0.509 |
| tx-beverage | table | 0.965 | 1.000 |
| tx-beverage | panel | 0.960 | 0.984 |
| tx-beverage | suggestion | 0.960 | 0.984 |

### Dynamics, spread, seasonality (distance to training)

| Table | Method | acf_lag1 | acf_lags | change_ks | change_size_logratio | icc | level_ks | season_rms |
|---|---|---|---|---|---|---|---|---|
| co-retail | *real holdout* | 0.107 | 0.087 | 0.024 | 0.047 | 0.004 | 0.087 | 0.059 |
| co-retail | table | 0.164 | 0.434 | 0.078 | 0.379 | 0.019 | 0.036 | 0.581 |
| co-retail | panel | 0.296 | 0.304 | 0.075 | 0.487 | 0.011 | 0.118 | 0.178 |
| co-retail | suggestion | 0.296 | 0.304 | 0.075 | 0.487 | 0.011 | 0.118 | 0.178 |
| ct-prison | *real holdout* | 0.001 | 0.003 | 0.050 | 0.347 | 0.030 | 0.384 | 0.002 |
| ct-prison | table | 0.159 | 0.157 | 0.293 | 2.309 | 0.011 | 0.149 | 0.013 |
| ct-prison | panel | 0.008 | 0.026 | 0.143 | 1.006 | 0.051 | 0.231 | 0.003 |
| ct-prison | suggestion | 0.008 | 0.026 | 0.143 | 1.006 | 0.051 | 0.231 | 0.003 |
| ebrp-library | *real holdout* | 0.069 | 0.119 | 0.051 | 0.134 | 0.317 | 0.533 | 0.095 |
| ebrp-library | table | n/a | n/a | 0.537 | 1.077 | 0.056 | 0.271 | 0.512 |
| ebrp-library | panel | 0.041 | 0.071 | 0.060 | 0.138 | 0.114 | 0.383 | 0.223 |
| ebrp-library | suggestion | 0.041 | 0.071 | 0.060 | 0.138 | 0.114 | 0.383 | 0.223 |
| eurostat-nights | *real holdout* | 0.006 | 0.015 | 0.021 | 0.095 | 0.031 | 0.074 | 0.058 |
| eurostat-nights | table | 0.404 | 0.282 | 0.133 | 0.891 | 0.098 | 0.047 | 0.077 |
| eurostat-nights | panel | 0.031 | 0.184 | 0.035 | 0.216 | 0.010 | 0.049 | 0.069 |
| eurostat-nights | suggestion | 0.031 | 0.184 | 0.035 | 0.216 | 0.010 | 0.049 | 0.069 |
| fdic-banks | *real holdout* | 0.021 | 0.025 | 0.015 | 0.023 | 0.017 | 0.047 | 0.010 |
| fdic-banks | table | 0.688 | 0.653 | 0.348 | 2.415 | 0.725 | 0.330 | 0.111 |
| fdic-banks | panel | 0.047 | 0.111 | 0.166 | 0.197 | 0.040 | 0.138 | 0.185 |
| fdic-banks | suggestion | 0.047 | 0.111 | 0.166 | 0.197 | 0.040 | 0.138 | 0.185 |
| ny-nursing | *real holdout* | 0.090 | 0.115 | 0.007 | 0.115 | 0.041 | 0.078 | 0.046 |
| ny-nursing | table | 0.640 | 0.501 | 0.103 | 1.408 | 0.274 | 0.217 | 0.119 |
| ny-nursing | panel | 0.331 | 0.262 | 0.054 | 0.312 | 0.067 | 0.477 | 0.037 |
| ny-nursing | suggestion | 0.331 | 0.262 | 0.054 | 0.312 | 0.067 | 0.477 | 0.037 |
| tx-beverage | *real holdout* | 0.013 | 0.050 | 0.011 | 0.021 | 0.015 | 0.051 | 0.036 |
| tx-beverage | table | 0.688 | 0.482 | 0.279 | 2.051 | 0.472 | 0.293 | 0.115 |
| tx-beverage | panel | 0.064 | 0.122 | 0.058 | 0.404 | 0.103 | 0.090 | 0.094 |
| tx-beverage | suggestion | 0.064 | 0.122 | 0.058 | 0.404 | 0.103 | 0.090 | 0.094 |

### Outages and lifetimes (distance to training)

| Table | Method | outage_entities | outage_rows | lifetime_ks | entry | exit | gap_share |
|---|---|---|---|---|---|---|---|
| co-retail | *real holdout* | 0.001 | 0.000 | 0.042 | 0.021 | 0.012 | 0.000 |
| co-retail | table | 0.001 | 0.000 | 0.297 | 0.296 | 0.255 | 0.392 |
| co-retail | panel | 0.001 | 0.000 | 0.076 | 0.108 | 0.023 | 0.065 |
| co-retail | suggestion | 0.001 | 0.000 | 0.076 | 0.108 | 0.023 | 0.065 |
| ct-prison | *real holdout* | 0.129 | 0.003 | 0.356 | 0.283 | 0.247 | 0.013 |
| ct-prison | table | 0.050 | 0.002 | 0.574 | 0.447 | 0.380 | 0.447 |
| ct-prison | panel | 0.133 | 0.066 | 0.400 | 0.333 | 0.400 | 0.001 |
| ct-prison | suggestion | 0.133 | 0.066 | 0.400 | 0.333 | 0.400 | 0.001 |
| ebrp-library | *real holdout* | 0.050 | 0.002 | 0.167 | 0.167 | 0.000 | 0.000 |
| ebrp-library | table | 0.050 | 0.002 | 0.967 | 0.933 | 1.000 | 0.943 |
| ebrp-library | panel | 0.050 | 0.002 | 0.033 | 0.033 | 0.000 | 0.000 |
| ebrp-library | suggestion | 0.050 | 0.002 | 0.033 | 0.033 | 0.000 | 0.000 |
| eurostat-nights | *real holdout* | 0.003 | 0.000 | 0.018 | 0.012 | 0.013 | 0.004 |
| eurostat-nights | table | 0.006 | 0.000 | 0.551 | 0.329 | 0.371 | 0.381 |
| eurostat-nights | panel | 0.006 | 0.000 | 0.048 | 0.005 | 0.004 | 0.000 |
| eurostat-nights | suggestion | 0.006 | 0.000 | 0.048 | 0.005 | 0.004 | 0.000 |
| fdic-banks | *real holdout* | 0.002 | 0.002 | 0.048 | 0.009 | 0.020 | 0.000 |
| fdic-banks | table | 0.005 | 0.005 | 0.306 | 0.363 | 0.132 | 0.414 |
| fdic-banks | panel | 0.005 | 0.005 | 0.025 | 0.006 | 0.014 | 0.000 |
| fdic-banks | suggestion | 0.005 | 0.005 | 0.025 | 0.006 | 0.014 | 0.000 |
| ny-nursing | *real holdout* | 0.026 | 0.019 | 0.062 | 0.021 | 0.050 | 0.014 |
| ny-nursing | table | 0.024 | 0.218 | 0.477 | 0.382 | 0.007 | 0.319 |
| ny-nursing | panel | 0.305 | 0.306 | 0.081 | 0.013 | 0.008 | 0.001 |
| ny-nursing | suggestion | 0.305 | 0.306 | 0.081 | 0.013 | 0.008 | 0.001 |
| tx-beverage | *real holdout* | 0.023 | 0.004 | 0.036 | 0.020 | 0.001 | 0.006 |
| tx-beverage | table | 0.267 | 0.083 | 0.480 | 0.118 | 0.001 | 0.457 |
| tx-beverage | panel | 0.308 | 0.088 | 0.119 | 0.019 | 0.001 | 0.001 |
| tx-beverage | suggestion | 0.308 | 0.088 | 0.119 | 0.019 | 0.001 | 0.001 |

### Grid (share of rows)

| Table | Method | dup_share | impossible_share |
|---|---|---|---|
| co-retail | *real holdout* | 0.0000 | 0.0000 |
| co-retail | table | 0.6282 | 0.0000 |
| co-retail | panel | 0.0000 | 0.0000 |
| co-retail | suggestion | 0.0000 | 0.0000 |
| ct-prison | *real holdout* | 0.0000 | 0.0000 |
| ct-prison | table | 0.6424 | 0.0050 |
| ct-prison | panel | 0.0000 | 0.0000 |
| ct-prison | suggestion | 0.0000 | 0.0000 |
| ebrp-library | *real holdout* | 0.0000 | 0.0000 |
| ebrp-library | table | 0.0374 | 0.9634 |
| ebrp-library | panel | 0.0000 | 0.0000 |
| ebrp-library | suggestion | 0.0000 | 0.0000 |
| eurostat-nights | *real holdout* | 0.0000 | 0.0000 |
| eurostat-nights | table | 0.6371 | 0.0000 |
| eurostat-nights | panel | 0.0000 | 0.0000 |
| eurostat-nights | suggestion | 0.0000 | 0.0000 |
| fdic-banks | *real holdout* | 0.0000 | 0.0000 |
| fdic-banks | table | 0.6063 | 0.0000 |
| fdic-banks | panel | 0.0000 | 0.0000 |
| fdic-banks | suggestion | 0.0000 | 0.0000 |
| ny-nursing | *real holdout* | 0.0000 | 0.0000 |
| ny-nursing | table | 0.6197 | 0.0000 |
| ny-nursing | panel | 0.0000 | 0.0000 |
| ny-nursing | suggestion | 0.0000 | 0.0000 |
| tx-beverage | *real holdout* | 0.0000 | 0.0000 |
| tx-beverage | table | 0.5774 | 0.0000 |
| tx-beverage | panel | 0.0000 | 0.0000 |
| tx-beverage | suggestion | 0.0000 | 0.0000 |

### Rules (excess over training) and broken values (share)

| Table | Method | rules | negative | nonwhole | outside |
|---|---|---|---|---|---|
| co-retail | *real holdout* | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| co-retail | table | 0.0000 | 0.0000 | 0.0000 | 0.0007 |
| co-retail | panel | 0.2022 | 0.0000 | 0.0000 | 0.0027 |
| co-retail | suggestion | 0.2022 | 0.0000 | 0.0000 | 0.0027 |
| ct-prison | *real holdout* | 0.0000 | 0.0000 | 0.0000 | 0.0373 |
| ct-prison | table | 0.0000 | 0.0000 | 0.0000 | 0.0013 |
| ct-prison | panel | 0.9945 | 0.0000 | 0.0000 | 0.0112 |
| ct-prison | suggestion | 0.9945 | 0.0000 | 0.0000 | 0.0112 |
| ebrp-library | *real holdout* | n/a | 0.0000 | 0.0000 | 0.1008 |
| ebrp-library | table | n/a | 0.0000 | 0.0000 | 0.0004 |
| ebrp-library | panel | n/a | 0.0000 | 0.0000 | 0.0206 |
| ebrp-library | suggestion | n/a | 0.0000 | 0.0000 | 0.0206 |
| eurostat-nights | *real holdout* | n/a | 0.0000 | 0.0000 | 0.0003 |
| eurostat-nights | table | n/a | 0.0000 | 0.0000 | 0.0002 |
| eurostat-nights | panel | n/a | 0.0000 | 0.0000 | 0.0015 |
| eurostat-nights | suggestion | n/a | 0.0000 | 0.0000 | 0.0015 |
| fdic-banks | *real holdout* | -0.0002 | 0.0000 | 0.0000 | 0.0001 |
| fdic-banks | table | 0.0004 | 0.0011 | 0.0000 | 0.0011 |
| fdic-banks | panel | 0.1786 | 0.0000 | 0.0000 | 0.0000 |
| fdic-banks | suggestion | 0.1786 | 0.0000 | 0.0000 | 0.0000 |
| ny-nursing | *real holdout* | -0.0006 | 0.0000 | 0.0000 | 0.0004 |
| ny-nursing | table | 0.0115 | 0.0000 | 0.0000 | 0.0000 |
| ny-nursing | panel | 0.2223 | 0.0000 | 0.0000 | 0.0000 |
| ny-nursing | suggestion | 0.2223 | 0.0000 | 0.0000 | 0.0000 |
| tx-beverage | *real holdout* | n/a | 0.0000 | 0.0000 | 0.0001 |
| tx-beverage | table | n/a | 0.0000 | 0.0000 | 0.0000 |
| tx-beverage | panel | n/a | 0.0000 | 0.0000 | 0.0000 |
| tx-beverage | suggestion | n/a | 0.0000 | 0.0000 | 0.0000 |

### Membership (AUC)

| Table | Method | entity_mia | row_mia |
|---|---|---|---|
| co-retail | table | 0.515 | 0.499 |
| co-retail | panel | 0.486 | 0.498 |
| co-retail | suggestion | 0.486 | 0.498 |
| ct-prison | table | 0.536 | 0.960 |
| ct-prison | panel | 0.464 | 0.553 |
| ct-prison | suggestion | 0.464 | 0.553 |
| ebrp-library | table | 0.693 | 0.778 |
| ebrp-library | panel | 0.693 | 0.626 |
| ebrp-library | suggestion | 0.693 | 0.626 |
| eurostat-nights | table | 0.486 | 0.496 |
| eurostat-nights | panel | 0.487 | 0.491 |
| eurostat-nights | suggestion | 0.487 | 0.491 |
| fdic-banks | table | 0.499 | 0.478 |
| fdic-banks | panel | 0.491 | 0.476 |
| fdic-banks | suggestion | 0.491 | 0.476 |
| ny-nursing | table | 0.485 | 0.554 |
| ny-nursing | panel | 0.481 | 0.478 |
| ny-nursing | suggestion | 0.481 | 0.478 |
| tx-beverage | table | 0.513 | 0.511 |
| tx-beverage | panel | 0.510 | 0.512 |
| tx-beverage | suggestion | 0.510 | 0.512 |

### Membership references

| Table | entity null half-width | row MIA CI (panel) |
|---|---|---|
| co-retail | 0.057 | 0.489 to 0.509 |
| ct-prison | 0.283 | 0.542 to 0.564 |
| ebrp-library | 0.360 | 0.601 to 0.650 |
| eurostat-nights | 0.057 | 0.481 to 0.501 |
| fdic-banks | 0.036 | 0.465 to 0.487 |
| ny-nursing | 0.070 | 0.466 to 0.489 |
| tx-beverage | 0.040 | 0.501 to 0.521 |

### Cost and coverage

| Table | Method | fit_s | generate_s | fingerprint_bytes | measure_coverage | attribute_coverage |
|---|---|---|---|---|---|---|
| co-retail | table | 5.1 | 0.5 | 131397.3 | 1.0 | 1.0 |
| co-retail | panel | 11.2 | 0.1 | 144874.7 | 1.0 | 0.0 |
| co-retail | suggestion | 11.5 | 0.1 | 144870.7 | 1.0 | 0.0 |
| ct-prison | table | 4.8 | 0.2 | 111339.7 | 1.0 | n/a |
| ct-prison | panel | 8.5 | 0.1 | 122923.3 | 1.0 | n/a |
| ct-prison | suggestion | 8.5 | 0.1 | 122921.0 | 1.0 | n/a |
| ebrp-library | table | 0.9 | 0.0 | 36190.0 | 1.0 | n/a |
| ebrp-library | panel | 1.4 | 0.0 | 43679.3 | 1.0 | n/a |
| ebrp-library | suggestion | 1.5 | 0.0 | 43674.3 | 1.0 | n/a |
| eurostat-nights | table | 2.5 | 0.3 | 80064.3 | 1.0 | 1.0 |
| eurostat-nights | panel | 3.8 | 0.0 | 84579.7 | 1.0 | 0.0 |
| eurostat-nights | suggestion | 3.6 | 0.0 | 84577.7 | 1.0 | 0.0 |
| fdic-banks | table | 39.5 | 2.6 | 429240.3 | 1.0 | 1.0 |
| fdic-banks | panel | 82.4 | 0.2 | 472790.7 | 1.0 | 0.0 |
| fdic-banks | suggestion | 84.6 | 0.3 | 472782.7 | 1.0 | 0.0 |
| ny-nursing | table | 7.2 | 0.5 | 140129.7 | 1.0 | 1.0 |
| ny-nursing | panel | 27.5 | 0.1 | 162822.3 | 1.0 | 0.0 |
| ny-nursing | suggestion | 31.8 | 0.1 | 162823.3 | 1.0 | 0.0 |
| tx-beverage | table | 5.3 | 0.7 | 158212.0 | 1.0 | 1.0 |
| tx-beverage | panel | 12.0 | 0.1 | 169317.3 | 1.0 | 0.0 |
| tx-beverage | suggestion | 12.1 | 0.1 | 169311.7 | 1.0 | 0.0 |

### Rules scored (hold on 99% of training rows in every seed)

- co-retail: retailers_le_returns
- ct-prison: total_is_sum
- ebrp-library: none
- eurostat-nights: none
- fdic-banks: deposits_le_assets, equity_le_assets, int_expense_le_int_income, loans_le_assets
- ny-nursing: adhc_available_le_slots, nh_available_le_beds, vent_available_le_beds
- tx-beverage: none

### Failures

none

### What the suggestion picked

- co-retail: {'time_col': 'period', 'entity_col': 'entity'}
- ct-prison: {'time_col': 'period', 'entity_col': 'entity'}
- ebrp-library: {'time_col': 'period', 'entity_col': 'entity'}
- eurostat-nights: {'time_col': 'period', 'entity_col': 'entity'}
- fdic-banks: {'time_col': 'period', 'entity_col': 'entity'}
- ny-nursing: {'time_col': 'period', 'entity_col': 'entity'}
- tx-beverage: {'time_col': 'period', 'entity_col': 'entity'}

### Paired comparisons (tables better / worse / unchanged)

| Measure | panel vs table | suggestion vs table | suggestion vs panel |
|---|---|---|---|
| row_lgbm | 0 / 5 / 2 | 0 / 5 / 2 | 0 / 0 / 7 |
| row_hgb | 0 / 5 / 2 | 0 / 5 / 2 | 0 / 0 / 7 |
| window | 2 / 1 / 4 | 2 / 1 / 4 | 0 / 0 / 7 |
| entity | 1 / 0 / 4 (2 n/a) | 1 / 0 / 4 (2 n/a) | 0 / 0 / 5 (2 n/a) |
| acf_lags | 6 / 0 / 0 (1 n/a) | 6 / 0 / 0 (1 n/a) | 0 / 0 / 7 |
| change_ks | 6 / 0 / 1 | 6 / 0 / 1 | 0 / 0 / 7 |
| icc | 4 / 0 / 3 | 4 / 0 / 3 | 0 / 0 / 7 |
| level_ks | 2 / 2 / 3 | 2 / 2 / 3 | 0 / 0 / 7 |
| season_rms | 3 / 1 / 3 | 3 / 1 / 3 | 0 / 0 / 7 |
| outage_entities | 0 / 2 / 5 | 0 / 2 / 5 | 0 / 0 / 7 |
| lifetime_ks | 6 / 0 / 1 | 6 / 0 / 1 | 0 / 0 / 7 |
| gap_share | 7 / 0 / 0 | 7 / 0 / 0 | 0 / 0 / 7 |
| grid | 7 / 0 / 0 | 7 / 0 / 0 | 0 / 0 / 7 |
| rules | 0 / 4 / 0 (3 n/a) | 0 / 4 / 0 (3 n/a) | 0 / 0 / 4 (3 n/a) |
| outside | 0 / 1 / 6 | 0 / 1 / 6 | 0 / 0 / 7 |
| entity_mia | 0 / 0 / 7 | 0 / 0 / 7 | 0 / 0 / 7 |
| row_mia | 3 / 0 / 4 | 3 / 0 / 4 | 0 / 0 / 7 |
| fit_s | 0 / 7 / 0 | 0 / 7 / 0 | 0 / 0 / 7 |

| Table | row_hgb: panel vs table | window: panel vs table |
|---|---|---|
| co-retail | worse | worse |
| ct-prison | same | same |
| ebrp-library | same | better |
| eurostat-nights | worse | better |
| fdic-banks | worse | same |
| ny-nursing | worse | same |
| tx-beverage | worse | same |

### Overall mean rank (1 best)

- panel: 1.84
- suggestion: 1.84
- table: 2.31

### Median over tables of the mean excess over the reference

| Measure | table | panel | suggestion |
|---|---|---|---|
| row_lgbm | 0.000 | 0.050 | 0.050 |
| row_hgb | 0.000 | 0.047 | 0.047 |
| window | 0.452 | 0.444 | 0.444 |
| entity | 0.491 | 0.479 | 0.479 |
| acf_lags | 0.366 | 0.086 | 0.086 |
| season_rms | 0.079 | 0.058 | 0.058 |
| level_ks | 0.000 | 0.031 | 0.031 |
| lifetime_ks | 0.415 | 0.030 | 0.030 |
| grid | 0.628 | 0.000 | 0.000 |

### Plain values (seed 0)

| Table | Measure | acf1 real/table/panel/sugg | icc real/table/panel/sugg | season strength real/table/panel/sugg |
|---|---|---|---|---|
| co-retail | numberOfRetailers | -0.26 / 0.05 / 0.17 / 0.17 | 0.99 / 0.98 / 0.98 / 0.98 | 0.49 / 0.02 / 0.21 / 0.21 |
| co-retail | numberOfReturns | -0.24 / -0.02 / 0.21 / 0.21 | 0.99 / 0.98 / 0.98 / 0.98 | 0.48 / 0.02 / 0.20 / 0.20 |
| co-retail | retailSales | 0.40 / 0.30 / 0.58 / 0.58 | 0.93 / 0.88 / 0.92 / 0.92 | 0.15 / 0.00 / 0.07 / 0.07 |
| ct-prison | accused | 1.00 / 0.84 / 0.99 / 0.99 | 0.93 / 0.91 / 0.96 / 0.96 | 0.00 / 0.00 / 0.00 / 0.00 |
| ct-prison | sentenced | 1.00 / 0.87 / 1.00 / 1.00 | 0.96 / 0.95 / 0.93 / 0.93 | 0.00 / 0.00 / 0.00 / 0.00 |
| ct-prison | total | 1.00 / 0.84 / 0.99 / 0.99 | 0.95 / 0.94 / 0.94 / 0.94 | 0.00 / 0.00 / 0.00 / 0.00 |
| ebrp-library | circulation | 0.93 / n/a / 0.94 / 0.94 | 0.60 / 0.59 / 0.69 / 0.69 | 0.03 / 0.18 / 0.01 / 0.01 |
| ebrp-library | gate_count | 0.85 / n/a / 0.93 / 0.93 | 0.32 / 0.54 / 0.29 / 0.29 | 0.02 / 0.33 / 0.00 / 0.00 |
| eurostat-nights | nights | 0.81 / 0.39 / 0.84 / 0.84 | 0.65 / 0.54 / 0.63 / 0.63 | 0.30 / 0.20 / 0.27 / 0.27 |
| fdic-banks | ASSET | 0.98 / -0.02 / 0.96 / 0.96 | 0.96 / 0.15 / 0.96 / 0.96 | 0.00 / 0.00 / 0.00 / 0.00 |
| fdic-banks | DEP | 0.97 / -0.02 / 0.96 / 0.96 | 0.96 / 0.15 / 0.97 / 0.97 | 0.00 / 0.00 / 0.00 / 0.00 |
| fdic-banks | EQ | 0.96 / -0.02 / 0.94 / 0.94 | 0.96 / 0.14 / 0.96 / 0.96 | 0.00 / 0.00 / 0.00 / 0.00 |
| fdic-banks | LNLSNET | 0.97 / -0.02 / 0.95 / 0.95 | 0.96 / 0.16 / 0.98 / 0.98 | 0.00 / 0.00 / 0.00 / 0.00 |
| fdic-banks | NETINC | 0.42 / -0.02 / 0.28 / 0.28 | 0.79 / 0.08 / 0.77 / 0.77 | 0.25 / 0.05 / 0.21 / 0.21 |
| fdic-banks | INTINC | 0.32 / -0.01 / 0.24 / 0.24 | 0.85 / 0.14 / 0.81 / 0.81 | 0.46 / 0.07 / 0.39 / 0.39 |
| fdic-banks | EINTEXP | 0.74 / 0.14 / 0.68 / 0.68 | 0.72 / 0.11 / 0.72 / 0.72 | 0.17 / 0.05 / 0.15 / 0.15 |
| fdic-banks | NONII | 0.33 / -0.03 / 0.28 / 0.28 | 0.88 / 0.11 / 0.86 / 0.86 | 0.37 / 0.05 / 0.33 / 0.33 |
| fdic-banks | NONIX | 0.14 / -0.03 / 0.09 / 0.09 | 0.87 / 0.15 / 0.84 / 0.84 | 0.59 / 0.07 / 0.49 / 0.49 |
| fdic-banks | NUMEMP | 0.95 / -0.03 / 0.92 / 0.92 | 0.98 / 0.16 / 0.98 / 0.98 | 0.00 / 0.00 / 0.00 / 0.00 |
| fdic-banks | ROA | 0.72 / -0.02 / 0.77 / 0.77 | 0.71 / 0.09 / 0.97 / 0.97 | 0.00 / 0.00 / 0.00 / 0.00 |
| ny-nursing | nh_beds | 0.84 / 0.00 / 0.97 / 0.97 | 1.00 / 0.93 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 / 0.00 |
| ny-nursing | nh_beds_available | 0.72 / 0.15 / 0.74 / 0.74 | 0.69 / 0.56 / 0.68 / 0.68 | 0.00 / 0.00 / 0.00 / 0.00 |
| ny-nursing | vent_beds | 0.95 / 1.00 / 0.01 / 0.01 | 0.98 / 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 / 0.00 |
| ny-nursing | vent_beds_available | 0.75 / 0.01 / 0.24 / 0.24 | 0.86 / 0.57 / 0.91 / 0.91 | 0.00 / 0.00 / 0.00 / 0.00 |
| ny-nursing | adhc_slots | 0.92 / 0.09 / 0.94 / 0.94 | 0.88 / 0.74 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 / 0.00 |
| ny-nursing | adhc_slots_available | 0.93 / 0.17 / 0.25 / 0.25 | 0.75 / 0.62 / 1.00 / 1.00 | 0.00 / 0.00 / 0.01 / 0.01 |
| tx-beverage | total_sales_receipts | 0.69 / 0.01 / 0.73 / 0.73 | 0.85 / 0.39 / 0.94 / 0.94 | 0.02 / 0.00 / 0.00 / 0.00 |
| tx-beverage | total_taxable_sales_receipts | 0.67 / 0.01 / 0.75 / 0.75 | 0.84 / 0.37 / 0.95 / 0.95 | 0.01 / 0.00 / 0.00 / 0.00 |

