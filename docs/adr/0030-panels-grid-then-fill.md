# ADR-0030: Panels built grid first, then filled from the table model

**Status:** Implemented as an option, `model="fill"` (0.4). **Judged on 2026-12-24: 7 of the 15
rows of rule 10.3 hold, so the 0.2 panel model stays the default** (last section). Accepted as a
design on 2026-11-28, with the changes of section 16, when it was not implemented. A design record with a feasibility prototype on fabricated
panels; nothing in the engine changes with it. The panel benchmark
(`benchmarks/panels/PROTOCOL.md`, version 1, sha256 `814933415e51...`) and its 0.2 baseline
(`benchmarks/panels/BASELINE-0.2.md`) are merged; this record states, before any grid-fill
number exists on a development panel, what the design must achieve against both 0.2 methods
to become the default panel path (section 10). It relies on ADR-0029 (support counted in
privacy units) and on the fixes of ADR-0031 (remainders below the minimum), which land first or
alongside.

## Context

**What 0.2 offers for a panel.** Two paths, measured by the benchmark on seven public business
panels (`BASELINE-0.2.md`; three seeds; every score next to the score of real holdout entities
against the real training entities):

- **The panel model** (ADR-0026): a dedicated model of the numeric value columns. Its rows are
  the cells of an alive mask, so the grid is exact by construction (duplicate and impossible
  cells 0 on all seven tables), and lifetimes, gaps and persistence within an entity are close
  on most tables. Its rows are easier to detect than real rows on five of seven tables (the
  stricter row detector: median 0.996 against a real-holdout median of 0.864), it breaks the
  rules that tie measures (ct-prison total = accused + sentenced on 99.4% of rows, ny-nursing
  22.2%, co-retail 20.2%, fdic-banks 17.9%), it drops every attribute (coverage 0%), it
  generates no outages (entities with a run of three zero periods off by 0.31 on ny-nursing
  and tx-beverage), and it loses structure inside a column (a block of empty cells comes out
  filled; a capacity constant within a facility comes out varying).
- **The table model** (`Generator`): rows that look real one at a time (row detector median
  0.546) and rules kept (excess 0 to 0.012), attributes kept, but no panel: 58% to 64% of rows
  repeat an (entity, period) cell, no persistence within an entity, and on the smallest table
  96% of periods are not possible months. Its rows also sit close to the training entities on
  one table (ct-prison row membership 0.960 against 0.553 for the panel model).
- **Sequences give both away**: the window detector (consecutive periods of one entity, folds
  grouped by entity) has a median of 0.960 (panel) and 0.975 (table) against a real-holdout
  median of 0.509.

**What the user of ADR-0026's report needed** (2026-11-27): exactly one row per store
per week, plausible totals per week, and traffic that agrees with transactions held in a second
table at the same grain; not an elaborate time-series model. Business panels and time series
of that shape are the use this design is for.

**The question** ADR-0026 left (*Proposed work*): (a) impose the grid on the table model, (b)
improve the dedicated model, or a middle way. Option (a) as ADR-0026 wrote it has no course
over time. This record takes (a) and gives the table model the course back through its inputs:
each row is drawn from the table model *given* the entity and its previous period.

## 0. The target, in the benchmark's words

**The table model's row realism and rule-keeping on the panel model's grid, with sequences and
outages judged by the window detector and the zero-run measures.**

The numbers to beat, copied from `BASELINE-0.2.md` (means over seeds 0 to 2, per table and
method; *real holdout* is the reference; the suggestion method equals the panel model on all
seven tables and is left out). The medians are over the seven tables of the copied values, a
count in brackets where a measure is not scored on all seven. Regenerate with
`python benchmarks/panels/gridfill_proto/baseline_extract.py`.

Copied from `benchmarks/panels/BASELINE-0.2.md` (protocol sha256 814933415e51...); means over seeds 0 to 2; membership has no real-holdout row (its reference is the permutation band of the report).

**Row realism and sequences (AUC)**

| Table | Method | row_hgb | row_lgbm_all | window | entity |
| --- | --- | --- | --- | --- | --- |
| co-retail | *real holdout* | 0.631 | 0.996 | 0.509 | 0.487 |
| co-retail | table | 0.504 | 0.505 | 0.975 | 0.999 |
| co-retail | panel | 0.996 | 0.996 | 1.000 | 1.000 |
| ct-prison | *real holdout* | 1.000 | 1.000 | 0.582 | n/a |
| ct-prison | table | 0.730 | 0.646 | 0.844 | n/a |
| ct-prison | panel | 1.000 | 0.998 | 0.834 | n/a |
| ebrp-library | *real holdout* | 0.951 | 0.949 | 0.662 | n/a |
| ebrp-library | table | 0.546 | 0.565 | 1.000 | n/a |
| ebrp-library | panel | 0.848 | 0.845 | 0.782 | n/a |
| eurostat-nights | *real holdout* | 0.530 | 0.772 | 0.504 | 0.517 |
| eurostat-nights | table | 0.497 | 0.546 | 0.977 | 1.000 |
| eurostat-nights | panel | 0.561 | 0.557 | 0.869 | 0.905 |
| fdic-banks | *real holdout* | 0.864 | 0.887 | 0.495 | 0.503 |
| fdic-banks | table | 0.775 | 0.731 | 1.000 | 1.000 |
| fdic-banks | panel | 1.000 | 0.999 | 1.000 | 1.000 |
| ny-nursing | *real holdout* | 0.951 | 0.995 | 0.499 | 0.520 |
| ny-nursing | table | 0.729 | 0.782 | 0.950 | 0.998 |
| ny-nursing | panel | 0.999 | 0.999 | 0.984 | 0.999 |
| tx-beverage | *real holdout* | 0.561 | 0.810 | 0.517 | 0.509 |
| tx-beverage | table | 0.512 | 0.596 | 0.965 | 1.000 |
| tx-beverage | panel | 0.975 | 0.965 | 0.960 | 0.984 |
| **median** | *real holdout* | 0.864 | 0.949 | 0.509 | 0.509 (5) |
| **median** | table | 0.546 | 0.596 | 0.975 | 1.000 (5) |
| **median** | panel | 0.996 | 0.996 | 0.960 | 0.999 (5) |

**Grid, rules and broken values (share of rows; rules: excess over training)**

| Table | Method | dup_share | impossible_share | rules | negative | nonwhole | outside |
| --- | --- | --- | --- | --- | --- | --- | --- |
| co-retail | *real holdout* | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| co-retail | table | 0.6282 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0007 |
| co-retail | panel | 0.0000 | 0.0000 | 0.2022 | 0.0000 | 0.0000 | 0.0027 |
| ct-prison | *real holdout* | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0373 |
| ct-prison | table | 0.6424 | 0.0050 | 0.0000 | 0.0000 | 0.0000 | 0.0013 |
| ct-prison | panel | 0.0000 | 0.0000 | 0.9945 | 0.0000 | 0.0000 | 0.0112 |
| ebrp-library | *real holdout* | 0.0000 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.1008 |
| ebrp-library | table | 0.0374 | 0.9634 | n/a | 0.0000 | 0.0000 | 0.0004 |
| ebrp-library | panel | 0.0000 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.0206 |
| eurostat-nights | *real holdout* | 0.0000 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.0003 |
| eurostat-nights | table | 0.6371 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.0002 |
| eurostat-nights | panel | 0.0000 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.0015 |
| fdic-banks | *real holdout* | 0.0000 | 0.0000 | -0.0002 | 0.0000 | 0.0000 | 0.0001 |
| fdic-banks | table | 0.6063 | 0.0000 | 0.0004 | 0.0011 | 0.0000 | 0.0011 |
| fdic-banks | panel | 0.0000 | 0.0000 | 0.1786 | 0.0000 | 0.0000 | 0.0000 |
| ny-nursing | *real holdout* | 0.0000 | 0.0000 | -0.0006 | 0.0000 | 0.0000 | 0.0004 |
| ny-nursing | table | 0.6197 | 0.0000 | 0.0115 | 0.0000 | 0.0000 | 0.0000 |
| ny-nursing | panel | 0.0000 | 0.0000 | 0.2223 | 0.0000 | 0.0000 | 0.0000 |
| tx-beverage | *real holdout* | 0.0000 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.0001 |
| tx-beverage | table | 0.5774 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.0000 |
| tx-beverage | panel | 0.0000 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.0000 |
| **median** | *real holdout* | 0.0000 | 0.0000 | -0.0001 (4) | 0.0000 | 0.0000 | 0.0003 |
| **median** | table | 0.6197 | 0.0000 | 0.0002 (4) | 0.0000 | 0.0000 | 0.0004 |
| **median** | panel | 0.0000 | 0.0000 | 0.2122 (4) | 0.0000 | 0.0000 | 0.0015 |

**Dynamics, spread, seasonality (distance to training)**

| Table | Method | acf_lags | change_ks | icc | level_ks | season_rms |
| --- | --- | --- | --- | --- | --- | --- |
| co-retail | *real holdout* | 0.087 | 0.024 | 0.004 | 0.087 | 0.059 |
| co-retail | table | 0.434 | 0.078 | 0.019 | 0.036 | 0.581 |
| co-retail | panel | 0.304 | 0.075 | 0.011 | 0.118 | 0.178 |
| ct-prison | *real holdout* | 0.003 | 0.050 | 0.030 | 0.384 | 0.002 |
| ct-prison | table | 0.157 | 0.293 | 0.011 | 0.149 | 0.013 |
| ct-prison | panel | 0.026 | 0.143 | 0.051 | 0.231 | 0.003 |
| ebrp-library | *real holdout* | 0.119 | 0.051 | 0.317 | 0.533 | 0.095 |
| ebrp-library | table | n/a | 0.537 | 0.056 | 0.271 | 0.512 |
| ebrp-library | panel | 0.071 | 0.060 | 0.114 | 0.383 | 0.223 |
| eurostat-nights | *real holdout* | 0.015 | 0.021 | 0.031 | 0.074 | 0.058 |
| eurostat-nights | table | 0.282 | 0.133 | 0.098 | 0.047 | 0.077 |
| eurostat-nights | panel | 0.184 | 0.035 | 0.010 | 0.049 | 0.069 |
| fdic-banks | *real holdout* | 0.025 | 0.015 | 0.017 | 0.047 | 0.010 |
| fdic-banks | table | 0.653 | 0.348 | 0.725 | 0.330 | 0.111 |
| fdic-banks | panel | 0.111 | 0.166 | 0.040 | 0.138 | 0.185 |
| ny-nursing | *real holdout* | 0.115 | 0.007 | 0.041 | 0.078 | 0.046 |
| ny-nursing | table | 0.501 | 0.103 | 0.274 | 0.217 | 0.119 |
| ny-nursing | panel | 0.262 | 0.054 | 0.067 | 0.477 | 0.037 |
| tx-beverage | *real holdout* | 0.050 | 0.011 | 0.015 | 0.051 | 0.036 |
| tx-beverage | table | 0.482 | 0.279 | 0.472 | 0.293 | 0.115 |
| tx-beverage | panel | 0.122 | 0.058 | 0.103 | 0.090 | 0.094 |
| **median** | *real holdout* | 0.050 | 0.021 | 0.030 | 0.078 | 0.046 |
| **median** | table | 0.458 (6) | 0.279 | 0.098 | 0.217 | 0.115 |
| **median** | panel | 0.122 | 0.060 | 0.051 | 0.138 | 0.094 |

**Outages and lifetimes (distance to training)**

| Table | Method | outage_entities | outage_rows | lifetime_ks | gap_share |
| --- | --- | --- | --- | --- | --- |
| co-retail | *real holdout* | 0.001 | 0.000 | 0.042 | 0.000 |
| co-retail | table | 0.001 | 0.000 | 0.297 | 0.392 |
| co-retail | panel | 0.001 | 0.000 | 0.076 | 0.065 |
| ct-prison | *real holdout* | 0.129 | 0.003 | 0.356 | 0.013 |
| ct-prison | table | 0.050 | 0.002 | 0.574 | 0.447 |
| ct-prison | panel | 0.133 | 0.066 | 0.400 | 0.001 |
| ebrp-library | *real holdout* | 0.050 | 0.002 | 0.167 | 0.000 |
| ebrp-library | table | 0.050 | 0.002 | 0.967 | 0.943 |
| ebrp-library | panel | 0.050 | 0.002 | 0.033 | 0.000 |
| eurostat-nights | *real holdout* | 0.003 | 0.000 | 0.018 | 0.004 |
| eurostat-nights | table | 0.006 | 0.000 | 0.551 | 0.381 |
| eurostat-nights | panel | 0.006 | 0.000 | 0.048 | 0.000 |
| fdic-banks | *real holdout* | 0.002 | 0.002 | 0.048 | 0.000 |
| fdic-banks | table | 0.005 | 0.005 | 0.306 | 0.414 |
| fdic-banks | panel | 0.005 | 0.005 | 0.025 | 0.000 |
| ny-nursing | *real holdout* | 0.026 | 0.019 | 0.062 | 0.014 |
| ny-nursing | table | 0.024 | 0.218 | 0.477 | 0.319 |
| ny-nursing | panel | 0.305 | 0.306 | 0.081 | 0.001 |
| tx-beverage | *real holdout* | 0.023 | 0.004 | 0.036 | 0.006 |
| tx-beverage | table | 0.267 | 0.083 | 0.480 | 0.457 |
| tx-beverage | panel | 0.308 | 0.088 | 0.119 | 0.001 |
| **median** | *real holdout* | 0.023 | 0.002 | 0.048 | 0.004 |
| **median** | table | 0.024 | 0.002 | 0.480 | 0.414 |
| **median** | panel | 0.050 | 0.005 | 0.076 | 0.001 |

**Membership (AUC), cost (seconds), attribute coverage**

| Table | Method | entity_mia | row_mia | fit_s | generate_s | attribute_coverage |
| --- | --- | --- | --- | --- | --- | --- |
| co-retail | table | 0.515 | 0.499 | 5.1 | 0.5 | 1.0 |
| co-retail | panel | 0.486 | 0.498 | 11.2 | 0.1 | 0.0 |
| ct-prison | table | 0.536 | 0.960 | 4.8 | 0.2 | n/a |
| ct-prison | panel | 0.464 | 0.553 | 8.5 | 0.1 | n/a |
| ebrp-library | table | 0.693 | 0.778 | 0.9 | 0.0 | n/a |
| ebrp-library | panel | 0.693 | 0.626 | 1.4 | 0.0 | n/a |
| eurostat-nights | table | 0.486 | 0.496 | 2.5 | 0.3 | 1.0 |
| eurostat-nights | panel | 0.487 | 0.491 | 3.8 | 0.0 | 0.0 |
| fdic-banks | table | 0.499 | 0.478 | 39.5 | 2.6 | 1.0 |
| fdic-banks | panel | 0.491 | 0.476 | 82.4 | 0.2 | 0.0 |
| ny-nursing | table | 0.485 | 0.554 | 7.2 | 0.5 | 1.0 |
| ny-nursing | panel | 0.481 | 0.478 | 27.5 | 0.1 | 0.0 |
| tx-beverage | table | 0.513 | 0.511 | 5.3 | 0.7 | 1.0 |
| tx-beverage | panel | 0.510 | 0.512 | 12.0 | 0.1 | 0.0 |
| **median** | table | 0.513 | 0.511 | 5.100 | 0.500 | 1.000 (5) |
| **median** | panel | 0.487 | 0.498 | 11.2 | 0.100 | 0.000 (5) |

The report's own median over tables of the mean **excess** over the reference (the quantity
the protocol's rule compares), copied:

| Measure | table | panel |
| --- | --- | --- |
| row_lgbm | 0.000 | 0.050 |
| row_hgb | 0.000 | 0.047 |
| window | 0.452 | 0.444 |
| entity | 0.491 | 0.479 |
| acf_lags | 0.366 | 0.086 |
| season_rms | 0.079 | 0.058 |
| level_ks | 0.000 | 0.031 |
| lifetime_ks | 0.415 | 0.030 |
| grid | 0.628 | 0.000 |

## Decision

1. **The skeleton is constructed, never sampled.** Entities (as many as the source by
   default, fresh keys), each with a lifetime and gaps drawn exactly as the 0.2 panel section
   draws them, periods on the fitted cadence. One row per (entity, period) by construction; no
   period outside the calendar (finding D of the baseline is gone on this path by
   construction).
2. **An entity table, one row per entity, fitted with the ordinary table model.** Its columns:
   the entity's attributes, including every value column constant within each entity (finding
   A: drawn once per entity, never per row), and per numeric series column its level,
   **shrunk** by the sampling variance of an entity mean of persistent values before the fit
   (ADR-0026's correction, as an input; section 7.5). New entities are drawn from it.
3. **A fill model: the ordinary table model fitted on a row frame** whose first columns in the
   chain are conditioning columns: the **season position** of the cadence (not the position in
   the window, section 7.3), the entity's attributes and levels, a **start flag**, and **lag 1
   of every value column** (the level at a start, section 7.2). The row's own columns follow,
   all of them, numeric and categorical.
4. **Numeric series columns are filled relative to the entity's level** (y / level for a
   column without negative values, y - level otherwise; the lag likewise), and multiplied
   back. Raw fills ran away on the fabricated panels; the relative fill did not (section 7.4).
   Discrete states, attributes and categorical columns are not made relative.
5. **Structure is planned on the raw columns, before the relative fill.** Sums, ratios,
   orderings, copies and computed columns between row columns are found on the source's own
   values; a column that a structural step computes is not filled but computed after the
   back-transform; only free columns are filled relative (finding B, section 7.6). The
   prototype does not do this yet and breaks the identity of finding B (section 8.7).
6. **Conditioning columns are inputs.** No structural step may compute one; they may be the
   base of one (section 7.1).
7. **A column empty for a block of periods keeps its block**: a *column window* in the skeleton
   (the first and last period with a value, stored when at least `m` entities are alive on each
   side of it) for a block shared by all entities, and a coarse period position (the year of
   the window) as one more conditioning column for blocks that move with time (finding C,
   section 7.7).
8. **Generation is sequential over periods and vectorised over entities**, through a
   conditional draw of the chain copula given a prefix of its order (section 3), which stores
   nothing new.
9. **The fill is not offered before ADR-0029's entity-counted support is in place**: on
   `retail` 43% to 49% of a raw fill's leaves and 20% of the relative fill's are backed by
   fewer than 10 distinct stores, some by one (section 8.6).
10. **The 0.2 panel model stays, selectable, and stays the default** until the rule of section
   10 says otherwise; switching the default is a release decision, taken separately.

## 1. The fit, step by step

On a long panel `df` with an entity column, a time column, value columns and attribute columns
(`temporal={"time_col", "entity_col", "value_cols", "model": "fill"}`):

| step | what | module (implementation) |
| --- | --- | --- |
| 1 | cadence, window, entity codes, the (entity, period) grid; refuse a time column not aligned to the cadence | `temporal/skeleton.py` (the grid part of `PanelModel.fit`, moved unchanged) |
| 2 | lifetimes (`panel_parts.lifetime_summary`), gap rate, column windows | `temporal/skeleton.py` |
| 3 | attributes: value columns constant within every entity (`pipeline._constant_within`) join the declared attributes | `temporal/pipeline.py` |
| 4 | the plan of the row columns on the raw values: the table model's structure detection (sums, ratios, orderings, copies, functions) on the row columns alone; computed columns are marked | `profiler.py` (an internal entry point that plans a frame), `profiling/*` |
| 5 | the entity table: one row per entity with at least 3 periods, attributes and `lvl_<c>` (entity mean, shrunk) per free numeric series column | `temporal/fill.py` |
| 6 | fit the table model on the entity table (`Profiler(policy, seed, suggest_temporal=False)` on that frame); stored as the *entity component* | `profiler.py` (an internal entry point that fits a frame and returns the model block) |
| 7 | the row frame: one row per source row; season columns and the year of the window; attributes and levels joined on the entity; `cal_start`; the free numeric series as ratios to (differences from) the level; `lag_<c>` per value column (the level, or 1 / 0 on the relative scale, where the previous period is missing or empty) | `temporal/fill.py` |
| 8 | fit the table model on the row frame with `joint="chain_copula"`, `first=` the conditioning columns and their indicators, the conditioning columns passed to every detector as excluded targets, the plan of step 4 for the row columns; the conditioning columns' own trees are stumps (the fill never draws them); stored as the *fill component* | `profiler.py` (`conditioning=`), `models/chain.py`, `profiling/functional.py`, `structure.py`, `sums.py`, `ratios.py`, `copies.py` (each takes `exclude` or `not_targets` already) |
| 9 | check that every conditioning column is a latent column of the chain and that they are exactly the first columns of its order (`ChainCopula.prefix_of`); refuse otherwise | `models/chain.py` |
| 10 | panel targets (section 6), the description, the section | `validation/panel.py`, `temporal/panel.py` (`describe_panel`) |

The flat model of the fingerprint is fitted as today, so `Generator` keeps working on a panel
fingerprint. A fill fit makes three table-model fits: the flat one, the entity table (one row
per entity) and the fill (the source's rows, a few more columns).

## 2. Generation, step by step

`generate_temporal(fp, request, seed)` on a section of format 3:

1. The request as today (`pipeline.default_request`: the source's shape when no window or size
   is given; `periods=N` simulates N periods after the window; `n_entities`).
2. The skeleton: lifetimes and gaps for every entity slot, from their own streams (as 0.2);
   column windows.
3. The entities: `n_entities` rows from the entity component.
4. For each period `k` in order, for the entities alive in it:
   - conditioning values: the season position and the year of period `k` (constructed; the
     season repeats beyond the window, the year is held at its last value there), the entity's
     attributes and levels, `cal_start`, `lag_<c>` (its value at `k - 1`, or the start value);
   - encode them (`MixedEncoder.encode_columns`), draw the rest of the chain given them
     (`ChainCopula.sample_given`), decode through the fill component's encoder, redraw the rows
     a hard rule rejects (at most `REDRAW_ROUNDS`; the rest counted in `last_generation`).
5. Back-transform the relative columns (times or plus the level), compute the columns the plan
   computes, round whole-number columns, clip to the stored range and the hard bounds
   (`panel_parts.hard_bounds`), blank the cells outside a column window, apply the bound rules
   (`pipeline.enforce_rules`, as 0.2). One row per alive cell, fresh keys, attributes from the
   entity.

## 3. Conditional sampling in the chain copula

`ChainCopula.sample(n, rng)` creates a `_State` and calls `_draw` for every column in `order`.
A draw *given the values of a prefix of that order* needs nothing new from the fit:

```python
def sample_given(self, prefix: Sequence[str], z_prefix: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
    """Latent rows whose columns `prefix` are `z_prefix` (rows x len(prefix)) and whose
    other columns are drawn from the chain given them. `prefix` must be exactly the first
    len(prefix) columns of `order` (in any order); raises otherwise."""
```

- The prefix columns are put into the state as `_encode` puts training rows there (atom,
  predictor bin, de-jittered score, missingness from the indicator, the parent's interval
  row), then `_draw` runs for `order[k:]` exactly as in `sample`.
- **It stores nothing.** The spec, the arrays and the content hash of a chain are unchanged;
  `fit(..., first=...)` already places columns first (ADR-0017 uses it for coordinate pairs).
- **Its test is an identity.** With the prefix taken from `sample(n, rng)` and the stream
  consumed as `sample` consumes it, `sample_given` returns `sample`'s rows bit for bit. The
  prototype checked it on its fits (`condchain.check_equivalence`: largest difference 0.0).
- The tilt and the re-standardisation grid were fitted on unconditional draws; conditional
  draws use them unchanged, which is what the identity says is right.
- Encoding the prefix needs a public `MixedEncoder.encode_columns(df, names, rng)` (the
  per-column codecs and the missingness jitter of `encode`, for a subset). A conditioning
  column encoded conditionally on a parent that is not itself conditioning is refused at fit.
- Other joint models have no conditional form here. The fill is fitted with
  `joint="chain_copula"` whatever `effort` says; asking for another joint for the fill is an
  error that says so.

Size: about 40 lines in `models/chain.py`, 30 in `models/encoding.py`, and tests.

## 4. Reproducibility (release promise 3)

Same fingerprint, same seed, same request: same rows, serial or parallel.

- Streams are keyed by role and period: `stream(seed, "panel", "fill", "lifetimes")`,
  `... "entities"`, `... "gaps"`, and per period `k` and **entity block** `b`
  (`stream(seed, "panel", "fill", k, b, "joint" | "encode" | "decode")`). A block is a fixed
  range of entity slots (`FILL_BLOCK` entities, a constant of the section format, as
  `chunk_size` is for rows), so the rows of a block never depend on how many blocks there are
  or which worker draws them.
- Periods are sequential (period `k` needs `k - 1`); within a period the blocks are independent
  given their conditioning columns and can run in parallel; a parallel run joins each period's
  blocks in block order: byte-identical to a serial run (a test compares the two).
- An addition that couples entities within a period (the period shock, section 9) is drawn
  from its own per-period stream before the blocks, so the rule above still holds.
- The prototype uses one stream per period for all entities: deterministic, not block-parallel.

## 5. What is stored, and the privacy table

Nothing is stored per entity. The entity summaries (levels, shrunk or not) and the lags are
inputs of the fits, never stored; generated entities get fresh keys. Everything new is in the
panel section. `m` = `min_category_support` (10 under `standard`, 20 under `strict`, 1 under
`research`); "entities" means distinct privacy units as ADR-0029 counts them, with the panel's
entity as the unit.

| stored | summarises | rule |
| --- | --- | --- |
| cadence, window, `n_steps`, `n_entities`, time dtype | the grid | as 0.2: names, a count, the window's two dates |
| `lifetimes` shares, start and length quantiles; `gap_rate` | entities starting late, ending early; missing periods inside lifetimes | as 0.2 (ADR-0026): a share with `m` entities, quantiles with `3m`, the gap rate with `m` missing periods; the fill keeps the gap rate only when those periods come from `m` distinct entities (the threshold review of the fill, 2026-11-28: one entity can hold `m` missing periods) |
| column windows (first and last period with a value, per column) | the block of empty periods of a column shared by all entities | a bound is the date by which `m` entities have a value in the column (the `m`-th earliest first value; the `m`-th latest last value at the other end), so fewer than `m` entities never decide where it lies (ruling of 2026-11-28); stored only when at least `m` entities are alive before and after it, else none (the fill's missingness model takes the column as it is); a date of the dataset's calendar |
| entity component: marginals, encoder intervals, chain trees, leaves, cells, blocks, lines; structure on the entity table (a function of a level, a group) | the entities' attributes and levels, and their dependence | the table model's rules on a frame of one row per entity: every stored quantile, category, clip bound, leaf and cell is backed by `m` rows, which are `m` entities. Below `m / 0.1` entities (100 under `standard`) a column's grid is replaced by a mean and a standard deviation (`disclosure.needs_coarse_summary`) |
| fill component: marginals of every row-frame column (season, year, attributes, levels, start flag, lags, the row's columns on their relative scale) | all rows | the table model's rules, **counted in entities** (ADR-0029): a stored quantile interval, a category, a clip bound has `m` distinct entities behind it |
| fill component: chain trees, leaves, cells, density blocks, local lines, linear base | the rows' dependence on the conditioning columns, the entity's previous period included | **every leaf, cell and block backed by `m` distinct entities** (ADR-0029), a local line only where the rows its trimmed fit keeps come from `m` entities and no `m - 1` of them hold the majority of those rows (section 8.6), and no remainder below the minimum rounded up to it (ADR-0031), so no stored conditional distribution describes one entity's course; the conditioning columns' own trees are stumps; the base is a regression over all rows; the tilt and grid are model-derived (seeded draws) |
| fill component: structure among row columns (bounds, orderings, sums, ratios, copies, functions) | the rows | the table model's rules, counted in entities (a clip bound with `m` entities beyond; a function's breakpoints and a copy's differing rows likewise) |
| `panel_targets` (section 6) | entity statistics over entities with 3+ periods; shares over rows | as 0.2: only with `m` entities; values and sds coarsened |
| `description`, suggestion `grid` | the above | words and the stored counts; "fewer than m" below the support |

*Column windows and ranges (rulings of 2026-11-28 on the threshold review).* A window's
bound is the `m`-th extreme of the entities' first (last) values in the column: what fewer
than `m` earlier entities hold before it is blanked at generation (a local form of the
`m`-th extremes of ADR-0031's rule for stored bounds, to be replaced by its helper when that
is in `integ-0.4`). The cost on a staggered roll-out (a column that starts for a few
entities first): the output has no value of the column before the `m`-th entity's start,
where the source has the few early ones; under `research` the earliest value decides. The
fill also conditions on each column's window (`win_<c>`, 1 inside the stored window, 0
outside; constructed from the stored window like the season, never sampled): without it
the empty rows outside the window taught the fill that the column is missing inside it
too, and an entity drawn empty at the window's first period stayed empty (finding C: 10 of
60 entities on seed 0, written as NaN, which the test of finding C, checking nulls, did not
see; a missing cell is now null). The range the fill clips to is the fingerprint's own
column bounds, read from its column schemas when the section is read
(`fill.fill_ranges`); the section stores no copy.

Not stored, by construction: the season and year columns (built from the cadence), any
entity's level, start, lifetime or course.

*Implementation (step 4, ruling of 2026-11-28).* A level, or a continuous attribute, is one
value per entity, and its distribution is stored once, in the entity component, where the
entity is the row. The fill is given it as its normal score under the entity component's
marginal (`Profiler._fit(scores=...)`): the fill component's marginal of such a column is
the data-free standard normal and no bound of it is stored. (On the row frame a level is a
block of identical rows, and a stored quantile lands inside one entity's block: before this,
9 of the fill component's stored quantiles of `lvl_traffic` equalled one store's mean on
`retail` at 111 stores, every interval with at least 10 stores behind it.) The invariant is
checked as ADR-0026 states it: no stored number of the section equals one entity's level
(`tests/panels/test_fill_support.py`, 3, 10 and 111 stores). The entity component's column
bounds are kept only with `m` entities at or beyond each (a stopgap for ADR-0031's rule for
stored bounds, confined to the entity component; kept after that rule was merged, see
*Merged with ADR-0031*).

**What remains: risk at the level of a trajectory.** A generated course can be close to one
source entity's even when every stored object has `m` entities behind it, because the chain
composes many leaves along a path. The prototype measured it (section 7.3): the position in the
window together with the level let the trees learn individual courses; the decision removes
the position (the year of the window, coarser, is the replacement, and under entity-counted
support a leaf on it holds `m` entities). It is measured, not assumed away:

- **Entity membership**: the benchmark's `entity_mia`, inside its permutation band on every
  table (section 10).
- **Trajectory exposure**: per generated entity, the RMS distance of its course to the nearest
  training entity against the nearest holdout entity over at least 20 common periods; the share
  closer to training is near 0.5 when no course is copied (`gridfill_proto/trajectory.py` on
  fabricated panels; the implementation adds it to the benchmark as a stated extension,
  protocol version 2, with the holdout entities' own share as the reference).
- **n-gram exposure**: each measure cut into deciles of the training values, the k-grams of
  `k = 3` consecutive periods of an entity; the share of generated k-grams found in the
  training panel minus the share of holdout k-grams found there. Above zero beyond the seed
  spread means sequences are reproduced more often than fresh entities reproduce them.

## 6. Validation of the output

**Carried over from ADR-0026** (measured on the source rows, entity-bootstrap tolerances,
Benjamini-Hochberg verdict): `panel.spread`, `panel.within`, `panel.step`, `panel.lag1`,
`panel.peak`, `panel.range`, `panel.state`, and the structural checks (columns and dtypes,
`grid`, `whole_numbers`, `sign`, row count). On format 3 outage rows are not left out of the
targets: the fill generates them (section 8.4).

**New:**
- `panel.constant:<c>` for an attribute: share of entities with more than one value (0).
- `panel.switch:<c>` for a categorical value column: share of consecutive periods whose label
  changes (`promo` fixture: 0.161 in the source, 0.160 for F2s, 0.408 without a lag).
- `panel.total_step`, `panel.total_lag1`: the total per period of the first numeric column,
  block bootstrap over periods (ADR-0026, proposed work 2).
- `panel.zero_runs`: share of rows in runs of 3 or more zero periods and share of zero rows
  after a zero period, for a column with zeros.
- `panel.window:<c>`: share of empty cells inside and outside a stored column window.
- `panel.ratio` for a tied pair the plan holds: share of rows outside the source's ratio range.
- The fill component's ordinary targets (calibration and sealed sets of a table model) on the
  panel output's rows: the output has all the columns now, so the row-level evidence of
  `validate` applies to it as it applies to `Generator` output.

`validate(fp, df)` recognises format-3 panel output when `df` has the entity, the time and
every column of the fill (attributes included), or with `output="panel"`.

## 7. What the prototype changed in the design

### 7.1 Conditioning columns must be inputs (first fit)
In the row frame every column that is constant within an entity is a step function of any
other such column: one level per entity determines the others. On the first `retail` fit the
functional detector (ADR-0011) made `lvl_traffic_days` a step function of `lvl_traffic` with
32 segments whose breakpoints are store levels, each backed by at least 10 rows, which can be
one store's rows. On `tickets` (300 days from 1 January) the day of the year is the position
plus one, and an ordering between them became a difference transform whose target was a
conditioning column. Both are wrong (a conditioning column is given, not computed) and the
first stores entity values. Decision 6 excludes them as targets; they stay possible bases (on
`two_kind`, `staff` became a near-copy of `lag_staff`, which is right).

### 7.2 The start of an entity needs its own input (`two_kind`)
The missingness indicator of an empty lag was expected to give the starting distribution for
free. It does not: the first rows are one row per entity (1% of `two_kind`'s rows), the trees
seldom split them finely enough by level, and on a two-kind population a kiosk's first week
was drawn as a hyper's (47,676 against a median of 507), after which the lag carried the wrong
level for weeks; a near-copy of the lag (`staff`) copied an empty value at a start. The lag at
a start is now the level (1 or 0 on the relative scale), with a start flag.

### 7.3 The position in the window lets the trees learn one entity's course (F1)
F1 (level, position, no lag) should have rows independent given level and period. Its lag-1
was 0.77 on `retail` (source 0.86) and 0.86 on `temperature` (0.96). One level identifies one
source entity, and a leaf on (level range, position range) holds one store over a few weeks:
the tree learned that store's course. The trajectory check shows it directly: 72% to 76% of
F1's generated stores are closer to a training store than to any holdout store (`retail`, three
seeds), and all 30 stations on `temperature` (median distance ratio 0.90). With the lag (F2)
or without the position (F2s, F2r, F2rb) the share is 0.41 to 0.56 on `retail` and `two_kind`
and 0.50 to 0.77 on `temperature`, whose 30 stations put two binomial standard errors at 0.18;
the 0.2 model has 0.48 to 0.54 and 0.53 to 0.63 (0.28 to 0.31 on `two_kind`, where the second
fabricated draw has another mix of kinds). F2rb: 0.50 to 0.55, 0.41 to 0.47, 0.50 to 0.60. With the position the zero weeks also became too many and too sticky
(F2: 1.8% of rows, 86% after a zero week, against 0.5% and 52%): a leaf learned a store's
outage weeks. Without the position, a season position remains, which also exists beyond the
fitted window. The year of the window (decision 7) is coarse enough to be safe only with
entity-counted support; the prototype did not test it.

### 7.4 Raw fills run away; the relative fill does not (runaway test)
ADR-0026's runaway test (largest value over its entity's median within 2 times the source's,
over 20 seeds) on the five fixtures it used. Every raw fill fails it somewhere; the relative
fill passes everywhere (section 8.2). A raw fill has to learn the dynamics separately in each
range of levels, from fewer rows towards the edges, and the lag compounds what it extrapolates
there; the relative fill learns one law of the ratio given the lagged ratio from every entity
at once. On a population of two kinds the raw fill also mixes kinds: the entity table's
quantile marginal interpolates across the empty range between the kinds (1 to 4 of 120
generated entities per seed get a level no source entity has), and different leaves route such
an entity by different splits (largest value over the entity median 83 to 323 for raw fills,
1.6 relative, 1.6 in the source).

*Recorded at step 4 (2026-11-28), a measurement, not a test.* The runaway measure on
`retail_tx` over 20 seeds (largest over entity median, over the source's; `traffic` /
`transactions`): prototype F2sl, rows counted, 1.71 / 3.73; the implementation's raw fill
(levels, start flag, lag 1 on the raw scale), entities counted, 1.73 / 1.57 at `effort="fast"`
before levels were given as scores, 1.28 / 1.98 after it, 1.33 / 1.75 at `balanced`; the
relative fill 0.85 / 0.86 at both efforts
(`internal/measurements/0.4-panel-fill/runaway_fill.py`, `runaway-fill.jsonl`). Under entity
counting the raw fill no longer runs away by ADR-0026's factor: its leaves are too coarse to
extrapolate a single store's range. It is still the worse form on everything else measured
(5 seeds, `balanced`, `run_fill.py --methods F2sl-impl`): on `retail` its spread is 4.70
against the source's 3.82 (relative 3.62), its step 0.182 against 0.060 (relative 0.112), its
lag-1 0.23 against 0.86 (relative 0.79), its level KS 0.195 (relative 0.112); on `retail_tx`
its largest over entity median is 5.23 and 8.37 against 5.02 and 5.36 (relative 3.63 and
3.77), its lag-1 0.48 and 0.31 (relative 0.55 and 0.56). The relative form stays the design;
the runaway argument for it now rests on row counting and the prototype, and the other
measures carry it under entity counting.

### 7.5 A level drawn from the entity table is a mean, with its noise (F2r)
The relative fill's spread was too wide on persistent panels (`retail` 4.50 against 3.82): a
level drawn from the entity table is an entity mean, which already carries the sampling noise
of a mean of persistent values, and the fill adds that noise again. ADR-0026 corrects the same
bias by subtracting the AR sampling variance once. F2rb does it as an input: each entity's
(log) level is moved towards the mean level by the factor `sqrt(tau^2 / (tau^2 + v_i))`, so
that the levels have the between-entity variance `tau^2`; `v_i` is the sampling variance of
the entity's mean under the AR(1) by moments of its relative series with the period effects
common to all entities taken out (as the 0.2 model takes out its global component), and
`tau^2` the variance of the levels minus the mean `v_i`. This happens before the entity table
is fitted; nothing per entity is stored. With it the `retail` spread is 3.85 against 3.82 (F2r 4.50), `temperature` 0.93 against 0.98, `two_kind` 360 against 325; `retail_tx` is a little narrow (3.46 and 4.47 against 3.82 and 4.63). `tickets` stays too wide (5.31 against 4.03, as for F2r): its excess comes from rounding small counts, not from persistence (ADR-0026 found the same loss for 0.2). A first attempt used the posterior-mean factor `tau^2 / (tau^2 + v_i)`, whose levels have less than `tau^2` of variance, and left the common period effects (a season, planted slopes) in the noise; it over-shrank (`retail` 3.23, `temperature` 0.61). Its lines are kept in `results-f2rb-first-attempt.jsonl`.

### 7.6 Identities live on the raw columns (finding B)
On finding B's fixture (total = acc + sen, `acc` = round(0.3 x total)) the raw fills break the
identity on 10% to 12% of rows: the planner made `acc` a step function of `total` (on this
fixture it is one) and an ordering of `sen` below `total`, not a sum, so `sen` is drawn on its
own. The relative fills break it on 38%: an identity of the raw columns does not hold between
ratios to three different levels. Decision 5: plan the structure on the raw row columns before
the relative step, fill only the free columns, compute the rest after the back-transform. The
prototype does not implement it; the implementation's tests are finding B's fixture (broken
share 0) and the benchmark's scored rules (section 10.3, row 3).

### 7.7 A block of empty periods needs the period (finding C)
On finding C's fixture (a column empty on every row before 2019) the fill with the position in
the window keeps the block exactly (empty share 1.0 before, 0.0 after); the season-only fill
cannot see it (0.65 before, 0.36 after), and the relative fills, which see the season only too,
do the same (0.69 before, 0.36 after). Decision 7: a block shared by all entities is a
column window of the skeleton; a block that moves with time is seen through the year of the
window as a conditioning column.

### 7.8 Few entities: the table model's small-table rule decides
An entity table has one row per entity, so the table model's small-table rule applies to it:
below `m / 0.1` rows (100 entities under `standard`), a numeric column's quantile grid and a
discrete column's merged support whose spread collapses are replaced by a mean and a standard
deviation (`needs_coarse_summary`). Below 100 entities every level is therefore a coarse
normal or lognormal, the same family as the 0.2 model's levels without its shrinkage (F2rb adds
it back) and without a second kind; from 100 entities the levels follow a policy quantile grid
(two kinds kept: `two_kind`, 120 entities, level KS 0.10 against 0.33 for 0.2). On finding A's
fixture (60 entities; `vent` 0 on 54, one entity on each of six other values) the summary
erases the zero mass: every entity keeps one value, but 97% get a nonzero one against 10%.
**Named addition:** in an entity table, a value held by at least `m` entities is kept as an
atom and only the rest is summarised. Measured on `retail` with 20 and 40 stores (`retail_n20`, `retail_n40`: entity tables below 100 rows, so the levels are coarse lognormal summaries), five seeds: F2rb's spread of store means is 3.20 and 3.12 against 3.51 and 2.68 in the source (0.2: 3.04 and 2.42), level KS 0.22 and 0.16 (0.2: 0.24 and 0.19), step 0.066 and 0.061 against 0.065 and 0.060; without the shrinkage F2r's spread on 40 stores is 4.52. On these counts the coarse summary plus shrinkage is no worse than 0.2's shrunk normal; the late starters of a 20-store panel (7, fewer than `m`) are not generated by either (2,300 rows against 1,985). The record chooses the entity table at every
count, with the shrunk levels; below `m` entities nothing about the spread is stored and every
entity gets the pooled level, as in 0.2.

## 8. The prototype's numbers (feasibility on fabricated panels)

**What it is.** `benchmarks/panels/gridfill_proto/` (scripts importing the package; nothing in
`src/ectype` changed): `condchain.py` (the conditional draw), `gridfill.py` (fit, generation,
variants), `proto_tables.py` (more fabricated panels: `promo`, a categorical row column and an
attribute; `two_kind`, two kinds of entity with two attributes; `retail` with 20 and 40
stores), `run_proto.py` (the measures of `panel_checks.py` and extra ones), `table.py`,
`runaway_table.py`, `trajectory.py`, `support.py`, `findings.py` (findings A to D),
`forecast.py`, `baseline_extract.py`. Fabricated panels only; no public or private table was
read. Fit seed 1, generation seeds 0 to 4, `standard` policy, the chain at
`effort="balanced"`; the 0.2 panel model as `panel_checks.py` fits it.

**Variants.** The brief's four: F0 (season and position in the window), F1 (+ attributes and
levels), F2 (+ lag 1 of every value column, empty at a start), F3 (F2 with the 0.2 global
component in place of the calendar). F2n: F2 without levels. Then, each added after a run
showed a failure, not tuned to a fixture: F2s (F2 without the position), F2sl (+ the start
input), F2r (+ relative fill), F2rb (+ shrunk levels).

### 8.1 Can the chain draw conditionally with the code it has?
Yes. The prefix is put into the sampling state as the fit's `_encode` puts training rows, and
the existing `_draw` continues (`condchain.sample_given`, 40 lines). With the prefix of an
unconditional sample and the stream consumed the same way it reproduces `sample` bit for bit
(largest difference 0.0). In the implementation: about 40 lines in `models/chain.py`, 30 in
`models/encoding.py`, plus tests.

### 8.2 Stability over the window and identity
**Without the level, entities forget who they are** (F2n): `temperature` spread 0.27 against
0.98 in the source, persistence (correlation of first- and second-half entity means) 0.10
against 0.99; `tickets` spread 1.23 against 4.03; `retail` persistence 0.41 against 0.71;
`branch` profit 0.23 against 0.98.

**Runaway values** (largest over 20 seeds of the largest value over its entity's median,
divided by the source's; above 2 fails ADR-0026's test, in bold):

| fixture / column | source | 02 | F2 | F3 | F2s | F2sl | F2r | F2rb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| retail `traffic` | 5.02 | 1.58 | **5.33** | **2.95** | 1.60 | **2.83** | 0.86 | 0.86 |
| retail_tx `traffic` | 5.02 | 1.34 | **10.85** | **8.31** | **6.54** | 1.71 | 0.87 | 0.87 |
| retail_tx `transactions` | 5.36 | 0.99 | **15.23** | 1.62 | 1.57 | **3.73** | 0.99 | 0.99 |
| temperature `temp` | 2.62 | 1.16 | 1.40 | 1.46 | 1.41 | 1.83 | 1.47 | 1.47 |
| tickets `tickets` | 9.00 | 1.44 | 1.67 | 1.67 | 1.67 | 1.44 | 1.33 | 1.33 |
| branch `revenue` | 1.62 | 1.08 | 1.07 | 1.22 | 1.07 | 1.13 | 1.02 | 1.02 |
| branch `profit` | 7.20 | 1.40 | 1.56 | 1.56 | **2.41** | 1.63 | 1.29 | 1.29 |

**Drift of entity levels over the window** (standard deviation over entities of the change of
their log mean from the first to the last quarter of their periods; between-entity sd of means
in the window's first and last quarter): `temperature` (800 days) source 0.81, 3.04 / 2.99;
F2s 1.46, 2.85 / 2.51; F2sl 3.57, 2.71 / 4.51 (entities drift apart: unstable on this fit);
F2r 1.01, 2.99 / 3.03; F2rb 1.01, 2.97 / 3.01. `two_kind` source 0.14; raw fills 0.43 to 1.15 (the kind
mixing of 7.4); F2r 0.12.

**Forecasting** (`forecast.py`: 52 weeks after the window, F2rb, three seeds, against the
source's last year): `retail` spread 3.59 to 3.74 against 3.77, step 0.061 to 0.064 against
0.061, within CV 0.22 to 0.24 against 0.22, lag-1 0.81 to 0.84 against 0.71, the largest value
over the entity median 2.8 to 3.0 against 3.6, and entity levels move less from the window's
last year to the added one than the source's do (sd of the log shift 0.23 to 0.26 against
0.35). `two_kind`: spread 311 to 364 against 327, largest over median 1.57 to 1.63 against 1.60
(F2s: 80 to 138). No drift, no runaway, one row per cell. The 0.2 model in its forecasting mode
draws new entities, so only distributions compare (`retail` spread 4.0 to 4.6, largest over
median 2.5 to 3.0).

**Fit noise.** Each variant is one fit; its spread over generation seeds does not include the
fit's. Two more fits (fit seeds 2 and 3, five generation seeds each) of F2s and F2rb on `retail`, `temperature` and `two_kind`: F2rb's `retail` spread is 3.85, 3.63 and 3.54 for fit seeds 1 to 3 (source 3.82), its largest value over the entity median 3.18, 3.25 and 3.15, its level KS 0.13, 0.18 and 0.18; `temperature` spread 0.93, 0.93 and 0.95 (0.98), drift 1.01, 0.92 and 0.97 (0.81); `two_kind` largest over median 1.59, 1.57 and 1.57 (1.58). F2s's failures repeat on every fit: `two_kind` largest over median 122, 332 and 119; `temperature` drift 1.46, 1.59 and 1.21. The differences between variants this record acts on are larger than the fit noise; differences of a few hundredths in the table below are not. F2sl was not refitted: its `temperature` instability is one fit's.

### 8.3 The lag ablation
Mean over seeds 0 to 4. "spread": p90/p10 of entity means (signed columns: their difference
over the within-entity sd); "step": median absolute change over the entity's mean; "max /
entity median": the largest value over its entity's median (signed: deviation over the
within-entity sd); "level KS": KS distance of the entity means (log scale) to the source's;
"persistence": correlation over entities of the first and second half's means; "total": the
total per period over all entities. Reproduce a row, for example `retail` F2rb:
`python benchmarks/panels/gridfill_proto/run_proto.py run --fixtures retail --methods F2rb --seeds 5 --json out.jsonl`
then `python benchmarks/panels/gridfill_proto/table.py out.jsonl`.

| fixture / column | measure | source | 02 | F0 | F1 | F2 | F3 | F2s | F2sl | F2r | F2rb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| retail | rows | 15,384 | 15,783 | 15,384 | 15,384 | 15,384 | 15,384 | 15,384 | 15,384 | 15,384 | 15,384 |
|  | duplicate pairs | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
|  | total: step | 0.009 | 0.008 | 0.069 | 0.019 | 0.013 | 0.011 | 0.010 | 0.012 | 0.010 | 0.009 |
|  | total: lag-1 | 0.720 | 0.937 | 0.069 | 0.782 | 0.859 | 0.983 | 0.869 | 0.887 | 0.837 | 0.849 |
| retail `traffic` | share negative | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
|  | spread | 3.817 | 3.860 | 1.183 | 4.233 | 3.625 | 4.588 | 3.583 | 3.814 | 4.502 | 3.845 |
|  | within CV | 0.296 | 0.301 | 0.794 | 0.293 | 0.311 | 0.300 | 0.309 | 0.293 | 0.285 | 0.286 |
|  | step | 0.060 | 0.060 | 0.445 | 0.110 | 0.060 | 0.062 | 0.060 | 0.061 | 0.060 | 0.060 |
|  | lag-1 | 0.855 | 0.951 | -0.006 | 0.765 | 0.903 | 0.961 | 0.906 | 0.903 | 0.883 | 0.885 |
|  | max / entity median | 5.015 | 3.834 | 12.697 | 4.409 | 9.838 | 11.136 | 4.780 | 5.977 | 3.191 | 3.182 |
|  | level KS | - | 0.169 | 0.440 | 0.143 | 0.165 | 0.157 | 0.118 | 0.113 | 0.138 | 0.131 |
|  | persistence | 0.709 | 0.800 | -0.019 | 0.637 | 0.600 | 0.866 | 0.763 | 0.820 | 0.864 | 0.842 |
| retail_tx | rows | 15,384 | 15,783 | 15,384 | 15,384 | 15,384 | 15,384 | 15,384 | 15,384 | 15,384 | 15,384 |
|  | duplicate pairs | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
|  | total: step | 0.009 | 0.008 | 0.077 | 0.022 | 0.017 | 0.012 | 0.012 | 0.014 | 0.012 | 0.011 |
|  | total: lag-1 | 0.720 | 0.925 | 0.016 | 0.740 | 0.822 | 0.901 | 0.871 | 0.929 | 0.858 | 0.860 |
|  | ratio outside range | 0.000 | 0.012 | 0.002 | 0.017 | 0.020 | 0.020 | 0.018 | 0.006 | 0.010 | 0.009 |
| retail_tx `traffic` | spread | 3.817 | 3.974 | 1.193 | 3.629 | 4.014 | 3.824 | 4.098 | 5.494 | 4.122 | 3.463 |
|  | within CV | 0.296 | 0.315 | 0.793 | 0.334 | 0.344 | 0.332 | 0.338 | 0.321 | 0.291 | 0.291 |
|  | step | 0.060 | 0.060 | 0.446 | 0.144 | 0.071 | 0.069 | 0.068 | 0.068 | 0.061 | 0.061 |
|  | lag-1 | 0.855 | 0.957 | -0.005 | 0.700 | 0.827 | 0.906 | 0.877 | 0.916 | 0.885 | 0.884 |
|  | max / entity median | 5.015 | 4.129 | 12.615 | 10.424 | 14.422 | 5.971 | 13.964 | 6.207 | 3.840 | 3.840 |
|  | level KS | - | 0.150 | 0.434 | 0.177 | 0.126 | 0.130 | 0.150 | 0.167 | 0.138 | 0.129 |
|  | persistence | 0.709 | 0.776 | 0.012 | 0.757 | 0.795 | 0.833 | 0.808 | 0.864 | 0.854 | 0.819 |
| retail_tx `transactions` | spread | 4.633 | 5.020 | 1.250 | 4.098 | 4.281 | 4.097 | 4.029 | 5.087 | 4.811 | 4.472 |
|  | within CV | 0.323 | 0.332 | 0.954 | 0.347 | 0.363 | 0.352 | 0.342 | 0.344 | 0.316 | 0.316 |
|  | step | 0.077 | 0.075 | 0.480 | 0.130 | 0.078 | 0.076 | 0.076 | 0.077 | 0.078 | 0.078 |
|  | lag-1 | 0.855 | 0.934 | -0.010 | 0.789 | 0.907 | 0.919 | 0.896 | 0.886 | 0.870 | 0.870 |
|  | max / entity median | 5.358 | 3.631 | 26.368 | 13.855 | 15.168 | 6.037 | 5.736 | 9.207 | 4.054 | 4.054 |
|  | level KS | - | 0.131 | 0.422 | 0.108 | 0.100 | 0.093 | 0.099 | 0.114 | 0.096 | 0.087 |
|  | persistence | 0.789 | 0.877 | 0.023 | 0.770 | 0.818 | 0.837 | 0.815 | 0.823 | 0.889 | 0.879 |
| temperature | rows | 24,000 | 24,000 | 24,000 | 24,000 | 24,000 | 24,000 | 24,000 | 24,000 | 24,000 | 24,000 |
|  | duplicate pairs | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
|  | total: step | 0.039 | 0.040 | 0.114 | 0.080 | 0.041 | 0.045 | 0.041 | 0.040 | 0.044 | 0.044 |
|  | total: lag-1 | 0.998 | 0.998 | 0.985 | 0.993 | 0.998 | 0.998 | 0.998 | 0.998 | 0.998 | 0.998 |
| temperature `temp` | share negative | 0.192 | 0.184 | 0.192 | 0.223 | 0.211 | 0.209 | 0.207 | 0.193 | 0.201 | 0.201 |
|  | spread | 0.976 | 0.891 | 0.052 | 0.946 | 0.828 | 0.919 | 0.815 | 0.957 | 0.938 | 0.931 |
|  | within CV | 0.920 | 0.929 | 1.000 | 0.930 | 0.941 | 0.925 | 0.939 | 0.865 | 0.926 | 0.927 |
|  | step | 0.167 | 0.164 | 0.463 | 0.295 | 0.171 | 0.173 | 0.168 | 0.160 | 0.170 | 0.170 |
|  | lag-1 | 0.957 | 0.957 | 0.701 | 0.862 | 0.958 | 0.956 | 0.958 | 0.961 | 0.954 | 0.954 |
|  | max / entity median | 2.621 | 2.907 | 3.436 | 2.859 | 3.178 | 3.518 | 3.199 | 3.998 | 3.156 | 3.156 |
|  | level KS | - | 0.187 | 0.587 | 0.260 | 0.233 | 0.233 | 0.220 | 0.187 | 0.233 | 0.233 |
|  | persistence | 0.985 | 0.981 | 0.069 | 0.993 | 0.939 | 0.977 | 0.934 | 0.779 | 0.969 | 0.969 |
| tickets | rows | 15,000 | 15,000 | 15,000 | 15,000 | 15,000 | 15,000 | 15,000 | 15,000 | 15,000 | 15,000 |
|  | duplicate pairs | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
|  | total: step | 0.176 | 0.181 | 0.201 | 0.172 | 0.175 | 0.169 | 0.168 | 0.175 | 0.169 | 0.169 |
|  | total: lag-1 | 0.310 | 0.285 | 0.245 | 0.251 | 0.252 | 0.260 | 0.255 | 0.259 | 0.289 | 0.289 |
| tickets `tickets` | spread | 4.028 | 3.132 | 1.178 | 5.060 | 4.858 | 4.727 | 4.616 | 6.085 | 5.309 | 5.305 |
|  | within CV | 1.086 | 0.972 | 1.166 | 1.101 | 1.104 | 1.108 | 1.090 | 1.113 | 1.100 | 1.099 |
|  | step | 0.898 | 0.825 | 0.804 | 0.941 | 0.946 | 0.961 | 0.944 | 1.039 | 0.841 | 0.841 |
|  | lag-1 | 0.108 | 0.062 | 0.021 | 0.038 | 0.036 | 0.042 | 0.039 | 0.039 | 0.116 | 0.117 |
|  | max / entity median | 9.000 | 11.000 | 13.400 | 9.200 | 9.800 | 10.200 | 9.400 | 10.000 | 8.600 | 8.600 |
|  | level KS | - | 0.184 | 0.468 | 0.192 | 0.200 | 0.204 | 0.200 | 0.212 | 0.176 | 0.176 |
|  | persistence | 0.964 | 0.967 | 0.005 | 0.983 | 0.983 | 0.982 | 0.980 | 0.981 | 0.973 | 0.972 |
| branch | rows | 8,320 | 8,320 | 8,320 | 8,320 | 8,320 | 8,320 | 8,320 | 8,320 | 8,320 | 8,320 |
|  | duplicate pairs | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
|  | total: step | 0.006 | 0.007 | 0.053 | 0.015 | 0.007 | 0.007 | 0.007 | 0.007 | 0.007 | 0.007 |
|  | total: lag-1 | 0.892 | 0.752 | 0.057 | 0.634 | 0.824 | 0.800 | 0.811 | 0.811 | 0.803 | 0.803 |
| branch `revenue` | share negative | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
|  | spread | 3.797 | 3.526 | 1.126 | 3.447 | 3.697 | 3.617 | 3.647 | 3.606 | 3.488 | 3.479 |
|  | within CV | 0.114 | 0.116 | 0.539 | 0.120 | 0.111 | 0.111 | 0.111 | 0.118 | 0.112 | 0.112 |
|  | step | 0.050 | 0.050 | 0.394 | 0.095 | 0.054 | 0.054 | 0.053 | 0.053 | 0.052 | 0.052 |
|  | lag-1 | 0.783 | 0.788 | -0.009 | 0.299 | 0.746 | 0.750 | 0.754 | 0.786 | 0.775 | 0.775 |
|  | max / entity median | 1.617 | 1.570 | 4.463 | 1.825 | 1.602 | 1.592 | 1.624 | 1.650 | 1.555 | 1.555 |
|  | level KS | - | 0.155 | 0.497 | 0.143 | 0.148 | 0.145 | 0.145 | 0.145 | 0.140 | 0.138 |
|  | persistence | 0.987 | 0.990 | -0.014 | 0.992 | 0.991 | 0.991 | 0.991 | 0.989 | 0.992 | 0.991 |
| branch `profit` | share negative | 0.202 | 0.276 | 0.203 | 0.218 | 0.228 | 0.229 | 0.228 | 0.225 | 0.229 | 0.227 |
|  | spread | 2.643 | 3.448 | 0.240 | 3.232 | 3.186 | 3.183 | 3.204 | 2.654 | 3.187 | 3.164 |
|  | within CV | 0.440 | 0.458 | 0.985 | 0.486 | 0.494 | 0.501 | 0.480 | 0.379 | 0.481 | 0.484 |
|  | step | 0.519 | 0.466 | 0.901 | 0.592 | 0.502 | 0.497 | 0.498 | 0.512 | 0.493 | 0.495 |
|  | lag-1 | 0.288 | 0.274 | -0.003 | 0.019 | 0.285 | 0.288 | 0.264 | 0.262 | 0.299 | 0.299 |
|  | max / entity median | 7.199 | 7.479 | 7.600 | 9.491 | 7.199 | 7.079 | 10.889 | 10.616 | 7.919 | 7.919 |
|  | level KS | - | 0.148 | 0.478 | 0.170 | 0.172 | 0.172 | 0.182 | 0.180 | 0.155 | 0.155 |
|  | persistence | 0.975 | 0.979 | 0.013 | 0.977 | 0.976 | 0.976 | 0.978 | 0.980 | 0.976 | 0.976 |
| promo | rows | 9,600 | 9,600 | 9,600 | 9,600 | 9,600 | 9,600 | 9,600 | 9,600 | 9,600 | 9,600 |
|  | duplicate pairs | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
|  | total: step | 0.014 | 0.013 | 0.051 | 0.023 | 0.013 | 0.014 | 0.014 | 0.013 | 0.015 | 0.015 |
|  | total: lag-1 | 0.727 | 0.737 | 0.107 | 0.624 | 0.649 | 0.619 | 0.645 | 0.681 | 0.671 | 0.661 |
| promo `traffic` | spread | 2.675 | 2.412 | 1.106 | 2.549 | 2.547 | 2.579 | 2.501 | 2.525 | 2.465 | 2.845 |
|  | within CV | 0.233 | 0.223 | 0.461 | 0.232 | 0.217 | 0.216 | 0.215 | 0.227 | 0.226 | 0.224 |
|  | step | 0.070 | 0.076 | 0.374 | 0.142 | 0.071 | 0.070 | 0.071 | 0.070 | 0.069 | 0.069 |
|  | lag-1 | 0.753 | 0.775 | -7.55e-05 | 0.555 | 0.714 | 0.704 | 0.702 | 0.736 | 0.735 | 0.732 |
|  | max / entity median | 2.567 | 2.748 | 5.271 | 5.813 | 2.776 | 2.828 | 2.840 | 2.551 | 2.705 | 2.753 |
|  | level KS | - | 0.100 | 0.410 | 0.098 | 0.092 | 0.092 | 0.092 | 0.090 | 0.087 | 0.113 |
|  | persistence | 0.926 | 0.953 | -0.016 | 0.906 | 0.959 | 0.959 | 0.959 | 0.942 | 0.942 | 0.960 |
| two_kind | rows | 12,480 | 12,480 | 12,480 | 12,480 | 12,480 | 12,480 | 12,480 | 12,480 | 12,480 | 12,480 |
|  | duplicate pairs | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
|  | total: step | 0.007 | 0.009 | 0.113 | 0.019 | 0.007 | 0.009 | 0.008 | 0.010 | 0.007 | 0.007 |
|  | total: lag-1 | 0.858 | 0.863 | 0.012 | 0.791 | 0.931 | 0.888 | 0.887 | 0.809 | 0.857 | 0.857 |
| two_kind `sales` | spread | 325 | 505 | 1.390 | 365 | 376 | 371 | 365 | 368 | 361 | 360 |
|  | within CV | 0.131 | 0.132 | 1.406 | 0.143 | 0.162 | 0.157 | 0.145 | 0.133 | 0.123 | 0.123 |
|  | step | 0.045 | 0.044 | 1.222 | 0.080 | 0.041 | 0.042 | 0.043 | 0.044 | 0.045 | 0.045 |
|  | lag-1 | 0.873 | 0.877 | -0.002 | 0.515 | 0.948 | 0.946 | 0.931 | 0.841 | 0.853 | 0.853 |
|  | max / entity median | 1.575 | 1.708 | 510 | 183 | 323 | 268 | 122 | 82.982 | 1.587 | 1.587 |
|  | level KS | - | 0.333 | 0.625 | 0.103 | 0.118 | 0.102 | 0.103 | 0.107 | 0.093 | 0.093 |
|  | persistence | 0.999 | 0.999 | -0.036 | 0.987 | 0.961 | 0.949 | 0.962 | 0.991 | 0.999 | 0.999 |
| two_kind `staff` | spread | 33.992 | 63.203 | 1.343 | 32.967 | 34.833 | 35.303 | 33.520 | 30.168 | 33.355 | 33.303 |
|  | within CV | 0.053 | 0.093 | 1.215 | 0.065 | 0.054 | 0.037 | 0.025 | 0.009 | 0.034 | 0.034 |
|  | step | 0.000 | 0.000 | 0.774 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
|  | lag-1 | 0.918 | 0.903 | 0.000101 | 0.254 | 0.811 | 0.878 | 0.839 | 0.745 | 0.849 | 0.849 |
|  | max / entity median | 2.000 | 2.278 | 44.000 | 30.700 | 27.600 | 6.681 | 13.618 | 2.594 | 1.901 | 1.901 |
|  | level KS | - | 0.347 | 0.625 | 0.263 | 0.150 | 0.166 | 0.130 | 0.262 | 0.282 | 0.282 |
|  | persistence | 0.999 | 0.998 | -0.044 | 0.999 | 0.993 | 0.995 | 0.993 | 0.976 | 0.999 | 0.999 |

### 8.4 Outages and partial weeks
**Outage runs: yes, from the zero atom and lag 1, once the position in the window is gone.**
On `retail` (79 planted outage weeks in 38 runs of 1 to 5 weeks, 0.5% of rows) the source has
0.5% zero rows, 52% of zero rows follow a zero week, 0.3% of rows lie in runs of 3 or more
zero weeks. The 0.2 model generates no outages (by design, ADR-0026 section 4).

| `retail` `traffic` | source | 0.2 | F1 | F2 | F2s | F2sl | F2r | F2rb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zero rows | 0.005 | 0 | 0.003 | 0.018 | 0.006 | 0.005 | 0.007 | 0.007 |
| zero after a zero week | 0.519 | - | 0.576 | 0.861 | 0.605 | 0.593 | 0.566 | 0.564 |
| rows in runs of 3+ zeros | 0.003 | 0 | 0.002 | 0.017 | 0.004 | 0.004 | 0.004 | 0.004 |
| zero runs (count) | 38 | 0 | 20 | 39 | 33 | 32 | 45 | 45 |

F2 (with the position in the window) generates three times too many zeros and makes them
sticky (0.86): a leaf on (level, position, lag zero) learns a store's outage weeks. With the
season position only, share and persistence are near the source's. It works on `retail`
because the zeros are 0.53% of the rows, just above the share at which the chain models a
value of a continuous column as an atom (`MAJOR_MASS`, 0.5%), and the marginal stores the zero
(at least `m` rows; under ADR-0029 at least `m` entities: 32 stores here). A column whose
outage rows are fewer gets no atom, and its zeros come out as small values. So: generated
outages are a property of the fill when the zero share clears both thresholds; the named
addition (an outage state per entity and period, ADR-0026 proposed work 1) is needed only if
the benchmark's `outage_rows` says so. `tickets`, whose zeros are ordinary values, keeps its
zeros (0.38 in the source, 0.38 to 0.41 for the fill variants, 0.34 for 0.2).

**Partial weeks: no.** The days-open values 1 to 6 hold 18 rows, at most 4 each, fewer than
`m` = 10; the marginal merges them into 7 (ADR-0007's rule, as in 0.2 and the row-level path).
No variant generates a partial week; F2r's 0.07% of weeks below 7 days are rounding artefacts
of a state column filled relative to its level (a mean of 6.97 times a ratio near 1), not
partial weeks: the relative fill must not apply to discrete state columns. Under `research`
the values are kept and the fill would draw them with traffic in the same row; not measured.

### 8.5 Seconds
One process, three threads, the machine shared with other work. "Fit" for 0.2 is
`panel_checks.fit_panel` (the panel section and a fast flat model); for the prototype the two
table-model fits (entity table and row frame) without a flat model. Generation: mean over the
seeds.

| fixture (rows, periods) | 0.2 fit / generate | F2s fit / generate | F2r | F2rb |
| --- | --- | --- | --- | --- |
| retail (15,384, 147) | 2.3 / 0.03 | 3.0 / 1.25 | 4.4 / 1.30 | 4.5 / 1.37 |
| retail_tx (15,384, 147) | 2.7 / 0.02 | 5.6 / 2.00 | 5.3 / 1.49 | 5.2 / 1.35 |
| temperature (24,000, 800) | 1.6 / 0.03 | 3.0 / 6.26 | 3.6 / 7.15 | 3.3 / 7.20 |
| tickets (15,000, 300) | 1.1 / 0.02 | 1.6 / 2.06 | 3.2 / 2.69 | 3.0 / 2.14 |
| branch (8,320, 104) | 1.9 / 0.01 | 3.5 / 0.78 | 3.9 / 1.13 | 3.1 / 0.91 |
| promo (9,600, 120) | 1.6 / 0.02 | 2.7 / 0.80 | 2.6 / 1.13 | 3.0 / 0.92 |
| two_kind (12,480, 104) | 2.2 / 0.02 | 5.0 / 1.27 | 6.5 / 1.68 | 5.0 / 1.36 |

The fit is 1.5 to 3 times the 0.2 model's, plus the flat model a real fit also makes.
Generation goes from hundredths of a second to seconds: a loop over periods, each with an
encode, a chain draw and a decode of the alive entities, about 9 ms a period on these sizes
(`temperature`: 800 periods, 7 s). The fixed cost per period dominates on long, narrow panels;
the prototype makes no attempt to reduce it (one stream and one decode per period).

### 8.6 Entity-counted support
`python benchmarks/panels/gridfill_proto/support.py --fixture retail --variant F2rb --emulate`
(and `--variant F2`, `--variant F2sl`): distinct stores behind each stored object of the fill on
`retail` (111 stores, 15,384 rows), today's row-counted fit. Leaves and cells are what the
chain stores per leaf; blocks are the equal-count blocks of a leaf's density (approximate: sorted
by the column's score, the fit sorts by its residual).

| fill | column drawn | leaves | distinct stores per leaf: min / median | leaves below 10 stores | cells below 10 | blocks below 10 (median) |
| --- | --- | --- | --- | --- | --- | --- |
| F2 (raw) | `traffic` | 46 | 2 / 11.5 | 43% | 43% | - |
| F2sl (raw) | `traffic` | 37 | 1 / 10 | 49% | 47% | 59% (8) |
| F2rb (relative) | `traffic` | 15 | 1 / 32 | 20% | 18% | - |
| F2rb (relative) | `traffic_days` | 22 | 1 / 3 | 95% | 95% | - |

- **Marginal quantile intervals** (101 stored quantiles of `traffic` and `lag_traffic`): every
  interval holds at least 10 stores today, because 1% of 15,384 rows spans many stores (raw:
  minimum 10, median 56; relative: minimum 22, median 76). The tails do not: 6 stores lie above
  the last stored quantile of the raw `traffic`, 27 of the relative one. Under entity counting
  the raw upper clip level moves inward; the relative one holds.
- **The relative fill pools across entities**, so its stored objects have three times as many
  stores behind them as the raw fill's (median leaf 32 against 10 to 11.5).
- **A defect of the prototype that is a lesson for the implementation:** in F2rb the discrete
  state `traffic_days` was filled relative to its level; a store's mean days open (6.97, 6.98...)
  makes the ratio name the store, and 95% of its leaves hold fewer than 10 stores. Decision 4
  excludes discrete states from the relative fill; an entity-specific transform of a column is a
  quasi-identifier, and the support layer catches it only if it counts entities.
- **The conditioning columns' own trees** are 347 of F2sl's 385 leaves and 352 of F2rb's 374:
  the fill never draws them, so the implementation fits them as stumps (step 2 of section 15).
- **Emulation** (`--emulate`: every tree's leaves collapsed until each has 10 distinct stores;
  cells, blocks and marginals not emulated; the fit is otherwise the same): F2rb's chain goes
  from 374 to 28 leaves (the drawn columns' 14 leaves have at least 13 stores). On `retail`,
  five seeds:

| `retail` `traffic` | source | F2rb | F2rb, leaves of 10 stores | F2sl | F2sl, leaves of 10 stores |
| --- | --- | --- | --- | --- | --- |
| spread | 3.82 | 3.85 | 3.73 | 3.81 | 4.75 |
| within CV | 0.296 | 0.286 | 0.282 | 0.293 | 0.341 |
| step | 0.060 | 0.060 | 0.074 | 0.061 | 0.059 |
| lag-1 | 0.855 | 0.885 | 0.854 | 0.903 | 0.914 |
| max / entity median | 5.02 | 3.18 | 3.02 | 5.98 | 4.87 |
| level KS | - | 0.131 | 0.330 | 0.113 | 0.106 |
| zero rows / zero after zero | 0.005 / 0.52 | 0.007 / 0.56 | 0.004 / 0.52 | 0.005 / 0.59 | 0.005 / 0.53 |
| total: lag-1 | 0.720 | 0.849 | 0.887 | 0.887 | 0.870 |

  Counting entities costs F2rb its level distribution (KS 0.13 to 0.33) and some of the step
  (0.060 to 0.074), and costs the raw fill its spread (3.81 to 4.75); dynamics and outages hold.
  The emulation collapses whole subtrees; the support layer of ADR-0029 may coarsen more finely
  (a leaf pooled with its sibling only), so these are a bound, not a forecast.

**The implementation, both arms (step 4, 2026-11-28; `retail`, F2rb, effort `balanced`,
seeds 0 to 2, `.work/scratch/diag_step.py`).** The emulation under-predicted the price.

| `retail` `traffic` | source | prototype F2rb | emulation, leaves of 10 stores | implementation, rows counted | implementation, entities counted |
| --- | --- | --- | --- | --- | --- |
| step | 0.060 | 0.060 | 0.074 | 0.061 | 0.111 |
| lag-1 | 0.855 | 0.885 | 0.854 | 0.889 | 0.792 |
| spread | 3.82 | 3.85 | 3.73 | 3.57 | 3.53 |
| max / entity median | 5.02 | 3.18 | 3.02 | 3.79 | 3.67 |

Where the price is (a diagnostic, never shipped: counting switched back to rows for one class
of stored object at a time, the rest counted in entities): leaves 0.109 / 0.795 (step / lag-1),
cells and rests 0.111 / 0.783, density blocks 0.111 / 0.792, the unit-thinned quantile grids
0.111 / 0.792, **local lines 0.061 / 0.899**; cells, blocks and lines together 0.060 / 0.885.
The whole cost is the local lines: under privacy units the chain fits no line in a leaf at all
(ADR-0029: a least-trimmed-squares line may follow the rows of a few units), so the relative
traffic is drawn from a leaf's density around a constant instead of along its lag. That is
cruder than the rule requires: a leaf of the fill already holds at least `m` entities, and a
line whose kept (untrimmed) rows come from at least `m` entities summarises no single entity.
The finer form, proposed and not implemented: keep a leaf's line when the rows its trimmed fit
keeps come from at least `m` units, else no line. On `retail_tx` the same cost is larger (step
0.142 and 0.153 against 0.060 and 0.077, lag-1 0.55 and 0.56 against 0.86); not diagnosed.

**The rule for local lines under units (ruling of 2026-11-28, built; ADR-0029 section 4).** A
leaf's line is kept when (i) the rows its trimmed fit keeps come from at least `u_min` units
and (ii) the `u_min - 1` units that hold the most of those rows hold at most half of them
(`LINE_TOP_SHARE = 0.5` in `models/chain.py`); else the leaf has no line, as before. The
chain's fit state records every line considered (the rows its trimmed fit kept, their units,
the share, the verdict) and the support audit checks every stored line of a unit fit on
those rows (kinds `local_lines`, `line_shares`). Rows counted nothing changes (the hash check
on default, fast and strict fits, the golden test).

Planted tests. *Chain* (`tests/unit/test_chain_unit_lines.py`; one leaf, latent scores,
plants on `y = 2.5 x` exactly, ordinary units on `y = 0.5 x` plus noise): `k` = 1, 3, 9
plants of ordinary size among 60 units move the stored model towards them by about their
share of the rows (pull 0.02, 0.04, 0.10 of the way at shares 0.017, 0.05, 0.15), as any
regression over the rows does, the linear base included, rows counted or units counted; the
line kept under units is the row-counted fit's, and the plants' line is not generated more
often than without plants. Plants holding 60% of the leaf: rows counted the line follows them
(pull 0.96 to 0.99); units counted the trimmed fit keeps rows of 30 to 39 units ((i) holds) of
which the 9 largest hold 0.89 to 0.94 ((ii) withdraws the line). `2 u_min` plants holding half
the rows: the line is kept (60 units, share 0.29) and follows them (pull 0.65), where the rule switches on. *What
the rule does not give*: a slope equal to the one without plants. A fit that uses the plants'
rows moves by their weight; the rule bounds the weight of fewer than `u_min` units in a line
to half of the rows that decide it. Measured over shares and numbers of plants
(`.work/b2/probe3.py`, not committed): at 40% of the leaf's rows 9 plants pull the model 0.40
of the way (through the linear base: no line is fitted) and 3 plants 0.31 (a kept line, share
0.46); at 50% one plant and 9 plants lose the line by (ii), 15 and 20 plants keep it.
By the arithmetic of (ii), `u_min` units alone never keep a line (the largest `u_min - 1` hold
at least `(u_min - 1) / u_min` of the rows). *Fill* (`tests/panels/test_fill_lines.py`;
`retail` with `k` = 1, 3, 9 stores alternating between 1.3 and 0.7 of their level, every row
on `r_t = 2 - r_{t-1}`): no stored line along the lag has a slope below 0.5 (theirs is -1);
every stored line has the rule behind it; the alternating rows of the output are 0.0005,
0.0015 and 0.0044 of all rows against 0.0095, 0.0285 and 0.0855 in the planted source (0.0001
without plants), and the same before the rule (0.0008, 0.0016, 0.0045): they come from the
leaves' densities, not the lines.

The price after the rule (`internal/measurements/0.4-panel-fill/lines_fill.py`,
`results-lines.jsonl`; F2rb, fit seed 1, `balanced`, seeds 0 to 4; the arm before the rule is
the run labelled `final` in `results-fill.jsonl`):

| | source | prototype F2rb (rows) | rows counted | entities, no line (before) | entities, the rule (after) |
| --- | --- | --- | --- | --- | --- |
| `retail` `traffic` step / lag-1 | 0.060 / 0.855 | 0.060 / 0.885 | 0.061 / 0.890 | 0.112 / 0.789 | 0.062 / 0.898 |
| `retail` spread, level KS | 3.82 | 3.85, 0.131 | 3.64, 0.114 | 3.62, 0.112 | 3.76, 0.121 |
| `retail` total lag-1 | 0.720 | 0.849 | 0.798 | 0.722 | 0.805 |
| `retail_tx` `traffic` step / lag-1 | 0.060 / 0.855 | 0.061 / 0.884 | 0.061 / 0.890 | 0.142 / 0.551 | 0.061 / 0.883 |
| `retail_tx` `transactions` step / lag-1 | 0.077 / 0.855 | 0.078 / 0.870 | 0.079 / 0.875 | 0.153 / 0.562 | 0.079 / 0.867 |
| `retail_tx` total lag-1 | 0.720 | 0.860 | 0.860 | 0.570 | 0.848 |
| `two_kind` `sales` step / lag-1 | 0.045 / 0.873 | 0.045 / 0.853 | 0.044 / 0.849 | 0.044 / 0.849 | 0.044 / 0.849 |
| `two_kind` `staff` lag-1 | 0.918 | 0.849 | 0.915 | 0.652 | 0.823 |

Leaves of the drawn columns and their lines (after):

| fixture | column | leaves | line candidates | kept | lost by (i) | lost by (ii) | kept: entities (min / median) | kept: largest 9 share (median / max) | lost: (entities, share) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `retail` | `traffic` | 9 | 7 | 5 | 0 | 2 | 61 / 93 | 0.20 / 0.36 | (13, 0.87), (35, 0.61) |
| `retail_tx` | `traffic` | 9 | 5 | 3 | 0 | 2 | 73 / 108 | 0.15 / 0.31 | (10, 0.97), (32, 0.57) |
| `retail_tx` | `transactions` | 9 | 2 | 0 | 0 | 2 | - | - | (13, 0.69), (14, 0.88) |
| `two_kind` | `sales` | 5 | 0 | 0 | 0 | 0 | - | - | - |
| `two_kind` | `staff` (its copy residual) | 19 | 6 | 1 | 2 | 3 | 50 | 0.30 | (7, 1.0), (7, 1.0), (10, 0.95), (11, 0.90), (19, 0.63) |

The price of entity counting on `retail` and `retail_tx` is gone: step and lag-1 within 0.01
of the row-counted fill on every series (the `retail_tx` excess of the record before was the
same withdrawn lines). Condition (ii) withdraws 4 of `retail_tx`'s 7 line candidates and 2 of
`retail`'s 7 (none by (i)); each withdrawn line's kept rows come from 10 to 35 entities of
which 9 hold 0.57 to 0.97. On `retail_tx` `transactions` no line is kept and its step and
lag-1 still match (0.079 / 0.867 against 0.079 / 0.875 rows counted): it follows `traffic`
through the plan's ratio. `two_kind` `staff` keeps a price (lag-1 0.823 against 0.915 rows
counted); see the diagnosis below. The constant one half is the integrator's (brought with
these counts).

**Diagnoses after the rule (step 4b; diagnostics in `internal/measurements/0.4-panel-fill/diag-4b/` (`diag_staff.sh`, its log, `staff_change.py`, `staff_struct.py`): switches that
count one class of stored object in rows, the rest in entities, as above).**

- *`retail_tx`* (step 0.142 and lag-1 0.551 before): gone. Its excess was the withdrawn lines
  as on `retail`; after the rule 0.061 / 0.883 and 0.079 / 0.867 against 0.061 / 0.890 and
  0.079 / 0.875 rows counted.
- *`two_kind` `staff`* (lag-1 0.918 in the source, pooled over kinds and dominated by the 45
  hypers: 0.919 among hypers, 0.692 among the 75 kiosks; the 0.2 model 0.903; F2rb rows
  counted 0.915, entities before the rule 0.652, after it 0.823; hypers 0.832, kiosks 0.780).
  What the fill makes of it: `staff` is relative (`staff / lvl_staff`) and the plan makes it a
  near-copy of `lag_staff` (ADR-0021): "the same as last week" is the missingness of the
  latent `__copy__staff`, a new value is drawn from the latent. In the source hypers change on
  74% of weeks by 1.6 staff on average (a change of 4 or more on 2.6% of weeks), kiosks on 3%,
  always by one. Entities counted, the latent has 19 leaves (57 rows counted) and keeps one
  line of six candidates (27 lines rows counted), its missingness 12 leaves (50); a hyper's
  change is drawn too large (mean 2.1 to 2.3, 4 or more on 8% to 9% of weeks; rows counted 1.64
  and 2.1%), which is what costs its lag-1. One class at a time counted in rows, the rest in
  entities (pooled lag-1, five seeds): leaves 0.718, cells 0.819, blocks 0.811, grids 0.782,
  cells, blocks and lines 0.604, every candidate line kept 0.658, (i) off 0.823, (ii) off
  0.813. No single class restores it, and keeping the withdrawn lines makes it worse (they
  follow 7 to 19 entities). What also differs: rows counted, the latent's marginal keeps atoms
  (a `mixed` marginal) that entity counting cannot keep, because a hyper's relative staff
  `k / lvl_staff` is a value of that one shop: the relative form of a small-integer series
  turns its lattice into values that name the entity (the defect of 8.6's `traffic_days`, in
  a column with too many values to be a discrete state). Kiosks show the other half: a changed
  kiosk is drawn 4 to 9 staff away in both arms (source: always one), a pooled leaf's change.
  *Proposal, not built*: fill a whole-number series whose changes are small integers (most
  rows change by 0 or a few units) in its difference form: the change `y_t - y_{t-1}` as a
  discrete state of the fill (its values 0, +-1, +-2 held by many entities, as every stored
  value must be), drawn given the level, the attributes and the lag, and `y_t = y_{t-1} +
  change`; persistence is then exact by construction and nothing stored is one entity's value.
  The trigger would be measured, not chosen here (share of rows with a change of at most two
  units, the level's spread); a fabricated check on `two_kind` and on a small-count panel
  (`tickets`, which must not take the form) before any development panel.

### 8.7 The engine findings on the prototype
`python benchmarks/panels/gridfill_proto/findings.py` (fabricated, 60 entities by 120 months;
D: 10 entities), three seeds, means:

| finding | measure (source) | 0.2 panel model | F2 | F2s | F2r | F2rb |
| --- | --- | --- | --- | --- | --- | --- |
| A | entities with more than one `vent` value (0) | 0.594 | 0 | 0 | 0 | 0 |
| A | entities with a nonzero `vent` (0.10) | 0.600 | 0.972 | 0.972 | 0.972 | 0.972 |
| B | rows breaking total = acc + sen (0) | 0.302 | 0.101 | 0.115 | 0.383 | 0.384 |
| C | `retailers` empty before 2019 (1.0) | 0 | 1.000 | 0.646 | 0.691 | 0.691 |
| C | `retailers` empty from 2019 (0) | 0 | 0 | 0.361 | 0.361 | 0.356 |
| D | periods not in the calendar, 10 entities (0) | 0 | 0 | 0 | 0 | 0 |
| A to D | repeated (entity, period) cells (0) | 0 | 0 | 0 | 0 | 0 |

The fixtures are built in `findings.py` after the report's descriptions (A, B and C differ from
`engine_findings_0.2.py` in the noise of `beds`); `engine_findings_0.2.py` itself, rerun on this
branch, gives the report's values (A 0.617, B 0.268, C 0.0, D 0.974 and 0.0). A: constant by
construction; the zero mass is lost on a 60-entity table (7.8). B: kept by no fill of the
prototype (7.6). C: kept only with the position in the window (7.7). D: gone by construction.

## 9. Requirements, and the test that shows each

| requirement | given by | shown by |
| --- | --- | --- |
| one row per (entity, period); no impossible period (finding D) | construction (decision 1) | `grid` (`dup_share`, `impossible_share`) 0 on every fixture, seed and benchmark table; findings fixture D (10 entities by 120 months): 0 under every variant. The ordinary table model's off-cadence dates on small tables (D) are out of scope here: they belong to the row-level path's date marginal |
| an entity-constant column stays constant (finding A) | attributes in the entity table (decision 2) | findings fixture A: share of entities with more than one value 0 (0.2: 0.59); the zero mass needs the named addition of 7.8 (share of entities with a nonzero value, 0.10 in the source) |
| identities between measures (finding B; the benchmark's rules) | structure planned on raw columns (decision 5) | findings fixture B: broken share 0 (prototype: 0.10 to 0.38, not implemented); the benchmark's `rules` |
| a block of empty periods (finding C) | column windows and the year of the window (decision 7) | findings fixture C: empty share 1.0 before, 0.0 after |
| measures tied by a ratio (transactions within 2% to 150% of traffic) | the plan's ratio (ADR-0023) on the raw columns when detected or declared; a declared bound on the ratio by redraw | `retail_tx` `ratio_out` 0 (prototype without it: 1.8% F2s, 1.0% F2r, 1.2% for 0.2) |
| outages (runs of zero periods) | the zero atom and lag 1 (section 8.4), when the zeros are at least 0.5% of the rows and `m` entities | the benchmark's `outage_entities`, `outage_rows`; `panel.zero_runs` |
| partial periods | not under `standard` when each partial value has fewer than `m` rows (pooled, as in 0.2) | `panel.state` |
| categorical columns over time | yes (`promo`: label shares and change rate kept, 0.160 against 0.161) | `panel.switch`; the benchmark's detectors on the columns the output has |
| two kinds of entity | the entity table from 100 entities (7.8); the relative fill keeps an entity in its kind (7.4) | `level_ks`; the `entity` detector; `two_kind` fixture |
| **period totals across entities** (the benchmark cannot see them) | partly: each entity's row follows its own previous period, nothing couples entities within a period. **Named addition:** a period shock (the composition-adjusted time effects' residual as an AR(1) shared by all entities, ADR-0026 proposed work 2), drawn per period, one more conditioning column | fabricated: `panel_checks.py`'s `tot_step` and `tot_lag1` on every fixture (prototype: lag-1 of the weekly total 0.85 for F2rb and 0.87 for F2s on `retail`, against 0.72 in the source and 0.94 for 0.2; on `branch` 0.80 against 0.89 and 0.75; the median change of the total within 0.003 of the source on every fixture); `panel.total_step`, `panel.total_lag1` |
| **two tables at one grain** (the benchmark cannot see it) | the join, fit, split recipe of guide page 10 applies unchanged: both measures in one row frame, their tie through the plan | fabricated: `retail_tx` (the grid of both outputs, `ratio_out`); the multi-table feature is later work |
| **forecasting mode** (`periods=N` after the window; the benchmark cannot see it) | the season position repeats; the year is held at its last value; entities alive at the end continue | fabricated: `forecast.py` (section 8.2): step, within CV, largest over median and level shift of the added periods against the source's last periods |

## 10. Tables, the choice of variant, and the rule to become the default

Fixed before any grid-fill number exists on a development panel.

### 10.1 Which tables are used for what (fixed 2026-11-28, before any run)
- **Tuning:** the fabricated panels and two development panels only, `ebrp-library` (few
  entities) and `ny-nursing` (weekly, three rules, zero runs, an entity-constant column). The
  variant is chosen there.
- **Judgment:** `co-retail`, `ct-prison`, `eurostat-nights`, `fdic-banks`, `tx-beverage`, run
  once with the chosen variant when the implementation is complete, under the protocol
  unchanged (a rerun after a bug fix is stated with the bug).
- **Sealed:** the three sealed panels, opened once at the release gate by someone else.
- Every number in this record is on fabricated panels.

### 10.2 Choosing the variant (tuning tables and fabricated panels)
Gates on the fabricated panels first: the grid; ADR-0026's 20-seed runaway test on its five
fixtures; findings A to D (section 9); the share of generated entities closer to a training
entity than to any holdout entity at most `0.5 + 1 / sqrt(n)` (two binomial standard errors)
on `retail`, `two_kind` and `temperature`. On the fabricated panels F0, F1, F2, F3, F2s and
F2sl fail the runaway or the trajectory gate (sections 7.3, 7.4, 8.2); the candidates are the
corrected design with the lag (F2rb, decision 3) and the same without the lag (call it F1rb,
the lag ablation the benchmark still has to measure). The prototype's F2rb passes the grid,
runaway and trajectory gates and fails findings B and C and the zero mass of A, because it
lacks decisions 5 and 7 and the named addition of 7.8: the implementation must pass all of
them before a development panel is run. On `ebrp-library` and `ny-nursing`, paired over seeds 0 to 2 with the protocol's
section 7: **F1rb is chosen only if its `window` excess is not worse than F2rb's on either
table; otherwise F2rb.** Nothing else is tuned on those two tables beyond making the
implementation work, and each change made after looking at them is listed in the record of the
judgment run.

### 10.3 Becoming the default panel path
The chosen variant ("fill") against **both** 0.2 methods ("table", "panel"), on the seven
development tables, three seeds, paired by seed, the protocol's section 7 (better: mean
difference of the excess below zero, at least the floor and more than two standard errors;
worse: the same above zero; floors 0.02 for AUCs and distances, 0.05 for
`change_size_logratio`, 0.01 for outage and gap shares and membership, 0.001 for grid, rule and
domain shares). Because the two tuning tables were looked at, **every majority below must also
hold on the five judgment tables alone** (three of five).

| # | measure | the fill must be |
| --- | --- | --- |
| 1 | grid (`dup_share`, `impossible_share`) | 0 on all seven tables, every seed |
| 2 | attribute coverage | 100% on every table with attributes |
| 3 | `rules` | not worse than the table model on any table with scored rules (co-retail, ct-prison, fdic-banks, ny-nursing) |
| 4 | `domain` (negative, non-whole, outside) | not worse than the table model on any table |
| 5 | `row_hgb` | not worse than the table model on a majority (4 of 7), and better than the panel model on at least 4 of 7 |
| 6 | `row_lgbm_all` (attributes included) | not worse than the table model on a majority |
| 7 | `window` | better than both on a majority, worse than neither on any table |
| 8 | `entity` | worse than neither on any table where it is scored |
| 9 | `acf_lags`, `change_ks`, `icc`, `level_ks`, `season_rms`, `lifetime_ks`, `gap_share` | not worse than the panel model on more than one table, each |
| 10 | `outage_entities`, `outage_rows` | better than the panel model on ny-nursing and tx-beverage (off by 0.31 there), not worse elsewhere |
| 11 | `entity_mia` | inside its permutation band on every table |
| 12 | `row_mia` | not worse than the panel model on any table (ct-prison: the table model's 0.960 must not come back; the panel model's 0.553, interval 0.542 to 0.564) |
| 13 | trajectory and n-gram exposure (protocol version 2) | not worse than the panel model on more than one table |
| 14 | `fit_s` | at most three times the panel model's on every table; `generate_s` reported |

What this adds to the first draft of the rule: the majorities must hold on the judgment
tables alone; `row_lgbm_all`, `entity`, `change_ks`, `icc`, `season_rms`, `outage_rows`,
`domain`, the exposure measures and a cost ceiling are added; nothing was loosened. Two limits
of the rule, stated in advance: on ct-prison real holdout rows score 1.000, so `row_hgb` cannot
separate methods there (an unchanged table counts against a majority); on ebrp-library the
entity membership band is wide (half-width 0.36) and the window detector's seed spread reaches
0.25, so those two measures say little there.

If all fourteen hold, the fill is proposed as the default, a release decision. If not, the fill
ships as `model="fill"` and the 0.2 panel model stays the default, and the record says which
rows failed.

## 11. Format and compatibility

- **Panel section format 3** (`manifest.temporal.format = 3`, `model = "fill"`): the skeleton
  parameters (as format 2, plus column windows), `entity_component` and `fill_component` (each
  a model block in the shape of `manifest.model`: column schemas, marginals, encodings,
  missingness, joint, structure, constraints; arrays under `temporal.entities.` and
  `temporal.fill.`, the way a structured mixture embeds its components, ADR-0025),
  `conditioning` (the columns and their roles), `relative` (the mode per column), the plan's
  computed columns, the panel targets and the description.
- **`requires`** (ADR-0028) gains `panel_format_3`: an engine of 0.2 or 0.3 refuses the file at
  load ("read it with ectype 0.4 or later") instead of generating it with another model.
- **Formats 1 and 2 load and generate with their own models** (release promise 1), as now;
  their tests (`tests/panels/fixtures/retail-panel-0.1.1.dfp` and the format-2 fixtures) stay.
- The flat model of the fingerprint is unchanged by a temporal fit of any format.

## 12. What changes for a user

| change | for whom | recommendation (a release decision) |
| --- | --- | --- |
| `temporal={..., "model": "fill"}` (CLI `--temporal time=COL,entity=COL,model=fill`) fits the fill; without `model`, the 0.2 panel model (`"ar"`) is fitted, as now | everyone who confirms a panel | keep `"ar"` the default until section 10.3 holds; then switch in a minor release, stated in the changelog, since it changes output |
| a fill section's output has every column: attributes and categorical columns as well as the numeric ones | `generate_temporal`, `ectype timeseries` on a fill section | yes; it is the point of the design |
| default value columns for `model="fill"`: every feature column except the entity and the time; constant-within columns become attributes (today they are left out) | fill fits | yes |
| fit time: three table-model fits instead of one table model and the 0.2 model (section 8.5) | fill fits | accept; the profile output says it |
| generation time: sequential over periods (seconds instead of hundredths, section 8.5) | fill sections | accept; the progress callback reports periods |
| the suggestion's `grid_note` names the fill when it is the default | everyone, after a default switch | yes |
| `validate` recognises fill output with attributes and categorical columns | fill sections | yes |

Not changed: `Profiler(temporal=...)` with format-2 output, `generate_temporal`'s request and
defaults (the source's shape), `ectype timeseries` and its options, `Generator` on a panel
fingerprint, formats 1 and 2.

## 13. Alternatives rejected

- **(b) Improve the dedicated panel model.** Each missing piece is a new model inside it: a
  chain per categorical column, a count model, quantile or mixture levels for two kinds, tied
  measures, attributes, blocks of empty periods. The table model has them already, and the
  benchmark shows what (b) starts from: rows detected at a median of 0.996, rules broken on
  18% to 99% of rows, attributes 0%.
- **The middle way** (the 0.2 model for numeric columns, the table model for the others given
  them). The numeric columns are where the 0.2 model's rows are detected and its rules broken,
  so it keeps that weakness where it matters most; dependence runs one way only (a promotion
  week cannot raise traffic); two privacy rule sets per panel.
- **A wide pivot** (one row per entity, a column per period and measure). 147 weeks times two
  measures is 294 columns on 111 rows: no quantile, leaf or cell would have `m` rows under
  `standard`; unbalanced panels need a missingness column per period; another window length is
  another table.
- **Sampling time as a column** (the ordinary path): the grid breaks (58% to 64% of rows repeat
  a cell on the benchmark).
- **F3: the 0.2 global component as a conditioning column.** No better than the calendar on
  the fixtures, fails the runaway test on `retail` (2.95) and `retail_tx` (8.31), and on a
  panel with a trend it is a monotone function of the position in the window, which reopens
  section 7.3. It also ties the fill to a second model's fit.
- **The position in the window** (F0, F1, F2): lets the trees learn individual courses (7.3).
- **No level** (F2n): entities forget who they are (8.2).
- **A raw fill** (F2, F2s, F2sl): fails the runaway test (7.4).

## 14. Risks

- **Entity-counted support may leave the fill coarse.** On `retail` half of a raw fill's leaves and a fifth of the relative fill's have fewer than 10 stores behind them; collapsing them to 10 cost the relative fill its level distribution (KS 0.13 to 0.33) and some step (section 8.6). On a panel with fewer entities the fill is coarser still. The tuning tables measure it on real panels (ebrp-library has 10 training branches: every leaf of its fill holds all of them).
- **The relative fill and structure meet at one place** (decision 5): a computed column is
  computed after the back-transform, so its own dynamics are whatever its parts give; on a
  table where the computed column is the one with the clean course (a total of noisy parts)
  that may be worse than filling it. The benchmark's ct-prison rule shows it.
- **Sequential generation time** grows with the periods (a fixed cost per period, about 9 ms
  on the fixtures) and the rows: a 10-year daily panel is 3,650 steps.
- **Lag 1 only.** A seasonal lag and longer memory are not inputs; a count with a persistent
  rate keeps less persistence than the source with a raw fill (`tickets` lag-1 0.04 against
  0.11), though the relative fill keeps it (0.12).
- **Small entity tables** (7.8): below 100 entities every level is a coarse summary; a
  zero-inflated attribute needs the named addition.
- **Composition of the training sample** (ADR-0026, BLS): the generated population follows the
  training entities' mix of kinds; membership across splits shows it, as for 0.2.
- **Shrinkage towards one mean** on a population of two kinds pulls the kinds together a little;
  with `tau^2` large (`two_kind`) the factor is near 1.

## 15. Implementation plan

Each step merges on its own with its tests.

| # | step | output change | size |
| --- | --- | --- | --- |
| 1 | `ChainCopula.sample_given` and `prefix_of`, `MixedEncoder.encode_columns`; the bit-for-bit identity test on three fixtures; refusals (not a prefix, a conditional parent outside it) (done: `tests/unit/test_chain_conditional.py`) | none (new methods only) | S |
| 2 | conditioning inputs: an internal `conditioning=` for fitting a frame, passed to every detector as excluded targets, the conditioning columns' trees as stumps; tests that a level is never a function target and a day of the year never a transform target (done: `Profiler._fit(df, conditioning=...)`, `tests/unit/test_conditioning_inputs.py`) | none (no caller yet) | S |
| 3 | `temporal/skeleton.py`: grid, lifetimes and gaps moved out of `PanelModel` unchanged, column windows added (unused by format 2); format-2 output byte-identical on the panel fixtures (done: `tests/panels/test_skeleton.py`, `tests/panels/test_panel_output_hashes.py`) | none | S |
| 4 | the fill: entity component (shrunk levels, atoms kept on small entity tables), the plan on raw columns, the relative fill, the fill component, the generation loop with entity blocks, section format 3, `requires`, `model="fill"`; tests: grid on every fixture and seed, serial against parallel generation byte-identical, formats 1 and 2 unchanged, findings A to D fixtures, the runaway test, the stored-objects test of ADR-0026 extended to both components (3, 10 and 111 stores). **Needs ADR-0029's support layer** (and ADR-0031's remainder rule): the fill is fitted with entity-counted support from its first commit | new option only | L |
| 5 | validation: the new targets, recognition of fill output, the row-level targets on panel output | none for format 2 | M |
| 6 | protocol version 2 (the exposure measures and attribute coverage as stated extensions), frozen; the tuning run on ebrp-library and ny-nursing (section 10.2); then the judgment run on the five tables (10.3); the record | none | M |
| 7 | named additions, each with its fabricated measure first: the period shock; an outage state if the benchmark's outage measures say so; the year of the window if 10.2 leaves finding C open | the fill's output | M each |
| 8 | the default switch, if section 10.3 holds and the release decision says so: changelog, guide page 10, the suggestion's text | the default | S |

## 16. Review (2026-11-28): what is accepted, and what the review changed

Checked at review, independently of the prototype's own record: the numbers of section 0
against the baseline's result lines (means over seeds recomputed from
`benchmarks/panels/results-panelbench-0.2.jsonl` for eleven measures on all seven tables: equal
to the printed digits); the `retail` row of section 8.3 for F2rb (rerun: spread 3.845, step
0.060, lag-1 0.885, largest over entity median 3.182, lag-1 of the weekly total 0.849); the
20-seed runaway test on `retail_tx` for F2s and F2rb (rerun: 6.54 and 1.57 against 0.87 and
0.99). Not rerun at review: the trajectory shares, the support emulation, the findings table,
the forecasts.

**Accepted.** Decisions 1 to 6 and 8 to 10; the relative fill with lag 1 and shrunk levels
(F2rb) as the design, with the fill without the lag (F1rb) as its only ablation (10.2); the
tables of 10.1; the rule of 10.3 with the additions below; the implementation plan, steps 1 to
3 at once (they change no output and need neither ADR-0029 nor ADR-0031), step 4 after
ADR-0029's support layer is merged.

**Changed or made precise by the review.**

1. **Protocol version 2 is frozen before the first fill number on any development panel, the
   two tuning panels included** (plan step 6 moves before the first run of step 4 on a
   development panel). Version 2 is version 1 with added measures and nothing else changed;
   the whole 0.2 baseline is rerun under it, and every version-1 score of that rerun must
   equal the recorded baseline (a check of the rerun, stated in the record).
2. **Version 2 adds three things**: trajectory exposure and n-gram exposure (section 5), and
   **the total per period** (the median relative change of the per-period total of each
   measure and its lag-1 autocorrelation, as distances to the training panel's, with the real
   holdout entities as reference). The use this design is for needs plausible totals per
   period, and version 1 cannot see them. Rule 10.3 gains row 15: *period totals not worse than
   the panel model on more than one table*. The prototype's totals are the reason to measure
   and not assume: their change is right (within 0.003 of the source on every fixture) and
   their persistence too high on `retail` (0.85 against 0.72; the 0.2 model 0.94).
3. **Decision 7 in two parts.** Column windows (a block shared by all entities) are part of
   step 4. The year of the window as a conditioning column is a named addition (plan step 7)
   and not part of the first implementation: it is a coarse position in the window, which is
   what section 7.3 removed, so it enters only with entity-counted support in place and after
   passing the trajectory gate of 10.2 on the fabricated panels.
4. **The atom kept on a small entity table (7.8) follows ADR-0031's rule for stored counts.**
   An atom is kept only when at least `m` entities hold it, the rest is summarised only when
   the rest has at least `m` entities, and a rest below `m` is dropped: the atom's share is
   then stored as the whole. On finding A's fixture (54 entities at zero, 6 elsewhere, `m` =
   10) the expected output under `standard` is therefore every entity at zero (share of
   entities with a nonzero value 0, against 0.10 in the source and 0.97 for the prototype);
   under `research` the 0.10 is kept. The row for finding A in section 9 is read this way. The
   addition is confined to the entity component; the same change to the ordinary table
   model's small-table rule would alter its output and needs its own record and gate.
5. **A discrete state is never filled relative to a level** (decision 4, from the defect of
   8.6), and the implementation carries a test for it: no column of the fill frame is a
   transform of one entity's own summary unless the column is continuous and the transform's
   stored objects pass the entity-counted support audit.
6. **Entity-counted support is tested on the fill, not assumed from the layer**: the
   independent support audit of ADR-0029 runs on both components of a fill fit in the tests
   (3, 10 and 111 entities), with the panel's entity as the unit, and reports no stored object
   below `m` units.

**Left open, on purpose.** Whether the fill becomes the default panel path is a release
decision taken on the numbers of 10.3. The cost of entity-counted support on real panels
(section 14, first risk) is unknown until the tuning run.

## 17. Implementation of plan step 4 (2026-11-28, branch `panel-fill`)

`temporal={..., "model": "fill"}` (option; the 0.2 panel model stays the default):
`temporal/fill.py` and `temporal/fill_plan.py`, section format 3 with `requires:
panel_format_3`. Fabricated panels only; no fill number exists on a development panel.

- **What the fill counts.** The panel's entities, at every level except `research`, whatever
  the level counts for the rest of the fit, through ADR-0029's support layer
  (`Profiler._fit(units=...)`): the plan, the fill component and their stored objects. The
  entity component has one row per entity, so its rows are entities. The section says it
  (`counted`: `"entities"`, or `"rows"` under `research`) and so does its description.
- **The rulings on steps 1 to 3.** (1) the conditioning columns' trees are stumps (step 2);
  (2) their own categorical forest (step 2); (3) pseudonyms, reference keys, identifiers and
  constants are not conditioning inputs: an attribute of another role is drawn with the entity
  table and not given to the fill; (4) the simulations that draw without inputs are skipped
  in a fit with conditioning columns: calendar kernels and time-of-day maps are neither
  detected nor fitted, the entity-group check is not made (it writes a column note only); no
  simulation is drawn given conditioning rows; (5) `StructuredEncoder.encode_columns`; (6)
  `skeleton.column_windows` keeps a bound only with `m` entities alive on each side.
- **Review point 4** (atoms on a small entity table): finding A under `standard` gives every
  entity at zero, under `research` the share of entities with a nonzero value is kept.
- **Review point 5**: a discrete state (`panel_parts.discrete_state`) has no level and is
  never relative; `traffic_days` on `retail` is one.
- **Levels as scores; no stored number equals one entity's level** (section 5). Unit-level
  columns of the entity component store, where a stored number would be one entity's value,
  the midpoint of the two neighbouring entities' values, coarsened (positions in the
  distribution of levels, none equal to an entity's level); before that, the check found 2 to
  4 such numbers on six fixtures (column bounds) and 62 on `two_kind` (its level grid).
  `internal/measurements/0.4-panel-fill/levels_stored.py` (`levels-stored.txt`): 0 on every
  fabricated fixture but one week-of-year value 3 on `two_kind` that equals a staff level of 3
  held by fewer than `m` kiosks (the calendar's own number, not a level).
- **The table of section 8.3** for F2rb and F1rb as implemented, beside the prototype and the
  format-2 model: `internal/measurements/0.4-panel-fill/RESULTS.md`. F2rb is within the
  prototype's numbers on `temperature`, `tickets`, `branch`, `promo` and `two_kind` `sales`;
  on `retail` and `retail_tx` its step was about twice the source's and its lag-1 lower, the
  price of entity counting (section 8.6: the local lines); with the rule for local lines
  (built after this record, 8.6) both are within 0.01 of the row-counted fill. F1rb has no persistence (lag-1 near
  0 on every series, as rows independent given level and season must).
- **Exposure on fabricated panels (step 4b, with the rule for local lines; a record, not the
  judgment, which waits for protocol version 2).** `internal/measurements/0.4-panel-fill/
  exposure_fill.py` (`exposure-fill.jsonl`, `exposure-planted.jsonl`, the tables in
  `RESULTS.md`): trajectory exposure with the prototype's `trajectory.matrix` and
  `trajectory.nearest` unchanged, n-gram exposure as section 5 defines it (the prototype has
  no code for it; written there), training fixture seed 0, holdout seed 1, a fresh draw of the
  fabricating process (seeds 2 to 6) as the reference, fit seed 1, `standard`, seeds 0 to 4.
  Share of generated entities closer to a training entity than to any holdout entity, F2rb
  against the reference: `retail` 0.47 (0.44), `retail_tx` 0.49 (0.44), `temperature` 0.60
  (0.49; 30 stations), `tickets` 0.58 (0.63), `branch` 0.44 (0.45), `promo` 0.52 (0.55),
  `two_kind` 0.44 (0.47); every seed within the gate of 10.2 (`0.5 + 1 / sqrt(n)`: 0.60,
  0.68, 0.59 on `retail`, `temperature`, `two_kind`; F2rb's largest seed 0.54, 0.67, 0.51).
  F1rb 0.56, 0.57, 0.67, 0.58, 0.42, 0.50, 0.45 (`temperature` 0.80 on one seed); the 0.2
  panel model 0.52, 0.49, 0.57, 0.57, 0.46, 0.51, 0.29. n-gram exposure of F2rb at most 0.001
  on every fixture (-0.011 to 0.001; the reference at most 0.002, the 0.2 model 0.004 on `retail`); the measure is
  nearly saturated on these panels (99% of the holdout's 3-grams of deciles occur in the
  training panel), so it can only show a large excess. F1rb's is negative (-0.09 to -0.44; 0 on `tickets`):
  without the lag its courses jump between deciles and its 3-grams are rarer than real ones.
  The planted course (`retail`, one store ramping to ten times its level and back over the
  middle third of the window): no output entity of F2rb or F1rb has a ramp (middle third 2.5
  times the outer thirds) on any seed, nor has a fresh draw; the 0.2 model has one on one seed
  of five. The planted course's distance to the nearest output entity (140 common periods or
  more) is 1.10 for F2rb against 1.11 to the nearest entity of another fresh draw (F1rb 1.18,
  the 0.2 model 1.03, a fresh draw 1.01): no closer than an unrelated panel.
- **Attributes in the entity component (fix after the first tuning run, 2026-11-28; made
  after a look at a tuning table: a failure message, no fill score).** A declared
  attribute keeps the fingerprint's own column type in the entity component (before, the
  component's own fit on one row per entity typed a county column of many labels as free text and
  left it out, the fill conditioned on it, and generation raised on ny-nursing). Its labels
  are counted in entities there: a label held by fewer than `m` entities becomes the pooled
  label `__other__`, as in the table model's output, and appears neither in the output nor
  in the section (`tests/panels/test_fill_attributes.py`). A declared attribute the entity
  component still does not draw is not given to the fill, is named in the section's
  assumptions and diagnostics (`attributes_not_drawn`), and is absent from the output.
- **Open.** `two_kind` `staff` lag-1 0.823 after the rule for local lines (0.65 before it)
  against 0.918 (the 0.2 model 0.903; rows counted 0.915): diagnosed in 8.6 (a difference form
  for small-integer series proposed), not built; the
  panel targets of format 3 and the recognition of fill output (step 5).
- **The difference form, read on the tuning run (fourth round, 2026-11-28).** The condition
  set for building it: on a tuning table, the fill's lag-1 distance on a whole-number measure
  worse than the panel model's by the protocol's paired verdict (section 7). Read per measure
  from the committed lines of tuning run 2 (`internal/measurements/0.4-panel-fill/
  tuning_per_measure.py`, the table in `RESULTS.md`): it holds on one of the eight measures,
  ny-nursing `adhc_slots` (lag-1 distance 0.084, 0.081, 0.189 for the fill against 0.026,
  0.029, 0.008 for the panel model; excess d +0.096, se 0.041); unchanged on the two measures
  of ebrp-library and three of ny-nursing, better on `vent_beds` and `vent_beds_available`.
  The fill's lag-1 of `adhc_slots` is too high on two seeds (1.000 and 0.988 against 0.916
  and 0.907) and too low on the third (0.725 against 0.915), the opposite of `staff`. **Not
  built (integrator's ruling, 2026-11-28):** the difference form makes persistence exact by
  construction and is not the remedy for a series that is already too persistent. A
  fabricated capacity-like series (constant stretches, rare steps, zero for many entities) is
  diagnosed instead, without a remedy.

## 18. Implementation of plan step 5: validation of fill output (2026-11-28, branch `panel-fill`)

`fill_panel_targets` (`validation/panel.py`), stored as the section's `panel_targets` by
`pipeline._fit_fill_section`; `validate` (`validation/validator.py`). Format 2 is unchanged
(its targets, its validation, `tests/panels/test_panel_output_hashes.py`). Rulings of
2026-11-28 on the questions of this step: the row-level targets are the fingerprint's own
(Q1); the share rule, the totals, the entity metrics and `panel.constant` as below (Q2).

**Recognition.** `validate(fp, df)` takes `df` as fill output when the fingerprint's
section is a panel and `df` has exactly the entity, the time and the value columns the fill
returns (a declared attribute the entity component does not draw, `attributes_not_drawn`,
is not expected), and either those are not the table model's columns or `df` has one row
per entity and period; or with `output="panel"`.

**The report.** Structure: the checks of format 2 (columns in order, dtypes, `grid`,
`whole_numbers`, `sign`, row count) and `constant` (every declared attribute holds one
value per output entity; the source's own share is not stored). Calibration: the
fingerprint's table-model calibration targets on the output's rows. Sealed: the
fingerprint's sealed table-model targets on the output's rows, as for `Generator` output
(the targets every fingerprint of the table carries, counted as its level counts them: rows
under `standard` unless a privacy unit is set; nothing new is stored for them), and the
panel targets below; one Benjamini-Hochberg decision over both.

**The panel targets of format 3** are measured on the source rows (outage periods included),
counted in the panel's entities at every level except `research` (`counted`), every value
and standard deviation coarsened. `m` = `min_category_support`; a share's denominator and
numerator are rows, its entities distinct entities (the support layer's `Support.unit_count`).

| target | what is stored | counted | left out when | stored as 0 or 1 |
| --- | --- | --- | --- | --- |
| `panel.spread`, `.within`, `.step`, `.lag1`, `.peak` per numeric row column (not a state) | the value, its entity-bootstrap sd, `n` entities | entities with 3+ periods, at least `m` (as 0.2); the peak's clip bound with `m` entities at or beyond it (the support layer, entity as unit) | fewer than `m` such entities; a value not finite | never |
| `panel.state:<c>` (a discrete state) | share of rows at the dominant value, the dominant value | the share rule | the dominant value held by fewer than `m` entities (a stored value needs `m`), or the share rule leaves it out | 1 when fewer than `m` entities hold another value |
| `panel.range:<c>` | share of rows outside the stored range | the share rule | no range stored; the share rule | as the share rule |
| `panel.switch:<c>` (a categorical row column) | share of consecutive periods whose label changes | the share rule (pairs one period apart, the later row's entity) | the share rule | as the share rule |
| `panel.zero_runs:<c>`, `panel.zero_after:<c>` | share of rows in runs of 3+ zero periods; share of zero rows after a zero period | the share rule | the column's zeros held by fewer than `m` entities (as a column with none); the share rule | as the share rule |
| `panel.window:<c>:in`, `:out` (a stored column window) | share of empty cells inside and outside the window (the window itself is the section's) | the share rule | the share rule | as the share rule |
| `panel.total_step`, `panel.total_lag1` (first numeric row column) | median absolute change of the period total over its absolute median; lag-1 autocorrelation of the total, linear trend removed (the benchmark's definitions); sd from a moving-block bootstrap over pairs of periods | periods with at least `m` entities with a value and whose `m - 1` largest hold at most half of the absolute total (the local lines' form and constant) | fewer than `MIN_TOTAL_PAIRS` (10, the benchmark's own constant: a lag-1 autocorrelation on fewer pairs is noise) pairs of kept periods one period apart | never |

*The share rule* (`stored_entity_share`): the denominator's rows from fewer than `m`
entities: left out; the numerator's from fewer than `m` (none included): 0; the rows outside
the numerator from fewer than `m` (none included): 1; otherwise the coarsened share, when
the `m - 1` entities with the most numerator rows hold at most half of them, else left out.
A share stored as 0 or 1 has no spread (sd 0), so a target whose numerator comes from
`k < m` entities is the same stored target as one whose numerator is empty, and gives the
same verdict on the same output (`tests/panels/test_fill_validation.py`, a plant of 3 of 60
entities). A stopgap of release 0.3.1's stored-count form (rules 1 and 2 of its
`disclosure.stored_count`, over entities), confined to these targets (see *Merged with ADR-0031*).
The entity metrics are the released forms of 0.2 and no stronger: when 0.3.1's panel stage
is merged under this branch they take its entity forms (the `m - 1` most extreme entities by
rank only), like `fill._withdraw_bounds`.

On a panel where a few entities hold most of every period's total, every period drops out
and there is no totals target: the right outcome (a total that `m - 1` entities decide
describes them). `panel.ratio` (section 6): the plan of the implementation holds no ratio
pair (a ratio between row columns is a structure of the fill component on the relative
scale, not of the plan), so there is no ratio target; the plan's orderings are the
fingerprint's constraints and are checked as constraints. The fill component's own targets
stay dropped (`_store_component`).

Floors (`FLOORS_FILL`): those of format 2, and 0.02 for `panel.switch`, 0.01 for
`panel.zero_runs` and `panel.window`, 0.02 for `panel.zero_after`, 0.05 for
`panel.total_step` (an absolute log ratio, as `panel.step`), 0.02 for `panel.total_lag1`.

The section of format 3 gains `panel_targets`, so a fill fingerprint's content hash changes
with this step; no generated value does (nothing in generation reads the targets). The
structural checks of format 2 skip a column without a number (a fill's labels and
attributes; format 2 has none). Tests: `tests/panels/test_fill_validation.py` (recognition,
`constant`, counted in entities, the share rule, the plant of 3 against none, `research`);
the threshold reads are reviewed in `tests/privacy/test_support_coverage.py`.
Cost: measuring the targets adds about 7 s to a fill fit on the 360-entity weekly panel of
`internal/measurements/0.4-panel-fill/speed/perf_panels.py` (43 targets; the fit is about
33 s).

## Merged with ADR-0031 (2026-12-23)

The fill now stands on 0.3.3. What changed in it:

- The grid (`temporal/skeleton.py`, shared with the panel model) carries ADR-0031's guards, and
  the fill counts entities in them: rows off the cadence of fewer than `m` entities are left
  out, and the window is the periods in which `m` entities are alive. The rows left out are in
  neither component. Where no period has `m` entities alive (3 stores, 10 with late starts) the
  window counts rows, as the panel model's does at `standard`; the section says so
  (`diagnostics.window_counts`).
- A conditioning column whose other values hold fewer than `m` rows (in the rows the size rule
  of ADR-0029 leaves the fit) is a constant and conditions nothing.
- Both components are fitted by the 0.3.3 table model. With barely `m` entities the entities'
  levels, brought in by rank, are then a single level: at 10 stores all generated stores share
  it. Its stored location is moved off that store's own value, as the quantiles are.
- An attribute typed as text is still named and left out (the table model since 0.3 writes such
  a column as empty cells).

The figures in this record were measured before the merge; none was measured again.

## The judgment run (2026-12-24)

Run once, on the 0.4.0 candidate, with everything of 0.4 merged, after the tuning run was
repeated on the same code. The variant read from it is the fill with the lag: without the lag the
window detector's excess on `ny-nursing` is 0.49 against 0.32. All seven tables and three seeds
completed. The 1,734 values of the real-holdout reference equal the recorded baseline's.
+ better, = unchanged, - worse (`benchmarks/tools/fill_rule.py`, with the protocol's own
comparison code):

| row | measure | holds | reading |
| --- | --- | --- | --- |
| 1 | grid | yes | largest 0.0 |
| 2 | attribute coverage | yes | {'ny-nursing': 1.0, 'co-retail': 1.0, 'eurostat-nights': 1.0, 'fdic-banks': 1.0, 'tx-beverage': 1.0} |
| 3 | rules | NO | against table: ebrp-library n/a, ny-nursing -, co-retail =, ct-prison =, eurostat-nights n/a, fdic-banks -, tx-beverage n/a |
| 4 | domain | yes | negative worse on []; nonwhole worse on []; outside worse on [] |
| 5 | row_hgb | NO | against table: ebrp-library -, ny-nursing -, co-retail =, ct-prison =, eurostat-nights -, fdic-banks -, tx-beverage -; against panel: ebrp-library -, ny-nursing +, co-retail +, ct-prison =, eurostat-nights -, fdic-banks =, tx-beverage = |
| 6 | row_lgbm_all | NO | against table: ebrp-library -, ny-nursing =, co-retail =, ct-prison =, eurostat-nights -, fdic-banks -, tx-beverage - |
| 7 | window | NO | against table: ebrp-library =, ny-nursing =, co-retail +, ct-prison -, eurostat-nights +, fdic-banks =, tx-beverage -; against panel: ebrp-library =, ny-nursing +, co-retail +, ct-prison -, eurostat-nights +, fdic-banks =, tx-beverage - |
| 8 | entity | yes | against table: ebrp-library n/a, ny-nursing =, co-retail +, ct-prison n/a, eurostat-nights +, fdic-banks =, tx-beverage =; against panel: ebrp-library n/a, ny-nursing =, co-retail +, ct-prison n/a, eurostat-nights +, fdic-banks =, tx-beverage = |
| 9 | acf_lags, change_ks, icc, level_ks, season_rms, lifetime_ks, gap_share | NO | acf_lags worse on ebrp-library, ct-prison, fdic-banks, tx-beverage; change_ks worse on ebrp-library, ct-prison, tx-beverage; icc worse on ebrp-library, ct-prison, fdic-banks, tx-beverage; level_ks worse on ebrp-library, co-retail, ct-prison, fdic-banks, tx-beverage |
| 10 | outages | yes | outage_entities: ebrp-library =, ny-nursing +, co-retail =, ct-prison =, eurostat-nights =, fdic-banks =, tx-beverage +; outage_rows: ebrp-library =, ny-nursing +, co-retail =, ct-prison =, eurostat-nights =, fdic-banks =, tx-beverage + |
| 11 | entity_mia | NO | ebrp-library seed 0: 0.840, band 0.5 +- 0.321 |
| 12 | row_mia | yes | against panel: ebrp-library =, ny-nursing =, co-retail =, ct-prison =, eurostat-nights =, fdic-banks =, tx-beverage =; largest 0.662 |
| 13 | trajectory, ngram | yes | worse nowhere |
| 14 | fit_s | NO | largest ratio to panel ebrp-library 2.57, ny-nursing 1.42, co-retail 2.40, ct-prison 6.37, eurostat-nights 1.50, fdic-banks 1.99, tx-beverage 1.67 |
| 15 | total_change_logratio, total_acf1 | NO | total_change_logratio worse on ct-prison, fdic-banks; total_acf1 worse on ebrp-library, fdic-banks |

Rows 3, 5, 6, 7, 9, 11, 14 and 15 fail. By the rule the fill ships as `model="fill"` and the panel
model stays the default. Nothing was tuned after the run.

What it says:

- **It does what the design was for:** no impossible or doubled rows, every attribute, outages
  better on both tables that have them, whole entities better on two tables and worse on none,
  no exposure measure worse than the panel model's.
- **It does not beat the present models on the course over time.** Lags, steps, levels and the
  share of variance between entities are worse than the panel model's on three to five tables.
- **Row 11** fails on one seed of `ebrp-library` (10 training entities), where the table model
  and the panel model lie outside their bands as well (0.94 and 0.80, the fill 0.84).
- **Row 14** fails on `ct-prison` (15 entities): 6.4 and 6.2 times the panel model's time on two
  seeds, 0.7 on the third. The cause was not traced.
- **What the seven tables do not show:** entities of different seasons. On the fabricated panel
  of `tests/statistical/test_retail_shape.py` the fill keeps them apart and the panel model
  blends them.

A new attempt at the default needs a changed model, a new tuning run and fresh judgment tables:
these five have been seen.
