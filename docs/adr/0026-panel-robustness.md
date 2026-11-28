# ADR-0026: The panel model on ordinary business panels

**Status:** Proposed (2026-11-27). Panel sections are written as section format 2 (the
section's own `format` field); `FORMAT_VERSION` is not changed. Every addition is inside the
free-form `temporal` section and optional on reading (see *Format*). Behaviour changes for
fingerprints fitted with `temporal=` on a panel, and for `generate_temporal` and `ectype
timeseries` called with no window or size on a panel.

## Context

A user of 0.1.1 fitted the panel model (ADR-0020's confirmed path) on a weekly retail table:
111 stores over 147 weeks ending on a Saturday, about 15,500 rows, `traffic` and
`traffic_days` (both whole numbers). The table is unbalanced (about 7 late openers, a few very
short histories), traffic is right-skewed with stores about 3.3 times apart (90th over 10th
percentile of store means), within-store variation about 30%, strong persistence, 80 weeks of
zero traffic in runs (outages), and 18 partial weeks. The panel model generated about 10%
negative rows, a continuous and out-of-range `traffic_days`, entities drifting far out,
runaway spikes, and nothing in `ectype.validate` flagged it. A coding assistant that later
used the engine needed, first of all, exactly one row per store per week; row-level output
gave duplicate and missing store-week pairs.

The data is private and was never seen. Everything here is measured on fabricated panels
(`tests/panels/panel_tables.py`, seeded) and the measurement script
`benchmarks/panels/panel_checks.py`:

| fixture | rows | entities | what it is |
| --- | --- | --- | --- |
| `retail` | 15,384 | 111 | the reported table: lognormal store levels, multiplicative AR(1) noise (lag 0.97), 10 late starters (7 openers and 3 very short stores of 4, 9 and 15 weeks, one with 2 zero and 2 climbing weeks), 79 outage weeks in runs of 1 to 5, 18 partial weeks with proportionally lower traffic, `traffic` Int64, `traffic_days` Float64 holding whole numbers (a file that writes `7.0`) |
| `retail_tx` | 15,384 | 111 | the same with `transactions`, traffic times a conversion rate between 2% and 150% |
| `temperature` | 24,000 | 30 | daily temperatures by station: additive, symmetric, negative values ordinary, annual cycle |
| `tickets` | 15,000 | 50 | daily tickets per team: small Poisson counts, 30% zeros that are ordinary values |
| `branch` | 8,320 | 80 | weekly revenue (positive, skewed) and profit (a thin margin of revenue, changes sign) |

**What reproduced (0.1.1, seeds 0 to 4, `generate_temporal(mode="resample",
count_policy="natural")`).** Negative traffic on 10.6% of rows (8.7% to 12.2%; reported 9.6%).
`traffic_days` continuous on every row and outside 7 on 33% of them, up to 9.25 (reported:
8-day weeks on 2.9% after rounding). Spread of store means 4.8 against 3.8 in the source
(reported 21 against 3.3: the size did not reproduce; the direction did, and on `branch` the
spread was 15.4 against 3.8). GARCH persistence `alpha + beta` 0.9989 on traffic and 0.9989 on
`traffic_days`: an integrated variance. The stored slope standard deviation was 88 visits a
week, about four times the planted one. On `retail_tx` 0.1.1 also found a spurious 43.8-week
season. **What did not reproduce as reported:** a 2-point entity never got a slope in 0.1.1
(an entity needs `npar + 4` periods), but it did tilt the global time effects: the
two-way decomposition centred every entity's slope, the 2-point one's (+0.92 a week on the
log scale) included, which put a global trend of 0.008 a week (1.2 over the window) into the
log-scale fit before this record fixed it (section 3). The runaway values in the millions
need the log scale *and* the integrated GARCH together; with 0.1.1's raw scale the largest
value stayed below the source's.

## Decision

The default panel model is now the plain one the user built by hand (log scale, a level per
entity, persistent noise, outages and partial weeks left out, lifetimes), made safe; the
richer parts are options that must earn their place (section 8).

### A. The grid is a guarantee, and the default is the source's shape
- Panel output has exactly one row per (entity, period) by construction (rows are the cells of
  an alive mask). Internal gaps are generated only when the source has them, at the source's
  rate (`gap_rate`, stored when at least `min_category_support` periods are missing).
  `tests/panels` checks the invariant on every fixture for seeds 0 to 4.
- `generate_temporal(fp)` and `ectype timeseries FP -o OUT` with none of `mode`, `start`,
  `end`, `periods`, `n_rows` now give the source's shape for a panel: `mode="resample"` over
  the fitted window at the fitted cadence, `n_entities` from the source, `count_policy=
  "natural"` (`pipeline.default_request`). Before, they raised "new_period generation needs a
  length". A stated window or size is taken as stated: `periods=N` simulates N periods after
  the history for every entity, and `n_rows` must be a multiple of the entities (as before).
  `--count-policy` of `ectype timeseries` lost its fixed default so that this case can be
  told apart.
- Lifetimes are two independent flags, *starts late* and *ends early*, each stored as a share
  when at least `min_category_support` entities have it (else 0). Start and length fractions
  among them are stored as quantiles only with `3 * min_category_support` such entities;
  otherwise they are drawn uniformly over the window (an assumption, recorded). On `retail`,
  10 late starters are kept as a share of 0.090; the 3 early enders are fewer than 10 and
  are not generated. Generated rows: 15,783 (15,601 to 16,085) against 15,384, where 0.1.1's
  policy-clipped quantile lifetimes gave 16,282.

### 1. Scale, per value column, by a stated rule (`panel_parts.choose_scale`)
On the column's values with outage and partial periods left out:
- any negative value: **identity**;
- otherwise **log** (`log(y + offset)`) when both (a) the within-entity standard deviation
  grows with the entity's level (slope of log sd on log mean across entities with 8 or more
  values at least 0.5; when fewer than 5 such entities or levels too close to tell, (a) is
  taken as met) and (b) the pooled skewness is above 0.5 and smaller in absolute value on the
  log scale; else identity.
- `offset` is 0 when every value is positive; with ordinary zeros 1 for a whole-number column,
  else the policy's lower clip bound of the positive values.

Entity effects and noise are then multiplicative on a log column. Decisions on the fixtures
(elasticity, skewness raw / log): `traffic` log (1.12; 2.76 / 0.47), `transactions` log
(1.07; 5.95 / 0.32), `revenue` log (1.00; 1.30 / 0.31), `tickets` log with offset 1 (0.59;
1.79 / 0.38), `temp` identity (negative values), `profit` identity (negative values). The
choice, its reason and the evidence are stored per column (`columns`, `diagnostics.scales`).

### 2. Schema and rules at generation
- A whole-number column comes out as whole numbers in its stored dtype (`traffic_days` stays
  Float64 with whole values). A whole-number column whose stored upper bound is at most 50
  (`SMALL_COUNT_MAX`) is rounded at random (`floor(y + U)`), so consecutive small counts are
  not tied more often than counts are.
- A column with no negative value in the source has `lower = 0`. On a log scale with
  offset 0 that holds by the transform (0 rows touched on `retail`, `retail_tx`, `branch`);
  with offset 1 a back-transformed value can fall within one unit below zero and is set to 0
  before rounding (0.92% of `tickets` rows).
- **Discrete states** (`discrete_state`): a whole-number column with at most 12 values and one
  of them on at least 95% of the rows is drawn per row from the dominant value and the other
  values that have at least `min_category_support` rows each (the category rule); the rest
  are pooled away and not generated. Under `standard` the six values 1 to 6 of `traffic_days`
  (18 rows, at most 4 each) are pooled, so generated weeks are 7 days; under `research` they
  are kept (`test_research_policy_keeps_rare_state_values`). The description says this and
  names the option.
- **Rules** (`pipeline.enforce_rules`): every confirmed constraint and every suggested
  `bound` that held on every source row, on panel columns, is applied after generation. A
  bound (`col >= k`, `<=`, `>`, `<`) is applied by clipping to the bound; any other confirmed
  rule is evaluated and its violations counted in `last_generation["rules"]`. Clipping is
  chosen over a transform or a redraw because, after the scale rule, no fixture has a row
  that a bound changes (0 rows on every fixture, 5 seeds); it is a net under the transform,
  not the mechanism.
- The stored range is respected through the guards of section 5, which bound every value on
  the model scale (entity level within 3 sd, deviation within the deviation guard).

### 3. Entity effects that short histories cannot distort
- Each entity has a **level** (its mean on the model scale after the global component).
  Levels are summarised by empirical Bayes (DerSimonian-Laird): sampling variance
  `s2 * min(1, (1 + rho) / ((1 - rho) n))` with the pooled within variance and lag-1, the
  between-entity variance by moments, the mean precision-weighted, and estimates winsorised at
  5 standard deviations before correlations between columns are taken. An entity weighs at
  most `1 / tau^2`. Entities with fewer than 3 periods contribute nothing.
- The global time effects no longer take a slope from an entity with fewer than 8 periods,
  and centre the slopes on their precision-weighted mean (weights: the spread of the entity's
  times). This was the path by which one 2-point store moved the whole panel.
- **No per-entity trend by default.** A slope of a few percent a week compounds on a log
  scale, and the fixtures match without it (section 8). `entity_trend=True` gives each
  entity with at least `max(26, n_steps // 4)` periods a shrunk slope; its drift (slope times
  half the lifetime) is clipped to the policy's upper clip bound of the source entities'
  drifts, so a generated entity drifts no further than the source's entities do over the
  same horizon; it needs `2 * min_category_support` such entities, else trends stay off.
- **Seasonal scale per entity**: no longer fitted.
- **Entity noise scale**: an identity-scale column whose log within-entity sd varies between
  entities by at least 0.1 (DerSimonian-Laird again) gets a noise scale per entity, in the
  same normal as the levels. It is what keeps `profit`'s within-entity variation (0.463
  against 0.440; 0.58 without it).

**Test** (`test_one_absurd_short_entity_barely_moves_the_effects`): on `retail` without its
short stores and outages, adding one store with +150% a week (2 or 9 rows, from a tenth of the
typical level) must move the stored level mean by less than 0.02 log units, every stored
standard deviation by less than 5% and the global slope by less than 0.0002 a week. Measured:
2 rows: level mean +0.0176 (the global intercept absorbs the entity in the time effects'
normalisation; the combined level is unchanged), sd ratio 1.000, slope +1.1e-7; 9 rows: level
mean -0.0025, sd ratio 1.005 (slope sd 0.991 with `entity_trend=True`), global slope +2.3e-6.

### 4. Outages and partial periods
- **Outages** (`outage_mask`): values at most 1% of the entity's median positive value, on
  entities whose median is at least 20 units (1 for whole numbers, the stored decimals
  otherwise), in a column with no negative value and with at most 10% of its rows flagged. Such
  rows are left out of the fit of every series column (outages are a row-level state). On
  `retail` the 79 planted outage weeks on 32 stores (38 runs) are all found. On `tickets`
  (teams with a median of 1 ticket a day) nothing is flagged on 5 fixture seeds: the zeros
  are ordinary. **Generated panels have no outages** (proposed work below); validation
  measures the model on the rows it was fitted on, and the description says that generated
  panels have none.
- **Partial periods** (`exposure_rows`): rows where a state column is below its dominant value
  and a series column is lower in proportion (median of `(y / entity median) / (state /
  dominant)` within 0.75 to 1.33 on at least 5 rows, and those rows at least 10% below their
  entity's median). The relationship is cheap to test and clean on `retail` (all 18 found).
  Such rows are left out of the series fit. When a kept state value is generated (under
  `research`) the series is scaled by `state / dominant`.

### 5. No runaway values
The mechanism, then a guard:
- **No GARCH by default.** With `volatility="auto"`, GARCH(1,1) is fitted with `alpha + beta`
  at most 0.95 and kept only when it beats constant variance by 2 AIC points *and* gives the
  last 30% of the periods (held out, fitted on the first 70%) a higher Gaussian likelihood. On
  `retail` it would be kept (AIC -26,020.6 against -25,193.7; held-out NLL -8,405.8 against
  -8,309.9; persistence 0.175) and changes no measured quantity beyond the seed spread
  (within-entity CV 0.325 against 0.310); on `branch` it is kept for profit and changes its
  CV from 0.583 to 0.565 (source 0.440). It stays off; `"auto"` is an option. A stored GARCH
  (format 1 included) is generated with its persistence scaled down to 0.95, keeping the
  unconditional variance.
- **A stationary AR(1) by moments.** A pooled AR fitted by least squares on entity-demeaned
  residuals of 147 weeks underestimates persistence (Nickell bias) and its fitted innovations
  then make entities vary less than the source's. The residual is now the AR(1) whose
  expected within-entity variance over the entities' own lengths and expected squared change
  between consecutive periods match the source's (the largest 1% of changes left out and the
  rest divided by 0.925, so a few promotions do not set the persistence of every week), with
  the root at most 0.98. The innovation scale is then checked by simulating 400 entities of
  the median length (factor within 0.5 to 2; 1.015 on `retail`). `phi`: 0.974 (`traffic`),
  0.952 (`transactions`), 0.748 (`temp`), 0.046 (`tickets`), 0.810 (`revenue`), 0.298
  (`profit`). The AIC orders of the least-squares fit stay in the diagnostics.
- **Bounded innovations and effects.** Innovations are drawn from the fitted marginal
  truncated to the policy clip bounds of the source innovations widened 1.5 times from the
  median (`innovation_bounds`); entity effects from the normal truncated at 3 sd.
- **The last guard** (`deviation_bounds`): the generated deviation from the entity's level is
  clipped to the policy clip bounds of the source's deviations from each entity's mean,
  widened 2 times from the median. It touches 0.013% of `retail` rows, 0.005% and 0% on
  `retail_tx`, 0% on `temperature`, `tickets` and `branch` (5 seeds each). At 1.5 times it
  touched 0.24% of `retail` rows: the source's deviations are measured from each entity's own
  mean, a persistent process's from its level, so the guard was clipping legitimate wander.

**Test** (`test_max_over_entity_median_bounded_over_20_seeds`): over seeds 0 to 19 the largest
value over its entity's median (for a signed column the largest deviation from the entity
median over the pooled within-entity sd) stays within 2 times the source's:

| column | source | median of 20 seeds | largest of 20 seeds | largest / source |
| --- | --- | --- | --- | --- |
| retail `traffic` | 5.02 | 3.64 | 7.67 | 1.53 |
| retail_tx `traffic` | 5.02 | 3.96 | 6.68 | 1.33 |
| retail_tx `transactions` | 5.36 | 3.89 | 5.19 | 0.97 |
| `temp` | 2.61 | 2.80 | 3.03 | 1.16 |
| `tickets` | 9.00 | 11.00 | 16.00 | 1.78 |
| `revenue` | 1.62 | 1.55 | 1.74 | 1.08 |
| `profit` | 7.18 | 6.87 | 9.96 | 1.39 |

### 6. Validation of panel output (`ectype.validation.panel`, `validator.validate_panel`)
`validate(fp, df)` validates `df` as panel output when the fingerprint has a panel section and
`df` has exactly its entity, time and value columns (and, if those are also all of the table's
columns, one row per (entity, period)), or when `output="panel"` is passed.
- **Structural, absolute:** columns in order, dtypes, `grid` (no duplicate pair),
  `whole_numbers`, `sign` (no value below zero where the source has none), row count.
- **Panel targets, recorded at fit time** in `panel_targets`, measured on the rows the model
  was fitted on: `panel.spread`, `panel.within`, `panel.step`, `panel.lag1`, `panel.peak` (the
  policy's upper clip bound of value over entity median), `panel.range` (share outside the
  schema's stored range) and `panel.state`. Each stores its value and a standard deviation
  from 30 entity bootstraps (binomial for a state share); the tolerance at validation is
  `max(floor, 1.96 sd sqrt(1 + n_source / n_validated))` with `n` the entities, floors 0.02
  (lag-1), 0.03 (spread), 0.05 (within, step), 0.10 (peak), 0.005 (shares). Distances are
  absolute or absolute log ratios.
- **The split.** Nothing is tuned against panel targets (the calibrator never adjusts the
  temporal model), so they are all evidence: they are reported as the sealed section and the
  verdict is the sealed verdict's Benjamini-Hochberg rule. There is no calibration half to
  split off.
- **Verdicts.** The 0.1.1 behaviour on `retail` fails loudly: `whole_numbers` (16,274 rows
  not whole) and `sign` (2,958 rows below zero) fail, and all 7 panel targets fail beyond
  sampling noise (state share distance 0.999, step 1.72, range 0.177 against tolerance
  0.0066). The new model passes on all five fixtures for seeds 0 to 2
  (`test_fixed_model_passes_panel_validation`). A panel fingerprint of 0.1.1 has no targets:
  its output gets the structural checks and a note.
- **Row-level output** of a table with a suggested panel whose source has one row per
  (entity, period) gets an information check `grid`: on `retail`, 5,401 of 15,000
  row-level rows repeat a store-week pair. It never fails the report.
- **Not done:** `compare` does not compare panel targets of two fingerprints; seasonal
  strength and the outage share are not targets (seasonality is not changed by this record and
  outages are not generated).

### 7. What the user is told
- **D. The grid, in words.** A suggested regular panel whose source has one row per (entity,
  period) now says, in `ectype profile`, `ectype inspect` and the profile report
  (`TemporalSuggestion.grid_note`, also stored as `grid` in the suggestion record):

  > This table has one row per store per week. Ordinary generation (Generator.generate,
  > `ectype generate`) draws rows independently and will produce duplicate and missing
  > store-week pairs. To keep one row per store per week: in Python, fit with
  > ectype.Profiler(temporal=fp.temporal_suggestions[0]) and generate with
  > ectype.generate_temporal(fp); on the command line, ectype profile DATA -o OUT.dfp
  > --temporal time=week,entity=store, then ectype timeseries OUT.dfp -o OUT.parquet. The
  > panel model keeps the grid and each store's course over time, models only the time,
  > entity and numeric value columns, and its rows are easier to tell from real rows than
  > ordinary generation's; run ectype validate on the output.

  ADR-0020's addendum still holds: the text says what each path does, not that one is better.
  The existing sentence (`what_for`) is unchanged and still true.
- **A panel fit, in words** (`panel.describe_panel`, stored as `description` in the section,
  shown by `ectype profile` and in the report's *Structure* part under "The panel model"):
  each column's scale and why; discrete states, with the number of pooled values and their
  rows and the option that keeps them; entity trends on or off, and the count of entities
  with a short history; outage periods (periods and entities); partial periods; seasonality
  `found`, `none found`, or "could not be assessed" when the history is fewer than three
  cycles of the natural period for the cadence (147 weeks are 2.82 cycles of 52.18); and the
  grid. Counts below `min_category_support` read "fewer than 10". The report no longer lists
  a panel section as "not covered".

### 8. E: the default is the plain model
Default: log or identity scale by rule, one level per entity (shrunk), shared global trend,
season and level shifts, AR(1) by moments, no GARCH, no per-entity slope, no per-entity
seasonal scale. An option must earn its place by a stated criterion: GARCH must win on AIC and
on held-out periods and stays opt-in because, where it wins, no measured quantity moves beyond
the seed spread; entity trends must show a drift spread over at least `2 *
min_category_support` long-lived entities and stay opt-in because the fixtures match without
them and a trend extrapolated on a log scale compounds.

## Measurements before and after

`benchmarks/panels/panel_checks.py run` (fit `Profiler(seed=1, effort="fast", temporal=...)`,
generate seeds 0 to 4 in the source's shape) against `baseline-0.1.1.jsonl` (`... report
baseline-0.1.1.jsonl results-0.2-panel-robustness.jsonl` prints the full table of every
metric). Mean over 5 seeds, range in brackets.

| fixture / column | metric | source | 0.1.1 | this record |
| --- | --- | --- | --- | --- |
| retail | rows | 15,384 | 16,282 [16,274, 16,290] | 15,783 [15,601, 16,085] |
| retail | duplicate pairs | 0 | 0 | 0 |
| retail `traffic` | share negative | 0 | 0.106 [0.087, 0.122] | 0 |
| | q01 / q50 / q99 | 2,161 / 8,518 / 46,835 | -9,032 / 10,480 / 31,675 | 2,232 / 9,530 / 44,116 |
| | max | 125,144 | 39,507 [37,056, 41,052] | 83,006 [66,495, 104,557] |
| | spread (p90/p10 of entity means) | 3.82 | 4.83 [4.11, 5.70] | 4.17 [3.69, 4.45] |
| | within-entity CV | 0.296 | 0.343 [0.299, 0.380] | 0.296 [0.284, 0.308] |
| | step | 0.060 | 0.046 [0.043, 0.047] | 0.060 [0.059, 0.060] |
| | lag-1 | 0.855 | 0.975 | 0.951 [0.946, 0.957] |
| | max over entity median | 5.02 | 5.13 [4.28, 6.04] | 3.75 [3.17, 4.47] |
| retail `traffic_days` | not whole / outside source range | 0 / 0 | 1.000 / 0.331 | 0 / 0 |
| | max | 7 | 7.87 [7.10, 9.25] | 7 |
| retail_tx `traffic` | share negative | 0 | 0.177 | 0 |
| | spread / CV / step / lag-1 | 3.82 / 0.296 / 0.060 / 0.855 | 1.82 / 0.555 / 0.040 / 0.996 | 4.37 / 0.310 / 0.060 / 0.957 |
| retail_tx `transactions` | share negative | 0 | 0.283 | 0 |
| | spread / CV / step / lag-1 | 4.63 / 0.323 / 0.077 / 0.855 | 1.28 / 0.618 / 0.039 / 0.998 | 5.10 / 0.327 / 0.074 / 0.934 |
| retail_tx | ratio outside source range | 0 | 0.248 [0.224, 0.276] | 0.012 [0.009, 0.016] |
| temperature `temp` | share negative | 0.192 | 0.209 | 0.184 [0.160, 0.227] |
| | spread (sd units) / CV / step / lag-1 | 0.976 / 0.920 / 0.167 / 0.957 | 1.044 / 0.923 / 0.170 / 0.957 | 0.879 / 0.930 / 0.165 / 0.957 |
| | max | 28.5 | 29.5 [27.9, 31.5] | 31.1 [27.6, 32.6] |
| tickets `tickets` | share negative | 0 | 0.090 [0.083, 0.098] | 0 |
| | q99 / max | 7 / 15 | 5.2 / 14.0 | 5.8 / 12.6 |
| | spread / CV / step / lag-1 | 4.03 / 1.086 / 0.898 / 0.108 | 1.41 / 0.779 / 0.763 / 0.093 | 3.08 / 0.972 / 0.826 / 0.062 |
| branch `revenue` | share negative | 0 | 0.038 | 0 |
| | spread / CV / step / lag-1 | 3.80 / 0.114 / 0.050 / 0.783 | 15.37 / 0.129 / 0.033 / 0.780 | 3.47 / 0.116 / 0.050 / 0.788 |
| | max / max over entity median | 199,823 / 1.62 | 155,750 / 8.79 | 231,288 / 1.57 |
| branch `profit` | share negative | 0.202 | 0.257 | 0.273 [0.237, 0.300] |
| | spread / CV / step / lag-1 | 2.64 / 0.440 / 0.519 / 0.288 | 4.64 / 0.364 / 0.348 / 0.270 | 3.43 / 0.463 / 0.469 / 0.274 |

The source values of `retail` include the outage weeks (zeros) and partial weeks, which the
model leaves out; on the source without them the lag-1 is about 0.91 and the within CV 0.29.

**Worse than 0.1.1 on the contrasting fixtures**, all within or near the seed spread but
stated: the temperature spread (0.879 against 0.976; 0.1.1 1.044) and the largest temperature
(31.1 against 28.5; 0.1.1 29.5); the tickets lag-1 (0.062 against 0.108; 0.1.1 0.093: an AR on
`log(y + 1)` with random rounding loses some of the persistence of a Poisson count with a
persistent rate); the share of negative profit (0.273 against 0.202; 0.1.1 0.257: profit is
modelled on its own, not as a margin of revenue, see tied columns below); the largest revenue
now overshoots the source (231k against 200k) where 0.1.1 undershot (156k), while revenue's
largest value over its entity's median is right (1.57 against 1.62; 0.1.1 8.79).

**Period totals** (not targets; measured): the median weekly total over all stores is 1.26M
against 1.17M on `retail` (0.1.1 1.19M); its median week-over-week change 0.008 against 0.009
(0.1.1 0.006); its lag-1 0.94 against 0.72 (0.1.1 0.87). Totals are smoother than the source's:
the common week-to-week shocks of the time effects are not modelled (proposed work).

## Seasonality (item 8, measured, not changed)
On the log scale, the existing FFT detector on the composition-adjusted time effects finds a
planted annual cycle on `retail` (147 weeks, 111 stores) with peak-to-trough 30% in 10 of 10
fixture seeds and 40% in 5 of 5 (periods 50.1 to 54.7 weeks, snapped to 52.18 in 6 of 10). On
the fixture without a season it reports one in 2 of 20 seeds (52.2 and 63.4 weeks): a
false-positive rate of 10% (20 seeds; a 95% interval of about 1% to 32%). The report's "no
seasonality" was on the raw scale with outage zeros in the time effects; this record changes
the scale and the outages, not the detector. A history of fewer than three cycles now reads
"could not be assessed" when nothing was found.

## Two row-level findings (item 9)
- **(a) The largest generated value.** On `retail`, `Profiler(seed=1)` with the default
  model, 100,000 generated rows have a maximum traffic of 126,691, 133,437 and 134,327 (seeds
  0 to 2) against a source maximum of 125,144: 1 or 2 rows in 100,000 above it, 1.01 to 1.07
  times. The report's 1.9 times did not reproduce at that size. The mechanism is the intended
  one: traffic is a `mixed` marginal whose slab is the policy-limited quantile model with
  extrapolated exponential tails beyond the last stored quantile, which is the 99.5% level
  (54,459; the stored maximum is the policy clip bound 54,476). 0.5% of generated rows lie
  above the stored maximum, as 0.5% of source rows do; quantiles of the marginal at 0.999,
  0.9999 and 0.99999 are 72,225, 97,643 and 123,061. The policy does not allow storing the
  exact maximum (ADR-0007, `clip_bounds`); how far the tail reaches depends on the slope
  between the last stored quantiles, so a source whose top quantiles are spread further
  reaches further. *Proposed* (not done, the development tables would move): cap the
  extrapolated tail at a stored multiple of the last stored quantile, chosen per column from
  how far the source's top `min_category_support` rows reach beyond it, coarsened.
- **(b) Rare values of a whole-number column.** `traffic_days` has 6 values on 18 rows, at most
  4 each, below `min_category_support` (10). They are not dropped: the discrete marginal
  merges every value with fewer rows into the nearest kept value (`DiscreteEmpiricalMarginal`,
  ADR-0007's rule), so those 18 rows become 7. It is the minimum-support rule working as
  designed. The row-level profile output does not say it: the column's only note is "few-level
  integer modeled as discrete", and `pooled_categories` lists categoricals only. The panel
  path now says it (section 7). *Proposed* for the row-level path: a column note "k values
  held by fewer than m rows each (r rows) are merged into the nearest kept value;
  Profiler(policy='research') keeps every value". Not done here because it changes the
  manifest of every table with such a column.

## Privacy

Everything new is in the panel section. Nothing about a single entity is stored: no
per-entity value, no entity's start date, no exact maximum of a row. What each new thing
summarises, and the rule that coarsens or suppresses it (`m` = `min_category_support`: 10
under `standard`, 20 under `strict`, 1 under `research`):

| stored | summarises | rule |
| --- | --- | --- |
| `columns[c]`: kind, dtype, whole, scale, lower, exposure column | the column as a whole | names and flags only |
| `columns[c].offset` | 0, 1, or the lower clip bound of the positive values | `clip_bounds`: `m` rows beyond it |
| `columns[c].evidence`: elasticity, skewness raw and log | all entities with 8+ values; all rows | aggregates, policy digits |
| `columns[c].state`: dominant value, kept values and shares | each kept value held by at least `m` rows | the category rule; shares coarsened |
| `state.n_pooled_values`, `pooled_rows` | the pooled values | a count of values; the rows only when at least `m`, else null |
| `entity_effects` mean and covariance (levels, noise scales, slopes) | entities with 3+ periods (8+ for noise scales, `max(26, T/4)` for slopes) | precision-weighted moments; covariance stored only when at least `m` entities have levels, else zero; slopes only with `2m` long entities; policy digits |
| `drift_bound` | the long entities' drifts | `clip_bounds`: `m` entities beyond it |
| `lifetimes.shares` (late, early) | entities starting late, ending early | a share only when at least `m` entities, else 0 |
| `lifetimes` start / length quantiles | late starters, early enders | only with `3m` of them, at `quantile_levels(count, policy)`: each quantile at least `m` entities |
| `gap_rate` | missing periods inside lifetimes | stored only when at least `m` periods are missing |
| `innovation_bounds`, `deviation_bounds` | all innovations, all deviations | `clip_bounds` (`m` rows beyond), widened, coarsened: no row's exact value |
| `innovation_scale`, AR(1) `phi`, GARCH | all rows of entities with 8+ periods | aggregates, policy digits |
| `diagnostics.outages`, `partial_periods`, `short_history` | rows, entities, runs | a count when at least `m`, else "fewer than m" |
| `diagnostics.seasonality` | the time effects (all entities) | periods coarsened; a status |
| `panel_targets` | entity statistics over entities with 3+ periods; shares over rows | entity statistics only with at least `m` entities; `panel.peak` is a clip bound (`m` rows beyond); every value and sd coarsened |
| `description`, suggestion `grid` | the above | words and the stored counts; column names |

**Few entities.** Under `standard`:
- **3 entities** (possible only with an explicit `temporal=`; the suggestion needs `m`
  entities): every generated entity gets the pooled mean level (no covariance); no entity
  statistic is a panel target; no lifetime category, trend or noise scale is stored; outage
  and partial counts read "fewer than 10" unless they reach 10 rows. What remains are
  aggregates over all rows (global component, AR, innovation marginal under its own quantile
  rules, guards with `m` rows beyond).
- **10 entities**: the level spread is stored when all 10 have 3+ periods (on the 10-store
  `retail` fixture one store has 2 periods left after its outage weeks, so it is not stored);
  a lifetime category needs all 10 entities; no lifetime quantiles (30 needed), no trends (20
  needed).
- **111 entities**: as measured above.

`tests/panels/test_panel_robustness.py::test_panel_section_stores_nothing_about_one_entity`
checks with 3, 10 and 111 stores that the section names no entity, holds no entity's first
week, no entity's mean or log mean level (coarsened) and not the largest row's value, that
nothing over entities is stored below the support, and that counts below it are words.
`tests/integration/test_panel_suggestions.py::test_panel_path_stores_no_entity` (ADR-0020)
still passes under `strict`, `standard` and `research`. What this is not: differential
privacy. A level spread over ten stores is still a statement about ten stores; the claim is
the policy's.

### Membership on BLS, established (second review)
The single run of the addendum showed BLS membership rising from 0.539 to 0.580 (rows) and
from 0.526 to 0.592 (entities). Measured again with `benchmarks/panels/membership.py`, the
0.1.1 base against this branch:
- **Setup:** 5 entity splits (ADR-0020's `split_entities` with seeds 0 to 4; 49 training
  and 49 holdout series each) times 3 generation seeds.
- **The attacks:** one harness attacks every output: rows with `privacy_suite` on the
  panel's columns, entities with the nearest-synthetic-entity distance on per-entity
  features.
- **The fit:** `effort="fast"`, which does not touch the panel section.

| | rows: mean (sd) | entities: mean (sd) | paired difference to 0.1.1, rows / entities (standard error, 15 pairs) |
| --- | --- | --- | --- |
| BLS, 0.1.1 | 0.503 (0.030) | 0.517 (0.042) | |
| BLS, now | 0.513 (0.068) | 0.515 (0.070) | +0.010 (0.018) / -0.002 (0.023) |
| retail (222 stores halved, 111 per side), 0.1.1 | 0.500 (0.013) | 0.493 (0.031) | |
| retail, now | 0.503 (0.013) | 0.478 (0.040) | +0.003 (0.004) / -0.015 (0.012) |

**Not distinguishable from zero.** The paired rise in row membership on BLS is 0.010 with a
standard error of 0.018. The entity membership does not rise (-0.002 with 0.023). On the
retail fixture, whose ground truth is known, neither moves beyond noise.

**What does change is the spread across splits**, and the mean per split shows why (rows /
entities, mean of 3 seeds):

| split | 0.1.1 | now | share of rate series, training minus holdout |
| --- | --- | --- | --- |
| 0 (ADR-0020's) | 0.493 / 0.530 | 0.577 / 0.598 | +0.164 |
| 1 | 0.498 / 0.515 | 0.449 / 0.441 | -0.143 |
| 2 | 0.511 / 0.445 | 0.573 / 0.566 | +0.143 |
| 3 | 0.488 / 0.531 | 0.420 / 0.430 | -0.102 |
| 4 | 0.525 / 0.563 | 0.545 / 0.540 | +0.062 |

BLS mixes two kinds of series: rates (median below 100) and counts in the millions. Across
splits, the new model's membership AUC follows how many more rate series the training half
has than the holdout half: correlation 0.98 for entities and 0.97 for rows. It goes as far
below 0.5 as above it.
- **Why:** the generated population's mix of the two kinds follows the training sample's
  (one mean and one variance of log levels over the 49 training series). A distance attack
  then reads which half's mix the output is closer to: a property of the sample, not of any
  series in it.
- **0.1.1 does not show it:** its output was too far from both halves (30% negative
  values, median 849k against 66) for that to register.
- **The first run** happened to be split 0, the split with the largest difference.
- **Largest values:** over the 15 runs, entity membership peaked at 0.603 (0.1.1: 0.580),
  clearly below what "this generated series is one of the training series" would give.

**Switching the new parts off one at a time** moves nothing beyond noise. Paired rise in
rows / entities over 0.1.1, standard errors about 0.018 and 0.023, with what the switch costs
on BLS (mean over the 15 outputs; source median 65.7, 99th percentile 5.4M):

| part switched off | rows | entities | median | 99th percentile |
| --- | --- | --- | --- | --- |
| none | +0.010 | -0.002 | 9,524 | 1.1e7 |
| log scale | +0.007 | +0.005 | 736,489 | 5.6e6 |
| level held in the stored range | +0.008 | -0.003 | 9,524 | 3.6e9 |
| hard bounds (none apply on BLS) | +0.010 | -0.002 | 9,524 | 1.1e7 |
| truncated levels | +0.009 | -0.002 | 9,388 | 1.1e7 |
| moments-based noise | +0.011 | -0.003 | 9,422 | 1.1e7 |

The log scale narrows the spread across splits a little (rows sd 0.052 against 0.068), at the
cost of a median ten thousand times the source's.

**What the level distribution stores on BLS** (49 series, `standard`):
- **Level distribution:** one mean and one variance of the log levels, over all 49
  series with levels (`entity_spread_stored` is true, 49 at least 10); the standard
  deviation is 5.2 log units. That is a wide normal over both kinds, not a distribution tight
  around a few real levels.
- **Lifetimes:** no share stored (all series complete).
- **Gap rate:** 0.0016, over at least 10 missing periods.
- **Panel targets:** six, each over the 49 series.
- **Innovation marginal:** 101 quantiles over all rows, under the marginal rules.
- **Ranges:** the schema's stored range (2.7 to 5.53M, clip bounds with at least 10 rows
  beyond each).
- **Nothing per series:** no array has one entry per series.

**Decision: explained and acceptable.** The rise seen once is the composition of one split,
reproduced in both directions across splits. The mean difference is not distinguishable from
zero on BLS or on retail. Entity membership stays at 0.60 at most over 15 runs, and nothing
stored describes a single series or fewer than the policy's minimum. Tracking the source more
closely makes the output sensitive to which kinds of series a training sample holds. That
is a property of a population with two kinds of entity, and the proposed quantile or mixture
levels would store it explicitly, under the same rule (each quantile at least
`min_category_support` entities).

## Format
`FORMAT_VERSION` stays 0.4.0. Additions, all inside `manifest.temporal` (a free-form section,
so the JSON Schema is unchanged), all optional on reading:
- `format: 2` (was 1). An engine up to 0.1.1 refuses a format-2 panel section ("unsupported
  panel section format 2") rather than generate it with the old model.
- `columns` (per value column: `kind`, `dtype`, `whole`, `scale`, `offset`, `lower`, `state`
  {`dominant`, `values`, `shares`, `n_pooled_values`, `pooled_rows`}, `exposure`, `evidence`),
  `ranges` (per value column, the schema's stored bounds), `entity_trend`, `gap_rate`,
  `panel_targets` {`n_entities`, `n_rows`, `targets`, `floors`, `n_boot`}, `description`.
- `entity_effects`: `distribution` is `"truncated_normal"` (was `"multivariate_normal"`),
  new `truncation`, `method` (`"empirical_bayes"`), `drift_bound`; `params` are
  `<col>.level`, `<col>.noise`, `<col>.slope`.
- `lifetimes`: `shares` {`late`, `early`} and optional `start_levels`, `start_q`,
  `length_levels`, `length_q` (format 1: `levels`, `start_fraction`, `length_fraction`).
- `residual[c]`: `innovation_bounds`, `deviation_bounds`, `innovation_scale`.
- `diagnostics`: `scales`, `states`, `short_history`, `entity_trend`,
  `entity_spread_stored`, `outages`, `partial_periods`, `seasonality`;
  `residual_lag1_autocorrelation` is now per column; `regimes` counts shifts (was regimes).
- `manifest.diagnostics["temporal"]["suggested"][i].grid` (the grid statement).

**Older panel fingerprints** (section format 1) load and generate with their own model (raw
scale, multivariate normal intercept and slope, their GARCH and lifetimes) with the
generation guards of this record: AR roots within 0.98, GARCH persistence at most 0.95
(innovations are not truncated: format 1 stores no bounds for them), values limited to the column's stored range
widened by half its width (and not below 0 when the stored minimum is not below 0), whole
numbers in whole-number columns (as before), one row per (entity, period), the source's shape
by default. `tests/panels/fixtures/retail-panel-0.1.1.dfp`, written by the 0.1.1 engine,
checks it.

## Alternatives rejected
- **Clipping output to the stored range** as the fix: it hides the integrated GARCH and the
  short-history slopes, and piles mass at the bounds.
- **A state-space model** (local level with entity effects, Kalman smoothing): the right
  frame for persistence, outages and short histories together, but a larger redesign;
  proposed below.
- **Per-entity seasonal scale and trend by default**: the fixtures match without them, and
  both are the parameters that a short history estimates worst.
- **A least-squares AR(p) with a bias correction**: the moment AR(1) matches the two
  quantities users look at (within-entity variation and week-over-week change) by
  construction; the AIC order search stays as a diagnostic.
- **Storing quantiles of entity levels**: on 111 entities under `standard` the quantile grid
  spans only the 9th to 91st percentile; the tails would need a parametric form anyway.

## Proposed work (the brief for the next version)
Each: mechanism, what it stores and the rule that covers it, and the metric that shows it
works.
**The first design question for the next version: a grid on the table model, or a better
panel model?** The public tables point at an alternative. On all three, panel rows are far
easier to tell from real rows than ordinary generation's (classifier 0.98, 0.74 and 0.98
against 0.63, 0.62 and 0.81), and the panel model's own validation fails there. What the
store-panel user needed first was the grid, not the panel model's course over time.

- **(a) Impose the grid on the table model.** Generate the entity-by-period skeleton first:
  as many new entities as the source, lifetimes and gaps drawn as the panel section stores
  them now. Then draw each row's other columns from the ordinary table model conditioned on
  the period (and, through an entity group of ADR-0013, on the entity's attributes). It
  stores nothing new beyond what both paths already store: the table model's marginals,
  copula and targets under their rules, and the panel section's lifetime shares and gap rate
  (each backed by at least `min_category_support` entities or periods). It keeps the table
  model's row realism and all columns, not only the numeric ones. It has no course over time:
  consecutive rows of an entity are as independent as the table model's rows. That is what a
  per-entity classifier and the lag-1 targets would show.
- **(b) Improve the dedicated panel model.** Quantile levels or a mixture for two-kind
  populations, sampling schedules, a count model, tied columns and categorical columns. It
  stores more aggregates over entities, under the rules of the privacy table above, and it
  keeps the course over time.
- **A middle way:** the skeleton of (a) with each entity's rows drawn by (b) for the numeric
  columns, the other columns drawn from the table model given them.

**The measurement that decides**, on the three public tables, the fabricated panels and a
held-back public panel. The row classifier AUC on all columns, the per-entity classifier AUC,
the panel targets (lag-1 and period-to-period step above all), the grid invariant, and row
and entity membership across at least five entity splits. Choose (a) as the default if it
keeps the grid with the table model's row AUC and its lag-1 loss matters on fewer tables than
(b)'s row AUC. Otherwise keep (b) and use (a) as the option for tables with categorical
columns.

1. **Generated outages.** A two-state Markov chain per entity: start probability per period
   (runs over eligible periods) and a geometric run length (mean run). Stores two
   coarsened rates over at least `m` runs (else nothing; the description says outages were
   found but too few to model). Metric: share of outage periods and the run-length
   distribution of the output against the source's (a new panel target `panel.outage`, with
   an entity-bootstrap tolerance), and the false-positive check on `tickets` unchanged.
2. **Period totals as targets.** Model the common week-to-week shocks: the residual of the
   time effects after the global component as an AR(1) shared by all entities, its variance
   corrected for the idiosyncratic noise averaged over the entities. Stores an AR coefficient
   and a variance over all entities (aggregates). Metrics: the total per period's median
   change and lag-1 (on `retail` 0.008 and 0.94 now against 0.009 and 0.72) as panel targets
   `panel.total_step`, `panel.total_lag1`, with tolerances from a block bootstrap over periods.
3. **Tied value columns.** Model one column and the ratio of the other to it (`transactions
   = traffic x conversion`) as the structure layer's `SumSpec(mode="ratio")` does for row-level
   fits (ADR-0023), detected among log-scale panel columns by correlation and the ratio's
   smaller spread, or read from the fingerprint's `model.sums`; the ratio is a series of its
   own with the ratio's policy clip bounds as its range. Stores column names and the ratio's
   guards (clip bounds, `m` rows beyond). Metric: share of rows outside the source's ratio
   range (1.2% now, 24.8% with 0.1.1) to 0, and `profit` as a margin of `revenue` (share
   negative 0.273 now against 0.202).
4. **Seasonality pooled across entities.** Test the known period of the cadence directly:
   regress the composition-adjusted time effects on Fourier terms of that period with AR(1)
   errors (Cochrane-Orcutt) and an F-test at 1%, or the per-entity residuals with entity
   effects pooled, rather than a single-series spectrum peak. Stores the period and the
   Fourier coefficients (aggregates over all entities). Metrics: detection power at
   peak-to-trough 20%, 30% and 40% on 147 weeks and 111 entities (now 10 of 10 at 30% with the
   FFT), the false-positive rate on 20 seeds (now 2 of 20), and a panel target for the
   seasonal strength when one is fitted.
5. **Two tables at one grain.** Fit the join (section on the guide page: join on the entity and
   period, fit both value columns, split back), with item 3 for a ratio between them; then
   linked tables (roadmap). Metric: the grid of both outputs, each column's panel targets, the
   ratio range.
6. **The baseline on public panels.** Run `panel_checks.py` on two or three public panel tables
   (not done here) so that the next version starts from measured real panels.

## Consequences
- Panel output is safe to consume as a grid of whole numbers in their dtypes, within measured
  ranges, by default the source's shape, and `validate` says whether it matches the source's
  panel properties.
- Fits on panels are about as fast as before (1 to 4 s on the fixtures, including the
  fast flat model; panel targets add 30 entity bootstraps per column).
- `tests/statistical/test_golden.py::test_golden_generation` is unaffected by this record
  (no panel) and fails by design on this branch for other reasons.

## Addendum (2026-11-27): public panels, the entity spread, and corrections

The measurements above are on fabricated panels. This addendum measures the three public
tables ADR-0020 used, and records what that measurement and a check of the entity spread
changed. The fixture table above was measured before these corrections; the changed fixture
numbers are below.

### Public panels
`benchmarks/panels/public_checks.py`: each table sampled as in ADR-0020 (whole entities, seed
0, at most 30,000 training rows), the suggestion confirmed (`Profiler(seed=1)`), generated in
the source's shape for seeds 0 to 2. "0.1.1" is the engine at the base of this branch (the
panel model of 0.1.1); "now" is this branch. Mean over 3 seeds, range in brackets where it
matters. The tables were read as data only; no held-out table was opened.

| table / column | metric | source | 0.1.1 | now |
| --- | --- | --- | --- | --- |
| BLS LAUS (49 series, monthly) `value` | share negative | 0 | 0.297 | 0 |
| | outside source range | 0 | 0.297 | 0.006 |
| | median | 65.7 | 529,223 | 2,058 [505, 4,830] |
| | 99th percentile / max | 5.42M / 5.69M | 3.87M / 4.49M | 5.37M / 6.60M |
| | within CV / step / lag-1 | 0.107 / 0.002 / 0.998 | 0.082 / 0.001 / 1.000 | 0.117 / 0.006 / 0.975 |
| | max over entity median | 3.57 | 4.63 | 1.67 |
| CPI 18-10-0004 (55 series, monthly) `VALUE` | share negative | 0 | 0.021 | 0 |
| | spread / within CV | 1.34 / 0.316 | 1.36 / 0.371 | 1.34 / 0.315 |
| | step / lag-1 | 0.004 / 0.997 | 0.008 / 0.999 | 0.010 / 0.993 |
| EPA PM2.5 (127 monitors, daily) | rows | 29,993 | 41,351 | 30,934 |
| | missing days inside lifetimes | 0.248 | 0 | 0.246 |
| `Arithmetic Mean` | share negative | 0.003 | 0.354 | 0.0004 |
| | q99 / max | 35.3 / 211 | 113 / 336 | 31.0 / 120 |
| | within CV / step / lag-1 | 0.72 / 0.240 / 0.612 | 2.51 / 0.091 / 0.988 | 0.63 / 0.263 / 0.551 |
| `1st Max Value` | share negative / max | 0.0001 / 912 | 0.348 / 2,960 | 0.0005 / 326 |
| `Observation Count` (1 or 24) | outside range / max | 0 / 24 | 0.569 / 146 | 0 / 24 |
| | spread | 23.9 | 2.08 | 4.85 [3.32, 7.01] |
| `Observation Percent` | outside range / max | 0 / 100 | 0.600 / 586 | 0.0002 / 100 |
| `1st Max Hour` (0 to 23) | outside range / max | 0 / 23 | 0.573 / 628 | 0 / 23 |
| | lag-1 | -0.10 | 0.77 | -0.005 |
| EPA, all monitors | daily total: step / lag-1 | 0.012 / 0.916 | 0.006 / 0.951 | 0.058 / 0.551 |

**Grid:** no duplicate (entity, period) pair on any table, engine or seed. **Fit and
generation seconds** (one process, two threads, the machine shared; fit includes the flat
model): BLS 4.0 / 3.0, CPI 6.4 / 5.8, EPA 40.0 / 43.0 for 0.1.1 / now; generation 0.03 to
0.12 s for 0.1.1 and 0.03 to 0.06 s now.

**Validation** of each output against this branch's fingerprint (panel targets and
structural checks). Every output fails, the 0.1.1 ones more:
- BLS: 0.1.1 fails `sign` and 5 of 6 targets; now `sign` passes and 4 to 5 of 6 fail
  (`panel.step`, `panel.range`, `panel.peak`, `panel.lag1`, on some seeds `panel.spread`).
- CPI: 0.1.1 fails `sign` and 3 of 6 (`range`, `within`, `step`); now 1 of 6:
  `panel.step` (0.010 against 0.004).
- EPA: 0.1.1 fails `whole_numbers` and `sign` and 26 to 28 of 30 targets; now 17 to 19 of
  30. On seed 0 they are the lag-1 of Observation Percent, Observation Count and 1st Max
  Hour; the spread, peak and within of Observation Count; the spread, step and peak of 1st
  Max Hour; the peak, within and step of Arithmetic Mean; and the peak, step, within and range
  of 1st Max Value.

**Classifier and membership** (ADR-0020's harness, `measure.py --mode panel`, one run each,
generation seed 3; the flat row is this branch's table model on the panel's columns):

| | BLS | CPI | EPA |
| --- | --- | --- | --- |
| row classifier AUC, panel 0.1.1 / now / flat | 0.987 / 0.980 / 0.628 | 0.789 / 0.742 / 0.615 | 1.000 / 0.977 / 0.805 |
| per-entity classifier AUC, 0.1.1 / now | 0.951 / 0.976 | 0.944 / 0.967 | 0.999 / 0.998 |
| membership AUC (rows), 0.1.1 / now / flat | 0.539 / 0.580 / 0.626 | 0.497 / 0.495 / 0.756 | 0.529 / 0.489 / 0.657 |
| entity membership AUC, 0.1.1 / now / flat | 0.526 / 0.592 / 0.605 | 0.579 / 0.468 / 0.556 | 0.503 / 0.498 / 0.501 |

ADR-0020's wording still holds in direction: panel rows are easier to tell from real ones
than the table model's (0.98, 0.74 and 0.98 against 0.63, 0.62 and 0.81), and they score
lower in membership on the same columns. "Much lower" is no longer true on BLS: membership
rose from 0.539 to 0.580 and the entity membership from 0.526 to 0.592, close to the flat
model's 0.626 and 0.605. That was one run on 49 series. Established over 5 splits and 3 seeds (Privacy, *Membership
on BLS, established*), the rise is not distinguishable from zero: it is the composition of
that one split. The guide's
sentence now says "lower", not "much lower", and points here.

**What failed, and what was changed for it.** Four plain defects, fixed and measured above:
- *Slightly negative readings:* EPA's PM2.5 means have 0.3% slightly negative readings.
  The rule "any negative value means the identity scale" made them additive and generated
  8.3% negative rows. Now a column with at most 1% negative values (`MAX_NEGATIVE_SHARE`)
  can be on a log scale with an offset (rows at or below `-offset` are left out of the fit):
  0.04% negative.
- *Hard bounds:* a column with a mass at a stored bound (Observation Percent at 100, 1st Max
  Hour at 23, Observation Count at 24) was generated beyond it (163, 130, 51). A bound held by
  at least `min_category_support` rows with no source row beyond it is now a hard limit
  (`panel_parts.hard_bounds`). The bound is then the column's extreme, held by as many rows as
  a category label needs, which is ADR-0007's rule for an atom. A first version that took a
  mass at the bound alone also clipped `tickets` at its tied 99.5% point (7); the "none
  beyond" condition fixes that.
- *Two kinds of entity:* BLS mixes rates near 5 and counts in the millions; a normal over log
  levels drew levels far outside the column (99th percentile 5.4e8 against 5.4e6). An entity's
  level is now held within the column's stored range on the model scale: 99th percentile
  5.37M, 0.6% of rows outside the source range.
- *Validation:* the `sign` check fell back to the schema's lower bound (0) for a column whose
  source has negative values; it now uses the column plan.

**What still fails on public tables, not fixed here (no tuning to them):**
- *BLS:* the median is 2,058 against 65.7. A normal over the levels of a two-kind population
  puts entities between the kinds. Proposed: entity levels as policy-coarsened quantiles of
  the shrunk levels (each quantile at least `min_category_support` entities), or a mixture.
- *Persistence:* CPI and BLS are smoother than the noise allows. Step 0.010 against 0.004,
  lag-1 0.993 against 0.997: the AR root is capped at 0.98 and, with no per-entity trend, an
  index's steady drift goes into the noise. `entity_trend=True` is the existing option.
  Proposed: enabling it when the shrunk slope spread over the history exceeds the noise.
- *EPA sampling schedules:* EPA's daily totals are jumpier: step 0.058 against 0.012, lag-1
  0.55 against 0.92. Missing days are drawn independently at the source's rate (24.6%), while
  the source's monitors sample on schedules (every third or sixth day), so the number of
  monitors reporting changes from day to day. 0.1.1 generated no gaps at all (41,351 rows
  against 29,993). Proposed: a per-entity sampling interval, a share stored per interval with
  at least `min_category_support` entities.
- *EPA, other columns:* a per-monitor constant (Observation Count of 1 or 24) is a two-kind
  population like BLS, and lag-1 targets fail where monitors sample irregularly.

### The entity spread: a bias, corrected
Generated over source spread of entity means (p90/p10 on the raw scale) was 4.17/3.82,
0.879/0.976, 3.08/4.03 and 3.47/3.80. On the model scale, the standard deviation of the
entity means against the source's (10 seeds) separates the causes:
- **Retail: over-dispersed, a bias.** 0.566 [0.518, 0.596] against 0.531. The method of
  moments subtracted a sampling variance of the entity means computed from the demeaned
  within variance and a lag-1 clipped at 0.95, too small for a series with lag 0.97. The
  simulated noise then added back more than was subtracted. The sampling variance is now that
  of the generating AR(1) over each entity's length, subtracted once (`_ar1_mean_var`). Per-
  entity within variances are weighted by their degrees of freedom, so one short entity cannot
  set the persistence (the short-history test caught that). Draws truncated at 3 sd are scaled
  back to the stored sd (factor 1/0.987). Retail now 0.535 [0.492, 0.564]; raw spread 3.86
  [3.50, 4.14] against 3.82.
- **Temperature: seed spread.** 30 stations: 2.95 [2.36, 3.53] against 3.12 on the model
  scale; raw 0.891 [0.753, 1.125] against 0.976.
- **Revenue: no bias.** 0.486 [0.428, 0.541] against 0.481; raw 3.53 [2.91, 3.91] against 3.80.
- **Tickets: under-dispersed, not from the stored distribution.** The stored sd of levels is
  0.280 against 0.282 in the source, but generated means show 0.238 [0.200, 0.273]. The loss
  is in the back-transform of small counts: values within one unit below zero are set to zero
  and counts are rounded, which compresses the means of low-rate teams. Not corrected; a
  count model is the fix (proposed).
- **Profit: slightly over-dispersed.** 2,942 [2,760, 3,230] against 2,759; not explained
  here.

Fixture numbers that changed with these corrections (means over seeds 0 to 4; ranges in
`results-0.2-panel-robustness.jsonl`):

| column | spread | within CV | max |
| --- | --- | --- | --- |
| retail `traffic` | 3.86 | 0.301 | 78,871 |
| retail_tx `traffic` / `transactions` | 3.97 / 5.02 | 0.315 / 0.332 | 81,018 / 31,541 |
| `temp` | 0.891 | 0.929 | 31.2 |
| `tickets` | 3.13 | 0.972 | 12.6 |
| `revenue` | 3.53 | 0.116 | 210,253 |
| `profit` | 3.45 | 0.458 | 19,192 |

### The row-level note (item 9b, now done)
On the ordinary path, a whole-number column modelled as a finite support whose rare values
were merged into a kept value, and a categorical whose rare labels were pooled, now carry a
column note in the profile output and the report. The note gives the number of distinct
values merged and their rows ("fewer than N" below the support), never the values, and says
that `Profiler(policy="research")` keeps every value
(`tests/unit/test_merged_values_note.py`).

### Format additions of this addendum
`columns[c].bounds` (the hard limits, or null) and `columns[c].evidence.negative_share`. Both
are optional on reading.
