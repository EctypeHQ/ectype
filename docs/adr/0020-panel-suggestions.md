# ADR-0020: Panels, per-entity events and series are suggested, never applied silently

**Status:** Proposed (2026-11-27). No format change: suggestions are written to `manifest.diagnostics["temporal"]`, a free-form section, and only when there is one. `FORMAT_VERSION` stays at 0.4.0.

## Context
Many tables are many rows per entity, ordered in time: one row per monitor per day, one row per price series per month, one row per contract action with many actions per contract. The engine has models for that shape (`ectype.temporal`: a hierarchical panel model, an event model with per-entity sequences, a regular-series model; design §3.5), but until now a user had to know to ask for them.

**What happened with nothing passed.** `Profiler()` has `temporal=None` by default, and with it no temporal detection runs at all. The table is fitted as a flat table: every row is drawn on its own from the joint model, so an entity's rows do not hang together. The entity key is an ordinary categorical (or a pseudonym, or a reference key of ADR-0013 when its name says so and its values are rare), its attributes may be tied to it by an entity group, and nothing models how one row of an entity follows the previous one. To get the panel model a user had to write `Profiler(temporal={"time_col": "date", "entity_col": "station"})` (or `temporal="auto"`, which applies whatever `detect_temporal_shape` finds, silently), then generate with `generate_temporal` or the `timeseries` command. The `profile` command had no temporal option.

**What a flat fit loses.** Three public panel-shaped tables, each sampled as whole entities with seed 0 into a training table and an entity-disjoint holdout of at most 30,000 rows each (`benchmarks/panels/measure.py`; `Profiler(seed=1)`, `generate(n, seed=3)`):

| table | entities (train) | rows per entity, real / synthetic (10th, 50th, 90th percentile) | lag-1 autocorrelation within entity, real / synthetic | columns constant within entity: share of entities, real / synthetic | classifier AUC, per-entity features |
| --- | --- | --- | --- | --- | --- |
| EPA AQS daily PM2.5, 2023 (monitor x day, 30 columns) | 127 | 60, 254, 363 / 53, 252, 402 | daily mean 0.59 / 0.09 | 20 columns: 96% / 72% | 0.99 |
| BLS LAUS states, monthly (series x month, 4 columns) | 49 | 610, 610, 610 / 580, 612, 637 | value 1.00 / 0.96 | none | 0.99 |
| Statistics Canada CPI 18-10-0004 (series x month, 15 columns) | 55 | 491, 578, 578 / 492, 567, 613 | value 1.00 / 0.87 | 7 columns: 100% / 80% | 0.94 |

The per-entity classifier (rows, and per measured column the mean, the within-entity standard deviation and the mean absolute step from one row to the next) separates real from synthetic entities almost perfectly, and its strongest feature is the step from one row to the next on every table: a flat model's entity is a bag of independent draws. The lag-1 autocorrelations of the BLS and CPI values look kept only because those series differ so much in level that the entity mean dominates; the step between consecutive rows does not (CPI: median step 0.012 of a standard deviation in the source, 0.056 in the output).

## Decision

### 1. A detected panel, time series or key is a suggestion
`Profiler.fit` (with `temporal` unset and `suggest_temporal=True`, the default) runs `ectype.temporal.suggest.suggest_temporal` on the source frame, after the structural profile and before anything is fitted. It never changes the fit. What it finds goes to `manifest.diagnostics["temporal"]` as `{"suggested": [...], "not_selected": [...]}`, and is read back as `Fingerprint.temporal_suggestions`. This is the rule of design §3.6 for an inferred constraint that does not hold on every row: the evidence is recorded, and the user decides.

The section is written **only when something is suggested**. A table without a suggestion therefore gets byte for byte the fingerprint it got before this ADR (the golden test's table, which has a date and a region of four levels, is one), and the near misses of a table with a suggestion are listed with it.

### 2. The evidence
For each `Date`/`Datetime` column and each candidate key (a string, categorical or whole-number column that is not continuous, a constant or derived, with between 3 and `n/3` values), all of the following, in this order:

| rule | threshold | why |
| --- | --- | --- |
| key and time filled together | on half of the rows (`MIN_FILLED`) | A key that is empty on most rows does not name the rows' entity. |
| the key repeats | the median key has 3 rows or more, and keys with 3 or more hold half of the keyed rows (`MIN_ROWS_PER_ENTITY`, `MIN_REPEAT_SHARE`) | An id that occurs once or twice per value is not observed over time. |
| enough entities for the policy | at least 3, and at least the policy's `min_category_support` (10 under `standard`, 20 under `strict`, 1 under `research`) | The panel model stores summaries over all entities (section 6); this keeps each backed by as many entities as a category label needs. |
| one row per entity per time step | at most 20% of the rows share their (key, time) with another row (`MAX_DUPLICATE_SHARE`) | A category repeated on many rows of one day (a sales channel, a state) is not an entity observed over time. |
| the shape | `detect_temporal_shape(df, time, key)` says `panel` (regular per-entity series, with a cadence) or `events` (irregular) | So that a confirmed suggestion fits exactly what was offered. |
| **the entity test** | for at least one value column, the mean squared step between consecutive rows of a key (on ranks; for a category the share of consecutive pairs that differ) is at most 0.8 of the same statistic with the keys shuffled among rows close in time, and below it by at least 4 shuffled standard deviations (`MAX_RATIO`, `MIN_Z`, 8 shuffles) | See below. |
| **the order test** | the same statistic against each key's rows in random order, with the same thresholds: required with fewer than 30 keys (`MIN_ENTITIES_LEVEL_ONLY`) and for irregular timestamps | A key of a few levels with a level of its own and no history is a category, which the flat model ties to the other columns (ADR-0013 draws the line at 30 too). Irregular rows of a key that share a level but do not follow one another are what entity groups describe. |

**Why the keys are shuffled among rows close in time.** A trend, a season or a table sorted by date makes neighbouring rows alike whatever the key. The shuffle sorts the rows by time, cuts them into blocks of 32 (`BIN_ROWS`) and permutes the keys inside each block: every shuffled key keeps the real key's spacing in time and loses only which rows are its own. Whatever time alone explains is in the baseline, so only what the key adds is evidence. A shuffle over all rows would credit the key with the trend; a shuffle within the key (the order test) would credit it with nothing but its order.

**Attributes.** A value column constant within at least 90% of the keys (`ATTRIBUTE_SHARE`), such as a monitor's coordinates, is an attribute of the entity: it would pass the entity test trivially and says nothing about time. It is left out of both tests and listed in the reasons. A panel needs at least one numeric column that varies within the key.

At most 24 keys per time column are tested (the fewest duplicates first), on at most 16 numeric and 8 categorical value columns, on at most 200,000 rows (whole entities, by a seeded hash of the key). Suggestions are ranked by the mean ratio of the passing columns plus the duplicate share; up to three are kept, and up to ten near misses with their reason. If no key qualifies and the table is one regular series (`detect_temporal_shape` with confidence 0.9 or more) whose order test passes, a `series` is suggested.

The thresholds were set on the fabricated cases of section 5 and the three tables above, not derived.

### 3. What is offered
A `TemporalSuggestion`: an id (`t_0001`), the shape (`panel`, `events` or `series`), the time column, the entity column, the spacing (`regular` with its cadence, or `irregular`) and its regularity, the number of rows and entities and the 10th, 50th and 90th percentile of rows per entity (coarsened by the policy), the duplicate share, every column's entity and order test (statistic, shuffled mean and spread, ratio, z, passed), and the reasons in words. `option()` is the `temporal=` value that confirms it; `summary()` is the sentence the CLI prints.

### 4. Where it appears, and how it is confirmed or declined
- **Python:** `fp.temporal_suggestions`. Confirm by fitting again: `Profiler(temporal=fp.temporal_suggestions[0])` (a suggestion is accepted where a dict is). A suggestion cannot be confirmed on the fingerprint alone, as a constraint is, because the panel model is fitted on the rows.
- **CLI:** `ectype profile` prints each suggestion and the command that confirms it; `ectype inspect` lists them; `ectype profile --temporal time=COL,entity=COL` (or `auto`) confirms. Time-ordered output comes from `ectype timeseries`.
- **Profile report:** the *Structure* section has "Rows that follow an entity over time", with the option that confirms it; the near misses are under "Considered and turned down".
- **Declining** is doing nothing. `Profiler(suggest_temporal=False)` (CLI `--no-temporal-suggestions`) skips the search; it is recorded in the configuration only when set, so the configuration hash of every other fit is unchanged.

Confirmation routes the fit to the existing temporal path (`fit_temporal_section`): the fingerprint keeps its flat model and gains a `temporal` section; `Generator` still generates the flat table and `generate_temporal` the time-ordered one.

### 5. False positives tested (`tests/unit/test_temporal_suggest.py`)
| case | what refuses it |
| --- | --- |
| Transactions sorted by date, 20 a day for 300 days, a sales channel of four levels with a level of its own, a trend in the amounts | four keys is fewer than the policy needs (`standard`); under `research`, 100% of the rows share their channel and day with another row |
| One row per day for 1,500 days, sorted, a shift label of five levels that carries nothing, a strong trend | the policy; under `research`, the entity test: consecutive rows of a label are alike because they are close in time, and the time-matched shuffle keeps exactly that |
| A ticket number reused at random (about four rows each) on 6,000 rows sorted by date, values with a trend and a season | the entity test |
| A customer key with a region on every row and purchases on random dates whose amounts do not depend on the customer | the region is an attribute; the amount fails the entity test: an entity group, not a panel |
| Eight stations, 200 days each | a panel under `research`; under `standard` and `strict` too few entities for the policy |

And what is suggested: 40 stations x 150 days (`panel`, `1d`, the region recognised as an attribute), 300 contracts with 6 to 15 irregular actions whose amounts follow the previous one (`events`, irregular), a single daily series with AR noise (`series`). On the three public tables the suggestion is the panel of the table's real key: the monitor (with the site address and the site name, which split a few monitors, as weaker suggestions 2 and 3), the BLS series id, the CPI vector; the geography and product columns of the CPI table are refused as categories repeated within a month.

### 6. Privacy
The suggestion stores column names, counts of rows and entities coarsened by the policy, a cadence and test statistics: nothing about a row or a key.

The confirmed panel path stores, beside the unchanged flat model: the global trend, seasonal coefficients and level shifts (fitted on time effects pooled over all entities), one mean vector and one covariance matrix of the entity effects (intercept, slope, seasonal scale per value column) over all entities with enough rows, the pooled AR coefficients, GARCH parameters and an innovation marginal under the policy's quantile rules, and the entity lifetimes as quantiles at `quantile_levels(n_entities, policy)`, so each stored lifetime quantile summarises at least `min_category_support` entities (one per entity under `research`, which stores every value elsewhere too). Per-entity values are never stored, and generated entities get fresh keys (`entity_000001`). Every number in the section is coarsened to the policy's significant digits. With section 2 requiring as many entities as `min_category_support`, every stored summary of entity effects stands for at least that many entities. `tests/integration/test_panel_suggestions.py::test_panel_path_stores_no_entity` checks, under `strict`, `standard` and `research`: no key value is in the confirmed archive that the flat archive does not already hold, the section names no key, the entity-effect arrays have the size of the parameter list, the lifetime arrays at most one entry per `min_category_support` entities, and the other arrays are small and independent of the number of entities.

### 7. A defect fixed on the way
On the CPI table the confirmed fit failed: "only 1 entities are long enough (>= 7 steps) to estimate entity effects". With a seasonal scale per entity the model regresses each value column on an intercept, a slope and the global seasonal profile; for a column constant within every entity (the CPI's unit and coordinate codes) the global time effects and so the seasonal profile are zero, the design matrix loses a rank, and every entity is refused. The panel model is unchanged. Instead, `fit_temporal_section` leaves such columns out of the default value columns of a panel (an explicit `value_cols` is used as given): a column that is constant within each entity has no course over time to model. This changes the fit for `temporal=` users only on tables that have such a column; before, those fits failed when a season was found and otherwise spent three entity parameters on a constant.

## Consequences

**Before and after, on the same tables and samples.** "Flat" is `Profiler(seed=1)` and `Generator.generate(n_train, seed=3)`; "panel" is the first suggestion confirmed, `Profiler(seed=1, temporal=suggestion)`, and `generate_temporal(mode="resample", count_policy="natural", seed=3)` (as many new entities as the training table, lifetimes drawn). The panel output has the entity, the time and the measured columns only; row measures compare the flat output on all its columns and on those same columns. Classifier AUC is `harness.metrics.detection` (LightGBM, 5-fold) against the training table; membership is `harness.metrics.privacy_suite` with the entity-disjoint holdout; the entity membership AUC tells training from holdout entities by the distance of their per-entity features to the nearest synthetic entity. One run each.

| | EPA flat | EPA panel | BLS flat | BLS panel | CPI flat | CPI panel |
| --- | --- | --- | --- | --- | --- | --- |
| row classifier AUC, all columns | 1.000 | | 0.632 | | 0.806 | |
| row classifier AUC, the panel's columns | 0.820 | 1.000 | 0.629 | 0.987 | 0.630 | 0.789 |
| per-entity classifier AUC | 0.987 | 0.999 | 0.992 | 0.951 | 0.942 | 0.944 |
| rows per entity, KS distance to the holdout | 0.25 | 0.38 | 0.53 | 0.00 | 0.35 | 0.49 |
| lag-1 autocorrelation of the main value (holdout: EPA 0.59, BLS 1.00, CPI 1.00) | 0.09 | 0.99 | 0.96 | 1.00 | 0.87 | 1.00 |
| median step / standard deviation (holdout: EPA 0.233, BLS 0.000, CPI 0.012) | 0.397 | 0.053 | 0.000 | 0.001 | 0.056 | 0.017 |
| membership AUC (rows), all columns | 0.916 | | 0.621 | | 0.851 | |
| membership AUC (rows), the panel's columns | 0.659 | 0.529 | 0.621 | 0.539 | 0.753 | 0.497 |
| entity membership AUC | 0.515 | 0.503 | 0.605 | 0.526 | 0.548 | 0.579 |
| fit seconds (suggestion included) | 52.6 | 47.9 | 3.8 | 5.6 | 7.5 | 8.7 |

**This is a negative result for realism, and it is why the rule is "suggest".** Confirming the suggestion does not lower the classifier score on any of the three tables; on the rows it raises it. What the panel model gets right is the course of an entity: the step from one row to the next (CPI 0.056 to 0.017 against 0.012), the entity's own history, the absence of copied rows. What it gets wrong is visible to a row classifier:

- **Entity effects are one multivariate normal.** The BLS series are rates near 5 and counts in the millions; a normal over their levels draws levels no series has, and the value column alone separates the rows (AUC 0.90 on that column).
- **Value columns are continuous.** EPA's observation count and percent are a few whole numbers; the panel model draws them as continuous AR series (AUC 1.00 on those columns).
- **One cadence for every entity.** EPA monitors sampling every third or sixth day are generated daily: rows per entity move up (median 254 to 362) and the step between consecutive rows shrinks below the source's (0.053 against 0.233).
- **Lifetimes are start and length fractions.** The CPI series are mostly balanced; drawn lifetimes put the 10th percentile at 503 rows against 491 and leave the KS distance at 0.49.

**Membership improves, and on the same columns.** Part of the drop comes from the columns the panel path does not generate (EPA: 0.916 on all columns, 0.659 on the panel's), and the rest from the panel model itself: on the same columns 0.659 to 0.529 (EPA), 0.621 to 0.539 (BLS), 0.753 to 0.497 (CPI). The flat model reproduces each training entity's rows closely (its levels and value combinations), the panel model draws new entities from a distribution over all of them. The large flat values (0.92 and 0.85 on all columns) are an entity-level effect that a row split hides: the holdout is other monitors and other series, and the flat output reproduces the training entities' attributes (coordinates, county, product), which a distance attack sees. That is a finding about today's flat path on panel tables under an entity split, not about this change; it belongs to the privacy work of 0.3.

**Behaviour changes.**
- A fingerprint of a table with a suggestion has `diagnostics["temporal"]`, so its content hash changes; its generated rows do not (`test_unconfirmed_suggestion_changes_no_output` compares 2,000 generated rows and the manifests). Tables without a suggestion are unchanged byte for byte; the golden test passes without re-recording.
- `Profiler(suggest_temporal=False)` adds `suggest_temporal` to the configuration (and so to the configuration hash); the default adds nothing.
- With `temporal=` and no `value_cols`, a panel leaves out columns constant within every entity (section 7).
- Fit time: the search took 0.2 to 3.6 seconds on the samples above (EPA, 30 columns, 3.6 s of a 50 s fit).

**Not done, and open.**
- **The panel model is not a full table model.** Its output has the entity, the time and the numeric value columns; categorical columns, attributes and discrete counts are not generated with it, and its entity effects are one normal. Joining the panel model's course of an entity with the flat model's columns (draw an entity's attributes once from the flat model, condition its rows on them) is roadmap item E2 and was not attempted here.
- **Composite keys.** EPA's monitor is a state, county, site and instrument number; the measurement built the key as one column first. A key made of several columns is not looked for.
- **Sequence columns.** Only `Date` and `Datetime` columns are time candidates; a year stored as a whole number is not, because the temporal models need a date.
- **Irregular samplers in a regular panel.** A panel of daily and every-third-day monitors is offered as one daily panel, which is what the panel model then fits.
- **Thresholds** (`MAX_RATIO` 0.8, `MIN_Z` 4, `MAX_DUPLICATE_SHARE` 0.2, `MIN_ENTITIES_LEVEL_ONLY` 30, `ATTRIBUTE_SHARE` 0.9, `BIN_ROWS` 32) rest on the fabricated cases and three public tables.
- One seed, one sample per table; the per-entity classifier sees 49 to 127 entities per side, so its AUCs are coarse.

## Addendum (2026-11-27): the suggestion says what it gives, not that it is better
**Decision.** Panel, event and series suggestions ship in 0.2 as decided above, but every place that shows one (the lines of `ectype profile` and `ectype inspect`, the profile report, guide page 10) says what was found and what confirming it is for, and that nothing changes otherwise. None of them says or implies that a confirmed panel is better, recommended or an improvement to the generated table. The sentence is `TemporalSuggestion.what_for()`: "For time-ordered output per entity, fit with --temporal time=COL,entity=COL (then generate with `ectype timeseries`). The table model is unchanged if you do nothing." ("per entity" is left out for a series.) The guide's section on suggested panels states what the panel model gives and what it does not, and points to the time-series sections.

**The measurement it rests on** (Consequences above, `benchmarks/panels/`; three public tables, one run each). A confirmed panel gives an entity's rows a course from one period to the next (lag-1 autocorrelation of the main value 0.99, 1.00 and 1.00 against 0.59, 1.00 and 1.00 in the holdout and 0.09, 0.96 and 0.87 for the table model; on CPI the median step is 0.017 of a standard deviation against 0.012 in the holdout and 0.056 for the table model, while on EPA the panel is smoother than the source, 0.053 against 0.233, because monitors that sample every third or sixth day are generated daily) and much lower membership scores on the same columns (0.529, 0.539 and 0.497 against 0.659, 0.621 and 0.753). Its rows are easier to tell from real ones (row classifier AUC on the panel's columns 1.000, 0.987 and 0.789 against 0.820, 0.629 and 0.630), and its output has only the entity, the time and the numeric value columns. Whether that is the better table depends on what it is for, so the text describes and does not rank.

**What did not change.** Detection, thresholds, what is stored in `diagnostics["temporal"]`, `summary()` and the generated rows. Only wording and the tests of wording changed.
