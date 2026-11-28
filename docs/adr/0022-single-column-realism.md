# ADR-0022: Columns a classifier separates on their own

**Status:** Proposed (2026-11-27). Adds the optional manifest section `model.date_numbers`, written only when such a column exists, and an optional written form after the parse rule of a numeric-string `pattern`. `FORMAT_VERSION` is not changed by this record. Changes what `ectype.fit(df)`, `Profiler()` and `ectype profile` choose for five kinds of column; existing fingerprints generate as before.

## Context
The development set (30 public tables, `benchmarks/compete/devset/`) scores each column with a one-feature classifier (LightGBM, real holdout rows against as many generated rows; AUC 0.5 means the column alone cannot be told apart). After the coordinate pairs (ADR-0017) and the time of day (ADR-0018), these feature columns were still separated on their own:

| table | column | single-column AUC | what differs, real against generated |
| --- | --- | --- | --- |
| SF fire calls | `data_loaded_at`, `data_as_of` | 1.000, 1.000 | 3 distinct times (99.7% on one); generated values interpolated between them |
| SF 311 cases | `data_as_of` | 0.999 | 19 distinct times, 5 of them on 99.8% of the rows |
| EPA daily PM2.5 | `Date of Last Change` | 0.639 | 141 days; 97 days of at least 10 rows hold 98.4%; generated: 616 days |
| NHTSA complaints | `LDATE`, `DATEA`, `FAILDATE` | 0.832, 0.832, 0.784 | whole numbers `YYYYMMDD`; 18 to 22% of generated values are no date (8% are `20241200`) |
| BLS state unemployment | `value` | 0.839 | numbers kept as text, right-aligned to 12 characters; rates written `4.5` and `5.0`, counts `123456`; generated: unpadded, every value with a decimal |
| SF registered businesses | `location_end_date`, `dba_end_date` | 0.653, 0.660 | dates with spikes (one day holds 8.2%, 84 days hold 42%); generated: at most 1.6% on one day |
| CT tax revenue (148 rows) | `Total Revenue` | 0.670 | 4.7% of generated values exactly 0.0, no source row is 0 |

Every number in this record is a count, share or AUC from the harness; no source value is shown.

Three causes are behind these, and none of them is the shape of a distribution:

- **A quantile grid is smooth.** A timestamp has one model, the policy-limited quantile grid (`EmpiricalMarginal`). Between two stored quantiles it interpolates. A column of a few batch times, or of dates with spikes, is a set of atoms; interpolation puts the generated rows between them.
- **A number is not always a quantity.** `20240131` is a date, and the integers between `20241231` and `20250101` are not; a quantile grid on these integers (coarsened to six significant digits, `20240100`) generates them. `"      4.5"` is written text, and its padding and decimals are part of the value a reader sees.
- **A clipped family makes a point mass.** A normal fitted to a positive amount near zero is clipped at its natural bound; its mass below zero becomes rows of exactly 0. The fit checks of ADR-0007 compare the model with the holdout's point masses, not the other way round.

## Decision

### 1. Timestamps that take a few values are a set of exact values
`profiling.univariate.few_valued_times`: a datetime column whose values held by at least `max(min_category_support, 5)` rows cover at least 98% of its rows (`FEW_TIMES_MIN_SHARE`), with at least two and at most `len(quantile_levels(n, policy))` such values (101 under `standard`), is fitted as a finite support of those values (`DiscreteEmpiricalMarginal.fit_exact`). The values are stored as they are, not coarsened; the rows of rarer values (at most 2%) take the nearest kept value. No weekly calendar (ADR-0012) and no time of day (ADR-0018) is detected on such a column, since both would move its values off the set. The spec is an ordinary `discrete_empirical` marginal; the format does not change.

### 2. Dates written as whole numbers are dates
`profiling.structural.is_date_number`: a whole-number column in which every value is a valid calendar date `YYYYMMDD` (years 1800 to 2200), with at least 30 distinct values over at least 2 months, is profiled as a date: `logical_type` `datetime`, `is_date`, `datetime_unit` `d`, its numeric source type as `physical_dtype`, and the pattern `%Y%m%d`. A value of a smooth integer column in this range is a valid date about 4 times in 100, so 30 distinct valid ones do not happen by chance. The profiler converts the column to a date before anything else, so every later step (marginals, calendars, orderings, targets) sees a date; `io.values` reads `20240131` as the day and writes a generated day back as that number. In expressions the column is a date (`expressions._date_number_expr`): a function of it found by ADR-0011 (`year(MANUF_DT)`) is computed on the generated numbers too.

`model.date_numbers` lists these columns, and a reader refuses a file where the list and the columns differ. The list carries no information the columns do not; it is there so that a reader that does not know this convention refuses the file (an unknown field) instead of writing day numbers.

### 3. Numbers kept as text keep their written form
`profiling.structural.written_form` records, after the parse rule of the column's `pattern` (`numeric_parse;w=12;d=0:1,1:1,3:0;na=-`):

- **width**: every non-null string has the same length and is padded on one side only;
- **decimals by decade**: in each decade of magnitude (`floor(log10 |x|)`) held by at least `max(min_category_support, 5)` rows, the number of decimals every row of that decade is written with; kept only when the decades differ, never for scientific notation;
- **missing values**: the NA token when every missing value is written with the same one (a token of the fixed list `NUMERIC_NA_TOKENS`).

`io.values` writes generated numbers in that form. A reader that only knows the parse rule ignores the rest and writes the numbers as before; percentages (`numeric_parse:%`) get no written form, because an older reader recognises them by the pattern's end.

### 4. A fitted family may not make a point mass the data do not have
`profiling.univariate._spike_check`: when a parametric family has passed the checks and is refitted on all rows, the model's quantiles at 4,000 levels, rounded like the column's codec, give the mass it puts on any single value. When a mass of at least 1% (`ATOM_ABS_TOL`) sits on a value whose rows are unlikely under it (one-sided binomial test on all rows, `P(X <= rows) < 0.001`), the family is refused and the next one, or the non-parametric model, is used. The test is on all rows: on a holdout of 30 rows a 2% spike cannot be told from noise, and on 150 rows it still cannot (3 rows expected), so a small table keeps the clipped family. Only the choice changes, not what is stored.

### 5. Dates keep their spikes
`profiling.univariate.default_candidates`: a datetime column whose every value is a whole day (a date, or a timestamp at midnight) and that has a value of at least `max(min_category_support, 5)` rows may also be fitted with the spike-and-slab model of ADR-0007 (`mixed`), chosen by the same checks as for numbers. A date stored as a timestamp gets a lattice of one day (`MixedMarginal.fit`): without it, every day many rows share would count as a spike, since a timestamp is too large for the decimal lattice. The model is kept only when its atoms hold at least 5% of the rows (`DATE_SPIKE_MIN_SHARE`); otherwise the quantile model is kept as before. A timestamp with a time of day is left as it was: the map of ADR-0018 would move its spikes.

### 6. What is recorded
Each decision is in the column's notes: few distinct times (`few distinct times (3 held by at least 10 rows each ...)`), a date written as a number, the written form, dates with spikes (how many, and their share of the rows), and a family refused for a point mass of its own (the family, its mass, the rows that hold the value). The marginal diagnostics hold the same facts (`n_values`, `date_spike_share`, `spike_refused`), coarsened.

### 7. Randomness and determinism
Nothing here draws a random number at generation: the marginals are sampled as before, and the codec's conversions and written form are functions of the value. Parallel generation writes the same bytes as sequential generation (`test_parallel_generation_is_byte_identical` in `tests/unit/test_single_column_realism.py`, with a batch timestamp, dates written as numbers and a fixed-width text column).

## Privacy
What a fingerprint stores that it did not before, and under which rule:

| decision | stored | rule |
| --- | --- | --- |
| 1. few-valued times | each kept time, exactly, and its share | a time is kept only when at least `max(min_category_support, 5)` rows hold it (20 under `strict`, 10 under `standard`, 5 under `research`), the rule of a category label; at most as many values as the policy's quantile grid; shares coarsened to the policy's digits |
| 2. dates as numbers | nothing new: the marginal is the one a date column of the same days gets | `test_date_numbers_store_what_a_date_column_stores` compares the two specs under each policy |
| 3. written form | a width every row shares; a count of decimals per decade of at least `max(min_category_support, 5)` rows; a token of a fixed list | no value is stored |
| 4. refused family | nothing new: another existing model is kept | |
| 5. dates with spikes | each spike day, exactly, and its share | the atom rule of ADR-0007: a day held by at least `max(min_category_support, 5)` rows and that many more than its neighbours |

Tests per policy (`strict`, `standard`, `research`): `test_few_valued_times_store_values_by_the_category_rule` (a value of 7 rows is stored under `research` only, a value of 3 rows never), `test_written_form_decades_follow_the_policy`, `test_date_spikes_kept_by_the_category_rule`, `test_date_numbers_store_what_a_date_column_stores` and `test_clipped_family_refused_when_the_data_have_no_spike`.

Generated values can now equal source values more often: a batch time or a spike day is reproduced exactly, as a category label always was. Membership AUC (the harness's `privacy_suite`) is unchanged within its noise on the 30 tables (table below). The largest move is on the 148-row tax table, 0.522 to 0.556 on the protocol's seeds. Over four splits and three generation seeds it averages 0.502 before and 0.501 after, with a spread of 0.05 between runs and a mean paired difference of -0.001.

## Measurements
The development set's protocol (`run.py devset run`, defaults, at most 60,000 rows, seed 0 split, seed 1 generation). "Before" is the integration branch with ADR-0017 and ADR-0018 (`_devset-0.2-coords-intraday.jsonl`), "after" is this change, same seeds. Feature-column AUC is the classifier on every feature column; the single-column AUC is the column alone.

| table | feature-column AUC | single-column AUC | membership AUC | fit (s) |
| --- | --- | --- | --- | --- |
| SF fire calls | 1.000 -> 0.770 | `data_loaded_at` 1.000 -> 0.500; `data_as_of` 1.000 -> 0.500 | 0.514 -> 0.507 | 109 -> 104 |
| SF 311 cases | 1.000 -> 0.739 | `data_as_of` 0.999 -> 0.498 | 0.505 -> 0.505 | 64 -> 49 |
| NHTSA complaints | 0.996 -> 0.682 | `LDATE` 0.832 -> 0.526; `DATEA` 0.832 -> 0.528; `FAILDATE` 0.784 -> 0.546 | 0.500 -> 0.500 | 78 -> 80 |
| BLS state unemployment | 0.850 -> 0.526 | `value` 0.839 -> 0.499 | 0.493 -> 0.494 | 7 -> 8 |
| SF registered businesses | 0.780 -> 0.705 | `location_end_date` 0.653 -> 0.506; `dba_end_date` 0.660 -> 0.537; `location_start_date` 0.569 -> 0.508 | 0.502 -> 0.502 | 54 -> 47 |
| EPA daily PM2.5 | 0.833 -> 0.804 | `Date of Last Change` 0.639 -> 0.527 | 0.503 -> 0.505 | 60 -> 63 |
| LA parking citations | 0.632 -> 0.591 | `issue_date` 0.592 -> 0.506 | 0.498 -> 0.505 | 38 -> 36 |
| CFPB complaints | 0.593 -> 0.570 | `Date received` 0.582 -> 0.503; `Date sent to company` 0.580 -> 0.505 | 0.492 -> 0.492 | 20 -> 22 |
| NYC daily weather | 0.660 -> 0.598 | six numbers kept as text, right-aligned to 5 characters | 0.498 -> 0.498 | 128 -> 139 |
| CT tax revenue (148 rows) | 0.808 -> 0.609 | `Total Revenue` 0.670 -> 0.383 | 0.522 -> 0.556 (see *Privacy*) | 35 -> 37 |

Which decision acts where: 1 on SF fire, SF 311, EPA, and the quarter's dates of LA parking (`issue_date`, 90 days) and CFPB (`Date received`); 2 on NHTSA; 3 on BLS and the NYC weather table; 4 on the tax table (four amounts that were clipped normals); 5 on SF registered businesses. Single-column AUCs below 0.5 on the 36-row holdout of the tax table are noise.

On all 30 tables (`run.py devset compare`, noise 0.02): 10 tables better beyond noise, none worse, no failure; median feature-column AUC 0.777 -> 0.739; tables at 0.95 or worse 6 -> 3; tables at 0.75 or better 11 -> 16; worst membership AUC 0.539 -> 0.556 (the tax table above). Fit times move within the run-to-run spread of a shared machine.

**On fabricated tables with a known answer** (`tests/unit/test_single_column_realism.py`): a batch timestamp of four values is generated on exactly those values with shares within 0.02; `YYYYMMDD` columns generate valid dates only, month shares within 0.05 total variation, and their order (`closed >= opened`) kept on 99% of rows; a fixed-width column of rates and counts is written right-aligned to 12 characters, one decimal below 100 and none from 1,000, missing values as `-`; a positive amount near zero no longer gets a normal with 3% of its rows on 0; end dates with 10% and 5% spikes keep them within 0.015.

## Consequences
- **What is not fixed, and why.**
  - *Flights `WheelsOff` (1.00).* The generator wrote one value on every row: a defect of the entity groups of ADR-0013, fixed in the *Addendum* below.
  - *USGS `updated` (0.92).* Bulk re-reviews: 95% of the rows fall in the busiest 1% of hours (generated: 10%), and only 22% are on exact repeated values. A burst is a window, not a value, and a window of minutes is finer than anything the policy lets a fingerprint store about one timestamp column. Not attempted.
  - *Survey weights (HPS, about 0.70).* Weighting cells: 50% of the holdout rows sit on values that at least 10 training rows share, and the generated rows reproduce them (48%); 36% sit on values shared by 2 to 9 training rows, which the policy does not let a fingerprint store. This is the price of the disclosure rule, not a defect.
- **A date with faint spikes** keeps its quantile model (the 5% threshold). With a day lattice the ordering repair of ADR-0009 puts a row that was less than a day's mass out of order on the bound day, which measured 2.5 points more ties than the quantile model on the fabricated permit table; a column with weak spikes gains too little to pay for that.
- **Few-valued times have no calendar and no time of day.** Their weekday and hours are those of their values, exactly.
- **Expressions on a date written as a number** take a date: `year(opened) >= 2020`. A constraint written on the raw number (`opened >= 20200101`) is refused when it is checked, with the column named; override the logical type to keep the column as integers.
- **The thresholds** (98%, 30 distinct values over 2 months, the binomial p-value of 0.001, 5% of spikes) were set by judgement, not derived; each column's notes and diagnostics show the statistic it was decided on.

**Golden file.** The golden table has none of these columns: its fingerprint, Parquet and CSV hashes are the same as on the branch this change starts from (whose fingerprint hash already differs from the recorded one since ADR-0018).

## Addendum: entity groups label a value the same way on both sides (2026-11-27)

**Cause.** The fit labelled the key and anchor values it stores from the profiler's frame, where a 0/1 boolean stored as `0.0`/`1.0` is a number (labels `"0"`, `"1"`); the generator labelled the decoded rows, where the same column is a Boolean (`"True"`, `"False"`). Every generated row then disagreed with its key's anchor, no key had the row's anchor value, and every row went to the pooled key: on the flights table `WheelsOff` (a group anchored on `Cancelled`) took one value on every row.

**Decision.** `profiling.entity.entity_labels` labels a value by what it is, whatever form the frame holds it in: a boolean `True`/`False` (from a Boolean, 0/1 numbers or its source labels), a whole number without a decimal point and any other number as a float is written (numbers kept as text are parsed first), a date or timestamp by its epoch value; text and categories as before. Both the fit and the generator use it, so the table is found from either side. A stored value is written into a decoded row through the column's own codec (`entity_values`), so it has the decoded form exactly. The labels of a fingerprint written before are put in the same form when its tables are compiled (`stored_labels`: `"0"`/`"1"` of a 0/1 boolean, `"1.0"` of a whole float); a fixture written by the engine before this change (`tests/unit/fixtures/entity-labels-0.4.0.dfp`) generates with 7.0% of its rows on the pooled key, which its marginal gives (7.1%), where that engine put 91% there. The labelling is a one-to-one map of the values, so detection finds the same groups and stores the same entries: only the text of a label changes (`test_canonical_labels_store_nothing_new`).

Measured by type (`tests/unit/test_entity_labels.py`; anchors: a Boolean, 0/1 integers, 0.0/1.0 floats, integers stored as floats, whole numbers kept as text, each with empty anchor cells; keys: text, zero-padded codes, integer codes and the same codes stored as floats): the share of generated rows on the pooled key is that of the key's marginal within 0.03, and more than 97% of the rows with a key hold its entry. Before the change only the 0.0/1.0 float anchor failed (91% pooled): a 0/1 integer is decoded as an integer and labelled alike on both sides. Dates, timestamps and continuous values are never keys, attributes or anchors of a group.

**The same comparison elsewhere.** Checked: computed columns (ADR-0011) do not take a column whose stored form differs from its model (numbers kept as text) as an input, never take a boolean as one, and read a date written as a number through its codec; near-copies (ADR-0021) compare numbers and dates as values and categories as text of the source's type, which a decoded categorical keeps; reference keys (ADR-0013) and coordinate cells (ADR-0017) look up no stored label at generation. None had the defect.

**A guard.** After the joint model is fitted, `check_tables` decodes rows from it (the sample the calendars or the time of day draw, or one of 20,000 rows) and compares, per group, how often a key has an entry and how often a row with an entry holds another anchor value than its key's, with the same shares on the source rows. A group whose keys are found less than half as often, or whose disagreement is more than 0.5 above the source's, gets a note on its key column; the figures are in `diagnostics["entities"]["checks"]`. With the labels read as before this change, the fixture's group fails it (89.6% disagreement); with canonical labels it passes (under 10%). It costs 0.1 to 0.2 s per fit, plus 2 to 3 s for its own sample on a table without calendars or time of day (measured on five development tables).

On the 15 development tables with a group, the guard fails on one, for a reason other than labels: on the mortgage table a census tract is anchored on the median age of its housing (62 values), which the joint model ties only loosely to the tract; 76% of model rows hold another age than their tract's, and the step that keeps a key with its anchor reassigns their tract. That is the dependence between the two columns, not their labels (the same 76% with the labels read either way), and is left to the work on dependence between columns.

**Measurements** (development-set protocol, three generation seeds where the result moved; before is this branch before the change):

| table | groups | feature-column AUC | `WheelsOff` alone | rows on the pooled key | membership AUC |
| --- | --- | --- | --- | --- | --- |
| flights, seed 1 | 7 | 1.000 -> 0.779 | 1.000 -> 0.533 | 100% -> 1.5% | 0.498 -> 0.498 |
| flights, seed 2 | | 1.000 -> 0.774 | 1.000 -> 0.546 | 100% -> 1.4% | 0.505 -> 0.505 |
| flights, seed 3 | | 1.000 -> 0.762 | 1.000 -> 0.533 | 100% -> 1.4% | 0.502 -> 0.502 |

On the other 14 tables with a group (mortgages, purchase orders, county ages, consumer complaints, inpatient and physician claims, small-business loans, parking citations, food inspections, fire calls, registered businesses, nursing facilities, vehicle complaints, air quality) the labels already agreed: generated rows, feature-column AUC and membership AUC are the same before and after (seed 1). The golden fingerprint, Parquet and CSV hashes do not change.
