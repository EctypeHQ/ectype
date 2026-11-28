# ADR-0018: Generated timestamps keep the structure of their time of day

**Status:** Proposed (2026-11-27). Adds the optional section `model.intraday` to the manifest. `FORMAT_VERSION` is not changed by this record; the section is to be published with the next format version (see *Schema*).

## Context
A timestamp column is modeled as one number, its epoch in microseconds, with an `empirical` marginal (`profiling.univariate.default_candidates`: a timestamp has no other candidate). Under `standard` that is a grid of at most 100 quantiles over the whole range, coarsened to six significant digits, about three hours at today's epochs. A generated value is an interpolation between two grid points: smooth over the day, and at microsecond resolution. The calendar of ADR-0012 moves a timestamp by whole days and keeps that time of day.

Real timestamps are not like that. Measured on three public tables (30,000 rows sampled with seed 0, 24,000 to fit and 6,000 held out; `Profiler(seed=0)`, 24,000 rows generated):

| table, column | real | synthetic (0.1.0) |
| --- | --- | --- |
| bike-share trips, `Start_Time`: values on whole seconds | 100% | 1.5% |
| bike-share trips, `Start_Time`: hour-of-day distance to the holdout (total variation) | | 0.14 |
| parking citations, `issue_date`: at midnight (a date stored as a timestamp) | 100% | 1.5% |
| parking citations, `issue_time` (`1435` for 14:35): "minutes" 60 to 99 | 0 | 13.3% |
| service requests, `requested_datetime`: seconds zero | 79.9% | 1.7% |
| service requests, `closed_date`: at midnight | 2.9% | 0 |
| service requests, `requested_datetime`: hour-of-day distance | | 0.31 |

A classifier finds this at once. Given each timestamp as its epoch only, `harness.metrics.detection` (LightGBM, 5-fold) separates `issue_date` alone with an AUC of 0.98; given the parts of the timestamp (seconds since midnight, second, minute, weekday, microseconds), every timestamp column of the three tables alone is separated with an AUC of 0.999 to 1.0.

The cause is the one ADR-0012 named for the weekday: a marginal is smooth below its resolution, and none of this is a property of the shape of a distribution. It is the lattice the values live on (whole seconds, quarter hours, midnight) and the day inside each date.

## Decision

### 1. A step after the calendars, on the generated values
Nothing upstream changes: marginals, differences, orderings, calendars and the joint model are fitted and sampled as before. For a column with structure in its time of day, `model.intraday` holds an `IntradaySpec`, and the generator runs it right after the calendars (`profiling.intraday`). A value is read as a **day** and a **time of day** in UTC days (section 5); the day is never changed, the time of day is:

1. **mapped** onto the source's day: a row at level `u` of the model's time of day (`model`, a grid fitted on model rows, per weekday slot) takes the source profile's quantile at `u` (`profile`, shares of fixed parts of the day). This is the monotone map from one distribution of the day to the other, so rows keep their order within the day and move as little as such a map allows (one-dimensional optimal transport);
2. **rounded** to a heaping level drawn with the source's weights (`levels`; a level of a whole day means midnight; a time is never rounded out of its day: 23:40 rounded to the hour is 23:00);
3. **floored** to the column's step (`step`).

Two designs were considered first.

- **The time of day as a hidden column of the joint model.** It would let the hour depend on other columns, which the step after decoding cannot. But a hidden column needs a transform kind of its own in the working frame, in the encoder, in `mutate`, `calibrate` and `merge`, and the heaping and the step would still have to be imposed after decoding. ADR-0012 rejected a hidden weekday for the same reasons.
- **An independent draw of the time of day from the profile.** It is simpler and needs no fit on model rows, but it moves every row however close the model already was, and it would replace whatever the model has of the day (under `research` a grid of 1,000 quantiles over a month carries part of the day's shape).

### 2. What is detected (`profiling.intraday.detect_intraday`)
For a timestamp feature (`unit` `"us"`) and for a whole-number feature in which every value writes a valid time as `HHMM` (`unit` `"hhmm"`, see section 6):

- **The step**: the coarsest of 1 microsecond, 1 millisecond, 1 second, 1, 5, 15, 30 and 60 minutes and a whole day that divides the time of day of *every* source row (20 rows and 10 distinct values at least). It is the only thing here that binds, which is why it must hold on every row. A step of a whole day is a date stored as a timestamp.
- **Heaping**: mixture weights of the levels coarser than the step (1 second, 1, 5, 15, 30, 60 minutes, midnight; each divides the next and the day), fitted by EM to which levels divide each row's time of day. A value rounded to 15 minutes is on the hour one time in four, so on-the-hour rows are not all taken for an hourly level. A level is kept when the data attribute at least `max(min_category_support, 5)` rows to it and its likelihood-ratio statistic is at least 10.83 (chi-square, p = 0.001), the rule of the rounding levels of ADR-0007. 500 rows at least.
- **The shape of the day**: kept when the hour-of-day histogram differs from a uniform day (chi-square, p < 0.001, total variation at least 0.02), on the rows that are not at midnight when midnight is a heaping level (they would be counted twice).
- **Its dependence on the weekday**: seven profiles (`slots` 7, slot `j` holds the days with day number `j` modulo 7, as for the calendars) when the weekday histograms differ (chi-square test of independence, p < 0.001, and one weekday at least 0.05 from the pooled histogram) and there are enough rows per weekday for a profile (section 5); otherwise one.

Measured on fabricated columns (unit tests, `tests/unit/test_intraday.py`): a planted share of 10, 30 and 60% rounded to the quarter hour is recovered within 0.02, with less than 0.01 attributed to the hour; a smooth column has no level; a 5% midnight spike is found within 0.01; a single row off the minute gives a step of one second; uniform microseconds give no spec.

Detection runs with `structure="auto"` (the default). `"confirmed"` and `"off"` detect nothing, and generated timestamps are as before.

### 3. The map is fitted on model rows
What has to be corrected is the difference between what the *model* generates and the source, so the grid of the model's time of day is taken from a seeded sample of the fitted model (`SIM_ROWS` = 20,000 rows, decoded with the transforms, orderings and calendars; the same sample as the calendars' when both run), at 201 levels per slot (a slot with fewer than 100 sample rows uses the pooled grid). A tie in the model (an atom of a marginal) gets a level drawn uniformly within it.

A column whose base moves (section 4) keeps a map of its own only when the model, with the base's move taken along, is at least 0.03 from the source in hour-of-day total variation; otherwise it only follows its base, so the gaps the model drew are kept. For such a column, and for any column without a map, the heaping levels are fitted net of the heaping the model rows already have (an `HHMM` column's marginal holds its atoms): per level, the source weight less the model's, as a share of the rows the model leaves at the step.

### 4. Related timestamps stay related
The anchors and the order of processing are those of ADR-0012 (`plan_calendars`, restricted to timestamps): the base of a `difference`, the bounds of an ordering, anchors first.

- **The base's move is taken along.** `end = start + gap` first moves with `start`, so a trip is as long as the model drew it (up to the step).
- **A tie stays a tie.** A row equal to an anchor takes the anchor's new value (same-second ties).
- **A side stays a side.** A row strictly after (before) an anchor stays strictly after (before) it. When the new time would cross the anchor, the row keeps its time as moved by its base, floored to the step, one step further when flooring alone would make it a tie.
- **The calendar's day is kept.** A column with a weekly calendar whose base's move took a row to another day keeps that time of day on its own day (the weekday the calendar chose). Since both steps read UTC days (section 5), this is the calendar's day.
- A column of an `identity` transform gets no spec, nor does an `HHMM` column that a transform or an ordering uses.

Out-of-order rates and same-day shares are therefore those of the model. Measured on the service-request table (`requested <= updated`, `requested <= closed`, both differences): out of order 0.46% and 0.47% before and after (source 0.28% and 0.29%); bike-share trips: `End_Time` never before `Start_Time`, same-second ties 0.08 to 0.10% before and after (source 0.07%).

### 5. Time zones and daylight saving: the day is the UTC day
The weekly calendar of ADR-0012 reads a timestamp's days as whole UTC days. The time of day has to be read on the same days, or the two steps disagree: a value the calendar put on a Friday in UTC can be on a Saturday on the local clock, and a time of day mapped within the local day can push it into another UTC day and undo the calendar's weekday. With daylight saving the local day moves against the UTC day twice a year, so no fixed offset reconciles them.

**Decision: the day meant is the UTC day, and the step runs only on columns whose wall clock is UTC**: naive timestamps (their own clock, read as UTC throughout the engine) and columns in UTC (`UTC`, `Etc/UTC`, `GMT` and the like; strings with offsets parse to UTC, so they qualify). A column in any other zone is declined: it gets no spec, its notes say so (`time of day (ADR-0018): not restored, the column is in time zone 'Europe/Berlin' ...`), `diagnostics["intraday"]["not_selected"]` records it with its zone, and its times of day are generated as in 0.1.0. A reader refuses a spec on such a column at compile time.

A correct treatment of local days is larger than this change: the calendar would need a day in local time (a new `unit` of `CalendarSpec`, its slots and whole-day moves computed on the wall clock, a 24-hour move no longer being a day across a change of offset), which changes ADR-0012's format and the output of every stored calendar on a zoned column. Reading the time of day in UTC for a zoned column instead would keep the two steps in agreement, but would store a day shape that slides by an hour with daylight saving and a "midnight" that is not the local one; that was judged worse than declining.

The conversion code for wall clocks (`to_clock`, `from_clock`: a local time that does not exist moves forward by an hour, an ambiguous one takes the earlier instant) is kept and tested for when local days are built; with the rule above it is the identity on every column that gets a spec. `test_time_zones_daylight_saving_is_declined_utc_is_kept` fits a Europe/Berlin column over a year (both changes of offset) next to the same values in UTC: the zoned column is declined with its note, keeps its calendar and its working week in UTC days; the UTC column gets its step, heaping and shape.

### 6. Times written as numbers
A whole-number column is an `HHMM` column when every value is a valid time (0 to 2359, last two digits below 60), with at least 30 distinct values over 6 distinct hours: a smooth integer column puts four values in ten on "minutes" 60 to 99, so 30 distinct values all below 60 do not happen by chance. Its clock is minutes since midnight. The model's values, which do have such "minutes", are read through a monotone map that spreads each hundred over sixty minutes, so the map of section 3 sees an ordered day; the output is always a valid time. Such a column has no day and no weekday (one profile), and no anchors.

### 7. Randomness and determinism
Two uniform numbers per row and spec, from the chunk's decode stream, after the calendars' draws, in the order of the specs (one for a tie in the model grid, one for the heaping level). Generation stays a function of fingerprint, seed, chunk size and chunk index, and rows are placed independently of each other, so parallel generation writes the same bytes as sequential generation (`test_parallel_generation_is_byte_identical`, two workers). A fingerprint without specs draws nothing, so its output is unchanged.

### 8. Disclosure
What a spec stores, and why it is no less protective than what 0.1.0 stores:

| field | content | rule |
| --- | --- | --- |
| `step` | one value of a fixed list | says only that every row is on whole seconds, minutes, or midnight |
| `levels` | heaping weights | a weight is kept when at least `max(min_category_support, 5)` rows are attributed to it; coarsened to the policy's digits |
| `profile` | shares of fixed, equal parts of the day | a part held by fewer than `min_category_support` rows is stored as 0; a weekday with fewer than 200 rows stores the pooled shares; coarsened |
| `bins` | number of parts | at most the policy's quantile resolution (strict 48 parts of 30 minutes, standard 96 of 15, research 288 of 5), and coarser until there are on average 4 x `max(min_category_support, 5)` rows per part |
| `model` | quantiles of the time of day of model rows | computed from rows drawn from the fitted model, never from source rows |

Each stored share is the frequency of a group of at least `min_category_support` rows over a partition fixed in advance (parts of the day, weekdays), the rule for a category label and for the calendar profile; no edge is taken from the data, so no stored number is a source time. Under `strict` the parts are 30 minutes and need 20 rows each; under `research` (already flagged sensitive) a part may stand for a single row, but a part is still 5 minutes wide. The diagnostics hold coarsened statistics only.

What is generated: values on the source's step, so a generated timestamp can now equal a real one by coincidence, as a generated whole number or date always could. That a match is chance and not copying is tested: the share of training timestamps that a synthetic one equals is not above the share of fresh holdout timestamps (`test_synthetic_timestamps_match_train_no_more_than_holdout`), and the stored values are checked against the source counts under each policy (`test_stored_values_follow_the_policy`). The membership AUC of `harness.metrics.privacy_suite` is unchanged on all three tables (table under *Consequences*). No default is made less protective: the policies and their controls are as they were, and the epoch's marginal is untouched.

### Schema (`manifest.schema.json`)
1. **`ModelSection.intraday`** (new, optional, default `[]`): a list of `IntradaySpec {column, unit, method, step, levels, slots, bins, profile, model, anchors, base}` in the order they run.
   - `method` is `"transport"` and `unit` is `"us"` or `"hhmm"`; both are closed.
   - `step` is one of the list of section 2 for its unit; a level divides the day and its weight is in (0, 1], with weights summing to at most 1.
   - `profile` and `model` come together or not at all; `profile` has `slots` (1 or 7) rows of `bins` (288, 96, 48 or 24) shares summing to 1; `model` one non-decreasing grid per slot.
   - `base`, when set, is one of the `anchors`; anchors are timestamps that are processed first.
2. **Closed.** `profiling.intraday.check_intraday` refuses to compile anything else (unknown method, unit or step, a column not generated by decoding, a malformed level, profile or grid, an anchor that is unknown, not a timestamp or processed later).
3. **Version.** `INTRADAY_SINCE` is set to (0, 4) so that files of this branch load; it is to be raised to the format version that publishes the section when `FORMAT_VERSION` is bumped, with the regenerated schema.

### Compatibility
- **Files written before this change load unchanged** and generate byte for byte as before.
- **A reader without this section** treats a newer minor format as usual: it drops `model.intraday` with a warning and generates timestamps as 0.1.0 did.
- **Scenario operations.** `mutate` and `calibrate` keep the specs and act on the model beneath them. A shift of a timestamp by a part of a day is therefore undone in its time of day (the profile is the source's), and only its date moves; a shift by whole days is kept. `merge` keeps, for a column every component has a spec for, the finest step and the common anchors, without heaping or a map (each map was fitted to its own model), and says so.
- **The report** shows the section on the column card of each timestamp (`adapter.read_intraday`, `view.TimeOfDay`): the step, the heaping shares, a chart of rows per hour of the day when a shape is stored (the mean of the weekday profiles), midnight for a date stored as a timestamp, and the column it follows otherwise. A spec with a unit or method the report does not know is listed as not described. `ectype inspect` lists the section too.

## Consequences
Measured with `benchmarks/compete/intraday.py` (the classifier is `harness.metrics.detection`, membership `harness.metrics.privacy_suite`), same samples, fits and seeds before (0.1.0) and after. "All columns" leaves out the columns the engine regenerates as identifiers or reference keys, which a classifier separates on their own (AUC 1.00 on every table, before and after); "parts" gives each timestamp to the classifier as its epoch and its parts, "epoch" as its epoch only.

**Bike-share trips** (11 columns; `End_Time` is `Start_Time + gap`), three generation seeds:

| | seed 1 | seed 2 | seed 3 |
| --- | --- | --- | --- |
| all columns, parts | 1.000 → 0.578 | 1.000 → 0.589 | 1.000 → 0.588 |
| all columns, epoch | 0.589 → 0.583 | 0.603 → 0.589 | 0.599 → 0.586 |
| `Start_Time` alone, parts | 1.000 → 0.570 | 1.000 → 0.562 | 1.000 → 0.565 |
| `End_Time` alone, parts | 1.000 → 0.548 | 1.000 → 0.552 | 1.000 → 0.554 |
| `Start_Time` hour-of-day distance | 0.144 → 0.029 | 0.138 → 0.033 | 0.144 → 0.032 |
| `Start_Time` weekday-by-hour distance | 0.193 → 0.094 | 0.190 → 0.094 | 0.199 → 0.092 |
| membership AUC | 0.493 → 0.493 | 0.498 → 0.498 | 0.497 → 0.497 |

Synthetic values on whole seconds: 1.5% → 100%. Fit 14.6 s → 13.7 s (within run-to-run noise).

**Parking citations** (23 columns; `issue_date` a date at midnight, `issue_time` and `marked_time` written as `HHMM`), seed 1:

| | before | after |
| --- | --- | --- |
| all columns, parts / epoch | 1.000 / 0.975 | 0.647 / 0.613 |
| `issue_date` alone, parts | 1.000 | 0.573 |
| `issue_date` at midnight (source 100%) | 1.5% | 100% |
| `issue_time` alone, parts | 0.611 | 0.590 |
| `issue_time` "minutes" 60 to 99 (source 0) | 13.3% | 0 |
| `issue_time` hour-of-day distance | 0.033 | 0.043 |
| `marked_time` alone, parts (98.4% of its rows are `0`) | 0.500 | 0.501 |
| membership AUC | 0.501 | 0.502 |
| fit | 23.6 s | 23.8 s |

**Service requests** (25 columns; three timestamps related by differences and with calendars, two batch timestamps), seed 1:

| | before | after |
| --- | --- | --- |
| all columns, parts / epoch | 1.000 / 1.000 | 1.000 / 1.000 |
| `requested_datetime` alone, parts | 1.000 | 0.549 |
| `closed_date` alone, parts | 0.999 | 0.738 |
| `updated_datetime` alone, parts | 1.000 | 0.743 |
| `requested_datetime` seconds zero (source 79.9%) | 1.7% | 81.0% |
| `closed_date` at midnight (source 2.9%) | 0 | 1.9% |
| `requested_datetime` hour-of-day distance | 0.307 | 0.028 |
| membership AUC | 0.498 | 0.498 |
| fit | 29.4 s | 27.2 s and 32.1 s (two runs) |

The all-column score of this table does not move: `data_as_of` (the time each record was exported, a handful of distinct values) is separated with an AUC of 1.00 before and after, and `street` with 0.99. Neither is a time-of-day problem.

**What it costs.**
- **The hour does not depend on other columns.** A shop that opens later on one site, or members who ride at other hours than casual users, are reproduced on average only. The time of day depends on the weekday and on the model's own position within the day.
- **The time of day of a column whose map runs is the profile's**, not the model's: what the joint model knew of it (little, at the resolution of an epoch marginal) is replaced by a rank within the day.
- **Rounding stays in the day**: a time rounded to the hour after 23:30 goes to 23:00, so midnight gets half an hour of the hour level's mass and 23:00 one and a half.
- **The `HHMM` hour-of-day distance of `issue_time` rose from 0.033 to 0.043** while its "minutes" became valid; its single-column AUC still fell. A part of the day is stored only when 40 rows hold it, so thin hours are flattened.
- **The weekday-by-hour distance stays near 0.09 on the bike-share table**: with 24,000 rows the seven profiles are stored at 30 minutes and the rest is the noise of 6,000 holdout rows over 168 cells.

**How sensitive the hand-set thresholds are.** Each was set by judgement, not derived. On the three tables, each decision it takes at the value used, at half and at double that value (the statistic is the one the fit records in `diagnostics["intraday"]`):

| threshold | column (statistic) | half | as set | double |
| --- | --- | --- | --- | --- |
| a follower keeps a map of its own when the model is this far from the source (0.03, hour-of-day distance) | bike-share `End_Time` (0.012) | follows | follows | follows |
| | service requests `closed_date` (0.223), `updated_datetime` (0.214) | own map | own map | own map |
| seven weekday profiles when a weekday is this far from the pooled day (0.05) | bike-share `Start_Time` (0.237), `End_Time` (0.226) | 7 | 7 | 7 |
| | service requests `requested_datetime` (0.085) | 7 | 7 | **1** |
| | service requests `closed_date` (0.127), `updated_datetime` (0.125) | 7 | 7 | 7 |
| | service requests `data_as_of` (0.022) | 1 | 1 | 1 |
| an `HHMM` column needs 30 distinct values over 6 hours | parking `issue_time` (1,411 values, 24 hours) | yes | yes | yes |
| | parking `marked_time` (140 values, 11 hours) | yes | yes | **no** |

Every other whole-number column of the three tables (keys, station numbers, durations, amounts, an expiry month written as `YYYYMM`) has a value that is not a valid time, so the variety rule never decides for it. Two decisions move, both at double the value and neither at half:

- `requested_datetime` with one pooled profile instead of seven (measured, seed 1): alone, parts 0.549 → 0.545; weekday-by-hour distance 0.079 → 0.087; hour-of-day distance 0.028 → 0.025. Within the noise of one seed: the weekday dependence of that column is real but small.
- `marked_time` declined: it would be generated as in 0.1.0, where its single-column AUC was 0.500 (0.501 with the step); its 98% of zeros are held by the marginal.

The closest margins are `End_Time` (0.012 against 0.015 at half the follower threshold) and `data_as_of` (0.022 against 0.025 at half the weekday threshold).

**Not done.** Calendar parts of the time (an hour column computed from the timestamp is not detected by ADR-0011), the day of the month and holidays, a profile that changes over the months, a time of day that depends on another column, timestamps paired with a separate `HHMM` column (the date and the time of the parking table are modeled apart), batch timestamps with a few distinct values.

**Golden file.** Generated bytes are unchanged (the golden Parquet and CSV hashes are identical: the golden table has no timestamp); the golden fingerprint hash changes for the new manifest field and is to be re-recorded at integration.
