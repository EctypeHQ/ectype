# ADR-0012: Generated dates keep the weekly pattern of their column

**Status:** Accepted (2026-11-26). Part of format 0.4.0, with [ADR-0009](0009-orderings-by-dependence.md), [ADR-0010](0010-pseudonymised-categoricals.md) and [ADR-0011](0011-functional-columns.md): it adds `model.calendars` to the manifest.

## Context
A real permit table has five date columns, and its events happen on working days. Share of rows by day number modulo 7 (day 0 is 1970-01-01, a Thursday, so slots 2 and 3 are the weekend):

| column | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| applied | 0.193 | 0.192 | 0.005 | 0.003 | 0.187 | 0.200 | 0.220 |
| issue | 0.200 | 0.186 | 0.004 | 0.003 | 0.189 | 0.209 | 0.209 |
| status | 0.122 | 0.130 | 0.002 | 0.006 | 0.236 | 0.345 | 0.158 |
| expires | 0.161 | 0.158 | 0.036 | 0.039 | 0.164 | 0.195 | 0.247 |
| completed | 0.196 | 0.194 | 0.015 | 0.016 | 0.169 | 0.201 | 0.208 |
| generated, any column | 0.144 | 0.143 | 0.141 | 0.142 | 0.143 | 0.144 | 0.144 |

About 12,500 distinct days are used in a span of 38,000, and half of the rows have `issue == applied`. Generated dates were uniform over the week: 28% of the synthetic issue dates fell on a weekend (0.7% of the real ones), 26% were days that never occur in the training rows (0.2% of a holdout), and the weekday name, which ADR-0011 made consistent with the date, could by itself be told from the real one (AUC 0.65).

Two things produce the uniform week, and neither is a fault of the model that produces it:

- **A marginal is smooth below its resolution.** A quantile grid of a few hundred points over 38,000 days says nothing about the position of a day in its week, and rounding its draws spreads them evenly over the seven.
- **A sum forgets the lattice of its terms.** Since ADR-0009 the planner writes `issue = applied + gap`, `completed = issue + gap` and so on. Whatever weekday the base has, the gap takes the target to any day of the week unless it is a multiple of seven.

A weekday is not a property of the shape of a distribution but of the lattice the values live on.

## Decision

### 1. A calendar is a step after decoding, on the generated values
Everything upstream is unchanged: marginals, differences (in days, with their zero-gap atoms), orderings by redraw and the joint model are fitted and sampled as before. For a column with a weekly profile, `model.calendars` holds a `CalendarSpec`, and the generator runs it right after the transforms and orderings (`profiling.calendar`):

- the **slot** of a value is its day number modulo 7;
- a row in slot `j` draws its new slot from row `j` of the spec's **kernel**, a 7 x 7 table of probabilities, and moves there by the shortest whole-day shift (at most 3 days);
- computed columns (`model.derived`: a weekday name, a year) are evaluated afterwards, on the final date, so they stay consistent with it.

Two designs were considered first and are worth recording.

- **A business-day index** (map each date to its rank among the active days, model and difference in that index). One mask per column cannot hold an uneven profile (`status` has a third of its rows on one weekday; `expires` has 7.5% of them on the weekend), and columns with different masks do not difference cleanly. Its generalisation, a clock that advances by each weekday's share, fixes both, but puts every date-valued latent on an irregular lattice: the marginal checks of ADR-0007 (distinct values, point masses) no longer mean anything there, a gap is no longer a number of days, and `mutate`, `calibrate` and `merge`, which do arithmetic on gaps in days (ADR-0005), would each need a second code path.
- **A hidden weekday column in the joint model.** It gives the slot a dependence on other columns, but a nominal seven-level column is the kind of dependence a Gaussian copula holds worst, the tie `issue == applied` would have to be forced anyway, and every consumer of the model (the calibrator, the scenario operations, the plan compiler) would have to learn about a second kind of hidden column.

The step after decoding touches none of that, and what it costs is stated under *Consequences*: the slot depends on the generated date and on chance only.

### 2. The kernel moves as few rows as little as possible, and is fitted on model rows
What has to be corrected is the difference between what the *model* generates and what the source has, and only the model can say what it generates: a marginal with atoms on real days, a gap of exactly 364 days or a tie to another column all leave the week uneven in their own way. So the kernel is fitted on a sample of the fitted model (`SIM_ROWS` = 20,000 rows, seeded), not on assumptions:

1. the sample's slot shares `q` are compared with the source profile `p`;
2. every slot keeps what `p` allows, and its surplus goes to the slots that lack rows, **nearest first**: one day earlier, one day later, two days, three (`profiling.calendar.transport`);
3. row `j` of the kernel is where the rows of slot `j` went.

With working days at 20% each and a model that is uniform over the week, a Monday-to-Friday row never moves, and a Saturday or Sunday row goes to the nearest days that are short: five rows in seven stay where they are. Where the model already has the pattern (durations heaped at whole weeks, whose multiples of seven are atoms of the marginal) the kernel is the identity and nothing moves.

An independent draw of the weekday from the profile, followed by a snap to the nearest such day, was rejected: it moves six rows in seven, turns a gap of one day into anything from one to seven, and smears every heap on a single day over its week.

### 3. Related dates stay related
The **anchors** of a column are the columns its value was made from or bounded by: the base of its `difference`, the bounds of its ordering. Columns are processed anchors first.

- **The base's move is taken along.** A target was computed as `base + gap` before the base moved. It first moves with its base (the spec's `base`), so the gap is what the model drew.
- **A tie stays a tie.** A row equal to an anchor before the move takes the anchor's new value, and takes no part in the kernel. The share of tied rows, and their slots, are counted when the kernel is fitted (the profile of `issue` is what its tied rows inherit from `applied` plus what the others need).
- **A side stays a side.** A row before (after) an anchor stays strictly before (after) it. When the day the kernel chose is on the wrong side, the nearest allowed day in a slot the column uses (a share of at least half a uniform week's) is taken: the day after a Friday becomes the Monday.
- **A column tied to a calendar follows it.** A target whose base has a calendar gets a spec even without a weekly profile of its own: no kernel, it only takes its base's move along.

Ties and order between a column and its anchors are therefore exactly what the model generated, row by row: the out-of-order rates and the same-day shares of ADR-0009 do not change at all. Because a row that could not go where the kernel sent it is not where the kernel expected, the fit is repeated against the shares it achieves on the sample (at most 5 rounds, until no slot is more than 0.2 points off).

A column of an `identity` transform never moves (the formula would no longer hold).

### 4. Detection: the data, not the dtype
A column gets a calendar when its values are days and their slot shares are clearly not what a locally smooth distribution would give (`profiling.calendar.weekly_evidence`). Values are days for a `Date` column, for a timestamp (read as whole UTC days) and for any whole-number column: the comparison table stores its dates as days since 1970, and a 7-periodic profile there is found like any other.

Per slot, the rows observed are compared with the rows expected if every row were spread evenly over the seven days centred on it. That expectation follows any trend of the column, so a column that only grows or decays over its range shows nothing. All of the following must hold:

| test | threshold | why |
| --- | --- | --- |
| rows, distinct weeks | at least 200 rows over 26 weeks | below that seven shares are noise |
| effect: some slot's share is off its smooth expectation | by at least 2 points | below that a uniform week is as good, and nothing would be gained |
| significance, in the even weeks alone and in the odd weeks alone | chi-square (6 d.f.), p < 0.001 in each | a real pattern is in every week |
| the two halves show the same pattern | cosine of the two deviation vectors at least 0.8 | a heap on one value (a zero, a migration date) is in one half only, whatever its size |

Measured on fabricated columns of 20,000 rows:

| column | largest deviation | cosine | calendar |
| --- | --- | --- | --- |
| dates on working days (also as timestamps; the cosine is 0.87 with 300 rows) | 0.143 | 0.998 | yes |
| dates uniform over the week | 0.006 | | no |
| exponential counts (a trend) | 0.003 | | no |
| amounts with 30% zeros | 0.053 | 0.54, one half not significant | no |
| gaps heaped at 180 and 365 | 0.419 | 0.10 | no |
| multiples of 100 | 0.005 | -1.00 | no |
| products of two integers | 0.089 | -0.68 | no |
| ages, years (fewer than 26 weeks of range) | | | no |
| durations heaped at whole weeks | 0.345 | 1.00 | yes |

The last row is intended: the pattern repeats every seven, which is what the test asks. The marginal usually has it already, and the kernel then moves next to nothing.

Detection runs with `structure="auto"` (the default). `"confirmed"` and `"off"` detect nothing, and generated dates are then smooth over the week, as before.

### 5. Randomness and determinism
A calendar needs one uniform number per row. It comes from the chunk's decode stream, `rng.stream(seed, "chunk", i, "decode")`, which decoding did not use until now: `apply_calendars` draws one number per row for every spec, in the order of the specs. The output is therefore still a function of fingerprint, seed, chunk size and chunk index alone, and parallel generation equals sequential generation byte for byte. (The child tables of a multi-table fingerprint are decoded with a stream of their own, `("relational", table, "decode")`, and draw from that one.) A fingerprint without calendars draws nothing: its output is unchanged.

Deriving the number from the row's latent score (its position inside the cell of its value) would have kept decoding free of random numbers, but ties it to how each joint model fills an atom and to the last bits of a matrix product; a stream of its own depends on neither.

`StructuredEncoder.complete` and `Generator.rejection_mask` do not run calendars: they are applied once, in `decode`.

### 6. Disclosure
A spec stores two things.

- **`profile`**: the seven slot shares of the source column. A slot held by fewer than `min_category_support` rows is stored as 0 (the rule of the `univariate.granularity` target, ADR-0007: a share that stands for too few rows is not stored), the others are coarsened to the policy's significant digits and renormalised. Each stored share is thus the frequency of a group of at least `min_category_support` rows among all rows of the column, the rule for a category label; the groups are the seven days of the week, not values of the data. Nothing isolates fewer rows than that: a zero says only "fewer than the threshold", which every pooled category says as well.
- **`kernel`**: computed from that stored profile and from rows drawn from the fitted model. No source row enters it.

The diagnostics (`manifest.diagnostics["calendars"]`) hold the detection statistics and, per column, the slot shares of the model sample before and after, all coarsened. A test checks the stored shares against the source counts under `strict`, `standard` and `research`.

### Schema (`manifest.schema.json`)
1. **`ModelSection.calendars`** (new, default `[]`): a list of `CalendarSpec {column, period, unit, method, profile, kernel, anchors, base}`, in the order they run (an anchor before the columns tied to it).
   - `period` is 7 and `method` is `"transport"`; both are closed.
   - `unit` is the column's value domain as for a `difference`: `d`, `us` (whole UTC days) or `num`.
   - `profile` (7 shares) and `kernel` (7 rows of 7 probabilities) come together or not at all; a spec without them only follows its anchors.
   - `base`, when set, is one of the `anchors`.
2. **Closed.** A reader refuses to compile a calendar with an unknown method or period, a column that is unknown, listed twice or not generated by decoding, a unit that does not match the column, a kernel on a column whose values are not whole days, a malformed profile or kernel, or an anchor that is unknown, of another value domain or processed later.
3. **A manifest that declares a version below 0.4.0 may not carry calendars.**

### Compatibility
- **Files written before this change load unchanged**: `model.calendars` defaults to `[]`, and their output is byte for byte what it was.
- **A 0.3 reader** treats 0.4 as a newer minor version, drops `model.calendars` with a `UserWarning` and generates the dates as they are before the calendars run: smooth over the week, every other property intact.
- **Scenario operations.** `mutate` and `calibrate` keep the calendars and act on the model beneath them as before (a date shifted by two days is still generated on working days). `merge` keeps a calendar for a column every component has one for, with the weighted mean of the components' kernels (an approximation: each kernel was fitted to its own component), and says so when it drops one.

## Consequences
**The fabricated permit table** (`tests/statistical/test_weekly_calendar.py`; 20,000 training rows and 5,000 holdout rows, `Profiler(seed=0)`, `generate(20000, seed=1)`): the five dates with the profiles above, half of the `issue` dates equal to `applied`, gaps that land on working days, `status = max(issue, 2007-03-15) + lag`, a weekday name and a year computed from `issue`. "Before" is the same fingerprint and the same latent scores decoded without the calendars, so the two columns differ by this change only. The planner writes `issue = applied + gap`, `completed = issue + gap`, `expires = issue + gap` and redraws `status` against `issue`, in both forms and for both joint models.

Largest difference between a synthetic and a source slot share, in points (before → after):

| column | `Date`, Gaussian | `Date`, chain | day numbers, Gaussian | day numbers, chain |
| --- | --- | --- | --- | --- |
| applied | 13.9 → 0.4 | 14.1 → 0.5 | 13.9 → 0.5 | 14.0 → 0.7 |
| issue | 14.1 → 0.8 | 13.9 → 0.4 | 14.1 → 0.8 | 14.2 → 0.8 |
| completed | 12.7 → 0.7 | 13.1 → 0.9 | 12.7 → 0.7 | 12.5 → 0.6 |
| expires | 11.0 → 0.3 | 11.2 → 0.9 | 11.0 → 0.4 | 11.6 → 0.3 |
| status | 15.5 → 0.6 | 15.1 → 0.7 | 13.9 → 0.4 | 13.0 → 1.2 |

The weekday that holds 34.2% of the `status` rows held 18.7 to 21.2% before and 33.8 to 35.4% after.

Share of generated dates that never occur in the training rows (holdout; before → after):

| column | holdout | `Date`, Gaussian | `Date`, chain | day numbers, Gaussian | day numbers, chain |
| --- | --- | --- | --- | --- | --- |
| applied | 17.0% | 40.3 → 18.6% | 40.7 → 18.6% | 40.3 → 18.7% | 39.9 → 18.0% |
| issue | 18.1% | 40.5 → 18.8% | 40.7 → 18.9% | 40.5 → 18.9% | 40.1 → 18.0% |
| completed | 26.3% | 43.8 → 27.9% | 43.6 → 27.0% | 43.7 → 27.9% | 42.5 → 26.4% |
| expires | 23.4% | 35.7 → 24.1% | 35.0 → 23.5% | 35.7 → 24.1% | 34.9 → 23.5% |
| status | 7.0% | 26.1 → 7.7% | 25.6 → 7.6% | 25.7 → 7.7% | 25.3 → 7.3% |

What must not change does not:

| | source | `Date`, Gaussian | `Date`, chain | day numbers, Gaussian | day numbers, chain |
| --- | --- | --- | --- | --- | --- |
| `issue == applied`, before and after | 50.4% | 50.0% | 50.8% | 50.0% | 50.7% |
| `applied > issue`, before and after | 0.035% | 0.125% | 0.120% | 0.125% | 0.120% |
| `issue > completed`, before and after | 0.196% | 0.189% | 0.219% | 0.189% | 0.219% |
| `issue > expires`, before and after | 0.080% | 0.120% | 0.135% | 0.120% | 0.135% |
| `issue > status`, before and after | 0 | 0 | 0 | 0 | 0 |
| largest change of a date's KS distance to the source | | 0.0001 | 0.0003 | 0.0001 | 0.0001 |
| weekday name contradicts the date, before and after | | 0 | 0 | 0 | 0 |
| weekday name is Saturday or Sunday (source 0.8%) | | 28.3 → 0.9% | 28.5 → 0.7% | 28.2 → 0.9% | 28.8 → 0.7% |

The sign of every gap to an anchor is the same row by row before and after. 28% of the `applied` rows move, 36% of `issue`, and about half of `completed` and `expires` (their own move, or their base's). The five specs take 2.6 kB in the manifest. The fit took 8.6 and 8.9 s with the calendars and 8.0 and 8.7 s without (Gaussian copula, two runs each; 10.8 and 11.5 s against 10.4 and 11.2 s with the chain copula), and generating 200,000 rows 0.55 and 0.57 s against 0.41 and 0.49 s (Gaussian copula).

**What it costs.**
- **Gaps with sharp heaps get a little wider.** A row of `expires` that moves changes its gap to `issue` by up to 3 days. In the source the gap is 180 days moved to a working day; the model draws it from the atoms that leaves (177 to 183 days) whatever the weekday of the base, and the calendar then moves two rows in seven once more. KS distance of the `issue → expires` gap to the source: 0.037 → 0.041 and 0.042 (Gaussian, the two forms), 0.038 → 0.040 and 0.044 (chain). For `applied → issue` it is 0.006 → 0.007 (Gaussian) and 0.005 → 0.009 and 0.010 (chain); for `issue → completed` it changes by at most 0.0005. The tests allow 0.01.
- **The slot depends on the date and on chance only.** A weekday that depends on another column (one office closes on Fridays) is reproduced on average, not per office. A profile that changes over the years is one profile.
- **Timestamps are read as UTC days.** A column with a time zone whose local days straddle UTC midnight has its pattern blurred in UTC, and that blurred pattern is what is reproduced. Moves are whole multiples of 24 hours, so the time of day is kept (in UTC; across a daylight-saving change the local time moves by the hour).
- **Decoding is no longer free of random numbers** for a fingerprint with calendars (section 5). Nothing changes for one without.
- **Holidays and the day of the month are not modeled**: the remaining distance to the holdout in the second table (about one point) is days the source skips for other reasons than their weekday.

**Not verified on the real table.** The numbers above are from the fabricated one. There the planner roots the chain at `applied`; on the real table it wrote `issue = expires − gap` and `applied = issue − gap`. A calendar only sees anchors, so the direction makes no difference to it, and a test fits and applies the calendars of such a chain on a fabricated sample (`tests/unit/test_calendar.py`); no whole table with that plan was fitted, and the detection AUC of the real table was not measured again.

**Generalisation.** The spec is "a periodic lattice with a learned profile, restored by a transport kernel", and `period` and `unit` are fields of it: the hour of the day of a timestamp (period 24 on hours) would be another pair, a month-end effect a kernel on the distance to the end of the month. Neither is built, and a reader rejects any period but 7.

**Golden file.** Generated bytes are unchanged (the golden Parquet and CSV hashes are identical); the golden fingerprint hash was re-recorded for the new manifest field.
