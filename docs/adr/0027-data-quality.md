# ADR-0027: A data quality analysis of the source table, scored by pillar, stored in the fingerprint

**Status:** Accepted (released in 0.3.0, 2026-11-28); proposed 2026-11-27 and revised with the
measurements of section 8. No format change: `FORMAT_VERSION` stays 0.5.0. The analysis
is a new diagnostics record of the fingerprint (`diagnostics/quality.json` in the container;
see *Where the record is stored*), optional on reading and ignored by older readers. Adds
`Profiler(quality=...)`, `ectype profile --quality/--no-quality`, `Fingerprint.quality`,
`ectype.quality`, a *Data quality* section of the profile report and of the comparison page,
and `ectype quality` for a local page of examples. Builds on
[ADR-0007](0007-mixed-marginals.md), [ADR-0008](0008-chain-copula.md),
[ADR-0015](0015-defaults-and-dirty-data.md), [ADR-0016](0016-profile-report.md),
[ADR-0022](0022-single-column-realism.md), [ADR-0023](0023-joint-realism.md) and
[ADR-0026](0026-panel-robustness.md).

## Context

A user profiled a weekly table of store traffic (111 stores over 147 weeks). The engine
modelled it, and never said what was wrong with it: 80 weeks of zero traffic in multi-week runs
(counter outages), three stores with a handful of weeks of history, 18 partial weeks. Each of
those was found by the engine during the fit (ADR-0026 needs them to fit a panel) and none was
reported as a property of the table. Many people profile a table to understand it before, or
instead of, generating one.

The engine already detects much of what a data quality analysis needs, because modelling a
table well means finding its structure and its exceptions: orderings that a few rows break
(ADR-0015), columns computed from others with a few exceptions (ADR-0011), totals whose parts
do not add up on some rows (ADR-0014), keys whose attribute takes two values (ADR-0013),
near-copies (ADR-0021), missing-value tokens and numbers kept as text (ADR-0022), the
entity-period grid of a panel and its outages (ADR-0020, ADR-0026). What was missing is the
assembly: counting those exceptions, adding the checks no detector makes, wording them and
scoring them.

**The constraint that shapes the design.** The profile report is built from the fingerprint and
nothing else (ADR-0016): whoever may see the fingerprint may see the report. So the analysis is
computed at fit time, stored in the fingerprint under the disclosure policy, and rendered from
there. It states counts and shares; it names a value from the data only where the fingerprint
could hold it anyway; it never lists a row, an entity or an example of a bad value. Examples
are useful to whoever fixes the data, so they come from a separate, local command that reads
the data again and writes a page marked as not for sharing (section 7).

## Decision

### 1. Six pillars, each a set of named checks

The pillar names are common practice; the score does not implement any published standard and
the page does not claim conformance to one. Each check says what it can and cannot see. *Basis*
is the unit whose share the check flags: **cells** of one column, **rows** of the table,
**periods** of one date column, or **entities** of a panel.

**Weights.** Each check has one of three weights, by a single rule: **1** for a value that cannot
be a valid value of its column or a row that breaks a rule the rest of the table keeps; **0.5**
for a value that is inconsistent with the rest of its column or suspicious, and may be valid;
**0** for a finding that is stated and not scored (its cells are already counted by another
check, or it describes rather than flags). Plausibility checks are all 0.5 or 0: they flag what
is possible but suspicious, never errors.

#### Completeness
| check | basis | weight | flags | threshold and reason |
| --- | --- | --- | --- | --- |
| `missing_cells` | cells | 1 | empty cells per column (null, NaN) | any |
| `disguised_missing` | cells | 1 | missing values written as a token (`N/A`, `-`, `unknown`, `missing`, ...), a numeric sentinel (`-999999`, `9999`, `-1` in a column otherwise never negative), a default date (`1900-01-01`, `1970-01-01`, `9999-12-31`, ...) or the point (0, 0) of a coordinate pair | a token from a fixed list; a sentinel from a fixed pattern (all nines, or `-1`/`-9...`), held by at least 3 rows and outside the bulk of the column (beyond 3 times its 99th percentile, or negative where nothing else is); a default date from a fixed list held by at least 3 rows and outside the column's 1st to 99th percentile |
| `empty_columns` | columns | 0 | columns at least 95% empty, or entirely empty | stated, not scored: their cells are in `missing_cells` |
| `sparse_rows` | rows | 0 | rows with more than half of their cells empty | stated, not scored: same cells |
| `panel_gaps` | rows | 1 | missing periods inside an entity's lifetime in a table of one row per entity per period | a regular panel the engine suggests (ADR-0020); the expected rows are the periods between each entity's first and last row |
| `short_histories` | entities | 0.5 | entities with fewer than 15% of the median entity's periods (at least 3) | below that an entity's own level is barely measured (ADR-0026 needs 3 periods for a level, 8 for a noise scale); a late opener with a normal-length history is not flagged |

#### Uniqueness
| check | basis | weight | flags | threshold and reason |
| --- | --- | --- | --- | --- |
| `duplicate_rows` | rows | 1 | rows equal in every column to an earlier row, where rows are distinguishable | every row of the table; rows are distinguishable when the table has an identifier or a column distinct on at least 90% of its distinct rows (an orders file loaded three times), or when at least half its rows are distinct (in a table of a few categories and no key, where most rows repeat another, rows repeat by construction; a first rule, rows of independently shuffled columns repeating a tenth as often, kept the CDC table's 76% repeats as duplicates, because real attributes cluster more than shuffled ones) |
| `natural_repeats` | rows | 0 | the same where rows are not distinguishable | stated, not scored (review: uniqueness scored 1 to 18 on such a table) |
| `key_duplicates` | rows | 1 | a column unique on at least 99% of its filled rows but not all (90% for a column named as a key or taken as an identifier, the engine's own hint ratio): rows that repeat a value of a would-be key | at least 100 filled rows, and either an identifier role or an integer/string column whose name or values (no spaces) look like a key |
| `grid_duplicates` | rows | 1 | rows that share their (entity, period) with another row in a regular panel | the engine's grid evidence (ADR-0020, ADR-0026) |
| `duplicate_columns` | cells (of the copy) | 0.5 | a column equal to an earlier column on every row | redundant rather than wrong |

What uniqueness cannot see: composite keys other than the entity-period pair of a suggested
panel (a search over all pairs and triples of columns costs too much at fit time), and rows
that describe the same thing with different spellings.

#### Validity
| check | basis | weight | flags | threshold and reason |
| --- | --- | --- | --- | --- |
| `numbers_as_text` | cells | 1 | in a text column whose values are numbers on at least 90% of filled rows (or on at least half, the rest at most 5 distinct codes such as `Exempt`), the values that are not numbers (and not a missing token) | 90%: below that the column is text with some numbers in it, unless the rest is a handful of codes (found on the score ladder, section 8) |
| `dates_as_text` | cells | 1 | in a text column whose values are dates in one format on at least 90% of filled rows, the values that do not parse in any known format (including impossible dates such as 30 February) | as above |
| `mixed_date_formats` | cells | 0.5 | in a text column of dates, the values written in a second format | the second format must parse at least 2% of the values or 3 rows, so a few unparseable values are not called a format |
| `stray_decimals` | cells | 0.5 | in a numeric column whole on at least 99% of its values, the values with a fractional part | at least 100 values |
| `format_outliers` | cells | 0.5 | in a code-like text column (no spaces, at least 50 distinct values) whose values share one shape (`99999`, `AA-9999`) on at least 95% of rows, the values of another shape | at least 100 values and at most 5% off the shape; a handful of labels is a category, not a code (a channel column `Web`/`Phone`/`Referral` was flagged before that rule) |
| `label_variants` | cells | 0.5 | category labels that differ from another label of the column only by case or by surrounding or repeated spaces: the rows in the less common spelling | columns of at most 100,000 distinct labels |
| `sign_exceptions` | cells | 0.5 | negative values in a numeric column whose values are otherwise never negative | negatives at most 1% of the filled values, at least 200 filled values and 20 distinct positive values, and at most a tenth of the values between 0 and the negatives' own size (a temperature near freezing crosses zero smoothly and is not flagged) |
| `encoding_errors` | cells | 1 | text containing the Unicode replacement character or the byte patterns of UTF-8 read as Latin-1 (`Ã©`, `â€™`) | any |
| `coordinate_range` | cells | 1 | a latitude outside ±90 or a longitude outside ±180 in a coordinate pair the engine recognises by its names (ADR-0017) | any |

#### Consistency
Rows that break a relationship the rest of the table keeps. Every relation the engine found that
holds on all but a small share of rows yields one finding: the relation in words, the share and
count of rows that break it. "Small" is at most 5% of the rows where the relation can be checked,
and the relation must be far stronger than chance: its rate of breaks at most a fifth of the rate
the detector measured with one column shuffled (each detector's own null model; ADR-0011,
ADR-0013, ADR-0014, ADR-0015, ADR-0021). Beyond 5% a relation is a tendency, not a rule. Two
more rules came from the public tables (section 8): a relation that decides a column (a
computed column, a key's attribute, a copy) must break on at most a fifth of the rows that
guessing the column's most common value would (a column that is 0 on 97% of its rows is
otherwise "a function" of anything, with 3% exceptions); and a relation the engine considered
and did not adopt (a near miss) counts only within the engine's own dirty-row limit of 2%
(ADR-0015), so a city with two airports is not called a key with two values. An ordering broken
only by ties, or by rows out of order by less than a tenth of the median gap of the others
(small counts that happen to be ordered), is not a rule. An ordering between two number columns is dropped when both belong to one family of at
least four number columns whose medians chain within 3x of each other (the branches of a
library, the stations of a network: ordered by their sizes, not by a rule), unless their
names share a word (`Beds Available` and `Beds`) or one is a part of the other's total (a
sum the engine found); orderings of dates always count. On the
public tables this keeps `DEP <= ASSET` and `NETINC <= ASSET` (fdic) and drops every
library-branch ordering and the fdic tendency `NETINC <= NONIX`; what it loses is an ordering
between two of four or more similar money columns whose names share no word (`net <= gross`
beside `profit` and `revenue` of the same size). The pair screen's rate comes from a sample;
the count stored is measured on every row the fit learned from. One finding per check and
columns.

| check | source | flags |
| --- | --- | --- |
| `ordering_breaks` | suggested orderings (`a <= b`) with violations, and a screen of every pair of date columns and of numeric columns on the same scale | rows out of order (dates out of order) |
| `sum_breaks` | sums found (ADR-0014): applied, not enforced, not selected | rows whose parts do not add up to their total |
| `identity_breaks` | suggested identities (`c == a * b`) with violations | rows where the identity fails |
| `computed_breaks` | functions (ADR-0011) with exceptions | rows where a column computed from another is not |
| `key_attribute_conflicts` | entity groups (ADR-0013) and functional dependencies (`fd` suggestions) with exceptions | rows whose attribute differs from the value the rest of its key's rows hold (one ZIP code, two cities) |
| `near_copy_breaks` | copies and near-copies (ADR-0021) with exceptions | rows where a column that copies another does not |
| `nullability_breaks` | suggested nullability rules (`a` filled implies `b` filled) with violations | rows where it fails |
| `relation_tendencies` | the same sources, broken on more than 5% and at most 25% of rows | stated with its share, weight 0 (section 9) |

All weight 1, basis rows. These rates are measured on the rows the fit learns from: every row
up to the row limit (ADR-0024), a seeded sample above it; the record says which.

#### Timeliness (time coverage)
For each date or timestamp column (and each column of `YYYYMMDD` numbers, ADR-0022). Not
applicable to a table without one. The checks measure coverage of the column's own span; the
report cannot know whether the table is recent enough for a given use, and says so.

| check | basis | weight | flags | threshold and reason |
| --- | --- | --- | --- | --- |
| `span` | (stated) | 0 | the bulk of the column (from the policy's clip bounds: at least `min_category_support` rows beyond each end) and the period used below | always |
| `coverage_gaps` | periods | 1 | periods with fewer than m rows (none included: a gap), or with fewer than a tenth of the median of the 7 periods around them, between the first and last period of ordinary size | at least 20 periods and a median of at least 10 rows a period and 2m; the period is the day, week, month or year that gives 20 to 400 periods; weekdays empty on at least 90% of weeks (a table of working days) are not expected; a column with more than a quarter of its periods flagged comes in bursts (a date of last change) and is not judged |
| `off_grid_times` | cells | 0.5 | in a regular panel or series (ADR-0020), rows whose time is off the cadence's phase (a Tuesday in a table of weeks that end on Saturday) | the dominant phase on at least 90% of rows |
| `future_dates` | cells | 0.5 | values after the day the table was profiled, in a column whose 95th percentile is before it | at most 5% of the values (beyond that the column holds planned dates by design) |
| `recency` | (stated) | 0 | how far the newest values (the upper clip bound) lie before the profile date, as a share of the column's span, and whether the last period holds less than half the median period's rows | always |

#### Plausibility
Values that are possible but suspicious. Never stated as errors. All checks weight 0.5 or 0.

| check | basis | weight | flags | threshold and reason |
| --- | --- | --- | --- | --- |
| `extreme_values` | cells | 0.5 | values beyond 5 interquartile ranges outside the quartiles, on the log scale for a positive skewed column (quantile skewness above 0.2) and on an asinh scale for a column spanning orders of magnitude either side of zero | 5 IQR: a normal column has no value there in a billion rows, a lognormal none on the log scale; and a side counts only when its values beyond the fence outnumber those 2.5 to 5 IQR out, so a smooth heavy tail (a t distribution, profits) is not flagged and values detached from the bulk are |
| `outage_runs` | cells | 0.5 | in a panel, values at most 1% of the entity's typical value on entities whose typical value is at least 20 (ADR-0026, `outage_mask`), when at most 10% of rows would be flagged | the ADR-0026 rule: zeros in a count of tickets are ordinary values and are not flagged |
| `stuck_runs` | cells | 0.5 | in a panel or a series, runs of 4 or more equal consecutive non-zero values, in a column where equal consecutive values are otherwise rare (under 5% of steps), when there are at least five times more runs than that rate gives by chance | a sensor or a feed that repeated its last value |
| `round_heaping` | cells | 0.5 | an excess of values on round multiples (5, 10, 50, 100, ... in the column's own unit, the precision of 99% of its values) over what a smooth distribution puts there | at least twice the expected share, an excess of at least 2% of the values, and a column whose 5th to 95th percentile spans at least 5 multiples |
| `constant_column` | cells | 0 | a column with one value on every filled row | stated, not scored: it carries no information, which is not an error |
| `dominant_value` | cells | 0 | a column (not boolean) where one value holds at least 95% of the filled rows | stated, not scored: often a default filled in, often legitimate |
| `level_shifts` | periods | 0 | sudden shifts in the level of a series (the mean over entities of a panel, or a single series), by the engine's changepoint test (`temporal.panel.detect_level_shifts`) | stated, not scored: a shift is as often a real change as a fault |

**What no analysis of a table alone can measure: whether a value is true.** A plausible,
well-formed, consistent value can still be wrong. That is why there is no "accuracy" pillar.

### 2. The score

Each pillar is scored from 0 to 100 from the stored findings alone. For a pillar:

- **Rows:** `R = 1 - prod(1 - w * s)` over its row findings, where `s` is the share of the rows
  the finding flags and `w` its weight. (The product treats the checks as independent; rows
  flagged by two checks are counted about once.)
- **Cells:** for each column `j` the pillar examined, `c_j = 1 - prod(1 - w * s)` over the
  findings on that column (cells or periods); `C = sum_j c_j / K`, `K` the number of columns
  the pillar examined (all columns for completeness, uniqueness and validity; the date columns
  for timeliness; the columns its checks apply to for plausibility).
- **Entities:** `E = 1 - prod(1 - w * s)` over its entity findings.
- **Score** `= floor(100 * (1 - R) * (1 - C) * (1 - E))`, and 100 only when nothing is flagged:
  a pillar with a scored finding is at most 99.

Every count enters as stored: rounded to a multiple of `m` by the rule of section 4, so a
score gives back nothing the stored counts do not. The page shows `R`, `C`, `E`, `K` and each finding's share and weight, so the
score can be recomputed from what is shown; a test does exactly that.

**A pillar with nothing to check is "not applicable"**, never 100: timeliness without a date
column, consistency when no relation was found. **A check that could not run says why** (too few
rows, the row limit, the policy), and a pillar whose checks could not run is "not measured".

**No overall score.** The page shows the six pillars side by side and names the lowest. An
average would hide a failing pillar behind five good ones, and a single minimum says less than
the six numbers it is the minimum of. `QualityReport.lowest` gives the lowest pillar for a
program that needs one number.

**The alternatives, tried on the same tables.** Three ways of combining checks were tried on
the planted-defect tables of *Evidence* (section 8), each against an ordering of the tables
written down before the scores were computed:

- **A. Mean of check scores**: each check scored `100 * (1 - w * s)` in its own unit, the pillar
  the mean over its checks.
- **B. Worst check**: the pillar is the lowest of its check scores.
- **C. Table share** (above).

A and B score a table with one empty column out of forty below a table with a quarter of its
rows broken, because both see a check at 0% or 100% in its own unit and neither knows how much
of the table that unit is. C reads both as shares of the table: one column of forty is 2.5% of
the cells, a quarter of the rows is 25% of the rows. The measured agreement with the written
ordering is in section 8. Severity weights stay (0, 0.5, 1) because without them a heaping of
round numbers counts like a value that is not a number.

A curve that spends more of the scale on small shares (points lost per decade of the flagged
share) was tried too: it orders the tables the same way, since it is a monotone function of the
same share, and it makes the score harder to recompute and to explain ("a score of 90 means 10%
of the table is flagged" is a sentence a reader can check). Rejected for transparency.

### 3. What runs at fit time, and on which rows

The analysis is `ectype.quality.analyse`, called by the profiler after every detector has run.
It reads the source frame as read (before pseudonymisation, so a token in a personal column is
seen; nothing of that column's values is stored), the column schema and the detectors'
diagnostics, and returns the record. It is skipped with `Profiler(quality="off")` (`ectype
profile --no-quality`); `quality` is recorded in the configuration only when off, so a default
fit's configuration hash is what it was.

**Every row** (the profiler passes over the full table for column types anyway): missing cells,
tokens and sentinels, sparse rows, duplicate rows, key duplicates, duplicate columns, every
validity check, the panel checks (grid, gaps, histories, outages, off-grid times; the panel
suggestion is made on the full table), timeliness, and the single-column plausibility checks.
Text checks work on each column's distinct values and their counts, so their cost follows the
number of distinct values, not of rows.

**The rows the fit learns from** (every row up to the row limit, ADR-0024, a seeded sample above
it): the consistency checks, which read the detectors' rates; and the pair screen of orderings,
on at most 20,000 of those rows. The record says how many rows those checks saw.

### 4. What is stored, and the privacy rule for each item

**Decision for 0.3.0.** Under `standard` and `strict` the record is not written to the
fingerprint; it is stored only under `research` (m = 1, exact). The analysis is still made at
every fit and shown, exact, to whoever holds the data (`ectype profile`, `ectype quality
DATA`, `fp.quality` right after the fit). The reason, in two sentences: several checks take a
decision (a named spelling, a sentinel, the type of a column, the day/month order of dates)
that a single row can turn, which is the engine's own open family for 0.3.2; until those
decisions read only groups of at least m rows, a stored record under those policies could say
something about one row. The rounded design below (`checks.reduce_to_stored`,
`record.stored_count`, the byte-exact differential test) stays in the tree as the planned
next step, with the cases still open listed in `tests/quality/test_quality_hardening.py`.

The record is `diagnostics/quality.json` (section 5). `m` is the policy's
`min_category_support`: 20 under `strict`, 10 under `standard`, 1 under `research`.

**One rule for every count.** Every count of the data the record holds goes through
`record.stored_count(count, total, m)`:

- a count below m is stored as 0, and a finding whose stored count is 0 is **not stored at
  all**: fewer than m rows decide nothing in a fingerprint, not even that a finding exists;
- a count whose complement in the total is below m is stored as the total; it reads "more
  than 2,980 of 3,000 rows" (m = 20), since the stored count cannot tell 2,981 from 3,000;
  under `research` the whole reads "all 3,000 rows";
- any other count is the nearest multiple of m (halves up), kept between m and the largest
  multiple of m that leaves at least m to the total;
- under `research` (m = 1) counts are exact.

The total is the table's row count (exact), the rows the fit learned from (exact: the row
limit is a setting), or a count that already went through the rule (the entities of a panel,
the periods of a date column). The rule is the semantics of the engine's shared small-count
rule (ADR-0031, in work for the next engine release); the quality package implements it in
`record.stored_count` and will call the shared function when that lands.

An earlier version of this record (reviewed twice before release) suppressed small counts and
their complements and checked pairs of counts. Each review found another combination (three
counts of one column, a row count against a column's empty cells, an expected share against an
excess count) that gave a small group back. Checking combinations is the wrong shape of rule:
there is always another. Rounding every count to a multiple of m closes them together: any sum
or difference of stored counts is a multiple of m, so no combination of them is a count of 1 to
m - 1.

**The record is a function of stored counts, structurally.** The analysis that is stored
runs after one reduction, `checks.reduce_to_stored`: a column with fewer than m filled values
is, for every check, an entirely empty column (its values, its type and role, and every
relation the engine found with it are set aside). Every status ("ran", "not applicable",
"not measured"), `K`, `summary.date_columns`, `number_columns` and `relations_checked` is
decided after it. Decisions that read a small count read it as the record would: fewer than
m repeated rows are none; a key may repeat fewer than m values; a copy column or a constant
column may differ on fewer than m rows; a relation counts once (whichever detectors report
it) and only when it can be evaluated on at least m rows. The owner's exact view runs the same
checks with m = 1. `tests/quality/test_quality_differential.py` holds this byte for byte: on a
base table whose counts are multiples of m, twelve plants of k rows (k from 1 to m/2 - 1, made
by changing cells of clean rows) leave `diagnostics/quality.json`, `ectype quality FP`, the data
quality part of `ectype inspect` and the report's data quality section identical, under
`standard` and `strict`.

**Periods.** A period of a date column is covered when it holds at least m rows; with fewer
(none included) it is a gap, worded "periods with fewer than m rows". Counts of periods, gaps
and runs of gaps, the number of periods of a span (from its clip-bounded dates) and the level
shifts (measured on periods with at least m rows) are therefore stored exactly: each counts
groups of at least m rows or their absence. Counts about one entity's rows (a short history)
and counts of entities stay rounded.

**Every number the record can hold.** A test walks the whole record of generated tables and
checks that each number is 0, the row count, the fit's row count or a multiple of m, apart from
this allow-list of fields that are not counts of the data:

| field | why it may be any value |
| --- | --- |
| `version`, `min_count` | the record's layout version; the policy's m |
| `columns` | the table's column count |
| `K`, `summary.date_columns`, `number_columns`, `relations_checked` | numbers of columns and of relations, decided after the reduction to stored counts |
| `count`, `of`, `detail.gaps`, `longest_gap`, `shifts`, `periods` of a finding about periods | numbers of periods, each with at least m rows or a gap |
| `detail.min_rows` | the policy's m: the rows a covered period holds |
| pillar `findings`, `stated`; `findings_not_listed` | numbers of findings |
| `weight` | a check's fixed weight |
| `share`, `points`, pillar `score`, `R`, `C`, `E` | computed from stored counts |
| `detail.expected` | 1 / the multiple: a constant of the heaping check |
| `detail.lag_days`, `detail.lag_share` | from the upper clip bound of a date column (at least m rows beyond it) to the profile date |
| `detail.dominant` | the usual value of a state column, held by at least 95% of rows |
| `count` and `of` of a column finding (`span`, `recency`, `empty_columns`) | one column |

Everything else is a stored count: a finding's `count` and `of`, and `detail.runs`,
`entities`, and a short history's `periods` and `median`. Not stored: counts of
distinct values (`labels`, `words`, `values`), and shares or flags derived from an exact count
(heaping's observed share, an entirely empty column, a partial last period).
`detail.low`/`high` are dates under the clip rule; `value` is a word of a check's fixed
vocabulary held by at least m rows, never in a personal, pseudonymised, identifier, reference
or excluded column; `relation` holds column names, an operator and the constants of a suggested
rule; a computed column is named by its base and family, never by its formula.

**By design**, in plain words:

- **(a) Two policies together give what the weaker allows.** Two files of one table fitted
  under different policies narrow a count to the overlap of their two roundings (a true 33 reads
  "about 40" under `strict`, 30 to 49, and "about 30" under `standard`, 25 to 34: together 30
  to 34); together they never say a count below the weaker policy's m.
- **(b) Counts are rounded, not noised.** A table one row away from a rounding midpoint can
  show a different rounded count than the same table without that row (29 duplicate rows read
  "about 20", 30 read "about 40" under `strict`). This is not differential privacy, and the
  wording stays "measured", never "guaranteed": the claim is the policy's, a statement about
  groups of at least m rows.
- **(c) A status can change when a group crosses m rows**, or crosses one of a check's own
  minimum sizes (20 dated rows, 100 filled rows for a key, 200 values for heaping, each a
  multiple of 10), and a finding can appear when its share crosses the check's threshold.
- The row count is exact. Under `research` everything is exact, and the ends of a date span
  can be a single row's value (a lone date years ahead becomes the upper end).

**What a recipient learns.** Someone holding only the fingerprint learns which kinds of defect
the table has in which columns, each concerning at least m rows, and about how many rows each
concerns, to the nearest multiple of m. A defect on fewer than m rows leaves no trace.

**The owner still sees the small findings, from the data.** Right after a fit, the analysis
with exact counts stays on the Python object (`fp.quality.exact_findings`, and
`fp.quality.withheld`, the number of findings the file leaves out); it is never written to
the `.dfp`. `ectype profile` prints one line ("3 findings on fewer than 10 rows are not stored
in the fingerprint; see them with `ectype quality DATA`"), and `ectype quality DATA` (with
`--details` for example rows) prints every finding with its exact count, marked as computed
from the data. Scores are always the stored ones, so the fingerprint and the fit-time output
agree.

**Tests.** `tests/quality/test_quality_differential.py` (above);
`tests/quality/test_quality_structure.py`: values in an empty column, a period with fewer
than m rows; `tests/quality/test_quality_small_counts.py`: the rule itself; the three attacks of
the second review (three counts on one column; sparse rows against a column's empty cells;
heaping's count against its expected share) and the thin-day case, each under `standard` and
`strict`; a table with one `N/A` and the same table without give the same record; the
store-by-week fixture; a property test walking every number of the record of 24 generated
tables (12 per policy, 400 to 3,000 rows, planted groups of 1 to m - 1 rows of nine kinds) and
checking that the planted findings are absent; and the planted values absent from the text of
`inspect`, `quality` and `report`. `tests/quality/test_quality_privacy.py` keeps its checks of
rare and unique strings, personal values and the record's size.

### 5. Where the record is stored

A fingerprint has two places for diagnostics: the manifest's `diagnostics` (free-form, part of
the content hash) and the container's `diagnostics/*.json` files (free-form, read by the report,
not part of the content hash: the association strengths and the model selection already live
there). The record is written to the container, as `diagnostics/quality.json`. Reasons: it
describes the source table and plays no part in generation, like the associations; and writing
it into the manifest would change the content hash of every default fit, including the one the
golden test records (`tests/statistical/test_golden.py` compares `Fingerprint.content_hash()`,
which hashes the whole manifest, and the bytes of generated Parquet and CSV files, which the
record does not change). Readers (`Fingerprint.quality`, the report) look in both places, so
moving the record into `manifest.diagnostics["quality"]` is a one-line change in the profiler
(`QUALITY_IN_MANIFEST`) if the content hash should cover it; that move needs the golden values
re-recorded once.

### 6. Results in Python, on the command line and in the report

- `fp.quality` (or `ectype.quality.from_fingerprint(fp)`): a `QualityReport` with `pillars` (name,
  score or `None`, status, `R`, `C`, `E`, `K`, the checks), `findings` (pillar, check, scope,
  columns, count or `below`, `of`, share, weight, points, wording), `lowest`, `summary()` and
  `to_dict()`. `None` for a fingerprint without the record.
- `ectype profile` prints the six scores and the three findings that cost the most points;
  `ectype inspect` prints the whole analysis, and `ectype inspect --format json` includes the
  record under `quality`.
- The report: a *Data quality* section after the overview. A scorecard of six pillars (the
  score, a thin bar, the pillar's one-line meaning, "not applicable" in words where it is); each
  pillar opens to its formula inputs and its findings, most points first, each with the check in
  plain words, the share and count, and links to the columns' cards. Each column card lists that
  column's findings. The comparison page shows both fingerprints' scores side by side and the
  findings that appeared or went away.
- Wording everywhere: "score", "measured", "checks". Never "certified", "compliant",
  "guaranteed" or "accurate".

### 7. Local detail, separate and marked

`ectype quality DATA --fingerprint FP.dfp --details OUT.html` (Python:
`ectype.quality.details(data, fp, path)`) reads the data again and writes a page of up to five
example rows or values for each finding, marked at the top as containing values from the data
and not for sharing. Nothing of it enters the fingerprint.

### 8. Evidence

All numbers below are from `benchmarks/quality/quality_checks.py` (fabricated tables in
`tests/quality/quality_tables.py`, seeded) and the public development tables, on the
development machine, `POLARS_MAX_THREADS=2`.

#### Planted defects

One table of 5,000 orders with 18 kinds of defect planted in independent columns, plus 75
duplicate rows of clean rows (`defects`), fitted under `research` so that every count is
stored exactly. Seeds 0, 1 and 2:

| defect | planted | found (each seed) |
| --- | --- | --- |
| empty cells | 250 | 250 |
| missing-value words (`N/A`, `unknown`) | 160 | 160 |
| sentinel `-999999` | 60 | 60 |
| default date `1900-01-01` | 30 | 30 |
| duplicate rows | 75 | 75 |
| a key repeated by those rows | 75 | 75 |
| text in a number column | 40 | 40 |
| unreadable dates (`2024-02-30`, `someday`) | 30 | 30 |
| dates in a second format | 50 | 50 |
| stray decimals | 20 | 20 |
| codes off their format (`AB1234` among `AB-1234`) | 30 | 30 |
| labels that differ by case or spaces | 60 | 60 |
| negative prices | 25 | 25 |
| broken encoding | 15 | 15 |
| end date before start date | 40 | 40 |
| total that does not add up | 35 | 35 |
| a ZIP code with a second city | 30 | 30 |
| extreme values (x100) | 12 | 12 |

No scored finding on any seed that was not planted. The test
(`tests/quality/test_quality_recovery.py`) allows 10% or 2 rows, whichever is larger.

**The store-by-week case** (`store_week`: 111 stores, 147 weeks, the fixture of ADR-0026), seeds
0 to 2: the three very short histories (4, 9 and 15 weeks) and the 18 partial weeks are found
exactly; outage weeks 79, 79 and 80 against 77, 77 and 78 zero weeks on stores of ordinary
history (the outage rule also flags weeks at most 1% of the store's typical traffic, which the
fixture makes when it scales a partial week down; within the tolerance). No duplicate or
missing store-week. Under `standard` the three short histories read "fewer than 10 of 111
stores".

#### Clean tables: the false-finding rate

Five shapes, 20 seeds each, default options: a table of orders, a count table whose zeros are
real (tickets per team and day), a table whose negatives are real (temperatures around
freezing, profits, balances), a weekly panel with late openers, and a wide numeric table of 40
columns. **0 of 100 fits had a scored finding.** Stated findings (spans, the age of the newest
values, a dominant value) are not counted. Getting there changed four rules, each now in the
code with its reason: duplicate rows of a count table without a key were real duplicates of the
fixture, which now has one row per team and day; a strict ordering broken only by ties, or by
rows out of order by a hair where both values are small (`tickets <= minutes`), is not a rule;
extreme values count only when they outnumber the values in the zone before the fence (a
smooth heavy tail thins out on its way, values detached from the bulk do not); runs of equal
values count only when there are five times more of them than the column's rate of equal steps
gives by chance.

#### The score formula, chosen on a ladder

Per pillar, tables a careful analyst ranks from best to worst, written down before any score
was computed (`ladder`): completeness (clean; two columns 5% empty; one column of forty
entirely empty; every column 10% empty; a quarter of the rows mostly empty), validity (clean;
case variants on 2% of one column; 2% text in one number column; 8% text in ten; 30% text in
twenty), uniqueness (0%, 0.5%, 5%, 25% duplicate rows). Scores:

| pillar | analyst rank | table | mean of checks | worst check | table share (chosen) |
| --- | --- | --- | --- | --- | --- |
| completeness | 1 | clean | 100 | 100 | 100 |
| | 2 | two columns 5% empty | 97.1 | 94.3 | 99 |
| | 3 | one column of forty empty | **50.0** | **0.0** | 97 |
| | 4 | every column 10% empty | 94.6 | 89.2 | 90 |
| | 5 | a quarter of rows mostly empty | 87.6 | 75.2 | 81 |
| validity | 1 | clean | 100 | 100 | 100 |
| | 2 | case variants, 2% of one column | 99.9 | 99.0 | 99 |
| | 3 | 2% text in one number column | 99.8 | 98.1 | 99 |
| | 4 | 8% text in ten columns | 98.9 | 91.2 | 97 |
| | 5 | 30% text in twenty columns | 96.1 | 68.5 | 85 |
| uniqueness | 1 to 4 | 0%, 0.5%, 5%, 25% duplicates | 100, 99.9, 98.8, 93.8 | 100, 99.5, 95, 75 | 100, 99, 95, 75 |

Kendall's tau with the analyst's ranks (ties left out): the table share agrees on every pillar
(1, 1, 1); the mean of checks and the worst check put the empty column of forty below every
column 10% empty and below a quarter of the rows mostly empty (tau 0.6 on completeness),
because a check at 0% in its own unit cannot say how much of the table that unit is. The ladder
also found a blind spot: 30% of a number column written as one code ("n.r.") made the column
read as text, so nothing was flagged (score 100); a number column may now hold up to five
distinct codes beside at least half numbers. `tests/quality/test_quality_score.py` keeps the
ladder.

#### Fit time

The analysis inside the fit, timed directly (the whole fit varies by more than the analysis
takes from one run to the next, so the difference of two fits is not a measurement):

| table | fit (s) | analysis (s) | share of the fit |
| --- | --- | --- | --- |
| 60,000 x 80, fabricated (numbers, counts, categories, dates, codes) | 520 | 2.5 | 0.5% |
| 1,000,000 x 30, fabricated, default row limit (500,000) | 619 | 9.4 | 1.5% |

On the public tables the analysis is a few seconds of fits that take from 2 seconds to 10
minutes. The checks that need every row (duplicates, keys, single columns, panels, dates) read
the full table; the relations were measured on the 500,000 rows of the sample on the BTS, CDC
and Texas tables, and the record says so.

#### Public development tables

Fourteen development tables of the collection (business panels, linked tables, hard cases),
fitted with the default options (`benchmarks/quality/quality_checks.py public`). Scores:
completeness / uniqueness / validity / consistency / timeliness / plausibility, "-" for not
applicable. Seconds are the whole fit.

| table | rows x cols | scores | s | top findings |
| --- | --- | --- | --- | --- |
| ct-prison-daily | 265,924 x 5 | 100 / 99 / 100 / 100 / 100 / 100 | 11 | 1,037 rows repeat an earlier row |
| ny-nursing-home-weekly | 445,583 x 35 | 94 / 100 / 99 / 97 / 100 / 99 | 236 | `Website` empty on every row; `Nursing Home Beds Available <= Nursing Home Beds` broken on 231 rows; four more available/capacity pairs broken (12 to 263 rows); a street address with two facility ids (1,030 rows) |
| co-retail-monthly | 51,064 x 12 | 60 / 95 / 98 / 100 / - / 99 | 8 | the three suppression-code columns empty on 90% to 100% of rows; `numberOfRetailers`, `numberOfReturns` empty on 85% |
| ebrp-gate-counts | 202 x 20 | 95 / 100 / 100 / - / - / 99 | 7 | `SOUTH` empty on 181 of 202 months; heaping on multiples of 50 and 100 in two branches |
| eurostat-nights-nuts2 | 158,160 x 7 | 100 / 89 / 97 / - / - / 100 | 2 | 21% of rows equal another apart from their key; the year columns hold numbers as text with 15% and 5.4% not numbers (the ":" marker and flags such as `61323 e`) |
| airbnb-bozeman-listings | 582 x 90 | 80 / 97 / 99 / 95 / 100 / 97 | 22 | `calculated_host_listings_count_entire_homes = count - private_rooms` broken on 24 rows; five columns entirely empty |
| fdic-institutions | 4,204 x 149 | 70 / 90 / 99 / 73 / 99 / 99 | 61 | `OFFICES = OFFOA + OFFFOR + OFFDOM` broken on 129 rows; many mostly empty columns |
| epa-ozone-2023 | 388,607 x 29 | 96 / 100 / 99 / 98 / 100 / 100 | 125 | `Event Type` is the word None on 96%; an address with two method codes (3,902 rows); `CBSA Name` empty text on 11% |
| cfpb-complaints-2023 | 388,191 x 15 | 90 / 99 / 99 / 96 / 99 / 100 | 50 | `Tags` None on 92%, `Company public response` None on 41%; an issue with two products (4,321 rows) |
| bts-ontime-2024-01 | 547,271 x 110 | 51 / 95 / 99 / 91 / 100 / 99 | 630 | the diversion block (`Div4...`, `Div5...`) empty on every row; `TotalAddGTime >= LongestAddGTime` broken on 155 of the 4,336 rows that have both |
| cdc-covid-surveillance | 3,000,000 x 19 | 58 / 23 / 99 / 99 / 100 / 100 | 92 | 2,286,104 rows (76%) repeat an earlier row; `Missing` on 91% to 96% of four columns |
| tx-mixed-beverage | 2,355,869 x 12 | 93 / 99 / 99 / 98 / 99 / 100 | 94 | `responsibility_end_date` empty on 75%; a permit with two location numbers (0.59%), zips (0.30%) and taxpayers (0.26%) |
| fdic-bank-quarterly | 244,569 x 15 | 99 / 100 / 99 / 99 / - / 99 | 112 | `ROA` far beyond its bulk on 3,213 rows (1.3%); 799 rows empty in the income fields; `NONII` negative on 0.66% |
| eia923-generation-fuel | 18,889 x 97 | 95 / 100 / 99 / 99 / - / 99 | 25 | `Reserved` empty; `Nuclear Unit Id` is "." on 99% |

Publishers, in the order of the table: Connecticut Department of Correction; New York State
Department of Health; Colorado Department of Revenue; East Baton Rouge Parish Library;
Eurostat; Inside Airbnb; Federal Deposit Insurance Corporation (FDIC); U.S. Environmental
Protection Agency; Consumer Financial Protection Bureau; U.S. Bureau of Transportation
Statistics; Centers for Disease Control and Prevention; Texas Comptroller of Public Accounts;
FDIC; U.S. Energy Information Administration.

**What matched the collectors' notes.** The duplicates exactly: 1,037 duplicate rows in the
Connecticut prison table, 2,286,104 (76.2%) in the CDC table. The 231 rows of the nursing home
table where available beds exceed beds, exactly, and four more pairs the collector did not
check. The CDC missing-value words (`Missing`, `Unknown`, `NA`), the CFPB "None" written as a
value, the 48 BTS columns more than 90% empty, the Colorado suppression codes and the block of
`numberOfRetailers`/`numberOfReturns` empty before 2025, the 799 FDIC rows without income
fields, the empty `SOUTH` branch, the Eurostat ":" and cell flags.

**What it found that the notes do not say.** Street addresses and facility names with two
facility ids or certification numbers in the nursing home table; FDIC office counts that do
not add up on 129 institutions; an EPA site address with two method codes; TABC permits with
two taxpayers or zip codes; the Airbnb host-listing counts that do not add up; the BTS ground
times out of order.

**What it missed, and why.** The Texas table's "taxable exceeds total in 13.5% of rows": beyond
the 5% within which a relation counts as a rule (section 1), by design. The panel checks of the
Connecticut and Texas tables (1,038 repeated facility-dates, 48,574 and 41,523 missing
entity-periods): their dates are text in `MM/DD/YYYY`, which the engine does not read as a time
column, so no panel is suggested and the grid is not checked; their coverage is still measured
(timeliness), the grid is not. The CDC `case_month` (`YYYY-MM` as text) is not read as a date.
The Colorado "Total" rows mixed with detail rows (an aggregate inside its own detail) is a
relation across rows that no check looks for.

**Readings to weigh.** `Ventilator Beds` read as a step function of `Facility ID` with 1.7%
exceptions is a capacity that changes over time inside a facility, not a defect; such a
relation passes the evidence rules and is shown. The Airbnb `host_verifications` "None" on
every row is what the file holds as read.

**Changes this run caused (before the numbers above).** A first run showed relations that a
dominant value explains (`Scatter Ventilator Beds`, 0 on 97% of rows, "a function" of a dozen
columns with 3% exceptions) and near misses of 3% to 5% (a city with two airports): a relation
must now break on at most a fifth of the rows that guessing the column's most common value
would, and a relation the engine did not adopt counts only within its dirty-row limit (2%).
Dates written as text in another format are now covered by timeliness; a date column whose rows
come in bursts (`Date of Last Change`) is not judged for gaps.

### 9. Decisions after review, and open points

**Where the record lives (decided).** It stays in the container's diagnostics
(`diagnostics/quality.json`), outside the content hash. `QUALITY_IN_MANIFEST` remains for a
later change of mind. `tests/quality/test_quality_guard.py` fits a fixture with `quality="off"`
and `"auto"` and checks that the two manifests are equal apart from the configuration entry
`quality: "off"` (and therefore its hash), that both generate the same rows, and that removing
the record leaves the content hash of a default fit unchanged: the analysis never changes the
model.

**No relation driven by an identifier (decided, applied).** A computed column whose base is an
identifier, a reference key or a column named as a key (`id`, `key`, `code`, `no`, `number`,
`num`, `ref`, ...) is not a relation: a "step function" of a facility id says that a measure
changes between facilities, which an id's numeric value does not explain. The pair screen of
orderings leaves such columns out as well. Keys stay the driver of a key's attributes (one ZIP
code, one city), which is what keys are for. On the fourteen public tables the rule removed 2
findings, both of this odd kind (`Ventilator Beds` and `Current Facility Status` as step
functions of `Facility ID`, nursing home table, consistency 97 to 98), and nothing else.

**Relations broken on more than 5% of rows (decided, applied).** A relation broken on more than
5% and at most 25% of rows, and far stronger than chance (its breaks at most a fifth of the
rate with one column shuffled), is now a stated finding, `relation_tendencies` (weight 0): "`a
<= b` holds on 86% of the rows; 14% break it (a tendency, not scored)". It comes from the pair
screen of orderings, from near-copies and from totals. On the 100 clean fits it produced **0**
stated tendencies (and still 0 scored findings), so it is kept. Whether the Texas table's
taxable-above-total (13.5%) appears depends on that evidence rule on its 500,000-row sample; it
was not re-measured after the change (the run was stopped for memory, see below).

**Dates kept as `MM/DD/YYYY` text (written down, not changed).** Timeliness reads them: the
analysis parses any text column whose values are dates in one known format on at least 90% of
rows and measures its coverage. The panel checks need more: the engine suggests a panel
(`temporal.suggest._time_candidates`) only on columns of a Date or Datetime type, and the
structural profiler types a text column as a date only when every value parses in an ISO format
(it keeps the text otherwise, ADR-0022). For the grid checks to run on such tables either the
profiler would type a column of `MM/DD/YYYY` (or `DD/MM/YYYY`, with the day-month ambiguity
resolved by values above 12) as a date, so that the suggester sees it, or the quality analysis
would build its own (entity, period) grid from the parsed dates and the suggester's key screen.
The first changes what every fit models (a date instead of a categorical column) and needs its
own design record; the second duplicates the suggester. Neither is done here.

**Still open.**
- Check statuses are per check, not per column: a check that ran on one column and could not
  run on another (a bursty date column) reports "ran".
- The examples page re-finds rows with each check's rule; checks measured over periods,
  entities or a column's shape have no single row to show and say so.
- The fit time of the 1,000,000 x 30 table was not re-measured after the merge of 0.2.0 (the
  run was stopped by the machine for low memory); the 60,000 x 80 table measured 2.2 s of a
  407 s fit (0.6%), against 2.5 s of 520 s before.

### 10. Review before release: what changed, measured

An independent review held the release on one privacy point and seven readings. Each change
was measured on the 100 clean fits, the planted-defect tables, the score ladder and the public
development tables (`benchmarks/quality/quality_checks.py`).

- **Small counts from a complement, a detail or a pair (superseded by section 11).** The rule of section 4: "all
  but fewer than m", denominators of table rows, detail counts under the same rule or not
  stored, pairs of counts rounded to multiples of m. `test_quality_small_counts.py` (property
  test over planted groups of 1 to m - 1 rows under `standard` and `strict`, and the three
  cases found) passes. Planted defects under `research` are recovered as before.
- **Natural repeats.** Duplicate rows count where the table has an identifier, a column unique
  on 90% of rows, or at least half its rows distinct; otherwise they are stated, not scored.
  The CDC table's 76% repeats (19 categorical columns, no key) are now stated: uniqueness 23 to
  100. The Connecticut table's 1,037 exported twice (99.6% of rows distinct) stay a finding.
  Clean fits: unchanged (0).
- **Sibling orderings.** An ordering of two numbers counts only when their names share a word
  or one is part of the other's total. Removed on the public tables: `GREENWELL SPRINGS <=
  JONES CREEK` (library gate counts, consistency 97 to not applicable) and `NETINC <= ASSET`
  (FDIC, a true accounting bound with unrelated names: the cost of the rule); kept every
  available-against-capacity pair of the nursing home table and every date pair.
- **Mostly empty columns** are no longer also copies or constants (Colorado: the two empty
  code columns were a duplicate pair; uniqueness 95 to 100).
- **Shares and words:** no 100% or 0% unless exact (">99.9%", "<0.1%"), singular units,
  sentinels as written (`99999999`), key repeats without missing-value words.
- **The Texas tendency now appears:** "`total_taxable_sales_receipts <=
  total_sales_receipts` holds on 87% of the rows; 13% break it (a tendency, not scored)",
  against 13.5% counted on the whole file. Pairs equal on most rows are judged on all rows
  (equal rows kept, breaks at most a third of the shuffled rate), unless the other direction
  holds on every row (then the pair is that ordering with ties: Airbnb's entire homes against
  all listings, six such statements, are gone). Clean fits: 0 tendencies.
- **Unchanged:** 18 planted defects recovered exactly on 3 seeds; the store-by-week case; 0
  scored findings on 100 clean fits; the score ladder.

### 11. Second review: one rule for counts, measured

The second review reproduced three small counts that came back from combinations of stored
numbers (three counts of one column; sparse rows against a column's empty cells; heaping's
excess against its expected share) and near-leaks (a gap count minus its empty periods; a
finding's presence; the rounding flag). Section 4 now holds the replacement: every count
through `stored_count`, findings on fewer than m rows not stored, the owner shown them from the
data at fit time.

- **Planted defects.** Under `research` all 18 kinds are still recovered exactly on 3 seeds.
  Under `standard` every planted count is recovered to within m/2 (rounded): 75 duplicate rows
  read "about 80", 15 encoding errors "about 20", 12 extremes "about 10", 25 negatives "about
  30", 35 broken totals "about 40"; the counts that are multiples of 10 read as planted.
- **Clean tables.** 0 scored findings on the 100 clean fits.
- **Score ladder.** Same order on every pillar (tau 1 for the table-share formula); two scores
  moved by one point from rounding (every column 10% empty 90 to 89; 30% text in twenty columns
  85 to 84).
- **Orderings.** The name-word rule (section 1) is replaced by a sibling-group rule: an
  ordering of two numbers is dropped when one of them is ordered, with breaks, against three or
  more number columns of the same size (medians within 3 times). The library branches'
  orderings stay dropped; `NETINC <= ASSET` on the FDIC panel is found (38 rows break it,
  stored as about 40), with `DEP <= ASSET` (about 50); a planted `net <= gross` with 30 breaks is
  found.
- **Duplicate rows.** A column distinct on at least 90% of the distinct rows makes repeats
  duplicates: an orders file loaded three times reports its 3,000 repeated rows; the keyless
  category table and the CDC table stay stated as natural repeats.
- **The FDIC file.** 46 of its lines join two records; the benchmark now splits them (244,615
  records, against 244,569 read before with lines dropped) and reports the number split.
- **Public tables.** All 14 rerun under `standard`. Every count reads "about ..." or "all ...";
  findings on fewer than 10 rows are gone from the record (for example the five columns of the
  nursing home table empty on fewer than 10 rows, the two library branches' extreme values and
  heaping). CDC uniqueness 23 to 100 (natural repeats, stated); Texas states its taxable-above-
  total tendency on 13% of rows; the FDIC panel with its split lines finds `ROA` extremes, the
  income fields empty on about 800 rows and the two asset orderings.

## Out of scope
- Whether a value is true (see above), and checks against outside references (a list of valid
  ZIP codes, a currency table): the analysis reads one table.
- Relations across tables of a relational fingerprint.
- Composite keys beyond the entity-period pair, and fuzzy duplicates.
- Fixing data. The analysis says what it found; the local page shows examples.
