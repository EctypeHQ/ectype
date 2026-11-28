# Data quality

Every fit checks the table it learns from and scores its data quality in six pillars, from 0 to
100. `ectype profile` prints the scores and the most important findings, and `ectype quality
DATA` the whole analysis. Under `standard` and `strict` the analysis stays with the data: shown
at every fit and by `ectype quality DATA`, never written to the fingerprint. Under `research`
it is stored, so `ectype report` shows it without the data. There the [profile
report](18-profile-report.md) draws it as a scorecard near the top of the page, and `ectype
inspect` and `ectype quality FP.dfp` print it.

A small table of orders, with two flaws written in: a missing-value word and a few rows
whose dates are out of order.

```python
import datetime as dt

import numpy as np
import polars as pl

rng = np.random.default_rng(3)
n = 2000
ordered = [dt.date(2025, 1, 1) + dt.timedelta(days=int(d)) for d in rng.integers(0, 300, n)]
shipped = [o + dt.timedelta(days=int(k)) for o, k in zip(ordered, rng.integers(1, 9, n))]
for i in range(12):                                   # shipped before it was ordered
    shipped[i] = ordered[i] - dt.timedelta(days=3)
region = rng.choice(["north", "south", "east", "west"], n).astype(object)
region[20:70] = "N/A"
orders = pl.DataFrame({
    "order_id": np.arange(1, n + 1), "ordered": ordered, "shipped": shipped,
    "region": region.astype(str), "amount": np.round(rng.lognormal(4, 0.6, n), 2),
})
orders.write_csv("orders.csv")
```

```bash
ectype profile orders.csv -o orders.dfp
ectype quality orders.csv
ectype profile orders.csv -o orders-research.dfp --policy research
ectype report orders-research.dfp -o orders-report.html
```

The profile summary ends with the six scores and the most important findings, with exact
counts ("on 50 of 2,000 rows"); `ectype quality orders.csv` prints the whole analysis. The
`research` fingerprint holds the analysis, so its page has a *Data quality* section near the
top.

```python
import ectype

fp = ectype.fit("orders.csv")
q = fp.quality                       # ectype.quality.QualityReport
print(q.summary())
for p in q.pillars:
    print(p.title, p.score, p.R, p.C, p.E, p.K)
for f in q.top(3):
    print(f.pillar, f.check, f.columns, f.amount(), f.text)
record = q.to_dict()                 # the analysis, as JSON-ready data
print(q.stored)                      # False: under standard it is not written to the file
```

`Profiler(quality="off")` (`ectype profile --no-quality`) skips the analysis. The design
record is [ADR-0027](../adr/0027-data-quality.md).

## What no table-only analysis can see

**Whether a value is true.** A well-formed, plausible value that agrees with every other column
can still be wrong: a mistyped price within the usual range, a customer filed under the wrong
region. The checks here are of form, of coverage, and of agreement between columns. That is
why there is no "accuracy" pillar, and why the page calls the numbers scores of what the checks
flag, not a grade of the data. The pillar names are common practice; the scores do not
implement or claim conformance to any published standard.

## The pillars and their checks

Each check flags a share of one unit: **cells** of a column, **rows** of the table, **periods**
of a date column, or **entities** of a panel. Each has a weight: **1** for a value that cannot
be valid or a row that breaks a rule the rest of the table keeps, **0.5** for a value that is
inconsistent with its column or suspicious and may be valid, **0** for a finding that is stated
and not scored.

### Completeness: is every value there?
| check | unit | weight | flags |
| --- | --- | --- | --- |
| Empty cells | cells | 1 | null, empty or NaN cells, per column |
| Missing values written as values | cells | 1 | a missing-value word (`N/A`, `-`, `unknown`, `missing`, ...), a sentinel number (all nines such as `-999999` or `9999`, or `-1` or `-9...` where nothing else is negative) held by at least 3 rows outside the bulk of the column, a default date (`1900-01-01`, `1970-01-01`, `9999-12-31`, ...) held by at least 3 rows outside the 1st to 99th percentile, the point (0, 0) of a coordinate pair |
| Mostly empty columns | columns | 0 | columns at least 95% empty |
| Mostly empty rows | rows | 0 | rows with more than half their cells empty |
| Missing periods | rows | 1 | in a table of one row per entity per period, periods with no row between an entity's first and last row |
| Very short histories | entities | 0.5 | entities with fewer than 15% of the median entity's periods (at least 3); a late opener of ordinary length is not flagged |
| Partial periods | rows | 0 | rows whose state column (days open in a week) is below its usual value and whose values are lower in proportion |

### Uniqueness: is each row, key and column there once?
| check | unit | weight | flags |
| --- | --- | --- | --- |
| Duplicate rows | rows | 1 | rows equal in every column to an earlier row (every row of the table), where rows are distinguishable: the table has an identifier or a column distinct on 90% of its distinct rows (an orders file loaded three times keeps its order number), or at least half its rows are distinct |
| Rows that repeat by construction | rows | 0 | the same, in a table with no key where fewer than half the rows are distinct: rows repeat by construction (each is one more case with the same few attributes) |
| Duplicates apart from a key | rows | 0.5 | rows equal to an earlier row except in a column unique on every row |
| Keys with repeats | rows | 1 | a column unique on at least 99% of its filled rows (90% for a column named or taken as a key) but not all |
| Repeated entity-period pairs | rows | 1 | in a panel, rows sharing entity and period with another row |
| Duplicate columns | cells | 0.5 | a column equal to an earlier column on every row |

It cannot see composite keys other than the entity-period pair of a panel, or near-duplicate
rows that spell the same thing differently.

### Validity: does each value fit its column's form?
| check | unit | weight | flags |
| --- | --- | --- | --- |
| Text in a number column | cells | 1 | in a text column of numbers (at least 90% of filled rows), the values that are not numbers |
| Unreadable dates | cells | 1 | in a text column of dates (at least 90%), values that are no date in any known format, impossible dates such as 30 February included |
| Mixed date formats | cells | 0.5 | dates written in a second format |
| Stray decimals | cells | 0.5 | values with a fraction in a column whole on at least 99% of its values |
| Values off the column's format | cells | 0.5 | in a code column (no spaces, at least 50 distinct values) with one shape on at least 95% of rows, the other shapes |
| Labels that differ only by case or spaces | cells | 0.5 | rows in the less common spelling |
| Negative values in a positive column | cells | 0.5 | negatives in a column otherwise never negative (at most 1%, and far rarer than the values of the same size above zero, so a temperature near freezing is not flagged) |
| Broken text encoding | cells | 1 | the replacement character, or UTF-8 read as Latin-1 (`Ã©`) |
| Coordinates out of range | cells | 1 | a latitude beyond ±90 or longitude beyond ±180 |

### Consistency: do rows keep the relations the rest of the table keeps?
The engine looks for relations between columns while it models a table: orderings (`start <=
end`), totals and their parts, products and sums, columns computed from another (a weekday, a
band), attributes of a key (one ZIP code, one city), copies and near-copies, columns filled
together. Every relation that holds on all but at most 5% of the rows, and far more often than
it would by chance (its rate of breaks at most a fifth of the rate with one column shuffled),
gives one finding: the relation in words and the rows that break it (weight 1). An ordering
broken only by ties, or by a hair where both values are small, is not counted. An ordering between two number columns is dropped when both belong to one family of at
least four number columns whose medians chain within 3x of each other (the branches of a
library, the stations of a network: ordered by their sizes, not by a rule), unless their
names share a word (`Beds Available` and `Beds`) or one is a part of the other's total (a
sum the engine found); orderings of dates always count. An identifier or a column named as a key never drives a computed relation (a measure is not
a function of an id's value). A relation broken on more than 5% and at most 25% of rows, far
stronger than chance, is stated with its share as a tendency and not scored; a pair equal
on most rows (taxable and total receipts) is judged on all its rows, the equal ones counting
as kept. These rates are
measured on the rows the fit learns from (every row up to the [row
limit](04-profiling.md#large-tables)); the page says so when that is a sample. The pillar is
not applicable when the engine found no relation to check.

### Timeliness: do the dates cover their span evenly?
For each date or timestamp column (and each column of `YYYYMMDD` numbers); not applicable to a
table without one.

| check | unit | weight | flags |
| --- | --- | --- | --- |
| Span | (stated) | 0 | the bulk of the column and the period used below (a day, week, month or year, whichever gives 20 to 400 periods) |
| Gaps in coverage | periods | 1 | periods with fewer than m rows (the policy's minimum; none included), or with fewer than a tenth of the median of the 7 around them, between the first and last period of ordinary size; weekdays without m rows in 90% of weeks are not expected |
| Times off the cadence | cells | 0.5 | in a regular panel or series, rows off the cadence's usual day |
| Dates after the profile date | cells | 0.5 | at most 5% of values, in a column whose 95th percentile is before the profile date |
| Newest values | (stated) | 0 | how long before the profile date the newest values lie, as a share of the span |

The report cannot know whether a table is recent enough for your use: it measures coverage of
the column's own span and states the age of the newest values.

### Plausibility: are values free of suspicious patterns?
Possible but suspicious; never stated as errors.

| check | unit | weight | flags |
| --- | --- | --- | --- |
| Extreme values | cells | 0.5 | beyond five interquartile ranges outside the quartiles (log scale for a positive skewed column), when they outnumber the values in the zone before the fence (a smooth heavy tail is not flagged) |
| Outages | cells | 0.5 | in a panel, values at most 1% of the entity's typical value (at least 20), when at most 10% of rows would be flagged |
| Repeated values in a series | cells | 0.5 | runs of 4 or more equal consecutive values, far more than the column's rate of equal steps gives |
| Heaping on round numbers | cells | 0.5 | more values on round multiples than a smooth column has: twice the expected share and an excess of 2% |
| Constant columns, one dominant value, level shifts | (stated) | 0 | stated, not scored |

## The score

For each pillar, from its findings (`s` a finding's share, `w` its weight):

- `R = 1 - prod(1 - w*s)` over the findings about rows;
- `C = (1/K) * sum over columns of (1 - prod(1 - w*s))` over each column's findings about
  cells or periods, `K` the number of columns the pillar examined (every column, or the date
  columns for timeliness);
- `E = 1 - prod(1 - w*s)` over the findings about entities;
- **score = floor(100 (1 - R)(1 - C)(1 - E))**, and at most 99 when anything is flagged.

A score of 90 says the checks flagged about a tenth of the table, weighted. One bad column of
forty costs about 2.5 points; a quarter of the rows broken costs 25. The page shows `R`, `C`,
`E`, `K` and each finding's share and weight under *What it is made of*, so every score can be
recomputed.

There is no overall score. The page names the lowest pillar; an average would let five good
pillars hide a failing one. A pillar with nothing to check reads **not applicable**, never 100,
and a check that could not run says why (too few rows, too few periods, no panel).

### A worked example

With exact counts (under `research`; other policies round each count first), a table of
5,075 rows has 75 rows that repeat an earlier row, and its `order_id` repeats a
value on the same 75 rows. Both are row findings of weight 1 with `s = 75 / 5,075 = 0.0148`:

```
R = 1 - (1 - 0.0148)(1 - 0.0148) = 0.0293
score = floor(100 (1 - 0.0293)) = floor(97.07) = 97
```

In the same table `score` is empty on 250 rows, `rating` holds `N/A` on 160, `amount` holds
`-999999` on 60 and `opened` holds `1900-01-01` on 30. These are cell findings on four of its
22 columns: `C = (0.0493 + 0.0315 + 0.0118 + 0.0059) / 22 = 0.0045`, and completeness scores
`floor(100 (1 - 0.0045)) = 99`.

## Where the analysis lives

Under `standard` and `strict` the analysis stays with the data: shown at every fit and by
`ectype quality DATA`, never written to the fingerprint. Under `research` it is stored, so
`ectype report` shows it without the data.

- **`standard` and `strict`.** The analysis is made at every fit and shown, with exact counts,
  to whoever holds the data: `ectype profile` prints it with one line saying it is not stored,
  `ectype quality DATA` prints it in full (`--details OUT.html` adds example rows), and
  `fp.quality` holds it right after the fit. The `.dfp` holds no trace of it: `ectype quality
  FP.dfp`, `ectype inspect` and the report say the file holds no analysis, `fp.quality` of a
  loaded file is `None`, and a pickled fingerprint carries none of it.
- **`research`.** The record is stored as `diagnostics/quality.json`, with exact counts, and
  every view shows it from the fingerprint alone.

The record's size grows with the number of columns and findings (at most 400 are listed),
never with rows. Storing the analysis under `standard` and `strict` as counts rounded to the
policy's minimum is the planned next step ([ADR-0027](../adr/0027-data-quality.md), section 4).

## Examples, kept local

Fixing data needs examples. `ectype quality orders.csv --fingerprint orders.dfp --details
orders-quality-details.html` (Python: `ectype.quality.details(data, fp, path)`) reads the table
again and writes a page of example rows and values for each finding. That page holds values
from the data, says so at the top, and is not for sharing; nothing of it enters the
fingerprint.

## Rows checked, and cost

The checks of single columns, duplicates, keys, panels and dates read every row (the profiler
reads every row for column types anyway); text checks work on distinct values and their counts.
The relations between columns are measured on the rows the fit learns from. Measured fit time
added by the analysis is in [ADR-0027](../adr/0027-data-quality.md).
