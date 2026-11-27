# ADR-0011: Columns that are a function of another column are computed, not modeled

**Status:** Accepted (2026-11-26). Part of format 0.4.0, with [ADR-0009](0009-orderings-by-dependence.md) and [ADR-0010](0010-pseudonymised-categoricals.md): it adds functions to the expression grammar (a file that uses them needs a reader that knows them). The manifest schema is unchanged; see *Format*.

**Amended by [ADR-0015](0015-defaults-and-dirty-data.md):** how many rows may disagree with a function is now the shared rule of that ADR (0.5% wherever they are, up to 2% when they are isolated).

## Context
A real table holds, next to an issue date, the weekday it fell on, its calendar year and its fiscal year. With the chain copula, the share of rows whose combination of values never occurs in the training rows was:

| pair | holdout | synthetic |
| --- | --- | --- |
| issue date × weekday name | 0.21% | 86.4% |
| issue date × calendar year | 0.21% | 49.9% |
| issue date × fiscal year | 0.21% | 50.8% |

The weekday name contradicted the date in 85.8% of the synthetic rows and in none of the real ones. Pairs of categorical columns were fine (permit type × description 0%, zip × city 0.42%).

These columns are not random variables next to the date: they are the date, read differently. Modeled as features they are drawn from a joint model that at best knows a rank correlation with their base. Since ADR-0009 it is worse: the issue date is computed after decoding (`issue = applied + gap`), so no model ever sees the value the weekday belongs to. Six weekdays in seven are wrong because nothing ties them to anything.

A user could already declare such a column (`derived={"year": "year(issue_date)"}`), when the grammar had the function. It had `year`, `month` and `day`; no weekday, no way to write a table of labels or of cut points, and nothing found the relationship for the user.

## Decision

### 1. A computed column is a derived column the profiler wrote
`profiling.functional.detect_functions` finds feature columns that are a function of one other feature column and writes each as an expression. The profiler puts it in `manifest.model.derived`, the mechanism user-declared derived columns already use: the generator evaluates it on the generated rows, after the transforms and orderings of ADR-0005 and ADR-0009 and in dependency order. Nothing new runs at generation.

A detected column differs from a user-declared one in one respect: **it keeps the role `feature`**. It has no marginal, no encoding and no slot in the joint model, but its targets are built, sealed and validated like those of any column (calibration, sealed and holdout sections), on the generated values. Its `notes` carry the function and the share of source rows that do not follow it. A user-declared derived column has the role `derived` and no targets, as before.

Recording the function as an expression, and not as a transform kind with arrays, has three consequences that decided it:

- the planner, the generator, the scenario operations, the validator and `inspect` already know derived columns, so they needed no change (the calibrator has no parameter to adjust for such a column; `mutate` refuses a request on it and moves it with its base);
- the function is readable in the manifest and can be declared by hand in the same words;
- the manifest schema does not change.

### 2. The grammar gets what such functions need
| function | value |
| --- | --- |
| `quarter(d)`, `weekday(d)`, `week(d)` | calendar parts next to `year`, `month`, `day`: 1-4; ISO weekday, Monday = 1 to Sunday = 7; ISO week number. In the column's own time zone. |
| `fiscal_year(d, m)` | the fiscal year that starts in month `m` (an integer literal 1-12), named by the calendar year it ends in: `year(d) + 1` from month `m` on. A year named by its start is `fiscal_year(d, m) - 1`. |
| `lookup(x, k1, v1, ..., kn, vn [, default])` | `vi` where `x == ki`, else `default`, or null without one. |
| `step(x, v0, c1, v1, ..., cn, vn)` | a step function of a numeric `x`: `v0` below `c1`, `vi` on `[ci, c(i+1))`, `vn` from `cn` on. |

The tables of `lookup` and `step` are literals: distinct keys of one kind, strictly increasing numeric cut points, values of one kind (numbers, strings or booleans; `null` allowed). Anything else is an `ExpressionError` when the text is parsed. Both give null for a null `x`.

### 3. Three families
**Calendar parts of a date or datetime column.** `year`, `quarter`, `month`, `day`, `weekday`, `week`, and `fiscal_year(d, m)` for every start month.

- A numeric column equal to a part is written as the part; the fiscal start month, and whether the year is named by its end or its start, are whichever fits best.
- Any other column that is a function of a part with at most 64 values is `lookup(part(d), ...)` with a learned table: weekday names in any language or case, a numbering that starts on Sunday, month abbreviations, a weekend flag. Of several parts that explain a column the one with the fewest keys is used (a quarter label is a function of the month too).
- The parts are computed by evaluating the grammar's own functions on the source column, so detection and generation cannot disagree about a time zone or a week rule.

**Periodic functions of an integer column.** `lookup(x % p, ...)`, or `x % p` itself. This is the weekday of a date stored as a day number (`p = 7`).

- The periods tried are 2 to 12, then 24, 60 and 100 (hours, minutes, the last two digits), in increasing order, and the first that fits is used. If `p` fits, every multiple of `p` fits too, with a table that only repeats; the smallest is the period.
- Every residue must be seen at 3 distinct base values or more, and have a value held by enough rows (section 5). A base that skips residues does not show a period.

**Step functions of a numeric column.** A band, or a year computed from a day number.

- For each distinct base value the value most of its rows hold is taken; along the sorted base, runs of equal values are the segments.
- A run with fewer rows than the policy allows to be stored is left out and its neighbours are joined when they agree (section 5).
- The cut between two segments is the **roundest number in the gap**: the smallest multiple of the largest power of ten that is above the largest base value of the lower segment and not above the smallest of the upper one. Between 999.99 and 1000.00 that is 1000; between ages 17 and 18 it is 18; between day numbers 15705 and 15706 it is 15706, 1 January 2013. A band's nominal limit is recovered whichever side it belongs to, and the cut is not a value picked from the data.
- At most 150 segments, and the expression must fit the grammar's 2,000 characters.

A plain lookup from a low-cardinality column (permit type → description) is **not** detected. The conditional tables of the joint model already reproduce it (0% unseen combinations above), and the evidence rule below is what keeps coincidences out.

### 4. Acceptance
1. **It holds on essentially all rows.** At most 0.5% of the rows may disagree with the function (`floor(0.005 n)`, so none below 200 rows). This is the tolerance of ADR-0009 for out-of-order rows, for the same reason: in a handful of rows a weekday or a year that contradicts its date is a typing error; in one row in a hundred it is information the function does not have. A null where the function gives a value, or a value where it gives null, is a disagreement, so a column with missing values of its own is not a function. The rows are counted by evaluating the final expression on the source, the generator's own arithmetic.
2. **It cannot be a coincidence.** The base takes at least 30 distinct values, and at least 3 times as many as the function has segments or keys; the function takes at least two values. A dependence between two low-cardinality columns is never a function here, however exact.
3. **Exceptions are not reproduced.** The generated column follows the function on every row. The alternative, a second model for "the row is wrong", would put errors where the source has none. The exception rate is in the column's notes and in `manifest.diagnostics["functions"]`, which also lists the near misses (a function broken by more than 0.5% and at most 5% of the rows).

A column that is only statistically related to its base is not turned into a function: the year of a date up to 120 days later disagrees with the year of the base in 15.9% of the rows, and a band of a copy with 5% noise disagrees with the band of the original in 1.4%.

### 5. Disclosure
What is stored is the expression text: two column names, the function, its table. Every entry of a table stands for at least `min_category_support` source rows.

- **A `lookup` value** is kept for a key only when that many rows of the key hold it, the rule for a category label. A rarer key is left out of the table: its rows count as exceptions and the function gives null there.
- **A `step` segment** holds that many rows that agree with it. A thinner run is merged into its neighbours, and its rows count as exceptions. On the fabricated table below, the years in which the source has fewer than 10 rows are not in the table of the day-number form; the 0.2% of synthetic dates that fall in such a year get the neighbouring one.
- **A cut point** has that many rows on either side, which is what the policy asks of a stored quantile, and it is the roundest number in a gap, not an order statistic. When the gap between two segments is a single lattice step (31 December, 1 January) the cut is its upper end; it then shows that the lower segment's largest value is below it, which every quantile of a lattice-valued column shows as well. Cut points are not coarsened to the policy's significant digits: a boundary moved off its place is a different function, and the tolerance would reject it.
- A closed formula (`year(d)`, `fiscal_year(d, 10)`) stores nothing about the rows but the start month.
- Rates in the diagnostics are coarsened.

### 6. Planning
- **One base per column.** Of several candidates the base with the most distinct values wins (the date before a column computed from the date), then the family in the order calendar, periodic, step, then the fewest exceptions.
- **No cycles.** Columns are settled from the fewest distinct values up; a candidate whose base depends on the column, through any chain, is dropped. Two columns that determine each other get one direction; a column may be computed from a computed column.
- **After its base.** Derived columns are evaluated after the transforms and orderings and sorted by their dependencies, so a base that is a `difference` target or the target of a redraw has its final value.
- **Nothing else touches it.** A computed column is not a candidate for a `difference`, an `identity` or an ordering by redraw, as a base or as a target.
- **Modes.** Detection runs with `structure="auto"` (the default). `"confirmed"` and `"off"` detect nothing; `derived={...}` declares a function in any mode, with the functions of section 2.

### Format
`lookup`, `step`, `quarter`, `weekday`, `week` and `fiscal_year` are new in the expression grammar, as part of format **0.4.0** (the version of ADR-0009 and ADR-0010; `docs/format/README.md` lists them in its 0.4.0 section). Expressions are strings, so `manifest.schema.json` is unchanged. A reader without these functions fails closed on a file that uses them (`unknown function 'lookup'` when the plan is compiled). Files written by earlier formats are read as before.

### Pseudonym columns
A `pseudonym` column (ADR-0010) can be a computed column like any categorical. Detection runs after `pseudonymise`, on the frame in which the column's labels are already stand-in tokens, so the table of its `lookup` or `step` holds tokens and no source label; the generated column holds the same tokens. The column keeps the role `pseudonym`. Its tokens are then in the expression and not in a marginal, and `validation.pseudonym_labels` reads them from there. A pseudonym column is never a base: bases are dates and numbers.

## Consequences
**The fabricated table** (`tests/statistical/test_derived_columns.py`; 20,000 training rows, `Profiler(seed=0)`, `generate(20000, seed=1)`): an application date, an issue date modeled as `applied + gap`, the weekday name, the calendar year and the October-start fiscal year of the issue date, and a band of a cost. Share of synthetic rows in which the column contradicts the value it is computed from:

| | Gaussian, before | Gaussian, after | chain, before | chain, after |
| --- | --- | --- | --- | --- |
| weekday name | 85.8% | 0 | 85.8% | 0 |
| calendar year, `Date` columns | 24.8% | 0 | 5.2% | 0 |
| fiscal year, `Date` columns | 28.0% | 0 | 6.7% | 0 |
| calendar year, day numbers | 24.9% | 0.21% | 5.2% | 0.21% |
| fiscal year, day numbers | 28.1% | 0.10% | 6.7% | 0.06% |
| cost band | 3.8% | 0 | 0.4% | 0 |
| issue date × weekday never seen in training (holdout 3.0%) | 86.3% | 3.1% | 86.2% | 3.0% |

(Measured without the typing errors the test table also carries; with them the source contradicts itself in 0.05% of the rows.) The total variation distance between the source and synthetic shares of each computed column is at most 0.025 before and 0.012 after: the marginals were right before, the rows were not. The targets on the computed columns are measured in the sealed and holdout sections.

**What is found** in the two forms:

| column | `Date` columns | day numbers (`Int64`) |
| --- | --- | --- |
| weekday name | `lookup(weekday(issue_date), 1, 'MONDAY', ...)` | `lookup(issue_date % 7, 0, 'THURSDAY', ...)` |
| calendar year | `year(issue_date)` | `step(issue_date, 2012, 15706, 2013, 16071, ...)` |
| fiscal year | `fiscal_year(issue_date, 10)` | `step(issue_date, 2012, 15614, 2013, 15979, ...)` |
| cost band | `step(cost, 'small', 2000, 'medium', 10000, 'large', 50000, 'major')` | the same |

**Behaviour changes.**
- With `structure="auto"` a column that passes section 4 is no longer modeled. It cannot be mutated or calibrated on its own (it moves with its base), and its exceptions, up to 0.5% of the rows, are gone from the output.
- A step function gives its first and last value beyond the range of the source, and the neighbouring value in a segment too thin to store. A year computed from a day number therefore stops at the last year with enough rows.
- `merge` (and with it `interpolate`) still requires its fingerprints to have the same derived columns. Two fingerprints whose learned tables differ, for example the cut points of a year computed from day numbers when the last year is too thin in one of them, cannot be merged (`ScenarioError`); with closed formulas (`Date` columns) they can. Declare the function with `derived=` in both fits to merge them.
- On the Adult and credit-default benchmark tables nothing is detected (the detection itself takes 2.0 s and 4.7 s there).
- Fingerprints without a detected column are byte for byte what they were: the golden file is unchanged.

**Not done.**
- An integer column is not read as a date. A year is a step function of a day number, with learned cuts, and not `year` of a date; it is exact inside the source's range only.
- Functions of two columns, and of a low-cardinality or categorical base.
- A step function of a date (a season, a rate period): the base of a step is numeric.
- Detection examines each pair of columns on all rows (at most 4,000 pairs); it is not sampled.
