# ADR-0024: Fit time: where it goes, and a budget a default fit keeps

**Status:** Accepted (2026-11-27). No change to the fingerprint format. A fit that applies a limit writes one optional key, `manifest.diagnostics["budget"]`; a fit within its limits writes nothing new, and its fingerprint is the one the engine wrote before this ADR, byte for byte (measured on one machine). `Profiler(row_limit=...)` is recorded in `provenance.config` only when it is given. Builds on [ADR-0015](0015-defaults-and-dirty-data.md) (the chain copula's work budget).

## Context
A default fit of a table of 2,376,859 rows by 78 columns took 2,084 s on the reference machine below, and one of 2,185,044 rows by 83 columns about 46 minutes, reading the file included. Neither said in advance that it would take long, and neither showed what it was doing. On 60,000-row samples of the 30 public development tables a default fit takes 2 to 347 s; the slowest are the widest (163 to 287 columns).

ADR-0015 put a work budget on the chain copula's tree search, and the chain is fitted on at most 100,000 rows. Nothing else in a fit had a limit: every other stage reads every row of the table, and several read a column once for every pair or triple of columns it takes part in.

**Reference machine.** One Windows 11 desktop, 20 logical cores, 32 GB of memory, Python 3.12 with the locked dependencies; every fit given 6 threads (`POLARS_MAX_THREADS=6`, `OMP_NUM_THREADS=6`); other jobs running on the same machine. Every fit below was timed at least twice, at different times of the day, and both times are given (`a / b`); differences under 15% are what the load of the machine does to a run.

**Tables.** Fabricated tables from `benchmarks/fit_stages.py make` (seed 2024; every value made up), of 60,000, 300,000, 1,000,000 and 2,400,000 rows, each in two widths. *Narrow*, 27 columns: an order identifier, a customer number, a store and its city (an entity attribute), a region, a channel, 2,000 products, a membership flag, a sales representative's name, an order date, its weekday name (a function of the date), a ship date (an ordering), a timestamp with a working day and heaping at quarter hours, a quantity, a unit price and their product, a discount with 70% zeros, two fees and their sum, an age and an income with missing values, a score, a rating, a status, a latitude and a longitude. *Wide*, 82 columns: the same, and 22 skewed measurements tied to one common factor, 16 categories of 2 to 60 values, 10 small counts, 5 flags and 2 more dates. And two public tables: 4.8 million rows by 18 columns (trade flows by product: nested product codes, two currencies, heavy-tailed amounts), and the widest development table, 6,860 rows by 287 columns (a survey's person file). The stage times come from `benchmarks/fit_stages.py run`, which wraps the engine's functions from outside: the time of a stage excludes the stages it calls, and peak memory is the largest resident set sampled every 20 ms.

**Whole fits.** Default settings, seed 0 (`effort="balanced"`); "every row" is the same engine with `row_limit=None`, which isolates the speedups of section 2 from the row limit of section 3. Reading the file is not included (it is under 1 s for these parquet files).

| table | fit s before | fit s after, every row | fit s after, default (row limit) | peak MB before / after, every row / after, default |
|---|---|---|---|---|
| 60,000 x 27 | 100 / 75 | 64 / 51 | as every row | 394 / 474 / 474 |
| 60,000 x 82 | 359 / 264 | 266 / 215 | as every row | 971 / 951 / 951 |
| 300,000 x 27 | 264 / 203 | 149 / 120 | as every row | 817 / 874 / 874 |
| 300,000 x 82 | 941 / 737 | 674 / 522 | as every row | 2,246 / 2,186 / 2,186 |
| 1,000,000 x 27 | 690 / 529 | 330 / 264 | 234 / 162 | 2,146 / 2,281 / 1,433 |
| 1,000,000 x 82 | 2,404 / 1,962 | 1,310 / 1,110 | 792 / 677 | 5,063 / 5,531 / 2,970 |
| 2,400,000 x 27 | 1,221 / 1,110 | 542 | 182 / 169 | 4,637 / 5,190 / 2,070 |
| 2,400,000 x 82 | 4,928 | 2,297 | 696 / 697 | 11,685 / 12,864 / 4,078 |
| 6,860 x 287 (survey) | 405 / 316 | 318 / 235 | as every row | 1,872 / 1,870 / 1,870 |
| 4,775,651 x 18 (trade flows) | 911 | not run | 76 (78 s with `ectype profile`, reading and writing included) | 6,159 / - / 2,886 |

The public table of 4.8 million rows was converted to parquet first (see *Consequences*, "Reading") and timed once before and once at the default, on the merged engine. The largest table was timed once before and once after on every row: each of those runs takes 40 to 80 minutes on this machine, and a second run of each was stopped to keep the work within its time; the default fit of it was timed twice. The stage times of every run are in *Measurements*.

## Decision

### 1. Where the time goes
The time of a stage grows like `rows^a x columns^b`. The exponents below are least-squares fits on the logarithms of the times of *Measurements* (`a` over the four sizes at each width; `b` from 27 to 82 columns at each size, the range over the four sizes); "before" is the engine before this ADR, "after" the same fits after section 2, on every row:

| stage | `a` before | `a` after | `b` before | `b` after | share of the 2,400,000 x 82 fit before | what it does with the rows |
| --- | --- | --- | --- | --- | --- | --- |
| reading (parquet) | 0.3 to 0.8 | 0.2 to 0.8 | | | 0.0% | once |
| column types | 0.5 | 0.5 | 0.7 to 1.0 | 0.8 to 1.0 | 0.2% | samples 100,000 rows for most checks |
| coordinates | 0.8 to 0.9 | 0.8 | 0 | 0 | 0.8% | splits the points of one pair into cells |
| computed columns | 1.1 | 1.1 | 1.9 to 2.1 | 1.8 to 1.9 | 42% | every row, for every pair of a candidate column and a base |
| sums | 0.7 to 0.9 | 0.8 to 1.1 | 1.3 to 2.0 | 1.0 to 2.0 | 0.4% | searches on 1,000 rows, checks on every row |
| suggested constraints | 1.1 to 1.2 | 1.2 | 0.0 to 0.5 | 1.6 to 2.0 | 13% | every row, for every pair and triple screened (at most 5,000) |
| orderings | 1.0 to 1.1 | 1.1 | 2.6 to 2.9 | 2.5 to 3.0 | 5% | every row, for every pair of comparable columns |
| entity groups | 0.8 to 0.9 | 0.8 to 0.9 | 0.9 to 1.2 | 0.9 to 1.4 | 0.3% | screens 100,000 rows |
| marginals | 0.8 | 0.7 to 0.8 | 1.2 to 1.3 | 1.1 to 1.4 | 6% | every row of every column, a model selection on 80% |
| encoding | 1.1 | 1.1 | 1.4 to 1.5 | 1.3 to 1.5 | 19% | every row: category orders, rank moments, the latent scores |
| joint model (chain) | 0.1 | 0.1 to 0.2 | 1.3 to 1.5 | 1.3 to 1.4 | 6% | at most 100,000 rows and its work budget (ADR-0015) |
| model rows (calendars, time of day) | 0 | 0 | 1.3 to 1.7 | 1.1 to 1.5 | 0.1% | 20,000 rows drawn from the model |
| identifiers | 0.9 to 1.1 | 1.1 to 1.2 | 0 | 0 | 0.1% | every value (it must) |
| targets | 0.5 to 0.6 | 0.6 to 0.7 | 0.2 to 0.4 | 0.3 to 0.7 | 6% | every row once per target, resamples of 10,000 rows |
| associations | 0.2 to 0.4 | 1.0 | 1.2 to 1.9 | 0.8 to 1.0 | 0.2% | 20,000 rows, every pair |
| whole fit | 0.7 | 0.6 | 1.2 to 1.3 | 1.2 to 1.4 | | |

Read across: **every stage but the joint model, the model rows and the association screen grows about linearly in rows**, and most grow faster than linearly in columns because they look at pairs (or triples) of columns, each time over every row. At 2,400,000 x 82 the joint model, the one stage ADR-0015 limited, was 6% of the fit; computing columns, encoding and constraint screening were three quarters of it. Memory follows the rows too: the peak grows from 1.0 GB at 60,000 x 82 to 11.7 GB at 2,400,000 x 82 (*Measurements*), most of it in the encoding (one float per row and latent column, several copies) and in the per-row arrays of the structural stages.

### 2. What was wasteful, removed without changing a byte of output
Each change below makes the same computation with fewer passes over the data or without a Python loop over rows. None changes a byte of output (measured on one machine): on the eight fabricated tables and the survey table, the fingerprint (content hash, with the recorded configuration set aside where `row_limit=None` was passed to measure every row), its diagnostics and 20,000 rows generated from it with seed 1 are identical before and after (*Measurements*). Times are seconds of the stage on the 300,000 x 82 and 2,400,000 x 82 tables, before and after.

| stage | what was repeated | change | 300,000 x 82 | 2,400,000 x 82 |
| --- | --- | --- | --- | --- |
| computed columns (`profiling.functional`) | for every pair of a candidate column and a base, the base's key tables (distinct values of a weekday, a month, a residue) were rebuilt and a step function sorted the rows anew | the key tables of a base are built once for all candidates; a step function is counted from the base's sort order, made once, with a table of values by codes instead of a sort per pair (`_majority_sorted`, tested equal to the sort) | 222 → 92 | 2,088 → 662 |
| encoding (`models.encoding`) | category codes were mapped by a Python loop over rows; each categorical column's order ranked every numeric column again; the distinct latent intervals were found as unique rows of a two-column array | codes mapped by `replace_strict`; the ranks of a numeric column kept for every category order of the frame (when the category has no missing value, the rows ranked are the same); the distinct intervals found as complex numbers, which sort the same way | 110 → 46 | 946 → 275 |
| suggested constraints (`profiling.constraints`) | the scale of every column of a triple was a median over all rows, for every one of up to 5,000 triples; category codes by a Python loop over rows; an ordering made eight comparisons over all rows and three shuffles even when no direction could hold | scales computed once per column; codes by `replace_strict`; two comparisons give all four counts (`y > x` is `not x >= y` on finite values), and the shuffles are drawn only when a direction holds (they come from the pair's own random stream, so leaving them out changes no other draw) | 50 → 32 | 617 → 265 |
| targets (`fingerprint.targets`) | every target converted its columns again, on the table and on each of 10 resamples; Spearman ranked both columns again; each Pearson target cut its own 50 further resamples | a column of a frame is converted once for every metric and pair (`value_cache`, at most 256 MB, least recently used out; the arrays are read-only), the ranks of a complete column once per frame, and the further resamples once each for every Pearson target that needs them, in the order they are drawn | 71 → 48 | 306 → 223 |
| associations (`profiling.bivariate`) | the same screen of every pair on the same 20,000 rows ran twice, for the target pairs and for the diagnostics | computed once (`association_cache`) | 5.8 → 1.2 | 12 → 6.4 |
| orderings (`profiling.structure`) | the observed values of a column were sorted again for every candidate it was the upper side of | sorted once | 30 → 27 | 260 → 229 |

Not changed, and why: the marginals' model selection (a parametric fit of each candidate family on 80% of the rows, scored on the rest) is a statistic of every row, and so are the screens of computed columns, constraints and orderings: doing any of them on fewer rows changes what is stored, which is what the row limit of section 3 does, openly. The joint model's tree growing (`models.chain._grow`) sorts the rows of the nodes for every predictor at every level and is 80 to 90% of the chain's time; it is described under *Consequences*, not rewritten here.

**Threads.** The engine's rule is that the same data, settings and seed give the same fingerprint whatever the number of threads. Polars and NumPy already use the threads they are given inside a call, and nothing in the engine combines results across threads; the changes above stay single-threaded in Python and keep every floating-point sum in its order, so they keep the rule without a new argument. Running independent predictors of a tree, or independent pairs of a screen, in threads and combining their results in a fixed order would keep it too; it was not done here (*Consequences*).

*Note, 2026-12-01 (0.3.2).* Measured since: a fit can depend on the number of threads on some
tables, each fit repeating exactly at its own count on one machine (the guide, [Concepts](../guide/03-concepts.md#the-reproducibility-contract),
"Fitting a table twice"). The rule above is an aim that is not met on those tables.
The same holds for the machine: on macOS (arm64) the fit of one table (the golden test's)
stored one integer other than on the recording machine (Windows, x86-64) and on hosted Windows
and Linux machines, the position of one split of the default joint model's tree (see the note
in section 6).

### 3. The budget: a row limit, set by `effort`
A fit learns its statistics from at most `row_limit` rows (`ectype.budget.ROW_LIMITS`):

| `effort` | row limit | joint model |
| --- | --- | --- |
| `"fast"` | 200,000 | Gaussian copula |
| `"balanced"` (default) | 500,000 | chain copula within its work budget (ADR-0015) |
| `"best"` | none: every row | chain copula in full |

`Profiler(row_limit=n)` sets it yourself and `row_limit=None` uses every row; an explicit value wins over the level's. A temporal fit (`temporal=`) has no row limit: a series cannot be thinned row by row.

**What still sees every row.** Five things are learned before the sample is drawn, from the whole table, because a sample would get them wrong or make them unsafe:

- **column types** (`profile_structure`): a column that is unique on a sample may repeat in the table, and its range and null share are stored;
- **pseudonym tokens** (ADR-0010): the same source label must get the same token everywhere;
- **reference keys** (ADR-0013): a key becomes the number of rows that share it, and a sample would thin every group;
- **identifiers** (ADR-0019): a regenerated identifier must not equal any source value, so the formats, the start of a sequence and the permutation check see every value;
- **constants**.

These stages are linear in rows and fast (section 1). Every other statistic is learned from the sample: coordinate cells, computed columns, sums, calendars, time of day, suggested constraints, orderings, entity groups, marginals, the encoding, the joint model and the targets (whose recorded `n` is the sample's).

**Which rows.** A simple random sample of `row_limit` rows, without replacement, in a random order that depends on the rows' values and the seed only (`budget.sample_rows`). Every row gets a key: a seeded hash of its values (`polars.DataFrame.hash_rows`, key from the fit seed's stream `("budget", "rows")`) combined, by a second seeded hash, with its occurrence number among the rows with the same values (0 for the first copy of a value, 1 for the next, ...). The rows with the `row_limit` smallest keys are kept, in the order of their keys. The set of (values, occurrence) pairs is the same however the rows are ordered, so neither the choice nor the order depends on the order of the rows, on the number of threads or on the machine: the same table, settings and seed give the same sample, and on one machine with its libraries the same fingerprint (see the note in section 6) (`tests/unit/test_fit_budget.py` fits a table with repeated rows and the same table shuffled, and with 1 and 4 threads, and compares content hashes). Which copy of a repeated row is "the j-th" makes no difference: they are equal. Each copy gets its own key, so a value held by 30% of the rows is about 30% of the sample. (A first version keyed on the hash of the values alone: all copies of a repeated row were then kept or left out together, and the sample was one of distinct rows. On a table of two categorical columns with 100 combinations it held every copy of 10 to 12 combinations and none of the others, and a record that is 30% of a table was absent from all three seeds tried. Tested both ways, *Measurements*.) Two different keys collide with a chance of about `n² / 2⁶⁵` for `n` rows (one fit in six million at 2,400,000 rows); only then can the order of the table show through. Key order is a random order, so nothing downstream sees a sorted table.

**What is recorded.** A fit that applies the limit writes `manifest.diagnostics["budget"]`: the effort, the limit, the rows of the table and the rows used, how they were chosen, and `notes`, one sentence per limit applied:

```text
fitted on 500,000 of the 2,400,000 rows (the row limit of effort='balanced'): a simple random sample, chosen by a seeded hash of each row's values and its occurrence among equal rows. Column types, reference keys, pseudonyms, identifiers and constants are learned from every row; every other statistic from the sample. effort='best' or row_limit=None uses every row (ADR-0024)
```

`ectype profile` prints each note in a `budget:` line of its summary and `ectype inspect` shows them. `dataset.source_records` stays the table's row count. A fit within the limit writes nothing, so a user can tell from the fingerprint alone whether any limit applied: the key is there exactly when one did. The chain copula's own limits (ADR-0015) are recorded where they were, in `diagnostics["joint"]["limits"]`.

**Why rows, and why these numbers.** The stages left after section 2 grow with rows times columns, so a cap on rows is the one lever that bounds all of them at once, and it is the lever ADR-0015 already pulls for the joint model (100,000 rows). What a sample of 500,000 rows costs in precision is far below what is stored: a share estimated from 500,000 rows has a standard error under 0.0008, while the tolerances of the stored targets come from resamples of 10,000 rows and are about ten times wider. What it does change is measured in *Measurements*, "What the limit changes". The numbers are a judgement of time against data: at 500,000 rows an 82-column table fits in about 700 s (12 minutes) on the reference machine, and in about a third of that at 200,000 rows with `fast`, which also fits the Gaussian copula instead of the chain (by the estimate; `fast` was not timed on these tables); a user who wants every row says `effort="best"`.

**No limit on columns.** The stages that grow faster than linearly in columns already have caps: the chain's work budget (ADR-0015), 200 target pairs (`max_pairs`), 5,000 constraint candidates, 4,000 base and column pairs for computed columns. What is left grows with the square of the columns (section 1) and is part of the promise below; this ADR does not cap it further.

### 4. What a default fit promises
On the reference machine, a default fit (`effort="balanced"`) of a table of `n` rows and `d` columns takes, reading the file not included, about

```text
seconds ≈ 1e-7 · n · d  +  1.2e-5 · m · d  +  2.4e-3 · d · (d − 1) / 2  +  chain
chain   ≈ 2e-7 · (the chain's passes, at most its budget of 1e9)  +  0.2 · latent columns
```

with `m = min(n, 500,000)`: the rows read in full cost little, the statistics learned from the sample grow with `m · d`, the comparisons between columns with `d²`, and the chain copula is bounded by its work budget (about 100 to 300 s). `ectype.budget.estimate_seconds(n, d, effort)` computes it. Measured against the estimate:

| table | estimate s (default) | measured s (default) | estimate s (every row) | measured s (every row) |
| --- | --- | --- | --- | --- |
| 60,000 x 27 | 53 | 64 / 51 | 53 | 64 / 51 |
| 60,000 x 82 | 287 | 266 / 215 | 287 | 266 / 215 |
| 300,000 x 27 | 148 | 149 / 120 | 148 | 149 / 120 |
| 300,000 x 82 | 525 | 674 / 522 | 525 | 674 / 522 |
| 1,000,000 x 27 | 215 | 234 / 162 | 377 | 330 / 264 |
| 1,000,000 x 82 | 727 | 792 / 677 | 1,219 | 1,310 / 1,110 |
| 2,400,000 x 27 | 219 | 182 / 169 | 834 | 542 |
| 2,400,000 x 82 | 739 | 696 / 697 | 2,608 | 2,297 |
| 6,860 x 287 (survey) | 389 | 318 / 235 | 389 | 318 / 235 |

In words: **on the reference machine a default fit of a table of up to about 80 columns takes at most about 12 minutes, however many rows it has**, plus the time to read it; a table of 25 to 30 columns about 3 to 4 minutes; more columns cost roughly with their square (the 287-column survey table takes 4 to 5 minutes at 6,860 rows). The estimate was within a factor of 1.7 of every measured fit here.

`effort` moves the row limit (200,000 for `fast`, none for `best`) and the joint model (the Gaussian copula takes seconds where the chain takes minutes; `best` lifts the chain's work budget). Other machines are slower or faster by a factor the estimate does not know; it is for telling a user what to expect, never for deciding anything (section 6).

### 5. Telling the user
- **The estimate, up front, and the step.** `Profiler(progress=callback)` calls `callback` with an `ectype.budget.FitProgress` at the start of every step: `stage` (`"reading the table"`, `"column types"`, `"sampling rows"`, `"structure"`, `"marginals"`, `"encoding"`, `"joint model"`, `"calendars and time of day"`, `"targets"`, `"done"`), `index` and `stages`, `elapsed`, `estimate` (0 until the size of the table is known), `rows`, `columns` and `fit_rows`. The callback cannot change the fit: nothing it returns is read, and the fingerprint is the same with or without it (tested).
- **`ectype profile`** prints the estimate and one line per step on standard error, only when the estimate is above 10 seconds, and only when standard error is a terminal or `--progress` is given (`--no-progress` turns it off on a terminal). An input file of 200 MB or more is announced while it is read. Standard output is what it was, and the exit codes are those of [the CLI reference](../guide/14-cli-reference.md): a script that redirects standard error sees no change. When a limit applied, the summary on standard output has a `budget:` line.

```text
$ ectype profile trade.parquet -o trade.dfp --name trade --progress
ectype: fitting 4,775,651 rows x 18 columns, statistics from 500,000 rows; expected to take about 2 min 19 s (estimate for the reference machine, ADR-0024)
ectype: [0:00] column types
ectype: [0:03] sampling rows
ectype: [0:03] structure
ectype: [0:16] marginals
ectype: [0:24] encoding
ectype: [0:43] joint model
ectype: [1:05] targets
ectype: fitted in 1 min 18 s
wrote trade.dfp
  4775651 rows x 18 columns, policy=standard, targets=142 calibration + 231 sealed
  joint model: chain_copula (effort="balanced", the default); to keep the fit within its work budget, 100000 of 500000 rows were used (effort="best" fits in full)
  budget: fitted on 500,000 of the 4,775,651 rows (the row limit of effort='balanced'): a simple random sample, chosen by a seeded hash of each row's values and its occurrence among equal rows. Column types, reference keys, pseudonyms, identifiers and constants are learned from every row; every other statistic from the sample. effort='best' or row_limit=None uses every row (ADR-0024)
  ...
```

### 6. Reproducibility
Every limit is decided from counts: the rows and columns of the table and the effort level (the chain's work budget counts passes, ADR-0015). No decision depends on seconds, on the machine, on its load or on the number of threads, so the same data, settings and seed give the same fingerprint everywhere. The estimate and the progress lines are computed from the same counts and the clock, and nothing in the fit reads them. The speedups of section 2 are single-threaded like the code they replace; none of them changes the order of a floating-point sum.

*Note, 2026-12-01 (0.3.2).* "The same fingerprint everywhere" holds for the limits of this
section, which are decided from counts; the fitted content holds on one machine with its
libraries. Measured since: on macOS (arm64) the fit of the golden test's table stored the
position of one split of the default joint model's tree as bin 130, where the recording machine
(Windows, x86-64) and hosted Windows and Linux machines store 129; no fitted number, model
family or column type differed. The chain copula numbers a column's bins from edges that differ
in their last bits between machines (the guide, [Concepts](../guide/03-concepts.md#the-reproducibility-contract),
"Fitting a table twice").

## Measurements
### Identical output
For every table below, the fingerprint fitted after section 2 on every row was compared with the one fitted before: the manifest (with `provenance.config` and its hash set aside, since the "after" fits record `row_limit=None`), every live array, the calibration targets and the sealed bytes, by one hash; the diagnostics as JSON; and 20,000 rows generated with seed 1, as CSV bytes.

| table | fingerprint | diagnostics | generated rows |
| --- | --- | --- | --- |
| 60,000 x 27, 60,000 x 82, 300,000 x 27, 300,000 x 82, 1,000,000 x 27, 1,000,000 x 82, 2,400,000 x 27, 2,400,000 x 82, 6,860 x 287 | identical | identical | identical |

After the speedups were merged with the other work of the release, four of the tables (60,000 x 27, 60,000 x 82, 300,000 x 27 and the survey table) were fitted again with the merged engine and with the release branch without this ADR, at default settings (2 threads): the content hashes, the diagnostics and the generated rows are identical, and the fits took 22 to 26% less time (85 → 67 s, 319 → 269 s, 219 → 167 s, 294 → 217 s).

### What the limit changes
Each table above 500,000 rows was fitted at the default and with `row_limit=None`, and the two fingerprints compared. *Stored targets*: for every target both hold, the distance between their values by the target's own metric, as a share of the full fit's tolerance. *Generated data*: 50,000 rows generated from each, validated against the full fit's targets.

| table | targets in both | only in one (each side) | distance / tolerance: median, 95%, largest | targets moved by more than their tolerance | generated from the full fit: calibration, sealed passed | generated from the limited fit |
| --- | --- | --- | --- | --- | --- | --- |
| 1,000,000 x 27 | 576 | 158 / 148 | 0.012, 0.34, 1.22 | 2 (Kendall) | 296/296, 437/438 | 296/296, 436/438 |
| 1,000,000 x 82 | 833 | 297 / 302 | 0.015, 0.28, 1.17 | 1 (Kendall) | 503/503, 625/627 | 503/503, 625/627 |
| 2,400,000 x 27 | 591 | 130 / 139 | 0.015, 0.29, 0.92 | 0 | 288/295, 413/426 | 295/295, 420/426 |
| 2,400,000 x 82 | 842 | 278 / 303 | 0.017, 0.27, 0.98 | 0 | 488/498, 611/622 | 495/498, 613/622 |

- **A stored value moves by about a fiftieth of its tolerance** (the median), and the largest moves are Kendall's tau, which every fit measures on 2,000 rows drawn by position, so a different set of rows draws different pairs. That is what a sample of 500,000 rows does to statistics stored at six significant digits: they change in the third or fourth digit.
- **A fifth of the pair targets differ** between the two fits: half of the 200 target pairs are drawn at random among the weak associations, and the screen that ranks them sees different rows.
- **The generated data is as good either way**: rows generated from the limited fingerprint pass as many of the full fit's targets as rows from the full fingerprint, within a few targets in either direction.

### Repeated rows
The fabricated tables above have a unique identifier, so none of their rows repeat. A table that repeats them: 2,400,000 rows of 8 categorical columns of 2 to 12 values, a small count and a flag, in which 30% of the rows are one default-filled record and 304,000 rows are distinct (`benchmarks/fit_stages.py make --width repeated`). The default fit (500,000 rows) took 21 s, the fit on every row 73 s (2 threads). Against the fit on every row, all 132 targets are in both, the median distance is 0.011 of the tolerance and the largest 0.20; rows generated from either pass all 47 calibration and 85 sealed targets of the full fit. The largest difference between a top-5 category share stored by the limited fit and the share in the whole table is 0.0017 (the default record's values included). With the sample keyed on values alone the default record would have been all of the sample or none of it.

The trade-flow table has no repeated rows (4,775,651 distinct); its limited fit stores the top-5 shares of each of its 11 categorical columns within 0.0008 of the whole table's (for example `SUPPL_UNIT` 0.7232 → 0.7233, `TRADE_TYPE` 0.5853 → 0.5850).

On tables without repeated rows the first version's sample was already a simple random sample, so the measurements above, made with it, stand for the sample now used.

### Stage times
Every run, in seconds, `a / b` in the order they were run (the "before" fits of the smaller tables were run three times). The groups are those of `benchmarks/fit_stages.py`; "joint" is the whole chain fit, "model rows" the rows drawn for calendars and time of day, "assemble" the specs and the fingerprint, "other" the part of the fit outside every wrapped function (in the default fits, mostly drawing the sample).

#### 60,000 x 27

| stage | before | after (default = every row) |
|---|---|---|
| types | 0.7 / 0.5 / 0.5 | 0.5 / 0.4 |
| coordinates | 2.6 / 2.0 / 1.8 | 3.1 / 2.1 |
| functions | 4.2 / 4.2 / 3.4 | 1.5 / 1.5 |
| constraints | 6.0 / 6.8 / 5.0 | 0.5 / 0.4 |
| marginals | 4.3 / 5.1 / 3.7 | 4.7 / 4.1 |
| encoding | 3.4 / 4.1 / 3.0 | 1.4 / 1.1 |
| joint | 38 / 42 / 31 | 40 / 31 |
| model rows | 0.9 / 1.4 / 0.9 | 1.3 / 0.8 |
| targets | 27 / 33 / 25 | 11 / 9 |
| associations | 0.6 / 0.7 / 0.6 | 0.1 / 0.0 |
| **fit s** | 88 / 100 / 75 | 64 / 51 |
| peak MB | 392 / 394 / 385 | 474 / 465 |

#### 60,000 x 82

| stage | before | after (default = every row) |
|---|---|---|
| types | 1.7 / 1.7 / 1.0 | 1.4 / 1.0 |
| coordinates | 2.1 / 3.2 / 1.8 | 2.8 / 1.8 |
| functions | 31 / 36 / 27 | 13 / 10 |
| sums | 1.9 / 1.4 / 1.3 | 1.2 / 1.0 |
| constraints | 7.1 / 7.8 / 6.4 | 4.1 / 3.6 |
| orderings | 4.3 / 4.3 / 3.0 | 3.7 / 3.3 |
| entities | 0.8 / 0.9 / 0.9 | 0.8 / 0.7 |
| marginals | 17 / 17 / 14 | 16 / 14 |
| encoding | 19 / 19 / 16 | 6.6 / 5.0 |
| joint | 195 / 216 / 151 | 190 / 151 |
| model rows | 4.4 / 4.1 / 3.1 | 3.7 / 3.2 |
| targets | 44 / 45 / 35 | 25 / 21 |
| associations | 5.5 / 5.7 / 4.7 | 0.2 / 0.2 |
| assemble | 0.7 / 0.7 / 0.5 | 0.6 / 0.7 |
| **fit s** | 331 / 359 / 264 | 266 / 215 |
| peak MB | 970 / 971 / 960 | 951 / 934 |

#### 300,000 x 27

| stage | before | after (default = every row) |
|---|---|---|
| types | 1.0 / 1.1 / 1.2 | 1.0 / 0.9 |
| coordinates | 10.0 / 10.3 / 8.3 | 10.0 / 8.9 |
| functions | 26 / 30 / 20 | 12 / 8 |
| sums | 0.9 / 0.8 / 0.5 | 0.6 / 0.8 |
| constraints | 48 / 52 / 39 | 3.4 / 2.5 |
| orderings | 1.0 / 1.9 / 1.3 | 1.0 / 0.9 |
| entities | 0.8 / 0.9 / 0.9 | 0.7 / 0.9 |
| marginals | 15 / 16 / 12 | 13 / 13 |
| encoding | 21 / 24 / 18 | 8.3 / 7.0 |
| joint | 70 / 73 / 56 | 74 / 56 |
| model rows | 0.7 / 0.7 / 0.6 | 0.8 / 0.6 |
| identifiers | 0.6 / 0.6 / 0.5 | 0.9 / 0.5 |
| targets | 51 / 52 / 43 | 23 / 19 |
| associations | 0.8 / 0.9 / 1.0 | 0.4 / 0.3 |
| **fit s** | 247 / 264 / 203 | 149 / 120 |
| peak MB | 817 / 817 / 809 | 858 / 874 |

#### 300,000 x 82

| stage | before | after (default = every row) |
|---|---|---|
| types | 2.5 / 3.1 / 2.5 | 2.9 / 2.6 |
| coordinates | 9.7 / 9.8 / 8.3 | 9.3 / 8.3 |
| functions | 222 / 225 / 181 | 92 / 71 |
| sums | 3.7 / 4.2 / 3.3 | 3.7 / 3.0 |
| cal/tod detect | 0.6 / 0.8 / 0.7 | 0.7 / 0.5 |
| constraints | 50 / 54 / 37 | 32 / 21 |
| orderings | 30 / 27 / 23 | 27 / 21 |
| entities | 2.8 / 2.7 / 2.5 | 3.4 / 2.7 |
| marginals | 59 / 57 / 50 | 63 / 50 |
| encoding | 110 / 112 / 97 | 46 / 35 |
| joint | 320 / 356 / 264 | 343 / 265 |
| model rows | 4.1 / 3.9 / 3.7 | 4.2 / 3.6 |
| identifiers | 0.7 / 0.7 / 0.5 | 0.6 / 0.5 |
| targets | 71 / 80 / 60 | 48 / 40 |
| associations | 5.8 / 6.4 / 5.4 | 1.2 / 0.8 |
| assemble | 0.8 / 0.7 / 0.8 | 0.8 / 0.6 |
| **fit s** | 889 / 941 / 737 | 674 / 522 |
| peak MB | 2233 / 2246 / 2191 | 2186 / 2140 |

#### 1,000,000 x 27

| stage | before | after, every row | after, default |
|---|---|---|---|
| types | 1.7 / 2.6 / 1.5 | 2.0 / 1.4 | 2.6 / 1.5 |
| coordinates | 39 / 40 / 35 | 39 / 35 | 20 / 17 |
| functions | 98 / 96 / 84 | 40 / 30 | 25 / 16 |
| sums | 2.6 / 2.2 / 2.0 | 3.4 / 2.3 | 1.4 / 1.3 |
| cal/tod detect | 1.0 / 1.0 / 1.5 | 1.2 / 0.9 | 1.1 / 0.5 |
| constraints | 153 / 192 / 135 | 19 / 12 | 9.9 / 5.0 |
| orderings | 3.9 / 5.4 / 4.0 | 4.7 / 3.9 | 2.6 / 1.4 |
| entities | 2.7 / 2.4 / 2.0 | 2.7 / 2.0 | 2.0 / 1.1 |
| marginals | 34 / 41 / 31 | 34 / 32 | 23 / 19 |
| encoding | 74 / 91 / 68 | 29 / 27 | 18 / 12 |
| joint | 67 / 81 / 58 | 75 / 61 | 86 / 57 |
| model rows | 0.8 / 1.1 / 0.8 | 1.0 / 0.7 | 0.8 / 0.8 |
| identifiers | 3.4 / 2.8 / 1.9 | 3.3 / 2.6 | 3.5 / 1.8 |
| targets | 121 / 131 / 103 | 74 / 53 | 36 / 26 |
| associations | 1.6 / 1.5 / 1.4 | 1.1 / 0.8 | 0.7 / 0.4 |
| assemble | 0.3 / 0.3 / 0.2 | 0.3 / 0.3 | 0.6 / 0.4 |
| **fit s** | 603 / 690 / 529 | 330 / 264 | 234 / 162 |
| peak MB | 2146 / 2127 / 2083 | 2254 / 2281 | 1433 / 1412 |

#### 1,000,000 x 82

| stage | before | after, every row | after, default |
|---|---|---|---|
| types | 5.7 / 4.3 | 4.8 / 4.1 | 5.4 / 4.2 |
| coordinates | 42 / 36 | 38 / 35 | 19 / 17 |
| functions | 980 / 699 | 300 / 243 | 140 / 116 |
| sums | 10.6 / 8.7 | 11 / 10 | 5.3 / 4.8 |
| cal/tod detect | 2.0 / 1.5 | 1.9 / 1.6 | 1.0 / 0.8 |
| constraints | 219 / 166 | 115 / 89 | 48 / 35 |
| orderings | 107 / 92 | 99 / 87 | 42 / 38 |
| entities | 7.3 / 7.0 | 7.0 / 6.2 | 4.4 / 3.9 |
| marginals | 152 / 137 | 149 / 132 | 81 / 72 |
| encoding | 403 / 363 | 137 / 117 | 69 / 57 |
| joint | 309 / 299 | 330 / 279 | 308 / 267 |
| model rows | 3.9 / 4.1 | 3.9 / 3.9 | 4.2 / 3.8 |
| identifiers | 3.0 / 2.1 | 3.2 / 2.5 | 2.9 / 2.3 |
| targets | 154 / 138 | 108 / 98 | 60 / 55 |
| associations | 8.3 / 7.8 | 2.8 / 2.9 | 1.3 / 1.4 |
| assemble | 1.0 / 0.8 | 0.9 / 1.1 | 1.4 / 1.3 |
| write | 0.6 / 0.4 | 0.5 / 0.6 | 0.3 / 0.4 |
| **fit s** | 2404 / 1962 | 1310 / 1110 | 792 / 677 |
| peak MB | 5063 / 4968 | 5531 / 5503 | 2937 / 2970 |

#### 2,400,000 x 27

| stage | before | after, every row | after, default |
|---|---|---|---|
| types | 3.7 / 3.1 | 3.6 | 3.5 / 3.5 |
| coordinates | 41 / 39 | 41 | 18 / 17 |
| functions | 242 / 204 | 85 | 18 / 15 |
| sums | 5.1 / 4.6 | 5.3 | 1.1 / 0.8 |
| cal/tod detect | 2.8 / 2.2 | 2.3 | 1.0 / 0.6 |
| constraints | 367 / 329 | 41 | 5.5 / 5.0 |
| orderings | 11 / 9 | 9.7 | 1.7 / 1.6 |
| entities | 5.8 / 5.2 | 5.4 | 1.1 / 1.6 |
| marginals | 71 / 63 | 67 | 23 / 20 |
| encoding | 177 / 168 | 68 | 14 / 12 |
| joint | 60 / 57 | 65 | 61 / 56 |
| model rows | 0.6 / 0.7 | 0.8 | 0.7 / 0.8 |
| identifiers | 5.7 / 5.6 | 6.0 | 5.7 / 5.5 |
| targets | 224 / 216 | 140 | 28 / 28 |
| associations | 3.3 / 3.0 | 2.4 | 0.4 / 0.5 |
| assemble | 0.5 / 0.5 | 0.5 | 0.5 / 0.4 |
| **fit s** | 1221 / 1110 | 542 | 182 / 169 |
| peak MB | 4637 / 4608 | 5190 | 2070 / 2060 |

#### 2,400,000 x 82

| stage | before | after, every row | after, default |
|---|---|---|---|
| read | 0.5 | 0.5 | 0.4 / 0.4 |
| types | 8.1 | 9.1 | 7.5 / 7.9 |
| coordinates | 41 | 41 | 17 / 17 |
| functions | 2088 | 662 | 121 / 119 |
| sums | 22 | 21 | 4.6 / 4.7 |
| cal/tod detect | 4.3 | 3.7 | 0.9 / 0.9 |
| constraints | 617 | 265 | 36 / 37 |
| orderings | 260 | 229 | 37 / 37 |
| entities | 15 | 15 | 4.0 / 3.3 |
| marginals | 292 | 271 | 76 / 76 |
| encoding | 946 | 275 | 57 / 56 |
| joint | 305 | 268 | 269 / 272 |
| model rows | 4.2 | 3.9 | 3.9 / 3.7 |
| identifiers | 5.9 | 5.6 | 5.5 / 5.7 |
| targets | 306 | 223 | 56 / 57 |
| associations | 12 | 6.4 | 1.3 / 1.5 |
| assemble | 1.4 | 1.5 | 1.4 / 1.7 |
| write | 0.7 | 0.6 | 0.3 / 0.3 |
| **fit s** | 4928 | 2297 | 696 / 697 |
| peak MB | 11685 | 12864 | 4078 / 4037 |

#### 6,860 x 287 (survey)

| stage | before | after (default = every row) |
|---|---|---|
| types | 0.4 / 0.4 / 0.5 | 0.5 / 0.3 |
| functions | 30 / 32 / 26 | 16 / 12 |
| sums | 18 / 21 / 16 | 19 / 16 |
| constraints | 15 / 21 / 14 | 22 / 14 |
| orderings | 0.6 / 0.4 / 0.4 | 0.6 / 0.3 |
| marginals | 11 / 13 / 10 | 12 / 10 |
| encoding | 5.4 / 6.9 / 4.9 | 4.0 / 3.7 |
| joint | 146 / 161 / 126 | 178 / 125 |
| model rows | 3.0 / 3.0 / 2.3 | 2.8 / 2.9 |
| targets | 99 / 113 / 88 | 68 / 54 |
| associations | 33 / 38 / 31 | 0.3 / 0.4 |
| assemble | 1.0 / 1.2 / 0.7 | 1.2 / 1.0 |
| write | 0.5 / 0.5 / 0.5 | 0.5 / 0.6 |
| **fit s** | 358 / 405 / 316 | 318 / 235 |
| peak MB | 1871 / 1872 / 1870 | 1870 / 1867 |

#### 4,775,651 x 18 (trade flows)

| stage | before | after, default |
|---|---|---|
| types | 2.4 | 3.0 |
| computed columns | 170 | 5.4 |
| sums | 3.3 | 0.3 |
| suggested constraints | 64 | 0.9 |
| orderings | 19 | 1.9 |
| entity groups | 23 | 2.6 |
| marginals | 60 | 8.1 |
| encoding | 335 | 17 |
| joint | 21 | 20 |
| targets | 207 | 12 |
| **fit s** | 911 | 76 |
| peak MB | 6,159 | 2,886 |

## Consequences
**For users.**

- Default fits are faster with the same output: 23 to 53% less time on the tables measured, the larger the table the more (*Measurements*). Fingerprints and generated rows of every fit are what they were, byte for byte on the same machine, unless a row limit applies.
- A default fit of a table of more than 500,000 rows learns its statistics from 500,000 of them, and says so (`manifest.diagnostics["budget"]`, a `budget:` line in `ectype profile` and `ectype inspect`). Its fingerprint differs from a fit on every row by what the sample changes (*Measurements*, "What the limit changes"). `effort="best"` or `row_limit=None` gives the earlier behaviour; `effort="fast"` lowers the limit to 200,000.
- `ectype profile` shows the expected time and the step on standard error when the fit is long and standard error is a terminal; `--progress` and `--no-progress` force it. `Profiler(progress=...)` gives the same steps in Python, `ectype.budget.estimate_seconds` the estimate.
- New: `Profiler(row_limit=..., progress=...)`, `ectype.budget` (`ROW_LIMITS`, `plan`, `sample_rows`, `estimate_seconds`, `FitProgress`), `ectype profile --progress/--no-progress`, `benchmarks/fit_stages.py`.

**Format.** None. `manifest.diagnostics["budget"]` is an optional key of the free-form `diagnostics` section, written only when a limit applies; `provenance.config["row_limit"]` only when the option is given. Engines that do not know them read and generate such fingerprints as any other.

**Not done, or uncertain.**

- **The chain's tree growing** (`models.chain._grow`) is now the largest stage of a default fit of a wide table at the limit: the joint model is 269 s of the 696 s at 2,400,000 x 82, and growing trees is most of it. Every level of every tree makes a stable sort of the node's rows for every predictor (`np.argsort(key, kind="stable")`, `O(m log m)`), then reads cumulative class counts off the sorted runs. Two changes would cut it without touching the model: counting instead of sorting (the bins of a predictor are at most 128 plus a few, so a `bincount` over `(node, bin, class)` followed by a cumulative sum along the bins gives the same candidate splits in `O(m)`; the counts are integers, so the class part is exact, while the weighted sums of the score would be added in a different order and could change a split that is tied to the last bit, so the score part needs care to stay byte-identical), and the predictors of one level in threads (each predictor's best split is independent of the others; combining them in predictor order keeps the result independent of the thread count). Neither was done here: the chain's conditional fitting is being changed by another piece of work, and a change there should come with its own measurements.
- **The chain's work budget is overrun on every wide table here, and that is older than this ADR.** The work budget (ADR-0015) is 1e9 passes of tree growing; the fit counts its passes correctly. On every fabricated table of 82 columns (92 latent columns) with 100,000 rows fitted, before this ADR and after it alike, the chain made 1.69e9 to 1.73e9 passes, with 75 of the 92 columns at the floor of 16 predictors (at 60,000 rows: 1.0e9, on budget; the 287-column survey table: 0.87e9 plus 0.14e9 of screening). The cause is the floor, not the count: the trees search about 18 levels (1.70e9 passes over 9.6e7 predictor-rows per level at 16 predictors) where `plan_work` assumes 6 (`WORK_LEVELS`) when it decides, before the fit, whether to fit fewer rows. At 6 levels the 92 columns fit in 0.60e9 passes with 16 predictors each, so `plan_work` keeps 100,000 rows; once the fit has seen its trees' depth it can lower the predictors only to the floor of 16, which at 18 levels needs 1.76e9. ADR-0015 states this case ("columns that cannot be afforded even at 16 predictors each end above the budget"), but `effort="balanced"` is documented as "the chain copula within its work budget", and on these tables the budget buys about 70% more tree growing than it says (about 100 s of the 270 s of the chain at 2,400,000 x 82). Two ways to close it, both changes of output for wide tables and both for the work on the chain: decide the rows from a deeper guess of the levels (at 18 levels 16 predictors fit in 1e9 passes on about 56,000 rows), or let the floor give way to the budget. Not changed here.
- **Memory.** The row limit bounds memory as it bounds time (4.1 GB at 2,400,000 x 82, against 11.7 GB before). On every row, the speedups add up to about 1.2 GB at that size (the rank and sort order of every numeric base, kept while computed columns are screened, and the 256 MB conversion cache of the targets). Reading the table itself (the user's frame stays in memory) is not limited.
- **The estimate** is a fit to this machine's measurements, with other jobs running; it is within about a factor of two of the measured fits here, and says nothing about another machine. A table whose structure differs much from the fabricated ones (many date columns, many high-cardinality text columns) can take longer.
- **What the sample cannot see.** A category held by a few rows of a large table is held by fewer of the sample, so more categories are pooled into `__other__` (or regenerated as stand-ins) than a fit on every row pools; a relationship that a handful of rows break is judged on the rows of the sample. The column types and identifiers see every row, so a key that repeats once in two million rows is still not taken for a unique identifier.
- **Reading.** The time to read a file is not in the estimate and not limited. The 4.8-million-row public table could not be read by `read_table` with its default CSV schema inference at all: a product-section column is numeric in the rows polars reads to infer the schema and holds `XX` further down, and polars stops with a parse error. `ectype profile` exited 3 on it. It was converted to parquet with full-file inference for the measurements. `read_table` now reads such a column again as text (or, for whole numbers that later have decimals, as floats) and names it in one warning; on this file two code columns are read as text and the two amounts as floats, and the file is read in 1.3 s with 2 threads.
- **Thread counts.** The fits were given 6 threads. The engine's results do not depend on that number (tested for the sample), but its times do, and were not measured at other counts. *Note, 2026-12-01 (0.3.2):* measured since, a fit can depend on the number of threads on some tables, each fit repeating exactly at its own count on one machine (see the guide's reproducibility contract, "Fitting a table twice"); "do not depend" is an aim that is not met on those tables.
