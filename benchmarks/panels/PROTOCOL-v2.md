# Panel benchmark protocol (version 2, frozen 2026-11-28)

**What version 2 is.** Version 2 is version 1 (`PROTOCOL.md`, frozen 2026-11-28, SHA-256
`814933415e51caeddd0d3e92f8df22726724e11dce31c9962449d542dfb2f7c6`) with three added
measures and nothing else changed (ADR-0030, section 16, points 1 and 2). The added measures
are trajectory exposure, n-gram exposure and the total per period (section 5.6). Version 1's
text is carried over below without change wherever it applies. Each place where version 2
adds to it is marked **Version 2 adds**, and the added text stands apart from version 1's.
`PROTOCOL.md` itself is never edited.

**Order (ADR-0030, section 16, point 1).** Version 2 is frozen before the first number of the
grid-then-fill model on any development panel, the two tuning panels included. The whole 0.2
baseline is rerun under it, and every version-1 score of that rerun must equal the recorded
baseline (section 10). It was frozen on 2026-11-28, after that check had passed on the
draft's definitions and before any number of the grid-then-fill model on a development panel
existed. The decisions taken at the freeze are in section 13.

Version 1's opening text, carried over unchanged:

> This protocol fixes how Ectype is measured on panels: tables with one row per entity and
> period. It was written and committed before the first baseline run. Its SHA-256 is recorded
> in every result line (`hashes`) and in `BASELINE-0.2.md`. If it changes after a baseline run
> has started, the change is stated and every run is repeated.
>
> The code that implements it: `bench_tables.py` (preparation, sample, split),
> `bench_measures.py` (measures), `bench_run.py` (methods and the run), with the hashes of all
> three recorded next to the protocol's in every result line. `measure.py` (entity features for
> the membership measure) and `benchmarks/compete/harness/metrics.py` (the current row
> classifier and the row membership attack) are used as they are.

**Version 2 adds.** The added measures are in `bench_measures_v2.py`. Its hash is recorded
next to the others in every result line (`hashes`). `bench_tables.py` and
`bench_measures.py` are unchanged from version 1. `bench_run.py` changes only by additions:
it computes the added measures after every version-1 measure of a line, stores them under
`v2`, and stores an error of theirs under `v2_error` without changing anything else in the
line. A version-2 error never makes a method `failed`. Every result line also records the
engine it ran: `engine_src_hash`, the content hash of the imported engine's source files
(the function `ectype_src_hash` of the head-to-head harness), `engine_path`, and
`engine_source`, the tag or commit the run was told. The version string alone does not
identify an engine (section 10). This file's name is in `HASHED` in `bench_run.py`, so
its hash is recorded in every result line the way version 1's is.

## 1. Data

*Version 1's text, unchanged.*

The seven development panels of the public business-panel collection, and only these:

| Table | Source folder | File SHA-256 (first 12) |
|---|---|---|
| co-retail | co-retail-city-industry-monthly | f209241cc623 |
| ct-prison | ct-prison-daily-population | 1551c9f03427 |
| ebrp-library | ebrp-library-branch-monthly | 1b1e1e3237bd (circulation), b40274f42e50 (gate counts) |
| eurostat-nights | eurostat-tourism-nights-nuts2-monthly | 171d934364f4 |
| fdic-banks | fdic-bank-quarterly | 55a7f44c643a |
| ny-nursing | ny-nursing-home-weekly-census | 0b521cf5beba |
| tx-beverage | tx-mixed-beverage-receipts | b5bb6407f376 |

The checksums were verified against the files' `SOURCE.md` before the run. The held-out
panels of the collection are not part of this protocol; they are measured once, at a release
gate, by someone else, with this protocol unchanged (section 9).

## 2. Preparation, per table

*Version 1's text, unchanged.*

Every table becomes one long table: `entity` (text), `period` (date), the entity attributes,
the measures. Cells are read as text and cast; a value that does not parse is empty. Where the
source has more than one row for an (entity, period) cell, the first in file order is kept.

| Table | Entity | Period | Window | Attributes | Measures | Rows dropped |
|---|---|---|---|---|---|---|
| co-retail | `city` and `naicsCode` | 1st of (`year`, `month`) | all | city, naicsCode | numberOfRetailers, numberOfReturns, retailSales | the city "Total" rows (sums of the industry rows) |
| ct-prison | `Facility Name` | `Date` | from 2019-01-01 | none | accused, sentenced, total | none besides repeated cells |
| ebrp-library | branch (the 15 branch columns, unpivoted) | 1st of (`YEAR`, `MONTH`) | months in both files | none | circulation, gate_count (the two files joined on branch and month) | months where the branch has neither value; the total, outreach and digital columns |
| eurostat-nights | `c_resid` and `geo` | 1st of (year column, `month`) | all | c_resid, country (first two letters of geo) | nights (`unit` NR, flags dropped, rounded) | units other than NR; month TOTAL; residence TOTAL; codes that are not NUTS 2 (four characters, not EU or EA aggregates); `:` cells |
| fdic-banks | `CERT` | `REPDTE` | all | STALP | ASSET, DEP, EQ, LNLSNET, NETINC, INTINC, EINTEXP, NONII, NONIX, NUMEMP, ROA | none (the 46 places where one response's last row runs into the next response's first row are split into two rows) |
| ny-nursing | `Facility ID` | `Census Date` | from 2023-01-01 | County, Area Office | nursing-home beds and available, ventilator beds and available, adult day health care slots and available | none besides repeated cells |
| tx-beverage | `taxpayer_id`, `location_number`, `tabc_permit_number` | `obligation_end_date` (month end) | all | location_county, inside_city_limits | total_sales_receipts, total_taxable_sales_receipts | none besides repeated cells |

Cadences: ct-prison daily, ny-nursing weekly, fdic-banks quarterly, the others monthly.

**Entity sample.** For every table the entities are put in a random order (sorted keys,
`numpy.random.default_rng(20261128).permutation`) and kept in that order while the running
row count stays at or below 60,000; an entity that would pass it is skipped. Tables smaller
than that are kept whole (co-retail 49,400 rows, ct-prison 43,564, ebrp-library 2,345,
eurostat-nights 38,038); fdic-banks, ny-nursing and tx-beverage are sampled to 60,000 rows or
just under. For tx-beverage only the sampled entities are read into memory.

## 3. Split and seeds

*Version 1's text, unchanged.*

Seeds 0, 1 and 2. For seed `s` the sorted entity keys of the sample are permuted with
`numpy.random.default_rng(s)`; the first `round(2/3 * n)` entities are the training table,
the rest the holdout. **Whole entities** are on one side only. The same seed is the fit seed
(`Profiler(seed=s)`) and the generation seed. Two methods are compared seed by seed (paired):
seed `s` means the same split for both.

## 4. Methods (what 0.2.0 offers for a panel)

*Version 1's text, unchanged.*

All fits see the training table with all its columns (entity, period, attributes, measures).

1. **table**: the default table model on the stacked table: `Profiler(seed=s).fit(train)`,
   `Generator(fp).generate(train.height, seed=s)`.
2. **panel**: the panel model, confirmed with the columns of section 2:
   `Profiler(seed=s, temporal={"time_col": "period", "entity_col": "entity",
   "value_cols": measures})`, then `generate_temporal(fp, mode="resample",
   count_policy="natural", seed=s)` (the source's window, cadence and entity count, the
   documented default shape).
3. **suggestion**: what the engine suggests: the first entry of the table fit's
   `temporal_suggestions`, confirmed (`Profiler(seed=s, temporal=suggestion)`), generated as
   in 2. Its time and entity columns are those of the suggestion (renamed to `period` and
   `entity` for measuring). With no suggestion, the method is recorded as `no_suggestion`
   and its scores are the table model's (what a user who follows the engine gets).

A method that raises is recorded as `failed` with the error type and message and gets no
scores; it ranks last (section 7). Nothing is tuned per table: every option not named here
is the engine's default.

## 5. Measures

*Version 1's text, unchanged.*

Notation: T training rows, H holdout rows, S synthetic rows. **Every score of S against T
is reported next to the same score of H against T (the reference)**: what a fresh draw of
real entities scores. Detectors and statistics are computed on the measures the output has;
a measure missing from the output is counted by the coverage and left out elsewhere.

Preparation for the sequence statistics: the **calendar** is every day between the first and
last period of the sample (daily) or the distinct periods of the sample (other cadences); a
period's position in it is `idx`. Rows whose period is not in the calendar are counted by the
grid and then dropped; a repeated cell keeps its first row. Each measure is transformed
`u = asinh(y / s)`, `s` the median absolute non-zero training value of the column. The
**season index** is the day of the week (daily), the ISO week, 53 folded into 52 (weekly),
the month (monthly), the quarter (quarterly). Entities with fewer than 3 periods are left
out of the entity statistics.

### 5.1 Row realism

*Version 1's text, unchanged.*

- `row_lgbm`: the current classifier's model and folds (`harness.metrics.detection`:
  LightGBM with default settings, 5-fold stratified over rows, ROC AUC averaged over folds),
  run by `bench_measures.row_detector`; features the period (day number) and the measures. `n` = rows of H: T and S are subsampled to `n` rows each (the reference: T to `n`
  against all of H).
- `row_hgb`: the stricter detector, scikit-learn `HistGradientBoostingClassifier`
  (500 iterations, learning rate 0.05, 63 leaves, 10 rows per leaf, no L2, early stopping on
  10%, 30 rounds of patience), same rows, folds and features.
- `row_lgbm_all`: `row_lgbm` on every column the output shares with the source except the
  entity key (adds the attributes; category codes).

### 5.2 What a row classifier cannot see

*Version 1's text, unchanged.*

- `window` (**the sequence-aware detector**): windows of k consecutive calendar periods of
  one entity (k = 14 daily, 8 weekly, 6 monthly, 4 quarterly), non-overlapping from the start
  of each run of consecutive periods, at most 20 per entity, evenly spaced. Features per
  measure: the k values of `u` minus the window mean, the window mean and standard deviation;
  then the season index and calendar position of the first period. LightGBM (default), 5 folds
  stratified **and grouped by entity** (no entity on both sides of a fold, so the classifier
  cannot learn an entity's level). Both sides have as many windows as H has (T and S
  subsampled). Output with fewer than 20 windows scores 1.0 (a real panel of the cadence has
  them).
  *Why windows:* they give many samples per entity (enough power on tables with a few dozen
  entities), they see order, change and persistence directly (a shuffled entity has the same
  rows and different windows), and grouping by entity keeps the score about dynamics rather
  than about which entities were seen.
- `entity`: a detector on per-entity summaries (observed periods, lifetime, first period,
  share missing inside the lifetime; per measure mean and standard deviation of `u`, lag-1
  autocorrelation, mean absolute change, share of zeros, share empty), LightGBM, 5-fold
  stratified, as many entities on each side as the smaller side has; not scored with fewer
  than 20 entities on a side. It sees lifetimes and levels that a window cannot.
- Statistics (each the distance of S to T, and of H to T as reference; averaged over the
  measures):
  - `acf_lag1`, `acf_lags`: absolute difference of the pooled within-entity
    autocorrelation of `u` (entity means removed; pairs exactly `lag` calendar periods
    apart), at lag 1, and averaged over lags 1, 2, 3 and one seasonal cycle (7, 52, 12, 4).
  - `change_ks`: Kolmogorov-Smirnov distance of the period-over-period changes of `u` within
    an entity; `change_size_logratio`: |log| of the ratio of their median absolute values.
  - `icc`: absolute difference of the between-entity share of variance of `u` (variance of
    entity means over itself plus the mean within-entity variance); `level_ks`: KS distance
    of the entity means of `u`.
  - `season_rms`: root mean square difference of the seasonal profiles (mean of `u` minus its
    entity mean, by season index, centred), over the standard deviation of T's residuals.
  - `outage_entities`, `outage_rows`: absolute difference of the share of entities with a
    run of at least 3 consecutive periods at exactly zero, and of the share of rows in such
    runs.
  - `lifetime_ks`: KS distance of entity lifetimes (last minus first calendar position plus
    one); `entry`, `exit`: absolute difference of the share of entities that start after the
    first calendar period / end before the last; `gap_share`: absolute difference of the
    share of missing periods inside lifetimes.
- **Grid** (absolute): `dup_share`, the share of rows whose (entity, period) cell occurs more
  than once; `impossible_share`, the share of rows whose period is not in the calendar; the
  entity count.

### 5.3 Rules and broken rows

*Version 1's text, unchanged.*

- Rules, as shares of rows (with every column present) that break them, for S, H and T:
  co-retail numberOfRetailers <= numberOfReturns; ct-prison total = accused + sentenced;
  fdic-banks DEP <= ASSET, LNLSNET <= ASSET, EQ <= ASSET, EINTEXP <= INTINC; ny-nursing
  available <= capacity for each of the three pairs; tx-beverage taxable <= total. A rule is
  **scored only if it holds on at least 99% of T's rows** in every seed; the others are
  reported as "not a rule of this table".
- `domain`, pooled over the measures: share of values below zero in a column with no negative
  training value, share of non-whole values in a column of whole training values, share of
  values outside the training column's range (the reference has its own share outside).

### 5.4 Privacy

*Version 1's text, unchanged.*

- `entity_mia`: the existing entity membership measure (`measure.entity_membership`: AUC of
  "closer to a synthetic entity means a training entity", per-entity features of
  `measure.entity_features`), with its reference: the 97.5% quantile of |AUC - 0.5| over 200
  permutations of the member labels.
- `row_mia`: `harness.metrics.privacy_suite` on the period and the measures, with its own
  confidence interval.

### 5.5 Cost

*Version 1's text, unchanged.*

`fit_s` (wall seconds of the fit), `generate_s`, `fingerprint_bytes` (the saved `.dfp`), on
this desktop with 3 threads.

### 5.6 Version 2 adds: exposure of courses and the total per period

All three measures are computed on the frames section 5 prepares for the sequence statistics:
one row per entity and calendar period, the position `idx` in the calendar, and
`u = asinh(y / s)` per measure. They use the measures the output has, as the version-1
statistics do. The reference is again H against T. Each measure is computed for every method
the benchmark runs, and for the reference.

**Trajectory exposure** (`v2.trajectory`), from ADR-0030 section 5.
- An entity's *course* is its values of `u` on the calendar, all measures of the table
  together.
- The *distance* between two courses is the root mean square difference over the
  (period, measure) cells where both have a value. Courses are aligned by calendar position.
- A pair of entities is compared only when they have at least `MIN_COMMON = 20` common
  periods. A period is common when both entities have a value of at least one common measure.
- For a generated entity: `d_T` is the distance to the nearest training entity, and `d_H` is
  the distance to the nearest holdout entity. The entity is *closer to training* when
  `d_T < d_H`. A tie counts 1/2.
- An entity is scored when it has at least one qualifying training entity and one qualifying
  holdout entity. The number scored (`n`) and the number of entities (`n_entities`) are
  reported beside every score.
- **The reference** is the same share for the holdout entities themselves. Each holdout
  entity is compared with the training entities and with the other holdout entities, never
  with itself. Its holdout pool therefore has `n_h - 1` entities.
- **Pools of equal size (the primary form).** A generated entity is compared with each of
  the `n_h` holdout pools that leave one holdout entity out, and its score is averaged over
  them. Each of those pools has `n_h - 1` entities, as the reference's pools do. In the one
  pool that leaves out its nearest holdout entity, its second-nearest holdout entity decides.
  So the score is `(1 - 1/n_h) * c(d_T, d_H1) + (1/n_h) * c(d_T, d_H2)`, averaged over the
  scored entities, where `d_H1` and `d_H2` are the nearest and second-nearest holdout
  distances and `c` is 1, 1/2 or 0.
- **The null is not 0.5.** The training table has about twice the holdout's entities
  (section 3), so the nearest of the training entities tends to be nearer than the nearest
  of the holdout entities, even when no course is copied. What a method must match is the
  reference, not 0.5.
- Recorded as sensitivity, not scored: `share_all_holdout`, the share against all `n_h`
  holdout entities (one more than the reference's pools); `median_ratio`, the median of
  `d_T / d_H1`; `median_d_train` and `median_d_hold`.
- A table where fewer than 20 entities are scored is marked **few entities** in every report
  (ebrp-library: 5 holdout branches). Its share is not read as a rate.

**n-gram exposure** (`v2.ngram`), from ADR-0030 section 5.
- Each measure is cut into deciles of its training values. The nine cut points are the 10%
  to 90% quantiles of the training column's non-empty values. Tied cut points merge their
  bins. A value takes the number of cut points at or below it (0 to 9), and an empty cell is
  an eleventh symbol.
- A period's *symbol* is the tuple of every measure's bin (joint over the measures).
- A *k-gram* is the symbols of `k = 3` consecutive calendar periods of one entity. The
  windows overlap, and every occurrence counts.
- **Score:** the share of S's k-grams that occur anywhere in T (any entity, any position),
  matched exactly. **Reference:** the same share for H's k-grams.
- An output with fewer than 20 k-grams is not scored.
- Recorded as sensitivity, not scored: `per_measure`, the same share with each measure's bins
  alone, averaged over the measures. The holdout's share is shown beside S's in every report
  (`ref_share`). That makes two kinds of table visible: one where the joint form has no room
  (both shares near 0), and one where the per-measure form saturates (both near 1).

**The total per period** (`v2.totals`, `v2.dist`; ADR-0030 section 16, point 2).
- For each measure, the *total* of a calendar period is the sum of its values over the
  panel's entities. A period where every value is empty has no total.
- `step` is the median absolute change of the total between consecutive calendar periods,
  divided by the absolute median total.
- `acf1` is the lag-1 autocorrelation of the total after a least-squares linear trend over
  the calendar position is removed. The pairs are exactly one period apart. With fewer than
  10 pairs, `acf1` is not scored.
- These are the definitions of `panel_checks.shape_stats` (`tot_step`, `tot_lag1`), which
  ADR-0026 and ADR-0030 report, applied to every measure, with one difference: here the step
  is divided by the absolute median total, so that a measure whose total is negative gets a
  usable step.
- **Distances to T**, averaged over the measures:
  - `total_change_logratio` = |log(step / T's step)|. A step of 0 on either side is left
    out, as version 1 leaves out a zero change size.
  - `total_acf1` = |acf1 - T's acf1|.
- **Like with like (the primary form).** A total over fewer entities is rougher. H has about
  half T's entities. So S's distances are computed on `n_h` of S's entities and averaged over
  five draws. Each draw takes `n_h` entities without replacement from S's sorted entity keys,
  with `numpy.random.default_rng(d)` for `d = 0` to `4`. An output with `n_h` entities or
  fewer is used whole. H's distances are on H. T's totals are on all of T.
- Recorded as sensitivity, not scored:
  - `dist_full`: S's distances on all of S. It is biased: S has about twice H's entities, so
    its totals are smoother than H's for the same process.
  - `total_change_absdiff`: |step - T's step|. At the floor of distances (0.02) it cannot see
    a total that is too smooth.

## 6. Aggregation

*Version 1's text, unchanged.*

Per (table, method, measure): the mean and the standard deviation over the three seeds of the
score and of its reference. The **excess** of a detector or a distance is
`max(score - reference, 0)` per seed: a score at or below what fresh real entities get is as
good as the measure can say (a score far below the reference means the output is closer to
the training entities than fresh real entities are, which the privacy measures judge). Grid,
broken-row and rule scores are used as they are (rules: S's share minus T's).

Across tables: the median over the seven tables of the per-table mean, and counts of tables.

**Version 2 adds.** The four scores of section 5.6 are `trajectory` (share closer to
training), `ngram` (share of k-grams found in T), `total_change_logratio` and `total_acf1`.
Each is aggregated like a distance: its excess is `max(score - reference, 0)` per seed, with
H's score of the same seed as the reference. A trajectory or n-gram share below the
reference means the output's courses are further from the training entities than fresh real
entities are, which is as good as the measure can say. The scored-entity count of
`trajectory` is reported per table and seed beside its score.

## 7. Better, worse, unchanged

*Version 1's text, unchanged.*

Comparing method (or version) B with A on one table and measure: paired differences
`d_s = e_B,s - e_A,s` of the excess (lower is better for every measure here) over the three
seeds, mean `d`, standard error `se = sd(d_s) / sqrt(3)`. **B is better** if `d < 0`,
`|d| >= floor` and `|d| > 2 se`; **worse** if `d > 0` with the same two conditions;
otherwise **unchanged**. Floors: 0.02 for AUCs and for distances (KS, autocorrelation, share
of variance, seasonal profile, lifetimes, entry, exit); 0.05 for `change_size_logratio`; 0.01
for outage and gap shares and membership AUCs (on `max(AUC - 0.5, 0)`); 0.001 for grid,
rule and domain shares. Cost: better if B/A is below 0.8 on every seed, worse if above 1.25
on every seed. A failed run is worse than any score; two failures are unchanged.

**Overall ranking of the methods** (one number for "which method is best"): on every table
the methods are ranked (ties share the mean rank, failures last) by the mean excess of each
headline measure: `row_hgb`, `window`, `entity`, grid (`dup_share + impossible_share`),
`acf_lags`, `season_rms`, `level_ks`, `lifetime_ks`, and the mean excess of the scored rules;
the overall score is the mean rank over tables and headline measures.

**Version 2 adds.** The four scores of section 5.6 enter the paired verdicts in the same
way: paired over the three seeds, on their excess. Their floors:
- 0.02 for `trajectory` and `ngram` (shares);
- 0.05 for `total_change_logratio`, like `change_size_logratio`;
- 0.02 for `total_acf1`, like autocorrelation.

The rule for `better`, `worse` and `unchanged`, the standard error and the treatment of
failures are version 1's. A score that is not scored on a seed is left out of the paired
differences, as in version 1. With fewer than two paired seeds the verdict is `n/a`. A
version-2 error (`v2_error`) is not a failure of the method: the measure is not scored on
that seed.

The added measures are **not** headline measures. The overall ranking is version 1's,
unchanged.

## 8. Limits stated in advance

*Version 1's text, unchanged.*

The benchmark sees one table at a time (no linked tables at one grain), the measures as
stated (no cross-entity totals per period, no hierarchy, no columns the preparation drops),
the window the preparation chose, and detectors of the kinds named. Three seeds give a
coarse noise estimate. Times are for one desktop.

**Version 2 adds.** The total per period is now seen for each measure separately, with its
period-over-period change and its persistence. What version 2 still cannot see is in
section 12.

## 9. Use at a release gate

*Version 1's text, unchanged.*

To measure a held-out panel, the person at the gate writes its preparation as one more
`BenchTable` in the style of section 2 (entity, period, attributes, measures, the rules the
source states) before opening its rows, and runs `bench_run.py` with this protocol unchanged.

## 10. Version 2 adds: the rerun of the 0.2 baseline, and an erratum to version 1

**The rerun.** The whole 0.2 baseline is rerun under version 2. It uses the methods, tables
and seeds of `BASELINE-0.2.md`: the seven development panels of section 1, the three methods
of section 4, seeds 0, 1 and 2. The engine is **0.2.0 from the tag `released-0.2.0`**, made
with `git archive released-0.2.0 src` and imported first through `PYTHONPATH`. The result
lines record its source hash.

**The check.** Every version-1 score of the rerun equals the recorded line in
`results-panelbench-0.2.jsonl`, to the stored digits (`compare_v1.py`). Only these are left
out of the equality:
- the wall times `fit_s`, `generate_s` and `measure_s`;
- `fingerprint_bytes`, which is listed line by line with the recorded value and the
  difference;
- the entries that name a run rather than score it: the code hashes, the label, and the
  engine's source hash, path and source.

No added measure is trusted before this check passes.

**Two runs.** The rerun was first made on the draft of this protocol (definitions committed
before the run; its lines are kept in `internal/measurements/0.4-panel-protocol-v2/`). After
the freeze it is made again with the frozen files, so that every line carries this file's
hash: that second run, `results-panelbench-0.2-v2.jsonl` beside this file, is the baseline
every later run is paired with. Between the two runs the code changed in two places that
measure nothing: this file's name in the docstrings of `bench_measures_v2.py` and
`bench_report_v2.py`, and in `HASHED`. The second run must pass the same check against the
recorded version-1 baseline, and every version-2 value of it must equal the first run's;
`BASELINE-0.2-v2.md` records both checks and the baseline's version-2 numbers.

**Erratum to version 1 (its files are not edited).** The 0.2 baseline did not run on the
tagged 0.2.0 source. It ran on the source at commit `69d6c43`, which is 0.2.0 plus the
unreleased data-quality branch, with the version string still "0.2.0". That engine also
writes a data-quality record into the fingerprint file (`diagnostics/quality.json`, about
4 kB compressed). So the recorded `fingerprint_bytes` are about 4 kB larger than 0.2.0
writes. Every score is unaffected. This was checked on ebrp-library with both sources: all
843 compared values equal on all 12 lines, and every array of the file has the same size.

The size is also not reproducible to the byte. The manifest holds a creation time, and its
compression changes the file size by 1 to 3 bytes between two saves of the same fit.

Result lines record the engine's source hash from version 2 on, so that a version string
cannot stand for two engines again.

## 11. Version 2 adds: rows 13 and 15 of ADR-0030's rule 10.3

The review of ADR-0030 (section 16, point 2) states these two rows of the rule by which the
grid-then-fill model ("fill") becomes the default panel path. The comparison is against the
panel model, paired by seed as in section 7, on the seven development tables. The rule's
condition that every majority also holds on the five judgment tables does not apply to these
two rows, because each has no majority: it allows at most one table.

| # | measure | the fill must be |
| --- | --- | --- |
| 13 | trajectory and n-gram exposure (protocol version 2) | not worse than the panel model on more than one table |
| 15 | period totals | not worse than the panel model on more than one table |

They are read like row 9: **each statistic separately**.
- Row 13 holds when `trajectory` is worse than the panel model's on at most one table and
  `ngram` is worse on at most one table.
- Row 15 holds when `total_change_logratio` is worse on at most one table and `total_acf1`
  is worse on at most one table.
- A table where a statistic is `n/a` does not count as worse.

## 12. What version 2 cannot see

Everything section 8 lists, except the total per period. And:

- **Totals are sums of one measure over the entities of one table.** There is no hierarchy
  (city totals, country and region), no total of a measure across linked tables, and no
  distribution of entities across categories per period. The totals of a table whose
  preparation dropped its total rows (co-retail's "Total" rows, eurostat's residence total)
  are recomputed from the entities kept, not compared with the source's own totals.
- **Totals see change and persistence only.** They do not see the level of the total, its
  seasonality or its spread. They also do not see whether the change of the total comes from
  a shock shared by the entities or from entries and exits.
- **Exposure is measured against courses aligned by calendar.** A course copied with a shift
  in time, or copied in pieces from several training entities, is not counted as close. An
  n-gram of three periods sees a short pattern, not a course.
- **Exposure is coarse on small tables.** With few holdout entities (ebrp-library 5,
  ct-prison 8) the trajectory share is a share of a handful of entities. Even with 40
  entities a side, the share moves by about 0.1 between draws on fabricated panels.
- **The n-gram shares depend on the number of measures.** With one measure (eurostat-nights)
  the joint symbol has 11 values and nearly every k-gram of a fresh entity is found in
  training, so copying has little room to show. With eleven measures (fdic-banks) almost no
  fresh k-gram is found, so the measure sees only near-exact copies. The holdout's share,
  shown beside S's, says which case a table is.
- **No new detector.** The added measures are summaries and nearest-neighbour shares. A
  detector that compares many entities at once or uses the period totals as features might
  find more.

## 13. Decisions at the freeze (2026-11-28)

The definitions of section 5.6 were fixed before the rerun on the draft. At the freeze these
points, which the draft had left to the freeze, were decided and are part of the protocol:

- Rows 13 and 15 are read on all seven development tables, each statistic separately, as
  section 11 states.
- A table marked **few entities** counts in row 13 like any other table. The mark tells the
  reader that the share is a share of a handful of entities; the paired rule of section 7
  already asks a difference to exceed its standard error over the seeds. The small tables are
  where one entity's course matters most, so they are not left out.
- The step of a total is divided by the absolute median total.
- The five draws of the like-with-like totals use seeds 0 to 4 whatever the benchmark seed.
- The minimum counts are 20 common periods for a pair of courses, 20 k-grams for an n-gram
  share and 10 pairs for the lag-1 autocorrelation of a total.
- The floors are 0.02 for `trajectory`, `ngram` and `total_acf1`, and 0.05 for
  `total_change_logratio`.
- Nothing of version 1 is changed, and the added measures do not enter the overall ranking.

A change to any of these after a run of the grid-then-fill model on a development panel is
a new protocol version, and every run is repeated under it.
