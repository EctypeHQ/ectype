# Panel benchmark protocol (version 1, frozen 2026-11-28)

This protocol fixes how Ectype is measured on panels: tables with one row per entity and
period. It was written and committed before the first baseline run. Its SHA-256 is recorded
in every result line (`hashes`) and in `BASELINE-0.2.md`. If it changes after a baseline run
has started, the change is stated and every run is repeated.

The code that implements it: `bench_tables.py` (preparation, sample, split),
`bench_measures.py` (measures), `bench_run.py` (methods and the run), with the hashes of all
three recorded next to the protocol's in every result line. `measure.py` (entity features for
the membership measure) and `benchmarks/compete/harness/metrics.py` (the current row
classifier and the row membership attack) are used as they are.

## 1. Data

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

Seeds 0, 1 and 2. For seed `s` the sorted entity keys of the sample are permuted with
`numpy.random.default_rng(s)`; the first `round(2/3 * n)` entities are the training table,
the rest the holdout. **Whole entities** are on one side only. The same seed is the fit seed
(`Profiler(seed=s)`) and the generation seed. Two methods are compared seed by seed (paired):
seed `s` means the same split for both.

## 4. Methods (what 0.2.0 offers for a panel)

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
- `entity_mia`: the existing entity membership measure (`measure.entity_membership`: AUC of
  "closer to a synthetic entity means a training entity", per-entity features of
  `measure.entity_features`), with its reference: the 97.5% quantile of |AUC - 0.5| over 200
  permutations of the member labels.
- `row_mia`: `harness.metrics.privacy_suite` on the period and the measures, with its own
  confidence interval.

### 5.5 Cost
`fit_s` (wall seconds of the fit), `generate_s`, `fingerprint_bytes` (the saved `.dfp`), on
this desktop with 3 threads.

## 6. Aggregation

Per (table, method, measure): the mean and the standard deviation over the three seeds of the
score and of its reference. The **excess** of a detector or a distance is
`max(score - reference, 0)` per seed: a score at or below what fresh real entities get is as
good as the measure can say (a score far below the reference means the output is closer to
the training entities than fresh real entities are, which the privacy measures judge). Grid,
broken-row and rule scores are used as they are (rules: S's share minus T's).

Across tables: the median over the seven tables of the per-table mean, and counts of tables.

## 7. Better, worse, unchanged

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

## 8. Limits stated in advance

The benchmark sees one table at a time (no linked tables at one grain), the measures as
stated (no cross-entity totals per period, no hierarchy, no columns the preparation drops),
the window the preparation chose, and detectors of the kinds named. Three seeds give a
coarse noise estimate. Times are for one desktop.

## 9. Use at a release gate

To measure a held-out panel, the person at the gate writes its preparation as one more
`BenchTable` in the style of section 2 (entity, period, attributes, measures, the rules the
source states) before opening its rows, and runs `bench_run.py` with this protocol unchanged.
