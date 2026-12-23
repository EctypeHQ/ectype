# Validating

`validate` checks a synthetic table against a fingerprint and returns a `ValidationReport`. This
page explains each section of the report, how tolerances are set, how the sealed verdict
allows for chance failures, the HTML report, how to add a real holdout, and what common failures
mean.

Set up a source table, split off real rows the profiler never sees, and generate. Here
`lifetime_spend` is roughly `monthly_fee` times `tenure_months`. The default chain model holds
that relationship (on this table it passes 27 of 29 sealed targets). The fit below names the
Gaussian copula instead, the model `effort="fast"` picks, because its report fails in a way
that is worth learning to read:

```python
import numpy as np
import polars as pl
import ectype

rng = np.random.default_rng(21)
n = 3000
tenure = rng.integers(1, 120, n)
plan = rng.choice(["basic", "plus", "pro"], n, p=[0.5, 0.35, 0.15])
monthly = np.round(np.where(plan == "basic", 20, np.where(plan == "plus", 35, 60))
                   + rng.normal(0, 4, n), 2)
spend = np.round(monthly * tenure * rng.uniform(0.9, 1.1, n), 2)
churned = rng.random(n) < 1 / (1 + np.exp(0.03 * tenure))
accounts = pl.DataFrame({"tenure_months": tenure, "plan": plan, "monthly_fee": monthly,
                         "lifetime_spend": spend, "churned": churned})

train, holdout = accounts.head(2000), accounts.tail(1000)
fp = ectype.fit(train, name="accounts", joint="gaussian_copula")
synthetic = ectype.Generator(fp).generate(2000, seed=1)
```

## Reading the report

```python
report = ectype.validate(fp, synthetic, holdout=holdout)
print(report.summary())
```

```text
Validation FAILED  fingerprint 0ded67a9ceef  policy=standard  rows=2000
  structural   5/5 checks ok (columns, types, identifiers, row count)
  constraints  0/0 hard constraints hold on every row
  calibration  24/26 statistics within tolerance (92.3%); used in tuning, so not part of the result
  sealed       24/29 statistics within tolerance (82.8%); never used in tuning: these decide the result
               4 fail beyond sampling noise (sensitivity standard: false-discovery rate 0.05)
  holdout      51/57 statistics within tolerance (89.5%); real rows the fit never saw (information only)
  calibration minus sealed: +9.5 points (a large positive gap means fitted to the tuning targets, not the data)
  furthest outside tolerance:
    calibration  bivariate.correlation_ratio:plan|lifetime_spend  distance 0.08759, tolerance 0.05
    calibration  univariate.mean_std:lifetime_spend  distance 0.09781, tolerance 0.06086
    sealed       univariate.tail:lifetime_spend  distance 0.1288, tolerance 0.05
    sealed       bivariate.pearson:monthly_fee|lifetime_spend  distance 0.1142, tolerance 0.05
    sealed       bivariate.mutual_info:monthly_fee|lifetime_spend  distance 0.05517, tolerance 0.05
    holdout      multivariate.c2st:*  distance 0.1895, tolerance 0.05
    holdout      bivariate.pearson:monthly_fee|lifetime_spend  distance 0.1447, tolerance 0.06124
    holdout      bivariate.correlation_ratio:plan|lifetime_spend  distance 0.1193, tolerance 0.06124
  ! 4 of 29 sealed statistics fail beyond sampling noise: univariate.tail:lifetime_spend, bivariate.pearson:monthly_fee|lifetime_spend, bivariate.mutual_info:monthly_fee|lifetime_spend, bivariate.mutual_info:plan|lifetime_spend
```

This report fails, and it is a useful one to learn from. `lifetime_spend` is roughly
`monthly_fee × tenure_months`, a multiplicative relationship. A Gaussian copula captures
monotone dependence between pairs well, but not a product of two columns, so the worst failing
targets all involve `lifetime_spend`. (The default chain copula does better on this table: 27
of 29 sealed targets pass, and the one failure beyond sampling noise is the tail of
`lifetime_spend`. The [common failure patterns](#common-failure-patterns) below list what
helps in other cases.)

In the summary, each target is called a statistic: one measured property of the table, such
as a column's tail or the correlation of two columns, with its id (`univariate.tail:lifetime_spend`).
The report has five parts:

| Section | What it checks | Effect on `report.passed` |
| --- | --- | --- |
| **structural** | Column names and order, dtypes against the manifest, identifier columns unique and non-null, row count. When the fingerprint computes [totals or parts](04-profiling.md#totals-and-their-parts), also `sums`: every recorded sum must hold on every row that has its columns (with a holdout, the report shows how often it holds there too). | Any failure fails the report. |
| **constraints** | Every confirmed hard constraint, evaluated with the same expression the generator enforces (nulls count as satisfied). | Any violation fails the report. |
| **calibration** | The calibration targets. These are what [calibration](08-calibration.md) optimizes. | None. Optimizer evidence only. |
| **sealed** | The sealed targets, opened from the committed seal. | Fails the report when a sealed target fails beyond sampling noise (see [The sealed verdict](#the-sealed-verdict)). |
| **holdout** | Only with `holdout=`: every target re-measured on the real holdout rows, plus multivariate checks (energy distance and a classifier two-sample test) between holdout and synthetic. | None. Informational. |

So `report.passed` means: structure is right, no hard constraint is violated, and no sealed
target misses its stored value by more than sampling noise explains. Structural, identifier and
hard-constraint failures are absolute: a single one fails the report.

```python
for name, sec in report.sections.items():
    print(f"{name:<12} {sec.n_passed}/{sec.n} passed")
print(report.passed, report.failure_reasons())
print(report.fidelity_gap)
```

```text
calibration  24/26 passed
sealed       24/29 passed
holdout      51/57 passed
False ['4 of 29 sealed targets failed beyond sampling noise (sensitivity standard, FDR q=0.05): univariate.tail:lifetime_spend, bivariate.pearson:monthly_fee|lifetime_spend, bivariate.mutual_info:monthly_fee|lifetime_spend, bivariate.mutual_info:plan|lifetime_spend']
{'pass_rate_gap': 0.09549071618037142, 'median_ratio_gap': -0.13461265318521767}
```

`fidelity_gap` compares the calibration and sealed sections (pass rate and median
distance/tolerance). A large positive gap means the model meets what it was tuned on but not
what was held back: it is fitting the profile, not the population.

## Why the sections are never merged

There is no single fidelity score, on purpose.

- Calibration targets are what the optimizer sees. Averaging them with sealed targets would let
  the optimizer improve the headline number without improving the data.
- Sealed targets are the evidence. Only sealed or holdout results should be quoted as fidelity.
- The holdout measures something different again: whether the profile itself generalizes beyond
  the rows it was fitted on.

A weighted composite would hide exactly the disagreements these sections exist to show.

## Tolerances

Every target stores its own tolerance, set at fit time:

- the metric's default tolerance (for example 0.05 for normalized distances), or
- the sampling noise of that statistic on the source, whichever is larger. The noise floor is
  the 95th percentile of the distance between the full-data value and bootstrap resamples,
  inflated to allow for the reference's own sampling noise.

A target passes when the distance between the synthetic value and the stored value is at most
its tolerance. Small tables have noisier statistics and therefore wider tolerances; the
summary's "furthest outside tolerance" lines show both numbers. For the holdout section, tolerances are
rescaled for the holdout's size, and never made tighter than the stored ones.

Under `standard` and `strict`, the mean and spread, the quantile distance, the Pearson
correlation and the correlation ratio are measured on the source with the most extreme values
of each numeric column brought in by rank: on each side, one fewer than the policy's minimum
count as the next value (9 under `standard`). Validation measures the synthetic rows the same
way, with the same share of their rows on each side, and the report says so once per section.
How far beyond the others the most extreme synthetic values lie is then seen by the tail
targets only. Files written before 0.3.2, and fits under `research`, are measured on the values
as they are.

To look at individual targets:

```python
rows = report.to_dict(verbose=True)["sections"]["sealed"]["results"]
for r in sorted(rows, key=lambda r: -r["distance"] / r["tolerance"])[:3]:
    print(f"{r['id']:<45} d={r['distance']:.4f} tol={r['tolerance']:.4f} {r['passed']}")
```

```text
univariate.tail:lifetime_spend                d=0.1288 tol=0.0500 False
bivariate.pearson:monthly_fee|lifetime_spend  d=0.1142 tol=0.0500 False
bivariate.mutual_info:monthly_fee|lifetime_spend d=0.0552 tol=0.0500 False
```

## The sealed verdict

Each tolerance is roughly a 95% bound on sampling noise. A table with dozens of sealed targets
therefore fails a few of them by chance even when the synthetic data is perfect: a fresh real
sample from the same population would fail about half of the time if every sealed target had to
pass. The verdict corrects for that, while the per-target `passed` flags keep their meaning
(distance within the target's own tolerance):

1. Each failed sealed target gets an approximate p-value from its exceedance. Its two-sample
   sampling noise is the stored noise floor rescaled to the source and synthetic row counts,
   and the distance is compared with a calibrated normal approximation of that noise (the same
   rule as [drift comparison](07-drift.md#the-decision-rule)). One whole unit of a lumpy
   statistic, such as the 1% quantile of an integer column, is discounted first. For a
   column of whole numbers (counts, whole amounts, dates), the 1% or 99% point is discounted
   one unit only when the move is a step of the distribution: the share of the validated
   rows at or below the lower of the two values is within three standard errors of 1% (or
   99%), so that two samples of one population can give either value. A 99% point of 3
   generated as 4 because the rows have more large values is tested in full, even though
   one unit is a third of that column's range. So is the
   difference that the correlation ratio and Cramér's V are expected to show between the two
   row counts: on unrelated columns they read about `sqrt(levels / rows)` (levels: the number
   of categories minus one), not zero, so a 5,000-row source and a million generated rows
   differ by about that much without anything being wrong. A real association that the
   generated rows lose is still reported.
2. The Benjamini-Hochberg procedure runs over all sealed targets at a chosen false-discovery
   rate, written `q` in `report.sealed_decision` and in the JSON report. The sealed section fails
   when it rejects any target. A target that could not be measured (a missing column or a
   metric error) always fails.

In `report.sealed_decision`, `p_values` holds each sealed target's p-value as computed in
step 1 (not adjusted), and `p_cut` the largest p-value that the procedure still rejects; a
failed target whose p-value is at most `p_cut` fails beyond sampling noise.

Calibration and holdout targets do not take part: they stay informational. With the standard
setting, a fresh real sample of the source population fails validation in about 1 run in 20 or
fewer.

```python
d = report.sealed_decision
print(d["n_tests"], d["n_rejected"], round(d["p_cut"], 5))
for r in report.sealed.worst(5):
    verdict = "FAIL" if r in report.sealed_failures else "ok"
    print(f"{r.id:<50} d/tol={r.ratio:.2f} p={d['p_values'][r.id]:.2g} {verdict}")
```

```text
29 4 0.0069
univariate.tail:lifetime_spend                     d/tol=2.58 p=1.8e-07 FAIL
bivariate.pearson:monthly_fee|lifetime_spend       d/tol=2.28 p=0.00095 FAIL
bivariate.mutual_info:monthly_fee|lifetime_spend   d/tol=1.10 p=0.0015 FAIL
bivariate.mutual_info:plan|lifetime_spend          d/tol=1.07 p=0.00016 FAIL
bivariate.mutual_info:tenure_months|lifetime_spend d/tol=1.04 p=0.014 ok
```

The fifth target is just past its tolerance, which is what noise looks like among 29 targets, so
it does not count against the verdict. `report.sealed_failures` lists the targets that do.

`sensitivity` sets the false-discovery rate (`q`). The names are the same as for `compare`:

| `sensitivity` | `q` | Use |
| --- | --- | --- |
| `"strict"` | 0.20 | Fails most readily; expect more false alarms on good data. |
| `"standard"` | 0.05 | Default. |
| `"lenient"` | 0.01 | Fails only on clear evidence. |
| a number | that value | Any `0 < q < 1`. |

```python
for level in ("strict", "standard", "lenient"):
    r = ectype.validate(fp, synthetic, include_multivariate=False, sensitivity=level)
    print(level, r.passed, len(r.sealed_failures))
```

```text
strict False 5
standard False 4
lenient False 3
```

`validate` options:

| Option | Default | Meaning |
| --- | --- | --- |
| `holdout` | `None` | Real rows not used for fitting (any table type). |
| `seed` | `0` | Seed for the randomized metrics (bootstrap, classifier test). |
| `include_multivariate` | `True` | Run the energy-distance and classifier tests in the holdout section. Turn off to save time. |
| `expected_rows` | `None` | Fail the structural check if the row count differs. |
| `sensitivity` | `"standard"` | False-discovery rate of the sealed verdict (see above). |
| `output` | `"auto"` | `"table"` validates rows of the table model, `"panel"` time-ordered panel output (see [Panel output](#panel-output)); `"auto"` decides from the columns. |

## The HTML report

`to_html` writes one self-contained file with inline CSS (light and dark mode, no external
assets), so you can attach it to a ticket or a CI artifact. `to_json` writes the same content as
JSON.

```python
report.to_html("validation.html")
report.to_json("validation.json")
```

On the command line:

```python
synthetic.write_parquet("synthetic.parquet")
holdout.write_parquet("holdout.parquet")
fp.save("accounts.dfp")
```

```bash
ectype validate accounts.dfp synthetic.parquet --holdout holdout.parquet --html validation.html --json validation.json  # exit 0|1
```

`validate` prints the summary, then `RESULT: PASSED` and exits 0, or `RESULT: FAILED` and exits 1.
`--sensitivity strict|standard|lenient` (or a number) sets the sealed verdict's false-discovery
rate. Here it ends with:

```text
wrote validation.json
wrote validation.html
RESULT: FAILED
```

## Using a real holdout

A holdout answers a question the fingerprint cannot: does the profile describe the population,
or only the sample it was fitted on? Use it whenever you are in a trusted environment that still
has the source data.

- Split **before** fitting, and never fit on the holdout rows.
- Prefer a random split. A time-based split mixes drift into the result; that is useful to know,
  but it is a different question (see [Drift](07-drift.md)).
- Keep the holdout large enough to measure: a few hundred rows at least. Tolerances widen for
  small holdouts.

A [pseudonymised column](04-profiling.md#personal-looking-columns) carries stand-in tokens in
the synthetic rows and source labels in the holdout, and no map between the two exists. For such
a column the holdout section compares only what does not need matching labels: its label
frequencies as a sorted level-frequency profile (how concentrated the column is, not which level
is which), its missing rate, and its association strengths with other columns (Cramér's V,
correlation ratio, mutual information). Contingency targets involving it are skipped, and it is
left out of the multivariate checks. The section's notes say so, and the summary lists the
pseudonymised columns. The calibration and sealed sections are unaffected: the fingerprint's
targets and the synthetic rows carry the same tokens.

A [reference key](04-profiling.md#reference-keys) is compared by its repeat structure in every
section: before a target is measured, the keys of the validated table (and of the holdout)
are replaced by the number of rows that share them, which is how the column was modeled. No
key has to match, and a table that kept the source's keys but lost their grouping fails.
Group sizes are counts, so they depend on the size of a table: when the holdout has less than
half or more than twice the rows of the validated table, the holdout section compares only
the column's share of empty cells, and its notes say so. The summary lists the reference keys.

The holdout section is informational and never changes `report.passed`. Compare its pass rate
with the sealed pass rate: if sealed passes and holdout fails, the sample was too small or
unrepresentative for the fingerprint to generalize.

## Panel output

Time-ordered output of a panel fingerprint (`generate_temporal`, `ectype timeseries`) has only
the entity, the time and the value columns, so the table's targets do not apply to it.
`validate` recognises it: when the frame has exactly the panel's columns (and, if those are
also all of the table's columns, one row per entity and period), it validates the frame as
panel output, as `output="panel"` does. The report then has:

- **structural** checks, absolute like the table's: the panel's columns in order, dtypes,
  `grid` (one row per entity and period), `whole_numbers` (whole-number columns hold whole
  numbers), `sign` (no value below zero in a column whose source has none) and the row count;
- **sealed**: the panel targets recorded at fit time, per value column. They are measured on
  the rows the model was fitted on (outage periods and partial periods left out), and nothing
  is tuned against them:

| Target | What it measures | Distance |
| --- | --- | --- |
| `panel.spread` | Spread between entities: the standard deviation of the log entity means (for a column that changes sign, of the entity means over the within-entity standard deviation). | absolute |
| `panel.within` | Variation within an entity: the mean coefficient of variation. | log ratio |
| `panel.step` | Typical change from one period to the next: the median absolute change over the entity's mean absolute value. | log ratio |
| `panel.lag1` | Lag-1 autocorrelation within entities. | absolute |
| `panel.peak` | The largest values against the entity's typical level: the policy's upper clip bound of value over entity median. | log ratio |
| `panel.range` | Share of rows outside the column's stored range. | absolute |
| `panel.state` | For a discrete state column: the share of its usual value. | absolute |
| `panel.season` | Likeness to the same time one season earlier: the mean over entities of each entity's correlation between its values one natural cycle apart (52 weeks, 12 months, 7 and 365 days). Read whether or not the model found a season, so a season the fit missed fails here. | absolute |

Each target stores its value and a sampling standard deviation from a bootstrap over
entities (30 resamples; binomial for a state share). Its tolerance is
`max(floor, 1.96 * sd * sqrt(1 + n_source / n_validated))`, with `n` the number of entities
(rows for a state share) and floors of 0.02 to 0.10 per target (`validation.panel.FLOORS`).
The verdict is the sealed verdict's: Benjamini-Hochberg over the panel targets at the chosen
sensitivity. A panel fingerprint written before 0.2 has no panel targets; its output gets the
structural checks only, and the section's notes say so. The `panel.season` targets (0.3.3) are
judged as a family of their own, so they do not change the verdict on the others; a history or
an output shorter than two cycles, or one, is reported as "season not assessed".

Row-level output of a table that has one row per entity and period gets an information line
`grid` instead: how many rows repeat a pair that is unique in the source, and the options that
keep the grid. It does not fail the report.

## Common failure patterns

| What you see | What it usually means | What to do |
| --- | --- | --- |
| Structural check fails on dtypes or columns | The synthetic table was modified, re-read with different dtypes (common with CSV), or generated from a different fingerprint. | Validate the generator's output directly, or read the file back with the same schema. |
| A hard constraint is violated | Rows were edited after generation, or the table did not come from this fingerprint. Generated output always satisfies its hard constraints. | Check the pipeline between generation and validation. |
| Calibration targets fail, sealed pass | Post-processing (constraint rejection, missingness, rounding) shifted a marginal. | Run [`calibrate`](08-calibration.md). |
| Sealed bivariate targets fail (pearson, kendall, mutual information) | The joint model misses part of the dependence. Common with heavily tied ordinal codes, heavy tails or clustered data under a Gaussian copula (`effort="fast"`), and with smooth, moderate correlations in a small table under the default chain copula. | Under a Gaussian copula: use the default. Under the default: try `joint="auto"` (see [Profiling](04-profiling.md#joint-models)). Treat numeric codes as categorical with an override. |
| A sealed target fails but the report passes | The failure is within what sampling noise explains across all sealed targets. | Nothing, unless the same target fails run after run; then look at that property. |
| `univariate.tail` targets fail on small tables | Tail statistics are noisy below a few thousand rows, and the policy clips stored tails. | Compare with the holdout before acting. |
| Large positive calibration minus sealed gap | Overfitting to the calibration targets. | Re-run without calibration and compare; do not quote calibration results as fidelity. |
| Holdout fails, sealed passes | The source sample is too small or unrepresentative. | Fit on more data, or accept wider uncertainty. |
| `independent` joint fails most bivariate targets | Expected: it is a baseline with no dependence. | Use the default joint model. |

Here is the last pattern, so you can see what a dependence failure looks like:

```python
fp_ind = ectype.fit(train, name="accounts", joint="independent")
bad = ectype.validate(fp_ind, ectype.Generator(fp_ind).generate(2000, seed=1), include_multivariate=False)
print(bad.summary())
```

```text
Validation FAILED  fingerprint 4796a63d8b27  policy=standard  rows=2000
  structural   5/5 checks ok (columns, types, identifiers, row count)
  constraints  0/0 hard constraints hold on every row
  calibration  19/26 statistics within tolerance (73.1%); used in tuning, so not part of the result
  sealed       15/29 statistics within tolerance (51.7%); never used in tuning: these decide the result
               14 fail beyond sampling noise (sensitivity standard: false-discovery rate 0.05)
  calibration minus sealed: +21.4 points (a large positive gap means fitted to the tuning targets, not the data)
  furthest outside tolerance:
    calibration  bivariate.correlation_ratio:plan|monthly_fee  distance 0.9279, tolerance 0.05
    calibration  bivariate.spearman:tenure_months|lifetime_spend  distance 0.8486, tolerance 0.05
    calibration  bivariate.pearson:tenure_months|lifetime_spend  distance 0.7668, tolerance 0.05
    sealed       bivariate.kendall:tenure_months|lifetime_spend  distance 0.6537, tolerance 0.05
    sealed       bivariate.mutual_info:plan|monthly_fee  distance 0.5659, tolerance 0.05
    sealed       bivariate.pearson:monthly_fee|lifetime_spend  distance 0.543, tolerance 0.05
  ! 14 of 29 sealed statistics fail beyond sampling noise: bivariate.kendall:tenure_months|lifetime_spend, bivariate.mutual_info:plan|monthly_fee, bivariate.pearson:monthly_fee|lifetime_spend, bivariate.spearman:monthly_fee|lifetime_spend, bivariate.kendall:monthly_fee|lifetime_spend ...
```

Distances near 1 on association targets mean the dependence is gone entirely, compared with
about 0.1 for the Gaussian copula above.

Next: [Drift](07-drift.md).
