# Drift

A fingerprint is a compact summary of a dataset, so two fingerprints can be compared without
generating anything and without the data. This page covers `compare`, the decision rule that
separates real drift from sampling noise, the sensitivity setting, how drift is localised to
columns and pairs, the exit codes of `ectype compare`, and a CI job that fails when a new snapshot
stops looking like the reference.

Two monthly snapshots of the same table, the second with longer sessions on mobile:

```python
import numpy as np
import polars as pl
import ectype

def snapshot(seed: int, mobile_boost: float = 1.0, n: int = 1500) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    device = rng.choice(["desktop", "mobile", "tablet"], n, p=[0.5, 0.4, 0.1])
    minutes = rng.gamma(2.0, 4.0, n) * np.where(device == "mobile", mobile_boost, 1.0)
    pages = rng.poisson(1 + minutes / 3)
    return pl.DataFrame({
        "device": device,
        "session_minutes": np.round(minutes, 2),
        "pages_viewed": pages,
        "converted": rng.random(n) < 0.05 + 0.01 * np.minimum(pages, 10),
    })

oct_df = snapshot(seed=1)
nov_df = snapshot(seed=2, mobile_boost=1.6)
fp_oct = ectype.fit(oct_df, name="sessions")
fp_nov = ectype.fit(nov_df, name="sessions")
fp_oct.save("sessions-oct.dfp")
fp_nov.save("sessions-nov.dfp")
```

## Compare two fingerprints

`compare(a, b)` treats `a` as the reference and `b` as the candidate. It matches targets by id
across both fingerprints (calibration and sealed: drift detection is not optimisation, so both
seals are opened), measures the distance between the two stored values of each target, and
decides which of those distances are larger than sampling noise can explain (see
[The decision rule](#the-decision-rule)).

```python
drift = ectype.compare(fp_oct, fp_nov)
print(drift.summary())
```

```text
Drift DETECTED  7327351ef0de -> e6808b6c5709
  8 of 25 statistics moved beyond sampling noise (sensitivity standard: false-discovery rate 0.05)
  columns that moved most (score: how far beyond sampling noise, summed):
    session_minutes      score 3.54, 4 statistics moved
    pages_viewed         score 1.32, 3 statistics moved
  pairs that moved most:
    device x session_minutes       score 1.54, 1 statistic moved
```

Only mobile sessions changed, but the summary also shows the knock-on effects: more minutes mean
more pages viewed, and the device now explains more of the variation in session length.

The report also covers:

- **Schema drift:** added or removed columns, changed logical types or roles, and changed
  category sets (`drift.schema_changed`). Any schema change counts as drift. A rare label can
  be stored in one fingerprint and pooled in the other by chance; such labels are listed in
  `drift.schema["category_near_limit"]` and do not count (a one-sided binomial test at the
  two table sizes, at level `q` over all the labels compared).
- **Pseudonymised columns:** their tokens are assigned independently in every fingerprint, so
  category sets are not compared. The column's label frequencies are compared as a sorted
  level-frequency profile (a change in how concentrated the column is shows; a relabelling does
  not), contingency targets involving it are left out, and its other targets are compared as
  usual. `drift.schema["pseudonymised"]` lists these columns.
- **Reference keys:** a [reference key](04-profiling.md#reference-keys) has targets on its
  group sizes (how many rows share a key) and on its empty cells, so two fingerprints are
  compared on the repeat structure and never on key values. Compare fingerprints of tables
  of similar size: a table ten times larger has larger groups when keys keep collecting rows.
- **Policy compatibility:** a warning when the two fingerprints were fitted under different
  disclosure policies, because their stored summaries are coarsened differently and small
  distances may be artefacts.
- **Errors:** a matched target whose distance cannot be computed makes the comparison
  *inconclusive*. `drift.passed` is then false even if `drift.drifted` is false.

| Attribute | Meaning |
| --- | --- |
| `drifted` | The schema changed, or at least one target drifted under the decision rule. |
| `passed` | No drift and every matched target could be compared. |
| `inconclusive` | Some matched targets could not be compared (see `errors`). |
| `decision` | The rule, `q`, the number of targets tested and rejected, and the p-value cut. |
| `p_values`, `noise_thresholds` | Per target: the approximate p-value and the two-sample 95% noise threshold. |
| `drifted_targets`, `drifted_columns`, `drifted_pairs` | What moved. |
| `column_ranking()`, `pair_ranking()` | Localisation, worst first. |

## The decision rule

Two fingerprints of two independent samples of the *same* population never agree exactly. Two
effects make naive per-target checks flag drift that is not there:

- **Both samples are noisy.** A target's stored tolerance covers the sampling noise of one
  sample, but a comparison carries the noise of two.
- **Many targets are tested at once.** Each tolerance is roughly a 95% bound, so among 100 to
  500 targets a few exceed it by chance.

`compare` handles both:

1. **Two-sample noise threshold.** Each stored target keeps its bootstrap noise floor and the
   row counts it was measured at. From it, `compare` derives the target's noise per unit of
   `sqrt(1/n)` (averaged over the two fingerprints) and rescales it to the row counts of the two
   fingerprints being compared: `noise95 = u * sqrt(1/n_a + 1/n_b)`. Comparing two large
   snapshots therefore uses a tighter threshold than comparing two small ones.
2. **Approximate p-values.** The distance is compared with a calibrated normal approximation of
   that noise: `z = 1.96 * distance / (1.5 * noise95)`, `p = 2 * (1 - Phi(z))`. The factor 1.5
   was set from repeated comparisons of independent samples of one population. A distance at or
   below the metric's default tolerance (for example 0.05) is never drift, however large the
   samples.
3. **Benjamini-Hochberg.** The p-values of all matched targets are tested together at a
   false-discovery rate `q`. The targets it rejects are the drifted ones. When nothing has
   changed, the chance of flagging anything at all is about `q`.

Each target's `tolerance` in the report is the decision distance this rule implies (the noise
threshold widened for the number of targets tested), so `distance / tolerance > 1` exactly for
the drifted targets.

```python
print(drift.decision)
```

```text
{'rule': 'benjamini-hochberg', 'sensitivity': 'standard', 'q': 0.05, 'n_tests': 25, 'n_rejected': 8, 'p_cut': 0.016}
```

The test suite holds the rule to this (`tests/statistical/test_drift_calibration.py`): of 20
pairs of fingerprints fitted on independent samples of one mixed-type population (about 100
matched targets, 2,000 and 10,000 rows), at most one may be flagged at the standard setting,
and a 0.3 sd mean shift on one column, a 0.3 change in one correlation and a new category
holding 10% of rows must each be detected and attributed to the right columns in at least 9 of
10 trials.

## Sensitivity

`sensitivity` sets `q`:

| `sensitivity` | `q` | Use |
| --- | --- | --- |
| `"strict"` | 0.20 | Flags drift most readily; expect occasional false alarms on unchanged data. |
| `"standard"` | 0.05 | Default. Suitable for `--fail-on-drift` in CI. |
| `"lenient"` | 0.01 | Flags only clear changes. |
| a number | that value | Any `0 < q < 1`. |

```python
for level in ("strict", "standard", "lenient"):
    print(level, ectype.compare(fp_oct, fp_nov, sensitivity=level).summary().splitlines()[1].strip())
```

```text
strict 8 of 25 statistics moved beyond sampling noise (sensitivity strict: false-discovery rate 0.2)
standard 8 of 25 statistics moved beyond sampling noise (sensitivity standard: false-discovery rate 0.05)
lenient 7 of 25 statistics moved beyond sampling noise (sensitivity lenient: false-discovery rate 0.01)
```

The same names set the sealed verdict of [`validate`](06-validating.md#the-sealed-verdict).

## Drift localisation

A table with many columns can show dozens of drifted targets for one underlying change. The
rankings point you at the cause:

- **Columns** are scored by the sum of normalised exceedance (`distance / tolerance - 1`) over
  their drifted single-column targets.
- **Pairs** are scored the same way over drifted pairwise targets.
- Each column also reports `pair_share`, half the exceedance of drifted pairs it belongs to. It
  is shown for context and does not enter the column score, so a column that merely partners a
  drifted column is not blamed for it.

```python
for row in drift.column_ranking()[:3]:
    print(row)
for row in drift.pair_ranking()[:2]:
    print(row)
```

```text
{'column': 'session_minutes', 'score': 3.5400161306405376, 'n_drifted': 4, 'pair_share': 0.7720688596119889, 'targets': ['univariate.ks:session_minutes', 'univariate.mean_std:session_minutes', 'univariate.tail:session_minutes', 'univariate.wasserstein:session_minutes'], 'schema': []}
{'column': 'pages_viewed', 'score': 1.3201981701384318, 'n_drifted': 3, 'pair_share': 0.0, 'targets': ['univariate.ks:pages_viewed', 'univariate.mean_std:pages_viewed', 'univariate.wasserstein:pages_viewed'], 'schema': []}
{'columns': ['device', 'session_minutes'], 'score': 1.5441377192239778, 'n_drifted': 1, 'targets': ['bivariate.correlation_ratio:device|session_minutes']}
```

## Compare on the command line

```bash
ectype compare sessions-oct.dfp sessions-nov.dfp --html drift.html --json drift.json
ectype compare sessions-oct.dfp sessions-oct.dfp --fail-on-drift
ectype compare sessions-oct.dfp sessions-nov.dfp --fail-on-drift  # exit 1
ectype compare sessions-oct.dfp sessions-nov.dfp --sensitivity lenient --fail-on-drift  # exit 1
```

Comparing a fingerprint with itself prints:

```text
No drift found  7327351ef0de -> 7327351ef0de
  0 of 25 statistics moved beyond sampling noise (sensitivity standard: false-discovery rate 0.05)
RESULT: NO DRIFT
```

`compare` prints the summary and one result line: `RESULT: DRIFT`, `RESULT: NO DRIFT`, or
`RESULT: INCONCLUSIVE` when some targets could not be compared and the rest show no drift.
`--sensitivity strict|standard|lenient` (or a number between 0 and 1) sets the false-discovery
rate (`q` in the JSON report); `--json` and
`--html` write the full report, including each target's p-value.

## Exit codes

Without `--fail-on-drift`, `compare` reports and exits 0 whatever it finds, which suits
exploratory use. With it, the command fails closed: an inconclusive comparison is not evidence of
"no drift", so it exits 1 as well.

| Exit code | Meaning |
| --- | --- |
| 0 | No drift, or any result without `--fail-on-drift`. |
| 1 | With `--fail-on-drift`: drift was found or the comparison was inconclusive. |
| 2 | Usage error, for example a missing input file or an unknown `--sensitivity`. |
| 3 | Library error, for example a corrupt or tampered fingerprint. |

## Drift checks in CI

To watch a dataset, keep a reference fingerprint (it holds no rows, so it can live in the
repository), fit each new snapshot with the **same policy** as the reference, and compare.
Fitting under a different disclosure policy coarsens the stored summaries differently, and the
report warns about it.

```python
snapshot(seed=3).write_parquet("sessions-dec.parquet")   # a new sample, same behaviour
nov_df.write_parquet("sessions-nov.parquet")
```

```bash
ectype profile sessions-dec.parquet -o sessions-dec.dfp --name sessions
ectype compare sessions-oct.dfp sessions-dec.dfp --fail-on-drift --json drift.json
ectype profile sessions-nov.parquet -o sessions-nov-cli.dfp --name sessions
ectype compare sessions-oct.dfp sessions-nov-cli.dfp --fail-on-drift  # exit 1
```

```text
wrote sessions-dec.dfp
  1500 rows x 4 columns, policy=standard, targets=15 calibration + 10 sealed
  joint model: chain_copula (effort="balanced", the default)
  …
No drift found  7327351ef0de -> eb24fc96dace
  0 of 25 statistics moved beyond sampling noise (sensitivity standard: false-discovery rate 0.05)
wrote drift.json
RESULT: NO DRIFT
…
Drift DETECTED  7327351ef0de -> e6808b6c5709
  8 of 25 statistics moved beyond sampling noise (sensitivity standard: false-discovery rate 0.05)
…
RESULT: DRIFT
```

December comes from the same process as October and passes; November's change is caught. A
fresh sample still differs from the reference on every target, and one or two targets usually
sit near or past their own stored tolerance, but no difference is beyond what the noise of two
samples explains across 25 targets. With the standard setting, about 1 comparison in 20 or fewer
between unchanged snapshots fails; choose `"lenient"` if even that is too many for a nightly job,
or `"strict"` when missing a change costs more than a false alarm.

### A CI step

This GitHub Actions workflow fingerprints today's extract and compares it with a reference
fingerprint committed to the repository. The job fails when `ectype compare --fail-on-drift`
exits non-zero.

```yaml
# .github/workflows/data-drift.yml
name: data drift
on:
  schedule: [{cron: "0 6 * * *"}]
  workflow_dispatch:

jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install ectype-data
      - name: Export today's snapshot
        run: python scripts/export_sessions.py --out sessions-today.parquet
      - name: Fingerprint the snapshot
        run: ectype profile sessions-today.parquet -o sessions-today.dfp --name sessions
      - name: Compare with the reference
        run: |
          ectype compare reference/sessions.dfp sessions-today.dfp \
            --fail-on-drift --sensitivity standard --json drift.json --html drift.html
      - name: Keep the report
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: drift-report
          path: |
            drift.json
            drift.html
```

The `if: always()` step uploads the report even when the check fails, so you can see which
columns moved. When a change is expected and accepted, replace `reference/sessions.dfp` with the
new fingerprint in a reviewed commit.

Next: [Calibration](08-calibration.md).
