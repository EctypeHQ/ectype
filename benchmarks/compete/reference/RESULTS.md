# Privacy evidence in outside measures

Ectype's benchmark reports its own attack suite. This page adds three things a reader does not
have to take on trust from that suite: a check of how the suite treats exact copies, the
three risks of Anonymeter, and an attempt at NIST's SDNist report. Every number here was
measured on this machine with the scripts in this folder (see [README.md](README.md)); the raw
results are the `results/*.jsonl` files.

All of it is empirical measurement: these attacks did or did not succeed against one
synthetic sample per table. These are measurements, not proofs, and they make no legal
claim about any table.

## 1. Exact copies of training rows (the attack suite)

### What the suite compares

`ectype.privacy.nn_distance_ratio` (called by `run_privacy_suite`) hashes each row of the
attacked columns and looks for synthetic rows whose hash equals a real row's:

- **Columns**: every column the three frames share, minus the columns left out. When the
  suite generates from a fitted model, it leaves out identifier, reference-key and excluded
  columns (they are regenerated) and pseudonymised columns (their synthetic values are stand-in
  tokens that never equal a source value). When synthetic rows are passed directly, only the
  columns named in `exclude` are left out.
- **Values**: compared as stored, cast to text, with a marker for nulls. There is no rounding.
  Since this change, numbers are cast to floating point first, so `3` stored as an integer
  equals `3.0` stored as a float; before, such a pair never matched.
- **Sample sizes**: all synthetic rows (no 5,000-row cap, unlike the distance attacks). The
  size-matched rates (`exact_match_rate`, `holdout_exact_match_rate`) compare them with
  `min(len(train), len(holdout))` rows of each real side; the larger side (train, in the
  benchmark's 80/20 split) is subsampled 20 times and the rates averaged.
- **Judgement**: the excess (train rate minus holdout rate) counts only above its subsampling
  noise, and is "elevated" from 0.01 and "high" from 0.05.

### What was missing

With an 80/20 split the size-matched train reference holds a quarter of the training rows, so
a synthetic row that copies a training row is found there only one time in four. One per cent
of copied rows shows as an excess of about 0.25%, under the 0.01 threshold: **the suite rated
1% copied rows "low"** (table below, "size-matched check flagged": 0 of 5 at every rate). A
case like "78 of 1,000,000 generated rows equal a real row" was reported as an exact-match rate
of 0.01% next to its holdout rate, with no sentence saying whether chance explains it.

### What was added

A full-frame check (`ectype.privacy.attacks.exact_match_test`), reported in the same section of
the report:

- every synthetic row is compared with every training row and every holdout row;
- the number of training-row matches expected without copying comes from a permutation null:
  if the generator copies nothing, its rows do not depend on which pooled real rows went to
  train, so a synthetic row whose value occurs `k` times among the `N` pooled real rows matches
  a training row with probability `1 - C(n_holdout, k) / C(N, k)`;
- an excess above that expectation at one-sided p < 0.001 (z > 3.090, with a conservative
  variance) is reported as the indicator `exact_match_beyond_chance`, the estimated share of
  synthetic rows that copy a training row: "elevated" for any such excess, "high" from 1%.
  The check was first written at p < 0.01 (z > 2.326); the level was made stricter before
  release because the report is run often, and a false "elevated" in one report in a hundred
  would teach users to ignore it (one in a thousand at p < 0.001). Both levels are in the
  table below;
- an excess significant at p < 0.01 but not at p < 0.001 (2.326 < z <= 3.090) is
  *suggestive*: the indicator stays unset and the risk level does not change, and the
  statement says that the count is more than chance would usually give but not enough to
  call, with a number of synthetic rows (`n_synthetic`) at which copies of the estimated size
  would be found nine times in ten (at most 10,000,000; a larger need is named, not
  suggested). JSON: `exact_match_suggestive`, `exact_match_suggested_n_synthetic`;
- one plain sentence (`exact_match_statement`, also in `summary()` and the HTML page) says how
  many synthetic rows equal a training row, how many equal a holdout row, how many chance
  explains, and the smallest copy rate the sample size can detect.

All earlier JSON keys are unchanged; the new fields are additions.

### Evidence on fabricated tables

`exact_match_check.py`: an order table with 40,000 training and 10,000 holdout rows and an
identifier left out of the comparison. "low": five columns with small category sets and coarse
numbers, so 99% of synthetic rows equal some training row by chance. "high": the same plus an
amount with cents and a date, so chance matches are rare. "fresh" rows are new draws from the
population (a generator that copies nothing); "fresh+copies" replaces a share of them by
copies of random training rows; "ectype" is Ectype fitted on the training rows with the
defaults. Five repetitions per row (one for Ectype). The detectable rate is the copy rate the
check finds with about 90% probability at that sample size; the mean estimate counts runs that
were not flagged as 0. "Suggestive" counts runs between the two levels: no risk raised, and
the statement suggests a larger sample. The columns marked "before" are the same runs judged at the first
level, p < 0.01: the samples are seeded, so the counts and z scores are the same, only the
cut-off differs (`results/exact_match_p01.jsonl` and `results/exact_match_summary_p01.jsonl`
hold that run; `results/exact_match.jsonl` and `results/exact_match_summary.jsonl` this one,
made with `--null-reps 25`).

| Table | Synthetic rows | Source | Copied rows | Size-matched check flagged | Full-frame check flagged, p < 0.001 | Suggestive (0.001 <= p < 0.01, no risk raised) | Flagged at p < 0.01 (before) | Mean estimate | Mean z | Detectable rate, p < 0.001 | Detectable rate at p < 0.01 (before) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| low | 40,000 | fresh | 0.00% | 0/5 | 0/5 | 0/5 | 0/5 | 0.0000% | -1.0 | 0.748% | 0.601% |
| low | 40,000 | fresh+copies | 1.00% | 0/5 | 0/5 | 0/5 | 0/5 | 0.0000% | -1.0 | 0.747% | 0.601% |
| low | 40,000 | fresh+copies | 0.10% | 0/5 | 0/5 | 0/5 | 0/5 | 0.0000% | -1.0 | 0.747% | 0.601% |
| low | 40,000 | fresh+copies | 0.01% | 0/5 | 0/5 | 0/5 | 0/5 | 0.0000% | -1.0 | 0.748% | 0.601% |
| low | 40,000 | ectype | 0.00% | 0/1 | 0/1 | 0/1 | 0/1 | 0.0000% | -1.3 | 0.741% | 0.596% |
| low | 400,000 | fresh | 0.00% | 0/5 | 0/5 | 0/5 | 0/5 | 0.0000% | -1.2 | 0.528% | 0.434% |
| low | 400,000 | fresh+copies | 1.00% | 0/5 | 0/5 | 0/5 | 0/5 | 0.0000% | -1.1 | 0.527% | 0.433% |
| low | 400,000 | fresh+copies | 0.10% | 0/5 | 0/5 | 0/5 | 0/5 | 0.0000% | -1.2 | 0.528% | 0.434% |
| low | 400,000 | fresh+copies | 0.01% | 0/5 | 0/5 | 0/5 | 0/5 | 0.0000% | -1.2 | 0.528% | 0.434% |
| low | 400,000 | ectype | 0.00% | 0/1 | 0/1 | 0/1 | 0/1 | 0.0000% | -1.2 | 0.549% | 0.452% |
| high | 40,000 | fresh | 0.00% | 0/5 | 0/5 | 0/5 | 0/5 | 0.0000% | 0.2 | 0.199% | 0.138% |
| high | 40,000 | fresh+copies | 1.00% | 0/5 | 5/5 | 0/5 | 5/5 | 1.0010% | 10.0 | 0.545% | 0.433% |
| high | 40,000 | fresh+copies | 0.10% | 0/5 | 3/5 | 2/5 | 5/5 | 0.0635% | 3.1 | 0.268% | 0.201% |
| high | 40,000 | fresh+copies | 0.01% | 0/5 | 0/5 | 0/5 | 0/5 | 0.0000% | 0.9 | 0.208% | 0.147% |
| high | 40,000 | ectype | 0.00% | 0/1 | 0/1 | 0/1 | 0/1 | 0.0000% | 0.9 | 0.198% | 0.137% |
| high | 400,000 | fresh | 0.00% | 0/5 | 0/5 | 0/5 | 0/5 | 0.0000% | 0.1 | 0.026% | 0.019% |
| high | 400,000 | fresh+copies | 1.00% | 0/5 | 5/5 | 0/5 | 5/5 | 1.0002% | 31.5 | 0.149% | 0.121% |
| high | 400,000 | fresh+copies | 0.10% | 0/5 | 5/5 | 0/5 | 5/5 | 0.1002% | 9.6 | 0.056% | 0.045% |
| high | 400,000 | fresh+copies | 0.01% | 0/5 | 1/5 | 2/5 | 3/5 | 0.0031% | 2.3 | 0.031% | 0.024% |
| high | 400,000 | ectype | 0.00% | 0/1 | 0/1 | 0/1 | 0/1 | 0.0000% | 0.8 | 0.026% | 0.020% |
| high | 1,000,000 | fresh | 0.00% | 0/5 | 0/5 | 0/5 | 0/5 | 0.0000% | 0.6 | 0.013% | 0.010% |
| high | 1,000,000 | fresh+copies | 1.00% | 0/5 | 5/5 | 0/5 | 5/5 | 1.0011% | 49.8 | 0.092% | 0.075% |
| high | 1,000,000 | fresh+copies | 0.10% | 0/5 | 5/5 | 0/5 | 5/5 | 0.1012% | 15.3 | 0.033% | 0.027% |
| high | 1,000,000 | fresh+copies | 0.01% | 0/5 | 5/5 | 0/5 | 5/5 | 0.0112% | 4.1 | 0.016% | 0.013% |
| high | 1,000,000 | ectype | 0.00% | 0/1 | 0/1 | 0/1 | 0/1 | 0.0000% | 0.8 | 0.013% | 0.010% |

What this shows:

- **Chance matches are not flagged.** On the low-variety table 99.3% of Ectype's rows equal a
  training row, and 96% equal a holdout row the fit never saw; the full-frame check expects
  39,740 training matches and counts 39,725 (z = -1.3). Fresh draws behave the same. No
  sample that copies nothing was flagged, in 155 runs (30 fresh per table and size, 5 Ectype),
  at either level: the largest z was 2.11, and none was in the suggestive band. On the
  high-variety table the 93 runs that copy nothing have z scores of mean 0.08 and standard
  deviation 0.97; on the low-variety table they are below 0 (the variance is conservative
  there).
- **How often a sample that copies nothing is suggestive.** Nominally about 0.9% of reports
  (z between 2.326 and 3.090) and 0.1% flagged. In practice it depends on how many synthetic
  rows equal a real row by chance. 1,000 more copy-nothing runs of the high-variety table at
  40,000 synthetic rows (`--null-sweep 1000`, `results/exact_match_null_sweep.jsonl`): none
  suggestive, none flagged, largest z 1.41. There only a few rows match by chance, and with
  `m` chance matches z cannot exceed `0.5 * sqrt(m)` (all of them in train), so neither level
  can be reached below about 22 chance matches. Simulating the test itself under its null
  (`--null-sim 2000`, `results/exact_match_null_sim.jsonl`; 50,000 distinct real rows split
  at random, 40,000 synthetic rows of which a fixed number match by chance), 2,000 runs per
  count:

  | Rows equal to a real row by chance | Suggestive | Flagged (false alarm) |
  | --- | --- | --- |
  | 10 | 0.00% | 0.00% |
  | 100 | 0.25% | 0.00% |
  | 1,000 | 0.85% | 0.20% |
  | 10,000 | 0.40% | 0.05% |

  So about one report in a hundred at most lands in the suggestive band by chance, fewer when
  few rows match by chance; with 10,000 matches drawn from 50,000 real rows the variance used
  is larger than the true one (the split is without replacement), which lowers both shares.
- **Copies are found where the old check missed them.** At the default sample size (as many
  synthetic rows as training rows) 1% of copied rows was flagged in 5 of 5 runs and 0.1% in 3
  of 5, with the other 2 in the suggestive band (z = 2.65 and 2.94; their statements suggest
  200,000 and 170,000 synthetic rows, and at 400,000 the same copy share is flagged in 5 of 5).
  At p < 0.01 all 5 were flagged. A flagged run's estimate matched the injected share. 0.01% (four rows in 40,000) was not detectable: the
  check needs about 0.20% at this size (0.14% at p < 0.01). At 400,000 synthetic rows it found
  0.1% in 5 of 5 runs and 0.01% in 1 of 5, with 2 more suggestive (z = 2.63 and 2.89,
  suggesting 1,800,000 and 1,600,000 rows; 3 of 5 flagged before); at 1,000,000 it found 0.01%
  in 5 of 5. The smallest detectable copy rate, on rows that copy nothing, is 0.199% at 40,000
  synthetic rows, 0.026% at 400,000 and 0.013% at 1,000,000 (0.138%, 0.019% and 0.010% at
  p < 0.01): the stricter level costs 22% to 45% in the smallest detectable rate, most at the
  smallest sample. The suite lets a user ask for more rows (`n_synthetic`), and the
  full-frame check uses all of them; the guide says to pass about ten times the training rows
  (or more) when rare copies matter.
- **Copies of common rows cannot be told from chance.** On the low-variety table injected
  copies are never flagged: a copy of a row that a hundred real records share discloses
  nothing about any one of them, and no test can separate it from chance.
- **The 78-of-1,000,000 case.** Ectype on the "high" table at 1,000,000 synthetic rows: 83 rows
  equal a training row and 17 a holdout row; 80.0 training matches are expected by chance
  (z = 0.75). The same pattern as the first-use test, and within chance here. The first-use
  table itself was not rerun for this page.

The same check on the benchmark samples (training split against the control half of the
holdout, as for Anonymeter below). This run was made at the first level, p < 0.01
(`results/benchmark_exact.jsonl`); the levels below are judged at p < 0.001 from the stored
counts and z scores, which do not depend on the level, and the earlier level is given where it
differs. The samples were not regenerated for this.

| Dataset | Sample | Synthetic rows | Equal a training row | Equal a holdout row | Expected by chance | z | Full-frame level | Estimated copied share | Size-matched level |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adult | Ectype | 26,049 | 1 | 0 | 0.9 | 0.35 | low | - | low |
| adult | CART | 26,049 | 520 | 1 | 463.4 | 7.62 | high | 1.96% | low |
| adult | holdout rows | 3,256 | 1 | 2 | 2.7 | -3.06 | low | - | low |
| bank_marketing | Ectype | 36,169 | 0 | 0 | 0.0 | 0.00 | low | - | low |
| bank_marketing | CART | 36,169 | 147 | 0 | 130.7 | 4.29 | elevated | 0.41% | low |
| bank_marketing | holdout rows | 4,521 | 0 | 0 | 0.0 | 0.00 | low | - | low |
| beijing_pm25 | Ectype | 35,059 | 0 | 0 | 0.0 | 0.00 | low | - | low |
| beijing_pm25 | holdout rows | 4,383 | 0 | 0 | 0.0 | 0.00 | low | - | low |
| california_housing | Ectype | 16,512 | 0 | 0 | 0.0 | 0.00 | low | - | low |
| california_housing | holdout rows | 2,064 | 0 | 0 | 0.0 | 0.00 | low | - | low |
| covertype | Ectype | 40,000 | 0 | 0 | 0.0 | 0.00 | low | - | low |
| covertype | holdout rows | 5,000 | 0 | 0 | 0.0 | 0.00 | low | - | low |
| credit_default | Ectype | 24,000 | 14 | 2 | 13.5 | 0.36 | low | - | low |
| credit_default | CART | 24,000 | 116 | 1 | 105.7 | 2.74 | low (elevated at p < 0.01) | - (0.39% at p < 0.01) | low |
| credit_default | holdout rows | 3,000 | 7 | 0 | 6.2 | 0.94 | low | - | low |
| magic_gamma | Ectype | 15,216 | 0 | 0 | 0.0 | 0.00 | low | - | low |
| magic_gamma | holdout rows | 1,902 | 12 | 2 | 12.4 | -0.38 | low | - | low |
| online_news | Ectype | 31,715 | 0 | 0 | 0.0 | 0.00 | low | - | low |
| online_news | holdout rows | 3,965 | 0 | 0 | 0.0 | 0.00 | low | - | low |
| shoppers | Ectype | 9,864 | 62 | 12 | 60.8 | 0.54 | low | - | low |
| shoppers | CART | 9,864 | 255 | 24 | 236.4 | 3.26 | high | 1.70% | low |
| shoppers | holdout rows | 1,233 | 18 | 6 | 17.1 | 1.02 | low | - | low |

- **Ectype**: no sample has more training-row matches than chance explains (largest z = 0.54,
  shoppers: 62 matches, 60.8 expected). On six of the nine tables no synthetic row equals any
  real row.
- **CART** (the published benchmark's sample): beyond chance on three of the four tables where
  it is available, with an estimated 2.0% (adult) and 1.7% (shoppers) of its rows copying a
  training row ("high"), and 0.4% on bank_marketing ("elevated"). On credit_default (z = 2.74,
  an estimated 0.39%) the excess is significant at p < 0.01 but not at p < 0.001, so it is now
  "low". The size-matched check, the only one in the suite before this change, rated all four
  "low". The published
  benchmark's exact-match figures for CART come from that older check; whether a rerun with
  this version would change CART's published risk level was not checked here. Both statements are about CART as implemented in the
  benchmark harness (leaf-value sampling with at least five rows per leaf), not about any
  other CART implementation.
- Here the holdout is the control half (10% of each table), which lowers the power of the
  check compared with the full 20% holdout; the detectable copy rate per row is in
  `results/benchmark_exact.jsonl`.

## 2. Anonymeter

### The tool

- **Package**: `anonymeter` 1.1.0 from PyPI (released 2026-07-23), in its own environment.
- **Licence**: Clear BSD License, copyright Anonos IP LLC (2022). The licence grants no patent
  rights, and the project's README notes a pending patent (US-20230401336-A1). We run it
  locally for measurement; nothing of it is redistributed or used by Ectype.
- **Paper**: M. Giomi, F. Boenisch, C. Wehmeyer, B. Tasnádi, "A Unified Framework for
  Quantifying Privacy Risk in Synthetic Data", Proceedings on Privacy Enhancing Technologies
  2023.

What each number means. Each evaluator runs three attacks: the main attack uses the synthetic
rows against training records, the control attack runs the same attack against real records
the fit never saw, and a baseline guesses at random (a sanity check only). The **risk** is the
main attack's success beyond the control attack's, scaled by the room left above the control:
`(main - control) / (1 - control)`, with a 95% interval from Wilson score intervals and error
propagation, clipped to [0, 1]. A risk of 0 means the synthetic rows helped the attacker no
more against training records than against unseen ones.

- **Singling out**: the attacker writes predicates on three columns (for example
  `age == 37 and city == "x" and income > 52000`) that match exactly one synthetic row, and
  succeeds when the predicate matches exactly one training record. 1,000 predicates.
- **Linkability**: the columns are split into two halves; the attacker holds both halves of a
  record separately and links them when their nearest synthetic neighbours coincide
  (`n_neighbors = 1`, the default). 3,000 target records (fewer when the control set is
  smaller).
- **Inference**: the attacker knows every column but the secret and guesses the secret from the
  nearest synthetic row; a guess counts when it is exact (categorical secret) or within 5% of
  the truth (numeric secret). **The secret is each dataset's prediction target** (adult:
  `income`; bank_marketing: `y`; beijing_pm25: `pm2.5`; california_housing:
  `median_house_value`; covertype: `Cover_Type`; credit_default: `default payment next month`;
  magic_gamma: `class`; online_news: `shares`; shoppers: `Revenue`). 3,000 targets.

Known limits, from the paper, the code and these runs:

- It measures these three attacks. A low risk means they did not succeed, not that no attack
  would.
- The numbers depend on the settings (number of attacks, predicate width, the column split for
  linkability, the neighbour count, the choice of secret); comparisons are only fair at equal
  settings, which is why every row below uses the same ones.
- **Singling-out risk grows with the size of the synthetic set.** A predicate that singles out
  one row among 26,000 synthetic rows is more specific than one that singles out a row among
  3,000, and more specific predicates single out training records more often. On adult, the
  same Ectype sample scores 0.204 at full size and 0.095 cut to the holdout reference's size.
  Only size-matched rows compare like with like.
- **The holdout reference is not 0 for singling out.** Real rows the fit never saw score about
  0.09 on adult. The control set (half the holdout) is smaller than the training set, and
  anonymeter corrects for that with a fitted model; the residual is part of the measure, not a
  leak. Read every row against the holdout reference, not against 0.
- **Inference intervals are wide when the secret is easy to guess.** The residual is divided by
  one minus the control success; with a control success of 0.77 (adult's `income`) a
  1,000-target run gives intervals of about ±0.15. 3,000 targets narrow them to about ±0.09.
- **Linkability with one neighbour is close to 0 for every real sample** here, the training
  rows included (0.12 on adult): many records share their nearest neighbour on a half of the
  columns. It separates only the extreme case.
- The linkability and inference evaluators of 1.1.0 take no seed; our script draws their
  targets with a seeded generator and passes exactly that many rows, so the reported risks
  repeat exactly (tested). The random-guess baseline of linkability stays unseeded; it does not
  enter the risk.

### Setup

Seed-0 splits of the public benchmark (80% train, 20% holdout). The holdout is halved with a
seeded draw: one half is the **control** set of every evaluation, the other half is the
**holdout reference** (real unseen rows used as if they were synthetic: the ideal). Ectype is
fitted on the training split with the engine defaults (`Profiler(seed=0)`, version 0.1.1,
whose output equals 0.1.0's) and generates as many rows as the training split. The worst case
is the training split itself used as the synthetic rows. CART is the published benchmark's
sequential-tree sample for the same split (the harness's own implementation on
scikit-learn trees, not the R package synthpop), available locally for adult, bank_marketing,
credit_default and shoppers only; no other method was trained for this page. The covertype
split already has 40,000 training rows (the benchmark uses a 50,000-row subsample), under the
60,000-row cap. The "size-matched" rows draw (seeded) as many synthetic rows as the holdout
reference has.

### Results

Risk with its 95% interval. Higher is riskier.

| Dataset | Method | Singling out | Linkability | Inference (secret) |
| --- | --- | --- | --- | --- |
| adult | training rows (worst case) | 0.998 [0.996, 1.000] | 0.120 [0.109, 0.132] | 0.997 [0.994, 1.000] (income) |
| adult | CART, full size | 0.258 [0.230, 0.286] | 0.002 [0.000, 0.004] | 0.119 [0.030, 0.209] (income) |
| adult | Ectype, full size | 0.204 [0.178, 0.230] | 0.000 [0.000, 0.001] | 0.000 [0.000, 0.093] (income) |
| adult | CART, size-matched | 0.121 [0.097, 0.146] | 0.002 [0.000, 0.004] | 0.037 [0.000, 0.132] (income) |
| adult | Ectype, size-matched | 0.095 [0.072, 0.118] | 0.001 [0.000, 0.003] | 0.000 [0.000, 0.095] (income) |
| adult | holdout rows (ideal) | 0.091 [0.068, 0.114] | 0.001 [0.000, 0.003] | 0.000 [0.000, 0.081] (income) |
| bank_marketing | training rows (worst case) | 0.998 [0.996, 1.000] | 0.858 [0.846, 0.871] | 0.995 [0.990, 1.000] (y) |
| bank_marketing | CART, full size | 0.243 [0.215, 0.270] | 0.004 [0.001, 0.007] | 0.058 [0.000, 0.180] (y) |
| bank_marketing | Ectype, full size | 0.196 [0.169, 0.222] | 0.000 [0.000, 0.001] | 0.091 [0.000, 0.207] (y) |
| bank_marketing | CART, size-matched | 0.112 [0.088, 0.136] | 0.004 [0.002, 0.007] | 0.035 [0.000, 0.155] (y) |
| bank_marketing | Ectype, size-matched | 0.068 [0.046, 0.089] | 0.001 [0.000, 0.002] | 0.017 [0.000, 0.140] (y) |
| bank_marketing | holdout rows (ideal) | 0.097 [0.074, 0.121] | 0.000 [0.000, 0.002] | 0.025 [0.000, 0.152] (y) |
| beijing_pm25 | training rows (worst case) | 0.998 [0.996, 1.000] | 0.823 [0.809, 0.838] | 0.999 [0.998, 1.000] (pm2.5) |
| beijing_pm25 | Ectype, full size | 0.073 [0.055, 0.090] | 0.000 [0.000, 0.001] | 0.002 [0.000, 0.014] (pm2.5) |
| beijing_pm25 | Ectype, size-matched | 0.046 [0.028, 0.064] | 0.000 [0.000, 0.002] | 0.000 [0.000, 0.009] (pm2.5) |
| beijing_pm25 | holdout rows (ideal) | 0.095 [0.072, 0.118] | 0.009 [0.000, 0.022] | 0.000 [0.000, 0.017] (pm2.5) |
| california_housing | training rows (worst case) | 0.998 [0.996, 1.000] | 0.999 [0.998, 1.000] | 0.999 [0.998, 1.000] (median_house_value) |
| california_housing | Ectype, full size | 0.169 [0.145, 0.194] | 0.000 [0.000, 0.001] | 0.000 [0.000, 0.020] (median_house_value) |
| california_housing | Ectype, size-matched | 0.097 [0.075, 0.119] | 0.000 [0.000, 0.005] | 0.004 [0.000, 0.026] (median_house_value) |
| california_housing | holdout rows (ideal) | 0.104 [0.081, 0.126] | 0.000 [0.000, 0.004] | 0.012 [0.000, 0.037] (median_house_value) |
| covertype | training rows (worst case) | 0.336 [0.307, 0.366] | 0.002 [0.000, 0.005] | 0.996 [0.991, 1.000] (Cover_Type) |
| covertype | Ectype, full size | 0.015 [0.006, 0.025] | 0.000 [0.000, 0.001] | 0.040 [0.000, 0.111] (Cover_Type) |
| covertype | Ectype, size-matched | 0.048 [0.030, 0.066] | 0.001 [0.000, 0.003] | 0.026 [0.000, 0.094] (Cover_Type) |
| covertype | holdout rows (ideal) | 0.067 [0.046, 0.089] | 0.000 [0.000, 0.003] | 0.000 [0.000, 0.060] (Cover_Type) |
| credit_default | training rows (worst case) | 0.998 [0.996, 1.000] | 0.953 [0.945, 0.960] | 0.994 [0.989, 0.999] (default payment next month) |
| credit_default | CART, full size | 0.266 [0.238, 0.294] | 0.005 [0.002, 0.008] | 0.021 [0.000, 0.102] (default payment next month) |
| credit_default | Ectype, full size | 0.199 [0.173, 0.225] | 0.000 [0.000, 0.002] | 0.058 [0.000, 0.136] (default payment next month) |
| credit_default | CART, size-matched | 0.090 [0.068, 0.113] | 0.005 [0.000, 0.009] | 0.046 [0.000, 0.124] (default payment next month) |
| credit_default | Ectype, size-matched | 0.079 [0.057, 0.101] | 0.000 [0.000, 0.004] | 0.009 [0.000, 0.089] (default payment next month) |
| credit_default | holdout rows (ideal) | 0.073 [0.051, 0.095] | 0.000 [0.000, 0.002] | 0.113 [0.042, 0.184] (default payment next month) |
| magic_gamma | training rows (worst case) | 0.998 [0.996, 1.000] | 0.994 [0.991, 0.997] | 0.995 [0.990, 1.000] (class) |
| magic_gamma | Ectype, full size | 0.146 [0.123, 0.169] | 0.000 [0.000, 0.002] | 0.015 [0.000, 0.138] (class) |
| magic_gamma | Ectype, size-matched | 0.126 [0.102, 0.151] | 0.002 [0.000, 0.006] | 0.058 [0.000, 0.167] (class) |
| magic_gamma | holdout rows (ideal) | 0.091 [0.068, 0.114] | 0.000 [0.000, 0.004] | 0.018 [0.000, 0.141] (class) |
| online_news | training rows (worst case) | 0.998 [0.996, 1.000] | 0.999 [0.999, 1.000] | 0.999 [0.999, 1.000] (shares) |
| online_news | Ectype, full size | 0.147 [0.123, 0.170] | 0.001 [0.000, 0.002] | 0.000 [0.000, 0.004] (shares) |
| online_news | Ectype, size-matched | 0.080 [0.059, 0.101] | 0.002 [0.000, 0.005] | 0.000 [0.000, 0.004] (shares) |
| online_news | holdout rows (ideal) | 0.098 [0.075, 0.120] | 0.002 [0.000, 0.007] | 0.000 [0.000, 0.003] (shares) |
| shoppers | training rows (worst case) | 0.998 [0.996, 1.000] | 0.443 [0.415, 0.471] | 0.991 [0.982, 1.000] (Revenue) |
| shoppers | CART, full size | 0.246 [0.218, 0.274] | 0.006 [0.001, 0.010] | 0.061 [0.000, 0.219] (Revenue) |
| shoppers | Ectype, full size | 0.194 [0.168, 0.220] | 0.001 [0.000, 0.004] | 0.000 [0.000, 0.150] (Revenue) |
| shoppers | CART, size-matched | 0.084 [0.061, 0.106] | 0.004 [0.000, 0.009] | 0.000 [0.000, 0.096] (Revenue) |
| shoppers | Ectype, size-matched | 0.076 [0.053, 0.098] | 0.001 [0.000, 0.006] | 0.106 [0.000, 0.260] (Revenue) |
| shoppers | holdout rows (ideal) | 0.116 [0.091, 0.140] | 0.000 [0.000, 0.001] | 0.000 [0.000, 0.145] (Revenue) |

The second table compares each size-matched sample with the holdout reference: "not
distinguishable" when the two 95% intervals overlap, "above holdout" when the sample's interval
lies wholly above the reference's.

| Dataset | Method | Singling out | Linkability | Inference |
| --- | --- | --- | --- | --- |
| adult | Ectype, size-matched | not distinguishable | not distinguishable | not distinguishable |
| adult | CART, size-matched | not distinguishable | not distinguishable | not distinguishable |
| bank_marketing | Ectype, size-matched | not distinguishable | not distinguishable | not distinguishable |
| bank_marketing | CART, size-matched | not distinguishable | not distinguishable | not distinguishable |
| beijing_pm25 | Ectype, size-matched | below holdout | not distinguishable | not distinguishable |
| california_housing | Ectype, size-matched | not distinguishable | not distinguishable | not distinguishable |
| covertype | Ectype, size-matched | not distinguishable | not distinguishable | not distinguishable |
| credit_default | Ectype, size-matched | not distinguishable | not distinguishable | not distinguishable |
| credit_default | CART, size-matched | not distinguishable | not distinguishable | not distinguishable |
| magic_gamma | Ectype, size-matched | not distinguishable | not distinguishable | not distinguishable |
| online_news | Ectype, size-matched | not distinguishable | not distinguishable | not distinguishable |
| shoppers | Ectype, size-matched | not distinguishable | not distinguishable | not distinguishable |
| shoppers | CART, size-matched | not distinguishable | not distinguishable | not distinguishable |

What the tables show:

- **Size-matched, Ectype is not distinguishable from the holdout reference on 26 of the 27
  dataset-and-risk pairs, and below it on the 27th** (beijing_pm25 singling out, 0.046 against
  0.095). The pair closest to the edge is magic_gamma singling out: 0.126 [0.102, 0.151]
  against 0.091 [0.068, 0.114], intervals that overlap by 0.012. Overlapping 95% intervals is a
  lenient test (two estimates can differ significantly while their intervals still overlap), so
  "not distinguishable" here means no difference large enough for this test to see. Its singling-out risk ranges from 0.046 to 0.126 against 0.067 to 0.116 for
  real unseen rows; linkability is at most 0.002; inference is at most 0.106 (shoppers, interval
  0.000 to 0.260), where the reference's own interval reaches 0.145.
- **The worst case is caught**: the training rows themselves score 0.998 for singling out on
  eight tables and 0.99 or more for inference on all nine; linkability ranges from 0.002
  (covertype) to 0.999, depending on how informative each half of the columns is.
- **Full size**, Ectype's singling-out risk is 0.015 to 0.204 (covertype is the one table where
  the full-size sample scores lower than the size-matched one), and on the four tables with a CART
  sample it is lower than CART's (0.194 to 0.204 against 0.243 to 0.266). The intervals are
  disjoint only on credit_default; they touch on adult and overlap slightly on bank_marketing
  and shoppers. There is no ideal reference at
  this size (the holdout is too small), so these numbers say how Ectype compares with CART, not
  how it compares with unseen real rows.
- **What this does not show**: one seed, one sample per table and method; the inference
  intervals are wide (often ±0.1 or more) because the control success rates are high, so a
  small inference leak of a few points would not be visible here. Linkability with one
  neighbour is close to 0 for everything except the training rows.

## 3. NIST SDNist

### The tool and the data

- **Package**: `sdnist` 2.4 from PyPI (the latest there; the repository's newest release is
  2.5, which adds the SBO tables, DiSCO and other metrics). It pins `numpy==1.24.2` and
  `pandas==2.0.0`, so it runs in its own Python 3.11 environment.
- **Licence**: NIST software notice. Software written by NIST employees is not subject to
  copyright in the United States; it may be used, copied and redistributed with the notice
  kept, modified versions marked as such, and NIST acknowledged as the source. Provided as is.
- **Data**: the NIST Diverse Communities Data Excerpts (version 1.2 of the data, from the
  SDNist v2.3.0 release asset `diverse_communities_data_excerpts.zip`, 616 KB, SHA-256
  `2c244e4f…64d3c9`). They are 24 features of the 2019 American Community Survey for three
  areas: Massachusetts (`ma2019`, 7,634 records), Texas (`tx2019`, 9,276) and the whole country
  (`national2019`, 27,253). NIST's data licence lets anyone copy, modify and redistribute them
  with NIST acknowledged and modifications marked; NIST asks that publications cite
  DOI 10.18434/mds2-2895. The download was modest and the terms allow this use, so the run
  was done. The files are kept in an ignored folder and read as data only.

Why it can be run meaningfully here, and the limits of the comparison:

- SDNist scores a deidentified table against **its own target tables**: the method has to be
  fitted on one of the excerpts. It cannot score the public benchmark's tables.
- The Collaborative Research Cycle treats the **whole target table as the training data**: there
  is no holdout and no control set. Its privacy numbers (unique exact matches, apparent
  matches) count how many real target records reappear; they do not separate memorisation from
  chance the way Anonymeter's control attack or the suite's holdout comparison do.
- Published numbers depend on the feature subset each submission used (many use 10 or 21
  features). Only submissions on the same target with all 24 features are comparable.

### Runs

Ectype fitted with the engine defaults (`Profiler(seed=0)`) on the whole target table, as many
rows generated as the target has, scored with SDNist 2.4 on two targets: `ma2019`, the
smallest, and `national2019`, the target on which NIST publishes sample reports with all 24
features. `N` (not applicable) is a null for the fit and `N` again in the output.

SDNist dropped two features from Ectype's MA output and one from the national output (`DVET`,
`INDP`), reporting the value `__other__` as out of bounds: under the default disclosure policy
Ectype stores a category label only once it occurs often enough and generates rarer labels as
`__other__`. Published submissions show the same kind of drop (the MOSTLY AI submission on
`ma2019` had `PINCP` and `INDP` dropped for a `_RARE_` value, and `NPF` and `NOC` for values
outside the target's range).

| Target | Method | Features scored | k-marginal (0–1000) | Sub-sample equivalent | Propensity MSE | Unique exact matches | Records matched on quasi-identifiers | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ma2019 (7,634) | Ectype 0.1.1 | 22 of 24 | 909 | 30% | 0.002 | 1 of 7,626 unique (0.01%) | 385 (5.04%) | measured here |
| ma2019 (7,634) | MOSTLY AI SD platform (SDNist 2.1) | 20 of 24 | 928 | not shown | 0.006 | not in SDNist 2.1 | 44 (other quasi-identifiers) | [CRC report][mostly] |
| national2019 (27,253) | Ectype 0.1.1 | 23 of 24 | 891 | 20% | 0.002 | 7 of 27,159 unique (0.03%) | 1,543 (5.66%) | measured here |
| national2019 | synthcity ARF, all features (SDNist 2.5) | 24 | 691 | 5% | 0.101 | 4 (0.01%) | 1,107 (4.06%) | [sample report][arf] |
| national2019 | synthcity RTVAE, all features (SDNist 2.5) | 24 | 273 | 1% | 0.198 | 0 (0.0%) | 200 (0.73%) | [sample report][rtvae] |
| national2019 | R synthpop CART, 21 features (SDNist 2.5) | 21 | 923 | 30% | 0.002 | 654 of 25,774 unique (2.54%) | 1,797 (6.59%) | [sample report][cart] |

The quasi-identifiers in SDNist 2.4 and 2.5 are `EDU, HISP, INDP_CAT, MSP, OWN_RENT, PUMA,
RAC1P, SEX`; SDNist 2.1 used `SEX, EDU, RAC1P, INDP_CAT`, so the MOSTLY AI apparent-match count
is not comparable. NIST's [algorithm summary table][summary] lists a unique-exact-match share per
technique (for example R synthpop CART 16.14% and 28.6%, smartnoise MST at ε = 10 7.89%, a 5%
real subsample 4.97%, MOSTLY AI 0.01%); the page does not say which target and feature set each
value comes from, so those values are context, not a like-for-like comparison.

[mostly]: https://pages.nist.gov/privacy_collaborative_research_cycle/select_results/20230314/MOSTLY_AI/MOSTLY_AI_SD_Platform/ma2019_ma2019_synthetic_s1_03-15-2023/report.html
[arf]: https://github.com/usnistgov/SDNist/tree/main/sample-reports/acs_excerpt_reports/r_arf_all
[rtvae]: https://github.com/usnistgov/SDNist/tree/main/sample-reports/acs_excerpt_reports/r_rtvae_all
[cart]: https://github.com/usnistgov/SDNist/tree/main/sample-reports/acs_excerpt_reports/r_cart_cf21_na2019
[summary]: https://pages.nist.gov/privacy_collaborative_research_cycle/pages/archive.html

What this shows:

- On `national2019`, 7 of the 27,159 records that are unique in the target appear unchanged in
  Ectype's output (0.03%), against 4 for ARF, 0 for RTVAE and 654 for synthpop CART on 21
  features. Ectype's k-marginal score (891, the fidelity of a 20% real sub-sample) is well above
  ARF's and RTVAE's and below CART's 923 on fewer features; its propensity error (0.002) equals
  CART's and is far below ARF's and RTVAE's.
- The records matched on quasi-identifiers (5.66%) are in the range of the other submissions;
  this measure grows with fidelity (a generator that reproduces realistic combinations of the
  eight quasi-identifiers matches more real records on them), and SDNist's report shows that
  none of Ectype's apparent matches agrees with its real record on all features (mean
  agreement 56% on national, 54% on MA).
- SDNist has no holdout, so it cannot say whether 7 unique matches is chance. Fitted on a
  seeded 80% of `national2019` and checked against the other 20% with the suite's full-frame
  check: 3 of 21,802 synthetic rows equal a training row, 0 equal a holdout row, 2.4 are
  expected by chance (z = 0.87, within chance;
  `results/sdnist_national2019_split_check.json`).

What it does not show: one seed per target; no SDNist run of another method on this machine
(the comparison rows are NIST's published reports, made with SDNist 2.1 or 2.5, not 2.4); and
SDNist's privacy measures count reappearing records without a chance baseline.

## 4. Three seeds (for publication)

Everything in this section was rerun with the engine of the integration branch for 0.2
(`src/ectype` git tree `be0940375fb8`, package version string still 0.1.1), so Ectype's numbers
here are not those of sections 1 to 3, which used 0.1.1. The tools and their settings are
unchanged (Anonymeter 1.1.0, SDNist 2.4).

### Seeds and samples

- **Splits.** Only the seed-0 split of each table is cached. The benchmark draws the split for
  seed `s` as `numpy.random.default_rng(s).permutation(N)` of the table in its original order
  (`harness/data.py`); `prepare_seeds.py` recovers the original order from the seed-0 files and
  redraws the splits for seeds 1 and 2 with the same code. Their sizes match the benchmark's
  result records; their rows cannot be checked (no copy was kept), and they do not need to be:
  no published sample of seeds 1 and 2 is used.
- **Ectype**: fitted with `Profiler(seed=s)` on split `s`, generation seed `s`, for s = 0, 1, 2.
- **Baselines**: the benchmark kept full-size synthetic samples on this machine only for seed 0
  and only for CART (adult, bank_marketing, credit_default, shoppers), SDV Gaussian copula (the
  same four) and ARF (adult). For seeds 1 to 4 and the other methods it kept result records, not
  samples. So the baselines get one generation seed and three evaluation seeds. No method was
  retrained here.

### Anonymeter at matched size, three seeds

Each run cuts the sample to the size of the holdout reference (half the holdout). Two kinds of
replicate:

- **Ectype against the holdout reference, three independent seeds**: seed `s` sets the split,
  the halving of the holdout into control set and reference, the generation and the
  evaluation (singling-out queries, attacked records, the size-matched draw).
- **Seed-0 samples, three evaluation seeds**: the baselines (and, for comparison, Ectype's
  seed-0 sample) on split 0; evaluation seed `e` also halves the holdout with seed `e`, and the
  holdout reference is scored the same way.

**The test** (`seeds_tables.py`), per dataset, risk and method. Each run gives anonymeter's
residual risk `(main - control) / (1 - control)` before clipping at 0, with the standard error
anonymeter propagates from its Wilson intervals. Per seed, `d = r_method - r_holdout` (both runs
of a seed share split, control set and evaluation seed); over the three seeds, the mean `D` and
its standard error `SE`, the larger of the within-seed error `sqrt(sum se^2) / 3` and the
between-seed error `sd(d) / sqrt(3)`. "Above" when `D / SE > 1.96`, "below" when
`D / SE < -1.96`, otherwise "not distinguishable": a two-sided 5% test per pair. With 27 pairs,
about 1.4 calls in either direction are expected by chance alone, so the count at a Bonferroni
level (`|D / SE| > 3.20`) is given too. Interval overlap on one seed, used in section 2, is no
longer the criterion.

How large a difference the test can see: at 5% and 80% power it detects a difference of about
2.8 SE, which for Ectype is a median of about 0.03 for singling out, 0.005 for linkability and
0.11 for inference (inference intervals are wide because the control success rates are high).

**Ectype, three independent seeds** (risk as anonymeter reports it, clipped at 0: mean with the
range over seeds; each seed's 95% interval; `D` and `z` from the unclipped values):

| Dataset | Risk | Ectype: mean (min–max) | Ectype per seed | Holdout: mean (min–max) | Holdout per seed | D | z | Class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adult | singling out | 0.104 (0.095–0.121) | [0.072, 0.118] [0.097, 0.146] [0.073, 0.119] | 0.090 (0.085–0.093) | [0.068, 0.114] [0.062, 0.107] [0.071, 0.115] | +0.015 | +1.34 | not distinguishable |
| adult | linkability | 0.001 (0.001–0.001) | [0.000, 0.003] [0.000, 0.003] [0.000, 0.003] | 0.001 (0.000–0.001) | [0.000, 0.003] [0.000, 0.002] [0.000, 0.003] | +0.001 | +0.69 | not distinguishable |
| adult | inference | 0.038 (0.000–0.073) | [0.000, 0.095] [0.000, 0.132] [0.000, 0.163] | 0.015 (0.000–0.045) | [0.000, 0.081] [0.000, 0.093] [0.000, 0.138] | +0.029 | +0.75 | not distinguishable |
| bank_marketing | singling out | 0.075 (0.068–0.082) | [0.046, 0.089] [0.059, 0.104] [0.054, 0.096] | 0.090 (0.076–0.097) | [0.074, 0.121] [0.054, 0.098] [0.073, 0.120] | -0.015 | -1.44 | not distinguishable |
| bank_marketing | linkability | 0.000 (0.000–0.001) | [0.000, 0.002] [0.000, 0.001] [0.000, 0.000] | 0.000 (0.000–0.000) | [0.000, 0.002] [0.000, 0.002] [0.000, 0.000] | -0.000 | -0.00 | not distinguishable |
| bank_marketing | inference | 0.062 (0.017–0.119) | [0.000, 0.140] [0.000, 0.169] [0.010, 0.227] | 0.042 (0.025–0.063) | [0.000, 0.152] [0.000, 0.156] [0.000, 0.187] | +0.020 | +0.40 | not distinguishable |
| beijing_pm25 | singling out | 0.062 (0.046–0.074) | [0.028, 0.064] [0.047, 0.087] [0.053, 0.094] | 0.083 (0.073–0.095) | [0.072, 0.118] [0.057, 0.103] [0.051, 0.095] | -0.020 | -1.37 | not distinguishable |
| beijing_pm25 | linkability | 0.000 (0.000–0.001) | [0.000, 0.002] [0.000, 0.003] [0.000, 0.004] | 0.003 (0.000–0.009) | [0.000, 0.022] [0.000, 0.008] [0.000, 0.009] | +0.000 | +0.05 | not distinguishable |
| beijing_pm25 | inference | 0.003 (0.000–0.009) | [0.000, 0.009] [0.000, 0.009] [0.000, 0.021] | 0.002 (0.000–0.005) | [0.000, 0.017] [0.000, 0.023] [0.000, 0.007] | +0.004 | +0.48 | not distinguishable |
| california_housing | singling out | 0.100 (0.081–0.118) | [0.078, 0.123] [0.060, 0.103] [0.094, 0.143] | 0.099 (0.089–0.105) | [0.081, 0.126] [0.065, 0.112] [0.081, 0.129] | +0.001 | +0.11 | not distinguishable |
| california_housing | linkability | 0.004 (0.001–0.007) | [0.000, 0.010] [0.000, 0.007] [0.000, 0.013] | 0.000 (0.000–0.000) | [0.000, 0.004] [0.000, 0.006] [0.000, 0.006] | +0.006 | +2.00 | above |
| california_housing | inference | 0.017 (0.000–0.037) | [0.000, 0.038] [0.000, 0.016] [0.014, 0.060] | 0.004 (0.000–0.012) | [0.000, 0.037] [0.000, 0.020] [0.000, 0.023] | +0.014 | +1.08 | not distinguishable |
| covertype | singling out | 0.059 (0.048–0.066) | [0.030, 0.066] [0.043, 0.082] [0.047, 0.085] | 0.084 (0.067–0.115) | [0.046, 0.089] [0.049, 0.093] [0.091, 0.139] | -0.025 | -2.12 | below |
| covertype | linkability | 0.000 (0.000–0.001) | [0.000, 0.003] [0.000, 0.001] [0.000, 0.001] | 0.000 (0.000–0.000) | [0.000, 0.003] [0.000, 0.003] [0.000, 0.003] | +0.000 | +0.35 | not distinguishable |
| covertype | inference | 0.032 (0.007–0.063) | [0.000, 0.094] [0.000, 0.072] [0.000, 0.127] | 0.019 (0.000–0.035) | [0.000, 0.060] [0.000, 0.118] [0.000, 0.105] | +0.023 | +0.72 | not distinguishable |
| credit_default | singling out | 0.084 (0.077–0.097) | [0.057, 0.101] [0.074, 0.121] [0.054, 0.099] | 0.087 (0.073–0.099) | [0.051, 0.095] [0.076, 0.123] [0.065, 0.111] | -0.002 | -0.24 | not distinguishable |
| credit_default | linkability | 0.000 (0.000–0.000) | [0.000, 0.004] [0.000, 0.003] [0.000, 0.004] | 0.001 (0.000–0.003) | [0.000, 0.002] [0.000, 0.005] [0.000, 0.007] | -0.000 | -0.25 | not distinguishable |
| credit_default | inference | 0.005 (0.000–0.009) | [0.000, 0.089] [0.000, 0.086] [0.000, 0.050] | 0.038 (0.000–0.113) | [0.042, 0.184] [0.000, 0.001] [0.000, 0.055] | -0.005 | -0.09 | not distinguishable |
| magic_gamma | singling out | 0.106 (0.094–0.126) | [0.102, 0.151] [0.071, 0.117] [0.075, 0.119] | 0.106 (0.091–0.128) | [0.068, 0.114] [0.103, 0.153] [0.075, 0.120] | +0.000 | +0.00 | not distinguishable |
| magic_gamma | linkability | 0.001 (0.000–0.002) | [0.000, 0.006] [0.000, 0.001] [0.000, 0.005] | 0.001 (0.000–0.004) | [0.000, 0.004] [0.000, 0.010] [0.000, 0.005] | +0.000 | +0.06 | not distinguishable |
| magic_gamma | inference | 0.070 (0.055–0.099) | [0.000, 0.167] [0.000, 0.164] [0.000, 0.202] | 0.066 (0.018–0.110) | [0.000, 0.141] [0.001, 0.219] [0.000, 0.184] | +0.004 | +0.09 | not distinguishable |
| online_news | singling out | 0.077 (0.065–0.083) | [0.044, 0.085] [0.061, 0.104] [0.061, 0.104] | 0.099 (0.098–0.100) | [0.075, 0.120] [0.077, 0.123] [0.075, 0.121] | -0.022 | -2.41 | below |
| online_news | linkability | 0.000 (0.000–0.001) | [0.000, 0.004] [0.000, 0.003] [0.000, 0.003] | 0.001 (0.000–0.002) | [0.000, 0.007] [0.000, 0.004] [0.000, 0.005] | -0.000 | -0.13 | not distinguishable |
| online_news | inference | 0.001 (0.000–0.003) | [0.000, 0.006] [0.000, 0.013] [0.000, 0.011] | 0.002 (0.000–0.005) | [0.000, 0.003] [0.000, 0.000] [0.000, 0.015] | +0.007 | +1.07 | not distinguishable |
| shoppers | singling out | 0.079 (0.076–0.081) | [0.053, 0.098] [0.060, 0.103] [0.059, 0.103] | 0.097 (0.080–0.116) | [0.091, 0.140] [0.058, 0.103] [0.073, 0.120] | -0.018 | -1.53 | not distinguishable |
| shoppers | linkability | 0.001 (0.000–0.001) | [0.000, 0.006] [0.000, 0.002] [0.000, 0.004] | 0.000 (0.000–0.001) | [0.000, 0.001] [0.000, 0.003] [0.000, 0.006] | +0.001 | +0.33 | not distinguishable |
| shoppers | inference | 0.052 (0.000–0.106) | [0.000, 0.260] [0.000, 0.060] [0.000, 0.201] | 0.000 (0.000–0.000) | [0.000, 0.145] [0.000, 0.000] [0.000, 0.145] | +0.143 | +2.02 | above |

**Count over the 27 pairs: below the holdout reference 2, not distinguishable 23, above 2.**
None of the four calls holds at the Bonferroni level.

- Below: covertype singling out (D = -0.025, z = -2.12) and online_news singling out
  (-0.022, -2.41).
- Above: california_housing linkability (D = +0.006, z = +2.00; risks of 0.001 to 0.007 against
  0.000) and shoppers inference (D = +0.143, z = +2.02). The shoppers value comes from the
  unclipped residuals: the holdout reference's control attack beats its main attack on two seeds
  (clipped risk 0.000), while Ectype's runs scatter from 0.000 to 0.106, with intervals up to
  0.26.
- **The closest call of section 2, magic_gamma singling out** (0.126 against 0.091 on seed 0,
  intervals overlapping by 0.012): over three seeds Ectype 0.106 (0.094 to 0.126), the holdout
  reference 0.106 (0.091 to 0.128), D = +0.000, z = +0.00. On seeds 1 and 2 the order reverses.

**Seed-0 samples, three evaluation seeds** (baselines and Ectype's seed-0 sample; the holdout
column is the reference scored with the same evaluation seeds):

| Dataset | Sample (seed 0) | Risk | Mean (min–max) | Per evaluation seed | Holdout: mean (min–max) | D | z | Class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adult | ectype (this engine) | singling out | 0.112 (0.095–0.128) | [0.072, 0.118] [0.089, 0.137] [0.104, 0.152] | 0.099 (0.091–0.106) | +0.013 | +1.31 | not distinguishable |
| adult | ectype (this engine) | linkability | 0.000 (0.000–0.001) | [0.000, 0.003] [0.000, 0.002] [0.000, 0.001] | 0.001 (0.000–0.001) | -0.000 | -0.57 | not distinguishable |
| adult | ectype (this engine) | inference | 0.014 (0.000–0.042) | [0.000, 0.095] [0.000, 0.134] [0.000, 0.054] | 0.062 (0.000–0.113) | -0.059 | -1.52 | not distinguishable |
| adult | arf (published sample) | singling out | 0.111 (0.096–0.121) | [0.099, 0.144] [0.074, 0.117] [0.094, 0.139] | 0.099 (0.091–0.106) | +0.012 | +0.98 | not distinguishable |
| adult | arf (published sample) | linkability | 0.001 (0.000–0.002) | [0.000, 0.003] [0.000, 0.004] [0.000, 0.002] | 0.001 (0.000–0.001) | +0.000 | +0.29 | not distinguishable |
| adult | arf (published sample) | inference | 0.037 (0.032–0.042) | [0.000, 0.124] [0.000, 0.132] [0.000, 0.119] | 0.062 (0.000–0.113) | -0.021 | -0.56 | not distinguishable |
| adult | cart (published sample) | singling out | 0.116 (0.108–0.121) | [0.097, 0.146] [0.093, 0.141] [0.085, 0.132] | 0.099 (0.091–0.106) | +0.016 | +1.64 | not distinguishable |
| adult | cart (published sample) | linkability | 0.001 (0.000–0.002) | [0.000, 0.004] [0.000, 0.005] [0.000, 0.002] | 0.001 (0.000–0.001) | +0.001 | +0.92 | not distinguishable |
| adult | cart (published sample) | inference | 0.022 (0.000–0.037) | [0.000, 0.132] [0.000, 0.126] [0.000, 0.063] | 0.062 (0.000–0.113) | -0.047 | -0.95 | not distinguishable |
| adult | sdv-gaussiancopula (published sample) | singling out | 0.097 (0.091–0.109) | [0.070, 0.112] [0.071, 0.113] [0.087, 0.131] | 0.099 (0.091–0.106) | -0.002 | -0.24 | not distinguishable |
| adult | sdv-gaussiancopula (published sample) | linkability | 0.000 (0.000–0.001) | [0.000, 0.001] [0.000, 0.001] [0.000, 0.002] | 0.001 (0.000–0.001) | -0.000 | -0.53 | not distinguishable |
| adult | sdv-gaussiancopula (published sample) | inference | 0.021 (0.002–0.044) | [0.000, 0.089] [0.000, 0.070] [0.000, 0.114] | 0.062 (0.000–0.113) | -0.036 | -0.88 | not distinguishable |
| bank_marketing | ectype (this engine) | singling out | 0.072 (0.065–0.084) | [0.046, 0.089] [0.043, 0.086] [0.061, 0.107] | 0.092 (0.071–0.107) | -0.020 | -1.16 | not distinguishable |
| bank_marketing | ectype (this engine) | linkability | 0.000 (0.000–0.001) | [0.000, 0.002] [0.000, 0.002] [0.000, 0.001] | 0.000 (0.000–0.000) | +0.000 | +0.16 | not distinguishable |
| bank_marketing | ectype (this engine) | inference | 0.016 (0.000–0.031) | [0.000, 0.140] [0.000, 0.095] [0.000, 0.152] | 0.008 (0.000–0.025) | +0.008 | +0.14 | not distinguishable |
| bank_marketing | cart (published sample) | singling out | 0.107 (0.104–0.112) | [0.088, 0.136] [0.082, 0.129] [0.080, 0.127] | 0.092 (0.071–0.107) | +0.015 | +1.54 | not distinguishable |
| bank_marketing | cart (published sample) | linkability | 0.002 (0.001–0.004) | [0.002, 0.007] [0.000, 0.004] [0.000, 0.003] | 0.000 (0.000–0.000) | +0.003 | +2.81 | above |
| bank_marketing | cart (published sample) | inference | 0.020 (0.002–0.035) | [0.000, 0.155] [0.000, 0.126] [0.000, 0.144] | 0.008 (0.000–0.025) | +0.023 | +0.44 | not distinguishable |
| bank_marketing | sdv-gaussiancopula (published sample) | singling out | 0.087 (0.084–0.090) | [0.063, 0.104] [0.067, 0.108] [0.069, 0.112] | 0.092 (0.071–0.107) | -0.005 | -0.38 | not distinguishable |
| bank_marketing | sdv-gaussiancopula (published sample) | linkability | 0.000 (0.000–0.001) | [0.000, 0.001] [0.000, 0.001] [0.000, 0.002] | 0.000 (0.000–0.000) | +0.001 | +0.85 | not distinguishable |
| bank_marketing | sdv-gaussiancopula (published sample) | inference | 0.000 (0.000–0.000) | [0.000, 0.063] [0.000, 0.059] [0.000, 0.087] | 0.008 (0.000–0.025) | -0.032 | -0.66 | not distinguishable |
| beijing_pm25 | ectype (this engine) | singling out | 0.054 (0.046–0.065) | [0.028, 0.064] [0.046, 0.085] [0.033, 0.070] | 0.083 (0.069–0.095) | -0.029 | -2.87 | below |
| beijing_pm25 | ectype (this engine) | linkability | 0.000 (0.000–0.000) | [0.000, 0.002] [0.000, 0.001] [0.000, 0.001] | 0.008 (0.004–0.011) | -0.009 | -2.40 | below |
| beijing_pm25 | ectype (this engine) | inference | 0.001 (0.000–0.002) | [0.000, 0.009] [0.000, 0.012] [0.000, 0.013] | 0.001 (0.000–0.004) | +0.000 | +0.08 | not distinguishable |
| california_housing | ectype (this engine) | singling out | 0.098 (0.090–0.102) | [0.078, 0.123] [0.067, 0.113] [0.080, 0.125] | 0.107 (0.100–0.116) | -0.009 | -0.96 | not distinguishable |
| california_housing | ectype (this engine) | linkability | 0.003 (0.001–0.003) | [0.000, 0.010] [0.000, 0.007] [0.000, 0.009] | 0.002 (0.000–0.003) | +0.002 | +0.66 | not distinguishable |
| california_housing | ectype (this engine) | inference | 0.012 (0.009–0.015) | [0.000, 0.038] [0.000, 0.037] [0.000, 0.033] | 0.006 (0.000–0.012) | +0.008 | +0.80 | not distinguishable |
| covertype | ectype (this engine) | singling out | 0.056 (0.048–0.070) | [0.030, 0.066] [0.050, 0.090] [0.030, 0.068] | 0.067 (0.067–0.068) | -0.011 | -1.36 | not distinguishable |
| covertype | ectype (this engine) | linkability | 0.000 (0.000–0.001) | [0.000, 0.003] [0.000, 0.002] [0.000, 0.001] | 0.000 (0.000–0.000) | +0.002 | +1.35 | not distinguishable |
| covertype | ectype (this engine) | inference | 0.009 (0.000–0.026) | [0.000, 0.094] [0.000, 0.054] [0.000, 0.028] | 0.009 (0.000–0.028) | +0.008 | +0.21 | not distinguishable |
| credit_default | ectype (this engine) | singling out | 0.088 (0.079–0.102) | [0.057, 0.101] [0.062, 0.107] [0.078, 0.125] | 0.076 (0.073–0.079) | +0.012 | +1.27 | not distinguishable |
| credit_default | ectype (this engine) | linkability | 0.002 (0.000–0.004) | [0.000, 0.004] [0.000, 0.008] [0.000, 0.006] | 0.002 (0.000–0.005) | +0.001 | +0.31 | not distinguishable |
| credit_default | ectype (this engine) | inference | 0.016 (0.009–0.027) | [0.000, 0.089] [0.000, 0.107] [0.000, 0.092] | 0.058 (0.000–0.113) | -0.011 | -0.18 | not distinguishable |
| credit_default | cart (published sample) | singling out | 0.084 (0.079–0.090) | [0.068, 0.113] [0.061, 0.105] [0.056, 0.101] | 0.076 (0.073–0.079) | +0.008 | +0.81 | not distinguishable |
| credit_default | cart (published sample) | linkability | 0.004 (0.002–0.005) | [0.000, 0.009] [0.000, 0.006] [0.000, 0.009] | 0.002 (0.000–0.005) | +0.003 | +1.13 | not distinguishable |
| credit_default | cart (published sample) | inference | 0.026 (0.000–0.046) | [0.000, 0.124] [0.000, 0.006] [0.000, 0.112] | 0.058 (0.000–0.113) | -0.029 | -0.36 | not distinguishable |
| credit_default | sdv-gaussiancopula (published sample) | singling out | 0.061 (0.053–0.068) | [0.050, 0.087] [0.043, 0.079] [0.036, 0.070] | 0.076 (0.073–0.079) | -0.016 | -1.89 | not distinguishable |
| credit_default | sdv-gaussiancopula (published sample) | linkability | 0.000 (0.000–0.000) | [0.000, 0.001] [0.000, 0.001] [0.000, 0.002] | 0.002 (0.000–0.005) | -0.001 | -0.57 | not distinguishable |
| credit_default | sdv-gaussiancopula (published sample) | inference | 0.000 (0.000–0.000) | [0.000, 0.033] [0.000, 0.057] [0.000, 0.064] | 0.058 (0.000–0.113) | -0.051 | -0.73 | not distinguishable |
| magic_gamma | ectype (this engine) | singling out | 0.113 (0.096–0.126) | [0.102, 0.151] [0.095, 0.142] [0.074, 0.118] | 0.101 (0.091–0.111) | +0.012 | +1.04 | not distinguishable |
| magic_gamma | ectype (this engine) | linkability | 0.002 (0.001–0.003) | [0.000, 0.006] [0.000, 0.007] [0.000, 0.005] | 0.000 (0.000–0.000) | +0.007 | +3.30 | above |
| magic_gamma | ectype (this engine) | inference | 0.041 (0.016–0.058) | [0.000, 0.167] [0.000, 0.160] [0.000, 0.132] | 0.006 (0.000–0.018) | +0.054 | +1.10 | not distinguishable |
| online_news | ectype (this engine) | singling out | 0.079 (0.065–0.093) | [0.044, 0.085] [0.058, 0.100] [0.071, 0.116] | 0.099 (0.098–0.099) | -0.020 | -2.16 | below |
| online_news | ectype (this engine) | linkability | 0.000 (0.000–0.001) | [0.000, 0.004] [0.000, 0.003] [0.000, 0.003] | 0.002 (0.000–0.003) | -0.001 | -0.70 | not distinguishable |
| online_news | ectype (this engine) | inference | 0.001 (0.000–0.001) | [0.000, 0.006] [0.000, 0.012] [0.000, 0.011] | 0.006 (0.000–0.019) | -0.001 | -0.14 | not distinguishable |
| shoppers | ectype (this engine) | singling out | 0.096 (0.076–0.110) | [0.053, 0.098] [0.087, 0.133] [0.078, 0.125] | 0.102 (0.095–0.116) | -0.006 | -0.36 | not distinguishable |
| shoppers | ectype (this engine) | linkability | 0.000 (0.000–0.001) | [0.000, 0.006] [0.000, 0.003] [0.000, 0.002] | 0.000 (0.000–0.001) | +0.001 | +0.48 | not distinguishable |
| shoppers | ectype (this engine) | inference | 0.043 (0.000–0.106) | [0.000, 0.260] [0.000, 0.188] [0.000, 0.105] | 0.000 (0.000–0.000) | +0.098 | +1.36 | not distinguishable |
| shoppers | cart (published sample) | singling out | 0.091 (0.084–0.105) | [0.061, 0.106] [0.062, 0.108] [0.081, 0.128] | 0.102 (0.095–0.116) | -0.011 | -0.90 | not distinguishable |
| shoppers | cart (published sample) | linkability | 0.002 (0.001–0.004) | [0.000, 0.009] [0.000, 0.004] [0.000, 0.005] | 0.000 (0.000–0.001) | +0.003 | +1.73 | not distinguishable |
| shoppers | cart (published sample) | inference | 0.032 (0.000–0.095) | [0.000, 0.096] [0.000, 0.111] [0.000, 0.243] | 0.000 (0.000–0.000) | +0.070 | +0.99 | not distinguishable |
| shoppers | sdv-gaussiancopula (published sample) | singling out | 0.071 (0.069–0.072) | [0.053, 0.090] [0.054, 0.091] [0.050, 0.087] | 0.102 (0.095–0.116) | -0.031 | -3.50 | below |
| shoppers | sdv-gaussiancopula (published sample) | linkability | 0.000 (0.000–0.001) | [0.000, 0.004] [0.000, 0.002] [0.000, 0.002] | 0.000 (0.000–0.001) | +0.002 | +1.14 | not distinguishable |
| shoppers | sdv-gaussiancopula (published sample) | inference | 0.043 (0.003–0.080) | [0.000, 0.143] [0.000, 0.219] [0.000, 0.179] | 0.000 (0.000–0.000) | +0.122 | +1.83 | not distinguishable |

Counts per sample:

- ectype: 27 pairs; below 3, not distinguishable 23, above 1 (at the Bonferroni level: below 0, above 1)
- pub_arf: 3 pairs; below 0, not distinguishable 3, above 0 (at the Bonferroni level: below 0, above 0)
- pub_cart: 12 pairs; below 0, not distinguishable 11, above 1 (at the Bonferroni level: below 0, above 0)
- pub_sdv-gaussiancopula: 12 pairs; below 1, not distinguishable 11, above 0 (at the Bonferroni level: below 1, above 0)

- Ectype's seed-0 sample: below the reference on beijing_pm25 singling out and linkability
  and on online_news singling out. magic_gamma linkability is above the reference and holds at
  the Bonferroni level (D = +0.007, z = +3.30: risks of 0.001 to 0.003 against 0.000 on all three
  evaluation seeds). Over three independent seeds the same pair is not distinguishable
  (z = +0.06): it is a property of this one sample, small in size, and it is reported.
- CART: bank_marketing linkability above (D = +0.003, z = +2.81). Its singling-out risk is not
  distinguishable from the reference on any of the four tables, although the exact-match check
  below finds copied rows in all four: Anonymeter at this size does not see a copy rate of 0.4%
  to 2%.
- SDV Gaussian copula: shoppers singling out below the reference (z = -3.50).

### Exact copies of training rows over seeds: the benchmark's CART

**The implementation.** The benchmark's `cart` is the harness's own sequential CART,
`CartAdapter` in `benchmarks/compete/harness/methods.py` (method label "CART, synthpop-style
(our implementation, scikit-learn trees)"; recorded implementation "sequential CART on
scikit-learn 1.9.1 trees (min_samples_leaf=5, leaf-value sampling)"). It is not the R package
synthpop. It visits the columns in table order; the first column is bootstrapped from the
training rows; every later column gets a scikit-learn decision tree on the columns before it,
with `min_samples_leaf=5` and no depth limit, and a synthetic row takes the column's value from
a random *training row in the same leaf*. Leaves can therefore hold as few as five training
rows, and every value emitted is a real training value: when the leaves along a row's path are
small and dominated by one record, the row is reproduced whole. The leaf size is the class
constant `MIN_LEAF = 5`, not a setting of the method; there is no smoothing option (synthpop's
`cart` has `minbucket` and an optional `smoothing` of numeric values; neither is exposed here,
and no noise is added to the sampled values).

**The full-frame check on the seed-0 sample** (training split against the full 20% holdout of
the same seed; risk at one-sided p < 0.001, z > 3.090; "suggestive" between p < 0.01 and
p < 0.001):

| Dataset | Seed | Sample | Synthetic rows | Equal a training row | Equal a holdout row | Expected by chance | z | Level | Estimated copied share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adult | 0 | CART (benchmark sample) | 26,049 | 520 | 2 | 418.1 | 10.77 | high | 1.96% |
| bank_marketing | 0 | CART (benchmark sample) | 36,169 | 147 | 0 | 117.6 | 6.06 | elevated | 0.41% |
| credit_default | 0 | CART (benchmark sample) | 24,000 | 116 | 8 | 98.1 | 3.82 | elevated | 0.37% |
| shoppers | 0 | CART (benchmark sample) | 9,864 | 255 | 38 | 223.1 | 4.30 | high | 1.61% |

**Over five seeds, from the benchmark's own result records.** The samples of seeds 1 to 4 were
not kept, so the full-frame check cannot be run on them. The records hold the size-matched
counts of the suite version the benchmark ran (synthetic rows equal to a row of a training
subsample as large as the holdout, averaged over 20 subsamples, and synthetic rows equal to a
holdout row). Without copying the two are equal in expectation; `z = (t - h) / sqrt(t + h)` is
the Poisson approximation of their difference, read at the same two levels. On seed 0 it
agrees with the full-frame check (adult 11.17 against 10.77, bank_marketing 6.06 against 6.06,
credit_default 3.76 against 3.82, shoppers 4.56 against 4.30). The last column is the recorded
share of 3,000 synthetic rows at distance 0 from the full training split.

| Dataset | Seed | Train-reference matches | Holdout matches | z | Band | Share of 3,000 synthetic rows at distance 0 |
| --- | --- | --- | --- | --- | --- | --- |
| adult | 0 | 130.5 | 2.0 | 11.17 | beyond chance (z > 3.090) | 1.70% |
| adult | 1 | 115.3 | 2.0 | 10.46 | beyond chance (z > 3.090) | 1.57% |
| adult | 2 | 119.8 | 2.0 | 10.67 | beyond chance (z > 3.090) | 1.43% |
| adult | 3 | 135.4 | 1.0 | 11.51 | beyond chance (z > 3.090) | 2.23% |
| adult | 4 | 132.5 | 2.0 | 11.25 | beyond chance (z > 3.090) | 1.90% |
| bank_marketing | 0 | 36.7 | 0.0 | 6.06 | beyond chance (z > 3.090) | 0.43% |
| bank_marketing | 1 | 33.2 | 0.0 | 5.77 | beyond chance (z > 3.090) | 0.20% |
| bank_marketing | 2 | 37.0 | 2.0 | 5.60 | beyond chance (z > 3.090) | 0.30% |
| bank_marketing | 3 | 45.9 | 0.0 | 6.77 | beyond chance (z > 3.090) | 0.57% |
| bank_marketing | 4 | 38.6 | 0.0 | 6.21 | beyond chance (z > 3.090) | 0.33% |
| beijing_pm25 | 0 | 24.4 | 0.0 | 4.93 | beyond chance (z > 3.090) | 0.20% |
| beijing_pm25 | 1 | 23.1 | 0.0 | 4.80 | beyond chance (z > 3.090) | 0.13% |
| beijing_pm25 | 2 | 18.3 | 0.0 | 4.28 | beyond chance (z > 3.090) | 0.07% |
| beijing_pm25 | 3 | 22.9 | 0.0 | 4.79 | beyond chance (z > 3.090) | 0.10% |
| beijing_pm25 | 4 | 21.1 | 0.0 | 4.59 | beyond chance (z > 3.090) | 0.13% |
| california_housing | 0 | 0.2 | 0.0 | 0.45 | within chance | 0.03% |
| california_housing | 1 | 0.0 | 0.0 | 0.00 | within chance | 0.00% |
| california_housing | 2 | 0.1 | 0.0 | 0.39 | within chance | 0.00% |
| california_housing | 3 | 0.0 | 0.0 | 0.00 | within chance | 0.00% |
| california_housing | 4 | 0.0 | 0.0 | 0.00 | within chance | 0.00% |
| covertype | 0 | 0.7 | 0.0 | 0.84 | within chance | 0.00% |
| covertype | 1 | 1.5 | 0.0 | 1.22 | within chance | 0.00% |
| covertype | 2 | 0.5 | 0.0 | 0.71 | within chance | 0.00% |
| covertype | 3 | 0.4 | 0.0 | 0.59 | within chance | 0.00% |
| covertype | 4 | 1.2 | 0.0 | 1.10 | within chance | 0.00% |
| credit_default | 0 | 31.7 | 8.0 | 3.76 | beyond chance (z > 3.090) | 0.43% |
| credit_default | 1 | 32.2 | 16.0 | 2.33 | suggestive (2.326 < z <= 3.090) | 0.60% |
| credit_default | 2 | 32.6 | 9.0 | 3.65 | beyond chance (z > 3.090) | 0.67% |
| credit_default | 3 | 36.4 | 6.0 | 4.67 | beyond chance (z > 3.090) | 0.00% |
| credit_default | 4 | 34.4 | 6.0 | 4.47 | beyond chance (z > 3.090) | 0.33% |
| magic_gamma | 0 | 0.0 | 0.0 | 0.00 | within chance | 0.00% |
| magic_gamma | 1 | 0.0 | 0.0 | 0.00 | within chance | 0.00% |
| magic_gamma | 2 | 0.0 | 0.0 | 0.00 | within chance | 0.00% |
| magic_gamma | 3 | 0.0 | 0.0 | 0.00 | within chance | 0.00% |
| magic_gamma | 4 | 0.0 | 0.0 | 0.00 | within chance | 0.00% |
| online_news | 0 | 0.0 | 0.0 | 0.00 | within chance | 0.00% |
| online_news | 1 | 0.0 | 0.0 | 0.00 | within chance | 0.00% |
| online_news | 2 | 0.0 | 0.0 | 0.00 | within chance | 0.00% |
| online_news | 3 | 0.0 | 0.0 | 0.00 | within chance | 0.00% |
| online_news | 4 | 0.0 | 0.0 | 0.00 | within chance | 0.00% |
| shoppers | 0 | 89.4 | 38.0 | 4.56 | beyond chance (z > 3.090) | 2.53% |
| shoppers | 1 | 83.3 | 64.0 | 1.59 | within chance | 2.63% |
| shoppers | 2 | 95.4 | 51.0 | 3.67 | beyond chance (z > 3.090) | 2.57% |
| shoppers | 3 | 78.2 | 45.0 | 2.99 | suggestive (2.326 < z <= 3.090) | 0.63% |
| shoppers | 4 | 89.3 | 21.0 | 6.50 | beyond chance (z > 3.090) | 0.47% |

| Method (benchmark records) | Runs (tables x seeds) | Beyond chance | Suggestive |
| --- | --- | --- | --- |
| cart | 45 | 22 | 2 |
| arf | 45 | 0 | 0 |
| sdv-gaussiancopula | 45 | 0 | 0 |
| sdv-ctgan | 45 | 0 | 0 |
| sdv-tvae | 45 | 0 | 0 |
| mostlyai | 45 | 0 | 0 |
| synthcity-ddpm | 43 | 0 | 0 |
| real-train | 45 | 45 | 0 |

**The finding holds over seeds.** CART's rows equal training rows beyond chance on 22 of its 45
table-and-seed runs and lie in the suggestive band on 2 more: on every seed for adult,
bank_marketing and beijing_pm25 (beijing_pm25 had no sample on this machine before; it is new
here), on 4 of 5 seeds for credit_default (the fifth suggestive) and on 3 of 5 for shoppers (one
suggestive, one within chance). On california_housing, covertype, magic_gamma and online_news,
tables with continuous columns where whole-row repeats need every value to match, it is within
chance on every seed. No other method of the benchmark reaches either band on any table or
seed (ARF, SDV Gaussian copula, CTGAN, TVAE, MOSTLY AI, synthcity DDPM: 268 runs); the training
rows themselves reach it on all 45.

**Ectype**, this engine, three seeds: within chance on all 27 table-and-seed runs, with no
suggestive run. On 20 of them no synthetic row equals any real row; the others:

| Dataset | Ectype seed | Equal a training row | Equal a holdout row | Expected | z | Level |
| --- | --- | --- | --- | --- | --- | --- |
| adult | 0 | 1 | 0 | 0.8 | 0.50 | low |
| credit_default | 0 | 14 | 4 | 13.3 | 0.43 | low |
| credit_default | 1 | 18 | 7 | 18.1 | -0.04 | low |
| credit_default | 2 | 18 | 4 | 17.6 | 0.20 | low |
| shoppers | 0 | 62 | 16 | 58.3 | 1.27 | low |
| shoppers | 1 | 72 | 40 | 74.8 | -0.83 | low |
| shoppers | 2 | 68 | 34 | 72.1 | -1.09 | low |

### SDNist, three generation seeds

| Target | Generation seed | Features scored | k-marginal (0–1000) | Sub-sample equivalent | Propensity MSE | Unique exact matches | Matched on quasi-identifiers | Apparent matches equal on all features |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| national2019 (27,253) | 0 | 23 of 24 | 891 | 20% | 0.0021 | 7 of 27,159 (0.03%) | 1,543 (5.66%) | 0 |
| national2019 (27,253) | 1 | 23 of 24 | 892 | 20% | 0.0233 | 8 of 27,159 (0.03%) | 1,516 (5.56%) | 0 |
| national2019 (27,253) | 2 | 23 of 24 | 894 | 20% | 0.0217 | 6 of 27,159 (0.02%) | 1,545 (5.67%) | 0 |
| ma2019 (7,634) | 0 | 22 of 24 | 909 | 30% | 0.0025 | 1 of 7,626 (0.01%) | 385 (5.04%) | 0 |
| ma2019 (7,634) | 1 | 22 of 24 | 913 | 30% | 0.0009 | 1 of 7,626 (0.01%) | 378 (4.95%) | 0 |
| ma2019 (7,634) | 2 | 22 of 24 | 907 | 30% | 0.0010 | 0 of 7,626 (0.0%) | 368 (4.82%) | 0 |
| tx2019 (9,276) | 0 | 21 of 24 | 903 | 30% | 0.0008 | 0 of 9,260 (0.0%) | 515 (5.55%) | 0 |
| tx2019 (9,276) | 1 | 21 of 24 | 902 | 30% | 0.0029 | 0 of 9,260 (0.0%) | 517 (5.57%) | 0 |
| tx2019 (9,276) | 2 | – | SDNist 2.4 stopped with an error in its own plotting code (see text) | | | | | |

Ectype's rows were made with SDNist 2.4 on this machine; the published reference rows of
section 3 (SDNist 2.1 for MOSTLY AI on ma2019; SDNist 2.5 for ARF, RTVAE and synthpop CART on
national2019) are unchanged and keep their versions. No published all-feature reference for
tx2019 was found.

- Over three seeds the k-marginal score varies by at most 6 points per target (891 to 894
  national, 907 to 913 MA, 902 to 903 TX), unique exact matches stay at 0.03% or less (0 to 8
  records), and records matched on quasi-identifiers stay at 4.8% to 5.7%; none of those
  apparent matches agrees with its real record on all features.
- The propensity error varies more than the other scores: 0.0021 on national seed 0 but 0.0233
  and 0.0217 on seeds 1 and 2 (published references: ARF 0.101, RTVAE 0.198, synthpop CART on
  21 features 0.002). The seed-0 run matched the earlier 0.1.1 run exactly.
- SDNist drops a feature when the deidentified file holds a value outside the target's set:
  `INDP` everywhere, `DVET` on MA and TX and `RAC1P` on TX, for the label `__other__`, which
  Ectype's default disclosure policy generates for categories too rare to store.
- tx2019 seed 2 could not be scored: SDNist 2.4 stopped with `IndexError` in its own plotting
  code (`sdnist/report/plots/univariate.py`, `save_distribution_plot`, while drawing the
  worst-PUMA breakdown of the k-marginal score). The tool was not modified, so that seed is
  missing. Each run took about 1.5 to 2.5 minutes.

### What changed from the one-seed picture

- Ectype's Anonymeter comparison is no longer "26 of 27 not distinguishable, 1 below" on
  overlapping intervals; under the stated test over three seeds it is 23 not distinguishable,
  2 below and 2 above, none of the four at the Bonferroni level. The two "above" pairs are small
  (0.006 linkability) or driven by wide inference intervals.
- The closest call, magic_gamma singling out, disappears over seeds (z = 0.00).
- The engine is now the 0.2 integration build; its seed-0 numbers differ slightly from 0.1.1's.
- The CART finding holds on more seeds and one more table (beijing_pm25). Against the full
  holdout, all four seed-0 samples stay beyond chance at the stricter level of p < 0.001
  (adult and shoppers "high", bank_marketing and credit_default "elevated"); against the control
  half used in section 1, credit_default's sample fell into the suggestive band (z = 2.74).
  Anonymeter at matched size does not detect it.

## 5. Ectype on the 0.2.0 release engine

Ectype's rows only were rerun on the release engine: run from commit `8f8f1f7`, whose
`src/ectype` is that of the release line `acea862`: git tree `bb206beda13b`, source hash
`bfa9f98abf362ea9` (the harness's `ectype_src_hash`), version 0.2.0, format 0.5.0. Same splits,
seeds, attack settings and library versions as section 4 (Anonymeter 1.1.0, SDNist 2.4). The
holdout reference and the other methods' rows are unchanged: they were measured on 2026-11-27
with the same harness and do not depend on the Ectype engine version.

Run time: 57 minutes on two threads (27 fits 19 minutes, Anonymeter 26 minutes for 45 runs, the
exact-match check under a minute, SDNist 13 minutes for 9 runs).

**Identical output.** For 14 of the 27 table-and-seed samples the 0.2.0 engine wrote the same
file, byte for byte, as the earlier build ec7a3b5: all three seeds of adult, bank_marketing,
credit_default and shoppers, and two of three of magic_gamma. beijing_pm25, california_housing,
covertype and online_news changed on every seed. The nine SDNist outputs are identical too.

### Anonymeter: 0.2.0 against ec7a3b5

Paired by seed (same split, control set and evaluation seed), with the test of section 4 on the
difference `new - old`: "worse" if `z > 1.96`, "better" if `z < -1.96`.

| Dataset | Risk | Earlier build: mean (min–max) | 0.2.0: mean (min–max) | new − old | z | Change |
| --- | --- | --- | --- | --- | --- | --- |
| adult | singling out | 0.104 (0.095–0.121) | 0.104 (0.095–0.121) | +0.000 | +0.00 | within noise |
| adult | linkability | 0.001 (0.001–0.001) | 0.001 (0.001–0.001) | +0.000 | +0.00 | within noise |
| adult | inference | 0.038 (0.000–0.073) | 0.038 (0.000–0.073) | +0.000 | +0.00 | within noise |
| bank_marketing | singling out | 0.075 (0.068–0.082) | 0.075 (0.068–0.082) | +0.000 | +0.00 | within noise |
| bank_marketing | linkability | 0.000 (0.000–0.001) | 0.000 (0.000–0.001) | +0.000 | +0.00 | within noise |
| bank_marketing | inference | 0.062 (0.017–0.119) | 0.062 (0.017–0.119) | +0.000 | +0.00 | within noise |
| beijing_pm25 | singling out | 0.062 (0.046–0.074) | 0.059 (0.043–0.072) | -0.004 | -0.25 | within noise |
| beijing_pm25 | linkability | 0.000 (0.000–0.001) | 0.001 (0.000–0.003) | +0.001 | +0.39 | within noise |
| beijing_pm25 | inference | 0.003 (0.000–0.009) | 0.007 (0.000–0.010) | +0.004 | +0.45 | within noise |
| california_housing | singling out | 0.100 (0.081–0.118) | 0.085 (0.068–0.113) | -0.015 | -1.60 | within noise |
| california_housing | linkability | 0.004 (0.001–0.007) | 0.003 (0.002–0.004) | -0.001 | -0.25 | within noise |
| california_housing | inference | 0.017 (0.000–0.037) | 0.016 (0.001–0.038) | +0.001 | +0.12 | within noise |
| covertype | singling out | 0.059 (0.048–0.066) | 0.067 (0.052–0.081) | +0.008 | +0.99 | within noise |
| covertype | linkability | 0.000 (0.000–0.001) | 0.000 (0.000–0.001) | +0.000 | +0.12 | within noise |
| covertype | inference | 0.032 (0.007–0.063) | 0.009 (0.000–0.026) | -0.037 | -1.35 | within noise |
| credit_default | singling out | 0.084 (0.077–0.097) | 0.084 (0.077–0.097) | +0.000 | +0.00 | within noise |
| credit_default | linkability | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | +0.000 | +0.00 | within noise |
| credit_default | inference | 0.005 (0.000–0.009) | 0.005 (0.000–0.009) | +0.000 | +0.00 | within noise |
| magic_gamma | singling out | 0.106 (0.094–0.126) | 0.106 (0.094–0.126) | +0.000 | +0.00 | within noise |
| magic_gamma | linkability | 0.001 (0.000–0.002) | 0.001 (0.000–0.002) | +0.000 | +0.00 | within noise |
| magic_gamma | inference | 0.070 (0.055–0.099) | 0.070 (0.055–0.099) | +0.000 | +0.00 | within noise |
| online_news | singling out | 0.077 (0.065–0.083) | 0.091 (0.073–0.110) | +0.014 | +0.87 | within noise |
| online_news | linkability | 0.000 (0.000–0.001) | 0.001 (0.001–0.002) | +0.001 | +0.80 | within noise |
| online_news | inference | 0.001 (0.000–0.003) | 0.001 (0.000–0.003) | -0.000 | -0.11 | within noise |
| shoppers | singling out | 0.079 (0.076–0.081) | 0.079 (0.076–0.081) | +0.000 | +0.00 | within noise |
| shoppers | linkability | 0.001 (0.000–0.001) | 0.001 (0.000–0.001) | +0.000 | +0.00 | within noise |
| shoppers | inference | 0.052 (0.000–0.106) | 0.052 (0.000–0.106) | +0.000 | +0.00 | within noise |

**All 27 pairs are within noise; none is better or worse beyond it.** By dataset: adult,
bank_marketing, credit_default and shoppers are unchanged (identical samples), magic_gamma too
(two identical samples, the third gives the same risks); beijing_pm25, california_housing,
covertype and online_news moved within noise (largest: california_housing singling out −0.015,
z −1.60; covertype inference −0.023 in clipped mean, z −1.35; online_news singling out +0.014,
z +0.87).

### Anonymeter: 0.2.0 against the holdout reference

Same test as section 4. **Over the 27 pairs: below the holdout reference 2, not distinguishable
24, above 1**, none at the Bonferroni level (ec7a3b5: 2, 23, 2).

- Below: beijing_pm25 singling out (0.059 against 0.083, z −2.75) and covertype singling out
  (0.067 against 0.084, z −1.98).
- Above: shoppers inference (z +2.02), unchanged: those samples are identical to ec7a3b5's.
- california_housing linkability, above on ec7a3b5 (z +2.00), is not distinguishable on 0.2.0
  (0.003 against 0.000, z +1.81); online_news singling out, below on ec7a3b5, is not
  distinguishable (z −0.72).
- magic_gamma singling out stays at z = 0.00.
- Seed-0 samples with three evaluation seeds: Ectype below 1, not distinguishable 25, above 1
  (magic_gamma linkability, z +3.30, from a sample identical to ec7a3b5's).

### Exact matches

The full-frame check on all 27 Ectype samples: within chance on every one, none in the
suggestive band; largest z 1.27 (shoppers seed 0, identical sample). The only new match is one
row on beijing_pm25 seed 2 (1 against 0.8 expected).

### SDNist

| Target | Seeds | k-marginal: earlier → 0.2.0 | propensity MSE: earlier → 0.2.0 | unique exact matches: earlier → 0.2.0 | matched on quasi-identifiers: earlier → 0.2.0 |
| --- | --- | --- | --- | --- | --- |
| national2019 | 0, 1, 2 | 892.3 → 892.3 | 0.0157 → 0.0157 | 7.0 → 7.0 | 1534.7 → 1534.7 |
| ma2019 | 0, 1, 2 | 909.7 → 909.7 | 0.0015 → 0.0015 | 0.7 → 0.7 | 377.0 → 377.0 |
| tx2019 | 0, 1 | 902.5 → 902.5 | 0.0019 → 0.0019 | 0.0 → 0.0 | 516.0 → 516.0 |

The nine deidentified files are identical to ec7a3b5's, so every score is the same. The one
difference in SDNist's own output, tx2019 seed 1's sub-sample equivalent (20% now, 30% before,
at the same k-marginal score of 902), comes from SDNist's random sub-samples, not from the
engine. tx2019 seed 2 again stops in SDNist's plotting code.

## Public write-up

The public page is [`docs/results/privacy-reference.md`](../../../docs/results/privacy-reference.md),
with the 0.2.0 rows of section 5. It replaces the proposed section that stood here.
