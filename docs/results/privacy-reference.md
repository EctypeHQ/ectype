# Privacy measured with outside tools

Ectype ships its own privacy attack suite. This page measures Ectype 0.2.0 with two tools other
people use, on the nine public tables of the [benchmark report](compete.md), over three seeds.

**Result.** In 24 of 27 table-and-risk comparisons, Anonymeter's attackers did no better with
Ectype's rows than with real records the engine never saw: the two are not distinguishable.
In two more, Ectype's singling-out risk was *below* that reference; in one (shoppers,
inference) it was above, with intervals reaching from 0 to 0.26. No Ectype sample holds more
copies of training rows than chance explains, and on NIST's Diverse Communities Data Excerpts
at most 8 of 27,159 unique real records reappear (0.03%).

## The tools

- **Anonymeter** (M. Giomi, F. Boenisch, C. Wehmeyer, B. Tasnádi, "A Unified Framework for
  Quantifying Privacy Risk in Synthetic Data", *Proceedings on Privacy Enhancing Technologies*
  2023; package `anonymeter` 1.1.0) measures three risks: how often synthetic rows let an
  attacker single out one real record, link two halves of a real record, or infer a hidden
  attribute of it, beyond what the same attack achieves against real records the generator
  never saw (the control set).
- **NIST SDNist** (package `sdnist` 2.4, from NIST's Collaborative Research Cycle) scores a
  deidentified table against NIST's Diverse Communities Data Excerpts, extracts of the 2019
  American Community Survey: fidelity (k-marginal score, propensity error) and the number of
  real records that reappear.
- **Ectype's exact-match check** counts synthetic rows equal to a training row and compares the
  count with what chance explains, given how often each row occurs among all real rows.

Licences. Anonymeter is under the Clear BSD License (copyright Anonos IP LLC), which grants no
patent licence; its authors have a pending patent on the method (US-20230401336-A1). SDNist is
NIST software (not subject to copyright in the United States; use and redistribution with
NIST's notice kept and NIST acknowledged). The NIST Diverse Communities Data Excerpts (data
version 1.2) are NIST data, free to use with NIST acknowledged; citation
DOI [10.18434/mds2-2895](https://doi.org/10.18434/mds2-2895). Both tools ran locally in their
own environments; neither is part of Ectype.

## What was run

- **Tables and splits**: the nine public benchmark tables with the benchmark's 80/20 split, for
  seeds 0, 1 and 2. The 20% holdout is halved: one half is the control set of every attack, the
  other half is the **holdout reference**, real rows no fit has seen, scored exactly as if they
  were synthetic: what a generator that copies nothing would score.
- **Ectype**: 0.2.0 with its defaults, fitted on each training split and generating as many rows
  as it has (generation seed = split seed).
- **Size**: every sample is cut to the size of the holdout reference, because Anonymeter's
  singling-out risk grows with the size of the synthetic set.
- **Anonymeter settings**: 1,000 singling-out queries on three columns; linkability between the
  two halves of the columns with one neighbour; inference of each table's prediction target
  from all other columns; 3,000 attacked records (fewer when the control set is smaller);
  95% intervals.
- **Test against the reference**, per table and risk: the mean over the three seeds of Ectype's
  risk minus the reference's (before Anonymeter clips at 0), divided by the larger of its
  within-seed and between-seed standard errors. "Above" or "below" beyond ±1.96 (two-sided 5%),
  otherwise "not distinguishable". At 80% power the test sees differences of about 0.03 for
  singling out, 0.005 for linkability and 0.11 for inference (median over tables).

## How to read the tables

Each risk is a share between 0 and 1: the attacker's success on training records beyond its
success on the control set, scaled by the room left above the control. The outcome that matters
is the comparison with the holdout reference: **not distinguishable from the reference** means
the synthetic rows told the attacker no more about the training records than real rows from the
same population would have. The reference itself is not 0 (about 0.07 to 0.13 for singling
out), so read every number against it, not against zero.

## Anonymeter

Mean over three seeds, with the range over seeds in brackets.

| Dataset | Risk | Ectype 0.2.0 | Holdout reference | Outcome (z) |
| --- | --- | --- | --- | --- |
| adult | singling out | 0.104 (0.095–0.121) | 0.090 (0.085–0.093) | not distinguishable (+1.34) |
| adult | linkability | 0.001 (0.001–0.001) | 0.001 (0.000–0.001) | not distinguishable (+0.69) |
| adult | inference | 0.038 (0.000–0.073) | 0.015 (0.000–0.045) | not distinguishable (+0.75) |
| bank_marketing | singling out | 0.075 (0.068–0.082) | 0.090 (0.076–0.097) | not distinguishable (−1.44) |
| bank_marketing | linkability | 0.000 (0.000–0.001) | 0.000 (0.000–0.000) | not distinguishable (0.00) |
| bank_marketing | inference | 0.062 (0.017–0.119) | 0.042 (0.025–0.063) | not distinguishable (+0.40) |
| beijing_pm25 | singling out | 0.059 (0.043–0.072) | 0.083 (0.073–0.095) | below (−2.75) |
| beijing_pm25 | linkability | 0.001 (0.000–0.003) | 0.003 (0.000–0.009) | not distinguishable (+0.14) |
| beijing_pm25 | inference | 0.007 (0.000–0.010) | 0.002 (0.000–0.005) | not distinguishable (+1.23) |
| california_housing | singling out | 0.085 (0.068–0.113) | 0.099 (0.089–0.105) | not distinguishable (−1.23) |
| california_housing | linkability | 0.003 (0.002–0.004) | 0.000 (0.000–0.000) | not distinguishable (+1.81) |
| california_housing | inference | 0.016 (0.001–0.038) | 0.004 (0.000–0.012) | not distinguishable (+1.17) |
| covertype | singling out | 0.067 (0.052–0.081) | 0.084 (0.067–0.115) | below (−1.98) |
| covertype | linkability | 0.000 (0.000–0.001) | 0.000 (0.000–0.000) | not distinguishable (+0.43) |
| covertype | inference | 0.009 (0.000–0.026) | 0.019 (0.000–0.035) | not distinguishable (−0.45) |
| credit_default | singling out | 0.084 (0.077–0.097) | 0.087 (0.073–0.099) | not distinguishable (−0.24) |
| credit_default | linkability | 0.000 (0.000–0.000) | 0.001 (0.000–0.003) | not distinguishable (−0.25) |
| credit_default | inference | 0.005 (0.000–0.009) | 0.038 (0.000–0.113) | not distinguishable (−0.09) |
| magic_gamma | singling out | 0.106 (0.094–0.126) | 0.106 (0.091–0.128) | not distinguishable (0.00) |
| magic_gamma | linkability | 0.001 (0.000–0.002) | 0.001 (0.000–0.004) | not distinguishable (+0.06) |
| magic_gamma | inference | 0.070 (0.055–0.099) | 0.066 (0.018–0.110) | not distinguishable (+0.09) |
| online_news | singling out | 0.091 (0.073–0.110) | 0.099 (0.098–0.100) | not distinguishable (−0.72) |
| online_news | linkability | 0.001 (0.001–0.002) | 0.001 (0.000–0.002) | not distinguishable (+0.50) |
| online_news | inference | 0.001 (0.000–0.003) | 0.002 (0.000–0.005) | not distinguishable (+1.00) |
| shoppers | singling out | 0.079 (0.076–0.081) | 0.097 (0.080–0.116) | not distinguishable (−1.53) |
| shoppers | linkability | 0.001 (0.000–0.001) | 0.000 (0.000–0.001) | not distinguishable (+0.33) |
| shoppers | inference | 0.052 (0.000–0.106) | 0.000 (0.000–0.000) | above (+2.02) |

Over 27 pairs: **below 2, not distinguishable 24, above 1.** None of the three calls holds at a
Bonferroni level for 27 comparisons (|z| > 3.20); at 5% per pair, one or two calls in either
direction are expected by chance. The shoppers inference call comes from wide intervals: the
reference's own control attack beat its main attack on two seeds.

<details>
<summary>95% interval of every run (seeds 0, 1, 2)</summary>

| Dataset | Risk | Ectype 0.2.0 | Holdout reference |
| --- | --- | --- | --- |
| adult | singling out | [0.072, 0.118] [0.097, 0.146] [0.073, 0.119] | [0.068, 0.114] [0.062, 0.107] [0.071, 0.115] |
| adult | linkability | [0.000, 0.003] [0.000, 0.003] [0.000, 0.003] | [0.000, 0.003] [0.000, 0.002] [0.000, 0.003] |
| adult | inference | [0.000, 0.095] [0.000, 0.132] [0.000, 0.163] | [0.000, 0.081] [0.000, 0.093] [0.000, 0.138] |
| bank_marketing | singling out | [0.046, 0.089] [0.059, 0.104] [0.054, 0.096] | [0.074, 0.121] [0.054, 0.098] [0.073, 0.120] |
| bank_marketing | linkability | [0.000, 0.002] [0.000, 0.001] [0.000, 0.000] | [0.000, 0.002] [0.000, 0.002] [0.000, 0.000] |
| bank_marketing | inference | [0.000, 0.140] [0.000, 0.169] [0.010, 0.227] | [0.000, 0.152] [0.000, 0.156] [0.000, 0.187] |
| beijing_pm25 | singling out | [0.052, 0.093] [0.025, 0.061] [0.040, 0.080] | [0.072, 0.118] [0.057, 0.103] [0.051, 0.095] |
| beijing_pm25 | linkability | [0.000, 0.002] [0.000, 0.006] [0.000, 0.003] | [0.000, 0.022] [0.000, 0.008] [0.000, 0.009] |
| beijing_pm25 | inference | [0.000, 0.021] [0.000, 0.022] [0.000, 0.008] | [0.000, 0.017] [0.000, 0.023] [0.000, 0.007] |
| california_housing | singling out | [0.052, 0.095] [0.047, 0.090] [0.089, 0.137] | [0.081, 0.126] [0.065, 0.112] [0.081, 0.129] |
| california_housing | linkability | [0.000, 0.009] [0.000, 0.009] [0.000, 0.010] | [0.000, 0.004] [0.000, 0.006] [0.000, 0.006] |
| california_housing | inference | [0.000, 0.034] [0.000, 0.024] [0.016, 0.060] | [0.000, 0.037] [0.000, 0.020] [0.000, 0.023] |
| covertype | singling out | [0.033, 0.070] [0.048, 0.088] [0.061, 0.101] | [0.046, 0.089] [0.049, 0.093] [0.091, 0.139] |
| covertype | linkability | [0.000, 0.004] [0.000, 0.001] [0.000, 0.002] | [0.000, 0.003] [0.000, 0.003] [0.000, 0.003] |
| covertype | inference | [0.000, 0.053] [0.000, 0.041] [0.000, 0.090] | [0.000, 0.060] [0.000, 0.118] [0.000, 0.105] |
| credit_default | singling out | [0.057, 0.101] [0.074, 0.121] [0.054, 0.099] | [0.051, 0.095] [0.076, 0.123] [0.065, 0.111] |
| credit_default | linkability | [0.000, 0.004] [0.000, 0.003] [0.000, 0.004] | [0.000, 0.002] [0.000, 0.005] [0.000, 0.007] |
| credit_default | inference | [0.000, 0.089] [0.000, 0.086] [0.000, 0.050] | [0.042, 0.184] [0.000, 0.001] [0.000, 0.055] |
| magic_gamma | singling out | [0.102, 0.151] [0.071, 0.117] [0.075, 0.119] | [0.068, 0.114] [0.103, 0.153] [0.075, 0.120] |
| magic_gamma | linkability | [0.000, 0.006] [0.000, 0.001] [0.000, 0.005] | [0.000, 0.004] [0.000, 0.010] [0.000, 0.005] |
| magic_gamma | inference | [0.000, 0.167] [0.000, 0.164] [0.000, 0.202] | [0.000, 0.141] [0.001, 0.219] [0.000, 0.184] |
| online_news | singling out | [0.087, 0.132] [0.052, 0.094] [0.068, 0.111] | [0.075, 0.120] [0.077, 0.123] [0.075, 0.121] |
| online_news | linkability | [0.000, 0.004] [0.000, 0.005] [0.000, 0.006] | [0.000, 0.007] [0.000, 0.004] [0.000, 0.005] |
| online_news | inference | [0.000, 0.006] [0.000, 0.013] [0.000, 0.011] | [0.000, 0.003] [0.000, 0.000] [0.000, 0.015] |
| shoppers | singling out | [0.053, 0.098] [0.060, 0.103] [0.059, 0.103] | [0.091, 0.140] [0.058, 0.103] [0.073, 0.120] |
| shoppers | linkability | [0.000, 0.006] [0.000, 0.002] [0.000, 0.004] | [0.000, 0.001] [0.000, 0.003] [0.000, 0.006] |
| shoppers | inference | [0.000, 0.260] [0.000, 0.060] [0.000, 0.201] | [0.000, 0.145] [0.000, 0.000] [0.000, 0.145] |

</details>

The other methods of the benchmark were measured the same way where their samples were kept
(seed 0: CART and SDV Gaussian copula on four tables, ARF on one; three evaluation seeds). Those
rows were measured on 2026-11-27 with the same harness and are independent of the Ectype engine
version; they are in the [raw results](../../benchmarks/compete/reference/RESULTS.md).

## Copies of training rows

Ectype's exact-match check on all 27 Ectype samples (each against its full 20% holdout): within
chance on every one. On five of the nine tables no Ectype row equals any real row; the largest
excess is on shoppers seed 0, 62 rows equal to a training row where chance explains 58 (z 1.27),
on a table where rows like these recur among real records the engine never saw.

The same check measures copies in the benchmark's sequential-tree baseline. That baseline is the
harness's own implementation, `CartAdapter` in `benchmarks/compete/harness/methods.py`: one
scikit-learn decision tree per column with `min_samples_leaf=5`, each value drawn from a real
training row in the same leaf and no smoothing; it is not the R package synthpop. On seeds 0, 1
and 2 its rows equal training rows beyond chance (z > 3.09) on adult (z 11.2, 10.5, 10.7),
bank_marketing (6.1, 5.8, 5.6) and beijing_pm25 (4.9, 4.8, 4.3), on credit_default on two of the
three seeds (3.8, 2.3, 3.7) and on shoppers on two (4.6, 1.6, 3.7); on its seed-0 samples the
estimated share of copied rows is 2.0% on adult, 1.6% on shoppers and 0.4% on bank_marketing and
credit_default. It stays within chance on california_housing, covertype, magic_gamma and
online_news. These are measurements of that implementation with those settings. Seeds 1 and 2
use the benchmark's own per-seed records of the same check at equal reference sizes, since only
the seed-0 samples were kept; at matched size, Anonymeter does not detect these copies.

## SDNist

Ectype 0.2.0 fitted on the whole target table, as many rows generated as the target has, three
generation seeds; scored with SDNist 2.4. The published rows are NIST's own reports, made with
the SDNist version shown.

| Target | Method | Features scored | k-marginal (0–1000) | Propensity error | Unique real records reappearing | Records matched on quasi-identifiers |
| --- | --- | --- | --- | --- | --- | --- |
| national2019 (27,253) | Ectype, seeds 0, 1, 2 | 23 of 24 | 891, 892, 894 | 0.0021, 0.0233, 0.0217 | 7, 8, 6 of 27,159 (≤ 0.03%) | 5.66%, 5.56%, 5.67% |
| national2019 | ARF, synthcity (published, SDNist 2.5) | 24 of 24 | 691 | 0.101 | 4 (0.01%) | 4.06% |
| national2019 | RTVAE, synthcity (published, SDNist 2.5) | 24 of 24 | 273 | 0.198 | 0 (0.0%) | 0.73% |
| national2019 | synthpop CART, 21 features (published, SDNist 2.5) | 21 of 24 | 923 | 0.002 | 654 of 25,774 (2.54%) | 6.59% |
| ma2019 (7,634) | Ectype, seeds 0, 1, 2 | 22 of 24 | 909, 913, 907 | 0.0025, 0.0009, 0.0010 | 1, 1, 0 of 7,626 | 5.04%, 4.95%, 4.82% |
| ma2019 | MOSTLY AI (published, SDNist 2.1) | 20 of 24 | 928 | 0.006 | not reported in 2.1 | other quasi-identifiers |
| tx2019 (9,276) | Ectype, seeds 0, 1 | 21 of 24 | 903, 902 | 0.0008, 0.0029 | 0, 0 of 9,260 | 5.55%, 5.57% |

Published reports: [MOSTLY AI on ma2019](https://pages.nist.gov/privacy_collaborative_research_cycle/select_results/20230314/MOSTLY_AI/MOSTLY_AI_SD_Platform/ma2019_ma2019_synthetic_s1_03-15-2023/report.html),
[SDNist sample reports](https://github.com/usnistgov/SDNist/tree/main/sample-reports/acs_excerpt_reports)
(ARF, RTVAE and CART on national2019). None of Ectype's quasi-identifier matches agrees with its
real record on all features. SDNist sets aside a feature when it holds Ectype's `__other__`
label, which the default disclosure policy writes for categories too rare to store (`INDP`
everywhere, `DVET` on ma2019 and tx2019, `RAC1P` on tx2019). The third tx2019 seed could not be
scored: SDNist 2.4 stops with an error in its own plotting code on that file.

## Limits

- Three seeds per table (two for one SDNist target), one Ectype sample per seed.
- These attacks measure what they test: singling out by three-column predicates, linkability by
  nearest neighbours, inference by nearest neighbours. Not distinguishable from the reference
  means these attacks found no advantage of that size; a different attack, or a smaller effect
  than the test can see, is not ruled out.
- The comparison is made at the size of half the holdout; full-size samples have no equally
  large real reference.
- SDNist has no holdout, so its counts of reappearing records have no chance baseline; the
  exact-match check supplies one.
- California Housing was also used during development of the engine, for the coordinate
  modelling of 0.2.

These are measured results of specific attacks and scores. Code, settings and every run:
[`benchmarks/compete/reference/`](../../benchmarks/compete/reference/README.md).
