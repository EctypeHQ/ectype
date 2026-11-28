# Remote run log

Facts about the full remote run that the published report must state. Times are UTC.

## Run

- Started 2026-11-26 03:07. 540 jobs: 9 datasets × 5 seeds × 12 methods.
- Hardware: one rented RTX 3090 box (AMD Ryzen 9 5950X, 32 logical CPUs, 62 GB RAM).
- Lanes: `cpu`, `gpu-a`, `gpu-b`, `arf-1..3`. The two GPU lanes share the one GPU.

## Deviation 1: Synthcity TabDDPM crashed on two datasets; adapter workaround deployed mid-run

**What failed.** `synthcity-ddpm` (synthcity 0.2.12) failed about 7 seconds into training with
`RuntimeError: CUDA error: device-side assert triggered` in `index_to_log_onehot`:

| Job | Failed at |
| --- | --- |
| `credit_default`, seed 0 | 03:40 |
| `online_news`, seed 0 | 05:00 |
| `credit_default`, seed 1 | 05:23 |

**Cause.** A defect in the library, not in the data or the harness. The plugin classifies columns
twice:

1. Its `TabularEncoder` decides on the raw values which columns are continuous (more than 10
   distinct values) and quantile-transforms those to normal scores.
2. `TabDDPM.fit` decides again on the *transformed* values: any column with at most 10 distinct
   values is treated as categorical, and its values are used directly as class indices.

When the quantile transform collapses a continuous column to 10 or fewer distinct values, step 2
turns it into a "categorical" column whose "indices" are normal scores such as −5.199, and
`one_hot` fails. The columns that trigger it (seed 0 training splits):

| Dataset | Column | Distinct raw values | Distinct after the library's transform |
| --- | --- | --- | --- |
| `credit_default` | `PAY_3` | 11 | 10 |
| `online_news` | `n_non_stop_words` | 1,402 | 2 |

The other seven datasets have no such column at seed 0.

**Workaround.** `DdpmAdapter` now runs the fit inside `_ddpm_index_guard` (see
`harness/methods.py`). Inside it, step 2 keeps a column categorical only when its values are
valid class indices (whole numbers in `[0, classes)`); otherwise the column stays continuous,
which is how the library's own encoder classified it in step 1. Nothing else about the model,
its preprocessing or its hyperparameters changes.

- The guard changes behaviour only where the unpatched library would crash. A job that completed
  without it is therefore unaffected, so rows written before the deployment remain valid.
- When the guard acts, the affected column names are written to that row's `notes`.

**Deployment.** The patched `harness/methods.py` replaced the original on the box at 05:26:01
(sha256 `5e527d39…`; the original is kept beside it as `methods.py.orig-20261126T0530Z`). Each
job runs in a fresh process, so every `synthcity-ddpm` job started after that time uses it.

**Re-runs.** The three failed jobs above were re-run in an extra lane, `retry-ddpm`, started at
05:26 while the two GPU lanes were still running. During that lane the GPU was shared by three
processes instead of two (`gpu_shared=3` in those rows), so wall-clock times of GPU jobs that
overlap it are slightly inflated.

**How to report it.** State both facts: the library as released cannot fit these two datasets,
and its results on them were obtained with the workaround described here.

**Where the workaround acted** (as of 502 collected rows): 8 `synthcity-ddpm` rows. On
`credit_default` the affected columns vary by seed (`PAY_2`, `PAY_3`, `PAY_4` in different
combinations); on `online_news` it is `n_non_stop_words` on every seed so far.

## Deviation 2: Synthcity TabDDPM produced NaNs on one job (no workaround)

`covertype`, seed 3, failed at 10:50 with `ValueError: found NaNs in sample`, raised by the
library's own sampler (`gaussian_multinomial_diffsuion.py`, `sample_all`). The workaround of
deviation 1 did not act on this dataset. The other covertype seeds completed. This is a
divergence inside the library for this seed; it is reported as a failed run and is not retried
with different settings.

## Collection

The local watcher that copied results every 15 minutes was stopped at about 10:30 when the
local machine ran low on memory. Results after that were copied by hand (502 rows at 10:53).

## First pass complete

Finished 2026-11-26 13:21. 540 rows collected and checked: 538 ok, 2 failed
(`covertype`, `synthcity-ddpm`, seeds 3 and 4, both `found NaNs in sample`; deviation 2 applies
to both). No evaluation errors on any ok row. Every dataset x method cell has five seeds.

## Second pass: Ectype's methods only, with the updated engine

Started 13:23 on the same box, CPU only, into origin `remote2` (the first-pass rows in `remote`
are untouched, so the engine before and after can be compared).

- Engine: commit `307c6ea` (format 0.4.0): mixed marginals, chain copula, orderings by
  dependence, computed columns, weekly calendars, pseudonymised categoricals, identifier fixes.
- Methods: `ectype`, `ectype-auto`, `ectype-independent`, `ectype-forest`, `ectype-chain`
  (new). 9 datasets x 5 seeds x 5 methods = 225 jobs, three lanes of 10 threads.
- Harness: updated to the local version (adds the `ectype-chain` method and records the hash of
  the engine actually imported). The competitor adapters are unchanged from the first pass.
- Timing note: first-pass rows were measured while GPU lanes were also running; second-pass
  rows run with only three CPU lanes active, so Ectype's wall-clock times in the two passes are
  not directly comparable with each other.
- The shutdown timer was replaced at 13:22 with one that stops the instance 30 minutes after
  this pass finishes, or after 5 hours.

## Second pass complete; instance destroyed

- Second pass finished 2026-11-26: 225 of 225 rows ok, no evaluation errors, one engine source
  hash (`9159f0ca1769c81b`) across all rows, five seeds in every cell.
- All results and logs from both passes (540 + 225 rows) were copied to the local machine and
  checked before the instance was destroyed.
- Instance 62621133 destroyed on 2026-11-26. No instances remain on the account.
- Total cost of both passes: about $4.40.

## Third pass: Ectype's six methods on the release candidate

Run 2026-11-27 02:32 to 03:42 UTC on a second rented box (vast.ai instance 62787063, CPU lanes
only, three lanes of 10 threads), into origin `remote3`.

- Engine: commit `c778150`. Since the second pass the default joint model became the chain
  model, so the method named `ectype` (nothing passed) now fits what `ectype-chain` fitted
  before; `ectype-fast` and `ectype-best` are the two other effort levels.
- Methods: `ectype`, `ectype-fast`, `ectype-best`, `ectype-auto`, `ectype-forest`,
  `ectype-independent`. 9 datasets x 5 seeds x 6 methods = 270 jobs.
- Result: 270 of 270 rows ok, no evaluation errors, one engine source hash, five seeds in every
  cell.

Gate against the second pass (`run.py compare --base remote2 --new remote3 --base-method
ectype-chain --new-method ectype`; a different box from the second pass, so times are not
compared): classifier AUC 0.6996 to 0.6993, quality 0.9748 to 0.9747, utility 0.7020 to 0.7019,
membership AUC 0.5030 to 0.5034, worst-case membership AUC 0.5079 to 0.5075 (covertype). The
gate's strict rule flagged four differences that hold on every seed and are small: adult
classifier AUC 0.5509 to 0.5537; online_news classifier AUC 0.9998 to 0.9999, quality 0.9713 to
0.9704 and utility 0.1171 to 0.1152.

One difference was looked into. California housing membership AUC went from 0.5029 to 0.5072.
The tolerance rule of ADR-0015 (commit `71930ad`) makes the engine model the pair `households`
and `population` the other way round: the difference column is now taken from `households`
where it was taken from `population`, and the trees are about 15% larger. No generated row
equals a training row in either pass, and the privacy risk stays `low`.

## Final pass: the release engine

Run 2026-11-27 04:18 to 05:28 UTC on the same box, same lanes and same six methods, into origin
`remote4`. The published report takes every Ectype row from this pass.

- Engine: commit `60a2094`, whose `src/ectype` is git tree `1681b8a54d68` (source hash
  `5b7bd8f1910bc2f6`). The change since the third pass: a whole-number column with few distinct
  values keeps a parametric count family only when that family scores at least as well on
  held-out rows as the observed frequencies; and the comparison of two fingerprints discounts
  the chance level of two association measures.
- Result: 270 of 270 rows ok, no evaluation errors, one engine source hash, five seeds in every
  cell. A smoke run (`smoke4`, adult) passed before the pass started.

Gate against the third pass (`run.py compare --base remote3 --new remote4 --base-method ectype
--new-method ectype`; same box, harness and methods): **PASS**.

| metric | third pass | final pass | verdict |
| --- | --- | --- | --- |
| classifier AUC | 0.6993 | 0.6999 | within seed noise |
| quality score | 0.9747 | 0.9748 | within seed noise |
| utility (TSTR) | 0.7019 | 0.6994 | within seed noise |
| membership AUC | 0.5034 | 0.5039 | 6 of 45 runs higher, none lower |
| worst-case membership AUC | 0.5075 | 0.5075 | does not rise (covertype in both) |
| fit time, s | 25.7 | 25.8 | within seed noise |

Thirty-nine of the 45 paired runs are identical on membership AUC. The change shows on one
dataset: on beijing_pm25 the membership AUC goes from 0.5018 to 0.5061, higher on all five
seeds, with utility 0.4335 to 0.4102 (lower on four of five seeds, within seed noise) and
quality unchanged (0.9866 to 0.9864). No generated row equals a training row on any seed, and
the privacy risk stays `low`.

**The release differs from the benchmarked commit in four files of `src/ectype`,** none of them
part of fitting or generation: `cli.py` (help text of `generate` and `author`),
`fingerprint/container.py` (one error message), `reporting/__init__.py` and
`reporting/findings.py` (a `text` property on a report finding).

## Final pass complete; instance destroyed

- All rows and logs of the third and final passes (270 + 270) were copied to the local machine
  and checked before the instance was destroyed.
- Instance 62787063 destroyed on 2026-11-27 05:35 UTC. No instances remain on the account.
- The box cost $0.228 per hour.

## Fifth pass: the 0.2.0 engine (release gate for 0.2)

Run 2026-11-28 02:30 to 03:50 UTC into origin `remote5`: Ectype's six methods, nine datasets,
five seeds, CPU only, the same lanes and thread settings as the final pass of 0.1.0. The
published report now takes every Ectype row from this pass
(`run.py report --origins remote remote2 remote5`).

- Engine: commit `7252fc9`, whose `src/ectype` is git tree `bb206beda13b` (source hash
  `bfa9f98abf362ea9`), version 0.2.0, fingerprint format 0.5.0.
- **A different machine from the earlier passes.** A rented AMD EPYC 7B13 (256 logical CPUs,
  504 GB RAM), 10 threads per job as before; the earlier passes ran on an AMD Ryzen 9 5950X.
  Scores do not depend on the CPU. Fit times do, so the fit times of this pass and of
  `remote4` are not like for like, and the gate's verdicts on fit time are not a claim.
- Result: 270 of 270 rows ok, none failed or timed out, no evaluation errors, one engine
  source hash, five seeds in every cell.

Gate against the 0.1.0 release pass (`run.py compare --base remote4 --new remote5
--base-method ectype --new-method ectype`): **PASS** (no fidelity metric worse beyond seed
noise; worst-case membership AUC does not rise).

| metric | 0.1.0 (`remote4`) | 0.2.0 (`remote5`) | verdict |
| --- | --- | --- | --- |
| classifier AUC | 0.6999 | 0.6712 | better beyond seed noise (16 of 45 runs better, 3 worse; p = 0.004) |
| quality score | 0.9748 | 0.9753 | within seed noise |
| utility (TSTR) | 0.6994 | 0.7065 | within seed noise |
| membership AUC | 0.5039 | 0.5026 | lower beyond seed noise (17 of 45 runs lower, 2 higher) |
| worst-case membership AUC | 0.5075 | 0.5053 | does not rise (covertype in both) |
| fingerprint size, KB | 248 | 249 | within seed noise overall |

Where the change is. Five of the nine datasets (adult, credit_default, bank_marketing,
shoppers, magic_gamma) score the same as under 0.1.0 on every seed. The improvement comes from
three:

| dataset | classifier AUC, 0.1.0 | 0.2.0 | note |
| --- | --- | --- | --- |
| california_housing | 0.7119 | 0.5709 | better on all five seeds; utility 0.7446 to 0.7858, also on all five. Latitude and longitude are modelled as a pair |
| covertype | 0.8664 | 0.7686 | better on four seeds, none worse: within seed noise by the gate's rule |
| beijing_pm25 | 0.7004 | 0.6815 | better on all five seeds; quality 0.9864 to 0.9894 |

online_news is unchanged (0.9999): a classifier still tells its generated rows from real ones.
California Housing was used during development of 0.2, so its improvement is not an
out-of-sample result.

One thing got larger: the fingerprint of california_housing grows from 111 KB to 134 KB on
every seed (the model of the coordinate pair). On four other datasets the file is larger by
less than 1 KB on every seed, which the gate marks as "worse beyond seed noise" because the
sign is the same on all five; file size is not a fidelity metric and does not decide the gate.

## Fifth pass complete; instance destroyed

- All 270 rows and the logs were copied to the local machine and checked (`run.py progress
  --origin remote5`: complete) before the instance was destroyed.
- Instance 62950018 destroyed on 2026-11-28 03:55 UTC. No instances remain on the account.
- The box cost $0.136 per hour; the pass cost about $0.43.
