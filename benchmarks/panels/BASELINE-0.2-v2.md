# The 0.2 baseline under protocol version 2

The methods, tables and seeds of `BASELINE-0.2.md` (the seven development panels; methods
table, panel, suggestion; seeds 0, 1 and 2), run again under `PROTOCOL-v2.md` (frozen
2026-11-28, SHA-256 `a57a1b86345f2f925bf26dbd04287270ce338cccd2593bdebec30d302a1ce69b`) with
the frozen files. The result lines are `results-panelbench-0.2-v2.jsonl` beside this file: 84
lines, all `ok`, no `v2_error`, one set of code hashes, one engine. This is the baseline every
later run under version 2 is paired with.

**Engine.** 0.2.0 from the tag `released-0.2.0` (`git archive released-0.2.0 src`, imported
through `PYTHONPATH`); its source hash `bfa9f98abf362ea9` is in every line. See the erratum in
the protocol's section 10: the version-1 baseline ran on a later source with the same version
string; every score is equal, the recorded fingerprint file sizes are about 4 kB larger.

**Check 1: version 1's scores.** `compare_v1.py` on the recorded version-1 baseline
(`results-panelbench-0.2.jsonl`) against this run: lines compared 84; values compared 7,284;
differences 0. Left out of the equality: the wall times, `fingerprint_bytes` (listed line by
line by the script), and the entries that name a run.

**Check 2: the run on the draft.** Every version-2 value of this run against the run made on
the draft of the protocol before the freeze
(`internal/measurements/0.4-panel-protocol-v2/results-panelbench-0.2-v2.jsonl`): 2,898 values
compared, differences 0.

**Commands** (from the repository root; about 55 minutes, one table per process,
`POLARS_MAX_THREADS=3`, `PYTHONPATH=<tree>/.work/engine-0.2.0/src`, the environment of
`benchmarks/compete`):

    python benchmarks/panels/bench_run.py prepare --data <public-data>/business-panels \
        --table <table> --work .work/panelbench
    python benchmarks/panels/bench_run.py run --table <table> --work .work/panelbench \
        --out benchmarks/panels/results-panelbench-0.2-v2.jsonl \
        --label 0.2.0-protocol-v2 --engine-source released-0.2.0
    python benchmarks/panels/compare_v1.py benchmarks/panels/results-panelbench-0.2.jsonl \
        benchmarks/panels/results-panelbench-0.2-v2.jsonl
    cd benchmarks/panels && python bench_report_v2.py results-panelbench-0.2-v2.jsonl

**How to read the tables.** Every score stands beside the same score of the real holdout
entities against the training entities; what a method must match is that reference, not a
fixed number. Tables marked *few entities* have fewer than 20 entities scored on a seed: the
share there is a share of a handful of entities.

The tables below are the output of `bench_report_v2.py` on this run, unedited.

Result lines: 84; seeds [0, 1, 2]; engines [('0.2.0', 'bfa9f98abf362ea9', 'released-0.2.0')]; lines with v2 84; v2 errors 0

### Trajectory exposure

Mean over seeds. The null is not 0.5 (training has twice the holdout's entities): compare with the real-holdout row. *Few entities*: fewer than 20 scored on a seed.

| Table | Method | share closer to training | scored n (s0/s1/s2) | share, all holdout (alt) |
|---|---|---|---|---|
| co-retail | *real holdout* | 0.656 | 173/173/174 | 0.656 |
| co-retail | table | 0.744 | 317/322/318 | 0.743 |
| co-retail | panel | 0.683 | 326/340/336 | 0.682 |
| co-retail | suggestion | 0.683 | 326/340/336 | 0.682 |
| ct-prison | *real holdout* | 0.546 (few entities) | 7/8/6 | 0.546 |
| ct-prison | table | 0.953 (few entities) | 13/12/14 | 0.947 |
| ct-prison | panel | 0.736 (few entities) | 15/15/15 | 0.711 |
| ct-prison | suggestion | 0.736 (few entities) | 15/15/15 | 0.711 |
| ebrp-library | *real holdout* | 0.600 (few entities) | 5/5/5 | 0.600 |
| ebrp-library | table | n/a (few entities) | 0/0/0 | n/a |
| ebrp-library | panel | 0.767 (few entities) | 10/10/10 | 0.733 |
| ebrp-library | suggestion | 0.767 (few entities) | 10/10/10 | 0.733 |
| eurostat-nights | *real holdout* | 0.725 | 182/183/181 | 0.725 |
| eurostat-nights | table | 0.730 | 362/361/363 | 0.728 |
| eurostat-nights | panel | 0.732 | 357/356/358 | 0.731 |
| eurostat-nights | suggestion | 0.732 | 357/356/358 | 0.731 |
| fdic-banks | *real holdout* | 0.655 | 424/416/437 | 0.655 |
| fdic-banks | table | 0.606 | 821/837/804 | 0.606 |
| fdic-banks | panel | 0.675 | 869/865/851 | 0.675 |
| fdic-banks | suggestion | 0.675 | 869/865/851 | 0.675 |
| ny-nursing | *real holdout* | 0.629 | 119/120/120 | 0.629 |
| ny-nursing | table | 0.757 | 238/237/237 | 0.756 |
| ny-nursing | panel | 0.627 | 239/235/236 | 0.624 |
| ny-nursing | suggestion | 0.627 | 239/235/236 | 0.624 |
| tx-beverage | *real holdout* | 0.654 | 335/342/349 | 0.654 |
| tx-beverage | table | 0.693 | 641/640/635 | 0.692 |
| tx-beverage | panel | 0.679 | 696/688/695 | 0.678 |
| tx-beverage | suggestion | 0.679 | 696/688/695 | 0.678 |

### n-gram exposure

Joint decile symbols over the measures, k = 3; mean over seeds.

| Table | Method | share of k-grams found in T | holdout's share | k-grams (s0/s1/s2) | per measure (alt) |
|---|---|---|---|---|---|
| co-retail | *real holdout* | 0.922 | 0.922 | 15768/16116/15912 | 0.997 |
| co-retail | table | 0.892 | 0.922 | 8020/8073/8249 | 0.987 |
| co-retail | panel | 0.340 | 0.922 | 26374/26686/26067 | 0.987 |
| co-retail | suggestion | 0.340 | 0.922 | 26374/26686/26067 | 0.987 |
| ct-prison | *real holdout* | 0.765 | 0.765 | 13458/20970/11715 | 1.000 |
| ct-prison | table | 0.655 | 0.765 | 7413/5601/7871 | 0.943 |
| ct-prison | panel | 0.513 | 0.765 | 37586/35905/37889 | 0.999 |
| ct-prison | suggestion | 0.513 | 0.765 | 37586/35905/37889 | 0.999 |
| ebrp-library | *real holdout* | 0.507 | 0.507 | 675/675/820 | 0.953 |
| ebrp-library | table | n/a | 0.507 | 1/0/0 | n/a |
| ebrp-library | panel | 0.401 | 0.507 | 1640/1640/1640 | 0.960 |
| ebrp-library | suggestion | 0.401 | 0.507 | 1640/1640/1640 | 0.960 |
| eurostat-nights | *real holdout* | 0.996 | 0.996 | 12354/12422/12319 | 0.996 |
| eurostat-nights | table | 0.905 | 0.996 | 6032/5848/5891 | 0.905 |
| eurostat-nights | panel | 0.995 | 0.996 | 24046/23775/24305 | 0.995 |
| eurostat-nights | suggestion | 0.995 | 0.996 | 24046/23775/24305 | 0.995 |
| fdic-banks | *real holdout* | 0.040 | 0.040 | 18532/18286/19156 | 0.998 |
| fdic-banks | table | 0.000 | 0.040 | 9036/9002/8887 | 0.359 |
| fdic-banks | panel | 0.014 | 0.040 | 38313/37608/37587 | 0.921 |
| fdic-banks | suggestion | 0.014 | 0.040 | 38313/37608/37587 | 0.921 |
| ny-nursing | *real holdout* | 0.868 | 0.868 | 17344/16748/17311 | 0.999 |
| ny-nursing | table | 0.303 | 0.868 | 8828/9002/8953 | 0.914 |
| ny-nursing | panel | 0.616 | 0.868 | 29210/28339/27932 | 0.997 |
| ny-nursing | suggestion | 0.616 | 0.868 | 29210/28339/27932 | 0.997 |
| tx-beverage | *real holdout* | 0.969 | 0.969 | 19027/18937/19641 | 0.996 |
| tx-beverage | table | 0.591 | 0.969 | 8661/8648/8515 | 0.796 |
| tx-beverage | panel | 0.653 | 0.969 | 35644/35397/35093 | 0.998 |
| tx-beverage | suggestion | 0.653 | 0.969 | 35644/35397/35093 | 0.998 |

### Total per period (distance to training)

Primary: S on as many entities as the holdout (5 draws); mean over seeds.

| Table | Method | change log ratio | lag-1 distance | change log ratio, full S (alt) | lag-1 distance, full S (alt) | change abs. diff. (alt) |
|---|---|---|---|---|---|---|
| co-retail | *real holdout* | 0.172 | 0.044 | 0.172 | 0.044 | 0.025 |
| co-retail | table | 0.195 | 0.379 | 0.375 | 0.349 | 0.025 |
| co-retail | panel | 0.213 | 0.439 | 0.282 | 0.375 | 0.040 |
| co-retail | suggestion | 0.213 | 0.439 | 0.282 | 0.375 | 0.040 |
| ct-prison | *real holdout* | 0.475 | 0.002 | 0.475 | 0.002 | 0.001 |
| ct-prison | table | 5.783 | 0.857 | 5.546 | 0.828 | 0.380 |
| ct-prison | panel | 2.965 | 0.294 | 3.770 | 0.218 | 0.024 |
| ct-prison | suggestion | 2.965 | 0.294 | 3.770 | 0.218 | 0.024 |
| ebrp-library | *real holdout* | 0.126 | 0.066 | 0.126 | 0.066 | 0.009 |
| ebrp-library | table | 2.152 | 0.811 | 1.798 | 0.522 | 1.396 |
| ebrp-library | panel | 0.349 | 0.058 | 0.611 | 0.071 | 0.020 |
| ebrp-library | suggestion | 0.349 | 0.058 | 0.611 | 0.071 | 0.020 |
| eurostat-nights | *real holdout* | 0.160 | 0.029 | 0.160 | 0.029 | 0.046 |
| eurostat-nights | table | 0.180 | 0.082 | 0.201 | 0.043 | 0.051 |
| eurostat-nights | panel | 0.356 | 0.021 | 0.339 | 0.018 | 0.094 |
| eurostat-nights | suggestion | 0.356 | 0.021 | 0.339 | 0.018 | 0.094 |
| fdic-banks | *real holdout* | 0.163 | 0.079 | 0.163 | 0.079 | 0.024 |
| fdic-banks | table | 1.755 | 0.471 | 1.626 | 0.452 | 0.207 |
| fdic-banks | panel | 0.310 | 0.117 | 0.319 | 0.116 | 0.094 |
| fdic-banks | suggestion | 0.310 | 0.117 | 0.319 | 0.116 | 0.094 |
| ny-nursing | *real holdout* | 0.300 | 0.123 | 0.300 | 0.123 | 0.026 |
| ny-nursing | table | 1.361 | 0.412 | 1.054 | 0.365 | 0.222 |
| ny-nursing | panel | 0.255 | 0.410 | 0.351 | 0.414 | 0.017 |
| ny-nursing | suggestion | 0.255 | 0.410 | 0.351 | 0.414 | 0.017 |
| tx-beverage | *real holdout* | 0.109 | 0.362 | 0.109 | 0.362 | 0.009 |
| tx-beverage | table | 0.505 | 0.373 | 0.313 | 0.374 | 0.052 |
| tx-beverage | panel | 0.486 | 0.467 | 0.699 | 0.522 | 0.028 |
| tx-beverage | suggestion | 0.486 | 0.467 | 0.699 | 0.522 | 0.028 |

### Paired comparisons (tables better / worse / unchanged)

| Measure | panel vs table | suggestion vs table | suggestion vs panel |
|---|---|---|---|
| trajectory | 3 / 0 / 3 (1 n/a) | 3 / 0 / 3 (1 n/a) | 0 / 0 / 7 |
| ngram | 0 / 0 / 6 (1 n/a) | 0 / 0 / 6 (1 n/a) | 0 / 0 / 7 |
| total_change_logratio | 4 / 1 / 2 | 4 / 1 / 2 | 0 / 0 / 7 |
| total_acf1 | 3 / 1 / 2 (1 n/a) | 3 / 1 / 2 (1 n/a) | 0 / 0 / 7 |

| Table | trajectory: panel vs table | ngram: panel vs table | total_change_logratio: panel vs table | total_acf1: panel vs table |
|---|---|---|---|---|
| co-retail | better | same | same | same |
| ct-prison | better | same | better | better |
| ebrp-library | n/a | n/a | better | n/a |
| eurostat-nights | same | same | worse | better |
| fdic-banks | same | same | better | better |
| ny-nursing | better | same | better | same |
| tx-beverage | same | same | same | worse |

### Median over tables of the mean excess over the reference

| Measure | table | panel | suggestion |
|---|---|---|---|
| trajectory | 0.074 | 0.044 | 0.044 |
| ngram | 0.000 | 0.000 | 0.000 |
| total_change_logratio | 1.060 | 0.196 | 0.196 |
| total_acf1 | 0.335 | 0.106 | 0.106 |
