# ADR-0015: The default joint model, its work budget, and one rule for dirty rows

**Status:** Accepted (2026-11-26). No change to the manifest: the fingerprint format stays 0.4.0. Changes what `ectype.fit(df)`, `Profiler()` and `ectype profile` do by default, what `joint="auto"` means, and when a relationship with a few exceptions is adopted. Builds on [ADR-0005](0005-structural-transforms.md), [ADR-0008](0008-chain-copula.md), [ADR-0009](0009-orderings-by-dependence.md), [ADR-0011](0011-functional-columns.md), [ADR-0013](0013-entity-groups.md) and [ADR-0014](0014-sums-and-shares.md).

## Context

**The default was not the model the results describe.** In the public head-to-head ([results](../results/compete.md): nine datasets, five seeds) the chain copula of ADR-0008 has a detection AUC of 0.700 and ranks 2.6 of the methods compared; the Gaussian copula, which a user who typed `ectype.fit(df)` or `ectype profile t.csv` got, has 0.911 and ranks seventh. `joint="auto"` did not consider the chain (it was an opt-in candidate) and scored 0.870.

**Nothing bounded the chain's fit time.** A tree is grown for every column on all the columns before it, so the work grows with the square of the number of columns. On a wide table of 78 columns and 240,000 rows the chain fit took 445 s against 118 s for the Gaussian copula; in a sweep of 30 public tables, 6,860 rows by 287 columns took 440 s.

**Four features each had their own idea of "a few dirty rows".** Orderings, computed columns, sums and entity groups each decide whether a relationship holds in data with a few exceptions, each with its own constant, all 0.5%. Entity groups had gained a second rule (2% when the exceptions are confined to a few keys) after a company's phone number disagreed on 0.61% of the rows of a real table. The same 0.5% then refused a five-part valuation sum that holds on 99.32% of the rows that have a total.

Everything below was measured on one shared machine (20 logical cores, other workloads running, 4 threads per fit), so times are indicative. Tables were capped at 60,000 rows (80% fitted, 20% held out). "Sealed" and "holdout" are the pass rates of `ectype.validate`. "Detection AUC" is a 5-fold LightGBM classifier that tells held-out real rows from synthetic rows (0.5: it cannot; the same idea as the head-to-head's metric, on feature columns, categoricals with more than 100 values left out); it is not part of the engine and was run from a scratch script.

## Decision

### 1. The chain copula is the default joint model
`models.base.DEFAULT_JOINT = "chain_copula"`. `Profiler()`, `ectype.fit` and `ectype profile` fit it; every other model stays selectable by name (`joint=`, `--joint`).

What changes for someone who passes nothing, on the nine benchmark tables (seed 0, at most 60,000 rows):

| table (rows fitted x columns) | fit | whole fit s | sealed | holdout | detection AUC | peak MB |
|---|---|---|---|---|---|---|
| adult (26,049 x 15) | default (`chain_copula`) | 18 | 136/137 = 99.3% | 235/236 = 99.6% | 0.553 | 293 |
|  | `joint="auto"`: kept `chain_copula` | 103 | 136/137 = 99.3% | 235/236 = 99.6% | 0.553 | 951 |
|  | old default (`gaussian_copula`) | 12 | 130/137 = 94.9% | 222/236 = 94.1% | 0.736 | 262 |
| bank marketing (36,169 x 17) | default (`chain_copula`) | 34 | 303/306 = 99.0% | 488/491 = 99.4% | 0.538 | 301 |
|  | `joint="auto"`: kept `chain_copula` | 102 | 303/306 = 99.0% | 488/491 = 99.4% | 0.538 | 1210 |
|  | old default (`gaussian_copula`) | 26 | 291/306 = 95.1% | 460/491 = 93.7% | 0.815 | 272 |
| beijing pm25 (35,059 x 12) | default (`chain_copula`) | 19 | 172/179 = 96.1% | 298/312 = 95.5% | 0.691 | 260 |
|  | `joint="auto"`: kept `chain_copula` | 80 | 172/179 = 96.1% | 298/312 = 95.5% | 0.691 | 1027 |
|  | old default (`gaussian_copula`) | 15 | 167/179 = 93.3% | 290/312 = 92.9% | 0.933 | 244 |
| california housing (16,512 x 9) | default (`chain_copula`) | 12 | 111/112 = 99.1% | 194/200 = 97.0% | 0.703 | 217 |
|  | `joint="auto"`: kept `chain_copula` | 43 | 111/112 = 99.1% | 194/200 = 97.0% | 0.703 | 486 |
|  | old default (`gaussian_copula`) | 8 | 101/112 = 90.2% | 190/200 = 95.0% | 0.903 | 215 |
| covertype (40,000 x 55) | default (`chain_copula`) | 123 | 619/634 = 97.6% | 1023/1046 = 97.8% | 0.888 | 541 |
|  | `joint="auto"`: kept `chain_copula` | 217 | 619/634 = 97.6% | 1023/1046 = 97.8% | 0.888 | 1693 |
|  | old default (`gaussian_copula`) | 79 | 491/634 = 77.4% | 871/1046 = 83.3% | 0.997 | 371 |
| credit default (24,000 x 24) | default (`chain_copula`) | 46 | 318/400 = 79.5% | 643/686 = 93.7% | 0.698 | 311 |
|  | `joint="auto"`: kept `chain_copula` | 110 | 318/400 = 79.5% | 643/686 = 93.7% | 0.698 | 855 |
|  | old default (`gaussian_copula`) | 35 | 298/400 = 74.5% | 581/686 = 84.7% | 0.986 | 281 |
| magic gamma (15,216 x 11) | default (`chain_copula`) | 17 | 146/149 = 98.0% | 263/264 = 99.6% | 0.612 | 394 |
|  | `joint="auto"`: kept `chain_copula` | 42 | 146/149 = 98.0% | 263/264 = 99.6% | 0.612 | 624 |
|  | old default (`gaussian_copula`) | 14 | 120/149 = 80.5% | 226/264 = 85.6% | 0.937 | 403 |
| online news (31,715 x 59) | default (`chain_copula`) | 155 | 568/622 = 91.3% | 1039/1112 = 93.4% | 1.000 | 570 |
|  | `joint="auto"`: kept `chain_copula` | 270 | 568/622 = 91.3% | 1039/1112 = 93.4% | 1.000 | 1741 |
|  | old default (`gaussian_copula`) | 73 | 478/622 = 76.8% | 909/1112 = 81.7% | 1.000 | 384 |
| shoppers (9,864 x 18) | default (`chain_copula`) | 15 | 205/233 = 88.0% | 374/414 = 90.3% | 0.626 | 258 |
|  | `joint="auto"`: kept `chain_copula` | 42 | 205/233 = 88.0% | 374/414 = 90.3% | 0.626 | 484 |
|  | old default (`gaussian_copula`) | 12 | 211/233 = 90.6% | 387/414 = 93.5% | 0.879 | 232 |

| over the nine tables | median fit s | mean sealed | mean holdout | mean detection AUC | tables where it is the best of the three on sealed |
|---|---|---|---|---|---|
| default (`chain_copula`) | 19 | 94.2% | 96.3% | 0.701 | 8 of 9 |
| `joint="auto"` | 102 | 94.2% | 96.3% | 0.701 | 8 of 9 |
| old default (`gaussian_copula`) | 15 | 85.9% | 89.4% | 0.910 | 1 of 9 |

The default passes more sealed targets than the old default on eight of the nine tables, and a classifier finds its rows harder to tell from real ones on every table but online news, which one column gives away whatever the joint model (AUC 1.0; the head-to-head names the column). The mean detection AUC, 0.701 against 0.910, is the head-to-head's 0.700 against 0.911 at this one seed. The exception on pass rates is shoppers (9,864 rows): 88.0% of the sealed targets against 90.6%, and 90.3% of the holdout targets against 93.5%, with a detection AUC of 0.626 against 0.879. The default costs a few seconds more on the small tables and about half as much again to twice as much on the two wide ones (covertype 123 s against 79 s, online news 155 s against 73 s), and its peak memory is higher by 0 to 190 MB.

Two things only a Gaussian-copula fingerprint can do are no longer there by default, and are one keyword away (`joint="gaussian_copula"` or `effort="fast"`):

- `calibrate` adjusts pairwise dependence only through a Gaussian copula's correlation matrix. On a chain copula it corrects marginals and missing rates.
- `mutate(correlation=...)` needs a Gaussian copula, and so does `mutate(missing_rate=...)` on a column that has no missing values in the source (the indicator has to be added to the joint model). Both errors now say so. Shifts, scales, multipliers, category probabilities, drift, and the missing rate of a column that already has missing values work on a chain copula (checked on a fabricated table; `tests/unit/test_defaults.py` covers the shift, the two errors and calibration).

`RelationalProfiler` keeps the Gaussian copula for child tables: a child's rows are drawn in closed form from the Gaussian conditional given its parent's values, and another joint model would only be used through its moment-matched approximation. Tables without a parent get the default.

**What the default is worse at.** The chain copula is not better everywhere, and one case was found by the test suite. `benchmarks/synthetic_suite.py::mixed_types` draws five columns (a whole-number age, an income, a segment, a flag, a date) from a Gaussian copula with moderate correlations:

| rows | chain copula: sealed / holdout / detection AUC | Gaussian copula |
|---|---|---|
| 2,000 | 73.1% / 71.4% / 0.577 | 96.2% / 94.6% / 0.529 |
| 5,000 | 73.1% / 73.2% / 0.574 | 100% / 96.4% / 0.506 |
| 20,000 | 100% / 100% / 0.490 | 100% / 100% / 0.496 |

At 5,000 rows the latent correlation between age and income is 0.51 in the source and 0.31 in the chain's sample (age and the flag: 0.21 and 0.06). The age has 51 values that each hold more than 0.5% of the rows, so the chain models it as 51 atoms that only a tree predicts; the linear base of ADR-0008 applies to the continuous part of a column, which here is 1.8% of it, and at this size the trees keep two leaves. Lighter pruning or three trees per column did not change the sealed rate. On the real small tables measured below (2,200 to 7,500 rows) the chain is far ahead of the Gaussian copula, so this is not a rule about row counts: it is smooth, moderate dependence on a many-valued discrete column, in a table with little else to find. `joint="auto"` picks a parametric copula on this table and `effort="fast"` fits one (`tests/unit/test_defaults.py`). Giving atoms of an ordered column a linear base is the obvious next step for the model, and was not attempted here.

**A defect of the chain copula fixed on the way.** A categorical that the encoder models conditionally on another (a depot on its zone: `LatentAtoms.parent`) was drawn from its leaf whatever its parent's sampled value. When the leaves are not pure in the parent (a third column, the depot's dock count, predicted the depot better than the zone did), 47.7% of the generated rows named a depot of another zone, against 0.2% for the Gaussian copula; and where an entity group then repaired the rows ([ADR-0013](0013-entity-groups.md): the key follows its anchor), the redraw over-represented the frequent keys by 20 to 40% and the validation of that table failed. A conditional child now draws only among the atoms its parent's value allows: those the parent does not make more than twenty times rarer than they are overall (`PARENT_MIN_LIFT = 0.05`, a judgement: the encoder's smoothed tables give a combination that never occurs a lift near 1e-3), and the proportional fitting of the atom frequencies sees the same restriction. On that table: 0.0% of the rows off their zone, the five most frequent depots within 7% of their source counts, sealed targets 12/12 (`tests/unit/test_chain.py`, `tests/integration/test_entity_reference_interactions.py`). No array is added to the model.

### 2. `joint="auto"` starts from the default
`select_joint_by_targets` fits every candidate (the chain, Gaussian, mixture, vine and forest copulas), decodes a common 5,000-row sample from each and scores it on the calibration targets it passes and on its energy distance to the source, as before. What changed is the baseline and how strict the comparison is:

- **The baseline is the default model**, not the Gaussian copula. It is kept unless a candidate is no worse on both criteria and clearly better on one.
- **"No worse on energy" means not higher.** It used to allow 10% + 0.001. That slack was sized for a Gaussian baseline; the chain's energies are 0.0003 to 0.0007, and the energy of one model varies by 0.00007 to 0.00015 between samples (standard deviation over 8 samples of 5,000 rows, two tables). With the old slack the forest copula replaced the chain on two of the nine tables on the strength of 5 more calibration targets (of 86 and 131) while its energy was 33% and 51% higher, and the result was worse where it could be checked:

| table | calibration targets passed: chain / forest | energy: chain / forest | sealed: chain / forest | detection AUC: chain / forest |
|---|---|---|---|---|
| Beijing PM2.5 | 122 / 127 of 131 | 0.00051 / 0.00077 | 172 / 172 of 179 | 0.690 / 0.828 |
| California housing | 80 / 85 of 86 | 0.00043 / 0.00057 | 111 / 106 of 112 | 0.703 / 0.749 |

With the rule as it is now, on the nine tables:

| table | calibration targets | chain: passed / energy | best other model: passed / energy | chosen |
|---|---|---|---|---|
| adult | 97 | 95 / 0.00035 | forest_copula: 92 / 0.00032 | chain_copula |
| bank marketing | 183 | 182 / 0.00043 | gaussian_copula: 167 / 0.00054 | chain_copula |
| beijing pm25 | 131 | 122 / 0.00051 | forest_copula: 127 / 0.00077 | chain_copula |
| california housing | 86 | 80 / 0.00043 | forest_copula: 85 / 0.00057 | chain_copula |
| covertype | 410 | 394 / 0.00058 | forest_copula: 326 / 0.00310 | chain_copula |
| credit default | 284 | 255 / 0.00040 | forest_copula: 253 / 0.00064 | chain_copula |
| magic gamma | 113 | 113 / 0.00079 | gaussian_mixture_copula: 109 / 0.00111 | chain_copula |
| online news | 488 | 420 / 0.00050 | gaussian_copula: 374 / 0.00113 | chain_copula |
| shoppers | 179 | 152 / 0.00059 | gaussian_copula: 157 / 0.00086 | chain_copula |

On these nine tables auto keeps the chain copula every time, so it is no worse than the default there because it is the default there, at five times the fit time (median 102 s against 19 s) and 1.6 to 4 times the peak memory.

So auto now means: *the default, unless another model passes clearly more calibration targets and is at least as close in energy (or is clearly closer in energy and passes about as many targets)*. It fits five models and takes several times as long as the default. It is for tables that are unlike the benchmark ones (on data drawn from a Gaussian copula it does pick a parametric copula; `tests/unit/test_review_fixes_remaining.py`), not a way to beat the default on ordinary ones.

Honest limit: both criteria are computed on a 5,000-row sample and are noisy at the level at which the better models differ. The rule was tightened on the nine tables it is reported on; it has not been validated on others.

### 3. A work budget for the chain's tree search
**Where the time goes.** One uncapped chain fit per table, with its parts timed:

| table | rows fitted | latent columns | chain fit s | growing trees s | re-standardisation draws s | median tree depth | s per row and predictor of a tree |
|---|---|---|---|---|---|---|---|
| SBA 7(a) loans | 48,000 | 41 | 39 | 31 | 3 | 15 | 1.1e-6 |
| BTS on-time flights | 48,000 | 84 | 111 | 94 | 6 | 8 | 0.76e-6 |
| HMDA Delaware | 48,000 | 112 | 147 to 183 | 160 | 10 | 15 | 0.55e-6 to 0.73e-6 |
| GHCN daily, Central Park | 46,130 | 131 | 58 | 47 | 6 | 6 | 0.16e-6 |
| Household Pulse Survey | 7,524 | 220 | 121 | 102 | 14 | 9 | 0.58e-6 |
| covertype (benchmark) | 40,000 | 54 | 38 | | | | 0.87e-6 (whole chain fit) |
| online news (benchmark) | 31,715 | 59 | 82 | | | | 2.0e-6 (whole chain fit) |

- **Growing the trees is 80 to 88% of the chain's fit.** Each level of a column's tree makes one pass over its rows for every earlier column, so a fit costs about `rows x columns^2 / 2` passes. A least-squares fit over the 572 trees of these five fits gives `seconds = predictors x depth x (9e-5 + 5.6e-8 x rows)` (R² 0.84): linear in rows, linear in predictors, and a fixed cost per predictor worth 700 to 1,600 rows.
- **Depth matters and cannot be known before the fit.** The last column divides the time by what can be counted beforehand, `trees x sum over columns of earlier columns x (0.7 x rows + 2,000)`: the same count costs four to seven times more where trees go 15 levels deep than where they stop at 6, and the two benchmark tables at the foot of the table (not timed in parts) show the spread is wider still: 0.16e-6 s on one table and 2.0e-6 s on another.
- **Cardinality does not matter.** The time per predictor, level and row is the same (1.3e-8 to 5.7e-8 s) for targets of 2 to 6 classes and for targets of more than 20, and for predictors of few or many bins: candidates are found by sorting on (node, bin).
- **Memory grows with the columns, not the rows.** The re-standardisation holds 2^17 seeded rows of every latent column in model coordinates, about 3.8 MB per latent column: peak resident memory was 582 MB at 41 latent columns, 894 MB at 84, 1,045 MB at 112 and 1,208 MB at 193 (Gaussian copula on the last two: 585 and 527 MB). This ADR does not change that.

**A count made before the fit was tried first, and was not good enough.** The first version of the rule priced a fit before it started, by the count above, gave every column of a fit beyond the budget (8e7 of those units) the same number `K` of predictors, and was run on the public sweep. The same planned work then took 25 s of chain time on one table and 185 s on another, a factor of seven, and the table whose trees are shallow paid for the ones whose trees are deep: the weather-station table (GHCN, 131 latent columns, most of them sparsely filled) was held to 19 predictors per column and passed 556 of 613 sealed targets where the full fit passes 579, to save 30 s of a fit that takes 88 s in full; the replicate-weights table (160 latent columns) was barely limited (100 predictors) and still took 301 s. So the fit counts its work as it goes.

**The rule** (`ChainCopula.fit`, `models.chain.affordable_predictors`):

1. **Work is counted in passes, as the fit makes them.** Growing one level of a tree is one pass over the rows of the nodes that can still be split, for every predictor the tree may use: `predictors x (rows + 2,000)` (the 2,000 is the fixed cost of a pass, from the regression above).
2. **The budget is 1e9 passes** (`DEFAULT_WORK_BUDGET`). A pass took 47 to 122 ns on the public tables below (median 68; other jobs running), so the budget is 47 to 122 s of tree growing: about a minute, two where passes are slowest.
3. **Before each column, the fit prices the columns still to come**: for each, its earlier columns, times the rows it has (a column that is mostly empty costs little, and one too sparse to be fitted nothing), times the levels this fit's trees have searched so far per row and predictor offered to them (before any tree is grown: 6, `WORK_LEVELS`). While what is left of the budget covers them, the column is fitted in full.
4. When it does not, **the column's trees choose among at most `K` of its earlier columns**: the largest `K` with which the columns still to come fit into what is left, not below 16 (`MIN_PREDICTORS`). Which `K`: the ones whose best single split of the column's rows gains most, by the tree's own criterion (`_screen`, on up to 20,000 rows; it uses no random numbers). The look that chooses them is paid for from the budget too, at 0.3 of a pass (`SCREEN_PASS`; measured: 18 to 28 ns per row and predictor against 47 to 122). The linear base, the local lines and the copies of ADR-0008 still see every earlier column. Since the first columns of the chain have few predecessors, a limit falls on the later ones, and it is priced again at every column: a fit whose trees turn out shallow gets its predictors back.
5. **Rows are the last resort, and decided before the fit** (`plan_work`), because they cannot be changed during it: only when 16 predictors per column, at 6 levels, would not fit are **rows subsampled**, not below 20,000. At the default settings that starts at 144 latent columns for 100,000 rows (the most rows a chain is fitted on) and at 245 for 48,000.
6. **The count is of work, not of seconds**, so what a fit is limited to does not depend on how fast or how busy the machine is: the same data and seed give the same model (`tests/unit/test_defaults.py`).

What the count cannot know is the price of the columns still to come: it assumes their trees will search as many levels as the trees so far. On the eight public tables below that it limits, the fit ended between 0.9% under and 0.8% over its budget.

Predictors before rows, and not a cheaper model, because that is what the measurements say. Three wide public tables, each fitted with the chain in full, with the trees of every column limited to the same `K` predictors (`joint_options={"max_predictors": K}`), on half its rows, and with the Gaussian copula:

| table (rows fitted x latent columns) | fit | chain s | whole fit s | sealed | holdout | detection AUC |
|---|---|---|---|---|---|---|
| HMDA Delaware (48,000 x 112) | in full | 147 | 212 | 95.7% | 94.1% | |
| | `K = 32` | 102 | 163 | 95.8% | 94.0% | |
| | `K = 16` | 66 | 135 | 96.1% | 93.9% | |
| | in full, 24,000 rows | 88 | 157 | 95.3% | 92.5% | |
| | Gaussian copula | | 70 | 78.4% | 77.1% | |
| CMS hospital cost reports (4,888 x 193) | in full | 108 to 117 | 197 to 204 | 86.2% | 89.1% | 0.771 |
| | `K = 64` | 93 | 182 | 84.3% | 87.7% | 0.758 |
| | `K = 32` | 63 | 146 | 83.5% | 86.6% | |
| | `K = 16` | 51 | 138 | 81.3% | 85.7% | 0.793 |
| | Gaussian copula | | 82 | 72.0% | 76.7% | |
| Household Pulse Survey (7,524 x 220) | in full | 121 | 205 | 94.0% | 93.1% | |
| | `K = 32` | 42 | 103 | 93.3% | 92.5% | |
| | Gaussian copula | | 65 | 80.5% | 74.4% | |

- **Limiting the predictors costs little, and sometimes nothing.** HMDA keeps its pass rates down to 16 predictors for less than half the chain time. The survey loses 0.7 points at 32. The cost reports lose the most: 1.9 points of sealed targets at 64 predictors and 4.9 at 16, with a detection AUC that does not move until 16.
- **Halving the rows costs more than limiting the predictors**, for less time saved (HMDA: 1.6 points of holdout targets against 0.2).
- **Falling back to the Gaussian copula above some width would cost far more** than either: limited to 16 or 32 predictors the chain still passes 9 to 18 points more sealed targets than the Gaussian copula on these tables.
- **A deeper screen did not pay.** Crediting each predictor with its best gain in the first three levels of a greedy tree (seven nodes, so that a predictor which repeats the root's split gives way to one that explains what is left) gave 83.9% / 86.8% on the cost reports at `K = 32` and 84.6% / 88.8% at `K = 64`, and 92.9% / 93.0% on the survey at `K = 32`: within about a point of the root screen either way, for 11 and 23 s more of chain time at `K = 32` (measured while other jobs ran). The root screen is used (`SCREEN_LEVELS = 1`).

**What the user is told, and how to force a choice.** `fp.diagnostics["joint"]` records the model, why it was fitted and what was limited (`limits`: the budget, the passes made growing trees and choosing predictors, what the fit would have taken in full at the levels its trees searched, the number of columns limited and the fewest predictors any of them got, `fit_rows`, `source_rows`, and a sentence). `ectype profile` prints it, e.g. `joint model: chain_copula (effort="balanced", the default); to keep the fit within its work budget, the trees of 68 of the model's 111 columns chose among their best-screened earlier columns (at least 16 each) (effort="best" fits in full)`. `ectype inspect` shows the limit when there was one. The same numbers are in the chain copula's `params`. To force: `effort="best"` (or `joint_options={"work_budget": None}`) fits in full; `joint_options={"max_predictors": 32}` gives every column the same number yourself (the budget is then not applied); `joint_options={"work_budget": 2e9}` sets another budget; `joint=` names another model.

**Cost and fidelity effect of the rule** on the public tables it limits: see *Measurements*.

### 4. `effort`: a setting for people who think in time
`Profiler(effort="fast" | "balanced" | "best")` and `ectype profile --effort`. A level names the joint model that is fitted when `joint=` names none, and the chain copula's work budget; an explicit `joint=` wins over the model, and `joint_options` override the level's options.

| level | fits | measured |
|---|---|---|
| `fast` | the Gaussian copula | the "old default" rows of this ADR: the shortest fit (median 15 s on the nine benchmark tables), the smallest fingerprint, and the least faithful (mean detection AUC 0.91, sealed 85.9%) |
| `balanced` (default) | the chain copula within its work budget | the "default" rows: median 19 s, detection AUC 0.70, sealed 94.2%. None of the nine benchmark tables is limited at 60,000 rows: the two widest were fitted again under the final rule and took 6.0e8 (online news) and 3.8e8 (covertype) passes, with the results of section 1 to the last target; the other seven cannot reach 1e9 passes at any tree depth |
| `best` | the chain copula in full (`work_budget=None`) | identical to `balanced` on every table within the budget (all nine benchmark tables); on the five public tables the budget limits most (*Measurements*, "balanced against best") it took 1,342 s of fitting against 1,089 s, for pass rates within about a point of `balanced`, above on two tables and below on three |

`best` does not add trees or compare models: three trees per column (`joint_options={"n_trees": 3}`) gained 0.01 to 0.02 detection AUC for 2.5 times the time in ADR-0008, which was not re-measured here, and `joint="auto"` is a different question (which model, not how much).

### 5. One rule for a relationship that holds on all but a few rows
`ectype.profiling.tolerance` is the one place where "holds despite dirty rows" is decided. Orderings (`structure.py`), computed columns (`functional.py`), sums (`sums.py`) and entity groups (`entity.py`) all call `tolerance.judge(exceptions, rows, isolated)`; their old constants are aliases of its two numbers.

| the rows that break it | verdict | |
|---|---|---|
| none | `exact` | holds |
| at most `floor(0.005 n)`, wherever they are | `stray` | holds: a handful of rows is dirt, and nothing can be learned from where five rows sit |
| at most `floor(0.02 n)`, and isolated | `isolated` | holds |
| at most `floor(0.02 n)`, not isolated | `systematic` | refused: some part of the table follows a rule of its own |
| more | `too_many` | refused: for the user to confirm |

Below 200 rows (`floor(0.005 n) = 0`) no exception is tolerated at either tier, as before: a table that small does not show whether an exception is dirt.

**What "isolated" means is the feature's to say**, because it depends on what the relationship is about.

- *A relationship between the columns of a row* (an ordering, a function, a sum): the exception rows are scattered (`tolerance.scattered`). They are not when at least half of them (`SYSTEMATIC_SHARE`) lie in places where the relationship is broken as a rule: a category of some column, or a stretch of the values of some column, in which at least a quarter of the rows (`DENSE_RATE`), and at least five (`MIN_DENSE_ROWS`), break it. A stretch is a run of five exceptions that are consecutive in the order of the column and, counted with every row between them (ties included), still make up a quarter of those rows. The columns looked at are the relationship's own, the position of the row in the table, and up to 64 other feature columns; empty cells count as one more category. Each feature adds what only it knows:
  - *functions*: the value of the computed column itself (its empty cells, a second spelling) and the base (the days before a year ends, the values around a cut point);
  - *sums*: for every other numeric column, "the rows in which it is filled", which is what a part that the sum leaves out looks like;
  - *orderings*: the two columns (a placeholder date is one value in which every row is out of order).
- *A relationship about an entity* (a key and its attributes): the exceptions are confined to a few keys; at least 90% of the kept keys are consistent on their own (`CONSISTENT_KEYS`; unchanged from ADR-0013). Here concentration is what dirt looks like (a company with a second phone line) and a leak in most keys is what a merely statistical relationship looks like.

**The guards against coincidence are unchanged and apply at every tier.** A sum must stop holding once its total is shuffled, needs 30 supporting rows and a total with 10 values; an ordering must be unlikely between unrelated columns (confidence 0.99 over the pairs screened), with `|Spearman| >= 0.3` and overlapping marginals, and its gap must not be made of its base; a function needs 30 distinct base values, three per value; an attribute must break under a shuffled key, and a key needs 30 kept values that hold half of the rows. The rule decides how many exceptions and where; it is not evidence that a relationship exists.

**Why these numbers.**

- `STRAY = 0.005`: the lower tail-clip level of the standard policy, half a percent of a column that no stored statistic describes; 2.5 times the largest rate of out-of-order rows among the date pairs of ADR-0009.
- `DIRTY = 0.02`: **a judgement**, set on three cases: a company's phone number (0.61% of the rows), the NAICS description of a code (0.73%, public loans table), the five-part valuation sum (0.68%). Four times the stray rate; 49 rows in 50 still follow the rule.
- `DENSE_RATE = 0.25`, `MIN_DENSE_ROWS = 5`, `SYSTEMATIC_SHARE = 0.5`: **judgements**. One row in four is 12 times the dirtiest table the rule accepts; five rows is the smallest number of rows any policy lets a stored statistic stand for; and when most of the exceptions sit in such places, the place explains them better than chance. Scattered dirt at 2% puts 0.1% of the exceptions into a dense stretch by chance (measured: 50 tables of 20,000 rows), and at most 5% over a table's columns (`tests/unit/test_tolerance.py`), so the test does not refuse dirt.
- `CONSISTENT_KEYS = 0.9`: a judgement of ADR-0013, kept.

**What generation does with the exceptions.** One principle: *an exception is reproduced only where the model of the relationship has a place for it that costs the other rows nothing; otherwise it is dropped and counted.*

- An **unconfirmed ordering** is modeled as a difference whose gap keeps its sign (ADR-0009). An out-of-order row is a negative gap, a value the gap's marginal holds like any other: about the source's share of out-of-order rows is generated.
- An **equality** (a computed column, a sum, an entity attribute) has no such place. An exception is some other value; to generate one the engine would need a second model of "which wrong value", which invents errors where the source has none (ADR-0011). The generated rows all satisfy the relationship.
- Anything the **user confirms** (a hard constraint, a declared entity group) holds on every generated row.

This is today's behaviour, now stated once. Either way the fingerprint says what was found: the notes of the column a relationship computes carry the share of source rows that break it, the tier and the fate (`0.70% of 7996 source rows break the sum (isolated dirty rows); they are not reproduced`; `... are out of order (stray rows); about that share is reproduced`), and the feature's diagnostics carry `tolerance` and, for a row-level relationship above the stray limit, where the densest share of the exceptions was found (`isolation`). Rates are coarsened by the policy. Sums and orderings had no such notes before.

## Measurements

### The nine benchmark tables
In section 1 (the default against the old default) and section 2 (`joint="auto"`).

### The public tables, default settings
The sweep of `sweep-results.jsonl` again (same tables, same sample, same seeds), with **no joint argument**. "Before" is that file: the chain copula named explicitly, on `main` before this ADR, without a budget, on a machine whose load is not known.

| table | rows fitted x columns (latent) | fit s: before / now | of which chain s | limited | sealed before | sealed now | holdout before | holdout now | detection AUC | peak MB |
|---|---|---|---|---|---|---|---|---|---|---|
| cfpb-complaints-2023q1 | 48,000 x 15 (17) | 18 / 15 | 5 |  | 115/119 = 96.6% | 115/119 = 96.6% | 185/192 = 96.4% | 187/192 = 97.4% | 0.563 | 440 |
| cms-hospital-cost-report-2024 | 4,888 x 117 (193) | 168 / 165 | 94 | 34 of 193 columns, at least 140 predictors | 754/922 = 81.8% | 795/922 = 86.2% | 1417/1630 = 86.9% | 1452/1630 = 89.1% | 0.755 | 1211 |
| cms-inpatient-drg-2024 | 48,000 x 15 (12) | 28 / 27 | 8 |  | 164/196 = 83.7% | 180/196 = 91.8% | 295/326 = 90.5% | 307/326 = 94.2% | 0.642 | 955 |
| cms-physician-hcpcs-geo-2024 | 48,000 x 15 (15) | 25 / 24 | 8 |  | 175/185 = 94.6% | 175/185 = 94.6% | 301/316 = 95.3% | 301/316 = 95.3% | 0.580 | 363 |
| fdic-failed-banks | 3,294 x 16 (15) | 5 / 5 | 1 |  | 84/98 = 85.7% | 85/98 = 86.7% | 158/169 = 93.5% | 160/169 = 94.7% | 0.618 | 238 |
| hmda-de-2022 | 48,000 x 99 (111) | 193 / 141 | 84 | 68 of 111 columns, at least 16 predictors | 670/696 = 96.3% | 671/696 = 96.4% | 1119/1189 = 94.1% | 1124/1189 = 94.5% | 0.889 | 1047 |
| sba-7a-loans | 48,000 x 42 (41) | 85 / 81 | 34 |  | 375/479 = 78.3% | 400/479 = 83.5% | 601/758 = 79.3% | 625/758 = 82.5% | 0.820 | 669 |
| batonrouge-purchase-orders | 48,000 x 53 (80) | 122 / 122 | 63 |  | 549/660 = 83.2% | 596/660 = 90.3% | 781/936 = 83.4% | 824/936 = 88.0% | 0.723 | 875 |
| la-parking-citations-2025q1 | 48,000 x 23 (26) | 28 / 27 | 12 |  | 221/228 = 96.9% | 231/237 = 97.5% | 355/368 = 96.5% | 365/369 = 98.9% | 0.981 | 468 |
| montgomery-food-inspections | 48,000 x 30 (27) | 59 / 54 | 17 |  | 369/376 = 98.1% | 362/376 = 96.3% | 498/504 = 98.8% | 481/504 = 95.4% | 0.728 | 1391 |
| seattle-code-complaints | 48,000 x 17 (20) | 15 / 14 | 6 |  | 117/117 = 100.0% | 117/117 = 100.0% | 192/192 = 100.0% | 192/192 = 100.0% | 0.563 | 440 |
| sf-311-cases-2023q1 | 48,000 x 25 (25) | 41 / 37 | 13 |  | 205/227 = 90.3% | 210/227 = 92.5% | 305/354 = 86.2% | 308/354 = 87.0% | 1.000 | 634 |
| sf-fire-ems-calls-2023h1 | 48,000 x 36 (40) | 85 / 82 | 38 |  | 481/500 = 96.2% | 482/500 = 96.4% | 799/830 = 96.3% | 805/830 = 97.0% | 1.000 | 826 |
| sf-registered-businesses | 48,000 x 31 (28) | 39 / 37 | 11 |  | 353/362 = 97.5% | 346/362 = 95.6% | 515/534 = 96.4% | 505/534 = 94.6% | 0.744 | 477 |
| acs2022-pums-vermont/psam_h50 | 3,128 x 241 (371) | 264 / 217 | 96 | 187 of 371 columns, at least 16 predictors | 878/1088 = 80.7% | 866/1088 = 79.6% | 1806/2160 = 83.6% | 1806/2160 = 83.6% | 0.785 | 1707 |
| acs2022-pums-vermont/psam_p50 | 5,488 x 287 (357) | 440 / 287 | 117 | 251 of 357 columns, at least 16 predictors | 1086/1178 = 92.2% | 1093/1178 = 92.8% | 2152/2380 = 90.4% | 2170/2380 = 91.2% | 0.837 | 2108 |
| census-county-agesex-2023 | 12,576 x 96 (78) | 193 / 159 | 79 |  | 523/706 = 74.1% | 683/706 = 96.7% | 1204/1362 = 88.4% | 1334/1362 = 97.9% | 0.761 | 611 |
| ct-nursing-facility-registry | 2,217 x 66 (65) | 39 / 38 | 12 |  | 315/625 = 50.4% | 428/625 = 68.5% | 618/1089 = 56.7% | 812/1089 = 74.6% | 0.769 | 472 |
| ct-tax-revenue-by-month | 148 x 56 (92) | 31 / 29 | 7 |  | 625/819 = 76.3% | 625/819 = 76.3% | 905/1307 = 69.2% | 905/1307 = 69.2% |  | 572 |
| hps-dec2024-puf/HPS_DECEMBER20 | 7,524 x 153 (220) | 153 / 153 | 86 | 95 of 220 columns, at least 16 predictors | 959/1020 = 94.0% | 951/1020 = 93.2% | 1760/1891 = 93.1% | 1760/1891 = 93.1% | 0.710 | 1297 |
| hps-dec2024-puf/repwgt_puf_DEC | 7,524 x 163 (160) | 314 / 291 | 174 | 77 of 160 columns, at least 73 predictors | 455/844 = 53.9% | 466/844 = 55.2% | 1390/1774 = 78.4% | 1393/1774 = 78.5% | 0.978 | 1512 |
| nhtsa-complaints-slice | 48,000 x 51 (55) | 74 / 66 | 26 |  | 617/649 = 95.1% | 615/649 = 94.8% | 869/938 = 92.6% | 871/938 = 92.9% | 0.987 | 713 |
| bls-laus-states-monthly/la | 48,000 x 5 (7) | 5 / 4 | 1 |  | 16/16 = 100.0% | 16/16 = 100.0% | 34/36 = 94.4% | 34/36 = 94.4% | 0.505 | 263 |
| bls-laus-states-monthly/la | 27,188 x 12 (7) | 3 / 4 | 0 |  | 45/46 = 97.8% | 45/46 = 97.8% | 87/89 = 97.8% | 87/89 = 97.8% | 0.504 | 259 |
| bts-ontime-2023-01/L_AIRPORT_ID | 5535 x 2 (0) | 0.0 / 0.4 | | | no modeled columns | | | | | 192 |
| bts-ontime-2023-01/On_Time_Report | 48,000 x 110 (83) | 192 / 186 | 95 | 4 of 83 columns, at least 16 predictors | 608/689 = 88.2% | 629/697 = 90.2% | 1031/1128 = 91.4% | 996/1084 = 91.9% | 0.794 | 1016 |
| epa-aqs-daily-pm25-2023 | 48,000 x 29 (26) | 57 / 53 | 18 |  | 288/400 = 72.0% | 365/400 = 91.2% | 508/645 = 78.8% | 589/645 = 91.3% | 0.917 | 679 |
| ghcn-daily-nyc-central-park | 46,130 x 124 (131) | 88 / 88 | 59 | 1 of 131 columns, at least 16 predictors | 580/613 = 94.6% | 579/613 = 94.5% | 860/900 = 95.6% | 859/900 = 95.4% | 0.534 | 1208 |
| noaa-mauna-loa-co2-monthly | 692 x 1 (0) | 0.0 / 0.3 | | | no modeled columns | | | | | 188 |
| usgs-earthquakes-2023 | 21,841 x 22 (25) | 33 / 31 | 8 |  | 372/420 = 88.6% | 371/420 = 88.3% | 645/688 = 93.8% | 645/688 = 93.8% | 0.988 | 333 |

Read against the file: no table crashes (two have no modeled columns, as before). The 30 fits take 2,436 s in all against 2,796 s, no table's fit is more than a second slower, and the longest is 291 s where it was 440 s. Sealed targets passed over all tables: 12,497 of 14,295 (87.4%) against 11,999 of 14,278 (84.0%); holdout targets: 21,897 of 24,642 (88.9%) against 21,390 of 24,685 (86.7%). Most of that gain is not this ADR's: the file was made on an older `main`, before the sums of ADR-0014 and the entity groups of ADR-0013 (the census table passes 683 of 706 on `main` at `01ffc17` too). Median detection AUC of the 27 tables that have one: 0.76.

**Seven tables pass fewer sealed targets than in the file.** Each was fitted again to find out why (`main` at `01ffc17` with the chain copula named, and this branch with `effort="best"` or without the parent restriction of section 1):

| table | sealed: file / `main` at `01ffc17` / now | why |
|---|---|---|
| Montgomery food inspections | 369 / 362 / 362 of 376 (holdout 498 / 481 / 481 of 504) | Not this ADR: `main` gives the same 362 and 481. What the engine does with this table changed on `main` between the file and `01ffc17`. |
| NHTSA complaints | 617 / 614 / 615 of 649 | Not this ADR: `main` gives 614, one fewer than now. |
| ACS household (`psam_h50`) | 878 / n.a. / 866 of 1,088 | The work budget. In full (`effort="best"`) the fit passes 878, as in the file, and takes 266 s instead of 217 s. Holdout targets are the same (1,806 of 2,160); detection AUC 0.785 against 0.776 in full. |
| Household Pulse Survey | 959 / n.a. / 951 of 1,020 | The work budget. In full: 959, as in the file, for about the same fit time (147 s against 153 s, within the noise of this machine; 81 s of tree growing against 68 s). Holdout targets (1,760 of 1,891) and detection AUC (0.710 / 0.709) are the same. |
| SF registered businesses | 353 / 353 / 346 of 362 (holdout 515 / 515 / 505 of 534) | The parent restriction of section 1, through an inconsistency of the validator, not through worse data. All ten sealed targets are pairs with one column (`neighborhoods_analysis_boundaries`, null on 21.5% of the rows). The contingency metric counts null rows into the pooled level `__other__` when a column has one and drops them when it has none (`validation.metrics.univariate.category_codes_from_data`: `replace_strict(..., default=other)` maps nulls to the default). The source has a pooled level in that column; with the restriction no level of the generated column falls below the support minimum, so it has none, the candidate's table is normalised over the 78.5% of rows that are not null, and every cell is off by a fifth. The generated column itself is fine: its frequencies, nulls included, are 1.0% from the source in total variation. Without the restriction the fit passes 356 and 517. The detection AUC went from 0.761 (`main`) to 0.744. The validator was not changed here: the stored targets of every fingerprint come from the same function. |
| GHCN daily, Central Park | 580 / 580 / 579 of 613 (holdout 860 / 860 / 859 of 900) | One target. Not the budget (one column of 131 is limited; the fit in full passes the same 579 and 859). Not isolated further; detection AUC 0.534 against 0.535 on `main`. |
| USGS earthquakes | 372 / 372 / 371 of 420 | One target; holdout unchanged (645 of 688). Not limited. Not isolated further. |

So two tables lose about a point of sealed targets to the budget, one loses ten targets to a validator inconsistency that the parent restriction exposed, two lose one target each for a reason not isolated, and two were already where they are on `main`.

### The work budget: `balanced` against `best`
The five tables the budget limits most, fitted again in full (`effort="best"`), same sample and seeds. (Of the other three limited tables, the cost reports with 34 of 193 columns limited give exactly the pass rates and the detection AUC of the full fit in the next section, GHCN with one column those of its full fit, and the on-time flights table has 4 of 83 columns limited.)

| table | limited | fit s: balanced / best | chain s: balanced / best | sealed: balanced / best | holdout: balanced / best | detection AUC: balanced / best |
|---|---|---|---|---|---|---|
| hmda-de-2022 | 68 of 111 columns, at least 16 predictors | 141 / 178 | 84 / 124 | 96.4% / 96.1% | 94.5% / 93.9% | 0.8895 / 0.8838 |
| acs2022-pums-vermont/psam_h50 | 187 of 371 columns, at least 16 predictors | 217 / 266 | 96 / 152 | 79.6% / 80.7% | 83.6% / 83.6% | 0.7849 / 0.7759 |
| acs2022-pums-vermont/psam_p50 | 251 of 357 columns, at least 16 predictors | 287 / 439 | 117 / 276 | 92.8% / 91.7% | 91.2% / 90.2% | 0.8373 / 0.8445 |
| hps-dec2024-puf/HPS_DECEMBER20 | 95 of 220 columns, at least 16 predictors | 153 / 147 | 86 / 95 | 93.2% / 94.0% | 93.1% / 93.1% | 0.7098 / 0.7093 |
| hps-dec2024-puf/repwgt_puf_DEC | 77 of 160 columns, at least 73 predictors | 291 / 312 | 174 / 200 | 55.2% / 54.6% | 78.5% / 78.9% | 0.9778 / 0.9788 |

Over the five tables `balanced` takes 1,089 s of fitting and `best` 1,342 s. `balanced` passes more sealed targets on three of them and fewer on two (2, 13 and 5 more; 12 and 8 fewer: none in sum), and more holdout targets on two, fewer on one. The differences are about a point either way, which on these tables of 3,000 to 7,500 rows and 160 to 370 latent columns is what changing which predictors a few trees may use does to targets near their tolerance. The budget is therefore a trade of time for nothing measurable on average and about a point on a given table, in either direction; the two tables where it costs a point are in the list above. A budget of 2e9 passes would fit three of these five in full, and would leave the 78-column, 240,000-row table of the *Context* nearly unshortened (expected 1.3e9 passes at 6 levels); that is the judgement behind 1e9, and `joint_options={"work_budget": ...}` or `effort="best"` moves it.

### The dirty-row rule on four public tables
Before: `main` at `01ffc17`. After: this branch. Both with the chain copula in full (no work budget), so that the budget plays no part.

| table | rows fitted x columns | sums, computed columns, entity attributes, signed orderings adopted: before / after | relationships adopted with exceptions (largest share of rows) | sealed: before / after | holdout: before / after | detection AUC: before / after |
|---|---|---|---|---|---|---|
| ct-nursing-facility-registry | 2,217 x 66 | 7, 1, 3, 0 / 7, 1, 3, 0 | 6 (0.63%) | 426/625 = 68.2% / 428/625 = 68.5% | 839/1089 = 77.0% / 812/1089 = 74.6% | 0.769 / 0.769 |
| sba-7a-loans | 48,000 x 42 | 0, 4, 7, 1 / 0, 4, 7, 1 | 10 (0.14%) | 400/479 = 83.5% / 400/479 = 83.5% | 625/758 = 82.5% / 625/758 = 82.5% | 0.826 / 0.820 |
| census-county-agesex-2023 | 12,576 x 96 | 43, 0, 1, 1 / 43, 0, 1, 1 | 1 (0.09%) | 683/706 = 96.7% / 683/706 = 96.7% | 1334/1362 = 97.9% / 1334/1362 = 97.9% | 0.761 / 0.761 |
| cms-hospital-cost-report-2024 | 4,888 x 117 | 8, 1, 0, 1 / 8, 1, 0, 1 | 2 (0.12%) | 795/922 = 86.2% / 795/922 = 86.2% | 1452/1630 = 89.1% / 1452/1630 = 89.1% | 0.771 / 0.755 |

On these four tables the rule adopts exactly what was adopted before: no relationship in them has exceptions between 0.5% and 2% of its rows, apart from one entity attribute at 0.63% that the entity groups' own second tier (ADR-0013) already admitted. What the rule adds here is the verdict in the diagnostics and the share of dirty rows in the notes. The band between 0.5% and 2% is exercised by `tests/unit/test_tolerance.py` on fabricated tables only.

The differences in the table are therefore not the rule's. The branch also carries the parent restriction of section 1, and that is what moves the nursing registry (2,217 rows): fitted with the rule but without the restriction it gives 426 of 625 and 839 of 1,089, exactly as before. With it, 21 sealed targets start to fail and 23 start to pass, and 50 against 23 of the holdout targets, spread over the numeric columns, and those inspected are just past their tolerance: a different draw of one column moves every column after it in the chain, and on a table this small many targets sit near their tolerance. The detection AUC is unchanged there (0.769) and a little lower, which is better, on the loans and the cost reports.

## Consequences

**Behaviour changes for users.**

- `ectype.fit(df)`, `Profiler()` and `ectype profile` fit the chain copula. Fits are somewhat slower and fingerprints two to three times larger (ADR-0008); generated data is much closer to the source. Pass `joint="gaussian_copula"` or `effort="fast"` for the old behaviour.
- `calibrate` on a default fingerprint no longer adjusts pairwise dependence, and `mutate(correlation=...)` / `mutate(missing_rate=...)` on a column without missing values raise on it, with the remedy in the message. The caveat of ADR-0008 about scenarios on a chain copula now applies by default: values that copy another column (a payment equal to the bill) drift apart when a scenario or a calibration changes one of the two marginals afterwards.
- What follows the joint model follows the default: a sum whose parts' values mostly repeat is modeled as shares of its total (ADR-0014's rule for the chain copula; a default fit used to scale the parts), and a conditionally encoded category is drawn only among the values its parent allows.
- `joint="auto"` compares five models, starts from the chain copula and replaces it less readily.
- On a table beyond the work budget the chain's trees are limited, and the output says so.
- Computed columns, sums and unconfirmed orderings broken by 0.5% to 2% of scattered rows are now adopted. Sums and computed columns then hold on every generated row (their exceptions are dropped); orderings are generated with about the source's share of out-of-order rows.
- A table with a column named `count` can be fitted. (It raised a `DuplicateError` from polars' `value_counts` on `main`; found by a test of this ADR.)
- New: `Profiler(effort=..., joint_options=...)`, `ectype profile --effort / --joint-option`, `fp.diagnostics["joint"]`, the `joint model:` line of `ectype profile`.

**Not done, or uncertain.**

- The work budget counts passes, not seconds, so that a fit does not depend on the machine: what a pass costs varied by a factor of 2.6 between the public tables (47 to 122 ns), and with it the seconds the budget stands for. And the price of the columns still to come is a forecast from the trees grown so far: a fit whose later trees go much deeper than its earlier ones, or whose columns cannot be afforded even at 16 predictors each, ends above its budget. That did not happen on the public tables (the eight limited fits ended within 1% of it), and nothing but those tables says how far it can go.
- The budget bounds the tree search and nothing else. On the widest tables more than half of a fit is outside the joint model, in the rest of the profiler's work (170 of 287 s on the 357-latent-column ACS person table, 121 of 217 s on the household table; not broken down further here), and that part is the same whatever the joint model.
- The chain's memory (about 3.8 MB per latent column) is not limited by anything here. A table of 500 latent columns needs about 2 GB for the re-standardisation alone.
- The limits were measured on public tables capped at 60,000 rows. The 240,000 x 78 table that motivated them was not available. By the rule its chain is fitted on 100,000 rows (the cap that was there before), which at 6 levels per tree is expected to take 1.3e9 passes, so the trees of its later columns are limited (to about 39 predictors if they search 6 levels, to fewer if they go deeper); it was not measured.
- The budget costs two public tables about a point of sealed targets (the ACS household table and the Household Pulse Survey; *Measurements*) and gains as much on others. On those two a user who passes nothing gets slightly less than the chain copula named on `main` gave, in less time; `effort="best"` gives it back.
- The validator's contingency metric counts null rows into the pooled level of a column that has one and drops them otherwise (the SF registered businesses row of *Measurements*). That makes the sealed count of that table lower than on `main` although the generated data is not worse. Correcting it changes the targets stored in every fingerprint, so it was left for a change of its own.
- `joint="auto"` is conservative by construction, and its two criteria are noisy at 5,000 rows. A criterion that sees what a detector sees was not built.
- The benchmark harnesses (`benchmarks/compete`, `benchmarks/multiseed.py`, `benchmarks/scale.py`) call `Profiler()` under the names `ectype` and `default` and describe it as the Gaussian copula. They and the published results in `docs/results` were not edited: a re-run on this branch measures the chain copula under those names, and the Gaussian baseline needs a name of its own there.
- The dirty-row numbers that are judgements are marked as such above. The private table whose valuation sum prompted the rule was not available; the rule was tested on a fabricated five-part sum that holds on 99.3% of its rows and on the four public tables above.
- Entity groups use the shared limits but keep their own test of "isolated"; the scatter test for row-level relationships looks at no more than 64 other columns of a wide table.

## Addendum (2026-11-27): the stored dataset name
This ADR sets what `ectype.fit`, `Profiler()` and `ectype profile` do by default; this addendum adds one more default.

**Decision.** A fingerprint stores the dataset name `"dataset"` unless a name is given: `Profiler(name=...)`, `ectype.fit(data, name=...)` or `ectype profile --name`. That holds when the table is given as a file path too. An earlier commit on this branch named a fit from a path after the file's stem; it is reverted. `ectype profile` in 0.1.0 also stored the input file's stem; it no longer does. The fingerprint that `ectype report` fits from a table on the fly has the same default name.

**Why.** A file name can carry a client or project name (`acme_payroll_2024.csv`) into a fingerprint, which is meant to be shared. The project's promise is that privacy defaults only get safer between releases, so the name is stored only when someone chooses it.

**Making the name easy to give.** After a fit without `--name`, `ectype profile` prints one line, for example `name: dataset (give the fingerprint a name with --name sales_2024)`. The suggestion uses the file's stem on the terminal only; it is not written anywhere. `ectype inspect` and the profile report show the stored name (`dataset`) as any other.

**Report headings are not stored names.** `ectype report <table>` and `ectype report <fingerprint.dfp>` head the page with `--title` if given, else the fingerprint's stored name if it is not the default, else the name (without extension) of the file the report was asked for; `ectype.report(path)` does the same, and `ectype.report(fp, display_name=...)` takes the name to show. This is display at report time: nothing is stored in any fingerprint, and a report never changes the fingerprint it reads. The rule differs from the stored name on purpose: a report of a table already shows that table's statistics, so its heading is not the disclosure question that a name stored in a shareable fingerprint is, and the person who asked for the page named the file.

**Implementation.** The signature is `Profiler(..., name: str = "dataset", ...)` and `fit(data, *, name: str = "dataset", **kwargs)`, as in 0.1.0 (the branch had `name: str | None = None`, with `None` meaning "from the path"). With no case left for `None`, a plain default says what is stored. `Profiler.dataset_name()`, added with the reverted behaviour and never released, is removed.

**Tests.** `tests/report/test_report_cli.py`: the heading in each case, and that reporting leaves the fingerprint's bytes unchanged. `tests/unit/test_dataset_name.py`: the name from every entry point, the line `ectype profile` prints, and that a default fit from a path whose stem is a distinctive string (from Python and from the CLI) does not contain that string anywhere in the saved fingerprint's bytes (the file and every member, UTF-8 and UTF-32).

**Compatibility.** The configuration hash does not include the name, so it is unchanged. The content of a fingerprint fitted from a path without a name differs from the branch before this addendum in `dataset.name` only; generated rows do not depend on the name.
