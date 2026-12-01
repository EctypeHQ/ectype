# ADR-0008: Chain copula (`chain_copula`)

**Status:** Accepted (2026-11-25). The integration lines in `plugins.py` and `profiler.py` are pending; see "Integration".

**Amended by [ADR-0015](0015-defaults-and-dirty-data.md):** the chain copula is the default joint model and the baseline of `joint="auto"` (decision 11 and the "Selection" consequence below describe the state before); its tree search has a work budget; and a conditionally encoded child draws only among the atoms its parent's value allows.

## Context
In the head-to-head benchmark (`benchmarks/compete`), a synthpop-style sequential CART synthesizer beats Ectype on every fidelity metric. On UCI Adult a gradient-boosted detector separates Ectype's default sample from real holdout rows with an AUC of 0.75, the forest copula's with 0.70, and CART's with 0.54. On UCI Credit Default the three numbers are 0.99, 0.95 and 0.56.

CART fits one tree per column on the columns before it and fills a synthetic row with the value of a random training row from the same leaf (leaves of 5 rows). That is also why it leaks more: its leaves hold real values.

Three things separate Ectype's joint models from it.

- **Sequential conditioning.** A copula, a mixture or an ARF leaf with independent columns describes the whole latent vector at once. A chain of conditionals `p(z₁) p(z₂ | z₁) … p(z_d | z₁..z_{d−1})` gives every column a model of its own, conditioned on everything before it.
- **Ties.** A discrete value, a category, a missingness indicator or the spike of a zero-inflated amount is encoded as a score jittered inside the value's latent interval. The jitter is noise: only *which interval* matters. The forest and the copulas model the jittered scores; CART models the values.
- **Copies.** In Credit Default a payment equals the bill it settles to the unit in 13 to 15 % of the rows for each of the five month pairs (28 % of the rows have at least one such payment), and two consecutive bills lie within 5 % of each other in 36 to 40 % of the rows. A donor row carries such relations along for free. A density over each column's own value cannot state them.

## Decision
Add the joint model `chain_copula` (`ectype.models.chain.ChainCopula`). It is NumPy only, CPU only, deterministic given its generator, and its fitted state is a set of int32/float32 arrays.

1. **Atoms.** `MixedEncoder.latent_atoms` (new, read-only) lists the latent interval of every tied value: per latent column, `(rows, atoms)` tables of lower and upper `u`-edges, whether the order carries distance (`nominal`), and for a conditionally encoded child its `parent` (one row per parent atom plus the marginal row used when the parent is missing). A numeric marginal's atoms are the jumps of its CDF (`marginal_atoms`). The profiler passes them as `atoms=`. A column is then
   - **nominal** or **ordinal** when its intervals tile `[0, 1]` with at most 255 atoms: the model predicts the atom and draws the score uniformly inside it, so the encoder decodes exactly the value the leaf chose;
   - **continuous** otherwise: its up to 64 widest atoms of at least 0.5 % are modelled as atoms (a `mixed` marginal on a lattice reports every probed lattice cell, ADR-0007; only width decides), the rest as a density in *excised* coordinates (the normal score of the column with those atoms cut out).

   Without `atoms` every column is continuous.
2. **Order** (`chain_order`). A column follows its missingness indicator and its conditional parent. Among the columns that may come next: indicators, then atomic columns with at most 16 atoms, then the other atomic columns, then the continuous ones; inside a tier, the column best predicted (linear R² of the de-jittered scores) by those already placed. The order is stored (`params["order"]`, array `order`).
3. **Predictors.** An earlier column is seen through fixed bins: one per atom, or 128 equal-probability bins of its excised score with each major atom a bin of its own, plus a bin for "missing". The edges are constants of the encoder's intervals, never statistics of the data. Its *score* (used by the linear parts) is the latent score with the jitter removed.
4. **Ridges.** `MixedEncoder.latent_values` (new, read-only) tabulates each numeric marginal's quantile function at 1,025 latent levels; the profiler passes it as `values=`. From two such tables the model derives, for an earlier column `p` and a continuous column `t`, the latent interval of `t` in which it has the value of `p`. A partner that at least 1 % of the rows of `t` copy exactly (and that outnumber the near misses around them) becomes a *ridge* of `t`, at most 3 per column. A ridge is a cell of the column's leaves, like an atom: a leaf stores the share of its rows that copy the partner, and a sampled copy is drawn in the interval for the partner's sampled value. A partner is looked up at its de-jittered score, inside the interval of a tied value: the encoder puts every row of a tied float value on the interval's edge, where the table is half-way to the next value. A sampled row that draws "copy" while its partner is missing, or has a value outside the column's range, or has a value that is one of the column's own atoms (those rows are in the atom's cell), has nothing to copy and takes the leaf's density. The tables are functions of the marginals; no row enters them.
5. **Trees.** For each column, a tree is grown on a random 70 % of the rows where the column is observed, by multi-output variance reduction: the Gini decrease over the classes of the target (up to 16 atoms or groups of atoms; for a continuous column its atoms, its ridges and 8 bins of its residual) plus the variance decrease of its score. Every bin boundary of every earlier column is a candidate (rows are sorted on (node, bin), so the cost does not depend on the bin count); a leaf holds at least `leaf_min` rows; depth is at most 24. Splits are then pruned bottom-up by the predictive log-likelihood of the 30 % left out: a split stays when it, or a split below it, predicts those rows better. (That keeps an XOR, whose first split gains nothing by itself.) `n_trees > 1` grows several trees per column on different subsamples; a sampled row uses one of them at random.
6. **Leaves**, fitted on all rows that reach them. A row is in one *cell*: its atom; for a continuous column its atom, a ridge, or "continuous".
   - A cell with at least `cell_min` of the leaf's rows is stored with its share.
   - The other rows are pooled into a *rest*. A rest below `cell_min` is never stored as it is: fewer than `cell_min / 2` rows are dropped, more are rounded up to `cell_min`.
   - The rest of a nominal or continuous column is spread over the other cells like its parent node's distribution, recursively, ending at the marginal. The rest of an ordinal column is spread by a density over its atoms.
   - A density (an ordinal column's rest, a continuous column's "continuous" cell): the rows are sorted and cut into `min(rows // cell_min, 32)` equal-count blocks, and the density is the equal-weight mixture of normals with the blocks' means and standard deviations. It has exactly the rows' mean and variance, a block of tied rows is a spike, and no order statistic is stored.
   - A continuous leaf whose rows lie along a line in one earlier column's score (at least 10 % of their variance) stores that column and the slope, and its density describes what the line leaves. The line is refitted twice on the half of the rows nearest to it (least trimmed squares), so it follows the rows that sit on a ridge instead of being pulled off it by the others. Each leaf picks its own column.
7. **Base of a continuous column.** A ridge regression on all earlier scores is used when its residual takes fewer nats to describe (entropy at a resolution of 1/64) than both the column itself and its residual from a trimmed line on the single most correlated score. When that line wins, the column mostly follows one other column: it gets no linear base, which would smear that dependence across the other predictors, and its trees are grown on the line's residual.
8. **Sampling.** In chain order: route the row down the column's tree, draw a cell, then the score (uniform inside an atom or a copy's interval; a block of the mixture plus line and base otherwise). Where the column's indicator says "missing", the score is an independent N(0, 1) draw, as the encoder imputes it; later trees see that column as "missing".
9. **Re-standardisation.** At fit time 2¹⁷ seeded rows are drawn through the chain (model draws, not data). Column by column, the leaf probabilities are tilted by one factor per atom until the model's atom frequencies equal the encoder's (iterative proportional fitting), and the density draws are mapped through a 151-point quantile grid so that the continuous part is exactly N(0, 1), as in `forest_copula`. Copies stay copies: the grid sends the other draws to what N(0, 1) leaves beside them. A draw beyond the grid's ends (|z| > 3.75, about one row in 11,000 on either side) gets a score from N(0, 1)'s own tail: a dozen of the seeded rows fall out there, too few to show how the model's draws are distributed, and the order among those draws is not kept. Later columns are drawn from the corrected values, so the correction does not accumulate along the chain.
10. **Serialisation.** `to_spec`/`from_spec` use `ArrayStore` arrays, int32 and float32 only (interval tables are stored as normal scores, which keeps float32 exact enough in both tails; a score is drawn a margin away from an atom's edges). `from_spec` validates and fails closed: the order is a permutation with every parent and indicator first; a tree splits, a line runs and a ridge copies only on earlier columns, so sampling cannot be made circular; trees are binary with children after their parent; thresholds lie inside the bins; every leaf points at a distribution row of its own column; shares and scales are positive and finite; the grid is strictly increasing.
11. **Selection.** `chain_copula` is an *opt-in* candidate of `select_joint_by_targets` (`profiling.multivariate.OPT_IN_CANDIDATES`): it is fitted and scored when `candidates` names it, and `joint="auto"` does not compare it. Moving its entry into `CANDIDATES` is the whole switch; see "Consequences".

## Disclosure
`cell_min = max(min_category_support, rare_cell_min, 5)` and `leaf_min = max(cell_min, min_samples_leaf)`: 10 for `standard`, 20 for `strict`, 5 for `research`.

| Stored | Summarises | Coarsening |
| --- | --- | --- |
| a split: earlier column and bin index | at least `leaf_min` rows on either side; the bin edges are model constants | none needed |
| a cell's share (an atom, a ridge, "continuous") | at least `cell_min` rows of one leaf | policy digits, 10 bits |
| a rest's share | 0, or at least `cell_min` rows (smaller rests are dropped or rounded up) | policy digits, 10 bits |
| a block's mean and standard deviation | at least `cell_min` rows | policy digits; means in multiples of 2⁻¹⁰; 10 bits |
| a leaf's slope | at least `cell_min` rows (the trimmed refit only in leaves of `2·cell_min`) | policy digits, 10 bits |
| linear base coefficients | every row where the column is observed | policy digits |
| which earlier columns a column copies | at least 1 % of its rows and `5·cell_min` | nothing numeric |
| tilt factors, grid | seeded draws of the model itself | 10 bits / float32 |
| atom and ridge tables | the encoder's intervals and the marginals' quantile functions, already in the fingerprint | float32 |
| order | linear R² between columns over all rows; only the resulting permutation is stored | nothing numeric |

- **No leaf describes fewer than `leaf_min` real rows.** A tree is grown on a subsample with `leaf_min` rows per leaf, pruning only merges leaves, and the leaves are then fitted on all rows, so a leaf holds at least as many rows as it was grown with. A column with fewer observed rows than `leaf_min` stores nothing: its leaf is N(0, 1) or the marginal.
- **No real value is stored.** Unlike a CART leaf, a leaf holds no row's value, no extreme and no order statistic: shares, means, standard deviations and slopes only. A tied value is identified by its atom, which the marginal already stores under the same policy. A copy is a statement about two columns ("equal"), drawn through the marginals.
- **No small count is stored.** A cell below `cell_min` is pooled; a pooled rest below `cell_min` is dropped or rounded up. This follows `pool_categories` and `fit_cpt`.
- **Splits must generalise.** A split survives only if it improves the likelihood of rows it was not grown on.

What this is not: differential privacy. A leaf of ten rows is still a statement about ten real people, and a pure leaf says that at least `cell_min` rows with one pattern of earlier values share one value, as a conditional table does for a parent level. The claim is the policy's: nothing stored describes fewer than the policy minimum of rows, and everything is rounded.

`tests/unit/test_chain.py` audits a fitted model against the rows it was fitted on (`ChainCopula.leaf_rows`): every leaf, every stored cell, every block count and every slope, for the three profiles, with bagging and with ridges. The attack metrics are in "Results".

## Results
Everything below is seed 0, on one machine, with 2 threads, while another workload ran on it (so the times are indicative). The design was developed looking at Adult and Credit Default at this seed. Magic Gamma and Shoppers were looked at a few times (the constant `LINE_R2` was checked on Magic) and Bank Marketing once; they are reported as a check on that.

### Neutral harness
`benchmarks/compete`: fit on 80 % of the rows, sample as many rows as were fitted, compare with the 20 % holdout. The harness's adapters, split files and metrics were run from outside its lane (the lane was in use), with the integration lines below applied in memory. All runs of this section and the next used one frozen copy of `src/ectype`, because the tree was being edited while they ran.

| table | method | quality | detection AUC | TSTR / TRTR | MIA AUC (95 % interval) | DCR ratio | plain DCR | fit s | sample s | `.dfp` kB |
|---|---|---|---|---|---|---|---|---|---|---|
| Adult | `gaussian_copula` (default) | 0.973 | 0.749 | 0.881 / 0.924 | 0.496 (0.487 to 0.507) | 1.002 | 1.21 | 11 | 0.2 | 61 |
| Adult | `forest_copula` | 0.974 | 0.702 | 0.890 / 0.924 | 0.494 (0.486 to 0.506) | 1.001 | 1.17 | 57 | 0.8 | 1,328 |
| Adult | **`chain_copula`** | 0.983 | 0.552 | 0.910 / 0.924 | 0.500 (0.490 to 0.511) | 0.999 | 1.14 | 16 | 0.4 | 118 |
| Adult | CART (synthpop-style) | 0.986 | 0.539 | 0.913 / 0.924 | 0.518 (0.508 to 0.529) | 0.976 | 0.83 | 4 | 0.2 |  |
| Credit Default | `gaussian_copula` (default) | 0.978 | 0.989 | 0.720 / 0.772 | 0.506 (0.495 to 0.516) | 1.002 | 1.54 | 40 | 0.5 | 103 |
| Credit Default | `forest_copula` | 0.979 | 0.951 | 0.736 / 0.772 | 0.501 (0.491 to 0.514) | 1.001 | 1.40 | 56 | 1.0 | 1,301 |
| Credit Default | **`chain_copula`** | 0.990 | 0.694 | 0.761 / 0.772 | 0.504 (0.492 to 0.514) | 0.992 | 1.13 | 50 | 0.7 | 329 |
| Credit Default | CART (synthpop-style) | 0.991 | 0.562 | 0.760 / 0.772 | 0.509 (0.497 to 0.521) | 0.980 | 0.95 | 6 | 0.1 |  |

*Quality*: SDMetrics quality report against the holdout. *Detection AUC*: 5-fold LightGBM, holdout rows against synthetic rows; 0.5 is indistinguishable. *TSTR / TRTR*: the table's prediction task trained on synthetic or on real rows and scored on the holdout. *MIA AUC*: Ectype's membership-inference attack, training rows against holdout rows. *DCR ratio*: median distance from a synthetic row to its closest training row, over the same distance to its closest holdout row. *Plain DCR*: the harness's own version, median distance of the synthetic rows to the training rows over that of the holdout rows; below 1 means closer than fresh real rows are.

Against the targets of this ADR:

- **Detection AUC** well below the forest's, toward CART's: Adult 0.552 (forest 0.702, CART 0.539); Credit Default 0.694 (forest 0.951, CART 0.562). The fold-to-fold standard deviation is about 0.01.
- **Quality** of at least 0.97: 0.983 and 0.990.
- **MIA AUC** of at most about 0.52 and no worse than CART's: 0.500 and 0.504, with 0.5 inside both intervals (CART: 0.518, interval 0.508 to 0.529, and 0.509).
- **Fit time** on Credit Default under 2 minutes: 50 s for the whole profiler run (the default: 40 s; most of it is the marginals), of which the chain itself takes about 12 s.

The other privacy readings agree. The chain's synthetic rows are farther from the training rows than fresh real rows are (plain DCR 1.14 and 1.13; CART 0.83 and 0.95). The share of synthetic rows that are closer to a training row than to a holdout row is 0.503 and 0.520 (CART 0.556 and 0.537; 0.5 is the ideal). CART returns copies: 0.50 % of its Adult rows and 0.13 % of its Credit Default rows are identical to a training row, where 0.01 % and 0.03 % are identical to a holdout row. For the chain the two rates are 0.00 % and 0.00 % on Adult, 0.01 % and 0.02 % on Credit Default: no more matches with the rows it was fitted on than with rows it never saw.

The same protocol on three more tables:

| table | method | quality | detection AUC | TSTR / TRTR | MIA AUC (95 % interval) | DCR ratio | plain DCR | fit s | sample s | `.dfp` kB |
|---|---|---|---|---|---|---|---|---|---|---|
| Magic Gamma | `gaussian_copula` (default) | 0.965 | 0.937 | 0.848 / 0.929 | 0.502 (0.488 to 0.515) | 1.000 | 1.76 | 17 | 2.0 | 56 |
| Magic Gamma | **`chain_copula`** | 0.949 | 0.644 | 0.913 / 0.929 | 0.500 (0.487 to 0.512) | 0.998 | 1.14 | 23 | 2.1 | 124 |
| Magic Gamma | CART (synthpop-style) | 0.966 | 0.559 | 0.917 / 0.929 | 0.514 (0.501 to 0.525) | 0.980 | 1.03 | 5 | 0.0 |  |
| Shoppers | `gaussian_copula` (default) | 0.934 | 0.876 | 0.892 / 0.927 | 0.497 (0.481 to 0.511) | 1.000 | 1.24 | 19 | 0.1 | 65 |
| Shoppers | **`chain_copula`** | 0.978 | 0.631 | 0.921 / 0.927 | 0.505 (0.490 to 0.518) | 0.995 | 1.07 | 18 | 0.2 | 100 |
| Shoppers | CART (synthpop-style) | 0.978 | 0.555 | 0.921 / 0.927 | 0.514 (0.499 to 0.527) | 0.983 | 0.99 | 4 | 0.1 |  |
| Bank Marketing | `gaussian_copula` (default) | 0.961 | 0.832 | 0.872 / 0.934 | 0.507 (0.498 to 0.519) | 1.000 | 1.18 | 25 | 0.3 | 68 |
| Bank Marketing | **`chain_copula`** | 0.978 | 0.549 | 0.924 / 0.934 | 0.506 (0.497 to 0.517) | 0.998 | 1.07 | 30 | 0.6 | 138 |
| Bank Marketing | CART (synthpop-style) | 0.983 | 0.529 | 0.923 / 0.934 | 0.519 (0.507 to 0.532) | 0.992 | 0.93 | 5 | 0.2 |  |

The detection AUC falls from 0.94, 0.88 and 0.83 to 0.64, 0.63 and 0.55 (CART 0.56, 0.55 and 0.53), and TSTR rises to within 0.01 of CART's on all three. One number goes the other way: Magic Gamma's quality score (0.949, default 0.965). Its ten scored numeric pairs are at 0.98 to 1.00 for the chain (default 0.96 to 1.00); the score is lost on two pairs of a heavy-tailed column with the class. For such a pair SDMetrics cuts the numeric column into ten equal-width bins over each table's own range, so the most extreme value of a sample decides every bin: CART, which only returns training values, scores 0.61 on one of the two. The chain's sample is no more extreme than the default's in those two columns (7 and 6 of 15,216 rows lie outside the range of the training rows); its extremes fall elsewhere.

### Ectype's own validation
`validate(fingerprint, synthetic, holdout=...)`, protocol of ADR-0006: shuffle with `default_rng(0)`, 80/20 split, `Profiler(seed=1)`, `generate(len(train), seed=2)`. The suite tables have 20,000 rows. Pass rates, with the number of targets in parentheses:

| table | joint | sealed | holdout | calibration | fit s | `.dfp` kB |
|---|---|---|---|---|---|---|
| Adult | `gaussian_copula` | 0.933 (135) | 0.949 (236) | 0.909 | 9 | 60 |
| Adult | `chain_copula` | 0.993 (135) | 0.996 (236) | 1.000 | 13 | 121 |
| Credit Default | `gaussian_copula` | 0.715 (400) | 0.834 (686) | 0.852 | 34 | 103 |
| Credit Default | `chain_copula` | 0.853 (400) | 0.945 (686) | 0.912 | 46 | 327 |
| mixture (suite) | `gaussian_copula` | 0.667 (9) | 0.875 (24) | 1.000 | 1 | 12 |
| mixture (suite) | `chain_copula` | 1.000 (9) | 0.958 (24) | 1.000 | 1 | 28 |
| xor (suite) | `gaussian_copula` | 1.000 (47) | 1.000 (89) | 1.000 | 3 | 12 |
| xor (suite) | `chain_copula` | 1.000 (47) | 1.000 (89) | 1.000 | 4 | 25 |
| mixed_types (suite) | `gaussian_copula` | 1.000 (26) | 1.000 (56) | 1.000 | 2 | 14 |
| mixed_types (suite) | `chain_copula` | 1.000 (26) | 1.000 (56) | 1.000 | 2 | 26 |

The XOR and mixed-type suites are saturated for both models: no target of the validator sees a parity. `tests/statistical/test_chain_recovery.py` measures it directly: `c = a xor b` holds in more than 99.5 % of the chain's rows and in half of the Gaussian copula's. On Credit Default the sealed targets that fail are pairwise, but for one: the Gaussian copula fails 114 of the 400 (27 of 136 Kendall, 63 of 136 mutual-information and 24 of 41 Pearson targets, and none of the 41 Spearman targets, to which it is fitted) and the chain 59 (23, 22, 2 and 11 of them, and one tail target). Against the holdout the Gaussian copula fails 114 of 686 targets and the chain 38. The classifier two-sample target fails for both, at a distance of 0.42 and 0.11 where 0.05 is tolerated.

### What is left on Credit Default
The marginals alone are at a detection AUC of 0.505 (ADR-0007), so what remains is joint structure. Four parts of it were measured in the benchmark sample (shares are means over the five month pairs, or the six bills):

| | training rows | chain | default | CART |
|---|---|---|---|---|
| payment equal to the bill it settles, to the unit | 14.1 % | 4.8 % | 0.0 % | 3.2 % |
| the same, or within 1 % of it | 19.2 % | 17.0 % | 0.1 % | 12.2 % |
| consecutive bills within 5 % of each other | 38.2 % | 26.0 % | 5.1 % | 33.4 % |
| bill above the credit limit | 4.5 % | 8.2 % | 13.9 % | 5.6 % |

- **A copy is as exact as the tables.** A copy is drawn through two quantile tables of 1,025 levels, which puts it within a fraction of a percent of the partner's value and on the same unit in about three of ten cases. Equality to the unit needs the marginals themselves, which a joint model does not see when it samples: it would have to be a row-wise form of the identities of ADR-0005, applied after decoding.
- **Payments in different months are too weakly associated.** All 36 correlation targets the chain fails on the sealed side are weaker in the sample than in the data: Kendall's tau between `PAY_AMT2` and `PAY_AMT5` is 0.40 in the data and 0.26 in the sample, Spearman's rho 0.50 and 0.37. A tree spends its splits on the strongest predictors of a payment, the bill it settles and whether it is a copy. What a customer habitually pays is spread thinly over five other columns and is not reached with leaves of ten rows. The chain draws every column's position inside its leaf independently of the positions drawn before; a correlation between those positions is the natural next step and was not tried.
- **Near-equal bills and bounds.** Two consecutive bills that differ by a few percent, and a bill held under the credit limit, are relations between columns that a tree over bins of single columns only approximates (item 6's local lines recover part of the first).

### Alternatives measured
Detection AUC with one choice changed, same data and seed. Differences below about 0.01 are inside the noise.

| variant | Credit Default: AUC | leaves | chain fit s | arrays kB | Adult: AUC | leaves | chain fit s | arrays kB |
|---|---|---|---|---|---|---|---|---|
| as adopted | 0.694 | 2,063 | 12 | 491 | 0.552 | 1,475 | 5 | 170 |
| without ridge cells (`values=None`) | 0.720 | 2,402 | 11 | 373 |  | | |  |
| without local lines (`lines=False`) | 0.704 | 2,369 | 12 | 515 |  | | |  |
| without the linear base (`linear=False`) | 0.688 | 2,180 | 12 | 511 |  | | |  |
| leaf and cell minimum 5 (the `research` profile's) | 0.685 | 2,659 | 12 | 603 |  | | |  |
| unpruned | 0.687 | 17,746 | 12 | 1,756 |  | | |  |
| lighter pruning (`prune=-2`) |  | | |  | 0.544 | 3,115 | 5 | 315 |
| 512 bins | 0.686 | 1,997 | 13 | 484 |  | | |  |
| 3 trees (`n_trees=3`) | 0.675 | 6,011 | 28 | 1,122 | 0.541 | 4,383 | 13 | 455 |

Earlier variants, measured during development on Credit Default (before ADR-0007's marginals, as the AUC between synthetic rows and holdout rows passed through the encoder, which removes the marginals' share): Gaussian copula 0.989, forest 0.953, trees without lines or base 0.772, the same with a linear base on every continuous column 0.820, one global mode curve per column in place of per-leaf lines 0.78 to 0.80, per-leaf lines 0.763. A hard cap of each bill at the credit limit, applied after sampling, moved that AUC by 0.007 and was not pursued.

Three defects in how copies and tails were drawn were found late, by the validator's `mean_std` targets, by SDMetrics' pair trends on Magic Gamma and by one Shoppers column that a one-feature classifier could tell apart, and fixed (items 4 and 9 of the decision):

- A sampled row that drew "copy" while its partner's value lay outside the column's range was sent to the end of the column's marginal. On Credit Default that put 6 to 19 times N(0, 1)'s mass beyond |z| = 4 in five payment columns.
- A tied value of a float column is not jittered by the encoder: all its rows have the score of the upper edge of its interval, where a quantile table is half-way to the next value. On Shoppers a third of the positive bounce rates therefore looked like copies of a page value of zero, and the sampled copies landed on the bounce rate's own zero: its share went from 0.44 to 0.64, and the table's detection AUC was 0.725 where it is now 0.631.
- Beyond the grid, `forest_copula`'s linear extrapolation put up to 20 times N(0, 1)'s mass beyond |z| = 4.5 in some columns: leaves of a few rows have wide blocks, and a dozen seeded draws do not locate that tail. An exponential tail fitted to the draws near the grid's end, with or without cross-fitted grids, did not do better (1.8 times on average and up to 15 times over 40 column fits on Magic Gamma). With N(0, 1)'s own tail the same 40 fits give 0.96 times on average and at most 1.6 times.

## Consequences
- **Size.** A fingerprint with the chain is two to three times the default's and a fraction of the forest's: 118 kB on Adult (default 61 kB, forest 1,328 kB) and 329 kB on Credit Default (default 103 kB, forest 1,301 kB). Before compression the chain's arrays are 170 kB for 1,475 leaves and 491 kB for 2,063 leaves; on Credit Default 118 kB more than without ridges, whose interval tables take 8 kB each.
- **Time and memory.** The chain's own fit takes 5 s on Adult (26,049 rows, 18 latent columns) and 12 s on Credit Default (24,000 rows, 24 latent columns), inside profiler runs of 16 and 50 s (default: 11 and 40 s; forest: 57 and 56 s). Sampling as many rows as were fitted takes 0.4 and 0.7 s (default 0.2 and 0.5 s). The peak memory of fit and sampling was 306 and 337 MB (default 250 and 274 MB, forest 908 and 812 MB). The re-standardisation holds 2¹⁷ seeded rows of every latent column, about 4 MB per column, which is what a wide table costs. Fitting uses at most 100,000 rows (`max_rows`).
- **Selection.** `joint="auto"` does not consider the chain. The switch is to move its entry from `OPT_IN_CANDIDATES` to `CANDIDATES` in `profiling/multivariate.py`; `tests/unit/test_forest.py::test_auto_candidates_follow_builtin_plugins` and `tests/unit/test_chain.py::test_registered_and_an_opt_in_selection_candidate` state the present behaviour and change with it. The selection rule scores a 5,000-row sample against the calibration targets and the energy distance; whether that rule prefers the chain where it should has not been measured.
- **Far tails.** Beyond |z| = 3.75 (one row in 5,600 per column) the score is N(0, 1)'s tail and not the model's: the marginal is right there and the dependence is not. A score inside an atom keeps a margin of 0.1 % of the atom's width from its edges, so the outer 0.1 % of the lowest and the highest atom are not used (for an end atom of 20 %, nothing beyond |z| = 3.5); the decoded value is not affected.
- **Copies depend on the marginals.** The ridge tables are computed from the marginals at fit time. A scenario or a calibration step that changes a marginal afterwards moves the values and leaves the tables: copies are then drawn at the old positions and drift away from the partner's value.
- **What a tree over bins cannot say.** A bound that depends on another column (a bill at most the credit limit) is only approximated, and so is a relation between several columns at once (a payment equal to one bill minus another). Exact relations of that kind belong to the structural transforms of ADR-0005, which the chain models the latent columns of.
- **Calibrator and scenarios.** As for every joint model other than `gaussian_copula`, the calibrator adjusts marginals and missing rates but no pairwise dependence, and `scenarios.mutate` cannot add a missingness indicator to a column that has none.
- **Order.** The order is a heuristic. A given order (`order=`) is accepted and checked; no search over orders was tried.
- **No density.** The chain has no `logpdf` (the forest has one).
- **Bagging.** `n_trees=3` gains 0.01 to 0.02 in detection AUC for two and a half times the fit time and size; one tree is the default.

## Integration
Not applied in this record (registering the model in `plugins.py` and `profiler.py` is a separate change). Until then `chain_copula` is not registered, and `Profiler(joint="chain_copula")` fails as an unknown joint. The measurements above applied exactly these lines in memory.

`src/ectype/plugins.py`, in `_BUILTIN`, after `"ectype.models.forest",`:

```python
    "ectype.models.chain",
```

`src/ectype/profiler.py`:

```python
# 1. in fit(), the import that registers the joint models
        from ectype.models import (  # noqa: F401 (registers)
            chain,
            copulas,
            forest,
            mixtures,
            vines,
        )

# 2. after `gauss_kwargs["hermite"] = encoder.latent_hermite`
            # the chain copula models tied values as atoms of the encoder's intervals, and
            # rows that copy another column through the marginals' quantile functions
            chain_kwargs: dict[str, Any] = {"atoms": encoder.latent_atoms,
                                            "values": encoder.latent_values}

# 3. in the call of select_joint_by_targets
                    fit_kwargs={"gaussian_copula": gauss_kwargs,
                                "chain_copula": chain_kwargs})

# 4. for an explicit joint
                joint_kwargs = (gauss_kwargs if self.joint in ("gaussian_copula", "forest_copula")
                                else chain_kwargs if self.joint == "chain_copula" else {})
```

Without lines 2 to 4 the chain still fits, with every column treated as continuous: it then models the jitter of tied values and finds no copies. The `joint` paragraph of the `Profiler` docstring and the `--joint` choices of the CLI (which list `gaussian_copula` and `independent` only) do not name the chain, nor the forest.

For the benchmark harness (`benchmarks/compete`, not edited): `"ectype-chain": lambda: EctypeAdapter("chain_copula"),` beside `ectype-forest` in `harness/methods.py`, a `MethodSpec("ectype-chain", 'Ectype, joint="chain_copula"', "light", "main", "ectype", "polars", "Apache-2.0")` in `harness/specs.py`, and the places that treat `ectype-forest` as optional until its joint is registered (`harness/lanes.py` `probe`, `run.py` `cmd_probe` and the expected set, `harness/report.py` `METHOD_ORDER`).
