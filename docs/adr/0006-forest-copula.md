# ADR-0006: Forest-partitioned copula (`forest_copula`)

**Status:** Accepted (2026-11-25). Integration lines in `plugins.py` and `profiler.py` are pending; see "Integration".

## Context
The Gaussian copula is a single elliptical dependence structure over the latent normal scores. It cannot represent mixture modes, interactions that every pair misses (XOR), or dependence that changes across the table. On the `mixture` suite table it passes 4 of 7 sealed targets. A holdout random-forest classifier separates its credit sample from real rows with an AUC of 0.97. The mixture and vine copulas fix some shapes, but `joint="auto"` rarely picks them, and neither handles interactions.

Adversarial random forests (ARF; Watson, Blesch, Kapar & Wright, AISTATS 2023) estimate a density with a forest whose leaves are nearly independent regions, and are competitive with deep generators on tabular data. ARF stays within the format's principles: CPU only, deterministic, and the fitted model is a set of arrays (trees, per-leaf parameters).

## Decision
Add the joint model `forest_copula` (`ectype.models.forest.ForestCopula`). It works over the encoder's latent scores `z` (n × d, including the `__missing__` indicators) and is implemented in numpy, so it adds no dependency.

1. **Coordinates.** The forest is grown on whitened scores `w = A⁻¹z`, where `A = R^½` is the symmetric square root of the latent sample correlation. Draws are mapped back with `z = M w`.
   - When the encoder's rank moments are passed (`hermite`/`attenuation`, as for the Gaussian copula), `M = R_mix^½`. `R_mix` uses the Gaussian copula's rank-moment correlation `R*` for every pair that involves a jittered column, and keeps the sample correlation for pairs of continuous columns. A jittered column is one with rank variance `12 Σγ² < 0.95`: ties, categories, indicators or imputed missing scores.
   - Otherwise `M = A`.
2. **Bins and trees.** Every coordinate is cut at the fixed edges `Φ⁻¹(k/64)`, which are model constants, not data. The trees are histogram Gini classifiers grown level by level, each on a bootstrap sample of real and synthetic rows. A split considers ⌊√d⌋ candidate coordinates. Every training leaf holds at least `2·leaf_min` bootstrap rows, and depth is at most 48. A forest has 10 trees.
3. **Adversarial loop.** The first synthetic table permutes each column independently. While the out-of-bag accuracy is above 0.5 + δ (δ = 0.01, at most 10 rounds, stopping early once the accuracy stops falling), the next synthetic table is drawn from the current forest's leaf model, and a new forest learns to tell it from the real rows. The leaf model is pruned and fitted exactly as the stored model is. The kept leaf model is the one whose table was hardest to separate from the real rows.
4. **Leaves (FORDE).** Each leaf stores its coverage, the share of real rows it holds. For each coordinate it also stores a truncated normal on the leaf's box (the box comes from the splits). The truncated normal is the maximum-likelihood fit to the leaf's real rows, found by Newton steps in the natural parameters with a line search and Gauss–Legendre moments.
5. **Sampling.** Pick a tree uniformly, then a leaf in proportion to its coverage, then draw each coordinate by inverse CDF in log space. Map the draw back with `M`, then re-standardise every column to exactly N(0, 1) by interpolating a 151-point quantile grid. The grid is computed at fit time from 2¹⁷ seeded draws of the stored model, so it is model-derived and not data.
6. **Disclosure.** `leaf_min = max(policy.min_category_support, 5)`. After the loop, every leaf holding 1 to `leaf_min − 1` real rows is merged away by replacing its parent with its sibling. A leaf with no real rows stays as an empty region with zero weight, a suppressed zero cell. This lets the forest exclude regions that the data never visits, such as both of two mutually exclusive amounts being nonzero.
   - Coverages, leaf parameters and `M` are coarsened to the policy's significant digits.
   - Leaf locations are also rounded to multiples of 2⁻¹⁰, and scales and coverages to 10 significant bits. This is coarser than any profile, and the zeroed mantissa bits compress about 2:1.
   - No row-level value or per-leaf extreme is stored: arf's "local bounds" option is deliberately not used.
7. **Serialisation.** `to_spec`/`from_spec` use `ArrayStore` arrays: `nodes` and `tree_offsets` (int32); `bin_edges`, `leaf_coverage`, `leaf_loc`, `leaf_scale`, `mixing` and `marginal_quantiles` (float32). `from_spec` validates the structure and fails closed. It checks that children follow their parent, every tree is binary, column and leaf indices are in range, and the grid is strictly increasing. Sampling is deterministic given the generator.
8. **Selection.** `forest_copula` is in `profiling.multivariate.CANDIDATES`. `joint="auto"` compares `auto_candidates()`, which are the candidates whose module `load_builtin_plugins` imports, so auto never picks a model that a fresh process could not compile. `select_joint_by_targets` gives the forest the Gaussian copula's encoder moments. `recommend_joint` keeps the three parametric models by default (`LIKELIHOOD_CANDIDATES`), because its BIC-style penalty is meaningless for thousands of leaf parameters. The forest does have an exact `logpdf`.

### Deviations from Watson et al., and why
| ARF as published | Here | Reason (measured on the benchmark latent scores) |
| --- | --- | --- |
| Forest on the raw features | Forest on whitened scores, mapped back with `M` | With independent columns inside axis-aligned leaves, strong chains came out attenuated: credit's bill pairs at 0.87 latent correlation came out at 0.70. Whitened, the mean absolute error on latent Spearman ρ fell from 0.049 to 0.017. With the same loop otherwise, credit sealed rose from 0.59 to 0.72. |
| Categorical features modelled natively | Rank-moment `R*` for pairs involving jittered columns | The latent scores of categories, ties and indicators are jittered, so their associations are diluted. With `R*`, adult's co-missing `workclass`/`occupation` pair went from 0.025 to 0.054 (real 0.056), and adult sealed from 0.86 to 0.94. Using `R*` for every pair hurt continuous non-Gaussian structure (mixture holdout fell from 1.00 to 0.77), hence the targeting. |
| Next synthetic table resampled from each leaf's real values | Drawn from the leaf model that is actually stored | The discriminator then sees the truncated normals' smoothing across boundaries and carves it out. Together with keeping empty leaves and the solver fixes, credit sealed rose from 0.65 to 0.72 and holdout from 0.82 to 0.84. |
| Keep the forest whose table triggered the stop | Keep the best leaf model seen | On a plateau, the published rule keeps the worse forest. |
| min.node.size = 2·`min_node_size` | `min_samples_leaf = 2·leaf_min`, depth ≤ 48 | A depth cap of 14 left one leaf holding 11,414 of 24,000 credit rows: Gini peels small chunks off a large mixed node. |
| Leaves with no real rows are merged away | Kept as empty, zero-weight regions | Merging re-expands the sibling's box over regions with no data. |

## Results
**Protocol.** Each table is shuffled with `default_rng(0)` and split 80/20. The fit is `Profiler(seed=1, joint=…)` on the train split. Then `generate(len(train), seed=2)` and `validate(fp, syn, holdout=holdout)`. The forest receives the encoder moments, which is the `profiler.py` change listed under "Integration".

**Data.** Full UCI Adult and Credit Default, and suite tables of 20,000 rows drawn with data seed 0.

**Measures.**
- *Sealed* and *holdout* are pass rates; the sealed column shows the number of targets in brackets.
- *C2ST* is a holdout-vs-synthetic AUC. "ectype" is the built-in quadratic logistic test. "RF" is a 100-tree random forest with 2-fold cross-validation on 5,000 + 5,000 rows.
- *Fit* is the whole `Profiler.fit` in seconds, with the joint's share in brackets.
- *.dfp* is the saved file size.

The runs are single-seed. One credit sealed target is worth 0.27 points.

| dataset | joint | sealed | holdout | C2ST AUC (ectype / RF) | energy | fit s (joint) | .dfp kB |
|---|---|---|---|---|---|---|---|
| adult | gaussian | 0.930 (129) | 0.948 | 0.531 / 0.691 | 0.00119 | 7.7 | 58 |
| adult | forest | **0.938** | **0.965** | 0.532 / **0.636** | **0.00051** | 33.7 (25) | 1310 |
| adult | forest, 5 trees | **0.938** | **0.974** | 0.529 / **0.629** | **0.00047** | 21.0 (13) | 695 |
| credit_default | gaussian | 0.690 (377) | 0.802 | 0.738 / 0.970 | 0.00146 | 31.2 | 69 |
| credit_default | forest | **0.719** | **0.839** | **0.661 / 0.905** | **0.00090** | 47.5 (17) | 1282 |
| credit_default | forest, 5 trees | 0.671 | **0.839** | **0.646 / 0.908** | **0.00098** | 43.8 (13) | 780 |
| mixture | gaussian | 0.571 (7) | 0.864 | 0.502 / 0.830 | 0.01711 | 0.7 | 12 |
| mixture | forest | **0.857** | **1.000** | 0.504 / **0.546** | **0.00042** | 2.4 (2) | 165 |
| xor | gaussian | 1.000 (44) | 1.000 | 0.500 / 0.866 | 0.00308 | 3.0 | 12 |
| xor | forest | 1.000 | 1.000 | 0.508 / **0.593** | **0.00058** | 9.7 (7) | 310 |
| anscombe | gaussian | 0.938 (80) | 0.961 | 0.505 / 0.890 | 0.00093 | 4.5 | 20 |
| anscombe | forest | **0.963** | **0.981** | 0.517 / **0.601** | **0.00040** | 16.0 (11) | 393 |
| mixed_types | gaussian | 1.000 (24) | 1.000 | 0.505 / 0.501 | 0.00039 | 2.6 | 14 |
| mixed_types | forest | 0.875 | 0.944 | 0.521 / 0.511 | 0.00062 | 6.2 (4) | 308 |
| rules | gaussian | 0.889 (63) | 0.878 | 0.754 / 0.825 | 0.00904 | 3.9 | 21 |
| rules | forest | **0.905** | **0.902** | **0.583 / 0.667** | **0.00131** | 8.6 (4) | 371 |

Notes on the table:
- **XOR.** The pairwise targets cannot see XOR. In the latent-space test, parity `c = a xor b` is 0.80 for the forest against 0.50 for the Gaussian copula.
- **mixed_types.** This table is generated *by* a Gaussian copula, so the Gaussian copula is the right model. All three of the forest's failures are one pair, `is_member` × `signup_date`: −0.28 against a real −0.23, with a tolerance of 0.05. The rank-moment mixing over-corrects there, because the forest already reproduces part of the binary column's block structure.
- **Leaves.** Adult has 14,706 leaves and credit 10,695. The adversarial loop ran 1–3 rounds.

## Consequences
- **Size.** Fingerprints are about 20 times larger: 1.3 MB for Adult and Credit with 10 trees, against 58–69 kB for the Gaussian copula. Five trees give 0.7–0.8 MB. On credit that cost 4.8 sealed points in this run (holdout was unchanged), so 10 trees stay the default.
- **Fit time.** The joint fit takes 17–25 s on 24–26k rows, and about 8 s on a 24k × 30 synthetic latent table. The forest adds this to `joint="auto"`.
- **Interactions.** These are captured only partly. Greedy splits cannot see a 3-way parity, so XOR parity is about 0.8, against 0.5 for any pairwise model.
- **Credit.** The "bill bounded by the limit" structure is still mostly missed. For `LIMIT_BAL` against the bills, mutual information is 0.013 against a real 0.13; the Gaussian copula gets 0.0016.
- **Without the encoder moments.** An explicit `joint="forest_copula"` before the profiler change uses `M = A`. Adult is then weaker than the Gaussian copula: sealed 0.861 against 0.930, holdout 0.904 against 0.948. Credit is unaffected: 0.719 sealed and 0.842 holdout.
- **Gaussian data.** A table that really is a Gaussian copula (`mixed_types`) is better served by the Gaussian copula. `joint="auto"` keeps it there, because the forest is not better on energy.
- **What auto chooses.** Once the plug-in is registered, `joint="auto"` changes its choice. On the 3,000-row mixture frame of `test_joint_auto_scores_candidates_on_calibration_targets_and_energy`, the forest ties the mixture copula on calibration targets (12 each) and has lower energy (0.0013 against 0.0020), so it is chosen.

## Integration
- `src/ectype/plugins.py`: add `"ectype.models.forest",` to `_BUILTIN`, after `"ectype.models.vines"`. A fresh process can then compile forest fingerprints, and `joint="auto"` starts comparing the forest.
- `src/ectype/profiler.py`, in `Profiler.fit`:
  - `from ectype.models import copulas, forest, mixtures, vines  # noqa: F401 (registers)`
  - `joint_kwargs = gauss_kwargs if self.joint in ("gaussian_copula", "forest_copula") else {}`, so that an explicit forest gets the encoder moments. Add `"forest_copula"` to the `joint` docstring.
- `tests/unit/test_review_fixes_remaining.py`, in `test_joint_auto_scores_candidates_on_calibration_targets_and_energy`, once the plug-in is registered:
  - the expected candidate set includes `"forest_copula"`;
  - the chosen model on the mixture frame is `"forest_copula"`, not `"gaussian_mixture_copula"`.

  The Gaussian-data half of the test is unaffected.
