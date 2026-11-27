# ADR-0007: Mixed marginals: point masses, a rounded slab and a granularity target

**Status:** Accepted (2026-11-25). No format change: `mixed` is one more registered marginal kind and `univariate.granularity` one more sealed target family. The golden generation file was re-recorded.

## Context
A gradient-boosted classifier told Ectype's UCI Credit Default sample from real rows almost perfectly, and part of that was visible in single columns. With every column shuffled independently, so that only the marginals are left, the classifier still reached an AUC of 0.867.

- **Collapsed support.** `PAY_AMT1..6` are zero-inflated, heaped, heavy-tailed integer amounts. A 6,000-row holdout holds 2,161 to 2,517 distinct values per column; the synthetic columns held 101. `treat_discrete_as_continuous` kept a discrete model whenever at least half of the rows sat on values seen 10 times or more, which the zeros and a few round amounts achieve on their own. `discrete_empirical` then merged every rarer value into its nearest kept neighbour and kept at most 101 values, so 42 to 49% of the rows moved.
- **Blurred spikes.** `BILL_AMT1..6` went to the `empirical` quantile model instead. A 101-point grid keeps a 7% spike at zero only to the nearest grid step and loses a 0.8% spike at 390 entirely.
- **Ignored rounding.** Real amounts are heaped on round numbers and often live on a grid (cents, hundreds). The continuous models produce any value, rounded only to the column's decimals.
- **A blind validator.** Every univariate target compares quantiles or moments. A column with 101 values in place of 2,500 passed all of them.

## Decision

### 1. The `mixed` marginal (`ectype.models.marginals.MixedMarginal`)
A value is

- an **atom** `atoms[i]` with probability `atom_probs[i]`, or
- a draw `Y` from the **slab**, the policy-limited `empirical` quantile model with its parametric tails (or its small-table `summary`), rounded to the column's **granularity**.

The model is discrete on the lattice of the granularity, and `cdf`, `cdf_left`, `ppf` and `logpdf` are exact for it. Rounding `Y` to a multiple of `L` gives a value `<= x` exactly when `Y <= (floor(x / L) + 1/2) L`, so the CDF is a sum of the atoms up to `x` and slab CDFs at half-step points; `cdf_left(x)` is the CDF at the lattice point before `x`, hence strictly smaller at every value the model can produce. `ppf` is the generalised inverse. Between two consecutive points where an atom sits or a coarse rounding level jumps, only the finest level moves, which gives a closed form; the breakpoints are tabulated once per model (at most 1,000,000, otherwise bisection on the CDF, which the tests use as the reference). Which path is taken depends on the model alone, so a quantile is the same in any chunking. A comparison the closed form cannot settle within float noise (4e-15: the far tails, where a lattice step carries less mass than a float resolves) is left to the bisection, so the two always return the same quantile.

**The slab is the value before rounding.** On a lattice its quantile grid is therefore that of the rows spread evenly over their rounding cells (uniform dequantisation: the `i`-th of the `r` rows of a value `v` sits at `v + g ((i + 1/2) / r - 1/2)`), not that of the recorded values. A grid of 1% steps fitted to the recorded values puts every cell edge half-way between two grid levels, and with it up to 0.5% of the rows on the wrong side. On a rounded normal with 250 values and 50,000 rows, single values were off by up to 1.0 point and 11% of the mass sat on the wrong value; spread, the grid error stays inside a cell: 0.15 point and 1.9%. The slab's tails then start inside a cell, so the smallest and the largest value bound it when at least `max(min_category_support, 5)` rows hold them: a well-supported extreme is a floor or a cap, not the thin end of a tail. Zipf counts start at 1; a column capped at 254 stops there.

Without a granularity (more than 6 decimals) the slab is fitted to the values as they are and not rounded: the CDF is continuous except at the atoms.

### 2. Atoms
An atom is a value that carries real point mass: a zero, a heaped round number. `point_masses` decides:

1. it is held by at least `max(min_category_support, 5)` rows;
2. its count is in the upper 1% tail of a Poisson distribution whose mean is the value's **smooth baseline**: the median count of its three lattice neighbours on each side (a lattice point the data never takes counts 0), with a floor on sparse lattices. Without a lattice the baseline is 0: a continuous distribution has no ties;
3. the excess over the baseline is itself at least that many rows.

The slab is then fitted on the rows that are left, including the baseline's share of each atom value: **the slab runs under the spikes**, and an atom stores only the mass above it. After the fit each atom is tested again against what the fitted slab actually puts on its value, and dropped if it no longer clears rule 2 or 3. An atom's value therefore carries exactly its share of the rows (stored mass plus slab mass), and a value of a smooth dense distribution (an age, a small count) is not an atom however many rows hold it. At most `10 x quantile_resolution` atoms are kept, the largest excesses first.

### 3. Granularity
`detect_granularity` returns the greatest step `g` such that (nearly) all values are multiples of `g`: `1`, `10`, `100`, `0.01`, `0.25`, `12`. It takes the fewest decimals (at most 6) at which every value is a whole number of units, then the largest qualifying step among the exact greatest common divisor and the round numbers `{1, 2, 5, 25} x 10^e`. "Nearly all" means fewer than `min_category_support` rows and at most 1% of the non-zero rows off the step: such rows cannot be told from a rare category and are rounded onto it. Fewer than 10 distinct non-zero values do not define a step coarser than the decimal unit.

### 4. Mixed granularity: a rounding mix for what atoms cannot hold
When most values are multiples of 1000 and some are not, the detected granularity is 1 and the roundness has to come from somewhere. The two candidates were heaping atoms and a mix of rounding levels. **Both are used, with a fixed division of labour, and the rounding mix is the part that was chosen**:

- a round value held by enough rows is an atom, with its exact mass (rule 2);
- every other value comes from the slab, rounded at a **level** drawn from a small table: the levels are the granularity and the round numbers `{1, 5} x 10^e` above it, and the table gives their probabilities per **magnitude band** (decade) of the draw. A level is only eligible in a band whose lower edge is at least as large (rounding keeps one significant digit and never creates a zero).

Atoms alone cannot do it: the disclosure policy forbids storing a round value held by 3 rows, however many such values there are. On 4,000 amounts of which 70.6% are multiples of 1000 and none repeats more than 4 times, the model has no atom and two levels, 1 and 1000, and 70.7% of its draws are multiples of 1000; the same slab rounded to the granularity alone gives 0.1%. Two levels are not enough in general: among the `PAY_AMT1` rows whose value is held by fewer than 10 rows, round values are at chance level below 10,000, 11% are multiples of 100 between 10,000 and 100,000, and 26% above. Hence several levels, and weights by band.

The weights of a band are the maximum-likelihood mixture weights given which levels divide each value (EM on the rows of the band that are not atoms). A level is removed when the data attribute fewer than `min_category_support` rows to it, or when its likelihood-ratio statistic is below 10.83 (chi-square, p = 0.001). Removing the finest level this way is how a handful of unrounded rows in a band is absorbed. A band needs 30 rows; one with fewer inherits the nearest fitted band below.

**A coarse level never lands on an atom.** Within its band its draws are spread over its other multiples. The first version let coarse draws feed the atoms and corrected the weights for the hidden draws; that loop was unstable. On `PAY_AMT4` the level "multiples of 500" grew to 27% of a band, explained away the spikes at 2000 and 3000, and left 46 atoms of 96 and 11% too few distinct values. With the separation the two parts cannot compete for the same mass, the fit is a single pass in practice, and the weights are plain shares of observed rows.

### 5. Disclosure
- An atom is a value held by at least `max(min_category_support, 5)` rows, and its stored mass stands for at least that many rows: the category rule, on both the value and the number. A test checks both under `strict`, `standard` and `research`.
- Atom **values are stored exactly**, like category labels. `discrete_empirical` rounds its values to the policy's significant digits, which turns 0.4545... into 0.454545 and, under `strict`, 99999 into 100000: a point mass moved off the value that defines it protects no one (at least 10 rows share the value) and is what a classifier finds first. Masses and weights are rounded as everywhere else.
- The slab is an `empirical` (or `summary`) marginal fitted on the rows that are not atoms, so it obeys the quantile-resolution, tail-clip, coarsening and small-table rules unchanged. On a lattice a grid point lies inside the rounding cell of a value held by several rows, where the plain quantile model stores the value itself; a value held by one row is not moved, so where the values are sparse the two grids are the same.
- A slab bound taken from the data is an extreme value held by at least `max(min_category_support, 5)` rows (the category rule again); a rarer extreme stays hidden behind the clipped tail.
- A level weight is a share of at least `min_category_support` rows of a band of at least 30.
- Values below the support threshold are never stored. They are represented by the slab.

### 6. Selection (`profiling.univariate`)
Parametric families are still ranked by penalised held-out log-likelihood among those that pass the checks. What changed:

- **Candidates.** `mixed` is offered to a many-valued discrete column, to a discrete column with more than 50 values, to a continuous column with a point mass (a value held by `max(min_category_support, 5)` rows) and to a continuous column recorded to at most 6 decimals. The last needs no tie to have structure: values recorded to six significant digits have fewer decimals the larger they are, which the levels of section 4 hold band by band.
- **Many-valued rule.** `treat_discrete_as_continuous` now asks what a finite support would lose: a discrete column with more than 50 distinct values is many-valued when more than 5% of its rows sit on values that `discrete_empirical` cannot keep (seen fewer than `min_category_support` times, or beyond its cap). A heavy point mass no longer makes a column discrete.
- **Two granularity checks, for every candidate that passes KS and tails.** *Distinct values:* the number a model sample of the holdout's size would show (computed from the model's quantiles, rounded as the column's codec rounds) may differ from the holdout's by 25% of that count, 2% of the rows or 3 standard errors, whichever is largest. *Point masses:* on the holdout's point masses (the rule of section 2, so an ordinary value of a smooth count distribution is not one) the model's mass may differ from the holdout share by 0.01 or 4 standard errors. A parametric family that fails either is rejected. A lognormal cannot hold 1.5% of the rows on one value, which the KS check does not see; a normal fitted to amounts recorded in hundreds passes KS and tails while its draws show thousands of values the source never takes.
- **The fallback.** When no parametric family passes, the simplest non-parametric model that passes three checks on the holdout is used: the finite support first for a discrete column that is not many-valued, otherwise `mixed`, then `empirical`. The checks are the two above and a *range check*: at most 0.5% of the holdout rows may lie beyond the values the model can generate. A finite support fails it on a long tail, which it cuts at its largest stored value, so Zipf counts now get `mixed`, whose slab carries the tail. When no candidate passes, the one closest to passing is used. `mixed` is only a candidate when it says more than `empirical` rounded by the codec would: it has atoms, a coarser step or several levels.
- **Why checks and not likelihood here.** The mass of an atom and the density of a quantile model are not comparable, and `discrete_empirical` scores a held-out value it cannot generate at the value it merges into. The likelihood still ranks the parametric families, where it is comparable.

Low-cardinality discrete columns keep `poisson`, `negbinom` or `discrete_empirical`.

### 7. The `univariate.granularity` target
One sealed target per numeric column, measuring how the values repeat:

- the expected share of distinct values among `m` random rows, for `m` in 10, 100, 1000, ... up to a tenth of the rows (the rarefaction formula, so it does not depend on the table's size; larger `m` are left out because a bootstrap resample, which sets the tolerance, is then dominated by its own ties);
- the up to 40 most frequent values held by at least `min_category_support` rows with their shares, and the pooled share of all such values;
- the share of non-zero values that are multiples of each power of ten from 10^-6 to 10^12. A share that stands for, or leaves out, fewer than `min_category_support` rows is stored as 0 or 1.

The distance is the largest of: the difference in the distinct share at the largest common `m`; the total absolute difference over the 20 most frequent values of either side; the largest difference in a round share. Nothing in the summary is a rare value. The family is sealed, like `univariate.tail`: it is evidence, never an objective.

### 8. The encoder (unchanged)
`MixedEncoder` picks the codec from the column type, not from the marginal: randomized PIT for a discrete column, plain PIT for a continuous one.

- **Discrete columns:** `u ~ U(cdf_left(x), cdf(x))` is exactly uniform, the latent score exactly normal, and `ppf` returns `x`.
- **Continuous columns with a `mixed` marginal:** plain PIT maps every row of an atom to the top of its jump. Decoding is exact: `ppf` treats a level within 1e-14 above the top of a jump as part of it, because `Phi(Phi^-1(u))` differs from `u` by a few 1e-16. The Gaussian copula is fitted from the tie-aware rank moments (`intervals` already uses `cdf_left`), so its correlations are right. Joint models that read the scores themselves see a point mass in that column.
- **Chain copula:** `marginal_atoms` finds the atoms of a `mixed` marginal by probing `ppf`, with no change. With a granularity every probed value is a jump, so it also returns the lattice cells it happens to probe (widths of 0.0002 and less next to atoms of 0.02 to 0.18 on a payment-like column); a consumer has to go by width.

**Recommended, not required.** In `MixedEncoder.fit`, after `klass = _codec_class(col)`:

```python
if klass is _PitCodec and (m.discrete or getattr(m, "has_atoms", False)):
    klass = _RandomizedPitCodec          # jitter inside the jumps of the marginal
```

`from_specs` already restores the codec from the stored kind. Measured by monkeypatching, on Shoppers (seven continuous columns with a `mixed` marginal, protocol below):

| joint | marginals, codec for those columns | sealed, old families (225) | holdout, old families (400) | calibration (173) |
|---|---|---|---|---|
| `gaussian_copula` | before this change | 0.929 | 0.935 | 0.856 |
| `gaussian_copula` | `mixed`, plain PIT (today) | 0.933 | 0.943 | 0.861 |
| `gaussian_copula` | `mixed`, randomized PIT | 0.933 | 0.943 | 0.861 |
| `forest_copula` | before this change | 0.818 | 0.893 | 0.775 |
| `forest_copula` | `mixed`, plain PIT (today) | 0.858 | 0.923 | 0.775 |
| `forest_copula` | `mixed`, randomized PIT | **0.938** | **0.938** | **0.838** |

The Gaussian copula does not care; a joint model that reads the scores does. The weakness is older than this change (the plateaus of `empirical` were point masses in the latent space too); the exact `cdf_left` of `mixed` is what makes the fix a two-line one.

## Results
**Protocol.** Each table is shuffled with `default_rng(0)` and split 80/20. `Profiler(seed=1)` (Gaussian copula) is fitted on the train split, `generate(len(train), seed=2)`, `validate(fp, syn, holdout=holdout)`. *Distinct* compares the first `len(holdout)` synthetic rows with the holdout. *Detection* is the 5-fold AUC of a default LightGBM classifier between the holdout and as many synthetic rows, on all columns but the identifier, after shuffling every column independently in both sets ("marginal-only"), or as they are ("full").

**Credit Default** (24,000 train rows, 6,000 holdout rows, 23 numeric columns). The twelve amount columns now get `mixed`; `LIMIT_BAL`, `AGE` and the `PAY_*` codes keep `discrete_empirical`.

| | before | after |
|---|---|---|
| `PAY_AMT1..6`: distinct values, synthetic / holdout | 101 / 2,161 to 2,517 (ratio 0.04 to 0.05) | 2,218 to 2,604 / the same (ratio 1.01 to 1.05) |
| `BILL_AMT1..6`: distinct values, ratio | 1.01 to 1.03 | 0.99 to 1.01 |
| zero share, largest gap to the holdout (to the train split) | `PAY` 0.77 pp (0.15), `BILL` 0.61 pp (1.21) | `PAY` 0.77 pp (0.15), `BILL` 0.82 pp (0.20) |
| ten largest heaps, largest gap to the holdout (to the train split) | `PAY` 1.53 pp (1.46), `BILL` 0.91 pp (0.86) | `PAY` 0.67 pp (0.28), `BILL` 0.19 pp (0.10) |
| detection AUC, marginal-only (LightGBM / random forest) | 0.867 / 0.689 | **0.513** / 0.509 (0.5 is chance; s.d. over folds 0.012) |
| detection AUC, one `PAY_AMT` column alone | 0.74 to 0.78 | 0.49 to 0.52 |
| detection AUC, full | 0.991 | 0.986 |
| `univariate.granularity` distance, `PAY_AMT1..6` (tolerance 0.05) | 0.42 to 0.50 | 0.009 to 0.013 |
| the same, `BILL_AMT1..6` | 0.044 to 0.060 | 0.006 to 0.009 |
| sealed pass rate | 260 / 377 = 0.690 | 286 / 400 = 0.715 (263 / 377 = 0.698 without the 23 new targets) |
| holdout pass rate | 532 / 663 = 0.802 | 572 / 686 = 0.834 (549 / 663 = 0.828 without the new targets) |
| calibration pass rate | 0.806 | 0.852 |
| fit / generate 24,000 rows | 29 s / 0.2 s | 39 to 41 s / 0.5 to 0.6 s |
| fingerprint | 67 kB | 101 kB (737 atoms in 12 marginals, 23 more targets) |

The gap to the holdout that remains in the zero shares is the gap between the train split and the holdout: the model reproduces the train split to 0.2 pp. The full detection AUC barely moves because the rest of it is joint structure, which this change does not touch.

**Adult** (26,049 train rows). No marginal changes (`capital_gain`, `capital_loss`, `hours_per_week` and `age` keep `discrete_empirical`, `fnlwgt` keeps `empirical`). Sealed 120 / 129 = 0.930 before, 126 / 135 = 0.933 after (0.930 without the 6 new targets); holdout 218 / 230 = 0.948 before, 224 / 236 = 0.949 after; marginal-only detection AUC 0.512 before and after.

**All nine benchmark tables, marginals only** (136 numeric columns; each fitted on 80% of its rows and sampled by inverse CDF):

| | before | after |
|---|---|---|
| columns given `mixed` | 0 | 87 (62 from `empirical`, 23 from `discrete_empirical`, 2 from a parametric family) |
| columns with KS above 0.05, a distinct count off by more than 25% (and 2% of the rows), or a mode share off by more than 2 pp, against the other 20% | 52 | 3 |
| mean two-sample KS statistic against the other 20% | 0.053 | 0.022 |
| mean relative error of the distinct count at that size | 2.79 | 0.11 |
| largest increase of the KS statistic in any column | | 0.008 |
| mean total error of the shares of a column's 20 most frequent values (same size as the train split) | 0.051 | 0.011 |
| columns whose `univariate.granularity` distance to the train split exceeds 0.05 | 68 | 13 |

The collapse was not specific to Credit: `balance` and `duration` (Bank Marketing), `Elevation` (Covertype), `total_bedrooms` (California Housing) and `n_tokens_content` (Online News) all had more well-supported values than a finite support stores, and KS statistics of 0.3 to 0.6; they are now at 0.02 or below.

**What the new target still reports.** Of the 13 columns above its tolerance:

- **Nine are floats with rounding of their own on no decimal lattice the model can use** (averages and totals: the three `*_Duration` columns and `PageValues` of Shoppers, `kw_avg_min`, `kw_avg_max`, `kw_min_avg`, `kw_max_avg` and `self_reference_avg_sharess` of Online News). In eight of them 8 to 78% of the non-zero values are whole numbers and more have one or two decimals, next to values with eight or nine; `PageValues` is recorded to ten significant digits. The model keeps their point masses, but its slab is continuous there and produces no round value: distances of 0.10 to 0.76 (0.10 to 0.91 before). This is the one known gap; see Consequences.
- One (`n_non_stop_words`) holds values within 1e-8 of whole numbers, which the structural profiler rounds (unchanged, and not a matter for the marginal).
- Two (`duration` of Bank Marketing, `total_bedrooms`) are at 0.055 and 0.066, below their own train-versus-holdout distance (0.10 and 0.09). One (`median_income`, 0.051) is the lognormal family chosen for it.

## Consequences
- **Round values in floats without a lattice.** More than 6 decimals, or `|x| / step` above 1e11, means no granularity: the atoms remain, the slab is continuous, and a share of whole numbers among long decimals is lost (the nine columns above). Holding it needs rounding levels over a continuous base level, which the lattice arithmetic of this model does not have, or a lattice of 1e-9 with breakpoints in arithmetic progressions instead of a table; neither is built.
- **Values held by a few rows each.** A value repeated 2 to 9 times cannot be stored, so the slab draws fresh values where the source repeats old ones. `fnlwgt` (survey weights) shows 10% more distinct values than the holdout; a finite support that fits (`capital_gain`: 87 holdout values, 45 synthetic) shows fewer. Both are within the tolerance of the new target, and both are what the disclosure policy asks for.
- **Only roundness.** Terminal-digit habits other than round numbers (prices ending in .99) are not modelled.
- **Bounds.** A draw rounded at a coarse level can pass a bound by half that level.
- **Calibration.** The calibrator's affine pre-distortion of a continuous marginal moves atoms off their values, as it already moved the plateaus of `empirical`. It should leave a `mixed` marginal alone or shift only its slab.
- **Cost.** Fitting a `mixed` candidate takes 0.05 to 0.3 s on 24,000 rows; 200,000 quantiles take 0.05 to 0.1 s. The breakpoint table is built once per model and process: 0.03 to 0.07 s on the Credit amounts, 0.8 s for the 800,000 breakpoints of a column recorded to six significant digits over three decades (three columns of the 136, where fitting takes 1 to 1.6 s and the first draw 1.3 to 2 s). Over the 136 columns the marginal fits took 24 s in place of 7 s.
- **Selection changes outside the benchmark.** A discrete column with a long tail (Zipf counts) or more than 5% of its rows on rare values moves from `discrete_empirical` to `mixed` or a continuous family. Continuous families are now rejected on columns with spikes or their own rounding, which they used to pass. The golden dataset's `age` (a rounded normal with 61 values in 400 rows) is now `normal`, not `negbinom`, which is why the golden bytes changed and not only the fingerprint hash.
- **Scenarios.** `scenarios.merge` enumerates every integer between the extreme quantiles of a discrete column's marginal (at most 5,000,000). That was already the path of `empirical` on integer columns; heavy-tailed amount columns that used to be `discrete_empirical` now take it too.
- **Stale documentation.** The guide still lists the old sealed families in its example outputs (03, 04, 06) and describes the collapse as a known limitation (17).
