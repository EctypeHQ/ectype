# ADR-0031: Fewer rows than the minimum decide nothing

**Status:** Accepted for 0.3.2 (2026-12-01); open places listed under "Open places". Proposed
2026-11-28. Four findings of one family, fixed in three stages on one
branch, for one point release. The family, as one rule (protocol
`benchmarks/protocols/0.4-F3-presence-decides-what-is-stored.md`): fewer than the policy's
minimum of rows, cells or privacy units are to decide nothing that is stored or generated
(the exceptions by design and the open places measured are listed below). Its forms: remainders below the minimum are dropped, never rounded up (stage 1, protocol
`0.4-F1-below-minimum-remainders.md`); counts below the minimum are stored as none and no two
stored numbers give one back (stage 2, protocol `0.4-F2-small-counts-given-back.md`); fewer
than the minimum of rows that have a property (beyond a bound, outside a sign, not whole, off
a step, breaking a rule, empty) are treated as none (stage 3); and the `m - 1` most extreme
values on each side of a numeric column enter a fit only by their rank, never by their
magnitude (stage 3).
`FORMAT_VERSION` is not changed: every field keeps its meaning and its type, only the values
written change. Fingerprints written by earlier versions load and generate as before, and keep
the numbers they were written with.

## Context

The disclosure policy promises that a combination of values held by fewer than
`rare_cell_min` rows (10 under `standard`, 20 under `strict`) is not stored, and that a label
held by fewer than `min_category_support` rows is not stored. Two findings showed that the
policy governed *which* values and combinations are stored but not two other things: what
happens to the rows it leaves out, and the numbers that count rows. Two more showed that it did
not govern what a few rows decide (a bound, a type, a family) nor how far out an extreme value
lies.

### First finding: a remainder rounded up (0.1.0, 0.1.1, 0.2.0 and the 0.3.0 candidate)

Found by the planted-record work on a fabricated table and reproduced on the released 0.2.0
source (`benchmarks/privacy/repro_pair_below_minimum.py`, 5,000 fabricated rows, two columns;
`shift` is `night` only in department `ops`, and `k` rows of `hr` are made `night`):

| `k`, `standard` | 0 | 1 | 4 | 5 | 9 | 10 |
|---|---|---|---|---|---|---|
| stored P(night given hr), default fit | 0.0001 | 0.0078 | 0.0078 | 0.0079 | 0.0079 | 0.0079 |
| rows with the pair per 100,000, default model | 0 | 0 | 0 | 163 | 166 | 167 |
| rows with the pair per 100,000, `effort="fast"` | 3 | 209 | 209 | 209 | 209 | 209 |

Under `strict` the same happens from `k = 1` in the file and from `k = 10` in the default
model's output.

Two stored objects carried it. Each rounded a suppressed remainder *up* to the minimum and
placed it on the values the entry does not store:

1. **The conditional table of a categorical column** (`profiling/conditional.py::fit_cpt`,
   introduced with the conditional decode of build item M17; it has no ADR of its own, and
   ADR-0008 refers to it). Inside a parent level, cells below `rare_cell_min` were suppressed
   and their pooled mass was raised to at least `rare_cell_min` (`pooled = max(pooled, rare)`)
   and spread over the suppressed cells in proportion to the child's marginal. With one
   suppressed cell, one row was stored as ten. The Gaussian, mixture, vine and forest copulas
   decode categorical children through this table.
2. **The leaves of the chain copula** (`models/chain.py`, ADR-0008): a leaf pools its cells
   below `cell_min` into a *rest*; a rest of at least `cell_min / 2` rows counted as
   `cell_min` (`_pool`), and the rest was spread over the atoms the leaf does not store, like
   its parent node (`_Runtime._dense`). With one such atom the whole rest landed on it.

What a reader of the fingerprint, or of the generated rows, could learn: that a combination
of two labels exists which fewer than the minimum of rows hold. Not a row, not a rare label
(both labels are held by many rows), and not the number of rows: the stored share was the
minimum's whatever `k` was, from one row on.

### Second finding: stored numbers that give back a small count (all released versions)

Reported by an independent review and verified on `integ-0.4`
(`benchmarks/privacy/repro_small_count_given_back.py`, 10,000 fabricated rows). With `k` empty
cells in a column, under `strict` and `standard` alike, the manifest stored
`columns[].null_fraction = k / 10000` exactly (0.0001 for one cell), the missingness model
the same `rate`, and `dataset.source_records` exactly: a reader got the exact number of empty
cells, below the minimum. A saved file of 3 empty cells in each of four columns differs from
the file without them in 2,415 stored paths: the missingness indicators appear (four more
latent columns, so every array of the joint model changes shape), the marginal-selection
diagnostics hold the exact non-null row count (10,000 against 9,997), and the targets hold
the exact missing rates. The same file held the exact count of distinct values (`n_unique`,
the kept labels plus the rare ones), the count of pooled labels, and for a suggested rule the
number of rows on which it holds and the number that break it.

What a reader could learn: how many rows lack a value, hold a rare label or break a rule,
when that number is below the minimum. Not which rows.

### Third finding: a few rows decide a bound (all released versions)

`benchmarks/privacy/repro_value_above_bound.py` (800 fabricated rows of `age`, 18 to 89, about
11 rows each): a default fit stored the hard bound `upper_bound = 89` and generated no age
above it. With one row at 90 the bound was left out, a tail stored instead, and 168 of 20,000
generated ages were above 89; the same with 2, 5 and 9 rows. The marginal made the clipped
maximum a hard bound only when no single value lay beyond it. From 9 rows at 90 the
`univariate.tail` target stored `q_hi = 90`, a quantile with fewer than 10 rows beyond it.
The mirror: one row at -1 in a column of 0 to 71 removed the lower bound, and negative values
were generated. What a reader could learn: that a few rows lie beyond the range the others
keep, and from the tail target the value they hold.

### Fourth finding: one value's magnitude reaches the file (all released versions)

Fabricated, `amount` ~ N(50, 10), one row set to 1,000,000 (the release review's
reproduction). On 60 rows (a summary marginal) the stored location and scale went from 50.77
and 9.05 to 4.08 and 1.29 on a log scale, from which `exp(loc + scale * sqrt(60))`, about 1.2
million, gives the row's value back to within about 20%; the generated maximum went from 87.8
to 11,524. On 4,999 rows the family went from normal to empirical. What a reader could learn:
roughly how far out one value lies.

### The lone value of a nearly empty column (0.1.1 to 0.3.0; closed first in 0.3.1)

A column with fewer filled cells than the minimum stored the value of those cells as its
constant and generated it in every row, from 0.1.1 on. Release 0.3.1 closed this route on its
own, first, with the rule of this ADR (fewer rows than the minimum decide nothing that is
stored or generated); the rest of this ADR is release 0.3.2, which has the same rule.

## Decision

### The rule for remainders (first stage)

A remainder of suppressed cells that is itself below the minimum is **dropped**: what is
stored for those cells is exactly what is stored when no row holds them. A remainder at or
above the minimum may be stored as one pooled mass, spread without regard to which suppressed
cell holds how many rows. Nothing is rounded up. The step at the minimum itself (`m - 1` rows
out, `m` rows in) is the nature of a minimum-support rule: at `k = m` the combination is a
stored cell; it is generated where the model's groups each hold at least the minimum of its
rows, and otherwise it is not (see "Open places").

Reasons:

- Rounding up does not hide a count; it turns "below the minimum" into "exactly the minimum",
  and the place it is spread to names the suppressed cells. Dropping is the only treatment
  under which the stored numbers are the same for 0 and for `m - 1` rows.
- Spreading a pooled mass of at least the minimum over the suppressed cells in proportion to
  the marginal (conditional tables) or to the parent node (chain leaves) does not depend on
  which suppressed cell holds the rows, so it describes the pool, which holds enough rows.
- Dropped rows are not removed from their parent level. In a conditional table the kept cells,
  each of at least the minimum, take the dropped rows in proportion to their counts, so the
  level keeps its size. Removing them instead would change the weight of the table's
  pseudo-count (one pseudo-observation of the marginal over `n_p - k + 1` instead of
  `n_p + 1`): the stored share of a suppressed cell would then give back `k`, the number of
  suppressed rows of the level, at the policy's six significant digits. The tests check that
  the suppressed cells' numbers are the same as without the rows, not only close.

### The fix (first stage)

The first commit of the fix (`ff798db`) touches only the two places, their docstrings and one
unit test that stated the rounding up:

- `fit_cpt`: a pooled remainder below `rare_cell_min` is dropped and the kept cells are scaled
  to the level's size; from `rare_cell_min` on it is spread as before.
- `_pool`: a rest below `cell_min` is dropped; a rest of `cell_min` rows or more is kept as it
  is. `_Runtime._dense` is unchanged: it spreads only a rest that exists, which is now always
  one of at least `cell_min` rows.

Nothing changes in a fit in which no remainder below the minimum exists; the golden fixture
(`tests/golden/generation.json`) is unchanged by this commit.

After the fix (`benchmarks/privacy/repro_pair_below_minimum.py`):

| `k` | 0 | 1 | 4 | 5 | 9 | 10 |
|---|---|---|---|---|---|---|
| `standard`: stored P(night given hr) | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0079 |
| `standard`: default model, per 100,000 | 0 | 0 | 0 | 0 | 0 | 167 |
| `standard`: `effort="fast"`, per 100,000 | 3 | 3 | 3 | 3 | 3 | 209 |

| `k` | 0 | 1 | 9 | 10 | 19 | 20 |
|---|---|---|---|---|---|---|
| `strict`: stored P(night given hr) | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0157 |
| `strict`: default model, per 100,000 | 0 | 0 | 0 | 0 | 0 | 382 |
| `strict`: `effort="fast"`, per 100,000 | 3 | 3 | 3 | 3 | 3 | 411 |

The tests (`tests/statistical/test_remainders_below_minimum.py`, tables in
`remainder_tables.py`) plant the pair on the reproduction's table; three or more suppressed
cells in one level whose sum is below, at and above the minimum (marginals held fixed, so that
the stored rows can be compared exactly); a four-column table; and a numeric child with an
atom at zero (the chain's mixed columns). Each checks the stored numbers that describe the
planted combination against the fit without it (the conditional table's row; the chain's leaf
probabilities, before the tilt, of the leaves the parent level's rows reach) and counts the
combination in 100,000 generated rows for each of 5 seeds against the fit without it (a
one-sided exact binomial test at 0.001), for the chain copula and `effort="fast"` under both
policies and for the forest, mixture and vine copulas under `standard`. Before the fix 26 of
the 45 cases failed; after it all pass (three `strict` cases of the other copulas are
skipped by design).

On the reproduction's table the forest copula, which decodes through the fixed table but
fits its own leaves, gave 31, 42, 46 and 39 pair rows per 500,000 for `k` = 0, 1, 5 and 9
(and 1,040 at `k = 10`): within the test's interval, and a fit of the forest moves with any
change of the table. It is recorded here as a measurement, not as a property.

### Other places of the pattern (protocol 0.4-F1, part B)

The search: `grep -rn "max(.*rare\|max(.*cell_min\|max(.*min_category_support\|np.maximum"
src/ectype`, then the pooling code of every joint model and of the files the protocol names.

| place | what it stores | can one row below the minimum change it? | done |
|---|---|---|---|
| `profiling/conditional.py::fit_cpt` | P(child given parent) | yes (rounded up) | fixed (stage 1) |
| `models/chain.py::_pool`, `_Runtime._dense` | leaf cell shares and rest | yes, from `cell_min / 2` | fixed (stage 1) |
| `temporal/events.py::transition_matrix` | transition probabilities of a categorical mark | yes: any remainder, however small, was spread over the suppressed states, so one transition into a state with no other suppressed cell named it | fixed (`88e9441`); test `test_transition_remainder_below_the_minimum_leaves_no_trace` |
| `profiling/coordinates.py::fit_cells` | a point-mass cell's mean, spread, correlation | yes: with fewer than `cell_min` rows beside the point, the cell kept the point mass for every draw but stored the moments of all its core rows, those beside the point included; on a fabricated `strict` table three rows beside a dock moved the stored mean | fixed (`88e9441`): the cell describes the point's rows alone; generated rows do not change; test `test_a_point_mass_cell_stores_nothing_of_rows_beside_it` |
| `validation/metrics/bivariate.py::Contingency` (sealed target) | joint label shares and the suppressed mass | yes: the suppressed mass was `k / n` exactly, and the planted level's kept cell `k / n` below its marginal | fixed in stage 2 (partition rule); the test was a strict xfail until then |
| `fingerprint/disclosure.py::pool_categories` | the pooled `__other__` mass | yes: a pool below the minimum was rounded up to it, so its presence said that a label outside the kept ones is held | decision case (i), below; fixed in stage 2 |
| `disclosure_diagnostics.pooled_categories`, `columns[].n_unique` | counts of labels | yes, by one | decision case (ii), below; fixed in stage 2 |
| `profiling/univariate.py::_boolean_marginal` | the share of a rare boolean level | yes: a level of 1 to `m - 1` rows was stored as `m` rows | fixed in stage 2 (a level below the minimum is stored as none) |
| `models/forest.py::_prune` | leaf coverage and truncated normals | no remainder: a leaf of 1 to `leaf_min - 1` rows is merged into its sibling, whose box and moments then describe at least `leaf_min` rows; the moments move with any row | stated (statistics over at least the minimum) |
| `models/mixtures.py` | component weights, means, covariances | components with fewer than `min_category_support` rows are dropped and EM is run again | already the rule |
| `profiling/entity.py` (rest levels) | shares of the levels unserved rows hold | levels below the support are left out and the kept ones renormalised; `__other__` and empty only from the support on | already the rule |
| `models/marginals.py` (mixed and exact marginals) | atom probabilities | rows off the atoms, when fewer than the minimum, are merged into the nearest kept atom (counted in a stored value of at least the minimum) | already the rule (rows given to stored values) |
| `profiling/shapes.py` (e-mail domain pool) | weight and size of the stand-in pool | yes: a pool of one address was stored with weight at least 0.001 | fixed in stage 2 (no pool below the minimum) |
| `temporal/panel_parts.py::discrete_state` | number of rare values of a dominant-state column | values held by fewer than the minimum of rows are pooled and do not count; the number of pooled values and their rows are stored counts (none below the minimum); kept shares are stored counts over the stored count of rows | fixed (panel stage); `test_panel_rows.py` `[rare_state]` |
| `validation/metrics/temporal.py` (transition target) | row-normalised transitions | small cells are zeroed and the rows renormalised over the kept ones | already the rule; its row weights are listed in stage 2 |

`fingerprint/targets.py` builds the pair targets of every column with two or more stored
values. A level held by fewer rows than the minimum has no code, and its rows are left out of
the pair statistics (`69d1b8d`, below; stage 2 first left such a column out of the pair
targets, so which pair targets existed told that such a level exists). It stores no missing
rate for 1 to `m - 1` empty cells. Its frequency targets go through `pool_categories` (case
(i)).

### Cases (i) and (ii), measured

On a fabricated column of 5,000 rows with labels `a`, `b`, `c` and `k` rows of `d`
(the stage-2 tests, `test_small_counts.py`, repeat it):

| `k` (`standard`) | 0 | 1 to 9 | 10 |
|---|---|---|---|
| before: stored labels | a, b, c | a, b, c, `__other__` (0.0020 whatever `k`) | a, b, c, d |
| before: `pooled_categories`, `n_unique` | 0, 3 | 1, 4 | 0, 4 |
| after: stored labels | a, b, c | a, b, c | a, b, c, d |
| after: `pooled_categories`, `n_unique` | 0, 3 | 0, 3 | 0, 4 |

Under `strict` the same holds up to `k = 19`. With a known closed set of labels and exactly one
pooled label, the `__other__` of before says that someone holds that label; `pooled_categories`
and `n_unique` said it too, by one.

What dropping changes for users: a column whose rare labels together hold fewer rows than the
minimum has no `__other__` level any more, and its rare rows are generated as kept labels in
proportion; `pooled_categories` and an exact `n_unique` count the pooled labels only when there
are at least the minimum of them, as a multiple of the minimum. In the guide's example (34
small towns pooled, together far more than the minimum of rows) `__other__` stays and
`pooled_categories` reads 30 instead of 34. This treatment was confirmed in the
release review.

### The rule for counts (second stage)

`fingerprint/disclosure.py::stored_count(count, total, policy)`, with
`m = count_minimum(policy)` (the larger of `min_category_support` and `rare_cell_min`):

1. a count below `m` is stored as none (0);
2. a count whose complement in its total is below `m` is stored as the total;
3. any other count is the nearest multiple of `m`, halves up (`floor(c / m + 1/2)`), kept
   between `m` and the largest multiple of `m` that leaves at least `m` to the total;
4. the table's row count is treated as known and stored as it is.

Rule 3 of the protocol (no two stored numbers differ by, add up to or divide into a withheld
count): every stored count other than the row count is 0 or a multiple of `m` at least `m`
from 0 and from the total. Two of them therefore differ by, and add up to, 0 or at least `m`;
a share is such a count over the row count, so with the row count it gives back the multiple
and nothing finer. The rounding is a fixed function of the count (halves up, never "to even",
which would make the stored multiple depend on the parity of the count), so the only thing a
stored value says about the count is the interval of width `m` it lies in.

A partition (the labels of a column, the cells of a table) is rounded as a whole
(`stored_partition`): parts below `m` are none; the kept parts share the total in proportion to
their counts, so the withheld rows are counted in them; each share is made a multiple of `m`
by the largest-remainder rule, at least `m`; the total's remainder modulo `m` goes to the
largest part, so the parts add up to the total. The test
`test_stored_partition_adds_up_and_hides_the_withheld_parts` checks that a partition with 3
withheld rows stores the same parts as one in which those rows hold the largest-but-one label.
Under `research` (`m = 1`) every count is returned unchanged, bit for bit.

**The stated limit, widened to a partition's balance (accepted: every measured difference is
one step of `m` in a stored count of at least `m`).** In the differential test on 0.3.2 this
kind of difference, a stored count alone moving one step, is 19 cases in 8 places. A
partition keeps its sum, so where fewer than `m` rows move one part
across a band edge, one other part moves one step of `m` the other way, also a part that no
changed row belongs to. Measured (label column of 300 rows, labels a/b/c/d drawn .4/.3/.2/.1,
`m - 1` cells of the most common label empty against the table as drawn): `standard`, table
seed 13, a 107 / 116 rows stored 110 / 120 and b 74 / 74 rows stored 80 / 70; seed 14, a 111 /
120 stored 110 / 120 and b 91 / 91 stored 100 / 90. Every differing stored number is one step
of `m`; two parts differ, and b's rows are the same on both sides. (Under `strict`, `m - 1` =
19 rows, 5 of 6 seeds move one other part so.)

**Empty cells below the minimum are left out, not invented.** A column with fewer than `m`
empty cells keeps them empty, and nothing counts them. Every step that judges rows (the
structure, keys, sums, orderings, dependencies, entity groups, suggested rules, the
marginals) judges the rows that have a value, as before; what changes is what is stored and
modelled of the empty ones: the share of empty cells and the missing rate go through
`stored_share` (none), so the column is not nullable and gets no missingness indicator; no
missing-value or co-missing target is built for it (a missing rate target is built for every
column, with the value none); nullability rules are not screened on it; the selection
diagnostics hold the stored count of filled rows (the row count). Only where every row needs a
value, in the encoder, is the cell given one: an independent N(0, 1) latent score, which the
encoder gives every empty cell and which is a draw of the column's fitted marginal. That is a
statistic over all rows that moves with any row. A column with fewer than `m` values is
fitted as empty.

A first version filled such cells with values drawn from the column before anything was
profiled (`4471fe3`). The release review's table (6,000 fabricated rows with a unique
key, `total = a + b`, `start <= end` and `zip -> city`, 3 empty cells in each of `id`, `b`,
`end`, `city`) showed what that did: the drawn values broke the sum on 3 rows (stored as 3
violations, a soft rule of confidence 0.98 and a "stray" tolerance with a note "0.05% of 6000
source rows break the sum"), put 1 row out of order (a signed ordering transform, which also
changes what is generated) and duplicated keys (key confidence 0.9975). The file then gave
back the 3. Leaving the cells out does not.

**Rows that break a relationship below the minimum are none.** The shared tolerance rule
(`profiling/tolerance.py::judge`) reads the policy's count minimum of the running fit
(`tolerance.MINIMUM`, set by `Profiler.fit`): fewer exceptions than `m` make the relationship
exact, with no exception. Every stored number that followed the raw count now follows the
verdict: the violations of a sum, the exceptions, tolerance tier and consistent keys of an
entity group, the violation rate and `signed` flag of an ordering transform and its clamped
rows, the exceptions of a computed column, and the notes that state a share of source rows. A
suggested rule with fewer than `m` violations is stored with none; its chance probability and
confidence are computed at `m - 1` violations, the largest count that "none" stands for, so
that whether it is suggested, and what is stored of it, are the same for every count below
`m`; the soft limit of the search is at least `m - 1`. A column whose other values together
hold fewer than `m` rows is a constant (its most frequent value). Generation follows: a stray
share below `m` rows is not reproduced.

**The inconsistent keys of an entity group are a count of keys.** A key is inconsistent when
more of its rows hold another value than its usual one than its released allowance
(`max(1, 0.5%)` of its rows). Under `m > 1` the number of such keys is a count: the share of
consistent keys is formed, stored and decided from `stored_count(inconsistent keys, kept
keys)`, so fewer than `m` inconsistent keys are none, whatever the number of keys. One key
with `2m` stray rows, or 8 firms of 150 that share a switchboard, store a share of 1.0. **The cost, measured** with
`benchmarks/tools/entity_keys_probe.py` (12,000 fabricated rows, firm -> phone, about 3% of
the rows of each leaky firm off, fit and generation through the public API): a detected
group needs 30 kept keys, so a table with few keys can hold a leak in a large part of them
that still reads as isolated dirt. Under `strict`, with 32 firms, a leak in 19 firms (211 of
12,000 rows) is accepted as an entity group with "isolated" exceptions and a stored share of
1.0, and a leak in 20 firms is refused; under `standard`, 9 leaky firms of 32 (99 rows) are
accepted and 10 refused; `research` refuses from 9 on, as released. With 40 firms the edges
are the same. Requiring `2m` kept keys of a detected group would remove this under `strict`,
at the price of every clean group of 30 to 39 keys; that was not taken. A declared group is
taken as stated, as before.

The tests (`tests/statistical/test_small_counts.py`) compare the fit with `k` plants against
the fit with none for `k` = 1, 3 and `m - 1`, both policies, on the review table and on a
table of empty cells in a numeric, a categorical, a date and a boolean column, and check that
at `k = m` the rule switches on. On the review table, outside the quality record, what still
differs is a statistic over all rows: permutation rates of the rules and transforms, rank
correlations and KS distances, the attenuation and mutual information of the conditional
encoding, the order of the city labels by count, the chain's leaf count and work estimate, the
sums search's share of repeated values, and the number of least-squares problems the sums
search solved (7 against 8 at `k = 9`: a count of solver calls, not of rows, listed because it
differs). The data quality record still reads the source frame as it was read (ADR-0027); it
is being fixed separately for the same pattern.

### The stored counts (protocol 0.4-F2, part B)

Every field of the manifest schema and every array kind that holds a count, a share, a rate,
a fraction or a total, with the rule that now applies and the test that checks it. "Stated"
means the number is a statistic over at least the minimum of rows that moves with any row;
it gives back no count below the minimum on its own, and is named so that it can be checked.

| stored number | what it counts | written by | rule | test |
|---|---|---|---|---|
| `dataset.source_records` | rows of the table | `profiler.py` | 4: as it is (treated as known) | unchanged |
| `dataset.source_columns` | columns | `profiler.py` | not a count of rows | - |
| `columns[].null_fraction` | empty cells | `profiling/structural.py`, `structure.py`, `sums.py`, `coordinates.py`, `reference.py`; stored through `stored_share` in `profiler.py` | 1 (left out: none below `m`), 2, 3 | `test_fewer_empty_cells_than_the_minimum_are_fitted_as_none`, `test_shares_of_empty_cells_are_multiples_of_the_minimum` |
| `columns[].nullable` | whether a column holds empty cells | as above | follows rule 1 | as above |
| `columns[].n_unique` (up to 20 values) | distinct values | `profiler.py::stored_distinct` | values held by at least the minimum, plus the rarer ones as a stored count | `test_a_plant_below_the_minimum_changes_no_stored_count` (`label`, `value`) |
| `columns[].n_unique` (more than 20) | distinct values | `profiler.py::stored_distinct`, then `_coarse_n_unique` | stored count over rank-only values, then two significant digits | plant tests |
| `columns[].notes` on merged or pooled values | labels or values merged, and their rows | `profiler.py::merged_values_note` | no note below the minimum; counts as stored counts | plant tests (notes) |
| identifier evidence "no repeated value in N rows" | non-empty rows | `profiling/structural.py::_integer_id_evidence` | stored count against the row count | read in code |
| categorical and boolean marginal `probs` | rows per label | `profiling/univariate.py::fit_categorical`, `_boolean_marginal` | partition of the column's rows; a pool below the minimum has no `__other__` | `test_stored_partition_adds_up_and_hides_the_withheld_parts`, `test_categorical_pools_rare_labels`, plant tests `label`, `flag` |
| numeric marginals (quantiles, atoms, summaries) | values | `models/marginals.py` | stated (each quantile and atom describes at least `min_category_support` rows, as before) | existing marginal tests |
| `model.missingness.*.params.rate` | empty cells | `models/encoding.py::MixedEncoder.fit` | as `null_fraction` | `test_shares_of_empty_cells_are_multiples_of_the_minimum` |
| conditional tables (`cpt`) | shares of a parent level's rows | `profiling/conditional.py::fit_cpt` | stage 1 rule; shares of kept cells, not multiples | `test_remainders_below_minimum.py`; consistency with rounded marginals not done |
| `mutual_information`, `attenuation` of an encoding | association over all rows | `profiling/conditional.py`, `models/encoding.py` | stated | - |
| chain leaves (`cell_prob`, `rest`) | shares of a leaf's rows | `models/chain.py::_fit_dists` | stage 1 rule; shares of at least `cell_min` rows | `test_remainders_below_minimum.py`; consistency not done |
| forest `leaf_coverage` | share of a leaf's rows | `models/forest.py` | stated (leaves of at least `leaf_min` rows) | - |
| `disclosure_diagnostics.pooled_categories` | pooled labels | `profiler.py` | stored count against the column's rows | plant test `label`; guide example |
| `smallest_stored_support`, `max_quantiles_per_row` | policy constants | `profiler.py` | not counts of rows | - |
| suggested rules: `support`, `violations`, `evidence.violation_rate`, `soft`, `log10_p_*`, `confidence` | rows checked, rows breaking the rule | `profiling/constraints.py::suggest_constraints` | stored counts; the chance probability and the confidence are computed again from them; which rules are suggested is still decided on the exact counts | plant test `ordering`, `test_every_expression_type_checks_and_holds` |
| suggested rules: `evidence.mapping_size`, `null_violation_rate` | distinct determinants; a permutation rate | `profiling/constraints.py` | not done: see below | - |
| target `univariate.frequencies` | rows per label | `validation/metrics/univariate.py::Frequencies` | partition of the column's rows | `test_targets.py`, plant test `label` |
| target `univariate.missing_rate` | empty cells | `validation/metrics/univariate.py::MissingRate` | stored share (none for 1 to `m - 1` cells, as before) | `test_targets.py` |
| target `missingness.co_missing` | rows empty in one or both columns | `validation/metrics/missingness.py` | stored shares | `test_metrics.py` |
| target `bivariate.contingency` | rows per pair of labels, suppressed mass | `validation/metrics/bivariate.py::Contingency` | partition of the pair's rows, the suppressed mass a part of it | `test_contingency_target_stores_no_remainder_below_the_minimum` |
| association and quantile targets | all rows | `validation/metrics/*` | stated | - |
| target `temporal` transitions (`weights`) | transitions per state | `validation/metrics/temporal.py` | cells below the minimum zeroed (as before); weights not rounded | not done: see below |
| diagnostics `marginal_selection` (`n`, `n_train`, `n_holdout`, `distinct_*`) | values of a column | `profiler.py::stored_diagnostic_counts` | stored counts against the row count | `test_fewer_empty_cells_than_the_minimum_are_fitted_as_none` |
| diagnostics `associations`, `joint` | statistics and sizes | `profiler.py`, `models/chain.py` | stated; the number of latent columns follows rule 1 for empty cells | as above |
| diagnostics `coordinates` (`trimmed_rows`, `smallest_cell`) | rows trimmed from cells, the smallest cell | `profiling/coordinates.py::fit_cells` | not done: see below | - |
| e-mail domain pool (`pool.weight`, `pool.count`) | addresses on other domains | `profiling/shapes.py` | no pool below the minimum | read in code |
| event marks (`marginal`, transition matrix) | events per label, transitions | `temporal/events.py` | partition of the events; stage 1 rule for transitions | `test_transition_remainder_below_the_minimum_leaves_no_trace` |
| `temporal` panel section | periods, entities | `temporal/panel*.py` | stored counts against the entities, the observed cells or the table's rows; shares as stored counts over stored totals; `n_entities` stated as known; fixed (panel stage) | `test_panel_rows.py` |
| event calendar (events per hour and per weekday) | events | `temporal/events.py::fit_calendar` | stored partition; fixed (panel stage) | read |
| `diagnostics/quality.json` | rows and cells per finding | `src/ectype/quality/` | fixed separately, not on this branch | to be checked again after `main` is merged |

### Decisions from data (protocol 0.4-F3, part B)

Measured with two-line plants on fabricated tables (4,999 rows unless said, `standard`,
the plants are the tests of `test_presence_decides_nothing.py`); "before" is the engine
of stage 2, "rank" means the stored number is a function of ranks, "magnitude" that it was a
function of values.

| place | decision or stored number | one row before | rule after | test |
|---|---|---|---|---|
| `models/marginals.py::EmpiricalMarginal._fit_grid` | hard lower/upper bound, tails | one row at 90 dropped the bound 89 and stored a tail (168 of 20,000 generated above) | bound hard unless `m` rows beyond (third form) | `test_rows_one_above_the_maximum_leave_no_trace`, `..._below_zero_...` |
| `models/marginals.py::natural_bounds`, `is_bounded`, `_beta_support` | sign and unit-interval bounds, beta candidate | one row at 1.5 in a share column changed beta to empirical | third form | plant `above one` |
| `profiling/univariate.py::fit_marginal` | family choice, parametric fits, scores | one row at 1e6 changed normal to empirical (and lognormal to mixed for a negative row) | parametric fits and all scores on `rank_only` values (fourth form) | plants `negative`; `test_the_most_extreme_values_count_by_rank_only` |
| `models/marginals.py::SummaryMarginal` | location, scale, log scale | one row at 1e6 on 60 rows: loc 50.77 -> 4.08, log scale | `rank_only` values, scale corrected | `test_the_most_extreme_values_count_by_rank_only[n=60]` |
| `profiling/structural.py` | whole numbers (type), decimals, near-constant | one 7.5 made a whole-number column continuous; one 12.34 made 1 decimal 2 | third form | plants `not whole`, `two decimals` |
| `models/marginals.py::detect_granularity` | decimal lattice of the mixed model | one row with more decimals set the lattice | third form | plant `two decimals` |
| `profiling/intraday.py::_step` | step of the time of day, level shares | one 13:37 among midnights: step one minute, level share 0.9998 | third form | plant `a time of day`; `test_rows_off_the_step_give_the_finer_step_from_the_minimum` |
| `profiling/coordinates.py::fit_cells` | the box of the cells | one far point set the box ([40, 50, -4, 3]) | far points take another point's place (third and fourth forms) | measured; the box's stated residual |
| `validation/metrics/univariate.py::Tail` | 1% and 99% quantiles | 9 rows at 90 stored `q_hi = 90` | `extreme_level` | `test_rows_one_above_the_maximum_leave_no_trace` |
| `validation/metrics/univariate.py::Granularity` | atom shares | exact shares | stored counts | plant tests |
| targets of magnitude (`mean_std`, `wasserstein`, `pearson`, `correlation_ratio`), association diagnostics | moments | one row at 1e6 moved them | computed on `rank_only` values; a candidate is measured at the reference's level (below) | `test_the_most_extreme_values_count_by_rank_only`, `test_rank_only_candidate.py` |
| encoder latent scores (`MixedEncoder`) | the joint model's input | the probability-integral transform of 1e6 and of the largest other value differ | `rank_only` values | as above |
| sums search fallback shares | mean share of each part | one extreme share | `rank_only` shares | `test_sums.py` (unchanged results) |
| `columns[].n_unique` | distinct values | one rare value +1 | stored count over `rank_only` values | plant tests |
| clipped `min_value`, `max_value`, quantile grids | order statistics with `m` rows beyond | move by up to `k` order statistics | rank (stated residual) | - |
| chain, Gaussian and other copulas | parameters on latent scores | rank | rank | - |

**What the structure detectors store from sizes** (the fourth form is applied to what is
computed from magnitudes, not to detection; this is the list the inventory owes):

| detector | stored from sizes | rank or size | under the fourth form |
|---|---|---|---|
| sums (`profiling/sums.py`) | fallback shares of the parts | size (bounded shares) | yes: mean of `rank_only` shares |
| sums | tolerance | the columns' rounding units, not data extremes | n/a |
| ordering transforms (`structure.py`) | the gap's latent | the gap's marginal, fitted like any column | yes (marginal rules) |
| bound rules (`constraints.py::_bound`) | the limit | a fixed list of round numbers, chosen by counts | n/a |
| functional columns (`functional.py`), lookups | values per key | values held by at least the support | n/a |
| functional columns, steps | breakpoints: the roundest number in the gap between two segments | size: the gap ends at a segment's most extreme value | not applied (read in code, not measured) |
| ratios (`ratios.py`) | medians of part over base | rank | n/a |
| chain local lines (`chain.py::_local_lines`) | slopes on latent scores | latent scores, which are `rank_only` | yes, through the encoder |
| identifiers and reference keys (ADR-0013, ADR-0019) | the start of a fresh sequence: the largest source key rounded up to two significant digits | size: the largest key | not applied (generated keys must lie above every source key); open (see "Open places") |
| panel levels, shrinkage, window (`temporal/panel*.py`) | entity levels (means of an entity's rows), the window's first and last period | size | the window: from the period of the `m`-th earliest row to that of the `m`-th latest (third form over rows); the `m - 1` most extreme cells by rank (fourth form); an entity with `m` rows contributes its own level, one with fewer none of its own; fixed (panel stage); exact tests |

Joint models on the pair table of the first finding, pair rows per 500,000 (5 seeds), `k` = 0,
1, 4, 5, 9, 10 under `standard` and 0, 1, 9, 10, 19, 20 under `strict`, before and after the
rows of a dropped cell are encoded as rows of the kept cells (`MixedEncoder.encode(policy=)`):

| joint model | before (standard / strict) | after (standard / strict) |
|---|---|---|
| chain copula | 0 ×5, 1,011 / 0 ×5, 2,048 | unchanged |
| Gaussian copula | 18 ×5, 1,022 / 18 ×5, 2,035 | unchanged |
| forest copula | 19, 26, 16, 30, 25, 1,034 / at `k = 9` 33 against 11 | 19 ×5, 1,034 / 11 ×5, 1,895 |
| mixture copula | 13 ×5, 1,106 / 13, 13, 13, 13, 26, 2,196 | 13 ×5, 1,106 / 13 ×5, 2,196 |
| vine copula | 7 ×5, 1,029 / 7, 7, 7, 7, 8, 2,039 | unchanged |

(The forest's "before" is after its latent scores were made `rank_only`; with stage 2 alone
it gave 16 at `k = 0` and 53 at `k = 4` under `standard`.) The test covers all five models
under both policies.

Not reached by this search, and listed for the differential test of part A: pseudonym
stand-ins and their sizes, reference keys, identifier formats beyond the one plant tried (no
change), entity tables, functional columns, ratios (their fits use medians, a rank
statistic), relational fits, and the quality record (pending the merge of `main`). Panel
levels and lifetimes and the event models are now reached (the panel stage, below).

### Not done in ADR-0031

Each line says what a reader could get back today, and where the work belongs.

- **The quality record** (`diagnostics/quality.json`, ADR-0027). On the fabricated table with 3
  empty cells per column its findings read "`b` is empty on fewer than 10 of 10,000 rows" and
  change the points and pillar scores: they say that some cells are empty. Not measured again
  on 0.3.2; the record's eight checks that one or two rows can turn are listed under "Open
  places".
- **The panel section** (`temporal/panel.py`, `panel_parts.py`, `events.py`, `regular.py`,
  `validation/panel.py`): fixed in the panel stage (section "The panel stage", below);
  every item of its inventory is fixed, `n_entities` stated as known (its decision 1).
- **Temporal suggestions** (not the panel stage), on default fits too: `temporal/suggest.py`
  stores temporal suggestions with entity counts (`coarse`) and reasons that quote counts of
  keys, whenever a table looks like a panel or series.
- **The level that counts entities**: `temporal/_counting.py` keeps it, internal, for the
  release that introduces it as a level the user chooses (ADR-0029), with the panel stage's
  inventory column "entities counted".
- **Rows that break an entity group, a sum or an ordering beyond the suggestions.** Entity
  tables (ADR-0013) store shares of kept levels among rows without an entry, exactly; sums and
  orderings store tolerances and shares of the rows that follow them. A planted row that
  breaks a sum moves these shares by one row. Not shown here to give back a count below the
  minimum; belongs with the support layer of ADR-0029, which counts units across overlapping
  entries. A sum's `fallback` weights (the mean shares of its parts, fitted on the rows the
  sum holds on, with the rows that are none left out under a minimum above 1) are a mean
  share over at least the minimum of rows: against a control with ordinary values in the
  planted rows they move by about `k / n` (at most 0.0009 on the fabricated tables of 1,000
  rows, `k` up to `m - 1`), so the plant-control comparison of sums leaves the field out.
- **Consistency of conditional tables and chain leaf shares with rounded marginals.** Their
  shares are of kept cells (stage 1), with the dropped rows given to the kept cells by a
  seeded draw in proportion to their counts (`395b5de`, which replaced stage 1's scaling),
  but they are not rounded to multiples of the minimum, so a reader who combines them with the rounded
  marginals can narrow a level's suppressed rows down to the marginal's rounding (half the
  minimum either way). **Not yet closed in this release** (as the changelog's "Outside the
  rule, by design" says):
  the stored counts of the marginals are multiples of the minimum, but the joint model's shares
  let a count of at least the minimum be read back to a row or a few. Measured on a fabricated
  label column of 1,220 rows: 613 / 337 / 231 / 39 rows read back as 613.6 / 337.2 / 231.1 /
  39.02 from the chain copula's `jointcell_prob`, where the marginal stores 40 for the last.
  A controlled rounding of all stored tables together would close it; not designed here.
- **Evidence of suggested rules**: `mapping_size` of a functional dependency (distinct
  determinants, exact) and the permutation rates.
- **`n_unique` of columns with more than 20 values** is a stored count over rank-only values
  and then rounded to two significant digits, as before: a value held by at least the minimum
  more or less can move it across a rounding step.
- **Coordinates diagnostics**: `trimmed_rows` is the exact number of rows trimmed from the
  cells' densities (one more for each isolated point) and `smallest_cell` an exact size.
- **Pseudonym notes**: fixed (`7a427c8`): no stand-in pool and no note below the minimum; from
  it on the share is a stored count.

### Presence and magnitude (third stage, protocol 0.4-F3)

**The third form: fewer rows than the minimum that have a property are none.** Helpers in
`fingerprint/disclosure.py`: `few(count, policy)` and `holds_on_all_but_few(broken, policy)`
(without a policy, or under `research`, only 0 is few: the test as it was), and
`extreme_level(level, n, policy)` (a quantile level moved inwards until at least `m` of `n`
rows lie at or beyond it). Applied where the fit decides from data:

- the marginal's bounds (`models/marginals.py`: the empirical grid's zero, minimum and maximum
  bounds, `natural_bounds`, `is_bounded`, the beta support): a bound is hard unless at least
  `m` rows lie beyond it, so the rows beyond are not generated;
- the column's type and shape (`profiling/structural.py`): whole numbers, the number of
  decimals; the mixed marginal's decimal lattice (`detect_granularity`); a column whose other
  values hold fewer than `m` rows is a constant;
- the time-of-day step (`profiling/intraday.py::_step`): one 13:37 among midnight timestamps
  had made the step one minute and stored a level share of 0.9998 (1 row of 4,999);
- the stored quantiles of the tail target (`Tail.measure`) at `extreme_level`, over the stored
  count of filled rows; the granularity target's shares as stored counts;
- the box of a coordinate pair (`profiling/coordinates.py::_without_far_points`): it was the
  range of the points rounded outward, so one far point set it ([48.6, 49.1, 2.0, 2.7] became
  [40, 50, -4, 3] for one point at 40.0, -3.7, roughly where that point is); points beyond the
  order statistics that keep `m` points at or beyond them now take the place of another point.

**The fourth form: the `m - 1` most extreme values count by rank only.**
`disclosure.rank_only(values, policy)` brings the `m - 1` lowest values up to the `m`-th lowest
and the `m - 1` highest down to the `m`-th highest (fewer than `2 m - 1` values: all to the
middle one). It is applied to what is computed from magnitudes, not to what is detected:

- marginal families fitted on magnitudes (normal, lognormal, gamma, beta, uniform, Poisson,
  negative binomial) are fitted on `rank_only` values, and every candidate, the quantile and
  count models included, is scored on `rank_only` held-out values, so the family choice is the
  same wherever beyond the `m`-th value the extremes lie; the models built from ranks and
  counts (`empirical` grids, `mixed` atoms, `discrete_empirical` supports) see the values;
- the summary marginal of a small table: location and scale of `rank_only` values, the scale
  corrected for the winsorisation (the normal factor `(1 - 2p) - 2 c phi(c) + 2 p c^2`, `p =
  (m - 1) / n`): on the 60-row table it stores 8.96 where the values have 9.05 (uncorrected:
  6.58), and with the row at 1,000,000 a location of 51.5 and a scale of 10.0 on the linear
  scale;
- the encoder's latent scores, the targets and the association diagnostics are computed on
  `rank_only` values of every numeric and date-time column (`profiler.rank_only_frame`); the
  sums search's fallback shares on `rank_only` shares; `n_unique` on `rank_only` values.

**The candidate side of the targets** (review items 10, 13 and 1). A target's reference is
computed on `rank_only` values, so validation, the calibration objective and joint auto
selection must measure a candidate the same way. They measured it raw. On review item 13's
table (`total = qty * price`, 2,500 rows) the parent's own generated samples of 4,000 rows
passed `mean_std:total` 15 times in 40 with the test's Gaussian copula and 18 times with the
default model, while the source's own resamples passed 39 times. The
calibration of item 10 could not converge on `mean_std:end` (its objective went from 1.105 to
0.067 and stopped there; the base engine went from 1.147 to 0). Now one helper,
`disclosure.rank_only_frame(df, columns, per_side)`, measures both sides:

- the fit measures every reference on it with `per_side = m - 1`
  (`build_targets(rank_only=m - 1)`, which is `rank_only` of every numeric and date-time
  column);
- validation (`targets.evaluate_target`, `validator.evaluate_one`) and the calibration
  objective (`calibrator._measure_targets`) measure a candidate of `N` rows on it at the
  reference's level. On each side the `round((m - 1) * N / n)` most extreme values count by
  rank, where `n` is the row count the reference was computed on (`targets.measured_as_reference`).
  With `N = n` this is exactly `rank_only` of the candidate. Joint auto selection and the
  scenarios' collateral check go through `evaluate_target`.

A target says how its reference was measured. `params["rank_only"]` holds the number brought
in on each side, and `params["n"]` the rows. The validator reads both from the target and never
from the caller's policy, so a file validates the same way whatever the caller's settings. The
parameter is written only when it is above 0 and only on a target of the fourth form. Files
written before 0.3.2, `research` fits and targets that `scenarios.retarget` rebuilds on a
generated sample carry none and are measured raw, as before. So is the holdout section, whose
reference is re-measured raw on the holdout rows. The report says once per section which
targets were measured with values brought in by rank, and how many on each side.

The targets of the fourth form, those whose distance moves when a candidate's far values
replace their tail control (`Metric.rank_only`): `univariate.mean_std`,
`univariate.wasserstein` (its outermost stored quantiles lie among the values brought in),
`bivariate.pearson` and `bivariate.correlation_ratio`. The test walks the registry
(`tests/unit/test_rank_only_candidate.py`): every stored target of every registered metric
gives the same distance, bit for bit, for a candidate with 27 far rows on each extreme side and
for its tail control (1,200 rows against a reference of 400), so a target of magnitude added
later without the candidate side fails it. There is one named exception, the tail target. Its
levels keep at least `m` source rows beyond them, so its reference is the same on raw and
rank-only values, and a candidate's tail is measured as it is.

What it costs: the magnitude targets no longer see how far the candidate's most extreme values
lie beyond that level, because the file does not know it for the source either. The tail
targets at levels with at least `m` rows still do.

Measured (tests of the commit):

| | before | after |
|---|---|---|
| item 13's table: source resamples / parent's samples (Gaussian copula, default model) passing `mean_std:total`, of 40 | 39 / 15, 18 | 40 / 30, 30 |
| Student t (3 degrees of freedom) source, `n = 600`: generated over reference standard deviation at `N = n`, `3 n`, `n / 3` (mean of 20) | 1.169, 1.194, 1.149 | 0.988, 0.992, 0.979 |
| the same: `mean_std` passing, of 20 | 7, 2, 7 | 18, 20, 13 |

The 10 of 40 that item 13's samples still miss come from the model, not from the measure. In
the source, qty and price correlate at -0.038 by chance, and the models give -0.004. With the
two independent, the rank-only standard deviation of the total is 64.8 (64.85 over 200 shuffles
of the source), where the source's is 62.3.

The calibrator adjusts a column computed by a `difference` transform through the hidden gap
(`adjust_delta_affine`). That step solves the raw moments of the base and the gap. For a target
measured by rank, its aim is now moved into those moments: the column's raw mean and standard
deviation, moved by what the measured ones must move (`calibrator._raw_aim`). Solving the raw
moments for the rank-only aim itself fell short of it by the difference between the two
measures at every step. On item 10's table the objective went from 1.139 to 0.094 without this
and to 0.0077 with it. The step is taken only for a target that carries `rank_only`, so the
calibration of a file without it is unchanged.

Readers before 0.3.2 ignore the parameter. The released 0.2.0 loads, inspects, generates and
validates a 0.3.2 `standard` file without an error, and measures the candidate raw against the
rank-only references. On a fabricated table (400 rows, 1,200 generated rows), 17 of the 18
targets measured by rank give another distance with 0.2.0 (and two more whose metric itself
changed in this release: label frequencies and granularity). The largest difference is 0.020
(`mean_std` of a count column: 0.053 against 0.033), and no target's verdict changes.
Validation reports of 0.3.2 files are to be read with 0.3.2 or later.

Structure (keys, sums, orderings, dependencies, entity groups) is detected on the values as
they are: those are exact relations, and bringing one column's extremes in would break them on
the extreme rows. Rank-based statistics already met the rule: quantile grids (their levels keep
`m` rows beyond), normal scores, the chain and the copulas on latent scores, the clipped
minimum and maximum.

The test of the fourth form (`test_the_most_extreme_values_count_by_rank_only`): `k` = 1 and 9
rows at 1e6, -1e6, 1e12 and one step beyond the range give the same file, path by path, as the
same rows set to the most extreme value the other rows hold on that side, on 60 and 4,999
rows, apart from the quality record. Two ways tried first and measured: moving the rows beyond
a bound onto the nearest value inside it made a spike there (9 ages at 89 chose a mixed model
with an atom at 89), and dropping them changed the number of rows and flipped the family at
`k = 5`; giving them values of other rows was used for the marginal until the fourth form,
which subsumes it, replaced it.

**Step functions and fresh keys.** A step function's breakpoint is cut in the gap between the
`m`-th largest base value of the lower segment and the `m`-th smallest of the upper one, at the
round number of the largest power of ten in that gap nearest its middle. Before, one row at 58
between segments 0 to 39 and 60 to 99 moved the cut from 40 to 60; now 1 and `m - 1` such rows
leave it at 50, under both policies. The cost is the rule's: where the base values near a
boundary are each held by fewer than `m` rows, the `m - 1` rows of each segment nearest the
boundary are on either side of the cut, and with several boundaries they add up to the
minimum: a month is then not found as a step function of the day number (2.7 rows a day on the
4,000-row fixture of `test_functional.py`, and still at 10 rows a day; found again at 20 rows a
day, 30,000 rows over 1,500 days). Where each boundary value has at least `m` rows the gap is
the one between the two values and nothing changes. Fresh key sequences (reference keys,
digit-string keys, formatted identifiers) start at the smallest power of ten above the largest
source key (1,200 becomes 10,000; with one key of 987,654,321, 990,000,000 becomes
1,000,000,000; `CUST-005100` becomes `CUST-010000`, the source's written form). **Open (see "Open places"):
the number of digits of the largest key is decided by one row** (the largest key is one row's
value, not the row count), and through the width fallback of a formatted identifier (a start that leaves no
room in the digits makes the format random with one more digit, before and after this change)
so is the width of generated identifiers. What a reader learns: the number of digits of the
largest key. Fresh keys never equal a source key.

**The stated residual.** A quantile with at least `m` rows beyond it moves by up to `k` order
statistics when `k` rows cross it: the clipped maximum of `amount` (4,999 rows, about 25 rows
beyond the 99.5% level) is 90.108 without the plant, 90.919 with one row at 1e6 and 96.617
with 9; the coordinate box moves from [48.7, 49.0, 2.1, 2.6] to [48.6, 49.0, 2.0, 2.6] with 9
far points. Under the fourth form the move is the same wherever beyond the level the rows lie,
so a reader of one file learns nothing about them but that the level has `m` rows beyond it;
it is what ordinary rows in the tail do: a property of the design.

**A clip bound at a rounding edge (accepted as the stated residual: the bound is a statistic
of at least `m` rows, and the measured move is one rounding step, the same whichever of those
rows is removed; a bound, not a count).** A stored bound is the policy's clip quantile rounded
to the policy's significant digits; where a rounding edge lies between two neighbouring order
statistics, one row fewer among the at least `m` rows at or below the quantile moves the
stored bound by one rounding step, whichever of those rows it is, so it tells nothing of which
row. Measured on a fabricated identifier column of 2,001 rows (`ticket_number`, increasing
whole numbers from about 1.1262e9): under `strict` `min_value` is 1.126e9 with all rows and
1.127e9 when the row of rank 0, 4, 15 or 19 is removed (rank 21 or 1,000: no move);
`standard` moves the same way at its own edge (1.12621e9 to 1.12622e9 with the edge at its
0.5% quantile).

### Found on generated rows (a differential test, before the judgment run)

A differential test of the release review (fabricated tables of 797 rows, `k = 1` and `9`, ten
controls, 100,000 generated rows; reproduced here on fabricated tables of our own) found
properties of a few planted rows that generation reproduced, and a crash. Each cause, its fix
and its commit; tests first in each case.

- **A pair target existed or not by a few rows** (`69d1b8d`). `fingerprint/targets.py` left out
  of the pair targets and of the association diagnostics (which named it) every column with a
  level held by 1 to `m - 1` rows. On 5,000 rows: 13 calibration and 9 sealed targets without
  the planted rows, 12 and 6 with 1 to 9 of them. Now a few rows are none for the pair
  metrics: a label pool below the minimum has no code and its rows are left out of the pair
  statistics (as of the frequencies: leaving them out keeps every kept label's statistic as the
  stored categories describe it; giving them to kept labels would move those); a boolean level
  below the minimum makes the column the constant it is stored as; a rare code beyond the
  others enters by rank (targets are built on rank-only values). The guard is gone. Test:
  `tests/statistical/test_rare_level_pairs.py` (the same set of targets and association pairs
  for 0, 1 and `m - 1` planted rows).
- **A hard bound decided by ties** (`76463ca`, refined in `d93c583`). The stored minimum and
  maximum are clip bounds, with the minimum of rows beyond them by rank; stage 3 made such a
  bound hard (no tail) when fewer than the minimum lay strictly beyond it. With ties at the
  bound the count beyond sits at the minimum by construction: 9 rows beyond a date column's
  bound, and one planted row the day after the last day made 10 (a tail: 0.35% of generated
  rows after the last day). Now, by kind of bound: a **declared** bound (an override) is hard
  while fewer than the minimum lie beyond it; a **clip** bound is hard when fewer than the
  minimum lie beyond it and at least the minimum hold it (a heap at the edge, such as ages
  capped at 90). Research keeps "no row beyond". `models/marginals.py::bound_holds`.
- **The step of a column decided by a share** (`dd2b4ea`). `detect_granularity` allowed
  `min(m - 1, 1% of the rows)` off the step; on 797 rows 1% is 7, and 9 rows of 7 in a column of
  multiples of 5 removed the step (457 of 20,000 generated rows off it). The allowance is now
  `m - 1`.
- **Shares above 1** (`e22e1c9`). A column whose natural support is `[0, 1]` had lognormal and
  gamma among its candidates, which have no upper bound; with 9 rows at 1.5 the rank-only
  values reached the none table's own top, gamma passed and generated shares above 1. Such a
  column's candidates now leave them out. `tests/unit/test_natural_bounds.py` holds every
  candidate family of six fixtures, under three policies, within `natural_bounds` over 20,001
  quantiles, so a family added later cannot leave it silently.
- **The family decided by the number of filled values** (`6d4d599`). Selection split the
  filled values with a permutation of their number: one empty cell gave a different split and
  flipped the family (gamma against lognormal at -3.751 and -3.754). The permutation is now
  drawn over the column's rows and the empty ones are left out of either side: a column
  without empty cells gets the split it had, and a few empty cells are rows taken out of an
  otherwise identical split, as a control's are. The sizes the selection sets from the number
  of filled values use the stored count of filled rows. The donor values we did not choose
  (a value of another row for each withheld empty cell) would have put values the column does
  not have into the selection, the encoder and the targets.
- **Withheld rows given by a seeded draw** (`395b5de`). `stored_partition` scaled the kept
  counts to the total before rounding them to multiples of the minimum; with a withheld label
  every part was scaled at once, and a part near a multiple crossed it (a city's stored share
  from 90/797 to 80/797 with one planted label; no control goes through the scaling). Now the
  rows the kept parts lack are given to them one by one by a draw in proportion to their
  counts, seeded by the total and the counts (`disclosure.spread_rows`), and the counts are not
  scaled. **Stage 1's point fix of `fit_cpt` (`ff798db`), which scaled a level's kept cells to
  its size, is replaced by the same draw**: one pattern, one rule; the scaling was the same
  pattern as the partition's and moved every kept cell at once.
- **Round-value shares as exact counts** (`f76de62`, `822bfae`). The granularity target stored
  a round-value share exactly once it passed the minimum (16 / 797: 7 round by chance and 9
  planted). Numerator and denominator are now stored counts.
- **Dates no date can hold** (`d28e4e3`, then the padded bounds of the next commit). In every
  released version a few sentinel dates (9999-12-31 for "no end date") on a small table made
  the summary marginal spread half the generated rows over centuries, and with several such
  rows generate returned years beyond 9999 that raised on first use ("year 66120 is out of
  range") or failed in the decode cast. Now **a date or datetime column keeps within its
  stored clip bounds and a pad of stored size on each side** (the pads from the spacing of the
  stored outer quantiles; for the summary marginal of a small table a uniform-tail pad,
  span times `m / (n - 2m)`), and within what its type holds; decode clips to years 1 to 9999
  (and the 64-bit nanosecond range) as a last guard, so a stored fingerprint never makes
  `generate` raise or return a column that cannot be read or written. Fewer than the minimum
  of rows on a far date decide neither pad (the file equals its tail control's). We first cut
  the tails at the clip bounds; on a daily series that piled 11 to 21 days' mass on the
  `m`-th latest day and left the last `m - 1` days empty, a loss the rule does not ask for,
  since a pad made from statistics over at least the minimum of rows tells nothing about a
  row. A point release changes what the rule requires and no more.
- **Ties at the outer quantiles left a pile** (same commit). A grid's tail scale came from its
  outermost segment, which ties make zero, and the mass beyond the outer level was then put
  on one value. The scale is now that of the outermost segment that is not tied, so **only a
  hard bound has no tail, on either side alike** (`test_only_hard_bounds_have_no_tail_...`).

### What selection scores are computed on (`d93c583`)

Every candidate is fitted on the training split and scored on the hold-out, both by rank
only: the split's own `m - 1` most extreme values on each side at the level of its `m`-th,
and the hold-out clipped to that range, so every candidate is scored inside the values it
was fitted on. A stored bound's verdict is the full column's (`BOUND_VERDICT`, set while the
candidates are fitted on the split). Beta's support is closed (a whole number on the
column's edge scored `-inf`). The spike check of ADR-0022 reads the rank-only values the
family was fitted on: rank-only piles the `m - 1` most extreme rows on the `m`-th value, and a
family fitted to it was refused for a point mass the raw values do not have. Tests: the pile
is never read as a point mass (normal columns of 100, 797 and 5,000 rows, both policies, no
edge value skipped); zeros in a spend column are still a point mass; a mass of fewer than the
minimum changes no family. Before (since `15ef37d`) the hold-out was clipped to the full
column's range while grid models on the split took a bound as hard from the split's own
rows: the grid scored `-inf` (golden `unit_price`: empirical -4.26 to `-inf`) and the
observed-shares check of count columns was skipped.

### Types, roles and written forms (`459804b`)

Measured on fabricated columns of 2,000 rows, `k = 1` and `m - 1`, both policies:

| decision | few rows decided it | now |
|---|---|---|
| 0/1 integers, one row at 2 | yes: boolean to discrete | a boolean on the two values |
| True/False text, one "maybe" | yes: boolean to categorical | a boolean on the two values |
| numeric strings, one "abc" | yes: number to excluded text | a number; the few are empty cells |
| numeric strings, one "n/a" | yes: the token stored | the token from the minimum of empty cells on |
| ISO date strings, one non-date or one datetime | yes: date to excluded text | a date; the few are empty cells |
| fixed-width codes, one short; zero-padded digits, one unpadded | yes: code against number | width, digits and zero-led values counted against the minimum |
| a category with one other label; a 21st level; a new label among 30 | no | |
| one 2.5 among whole floats; one 3-decimal value; one negative value | no | |
| one duplicate in unique integer and text identifiers; one plain value among percents | no | |
| date numbers (yyyymmdd), one invalid | **yes: date to discrete** | listed, not fixed |
| fixed-width zip codes, 19 copies of one value (strict) | **yes: identifier to categorical** (the share of distinct values) | listed, not fixed |

A text boolean's labels (0.3.2) are a property of values, and the rule changes them knowingly:
each label is stored as written only when at least `m` rows write that spelling, otherwise as
its token (stripped, lower case) when at least `m` rows write it in any spelling, otherwise as
the engine's own `False` / `True`; the two source spellings are rewritten to the stored labels
before any reader, so a table where neither level holds `m` rows generates `False` / `True`.
Beside the two labels, a stray value of fewer than `m` rows whose token has a meaning in the
engine's boolean table is read as that level ("NO" beside "Yes" / "No" is "No"), and a stray
without one is none for every reader, the numeric coding of the pair statistics included; the
same holds for a 0/1 coded flag, whose stray codes of fewer than `m` rows are none there.

The stand-in tokens of a pseudonym column (0.3.2) were drawn from a stream seeded by a digest
of every source value with its count, so one row of any value drew another tag, numbering and
codes. Under `m > 1` the stream is seeded from the fit seed, the column's name, the row count,
the counts the categorical marginal stores for the column (after pooling) and a digest of the
values held by at least `m` rows (sorted, without counts); the rare levels draw from a stream
of their own, and a token drawn again draws from a stream of its own position. The kept
values' digest is there so that the file alone cannot rebuild the stream: seeded from stored
content only, a holder of the fingerprint could replay it and read a source value off a token
the fit skipped because it equals one (probed: the planted value and two kept values were
recovered from the file). `research` keeps the released stream. Open (see "Open places"): a stand-in
is never a source value, so a drawn stand-in that equals one is drawn again; a value held by
fewer rows than the minimum can so change one stand-in of the column, and the change cannot be
traced back to the value from the fingerprint. The pool of fresh
stand-ins (ADR-0019) is sized, and its note worded, from the stored count of `__other__` in the
stored partition (a multiple of `m`), no longer from the exact pooled rows, which the pool count
gave back to about two rows. The width of numbered tokens follows that pool, and the fallback
digit count of integer stand-ins is sized for the kept levels and the stored count of the
pooled rows, not for every distinct code.

The decimals of a column with more than `DECIMALS_SAMPLE` distinct values (0.3.2) were read
on a systematic pick of the distinct values, which one row written as a new value shifts; the
rows written with more decimals that the pick met could so cross `m` (or, on 0.3.0, be met at
all), and the stored decimals moved between 2 and 4. Under `m > 1` every distinct value is
read; `research` keeps the pick.

A random identifier format (0.3.2) stored a limit of 20 times the filled rows above 50,000 of
them, and its room check and search floor read twice the filled rows, so with the row count
the format gave the number of empty cells back (one empty cell among 60,000 keys: 1,199,980
against 1,200,000). Under `m > 1` they read the stored count of the filled rows. The
local-part forms of e-mail identifiers are kept when their share and their distinct local
parts hold with `m - 1` rows taken away, ordered by the multiple of `m` below their rows, and
weighted by their stored counts.

### The rank residual, measured against its tail control

The fourth form's acceptance is the tail control: `k` rows at a far value give the file, path
by path, of the same rows just beyond the none table's extreme on that side. It holds for the
share column at 1.5 and 1e6, the continuous column at -1e6, the declared bound at -50 and 150,
and sentinel dates, at `k = 1` and `m - 1`, both policies. What it leaves: at `k = m - 1` the
rows uncover the none table's own most extreme values, which rank-only values clip. On 797
rows, x at -1e6, 20,000 generated rows below the none table's minimum: `standard` `k = 9`:
plant 55, tail control 55, none 0; `strict` `k = 19`: 210, 210, 82. The family can change
there too (the share plants: beta to the grid, which no control does). That is the residual
the owner decides on.

### Found on the way, after the differential test

Each case has its cause, its fix and its commit, and in each case the tests came first.

- **The chance rate of a suggested rule read raw values** (`11a05ad`). Nine rows of `amount`
  at -1e6 broke `other < amount` on exactly those rows. The breaks were stored as none, while
  the rule's chance rate came from the raw values (0.15 on 60 rows), so the plant got a
  suggestion its tail control did not. Every chance probability of
  `profiling/constraints.py` now reads the column's rank-only values. These are the shuffles of
  orderings and identities, the spread and band density of a bound, the scale gate of an
  identity, and the value range of the unique family. Violations are still counted on the
  values (identities in exact arithmetic) and enter as stored counts. Nullability and
  dependency rates read null indicators and codes only, and are unchanged. What
  `profiling/structure.py` reads from raw values once a rule is suggested (the Spearman
  correlation, the overlap and the gap's marginal of an applied ordering) is not a chance
  rate. A far row's gap there is among the `m - 1` largest gaps, which enter by rank.
- **A declared cross-table ordering** (review item 8, `ab9fa9a`). The encoder reads a parent's
  values by rank only. A customer among the `m - 1` latest signups is therefore encoded as the
  `m`-th, and its orders are drawn as for that customer: 13 of 3,636 child rows still broke
  `order_day >= parent.signup_day` after the rejection rounds, and generation raised. A
  declared `child_col op parent.col` (`>=`, `>`, `<=`, `<`) is now kept like a confirmed
  ordering. A row still breaking it after the rejection rounds takes the parent's value (one
  step beyond it for a strict inequality), and the number of such rows is in
  `RelationalGenerator.last_diagnostics`, not in any file. **The cost: a child of a parent
  whose value is among the `m - 1` most extreme is generated as for the `m`-th.** On the
  recovery test: the relative count error is 0.0565 / 0.0242 (base engine 0.0545 / 0.0), the
  income-amount Spearman difference 0.0127 (0.0253), and the largest association error 0.055
  (0.0628).
- **Calendar costs** (review items 5 and 6, `910f80d`). Date labels (year, quarter, month,
  fiscal year, season) are calendar functions of a date and exact, as before. A label that
  changes at arbitrary dates is found only through a plain day-number column with a round
  cut, and not from the date alone, also as before. On the derived-columns fixture the cuts
  are 15700, 16070 and 16440 against the boundaries 15706, 16071 and 16436, and the generated
  calendar year disagrees with the date on 0.0072 (Gaussian copula) and 0.0062 (chain copula)
  of the rows (base engine 0.0021 and 0.0023). A step function on a date base is a candidate
  for 0.4.
- **Clamped rows and a gamma refit** (review item 4, `696cf28`). `clamped_rows` of a confirmed
  ordering is now there for every difference transform as a stored count (12 rows: 10). With 12
  of 4,000 rows out of order the gap holds 12 exact zeros. Nine of them fall in the selection's
  training split, where rank-only values bring them up, so gamma passed there, and its refit on
  all rows raised. `fit_marginal` now refuses such a family on all data.
- **A Float32 cap and the mixed slab** (`8ef44b3`). A cap with a heap at it (310 of 5,000 rows
  at 1.1) stays hard: the mixed model's slab is fitted with the column's own bound verdict.
  A Float32 bound is compared in the column's precision (1.10000002 as float64). Before, 12 of
  5,000 generated values were above the cap.
- **Written forms** (`831e3c3`). Fewer missing-value tokens than the minimum store none, and
  those cells are read as empty.
- **Orderings** (review items 2 and 3, `4167648`; the scan, `7896eb0`). An ordering is signed
  only from the minimum of out-of-order rows. The ordering scan reads fewer out-of-order rows
  than the minimum as none. Before, such a pair was recorded in
  `diagnostics.structure.not_selected` with the exact violation rate (at `k = 1`, 3 and 9 and
  not at 0).
- **Copies** (`8452353`). With 1 to `m - 1` differing rows, a computed copy stored its chance
  agreement and kappa from the exact rows (200 rows, one differing: 0.004975 = 199 / 200^2 and
  0.994975), and on 4,000 rows the differing rows' values also decided which column was the
  base. Fewer differing rows than the minimum are now none for every number of the record,
  and two columns whose distinct counts differ by fewer than the minimum are equally fine
  (the table's order decides).

### The owner's decisions (2026-11-28)

1. **Small tables are fitted with a warning, never refused.** Below `2 m` rows (20 under
   `standard`, 40 under `strict`) every numeric and date column is generated as one value: at
   `2 m - 1` rows `rank_only` brings both sides to the middle value, and below `m` rows every
   column is a constant. The fit then warns, and the warning names
   `Profiler(policy="research")` (CLI `--policy research`) as the level that keeps the values
   of tables this small, with a fingerprint that is sensitive. See "Small tables" for what
   happens from `2 m` rows on.
2. **The rank residual is by design.** The acceptance of the fourth form is the tail control.
   At `k = m - 1` the planted rows uncover the none table's own most extreme values, which
   rank-only values clip. On 797 rows, with `x` planted at -1e6, the counts of 20,000 generated
   rows below the none table's minimum are: `standard` at `k = 9`, plant 55, tail control 55,
   none 0; `strict` at `k = 19`, plant 210, tail control 210, none 82. A reader of a file learns
   from it that `m - 1` rows lie at or beyond the `m`-th value, and nothing about how far.
3. **The row count is exact by design**: it is treated as known and stored as it is.
4. **`strict` date coarsening is a known cost of `strict` in 0.3.2.** `strict`
   coarsens day numbers: on the measured table 3.14% of the rows fall on one day, the same as
   at 6ce324d. The decision belongs to 0.4.

Fresh keys start at the next power of ten above the largest source key, so one row decides
their number of digits: an open place of 0.3.2 (see "Open places").

### Small tables

Below `2 m` rows (20 under `standard`, 40 under `strict`) a numeric or date column is generated
as one value, and below `m` rows every column is a constant. The fit warns and names `research`
(owner's decision 1, above). A constant below `m` rows is the empty one: every filled column of
a table of fewer than `m` rows, full and varied as it may be, is fitted as empty, as a nearly
empty column is (`profiler.lone_columns`), so no value of any row is stored or generated, and
a row changed in such a table changes nothing stored
(`tests/statistical/test_small_tables_store_no_row.py`; the release review's decision of
2026-11-30, on the proposal that a constant must not be some row's value). From `m` to
`2 m - 1` rows the one value is the middle value by rank, as decided. From `2 m` rows on, a column is fitted on its `rank_only` values:
at 25 rows under `standard` only 7 values are not brought in by rank, so the spread of a table
that small is uncertain. One table cannot tell the estimator's bias from its noise, so this is
measured over 200 fabricated tables per size, each with a normal column `x` ~ N(100, 15), a
skewed column `s` ~ lognormal(3, 0.6) and a count column `k` ~ Poisson(5). The table gives the
generated (5,000 rows) over source standard deviation: its mean, its 5th and 95th percentiles,
the share of tables within 0.75 to 1.25, and the models chosen (a development script,
not published).

| policy | rows | m | column | tables | mean | p5 | p95 | in 0.75-1.25 | kinds |
|---|---|---|---|---|---|---|---|---|---|
| standard | 20 | 10 | x | 200 | 0.994 | 0.043 | 2.756 | 0.23 | summary 200 |
| standard | 20 | 10 | s | 200 | 8.657 | 0.055 | 5.119 | 0.17 | summary 200 |
| standard | 20 | 10 | k | 200 | 0.401 | 0.000 | 2.867 | 0.00 | summary 180, discrete_empirical 20 |
| standard | 25 | 10 | x | 200 | 1.013 | 0.506 | 1.545 | 0.55 | summary 200 |
| standard | 25 | 10 | s | 200 | 0.781 | 0.339 | 1.215 | 0.46 | summary 200 |
| standard | 25 | 10 | k | 200 | 0.519 | 0.000 | 1.457 | 0.35 | summary 108, discrete_empirical 92 |
| standard | 30 | 10 | x | 200 | 0.989 | 0.670 | 1.344 | 0.72 | summary 200 |
| standard | 30 | 10 | s | 200 | 0.802 | 0.465 | 1.172 | 0.52 | summary 200 |
| standard | 30 | 10 | k | 200 | 0.641 | 0.000 | 1.328 | 0.48 | summary 107, discrete_empirical 93 |
| standard | 39 | 10 | x | 200 | 0.996 | 0.776 | 1.212 | 0.95 | summary 200 |
| standard | 39 | 10 | s | 200 | 0.848 | 0.528 | 1.363 | 0.48 | summary 200 |
| standard | 39 | 10 | k | 200 | 0.711 | 0.209 | 1.151 | 0.48 | discrete_empirical 126, summary 74 |
| standard | 40 | 10 | x | 200 | 1.017 | 0.789 | 1.218 | 0.94 | summary 200 |
| standard | 40 | 10 | s | 200 | 0.822 | 0.513 | 1.326 | 0.54 | summary 200 |
| standard | 40 | 10 | k | 200 | 0.745 | 0.376 | 1.142 | 0.51 | discrete_empirical 122, summary 78 |
| standard | 60 | 10 | x | 200 | 0.997 | 0.850 | 1.127 | 1.00 | summary 200 |
| standard | 60 | 10 | s | 200 | 0.942 | 0.631 | 1.273 | 0.70 | summary 200 |
| standard | 60 | 10 | k | 200 | 0.992 | 0.834 | 1.162 | 0.97 | summary 196, discrete_empirical 4 |
| standard | 100 | 10 | x | 200 | 1.071 | 0.933 | 1.207 | 0.97 | empirical 200 |
| standard | 100 | 10 | s | 200 | 0.966 | 0.687 | 1.221 | 0.88 | empirical 200 |
| standard | 100 | 10 | k | 200 | 0.670 | 0.508 | 0.829 | 0.23 | discrete_empirical 200 |
| strict | 40 | 20 | x | 200 | 1.035 | 0.070 | 2.789 | 0.20 | summary 200 |
| strict | 40 | 20 | s | 200 | 2.751 | 0.038 | 6.313 | 0.17 | summary 200 |
| strict | 40 | 20 | k | 200 | 0.303 | 0.000 | 4.240 | 0.00 | summary 189, discrete_empirical 11 |
| strict | 45 | 20 | x | 200 | 1.024 | 0.448 | 1.734 | 0.47 | summary 200 |
| strict | 45 | 20 | s | 200 | 0.792 | 0.356 | 1.217 | 0.42 | summary 200 |
| strict | 45 | 20 | k | 200 | 0.600 | 0.000 | 1.947 | 0.12 | summary 141, discrete_empirical 59 |
| strict | 60 | 20 | x | 200 | 0.972 | 0.696 | 1.209 | 0.90 | summary 200 |
| strict | 60 | 20 | s | 200 | 0.770 | 0.488 | 1.269 | 0.43 | summary 200 |
| strict | 60 | 20 | k | 200 | 0.567 | 0.000 | 1.205 | 0.47 | summary 104, discrete_empirical 96 |
| strict | 80 | 20 | x | 200 | 1.002 | 0.829 | 1.174 | 0.99 | summary 200 |
| strict | 80 | 20 | s | 200 | 0.857 | 0.575 | 1.314 | 0.53 | summary 200 |
| strict | 80 | 20 | k | 200 | 0.703 | 0.387 | 1.126 | 0.41 | discrete_empirical 144, summary 56 |
| strict | 120 | 20 | x | 200 | 1.008 | 0.908 | 1.110 | 1.00 | summary 200 |
| strict | 120 | 20 | s | 200 | 1.008 | 0.697 | 1.281 | 0.82 | summary 200 |
| strict | 120 | 20 | k | 200 | 1.000 | 0.847 | 1.246 | 0.93 | summary 193, discrete_empirical 7 |
| strict | 200 | 20 | x | 200 | 1.076 | 0.990 | 1.167 | 1.00 | empirical 200 |
| strict | 200 | 20 | s | 200 | 0.967 | 0.790 | 1.147 | 0.97 | empirical 200 |
| strict | 200 | 20 | k | 200 | 0.659 | 0.523 | 0.799 | 0.14 | discrete_empirical 200 |

What it shows:

- **The normal column is unbiased from `2 m` rows on.** Its mean ratio is 0.97 to 1.08 at
  every size and policy, so the single-table band of 0.75 to 1.25 was the wrong test. It is
  restated as the mean over 200 tables within 0.90 to 1.10
  (`tests/statistical/test_small_table_spread.py`). How uncertain one table is, the
  percentiles say: at exactly `2 m` rows two values are left between the brought-in sides, and
  the ratio of one table lies anywhere from 0.04 to 2.8; at `2 m + 5` rows from 0.5 to 1.5
  (`standard`) or 0.45 to 1.7 (`strict`); from `6 m` rows within about 15%.
- **The skewed column is biased low below `6 m` rows**: 0.77 to 0.86 from `2 m + 5` to `4 m`
  rows, then 0.94 to 1.01. Its summary takes the log scale only when the rank-only skew passes
  the 96th percentile of rank-only normal skews. With about 10 values between the brought-in
  sides that test has little power (at 30 rows under `standard` it takes the log scale in 4 of
  40 tables). On the linear scale the normal correction of the spread is too small for a
  lognormal (ratio 0.805 there, against 1.01 on the log scale). At exactly `2 m` rows the
  mean ratio is meaningless (8.7 under `standard`), because single tables reach far out on the
  log scale. Accepted for 0.3.2: from `2 m` to `6 m - 1` rows the fit warns that the spread of
  a numeric column may be understated, most for skewed and count columns, and names
  `Profiler(policy="research")` for tables this small
  (`tests/unit/test_small_table_spread_warning.py`). How a summary chooses its scale on so few
  inner values is an open item for 0.4. A stated cost of it: Poisson(5) on 45 rows under
  `strict` (19 values per side brought in) takes the log scale and generates a standard
  deviation 1.80 times the source's (`test_small_table_marginal_keeps_spread[45-strict]`, a
  strict expected failure; failing since `02accf0`, 1.30 there, before this family).
- **The count column was biased low.** The table above is of the engine before the count
  fix: where the summary is chosen its mean ratio is 0.92 to 0.96 from `2 m + 5` rows on, and
  where the finite support (`discrete_empirical`) is chosen 0.58 to 0.67. The causes were in
  the selection and the joint model, not in the rule; see "Count columns" below.

### Count columns

Acceptance (ruled): from `4 m` rows on, a count column's generated over source standard
deviation is not below the base engine's beyond noise, at `standard` and `strict`, and does not
overshoot where the base engine did not; below `4 m` rows the fit-time warning covers it.
Measured on four kinds of count column beside a normal column (Poisson(5); negative binomial
with 2 successes at 0.25; zero-heavy, 70% zeros and the rest Poisson(4) + 1; even-only, twice a
Poisson(3)), 40 fabricated tables per cell, 5,000 generated rows, default model.

Three causes, each fixed with a test that failed before; `research` is bit for bit unchanged:

1. **The selection's judge** (`4a9ad41`). Candidates are scored on held-out values brought in
   by rank. A count family's 1% and 99% quantiles were compared with the piles that bringing
   in makes at the ends, so it failed the tail check; and a finite support was scored at the
   value its own storage rule merges a held-out value into. Now a candidate's tail quantiles
   are brought to the same range, and a finite support is scored at each held-out value where
   it is once at least `m` held-out values lie off it (fewer are none, third form).
   `tests/unit/test_count_selection_judge.py`.
2. **The chain copula's atoms beyond the `m`-th values** (code in `c685e04`, test in
   `5fadb0e`). The latent scores see the `m - 1` most extreme values on each side at the
   `m`-th (fourth form). The chain copula stores a leaf's share of each atom of a count
   column, so the atoms beyond the `m`-th value held no row and were never generated: a
   Poisson marginal of rate 5.1 on 400 rows was generated on 1 to 10 only (0.889; Gaussian
   copula 0.959). Now the atoms beyond a count column's `m`-th lowest and highest value are
   one atom with it (`MixedEncoder.fitted_atoms`, `encoding.merge_beyond`): the leaves store
   the share of "the `m`-th value or beyond", and the marginal decides where in it a draw lies
   (0.964, on 0 to 15). The stored hard-bound rule (`76463ca`) was the first suspect and is not
   a cause: no count family reads a stored bound, and the truncation is there from `15ef37d`
   on, before that rule.
3. **A finite support's rows are encoded where the support gives them** (`0270980`). A finite
   support stores the values held by at least `m` rows, or group values when none is, and
   gives the rows of other values to the nearest stored one; the encoder put those rows at
   their own values, between its atoms. The chain then never generated the outer values (a
   40-row column: 0.716 of the source's spread), or, with cause 2 fixed, saw one atom and drew
   the column independently of the others (correlation with `x` 0.02 against 0.96). Now such
   rows are encoded at the value the support gives them to: 1.015, correlation 0.88.
   `tests/unit/test_count_tails_in_chain.py`.

Why a few rows decide nothing here: the merged atom's ends are the marginal's distribution at
the column's `m`-th lowest and highest values, which up to `m - 1` rows anywhere beyond them
do not move (a far value and its tail control give the same atoms, tested); the rows the
merged atom counts are those the latent scores already put at the `m`-th value; the encoding
of a finite support follows the support's own storage rule. Causes 2 and 3 change no family
choice. The judge of cause 1 is a new decision of the selection: a held-out value off the
support counts only from `m` of them on, and the tail range is the split's rank-only range,
which a far row does not move. The frozen differential protocol `0.4-F3c` judges both later;
the plants on whole-number columns would see them (`visits_below_sign`,
`rare_discrete_value`, `outside_bound`, and the `age_*` plants where `age` gets a count model).

Generated over source standard deviation, mean ± standard error over the 40 tables: base engine
(`03e8e86`), before the count fix (`2149117`), after cause 1 alone (`4a9ad41`), now (`0270980`);
development scripts, not published.

| policy, rows | column | base | before | cause 1 | now | now against base, in s.e. | models now (of 40) |
|---|---|---|---|---|---|---|---|
| standard, 40 | Poisson | 0.937 ± 0.018 | 0.714 ± 0.043 | 0.714 | 0.933 ± 0.021 | -0.2 | finite support 23, summary 17 |
| standard, 40 | negative binomial | 0.831 ± 0.017 | 0.568 ± 0.049 | 0.568 | 0.843 ± 0.033 | +0.3 | finite support 24, summary 16 |
| standard, 40 | zero-heavy | 0.728 ± 0.002 | 0.532 ± 0.059 | 0.532 | 0.532 ± 0.059 | **-3.3** | summary 29 (0.734), constant 11 |
| standard, 40 | even-only | 0.926 ± 0.010 | 0.857 ± 0.041 | 0.857 | 0.920 ± 0.028 | -0.2 | summary 35, finite support 5 |
| standard, 100 | Poisson | 0.829 ± 0.028 | 0.704 ± 0.016 | 0.733 | 0.839 ± 0.017 | +0.3 | negbinom 20, finite support 13, Poisson 7 |
| standard, 100 | negative binomial | 0.482 ± 0.053 | 0.375 ± 0.024 | 0.652 | 0.656 ± 0.042 | +2.6 | negbinom 26, finite support 13, Poisson 1 |
| standard, 100 | zero-heavy | 0.147 ± 0.051 | 0.210 ± 0.050 | 1.318 | 1.367 ± 0.014 | **overshoot** | negbinom 40 |
| standard, 100 | even-only | 0.811 ± 0.023 | 0.731 ± 0.016 | 0.704 | 0.856 ± 0.024 | +1.3 | Poisson 19, finite support 12, negbinom 9 |
| standard, 400 | Poisson | 0.991 ± 0.006 | 0.918 ± 0.004 | 0.919 | 0.992 ± 0.006 | +0.2 | Poisson 32, negbinom 5, finite support 3 |
| standard, 400 | negative binomial | 0.976 ± 0.014 | 0.864 ± 0.015 | 0.979 | 0.983 ± 0.006 | +0.5 | negbinom 40 |
| standard, 400 | zero-heavy | 0.945 ± 0.004 | 0.945 ± 0.004 | 1.010 | 1.305 ± 0.049 | **overshoot** | negbinom 23 (1.564), finite support 17 (0.954) |
| standard, 400 | even-only | 0.981 ± 0.011 | 0.935 ± 0.008 | 0.929 | 0.978 ± 0.014 | -0.2 | finite support 28, negbinom 10, Poisson 2 |
| strict, 200 | Poisson | 0.950 ± 0.023 | 0.676 ± 0.015 | 0.734 | 0.878 ± 0.016 | **-2.6** | negbinom 25 (0.878), Poisson 9 (0.992), finite support 6 |
| strict, 200 | negative binomial | 0.548 ± 0.067 | 0.258 ± 0.028 | 0.742 | 0.748 ± 0.034 | +2.7 | negbinom 34, finite support 6 |
| strict, 200 | zero-heavy | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.197 | 1.238 ± 0.067 | **overshoot** | negbinom 37 (1.338), finite support 3 |
| strict, 200 | even-only | 0.854 ± 0.025 | 0.736 ± 0.015 | 0.703 | 0.958 ± 0.024 | +3.0 | negbinom 23, Poisson 14, finite support 3 |

Twelve of the sixteen cells meet the acceptance. **Not met; open** (no rule
was weakened):

- **Zero-heavy at 100, 400 and `strict` 200 rows overshoots** (1.24 to 1.37). A negative
  binomial fitted to a zero-inflated column reaches far beyond the column's `m`-th highest
  value; under the fourth form a family is judged only up to that value, so the long tail is
  not seen. Before cause 2 was fixed the chain cut it off at the `m`-th value, which is why
  the column read 1.01 at 400 rows. A test of the mass at or beyond the `m`-th values (a
  count of rows, by rank) was tried and not applied: 400 rows 1.305 to 1.194, the smaller
  tables unchanged (too few rows for the test to tell).
- **Zero-heavy at 40 rows** (0.532 against 0.728): in 11 of 40 tables the non-zero values
  hold fewer than `m` rows together, and a column whose other values hold fewer than `m` rows
  is a constant (third form). Where it is not a constant the ratio is the base engine's
  (0.734).
- **Poisson under `strict` at 200 rows** (0.878 against 0.950): 25 of 40 tables choose a
  negative binomial whose origin is the column's rank-only minimum (`_count_shift` on values
  brought in by rank: the 20th lowest value, 2), so 0 and 1 are never generated; the tables
  that choose Poisson read 0.992.

Costs of the fix: beyond its `m`-th values a count column's draws follow its marginal, not the
leaf (the latent scores knew no more there than the `m`-th value). An even-only column with a
Poisson or negative binomial model has odd values beyond its `m`-th values again (4.7%, 0.8%
and 7.4% of generated rows at 100, 400 and `strict` 200 rows; the base engine 24% to 32%,
before the fix none).

#### The second round on count columns (decisions of 2026-11-28)

Each change has a test that failed before it. `research` is bit for bit unchanged (the
research hash of the count tables is the same before and after).

1. **The origin of a shifted count** (`cf5ca59`). Fitted on rank-only values, a negative
   binomial's origin was the column's `m`-th lowest value, so 0 and 1 were never generated
   (`strict`, Poisson(5), 200 rows). For a non-negative column under a minimum above 1 the
   family is now fitted at two origins: the coarse-grid shift and 0. Origin 0 is kept unless
   the shifted fit is better by more than `0.5 ln n` in a log-likelihood censored at the
   rank-only range: rows at the lowest value count as `P(X <= lo)`, rows at the highest as
   `P(X >= hi)`. `tests/unit/test_count_origin.py`.
2. **The held-out score at the brought-in ends** (`05b6ec7`). The held-out values are brought
   to the training split's rank-only range. For a discrete column every candidate now scores
   the rows at its two ends as the mass at or beyond them: Poisson, the negative binomial,
   the finite support (its stored mass there) and `mixed`. Scored as point masses, a family
   with tails lost the observed-shares comparison to the finite support. No fitted parameter
   changes, and continuous columns keep their scoring.

   **The comparison is plain.** A count family replaces the finite support when its
   penalized held-out score is higher, under every policy. Scored this way a family can beat
   the finite support by a hair and still miss the shares: on a fabricated column of two
   mixed rates, by 0.00005 to 0.0007 nats a held-out row on three of twelve tables, with the
   share of the value 1 missed by three points; the finite support was chosen on 8 of the
   12 tables (`tests/statistical/test_marginal_selection.py`). A margin by the paired
   standard error of the per-row score difference was measured and is not part of this
   release.
3. **A check of a count family's body where the observed shares cannot be compared**
   (`a77cb6c`). The shares cannot be compared when the finite support is not usable, or scores
   none because at least `m` held-out values lie off it. The family is then refitted on all
   rows and must pass a G test on all rank-only values: on the integer lattice within the
   rank-only range, with the end cells as tail probabilities and cells pooled to 5 expected
   rows. Refusal needs two things together:
   - a p-value below `SPIKE_MAX_PVALUE` (an in-sample test on all rows, as the spike check);
   - a largest difference of the cumulative shares above `max(KS_STAT_MAX, d)`, where `d` is
     the KS distance significant at `KS_PVALUE_MIN` on `n` rows.

   No new constant. False refusals, 40 true tables per cell with both families fitted on each:

   | policy, rows | true Poisson: Poisson / negbinom refused | true negbinom: negbinom refused | the same with `KS_STAT_MAX` alone as floor |
   |---|---|---|---|
   | standard, 100 | 0 / 0 | 0 | 0 |
   | standard, 400 | 0 / 0 | 0 | 0 |
   | strict, 200 | 0 / 0 | 0 | 4 |
4. **`mixed` is offered to a discrete column whose finite support cannot hold its rows**
   (more than `MERGE_LOSS_MAX` of them on values it cannot store), not only above
   `DISCRETE_MAX_LEVELS` values. A `mixed` integer column is generated with its mass beyond
   the `m`-th values (`tests/unit/test_count_body_check.py`). Where the finite support is
   usable, selection is unchanged: fingerprint hashes of 10 fixture and policy pairs are the
   same before and after.
5. **Rounding inward at a stored hard bound** (`a0e17dc`). A stored bound is coarsened and need
   not lie on the column's step: a date generated at its lower bound (17:53:20) was floored to
   the minute below. Every rounding to a column's step now puts a value that the rounding took
   beyond a bound of its marginal (`hard_bounds`) on the next step inside: integers, decimals,
   dates, timestamps, the cast to a coarser time unit, and the time-of-day step.
   `tests/unit/test_round_inward.py`. The two sentinel-date tests that failed since `4a9ad41`
   pass; no other test of the guard set changed.
6. **The `mixed` model under `strict`** (`d0c4a5f`, found by the tail-control test of 3). The
   `m - 1` most extreme rows moved the stored slab: 19 far rows against the same rows just
   beyond the others' maximum gave location 1.702 against 1.698. Two paths read where those
   rows were:
   - the atoms' smooth baseline counted the rare rows around a value at their positions;
   - a slab of few rows was summarised on its own rank-only values, which were the far value
     itself when the slab had fewer than `2 m - 1` rows.

   Now the baseline is read from the column's rows by rank only, and a coarse slab's rows are
   first brought to the column's rank-only range. Under `standard` the two cases gave the same
   slab only because the baseline rounded to the same count.
7. **The distinct count of a discrete column** (`ca66a5b`, the band rule after it). Whether
   a discrete column is many-valued, whether `mixed` joins its candidates and whether
   selection runs read one count, taken on rank-only values: the `m - 1` most extreme rows
   on distinct values had added `m - 1` levels (45 levels: 46 against 54 or 64, a finite
   support against `gamma`). The limit `DISCRETE_MAX_LEVELS` refuses only by `m` rows (decision
   R4): the *reduced* count is the fewest values left when `m - 1` rows are taken away, the
   smallest groups first. Three lines decide:
   - reduced count above the limit: many-valued;
   - rank-only count at or below it: few-valued;
   - in the band between (reduced at or below the limit, rank-only above it), `m - 1` rows
     decide neither way, and the column is few-valued only if its finite support, fitted as
     the rule fits it, keeps the rank-only rows within its range, by the selection's range
     check (`RANGE_MAX_OUTSIDE`). A far row and its tail control give the same support and
     the same rank-only rows.

   Zipf(2.2) at 5,000 rows (51 to 59 rank-only values) keeps the `mixed` model, whose slab
   carries the 2% of rows beyond a finite support. What stays a cost: a heavy-tailed count
   with at most 50 rank-only values gets a finite support (Zipf(2.2), 5,000 rows, `strict`:
   15 of 20 tables, 0.27% of generated rows above the source's 99th percentile, the source
   0.98%; the released engine chose `mixed`).

Why a few rows decide nothing here: the origin choice, the censored score and the body check
see only rank-only values (of all rows, or of the split with the hold-out brought to its
range). A far value and its tail control therefore give the same decision and the same model.
The tests cover the origin, the score, the body check and the whole `mixed` model under both
policies (`tests/unit/test_count_tails_in_chain.py`).

Generated over source standard deviation, mean over 40 tables (`a77cb6c`; for the cells where
`mixed` is chosen, `d0c4a5f`):

| policy, rows | column | base | `f47975e` | now | models now (of 40) |
|---|---|---|---|---|---|
| standard, 40 | all four | 0.937 / 0.831 / 0.728 / 0.926 | 0.933 / 0.843 / 0.532 / 0.920 | as `f47975e` | unchanged |
| standard, 100 | Poisson | 0.829 | 0.839 | 1.005 ± 0.015 | Poisson 38 |
| standard, 100 | negative binomial | 0.482 | 0.656 | 0.680 ± 0.039 | negbinom 28, finite support 11 |
| standard, 100 | zero-heavy | 0.147 | 1.367 | **1.367 ± 0.014** | negbinom 40 |
| standard, 100 | even-only | 0.811 | 0.856 | 0.865 ± 0.016 | Poisson 17, negbinom 12, finite support 9, mixed 2 |
| standard, 400 | Poisson | 0.991 | 0.992 | 1.000 ± 0.006 | Poisson 37 |
| standard, 400 | negative binomial | 0.976 | 0.983 | 0.983 ± 0.006 | negbinom 40 |
| standard, 400 | zero-heavy | 0.945 | 1.305 | 0.989 ± 0.007 | finite support 24 (0.956), mixed 16 (1.039) |
| standard, 400 | even-only | 0.981 | 0.978 | 0.967 ± 0.008 | finite support 35, negbinom 5 |
| strict, 200 | Poisson | 0.950 | 0.878 | 1.010 ± 0.008 | Poisson 40 |
| strict, 200 | negative binomial | 0.548 | 0.748 | 0.780 ± 0.025 | negbinom 36 |
| strict, 200 | zero-heavy | 0.000 | 1.238 | **1.126 ± 0.040** | mixed 24 (1.033), negbinom 16 (1.267) |
| strict, 200 | even-only | 0.854 | 0.958 | 0.920 ± 0.017 | negbinom 28, mixed 8, finite support 4 |

Offset counts: base / `f47975e` / now, and the share of generated values below the origin now:

| policy, rows | 2 + Poisson(4) | 50 + Poisson(5) |
|---|---|---|
| standard, 100 | 0.784 / 0.817 / **1.188**, 1.6% (Poisson 37) | 0.801 / 0.827 / 0.852, 0 |
| standard, 400 | 1.030 / 0.971 / **1.084**, 0.7% (negbinom 21, Poisson 19) | 1.004 / 0.971 / 0.972, 0 |
| strict, 200 | 0.850 / 0.856 / **1.200**, 1.7% (Poisson 39) | 0.855 / 0.866 / 0.863, 0 |

**Not met, open:**
- Zero-heavy at 100 rows: a negative binomial in 40 of 40 tables; the body check has no power
  at 100 rows under its floor.
- Zero-heavy at `strict` 200 rows: 1.13.
- An offset count with a Poisson-like spread is generated as a Poisson from 0: wider than its
  source, with 1.6% to 1.7% of rows below its origin (base 0.1% to 0.2%).

50 + Poisson(5) at 400 rows reads 0.972 against 1.004 on the base engine. `f47975e` read the
same, so this is the cost of fitting on rank-only values. The next step, not in 0.3.2:
one censored likelihood for the fit, the origin, the score and the check.

**A hard lower bound above 0 leaves the Poisson out (cost stated).** Where fewer than the
minimum of rows lie below a count column's stored lower bound and that bound is above 0, the
bound holds as hard and the Poisson is not a candidate: such a column is stored as a negative
binomial starting at the bound, and no value below the bound is generated. Measured on
Poisson(6) of 1,000 rows (one table, `default_rng(3)`): `standard` stores a negative binomial
from 1 (r 21.41, mu 4.88), so no 0 is generated where the source has 0.25%; `strict` stores
one from 2 (r 7.07, mu 3.90), so no 0 or 1 is generated where the source has about 1.7%; mean
and variance 5.88 / 5.99 (`standard`) and 5.90 / 6.05 (`strict`) against the source's 6 / 6.
The released engine (0.3.0) stores a Poisson (lam 5.872) at every policy; `research` does so
here as released.

### A constant's empty cells: the empty-cell indicator

Every released version up to 0.3.1 stores a column of one value plus empty cells as a
constant and writes the value into every generated row, so the column loses its empty cells
(a fabricated table with 840 empty cells in 1,000 rows: none of 4,000 generated cells empty).

- **The rule.** Under `standard` and `strict`, where a constant's empty cells and its filled
  cells, counted on every row of the table, both number at least the minimum `m`, the fit
  adds a hidden boolean column
  `__empty__<column>` (true where the cell is empty) to the modelled columns. It has a
  categorical marginal, an encoding and a place in the joint model like any feature, so the
  empty cells go with the other columns. The generator writes the constant's value where the
  indicator is false and an empty cell where it is true, before derived columns and hard
  constraints read the column, then drops the indicator. With fewer than `m` on a side
  nothing of the empty cells is stored: with fewer empty cells the value is written into every
  row; with fewer filled cells the column is fitted empty and its value is not stored (the
  lone value above). `profiling/structural.py::constant_empty_columns`; tests
  `tests/unit/test_constant_keeps_empty_cells.py`.
- **The file.** A fingerprint that holds an indicator names the feature
  `constant_empty_indicator` in `requires` (ADR-0028); `FORMAT_VERSION` stays 0.5.0. Version
  0.3.1 refuses to load such a file with an `UnsupportedFeatureError` that names the feature
  (measured with the source of the tag `released-0.3.1` on a file written by this engine).
  Without the name it would fail when the plan is compiled; it never generates from the file.
  A file written by an earlier version has no indicator and loads and generates as released
  (`tests/compat/test_old_files_constant_empty_cells.py`,
  `tests/compat/test_old_files_generate_as_before.py`): the repair needs a new fit.
- **`research`** (`m = 1`) is as released: no indicator, the value in every generated row,
  a known limit. An indicator built from one empty and one filled cell was tried
  (`de939321`) and reverted: with 1 or 2 filled rows of 1,000 the joint model generated no
  filled cell of 20,000 in five seeds (20 and 40 asked), where 0.3.0 and 0.3.1 write the
  value into every row (one Linux machine; see "Open places").
- **The share generated.** The indicator's share is the joint model's, as for any feature.
  Measured with the trial engine `3e3ae8e3` (one Linux machine, one fit, three generations of
  20,000 rows): a single whole-number column of one value beside four ordinary columns, held
  by 10 of 1,000 rows under `standard`, gave 183, 206 and 211 filled cells (200 asked); held
  by 20, 50 and 100 of 1,000 and by 10 to 200 of 20,000 rows, under `standard` and `strict`,
  it gave the table's share within sampling error. An ordinary boolean feature in the same
  table gave the same counts with both tags and the trial engine. Where it is not, see
  "Open places".

### The panel stage

Third round, 2026-11-28. The panel stage of ADR-0031 (fewer than the
policy's minimum of rows, cells or privacy units are to decide nothing that is stored or
generated): everything a fit with `temporal=` stores in its temporal section, its
diagnostics, its description and its targets: the panel model (ADR-0026), the single series
and the event model (ADR-0020's temporal models). `FORMAT_VERSION` and the section formats
(panel 2, series 1, events 1) are not changed: every field keeps its meaning and its type;
only the values written change. Sections written by earlier versions load and generate as
before.

The minimum `m` is `count_minimum(policy)`: 10 under `standard`, 20 under `strict`, 1 under
`research`, where nothing changes (every step of this stage is skipped when `m` is 1).

#### Decision

**At `standard` and `strict` the minimum counts rows.** Fewer than `m` rows, cells or
events never decide anything stored or generated. An entity with `m` or more rows is not
"fewer than the minimum": it contributes its own level, slope and spread to the statistics
over entities, as the table model stores per-entity statistics for such entities already.
This is what the minimum has meant in every released version.

**Statistics of presence keep 0.3.0's form, over the counted entities.** Which entities
start late or end early, lifetimes, entries and exits, and the counts of entities in the
diagnostics and the panel targets keep the form 0.3.0 gave each of them: a share or count
0.3.0 stored as it is is stored as it is, one 0.3.0 guarded (a share only from
`min_category_support` entities, a count "fewer than 10") is guarded the same way or stored
as a stored count. The one change: an entity with fewer than `m` rows never counts one by
one. Entities with `m` or more rows enter each statistic individually; the others enter as
one group, by the stored-count rule on their number (none when fewer than `m` of them share
the property, a multiple of `m` otherwise), as `temporal/suggest.py` counts short entities.
Where a form needs a total, it is the counted entities (`N_c`: the long entities and the
stored count of the short ones), so that `k` short entities with fewer than `m` rows in all
move nothing but `n_entities`. A privacy point release never stores more about an entity
than the release before it.

**Counting entities is kept, behind one internal switch, for a later level.** The first
round of this stage counted entities for everything the panel section stores over entities,
as the release review asked; its measured price was that panels with fewer than `m`
entities alive at once were refused (the documented 3- and 10-store panels under `standard`)
and that with fewer than `2 m - 1` entities every entity's level was set to the middle one
(the between-entity measure of the panel benchmark went from 0.02-0.08 to 0.81-0.87 and from
0.06-0.20 to 0.43-0.78 on the two 10-entity development panels). Counting entities is a
stricter level of protection that a later release introduces as a level the user chooses;
it does not belong to `standard` in a privacy point release.

The switch is `src/ectype/temporal/_counting.py`: `entities_counted()` returns false unless
the setting is `entities` (`counting("entities")` for a block). It is a context variable
(as the fix's fit-wide settings are), so fits in other threads see their own setting; it is
not a parameter threaded from `pipeline.py`, because the temporal models are fitted from
several entry points (the pipeline, the validation targets, direct `PanelModel().fit` calls in
tests and benchmarks) and one setting reaches all of them without changing a signature the
public API passes through. No public option, CLI flag, document or file field reaches it.
With `entities`, the first round's behaviour is kept whole: its 227 tests run with the switch
on (fixture `entities_counted`, `tests/panels/conftest.py`) and pass unchanged.

##### The panel model with rows counted (`temporal/panel.py`, `panel_parts.py`, `validation/panel.py`)

1. **The window** (third form over rows). From the period of the `m`-th earliest row (cell)
   to the period of the `m`-th latest (`rows_window`); rows outside are left out of the fit.
   On a panel with `m` or more rows in its first and last period nothing is left out. A
   panel is refused only when it has fewer than `2 m` rows. Where the first (last) periods
   hold fewer than `m` rows, the window's ends are order statistics of rows: a row before all
   others moves them by rank, never by how far out it lies (a row one period out and the same
   row 100 periods out give the same file).
2. **Rows off the cadence** (third form). Fewer than `m` rows off the grid of a fixed cadence
   are left out (they become missing periods); more still stop the fit.
3. **Far cells** (fourth form). Before anything is fitted, the `m - 1` most extreme values
   of each value column on each side, over the panel's rows, are brought to the `m`-th
   (`rows_rank_only`). Every statistic below is computed on these values. A discrete state
   is decided first, on its values as they are.
4. **Properties of rows** (third form): fewer than `m` rows with a property are none
   (`few_in_panel`): negative values (sign rule, `lower`), values at or below zero (the log
   offset), outages, partial periods, rows beyond a hard bound, the values of a discrete
   state (a value held by fewer rows is pooled away and does not count towards the state).
5. **Entities.** An entity with `m` or more rows contributes its own level, noise scale,
   slope and lag-1, from its rank-only cells (rule 3), to `entity_effects` and the panel
   targets over entities, as before the fix: no rank-only step over entities, no flattening
   to the middle entity. An entity with fewer than `m` rows contributes no value of its own
   to any statistic over entities; its rows still count where rows are pooled (the time
   effects, the noise process, the innovation marginal, the shares of rows). `n_entities` is
   stated as known (decision 1).
5a. **Presence** (`panel_parts.counted_entities`, `counted_sample`, `lifetime_summary(own=)`;
   `PanelModel.fit`'s `exact` and `counted`). A count of entities with a property is the
   long entities with it one by one plus the stored count of the short entities with it
   (against `n_entities`), at most `N_c`. As 0.3.0 stored them: `n_entities_with_effects`,
   `balanced`, the panel targets' `n` as they are; the late and early shares as `c / N_c`
   when `c` is at least `min_category_support`, else 0; `entities_below`,
   `entities_without_level` and the outage entity count (0.3.0: "fewer than 10" below the
   support) as `stored_count(c, N_c)`. The lifetime quantiles (at least `3 m` values, at
   `quantile_levels` of the sample, so with `m` counted entities beyond each end) take the
   long entities' start (length) fractions as they are and the short entities' bin by bin
   (ten equal bins of the fraction): the short entities of a bin count when at least `m` of
   them are in it, as the stored count of their number, each at a quantile of their values
   in the bin.
6. **Ranges and guards** (third form): the stored `ranges` (the level guard and the
   `panel.range` target), the innovation and deviation guards and `panel.peak` have at least
   `m` rows beyond each end (`clip_bounds` on the values of rule 3).
7. **Counts and shares** (second form): every count of rows or cells the section stores is a
   stored count, against the observed cells or the table's rows; every share of rows a
   stored count over a stored total; the description and the assumptions quote only stored
   counts; a count stored as none reads "fewer than `m`" (`m` filled in; true whether none
   or up to `m - 1` have the property), never 0: the state's pooled rows, entities below the
   trend history and without a level, outage periods and entities, partial-period rows.
   Counts of entities: rule 5a.
8. **What the pipeline stores of the shape and its targets**: `temporal.acf` and
   `temporal.trend` are measured on the rows as the model reads them (`clean_frame`); the
   stored `confidence` is the share of steps on the cadence, a stored share.

##### The single series (`temporal/regular.py`)

No row is left out. The `m - 1` earliest and the `m - 1` latest rows enter by rank
(`_ends_by_rank`): from the middle outwards, a row further than one step of the cadence (and
a tenth) from its neighbour towards the middle is placed one step from it. A regular series
is unchanged; a row far before the others counts as the row one step before them (its tail
control: the two files are equal); `start`, `end` and `n_steps` follow. A missing step
among the `m - 1` earliest (latest) rows is closed the same way: `start` (`end`) moves one
step towards the middle. Values by rank
(fourth form), `n_duplicate_timestamps`, `n_gaps`, `regularity`, `n_filled` as stored counts
and shares, and fewer than `m` repeated timestamps deciding no shape are as in the first
round. With entities counted the window of a series is the first round's (see below).

##### The event model (`temporal/events.py`)

The window runs from the `m`-th earliest event to the `m`-th latest (rows). The first round
counted entities here when the table has an entity column (the `m`-th earliest first event
of an entity to the `m`-th latest last event) and rows without one; with rows counted the
rule is the second in both cases. An entity that starts before the window starts with it.
The gaps between events enter by rank only (fourth form, rows). An entity with fewer than `m`
events contributes no rate of its own (the spread of log rates is over entities with `m` or
more events), and its lifetime only as one of a group (below). The calendar reads the events
inside the window as a stored partition; the event targets read their gaps by rank; labels,
transitions and numeric marks are the fix's stages 1 to 3. The lifetime quantiles are over
the counted sample of rule 5a (entities with `m` events as they are, the others bin by bin).

##### With entities counted (the switch on, not reachable in this release)

Everything above, and in addition, as the first round implemented it: the window of a panel
is the periods in which at least `m` entities are alive (a panel without such a period is
refused); each entity's level and spread on each side enter by rank over entities
(`entity_rank_only`); a period's effect takes its `m - 1` most extreme residuals by rank; the
entities' slopes and the event model's log rates pass through `rank_only` over entities; a
property of rows also needs rows of `m` entities (`few_in_panel`, rows off the cadence, state
values, hard bounds); ranges, guards and `panel.peak` need `m` entities beyond; the event
window counts entities' first and last events. Entities with fewer than `m` rows are not
singled out (rule 5 is the rows' level), and a single series keeps its window as it is (the
first round's series, kept whole with its tests).

##### What is not a decision of this kind

Choices made by comparing a statistic over all rows or entities with a threshold are
statistics over at least the minimum that move with any unit near the threshold: a level
shift by its BIC gain, a seasonal period by its spectral peak, harmonics, the AR order, the
innovation family, GARCH, partial periods by a median ratio, the scale by the pooled skewness.
The fourth form applies to them, through the values above; they are tested exactly (far
cells and rows give the same file), not against the fit without the plant.

#### Inventory

The 54 places of the first round (found by search: every field `to_section` writes, every
entry of `diagnostics`, `description`, `assumptions`, `panel_targets` and `targets`, every
test on a minimum, a maximum, `.any()`, `.all()` or a count in `temporal/panel.py`,
`panel_parts.py`, `pipeline.py`, `regular.py`, `events.py`, `detect.py`,
`validation/panel.py`), each sorted. Forms: 1 remainder, 2 stored count or share, 3 property
or extreme, 4 magnitude by rank, S statistic over at least `m` that moves with any unit, K
treated as known. "Rows" is what is in force at `standard` and `strict` (the switch off);
"entities" is what the switch adds (the first round, kept whole); "-" means nothing more.

| # | place | stored or decided | form | rows counted (in force) | entities counted (switch on, in addition) | test |
|---|---|---|---|---|---|---|
| 1 | `PanelModel.fit` grid | `start`, `end` | 3 | from the period of the `m`-th earliest row to that of the `m`-th latest (`rows_window`), rows outside left out | the periods with `m` entities alive (`panel_window`) | `test_a_row_plant_..[before, after]`, `test_rows_far_out_at_either_end_...` |
| 2 | same | `n_steps`, `cadence` | K / S | `n_steps` follows the window (decision 2) | as rows | as row 1 |
| 3 | same | `n_entities` | K | stated as known (decision 1) | as rows | named |
| 4 | same | rows off the cadence | 3 | fewer than `m` rows off the grid are left out; more stop the fit | also rows of fewer than `m` entities | `[off_grid]` |
| 5 | same | repeated cells | S, 2 | averaged; confidence a stored share (row 39) | - | `[duplicated]` |
| 6 | fit, too small | `ProfilingError` | K | fewer than `2 m` rows; `MIN_STEPS`, `MIN_ENTITIES` as before | no period with `m` entities alive | `test_a_panel_is_refused_only_below_...` |
| 7 | `entity_rank_only` | every value the model reads | 4 over entities | not applied: an entity of `m` rows keeps its level and spread | levels and spreads of the `m - 1` most extreme entities by rank | `test_an_entity_of_the_minimum_of_rows_...` |
| 8 | `rows_rank_only` | every value the model reads | 4 | the `m - 1` most extreme cells of each column on each side by rank | - | `test_far_cells_enter_by_rank_only` |
| 9 | `_time_effects` | the period effects behind `global` | 4 over entities per period | not applied (far cells are handled by row 8) | the `m - 1` most extreme residuals of a period by rank | entities file `[outage]` |
| 10 | `detect_level_shifts`, `detect_periods`, `_choose_k` | level shifts, periods, harmonics | S | on the values of row 8 | on the values of rows 7 to 9 | exact tests |
| 11 | `discrete_state_by_rule` | a state column, its kept values and shares | 3, 2 | a value of fewer than `m` rows is pooled and does not count; shares stored counts | also rows of `m` entities | `[rare_state]` |
| 12 | same | `n_pooled_values`, `pooled_rows` | 2 | stored counts | - | `[rare_state]` |
| 13 | `outage_mask`, `outages` | outage rows, their periods, entities, runs | 3, 2 | an outage of fewer than `m` rows is none; periods and runs stored counts; entities `stored_count(c, N_c)` (rule 5a); none left out of the sentence | also rows of `m` entities | `[outage]`, `test_outages_on_fewer_entities_than_the_support` |
| 14 | `outage_mask` | no outage with negative values | 3 | through row 8 | - | `[outage]` |
| 15 | `exposure_rows`, `partial_periods` | partial periods | 3, 2 | fewer than `m` rows are none; stored count | also rows of `m` entities | `test_every_count_...` (entities file) |
| 16 | `exposure_rows` | median ratio | S | as before | - | - |
| 17 | `choose_scale` | scale, offset, evidence | 3, S | fewer than `m` rows below or at zero decide neither sign nor offset; skew on the values of row 8 | also rows of `m` entities | `[far_margin]`, `[outage]` |
| 18 | `ColumnPlan.lower` | 0 without negative values | 3 | fewer than `m` negative rows are none | also rows of `m` entities | `[far_margin]` |
| 19 | `hard_bounds` | a limit at the column's extreme | 3 | `m` rows at the bound, fewer than `m` beyond | the rows at the bound of `m` entities | `[outage]` |
| 20 | `ranges` | the stored range (level guard, range target) | 3, 4 | the clip bounds of the values of row 8, `m` rows beyond each end | `m` entities beyond (`entity_clip_bounds`) | exact tests; validation fixtures |
| 21 | `innovation_bounds`, `deviation_bounds` | generation guards | 3 | `m` rows beyond (`guard_bounds`, ADR-0026) | `m` entities beyond (`entity_guard_bounds`) | exact tests |
| 22 | `entity_effects.mean`, `.covariance` | empirical Bayes over levels, noise scales, slopes | entities | entities with `m` rows and 3 periods, their own levels from the values of row 8 | levels by rank (row 7) | `test_an_entity_...`, recovery tests |
| 23 | `entity_spread_stored` | whether a spread is stored | 3 | `min_category_support` entities with levels (ADR-0026) | - | robustness `[3, 10, 111]` |
| 24 | `entity_trend`, `drift_bound` | slopes, drift bound | 3, 4 | slopes of entities with `m` rows and the trend history; drift bound `m` beyond | slopes by rank over entities | recovery tests |
| 25 | `residual` (AR, GARCH, scales, AIC) | the noise process | 4, S | on the values of row 8 | rows 7 to 9 | exact tests |
| 26 | `residual[].innovation` | the innovation marginal | 4, S | on the values of row 8 | rows 7 to 9 | exact tests |
| 27 | `innovation_copula`, `lagged_cross_correlation` | correlations | S, 4 | on the values of row 8 | rows 7 to 9 | exact tests |
| 28 | `lifetime_summary.shares` | late starters, early enders | 3 | 0.3.0's: `c / N_c` from `min_category_support` counted entities, else 0 (rule 5a) | stored shares over all entities | `[short]`, `test_panel_presence.py` |
| 29 | `lifetime_summary` quantiles | late starts, lengths | 3, 1 | at levels with `m` counted beyond, over the counted sample (short entities bin by bin, rule 5a) | over all entities | `test_many_short_entities_...` |
| 30 | `gap_rate` | missing cells | 2 | stored count over stored counts | - | `[missing]` |
| 31 | `n_entities_with_effects` | entities with levels | K over `N_c` | as it is (0.3.0), the long entities with levels | stored count against `n_entities` | `[short]` |
| 32 | `short_history` | entities below the trend history, without a level | 2 | `stored_count(c, N_c)` (rule 5a) | stored counts against `n_entities` | `[short]` |
| 33 | `balanced` | no late starter, no early ender | 3 | 0.3.0's flag over the counted entities: true when none starts late and none ends early | fewer than `m` of all entities | `[before]`, `[after]`, `[short]`, `test_long_late_entities_...` |
| 34 | `residual_lag1_autocorrelation`, `scales`, `seasonality` | statistics | S | on the values of row 8; window of row 1 | - | as row 1 |
| 35 | `description`, `assumptions` | sentences | 2 | only stored counts and the stored window | - | every plant test |
| 36 | `panel_targets` entity metrics | values, `sd`, `n` | 2, 3, 4 | over entities with `m` rows; `n` as it is (0.3.0), those entities; `peak` a clip bound with `m` rows beyond | over all entities; `n` a stored count; `peak` at most the `m`-th entity maximum | `[short]`, validation fixtures |
| 37 | `panel_targets` `panel.range`, `panel.state` | shares of rows, `n_rows` | 2 | stored counts over stored totals, over all rows | - | `test_every_count_...` |
| 38 | `targets` (`temporal.acf`, `temporal.trend`) | the mean series | 4, 3 | on the rows as the model reads them | - | exact tests |
| 39 | `shape` | detector output | 2 | confidence a stored share of steps on the cadence | - | `[duplicated]`, `[missing]` |
| 40 | `RegularSeriesModel.fit` | `start`, `end`, `n_steps` | 4 (was E) | the `m - 1` earliest and latest rows by rank (`_ends_by_rank`) | (a series has no entities) | `test_a_row_far_from_a_series_...`, `test_a_regular_series_keeps_its_window` |
| 41 | same | duplicate, gap, filled counts, regularity | 2 | stored counts and shares | - | series plants (entities file; switch-free) |
| 42 | pipeline shape detection | series or events | 3 | fewer than `m` repeated timestamps decide no shape | - | `[duplicated]` |
| 43 | series trend, season, AR, innovation | components | 4 | values by rank | - | `test_far_values_of_a_series_...` |
| 44 | `EventModel.fit` | `start`, `end`, `window_us` | 3 | from the `m`-th earliest event to the `m`-th latest | the `m`-th earliest first and latest last event of an entity | `test_the_event_window_counts_rows`, `test_early_events_near_and_far_...` |
| 45 | same, `process` | the interarrival process | 4 | gaps by rank | - | `[far_gap]` |
| 46 | same, `entities.log_rate_sd` | spread of entity rates | 4 over entities | over entities with `m` events, their own rates; coarsened | log rates by rank over entities | `[early_in_one]`, read |
| 47 | same, `entities.lifetimes` | start and length quantiles | 3, 1 | over the counted sample (entities with `m` events as they are, the others bin by bin), relative to the window | over all entities | read |
| 48 | `fit_calendar` | profiles and their test | 2 | events in the window, a stored partition | - | read |
| 49 | `_fit_categorical` | labels, transitions | 1, 2 | the fix's stages 1 and 2 | - | `[rare_type]`, `[rare_transition]` |
| 50 | `_fit_numeric` | numeric marks | 4 | the fix's marginal | - | `[far_amount]` |
| 51 | `n_events` | the row count | K | known | - | - |
| 52 | event targets | quantiles, moments of gaps | 4 | gaps by rank | - | read |
| 53 | generation | what is generated | - | follows what is stored | - | `test_nothing_planted_is_generated*` |
| 54 | `suggest.py` | suggestions of a default fit | - | not in this stage | - | - |

Sorted: with rows counted, 50 places are in force: 27 row or cell forms that the switch does
not touch, 20 whose part that counts entities runs only with the switch on (rows 1, 4, 6, 11,
13, 15, 17, 18, 19, 20, 21, 22, 24, 28, 29, 33, 36, 44, 46, 47), and 3 counts stated as known
(rows 2, 3, 51). Two places count only entities and run only with the switch on (rows 7 and
9). Rows 53 and 54 decide nothing here.

#### Exceptions, as ruled

1. **`n_entities`** (panel and event sections, `diagnostics.n_entities`): stated as known,
   like the row count. What it tells: the number of entities of the table; `k` entities
   added move it by `k`, exactly (79 to 79 + `k` with the plant `short`). The row count,
   stated as known too, already moves by their rows. Generation needs it: a request with no
   size reproduces the source's number of entities.
2. **`n_steps`** (panel): follows the window (rule 1) and is known with `start`, `end` and
   the cadence. On 79 shops `k` rows one period before or after all others leave it at 67.
3. **The window of a single series**: no longer an exception. The `m - 1` earliest and
   latest rows enter by rank; a row far out counts as the row one step out (the near and far
   files are equal); no period is lost and a regular series keeps its window. With entities
   counted the first round's series is kept as it was (its tests plant missing days among the
   last 19 rows under `strict`, which the rank rule would close).
4. **The refusal**: gone with rows counted, except below `2 m` rows (20 under `standard`, 40
   under `strict`). ADR-0026's panels of 3 and 10 stores fit and generate under both
   policies; what they lose at each end is in the measurements.
5. **The scale choice by pooled skew** (a development measurement, not published):
   measured again on the floor panels of 53 and 79 shops and the five panel fixtures, each
   series column, under both policies. With rows counted the skew stays near the branch
   point's and no choice flips: `sales` on 53 shops 1.45 at `a57c1bd`, 0.61 / 0.51 with
   entities counted (`standard` / `strict`), 1.39 / 1.30 with rows counted; on 79 shops 1.58,
   0.92 / 0.59, 1.55 / 1.50; `retail` `traffic` 2.76, 1.74 / 1.28, 2.63 / 2.57;
   `retail_tx` `transactions` 5.95, 1.44 / 1.17, 5.33 / 4.63; `tickets` 1.79, 2.34 / 2.19,
   1.74 / 1.64; `branch` `revenue` 1.30, 1.01 / 0.53, 1.29 / 1.28. (The first round quoted
   2.24 for 53 shops; on the panel as `floor_tables.py` builds it now the branch point gives
   1.45.) The choice still flips on the small floor panels with plants: `k` cells brought to
   the `m`-th most extreme value move the pooled skew of 201 or 670 rows (3 far cells of 3
   shops under `standard`: identity to log, by the skew; 9 zero cells of 10 shops: log to
   identity, by the skew; 9 far cells of 10 shops: log to identity, by the elasticity of
   spread against level). Their magnitude does not reach the file (the tail-control tests pass); the
   choice is a selection on a statistic over all rows, so fewer than `m` cells can move it:
   open (see "Open places"). Not in 0.3.2: comparing the skew of the rank-only values with
   what a normal sample's rank-only values show at the same `n` and `m` (the clipping lowers
   the skew of any sample; the threshold of 0.5 would then be a threshold on the excess). Unrelated to the skew: on `retail` under `strict`
   `traffic_days` is a discrete state at `a57c1bd` and not with rows counted nor with
   entities counted (the first round's state rule, unchanged here: values held by fewer rows
   than the minimum are pooled and do not count towards the state).
6. **The event count** (`event_count.py`, `event-count.json`): on the fabricated event
   table (3,150 events, 41 customers; 20 seeds, `resample`) the generated count is 2,680 to
   3,318 (mean 2,979) with rows counted under `standard` and 2,690 to 3,308 (2,976) under
   `strict`, against 2,669 to 3,332 at `a57c1bd`, and 3,377 to 3,806 (3,591) with entities
   counted. The first round's rise was not a bias of the gap scale: with the gaps as they are
   and entities counted the count stays at 3,379 to 3,712; with the log rates as they are as
   well it returns to 2,652 to 3,316. It came from the entities' log rates by rank over
   entities (with 41 customers, 9 on each side are brought in): their spread falls below
   the threshold and is stored as 0, the rate heterogeneity is then read as clustering and
   the process becomes Hawkes. The gaps by rank add 15 events to the mean (`standard`;
   2,964 with the gaps as they are) and 31 (`strict`; 2,945): the `m - 1` largest gaps
   shortened lower the unit of time by 0.5%. A correction for the clipping (the mean gap of
   a right-censored exponential, `n / (n - (m - 1))` with 3,109 gaps) would lower the mean
   count by about 0.3% (`standard`, to about 2,970) and 0.6% (`strict`, about 2,958),
   estimated from the scale, not fitted: smaller than the spread between seeds and not local
   (it would assume the family of the gaps). Not applied.

#### The readings of `temporal/`, merged forward (0.3.2)

The static reading of the package (14 places left raw on this branch) was probed plant
against control, both policies, `k = 1`, `m - 1` and `2 m`
(`benchmarks/tools/panel_readings_probe.py`; tests `tests/panels/test_readings_rows.py`,
`tests/panels/test_panel_value_guards.py`). Repaired:

- **Tied event timestamps** (`events.py`): they are spread by half the smallest positive
  gap, and one pair of events 1 ms apart set that width (the stored gamma scale 1.189 to
  1.324 under `standard`, every generated row). The gap is now read by rank only, the
  `m`-th smallest (R5).
- **Entity keys at their limit** (`suggest._key_candidates`, `detect._entity_candidates`,
  R4): a distinct count against `n // 3` is read with `m - 1` rows taken away
  (`distinct_kept`); one row with a key of its own removed the stored panel suggestion.
  `detect_temporal_shape` takes the policy from the pipeline.
- **Label columns of the shuffle tests** (`suggest._value_columns`, R3 and R4): the same for
  2 to 64 labels; one row with a label of its own took a column out and changed the stored
  reasons.
- **A column constant within each entity** (`pipeline._constant_within`, R1 with the
  support side): fewer than `m` rows with a second value leave it constant where `m` rows
  hold the constant; one row made it a panel value column.
- **Long entities for the variance estimate** (`PanelModel.fit`): whether any entity has 8
  periods in every series is counted over the counted entities, so that short entities
  fewer than `m` do not make a fit exist that is refused without them.
- **Slopes in the time effects** (`_time_effects`): with rows counted an entity needs
  `max(8, m)` rows for a slope of its own (8 under `research` and with entities counted).

Read and left: a mark column with 1 to `m - 1` values is refused as one with none (the
table's rule empties it first); a nearly empty value column of a panel or an event table
is fitted as empty and no generated row holds its values; one shop's lone value and a short
shop's own value are in no stored path and no generated row; `regular.py`'s duplicate and
gap counts are stored counts already, and its refusal text reaches no stored note;
`suggest._time_candidates` (three times) showed no reach.

**Outside this release by design.**

- **Fewer entities than the minimum.** The panel stage counts rows: an entity with `m` rows
  or more decides what `m` rows may decide. On panels of 3 and of `m - 1` shops one shop's
  values (`sales` at 1.5 times) change 51 to 65 paths of the temporal section beyond
  `n_entities` and `n_steps`: the scale choice (log to identity on 3 shops under
  `standard`), the level-shift regimes, the global intercept and slope, the lagged
  cross-correlations, the ranges and the `panel.range` target, the AR coefficient, the
  deviation bounds and the entity-effect means. A panel with fewer steps than the minimum
  is refused (under `strict`, 15 weeks: every entity then has fewer than `m` rows; under
  `standard` the 12-step minimum refuses first). Counting entities is the level of
  ADR-0029, a later release (`temporal/_counting.py`); the probe is a strict xfail
  (`test_one_entity_of_fewer_than_the_minimum_decides_nothing_stored`).
- **The innovation copula's threshold** (`ok.sum() > 10 x series`, a count of cells against
  a fixed number): no flip was found on 3-shop panels; the repair would read the count with
  `m - 1` cells taken away (`count_without`).
- **`panel_parts.is_whole`** (one non-whole value makes a column not whole): in a fit
  through the profiler the schema's whole-number rule decides first (fewer than `m`
  non-whole rows are none there), so no generated value changes; it is reachable only by a
  direct `PanelModel().fit` without schemas.

#### Tests

Written before the change and run on `5adae1b` first (148 of 354 fail there:
a development record, not published).

- `tests/panels/test_panel_rows.py` (rows counted; row plants of `floor_rows.py` on the
  fabricated panels of 79, 10 and 3 shops; `k` = 1, 3, `m - 1`; both policies): one period
  before and after all others, `k` short-lived entities with fewer than `m` rows in all,
  missing cells, an outage of `k` rows, far cells of `sales` (1e6 and 1e12 times) and of
  `margin` (shifted by 1e6 and 1e12), rows off the grid, duplicated cells, a rare state
  value. The section's decisions (`section_view.decisions`) are those of the fit without the
  plant (`test_a_row_plant_below_the_minimum_decides_nothing`; on 10 and 3 shops a stored row
  count that moves by exactly one step `m` of the stored-count rule is read as the same, and
  six plants are tested otherwise there, each with its reason in the test). At `k = m - 1` no
  generated row of 20 seeds has the planted property more often than without the plant; at
  `k = m` the rule switches on for the window, missing cells, the outage and the state value.
  Exact tests: far cells against their tail control (the same cells at the most extreme value
  the others hold) and rows one period out against the same rows 100 periods out, at either
  end, on all three panels, byte for byte (`test_far_cells_enter_by_rank_only`,
  `test_rows_far_out_at_either_end_enter_by_rank_only`). A whole entity of `m` or more rows:
  one shop at 1e6 times its level is stored (the spread of the stored levels more than twice
  that of its tail control) and generated; with the switch on the file is that of the tail
  control and nothing above ten times the source's maximum is generated
  (`test_an_entity_of_the_minimum_of_rows_contributes_its_own_level`). ADR-0026's panels of
  3 and 10 stores and the floor panels of 3 and 10 shops fit and generate under both
  policies, with the window of the `m`-th earliest and latest rows; a panel is refused only
  below `2 m` rows. The switch is internal and counts rows by default.
- `tests/panels/test_events_series_rows.py`: the event plants of the first round and `k`
  early events of one customer decide nothing and generate nothing; `k` early events (one
  per customer, or all in one) 30 and 3,000 days out give the same file; the event window is
  the `m`-th earliest to the `m`-th latest event. A single series: a regular series keeps its
  window; `k` rows one day and 100 days before (after) the series give the same file, with
  `start` (`end`) and `n_steps` of the rows one step out; nothing is generated before them.
- The first round's two files (`test_panel_floor.py`, `test_events_series_floor.py`, 227
  tests) run with the switch on (fixture `entities_counted`) and pass unchanged.
- The five strict xfail marks are removed (`test_panel_robustness.py`,
  `test_temporal_panel_events_recovery.py`); `test_panel_section_stores_nothing_about_one_entity`
  fits its 3- and 10-store panels again.
- `tests/panels/test_panel_presence.py` (third round; written first, 5 of 11 failed on
  `408fe02`): `m` long late shops give a stored late share and generated late starters, one
  gives `balanced` false and no share (0.3.0's guard); 300 shops of 5 rows beside 60 long ones
  store their lifetimes as a group (late and early shares 300 of 360, quantiles) and the
  generated lifetimes are as close to the source's as under `research` (mean KS over three
  seeds within 0.02); `k` = 1, 3, `m - 1` more short shops beside them move the stored counts
  and shares by at most one step of `m`. `tests/unit/test_temporal_counting_switch.py`: two
  threads see their own setting of the switch.
- `section_view` (third round, accepted): with rows counted `n_entities_with_effects` and the
  entity targets' `n` are read as stored (they no longer move with short plants, while
  `n_entities` does); with entities counted they are read against `n_entities` as before.

Restated as ruled (third round), each with its reason in the test:
- `test_retail_lifetimes_have_late_openers`: 8 of the 111 stores open late with many rows and
  2 are short stores, which count only as a group (of 2: none); 8 is below 0.3.0's guard, so
  no late share is stored and none is generated. The claim is kept on a fabricated case
  with 12 long late stores (3 to 25 generated).
- `test_panel_section_stores_nothing_about_one_entity`: a stored outage count is none (0) or
  at least the support (0.3.0 wrote "fewer than 10" strings, and 0 itself when there were
  none); the new case `test_outages_on_fewer_entities_than_the_support` (4 and 9 shops)
  reads "on fewer than 10 entities" and generates no outage, as 0.3.0.
- `test_fixed_model_passes_panel_validation`, `retail_tx` seed 1: the failing set is exactly
  `{panel.lag1:transactions}` (generated 0.936, reference 0.901, tolerance 0.024): the two
  short stores no longer contribute their own lag-1; the model's persistence is too high.
- `test_panel_generation_between_entity_variance`: the regime shift is read by date (jump
  4.38), not by position; the window starts at the period of the `m`-th earliest row.

#### Measurements

Development measurements: not published. The
first round's measurements of the branch point (what one plant did to the file at `a57c1bd`)
stay there (`before-a57c1bd.json`, `plant-summary-79.md`).

**Row plants**, branch point against this branch with rows counted (`measure_rows.py`, the
same fits as the tests; `rows-plants-a57c1bd.json`, `rows-plants-tip.json`, the full table
in `rows-plant-summary.md`): decisions of the section that differ from the fit without the
plant (`section_view.decisions`, no allowance for the stored-count step), and on 79 shops
the generated rows with the planted property (worst of 20 seeds, against the worst without
the plant, which is 0 for every plant). 79 shops, both policies, every `k` below `m`:

| plant | `a57c1bd` (`k` = 1, 3, `m - 1`) | rows counted |
|---|---|---|
| one period before (after) all others | 8 decisions (window, `n_steps`, late or early share, quantile arrays, `balanced`, texts); 3 to 31 generated rows outside the source's window | 0; 0 rows |
| short-lived entities, fewer than `m` rows in all | 3 to 18 (`n_entities_with_effects`, `short_history`, description, targets' `n`) | 0 |
| missing cells | 1 (`shape.confidence` 1 - `k` / 5,135) | 0 |
| an outage of `k` rows | 3 (`outages` with "fewer than 10", description, assumptions) | 0 |
| a rare state value | 3 (`n_pooled_values` 1, its sentence) | 0 |
| duplicated cells | 3 (`panel_targets.n_rows`, state target `n`: 5,293) | 0 |
| rows off the grid | the fit stopped | 0 |
| far cells of `sales` (1e6 times) | no decision; generated 0 above ten times the maximum | 0; 0 |
| far cells of `margin` (shift 1e6) | no decision; 20 to 26 generated rows above ten times the maximum (`k` = 3, 9) | 0; 0 |

At `k = m` the window extends (26 to 48 generated rows outside the source's window), the
gap rate, the outage and the state value are stored (11 to 28 generated rows with them), as
the rule's step; `m` rows off the grid still stop the fit.

On 10 and 3 shops (no generation measured) the plants that the test compares there show 0
decisions with rows counted, apart from: stored row counts moving by one step of `m` (the
test reads them as the same), the window moving by rank on the 3-shop panel and on 10 shops
under `strict` (`before`, `after`: 4 to 6 decisions; near and far give the same file), the
scale choice (`far_cells`: 3 to 6; `outage` on 10 shops under `standard`: 7; decision 5), and
`rare_state` where the non-dominant rows of `days` are near the minimum (1 decision on 3
shops, 12 on 10 shops under `strict` at `k = 19`; at `a57c1bd` 3 to 11).

**Small panels.** What the window leaves out at each end (periods), `standard` / `strict`:
ADR-0026's 3 stores (147 weeks): 3 and 3 / 6 and 6; its 10 stores (every store opens late
or is short; 113 weeks hold rows): 9 and 1 / 19 and 2; the floor panel of 3 shops (67
weeks): 3 and 3 / 6 and 6; of 10 shops: 0 and 0 / 1 and 1. All fit and generate one row per
entity and period inside the stored window (`test_the_documented_small_panels_fit_and_generate`,
`test_the_small_floor_panels_fit_and_generate`). Neither documented panel stores a spread between entities, under either policy, as at
`a57c1bd` (3 and 9 stores with levels there, fewer than `min_category_support`).

**The five former xfails, with rows counted** (`xfail_numbers.py`, `xfail-numbers-rows.txt`):

| test | `a57c1bd` | entities counted (first round) | rows counted |
|---|---|---|---|
| validation `retail_tx`, seeds 0 to 2 | passed | `panel.range:transactions` fails on seeds 1, 2 | seeds 0 and 2 pass; **seed 1 fails**: `panel.lag1:transactions` 0.937 against 0.901 (distance 0.036, tolerance 0.025; FDR q = 0.05); `panel.peak:traffic` 2.884 against 2.514 (0.138, tol. 0.126) |
| validation `tickets` | passed | `panel.step` fails on seed 0 | passes (3 seeds) |
| validation `branch` | passed | `panel.range:revenue` fails on 3 seeds | passes (3 seeds) |
| `test_panel_entity_heterogeneity_recovered` | slope sd 0.0431 | 0.0360 | passes: 0.0430 (allowed 0.0386 to 0.0578) |
| `test_panel_generation_between_entity_variance` | passes | generated slope sd 0.0369 | slope sd 0.0418 against 0.0494 (passes); **fails** on the regime shift: 2.71 against 4.6 +- 1.2 |

The two that failed in the second round, restated as ruled in the third (see Tests), and why:
- `retail_tx` seed 1: the source's two short stores (4 and 9 rows) no longer contribute
  their own lag-1 autocorrelation to the target (rule 5). The reference rises from 0.878 to
  0.901 and its bootstrap spread halves (tolerance 0.047 to 0.025). The generated value is
  the same as at `a57c1bd` (0.937, 0.936 there), where it also exceeded its tolerance (0.059
  against 0.048) but the wider tolerance kept it within the false discovery rate.
- the regime shift: the test reads the generated cross-sectional mean by position
  (`mean[CP: CP + 30]`), assuming the generated frame starts at the source's first day. With
  rows counted the window starts at the period of the 10th earliest row (2020-01-04, three
  days after the source's first day; the earliest generated row is 2020-01-11), so position
  `CP` is 3 to 10 days after the shift. Read by date the generated jump is 4.361 (4.360 at
  `a57c1bd`; 4.38 in the third round, read over the 30 calendar days on each side).

`test_retail_lifetimes_have_late_openers` (restated in the third round): of `retail`'s 111
stores, 10 start late, 2 of them the short stores with 4 and 9 rows, which count only as a
group (of 2: none). The 8 long late stores are below 0.3.0's guard (`min_category_support`),
so no late share is stored and none is generated (at `a57c1bd` 10 of 111 were stored).

Existing temporal tests, third round (`existing-tests-presence.txt`): 253 passed, 28 skipped,
4 failed, and `test_panel_robustness.py` with `test_panel_presence.py` 52 passed. The four:
`test_golden_generation` (identical hash at `a57c1bd` and `408fe02`; the golden values are
regenerated once after the fix) and the three of
`tests/unit/test_merged_values_note.py` (table model: the note's counts became stored counts
in the fix's `90d3398`; they fail at `a57c1bd` and `408fe02`, and the fix branch updates the
test in `af74228`).

**Decisions 5 and 6**: in the exceptions above.

**What does not move.**
- `research` fits with `temporal=` and fits without `temporal=` under every policy: the same
  file at `a57c1bd` and with rows counted, path by path, and the same generated output (0
  differing cases of 20; `unchanged.py`, `unchanged-a57c1bd-vs-rows.txt`); the same with the data quality record on
  (`unchanged_quality.py`, 0 of 6 differ, `unchanged-quality-a57c1bd-vs-rows.txt`).
- Old formats: `test_0_1_1_panel_fingerprint_loads_and_generates_with_guards` and
  `tests/compat/test_compat_fingerprints.py` pass. The grid: one row per entity and period
  on every fixture, seed and small panel tested.

##### The price: the panel benchmark

`benchmarks/panels/PROTOCOL.md`, unchanged: the seven development panels, seeds 0 to 2,
methods `table`, `panel` and `suggestion`; the branch point's side is the first round's run
(`panelbench-a57c1bd.jsonl`, not rerun; `a57c1bd`'s panel code is released 0.3.0's), this
branch's side was run once after the last code commit that changes what is stored or
generated (third round: `f537f15`; `panelbench-presence.jsonl`, 84 of 84 lines ok;
`bench_compare.py`, verdicts of section 7 in `panelbench-compare-presence.txt`; the later
commit changes description sentences only, and the sections without their description and
the generated frames are byte-identical before and after it on four fixtures). The
suggestion picked `entity` and `period` on every table and seed, so `suggestion` gives the
verdicts of `panel`. Verdicts other than "unchanged", distance per seed (0.3.0 -> now):

| table | better | worse |
|---|---|---|
| co-retail | `acf_lag1` (0.21 to 0.35 -> 0.20 to 0.29), `acf_lags` (0.25 to 0.35 -> 0.25 to 0.32) | none |
| ct-prison (10 facilities in training) | none | `outside` (0.0015 to 0.0172 -> 0.0027 to 0.0209) |
| ebrp-library (10 branches in training) | none | none |
| eurostat-nights | none | none |
| fdic-banks | none | none |
| ny-nursing | none | none |
| tx-beverage | `change_size_logratio` (0.39 to 0.43 -> 0.24 to 0.31), `lifetime_ks` (0.118 to 0.120 -> 0.078 to 0.104) | none |

**The second round's decision and its price.** The second round ruled that an entity with
fewer than `m` rows contributes nothing of its own to any statistic over entities, presence
included; its measured price was `lifetime_ks` on fdic-banks 0.013-0.045 -> 0.083-0.106 and
on tx-beverage 0.118-0.120 -> 0.133-0.151, and `entry` on tx-beverage 0.007-0.031 ->
0.048-0.101. With presence in 0.3.0's form over the counted entities (rule 5a) they are back:
fdic-banks `lifetime_ks` 0.019, 0.043, 0.013 and `entry` 0.006, 0.004, 0.001 (0.3.0: 0.017,
0.045, 0.013 and 0.006, 0.009, 0.003); tx-beverage `lifetime_ks` 0.095, 0.104, 0.078 (better
than 0.3.0) and `entry` 0.019, 0.029, 0.003 (0.3.0: 0.020, 0.031, 0.007); the between-entity
measure `icc` unchanged on both (fdic-banks 0.038 to 0.042 against 0.038 to 0.043;
tx-beverage 0.097 to 0.108 against 0.098 to 0.109; `presence-bench-table.txt`).

**The two 10-entity panels** stay at their branch-point values on the between-entity
measure: `icc` on ct-prison 0.020, 0.084, 0.050 at `a57c1bd` (0.823 to 0.869 with entities
counted), 0.022, 0.080, 0.052 now; on ebrp-library 0.058, 0.087, 0.197 (0.434 to 0.776), now
0.060, 0.087, 0.210 (verdicts "unchanged").

**Costs, with their causes.**
- ct-prison `outside` (generated values outside the training column's range, 0.0172, 0.0147,
  0.0015 -> 0.0209, 0.0196, 0.0027; the holdout itself 0.045 to 0.062), and with it
  `level_ks` (0.200, 0.248, 0.244 -> 0.267, 0.316, 0.244; verdict "unchanged"). Isolated by
  runs that change one line each (`ct-prison-outside-isolation.txt`): ranges from the schema
  as at 0.3.0, no far cells by rank, outages of fewer than `m` rows kept: no change; short
  entities keeping their own values: 0.0172, 0.0148, 0.0015 and 0.200, 0.248, 0.244, 0.3.0's
  values. The cost is rule 5: two or three of the 15 training facilities have fewer than
  `m` rows (`n_entities_with_effects` 13, 12, 14 against 15, 14, 15 at 0.3.0) and no longer
  contribute their own level, so the generated levels are those of the other facilities.
- ebrp-library seed 2 (verdict "unchanged", one seed): `lifetime_ks` and `entry` 0.100 ->
  0.900 since the second round. In that training split one branch opens one month late, so
  the first month holds 9 rows, fewer than `m`; the window (rule 1) starts one month later
  (2013-02-01, 165 months against 166 at 0.3.0, `presence-ebrp-*.txt`) and every generated
  branch starts there, which the benchmark, counting from the calendar's first month, reads
  as ten late entries and shorter lifetimes. At 0.3.0 those 9 rows set the window's start.
  No stored presence statistic differs (late and early shares 0 on both sides, the late
  branch one entity below the guard).
Row realism (`row_lgbm`, `row_hgb`, `row_lgbm_all`), the grid (`dup_share`,
`impossible_share`), rules, cost: unchanged on every table.

**Membership** (section 7 on `max(AUC - 0.5, 0)`, floor 0.01): unchanged on every table, for
entities and rows. Means over the three seeds, entity / row membership AUC, 0.3.0 -> now:
co-retail 0.486 / 0.498 -> 0.485 / 0.497; ct-prison 0.464 / 0.553 -> 0.464 / 0.572;
ebrp-library 0.693 / 0.626 -> 0.700 / 0.618; eurostat-nights 0.487 / 0.491 -> 0.487 / 0.492;
fdic-banks 0.491 / 0.476 -> 0.487 / 0.479; ny-nursing 0.481 / 0.478 -> 0.472 / 0.479;
tx-beverage 0.510 / 0.512 -> 0.508 / 0.510. The first and second rounds' results stay in
`panelbench-tip.jsonl`, `panelbench-rows.jsonl` and their comparisons.

## Consequences

- **What a fit stores and generates now.** Stage 1 changes a fit only where a remainder below
  the minimum exists: such combinations are no longer stored or generated. Stage 2 changes
  every fit under `strict` and `standard`: label frequencies, shares of empty cells and missing
  rates, the stored targets that count labels, cells and empty cells, the support and
  violations of suggested rules, `n_unique` of columns with up to 20 values and
  `pooled_categories` are multiples of the minimum; a column whose rare labels hold fewer rows
  than the minimum has no `__other__`; a column with fewer empty cells than the minimum is
  generated without empty cells; a boolean level of fewer rows than the minimum is not
  generated. Stage 3 changes every fit too: bounds that fewer rows than the minimum broke are
  hard, a few rows decide no type, decimals or step, and the `m - 1` most extreme values of
  every numeric column enter fitted families, moments, scores, latent scores and targets by
  rank, which narrows the stored scale of a small table a little (the summary corrects for
  it; the parametric families do not). Under `research` nothing changes.
- **A fit with nothing below the minimum** (no rare remainder, count, property or extreme)
  still changes where counts are rounded to multiples of the minimum and where the `m - 1`
  most extreme values are brought in by rank: there are always such values.
- **Validation and calibration.** Targets of the fourth form measure a candidate the way their
  reference was measured. The noise floor of a spread target is lower on rank-only values
  (item 13's total: a tolerance of 0.0578 against 0.069), so a small model error that passed
  before can fail. A validation report of an unchanged model can therefore read differently.
  How many sealed targets flip for this reason on the development tables is measured with the
  final arm.
- **Format.** `FORMAT_VERSION` and every schema field are unchanged. Targets of the fourth form
  carry one new parameter, `rank_only`, which readers before 0.3.2 ignore. Files written by
  earlier versions load, generate and validate exactly as before, with the numbers they were
  written with. `provenance.engine_version` in the manifest (`ectype inspect`) says which
  version wrote a file.
- **The price.** Measured once on the 30 development tables after the code was committed
  (protocol part C), see Measurements. Label frequencies rounded to multiples of 10 (20 under `strict`)
  cost most on small tables: on 800 rows a label of 14 rows is stored as 10, one of 15 as 20.
- **What stays as documented behaviour.** The step at the minimum; statistics over at least the
  minimum of rows that move with any row (association targets, quantile grids, leaf moments,
  the forest's leaves), including the stated residual of quantiles crossed by rows; the
  table's row count, column names and declared types.

## Measurements

### Golden values (protocol part D)

Re-recorded once (`42aea1c`), with the documented procedure. `fingerprint_hash` 06c51191… to
43031dc4…; the generated rows (500 rows, seed 7) Parquet bbb58dba… to 2af4e61c…, CSV
b82d839b… to 6ee6c776…. The fingerprint's changes (against stage 1, which did not change it),
by cause:

1. label partition (stage 2): `region` .3825/.315/.215/.0875 to .375/.325/.225/.075, `member`
   .62/.38 to .625/.375, and the frequency and contingency targets;
2. empty cells as stored shares (stage 2): `income` share of empty cells and missing rate
   .1025 to .1 (41 to 40 of 400 rows), the missing-rate target;
3. `n_unique` as stored counts over rank-only values: seven columns, for example 400 to 380,
   61 to 50, 11 to 9;
4. the fresh key start: `sku` 400 to 1,000, and its note;
5. suggested rules judged at `m - 1` violations: on 400 rows `unit_price <= revenue`
   (confidence .998) and `quantity >= 1` (.925) are no longer suggested; the quality summary's
   `relations_checked` 2 to 1 follows;
6. the fourth form (`m - 1 = 9` of 400 values per side by rank): `age` standard deviation
   11.82 to 11.36, `income` 646.8 to 611.3, `quantity` Poisson to negative binomial,
   `unit_price` lognormal to gamma, the encodings' attenuation (`quantity` .816 to .971), the
   selection diagnostics' scores;
7. targets on rank-only values: `quantity` is no longer a rare-level column once its two
   rarest extreme values count by rank, so 22 pair targets on it are built (calibration 43 to
   49, sealed 41 to 57); the values of the moment, correlation-ratio and tail targets (the tail
   level is 0.025 on 400 rows);
8. as consequences: every array of the joint model, its work estimate, and the generated rows.

Fingerprints written by earlier versions load and generate the same rows as before:
`tests/compat/test_old_files_generate_as_before.py` (27 files, hashes recorded with the engine
before this change).

### Development tables (protocol part C)

Stage 1 alone (`base` 03e8e86 against `fix` 88e9441, development records, not published): 30 of
30 tables in both arms; median feature-column AUC 0.682 and 0.692 (a different table is the
median in the two arms; one table moved by more than 0.02, `psam_h50`, 0.640 to 0.616, better);
worst membership AUC 0.556 and 0.539; total fit time +0.7%. The cause of lower sealed pass
counts on four tables (`psam_p50` 1,017 to 961 of 1,178) is not yet diagnosed: the results
lines hold pass counts only, and the per-target read-out is run with the final arm.

All stages (`new` at the final commit): pending.

### Open items

- **The calibration effect test (review item 1).** Restated over 12 data seeds on its own branch, merged into this one
  later; the calibration step that moves the rejection of an ordering from one tail to the
  other is an item for the next minor release.

### Model choices repaired after 0.3.3

The 63 cases in 20 places of a model choice that fewer rows than the minimum tip (below) were
fitted again one by one. About half were not the held-out distinct count: the search for sums
lost `total = a + b`, and the table then had other columns and other models. Repaired:

- **Sums.** The search's sample is taken from the rows without far values, the size of a column
  is read by rank only, and on a table so small that its two cuts take fewer rows than `m - 1`
  those rows are left out at once. Test: `tests/unit/test_below_minimum_sums.py`.
- **The mixed model as a candidate of a count column.** It is left out only where `m - 1` more
  rows on rare values would not bring it in. Test: `tests/unit/test_mixed_candidate_margin.py`.
- **The held-out distinct count** reads the held-out rows on the column's step. Test:
  `tests/unit/test_holdout_distinct_off_step.py`.
- **A count family's tails on all rows.** Where the family is close to all rank-only values,
  its 1% and 99% quantiles are read with a margin of `m - 1` ranks. Test:
  `tests/unit/test_refit_tail_margin.py`. The same margin for the continuous families is not
  taken: on the public development tables it replaced observed values by families that lie
  farther from unseen rows.
- **The period of a single series** found by the FFT must stand without the `m - 1` rows that
  carry most of it. A season that one month a year carries, over ten years or fewer, is
  therefore no longer found: those are at most ten rows. Test:
  `tests/unit/test_season_as_a_peak.py`.

A limit with a margin still has an edge; these repairs move the edges away from the cases
where `m - 1` rows alone decided, and the continuous families' tail check, the check for a
point mass the data do not have, and near ties of two families' scores stay open.

### Open places

Each place measured, not repaired in 0.3.2, with the test that pins it where there is one.

**Measured by a differential test** of 5,408 fabricated cases (a table shape, a kind of
planted rows, fewer planted rows than the minimum, both policies, 150 and 1,000 rows; a place
is a table shape with a kind of planted rows): on 0.3.0, 5,108 cases in 314 places showed a
difference in what is stored or generated; on 0.3.2, 569 cases in 116 places, so 198 places
are closed and none is new. In every one of the 2,536 cases judged by whether plant and control
store the same file, they do on 0.3.2 (on 0.3.0, 2,515 of 2,600 did not). In four of the 116
places more cases differ than on 0.3.0 (26 against 17: 10 against 9, 3 against 2, 5 against 2
and 8 against 4; by class 3 of the joint tree, 2 of the model choices and 21 of the stored
numbers not yet reached, mostly the distinct count). The 569 cases by class (in every one the
planted rows are fewer than the minimum):

- the rule's stated limit, a stored count alone moving one step of `m`: 19 cases in 8 places
  (accepted; see "The rule for counts");
- a model choice that fewer rows than the minimum can tip: 63 cases in 20 places (the held-out
  split's distinct count 37 in 11, a family's acceptance test 7 in 3, other choices 19 in 11);
- the joint model's tree alone: 35 cases in 21 places (192 cases in 50 places counting every
  case in which a member of the joint model differs beside others);
- stored numbers the rule has not reached: 304 cases in 86 places, by the first member that
  differs (cases / places; places can repeat across members): the distinct count of columns
  with more than 20 values 164 / 57, suggested rules 42 (single rules 30 / 12, the list
  12 / 5), column notes 25 / 18, the selection's diagnostics 21 / 15, the joint model's arrays
  beside other members 23 / 19, generated rows only 14 / 6, marginal grid arrays 11 / 9,
  warnings 2 / 2, a marginal 1 / 1, a calendar diagnostic 1 / 1;
- far rows still read by value: 148 cases in 18 places (see "Far rows" below).

- **A label held by the minimum number of rows** (closed in 0.4 for `standard` and `strict`, see
  "A label the tree splits" below; what follows is the measurement of 0.3.2). It is stored; it is generated where the
  model's groups each hold at least the minimum of its rows, and otherwise it is not. Over the
  30 development tables (a label counts when no row of nine generated samples holds it although
  its stored share expects at least five rows in each; measured on 0.3.2 at 3 threads, the four
  tables whose fit differs from the measured arm again at 3 and 8 threads, alike), under
  `standard` 61 of 18,290 stored labels in 41 columns of 16 tables are generated in no row
  (labels of 10 to 83 rows; in the median table 0.0219% of the rows hold such a label; at most
  11 of 148 rows: on that table one label held by 11 rows); under `strict` 75 of 15,232 in 47
  columns of 15 tables (labels of 20 to 176 rows; median 0.0229%, at most 180 of 5,488 rows).
  Released 0.3.1 on the same tables generates 35 of 18,293 stored labels in no row under
  `standard` (19 columns of 8 tables; labels of 1 to 83 rows) and 44 of 15,224 under `strict`
  (25 columns of 10 tables), and under `research` 41 of 37,552 stored labels in 25 columns of 6
  tables are generated in no row on 0.3.1 and 0.3.2 alike (table by table the same; labels of
  1 to 26 rows). Tests: `tests/statistical/test_lone_value.py`,
  `tests/statistical/test_rare_level_beside_rare_columns.py` and
  `tests/unit/test_chain_split_labels.py`.
- **A numeric column whose values pass the family's acceptance test.** Under `standard` and
  `strict` it is generated from the fitted family and not from its observed values;
  `research` keeps the observed values. Measured by detection AUC (0.5 is best; median [min,
  max] over 9 runs; released 0.3.1, then 0.3.2; equal at 3 and 8 threads) on two of the 30
  development tables: `noaa-mauna-loa-co2-monthly`, `standard` 0.5721 [0.5304, 0.6088] to
  0.959 [0.6562, 0.9693], `strict` 0.6532 [0.5779, 0.6799] to 0.911 [0.6992, 0.9721];
  `census-county-agesex-2023`, `standard` 0.76 [0.7428, 0.7705] to 0.8534 [0.7451, 0.9303],
  `strict` 0.7649 [0.7394, 0.7747] to 0.856 [0.7585, 0.9261]. Under `research` both engines
  read the same (0.5389 [0.5154, 0.6049] and 0.7441 [0.731, 0.7622]). Test:
  `tests/statistical/test_family_replaces_observed_values.py`.
- **Closely spaced events of a panel.** Under `standard`, the event process's gamma fit reads
  the values of its smallest and largest gaps, so fewer than the minimum of closely spaced
  pairs move its stored shape and scale slightly (shape 0.793609 against 0.795984 with 9
  pairs); under `strict` they are equal. Test:
  `tests/panels/test_readings_rows.py::test_a_close_pair_of_events_sets_no_spread_of_tied_times`
  (a strict expected failure).

- **The chain's order of identical pseudonym columns.** Stored partitions are multiples of the
  minimum, and equal counts cannot all be rounded alike (two parts of 15 of a total of 30
  under `standard`: 10 and 20), so a tie goes by the label order. Three columns with the same
  groups of rows but other label names (a company, a name and a phone pseudonym) then store
  slightly different partitions, and the chain's ordering gains differ by 5.3e-6 (name and
  phone 0.016525443, company 0.016520141): company is ordered last. No row decides it, the
  label names do. On the test's table of 20,000 rows (`standard`) the cramers_v of the
  three columns with `trade_code` is 0.4853 against 0.5504 for the same columns as ordinary
  categoricals (0.065 apart; 0.0006 on 0.3.0), company's with `region` 0.3803 against 0.4190.
  A tie-break by a rounded gain is not taken: a rounding edge moves the tie, it does not
  remove it. Test: `tests/integration/test_pseudonym_columns.py::
  test_dependence_is_kept_as_well_as_by_an_ordinary_categorical` (an expected failure with
  this case). `research` stores unrounded partitions and is not affected.
- **A rare level beside other rare columns** (closed in 0.4, the same repair). In a table of six columns of one value (a
  number, a whole number, a text, a date, a timestamp and a boolean), each held by its own 10
  of 1,000 rows under `standard`, the joint model generated no filled cell of 20,000 in the
  whole-number and the timestamp column (three seeds; 200 asked) and 182 to 221 in the other
  four; with 20 rows and more, and under `strict`, every column kept its share. It is not the
  indicator's: six ordinary boolean features true on the same rows lose the same two levels
  (0 of 20,000 in three seeds) from commit `a8643a8d` on, the 0.3.2 work before the indicator,
  while 0.3.0 and 0.3.1 generate them at their share (201 to 232). In tables of 20,000 rows
  the same holds for three of the six levels held by 10 rows and one held by 20; one level
  (`strict`, 20 of 20,000 rows) is not generated by 0.3.0 and 0.3.1 either. Measured on one
  Linux machine at 3 and at 8 threads alike. Tests:
  `tests/statistical/test_rare_level_beside_rare_columns.py` and, for the columns of one
  value, `tests/statistical/test_lone_value.py::
  test_at_the_minimum_the_level_is_generated_at_its_share` and
  `test_the_neighbour_of_one_value_is_generated_at_its_share`.
- **A column of one value plus empty cells under `research` (a known limit of `research`).**
  It is generated as released:
  the value in every row, without its empty cells. The indicator under `research`, built
  from one filled row (`de939321`), generated no filled cell for a column of one value
  filled on 1 or 2 of 1,000 rows (five seeds of 20,000 rows; 20 and 40 asked), where 0.3.0
  and 0.3.1 write the value into every row; it was reverted. Tests:
  `tests/statistical/test_rare_level_beside_rare_columns.py::
  test_research_generates_the_value_of_one_or_two_filled_rows` (as released) and the strict
  expected failures under `research` in `tests/unit/test_constant_keeps_empty_cells.py`.
- **The joint model's tree.** The chain's tree of another column splits on a label's bins and
  moves with any row: one row of a new label among 50 labels of 20 rows changes 26 stored paths
  of the joint model (3 leaves against 7), while the label's own stored frequencies are equal.
  A structure that fewer than `m` rows change is not a statistic over at least `m` rows. Test:
  `tests/unit/test_below_minimum_structural.py::test_a_few_new_labels_leave_a_category_by_full_content`
  (a strict expected failure). Read again for 0.4: the tree is not the test's only cause. With
  every tree pruned to a single leaf, 11 stored paths still differ under `standard`: numbers
  over all rows that a moved row moves (the label's leaf shares and tilt, a calibration
  frequency, the association strength 0.0808 against 0.0812, the sealed targets, the count of
  tree-growing passes). And no rule that lets the data choose a tree can be blind to every
  change of fewer than `m` rows: two tables with different trees are joined by a chain of
  tables that differ in one row each, and the tree changes somewhere on it. A margin on the
  pruning makes such changes rarer, not impossible, and costs real structure. Measured on 23
  cases of the differential test whose tree moved and 200 drawn from those it passed (42 trees
  moved in all): 14 still move when a whole tree must gain 10 nats on the held-out rows, 13 or
  12 when every kept branch must gain 5 or 10. The first makes two related columns of 300 rows
  independent (Cramer's V 0.23 in the source, 0.19 generated without the margin, 0.01 with it);
  the second raises detection AUC on five development tables by 0.006 and 0.013. No margin is
  taken.
- **A label the tree splits (closed in 0.4 for `standard` and `strict`).** Cause: a label of
  `m` rows or a little more is split over leaves that each hold fewer; each leaf drops its few
  rows with its rest, so no leaf can draw the label. A second cause, met less often: a leaf can
  draw it, but no row the model draws reaches that leaf (it is reached through another rare
  label that is itself not drawn). Repair, in the chain's fit only (the file's format and its
  reading are unchanged): a label that no leaf with its rows can draw is stored in the leaves
  below the lowest nodes that hold `m` of its rows, at that node's share, whether or not a leaf
  holds one of the rows; a label that the calibration rows (drawn from the model) still get less
  than a tenth of its marginal share of is added to every leaf at that share, which the
  marginal already stores. `research` keeps the released rule: there the same mechanism drops
  labels of one or two rows (a leaf's rest below half of its cell minimum of 5). Measured on
  10 development tables with 3 fit seeds each, `standard`: stored labels generated in no row
  77 before and 40 after, of 11,631 (a label counted once per seed); detection AUC changes by
  +0.0006 on average (-0.012 to +0.013).
- **A label of a column of many labels that is not generated (open).** The 40 that are left are
  on one table and are not the tree's. Two causes: the label is a minority value under every
  key of an entity group, and the group writes each key's one value; or the joint model draws
  the label's scores at their share and the conditional table that decodes a column of more
  than 255 labels (`cpt_tree`) turns them into other labels. The second is also the cause of
  the three labels traced under `research` (9, 11 and 19 rows, on three tables).
- **The number of digits of fresh keys.** Fresh keys start at the next power of ten above the
  largest source key; the largest key is one row's value, so one row decides how many digits
  fresh keys have. What holds beside it: a fresh key never equals a source key, and what a
  reader learns is the number of digits of the largest key.
- **A stand-in drawn again.** A stand-in of a pseudonym column is never a source value: a drawn
  stand-in that equals one is drawn again, so a value held by fewer rows than the minimum can
  change one generated stand-in of the column. The change cannot be traced back to the value
  from the fingerprint.
- **A panel's scale chosen by skew.** The choice between the identity and the log scale is a
  selection on the skew over all cells, so fewer than `m` cells can move it (Exceptions, as
  ruled, item 5).
- **A few fractions in a count column.** Fewer than `m` rows with fractions in a column of
  counts can change the count family chosen. Test: `tests/unit/test_below_minimum_whole.py::
  test_a_few_fractions_in_counts_decide_nothing` and its fast variant (four expected
  failures).
- **A column named `__n__` under `research` (a known limit of `research`).** The fit fails with
  polars' `DuplicateError`, as on 0.3.0: a helper of the categorical fit has that name. Test:
  `tests/integration/test_helper_column_names.py::test_a_column_named_like_the_engines_value_counts_helper`
  (`research`, a strict expected failure).
- **A null row of a categorical column** is coded as `__other__` when the column has a pooled
  level and as missing when it has none. Test: `tests/unit/test_category_codes_nulls.py` (a
  strict expected failure).
- **The quality record's decisions** (ADR-0027): eight checks take a decision one or two rows
  can turn (the named missing-value word; a sentinel above the maximum; -1 as a sentinel; a
  column of numbers made text by a 6th code; a code column by a 50th code; the model of a
  column by a 50th number; the day/month order of dates kept as text; the ordering screen's
  sampled rate). Tests: `tests/quality/test_quality_hardening.py` (eight strict expected
  failures).
- **A panel of fewer than the minimum of entities.** Under a minimum above 1 each entity has
  at least `m` rows and decides what `m` rows may decide (the scale, regimes, slopes, ranges);
  counting entities is a later level (ADR-0029; see "Not done in ADR-0031"). Test:
  `tests/panels/test_panel_value_guards.py::test_one_entity_of_fewer_than_the_minimum_decides_nothing_stored`
  (four strict expected failures).
- **Far rows.** In 148 cases in 18 places, fewer far rows than the minimum change numbers that
  a control with the same rows at the edge of the column's range does not; so what differs is
  the planted rows' magnitude. The cause is not yet traced. A case is counted under each
  of its first six differing members (cases / places): the joint model's stored arrays, cell
  probabilities 72 / 8, atoms' lower and upper edges 45 / 8 each, the tilt 37 / 7, cell atoms
  and offsets 30 / 8 each, the grid 19 / 7, atom shapes 16 / 5, means 15 / 6, standard
  deviations 14 / 6, column distances 14 / 7; beside them the association diagnostics 30 / 6,
  the structure diagnostics 23 / 2, calibration and sealed targets 18 / 4 each, two suggested
  rules 16 / 2 each, a marginal's probabilities 10 / 6 and labels 8 / 4, a column's encoding
  10 / 5, the intraday diagnostics 9 / 2, column notes 9 / 4.
- **Stored numbers the rule has not reached**: the list under "Not done in ADR-0031" (temporal
  suggestions, rows that break an entity group, a sum or an ordering beyond the suggestions,
  the evidence of suggested rules, the distinct count of columns with more than 20 values, the
  coordinates' trimmed rows) and the counts above.

## Exact values the bringing-in stored (0.3.2 and 0.3.3; closed in 0.4)

Bringing in the `m - 1` most extreme values of a column by rank piles them on the `m`-th value.
The granularity target counted the pile as a point mass and stored the value as it stood, so a
fingerprint at `standard` or `strict` held two exact values per continuous column that one row
may own. A target now stores a point mass only for a value that the minimum of rows (of units)
hold in the table as given; the two end values, where the pile is, need `m - 1` rows more, so
that no `m - 1` rows make or take away such a heap. Found by the support audit on the merged 0.4 code; confirmed on the
released packages 0.3.2 and 0.3.3, absent from 0.2.0, 0.3.0 and 0.3.1. Test:
`tests/privacy/test_no_exact_rare_value.py`, which reads every number of a saved file.
