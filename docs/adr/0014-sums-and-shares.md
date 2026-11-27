# ADR-0014: A total and its parts are one model: the total and a composition

**Status:** Accepted (2026-11-26). Part of format 0.4.0, with [ADR-0009](0009-orderings-by-dependence.md), [ADR-0010](0010-pseudonymised-categoricals.md), [ADR-0011](0011-functional-columns.md) and [ADR-0012](0012-weekly-calendars.md): it adds `model.sums` to the manifest.

**Amended by [ADR-0015](0015-defaults-and-dirty-data.md):** how many supporting rows may break a detected sum (rule 2 below) is now the shared rule of that ADR (0.5% wherever they are, up to 2% when they are isolated), and the columns a sum computes carry a note with the share found. With the chain copula as the default joint model, compositions of repetitive parts are `split` by default.

## Context
Tables of counts and amounts are full of sums: a county's population and its age bands by sex, the residents of a facility by sex, age, marital status, race and payer, a subtotal of a financial statement and its lines, percentages that add up to 100. Up to now Ectype could state `c = a + b` over exactly three columns ([ADR-0005](0005-structural-transforms.md)), and found it through the constraint suggestions, whose budget a wide table spends on orderings before it reaches a single triple. Everything wider was a set of separate columns, related only through the joint model.

On three public tables (80/20 split, chain copula; the protocol is under *Consequences*) that gave:

| table | sealed targets passed | weakest families |
| --- | --- | --- |
| county population by age and sex (15,720 x 96) | 468 / 706 = 66.3% | mutual information 89/200, Kendall 121/200 |
| nursing facility registry (2,771 x 66) | 331 / 612 = 54.1% | Kendall 56/149, Spearman 18/44, mutual information 116/200 |
| hospital cost reports (6,109 x 117) | 797 / 921 = 86.5% | Kendall 150/193, mutual information 151/200 |

None of the sums of these tables held on every synthetic row (the shares of rows are in the table under *Consequences*). And a part is never larger than its total, so the suggestions offered dozens of orderings between the count columns, and the planner turned some into `difference` transforms: `female = residents - gap`, and `aged 85 to 94 = white - gap`, because that ordering holds too. The standard deviation of `aged 85 to 94` came out at 40.3 for 22.1 in the source.

## Decision

### 1. Three ways to compute a sum
A sum is recorded in `manifest.model.sums` as a `SumSpec` and computed after decoding, so it holds on every generated row. What is computed is its `mode`.

**A total and a composition (`split`, `scale`).** The total is generated first: it is modeled, or computed by another sum. Each part has a weight; the weights of a row are scaled to add up to 1 and the total is allocated to the parts.

- **Whole numbers that add up.** The total is allocated in units of `10 ** -decimals` by the largest-remainder rule (`profiling.sums.allocate`): each part gets the whole units of `total * weight`, and the units left go to the largest fractional parts. The parts add up to the total exactly, and each is within one unit of its exact share.
- **Zeros.** A weight of zero is a part of zero. A part that is zero in most rows has a point mass at zero in its model, which the `mixed` marginal ([ADR-0007](0007-mixed-marginals.md)) keeps exactly.
- **A row whose weights are all zero** is allocated by `fallback`, the mean share of each part.

The two modes differ in what the weight is.

- **`split`: the weight is the part's share of the total**, a hidden column `__share__<part>` that is modeled **in place of the part**. The share has the marginal, the encoding, the missingness indicator and the slot in the joint model; the part has none. That every part scales with the total then holds by construction, whatever the joint model keeps, and the shares still sit in the joint model next to every other column: a facility's payer mix depends on its type. One part needs no share (it is a copy of the total); of two parts only the first has one and the second is the remainder; of more, every part has one.
- **`scale`: the weight is the part's own decoded value.** The parts stay modeled columns, with their own marginals (tails, heaping, mean and spread), and the allocation is a correction: small where the joint model holds the dependence between the parts and their total, since the decoded parts then nearly add up already.

**Which of the two.** `scale` is the rule: every part keeps the model it would have without the sum, and nothing about it has to be argued. `split` replaces that model, and is used only where it was measured to do better: with the chain copula, for parts whose values mostly repeat. The measure is taken on 1,000 sampled rows: the share of the values of the median part that occur more than once; at 0.8 or more the sum is a `split`. A column of small counts and zeros is mostly ties, and the chain copula keeps little of the dependence between two such columns, so the dependence that matters most (both grow with the total) is better put into the arithmetic.

Both modes were built and measured on the public tables, with the chain copula (sealed targets passed, every composition forced to one mode):

| | `split` everywhere | `scale` everywhere | repeated values of the median part |
| --- | --- | --- | --- |
| nursing facility registry | 433 / 612 = 70.8% | 348 / 612 = 56.9% | 0.97 to 0.99 |
| county population | 662 / 706 = 93.8% | 684 / 706 = 96.9% | 0.03 to 0.56 |

On the registry `scale` leaves the rank correlations between the parts where they were (Kendall 63/149 for 56/149 before, 105/149 with `split`); on the counties `split` costs the parts their spread (holdout mean and standard deviation 81/93 for 93/93 with `scale`). These four runs were made before rule 5 of section 2 was added. The threshold sits in the gap between the two tables and has no other calibration; a table in between has not been measured.

With the Gaussian copula `split` did not help. On the fabricated table of *Consequences*, whose parts are small counts, the sealed rate was 90.3% with `split` and 91.8% with `scale`, and `split` lost most of the dependence of the payer mix on the facility type: the share of Medicare residents by type (0.05, 0.14 and 0.60 in the source) came out at 0.35, 0.20 and 0.30, for 0.04, 0.19 and 0.47 with `scale`. A Gaussian copula gives a categorical column one score, ordered by the numeric column it is most associated with; among shares that is another column than among counts, and the mix of three types is monotone along one ordering only. The other joint models have not been measured and get the rule.

A third representation of a composition was compared with these two in a simulation (the parts of four partitions of the registry, redrawn from a Gaussian copula with their empirical marginals): k - 1 conditional fractions (stick-breaking) reproduced the parts no better in any case and usually worse (mean Kolmogorov-Smirnov distance 0.021 to 0.066 for 0.019 to 0.025 with normalised shares), make the result depend on the order of the parts, and model a rare part as a fraction of a remainder that is usually zero. The same simulation ranked `scale` above `split` on the registry, the opposite of what the chain copula then did: a simulation with an ideal copula does not decide this, which is why the two modes were measured in the engine.

**`sum`: the total from its parts.** `total = sum(sign * part)`, rounded to the total's precision; the total has no marginal. It is used where a composition does not exist, because a part can be negative (a subtotal with an allowance stored as a negative line), and where the parts are already computed: the second margin of a two-way table.

A total that is computed is whatever its generated parts add up to. That is safe when the parts move together, and wrong when the total is a small difference of large parts, or is empty exactly when all of them are. So, as [ADR-0009](0009-orderings-by-dependence.md) does for a difference, a detected `sum` is adopted only when the total survives it: the parts are redrawn with the dependence their rank correlations can carry, added up, and compared with the real totals (`profiling.sums.sum_dependence`); the Kolmogorov-Smirnov distance must stay within the limit of ADR-0009 (0.03 plus sampling noise). Otherwise the total keeps its own model and the sum is reported as not enforced.

A `SumSpec` also carries:

- `constant` in place of `total` for parts that add up to a number (percentages to 100, proportions to 1);
- `rounding`: `"exact"` (the allocation above) or `"independent"` (each part is `total * weight` rounded on its own, as published percentages are; the sum then holds within `tolerance`, half a unit of the last decimal per term);
- `zero_as_null`: the columns of the sum in which an empty cell stands for zero, as in a statement that leaves a zero line blank. A null input counts as 0, and a computed 0 is written as null.

### 2. Detection
Candidates are the numeric feature columns that are neither user-derived nor computed from another column (ADR-0011). A relation `T = P1 + ... + Pk` is **accepted** when all of this holds:

1. **Support.** At least 30 rows have every column present and not all zero. Rows in which all the columns are zero say nothing: two columns that are zero on 99.6% of the rows "add up" to a third on 99.6% of them.
2. **It holds on essentially all of them.** At most 0.5% of the supporting rows may break it (`floor(0.005 n)`), the tolerance of ADR-0009 and ADR-0011 for dirty rows. Whole numbers must add up exactly. Decimal columns that do not are allowed the rounding of each term: `abs(T - sum) <= 0.5 * (unit of T + units of the parts)`. That accepts published percentages (three columns with one decimal add up to 100 within 0.15) and nothing looser; whole-number columns get this rule against the constants 100 and 1 only.
3. **Not by coincidence.** The total takes at least 10 distinct values, and once the total is shuffled across the rows (for a constant total: the most variable part) the relation holds on at most 20% of the rows.
4. **Nulls fit.** At most 1% of the rows have one of the columns missing next to another that is present. When more do, the relation is tried again with the empty cells of columns that have empty cells and no zero counted as zeros (`zero_as_null`).
5. **A part stands for enough rows.** A detected part is non-zero in at least `min_category_support` rows; a rarer one is left out, and the rows in which it is not zero count against the 0.5%.

A column that is only correlated with a sum of others (an estimate that is off by a few percent on most rows) fails rule 2. The dirty rows of an accepted sum are counted in the diagnostics and **not reproduced**: the generated rows all satisfy it, for the reason given in ADR-0011.

**The search** is linear algebra on a row sample, then the exact count of rule 2 on every row.

- For a total `T`, the candidates are the columns that fit inside it on 99% of 1,000 sampled rows, each row scaled by its total so that large and small units weigh the same. The least-squares solution of `T = sum(beta * candidate)` is computed, trimmed twice of its 2% worst rows so that dirty rows do not hide the relation. When the candidates are linearly independent the solution *is* the 0/1 vector of the parts, whatever their number: a partition into 40 parts costs one least-squares problem.
- When it is not a 0/1 vector, the candidates are dependent: several partitions of one total, nested totals. Then the largest candidate that leaves a remainder the others can still make up (a non-negative least-squares check) is taken, and the remainder is solved in turn.
- Parts the sample cannot show are added afterwards when they repair the rows in which the found parts fall short (rule 5 applies).
- **Bound.** At most 80 branching steps per search, 8 partitions per total, 48 parts per sum and 4,000 least-squares problems per table (one 1,000 x 120 problem takes a few milliseconds). When the budget runs out the search stops with what it has, and says so in `diagnostics["sums"]["searched"]`. The three public tables (52, 93 and 105 numeric columns) took 441, 1,832 and 860 problems, 2 to 6 seconds each.

**Which sums are computed, and how.** Not every sum that holds can be computed: each column is computed once, and nothing may depend on itself. Columns are visited as totals from the smallest to the largest:

1. *Compositions.* Every partition of the total among the columns that nothing computes yet becomes a composition. Several partitions of one total (residents by sex, by age, by payer) are several compositions of it, each adding up to the same total. A part that was divided earlier keeps its own parts: nested totals.
2. *Sums.* A total without such a partition is expressed over the *leaves* (columns that are not the total of an adopted sum) and computed from them. In a two-way table the age bands are compositions of the population and each band of its sexes; the population by sex is then the sum of its cells, and `population = male + female` follows. When more than one set of leaves adds up to the total, the choice is made after the pass, within the largest tree of compositions that can express it, so that both margins are built from the same cells.
3. A difference between columns that are never negative (`a = t - b - c`, where no larger total was found to divide into them) is **not** computed: from separately generated columns it could be negative.
4. Sets of columns that add up to 100 or to 1 are searched among the columns left.

A sum that holds in the source and is neither computed nor a linear consequence of the computed ones is listed in `diagnostics["sums"]["not_enforced"]` with the reason. This happens when two groupings overlap without nesting. In the county table the bands 5 to 13, 14 to 17 and 18 to 24 cover the same ages as four five-year bands; one grouping is a composition of the population, the other is modeled, and the sums that tie them (`population = under 5 + 5 to 13 + 14 to 17 + 18 and over`, in total and by sex) are the ones not enforced.

### 3. Modes and declared sums
- `structure="off"` detects and computes nothing.
- `structure="confirmed"` computes the sums you declare, and no other. A sum is declared as a hard constraint: `total == a + b + c` (three parts or more, `-` allowed), `a + b == 100`, or the tolerance forms `abs(total - (a + b + c)) <= tol`. It is adopted as a composition when the columns are never negative and nothing computes the parts yet, as a `sum` otherwise, with exact rounding (its constraint is still checked on every generated row), and whatever the data say: it is the user's statement. `c == a + b` between three columns remains the `identity` transform of ADR-0005.
- `structure="auto"` (the default) adopts the declared sums first and then searches. The search does not use the constraint suggestions and runs with `suggest_constraints=False` too.
- **A confirmed ordering or identity keeps its columns.** The columns of a confirmed `a <= b` or `c == a * b` are modeled by the transform of that constraint, so a detected sum neither computes nor scales them. They can still be the total of a composition (`residents <= beds` leaves every partition of `residents` in place), and a total whose parts are claimed that way is added up from them (`sum`).

### 4. With the rest of the structure
- **A column that a sum computes or scales takes no part in a transform or an ordering** (it gets its value after them) and has no calendar. The total of a composition is an ordinary column: it can be the target of a `difference` (residents = beds - gap) or of an ordering by redraw, and the sums run after those, on its final value.
- **The total of a composition is never negative.** The target of a `difference` can come out below zero (`residents = beds - gap` with a small `beds` and a large gap); as the total of a composition it is raised to zero before it is allocated, since its parts are not negative. (A total that a `sum` computes is left as its parts add up, or that sum would break.) In a run on the nursing registry made before this rule, 7 of 2,216 generated resident counts were negative, and their parts with them.
- **Derived columns**, declared or detected (ADR-0011), run after the sums and may read their columns.
- **Fit.** In the working frame the part of a `split` is replaced by its share `part / total`, clipped to `[0, 1]`. Where the total is null or zero the share is unknown; the encoder is given a value drawn from the observed shares there, as for the gap of a difference whose base is null, so a share's missingness indicator means "the part is missing although the total is present".
- **Missing values and suppressed cells.** A null total gives null parts. A part whose weight is missing is null and keeps its mean share of the total: the parts that are present add up to less than the total, as they do in a source row with a suppressed cell. A sum with more than 1% of such rows is not adopted (rule 4); none of the three tables has any.
- **Targets and validation are computed on the source columns**, parts and totals included; a computed column keeps the role `feature`.

### 5. Validation
`validate` gets the structural check **`sums`** whenever the fingerprint records one. For every sum it counts the rows in which the columns are present and not all zero, and how many satisfy it within its tolerance; the check fails unless all do. With a holdout, the same count on the real rows is reported next to it. The check is absolute, like the dtype check: a table generated by Ectype passes it by construction, and a table from elsewhere is told which sum it breaks.

### 6. Disclosure
What a sum adds to the fingerprint:

- **The spec**: the names of the total and the parts, the mode, the rounding rule, the precision, the tolerance, the columns in which an empty cell is a zero, and one `fallback` weight per part. The names say that a relation holds between columns, on at least 99.5% of at least 30 rows; they single out no row, and a detected part is non-zero in at least `min_category_support` rows (rule 5). A `fallback` weight is the mean share of a part over every row with a positive total, rounded to the policy's significant digits.
- **For a `split`, a marginal, an encoding and a missingness rate for each share**, fitted by the code every numeric column goes through, under the same policy: quantile grids of the policy's resolution, tail clipping, and a point mass only for a value held by at least `min_category_support` rows. A share is a ratio of two cells of one row; its model replaces the model of the part and isolates a row no more than that did. A `scale` and a `sum` store no model of their own.
- **Diagnostics**: per sum, the number of supporting rows, and the share of them that break it, the hold rate after shuffling, the share of repeated values and the distance of the dependence test, each rounded to the policy's significant digits. A violation rate times its support is the number of dirty rows, which can be a handful; it says how many rows break the sum and nothing about which or by how much, like the exception rate of ADR-0011.

No cell value, no row and no combination of values is stored.

### Format
`model.sums` (default `[]`) is part of **0.4.0**. A `SumSpec` is `{total | constant, parts, signs, mode, latents, decimals, rounding, tolerance, zero_as_null, fallback, source, constraint}` (`docs/format/README.md`, *Sums*).

- **Closed.** A reader refuses to compile a sum with an unknown mode or rounding, a wrong number of shares, unknown or non-numeric columns, a column computed twice (by two sums, or by a sum and a transform or derived column), a computed column that has a marginal, a computed or scaled column that is the target of an ordering or a calendar or the input of a transform, or a cycle (`profiling.sums.check_sums`, `compiler.plan`).
- **Older files** load unchanged, with `sums` empty. A manifest that declares a version below 0.4.0 must not contain sums.
- **An older reader** treats 0.4 as a newer minor version and drops `model.sums` with a warning. By its compile rules it then refuses a file with a `split` (the shares are encoded columns it has no schema for), generates the parts of a `scale` unscaled and the total of a `sum` as nulls. This follows from the 0.3 rules and was not run against a 0.3 build.

## Consequences
**Protocol.** Each public table is shuffled with `default_rng(0)` and split 80/20; `Profiler(seed=1, joint="chain_copula")` on the train split; `generate(len(train), seed=2)`; `validate(fp, syn, holdout=holdout)`. "Row-sum pairs" counts, over the sums adopted after the change, the rows that have the columns of a sum and are not all zero.

**Public tables** (capped at 60,000 rows; all three have fewer).

| | county population | nursing facility registry | hospital cost reports |
| --- | --- | --- | --- |
| train / holdout rows | 12,576 / 3,144 | 2,216 / 555 | 4,887 / 1,222 |
| sums adopted | 43 (27 `scale`, 13 `sum`, 3 copies) | 7 (`split`) | 9 (2 `scale`, 3 `sum`, 4 copies) |
| row-sum pairs that hold, synthetic, before | 1.6% (no sum on every row) | 32.6% (no sum on every row) | 18.7% (no sum on every row) |
| row-sum pairs that hold, synthetic, after | 100% | 100% | 100% |
| row-sum pairs that hold, holdout | 100% | 99.95% | 100% |
| sealed targets passed, before | 468 / 706 = 66.3% | 331 / 612 = 54.1% | 797 / 921 = 86.5% |
| sealed targets passed, after | 684 / 706 = 96.9% | 423 / 612 = 69.1% | 815 / 921 = 88.5% |
| holdout targets passed, before | 1,118 / 1,362 = 82.1% | 648 / 1,072 = 60.4% | 1,417 / 1,628 = 87.0% |
| holdout targets passed, after | 1,352 / 1,362 = 99.3% | 826 / 1,072 = 77.1% | 1,432 / 1,628 = 88.0% |
| sealed Kendall, before to after | 121 to 200 of 200 | 56 to 91 of 149 | 150 to 164 of 193 |
| sealed mutual information | 89 to 197 of 200 | 116 to 156 of 200 | 151 to 158 of 200 |
| sums found and not enforced | 5 (one overlap of two groupings, seen from five totals) | 0 | 2 (dependence test) |
| fit time, before to after (another job shared the machine) | 203 s to 188 s | 56 s to 45 s | 178 s to 162 s |
| negative cells in the synthetic table, before to after | 5,121 to 0 | 1,101 to 0 | 15,147 to 15,013 (the source has negative lines) |

- On the registry the univariate families did not improve: sealed granularity 34 to 32 of 52, tail 38 to 36, and the holdout mean and standard deviation went from 33 to 25 of 52. A part given by `total * share` has heavier tails than the part when small totals with extreme shares meet large totals; the chain copula keeps only some of how a share depends on the size of its total.
- On the hospital table the dependence test decides the result. Without it (every sum that holds computed) the sealed rate fell to 766 / 921 = 83.2%, below where it started: totals added up from separately modeled statement lines lost their distribution and their pattern of empty cells (co-missing 192 of 200). With it two sums are left unenforced and co-missing is back at 200 of 200.
- `Total Assets = current + fixed + other assets` is not adopted in the hospital table: 12.1% of the rows have one of the subtotals missing next to the others (rule 4).

**The fabricated table** (`tests/statistical/test_sums_and_shares.py`): 12,000 facilities with a size, a resident count, partitions of it by sex (2 parts), payer (5 parts, two zero in 43% and 62% of the rows) and age (4 parts), a nested total, three percentages that add up to 100 within their rounding, 0.2% dirty rows, unrelated columns, and a staffing estimate that is only correlated with the sum of two other columns. `Profiler(seed=0)`, `generate(12000, seed=1)`; "before" is `structure="auto"` without the detection of sums, "separate" is `structure="off"`.

| | Gaussian, separate | Gaussian, before | Gaussian, after | chain, separate | chain, before | chain, after |
| --- | --- | --- | --- | --- | --- | --- |
| rows on which the sex / payer / age sum holds | 7.7% / 2.0% / 4.8% | 3.4% / 3.4% / 7.8% | 100% | 12.8% / 3.2% / 2.7% | 2.3% / 7.6% / 4.5% | 100% |
| rows on which the percentages add up (within 0.15) | 2.3% | 2.4% | 100% | 41.3% | 7.2% | 100% |
| Kolmogorov-Smirnov distance of parts and totals, mean | 0.008 | 0.019 | 0.018 | 0.008 | 0.021 | 0.016 |
| the same, worst column | 0.011 | 0.096 | 0.058 | 0.012 | 0.103 | 0.032 |
| error of the Spearman correlations between the count parts, mean | 0.008 | 0.041 | 0.034 | 0.072 | 0.101 | 0.013 |
| the same, worst pair | 0.025 | 0.284 | 0.116 | 0.177 | 0.392 | 0.048 |
| sealed targets passed (547) | 93.2% | 76.1% | 91.8% | 81.0% | 64.7% | 97.1% |
| holdout targets passed (912) | 90.6% | 77.2% | 92.9% | 82.1% | 66.2% | 97.0% |

The five sums are found and the estimate is not. With the chain copula the four count sums are `split`; with the Gaussian copula they are `scale`, as are the percentages with either (independent rounding: 13% to 22% of the generated rows add up to 99.9 or 100.1).

- **Against what `auto` did before**, every row of the table is better with both joint models. Most of the old damage came from the orderings between parts and totals that became `difference` transforms.
- **Against separate models**, which keep each marginal exactly and satisfy no sum: the chain copula gains on dependence (Spearman error 0.072 to 0.013) and loses a little on the marginals (0.008 to 0.016). The Gaussian copula already held the rank correlations of these columns; scaling the parts to the total costs it some of both (0.008 to 0.018 and 0.008 to 0.034, sealed 93.2% to 91.8%) and gains the sums and the holdout rate. The price of a sum that holds is paid in the marginals, and it is not zero.
- **Dependence on the facility type** (the share of Medicare residents is 0.05, 0.14 and 0.60 by type): with the chain copula four such shares (Medicare, private pay, women, 85 and over) are within 0.06 of the source for every type; with the Gaussian copula the Medicare share is 0.04, 0.19 and 0.47, where separate models give 0.04, 0.16 and 0.55.

**Behaviour changes.**
- With `structure="auto"` the parts of a `split` and the total of a `sum` are no longer modeled columns. `mutate` refuses a request on one and says what to change instead (the total of a split moves its parts along, keeping their shares); `calibrate` skips their targets. The parts of a `scale` are still modeled, and a change of one is then partly taken back by the scaling. `merge` and `interpolate` refuse fingerprints that compute sums.
- The few source rows that break an adopted sum are not reproduced.
- Orderings between a part and its total, or between two parts, no longer become `difference` transforms.
- A detected `c = a + b` between non-negative columns is now a composition (`c` modeled, `a` and `b` allocated) where the suggestions used to give the `identity` `c = a + b` (`a` and `b` modeled). A confirmed `c == a + b` is unchanged.
- The manifest gains the field `model.sums`, so fingerprint content hashes change. Generated bytes are unchanged where no sum applies: the golden Parquet and CSV hashes are identical, and only the golden fingerprint hash was re-recorded.

**Not done.**
- Sums with suppressed cells in more than 1% of the rows, and totals of whole numbers that were rounded separately from their parts.
- Two groupings that overlap without nesting are not both computed; a composition of a *sum of columns* would do it.
- The rule that chooses between `split` and `scale` rests on two public tables and one fabricated one, and on two joint models.
- A total whose parts cannot rebuild it (the dependence test) is left unenforced; no other model is tried for it.
- Weighted sums, products of more than two columns, and sums over rows.
- `merge` of fingerprints with sums.
- The temporal and multi-table pipelines were not examined with sums beyond the existing test suite: a table profiled inside them gets its sums like any other, and what their own models do with the columns of a sum was not measured.
