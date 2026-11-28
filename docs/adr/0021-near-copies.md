# ADR-0021: A column that is another column on most rows is a copy, plus a model of where it differs

**Status:** Proposed (2026-11-27), for 0.2. Adds the transform kind `copy` to `model.transforms`; the format version that carries it is set when it is released (see *Format*). Builds on [ADR-0005](0005-structural-transforms.md), [ADR-0008](0008-chain-copula.md), [ADR-0009](0009-orderings-by-dependence.md), [ADR-0011](0011-functional-columns.md), [ADR-0014](0014-sums-and-shares.md) and [ADR-0015](0015-defaults-and-dirty-data.md).

## Context

Real tables often carry a column that is another column with small changes: a current and an original amount that differ on a few percent of the rows, the same quantity in another unit or rounded, a timestamp exported twice, a mailing state next to a state, a code next to its description. The engine computes a column when the relationship holds on every row (functions, ADR-0011; sums, ADR-0014; identities, ADR-0005), and tolerates a few dirty rows by one rule (ADR-0015). A relationship that holds on most rows but not on all was modeled as two dependent columns, and the generated pair agreed far less often than the real one.

**What the engine did, on a fabricated table** (20,000 rows, default `Profiler`, `generate(20000, seed=1)`; share of rows on which the pair agrees):

| pair (rows that differ) | source | generated, before | generated, after |
| --- | --- | --- | --- |
| an amount and a current amount (3%, more often in one segment) | 97.0% | 89.6% | 97.1% |
| kilograms and grams, `round(kg * 1000)` (2%) | 98.0% | 16.4% | 97.9% |
| an amount and its whole dollars (3%) | 96.9% | 86.4% | 96.4% |
| a timestamp exported twice, shifted either way (3%) | 97.1% | 0.0% | 97.1% |
| a state and a mailing state, 50 labels (5%) | 95.2% | 87.1% | 95.3% |
| a code and its description, 200 codes (1%) | 99.1% | 38.2% | 38.1% (not in scope, section 7) |
| a date and the same date as `MM/DD/YYYY` text (2%) | 97.9% | the text column is not generated | the same (section 7) |

The chain copula's copies (ADR-0008, item 4) reproduce part of an exact copy of a continuous column: a copy is drawn through two quantile tables, and lands on the partner's value in most but not all of the rows. Nothing ties a column to another in a different unit, to the same timestamp, or to the same label. A date written as text in a format other than ISO is not parsed by the profiler; it is a structured string, left out of the fingerprint, and absent from the output.

**How common it is.** The 30 tables of the development set (training rows of the development-set protocol: at most 60,000 rows, seed 0) were scanned for pairs of columns that agree on at least half of the rows in which either is filled, with Cohen's kappa against chance agreement of at least 0.5, after one of the fixed transformations of section 2:

| kind | exact on every row: pairs (tables) | up to 2% of rows differ | more than 2% differ |
| --- | --- | --- | --- |
| numbers, same value | 11 (5) | 1 (1) | 11 (5) |
| numbers, another unit or a rounding | 3 (1) | 0 | 2 (2) |
| dates and timestamps, same value | 0 | 0 | 5 (4) |
| categories, same label | 0 | 1 (1) | 1 (1) |
| code and description (one-to-one mapping) | 24 (8) | 17 (4) | 40 (14) |

17 of the 30 tables have at least one pair of the first four kinds, 11 of them a pair that differs on more than 2% of the rows; 21 have a pair of some kind. Another 1,097 pairs in 14 tables are columns of fewer than 30 values that agree on most rows (mostly flags of the two survey tables).

Not all of these were modeled badly. Several are already caught by an exact relationship that the engine applies: a one-part sum of ADR-0014 (a column that equals its total), or an ordering of ADR-0009 (a second date never earlier than the first is a difference whose gap is zero on most rows). Those keep their model (section 4).

Pairs of columns with fewer than 30 values that agree on most rows (flags and codes that are often equal) are a dependence the joint model already reproduces (ADR-0011's rule) and are only counted. Code and description pairs were counted by a separate test (every value of one column has one value of the other on at least 90% of its rows, both ways, with at least three rows per value).

## Decision

### 1. Two forms, one rule

`profiling.copies.detect_copies` looks for a column (the *target*) that is `f(base)` on most rows, for a fixed `f` (section 2). What it becomes is decided by the dirty-row rule of ADR-0015 over the rows on which it is not a copy:

| the rows that differ | form | generated |
| --- | --- | --- |
| none, or few enough for `tolerance.judge` (stray, or isolated) | **computed copy**: a derived column, like a function of ADR-0011 (`current = amount`, `grams = round(kg * 1000, 0)`) | the target is `f(base)` on every row; the exceptions are counted in its notes and not reproduced |
| more (systematic, or more than 2%), and at least `10 x min_category_support` of them | **near-copy**: a `copy` transform (section 3) | the target is a copy where the model says it agrees, its own value elsewhere; about the source's share of rows differ |
| more, but fewer than `10 x min_category_support` | nothing | both columns modeled as before |

This is the engine's rule: a relationship that holds on every row (or on all but a few dirty rows) is applied, and one that does not is modeled as a dependence, never enforced as if it always held. A near-copy is a model of the pair, not a constraint: nothing makes a generated row agree, and no generated row is repaired to agree.

### 2. Detection

**The functions are fixed.** For numbers, dates, timestamps and categories: the base itself. For numbers also `round(base * 10**k, d)`, with `k` in `{1, 2, 3, 6, -1, -2, -3, -6}` and `d` the target's own decimals (another unit, cents and units, thousands), and `round(base, d)` when the target has fewer decimals than the base (a rounding). Nothing is fitted, so detection is a count of equal rows, and the candidates screened are few and named in advance. Dates and timestamps are compared in their epoch units (a date with a date, a timestamp with a timestamp of any unit); a category with a category, as text.

**Screening.** On 1,000 rows drawn with the fit seed (`rng.stream(seed, "copies", "screen")`), every ordered pair of columns of one value domain and every function is compared at once; a candidate that agrees on at least 40% of the sampled rows is counted on every row.

**Evidence.** A candidate is a copy when all of these hold (`profiling.copies`):

- it agrees on at least half of the rows in which either column is filled (`MIN_AGREEMENT = 0.5`, a judgement: "most rows");
- its agreement is far above what the two marginals give by chance: Cohen's kappa against the agreement of independent draws from the two columns' distributions (an empty cell is one more value) is at least 0.5 (`MIN_KAPPA`, a judgement), and the probability of that many agreeing rows under chance agreement, Bonferroni-corrected over the candidates counted, is below 1% (`MIN_CONFIDENCE`, the confidence the constraint suggestions use);
- the agreeing rows hold at least 30 distinct values (`MIN_DISTINCT`, the base rule of ADR-0011). Two flags that are equal on 90% of the rows, or two amounts that are both zero on most rows and agree on nothing else, are not copies: the joint model holds such dependences.

**Empty cells.** Rows where both columns are empty agree. A row where the base is empty and the target is not is a differing row (the near-copy keeps the target's value there). A row where the target is empty and `f(base)` is not cannot be kept by a near-copy (its latent would be empty, which means "a copy"): a near-copy is refused when there are more such rows than `tolerance.stray_limit` (0.5% of the rows), and within it they are generated as copies and counted in the note. The other direction (base and target swapped) is then tried like any candidate.

**Direction and planning.** One base per target, no chains: a column is the target of at most one copy, and a target is never a base. Candidates are taken by the number of agreeing rows, then the fewest target-only empty cells, then the base with the most distinct values (the finer column is the base of the coarser), then the table's order.

### 3. The model of a near-copy

A near-copy is recorded as `TransformSpec(kind="copy", target, inputs=[base], params={latent, scale?, decimals?, source})`. The working frame the models are fitted on replaces the target by its latent `__copy__<target>`:

- **the latent holds the target's value on the rows where it differs, and is empty where it is a copy.** It has the target's own schema (type, decimals, bounds, labels), and is modeled like any column: a marginal of its values, an encoding, and a slot in the joint model;
- **when it differs** is the latent's missingness indicator, which the encoder adds and the joint model fits with every other column (MAR-like, design section 3.9). On the chain copula, the indicator is a column of the chain: its trees learn in which segments, ranges and combinations the rows differ;
- **how it differs** is the latent's marginal and its place in the joint model: the base is one of the columns the latent depends on, so a revised amount stays near its original.

At generation, after decoding, the transform computes `target = f(base)` where the latent is empty and the latent's value where it is filled (`structure.apply_inverse`), in the same pass as the other transforms, in dependency order. A copy of a date that has a weekly calendar (ADR-0012) takes its base's move along, like the target of a difference, and has no calendar of its own.

The alternatives were weaker. A `signed` difference (ADR-0009) models numbers and dates only, and moves the target by a gap, which is what an ordering is but not what a code or a revised amount is. A second model of "which wrong value" was rejected for computed columns in ADR-0011 because it invents errors where the source has none; here the differing rows are not errors but a large share of the source, and the latent is the model of exactly those rows.

### 4. With the other relationships: never claimed twice

Copies are planned after the relationships that hold on every row (or on all but a few dirty rows), which keep their columns:

- **Functions (ADR-0011), sums (ADR-0014), declared derived columns, reference keys (ADR-0013):** neither base nor target. Their columns are computed after decoding, too late to be a base.
- **Transforms and orderings (ADR-0005, ADR-0009):** a column a transform computes or an ordering redraws is never a target. A copy whose base depends on its target through them would close a cycle and is refused. In particular, a second date that is never earlier than the first is an ordering that holds on every row, modeled as a difference whose gap is zero on most rows: that difference reproduces the copy and the ordering, and the copy detector leaves the pair alone. The one exception is a signed difference (an ordering broken by up to 2% of isolated rows, ADR-0015): it guarantees nothing and is itself a model of its target's dependence, so a copy of its target from another column takes its place (on the SF 311 table, a second timestamp that equals the first on 97% of the rows was such a difference from a third, the request time). A copy of the difference's own base is not: the difference already reproduces it exactly, its gap being zero on those rows, and keeps the order of the other rows (a permit issued on the day of application in half of the rows, `tests/statistical/test_date_ordering.py`).
- **Entity groups (ADR-0013):** the base and the target of a copy are never the key or an attribute of an entity group.
- **A computed copy** is a derived column, evaluated after the transforms, orderings and sums: its target may not be an input of any of them (refused, with the reason). A near-copy's target may.

The diagnostics say which candidates were refused for any of these reasons.

### 5. Disclosure

What a near-copy stores beyond what the two columns would store anyway:

- the transform: two column names, a power of ten, a number of decimals;
- the latent: a marginal of the target's values on the differing rows, fitted under the policy exactly like a column's marginal (labels pooled below `min_category_support` rows, at most `min(quantile_resolution, rows / min_category_support)` quantiles, the policy's tail clip, with at least `min_category_support` rows beyond each clipped end), and an encoding;
- the share of rows that differ, as the latent's missing rate, and, in the joint model, how that share varies: in the chain copula's leaves, which hold at least `rare_cell_min` rows each.

It stores none of the rows' values, no row's position, and nothing about which rows differ beyond those aggregates. Rare disagreements are information about few rows, and the policy's thresholds decide what is kept:

| policy | `min_category_support` / `rare_cell_min` | a near-copy needs | a differing value is stored as |
| --- | --- | --- | --- |
| `strict` | 20 / 20 | 200 differing rows | at most 50 quantiles of at least 20 differing rows each, tails clipped at 1% and 99%; a label only when 20 differing rows hold it |
| `standard` | 10 / 10 | 100 differing rows | at most 100 quantiles of at least 10 rows each, tails at 0.5% and 99.5%; a label only when 10 differing rows hold it |
| `research` | 1 / 1 | 10 differing rows | the policy's finest resolution, as for every column under `research` (flagged sensitive) |

**Why this is no less protective than today.** Today the target is modeled as a column of its own, with a marginal over all of its rows. Under a near-copy:

- every label the latent stores is held by at least `min_category_support` differing rows, so by at least that many rows of the target: it is a label the target's own marginal stores today too; a label held by fewer differing rows is pooled (`tests/unit/test_copies.py` checks this under each policy);
- every stored quantile of the latent stands for at least `min_category_support` rows, the rule every stored quantile follows;
- the floor of `10 x min_category_support` differing rows is where the policy stops storing a distribution at all (`disclosure.needs_coarse_summary`, `SUMMARY_CLIP_LEVEL = 0.1`): below it a marginal of the differing rows would be a coarse summary of too few rows, so the pair is not modeled as a near-copy. A table whose pair differs on few rows gets a computed copy (the few exceptions dropped, as ADR-0015 does for every relationship) or the two columns of today;
- a computed copy drops its exceptions, so the output carries fewer rare values than today, not more;
- in generated rows, a copy repeats the generated base: it is no more a source value than the base is.

The membership-inference AUC is measured before and after in *Measurements*. Rates in the diagnostics are coarsened by the policy.

### 6. What is recorded

- **The target's notes**: `a near-copy of 'amount' (a copy): equal on 97.0% of the 20000 source rows where either is filled; where it differs its value is modeled (hidden column __copy__current), and about that share of generated rows differ`, or for a computed copy `computed from 'kg' (copy): round(kg * 1000, 0)` with the dirty-row clause of ADR-0015.
- **`manifest.diagnostics["copies"]`**: `applied` (column, base, form, function, agreement, chance agreement, kappa, rows, the tolerance verdict, the latent) and `not_selected` (column, base, reason: too few distinct agreeing values, close to chance, too few differing rows for the policy, empty cells, claimed by another relationship, a cycle, an input of a transform), and `thresholds`. Written only when something was found or refused.
- **`manifest.model.transforms`** and **`manifest.model.derived`** carry the copies. `ectype inspect` says `current equals amount on 97.0% of rows (a near-copy): amount where the hidden column __copy__current is empty, else that column, modeled as ...`, and the profile report (ADR-0016) lists a near-copy with the computed columns, with the same sentence, the base as its input and the share of rows that differ; the `copies` diagnostics are a section it reads, and their refused candidates appear with the other relationships not applied.
- **Validation.** A near-copy's target stays a feature of the table: its calibration, sealed and holdout targets are built on the source column (never on the hidden latent) and compared on the generated column like any other (`tests/unit/test_copies.py`).

### 7. Scope

In scope: the same value in two number, date, timestamp or category columns; a number in another unit (a power of ten) or rounded to the target's decimals; a timestamp exported twice. Not in scope:

- **A code and its description.** A one-to-one mapping between two different label sets is a lookup table. It is an entity group when the code is a categorical key (ADR-0013, which tolerates a few inconsistent keys), and a plain dependence between two categoricals otherwise. A table of many labels would have to be stored entry by entry, which ADR-0011 and ADR-0013 already decide.
- **A date and the same date as text** in a format the reader does not parse: the text column is a structured string and is left out of the fingerprint. ISO text is parsed by the reader and is then a date pair, in scope.
- **The date of a timestamp**, and units other than powers of ten (inches and centimetres, pounds and kilograms): the grammar has no date-of function, and other factors would multiply the candidates. Neither was found in the development set.
- **A copy of a pseudonym or identifier column**: their values are regenerated; such a pair is not looked at.

### Format

`copy` is a new transform kind. `TransformSpec.kind` is a string, so `manifest.schema.json` does not change; the parameters of the kind are closed (`latent` required; `scale`, `decimals`, `source` optional), and `check_transforms` refuses a malformed one. An engine that does not know the kind refuses to compile the file (`unknown kind 'copy'`), which is the promise of format 0.3 for transforms. The kind needs a format version above 0.4.0; the version is set when it is released, with the other format changes of 0.2, and the manifest's version check (`schema.Manifest._features_need_their_version`) gets a line for it then. `FORMAT_VERSION` is not changed here. A computed copy is a derived column with an expression of the existing grammar and needs nothing new.

## Measurements

Development-set protocol (first 400,000 rows, shuffled with seed 0, at most 60,000 rows, 80% fitted and 20% held out; `Profiler()` with no arguments; `generate(len(train), seed=1)`). Classifier AUCs are the benchmark's `detection` (LightGBM, 5 folds, seed 0) of held-out real rows against synthetic rows: on every column, on the fingerprint's feature columns only, and on the pair's two columns only. Membership AUC is `privacy_suite`. "Before" is the engine at the commit this branch starts from. One shared machine with other jobs running, two threads: fit times are indicative. Agreement is the share of rows, among those where either column is filled, on which the pair is equal.

Of the tables with clear near-copies, four were measured; on two of them every pair turned out to be held already by an exact relationship.

| table (rows fitted x columns) | pair | agreement: held out / before / after | pair AUC: before / after | model after |
| --- | --- | --- | --- | --- |
| SF 311 cases (48,000 x 25) | `closed_date`, `updated_datetime` | 96.6% / 2.7% / 96.8% | 0.703 / 0.656 | `updated_datetime` is a near-copy of `closed_date` (it replaces a signed difference from the request time) |
| hospital cost reports (4,888 x 117) | `Total Assets`, `Total Liabilities and Fund Balances` | 96.7% / 11.3% / 97.0% | 0.537 / 0.516 (three seeds) | near-copy |
| | `General Fund Balance`, `Total Fund Balances` | 94.2% / 13.7% / 94.8% | 0.519 / 0.517 (three seeds) | near-copy |
| | `Total Income`, `Net Income` | 73.7% / 72.3% / 72.4% | 0.513 / 0.506 (three seeds) | a sum (ADR-0014), unchanged |
| | `Number of Beds`, `... + Total for all Subproviders` | 67.5% / 69.9% / 69.1% | 0.565 / 0.544 (three seeds) | a difference (ADR-0009), unchanged |
| SF registered businesses (48,000 x 31) | `dba_start_date`, `location_start_date` | 69.7% / 68.5% / 68.5% | 0.605 / 0.605 | a difference, unchanged |
| | `dba_end_date`, `location_end_date` | 74.4% / 73.4% / 73.4% | 0.697 / 0.697 | a difference, unchanged |
| CT nursing facilities (2,217 x 66) | `Total Licensed Beds`, `Licensed CCNH Beds` | 91.3% / 94.6% / 94.6% | 0.527 / 0.527 | a sum, unchanged |
| | `Licensed CCNH Beds Occupied`, `Total number of patients` | 92.1% / 94.8% / 94.8% | 0.478 / 0.478 | a sum, unchanged |

| table | classifier AUC, all columns: before / after | feature columns: before / after | membership AUC: before / after | fit s: before / after |
| --- | --- | --- | --- | --- |
| SF 311 cases | 1.000 / 1.000 | 1.000 / 1.000 | 0.505 / 0.505 | 70 / 60 |
| hospital cost reports | 1.000 / 1.000 | 0.747, 0.777, 0.778 / 0.778, 0.777, 0.777 (seeds 1, 2, 3) | 0.489 / 0.489 | 231, 239 / 193, 251 |
| SF registered businesses | 1.000 / 1.000 | 0.793 / 0.793 | 0.502 / 0.502 | 53 / 49 |
| CT nursing facilities | 0.857 / 0.857 | 0.773 / 0.773 | 0.525 / 0.525 | 53 / 48 |

What this shows:

- **The pairs are fixed.** Where a pair was not held by another relationship, its generated agreement went from 3% to 14% to within a point of the held-out rows. The engine no longer produces rows in which a balance sheet's two totals disagree nine times in ten.
- **The classifier barely saw it.** The pair AUCs were already near 0.5 on the cost reports (0.52 to 0.55) and moved by about 0.02, within what three generation seeds spread (0.52 to 0.55 before). A tree classifier splits on one column at a time and cannot test `a == b` directly: two continuous columns that are nearly equal but not exactly equal look the same to it as two that are equal. The SF 311 pair moved more (0.703 to 0.656), because the generated timestamps were not near each other before. On every table measured, the whole-table classifier AUC is dominated by other columns (identifiers, addresses, a record number: AUC 1.000 on three of the four) and did not move. On the cost reports the feature-column AUC is 0.767 on average before and 0.777 after, inside the spread of the seeds (0.747 to 0.778 before).
- **Nothing else moved.** On the two tables without a new copy, every number is identical before and after. Membership AUC did not change on any table. Fit times are within the machine's noise; the detection's own time was not measured separately.

**A classifier that can see the relationship.** The benchmark's classifier cannot test `a == b`, so it was run again with two derived features per pair added to the columns it sees: an equality flag (`a == b`, both empty counting as equal) and the difference `b - a` (dates and times as numbers). Same split, the same fits, generation seeds 1, 2 and 3 (the three values are the three seeds):

| table | what the classifier sees | before | after |
| --- | --- | --- | --- |
| SF 311 cases | the pair alone | 0.703, 0.696, 0.708 | 0.656, 0.645, 0.642 |
| | the pair with its equality flag and difference | 0.990, 0.990, 0.990 | 0.656, 0.645, 0.642 |
| | every feature column, with the flag and difference | 1.000 (all seeds) | 1.000 (all seeds) |
| hospital cost reports | `Total Assets`, `Total Liabilities and Fund Balances` alone | 0.524, 0.553, 0.534 | 0.498, 0.521, 0.529 |
| | ... with their flag and difference | 0.968, 0.961, 0.962 | 0.498, 0.517, 0.530 |
| | `General Fund Balance`, `Total Fund Balances` alone | 0.517, 0.524, 0.517 | 0.506, 0.500, 0.546 |
| | ... with their flag and difference | 0.946, 0.947, 0.953 | 0.523, 0.519, 0.565 |
| | `Total Income`, `Net Income` (a sum, unchanged) with flag and difference | 0.527, 0.535, 0.505 | 0.506, 0.508, 0.515 |
| | every feature column | 0.747, 0.777, 0.778 | 0.778, 0.777, 0.777 |
| | every feature column, with the flags and differences of the four pairs | 0.993, 0.993, 0.993 | 0.781, 0.776, 0.780 |

**Why the plain classifier gain is small, said plainly.** The benchmark's classifier (LightGBM on the columns as they are) splits on one column at a time. Equality of two columns is a thin diagonal in their joint, which axis-aligned splits approximate poorly: two continuous columns that are equal on 97% of the rows and two that are merely close look much the same to it. So before this change it scored the cost-report pairs at 0.52 to 0.55, although nine generated rows in ten broke a balance sheet. Given the one feature that states the relationship, the same classifier separates real from synthetic rows almost perfectly (0.95 to 0.99 on the pair, 0.993 on the whole cost-report table); after this change it cannot (0.50 to 0.57 on the pair, 0.78 on the table, where the plain classifier is too). On SF 311 the whole table stays at 1.000 because other columns give it away (an identifier, a timestamp of the extract, a street). Any check that compares the two columns, a person's or a rule's, sees what the derived classifier sees.

So near-copies remove a giveaway that the benchmark's classifier is built not to see, and that a person, a validation rule or a classifier given the pair's difference sees at once. They do it at no cost in privacy, and on the tables measured they are not what keeps the plain classifier AUC high.

## Consequences

**Behaviour changes.**

- With `structure="auto"` a column that is a near-copy of another is generated through its latent: it has no marginal of its own, `mutate` on it is refused with a message that names its base, and `calibrate` leaves it to its base. A column that is a copy on all but a few dirty rows is a computed column, with the consequences ADR-0011 lists.
- A near-copy from another column replaces the signed difference (ADR-0015) of its target; a copy of the difference's own base does not. The structure diagnostics mark that difference `replaced_by`, and the copy's record says what it replaces. Every other relationship keeps its columns.
- `merge` and `interpolate` do not support near-copies (as they do not support entity groups and sums). They stop with an error that names each pair (`fingerprint 0: 'current' is a near-copy of 'amount'`) and the option that fits without near-copies: `Profiler(copies="off")`, `ectype profile --no-copies` (named like `coordinates="off"` / `--no-coordinates`). It turns off copy detection alone; every other relationship is found as before, and the configuration of a default fit does not change (the option is recorded only when it is `"off"`). Supporting a near-copy that two fingerprints share (same base, same function) in a mixture needs the mixture to re-encode the copy latent, which `merge` does today for differences only; it was not built.
- Fingerprints of tables without a copy are byte for byte what they were: the golden file and the saved fingerprints of `tests/compat` are unchanged, and on the two measured tables without a new copy every score is identical.

**Not done, or uncertain.**

- **Code and description pairs** (81 in 18 of the 30 tables) are the largest kind and are not touched here (section 7). Whether ADR-0013 already holds the ones that matter, or a near-copy of a lookup table is worth its storage, is open.
- **The plain classifier gain is small** on the tables measured, for the reason given under *Measurements*; with the pair's equality flag and difference the same classifier drops from 0.95 to 0.99 to about 0.5 on the pairs. The development set as a whole was not rerun.
- **No chains.** A target is never a base, so of three columns that copy each other, two are copies of the one with the most agreeing rows, and a column that copies a near-copy (an amount, its current value, and the current value rounded) is a copy of the near-copy's base where it could have been a copy of the near-copy itself (the fabricated table above: 96.4% where the source has 96.9%).
- **Direction.** Of two columns that copy each other, the base is the one with more distinct values. When one is an "original" and the other a "current" value revised on some rows, the two often hold nearly as many distinct values, and either can win: in the guide's example the current value is the base, on the table below the original is (the two counts tie closely and the table's order decides). No name is read to decide. Whether it matters was measured on the fabricated table of `tests/statistical/test_near_copies.py` (20,000 rows; 5.3% of the rows revised, 25% in one segment and 2% elsewhere, more often for large amounts; a revision multiplies the original by 0.6 to 1.4), fitted with each column forced to be the base:

  | generated (source) | original as base | current as base |
  | --- | --- | --- |
  | rows equal (94.70%) | 94.69% | 94.69% |
  | rows equal in segment a / d (98.14% / 74.79%) | 98.09% / 74.62% | 98.09% / 74.62% |
  | KS of each column's marginal to the source | 0.006 / 0.006 | 0.006 / 0.006 |
  | differing rows: KS of log original to the source | 0.020 | 0.016 |
  | differing rows: median / IQR of current / original (1.017 / 0.408) | 1.012 / 0.424 | 0.995 / 0.342 |
  | differing rows: KS of log(current / original) to the source | 0.033 | 0.077 |
  | differing rows with a ratio inside 0.55 to 1.45 (100%) | 97.6% | 96.0% |

  When rows differ, where they differ, and both marginals do not depend on the direction (the two fits agree on those to within sampling noise; the test checks it). What differs is the size of the revisions: with the current value as the base, the model draws the original given the current, and the revisions come out about a fifth narrower (IQR 0.34 against 0.41 in the source) and a little further from the source's distribution (KS 0.077 against 0.033). On this table the engine picks the original as the base, the more faithful of the two; where it picks the current value instead, the revisions are narrower by about that much. Choosing by names, or by which direction reproduces the revisions better at fit time, was not done.
- **The judgements** (`MIN_AGREEMENT = 0.5`, `MIN_KAPPA = 0.5`, the 40% screen on 1,000 rows, the ten-times floor) were set before the measurements and not tuned on them. A pair near half of the rows is at the edge: the scan found one at 52% (earnings and income in the ACS person table, kappa 0.50), which the rule admits; one at 45% would not be.
- **Empty target cells** where the base is filled are generated as copies, up to 0.5% of the rows; a dedicated state for them would need a second hidden column.
- **Scenarios on the base** move the copies with it (they are recomputed from the generated base); scenarios that change the latent's marginal were not built.
- The format version for `copy` is not set here.
