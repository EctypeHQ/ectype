# ADR-0013: Entity groups and reference keys

**Status:** Accepted (2026-11-26). Part of format 0.4.0, with [ADR-0009](0009-orderings-by-dependence.md), [ADR-0010](0010-pseudonymised-categoricals.md), [ADR-0011](0011-functional-columns.md), [ADR-0012](0012-weekly-calendars.md) and [ADR-0014](0014-sums-and-shares.md): it adds `model.entities`, `model.references` and the column role `reference` to the manifest.

**Amended by [ADR-0015](0015-defaults-and-dirty-data.md):** the two tolerances of this ADR (0.5%, and 2% when the exceptions are confined to a few keys) are now the shared rule of that ADR, with "confined to a few keys" as this feature's meaning of isolated. Nothing changes for entity groups.

## Context
Two shapes of real tables were modeled wrongly, each for want of a concept.

**Attributes of a repeated entity.** A public table of loans (U.S. SBA 7(a), 60,000 sampled rows) repeats the lending bank on every row: its name, street, city, state, ZIP code and registration numbers. Each bank has one of each. The engine modeled seven categorical columns and tied them by pairwise conditional tables, which hold one parent per column and at most 50 parent levels, and by rare-level pooling. With the chain copula, 72.6% of the synthetic rows named a (bank name, city, state, ZIP) combination that no source row has, and 92 of the 127 sealed targets that failed involved these columns. The same shape is a contractor's company, phone and address on every permit, or a hospital's address on every stay.

**Reference keys.** A private table has a column `master_ref`: an integer that points to a parent record. About 820,000 distinct values occur on 2.4 million rows, and 34% of the cells are empty. It is not unique, so it is not an identifier; the engine modeled it as a number, and 24% of the synthetic rows carried a key value of the source, attached to nothing. Its real content (how many rows share a parent, which rows have none, and how both relate to the other columns) was not modeled at all. Nothing represented "a repeating key whose values must not be copied".

## Decision

### Part 1. Entity groups

#### 1. A group is a step after decoding
An **entity group** is a *key* column and *attribute* columns such that each value of the key has one value of each attribute. `profiling.entity.plan_entities` finds the groups (or takes declared ones) and the profiler writes them to `model.entities`. Marginals, encodings and the joint model are fitted and sampled exactly as without them: every column of a group keeps its marginal and its slot in the joint model. After decoding (after the transforms, orderings and calendars, before derived columns), `EntityEncoder` runs each group on the generated rows:

1. **The key follows its anchor** (section 3), when the group has one.
2. **Attributes are read from the key.** A row whose key has an entry in the group's table gets `attribute = table[key]`. Every row of an entity therefore carries that entity's values.
3. **A row without an entry keeps what the model generated**, if that is a value the source rows without an entry hold; otherwise it is drawn again from those rows' distribution (section 4).

The key is what it was: a categorical with its frequencies, its pooled rare levels and its dependence on the other columns. That is the answer to "how well is the entity distribution kept": exactly as well as a plain categorical, because it is one.

Two other representations were built and measured first.

- **Attributes not modeled, with a hidden model for the rows without an entry.** Each attribute left the joint model; a hidden categorical `__rest__<attribute>` took its place for the rows whose key has no entry. Consistency was perfect, but the model of everything else got worse. On the loans table the proxies of the bank (name, city, ZIP code, two numbers) had been predictors for the amounts and flags of a loan; with a single key left, 52 sealed targets that involve no bank column failed, against 35 without any group, and the bank's state, which other columns depend on directly, was reachable only through a 500-level key (359 of 473 sealed targets passed, against 346). A hidden column that exists on one row in twenty is either noise on the other nineteen (no missingness indicator) or adds nine nearly identical indicators to the joint model (with one): that variant passed 277 of 473.
- **A lookup expression** (`lookup(key, ...)` of ADR-0011 in `model.derived`). The grammar's tables are literals in a 2,000-character expression; a table of thousands of keys is an array.

The step after decoding leaves the joint model alone, which is why nothing outside the group moves (ADR-0012 chose the same for the same reason). Its cost is that the model spends a slot on each attribute whose generated value is then mostly overwritten.

#### 2. Acceptance
A detected edge `key -> attribute` needs all of the following, on the rows that have a key. Keys are categorical columns (features or pseudonyms); attributes are categorical, boolean or whole-number columns (a registration number stored as an integer is a label here).

| rule | threshold | why |
| --- | --- | --- |
| it holds | at most `floor(0.005 n)` rows hold another value than most rows of their key (`MAX_EXCEPTIONS`), wherever those rows are | The tolerance of ADR-0009 and ADR-0011: a handful of stray rows is dirt. |
| or it holds for nearly every entity | at most 2% of the rows disagree (`MAX_DIRTY`), and at least 90% of the kept key values are consistent on their own: at most one row of the key, or 0.5% of its rows, hold another value (`MIN_CONSISTENT_KEYS`) | A real directory is dirtier than 0.5%, and not at random: a company has a second phone line, two firms share a name (see the addendum). What separates that from a relationship that is only statistical is *where* the exceptions are, not how many. On the loans table: NAICS code to description 0.73% of the rows with 98% of the codes consistent, bank name to street 0.77% with 94% (accepted; the name is then not chosen as the key, see section 3), bank ZIP code to city 1.3% with 90% (at the limit; accepted and not used, the location number is the better key of the city); district office to borrower state 1.9% with 81%, and bank city to state 3.4% (refused). |
| it says something | with the attribute shuffled over the rows, at least 100 rows would break the function (`MIN_EVIDENCE_ROWS`), and the source breaks it in at most a tenth of that number (`MAX_EVIDENCE_RATIO`) | A nearly constant column is a function of anything. A registration number that 97% of the rows lack is still accepted (about 1,700 rows carry one, so a shuffle breaks the function on roughly that many, and the source on none); a flag set on 12 rows is not. A threshold on the share of rows would have refused the first. |
| there is an entity table to speak of | at least 30 key values are seen `min_category_support` times or more (`MIN_KEYS`), and they hold at least half of the rows with a key (`MIN_COVERAGE`) | Below 30 levels the encoder's conditional tables hold the relationship (ADR-0011 draws the same line). A table that serves a minority of the rows leaves most of the attribute to the model anyway (on the loans table the borrower's ZIP code has 38% of its rows on kept values); this threshold is a judgement, not a measurement. |
| key and attribute are filled together | the kept key values hold at least half of the rows on which the key *or the attribute* is filled (`MIN_COVERAGE` again) | A column that is empty on most rows where the attribute has a value cannot own it, however exactly it determines it where both are present. An applicant who is named on one row in ten, and is then the contractor, does not determine the contractor (see the addendum). |

**How false groups are kept out.** (1) At most 2% of the rows of an attribute are changed by a group, whatever else holds. (2) Above 0.5%, nine kept keys in ten must be functions on their own: a relationship that leaks a little everywhere (a ZIP code and its county, an office and the state of its clients) fails, whatever its total. (3) The shuffle test refuses attributes that are nearly constant. (4) A key needs 30 kept values that hold half of the rows the key or the attribute is filled on. The 2% and the 90% were set on the cases in this ADR, not derived; the loans table has pairs on both sides of each.

Pairs are screened on a systematic sample of 100,000 rows first (dropped at four times the 2% limit) and at most 4,000 pairs are examined. `diagnostics["entities"]` lists what was applied (with the share of exceptions and of consistent keys of every edge) and the near misses (an edge refused with at most 5% of exceptions).

Exceptions are not reproduced: a generated row whose key has an entry carries that entry. The count is in the column's notes.

#### 3. Planning: one key per attribute, chains, and the anchor
- **One key per attribute.** Of the keys that determine an attribute, the one whose table gets the most rows right wins (rows on a kept key value that hold the value most rows of that key hold), then the one with the fewest distinct values, then the first in the table. Edges are settled in that order, and an edge that would close a cycle is dropped.
- **Two columns that determine each other** (a name and a registration number, a company and its phone). Which of them names the entity is judged by the *other* columns both determine: the key is the one whose tables get more of their rows right, summed over those columns. Two banks under one name have two streets, two cities and two numbers, so the street is the key and the name its attribute. A company with a second phone line has one address and one ZIP code, so the company is the key and the second line is dirt. Without other columns to judge by, the direction that gets more rows right is kept (the column with fewer empty cells), then the column with fewer distinct values, then the first in the table.
- **Several keys** in one table get a group each.
- **Nested keys are a chain.** `zip -> city -> state` is two groups, `zip -> city` and `city -> state`, run in that order. A row whose ZIP is too rare to have an entry still gets the state of its city. (The alternative, one flat group under the finest key, loses the coarse link exactly where the fine key is pooled.)
- **The anchor.** A group whose key is not itself looked up may have one anchor: of the columns the key determines, directly or through a chain, the one with the most values among those with at most 64 (`ANCHOR_MAX_LEVELS`). The anchor is **not** overwritten. A column of that few levels is what the conditional tables model best, and other columns depend on it directly (the borrower's state on the bank's state), so the key follows it instead: a row whose key has an entry for *another* anchor value gets a key drawn among the keys of its own value, by their frequencies in the key's marginal (the pooled key `__other__` when no key has that value). Rows whose key is pooled or without an entry are consistent with any anchor value and are never moved, so the share of rows on the pooled key is the model's. Only where the anchor says nothing is it filled in, like an attribute: an empty anchor beside a key that has one takes the key's value, and a row without a key has the anchor that rows without a key have (usually none). (A first version also sent redrawn rows to the pooled key in proportion to its share among the rows of that anchor value; on the fabricated table that raised the pooled share from 21.9% to 24.4%.) On the loans table the bank's state is the anchor of the group of the bank's street.

#### 4. Disclosure and personal data
- **A stored entry is backed by `min_category_support` rows.** `(key, value)` is stored only when that many rows hold exactly that pair, and the entries of one key only as far as that many rows hold all of them together (the entry held by the fewest rows is dropped until the rest are): every stored tuple is backed by that many rows, the rule for a category label. A key below the support minimum has no entry; the key itself is pooled into `__other__` by its marginal, as before.
- **Pooled entities.** Their attributes are neither empty nor one invented entity's. The model generates them, as before, and they are checked against the *rest* of the attribute: the share of each of its levels among the source rows without an entry (a level is listed when `min_category_support` such rows hold it; shares coarsened). A generated value that is not in the rest belongs to entities that have an entry (the name of a large bank beside a pooled bank's key) and is replaced by a draw from the rest, which for a name is nearly always `__other__` and for a state is the states of the small banks. Whole-number attributes modeled as numbers have no rest: they have no pooled level to fall back on.
- **Rows without a key.** When nearly all of them (the same 0.5% tolerance) hold one value of the attribute, usually an empty cell, that is one more entry.
- **Pseudonyms (ADR-0010).** Detection runs on the frame `pseudonymise` returned, so the table of a `pseudonym` key or attribute holds stand-in tokens. The same entity gets one name token, one phone token and one address token on every row, and no source label is stored. Because a token is unique to its value, the mapping between tokens is the mapping between the values they stand for, which the tokens do not reveal.
- **What is new in the file.** The table says which kept levels of two columns belong together. The conditional tables of the encoder already store that for one parent per column, smoothed; the entity table stores it for every attribute, exactly. Under `strict` and `standard` nothing in it stands for fewer than `min_category_support` rows. `research` has a support of 1 and stores every entity, like every category.

#### 5. Modes and declaring a group
`structure="auto"` (the default) detects groups. `"confirmed"` detects none and uses the declared ones. `"off"` disables the feature; declaring a group with it is an error. A group is declared with `Profiler(entities={"bank_name": ["bank_city", "bank_state"]})` or `ectype profile --entity bank_name=bank_city,bank_state`. A declared group is taken as stated (section 2 is not applied; section 4 is), in `"auto"` next to the detected ones.

Columns that have a structure of their own take no part: computed columns (ADR-0011), the targets, inputs and bounds of transforms and orderings, columns with a calendar, user-derived columns and reference keys.

### Part 2. Reference keys

#### 6. A new role, modeled by group sizes
A column with the role **`reference`** is modeled by one number per row, the **group size**: how many rows carry the same key (null where the cell is empty). `profiling.reference.rewrite_references` replaces every key by its group size right after pseudonymisation, before anything is fitted, as ADR-0010 replaces labels by tokens: marginal, encoding, joint model, targets and diagnostics are those of an ordinary discrete column of counts, and no stage that stores something sees a key.

The pseudonym role was not stretched to cover this. A pseudonym keeps levels: values seen `min_category_support` times get a token and the rest is pooled. A parent key seen twice has no level to keep; most of such a column would be `__other__` (73% of the keyed rows of the fabricated column below). What the column has is a repeat structure, and a count per row carries it into the joint model, where it is tied to the other columns like any number, and its empty cells by the missingness indicator like any missing value.

At generation the model draws a size (or an empty cell) per row. After the chunk's rows are accepted, `assign_keys` forms the groups: among the rows that drew size `s`, taken in random order, every `s` rows get one fresh key (one group per size is smaller when the rows do not divide).

**Fresh keys never equal a source key.**

| source keys | generated keys |
| --- | --- |
| integers (also whole-number floats, and text that is all digits) | `start + n`, with `start` the largest source key rounded up to two significant digits: above every key of the source, and the stored number says how long the keys are and no more |
| other text | `<column>_<tag>_<n>`, with a four-character tag drawn at fit time such that no source value starts with the prefix |

`n` is the chunk's row offset plus a number shuffled inside the chunk, so keys are unique across chunks and parallel generation equals sequential generation. A reference column cannot be an input of a derived column or a constraint, like an identifier.

#### 7. Detection is conservative
A column becomes a reference by default only when all of the following hold (`profiling.structural`):

- **Its name says it is a key.** A whole token `id`, `key`, `ref`, `reference`, `fk`, `uuid` or `guid`, or `parent` / `master` with `no`, `number`, `num`, `nbr`, `record` or `rec`; and no token that names a property or a quantity (`type`, `status`, `count`, `amount`, `value`, `date`, ...). `zip`, `product_code`, `parent_income` and `refund` are never caught.
- **It is a whole number, a code or a category** that the personal-data screen did not catch, with at least 50 values and more than 20 distinct ones, not negative, and not an identifier (its values repeat).
- **Most of its rows hold a rare value:** fewer than half of them (`REFERENCE_MAX_REPEAT_SHARE`) hold a value seen `min_category_support` times or more (10 times at least, whatever the policy: under `research`, which keeps every value, the rule would otherwise never apply and no note would be written). A product code, a store number or a ZIP code has levels worth keeping: nearly all of their rows hold a frequent value. A parent record or an order number on its lines has few or none.
- **Its dtype has room** for fresh keys above the source's (otherwise the column is left as it was, with a note).

| policy | a detected column |
| --- | --- |
| `strict`, `standard`, custom | role `reference` |
| `research` (and custom with `sensitive`) | left as detected (a number, a category or excluded), with a note |

`{"role": "reference"}` (CLI `--override col=:reference`) opts any text or whole-number column in under any policy. Any other explicit role, or an explicit `logical_type`, opts a detected column out. With `temporal=` set the default is off: the temporal pipeline has entity keys of its own. The decision does not depend on the size of the table as long as the group sizes do not: the fabricated column is a reference at 20,000 and at 200,000 rows. (A *sample* of a table is another matter: sampling rows thins the groups, and a thin enough sample of any key is unique, an identifier.)

`structure` does not govern roles: like `pseudonym`, the role is part of the structural profile, and `structure="off"` leaves it alone.

### Part 3. Validation, drift, scenarios
- **Entity groups** change values, not columns. Every column has its targets, measured on the generated rows in the calibration, sealed and holdout sections, and its marginal, so `compare`, `mutate`, `calibrate` and the label-free comparison of pseudonym columns (ADR-0010) work unchanged. `mutate` keeps `model.entities`. `merge` refuses fingerprints with entity groups (a table belongs to one source): fit with `structure="off"` to merge.
- **Reference keys** are compared through the lens they are modeled in. `profiling.reference.model_view` replaces the keys of any frame, synthetic or real, by group sizes before a target is measured: in `validate` (all sections; the structural checks see the keys and their dtype), in `calibrate`, and in the samples `mutate` and `merge` measure. No comparison needs a key to match, which is what ADR-0010 does for labels. `compare` needs nothing: both fingerprints store targets on sizes. `run_privacy_suite` leaves reference columns out, like identifiers. `merge` keeps the role and starts integer keys above every component's.
- **Group sizes are counts.** A holdout much smaller or larger than the validated table (outside a factor of two) has other group sizes for that reason alone; the holdout section then compares only the empty-cell share of a reference column and says so.
- **Their sampling noise is not that of independent rows.** Every row of a group holds the same size, so a bootstrap of rows understates the noise of the column's statistics by the design effect of the groups: for a value that is constant within a group, the row-weighted mean group size (Kish), which is the mean of the column. `build_targets` multiplies the noise floor (and with it the tolerance and the interval) of every target that involves a reference column by the square root of that mean. Without it two fingerprints of two samples of the fabricated cases table were reported as drifted on the column; with it they are not, and a table whose groups are split in three still is.

### Schema (`manifest.schema.json`)
1. **`ModelSection.entities`** (new, default `[]`): a list of `EntitySpec {key, keys, attributes, anchor, method, source}` in the order the groups run. `keys` is a text array. An `EntityAttribute {column, values, state, missing_state, missing_value, rest_levels, rest_probs, rest_null}` names two arrays aligned with `keys` (`state`: 1 the attribute is `values[i]`, 2 it is empty, 0 no entry), the entry of a row without a key, and the rest. An `EntityAnchor {column, values, state, missing_state, missing_value}` has the anchor's value per key and the entry of a row without a key. `method` is `"lookup"` and closed.
2. **`ModelSection.references`** (new, default `{}`): column to `ModelSpec`, kind `surrogate_sequence` (`start`) or `surrogate_token` (`prefix`); kinds and parameters are closed.
3. **`ColumnSchema.role` accepts `"reference"`**; such a column has `logical_type: "discrete"`, a marginal over group sizes and an entry in `model.references` (the manifest validator and the compiler enforce it). `physical_dtype` is the dtype the keys are generated in (`String` for an `Enum` or `Categorical` source, whose dtype would list the keys).
4. **Closed.** A reader refuses to compile a group with an unknown method, a key or attribute that decoding does not generate, an attribute looked up twice, a looked-up key with an anchor, or a table that does not match its keys; and a reference with an unknown kind or parameter.
5. **A manifest that declares a version below 0.4.0 may use none of this.**

### Compatibility
- **Files written before this change load unchanged**: both fields default to empty, and their output is byte for byte what it was.
- **A 0.3 reader** drops `model.entities` and `model.references` with a `UserWarning`. Without the groups it generates every column as the model does, inconsistent as before this ADR. It rejects a file with a `reference` column (an unknown role), as it rejects `pseudonym`: it fails closed instead of emitting group sizes as keys.
- **Randomness.** A group with an anchor or a rest draws uniform numbers from the chunk's decode stream (one per row for the anchor, then one per row for each attribute with a rest, in the order of the groups), after the calendars. Reference keys use a stream of their own per chunk and column. Output remains a function of fingerprint, seed, chunk size and chunk index; a fingerprint with neither draws nothing new.

## Consequences

**The fabricated loans table** (`tests/integration/test_entity_groups.py`): 20,000 rows, 2,000 banks with power-law frequencies (249 seen 10 times or more, holding 79% of the rows), a zero-padded bank code and five attributes (city, state, kind, an officer's name and a phone number, the last two pseudonymised), 0.2% of the rows with another bank's city, a region and an amount that depend on the bank. `Profiler(seed=1)`, `generate(20000, seed=3)`. "Before" is the same fit with `structure="off"`. Found: key `bank_code`, anchor `bank_state`, the other four looked up; the same at 200,000 rows.

| | Gaussian, before | Gaussian, after | chain, before | chain, after |
| --- | --- | --- | --- | --- |
| rows with a kept bank code whose city, state or kind is not that bank's (source: 0.17%, the dirt) | 58.3% | 0.06% | 17.7% | 0.06% |
| bank codes with more than one officer token | 89% | 0 | 97% | 0 |
| sealed targets passed | 53/73 | 71/73 | 44/73 | 73/73 |
| calibration targets passed | 34/48 | 45/48 | 36/48 | 48/48 |
| share of rows on the pooled bank code (source: 21.2%) | 21.0% | 21.0% | 21.9% | 21.9% |

The 0.06% that remain are rows of two banks whose city has no entry (their dirty rows left no city with the support), where the city is the model's. No officer name or phone number of the 2,000 banks is in the saved fingerprint or in the output (searched as whole strings and as substrings of every string of the archive, as in ADR-0010), while the search finds the plain state labels.

**The fabricated cases table** (`tests/integration/test_reference_keys.py`): 20,000 rows, `master_ref` on 66% of them, group sizes geometric with a tail to 40 (25% of the keyed rows share a key with ten or more), the kind of a case and its cost depending on the size, standalone cases without a key.

| | before (a number; chain) | after, Gaussian | after, chain |
| --- | --- | --- | --- |
| synthetic rows that carry a source key | 33.4% | 0 | 0 |
| largest difference in the share of keyed rows by group size (1, 2, ..., 7, 8 or more), points | 19.9 | 0.4 | 1.1 |
| empty share (source 34.0%) | 33.8% | 34.0% | 33.8% |
| standalone cases with an empty key (source 100%) | 100% | 35.2% | 100% |
| sealed targets passed | 18/18 | 13/18 | 18/18 |

("Before" is the same fit with the column overridden to `feature`; `Profiler(seed=1)`, `generate(20000, seed=3)`.) The "before" column passes its sealed targets because they describe key values as a number, whose size means nothing. The targets after the change describe the repeat structure, and the Gaussian copula holds its dependence on a category poorly (the missingness indicator against `kind`); the chain copula holds it. That is the joint model's limit, the one "as far as the model allows" refers to.

**The SBA 7(a) loans table** (public; 60,000 rows sampled with seed 0, another 60,000 as holdout, chain copula, `Profiler(seed=1)`, `generate(60000, seed=3)`). Found: the bank's location number is the key of name, FDIC number, street (a pseudonym), city and ZIP code, with the bank's state as anchor; the bank's name is the key of the NCUA number; the NAICS code is the key of its description; the borrower's state follows the project state. The bank *name* is not the key of the rest: 6% of the kept names are ambiguous (more than one street, city and number), and the location number is the better key of every other column.

| | before | after |
| --- | --- | --- |
| sealed targets passed | 346/473 (73.2%) | 394/473 (83.3%) |
| holdout targets passed | 509/714 (71.3%) | 569/714 (79.7%) |
| calibration targets passed | 172/250 | 189/250 |
| failed sealed targets that involve a bank column / that do not | 92 / 35 | 44 / 35 |
| `bivariate.contingency` (sealed) | 71/95 | 93/95 |
| `bivariate.mutual_info` (sealed) | 139/200 | 161/200 |
| `bivariate.cramers_v` (sealed) | 14/34 | 20/34 |
| `bivariate.correlation_ratio` (sealed) | 5/16 | 3/16 |
| synthetic rows whose (bank name, city, state, ZIP) is not a combination of the source | 72.6% | 0.77% |
| ... among rows without a pooled value | 72.5% (40,004 of 55,158) | 0 (of 56,813) |
| fit time (one run each) | 127 s | 112 s |

(A row with a pooled `__other__` value counts as consistent when its other values occur together in the source. The 0.77% that remain are such rows: the key has no entry, and the state, city and ZIP code of a pooled bank are each plausible for a pooled bank but were not drawn together.) "Before" is this branch with entity groups and reference keys switched off and everything else unchanged (it was not run on `main` itself). No column of this table is a reference key. 61 sealed targets were fixed and 13 newly fail: 11 are the mutual information or Cramér's V between a bank column and a loan amount or flag, at 0.050 to 0.066 against a tolerance of 0.05 (0.028 to 0.037 before), and 2 are correlation ratios at 0.125 and 0.128 (0.042 and 0.043 before). They are one effect counted once per bank column: every bank column now has the key's link to the amounts, where each had its own. (With the rules as first committed, before the addendum below, the same run gave 391/473 sealed and 564/714 holdout, with the bank's street as the key.)

**Behaviour changes** (fit again to get them; stored fingerprints generate as before).
- With `structure="auto"`, the attributes of a detected group are consistent with their key in the output, and the source rows that break the relationship (up to 0.5%, or up to 2% when they are confined to a few keys) are no longer reproduced. A key may be drawn again to fit its anchor.
- Under `strict`, `standard` and custom policies, a column that section 7 catches no longer generates its source values as a number or a category (or nothing, when it was excluded as a code): it generates fresh keys with the source's repeat structure. Its targets are on group sizes. `overrides={"col": {"role": "feature"}}` restores the old behaviour.
- `Profiler.config()` has an `entities` entry, the manifest has two new fields, and `validate` reports have `reference_columns` in their header: content hashes change.

**Golden file.** Generated bytes are unchanged (the golden Parquet and CSV hashes are identical); the golden fingerprint hash was re-recorded for the new manifest fields.

**Not done, and open.**
- **Composite keys.** A bank is named by its name *and* its city; neither alone is a key on the loans table, and the group hangs on another column. `(name, city) -> attributes` is not looked for.
- **The usual value of an ambiguous key is all that is kept.** A company with two phone lines is generated with its main line only, and two firms under one name become the larger of the two. The exception counts are in the columns' notes.
- **Dates and measurements as attributes** (an opening date, a latitude) stay modeled on their own.
- **A key excluded as free text is not a key.** A name column with more distinct values than 5% of the rows is excluded before entity detection unless the personal-data screen promotes it (ADR-0010); the group then hangs on another column, or is not found. Override the column to `categorical`.
- **One key carries the entity.** Where the model had several proxies of the entity, each with its own learned link to an amount, the output now has the key's link only. On the loans table 13 sealed targets between a bank column and a loan amount or flag passed before and fail now (see above).
- **Pooled entities are plausible column by column, not as a whole.** The attributes of a row without an entry are checked against the rest one column at a time.
- **A redrawn key forgets its own dependence** on the other columns, apart from what the anchor carries. How many rows are redrawn is not reported (decoding has no channel for it, as for the redraws of ADR-0009).
- **Groups of a reference column live inside one chunk**, and sizes are counts, not shares: a table generated at another size has groups as large as the source's, and more or fewer of them. Members of a group share nothing but the size they drew: a parent's rows are not more alike than other rows.
- **A reference key and its parent table.** In a multi-table fit the declared foreign key is handled by the relational model (it is excluded from the child's own model). A reference column is for a key whose parent table is not part of the fit.
- **Thresholds set on the cases above, not derived:** `MIN_COVERAGE` 0.5, `ANCHOR_MAX_LEVELS` 64, `REFERENCE_MAX_REPEAT_SHARE` 0.5.

## Addendum (2026-11-26): two parties per row, and a dirty directory
The first version of this ADR was run on 200,000 rows of a private permits table. Reference keys behaved as designed (no source key in the output, the empty share and the group sizes kept). Entity groups did not: the table names a *contractor* on half of its rows (company, contact, phone, two address lines, city, ZIP code) and an *applicant* on one row in ten, who is often the contractor. The groups that were adopted hung on the applicant's columns (`applicant_org -> contractor_company`, `applicant_phone -> contractor_phone`, ...), the contractor was no group at all, and 68% of the synthetic rows had another phone than their company's usual one (0.61% in the source).

Three things were wrong, and each is now a rule of sections 2 and 3.

1. **The tolerance refused the real entity.** `contractor_company -> contractor_phone` is broken by 0.61% of the rows, just above 0.5%. A real directory is that dirty, and not at random: a company with a second line, two companies under one name. The second acceptance rule (up to 2% of the rows, at least 90% of the kept keys consistent on their own) is for this. It asks where the exceptions are, which is what separates an entity table with a few ambiguous entries from a relationship that is only statistical; section 2 lists the pairs of the loans table on either side and how false groups are kept out.
2. **A key that was empty where its attribute was filled could own it.** Everything was measured on the rows that have a key, so a column filled on 10% of the rows determined the contractor's columns perfectly, on those rows, and nothing else was in its way once the contractor's own edges had been refused. A key must now hold half of the rows on which the key *or the attribute* is filled. This is also what removes the edges between the two parties: they exist only where both parties are named.
3. **Which of two mutually determining columns is the key** was decided by coverage, then by the number of values. It is now decided by the other columns both determine (section 3): the company, not its phone or its contact, when a second line or a second contact is all that separates them; the finer column when the coarser one is ambiguous in every other attribute as well.

Two smaller changes came with it. An attribute picks the key whose table gets the most rows *right* (coverage minus exceptions), not the one that merely covers the most. And the anchor is filled in where it says nothing (an empty anchor beside a key that has one; a row without a key): before, a generated row with a contractor and no trade lost its contractor to the pooled key, which raised the pooled share by 1.6 points on the table below.

*Groups with a key and no attribute* in the first manifest (`snapshot_sha256`, `permit_class`) were groups of a key and its anchor: the manifest has them under `anchor`, not under `attributes`. They are kept (the key follows the anchor), and `ectype inspect` and the profile output now print the anchor.

**The fabricated two-party table** (`tests/integration/test_entity_two_parties.py`): 40,000 permits, 3,000 contractors with power-law frequencies named on half of the rows, an applicant on 10% of the rows who is the contractor on 70% of the rows that name both; 3% of the contractors have a second phone line and 3% a second contact (on a fifth of their rows), 2% share a sister company's number, 0.2% of the cities are mistyped. Names, phones and address lines are pseudonymised by the detector of ADR-0010; cities, ZIP codes and the trade are plain categories. `Profiler(seed=1)`, `generate(40000, seed=3)`, a second draw of 40,000 rows as holdout; "before" is `structure="off"`. Found, with both joint models: `contractor_company` is the key of contact, phone, both address lines and ZIP code, with the trade as anchor; the ZIP code is the key of the city; no group has a column of the applicant, and none ties the two parties.

Share of the rows with a kept company whose attribute is not the usual one of that company (rows on the pooled company are left out: they are many companies):

| | source | Gaussian, before | Gaussian, after | chain, before | chain, after |
| --- | --- | --- | --- | --- | --- |
| phone | 1.01% | 47.6% | 0 | 26.3% | 0 |
| contact name | 0.61% | 48.5% | 0 | 26.9% | 0 |
| address line 1 | 0 | 43.1% | 0 | 27.0% | 0 |
| ZIP code | 0 | 53.5% | 0 | 36.1% | 0 |
| city | 0.22% | 60.1% | 0 | 37.9% | 0 |
| trade | 0 | 34.9% | 0 | 15.5% | 0 |
| sealed targets passed | | 215/343 | 264/343 | 289/343 | 333/343 |
| holdout targets passed | | 224/381 | 266/381 | 321/381 | 369/381 |
| share of the rows with a contractor that are on the pooled company | 22.0% | 22.2% | 22.2% | 22.2% | 22.2% |

The second lines, second contacts and mistyped cities are not reproduced (0 against 0.2 to 1.0% in the source). One company token has one phone, one contact and one address token on every row; more than 97% of the rows on the pooled company have the pooled phone token (Gaussian copula; the rest are small firms on a sister company's number, as in the source); and none of the 14,477 real names, phones and address lines is in the saved fingerprint or in the output.

**A note on measuring this.** In synthetic rows the pooled key `__other__` stands for every rare entity at once, so its attributes legitimately vary. A consistency rate that counts `__other__` as one key has a floor of about the pooled share times the spread of the attribute among rare entities; leave those rows out, as above.

**Not verified.** The private table itself: the rules were changed on its reported statistics and on a fabricated table of the same shape. Whether its company column passes the second rule depends on how many of its frequent companies are ambiguous (more than one in ten and it is refused, with the reason in `diagnostics["entities"]["not_selected"]`). The 2% and 90% limits rest on the pairs of one public table and one fabricated one.

## Addendum (2026-11-26): together with sums (ADR-0014)
[ADR-0014](0014-sums-and-shares.md) (`model.sums`) was written on another branch at the same time; this is what holds once both are in.

- **Order after decoding:** transforms and orderings, calendars, sums (all inside the structured encoder), then the entity groups (which wrap it), then repairs, constants, derived columns and constraints; identifiers and reference keys are written last, on the rows that were accepted.
- **Each structure keeps to its own columns.** A column that takes part in a sum (total or part, computed or scaled) is not a candidate for a key, an attribute or an anchor, like the columns of transforms, orderings and calendars; declaring one as an attribute is a `ProfilingError` that says so. A sum's candidates are columns with the role `feature`, so a reference column is never in a sum. No step can therefore undo another. (The compiler rejects a group whose key or attribute is a column a sum computes; a hand-written manifest that makes a scaled part an attribute is not rejected, and the group, which runs later, would win.)
- **Tested together** (`tests/integration/test_post_decode_steps_together.py`): a fabricated table with a calendar, a three-part sum, an entity group with an anchor and a reference key, under the Gaussian and the chain copula. On every generated row the sum is exact, the group's attributes are their key's, no key of the source appears, and the weekly pattern holds; `validate` with a holdout passes its structural checks (the `sums` check among them) and compares the reference column by group sizes; a fingerprint survives save and load, generation is deterministic, and parallel generation equals sequential generation in chunks. `mutate` (also a request on the total) and `calibrate` keep all four. `merge` refuses a fingerprint with entity groups and, by ADR-0014, one with sums, each with its own message; two fits with `structure="off"` merge, and the reference keys of the mixture are fresh.
- **The golden fingerprint hash** was recorded again for the merged manifest (it has the fields of both ADRs); the golden Parquet and CSV hashes are unchanged.

## Addendum (2026-11-26): a key of contacts and the company behind it (open)
On the private table of the first addendum the revised rules found the contractor, with the *contact name* as the key and the company as one of its attributes. Phone, contact and company are then consistent, but the ZIP code and the city are off the company's usual value in 4 to 5% of the synthetic rows (under 1% in the source).

The cause, reproduced on a fabricated table (2,000 companies; the 400 largest have several contacts, and a third of those a second office): the company is not accepted as a key of the ZIP code (too many frequent companies have two offices), so the ZIP code hangs on the contact. A row of a frequent company whose contact is rare has no entry under its key; its company is kept as the model generated it, and its ZIP code likewise, each plausible on its own and unrelated to the other. On the fabricated table the ZIP code was off the company's usual one in 2.3% of the rows whose contact has an entry (3.7% in the source: the second offices) and in 92% of the 4,948 rows whose contact has none.

Not fixed. What it needs is a second key for an attribute: read it from the first key that has an entry (contact, then company), with the second table built from the rows the first does not serve, where the company may well determine the ZIP code. That is a change of the planner and of the format, not a threshold.
