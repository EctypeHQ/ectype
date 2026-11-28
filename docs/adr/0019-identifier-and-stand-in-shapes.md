# ADR-0019: Identifier and stand-in shapes

**Status:** Accepted (2026-11-27). Adds one optional manifest field, `model.stand_ins`, and optional parameters of the `string_token` identifier kind; files without them load and generate as before. `FORMAT_VERSION` is not changed by this ADR (it is bumped once, at integration, together with the other format changes of the release). Builds on [ADR-0010](0010-pseudonymised-categoricals.md) (pseudonymised categoricals) and [ADR-0013](0013-entity-groups.md) (entity groups and reference keys).

## Context
A first-time-user test of 0.1.0 found three things in the output that a person sees at a glance, and a classifier too:

1. **Identifiers lose their shape.** A key `CUST-004127` was regenerated as `QZXP-581302`: the letters and digits were kept as classes (`AAAA-999999`), the constant prefix was not. The profiler stored the most common shape of the column and nothing else.
2. **One e-mail address per row came out as upper-case strings.** Such a column is unique, so it is an identifier, and it got the treatment of every other text identifier: the most common shape with every letter written `A`. The output was strings like `KQXMBT@WLAPZ.QRV`, at 30,000 distinct domains where the source has about 3,000, and not one at a domain anybody uses.
3. **Rare personal values were one large block of `__other__`.** A pseudonymised column (ADR-0010) keeps a level only when `min_category_support` rows hold it; the rest is pooled and generated as the literal `__other__`. On a table of customers and their companies that was 28% of the rows.

All three are reproduced on a fabricated customer table (`tests/integration/identifier_shapes_table.py`; 50,000 rows, 30,000 fitted, 20,000 held out; every value made up): `customer_id` (`CUST-` and six digits), `email` (one address per row: 60% at five common providers, 25% at 40 employers, 15% at small domains with one to three addresses each), `company_name` and `company_phone` (one phone per company; a power law over 9,000 companies), `sales_rep_name` (300 representatives), and a region, a plan and a spend that depend on the company. `benchmarks/identifier_shapes.py` prints every number of this record.

Three rules stand and decide every choice below:

- a generated identifier never equals a real one;
- under `strict` and `standard`, no real personal value appears in the fingerprint or in the output;
- privacy defaults may only get safer.

## Decision

### 1. Identifier formats

#### What is learned
The values of a text identifier are grouped by their **skeleton**: every letter and digit replaced by one placeholder, every other character kept, so `CUST-004127` and `CUST-000318` share the skeleton `xxxx-xxxxxx`. A group becomes a **format** when it is held by at least `min_category_support` distinct values (10 under `standard`, 20 under `strict`) and by at least 5% of the values (`FORMAT_MIN_SHARE`); at most 8 formats are kept (`FORMAT_MAX`).

Within a format, every position gets a class from all the group's values: digit, upper-case letter, lower-case letter, hexadecimal digit (lower or upper case), or letter-or-digit (upper, lower or mixed case). Then the positions are cut into runs of one kind (digits, or letters, or a mix), split by the punctuation of the skeleton. **A run is a literal only when it is the same in every value of the format**; a run with one varying position is variable as a whole. So `CUST` is a literal, the six digits are a number (the constant leading zeros included), and `INV-2023-00012` keeps `INV`, `-`, the year `2023` and `-`, and numbers the rest.

**The rule that separates a format from a value.** A literal is kept only when every value of a format has it, and a format only when the policy would store it as a category label: `min_category_support` values or more (counted as distinct values, which is stricter than the rows a label needs) and at least 5% of the column. A prefix that every row shares is a property of the column, like its name. A prefix shared by three rows is not stored at all: those rows fall in no format and are generated in the formats that are kept. The share of values in no format is recorded in the notes.

#### What is generated
- **A sequence** when the values of a format are dense (the numbers they encode span at most twice their count, the rule integer identifiers already use, `IDENTIFIER_DENSE_SPAN_FACTOR`): the generated values continue above the largest one. The start is the largest encoded number plus one, rounded up to two significant digits (`CUST-030000` after `CUST-029998`), the rule of ADR-0013's reference keys: it says how long the keys are and no more. Row `g` of the output gets `start + g`, so values are unique across chunks and parallel generation equals sequential generation. A sequence that outgrows the digits of a single-number format keeps counting with one more digit (`CUST-1000000`), which is still above every source value; a format with other variable positions refuses more rows than it holds.
- **Random values in the format** otherwise (keys drawn at random from a large space). Values are a keyed permutation of the format's space, as `string_token` always was. To keep them off the source values, the fit draws a permutation key and checks the source: every source value of the format is mapped back through the permutation, and the key is accepted only if none lands among the first `limit` positions (`limit` is at least a million and at least twenty times the rows; up to 64 keys are tried, and the limit is halved until one passes, down to twice the rows). Generation then draws positions below `limit` only, in an order of its own seed, so a seed changes the values and none can be a source value. The stored key and limit tell a reader which strings are *not* source values, a set of at most `limit` strings in a space at least twenty times larger than the values; they say nothing about which strings are.
- **A space too tight to check** (random four-letter codes over 6,000 rows: no key leaves the first positions free of source values) is not used as it is: its longest variable run is widened by one position, up to three, and the wider format is checked against every source value. The notes say so. A shape a little longer than the source's is a smaller giveaway than a value that could be someone's key.
- Each output row takes a format by a hash of its row number, in proportion to the formats' shares (coarsened to two decimals).
- A column with no format (no group large enough) is generated as upper-case letters and digits of the median length, checked like a random format; the 0.1.0 pattern, which was the most common shape even when only one value had it, is no longer used.

**Never equal to a source value.** A generated value has the skeleton of its format, so it can only equal a source value of the same skeleton, and those are all in the format's group: a sequence starts above the largest of them, and a random value is drawn from positions none of them occupies.

#### What is stored and recorded
`model.identifiers[col]` stays `kind: "string_token"`. Its `params` gain `formats`: a list of `{runs, weight, mode, start | key + limit}`, where a run is `{"literal": "CUST-"}` or `{"class": "digit", "length": 6}`. `length` and `pattern` are kept (the pattern is the first format's shape), so an engine that does not know `formats` still generates the column in its old way. The column's notes say how many formats were found, what each looks like (`'CUST-' then 6 digits, a sequence from CUST-030000`), and the share of values in no format.

Integer identifiers are unchanged (`int_sequence`, see "Not covered").

### 2. E-mail addresses that are identifiers
An identifier whose values are e-mail addresses (at least 90% of them, the share ADR-0010 uses) is generated as e-mail addresses.

#### What is learned
- **The local part's form, never its letters.** Each local part is reduced to its form: letter runs, digit runs and the punctuation between them, with their lengths (`first.last17` has the form *5 letters, `.`, 4 letters, 2 digits*). A form is kept when at least `min_category_support` distinct addresses and at least 0.5% of them have it (at most 64 forms); the rest are generated in the kept forms. No letter, digit or word of a local part is stored: a local part is a person.
- **Its case:** lower case, upper case, or each letter run capitalised, when 90% of the local parts agree; lower case otherwise.
- **Domains.** See the next section.

#### Which domains are kept
The part after the `@` is either a provider that holds mail for many unrelated people or a domain that says where a person works, studies or lives. Only the first kind may appear in the output:

| A domain that is | Under `strict`, `standard` and custom policies | Under `research` |
| --- | --- | --- |
| on the built-in list of public mail providers (`PUBLIC_MAIL_PROVIDERS`: `gmail.com`, `yahoo.com`, `outlook.com`, ...) and held by `min_category_support` distinct addresses | kept, at its coarsened share | kept |
| any other domain (an employer, a school, a small provider, a private domain), however frequent | replaced | replaced |

A replaced domain becomes a **stand-in domain** under `example.com`, a name reserved for examples (RFC 2606), such as `hutamo.example.com`. A replaced domain held by `min_category_support` addresses or more gets a stand-in of its own, with its share: the output keeps the fact that one employer has 6% of the addresses, as a pseudonymised category keeps a level, without its name. The rarer domains are pooled, and the pooled share is spread over fresh stand-in domains with the sizes of section 3. The list is a fixed vocabulary, not a lookup: a provider not on it is treated as a private domain, which errs on the safe side. Under `research` the rule is the same: research changes how finely statistics are stored, and a domain that names an employer is not a statistic.

**What a default fit reveals about an e-mail column that 0.1.0 did not.** 0.1.0 stored the median length of the addresses and the most common character shape (which could be the shape of a single address), and its output held no domain at all. A default fit now stores, and its output shows: the forms of the local parts (lengths of letter runs and digit runs and the punctuation between them, never a character) for up to 64 forms, each held by at least `min_category_support` distinct addresses and 0.5% of them, with their shares to three decimals; whether the local parts are lower case, upper case or capitalised; the names and shares of the public mail providers that at least `min_category_support` distinct addresses use; how many other domains at least `min_category_support` distinct addresses use, with the share of each but not its name; the share of addresses at all rarer domains together; and, for each form, a permutation key and limit that say which strings are not source local parts. Under `research` the support minimum is 1, so a provider used by a single address is named. `Profiler(email_domains="replace")` (CLI `--email-domains replace`) keeps the forms and the case but stores nothing about domains: every generated address is at one reserved domain.

#### What is generated
The local part is drawn in a kept form (by a hash of the row number, in proportion to the coarsened shares): letter runs as pronounceable syllables (consonants and vowels in turn), digit runs as digits, in the column's case. It is a keyed permutation of the form's space, checked against the source at fit time exactly as a random identifier format is (section 1), with the source local parts compared in lower case. A generated address therefore never has the local part of any source address, whatever its domain, so it never equals a source address. The domain is drawn by its share.

#### What is stored and recorded
`params.email` of the `string_token` spec: the forms (run lengths and punctuation, coarsened share, key and limit), the case, the kept provider domains with their shares, and the stand-in domains with their shares (the pooled share and its stand-in count, section 3). The notes give the number of forms, the case, the kept providers and the share of addresses whose domain was replaced.

### 3. Rare values of pseudonymised columns

#### The three options and what each reveals
Measured on the fabricated table (`company_name`, 30,000 fitted rows, 4,643 companies of which 4,331 are below 10 rows and hold 29% of the rows):

| | A. Pool (0.1.0) | B. One stand-in per rare value | C. Fresh stand-ins for the pooled rows |
| --- | --- | --- | --- |
| Levels stored with fewer than `min_category_support` rows | 0 | 4,331 (the policy's minimum broken) | 0 |
| Number of rare values | in the fingerprint (`disclosure_diagnostics.pooled_categories`, exact), not in the output | in the fingerprint and the output | in the fingerprint as before; the output shows only the pooled share |
| Synthetic rows on a rare company (at most 3 rows, all in one region) that carry that company's real region | none (no such rows) | **100%** of 4,435 rows (chance: 21%) | none: stand-ins are not tied to any source value |
| What the output shows | 28.6% of rows `__other__` | every value, tail included | the pooled share, as stand-ins of 1 to `min_category_support - 1` rows |

Option B is excluded. Giving each rare value its own level means storing it with its count, below the support minimum, and letting the joint model learn the rare value's other columns; the measurement shows it then reproduces a rare company's region on every one of its synthetic rows. That is attribute disclosure about the smallest entities, exactly the rows the support minimum protects.

Option C changes only how the pooled rows are written: the model still generates `__other__` for them, with the pooled level's relations to the other columns, and each such cell is then replaced by a stand-in drawn from a pool. Its numbers:

- **The sizes are not learned.** The pool's stand-ins get sizes drawn from a fixed law, `P(s) ∝ 1 / s²` for `s = 1, ..., min_category_support - 1`, the frequency profile of a power-law tail (`SIZE_LAW`). Its mean is 1.84 rows under `standard` and 2.22 under `strict`. The pool holds `round(pooled rows / mean)` stand-ins, rounded to two significant digits. Both inputs, the pooled share and the policy, are in the fingerprint already, and the output of option A shows the pooled share too. **Nothing about the tail is stored or shown that option A did not show**: not the number of rare values, not their sizes, not their relation to the other columns.
- Using the stored number of rare values instead of the fixed law would make the output show it (about 4,331 stand-ins rather than the law's 4,800). It was not done: the number is in the fingerprint's diagnostics, but people share outputs more often than fingerprints.
- **Entity groups stay consistent.** A pooled entity that became a stand-in must not change its attributes from row to row; under option A that was hidden inside `__other__`, under option C it would be visible. Three rules, in this order:
  - When the key of an entity group (ADR-0013) and its attribute both have a pool, a row whose key stand-in came from the key's pool gets the attribute stand-in given by a keyed permutation of the key's pool number: one to one, so two stand-in companies never share a phone.
  - A pooled attribute on a row whose key is a *kept* level gets the attribute stand-in given by a keyed hash of the key.
  - Every column of the group, of groups chained to it (company, then ZIP code, then city) and the group's anchor is taken from a **template row** of the key stand-in: once per run, before the first chunk, the model decodes rows from streams of their own (`(seed, "stand_in", "template", key, ...)`) and keeps, in order, those whose key is pooled, one per stand-in number (reused in turn if fewer are found in 8 rounds); their pooled personal attributes become stand-ins by the first rule. A row whose key became stand-in `j` takes these columns from template `j`. The result depends on neither the chunk size nor the number of workers. (A first version copied them from the first row of the stand-in in the chunk; with 1,500-row chunks a stand-in company then had several cities, `tests/integration/test_identifier_shapes_e2e.py`.)
  A rare company's stand-in has one phone, contact, address and city on every row, as in the source; none of them is a real value.
- **Tokens.** Pool stand-ins have the column's token style. Numbered tokens continue the kept levels' numbers (`company_name_k7q2_0313` after `..._0312`), under a tag that no source value starts with, so no number can be a source value; the zero-padding width now follows the kept levels and the pool, no longer the number of rare values (a small leak of ADR-0010 closed on the way). Shape-style stand-ins (phone numbers) are drawn at fit time, checked against every source value, and stored as a list (at most 50,000; a larger pool reuses them).

**Defaults.**

| | `strict`, `standard`, custom | `research` |
| --- | --- | --- |
| rare values of a pseudonymised column | option C (`rare_stand_ins="expand"`) | nothing is pooled (support 1), so nothing changes |

`Profiler(rare_stand_ins="pool")` (CLI `--rare-stand-ins pool`) keeps option A: the pooled rows are generated as `__other__` and no pool is stored. Option C is the default because it reveals nothing that option A does not (above) and removes a giveaway; it is not safer than A, and it is no less safe. Under `standard` the honest comparison is between A and C: both store and show the same; C writes it in a form that does not stand out.

#### What is stored and recorded
`model.stand_ins` (new, default `{}`): column to `ModelSpec` of kind `rare_pool`, with `style`, `count`, `max_size`, the token prefix, first number and width (or an array of shape-style tokens), and `follows` (the entity key whose pool it follows, or none). The column's notes say how many stand-ins the pooled share is spread over and that their sizes are not learned.

### 4. Validation, privacy tooling, other features
- **Validation** measures categorical targets with policy pooling, so a stand-in of fewer than `min_category_support` rows counts as `__other__` there, as the rare levels of the source did when the targets were built. A synthetic frame is recognised as carrying a pseudonymised column's tokens (ADR-0010, item 18) when at least half of its values are stored labels *or pool stand-ins*.
- **`run_privacy_suite`** leaves identifiers and pseudonymised columns out of every attack, as before.
- **`scenarios.merge` returns to pooling, and says so.** The pools belong to one fit (their numbers continue one fingerprint's tokens, under its tag), and a mixture's pooled level mixes the components' tails, so the merged model has no `model.stand_ins`: its pooled rows come out as `__other__`, as in 0.1.0, and the merged fingerprint's scenario notes name the columns (`the pooled rows of pseudonymised column(s) [...] are generated as '__other__' in the mixture`). `mutate` keeps the pools.
- **Multi-table fits.** Each table is profiled, pseudonymised and given its pools on its own (ADR-0010, item 21). Root tables are generated by the single-table generator. Child tables, which the relational generator decodes itself, now expand their pools the same way (stream `(seed, "relational", table, "stand_in")`; template rows from the table's own model, so they do not depend on the parent rows); before this, a child table's pooled rows came out as `__other__`. A stand-in entity is consistent within its table. It has no counterpart in another table: a company named in two tables gets unrelated tokens in each, kept levels and stand-ins alike, so nothing links them (`tests/integration/test_identifier_shapes_e2e.py`).

### 5. Compatibility
- **Files written before this ADR** have no `formats`, no `email` and no `model.stand_ins`, and generate as before.
- **An engine without this ADR** that reads a file with them: `string_token` ignores the parameters it does not know and generates from `length` and `pattern` (the old shape tokens); `model.stand_ins` is an unknown field of a newer minor version and is dropped with a `UserWarning`, so pooled rows come out as `__other__`.
- **Default output changes** for tables with a text identifier (now in its formats) and for tables with a pseudonymised column with rare values (stand-ins in place of `__other__`, and tokens whose zero-padding width can differ). The golden fixture has a text identifier (`sku`), so its fingerprint and output hashes change and are re-recorded at integration.

## Consequences
Measured with `benchmarks/identifier_shapes.py` on the fabricated table (30,000 rows fitted, 20,000 held out, `Profiler(seed=1)`, 30,000 rows generated with seed 3). "Before" is the branch point (0.1.0); "after" is this ADR; "pool" is this ADR with `rare_stand_ins="pool"`. The classifier and membership measures are `detection` and `privacy_suite` of `benchmarks/compete/harness/metrics.py`.

| What a reader sees | source | before | after | pool | after, `strict` |
| --- | --- | --- | --- | --- | --- |
| `customer_id` with the prefix `CUST-` | 100% | 0% | 100% | 100% | 100% |
| ... equal to a source id | | 0 | 0 | 0 | 0 |
| `email` that look like an e-mail address | 100% | 27.5% | 100% | 100% | 100% |
| ... in lower case | 100% | 0% | 100% | 100% | 100% |
| ... at a common provider | 60.3% | 0% | 60.1% | 60.1% | 60.1% |
| ... distinct domains | 3,102 | 30,000 | 1,829 | 1,829 | 1,533 |
| ... at a source domain that is not a public provider | | 0 | 0 | 0 | 0 |
| ... equal to a source address | | 0 | 0 | 0 | 0 |
| `company_name` rows that are `__other__` | | 28.6% | **0%** | 28.6% | 0% |
| ... distinct values | 4,643 | 312 | 3,765 | 312 | 3,780 |
| ... values seen once | 2,400 | 7 | 1,385 | 7 | 1,366 |
| ... stand-in companies with more than one phone, phones with more than one company | 0, 0 | | 0, 0 | | 0, 0 |
| Real values of the three personal columns in the output | | 0 | 0 | 0 | 0 |
| Real ids, addresses, local parts, personal values or private domains in the saved fingerprint | | 0 | 0 | 0 | 0 |

| Classifier and membership | before | after | pool | after, `strict` |
| --- | --- | --- | --- | --- |
| Shape features of `customer_id` (shape, first five characters, length), single-column AUC | 1.00 | **0.50** | 0.50 | 0.50 |
| Shape features of `email` (local-part shape, domain, length, case) | 1.00 | **0.84** | 0.84 | 0.84 |
| `company_name` by how often its value occurs (powers of two), single-column AUC | 0.76 | **0.54** | 0.76 | 0.54 |
| `company_phone`, the same | 0.76 | 0.54 | 0.76 | 0.54 |
| Whole table, label-free (personal columns by frequency, ids and addresses by shape) | 1.00 | **0.86** | 0.92 | 0.87 |
| Whole table, harness `detection` on the raw values | 1.00 | 1.00 | 1.00 | 1.00 |
| Membership AUC (`privacy_suite`) | 0.504 [0.492, 0.515] | 0.504 | 0.504 | 0.504 |
| Fit time (one run, shared machine) | 7.2 s | 10.6 s | 10.9 s | 10.8 s |

- **What the harness classifier sees.** It treats an identifier or a pseudonymised value as one opaque level: an id or an address is unique on both sides (single-column AUC 0.50 before and after), and a token is never a real label, so every pseudonymised column is separated perfectly (1.00) whatever its shape. That is the point of a pseudonym, not a fidelity flaw, and it keeps the whole-table AUC at 1.00. The label-free rows measure what a person sees: the shape of an id or an address, and how the values repeat.
- **What is left.** E-mail addresses remain separable at 0.84: the stand-in domains are names no source has, and the local parts are syllables rather than names. Both are deliberate (section 2). The frequency profile of the rare companies is close but not equal (1,385 values seen once against 2,400): the sizes follow the fixed law, and each pooled row draws its stand-in independently, so some stand-ins get no row.
- **Membership is unchanged** (0.504 in every run): identifiers and pseudonymised columns are not attacked, and nothing else in the model changed.
- **Fit time** grows by about 3 s on this table, mostly the e-mail column (54 local-part forms, each with a checked key).
- **On three public development tables** (`benchmarks/identifier_shapes_real.py`; a seeded sample of 50,000 rows, 30,000 fitted and 20,000 held out; counts and shares only). "Label-free AUC" is a one-column classifier on how often each value occurs (pseudonymised columns) or on the shape of each value (identifiers); "detection" is the harness classifier on the feature columns against the held-out rows.

  | table | column | before | after |
  | --- | --- | --- | --- |
  | San Francisco registered businesses (31 columns) | two text identifiers: label-free AUC | 0.50, 0.50 | 0.50, 0.50 (random formats) |
  | | pseudonymised columns | none | none |
  | Baton Rouge purchase orders (53 columns) | vendor name (2,195 values, 14.5% of rows rare): `__other__` share, distinct values, label-free AUC | 13.7%, 359, 0.644 | 0%, 2,074, 0.525 |
  | | second vendor name (408 values, 12.5% rare) | 5.1%, 81, 0.529 | 0%, 187, 0.519 |
  | SBA 7(a) loans (42 columns) | lender street address (1,325 values, 9.3% rare) | 8.2%, 342, 0.608 | 0%, 1,399, 0.547 |
  | all three | generated identifiers or stand-ins equal to a real value | 0 | 0 |
  | | detection on feature columns | 0.864, 0.909, 0.927 | 0.864, 0.911, 0.927 |
  | | membership AUC | 0.499, 0.505, 0.506 | 0.499, 0.506, 0.505 |
  | | fit seconds (one run, shared machine) | 54, 121, 91 | 50, 119, 95 |

  What real data shows that the fabricated table did not:
  - **None of the 30 development tables has an e-mail column**, so section 2 is measured on fabricated data only.
  - **Their text identifiers have no constant prefix** (`CUST-`): the old shape already matched (0.50), and the new formats are random formats checked against the source. Finding 1 is real for keys like the one of the first-time-user test, not for these tables.
  - **Names that hardly repeat are not pseudonymised but excluded** (an owner name, a business name, a borrower name: fewer than 10% of their rows hold a value seen 10 times, ADR-0010 item 14), so stand-ins never apply to them; they are missing from the output, as in 0.1.0.
  - **Where stand-ins apply the gain carries over:** the `__other__` block (5 to 14% of the rows) is gone and the frequency classifier falls to 0.52 to 0.55. The second vendor column ends with fewer distinct values than the source (187 against 408): its tail is spread more thinly than the fixed size law assumes.
  - **The feature columns and membership do not move**, as expected: nothing outside identifiers and pseudonymised columns changed.
  - **A gap outside this ADR:** the SBA table's lender name column (`BankName`) is not detected as personal (`name` with `bank`, which is neither a word for a person nor for an organisation in the detector's vocabulary), so it is an ordinary categorical with its real labels, under both engines. That is roadmap item D4.
- **Fit time at scale** (`benchmarks/identifier_shapes_fit_time.py`: the same column kinds at 1,000,000 rows and 200,000 companies, 4 threads, shared machine). The first implementation added about 24 s to a fit of about 100 s, measured step by step: the e-mail column 16.4 s, the `CUST-` formats 5.0 s, the pool's shape tokens 2.5 s, all Python loops over every value. They are now polars aggregates and numpy draws, so the stored result is still a function of the set of values and their counts, not of their order (no sampling): the e-mail column takes 4.0 s, the formats 3.0 s, and pseudonymisation with the pool's tokens 3.7 s against 6.0 s for 0.1.0's pseudonymisation (shape tokens are now drawn a column at a time). Whole fits: 0.1.0 94.5 to 106.4 s (mean 101.0 s over four runs), this ADR 106.7 and 107.4 s (mean 107.1 s), about 6% more. Vectorising the shape tokens changed which random digits a phone-style token gets.
- **Tests that changed with the default output:** `tests/statistical/test_golden.py` (the fixture's `sku` is a text identifier: fingerprint and output hashes; re-recorded at integration), and five tests that asserted the `__other__` block or that generated pseudonym labels are stored labels (`tests/integration/test_pseudonym_columns.py`, `test_pseudonym_interactions.py`, `test_entity_groups.py`, `test_entity_two_parties.py`, `tests/unit/test_pseudonym.py`), now asserting the behaviour above. Shape-style pseudonym tokens (phone numbers) of existing tables also change, because more tokens are drawn from the column's stream, and numbered tokens can change their zero-padding width.

## Open questions
- **Integer identifiers** are generated as `start + row` with `start = 1` (`int_sequence`), as in 0.1.0. When the source keys are `1..n`, the generated keys are the same numbers: no value is copied, but the rule "a generated identifier never equals a real one" does not hold for them, and a reader could join the output to the source on them. The option considered: start above the largest source key, rounded up to two significant digits, the rule of ADR-0013's reference keys (it stores how long the keys are and no more). It is not done here: it changes the output of nearly every table with an integer key, including the golden fixture's `order_id`, and it is left to a decision of its own.

## Not covered
- **Repeating e-mail addresses** (a pseudonymised column, not an identifier) keep the ADR-0010 token style `email_k2xw_0042@example.com`.
- **Free text and names inside identifiers.** A format whose literal is a person's name shared by 5% of the values and `min_category_support` of them (`JSMITH-0001`, ...) would be kept, as the same name would be kept as a category label of an ordinary column. The personal-data screen looks at whole columns, not at parts of identifiers.
- Ordinary categoricals (not pseudonymised) still pool rare levels into `__other__`; that is roadmap item B5.

## Addendum (2026-11-27): a stand-in's template overrode the row it was drawn for

**The regression.** On the development set, the food-inspection records of a county (`montgomery-food-inspections`; 48,000 training and 12,000 holdout rows) got worse with this change: feature-column classifier AUC 0.875 on 0.1.0, 0.948 on the integration branch, while every single column was as good or better (business name 0.676 to 0.547, address 0.658 to 0.537, owner 0.772 to 0.666).

**Reproduced, and the feature named.** The development-set harness, split seed 0, generate seeds 1 to 3, one candidate switched off at a time (feature-column AUC; membership AUC in brackets):

| engine | seed 1 | seed 2 | seed 3 |
| --- | --- | --- | --- |
| 0.1.0 | 0.875 (0.518) | 0.875 (0.509) | 0.877 (0.516) |
| integration branch, defaults | 0.948 (0.517) | 0.947 (0.508) | 0.946 (0.515) |
| near-copies off (`copies="off"`) | 0.948 (0.517) | 0.947 (0.508) | 0.946 (0.515) |
| coordinates off (the table has no coordinate pair) | 0.948 (0.517) | 0.947 (0.508) | 0.946 (0.515) |
| this ADR's shapes off (`rare_stand_ins="pool"`, `email_domains="replace"`) | 0.870 (0.518) | 0.872 (0.509) | 0.874 (0.516) |

Switching off near-copies or coordinates changes nothing: the scores are identical. Switching off this ADR's stand-in shapes gives back 0.1.0. The cause is option C of section 3, fresh stand-ins for pooled rows.

**Which relationship was lost.** Leaving one feature column out of the classifier (seed 1): without `zip` the AUC is 0.633 with either setting, without `city` 0.763 (expand) and 0.717 (pool), without any other column it moves by 0.002 at most. On the two columns alone the classifier gives 0.935 with stand-ins and 0.839 with pooled rows (each column alone: 0.51). The engine found one entity group, `address -> zip`; `city` is not in it (more than 2% of the rows of an address name another city). A row whose address is pooled took its ZIP code from the template row of its stand-in, decoded on its own streams, and kept the city that the model had generated with *its own* ZIP code. Most addresses of an inspection table are rare, so on many rows the ZIP code and the city came from two different places.

**The fix (general).** The stand-in of a pooled key is drawn among those whose template agrees with the row on every group column the template sets (other than pooled personal columns, which become stand-ins anyway), by their weights. The row keeps the values the model generated for those columns, and with them every column generated given them; a row that no template agrees with keeps its draw and takes the template's values, as before. A stand-in still has one value of each group column on every row (it is only ever chosen by rows that agree with its template), the stand-ins and their sizes are still not learned from the rare values, and the choice depends only on generated values, so parallel and sequential generation stay equal. `tests/integration/test_stand_in_templates_agree.py`: on a fabricated table (4,000 addresses with power-law frequencies, the ZIP code the address group's anchor, a city that follows the ZIP code on 97% of the rows), the share of generated rows whose city and ZIP code form a pair of the source was 95.1% before the fix, 99.6% after, and 99.6% with pooled rows.

**The cost reports** (`cms-hospital-cost-report-2024`, 0.747 to 0.778 in the 30-table run) are seed noise: generate seeds 1 to 3 give 0.747, 0.777 and 0.778 on 0.1.0 and 0.778, 0.777 and 0.777 on the integration branch (membership 0.489 on all six).

**Results with the fix** (the same harness and seeds; feature-column AUC, all-column AUC, membership AUC):

| engine | seed 1 | seed 2 | seed 3 |
| --- | --- | --- | --- |
| 0.1.0 | 0.875 / 0.991 / 0.518 | 0.875 / 0.990 / 0.509 | 0.877 / 0.990 / 0.516 |
| integration branch | 0.948 / 0.978 / 0.517 | 0.947 / 0.977 / 0.508 | 0.946 / 0.977 / 0.515 |
| **with the fix** | **0.871 / 0.930 / 0.518** | **0.872 / 0.931 / 0.509** | **0.874 / 0.929 / 0.516** |

The feature-column AUC is back at 0.1.0's, and the single-column gains of the stand-ins stay (business name 0.547, address 0.537, owner 0.666, as on the integration branch), so the all-column AUC falls from 0.990 to 0.930. Membership is unchanged. What still gives the table away is the city next to the ZIP code (0.840 on the two columns, as with pooled rows and on 0.1.0): the city is not in the address's group, and the chain copula does not tie two columns of 40-odd values that closely.

## Addendum (2026-11-27): e-mail domains keep the 0.1.0 default
**Decision.** The default of `Profiler(email_domains=...)` (CLI `--email-domains`) is `"replace"`, not `"providers"`. A default fit replaces every domain of an e-mail identifier by one reserved example domain and stores nothing about the source's domains, as 0.1.0 did. `"providers"` (section 2 as written above) stays available as an explicit choice for people who want realistic-looking domains.

**Why.** The project promises that privacy defaults only get safer between releases. `"providers"` stores something about the source that 0.1.0 did not: which public mail providers its addresses use and the share of each, and the number of other domains held by `min_category_support` addresses with their shares. However small, that is more than 0.1.0 stored, so it cannot be the default of the next release.

**What a default fit now stores and generates.** The local-part forms and the case, with their keys and limits, as in section 2; for the domains, one entry, the reserved base domain (`example.com`, or `example.net` or `example.org` when a source domain is or ends in `example.com`) at weight 1. There are no stand-in domains and no pooled share. Every generated address is `<local part>@example.com`: syntactically an e-mail address, never equal to a source address (the local parts are checked as in section 2), and the local parts are the same strings `"providers"` gives for the same seed; only the part after the `@` differs. The column's note ends with `every domain replaced by example.com (email_domains='replace': nothing about the source's domains is stored)`. The paragraph "What a default fit reveals" in section 2 now describes `email_domains="providers"`; a default fit reveals the forms and the case only.

**On the fabricated customer table** (`benchmarks/identifier_shapes.py`, default fit, the setup of the Consequences above): 100% of the generated addresses look like e-mail addresses and are in lower case; 0% are at a common provider (60.1% with `"providers"`, 60.3% in the source); 1 distinct domain (1,829 with `"providers"`, 3,102 in the source); no address equals a source address; no source domain, public provider or not, is in the saved fingerprint. Every other column, and the local parts, are generated exactly as with `"providers"` (checked row by row).

**Both modes measured** (`benchmarks/identifier_shapes.py --email-domains replace|providers`, the setup of the Consequences above, run in the harness environment after its classifier step was ported to the current harness API; one run each):

| | source | `"replace"` (default) | `"providers"` |
| --- | --- | --- | --- |
| `email` that look like an e-mail address, in lower case | 100%, 100% | 100%, 100% | 100%, 100% |
| ... at a common provider | 60.3% | 0% | 60.1% |
| ... distinct domains | 3,102 | 1 | 1,829 |
| ... at a source domain that is not a public provider; equal to a source address | | 0; 0 | 0; 0 |
| Source domains in the saved fingerprint (any) | | 0 | the kept public providers only |
| Shape features of `email` (local-part shape, domain, length, case), AUC | | **1.00** | 0.84 |
| Whole table, label-free (personal columns by frequency, ids and addresses by shape), AUC | | **1.00** | 0.86 |
| Whole table, harness `detection` on the raw values, AUC | | 1.00 | 1.00 |
| Feature columns only (`region`, `plan`, `annual_spend`), harness `detection`, AUC | | 0.53 | 0.53 |
| Membership AUC (`privacy_suite`) | | 0.504 [0.492, 0.515] | 0.504 [0.492, 0.515] |
| Fit seconds (one run, shared machine) | | 7.9 | 8.3 |

The `"providers"` column reproduces the earlier measurements (0.84 and 0.86). The default's addresses are told from real ones perfectly by their domain: every one is at `example.com`, a domain no source address has. That is the price of storing nothing about the domains, and it is confined to the e-mail column: the feature columns and membership do not move, and a reader who wants realistic domains can choose `"providers"` knowing what it stores.

**Configuration hash.** The option is recorded in `provenance.config` only when it differs from the default, so now only as `"email_domains": "providers"`. A default fit therefore has the same configuration, and the same configuration hash, as a fit made before the option existed. A fit with an explicit `email_domains="replace"` now has the configuration of a default fit (on the branch before this addendum it recorded the option); a fit with `"providers"` now records it.

**Default output changes** relative to the branch before this addendum for any table with an e-mail identifier column: the domain part of the generated addresses only. Tables without such a column, the golden fixture among them, generate as before. `FORMAT_VERSION` and the manifest schema are unchanged: both modes write the same `params.email` fields.

**Tests.** The provider behaviour is tested under an explicit `email_domains="providers"` (`tests/unit/test_identifier_shapes.py`, `tests/integration/test_identifier_shapes_e2e.py`); the checks that hold in both modes run in both; `test_default_fit_stores_no_source_domain` checks the saved fingerprint's bytes (the file and every member, UTF-8 and UTF-32) for every source domain.
