# ADR-0010: Format 0.4.0 (pseudonymised categoricals)

**Status:** Accepted (2026-11-26)

## Context
A 2.4-million-row public-records table has four columns that name people and firms: a contractor company, a contractor's name, a phone number and an address line. Each holds 20,000 to 45,000 distinct values and is about half empty. Ectype treated them in three different ways, none of them right.

- **On a 300,000-row sample they were free text.** The distinct values exceed 5% of the filled rows (`STRING_CATEGORICAL_MAX_FRACTION`), so the columns were excluded: nothing real stored, nothing generated.
- **On the full table they were ordinary categoricals.** The distinct count falls under 5%, and the fingerprint stored 7,231 real company names, 6,271 real person names, 7,391 real phone numbers and 4,235 real address lines; about half of the synthetic rows carried one of them. The disclosure policy held: every stored value occurs at least 10 times. A person's name or phone number seen 10 times is still personal data, and a user cannot predict a behaviour that flips with the size of the table.
- **Forced to the `identifier` role they were unique tokens.** No real value, but every synthetic value distinct: the repeat structure (about 13,000 companies recurring over 120,000 rows) and its relation to the other columns were gone.

The level structure of such a column is worth modeling; the labels are not worth storing.

## Decision
`FORMAT_VERSION` is **0.4.0**, the version that also introduces `model.orderings` and signed differences ([ADR-0009](0009-orderings-by-dependence.md)); the two additions are independent of each other. A column can have the role **`pseudonym`**: it is modeled exactly as a categorical is, and no source label of it is stored in the fingerprint or generated. Columns that look personal get the role by default.

### Schema (`manifest.schema.json`)
1. **`ColumnSchema.role` accepts `"pseudonym"`.** That is the whole schema change of this ADR. A pseudonym column has `logical_type: "categorical"` (the manifest validator enforces it) and an ordinary `categorical` marginal, encoding and place in the joint model; its stored labels, and every label in its targets and diagnostics, are stand-in tokens. Generation needs no new code path: the generator emits the stored labels, as for any categorical.
2. **A manifest that declares a version below 0.4.0 may not use the role**; such a file is mislabeled and is rejected.
3. **`physical_dtype` of a pseudonymised `Enum` column is recorded as `String`**, because an `Enum` dtype lists its categories, which are the source labels. `Categorical`, `String` and integer dtypes are kept.
4. **`diagnostics/pseudonymised_columns.json`** (present only when a column has the role) maps each such column to its `token_style`.

### Tokens (`profiling/pseudonym.py`)
5. **Replaced at the door.** `Profiler.fit` rewrites every pseudonym column right after the structural profile, before suggestions, marginals, the encoder, the joint model, targets, the temporal section and diagnostics. Everything that stores a value is computed on the rewritten frame, so no later stage can leak a label, including stages added in future. The real-to-token map exists only in local variables of that step and is never stored.
6. **One token per distinct value, never a value of the column.** A candidate that equals any source value of the column (rare values included) or an earlier token is discarded.
7. **Unrelated to the value it replaces.** Tokens are handed out in an order drawn from a random stream, not in the order of the labels, their frequencies or their rows. The stream is seeded with the fit seed, the column name and a SHA-256 digest of the column's whole set of values with their counts; the digest is not stored. No token is a hash, an encryption or any other function of the single value it stands for, so there is nothing to brute-force value by value (a phone number has only 10^10 candidates).
   - *Why not a fixed order?* Numbering levels in stored order (descending count, then label) would reveal the alphabetical order of every group of equally frequent values. A permutation seeded by the public fit seed alone could be recomputed and undone.
   - *Why not fresh randomness?* A fit would no longer be reproducible from data and seed, which the engine promises everywhere else. With the digest, the same table and seed give the same fingerprint, and any other table, sample, seed or column gives an unrelated assignment.
   - *What is left.* Someone who already holds every value of the column with its count can recompute the assignment, and learns nothing. Someone who holds all of them except a few low-entropy ones could test guesses for the rest against the fingerprint; if that adversary matters, do not share the fingerprint (no policy here is differential privacy).
8. **Levels the policy keeps are numbered first.** Values below `min_category_support` are pooled into `__other__` by the model, as for any categorical. They are numbered after the kept ones, so the tokens that are stored run from 1 to the number of kept levels (and those generated are among them) and do not show how many rare values exist.
9. **Token style** is chosen from the column's values (`diagnostics.pseudonymised_columns`):

   | Style | When | Token |
   | --- | --- | --- |
   | `email` | at least 90% of the values are e-mail addresses | `<column>_<tag>_<number>@example.com` |
   | `shape` | at least 90% of the values are code-like: at least one digit and at most a third letters (phone numbers, licence numbers); always for integer columns | one of the column's common shapes, such as `(999) 999-9999`, filled with random digits and letters |
   | `indexed` | anything else (names, addresses) | `<column>_<tag>_<number>` |

   - `<column>` is the column name in lower case with other characters replaced by `_`. `<tag>` is four characters drawn from the column's stream: tokens of two fingerprints, or of a fingerprint refitted with another seed, differ visibly, so nobody joins or merges on tokens that only happen to be equal.
   - A shape maps upper-case letters to `A`, other letters to `a` and digits to `9`, and keeps punctuation and spaces. A token's shape is **drawn from the column's common shapes** (those of at least 5% of the levels and of at least `min_category_support` levels, the most common one in any case; eight at most), independently of the value it replaces: the shape of a single value is not copied. A shape is used only when it offers at least 20 times more strings than the column has values; when none does, a text column falls back to `indexed` tokens and an integer column to a wider code.
   - Shape tokens are random and so not marked as artificial; they are guaranteed not to be a value of the source column, not to be nobody's number.
   - Integer columns (and whole-number float columns) keep their dtype: tokens are digit strings without a leading zero that fit the dtype. A dtype without room (`Int8` for 40 codes) raises `ProfilingError`.
10. **Not replaced:** nulls, blank values (empty or whitespace only) and a literal `__other__`. They name nobody, and the empty share of the column must survive.

### Detection (`profiling/personal.py`, `profiling/structural.py`)
11. **What is screened.** Text columns and integer-valued numeric columns, after the usual detection. Booleans, dates, measurements and constants never are.
12. **Evidence**, strongest first. Column names are split into lower-case tokens at case changes, digits and punctuation, and only whole tokens count (`filename` matches nothing).
    1. *Value patterns, whatever the name:* at least 90% of the sampled values are e-mail addresses, formatted phone numbers (national `(555) 123-4567` / `555-123-4567` forms or international `+CC ...` forms; a bare run of digits is not enough) or have the shape `999-99-9999`.
    2. *Name tokens confirmed by the values:* `email` / `mail` with `@` in most values; `phone`, `telephone`, `tel`, `mobile`, `fax`, `ssn`, `passport`, `license` / `licence` with at least four digits in most values; `dob` / `birth` + `date`; `name` with a word for a person (`first`, `last`, `full`, `owner`, `applicant`, `contact`, `customer`, `employee`, `contractor`, ...).
    3. *Name tokens alone, only with more than 20 distinct values:* a bare `name`; `name` with a word for an organisation (`business`, `company`, `firm`, `vendor`, ...); `address`, `addr`, `street`; a party named by its role (`owner`, `applicant`, `contact`, `contractor`, `customer`, ...).
    - An integer column counts only with a phone / ssn / passport / licence token and at least seven digits in nearly every value: a number is a quantity unless both its name and its values say otherwise.
13. **Keeping false positives low.** A name with an *attribute* token describes a property, not the party, and is never caught by its name: `address_zip`, `address_state`, `owner_type`, `license_status`, `contact_method`, `email_verified`, `applicant_id`, `name_length`. `name` with any other word is not caught (`product_name`, `city_name`, `file_name`), nor is a named part of an address (`street_number`). Role and address tokens need more than 20 levels, so `owner` holding `city / state / private` stays a category, and they must be the head of the name: last, or followed only by words for a person or an organisation (`property_owner`, `contractor_company`, `address_line_1` are caught; `patient_diagnosis`, `customer_feedback`, `employee_department` are not). `phone_type` holding `mobile / landline` fails the digits check. A ZIP+4 column (`99999-9999`) has nine digits and is neither a phone number nor the `999-99-9999` shape. The detector looks nothing up (no name lists) and its evidence never quotes a value.
14. **Defaults per policy.**

    | The profiler's own decision | `strict`, `standard`, custom | `research` |
    | --- | --- | --- |
    | categorical | **`pseudonym`** | unchanged (real labels), with a note |
    | text or structured string (excluded), or numbers | **`pseudonym`** when at least 10% of the filled rows hold a value seen `min_category_support` times or more (`PSEUDONYM_MIN_REPEAT_SHARE`); otherwise **excluded** | unchanged, with a note |
    | identifier | unchanged (regenerated anyway), with a note | unchanged, with a note |

    A custom policy counts as `research` here only when it sets `sensitive`. A detected column therefore never keeps real values by default outside `research`, and **its treatment does not flip with the size of the table**: the company column of the context is a pseudonym at 300,000 rows and at 2.4 million. Promoting a column that would otherwise be excluded as text is the price of that; leaving it excluded was the alternative, and would have kept the flip (excluded on a sample, modeled on the full table). A column whose values hardly repeat has no level structure to model, so it stays excluded, and a detected column of digit strings that would have been parsed as numbers is excluded with it rather than have its values enter a quantile grid.
15. **Every decision is written to the column's `notes`**: what the column looks like and on what evidence, what was done, and the override that reverses it.
16. **Overrides decide either way.** `{"col": {"role": "pseudonym"}}` (CLI: `--override col=:pseudonym`) opts in any text or integer-coded column, under any policy, and makes it a categorical. Any other explicit role opts a detected column out; `"feature"` keeps the real labels. An override of `logical_type` alone keeps the protection when it makes or keeps the column categorical and drops it otherwise (the user has said what the column is). Booleans, dates and non-integer numbers cannot be pseudonyms.

### Validation, privacy tooling, drift
17. **Synthetic rows against the fingerprint** (`validate`, calibration and sealed sections): both sides carry the tokens, so every target is compared as for any categorical, label-level ones included.
18. **Real rows against synthetic rows or the fingerprint** (the holdout section, or a real sample passed to `validate`): the real rows carry source labels and no map exists. A frame is taken to carry a column's tokens when at least half of its values are labels stored in the fingerprint (blank values and `__other__`, which are the same on both sides, are not counted). Otherwise only what does not need matching labels is compared:
    - `univariate.frequencies` as **sorted level-frequency profiles**: each side's levels are renamed `#1`, `#2`, ... by descending frequency up to the number both sides resolve, the rest joins `__other__`, and the usual total variation distance applies. It sees how concentrated the column is and how much of it is pooled, not which level is which.
    - `univariate.missing_rate`, `missingness.co_missing`, `bivariate.cramers_v`, `bivariate.correlation_ratio` and `bivariate.mutual_info` as usual: they are computed from each side's own levels and never compare labels.
    - `bivariate.contingency` involving the column is **skipped**, not failed, and the column is left out of the multivariate holdout metrics (energy distance, classifier test).
    - The section's notes name the columns and say what was compared and how many targets were skipped; the report header lists `pseudonymised_columns`.
19. **`run_privacy_suite`** leaves pseudonym columns out of every attack, like identifiers, and says so in its notes: a token never equals a source value, so the column would add the same mismatch to every train and holdout distance and dilute the signal of the other columns. A pseudonym column named as `sensitive` is reported as skipped with that reason.
20. **Drift (`compare`)**: for a column that is a pseudonym in either fingerprint, category sets are not compared, the frequencies target is compared as a sorted profile (as in 18), contingency targets are left out, and scalar targets are compared as usual. The schema notes and the summary say so.
21. **Multi-table fits** model a pseudonym column inside its own table. It is not used to condition a child table on its parent or to stratify child counts, both of which would carry its labels across tables.

### Compatibility between format versions
- **A 0.4 reader loads 0.1 to 0.3 files unchanged.** Nothing in them uses the role.
- **A 0.3 reader** loads a 0.4 file that has no pseudonym column as a newer minor version (ADR-0009 says what it does with orderings and signed differences). It **rejects** a file that has one (`pseudonym` is not a role it knows): it fails closed instead of misreading the column. Fit with the columns overridden to another role to write a fingerprint such a reader accepts.
- A table without a detected column is unaffected: its fingerprint and its generated bytes are what format 0.4.0 gives without this ADR. The golden fixture has no such column, and its fingerprint, Parquet and CSV hashes are unchanged by it.
- **Together with ADR-0009 and identifiers with empty cells** (`tests/integration/test_pseudonym_interactions.py`): a pseudonym column is replaced before the structural transforms are planned, so it sits beside hidden gap latents and redrawn ordering targets like any categorical, and the same transforms and orderings are chosen whether its labels are tokens or real.

## Consequences
Measured on a fabricated permits table (`tests/integration/test_pseudonym_columns.py`): a contractor company with 3,000 distinct values and power-law frequencies, the contractor's name and phone number (one of each per company), a non-personal trade code, a region, a job cost and a floor count; half of the rows name no contractor; trade, region and cost depend on the company. `Profiler(seed=1)`, `standard` policy, as many synthetic rows as source rows (generation seed 3). "Plain" is the same fit with the three columns overridden to ordinary categoricals.

| | 20,000 rows: source | pseudonym | plain | 200,000 rows: source | pseudonym | plain |
| --- | --- | --- | --- | --- | --- | --- |
| Real values found in the `.dfp` (9,000 searched) | | **0** | 330 | | **0** | 2,706 |
| Synthetic cells holding a real value | | **0** | 21,774 | | **0** | 273,048 |
| Distinct real values in the synthetic rows | | **0** | 320 | | **0** | 2,657 |
| Company levels with their own token or label | 110 | 103 | 103 | 902 | 888 | 888 |
| Empty share, company | 0.4994 | 0.4978 | 0.4978 | 0.4998 | 0.4997 | 0.4997 |
| `__other__` share of the filled rows, company | 0.2817 | 0.2767 | 0.2767 | 0.0888 | 0.0908 | 0.0908 |
| Sorted level-frequency profile, TV distance to the source: company | | 0.0309 | 0.0309 | | 0.0230 | 0.0230 |
| ... phone | | 0.0301 | 0.0301 | | 0.0229 | 0.0229 |
| Cramér's V, company and trade code | 0.5304 | 0.5226 | 0.5226 | 0.6028 | 0.5969 | 0.5969 |
| Correlation ratio, company and job cost | 0.5500 | 0.5275 | 0.5275 | 0.7466 | 0.6861 | 0.6861 |
| Mutual information, company and job cost | 0.1479 | 0.0960 | 0.0960 | 0.1666 | 0.1395 | 0.1395 |
| Cramér's V, company and region | 0.4779 | 0.1373 | 0.1373 | 0.5342 | 0.1423 | 0.1423 |
| Cramér's V, company and contractor name | 1.0000 | 0.5650 | 0.5650 | 1.0000 | 0.3228 | 0.3228 |
| Sealed targets passed (synthetic rows against the fingerprint) | | 28/45 | 28/45 | | 32/45 | 32/45 |
| Fit time (one run each) | | 4.2 s | 4.4 s | | 12.2 s | 12.6 s |

The search covers every key and string value of every JSON member of the archive (manifest, both target files, diagnostics), every element of every text array, the checksum list and the member names, for the 3,000 company names, 3,000 person names and 3,000 phone numbers of the fabricated population, as whole strings and as substrings (35 members and 808 distinct strings at 20,000 rows; 3,185 strings at 200,000). The same search on the plain fingerprint finds every label it keeps, so the search works. Association statistics are computed on each frame's own levels (levels below 10 rows pooled), so they need no labels.

- **No real value is stored or generated**, at either size, and the three columns have the same role at both sizes. Without the detector they are excluded at 20,000 rows and ordinary categoricals at 200,000 (the "plain" columns above force the categorical at both sizes for comparison).
- **The level structure is kept.** The empty share is within 0.2 points of the source, the pooled share within 0.6 points, and the sorted frequency profile within a total variation distance of about 0.03.

- **Dependence is kept exactly as well as by a plain categorical.** Every statistic above is the same for the pseudonymised and the plain fit to four decimals: relabelling the levels does not change what the encoder and the copula learn. The company's relation to the trade code and to the job cost survives (Cramér's V 0.52 against 0.53 in the source; correlation ratio 0.53 against 0.55). What a plain categorical loses, a pseudonym loses too: here the company-region dependence and the one-to-one link between a company and its contact name, which the default Gaussian copula does not carry for columns of this many levels. That is the base model's limit, not this feature's.
- **Behaviour changes for existing users.**
  - Under `strict`, `standard` and custom policies, a categorical column that the detector catches now generates tokens instead of its labels. The column's notes and `ectype profile` say so; `overrides={"col": {"role": "feature"}}` restores the old behaviour.
  - A detected column that used to be excluded as text is now generated (as tokens) when its values repeat; one whose values are digit strings that hardly repeat is now excluded where it was modeled as a number. Detected integer phone, licence, passport and social-security numbers become pseudonyms where they were numbers.
  - `research` fits change in notes only.
  - `validate` reports and `compare` results gain notes and a `pseudonymised` list; `run_privacy_suite` attacks fewer columns when a fingerprint has pseudonyms.
  - Files are written as format 0.4.0. Engines that only know 0.3 reject files with a pseudonym column.
- **Pseudonymised is not anonymous.** The fingerprint still stores, and the output still shows, how often each level occurs and how levels relate to other columns. A level that is recognisable by its statistics alone (the one contractor with 4% of all permits, all in one trade) is recognisable under a token. The role removes the labels; the disclosure policy, the attack suite and judgement about what to share still apply.
- **Not covered.**
  - Constraints and derived expressions are evaluated on tokens: an expression that compares a pseudonym column with a real label matches nothing (and would itself store that label in the manifest).
  - Detection is by name and format. A column of names called `col_17`, or free text that mentions people, is not caught; opt it in.
  - `scenarios.merge` unions categorical levels by label. Tokens of separately fitted fingerprints differ (the tag), so their levels stay apart, which is the honest reading: nothing says two tokens are the same party.
  - The temporal models take their value columns from `feature` columns only, so a pseudonym column is modeled in cross-sectional generation only. They are fitted on the frame after pseudonymisation and never see its source labels.
  - Two existing stores of exact level counts are unchanged and apply to pseudonym columns as to any categorical: `disclosure_diagnostics.pooled_categories` (the number of pooled values), and, for ordinary `Enum` columns, the category list inside `physical_dtype`.
