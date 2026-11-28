# Column meaning: a labelled set and a scorer

For every column of the 30 development tables (`benchmarks/compete/devset/tables.toml`), a
person-made answer to four questions: what the column is, whether it holds personal
information, whether it is a key, and which column names the entity a row is about. The
scorer fits each table with the engine's defaults and compares the engine's decisions with
these answers. The numbers it gives for 0.1.0 are the baseline any later detector has to
beat.

No data is kept here: the files hold table ids, column names and labels, never a cell value.
The data root comes from the `ECTYPE_DEVSET_ROOT` environment variable.

## Files

| File | What it is |
|---|---|
| `labels_src.tsv` | The labels as ordered rules per table (column pattern -> answers). Edit this. |
| `labels.jsonl` | The labels, one line per column and one per table. Built from the source. |
| `REVIEW.md` | Unsure labels and doubtful disagreements, for a person to check. |
| `results/engine-0.1.0.jsonl` | The engine's decisions per column (role, logical type, personal note kind, distinct count, entity groups). |
| `results/engine-0.1.0-score.md` | Precision and recall per question, subject outcomes, every disagreement. |
| `results/engine-0.1.0-disagreements.jsonl` | The disagreements as data. |
| `REVIEW-PROPOSALS.md`, `review_proposals.tsv`, `review_stats.py`, `review_apply.py` | The 2026-11 review: proposals with evidence, and the outcome. |
| `review/` | The independent check of that review (blind verdicts, rulings), copied from its branch. |
| `RULE-CONFLICT.md` | Kind rule 3 against key rule 1: the labels each precedence decides, for the owner. |
| `colstats.py` | Summary statistics per column without cell values (the labelling evidence). |
| `empty_columns.py`, `empty_columns.tsv` | Columns with no values in the rows the engine is fitted on; left out of the score. |
| `build_labels.py`, `fit_tables.py`, `score.py` | Build the labels, fit the tables, score. |

## The questions

Each column gets three answers, each from a closed list, each with a confidence (`sure`,
`likely`, `unsure`) and a few words of evidence. Each table gets a fourth answer.

A rule for every question: a column with no values in the file is labelled by its documented
meaning, or by the meaning its name makes unambiguous (`vin`, `VIN`), like any other column;
when neither gives one, `other`, `no`, `neither`. The scorer lists such columns and leaves them
out of precision and recall (R-EMPTY).

The rule names in brackets (R-...) are those of the 2026-11 review (`REVIEW-PROPOSALS.md`,
`review/CHECK.md`).

### (a) What the column is (`kind`)

| Answer | Meaning |
|---|---|
| `person_name` | A natural person's name, whole or in parts |
| `organisation_name` | A company, agency, bank, hospital, dealer or other organisation |
| `other_name` | The name of a place or thing that is not an organisation: a station, a monitoring site |
| `email` | An e-mail address |
| `phone` | A phone or fax number |
| `street_address` | A street address, a street name, a block or intersection |
| `city` | A city or town (alone or with its state) |
| `postal_code` | A ZIP or postal code |
| `region` | A state, county, country, district, neighbourhood, census area, or a code for one |
| `coordinate` | Latitude, longitude, or a point holding both |
| `datetime` | A date, time, year, month or a part of one, however stored |
| `money` | An amount of money |
| `measure` | A count, quantity, rate, ratio, weight or physical measurement |
| `category` | A level of a classification: a type, status, flag or code |
| `code_description` | The text that describes the code in another column |
| `free_text` | Text written by a person for each record |
| `record_id` | An identifier of the row itself |
| `reference` | An identifier of another record or entity |
| `bookkeeping` | Facts about the export, not the record: load timestamps, as-of dates, record-change dates |
| `other` | None of the above (a URL, an empty artefact column, a generated location phrase) |

Rules for hard cases:

1. Answer by meaning, not by storage: an `hhmm` integer is `datetime`, a dollar amount stored
   as text is `money`, a survey answer coded as a number is `category`.
2. A key column is `record_id` or `reference`, whatever it looks like; question (c) decides
   which. A URL built from the record number is `other` with key `row_id`.
3. A code with its own description column: the code is `category` (or `region`), the
   description is `code_description`. A lookup table's code is `record_id`. This comes
   before rule 6: a templated description of a code (a series title) is `code_description`.
   Key rule 1 comes first for codes of individual organisational units: a code is a
   `reference` when the coded thing is an individual organisation or organisational unit
   that the code tells apart better than its description does or that owns other things in
   the table (a department, a cost centre, an agency, a franchise); it is a `category` when
   the code only abbreviates a description. Geographic codes with name columns stay as key
   rule 1's own list has them (not references), and this does not extend to codes without a
   description column (`RULE-CONFLICT.md`).
4. Survey weights and replicate weights are `measure`. A line or person number within a
   parent record is `measure` (it is half of a composite key; question (d) records that).
5. A name column that holds both people and organisations is `person_name` with personal
   `yes` only when the publisher says, or a count shows, that most rows hold natural persons
   (the share of names with a company-form word such as LLC, Inc, Corp, Trust or & below
   half, and the share made of two to four plain words without one above half, by a clear
   margin); otherwise `organisation_name` with personal `depends` (R-MIXED-NAME).
6. Generated or templated phrases (a distance from a named place) are `other`, not
   `free_text`. Short repeated labels are `category` even when they contain spaces.
7. A column whose rows mostly hold repeated short labels is `category` even when a minority
   of rows hold one-off text; when most rows hold one-off text it is `free_text`. "Mostly" is
   judged by rows, not by distinct values. The personal answer is judged separately: one-off
   text inside a category column can carry identifiers (R-MOSTLY-LABELS).

### (b) Does it hold personal information (`personal`)

The question is narrow: does the column, on its own, identify or contact a natural person?

| Answer | When |
|---|---|
| `yes` | A person's name, personal e-mail or phone, the address of a home, a person's own identifier (SSN, licence, account), an exact date of birth |
| `depends` | It identifies a person only for some rows: names of parties that may be sole traders (owner, vendor, borrower), addresses and points of businesses or events (a citation, a complaint about a property), business phones, narratives written by or about members of the public, a vehicle identification number |
| `no` | Everything else |

Rules for hard cases:

1. Attributes of a person (age, sex, race, income, diagnosis, a birth year, a ZIP code, a
   city) are `no`. They are quasi-identifiers and sensitive values, which the privacy suite
   measures; they are not replaced by stand-ins.
2. Institutions are not persons: the name, address, phone and coordinates of a hospital,
   nursing facility, bank, public agency or monitoring station are `no`.
3. An address or point given at block or intersection level is `no`.
4. Survey and microdata record numbers that cannot be linked to a person outside the file
   are `no`.
5. A vehicle identification number truncated before the serial section (characters 12 to 17)
   names a vehicle type (manufacturer, model, year, plant), not a vehicle: kind `category`,
   personal `no`, key `neither`. A full VIN stays `reference` with personal `depends`
   (R-PARTIAL-VIN).
6. A link to attached media is judged by the link: personal `no` unless the link itself
   carries a person's name, e-mail or identifier. What the media shows is not assessed
   (R-LINK).
7. The name of an establishment or a trade name is `depends` when the publisher or the data
   show that some are a natural person's own name (a sole proprietor trading under the
   owner's name); otherwise `no`. It does not apply to the institutions of rule 2
   (R-TRADE-NAME).

### (c) Is it a key (`key`)

| Answer | When |
|---|---|
| `row_id` | The column names this record: unique per row by design (case, ticket, complaint, report number) |
| `reference` | The column names another record or entity: its values repeat across rows and it could be the key of a row in another table (a provider, station, aircraft, airport, lender, purchase order, series) |
| `neither` | Everything else |

Rules for hard cases:

1. Levels of a classification are not references, even when a lookup table lists them:
   states, counties, census tracts, ZIP codes, industry codes, diagnosis groups, districts.
   Individual things (an airport, an airline, a hospital, a bank) are references.
2. A date that happens to be unique (one row per day) is not a key.
3. An identifier of the row's subject is `row_id` only when the table holds one row per
   subject by design; otherwise `reference`.
4. Answer by meaning, not by how many levels the column has: a 12-airline carrier code is a
   reference. The score also reports references with more than 20 levels on their own,
   because the engine's reference rule is built for those.
5. A column that names a record or entity only together with other columns, as the
   publisher states or as the data show (the column alone does not determine the entity's
   attributes), is not a key on its own, even when the entity is an individual thing (this
   overrides rule 1): key `neither`; kind `measure` for an ordinal within a parent (kind
   rule 4), otherwise `category`. Question (d) records the composite. Examples: a site number
   within a county, a flight number within a carrier and day, a requisition number that
   restarts every year (R-PART-KEY). A number that names its record on its own stays a key
   even when it also covers several rows of another column (an inspection number naming one
   visit to one site where several registered establishments were inspected).

### (d) Which column names the entity the row is about (`subject`, per table)

The column whose values name the thing the other columns describe.

1. A row that describes one thing (a registry entry, a complaint, a citation): the
   thing's identifier, or the thing's own name when it has no identifier. When the thing has
   neither in the file, the subject is none; a column naming a related party (an applicant, a
   borrower) is not the subject (R-NO-KEY-SUBJECT).
2. A row that is a line of a parent record (order lines, units sent to a call, items of an
   inspection, components of a complaint): the parent's key.
3. A row that is a measurement or an aggregate keyed by an entity and something else
   (provider by DRG, station by day): the entity's column.
4. An entity named only by several columns together: all of them (a composite).
5. Rows that are time periods or cells of an aggregate with no entity: none.

## Scoring

`score.py` maps the engine's decisions to the questions:

| Question | The engine says yes when |
|---|---|
| personal | the column's role is `pseudonym`, or the structural profiler wrote a personal-data note (an identifier or an excluded column can carry one) |
| row identifier | the role is `identifier` |
| reference | the role is `reference` |
| subject | the labelled subject column is the key of an entity group, or has the role `identifier` or `reference` |

Precision and recall are given per question. For personal, `depends` labels are left out
(and counted apart); a second line counts them as `yes`. A column is empty when it has no
value, or only blank text, in the training rows the engine was fitted on; the score is
against what the engine was fitted on, so emptiness is measured there and not on the whole
file. Empty columns (`empty_columns.tsv`, 35 columns in 5 tables) are listed in the report
and left out of every column question; their labels stay (R-EMPTY). Composite subjects are listed but not
scored. Type disagreements are listed where a label kind and the engine's logical type cannot
both be right: money, measure or datetime modelled as text or categories, free text that is
modelled, and columns excluded although they are neither free text nor personal.

The engine is fitted as the development-set protocol fits it: the file read as
`benchmarks/compete/devset/README.md` describes, shuffled with seed 0 and capped at 60,000
rows, the first 20% held out, `Profiler().fit(train)` with no arguments.

## Commands

From the repository root, with the project venv, one process at a time:

```sh
export ECTYPE_DEVSET_ROOT=/data/public-data       # Windows: $env:ECTYPE_DEVSET_ROOT = "..."
python benchmarks/colmeaning/colstats.py --tables failures --out stats.txt   # evidence
python benchmarks/colmeaning/build_labels.py      # labels_src.tsv -> labels.jsonl
python benchmarks/colmeaning/empty_columns.py     # columns with no values -> empty_columns.tsv
python benchmarks/colmeaning/fit_tables.py        # engine decisions, resumable
python benchmarks/colmeaning/score.py --review    # report, disagreements, REVIEW.md
```

`fit_tables.py --out FILE` measures another engine into another file; `score.py --engine
FILE` scores it.

## How the labels were made

From the column name, the publisher's data dictionary where the dataset's source notes or
the publisher's page give one, and the statistics of `colstats.py` (type, distinct count,
missing share, length distribution, character classes and value shapes such as `9{5}` or
`Aa+ Aa+`). Cell values were not read. Labels are one person's reading; `REVIEW.md` lists
the ones that need a second look, and two careful people may still differ on the `depends`
cases.

**The labels' own uncertainty.** The 90 doubtful labels were resolved in a two-analyst review
in November 2026 (`REVIEW-PROPOSALS.md`, `review/`). The labels nobody reviewed were measured
by checking a seeded random sample of 40 of the 132 unreviewed `likely` labels: 2 were clearly
wrong, about **5% (95% interval 1.4% to 16.5%)**, and 3 more disputable. Both errors are
fixed, but the same error rate may hold for the rest: about 7 (2 to 22) of those 132 labels.
Read differences of a point or two in precision and recall with that in mind.

## Baseline: 0.1.0

30 tables, 1,959 columns (`results/engine-0.1.0-score.md` has the full report). Precision /
recall (labelled positives), for the 0.1.0 engine decisions against three states of the
labels: as first made; after the 90 review rulings (scored as before, every column counted);
and after everything in the review (the rulings, the `service_details` amendment, the
composite flights subject, corrected evidence, the owner's ruling on kind rule 3 against key
rule 1 (four codes of organisational units become references), and the 35 columns with no
values left out).

| Question | Labels as first made | After the 90 rulings | After the review (current) |
|---|---|---|---|
| Personal: yes or depends | 0.50 / 0.33 (30) | 0.55 / 0.34 (32) | 0.55 / 0.35 (31) |
| Personal: yes only | 0.00 / 0.00 (1) | 0.00 / 0.00 (1) | 0.00 / n/a (0) |
| Row identifier | 0.94 / 0.94 (17) | 0.94 / 0.94 (17) | 0.94 / 0.94 (17) |
| Reference | 1.00 / 0.05 (56) | 1.00 / 0.06 (54) | 1.00 / 0.07 (44) |
| Reference with more than 20 levels | 1.00 / 0.09 (35) | 1.00 / 0.09 (33) | 1.00 / 0.08 (36) |
| Any key | 0.95 / 0.26 (73) | 0.95 / 0.27 (71) | 0.95 / 0.31 (61) |

In the current labels no column is personal `yes` and also has values in the training rows.
The one `yes` column, `VEHICLE_OPERATOR`, is empty, so "yes only" has no recall: the engine's 9
personal flags outside `depends` columns are all on columns labelled `no`. Subject column: found for 9
of the 21 tables with a single labelled subject, all of them through the row identifier;
4 subjects are composite (not scored) and 5 tables have none. No entity group of the engine is
keyed on a labelled subject.

The labels' own error rate (about 5% of unreviewed `likely` labels, above) is of the same
order as some of these differences.
