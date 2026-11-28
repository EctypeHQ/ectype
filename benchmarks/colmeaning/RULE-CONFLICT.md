# Rule conflict: a code with a description column, or an individual thing?

Two README rules point different ways for one kind of column. The owner has ruled (end of
this note) and the ruling is applied. This note gives the proposed precedence, every
label each choice decides, and what each does to the scores.

- **Kind rule 3 (K3):** "A code with its own description column: the code is `category` (or
  `region`), the description is `code_description`."
- **Key rule 1 (C1):** "Levels of a classification are not references ... Individual things (an
  airport, an airline, a hospital, a bank) are references."

They conflict for a code that has a description column beside it **and** codes an individual
organisation. Under K3 first the code is `category`, key `neither`; under C1 first it is
`reference`, key `reference`. In both readings the description column stays
`code_description`: K3 decides the kind of the description, and only the code's labels are in
question.

## Proposed precedence

A code is a `reference` when the coded thing is an individual organisation, site or person
that could have rows or attributes of its own; it is a `category` when the code only
abbreviates a description (a type, a status, a classification level). C1 decides the code's
key and kind; K3 decides the kind of the description column. This is the owner's leaning, and
the data below support it for the four codes concerned.

The test, from the data: does the code name something with an existence of its own? It does
when another attribute in the file belongs to the coded thing and not to its description, or
when several codes share one description. A code that is fully replaceable by its description
abbreviates a classification.

**Geographic codes are excluded.** "Place" in the leaning should read "an individual site (an
airport, a monitoring station)", not "an area of a geographic classification". C1 lists states,
counties, census tracts and districts by name as non-references. Taking "place" literally
would turn about 13 region codes that have name columns into references: `STATE` and `COUNTY`
in census-county-agesex, `State Code` and `County Code` in epa-aqs, `Rndrng_Prvdr_Geo_Cd` in
cms-physician-hcpcs-geo, and the state, FIPS, world-area and city-market codes of the flights
table. That would contradict C1's own list, and those labels are not in either column below.

## The labels each precedence decides

Every `category` or `region` label in the 30 tables whose column has a `code_description`
partner was checked. The partners that code a classification (NAICS, DRG, HCPCS, RUCA,
commodity, expense object, document type and status, violation, colour, body style, licence
code, AQS parameter and method) stay `category` under both precedences. Four codes of
individual organisations differ.

| Table | Column | Description column | Current (K3 first) | Under C1 first | Evidence (whole file) |
|---|---|---|---|---|---|
| batonrouge-purchase-orders | `dept_num` | `dept_name` | category, no, neither (sure) | reference, no, reference | 128 departments. Code to name 100%, name to code only 53%: 47 names are shared by up to 13 department numbers, so the number tells apart units that the name does not. |
| batonrouge-purchase-orders | `cost_center` | `cost_center_name` | category, no, neither (sure) | reference, no, reference | Equal to `dept_num` on 100% of rows in this export. Its name differs from the department name on 88% of rows. |
| sba-7a-loans | `FranchiseCode` | `FranchiseName` | category, no, neither (sure) | reference, no, reference | 3,792 codes, one to one with the brand name (100% / 99.4%). A franchise brand is a franchisor organisation, listed with its own attributes in SBA's franchise directory. In this file the code determines the industry code for only 35.8% of codes. |
| la-parking-citations-2025q1 | `agency` | `agency_desc` | category, no, neither (sure) | reference, no, reference | 24 issuing agencies (17 in the training rows). Descriptions name organisational units ("55 - DOT - SOUTHERN"). Code to description 100%; a route belongs to one agency for 95.7% of routes, so agencies have attributes of their own. |

C1 alone, with no description column, already reaches one more code: `make` in
la-parking-citations-2025q1 (180 levels in the training rows), whose values are manufacturer
or brand codes. It is not a K3 case, so it is not counted below; if the owner adopts the
leaning as a general rule, it flips too (B+ in the table).

**Count: K3 first flips nothing (the labels as they stand). C1 first flips 4 labels**, each
on both kind and key. With the wording extended to codes without a description column, it
flips 5.

## Effect on the scores

The 0.1.0 engine decisions, the current labels (after the 90 rulings and the later steps), and
empty columns left out. The engine makes none of these columns a reference: `dept_num` and
`cost_center` are discrete features, `agency` is a discrete feature, `make` is a categorical
feature, and `FranchiseCode` is excluded. So C1 first only adds missed references.

| Question (precision / recall, labelled) | K3 first (as now) | C1 first (4 codes) | C1 first, also `make` |
|---|---|---|---|
| Reference | 1.00 / 0.075 (40) | 1.00 / 0.068 (44) | 1.00 / 0.067 (45) |
| Reference, more than 20 levels | 1.00 / 0.091 (33) | 1.00 / 0.083 (36) | 1.00 / 0.081 (37) |
| Any key | 0.95 / 0.333 (57) | 0.95 / 0.311 (61) | 0.95 / 0.306 (62) |

Personal and row-identifier scores do not change. `agency` has 17 levels in the training rows,
so it does not enter the "more than 20 levels" line.

Reproduce: `review_stats.py --only followup` gives the evidence. The scores are those of
`score.py` on a copy of `labels.jsonl` with the listed labels set to `reference` / `reference`.

## Recommendation

Adopt C1 first for codes of individual organisations, and exclude geographic classification
codes explicitly. The data show that department and agency numbers carry identity the names do
not (shared names, routes owned by an agency). The cost is that four labels change from
`sure` to a new value. They should be marked `likely` until checked, and the K3 text should
gain a sentence: "unless the code names an individual organisation, site or person (key rule
1)".

## Ruling (2026-11-27)

The coordinator, acting for the owner, ruled: **key rule 1 comes first for codes of individual
organisational units.** A code is a reference when the coded thing is an individual
organisation or organisational unit that the code tells apart better than its description
does, or that owns other things in the table (a department, a cost centre, an agency, a
franchise). It is a category when the code only abbreviates a description. Geographic codes
with name columns stay as key rule 1's own list has them (not references). The rule is not
extended to codes without a description column, so LA `make` stays `category`.

Applied: Baton Rouge `dept_num` and `cost_center`, SBA `FranchiseCode` and LA `agency` are now
`reference` on kind and key, marked `likely`, with the evidence above as their evidence text.
The README's kind rule 3 carries the wording. Scores after the ruling are those of the
"key rule 1 first (4 codes)" column: reference 1.00 / 0.068 (44), more than 20 levels
1.00 / 0.083 (36), any key 0.95 / 0.311 (61).
