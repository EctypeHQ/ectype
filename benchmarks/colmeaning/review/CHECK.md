# Column-meaning labels: independent check of the proposed resolutions

An independent check of the 90 items of `REVIEW.md` and of the other analyst's proposals for
them (`REVIEW-PROPOSALS.md`, `review_proposals.tsv`, `results/review-stats.md` on the
`colmeaning` work tree). Nothing is applied here: `labels_src.tsv`, `labels.jsonl`, `README.md`
and `REVIEW.md` are unchanged. `check_rulings.tsv` holds one row per proposal row (item and
field) with the final ruling, so approved rows can be applied mechanically.

## Order of work

1. Phase 1, blind: verdicts formed from the README rules, the publishers' definitions (SOURCE.md
   files, the SBA data dictionary, NHTSA's CMPL.txt, the FDIC API field definitions, the BTS
   field list, the DataSF, Baton Rouge and Montgomery County portal metadata, the AQS file
   formats page) and statistics computed by `check/facts.py`. Written to `check_verdicts.tsv`
   and committed as **76fa506** before the other work tree was opened, listed or searched.
2. Phase 2: the proposals read, every disagreement re-computed (`check/spot.py`), the rulings
   built by `check/rulings.py`, the sample of unreviewed labels drawn by `check/sample40.py`.

Scripts read only the needed columns, print counts and shapes, and were run with `python -I`,
`POLARS_MAX_THREADS=2`, one process at a time. No held-out dataset was touched.

## Summary

| Outcome | Items | Of which |
|---|---|---|
| Agree (same decision and label): approved | 86 | 58 rows final confidence `sure`, 33 `likely` (lower of the two confidences) |
| Disagree, they are right | 4 | U04, U17, D71 (my verdict: undecidable), D08 (my verdict: keep) |
| Disagree, I am right | 0 | |
| Genuine judgement call for the owner | 0 | (one scheme rule is left to the owner, below) |
| **Total** | **90** | |
| Added by this check (outside the item's fields) | 1 | U12+ `service_details` personal `no` -> `depends` (AMEND) |

Rulings in `check_rulings.tsv`: 99 proposal rows APPROVE (8 of them conditional on rule
R-PART-KEY, which I accept), plus one AMEND row. `final_conf` is `sure` only where both sides
were high; their `review_apply.py` marks every accepted row `sure`, which should not be done
for the 33 rows where one side was medium.

Both sides changed the same nine items to the same values (U10, U14, U16, D16, D32, D33, plus
U17, D71, D08 after phase 2), and kept the same 81.

## Disagreements

| Item | Their proposal | My phase-1 verdict | Deciding fact (recomputed) | Ruling |
|---|---|---|---|---|
| D08 brpo `requisition_no` | change key reference -> neither, kind -> category (medium) | keep reference (high) | Requisition numbers restart every year from 2018: yearly ranges are about 1 to 15,000-18,000 (2018-2026), against 20,000-171,000 rising before the 2017 system change. 98.5% of repeated numbers span several departments, 0.2% keep one vendor; number + department + year keeps one vendor for 93.4% of 1,565 repeated keys. | **They are right.** I had read "only 14% of numbers map to one PO" as one requisition feeding several orders, without checking department and year. APPROVE (likely). |
| U17 / D71 epa `Site Num` | change key -> neither, kind -> category (medium) | undecidable, lean neither/category (low) | AQS: "a unique number within the county identifying the site". 274 values name 1,014 sites (whole file), up to 53 sites per number; only 58% of numbers name one site (16.4% of rows). | **They are right**, given R-PART-KEY: the rule fills the gap I left open and gives my lean. APPROVE (likely). |
| U04 bts `Flight_Number_Reporting_Airline` | keep category / neither (medium) | undecidable, lean keep (low) | 5,874 numbers, used by up to 10 carriers, 14.3% by one carrier only; carrier + number + date unique on 66.5% of rows, with origin 100%. | **They are right**, given R-PART-KEY. APPROVE (likely). |

Every one of the four rests on the new rule R-PART-KEY; if the owner rejects it, U04, U17 and
D71 go back to undecidable, and D08 needs a `part` key answer or stays `reference`.

## Their change proposals, on the merits

| Item | Change | Verdict |
|---|---|---|
| U10 sba subject | `BorrName` -> none | Sound. 335,729 names over 403,644 loans; a repeated name is not one borrower (their 59.6% one-street figure). Same reading as hmda. |
| U14, D33 sfbiz `ownership_name` kind | person_name -> organisation_name | Sound. Publisher: "Business owner(s) name", no statement of a majority; organisation-word floor 42-46% and plain-word ceiling 46-50% by either side's word list: no majority of persons is shown, so K5's fallback applies. |
| D32 sfbiz `ownership_name` personal | yes -> depends | Sound; README (b) depends lists "owner". |
| U16 nhtsa `VEHICLE_OPERATOR` | category/no -> person_name/yes | Sound and high: CMPL.txt field 51 "VEHICLE OPERATOR'S NAME". The old evidence "meaning not given" is wrong. |
| U17, D71 epa `Site Num` | reference -> neither/category | Sound under R-PART-KEY (above). |
| D08 brpo `requisition_no` | reference -> neither/category | Sound; the yearly restart is the decisive fact and is stronger than the evidence they cite. |
| D16 mcfood `business_name` | no -> depends | Sound. 739 establishments carry exactly the owner's name; 243 (their 262, my wider list 416) of those owners are shaped like a person's name with no organisation word: a person's name for some rows. Consistent with `dba_name`. |

## Proposed rules

| Rule | Ruling | Conflict with the README |
|---|---|---|
| R-ENTITY (C1, C4) | Accept. | None; it restates C1/C4. It does not settle K3 against C1 (scheme question 1). |
| R-SUBJECT-ID (C3) | Accept. | None; C3 with "nearly unique is not unique by design", which the data confirm (44 repeated CERTs, 81 repeated CCNs). |
| R-EVENT-PLACE (depends list, P3) | Accept. | None. |
| R-EMPTY (new) | **Accept with this wording:** "A column with no values in the file is labelled by its documented meaning, or by the meaning its name makes unambiguous (`vin`, `VIN`), like any other column; when neither gives one, `other`, `no`, `neither`. The scorer lists such columns and leaves them out of precision and recall." | None. Their wording ("documented meaning") is contradicted by their own U11, where the LA portal documents nothing and the label rests on the name; the added clause covers that. |
| R-MIXED-NAME (K5) | **Accept with this wording:** "... `person_name` with personal `yes` only when the publisher says, or a count shows, that most rows hold natural persons (the organisation-word floor below half and the plain-word share above half by a clear margin); otherwise `organisation_name` with personal `depends`." | It changes K5 (K5 looks only at what the publisher says); the README text of K5 should be replaced, not supplemented. |
| R-PART-KEY (new) | **Accept with this wording:** "A column that names a record or entity only together with other columns, as the publisher states or as the data show (the column alone does not determine the entity's attributes), is not a key on its own, even when the entity is an individual thing (this overrides C1): key `neither`; kind `measure` for an ordinal within a parent (K4), otherwise `category`. Question (d) records the composite." | It overrides C1 for such columns and should say so (the current wording leaves Site Num under both). Long term a `part` key answer, scored apart, is better (below). Consequence to check: `inspection_number` in montgomery-food-inspections maps to one establishment for only 28.4% of its 7,742 values (one date for 99.9%), so it may be a part key too, and it is that table's subject. |
| R-PARTIAL-VIN (new) | Accept. | None; consistent with P1 (a model, plant and year are attributes). Verified: 99.9% are 11 characters, character 10 equals the model-year code on 99.7%. |
| R-MOSTLY-LABELS (new, extends K6) | **Accept with this addition:** "... The personal answer is judged separately: one-off text inside a category column can carry identifiers." | None. The addition matters at once: `service_details` holds licence-plate-shaped tokens (below). |
| R-TRADE-NAME (new) | **Accept with this addition:** "It does not apply to the institutions of P2." | None once the P2 exception is written in. |
| R-LINK (new) | Accept. | None; K2 still makes a link built from the record number `other` with key `row_id`. |
| R-NO-KEY-SUBJECT (S1) | Accept. | It narrows S1's "or its name when it has no identifier" to the thing's own name; S1 should be reworded rather than supplemented. |
| R-INSTITUTION, R-CODE-DESC, R-GENERATED, R-ATTRIBUTE, R-REGION | Accept (existing rules). | R-CODE-DESC and R-GENERATED both claim `series_title` (a templated description of a code); a sentence "K3 before K6" would settle it. |

## Statistics spot-check

38 of their figures recomputed from the whole files, across 14 tables, including every figure
a change rests on. Matching (to the rounding shown): bts 15 airlines, 339 airports, 5,412
aircraft, 5,874 flight numbers, carrier + number + date unique on 66.5%, number + date 6.6%,
with origin 100%, Div1 1,443 rows / 170 airports, Div2 22 / 13, Div1TailNum 1,135 / 1,003,
Div2TailNum 8, Div3-Div5 empty, 21,068 carrier + number pairs; brpo 1,033 zero requisitions,
median 5 orders per requisition, one order 14.2%, one department 1.5%, one vendor 0.2%, number +
department one order 79.2% (max 8), 648 contracts, median 4, used once 23.6%, 87.2% missing;
fdic 3,585 CERTs, 44 twice, FIN 745 zeros, 3,166 values, 60 shared over 266 rows, max 59; sba
BusinessType 379,918 / 19,366 / 4,315, 3,792 franchise codes / 3,631 names; la 94.5% house
numbers, 171,416 locations, 419,927 points, 409,513 latitudes; mcfood 9,254 establishments,
739 name = owner; sf311 88.0% of rows in values used 10+ times, 19,054 Parking Enforcement
details, media_url 42.4% missing; sfbiz 21.3% accounts with several locations, 39.0% trade
name = owner; ct 99.6% credential + year unique, 49.0% / 48.9% missing, filled from 2019;
nhtsa 99.9% eleven characters, 99.7% year code, 28.2% on several complaints, max 40; epa 274
numbers, 1,014 sites, max 53, 58%, 16.4%; cms 81 CCNs with several reports; bls 208 shared titles.

Not matching:

| Figure | Theirs | Recomputed | Effect |
|---|---|---|---|
| Flight numbers used by one carrier only | 13.2% | 14.3% (840 of 5,874) | None |
| Distinct `BorrName` | 335,583 | 335,729 (raw text; theirs is probably trimmed or case-folded) | None |
| sf-fire units with one unit type | 87.6% | 88.4% (236 of 267) | None |
| mcfood owners shaped like a person among name = owner | 262 | 243 with a plain-word pattern, 416 with "no organisation word" (definition-dependent) | None: some establishment names are a person's name under any definition |
| sfbiz owner organisation-word floor / plain-word ceiling | 45.6% / 50.4% | 42.5% / 46.4% (another word list) | None: neither shows a majority of persons |
| seattle address determines the point | 94.5% | 94.4% of 46,249 repeated addresses | None |

None of the mismatches changes a proposal.

## Is "0 undecidable, 72 keep high" warranted?

Mostly, but not entirely. The keeps are right (I reached 80 of the 81 independently; the 81st, U04, I left undecidable), and the
high-confidence ones on README-explicit cases (event points, institutions, airline and airport
codes) are warranted. Overconfident:

- **Undecidable items exist under the README as it stands.** U04, U17/D71 and D08 have no
  answer in the current rules; they were decided by a rule the same analyst proposed. That is a
  good proposal, but those items were undecidable until the rule is adopted, and the
  proposals should say "conditional on R-PART-KEY".
- **High on empty columns** (D53-D64): no value on any row, and the Div5 field definitions were
  admittedly not read. The meaning is clear, but nothing in the file can confirm it: medium.
- **High on near-empty columns** (D49-D52: 22 and 8 filled rows): medium.
- **High where they name a competing rule** (D42 `series_title`, K3 against K6): medium.
- **D01** cites the CMS data dictionary from a search summary of a PDF they could not read; the
  data carry the conclusion, the citation should not.
- **Marking every kept label `sure`** (their `review_apply.py`) turns nine medium keeps into
  `sure` labels. It also shows the risk: `service_details` personal is labelled `sure` and is
  wrong (below); "sure" has not meant "checked".
- **The one lead they did not follow** was the one that mattered for personal data: they noted
  that the Parking Enforcement details "may describe vehicles" and stopped, to avoid reading
  values. Shapes answer it without reading a value.

About 17 of the 72 high keeps should be medium. The 9 medium keeps are fair.

## Views on the scheme questions

1. **K3 against C1 for codes of individual organisations.** A real conflict, and wider than the
   franchise code: department, cost-centre and agency codes with name columns are codes of
   organisational units too. My view: C1 decides the key and K3 only the description column's
   kind. That would turn several `category` labels into `reference`, so it is the **owner's
   decision**, with the affected labels listed before it is made.
2. **Empty columns scored.** Agree they should be listed and left out of precision and recall
   (13 columns, 15 review items, and `VEHICLE_OPERATOR`; the protocol's 400,000-row read also leaves
   Div2 at 15 values). Keep the labels by meaning (R-EMPTY).
3. **No answer for part of a composite key.** Agree. R-PART-KEY is a workable interim; a `part`
   key answer scored apart is better long term, because it keeps `SPORDER`, `Site Num`, flight
   and requisition numbers visible as key material and would let a composite-key detector get
   credit.
4. **Flights subject is a composite.** Agree: S4 says so and carrier + flight number + date +
   origin is unique on all 538,837 rows. Change the subject to the four columns (composite,
   not scored, so no score change).
5. **Wrong evidence text.** Agree, and there are more than they listed: CERT ("a bank fails
   once": 44 repeat), FIN ("77% distinct": the zeros cause it), `VEHICLE_OPERATOR` ("meaning not
   given"), `service_details` ("7,300": the sample; 21,779 in the file), the airline codes ("12
   levels": 15 in the file, 12 in the protocol's read), `requisition_no` ("repeats": the
   repeats are mostly restarts). Fix them when the labels are applied.
6. **Labels the engine agreed with were never reviewed.** Agree; the sample below measures it.

## Sample of 40 unreviewed "likely" labels

Population: every label (column and field, or table subject) with confidence `likely` that is
not one of the 84 labels under review: 132 labels. Drawn with `random.Random(20261127).sample`
(seed 20261127, `check/sample40.py`). Each checked like the review items.

| Result | Labels | Which |
|---|---|---|
| Correct | 35 | S01, S03-S14, S17-S20, S22-S36, S38-S40 (S34 with a caveat: the facility name varies in spelling across years) |
| Wrong | 1 | S37 bts subject `-`: S4 gives the composite (above) |
| Wrong as a consequence of D08 | 1 | S15 `requisition_no` kind `reference` -> `category` follows the D08 change |
| Disputable | 3 | S02 `ttxid` and S16 `certificate_number` personal `no`: the account and location number of a sole proprietor is a person's own account (README `yes` lists "account"), so `depends` is arguable; S21 fdic subject `CERT`: the row is a resolution event, CERT is 12% missing and repeats, so `ID` or none are arguable |

10 of the 40 are kinds of key columns (`reference` because the key is), which follow
mechanically from reviewed keys. Estimate: 2 of 40 clearly wrong (5%; Wilson 95% interval 1.4%
to 16.5%), up to 5 of 40 (12.5%) if the disputable ones go against the label. For the 132
unreviewed `likely` labels that is about 7 wrong (2 to 22), up to about 16 counting disputable
cases. The errors are of the same kind as in the review list (composite subjects, sole-trader
identifiers), not random noise, so a rule-by-rule pass is more efficient than more sampling.

## Found by this check outside the 90 items

- **`service_details` (sf-311) personal is wrong.** 14,038 rows (6.9%) end in a token shaped
  `9AAA999`, the California licence-plate pattern: 13,241 Parking Enforcement and 797 Abandoned
  Vehicle requests. Shapes only; no value was read. A plate identifies a vehicle and through it
  a keeper, like a VIN: personal `depends` (row `U12+` in `check_rulings.tsv`, AMEND). The
  label is marked `sure`. The privacy suite should also know that this column carries plates.
- **`inspection_number` (montgomery-food-inspections)** names one establishment for only 28.4%
  of its values (13,292 inspection + establishment pairs over 7,742 numbers), so it is not the
  key of one inspection of one establishment; the subject label (`inspection_number`) and its
  `reference` label deserve a look under R-PART-KEY.
- **Placeholders** (`requisition_no` 0, `FIN` 0, sf-311 points (0, 0), `meter_id` values of
  one digit on about 18% of the filled rows checked) are missing values; their observation 5 is right.

## Files

| File | What it is |
|---|---|
| `check_verdicts.tsv` | Phase 1 verdicts, one row per item and field (97 rows, 90 items), committed first (76fa506) |
| `check_rulings.tsv` | Final ruling per proposal row (99) plus one added row; `final_value`, `final_conf` for mechanical application |
| `check/facts.py` | Phase 1 statistics (protocol read: first 400,000 rows; sample where stated) |
| `check/spot.py` | Phase 2 recomputation of their figures and of the disputed facts (whole files) |
| `check/sample40.py` | The seeded sample of unreviewed labels |
| `check/rulings.py` | Builds `check_rulings.tsv` from the two TSVs |
