# Column-meaning labels: proposed resolutions of the review list

> **Status (2026-11-27): resolved and applied.** An independent reviewer formed blind verdicts
> on all 90 items before reading this file (`review/CHECK.md`). 86 agreed outright. The other
> 4 were decided for these proposals once the reviewer had recomputed the deciding facts;
> all four rest on rule R-PART-KEY. The coordinator, acting for the owner, approved the 90
> rulings with the reviewer's amendments. They are applied to `labels_src.tsv` with the
> lower of the two analysts' confidences. The record of what was applied is at the end of
> this file ("After the independent check"). The text below is the proposal as it was
> submitted, kept unchanged.

This file proposes a resolution for each of the 90 items of `REVIEW.md` (18 labels marked
unsure, 72 disagreements between a not-sure label and the engine), with the evidence for it.
It is the first step only: nothing here has been applied. `labels_src.tsv`, `labels.jsonl`
and `REVIEW.md` are unchanged. An independent reviewer approves or rejects each proposal;
approved rows of `review_proposals.tsv` can then be applied mechanically.

Each proposal was decided from the publisher's definition and the data. The engine's decision
is noted at the end of each entry, after the proposal, for information.

## How to check

The statistics come from `review_stats.py` (counts and shapes only; no value of a column that
is or may be personal; at most five example values of other columns). Its full output is
`results/review-stats.md`. From the repository root, one process at a time:

```sh
export ECTYPE_DEVSET_ROOT=/data/public-data        # Windows: $env:ECTYPE_DEVSET_ROOT = "..."
export POLARS_MAX_THREADS=2
python -I benchmarks/colmeaning/review_stats.py --out stats.md            # all 16 tables, about a minute
python -I benchmarks/colmeaning/review_stats.py --only bts epa            # some tables
python -I benchmarks/colmeaning/review_apply.py                           # the score table below
```

Files are read in full (not the development-set sample of 60,000 rows), every value as text,
only the columns needed. Where a figure differs from the evidence text in `labels_src.tsv`,
the cause is that the label evidence came from the sample (for example 12 airlines in the
first 400,000 rows of the flights file, 15 in the whole file).

`review_proposals.tsv` has one row per item and field (eight items cover two or three fields;
99 rows for 90 items): item, table, column, field, current value and confidence, proposed
value, decision, confidence, rule. `review_apply.py` applies them to a temporary copy.

## Summary

| Decision | high | medium | low | total |
|---|---|---|---|---|
| Keep (mark sure) | 72 | 9 | 0 | 81 |
| Change | 1 | 8 | 0 | 9 |
| Undecidable | 0 | 0 | 0 | 0 |
| Total | 73 | 17 | 0 | 90 |

The nine changes, by column (two columns carry two review items each):

| Items | Table | Column | Change |
|---|---|---|---|
| U10 | sba-7a-loans | (subject) | `BorrName` -> none |
| U14, D33 | sf-registered-businesses | `ownership_name` | kind `person_name` -> `organisation_name` |
| D32 | sf-registered-businesses | `ownership_name` | personal `yes` -> `depends` |
| U16 | nhtsa-complaints-slice | `VEHICLE_OPERATOR` | kind `category` -> `person_name`, personal `no` -> `yes` (high) |
| U17, D71 | epa-aqs-daily-pm25-2023 | `Site Num` | key `reference` -> `neither`, kind `reference` -> `category` |
| D08 | batonrouge-purchase-orders | `requisition_no` | key `reference` -> `neither`, kind `reference` -> `category` |
| D16 | montgomery-food-inspections | `business_name` | personal `no` -> `depends` |

### Rules

The rules already decided are the "Rules for hard cases" in `README.md` (cited as K1-K6 for
kind, P1-P4 for personal, C1-C4 for key, S1-S5 for subject). `decisions.py` holds no rules: it
extracts the engine's decisions from a fingerprint. Seven rules below are new or make an
existing rule more precise; their proposed wording is given for the README.

| Rule | Status | Decides | Items |
|---|---|---|---|
| R-ENTITY | existing (C1, C4) | 20 | U01-U03, D29, D43-D52, D65-D70 |
| R-SUBJECT-ID | existing (C3) | 14 | U06, U08, U09, D01-D03, D07, D09, D18, D30, D35, D36, D38, D39 |
| R-EVENT-PLACE | existing (personal `depends` list, P3) | 15 | D10-D13, D17, D19-D26, D28, D31 |
| R-EMPTY | **new** | 16 | U11, U16, D14, D15, D53-D64 |
| R-MIXED-NAME | existing (K5), wording made precise | 5 | U14, D04, D05, D32, D33 |
| R-PART-KEY | **new** | 4 | U04, U17, D08, D71 |
| R-PARTIAL-VIN | **new** | 2 | U15, D40 |
| R-MOSTLY-LABELS | **new** (extends K6) | 2 | U12, D27 |
| R-TRADE-NAME | **new** | 1 | D16 |
| R-LINK | **new** | 1 | U13 |
| R-NO-KEY-SUBJECT | existing (S1), wording made precise | 1 | U10 |
| R-INSTITUTION | existing (P2) | 2 | D34, D37 |
| R-CODE-DESC | existing (K3) | 2 | D06, D42 |
| R-GENERATED | existing (K6) | 2 | U18, D72 |
| R-ATTRIBUTE | existing (definition of `neither`) | 2 | U05, U07 |
| R-REGION | existing (kind `region`, C1) | 1 | D41 |

A label is never wrong only because the engine excluded the column or typed it otherwise
(K1: answer by meaning, not by storage); that applies to every "type" item below.

**R-ENTITY** (C1, C4). A code naming an individual thing (an airline, an airport, an aircraft,
a fire unit) is `reference`, whatever its number of levels and whether or not a lookup table
lists it. Checked here: the code maps one to one onto the other codes of the same thing, is
found in the publisher's lookup table where there is one, and carries the thing's attributes.

**R-SUBJECT-ID** (C3). An identifier of a registered entity or document (a provider, a bank,
a purchase order, a contract, an establishment, a business account, a facility) is
`reference` unless the table holds one row per entity by design. "Nearly unique" in a file is
not "unique by design": a second row is possible and, in these files, occurs.

**R-EVENT-PLACE** (README `depends` list and P3). The address or point of an event or a
business at house-number level (a citation, a complaint about a property, a 311 request, a
registered business location, an inspected establishment) is `depends`; one generalised to
block or intersection is `no`. Checked here: share of addresses starting with a house number,
decimal places and repetition of points.

**R-EMPTY** (new). Proposed wording: "A column with no values in the file is labelled by its
documented meaning, like any other column. When the publisher documents no meaning, label it
`other`, `no`, `neither`." Reason: the labels describe the column, and the same column is
filled in other slices of the same publication (other months of the flights file, other
years of the parking citations). See also "Questions about the scheme": the scorer should
probably leave such columns out.

**R-MIXED-NAME** (K5 made precise). Proposed wording: "A name column that holds both people
and organisations is `person_name` with personal `yes` only when the publisher says, or the
data show, that most rows hold natural persons; otherwise `organisation_name` with personal
`depends`. 'Often' or 'sometimes' is not 'most'." Evidence used: the share of names holding a
company-form word (LLC, Inc, Corp, Co, Ltd, Trust, &, ...; a floor for organisations) and the
share made of two to four plain words without one (a ceiling for persons: trade names such as
"Blue Bottle Coffee" fall here too).

**R-PART-KEY** (new). Proposed wording: "A column that names a record or entity only together
with other columns is not a key on its own: key `neither`; kind `measure` when it is an
ordinal within a parent (K4: a line or person number), otherwise `category` (a code that is
meaningful only within its scope: a site number within a county, a flight number within a
carrier and day, a requisition number within a department and year). Question (d) records
the composite." Reason: on its own such a column does not determine the attributes of the
thing (a site number shared by 53 different sites), so modelling it as a reference would
merge unrelated entities. C1 already makes the other parts (state, county) non-keys.

**R-PARTIAL-VIN** (new). Proposed wording: "A vehicle identification number truncated before
the serial section (characters 12 to 17) names a vehicle type (manufacturer, model, year,
plant), not a vehicle: `category`, personal `no`, key `neither`. A full VIN stays `reference`
with personal `depends`."

**R-MOSTLY-LABELS** (new, extends K6). Proposed wording: "A column whose rows mostly hold
repeated short labels is `category` even when a minority of rows hold one-off text; when most
rows hold one-off text it is `free_text`." "Mostly" is judged by rows, not by distinct values.

**R-TRADE-NAME** (new). Proposed wording: "The name of an establishment or a trade name is
`depends` when the publisher or the data show that some are a natural person's own name (a
sole proprietor trading under the owner's name); otherwise `no`." This is the reading already
applied to `dba_name` in sf-registered-businesses.

**R-LINK** (new). Proposed wording: "A link to attached media is judged by the link: personal
`no` unless the link itself carries a person's name, e-mail or identifier. What the media
shows is not assessed." It is the narrow question of (b) applied to links.

**R-NO-KEY-SUBJECT** (S1 made precise). Proposed wording: "When the thing a row describes has
neither an identifier nor a name in the file, the subject is none (`-`); a column naming a
related party (an applicant, a borrower) is not the subject." This is the reading already
applied to hmda-de-2022.

## Scores if the proposals were accepted

Computed by `review_apply.py` on a temporary copy of the labels, with `score.py`'s method and
the 0.1.0 engine decisions (`results/engine-0.1.0.jsonl`). Precision / recall, with the number
of labelled positives. This is information for the reviewer; it played no part in any
proposal.

| Question | current labels | all proposals accepted | high-confidence proposals only |
|---|---|---|---|
| Row identifier | 0.94 / 0.94 (17) | 0.94 / 0.94 (17) | 0.94 / 0.94 (17) |
| Reference | 1.00 / 0.05 (56) | 1.00 / 0.06 (54) | 1.00 / 0.05 (56) |
| Reference, more than 20 levels | 1.00 / 0.09 (35) | 1.00 / 0.09 (33) | 1.00 / 0.09 (35) |
| Personal: yes only | 0.00 / 0.00 (1) | 0.00 / 0.00 (1) | 0.00 / 0.00 (2) |
| Personal: yes or depends | 0.50 / 0.33 (30) | 0.55 / 0.34 (32) | 0.50 / 0.32 (31) |
| Any key | 0.95 / 0.26 (73) | 0.95 / 0.27 (71) | 0.95 / 0.26 (73) |
| Columns labelled `depends` (flagged by the engine) | 29 (10) | 31 (11) | 29 (10) |
| Subject outcomes | found 9, missed 13, none labelled 5, composite 3 | found 9, missed 12, none labelled 6, composite 3 | unchanged |

The only high-confidence change is `VEHICLE_OPERATOR` (personal `yes`), an always-empty
column the engine cannot flag; it adds one missed `yes` label.

## Observations outside the 90 items

Found while checking; not proposals, no rows in the TSV.

1. **bts-ontime-2023-01, subject.** The label is none ("a flight is named by carrier, flight
   number, date and origin together; no single column"). S4 says an entity named only by
   several columns is labelled with all of them. Carrier + flight number + flight date +
   origin is unique on all 538,837 rows (carrier + flight number + date alone on 66.5%). By
   S4 the subject would be `Reporting_Airline+Flight_Number_Reporting_Airline+FlightDate+Origin`
   (composite, not scored).
2. **fdic-failed-banks, evidence text.** The `CERT` evidence says "nearly unique here because
   a bank fails once". 44 certificate numbers occur twice (an assistance transaction and a
   later failure); the conclusion (reference) stands, the reason should change.
3. **sf-311-cases-2023q1, `media_url`, key.** The engine makes it an identifier (the one false
   row identifier in the baseline). It is unique on 99.8% of filled rows but 42.4% missing and
   not built from the request number (5.7% of links hold it), so `neither` (labelled sure)
   follows K2; no change proposed.
4. **sf-311-cases-2023q1, `service_details`, personal.** 19,054 of the 21,779 distinct values
   come from the service "Parking Enforcement" (23,302 rows). These one-off values may
   describe vehicles; whether they hold plate numbers was not checked (it would mean reading
   values). The personal label (`no`, sure) is not in the review list; a reviewer may want to
   look.
5. **Placeholders.** `requisition_no` uses 0 on 1,033 purchase orders, `FIN` uses 0 on 745
   failures (all before 1970 and some later), and 17.2% of sf-311 points are (0, 0). They
   are missing values, not codes; it matters for any statistic of these columns.
6. **sba-7a-loans, `FranchiseCode`.** Labelled `category` (K3: a code with its own description
   column). A franchise code names one franchise brand, an organisation, which by C1 would be a
   reference. K3 and C1 point different ways for "a code of an individual thing that has a
   description column". Not in the review list; see the scheme questions.

## Questions about the scheme

1. **K3 against C1.** "A code with its own description column is `category`" (K3) and
   "individual things are references" (C1) conflict for codes of individual organisations that
   come with a name column (franchise codes, possibly agency codes). The airline codes have no
   description column in the flights file, so C1 alone decides them. A sentence saying which
   rule wins would remove the doubt; this proposal assumes C1 decides the key and K3 the kind
   of the description column.
2. **Empty columns in the score.** 13 of the review items (the empty LA `vin`, `Div3*` to
   `Div5*`) and `VEHICLE_OPERATOR` are columns with no value in the file. Their labels follow
   meaning (R-EMPTY), but no detector can find a key or personal data in a column without
   values. Suggest that `score.py` leave columns with no values out of precision and recall
   (and list them), as it already leaves out `depends`.
3. **Composite keys.** The scheme has no per-column answer for "part of a composite key". K4
   covers ordinals within a parent; R-PART-KEY proposes the rest. An alternative is a fourth
   key answer (`part`), scored apart; it would make the four R-PART-KEY items and `SPORDER`
   explicit instead of `neither`.
4. **"Most rows" in K5.** K5 depends on the publisher saying what most rows hold, which
   publishers rarely say. R-MIXED-NAME adds "or the data show". The measurement used here (a
   company-word floor and a plain-words ceiling) brackets the share but cannot always settle a
   majority without reading names.
5. **Engine decisions as review triggers.** 72 of the 90 items are in the list because the
   engine disagreed with a not-sure label, so the review effort follows the engine's errors.
   Labels marked `likely` that the engine happens to agree with were not reviewed; a random
   sample of those would show whether `likely` labels are as reliable as these turned out to be
   (81 of 90 kept).

## Evidence by dataset

Shared evidence, cited by the entries. Figures are from `results/review-stats.md`.

**E-BTS (bts-ontime-2023-01, flights file, 538,837 rows).**
- (a) Airline codes: `Reporting_Airline`, `DOT_ID_Reporting_Airline`,
  `IATA_CODE_Reporting_Airline` have 15 values each (12 in the first 400,000 rows the protocol
  reads), none missing; each maps one to one onto the other two (100% both ways); all 15
  `Reporting_Airline` values are codes of `L_UNIQUE_CARRIERS` (1,780 rows). Every tail number
  belongs to a single carrier (5,403 of 5,403). Shapes `A+` 66%, `9A` 34% (two characters);
  DOT ids five digits.
- (b) Airports: `Origin`, `OriginAirportID`, `OriginAirportSeqID` (and the `Dest` trio) have
  339 values each, none missing, one to one with each other (100% both ways); all 339 ids are
  codes of `L_AIRPORT_ID` (6,918 codes). Shapes: three letters, five digits, seven digits.
  Commonest origins: ATL, DEN, DFW, ORD, LAS. `Div1Airport`/`ID`/`SeqID`: filled on 1,443
  rows (0.3%), 170 values, all in `L_AIRPORT_ID`, 168 of them among the month's origin and
  destination airports. `Div2*`: 22 rows, 13 values, all in `L_AIRPORT_ID`. `Div3*`, `Div4*`,
  `Div5*`: no value on any row. 1,345 flights are diverted.
- (c) Tail numbers: `Tail_Number` 5,412 values, 0.2% missing, median 102 flights per
  aircraft, shape `A9{3}A+` 95% (US registration form); `Div1TailNum` 1,135 rows, 1,003
  values; `Div2TailNum` 8 rows; `Div3TailNum` to `Div5TailNum` no value.
- (d) Flight number: 5,874 values, digits only, 1 to 4 digits; the same number is used by up
  to 10 carriers (one carrier only for 13.2% of numbers). Unique combinations: number + date
  6.6% of rows; carrier + number + date 66.5%; carrier + number + date + origin 100%. Over the
  month, a carrier + number pair keeps one route for 46.6% of pairs (35.7% of their rows), one
  scheduled departure time at a given origin for 53.3%, and one aircraft for 1.2%. 53.1% of
  the 21,068 pairs fly on 25 or more of the 31 days.
- Publisher (BTS TranStats field list, https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ):
  `Reporting_Airline` "Unique Carrier Code. When the same code has been used by multiple
  carriers, a numeric suffix is used for earlier users"; `DOT_ID_Reporting_Airline` "An
  identification number assigned by US DOT to identify a unique airline (carrier)";
  `IATA_CODE_Reporting_Airline` "Code assigned by IATA and commonly used to identify a
  carrier. As the same code may have been assigned to different carriers over time, the code
  is not always unique"; `OriginAirportID` "An identification number assigned by US DOT to
  identify a unique airport"; `OriginAirportSeqID` "An identification number assigned by US
  DOT to identify a unique airport at a given point of time"; `Origin` "Origin Airport";
  `Dest` "Destination Airport"; `Div1Airport` "Diverted Airport Code1"; `Div1AirportID` "Airport ID of Diverted Airport 1.
  Airport ID is a Unique Key for an Airport"; `Div1AirportSeqID` "Airport Sequence ID of
  Diverted Airport 1. Unique Key for Time Specific Information for an Airport"; `Div1TailNum`
  "Aircraft Tail Number for Diverted Airport Code1"; `Tail_Number` "Tail Number";
  `Flight_Number_Reporting_Airline` "Flight Number" (no further description). SOURCE.md:
  "flights.Reporting_Airline -> L_UNIQUE_CARRIERS.Code"; "flights.OriginAirportID ->
  L_AIRPORT_ID.Code; flights.DestAirportID -> L_AIRPORT_ID.Code (... Div1AirportID..Div4AirportID
  too)"; "aircraft tail numbers appear; they identify aircraft, not people".

**E-BRPO (batonrouge-purchase-orders, 346,634 rows).** Publisher (portal column descriptions,
https://data.brla.gov/api/views/2ung-w7t4.json): "a PO/Contract is made up of two components:
a header and one or many detail items"; "header information will be duplicated on all detail
items". `source_document` "Numeric ID of the PO/Contract"; `requisition_no` "Requisition
number used for purchase."; `annual_contract` "For PO only, the annual contract this PO was
purchased from"; `source_doc_desc` "Description of the good/service being procured.";
`item_description` "Description of good or service being ordered on this PO/Contract line
item." Statistics: 93,572 document numbers, each with exactly one header row (100%), median 2
rows per document (max 200); document + item number unique on 99.8% of detail rows; the
document number determines vendor and input date on 100% of documents.

**E-FDIC (fdic-failed-banks, 4,117 rows).** Publisher (FDIC BankFind API field definitions,
https://api.fdic.gov/banks/docs/failure_properties.yaml): `CERT` "The certificate number
assigned by the FDIC used to identify institutions and for the issuance of insurance
certificates."; `FIN` "Financial Institution Number (FIN) is a unique number assigned to the
institution as an Assistance Agreement, Conservatorship, Bridge Bank or Receivership."
`RESTYPE` has two values, FAILURE (3,524 rows) and ASSISTANCE. `ID` is unique on every row.

**E-PLACE (event and business locations).** README, personal `depends`: "addresses and points
of businesses or events (a citation, a complaint about a property)"; P3: "An address or point
given at block or intersection level is `no`."

## Entries

Each entry: the label as it stands (kind, personal, key, with confidence), the item's
question in bold, the publisher's definition, the statistics, the rule, the proposal and
confidence, the strongest argument for the rejected reading, and the engine's decision.

### Labels marked unsure

#### U01. bts-ontime-2023-01 `Reporting_Airline`: key
- Label: reference (likely), no (sure), **key reference (unsure)**.
- Publisher: "Unique Carrier Code" (E-BTS); SOURCE.md links it to `L_UNIQUE_CARRIERS.Code`.
- Statistics: E-BTS (a): 15 airlines, one to one with the DOT id and IATA code, all in the
  carrier lookup table; each aircraft flies for one carrier.
- Rule: R-ENTITY (C1 "an airline ... [is a] reference"; C4 "a 12-airline carrier code is a
  reference").
- Proposal: **KEEP** key = reference, mark sure. Confidence **high**.
- Rejected reading (category): 15 levels look like a classification, and K3 calls a code with
  a lookup table `category`; but C4 settles exactly this case, and K3 is about codes with a
  description column, which this table does not have.
- Engine: feature/categorical (not a reference).

#### U02. bts-ontime-2023-01 `DOT_ID_Reporting_Airline`: key
- Label: reference (likely), no (sure), **key reference (unsure)**.
- Publisher: "An identification number assigned by US DOT to identify a unique airline
  (carrier)" (E-BTS).
- Statistics: E-BTS (a): 15 five-digit values, one to one with `Reporting_Airline`.
- Rule: R-ENTITY.
- Proposal: **KEEP** key = reference, mark sure. Confidence **high**.
- Rejected reading (neither, as a duplicate of `Reporting_Airline`): it carries no
  information the carrier code lacks; but the scheme labels each column by its meaning, and
  duplicates of a key are keys (the airport id, sequence id and code are all references).
- Engine: feature/discrete.

#### U03. bts-ontime-2023-01 `IATA_CODE_Reporting_Airline`: key
- Label: reference (likely), no (sure), **key reference (unsure)**.
- Publisher: "Code assigned by IATA and commonly used to identify a carrier ... the code is not
  always unique" (over time) (E-BTS).
- Statistics: E-BTS (a): 15 values, one to one with `Reporting_Airline` in this month.
- Rule: R-ENTITY.
- Proposal: **KEEP** key = reference, mark sure. Confidence **high**.
- Rejected reading (category, because the publisher says the code is not unique): the
  non-uniqueness is across decades; within the file it names one airline per value.
- Engine: feature/categorical.

#### U04. bts-ontime-2023-01 `Flight_Number_Reporting_Airline`: kind and key
- Label: **kind category (unsure)**, no (sure), **key neither (unsure)**.
- Publisher: "Flight Number", nothing more (E-BTS); SOURCE.md silent.
- Statistics: E-BTS (d): the number names a flight only together with carrier, date and
  origin (unique on 100% of rows only with all four); a carrier + number pair keeps one route
  for 47% of pairs and one aircraft for 1.2%; numbers are shared by up to 10 carriers.
- Rule: R-PART-KEY: a code meaningful only within its scope is `category`, key `neither`; the
  composite belongs to question (d) (see observation 1).
- Proposal: **KEEP** kind = category, key = neither, mark sure. Confidence **medium**.
- Rejected reading (reference to a scheduled service): airlines publish flight numbers as
  recurring services, and 53% of carrier + number pairs fly on 25+ days of the month; with the
  carrier it names a schedule entry. Against it: the pair does not keep its route or times for
  half the pairs, no table of services exists, and the number alone (the column labelled) is
  shared across carriers.
- Engine: feature/discrete (agrees: not a key).

#### U05. batonrouge-purchase-orders `source_doc_desc`: key
- Label: free_text (likely), no (likely), **key neither (unsure)**.
- Publisher: "Description of the good/service being procured." (E-BRPO).
- Statistics: 52,803 distinct values over 346,634 rows (15.2%), none missing, lengths 1 to 50,
  word shapes (`A+ A+ A+ A+` 15%); the document number determines it on 100% of documents (it
  is a header attribute copied to each line). Values not printed (hand-typed text).
- Rule: R-ATTRIBUTE (the definition of `neither`: the column names neither this record nor
  another).
- Proposal: **KEEP** key = neither, mark sure. Confidence **high**.
- Rejected reading (reference): it repeats across rows like a key and is fixed per purchase
  order; but it describes the order, is not unique per order (17,260 rows share the commonest
  description) and could not be the key of another table.
- Engine: excluded/text (agrees: not a key).

#### U06. batonrouge-purchase-orders `annual_contract`: key
- Label: reference (likely), no (likely), **key reference (unsure)**.
- Publisher: "For PO only, the annual contract this PO was purchased from" (E-BRPO).
- Statistics: 87.2% missing; filled on 14.8% of purchase-order headers and on no contract
  header (as documented); 648 values, nine digits; a median 4 purchase orders per contract
  (p90 38, max 816; 23.6% used once); constant within a document (100%); the contract
  determines the vendor for 99.8% of contracts. Only 8 of the 648 numbers are document
  numbers in this table (contracts are numbered differently; the contract records are outside
  this export).
- Rule: R-SUBJECT-ID: the number of another document (a contract), repeating across the
  documents bought under it.
- Proposal: **KEEP** key = reference, mark sure. Confidence **high**.
- Rejected reading (neither, as most contracts are not in the table): a reference need not
  resolve inside the file; C (reference) says "could be the key of a row in another table".
- Engine: feature/discrete (missed).

#### U07. batonrouge-purchase-orders `item_description`: key
- Label: free_text (sure), no (likely), **key neither (unsure)**.
- Publisher: "Description of good or service being ordered on this PO/Contract line item."
- Statistics: 27.0% missing (header rows have none), 192,199 distinct (75.9% of filled rows),
  90.4% of values seen once, length median 85 and maximum 34,844. Values not printed.
- Rule: R-ATTRIBUTE.
- Proposal: **KEEP** key = neither, mark sure. Confidence **high**.
- Rejected reading (row identifier, as values are mostly unique): uniqueness comes from the
  text being long and hand-typed, not from design; 1,041 lines share the commonest text.
- Engine: excluded/text (agrees).

#### U08. fdic-failed-banks `CERT`: key
- Label: reference (sure), no (sure), **key reference (unsure)**.
- Publisher: "The certificate number assigned by the FDIC used to identify institutions"
  (E-FDIC); SOURCE.md "CERT empty for old failures".
- Statistics: 11.9% missing (100% before 1970, 6.3% in the 1970s, none since); 3,585 values,
  98.8% seen once, but 44 numbers occur twice (43 failure rows and 45 assistance rows among
  them: an institution assisted and later failed, or failed and was assisted); for those 44,
  the name differs between the two rows in 73% of cases (renamed institutions).
- Rule: R-SUBJECT-ID (C3): the table is one row per resolution event, not one row per bank.
- Proposal: **KEEP** key = reference, mark sure. Confidence **high**. (The evidence text
  should drop "because a bank fails once"; observation 2.)
- Rejected reading (row identifier): 98.8% of filled values are unique and the subject of the
  row is the bank; but uniqueness is not by design (44 repeats), 12% are missing, and `ID` is
  the row identifier.
- Engine: feature/discrete (missed).

#### U09. fdic-failed-banks `FIN`: key
- Label: reference (likely), no (sure), **key reference (unsure)**.
- Publisher: "a unique number assigned to the institution as an Assistance Agreement,
  Conservatorship, Bridge Bank or Receivership" (E-FDIC).
- Statistics: never empty, but 0 on 745 rows (every failure before 1970, 96% of the 1970s,
  8.5% of the 1980s, 6.2% of the 2000s): a missing value. Of the other 3,372 rows, 3,166 values, 98.1% seen once;
  60 values are shared by 266 rows (251 of them assistance transactions, 184 in 1988), up to
  59 institutions under one number, which then name 59 different certificates. 75% of the
  shared numbers have all their rows on one date.
- Rule: R-SUBJECT-ID: the number names a resolution (a receivership or an assistance
  agreement), which can cover several institutions.
- Proposal: **KEEP** key = reference, mark sure. Confidence **medium**.
- Rejected reading (row identifier): the row is a resolution event and FIN numbers the
  resolution, unique on 98% of rows with a number; one could call it the row's own number.
  Against it: one agreement covers up to 59 rows by design, and 745 rows have none.
- Engine: feature/discrete (missed).

#### U10. sba-7a-loans: subject
- Label: **subject `BorrName` (unsure)**, "loan".
- Publisher: data dictionary (`7a_504_foia_data_dictionary.xlsx`): `BorrName` "Borrower name";
  no loan number among the 42 fields. SOURCE.md: "many are sole proprietors or small
  businesses named after the owner".
- Statistics: 403,644 rows; 335,583 distinct names, 83.6% seen once; a repeated name keeps one
  street for 59.6% of names and one ZIP for 86.3%, so a name is not one borrower; name +
  approval date + amount is unique on 99.1% of rows (not by design).
- Rule: R-NO-KEY-SUBJECT (S1 made precise): the row is a loan, which has neither an identifier
  nor a name here; the borrower is a related party. Same reading as hmda-de-2022 ("public LAR
  has no application identifier"; subject none).
- Proposal: **CHANGE** subject `BorrName` -> none (`-`). Confidence **medium**.
- Rejected reading (keep `BorrName`): borrower attributes (business type 99.7%, NAICS code
  83%) follow the name, so the borrower behaves like an entity with attributes, and S1 allows a
  name when there is no identifier. Against it: the name names the borrower, not the loan,
  and identical names belong to different borrowers.
- Engine: no entity group on `BorrName` (outcome "missed"); with the change, "no subject
  labelled".

#### U11. la-parking-citations-2025q1 `vin`: kind and key
- Label: **kind reference (unsure)**, depends (likely), **key reference (unsure)**.
- Publisher: the portal gives no description for `vin` (https://data.lacity.org/api/views/4f5p-udkv.json,
  description empty); SOURCE.md "vin is 0 percent filled in this slice".
- Statistics: no value on any of the 469,629 rows.
- Rule: R-EMPTY: label by meaning. A vehicle identification number names one vehicle, which
  can be cited many times (C: reference).
- Proposal: **KEEP** kind = reference, key = reference, mark sure. Confidence **medium** (the
  meaning rests on the column name; the publisher documents nothing).
- Rejected reading (`other`, `no`, `neither` because the column is empty and undocumented):
  R-EMPTY's fallback applies only when no meaning is documented; "vin" in a citation table has
  one meaning. If the reviewer takes the column name as no documentation, the fallback is the
  alternative.
- Engine: constant/categorical (missed).

#### U12. sf-311-cases-2023q1 `service_details`: kind and key
- Label: **kind category (unsure)**, no (sure), **key neither (unsure)**.
- Publisher: "The human readable name of the service request details" (portal, Request
  Details, https://data.sf.gov/api/views/vw6y-z8j6.json); the third level under
  `service_name` and `service_subtype` (SOURCE.md "a hierarchy service_name > service_subtype
  > service_details").
- Statistics: whole file 202,918 rows, 21,779 distinct (the label's 7,300 is the sample). By
  rows: 88.0% hold one of 447 values used on 10+ rows (83.1% one of 126 values used on 100+
  rows); 9.7% hold a value used once. 43.9% contain underscores (form-style labels such as
  `City_garbage_can_overflowing`); commonest: 'Other Loose Garbage',
  'City_garbage_can_overflowing', 'Boxed or Bagged Items'. The one-off values come almost all
  from 'Parking Enforcement' (19,054 distinct over 23,302 rows) and 'Abandoned Vehicle' (1,481
  over 4,542). A detail value maps to one subtype for 84% of repeated values.
- Rule: R-MOSTLY-LABELS (K6 extended): most rows hold repeated labels.
- Proposal: **KEEP** kind = category (confidence **medium**), key = neither (confidence
  high), mark sure.
- Rejected reading (free_text): by distinct values the column is 90% one-off text typed for
  the record, and for two services it is free text throughout. A reviewer who judges by
  distinct values or by the parking subset would choose `free_text`.
- Engine: excluded/text.

#### U13. sf-311-cases-2023q1 `media_url`: personal
- Label: other (sure), **personal no (unsure)**, neither (sure).
- Publisher: "A URL to media associated with the request, e.g. an image." (portal).
- Statistics: 42.4% missing; 116,652 values, 99.8% unique; hosts mobile311.sfgov.org 99.7%
  (https 94.0%, http 5.7%), a few image hosts; 93.8% end in an image file extension; 5.7%
  contain the request number. Filled mostly for requests from the mobile app (78.4%) and
  Twitter (59.1%). Values not printed.
- Rule: R-LINK: the link carries no name, contact or personal identifier.
- Proposal: **KEEP** personal = no, mark sure. Confidence **medium**.
- Rejected reading (depends): the linked photographs are taken by members of the public and
  can show people, homes or number plates, which is close to "narratives written by or about
  members of the public" (`depends`). The scheme's question is about the column's values, and
  a photograph's content cannot be judged from the link.
- Engine: identifier/string (no personal flag; agrees on personal).

#### U14. sf-registered-businesses `ownership_name`: kind
- Label: **kind person_name (unsure)**, yes (likely), neither (likely).
- Publisher: "Business owner(s) name" (portal, https://data.sf.gov/api/views/g8m3-pdis.json).
  SOURCE.md: "ownership_name is often a natural person (sole proprietors)".
- Statistics: 370,100 rows, 260,839 business accounts; the account determines the owner name
  (100%). Per account: 45.6% of names hold a company-form word; 50.4% are two to four plain
  words without one (a ceiling for natural persons); 4.0% neither. For 39.0% of accounts the
  trade name equals the owner name. Values not printed.
- Rule: R-MIXED-NAME (K5): the publisher says "often", not "most"; the data bracket natural
  persons between well under and at most about half. K5 then gives `organisation_name` with
  personal `depends`.
- Proposal: **CHANGE** kind person_name -> organisation_name (personal in D32). Confidence
  **medium**.
- Rejected reading (person_name, yes): the plain-word ceiling (50.4%) is above half and the
  publisher's field is the owner, who for a sole proprietor is a person. Against it: the
  ceiling includes trade names without company words, and the floor of organisations is
  45.6%, so a majority of persons is not shown.
- Engine: excluded/text (no personal note).

#### U15. nhtsa-complaints-slice `VIN`: kind
- Label: **kind category (unsure)**, no (likely), neither (likely).
- Publisher: CMPL.txt field layout (https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt): "15 VIN
  CHAR(11) VEHICLE'S VIN#". SOURCE.md: "a partial VIN (11 chars)".
- Statistics: 2.5% missing (filled for 99% of vehicle complaints, never for tyres, child seats
  or equipment); 42,023 values; 99.9% exactly 11 characters; none contains I, O or Q
  (consistent with VIN rules); character 10 equals the model-year code of `YEARTXT` on 99.7%
  of 95,458 rows; the value determines make (99.8%), model (99.0%) and year (99.8%); 28.2% of
  values appear on several complaints (max 40). Values not printed.
- Rule: R-PARTIAL-VIN: characters 1 to 11 (manufacturer, vehicle descriptor, check digit,
  year, plant) name a vehicle type, not a vehicle.
- Proposal: **KEEP** kind = category, mark sure. Confidence **high**.
- Rejected reading (reference): the README lists "a vehicle identification number" under
  `depends`, and with city and state a partial VIN narrows the vehicle; that is a
  quasi-identifier (P1), not an identifier, and the serial part that makes it one vehicle is
  absent.
- Engine: excluded/string.

#### U16. nhtsa-complaints-slice `VEHICLE_OPERATOR`: kind, personal and key
- Label: **kind category (unsure), personal no (unsure), key neither (unsure)**.
- Publisher: CMPL.txt: "51 VEHICLE_OPERATOR CHAR(40) VEHICLE OPERATOR'S NAME". SOURCE.md:
  "VEHICLE_OPERATOR (field 51) was empty in all 418,884 records" (the label's "meaning not
  given" predates reading CMPL.txt).
- Statistics: no value on any of the 98,015 rows.
- Rule: R-EMPTY: label by the documented meaning; a person's name is `person_name`, `yes`
  ((b), first line).
- Proposal: **CHANGE** kind category -> person_name, personal no -> yes; **KEEP** key =
  neither; mark all sure. Confidence **high**.
- Rejected reading (keep `category`, `no`): an empty column holds nothing personal in this
  file; but the label describes the column, which NHTSA defines as a name, and the same field
  could be filled in another release. The scoring consequence is in scheme question 2.
- Engine: constant/categorical.

#### U17. epa-aqs-daily-pm25-2023 `Site Num`: key
- Label: reference (likely), no (sure), **key reference (unsure)**.
- Publisher: AQS file formats (https://aqs.epa.gov/aqsweb/airdata/FileFormats.html): "A unique
  number within the county identifying the site."; "A unique site is identified by the
  combination of state code, county code, and site number (within county)."
- Statistics: 847,162 rows; 274 four-digit values (commonest 0002, 0004, 0003, 0007, 0005);
  1,014 sites as state + county + site number. One value names up to 53 different sites (one
  site only for 58% of values, which hold 16% of rows). Site number alone determines latitude
  for 16.4% of rows; the three-part site determines latitude and site name on 100%.
- Rule: R-PART-KEY: the column names the site only with state and county, which C1 already
  makes non-keys; the subject is the composite (S4), as labelled.
- Proposal: **CHANGE** key reference -> neither and kind reference -> category (a key-less
  column cannot have kind `reference`, `scheme.check_consistent`). Confidence **medium**.
- Rejected reading (keep reference): a monitoring site is an individual thing (C1), and the
  site number is the only part of its key that distinguishes sites; labelling it `neither`
  says the table has no reference column for its main entity. The composite subject records
  that, and as a single column the number merges unrelated sites.
- Engine: feature/discrete (agrees with the proposal).

#### U18. usgs-earthquakes-2023 `place`: kind
- Label: **kind other (unsure)**, no (sure), **key neither (unsure)**.
- Publisher: ComCat event terms (https://earthquake.usgs.gov/data/comcat/data-eventterms.php):
  "Textual description of named geographic region near to the event. This may be a city name,
  or a Flinn-Engdahl Region name."; "We use a GeoNames dataset to reference populated places
  that are in close proximity to a seismic event"; beyond 300 km, the Flinn-Engdahl
  regionalisation is used.
- Statistics: 27,301 rows, 17,019 distinct; 73.0% of the form "<n> km <direction> of <place>",
  the rest region names (commonest: 'Rat Islands, Aleutian Islands, Alaska', 'south of the
  Fiji Islands', 'South Sandwich Islands region').
- Rule: R-GENERATED (K6): "Generated or templated phrases (a distance from a named place) are
  `other`".
- Proposal: **KEEP** kind = other and key = neither (a place description names no record),
  mark sure. Confidence **high**.
- Rejected reading (free_text): the value varies per event like a narrative; but it is produced
  by the network's software from coordinates, not written by a person.
- Engine: excluded/text.

### Disagreements where the label is not sure

#### D01. cms-hospital-cost-report-2024 `Provider CCN`: reference
- Label: reference (sure), no (likely), **key reference (likely)**.
- Publisher: CMS cost report data dictionary: the CMS Certification Number (CCN), worksheet S-2
  Part I line 3 (https://data.cms.gov/sites/default/files/2022-12/47c231b2-3b8e-4b97-bbdd-d92e762330ff/Hospital%20Cost%20Report%20Data%20Dictionary_508.pdf;
  the PDF text could not be extracted here, the wording is from the search summary of it).
  SOURCE.md: "more than one report per provider is possible (fiscal year begin/end dates)".
- Statistics: 6,109 rows, `rpt_rec_num` unique; 6,026 CCNs, 81 with two or three reports; CCN +
  fiscal-year start unique on 100%; a repeated CCN keeps its street address in 96% of cases.
- Rule: R-SUBJECT-ID (C3).
- Proposal: **KEEP** reference, mark sure. Confidence **high**.
- Rejected reading (row identifier): 98.7% of CCNs appear once; but the publisher says a
  provider can file more than one report, and 81 do.
- Engine: feature/discrete (missed).

#### D02. fdic-failed-banks `CERT`: reference
- As U08. **KEEP** reference, mark sure. Confidence **high**. Engine: feature/discrete.

#### D03. fdic-failed-banks `FIN`: reference
- As U09. **KEEP** reference, mark sure. Confidence **medium**. Engine: feature/discrete.

#### D04. sba-7a-loans `BorrName`: personal
- Label: organisation_name (likely), **personal depends (likely)**, neither (sure).
- Publisher: "Borrower name"; `BusinessType` "Borrower Business Type - Individual, Partnership,
  or Corporation" (data dictionary). SOURCE.md: "many are sole proprietors or small businesses
  named after the owner".
- Statistics: business type CORPORATION 379,918 rows (94.1%), INDIVIDUAL 19,366 (4.8%),
  PARTNERSHIP 4,315. All rows: 90.9% of names hold a company-form word, 7.1% are plain words
  without one. Among INDIVIDUAL rows: 28.1% company-form word, 63.6% plain words. Values not
  printed.
- Rule: R-MIXED-NAME: organisations are most rows; natural persons a minority.
- Proposal: **KEEP** depends, mark sure. Confidence **high**.
- Rejected reading (yes): every individual borrower's name is personal data; but that is at
  most about 5% of rows (`depends` exists for exactly this).
- Engine: excluded/text, no personal note (missed).

#### D05. sba-7a-loans `BorrName`: type
- Label: **kind organisation_name (likely)**.
- Evidence as D04.
- Rule: R-MIXED-NAME (K5).
- Proposal: **KEEP** organisation_name, mark sure. Confidence **high**.
- Rejected reading (free_text, as the engine treats it): names are not text written for the
  record.
- Engine: excluded/text.

#### D06. sba-7a-loans `FranchiseName`: type
- Label: **kind code_description (likely)**, no (sure), neither (sure).
- Publisher: `FranchiseCode` "Franchise Code"; `FranchiseName` "Franchise Name (if applicable)"
  (data dictionary).
- Statistics: 88.0% missing; 3,631 names for 3,792 codes; the code determines the name on
  100% of repeated codes, the name the code on 99.4%; only 175 rows have one of the pair
  without the other. Commonest names: 'The UPS Store', 'Hotworx', 'Subway' (brands, not
  people).
- Rule: R-CODE-DESC (K3): "the description is `code_description`".
- Proposal: **KEEP** code_description, mark sure. Confidence **high**.
- Rejected reading (organisation_name): the value is the name of a franchise brand, an
  organisation; K3 takes precedence for a name that describes a code beside it (see scheme
  question 1).
- Engine: excluded/text.

#### D07. batonrouge-purchase-orders `annual_contract`: reference
- As U06. **KEEP** reference, mark sure. Confidence **high**. Engine: feature/discrete.

#### D08. batonrouge-purchase-orders `requisition_no`: reference
- Label: reference (likely), no (sure), **key reference (likely)**.
- Publisher: "Requisition number used for purchase." (E-BRPO).
- Statistics: never empty; 0 on 1,033 headers (no requisition); 18,219 values of 1 to 6
  digits. A number is used by a median of 5 purchase orders (max 1,033 for 0); it appears in a
  median of 5 different input years and 4 departments (one year only for 14%); a repeated
  number keeps one department for 1.5% of numbers and one vendor for 0.2%. Within department
  and year, a number keeps one vendor for 93.5% and 79% of department + number pairs have one
  order (`review_stats.py`, section brpo, header rows grouped by number, department and the
  year of `input_date`).
- Rule: R-PART-KEY: the number names a requisition only within department and year (the
  numbering restarts); alone it names no single record.
- Proposal: **CHANGE** key reference -> neither and kind reference -> category. Confidence
  **medium**.
- Rejected reading (keep reference): the publisher defines it as the number of another
  document (the requisition), and with department and year it is one; it is the same case as
  `Site Num` and the same alternative (a `part` key answer, scheme question 3) applies.
- Engine: feature/discrete (agrees with the proposal).

#### D09. batonrouge-purchase-orders `source_document`: reference
- Label: reference (sure), no (likely), **key reference (likely)**.
- Publisher: "Numeric ID of the PO/Contract"; header and detail rows share it (E-BRPO).
- Statistics: E-BRPO: 93,572 documents, one header each, median 2 rows per document; the
  number determines vendor and date on 100%.
- Rule: R-SUBJECT-ID (C3): rows are header and lines, not one per order (S2: the parent's
  key).
- Proposal: **KEEP** reference, mark sure. Confidence **high**.
- Rejected reading (row identifier): it is the identifier of the order the row belongs to,
  and unique on header rows; but 73% of rows are detail lines repeating it.
- Engine: feature/discrete (missed).

#### D10. la-parking-citations-2025q1 `geocodelocation`: personal
- Label: coordinate (sure), **personal depends (likely)**, neither (sure).
- Publisher: "geo location" (portal); dataset "Parking citations with latitude / longitude".
- Statistics: WKT points, 419,927 distinct over 469,629 rows (95.9% seen once), 7 or 8 decimal
  places; the same point as `loc_lat`/`loc_long`. A citation address maps to many points
  (one point for 7% of repeated addresses), so points are recorded per citation, not geocoded
  per address. Values not printed.
- Rule: R-EVENT-PLACE: the point of a citation at house level.
- Proposal: **KEEP** depends, mark sure. Confidence **high**.
- Rejected reading (no, the point of an event on a public street): the README places event
  points under `depends` explicitly; a car parked in front of a home can point at the home.
- Engine: excluded/text (missed).

#### D11. la-parking-citations-2025q1 `loc_lat`: personal
- As D10: 409,513 distinct, 93.6% seen once, 7 or 8 decimal places (96%); 0.1% outside 33-35
  degrees. **KEEP** depends, mark sure. Confidence **high**. Engine: feature/continuous.

#### D12. la-parking-citations-2025q1 `loc_long`: personal
- As D10: 410,318 distinct, 7 or 8 decimal places. **KEEP** depends, mark sure. Confidence
  **high**. Engine: feature/continuous.

#### D13. la-parking-citations-2025q1 `location`: personal
- Label: street_address (sure), **personal depends (likely)**, neither (sure).
- Publisher: no description (portal); SOURCE.md example is a house number and street.
- Statistics: 171,416 distinct, 57.6% seen once; 94.5% start with a house number, 1.4% are
  intersections; shapes `9{4} A+ A+` 31%. Values not printed.
- Rule: R-EVENT-PLACE.
- Proposal: **KEEP** depends, mark sure. Confidence **high**.
- Rejected reading (no): as D10.
- Engine: excluded/text (missed).

#### D14. la-parking-citations-2025q1 `vin`: personal
- As U11 (no value in the file). Rule: R-EMPTY; a full VIN is `depends` by the README's list.
- Proposal: **KEEP** depends, mark sure. Confidence **medium**.
- Rejected reading (no, because the column is empty): see U11. Engine: constant/categorical.

#### D15. la-parking-citations-2025q1 `vin`: reference
- As U11. **KEEP** reference, mark sure. Confidence **medium**. Engine: constant/categorical.

#### D16. montgomery-food-inspections `business_name`: personal
- Label: organisation_name (sure), **personal no (likely)**, neither (likely).
- Publisher: `business_name` "Name of establishment"; `owner` "Name of entity owning
  establishment" (portal, https://data.montgomerycountymd.gov/api/views/dkrp-gr48.json).
  SOURCE.md: "Business and owner names are published (often companies, sometimes
  individuals)".
- Statistics: 9,254 establishments (registration numbers) in the 300,000-row prefix, all of
  business type 'Food Service Facility'; business names: 25.9% hold a company-form word, 45.6%
  plain words. 739 establishments (8.0%) have a business name equal to the owner name; for 262
  of them (2.8% of establishments) that owner name is two to four plain words with no company
  word, the shape of a person's name (`review_stats.py`, section mcfood: names compared per
  registration number, upper-cased). Values not printed.
- Rule: R-TRADE-NAME: some establishment names are the owner's own name.
- Proposal: **CHANGE** personal no -> depends. Confidence **medium**.
- Rejected reading (keep no): the column is the name of premises, not of a party, and the
  2.8% is a ceiling (some plain-word owner names are brands); `owner` already carries
  `depends`. Against it: the same reasoning gave `depends` to `dba_name` in
  sf-registered-businesses, and the column on its own names a person for some rows.
- Engine: pseudonym/categorical, personal note "organisation name" (consistent with the
  proposal).

#### D17. montgomery-food-inspections `location`: personal
- Label: coordinate (sure), **personal depends (likely)**, neither (sure).
- Publisher: "Geocoded Location" (portal).
- Statistics: 0.7% missing; 3,233 WKT points with 4 or 5 decimal places for 9,253
  establishments; a point is shared by several establishments in 89% of repeated points
  (buildings with several outlets); the registration number keeps one point for 96%.
- Rule: R-EVENT-PLACE: the point of a business.
- Proposal: **KEEP** depends, mark sure. Confidence **high**.
- Rejected reading (no): most are restaurants in commercial premises; but `address` is
  labelled `depends` for the same establishments, and the README lists business points under
  `depends` without separating premises from homes.
- Engine: excluded/text (missed).

#### D18. montgomery-food-inspections `registration_number`: reference
- Label: reference (sure), no (likely), **key reference (likely)**.
- Publisher: "Registration number for Restaurant" (portal).
- Statistics: 9,253 values, median 40 rows each; 31% of establishments have more than one
  inspection; the number determines business name (98.3%), owner (98.5%), address (98.4%).
- Rule: R-SUBJECT-ID.
- Proposal: **KEEP** reference, mark sure. Confidence **high**.
- Rejected reading (neither, a licence number as a category): it carries the establishment's
  attributes; it is an entity key.
- Engine: excluded/string (missed).

#### D19. seattle-code-complaints `latitude`: personal
- Label: coordinate (sure), **personal depends (likely)**, neither (sure).
- Publisher: "Latitude where code compliance activity occurs. May be missing for a small
  number of sites considered 'unaddressable.'" (portal, https://data.seattle.gov/api/views/ez4a-iug7.json).
  SOURCE.md: "addresses can refer to private residences".
- Statistics: 0.9% missing; 70,001 distinct, 8 decimal places on every value; the address
  determines the point for 94.5% of repeated addresses (points are geocoded per address).
- Rule: R-EVENT-PLACE: the point of the property complained about.
- Proposal: **KEEP** depends, mark sure. Confidence **high**.
- Rejected reading (yes, the address of a home): many complaints are about homes, and the
  README's `yes` covers "the address of a home"; but the README names "a complaint about a
  property" under `depends`, and the file does not say which properties are homes.
- Engine: feature/continuous (missed).

#### D20. seattle-code-complaints `location1`: personal
- As D19: "(lat, long)" text, 70,660 distinct. **KEEP** depends, mark sure. Confidence
  **high**. Engine: excluded/text.

#### D21. seattle-code-complaints `longitude`: personal
- As D19: 70,134 distinct, 8 decimal places. **KEEP** depends, mark sure. Confidence **high**.
  Engine: feature/continuous.

#### D22. seattle-code-complaints `originaladdress1`: personal
- Label: street_address (sure), **personal depends (likely)**, neither (sure).
- Publisher: "The street name and number of the record." (portal).
- Statistics: 0.5% missing; 79,325 distinct; 100% start with a house number, no
  intersections. Values not printed.
- Rule: R-EVENT-PLACE.
- Proposal: **KEEP** depends, mark sure. Confidence **high**.
- Rejected reading (yes): as D19.
- Engine: excluded/text (missed).

#### D23. sf-311-cases-2023q1 `lat`: personal
- Label: coordinate (sure), **personal depends (likely)**, neither (sure).
- Publisher: "Latitude of the location, using the WGS84 projection" (portal); `address` "Human
  readable address or description of location". SOURCE.md: "addresses can occasionally include
  member-of-public details".
- Statistics: 132,783 distinct, mostly 12 decimal places (65.6%); 17.2% of rows are the
  placeholder (0, 0); addresses: 77.2% start with a house number, 20.9% are intersections.
- Rule: R-EVENT-PLACE: the point of a request, mostly at house level.
- Proposal: **KEEP** depends, mark sure. Confidence **high**.
- Rejected reading (no, most requests are about public streets): the README puts event points
  under `depends`; a fifth are intersections (`no` under P3), the rest house-level.
- Engine: feature/continuous (missed).

#### D24. sf-311-cases-2023q1 `long`: personal
- As D23: 129,816 distinct. **KEEP** depends, mark sure. Confidence **high**. Engine:
  feature/continuous.

#### D25. sf-311-cases-2023q1 `point`: personal
- As D23 ("Combination of Latitude and Longitude for Socrata native maps"; 140,162 distinct).
  **KEEP** depends, mark sure. Confidence **high**. Engine: excluded/text.

#### D26. sf-311-cases-2023q1 `point_geom`: personal
- As D23 ("Combination of Latitude and Longitude in Point format"; 140,165 distinct). **KEEP**
  depends, mark sure. Confidence **high**. Engine: excluded/text.

#### D27. sf-311-cases-2023q1 `service_details`: type
- As U12 (kind). **KEEP** category, mark sure. Confidence **medium**. Engine: excluded/text.

#### D28. sf-fire-ems-calls-2023h1 `address`: personal
- Label: street_address (sure), **personal no (likely)**, neither (likely).
- Publisher: "Address of intersection or call box point associated with incident (obfuscated
  address to protect caller privacy)"; "Addresses are associated with an intersection or call
  box, not a specific address." (portal, https://data.sf.gov/api/views/nuek-vuh3.json).
- Statistics: 6,000 distinct over 176,696 rows; 99.4% contain "/" (an intersection); the 17%
  starting with digits are numbered streets (`9{2}A+ A+/A+ A+`, such as 05TH ST/...);
  commonest: 'STEVENSON ST/07TH ST/ODD FELLOWS WAY', 'EDDY ST/LEAVENWORTH ST'.
- Rule: R-EVENT-PLACE, P3 (intersection level is `no`).
- Proposal: **KEEP** no, mark sure. Confidence **high**.
- Rejected reading (depends): an intersection near a home can narrow a medical call to a few
  households; P3 decides that generalised places are `no`.
- Engine: pseudonym/categorical, personal note "address" (false alarm).

#### D29. sf-fire-ems-calls-2023h1 `unit_id`: reference
- Label: reference (likely), no (sure), **key reference (likely)**.
- Publisher: "Unit Identifier. For example E01 for Engine 1 or T01 for Truck 1." (portal).
- Statistics: 267 values (commonest E03, E01, E36, RC1, T03), median 594 rows each; call
  number + unit is unique on 100% (the `rowid`); a unit keeps one unit type for 87.6% of units
  (91.6% of rows); units answer calls in many station areas.
- Rule: R-ENTITY: an individual apparatus.
- Proposal: **KEEP** reference, mark sure. Confidence **high**.
- Rejected reading (category, 267 levels of a code): the values are individual vehicles, not
  types (the type is `unit_type`).
- Engine: feature/categorical (missed).

#### D30. sf-registered-businesses `certificate_number`: reference
- Label: reference (sure), no (likely), **key reference (likely)**.
- Publisher: "Seven digit number assigned to registered business accounts"; `uniqueid` "Unique
  formula: @Value(ttxid)-@Value(certificate_number)" (portal).
- Statistics: 260,839 accounts over 370,100 location rows; 21.3% of accounts have several
  locations (max 1,746); the account determines the owner name on 100%.
- Rule: R-SUBJECT-ID: rows are locations of an account.
- Proposal: **KEEP** reference, mark sure. Confidence **high**.
- Rejected reading (row identifier): 78.7% of accounts have one row; but the publisher's model
  is one row per location.
- Engine: feature/discrete (missed).

#### D31. sf-registered-businesses `location`: personal
- Label: coordinate (sure), **personal depends (likely)**, neither (sure).
- Publisher: "The latitude and longitude of the business location for mapping purposes."
  SOURCE.md: "addresses can be personal".
- Statistics: 3.0% missing; 128,024 distinct points with 6 to 9 decimals; the street address
  determines the point for 96.9% of repeated addresses.
- Rule: R-EVENT-PLACE: the point of a business, which for a sole proprietor can be a home.
- Proposal: **KEEP** depends, mark sure. Confidence **high**.
- Rejected reading (no): most are commercial premises; the README lists business points under
  `depends`.
- Engine: excluded/text (missed).

#### D32. sf-registered-businesses `ownership_name`: personal
- As U14. Rule: R-MIXED-NAME.
- Proposal: **CHANGE** personal yes -> depends. Confidence **medium**.
- Rejected reading (yes): as U14. Engine: excluded/text, no personal note (missed `yes`; with
  the change, a missed `depends`).

#### D33. sf-registered-businesses `ownership_name`: type
- As U14: **CHANGE** kind person_name -> organisation_name. Confidence **medium**. Engine:
  excluded/text.

#### D34. ct-nursing-facility-registry `ADDRESS`: personal
- Label: street_address (sure), **personal no (likely)**, neither (sure).
- Publisher: no column descriptions (portal, all empty); dataset "a list of licensed nursing
  facilities in Connecticut". SOURCE.md: "Business names, addresses and phone numbers of
  facilities. No resident-level data".
- Statistics: 255 distinct addresses over 2,771 facility-year rows (median 13 rows each: one
  per year); house-number shapes.
- Rule: R-INSTITUTION (P2: "the name, address, phone ... of a ... nursing facility ... are
  `no`").
- Proposal: **KEEP** no, mark sure. Confidence **high**.
- Rejected reading (depends, as business addresses): P2 names nursing facilities explicitly.
- Engine: pseudonym/categorical, personal note "address" (false alarm).

#### D35. ct-nursing-facility-registry `CT Credential Number`: reference
- Label: reference (likely), no (sure), **key reference (likely)**.
- Publisher: no description (portal). SOURCE.md: "identifiers (only about 50% have a federal
  provider number)".
- Statistics: 48.9% missing (empty for 2013-2018, filled from 2019); 369 values, median 4
  rows (years) each; with the year unique on 99.6%; a repeated number keeps one address for
  95.8% (the facility name varies in spelling: 55%). Shapes `9{4}`, `9{4}A`.
- Rule: R-SUBJECT-ID: the state licence of a facility, repeated over years.
- Proposal: **KEEP** reference, mark sure. Confidence **high**.
- Rejected reading (neither, half missing): missingness follows the reporting year, not the
  meaning.
- Engine: excluded/string (missed).

#### D36. ct-nursing-facility-registry `CT Credential Number`: type
- As D35 (kind). K2: "A key column is `record_id` or `reference`, whatever it looks like".
  **KEEP** reference, mark sure. Confidence **high**. Engine: excluded/string.

#### D37. ct-nursing-facility-registry `FACILITY TELEPHONE`: personal
- Label: phone (sure), **personal no (likely)**, neither (sure).
- Publisher: no description; SOURCE.md as D34.
- Statistics: 273 numbers, all `(9{3}) 9{3}-9{4}`, median 13 rows each (one per year).
- Rule: R-INSTITUTION (P2).
- Proposal: **KEEP** no, mark sure. Confidence **high**.
- Rejected reading (depends, as business phones): P2 names nursing facilities explicitly.
- Engine: pseudonym/categorical, personal note "phone number" (false alarm).

#### D38. ct-nursing-facility-registry `Federal Provider Number`: reference
- Label: reference (likely), no (sure), **key reference (likely)**.
- Publisher: no description (portal); SOURCE.md as D35.
- Statistics: 49.0% missing (from 2019 only); 582 values, but written in several forms
  (`9{2}-9{4}` 50.5%, `9{6}` 28.2%: the same CMS number with and without a dash), so the
  number of facilities is lower; with the year unique on 99.3%; keeps one address for 96.6%.
- Rule: R-SUBJECT-ID: the facility's CMS provider number.
- Proposal: **KEEP** reference, mark sure. Confidence **high**.
- Rejected reading (neither): as D35.
- Engine: excluded/string (missed).

#### D39. ct-nursing-facility-registry `Federal Provider Number`: type
- As D38 and D36. **KEEP** reference, mark sure. Confidence **high**. Engine: excluded/string.

#### D40. nhtsa-complaints-slice `VIN`: type
- As U15. **KEEP** category, mark sure. Confidence **high**. Engine: excluded/string.

#### D41. bls-laus-states-monthly (la.series.tsv) `area_code`: type
- Label: **kind region (likely)**, no (sure), neither (likely).
- Publisher: SOURCE.md: "series.area_code -> area.area_code"; la.area holds area_type_code,
  area_code, area_text.
- Statistics: 33,985 series, 8,351 area codes (15 characters, `A+9+`), all found in
  `la.area`; each code has one area type; la.area types range over states (A, 52),
  metropolitan areas, counties (F, 3,225), cities and towns (G, H) and others.
- Rule: R-REGION: kind `region` covers "a state, county, ... census area, or a code for one";
  C1 makes such codes non-keys.
- Proposal: **KEEP** region, mark sure. Confidence **high**.
- Rejected reading (reference, as the key of la.area): C1 covers this ("Levels of a
  classification are not references, even when a lookup table lists them").
- Engine: excluded/string.

#### D42. bls-laus-states-monthly (la.series.tsv) `series_title`: type
- Label: **kind code_description (likely)**, no (sure), neither (sure).
- Publisher: SOURCE.md lists `series_title` among the series columns; the BLS readme is not
  in the folder.
- Statistics: 33,777 distinct over 33,985 series (99.4%; 208 titles shared by two series);
  shapes "Measure: Area, ST (S/U)", for example 'Unemployment Rate: Anchorage
  Borough/municipality, AK (U)'.
- Rule: R-CODE-DESC (K3): the text describing the code `series_id` (as `Description` of
  L_AIRPORT_ID is labelled).
- Proposal: **KEEP** code_description, mark sure. Confidence **high**.
- Rejected reading (other, a templated phrase under K6): the title is built from measure, area
  and seasonal flag; but it is the published description of the row's key, which is what
  `code_description` is for.
- Engine: excluded/text.

#### D43. bts-ontime-2023-01 `DOT_ID_Reporting_Airline`: reference
- As U02. **KEEP** reference, mark sure. Confidence **high**. Engine: feature/discrete.

#### D44. bts-ontime-2023-01 `Dest`: reference
- Label: reference (likely), no (sure), **key reference (likely)**.
- Publisher: "Destination Airport"; `DestAirportID` "Destination Airport, Airport ID. An
  identification number assigned by US DOT to identify a unique airport." (field list).
- Statistics: E-BTS (b): 339 airports, one to one with `DestAirportID`, all in the lookup.
- Rule: R-ENTITY ("an airport ... [is a] reference").
- Proposal: **KEEP** reference, mark sure. Confidence **high**.
- Rejected reading (category, a code with a lookup table): C1 names airports.
- Engine: feature/categorical (missed).

#### D45. bts-ontime-2023-01 `DestAirportID`: reference
- As D44 (five-digit DOT airport id; SOURCE.md "DestAirportID -> L_AIRPORT_ID.Code"). **KEEP**
  reference, mark sure. Confidence **high**. Engine: feature/discrete.

#### D46. bts-ontime-2023-01 `DestAirportSeqID`: reference
- As D44 ("identify a unique airport at a given point of time"; seven digits; one to one with
  the airport id in this month). **KEEP** reference, mark sure. Confidence **high**. Engine:
  feature/discrete.

#### D47. bts-ontime-2023-01 `Div1Airport`: reference
- Label: reference (likely), no (sure), **key reference (likely)**.
- Publisher: "Diverted Airport Code1".
- Statistics: E-BTS (b): 1,443 rows (0.3%), 170 airports, all in the lookup.
- Rule: R-ENTITY.
- Proposal: **KEEP** reference, mark sure. Confidence **high**.
- Rejected reading (neither, too sparse to model): sparsity does not change meaning.
- Engine: feature/categorical (missed).

#### D48. bts-ontime-2023-01 `Div1TailNum`: reference
- Publisher: "Aircraft Tail Number for Diverted Airport Code1". Statistics: E-BTS (c): 1,135
  rows, 1,003 aircraft. Rule: R-ENTITY (an aircraft). **KEEP** reference, mark sure.
  Confidence **high**. Rejected reading: as D47. Engine: feature/categorical.

#### D49. bts-ontime-2023-01 `Div2Airport`: reference
- E-BTS (b): 22 rows, 13 airports, all in the lookup. Rule: R-ENTITY. **KEEP** reference,
  mark sure. Confidence **high**. Engine: feature/categorical.

#### D50. bts-ontime-2023-01 `Div2AirportID`: reference
- As D49. **KEEP** reference, mark sure. Confidence **high**. Engine: constant/categorical.

#### D51. bts-ontime-2023-01 `Div2AirportSeqID`: reference
- As D49. **KEEP** reference, mark sure. Confidence **high**. Engine: constant/categorical.

#### D52. bts-ontime-2023-01 `Div2TailNum`: reference
- E-BTS (c): 8 rows. Rule: R-ENTITY. **KEEP** reference, mark sure. Confidence **high**.
  Engine: constant/categorical.

#### D53-D64. bts-ontime-2023-01 `Div3Airport`, `Div3AirportID`, `Div3AirportSeqID`, `Div3TailNum`, `Div4Airport`, `Div4AirportID`, `Div4AirportSeqID`, `Div4TailNum`, `Div5Airport`, `Div5AirportID`, `Div5AirportSeqID`, `Div5TailNum`: reference

Twelve items, one per column, in this order (D53 `Div3Airport` ... D64 `Div5TailNum`).
- Label: reference (sure for tail numbers, likely for airports), no (sure), **key reference
  (likely)**.
- Publisher (field list): `Div3Airport` "Diverted Airport Code3"; `Div3AirportID` "Airport ID
  of Diverted Airport 3. Airport ID is a Unique Key for an Airport"; `Div3AirportSeqID`
  "Airport Sequence ID of Diverted Airport 3. Unique Key for Time Specific Information for an
  Airport"; `Div3TailNum` "Aircraft Tail Number for Diverted Airport Code3"; Div4 likewise.
  The Div5 entries are on a later page of the list that was not read; the column names follow
  the same pattern.
- Statistics: E-BTS (b), (c): no value on any of the 538,837 rows.
- Rule: R-EMPTY: label by documented meaning (airports and aircraft: R-ENTITY).
- Proposal: **KEEP** reference for each, mark sure. Confidence **high** (on meaning).
- Rejected reading (`other`/`neither`, as nothing is in the column): the meaning is documented,
  so R-EMPTY's fallback does not apply; scheme question 2 covers the scoring side.
- Engine: constant/categorical for each.

#### D65. bts-ontime-2023-01 `IATA_CODE_Reporting_Airline`: reference
- As U03. **KEEP** reference, mark sure. Confidence **high**. Engine: feature/categorical.

#### D66. bts-ontime-2023-01 `Origin`: reference
- As D44 for the origin ("Origin Airport"; 339 airports; commonest ATL, DEN, DFW). **KEEP**
  reference, mark sure. Confidence **high**. Engine: feature/categorical.

#### D67. bts-ontime-2023-01 `OriginAirportID`: reference
- As D45 ("An identification number assigned by US DOT to identify a unique airport"). **KEEP**
  reference, mark sure. Confidence **high**. Engine: feature/discrete.

#### D68. bts-ontime-2023-01 `OriginAirportSeqID`: reference
- As D46. **KEEP** reference, mark sure. Confidence **high**. Engine: feature/discrete.

#### D69. bts-ontime-2023-01 `Reporting_Airline`: reference
- As U01. **KEEP** reference, mark sure. Confidence **high**. Engine: feature/categorical.

#### D70. bts-ontime-2023-01 `Tail_Number`: reference
- Label: reference (sure), no (sure), **key reference (likely)**.
- Publisher: "Tail Number", nothing more; SOURCE.md "aircraft tail
  numbers appear; they identify aircraft, not people".
- Statistics: E-BTS (c): 5,412 aircraft, median 102 flights each, 95% US registration shape;
  each aircraft with one carrier.
- Rule: R-ENTITY ("an aircraft").
- Proposal: **KEEP** reference, mark sure. Confidence **high**.
- Rejected reading (personal `depends`, like a vehicle identifier): not in question here; an
  airline aircraft's registration identifies a fleet asset, as SOURCE.md says.
- Engine: excluded/string (missed).

#### D71. epa-aqs-daily-pm25-2023 `Site Num`: reference
- As U17. **CHANGE** key reference -> neither, kind reference -> category. Confidence
  **medium**. Engine: feature/discrete.

#### D72. usgs-earthquakes-2023 `place`: type
- As U18. **KEEP** other, mark sure. Confidence **high**. Engine: excluded/text.

## After the independent check

### What was applied

- **The 90 rulings** (`review/check_rulings.tsv`, 99 rows) were applied with the lower of the
  two analysts' confidences: `sure` where both were high (58 rows, 54 items), otherwise
  `likely` (41 rows, 36 items). This differs from the proposal above, which would have
  marked every accepted row `sure`. The reviewer rated D42 and the empty or near-empty
  diversion columns (D49-D64) medium, and was right to.
- **Amendment U12+:** sf-311 `service_details` personal `no` -> `depends` (likely).
  Recomputed from shapes alone: 14,030 of 202,918 rows (6.9%) end in a token shaped like a
  California licence plate (10,565 with capital letters only). 13,233 are in Parking
  Enforcement requests and 797 in Abandoned Vehicle requests. This was the lead flagged as
  observation 4 above and not followed; the reviewer followed it.
- **The flights subject** is the four-column composite (observation 1). No scheme change was
  needed: the subject field already holds composites.
- **Rules** written into the README's rules for hard cases, with the reviewer's amended
  wording for R-EMPTY, R-MIXED-NAME, R-PART-KEY (overrides key rule 1), R-MOSTLY-LABELS and
  R-TRADE-NAME, and R-NO-KEY-SUBJECT as a rewording of subject rule 1. R-PART-KEY was checked
  against `inspection_number` (montgomery-food-inspections) and does not apply. The number
  names one inspection visit on its own: one date for 99.9% of numbers, one address for
  99.5% of the numbers covering several establishments, and the year in its prefix. A visit
  covers a median of 2 registered establishments at one site.
- **Empty columns** (35 with no value in the training rows) are listed by `score.py` and
  left out of precision and recall (`empty_columns.py`).
- **Evidence texts** corrected, and level counts that came from the sample recomputed on
  whole files.
- **The kind rule 3 / key rule 1 conflict** is set out in `RULE-CONFLICT.md`. The owner ruled
  that key rule 1 comes first for codes of individual organisational units, so four codes
  became `reference` (likely): Baton Rouge `dept_num` and `cost_center`, SBA `FranchiseCode`
  and LA `agency`. They appear in `REVIEW.md`'s open list because they are `likely` labels the
  engine does not make references.

### The unreviewed labels

The reviewer's seeded sample of 40 of the 132 unreviewed `likely` labels found:

- **Two clear errors**, both fixed: the flights subject (S37), and `requisition_no` kind
  (S15, which follows D08).
- **Three disputable labels**, discussed below. None is changed here.

- **S02 `ttxid`, S16 `certificate_number` (sf-registered-businesses), personal `no`.**
  Keep `no`. The README's `yes` line, "a person's own identifier (SSN, licence, account)",
  means identifiers issued to a person. A business registration number is issued to a
  registration, is public, and links to a person only through the owner's name, which already
  carries `depends`. The case for `depends`: for a sole proprietor the account number is as
  stable a handle on the person as the name. If the owner wants that reading, it needs a
  written rule ("an identifier of the registration of a party that may be a sole trader is
  `depends`"). That rule would change four labels: `uniqueid`, `ttxid` and
  `certificate_number` in sf-registered-businesses, and `registration_number` in
  montgomery-food-inspections.
- **S21 fdic-failed-banks subject `CERT`.** Keep `CERT` (likely). Most columns (name, city,
  state, assets, deposits, charter class) describe the institution, and the event columns
  (resolution type, date, cost) are one row per resolution of that institution. That is the
  shape of the cost-report table, whose subject is the provider and not the report number.
  The case against: CERT is missing for the 12% of failures before 1970 and repeats for 44
  institutions, and the row is an event. That makes `ID` (the event's identifier, subject
  rule 1) a fair alternative.

### Where I disagreed with the reviewer's amendments

Nowhere in substance; every amendment was applied. Two notes:

- **The plate count.** The reviewer counted 14,038 rows and I count 14,030. My statistics read
  values with surrounding spaces trimmed. Either way it is 6.9%.
- **Emptiness for the score.** It is measured on the protocol's training rows, the rows a
  detector sees, not on the whole file. This adds `Div2TailNum` and `Div2WheelsOff` (a handful of
  values in the file, none in the training rows) to the columns left out.
