# ADR-0023: What gives generated rows away in how columns go together

**Status:** Proposed (2026-11-27). Adds the sum mode `ratio` to `model.sums` (ADR-0014), the diagnostics `ratios`, measured numbers as entity attributes (ADR-0013), and changes which relations the structure planner of ADR-0009 sees and applies. `FORMAT_VERSION` is not changed (see *Format*). Changes what `ectype.fit(df)`, `Profiler()` and `ectype profile` do on wide tables, on tables with entity groups and on survey tables with replicate weights.

## Context
On thirteen tables of the development set a classifier tells generated rows from real ones well (feature-column AUC 0.75 to 0.98 with 0.1.0) while no single column does (the best one-feature AUC is 0.54 to 0.70): the giveaway is in how the columns go together. To see what, a diagnosis was built, `benchmarks/compete/giveaways.py`. Given real holdout rows and generated rows it reports, with counts and scores only, the columns of most classifier gain, the column pairs that a two-feature classifier separates better than the better of the two columns alone (on a candidate set: the columns of most gain and of the highest single AUC and their most correlated partners), a classifier on the missing-value pattern alone and the blocks of columns missing together, row-level relations that hold on the real rows (equal, at most, a date order, an exact linear identity of any number of columns found as the null space of the complete rows, a ratio fixed within the groups of a category) with the share of generated rows that break them, and pairs correlated above 0.98 in the real rows. Every multi-column finding is scored the same way: a one-feature classifier on the derived quantity (the difference, the residual of the identity, the ratio's distance from its group value), so its AUC says what a classifier gains by looking at that relation. It runs in 20 to 60 s on the tables below, 39 s on the ACS person file (276 feature columns).

It was run on this branch as it started (coordinate pairs and time of day merged, ADR-0017 and ADR-0018), development-set protocol (`devset/README.md`). *Effect* is the AUC above the better single column (pairs, relations) or above 0.5 (a column). The three strongest per table:

| table (feature AUC on this branch) | 1 | 2 | 3 |
|---|---|---|---|
| HPS replicate weights (0.980) | a replicate against its base weight, `PWEIGHT0` with `PWEIGHT70`: 0.82, effect 0.21. The real rows lie on rays of the replication factors | `HWEIGHTk <= PWEIGHTk` holds on every real row, breaks on 10% of the generated ones (effect 0.11, 81 such pairs) | `HWEIGHT0` alone, 0.70 (a single column) |
| EPA daily PM2.5 (0.833) | a site's coordinates against its site and county numbers: 0.75, effect 0.22 | the AQI against the daily mean, a piecewise linear function of it: effect 0.19 | the mean above the daily maximum on 8% of the generated rows |
| SBA 7(a) loans (0.896) | project county (1,066 values) against the SBA district office: 0.72, effect 0.17; 39% of the generated rows are on a combination the source has | the bank's ZIP against the borrower's state: effect 0.17 | the borrower's ZIP against the project county: 4% of the generated rows on a source combination |
| HMDA Delaware (0.885) | a tract's minority share against the tract's other attributes: 0.85, effect 0.32; 2% of the generated (tract, share) pairs are in the source | the tract's income ratio, the same: effect 0.26 | the median age of the tract's housing against the minority share: effect 0.21 |
| Montgomery inspections (0.870) | city against ZIP code: 0.84, effect 0.32; 38% of the generated rows on a (ZIP, city) pair of the source | inspection type against ZIP: effect 0.10 | the inspection date alone, 0.57 |
| ACS person, Vermont (0.845) | replicate weight pairs, `PWGTPk` with `PWGTPk+40`: effect 0.10 to 0.12 for each of dozens of pairs | decade of entry against year of entry (a function of it): effect 0.12 | an ordering of a code below a weight that holds by coincidence on 1,372 rows |
| CT tax revenue (0.808 with 0.1.0) | the missing-value pattern (columns that start in a later year): 0.74 on 36 holdout rows, within the noise of that size | | |
| SF registered businesses (0.780) | the end dates alone, 0.65 | the certificate number against the start date (numbers issued in date order): effect 0.15 | ZIP against city: effect 0.08 |
| Baton Rouge purchase orders (0.777) | estimated start date at most the expiration date: holds on every real row, breaks on 13% of the generated ones (derived AUC 0.83, effect 0.33) | input date against the document number (issued in date order): effect 0.13 | commodity code against object description: effect 0.13 |
| CT nursing facilities (0.773) | private against semi-private room rate: 0.72, effect 0.17 (an ordering that 1% of the rows break, refused by ADR-0015 and modelled as dependence) | 3-4 bed rate at most the semi-private rate, broken on 11%: effect 0.08 | the town alone, 0.58 (554 holdout rows) |
| ACS household, Vermont (0.770) | `FINCP <= HINCP` (family income at most household income) holds on every real row, breaks on 26% of the generated ones: derived AUC 0.77, effect 0.24 | `RNTP <= GRNTP` (rent at most gross rent), broken on 32%: effect 0.14 | replicate weight pairs, effect 0.12 |
| County population by age and sex (0.753) | the age bands of two groupings that overlap without nesting: the identities that tie them hold on every real row and are not enforced (ADR-0014 *not enforced*): derived AUC 0.93, effect 0.40 | `AGE18PLUS <= AGE16PLUS`, broken on 15%: effect 0.24 | the two median ages: effect 0.10 |
| Hospital cost reports (0.747) | total income is net income from patients plus other income: holds on every complete real row, on no generated row (derived AUC 1.00) | the balance sheet: total liabilities and fund balances is their sum, the same | the general fund at most the total fund balances, broken on 43%: effect 0.42 |

The mechanisms behind them, by the number of tables:

1. **A relation that holds on every row was never examined** (5 tables: HPS, ACS household, county population, cost reports, Baton Rouge). The constraint suggestions screen 5,000 candidates in a fixed order of families (bounds, orderings, nullability, ..., identities last). A table of 105 numeric columns has 21,840 ordering candidates: the budget ended inside the orderings, at pairs of early columns, and no identity was ever screened (ADR-0014 said so for sums). On the HPS table `HWEIGHTk <= PWEIGHTk` was found for k = 0 to 6 and for none of the other 74. On Baton Rouge the budget was not the limit but the 50 suggestions kept were: 42 of them were nullability rules. The planner's own scan of orderings with a few out-of-order rows took the first 1,250 pairs in column order.
2. **Attributes of an entity that the entity groups leave out or overwrite** (4 tables). An attribute had to be a label: a tract's minority share, a float, could not join the tract's group (HMDA). An anchor had at most 64 values, so a ZIP code of 83 values next to an address key was overwritten from the address after the city had been drawn for the model's ZIP (Montgomery). On SBA the bank's attributes come from its key while the borrower's geography is modelled; on EPA the site's coordinates are a place (ADR-0017) and its numbers an entity's attributes.
3. **Replicate weights** (3 tables, the three with the most columns). A replicate is the base weight times a factor set per row by the replication design (successive difference replication: 0.29, 1 or 1.71 before raking). The chain copula sees each replicate as a smooth function of the base weight's normal score: the rays are smeared.
4. **High-cardinality categoricals** (3 tables: SBA, HMDA's lender, Baton Rouge's commodity code). A nominal column of more than 255 values is continuous in the chain copula (ADR-0008), and its conditional parent (ADR-0015) has at most 50 values.
5. **A number issued in date order** (2 tables: SF businesses, Baton Rouge).
6. **A function outside the families of ADR-0011** (2 tables: EPA's AQI, ACS's decade of entry).
7. **The rounding of a difference target** (1 table, EPA): `1st Max Value = Arithmetic Mean + gap` is written with one decimal against a mean of six, so 8% of the rows rounded below their mean.
8. **Single columns**, for the teams on value grids, dates and repeated timestamps: SF's end dates, Montgomery's inspection date, HPS's `HWEIGHT0`.

The missing-value pattern gives nothing away on any of these tables (pattern AUC 0.50 to 0.55, every block of columns that is missing together in the real rows is missing together in the generated ones), except CT tax revenue, whose 36 holdout rows cannot tell. Columns correlated above 0.98 are kept, unless one of them is the target of a relation of item 1 or 2.

This record fixes 1, 2 and 3: they cover the most tables and the largest effects. Item 7 is fixed with item 1, since it is a relation that holds on every row and broke.

## Decision

### 1. Relations beyond the budget are looked at all at once
- **Suggestions** (`profiling.constraints.suggest_constraints`). When the candidate budget is spent, the orderings and identities it did not reach are not dropped: a vectorised look on a row sample rules out the ones that cannot hold (an ordering broken on more than the soft rate plus two rows of 2,000 sampled rows in both directions; an identity `c = a + b` or `c = a * b` that fails on more than one of 16 sampled complete rows, with a tolerance looser than the full check's), and the rest, at most 20,000, are checked in full exactly as before. Every candidate the look considered counts in the Bonferroni multiplicity of every suggestion, so a wide table's suggestions are as hard to pass as if each candidate had been screened one by one. On a table within the budget nothing of this runs. The other families (nullability, functional dependencies, uniqueness) are still cut by the budget.
- **All suggestions reach the planner.** `suggest_constraints(limit=None)` returns all of them to the structure planner; the fingerprint keeps the 50 strongest, as before.
- **The planner's scan** of orderings with a few out-of-order rows (ADR-0009, ADR-0015) takes, on a table with more than 1,250 candidate pairs, the pairs a sample of 2,000 rows does not rule out (out of order on at most twice the dirty share plus two rows in one direction), instead of the first 1,250 in column order.
- **A difference keeps its side after rounding.** `target = base +- gap` with a non-negative gap is written on the target's lattice (`io.values`); a value that rounds across its base is moved to the nearest lattice value on the allowed side (`structure._keep_side`, the snapping of ADR-0009's redraw).

Seen more relations, the planner has to judge more of them, and two rules had to be added after the first measurement on the development tables:

- **A column that another one copies** (withdrawn on the integrated branch). On this branch alone a guard refused to compute a column that another modeled column equals on half the rows or more: on the cost reports, deriving total liabilities and fund balances from its parts had left 0.2% of the generated rows equal to total assets (97% of the real rows), and the feature AUC went from 0.747 to 0.789. ADR-0021's near-copies, merged since, plan after the transforms and may take a computed column as their base: total assets becomes a near-copy of the computed total, equal on 97.1% of the generated rows without the guard and 97.3% with it, at a feature AUC of 0.769 and 0.748 (one seed, fold spread 0.031). The guard is redundant and was removed; ADR-0021 owns copies.
- **An ordering that holds by size is not a difference.** A detected numeric difference is applied only when the gap is at most half of the target on the median row (`MAX_GAP_SHARE`). In a county table, children aged 5 to 13 are fewer than people aged 16 and over because the second group is larger; `AGE16PLUS = AGE513 + gap` puts the adults in the gap, and `AGE1824 = AGE16PLUS - gap` the young adults, and both lose their ties to the bands nested in them. The feature AUC went from 0.753 to 0.805 with them, 0.736 without. Such an ordering is enforced on the target's own model (ADR-0009's redraw). Dates and times are exempt (a duration is always a small part of an epoch), and confirmed constraints are taken as stated.

### 2. Entity groups: measured attributes, and an anchor the chain copula draws whole
- **A measured attribute.** An attribute may be a number that is not a whole-number label (a share, a rate, an amount that every row of an entity repeats), when the key is not a personal (pseudonymised) column and the number is not half of a coordinate pair. It is held to every rule of ADR-0013: one value per key up to the shared tolerance, the shuffle test, coverage, and a stored value is held by `min_category_support` rows of that key. Declared groups may name one too.
- **An anchor of up to 255 values, when no coarser one exists.** With the chain copula, which draws a nominal column of up to 255 values whole (its atoms), an attribute of up to 255 values may anchor a group that has no attribute of at most 64 (the rule of ADR-0013, which stays first). Among such attributes, the one whose values are shared by the fewest keys (an empty cell counts as one value). With another joint model the limit stays 64. A declared group keeps its attributes in the roles declared: an attribute of at most 64 values may still become its anchor, as in 0.1.0, but the wider tier applies to detected attributes only (`--entity depot=depot_yard,depot_docks` keeps both as attributes). A first version let the finer anchor win over a coarser one: on the EPA table the CBSA name then replaced the state as the anchor of the site, and the feature AUC rose from 0.830 to 0.861; the model places a row in its state more reliably than in its metropolitan area.

### 3. Replicate weights are modelled through their ratio to the base weight
`profiling.ratios.plan_ratios`, with the chain copula and `structure="auto"`. A *family* is a base column and at least eight columns (`MIN_FAMILY`) such that, on the rows where both are present, each member:

- is never negative, and is zero (or empty) wherever the base is;
- has a median ratio to the base between 0.8 and 1.25 (a replicate estimates the same total) and a Spearman correlation of at least 0.5 with it;
- is not distorted by the representation: rebuilt as `base * r` with ratios drawn with the dependence a rank correlation can carry, it stays within the distance ADR-0009 allows a difference (`gap_dependence` on the logarithms).

The base is the column the others vary least around (the median spread of the log ratios): replicates are near-copies of each other, and a first version, which took the base with the most candidate members, made a replicate the base of the HPS table (0.959 against 0.937). A column is in one family and a base is never a member. Each member becomes a sum of mode `ratio` (`SumSpec(total=base, parts=[member], mode="ratio", latents=["__ratio__member"])`): the hidden ratio column takes the member's place in the working frame (marginal, encoding, slot in the joint model), and after decoding `member = base * ratio`, written on the member's lattice, 0 where the base is 0 (`sums.apply_sums`). Six columns of related amounts (monthly bills) are not a family.

### With the mechanisms merged since (precedence)
This record was written on a branch without ADR-0019, ADR-0021, ADR-0022, ADR-0025 and the canonical entity labels; on the integrated branch the claims on shared columns are settled as follows.

- **Copies belong to ADR-0021.** Section 1's guard against computing a column that another column copies is withdrawn (see there): a near-copy may take a column an identity computes as its base, and keeps the copy. A column that a *sum* computes (ADR-0014) cannot be a near-copy's base (sums run last), so a balance-sheet total computed by a `sum` loses its copy in total assets (on a fabricated table 0.07% of generated rows equal, 97% of source rows): that is between ADR-0014 and ADR-0021 and is left open there.
- **Orderings, identities and near-copies.** The relations of section 1 are planned first; ADR-0021 then never takes their targets (its rule 4), and replaces a signed difference by a near-copy where both describe the pair.
- **Entity labels.** Measured attributes go through the canonical labels unchanged: a continuous value is labelled by its value on both the fit and the generation side (`entity.entity_labels`), so the post-fit check sees the same keys. The anchor of up to 255 values applies only to a group with no attribute of at most 64, so it never replaces an anchor the check already judged. On HMDA the check flags the tract's group, anchored on the housing age (62 values): this record does not change that anchor; it adds the minority share and the income ratio to the tract's attributes, which are then read from the tract the row is reassigned to, so the reassigned rows carry a consistent tract and the measured attributes do not add disagreement.
- **Stand-ins (ADR-0019).** The ZIP anchor of the Montgomery address group and the stand-in templates claim the same column; the stand-in fix of the integration branch makes a pooled row's stand-in agree with the row's own group columns, which is the order this record needs (the anchor decides the ZIP, the address follows it, the stand-in follows the row). Montgomery is measured with both under *Measurements*.
- **Hidden columns of several kinds.** A ratio's hidden column (`__ratio__`) sits beside the place of a coordinate pair, the gaps and near-copy differences, and the shares of sums; the columns of each are excluded from the others' detection (a ratio family is formed from columns that no sum, function, copy, coordinate pair or reference key claims). Ratios are computed in `apply_sums`, after the transforms, the calendars and the time of day, so a ratio's base is final when the member is computed; time of day and dates written as numbers concern timestamp and date columns, which are never members of a family.
- **Scenarios (ADR-0025).** `merge` keeps a ratio when every input models the same column as the same base times a ratio, mixing the hidden ratio columns like a split's shares; it refuses, naming the replicate weight, when only some inputs do. A ratio has its own key, so it never matches a one-part sum. Measured attributes and anchors of up to 255 values merge like any entity attribute (the union of the tables, refused on a clash). `mutate` refuses a ratio member and names its base.
- **What is not modelled.** With `structure="confirmed"` or `"off"`, `diagnostics["not_modelled"]` (ADR-0025) is computed from the 50 stored suggestions, not from the unbounded list section 1 gives the planner, so it stays as bounded as the stored suggestions. Ratio families are not listed there: a ratio is a representation, not a rule a row keeps or breaks.

### Which effort does what
`effort` selects the joint model and its work budget (ADR-0015). Section 1 is independent of it: it is the structure of the source. With `effort="fast"` (the Gaussian copula) the anchor limit stays 64 and no ratio families are formed (a parametric copula sees a ratio no better than the column); `"balanced"` and `"best"` do both. A ratio column replaces its member one for one, so the chain's width and its work budget are unchanged.

## Privacy
What is stored that the fingerprint did not hold before:

| stored | for | summarises | by policy |
|---|---|---|---|
| more suggestions considered by the planner; the manifest still lists the 50 strongest | section 1 | relations that hold on all but a few rows, with their coarsened rates | unchanged (ADR-0009, ADR-0015) |
| transforms and orderings of more column pairs | section 1 | the gap's marginal (fitted like any column under the policy) or nothing (a redraw) | unchanged |
| a measured attribute's value per key | section 2 | at least `min_category_support` rows of that key that hold exactly that value | 20 rows under `strict`, 10 under `standard`, 1 under `research` (as for every entity entry) |
| a finer anchor's value per key | section 2 | as above | as above |
| a sum of mode `ratio`: two column names | section 3 | nothing numeric | |
| the ratio column's marginal, encoding and chain leaves | section 3 | all rows of the member and its base; quantiles with `min_category_support` rows beyond each, coarsened | the policy's rules for any column (ADR-0007, ADR-0008) |

- **No value of a single row is stored.** A measured attribute's entry is the value that at least the policy's minimum of rows of one key share: a statement about that many rows, like a category label (ADR-0013). It is stored only for a key that is not personal: one exact number per person (an income repeated on every visit) would be a measurement of that person read back verbatim, which a pseudonymised key's tokens do not allow. The halves of a coordinate pair are never measured attributes, so a location keeps the cells and the minimum rows of ADR-0017. `tests/unit/test_joint_realism.py` checks that every stored entry is held by at least the policy's minimum, and that a personal key and a coordinate are refused.
- **A ratio column is a column.** Its marginal and its leaves obey the policy as any column does; the spec names two columns. Under each policy the fitted ratio columns have marginals and no number in their specs (`test_ratio_stores_nothing_but_names`).
- **Membership and copies.** Membership-inference AUC and the share of generated rows equal to a training row are in *Measurements*; the share of copies does not move on any table, and membership rises beyond seed noise on one: the Montgomery inspections, by 0.005 to 0.007 on each of three seeds (0.517 to 0.523 on seed 0, each value inside the other's interval), which the finer ZIP anchor causes and which is weighed against its 0.24 of feature-column AUC there.

What this is not: differential privacy. An entity entry of ten rows is a statement about ten real rows.

## Measurements
Development-set protocol (`benchmarks/compete/devset/README.md`: 60,000 rows sampled with seed 0, 20% holdout, `Profiler()` with no arguments, `generate(seed=1)`), two threads, while other jobs ran on the machine (times indicative). *Before* is this branch as it started (`devset run` on commit `400b62a`), *after* the branch at the end of this record. The feature-column AUC and the membership AUC are computed by the harness's own functions (`giveaways.py run --score` calls `metrics.detection` and `metrics.privacy_suite` as `devset run` does). *Fold sd* is the spread of the before AUC over its five folds; on tables with fewer than 2,000 holdout rows differences of 0.02 to 0.03 are within the noise.

| table (* the thirteen) | fold sd | feature AUC before | after | membership AUC before | after | exact matches before / after | fit s before | after | strongest remaining giveaway |
|---|---|---|---|---|---|---|---|---|---|
| hmda-de-2022 * | 0.008 | 0.885 | **0.793** | 0.497 | 0.494 | 0.0000 / 0.0000 | 187 | 206 (+10%) | pair: aus-1, lei |
| acs2022-pums-vermont/psam_p50 * | 0.026 | 0.845 | **0.699** | 0.530 | 0.529 | 0.0000 / 0.0000 | 322 | 367 (+14%) | pair: INDP, OCCP |
| hps-dec2024-puf/repwgt_puf_DEC * | 0.005 | 0.980 | **0.937** | 0.505 | 0.506 | 0.0000 / 0.0000 | 369 | 361 (-2%) | column: HWEIGHT0 |
| acs2022-pums-vermont/psam_h50 * | 0.008 | 0.770 | **0.631** | 0.522 | 0.522 | 0.0000 / 0.0000 | 251 | 296 (+18%) | pair: SMOCP, TAXAMT |
| cms-hospital-cost-report-2024 * | 0.031 | 0.747 | **0.758** | 0.489 | 0.489 | 0.0000 / 0.0000 | 211 | 222 (+5%) | linear_exact: Less Total Operating Expense, Net Patient Revenue |
| batonrouge-purchase-orders * | 0.009 | 0.777 | **0.775** | 0.501 | 0.509 | 0.0000 / 0.0000 | 155 | 198 (+28%) | pair: commodity_code, object_desc |
| census-county-agesex-2023 * | 0.023 | 0.753 | **0.736** | 0.503 | 0.508 | 0.0000 / 0.0000 | 201 | 229 (+14%) | collinear: AGE16PLUS_FEM, AGE18PLUS_FEM |
| sba-7a-loans * | 0.002 | 0.896 | **0.897** | 0.493 | 0.494 | 0.0000 / 0.0000 | 107 | 112 (+5%) | at_most: BankNCUANumber, LocationID |
| montgomery-food-inspections * | 0.004 | 0.870 | **0.643** | 0.518 | 0.525 | 0.0000 / 0.0000 | 72 | 91 (+25%) | column: inspection_start_date |
| sf-registered-businesses * | 0.004 | 0.780 | **0.780** | 0.502 | 0.502 | 0.0000 / 0.0000 | 47 | 55 (+16%) | column: dba_end_date |
| ct-nursing-facility-registry * | 0.020 | 0.773 | **0.773** | 0.525 | 0.525 | 0.0000 / 0.0000 | 53 | 52 (-2%) | pair: CCNH Room Rate: PRIVATE (1 BED), CCNH Room Rate: SEMI-PRIVATE (2 BEDS) |
| ct-tax-revenue-by-month * | 0.080 | 0.808 | **0.808** | 0.522 | 0.522 | 0.0000 / 0.0000 | 41 | 38 (-6%) | missingness |
| epa-aqs-daily-pm25-2023 * | 0.006 | 0.833 | **0.830** | 0.503 | 0.503 | 0.0000 / 0.0000 | 69 | 63 (-8%) | pair: Longitude, Site Num |
| ghcn-daily-nyc-central-park | 0.004 | 0.660 | **0.660** | 0.498 | 0.498 | 0.0000 / 0.0000 | 124 | 127 (+2%) | column: FMTM |
| hps-dec2024-puf/HPS_DECEMBER20 | 0.016 | 0.693 | **0.697** | 0.499 | 0.499 | 0.0000 / 0.0000 | 155 | 196 (+26%) | column: HWEIGHT |
| bts-ontime-2023-01/On_Time_Report | 0.000 | 1.000 | **1.000** | 0.492 | 0.492 | 0.0000 / 0.0000 | 237 | 250 (+6%) | column: WheelsOff |
| cfpb-complaints-2023q1 | 0.009 | 0.593 | **0.591** | 0.492 | 0.492 | 0.0000 / 0.0000 | 20 | 21 (+4%) | column: Date received |
| cms-inpatient-drg-2024 | 0.006 | 0.719 | **0.719** | 0.494 | 0.494 | 0.0000 / 0.0000 | 36 | 34 (-6%) | pair: DRG_Cd, DRG_Desc |
| cms-physician-hcpcs-geo-2024 | 0.008 | 0.595 | **0.598** | 0.513 | 0.514 | 0.0000 / 0.0000 | 30 | 34 (+13%) | pair: Rndrng_Prvdr_Geo_Desc, Tot_Rndrng_Prvdrs |
| fdic-failed-banks | 0.029 | 0.621 | **0.621** | 0.505 | 0.505 | 0.0000 / 0.0000 | 8 | 5 (-31%) | column: FIN |
| la-parking-citations-2025q1 | 0.006 | 0.632 | **0.632** | 0.498 | 0.498 | 0.0000 / 0.0000 | 38 | 45 (+20%) | column: issue_date |
| seattle-code-complaints | 0.006 | 0.632 | **0.632** | 0.498 | 0.498 | 0.0000 / 0.0000 | 19 | 20 (+8%) | collinear: opendate, lastinspdate |
| sf-311-cases-2023q1 | 0.000 | 1.000 | **1.000** | 0.505 | 0.505 | 0.0000 / 0.0000 | 51 | 64 (+25%) | column: data_as_of |
| sf-fire-ems-calls-2023h1 | 0.000 | 1.000 | **1.000** | 0.514 | 0.514 | 0.0000 / 0.0000 | 102 | 127 (+24%) | column: data_as_of |
| nhtsa-complaints-slice | 0.001 | 0.996 | **0.996** | 0.500 | 0.500 | 0.0000 / 0.0000 | 96 | 99 (+2%) | column: DATEA |
| bls-laus-states-monthly/la.data.3.AllS | 0.005 | 0.850 | **0.850** | 0.493 | 0.493 | 0.0000 / 0.0000 | 8 | 6 (-28%) | column: value |
| bls-laus-states-monthly/la.series | 0.008 | 0.506 | **0.506** | 0.504 | 0.504 | 0.0004 / 0.0004 | 6 | 5 (-19%) | column: measure_code |
| bts-ontime-2023-01/L_AIRPORT_ID | - | - | **-** | 0.496 | 0.496 | 0.0000 / 0.0000 | 2 | 2 (+18%) | (no feature column) |
| noaa-mauna-loa-co2-monthly | 0.065 | 0.599 | **0.599** | 0.539 | 0.539 | 0.0000 / 0.0000 | 7 | 4 (-41%) | collinear: average, deseasonalized |
| usgs-earthquakes-2023 | 0.002 | 0.988 | **0.988** | 0.500 | 0.500 | 0.0000 / 0.0000 | 44 | 39 (-12%) | column: updated |

**The thirteen tables.** Five improve beyond their noise: Montgomery inspections 0.870 to **0.643** (the ZIP anchor), ACS household 0.770 to **0.631** and ACS person 0.845 to **0.699** (replicate ratios, and on the household file the income and rent orderings), HMDA 0.885 to **0.793** (measured attributes of the tract), HPS replicate weights 0.980 to **0.937** (ratios, and the household-person orderings held on 99.2% of the generated rows). The county table moves from 0.753 to 0.736 (fold sd 0.023). Seven are unchanged within their noise: SBA, SF businesses, nursing facilities, CT tax revenue, EPA, Baton Rouge, and the cost reports (0.747 to 0.758 with a fold spread of 0.031 on 1,221 holdout rows). On SBA, Baton Rouge and SF businesses what the diagnosis names first is a high-cardinality categorical, a number issued in date order or a single date column, none of which this record addresses. No table gets worse beyond its noise. The median feature-column AUC of the thirteen goes from 0.808 to 0.775.

**The seventeen other tables** are unchanged: the feature AUC moves by at most 0.004.

**Membership.** No membership AUC rises beyond its interval or by more than 0.008 (Baton Rouge 0.501 to 0.509, Montgomery 0.518 to 0.525, county table 0.503 to 0.508, each inside the interval of the other run; the harness's `compare` tolerates 0.02). The share of generated rows equal to a training row is unchanged on every table (0 everywhere but one table at 0.0004, the same before and after).

**On fabricated tables with a known answer** (`tests/unit/test_joint_realism.py`, before on the starting commit):

| what | before | after |
|---|---|---|
| a successive-difference design of 8 replicates: generated replicates within 3% of one of the design's three rays (source 99.6%) | 21% | 98% |
| 500 census tracts with a measured share each: generated (tract, share) pairs that are a source pair | 2.1% | 100% |
| an address determines its ZIP code, a ZIP code two city names: generated (ZIP, city) pairs that are a source pair | 47.3% | 100% |
| a one-decimal maximum over a six-decimal mean: rows rounded below their mean | 25% | 0 |
| the last ordering and the sum of a 65-column table found by the suggestions | no | yes |

**On the development tables, the relations of item 1:** `FINCP <= HINCP` and `RNTP <= GRNTP` hold on every generated row of the ACS household file (before: 74% and 68%); Baton Rouge's start date is never after its expiration date (87%); EPA's daily mean is never above the daily maximum (92%); `HWEIGHTk <= PWEIGHTk` holds on 99.2% of the generated HPS rows (90%).

**Fit time.** The final run above ran while other jobs used the machine, and the fit times of tables whose model did not change at all moved by up to 28% (SF 311 cases, SF fire calls: same scores, +25%). Three of the tables that rose most were fitted again back to back with the starting engine (two threads, one process, profiled): Baton Rouge 176 s against 174 s, LA parking 46 s against 48 s, HPS person file 206 s against 229 s (+12%). The suggestions alone, timed back to back on the widest tables: ACS person 21 s to 35 s, ACS household 12 s to 26 s, HPS replicate weights 11 s to 21 s, county table 3 s to 8 s, cost reports 3 s to 7 s, GHCN 1.5 s to 1.0 s; at most 21 s, which is at most 14% of a fit (the HPS person file). The rest of the fit is unchanged in kind: a ratio column replaces its member, so the chain's width and work budget are the same, and the planner judges more relations in under a second. No default fit is measured more than 20% slower when measured under the same load.

### On the integrated branch
After merging `single-column-giveaways` and `integ-0.2` (stand-in shapes, near-copies, per-column coordinate bins, panel suggestions, dates written as numbers, scenario correctness), with the copy guard withdrawn. Same protocol and seeds; against the 0.1.0 baseline of the development set. The thirteen tables of this record and the seven the other work moved:

| table | feature AUC 0.1.0 | merged | change | membership 0.1.0 | merged | strongest remaining giveaway |
|---|---|---|---|---|---|---|
| la-parking-citations-2025q1 | 0.977 | **0.581** | -0.397 | 0.503 | 0.497 | column: issue_time |
| bls-laus-states-monthly/la.data.3.Al | 0.850 | **0.526** | -0.324 | 0.493 | 0.494 | column: year |
| sf-311-cases-2023q1 | 1.000 | **0.678** | -0.322 | 0.505 | 0.505 | pair: lat, neighborhoods_sffind_boundaries |
| nhtsa-complaints-slice | 0.996 | **0.682** | -0.314 | 0.500 | 0.500 | pair: DATEA, ODINO |
| montgomery-food-inspections | 0.875 | **0.637** | -0.238 | 0.518 | 0.523 | pair: inspection_start_date, zip |
| sf-fire-ems-calls-2023h1 | 1.000 | **0.771** | -0.229 | 0.514 | 0.506 | collinear: call_number, watch_date |
| bts-ontime-2023-01/On_Time_Repo | 1.000 | **0.779** | -0.221 | 0.493 | 0.498 | linear_exact: AirTime, CRSElapsedTime |
| ct-tax-revenue-by-month | 0.808 | **0.609** | -0.199 | 0.522 | 0.556 | missingness |
| acs2022-pums-vermont/psam_p50 | 0.845 | **0.677** | -0.167 | 0.530 | 0.531 | pair: PWGTP21, PWGTP61 |
| epa-aqs-daily-pm25-2023 | 0.910 | **0.758** | -0.152 | 0.502 | 0.496 | pair: AQI, Arithmetic Mean |
| acs2022-pums-vermont/psam_h50 | 0.770 | **0.640** | -0.129 | 0.522 | 0.522 | at_most: BLD, GRPIP |
| hmda-de-2022 | 0.885 | **0.793** | -0.092 | 0.497 | 0.494 | pair: aus-1, lei |
| sf-registered-businesses | 0.793 | **0.705** | -0.088 | 0.502 | 0.502 | pair: certificate_number, dba_start_date |
| hps-dec2024-puf/repwgt_puf_D | 0.978 | **0.937** | -0.042 | 0.505 | 0.506 | column: HWEIGHT0 |
| census-county-agesex-2023 | 0.753 | **0.736** | -0.017 | 0.503 | 0.508 | collinear: AGE16PLUS_FEM, AGE18PLUS_FEM |
| ct-nursing-facility-registry | 0.773 | **0.766** | -0.007 | 0.525 | 0.520 | pair: CCNH Room Rate: PRIVATE (1 BED), CCNH Room Rate: SEMI-PRIVATE (2 BEDS) |
| bls-laus-states-monthly/la.series | 0.506 | **0.506** | +0.000 | 0.504 | 0.504 | column: measure_code |
| sba-7a-loans | 0.896 | **0.896** | +0.000 | 0.493 | 0.497 | at_most: BankNCUANumber, LocationID |
| seattle-code-complaints | 0.573 | **0.577** | +0.004 | 0.513 | 0.500 | collinear: opendate, lastinspdate |
| batonrouge-purchase-orders | 0.774 | **0.781** | +0.006 | 0.501 | 0.510 | pair: commodity_code, object_desc |
| cms-hospital-cost-report-2024 | 0.747 | **0.769** | +0.022 | 0.489 | 0.490 | linear_exact: Less Total Operating Expense, Net Patient Revenue |

No table is worse than 0.1.0 by more than 0.02 but the cost reports (+0.022, fold spread 0.031). On three seeds the integration branch alone gives them 0.778, 0.739 and 0.770 and this branch 0.769, 0.757 and 0.789 (means 0.763 and 0.772): within the spread of the seeds, and the rise against 0.1.0 is there without this record. Montgomery with the stand-in fix and the ZIP anchor together: 0.637 (integration branch alone: 0.879).

**Membership on three seeds** (split and generation seeds 0/1, 1/2, 2/3; integration branch, then this branch):

| table | seed | feature AUC | membership AUC (95% interval) |
|---|---|---|---|
| Montgomery | 0 | 0.879 / 0.637 | 0.517 (0.507 to 0.528) / 0.523 (0.514 to 0.534) |
| | 1 | 0.870 / 0.631 | 0.503 (0.491 to 0.515) / 0.508 (0.496 to 0.519) |
| | 2 | 0.875 / 0.636 | 0.503 (0.492 to 0.514) / 0.510 (0.500 to 0.522) |
| Baton Rouge | 0 | 0.779 / 0.781 | 0.503 (0.492 to 0.516) / 0.510 (0.499 to 0.521) |
| | 1 | 0.798 / 0.776 | 0.504 (0.492 to 0.514) / 0.503 (0.491 to 0.514) |
| | 2 | 0.829 / 0.827 | 0.501 (0.490 to 0.513) / 0.502 (0.490 to 0.514) |

Baton Rouge moves by +0.007, -0.001 and +0.000: noise. Montgomery moves by +0.007, +0.005 and +0.007, the same sign on every seed and each inside the other's interval: a small real effect. It is the ZIP anchor: with the anchor limit set back to 64 this branch gives exactly the integration branch's numbers on all three seeds (feature AUC 0.879, 0.870, 0.875; membership 0.517, 0.503, 0.503). Removing it would cost 0.24 of feature AUC to take back about 0.006 of membership, which stays at 0.51 and within its intervals; no generated row equals a training row with or without it. The anchor is kept, and the effect is recorded here. The rise on the CT tax revenue table (0.522 to 0.556 on 36 holdout rows, interval 0.42 to 0.68) is the same on the integration branch alone.

**Fit time under the same load**, back to back, two threads, nothing else of this work running (integration branch / this branch): HPS person file 139 s / 137 s, ACS person 291 s / 276 s, ACS household 211 s / 207 s, county table 166 s / 165 s. The suggestions were made faster: the identity candidates are enumerated on demand instead of built as 21 million tasks on the ACS person file, and a column's scale is computed once; the suggestions are identical on six tables, and take 4.6 s instead of 29.6 s on the ACS person file (21 s before this record), 5.4 s instead of 25.0 s on the household file, 5.4 s instead of 19.4 s on the HPS person file.

## Consequences
**Behaviour changes** (fit again to get them; stored fingerprints generate as before).
- On a wide table more orderings and identities are modelled, and the suggestions' confidences use the larger multiplicity of everything that was looked at.
- A detected numeric difference whose gap is more than half the target is no longer applied; the ordering is enforced by redraw. This can change tables that had such a difference before this record.
- Entity groups may hold measured numbers; a group with no attribute of at most 64 values may get an anchor of up to 255 with the chain copula.
- Survey tables with replicate weights model them as ratios. `ectype inspect` shows such a column as "`<base>` times a ratio", `calibrate` leaves its targets alone (it has no marginal of its own), `mutate` refuses a request on it, and `merge` refuses fingerprints with sums, as before.
- A difference target never rounds across its base.

**Format.** `SumSpec.mode` gains the value `ratio`; `model.sums` and its schema are otherwise unchanged, and `docs/format/manifest.schema.json` changes only in the description of `SumSpec` (the mode is a string). A reader before this record rejects a fingerprint with a `ratio` sum at compile time (`check_sums`: unknown mode), as the format promises for a mode it does not know. `diagnostics["ratios"]` is new and informational. Fingerprints without a ratio family and without the new structure are unchanged; on most tables the new structure changes the fit, so the golden generation of `tests/statistical/test_golden.py` would change too (it is already re-recorded at integration).

**Not done, and open.**
- The identities of the cost reports whose inputs are empty where the total is present (a statement that leaves a zero line blank) are skipped as "incompatible nulls"; the `zero_as_null` reading of ADR-0014 is not applied to identity transforms.
- The overlapping age groupings of the county table stay *not enforced* (ADR-0014).
- High-cardinality categoricals (item 4), numbers issued in date order (item 5) and functions outside ADR-0011's families (item 6) are not addressed. They are what the diagnosis now names first on SBA, HMDA (the lender), Baton Rouge and SF businesses.
- On the HPS table the household and person replicates are two families, and `HWEIGHTk <= PWEIGHTk` between them is held by the model (99.2%), not enforced: a computed column has no marginal to redraw from.
- `MAX_GAP_SHARE` (0.5), the family rule (8 members, median 0.8 to 1.25) and the preference of the coarse anchor were set on the tables of this record; each was introduced to remove a measured regression, and none has been checked on held-out data.
- The diagnosis's pair candidates are a heuristic (at most 200 pairs), so a giveaway between two columns that are neither strong alone nor correlated can be missed; its relation search covers two-column relations and linear identities on complete rows, not, for example, `max` or piecewise functions.
