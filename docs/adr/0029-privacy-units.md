# ADR-0029: Support counted in privacy units

**Status:** Accepted and released in 0.4.0 (2026-12-24), with `standard` as the default level and
`entity` as the name of the new one. Written as a proposal (2026-11-28); first stage measured under protocol 0.4-R1 (below); second
stage (the size rule, the dial as four levels, validation under the unit rule, fit time) on
fabricated tables only. The dial is four ordered levels (section *The dial*). `research` and `standard` count rows and
write the fingerprint they wrote before ADR-0029, byte for byte. The new level (working name
`entity`, one constant: `ectype.fingerprint.schema.ENTITY_LEVEL`) and `strict` count units.
`FORMAT_VERSION` does not move: a file at the new level names the feature `entity_level` in
`requires` (ADR-0028), so an older reader refuses it by name; the record of the unit is
written to `manifest.diagnostics["privacy_unit"]` (free-form, inside the content hash) only
when a unit is in force.

## Context

The disclosure policy promises that every stored statistic stands for at least
`min_category_support` rows (`rare_cell_min` for the cells of a table of pairs): 10 under
`standard`, 20 under `strict`, 1 under `research`. Rows are the right count when every row is
a different person or record. They are the wrong count when one entity owns many rows: a store
in a weekly panel, a customer in a table of orders, a patient in a table of visits. One store
with 30 weeks of an unusual value satisfies a support of 10 on its own, and the value is stored
and generated. What a release must not single out is the store, not the week.

The engine already knows the entity in two places. A column with the role `reference`
(ADR-0013) is a repeating key that the engine replaces by fresh keys; a confirmed `temporal=`
names an `entity_col`. The panel section of ADR-0026 counts entities for its statistics over
entities, and rows for the rest. Everywhere else the count is rows. The thresholds are read at
89 places in 36 modules of code (202 lines of `grep`, docstrings included).

This record states the concept, the rule for each kind of stored object, how every one of the
89 places is handled, and what the user is told. Design choices were made on fabricated tables
only (`tests/privacy/`); the judgment run of the frozen protocol
`benchmarks/protocols/0.4-R1-privacy-units.md` measures the result on the development set.

## Decision

### 1. The privacy unit

The **privacy unit** is what a release must not single out.

- **No unit known: the row.** Today's behaviour, bit for bit.
- **A unit column:** the *support* of a stored statistic is the number of distinct units among
  the rows it summarises. It is never more than the number of rows.
- **Several unit columns:** the smallest of the counts.
- **A row whose unit is null** is a unit of its own.
- **A unit column with one row per value** (an identifier) is the row: nothing changes, and the
  record says so.

### 2. How the unit is known

Who is protected is a statement about the table; how much is withheld is the level. The level
decides which sources count (`ectype.fingerprint.levels.UNIT_SOURCES`):

- **Declared:** `Profiler(privacy_unit=...)`, the same keyword on `ectype.fit`, and
  `ectype profile --privacy-unit COL[,COL]`: a column name or a list of names, and nothing
  else (`"auto"` and `"rows"` are gone). Counted at `entity` and `strict`. Naming a column at
  a level that counts rows (`research`, `standard`, a custom policy) is an error that names
  the level that counts it.
- **Known** (counted at `entity` and `strict`): the columns with the role `reference` (keys the
  engine already replaces) and the `entity_col` of a confirmed `temporal=`.
- **Suggested** (counted at `strict` only): the entity of the first suggested panel or event
  sequence (ADR-0020), when it has a median of two rows or more and can hold reference keys;
  it is modelled as a reference key, like a declared unit (section 5).
- **Never:** entity-group keys (ADR-0013, which stores a large entity's attributes on purpose:
  a bank's city on every loan). At a level that does not count a known or suggested entity,
  the profile output, `inspect` and the report say so in words, from the stored fields
  (section 8).

### 3. One support layer

All support counting goes through `ectype.fingerprint.support.Support`. It is built once at
the door of the fit, from the frame as read (before reference keys are rewritten and values
pseudonymised), and holds the policy and dense unit codes aligned with the rows the fit learns
from. It follows the fit's row limit (ADR-0024): the sampled rows take their units with them;
counting on a sample can only undercount units, which is the safe direction.

It offers the primitives of `fingerprint/disclosure.py` (`pool_categories`, `suppress_counts`,
`clip_bounds`, `quantile_levels`, `needs_coarse_summary`, the discrete-value merge) plus counts
by label, by group and by cell, and `take(rows)`, which follows the row masks and subsets a
component fits on. With no unit every result is the result of today's function, called with
the same arguments.

Two ways of honouring the unit:

- **Exact.** The component counts distinct units for each stored object through the layer.
  Used for everything on the default path that stores a value: categories, numeric marginals,
  pseudonym levels, reference group sizes, schema bounds, the encoder's conditional tables,
  the chain copula's leaves, and the calibration and sealed targets.
- **Bounded** (the exception, not the method: each bounded place is listed in the inventory
  with its reason, and converting it to exact counting is open work). The component runs
  unchanged under a stricter policy, `Support.bounded_policy()`:
  `min_category_support` and `rare_cell_min` multiplied by `r`, the number of rows of the
  largest unit after the size rule (section 3a), `c` (the largest over unit columns). A component whose rule is "every stored object
  stands for at least `m` rows" then stores only objects backed by at least `m * r` rows, and
  since no unit owns more than `r` of them, by at least `m` units. The bound is sound for any
  such component and needs no change inside it; it is coarse (with one unit of 300 rows,
  `m * r` is 3,000 rows under `standard`). It is used for the secondary stores (structure
  detectors, identifier formats, the data quality record, the event and panel sections where
  noted), so none of them falls back to rows.

**Remainders and counts.** A pooled remainder of suppressed cells (a conditional table's
suppressed cells, a chain leaf's rest) asks one function, `Support.remainder`: with a unit, a
remainder held by fewer than `rare_cell_min` units is dropped, never rounded up and never
spread over cells the entry does not store. The rule for the row-counted case is that of
ADR-0031 (the fix of below-minimum remainders, a separate record), which this record relies
on. Stored counts, shares, rates and fractions (a column's `null_fraction`, a missing rate,
`n_unique`, the count of pooled labels, a suggestion's `support`) go through the function
ADR-0031 adds for stored counts; when a unit is in force that function counts units (the
number of units with an empty cell, not rows). Wired when ADR-0031 was merged (section
*Merged with ADR-0031*); the audit still lists these numbers as not audited, not as safe.

A component that is neither converted nor bounded is not used in a unit fit or is refused by
name (section 6).

### 3a. A unit's size is a value (the size rule)

The number of rows a unit owns is a value of that unit like any other, so the `m - 1` largest
units may enter the fit by their rank only. With a unit in force, `c` is the number of rows of
the `m`-th largest unit; of every unit with more rows, `c` rows are kept by a seeded draw
(`ectype.fingerprint.support.size_trim`, stream `("privacy_unit", "size")`, units in the
order of their codes) **at the door of the fit**, right after the unit is found and before
anything is learned; the fit then starts again on the kept rows. With several unit columns
each is capped in turn until none exceeds its own `c`. With fewer units than `m` nothing is
trimmed (nothing can be stored then) and the record stores no size.

Where a time column is confirmed (`temporal=`), the `c` rows a unit keeps follow each other in
time, from a drawn start. Rows left out in between made transitions the source does not have
(A, B, C read as A, C) and gaps in a series. A unit cut this way seems to live for a shorter
time than it did. With several unit columns, a run in the time of one unit can still leave gaps
in the sequences of another.

Consequences: no group size above `c` exists, so a reference column's group sizes are at most
`c`; `largest_unit_rows` in the record is `c` (rounded up to two significant digits), a value
`m` units hold; the bounded minimum is `m * c`; one unit moves a statistic by at most as much as
`m - 1` others of size `c` can. How many units were trimmed is at most `m - 1`, a count below
the minimum: the record stores it as none (`"trimmed_units": null`), which says nothing, by
design. A balanced panel (every unit at most `c` rows, so all of size `c` from the `m`-th on)
is unchanged bit for bit.

The table's number of rows (`manifest.dataset.source_records`) is the number of rows the fit
kept. Keeping the original count would let anyone subtract the rows the stored targets and
diagnostics were built on (`targets.*.params.n`, `max_quantiles_per_row`) and learn how many
rows were trimmed, which with one trimmed unit is that unit's size minus `c`. So the file of a
table with one customer of 5,000 rows is, bit for bit, the file of the same table where that
customer holds only the `c` rows the draw keeps (`tests/privacy/test_unit_size.py`). The cost:
a generation that takes its row count from the file produces the kept rows' count. The rule behind it (the integrator's ruling): two
stored numbers must not differ by one unit's size. The caller owns the table, so the fit tells
the caller how many rows of how many units it left out, on the console (a `UserWarning`, and a
line of `ectype profile`) and on the returned object (`fp.size_rule`), never in the file.

Each unit draws from a stream of its own, keyed by the unit's value (as text), the column and
the round, not by its code: a code is a rank among the units present and shifts when another
unit appears or goes. So the rows kept of one unit depend on its own rows only; with three
units over `c`, the largest against its `c`-row twin gives the same file, and removing another
large unit leaves the kept rows of the rest unchanged (`tests/privacy/test_unit_size.py`).

Reweighting rows by unit size stays rejected (alternatives): this trims the top `m - 1` units
only and leaves every other row as it is. The coverage test `tests/privacy/test_support_coverage.py` scans
`src/ectype` with the `ast` module and fails when a module reads `min_category_support` or
`rare_cell_min`, or calls a row primitive, outside the layer and outside a reviewed allow-list
in which every entry carries its reason.

### 4. The rules, per kind of stored object

`m` is `min_category_support` (`rare_cell_min` for cells), `U(rows)` the number of distinct
units among rows. Each rule is applied **after** the row rule, to what the row rule would
store; it can only remove, merge or move inward.

| stored object | rule under a unit |
| --- | --- |
| category label, pseudonym level, boolean level | kept when at least `m` units hold it; otherwise pooled into `__other__` (a boolean level is raised to the minimum as today) |
| discrete value, atom, exact time, kept date spike | kept when at least `m` units hold it; otherwise merged into the nearest kept value, as rare values are today |
| clip bound (schema `min_value` / `max_value`, marginal support, reference group sizes) | at least `m` units hold a value at or beyond it: the lower bound is moved up to at least the `m`-th smallest of the units' minima, the upper down to at most the `m`-th largest of their maxima |
| quantile grid | the row grid's levels, thinned: the outer levels move inward until each tail holds `m` units (the clip rule), then, from the bottom, a level is kept only when the interval since the last kept level holds rows of at least `m` units; a last interval below that is merged into the one before. Resolution stays where many units overlap and coarsens only where few units dominate |
| coarse summary instead of a grid | when today's rule needs one, or the thinned grid keeps fewer than two intervals; a thinned grid of two or more intervals is kept even when its outer levels lie beyond `SUMMARY_CLIP_LEVEL` (each interval and tail holds `m` units, the levels are the row grid's) |
| joint cell, contingency cell, co-missing cell, conditional table cell, stored target cell | at least `m` units in the cell (`rare_cell_min` for pair cells), else suppressed as today |
| conditional table parent level | backs off to the marginal unless at least `m` units hold it |
| chain copula leaf | after growth and pruning, a split is kept only when both sides hold at least `m` units (`ChainCopula` collapses the rest with its own `_collapse`); inside a leaf a cell needs `m` units, a density block is a run of the row rule's blocks merged until it holds `m` units, a fallback moment an ancestor with `m` units; a local line is kept only when the rows its trimmed fit keeps come from at least `m` units and the `m - 1` units holding the most of them hold at most half of them (below) |
| missing rate | not stored as a target when the nulls come from 1 to `m - 1` units |
| pair statistic | not built for a column with a level, value or pooled rest held by 1 to `m - 1` units (rare-level columns, as today by rows) |
| entity-table entry (ADR-0013) | bounded (section 3); an entity table whose key is a unit column is never stored (the unit column is a reference key, section 5) |
| identifier format, mail provider | bounded |
| structure records (functions, calendars, time of day, coordinate cells, value-implication suggestions, written forms) | bounded |
| data quality record (ADR-0027) | bounded: a count is stored when at least `m * r` rows, a value named likewise |
| tail target (`univariate.tail`, the 1% and 99% quantiles) | inside the unit clip bounds |
| a pooled remainder (conditional table, chain leaf rest) | dropped when fewer than `rare_cell_min` units hold it (`Support.remainder`) |
| count-like numbers (null fractions, missing rates, distinct and pooled counts) | the stored-count function of ADR-0031, counting units (section *Merged with ADR-0031*) |
| the temporal section of a confirmed `temporal=` | when its entity is the only unit: ADR-0031's guards over entities (`temporal/_counting.py`) at the level's own minimum; with another unit, bounded as a whole |
| `joint="auto"` | every candidate under the bounded policy |

**Why after growth for trees.** Checking every candidate split for units would put a unit count
in the innermost loop of the tree search (`_grow`), which dominates the fit time. Collapsing
after pruning touches each node once, uses the existing `_collapse`, and gives the same
guarantee: every leaf of the result holds `m` units, because either its parent's split was
kept (both sides checked) or it is the root (checked before growing).

**Local lines (ruling of 2026-11-28; ADR-0030 section 8.6).** A continuous column's leaf may
store a line along one earlier column, fitted by least trimmed squares: twice, the line is
refitted on the half of the leaf's rows nearest to it (`TRIM_PASSES`). Those kept rows decide
the line, and they can be the rows of a few units (the trimming selects the rows that lie on a
line best). Before this ruling a leaf fitted no line under units at all; on the panel fill that
was the whole price of entity counting (step 0.111 against 0.060 on `retail`). The rule: a
leaf's line is kept when (i) the rows its trimmed fit keeps come from at least `u_min` units
(`max(min_category_support, rare_cell_min)`) and (ii) the `u_min - 1` units holding the most
of those rows hold at most half of them (`LINE_TOP_SHARE = 0.5`): fewer than the minimum of
units never hold the majority of the rows that decide a line. Otherwise the leaf has no line,
as before. Arithmetic of (ii): when the kept rows come from exactly `u_min` units, the largest
`u_min - 1` hold at least `(u_min - 1) / u_min` of them, so (ii) needs the kept rows spread
over more units than the minimum (about `2 (u_min - 1)` of equal size). Planted tests
(`tests/unit/test_chain_unit_lines.py`, `tests/panels/test_fill_lines.py`) and what they show
are in ADR-0030 section 8.6. The rule only withdraws: a kept line is the one the same leaf
would store under row counting. Rows counted (no unit, `research`, `standard` without a unit)
nothing changes, byte for byte. The audit (section 10) checks every stored line on the rows its
fit kept.

**Why a collapsed split is not moved to the nearest admissible boundary.** The first stage
proposed keeping a split with one side below `m` units by moving its threshold to the nearest
bin boundary with `m` units on both sides. It is not adopted, because it is not sound under
the family rule: the original threshold was chosen by the tree search, and where it lies can be
decided by the rows of fewer than `m` units (a split that isolates one customer's rows). The
moved split sits next to it, so its position still carries what fewer than `m` units decided,
although both of its sides hold `m` units. A variant that does not carry the original
threshold re-chooses the split of a collapsed node by the tree's own criterion among the
thresholds with `m` units on both sides (a unit-checked search on the collapsed nodes only);
its splits meet both rules but are not splits of the row rule's tree, so section 9's subset
form would hold for it only in the weaker form stated there for model selection. Not
implemented; open.

**Why the quantile grid is thinned, not capped.** Capping the grid at `units / m` intervals
would leave 11 intervals for 111 stores whether the stores overlap or not. On a table where
many units share the body of the distribution and a few dominate the tails, thinning keeps the
body's resolution and coarsens only the tails.

### 5. What the unit column becomes

A level of the unit column is one unit by definition, so the unit column stores no label.

- A **reference** column (the automatic case) is already modelled by its group sizes with fresh
  keys. Its group-size distribution is an aggregate over units under the same rule: a size is
  a discrete value held by the units of that size (a store with 300 rows is one unit with size
  300), so rare large sizes are merged into a kept one and the upper bound is the clip bound
  with `m` units beyond.
- A **declared** unit column that is not already an identifier or a reference is given the role
  `reference` (fresh keys and group sizes), with a note. A column that cannot hold reference
  keys (not text and not whole numbers) is refused with that reason.
- An **identifier** declared as the unit is the row (section 1).
- A confirmed `temporal=` entity stays the entity of the temporal section; in the table model
  its labels are categories held by one unit each, so all are pooled.

### 6. No silent row counting

Every place is either exact, bounded, measurement only, not data-derived, or not used in a unit
fit. Nothing is refused by name in this record: every joint model is converted or bounded
(`forest_copula` and `gaussian_mixture_copula` run under the bounded policy; the Gaussian and
vine copulas store aggregates over all rows and read no threshold). `RelationalProfiler`
(`ectype.relational`) has no `privacy_unit` option; it counts parents where its record says so
and is outside this record.

### 7. The record in the fingerprint

`manifest.diagnostics["privacy_unit"]`, written only when a unit is in force:

```json
{"columns": ["store_id"], "source": "reference key", "units": 110, "rows_per_unit": 140,
 "largest_unit_rows": 150, "withheld": {"quantile_levels": 41, "tree_splits": 17},
 "cost": {"pooled_label_share": 0.04, "grid_intervals": [310, 594]},
 "below_minimum": false, "trimmed_units": null, "bounded_minimum": 1500}
```

`source` is `declared`, `reference key`, `confirmed panel` (`confirmed events` for event
sequences), `suggested panel` or `suggested events` (at `strict`), joined when several count.
`units` and `rows_per_unit` (the median) are rounded to two significant digits;
`largest_unit_rows` is `c` of the size rule (the `r` of the bound), rounded up to two
significant digits. `withheld` counts, by kind, the objects the row rule would have stored and
the unit rule pooled, merged or removed; it is a stored count, so a kind with fewer than `m` is
not listed. `cost` holds the cheap figures: the share of category cells whose label the unit
rule pooled (counted only where those rows come from `m` units or more; rounded to two
decimals) and the stored quantile intervals against the intervals the level's grid allows,
summed over the stored grids. No realism number is computed at fit time. With fewer units than
`m`, `units`, `rows_per_unit`, `largest_unit_rows` and `bounded_minimum` are none.
`disclosure_diagnostics.smallest_stored_support` keeps its value and, with a unit in force,
means units; a warning in `disclosure_diagnostics.warnings` says which unit counts. `inspect`,
the profile output and the report's privacy section show the record in words.

It lives in `manifest.diagnostics` because it describes how the fit applied the policy, like
`budget` (ADR-0024), and must be covered by the content hash (a reader must be able to trust
that the counts were in units). A typed field of `DisclosureDiagnostics` would change the
JSON Schema and need a `FORMAT_VERSION` step (ADR-0004) for something an older engine can
safely ignore: it generates the same rows from the same model without reading it.
`Profiler.config()` records `privacy_unit` only when a column is declared, so the configuration
hash of a default fit is what it was.

### 8. What the user is told

At every level the profile output, `inspect` ("Privacy level") and the report's privacy
section show, from the stored fields (`ectype.fingerprint.levels.level_lines`; nothing of it
is written to a file at `research` or `standard`, whose files are what they were):

- **The level and what it protects**, one sentence: "Level 'standard': every stored statistic
  stands for at least 10 rows; rows are counted, so an entity that owns many rows is not
  counted as one."
- **A known or suggested entity the level does not count**: "'store_id' is a suggested panel
  (a median of 140 rows each) that this level does not count: one entity can reach the minimum
  of 10 rows alone. Level 'strict' counts it." For a reference key the typical rows per key
  come from its stored group-size model; the level named is `entity`.
- **Units counted**: what was withheld by kind and the cost figures (section 7), and how to
  measure the realism cost (`ectype validate` with a holdout, a detector that tells generated
  rows from the table's); no realism number is estimated at fit time.

At the levels that count units the fit also writes to `disclosure_diagnostics.warnings`:

- **A unit in force:** "support counts privacy units: 110 distinct values of `store_id`
  (reference key), a median of 140 rows each; 76 statistics the row rule would have stored
  were withheld; level 'standard' counts rows instead."
- **Few units** (fewer than `m`), also a `UserWarning`: "fewer privacy units (`store_id`) than
  the minimum of 10: no category, discrete value, quantile grid, tree split or cell is stored;
  numeric columns are coarse summaries and categories are pooled. If `store_id` is not what
  must be protected, level 'standard' counts rows." The fit never falls back to rows on its
  own, and the count of units is not quoted (a count below the minimum).
- **A suggested entity at `entity`** (counted at `strict` only): "thresholds count rows for
  `store_id`: ... to count it, confirm the suggestion, declare `privacy_unit='store_id'` or fit
  at level 'strict'."

### 9. Never less safe

Claim: with a unit in force, every stored object meets the row rule and the unit rule; for the
same model family, what is stored is a subset of what row counting stores, or coarser. (The
0.4-R1 read-out showed the limit of the stronger form: model selection can pick another family
under units, a grid where rows kept discrete values, whose objects meet both rules but are not
a subset; and the rare-level guard admitted pair targets the row rule excluded, fixed after the
run so a column rare by rows stays rare.)

- **The size rule** (section 3a) changes the rows, not the rule: every relation below compares
  the unit fit with the row rule applied to the rows the fit keeps. Against the whole table the
  claim is weaker: a statistic of the kept rows is not one the row rule stores on all rows;
  it is one with the largest `m - 1` units reduced to `c` rows each.
- **Labels, values, atoms, cells:** kept iff the row rule keeps them **and** `U >= m`. Since
  `U <= rows`, the kept set is a subset of the row rule's kept set. Pooled and merged mass goes
  where the row rule sends its own pooled mass.
- **Clip bounds:** the row rule's bound is computed first and moved inward only, so the stored
  interval lies inside the row rule's.
- **Quantile grids:** the stored levels are a subset of the row rule's levels with both ends
  inside them; each stored quantile is one the row rule stores. A coarse summary replaces a
  grid only where today's rule would also accept one (it is the row rule's own fallback).
- **Tree leaves:** the unit collapse removes splits of the row rule's tree; it adds none. A
  leaf's cells are a subset of the row rule's cells; a density block is a union of the row
  rule's blocks, so its mean and spread summarise more rows, never fewer. A leaf's local line
  is the one the row rule fits in that leaf, or none (the unit rule for lines only withdraws).
  A line of a collapsed leaf is fitted on the collapsed leaf's rows, as its density is.
- **Bounded components:** the policy they run under has a larger minimum. Every threshold of
  the policy is a "keep when at least" rule, so a larger minimum keeps a subset.
- **Targets:** built from the converted primitives; a target pair excluded under rows is
  excluded under units (the rare-level test is the row test with `U` in place of rows).

Tests: `tests/privacy/test_never_less_safe.py` fits seeded tables under row and unit counting
and checks each of these subset relations on the serialised manifests, and a property test over
random unit layouts checks the layer's primitives directly.

What it is not: differential privacy, or any formal guarantee. A statistic backed by ten
stores is still a statement about ten stores; the claim is the policy's, measured by the audit
below.

### 10. The audit

`ectype.privacy.audit_support(fingerprint, rows, unit)` recomputes, from the training rows and
the stored fingerprint only, the number of distinct units behind every stored category label,
discrete value and atom, quantile interval and grid end, schema bound, contingency cell of
the stored targets, cell and spread remainder of the encoder's conditional tables
(`model.encodings.<col>`: `cpt`, `cpt_parent_labels`, `cpt_child_labels`), and leaf, stored
leaf cell and stored leaf rest of the chain copula (`ChainCopula.leaf_rows`, the leaves'
`rest` and cell arrays), and every stored local line of a fit that counted units (on the rows
its trimmed fit kept, from the chain's fit state: their distinct units, and the share of them
the `m - 1` largest units hold; kinds `local_lines` and `line_shares`, each line listed in
`lines`), and reports the count and kinds below the minimum. It codes the
units itself and imports nothing from the layer it checks (a test parses its imports).
A fit that trimmed units (section 3a) states the kept rows in `fit_state["kept_rows"]`
(with `keep_fit_state=True`); the audit then audits those rows, and without it the caller
passes the kept rows. Pseudonym labels (stand-in tokens) are not mapped back and are not audited; count-like numbers
are listed as not audited (ADR-0031), not as safe. On the fixtures the audit found one weakness
of the layer before the judgment run: grids were thinned on rank positions while the stored
quantiles are rounded values, which left 3 intervals of one column with 9 units; the layer
now counts on the quantiles as stored.

### 11. Validation under the target's own rule

A target stored under units carries `params["unit_rule"]`; `validate`, the calibrator and
`evaluate_target` measure the candidate (generated rows, a holdout: rows without units)
through `validation.metrics.base.measure_target`, which applies the reference's own rule to
the candidate's values (`Metric.measure_under`):

- **Granularity**: a value held by fewer than `m` units is merged into the nearest value `m`
  units hold (ties to the lower, the discrete model's merge), when every kept value is listed
  (at most 40); the summary says `merged`. The candidate's values are merged into the
  reference's listed values the same way. Two merged summaries (fingerprint drift, the
  bootstrap) are compared after merging both into the values they share. On the reference-key
  test table the sealed target of the group sizes goes from 0.219 to 0.034 (tolerance 0.158).
- **Contingency, empty labels**: the rule is that of `category_codes_from_data`: an empty
  (null) label counts in the `__other__` cell of its column when that column pooled a label,
  and is left out when it pooled none. The target stores the label sets it was coded with
  (`labels`, each label held by `m` units), and the candidate is coded with them; the source
  itself, measured as a candidate, is at distance 0.
- Every other metric folds what the reference does not list into a pooled bucket already.

## Inventory

Every code place that reads a threshold or calls a row primitive (`ast` scan of `src/ectype`,
function level). Status: **E** exact through the layer; **B** bounded; **A** already counts
entities; **M** measurement only, nothing stored from it; **N** not data-derived; **U** not
used in a unit fit; **L** the layer's own row case.

| module | place | what is stored or measured | summarises | rule | status |
| --- | --- | --- | --- | --- | --- |
| fingerprint/disclosure | `quantile_levels`, `support_clip_levels`, `needs_coarse_summary`, `pool_categories`, `clip_bounds`, `_clip_stat`, `suppress_counts` | the row primitives | rows | row rule | L |
| fingerprint/targets | `rare_level_columns`, `_rare_nulls` | which pairs and missing rates become targets | a column's levels, its nulls | `U` in place of rows | E |
| validation/metrics/univariate | `_quantile_summary`, `category_codes_from_data`, `Granularity.measure`, `Tail.measure` | stored target grids, frequencies, point masses, tail quantiles | a column | grid, label, value, clip rules | E |
| validation/metrics/bivariate | `Contingency.measure` | stored contingency cells | a pair | cell rule | E |
| validation/metrics/missingness | `CoMissing.measure.rate` | stored co-missing cells | a pair's nulls | cell rule | E |
| validation/metrics/temporal | `TransitionMetric.from_sequences` | transition cells of a temporal target | sequences | | U (temporal targets are not built by `build_targets` on a table fit) |
| models/marginals | `CategoricalMarginal.fit` | labels and shares | a column | label rule | E |
| models/marginals | `EmpiricalMarginal.fit`, `._fit_grid`, `DiscreteEmpiricalMarginal.fit`, `._fit_support`, `.fit_exact`, `MixedMarginal.fit`, `_fit_slab`, `UniformMarginal.fit`, `_count_shift`, `_shift_grid` | grids, discrete values, atoms, granularity, clip levels, shifts | a column | grid, value, clip rules | E |
| profiling/univariate | `fit_categorical`, `_boolean_marginal`, `fit_marginal`, `few_valued_times` | the marginal chosen and fitted | a column | through the marginals | E |
| profiling/univariate | `marginal_note`, `few_times_reason` | words that name `m` | | | N |
| profiler | `Profiler.fit` (`smallest_stored_support`), `merged_values_note` | the policy's minimum; a note on merged values | | | N, M |
| profiling/structural | `_bounds` | schema `min_value` / `max_value` | a column | clip rule | E |
| profiling/structural | `written_form` | decimals per decade of a number kept as text | a column | bounded | B |
| profiling/structural | `_coarse_n_unique`, `_personal_default`, `_reference_default` | a coarsened count of distinct values; role decisions | a column | | M |
| profiling/pseudonym | `_pseudonymise_column` | which levels get their own token | a column | label rule | E |
| profiling/pseudonym | `repeat_share` | a role decision | a column | | M |
| profiling/reference | `_rewrite` | group-size bounds | the keys | clip rule (the sizes' distribution: through the marginals) | E |
| profiling/conditional | `fit_cpt` | the encoder's conditional tables | pairs of categoricals | cell and parent rules | E |
| models/chain | `ChainCopula.fit` | trees, leaves, cells, blocks | rows of a leaf | leaf rule | E |
| models/forest | `leaf_min_for` | a floor from the policy | | | N |
| models/forest | `ForestCopula.fit` | forest leaves | rows of a leaf | bounded | B |
| models/mixtures | `GaussianMixtureCopula.fit` | mixture components | rows | bounded | B |
| profiling/structure | `working_frame` | the upper clip of a difference | a gap | bounded | B |
| profiling/calendar | `_profile` | weekday shares | rows of a weekday | bounded | B |
| profiling/intraday | `_profile`, `_bins`, `detect_column` | steps, heaping, day shape | rows | bounded | B |
| profiling/coordinates | `cell_min_for`, `fit_cells`, `min_rows_for` | a tiling of the points | rows of a cell | bounded | B |
| profiling/entity | `_Detector.__init__`, `plan_entities` | entity tables, rests, anchors | key and attribute pairs | bounded | B |
| profiling/functional | `_Detector.__init__` | function tables | key and value pairs | bounded | B |
| profiling/shapes | `learn_formats`, `email_spec`, `identifier_spec` | identifier formats, mail providers | identifier values | bounded | B |
| profiling/constraints | `_tasks` | labels in value-implication suggestions | rows of a label | bounded | B |
| profiling/copies | `differing_floor`, `detect_copies` | whether a near-copy is modelled; the differing rows are a hidden column through the marginals | rows | | M |
| profiling/sums | `_Planner.complete`, `_Planner.accept` | which parts a sum has; shares are hidden columns through the marginals | rows | | M |
| profiling/multivariate | `_n_bins` | bins of the association screen | | | M |
| quality/checks | `analyse`, `_panels`, `_timeliness` | the data quality record (ADR-0027) | rows, entities | bounded | B |
| temporal/suggest | `suggest_temporal` | suggestion counts | entities | | A |
| temporal/panel, panel_parts | `PanelModel.fit`, `choose_scale`, `discrete_state`, `guard_bounds`, `hard_bounds`, `lifetime_summary` | the panel section | entities (ADR-0026) and rows | the whole section under the bounded policy (statistics over entities included: coarse) | B (A for `lifetime_summary` without a unit) |
| validation/panel | `panel_targets`, `entity_measures` | panel targets | entities and rows | as above | B (A without a unit) |
| temporal/events | `EventModel.fit`, `._fit_numeric`, `_fit_categorical`, `transition_matrix`; `fit_calendar` | the event section: marks' labels, value grids, per-type values, transition cells; the calendar's shrinkage | events of entities | when the confirmed entity is the unit in force, alone: labels, grids and cells need the minimum of entities (a cell and a row of a transition table also that many sequences); the calendar's pseudo-counts are a prior, not a threshold, and keep the bounded policy; with another unit the whole section is bounded | E (B for the calendar, and with another unit) |
| profiling/sketches | `ColumnSketch.summary`, `empirical_spec_from_sketch` | streaming summaries | | not called by `Profiler.fit` | U |
| relational/fit | `association`, `_relationship_fit`, `_count_strata` | the relational fingerprint | parents, rows | no `privacy_unit` option | U |
| reporting/render | `_privacy` | the policy shown on the page | | | N |
| privacy/audit | `audit_support` | the audit's own minimum | | | M |
| profiler | `_unit_schema`, `_unit_messages` | schema bounds moved to the unit clip bounds; the messages | | clip rule | E, N |
| (count-like numbers, no threshold read) | `null_fraction`, missingness `rate`, `n_unique`, pooled counts | shares and counts | rows | ADR-0031 | ADR-0031 |

Exact (E) covers what a default fit of an ordinary table stores. The bounded (B) places are
sound and coarse; converting them to exact counting is the open work below.

## Measurements (protocol 0.4-R1, development set)

The judgment run of `benchmarks/protocols/0.4-R1-privacy-units.md`, once, on the 30 tables of
the development set; development measurements of the first stage (the full read-out is kept
with the internal measurements, not published). Its arms predate the dial: `auto` counted
what the entity level counts now, at the minima of `standard`.

- **`auto`** (what the entity level counts): a unit on 2 of 30 tables, both by a reference key. The other 28
  generate the same rows as before, byte for byte. On the two: feature-column AUC 0.581 to
  0.615 and 0.779 to 0.871; membership AUC up by at most 0.007; fit time 1.42 and 1.45 times
  the base. Stored statistics below the minimum of units, by the audit: 492 to 0 for every
  kind except the chain's leaves (see below).
- **Declared** (the entity of the first suggested panel or event sequence, 4 tables): median
  feature-column AUC 0.724 to 0.980. These entities are often not natural ones (17 to 8,200
  units, the largest owning up to 19,000 rows), and with few units the rule coarsens most of
  the model. That is the measured price of counting a suggested entity, and the reason it is
  not counted on its own.
- **Bugs found by the run and fixed** before the stated rerun of the six fits with a unit:
  with fewer units than the minimum the layer stored a coarse median as schema bounds and as a
  tail target (now neither); and seven artifacts of the audit itself.
- **Not established**: the chain's leaves. The audit re-routes rows through the stored
  encoder, and that routing misplaces a few percent of rows. The row-counted base, audited by
  rows, also shows leaves below 10 rows, which cannot be true by construction. The fixtures,
  where routing is exact, show no leaf below the minimum. Open: 4 bounds on one table
  (`declared`, 17 units) audit at 8 and 1 units, cause not found.
- **Fit time**: above the protocol's 1.25 on both default tables (1.42 and 1.45). The cause:
  the per-row label lookup and the unit counts by `np.unique`, run on every unstored fit (model
  selection, bootstrap resamples). Second stage, on fabricated tables of the two tables' shape
  (48,000 rows; 23 and 110 columns; reference keys on 8 to 10% of rows, groups of 1 to 8 rows,
  about 46,000 units): the lookup is vectorised, the distinct counts sort instead of hashing,
  and an interval of at least `m * r` rows is taken as `m` units without counting; every
  stored file is unchanged (content hashes of five unit fits). Unit fit over row fit: 1.33 to
  1.06 on the 23-column shape, 1.28 to 1.09 on the 110-column shape (best of the runs,
  `.work/s2/time_fit.py`). Skipping the support on unstored fits changes the stored files
  (all 5 fixture hashes differ: the bootstrap sets the stored tolerances, model selection the
  family), so it is not done. The two development tables are measured under the frozen
  protocol that follows this stage.

## The dial: four levels (option (d) of the integrator's review; the default is `standard`)

The owner's direction (2026-11-28): you choose the level, based on the trade you are willing to
take, and one dial carries it. Naming the unit column, `privacy_unit="store_id"`, is a
declaration of fact about the table (like `temporal=` or a role override), not a second dial:
it says what an entity is; the level says how much is withheld about it.

| level | `m` (cells) | what is counted | what changes for existing users |
| --- | --- | --- | --- |
| `research` | 1 (1) | rows (with `m = 1` a unit count changes nothing) | nothing |
| `standard` | 10 (10) | rows, as before ADR-0029, bit for bit | nothing |
| `entity` (working name) | 10 (10) | the known entity: declared, reference keys, a confirmed `temporal=` entity; rows where none is known | a new level |
| `strict` | 20 (20) | as `entity`, and the entity of a suggested panel or event sequence | `strict` fits of tables with a reference key, a confirmed panel or a suggestion |

The levels are ordered, every existing name keeps its meaning, every existing fingerprint is
described by its level. The level is the only switch: `ectype.fingerprint.levels.UNIT_SOURCES`
maps a level to its sources. The default is `standard`; nothing in the code assumes it.

**`strict` changes behaviour.** `strict` is an existing level, and it now counts entities: on
a table with a reference key, a confirmed panel, or a suggested panel or event sequence, a
`strict` fit stores less than it did before this record, and that changes what users of
`strict` get. Example, the shipments table of the ADR-0013 tests (6,000 rows, 150 depots,
a batch key on 3,000 batches of at most 5 rows; `.work/s2/strict_adr13.py`): at `standard` the
depot's entity group is stored (149 of 150 depots, yard and dock count) and no generated row
mixes a depot with another depot's yard, zone or dock count; at `strict` the batch key is the
unit, the entity group runs under the bounded minimum of 100 rows (20 times `c = 5`) and is
not stored, and 52.7% of the generated rows with a kept depot carry an attribute that is not
that depot's (60.3% at `entity`, bounded minimum 50). This is a changed behaviour of an
existing level, stated in the changelog of 0.4.0.

**The floor every level keeps.** At the level's minimum `m` (and `rare_cell_min` for cells):

1. fewer than `m` rows, cells or units never decide anything that is stored or generated (the
   family rule of the 0.3.1 fix, ADR-0031, counted in units where the level counts units);
2. no source row is stored;
3. loading a fingerprint never runs code.

**What the policy spec stores.** `manifest.disclosure_policy` stores the level by name
(`profile: "entity"`) with its minima, the same numbers as `standard`; what the level counts
follows from the name, and the unit actually in force is in `manifest.diagnostics
["privacy_unit"]`. A custom policy (a dict) counts rows unless its `profile` names a level
that counts units.

**An older engine and a file of the new level.** The file lists `entity_level` in `requires`
(ADR-0028): an engine of format 0.5 that does not know it refuses the file with
`UnsupportedFeatureError`, naming the feature and the engine that wrote it, before reading
anything else. That is the rule of ADR-0028 for a feature an older reader would get wrong (the
level's name fails its schema without saying why). Generation does not depend on the level, but
a reader that cannot state what a file protects should not pretend to. Files at `strict` need
no feature: the name is known, the unit record is free-form diagnostics an older engine
ignores, and it generates the same rows from the same model.

**The format version does not move** (ADR-0004): no existing field changes meaning, the new
enum value is announced through `requires`, and files at `research`, `standard` and `strict`
are what an engine of format 0.5.0 writes and reads. Existing fingerprints load and generate
unchanged; the JSON Schema gains the value `entity` for `profile`.

## Format and compatibility

- Old fingerprints load and generate unchanged: nothing they hold is read differently.
- A fingerprint at `strict` with a unit loads in an older engine (the record is free-form
  diagnostics) and generates the same rows from the same model; one at `entity` is refused by
  name (`requires: ["entity_level"]`, section *The dial*).
- `Profiler.config()` adds `privacy_unit` only when a column is declared.
- The golden values (`tests/golden/generation.json`) are unchanged: they are fitted at
  `standard`, which counts rows.

## Alternatives rejected

- **Capping the quantile grid at `units / m` intervals.** Uniform resolution loss wherever a
  unit exists, also where the units overlap well (section 4).
- **Weighting rows by `1 / rows-per-unit`.** It changes every statistic, not only the rare
  ones: a store with many weeks would count as little as one with few, and the model would
  describe a reweighted table. It also gives no threshold guarantee: a label held by one
  unit still has weight one.
- **Per-split unit checks in trees.** The cost of the innermost loop of the tree search, for
  the same guarantee as collapsing after growth.
- **Applying suggested entities silently.** A suggestion is a guess (ADR-0020); counting its
  entity changes output without the user's knowledge on a table the user may know better. The
  user is told instead, in words an assistant can act on.
- **Switching unconverted components off under a unit.** The bounded policy gives the same
  guarantee for any "at least `m` rows" rule without losing the component.

## Merged with ADR-0031 (2026-12-23)

ADR-0031's four forms hold in units wherever units are in force; without a unit every form is
the released row form, and a table without a unit stores and generates what 0.3.3 does, byte for
byte (`benchmarks/tools/unchanged_without_units.py`).

| form of ADR-0031 | in units | where |
|---|---|---|
| 1. a remainder below the minimum is dropped | a pool (`__other__`, a table's suppressed cells, a leaf's rest) held by fewer than `m` units is dropped, however many rows it has | `Support.pool_categories`, `conditional.stored_level`, `Support.remainder` |
| 2. stored counts | rows of fewer than `m` units are none; a complement of fewer than `m` units makes the count the total; what is stored stays a multiple of `m` rows | `Support.stored_count`, `stored_share` |
| 3. fewer than the minimum with a property are none | rows of fewer than `m` units are few (a level, a step of a lattice, a bound, a column's only filled cells) | `Support.few` |
| 4. the most extreme values enter by rank | the values of the `m - 1` most extreme units on each side are brought in to a range that `m` units reach on each side; a target of this form stores that range (`params["unit_range"]`), and its candidate is brought in to it | `Support.rank_range`, `targets.unit_ranges` |

A column that fewer than `m` units hold a value of is fitted as empty, as one of fewer than `m`
rows is. A *table* of fewer than `m` units keeps the coarse summaries of section 8 instead of
being emptied as a table of fewer than `m` rows is: open, a ruling is needed. The fill
(ADR-0030) takes the same guards for its grid: its window is the periods in which `m` entities
are alive, and rows off the cadence of fewer than `m` entities are left out.

Still decided by rows: column types and roles, decimals and the constant rule of the schema
(profiled before the units are known), numbers beside one missing-value text, the tolerance for
rows that break a relationship (`profiling/tolerance.py`), the detectors' own floors and the
statistics that choose between marginal families. The step between two stored counts is `m` rows,
which can be the rows of fewer than `m` units.

## Open

- **Exact counting for the bounded places** (ruling 3 of the review): entity tables,
  functions, coordinates (cells and box), time of day, calendars, identifier formats and mail
  providers, constraint suggestions, the working frame's clip, written forms and the panel
  section's row statistics. Shown on fabricated panels of 20 to 500
  units, one owning a quarter of the rows: an attribute of the unit (8 regions) keeps 1, 6 and
  7 regions under exact counting at 50, 100 and 500 units, and 0 at every size under the
  bounded minimum, because one large unit sets it (with the size rule the bound is `m * c`
  instead of `m * r`, which is smaller wherever the largest units stand out). The layer's
  `per_code` and `per_cell` already count exactly. The event section counts entities exactly since the second stage (inventory): a label held
  by 12 customers on 36 events is kept, where the bounded minimum pooled it; one customer's
  label is pooled under both (`tests/privacy/test_event_units.py`).
- **Labels that nest inside units** (neighbourhoods inside station areas) pool into one
  `__other__`; groups of rare labels with `m` units each would keep more. Not measured.
- **A collapsed tree split** (section 4): the variant that re-chooses the split among
  thresholds with `m` units on both sides is not implemented.
- **Pooled masses.** The size of a pool (`__other__`, a leaf's rest) is stored as today: it says
  how many rows hold rare values, not which values. A pool from fewer than `m` units still
  states those units' row count.
- **Differencing** between a stored group and its parent, and dominance in quantiles set by one
  or two extreme units, are not checked (research item R5). Dominance also reaches aggregates:
  on the small fixture (26 customers) a coarse summary's mean and spread are dominated by the
  one customer whose amounts are 100 times larger, so generated rows reach above 1,000,000
  although no value of that customer is stored.
- **The temporal section with a unit beside its entity** runs under the bounded policy.
- **Row-counted decisions left** (section *Merged with ADR-0031*, last paragraph).

- **The pooled mass of `__other__`** in a categorical marginal is stored by the row rule
  (ADR-0031, part B, covers its rounding).
