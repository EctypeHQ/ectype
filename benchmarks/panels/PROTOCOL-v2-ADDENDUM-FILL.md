# Panel benchmark protocol version 2: addendum for the grid-then-fill model

**Status: frozen on 2026-11-28 by the integrator, before any run of the grid-then-fill model
on a development panel.** The file's SHA-256 is recorded in the roadmap. Its name is in
`HASHED` in `bench_run.py`, so its hash is recorded in every result line, as the protocol's
own hash is. A change to this text after the freeze is a new addendum with a new name, and
is made before the run it applies to, never after.

**What it adds.** Two methods to section 4 of `PROTOCOL-v2.md`, the tables they run on, what
the tuning run may decide, and how the engine and the code of a run are named. Nothing else of
`PROTOCOL-v2.md` changes. Its measures, aggregation, verdicts and ranking apply to the two
methods as they apply to the three methods of version 1. `PROTOCOL.md` and `PROTOCOL-v2.md`
are not edited.

## 1. The methods (added to section 4)

All fits see the training table with all its columns (entity, period, attributes, measures).

4. **fill**: the grid-then-fill model of ADR-0030 with the lag (the variant F2rb), confirmed
   with the columns of section 2 and with the table's attributes named:
   `Profiler(seed=s, temporal={"time_col": "period", "entity_col": "entity",
   "value_cols": measures, "attributes": attributes, "model": "fill"})`, then
   `generate_temporal(fp, mode="resample", count_policy="natural", seed=s)`. `attributes` is
   the table's `BenchTable.attributes`, the same list for every seed, and the empty list on a
   table without attributes. The output is generated exactly as in method 2.
5. **fill_nolag**: the same model without the lag (the variant F1rb, ADR-0030 section 10.2):
   method 4 with `"lag": False` added to the `temporal` option. `"lag"` and `"attributes"` are
   options of the public `temporal=` argument for `model="fill"`. No internal switch is used.

A method that raises is recorded as `failed` with the error type and message and gets no
scores. It ranks last (section 7). Nothing is tuned per table: every option not named here is
the engine's default.

The two methods run only when they are named with the runner's `--methods` option. Without
it the runner runs the three methods of version 1, exactly as before.

### 1.1 The attributes: how methods 4 and 5 differ from method 2, and why

Method 2 (`panel`) is called without the attributes and its output has none (attribute
coverage 0 on the five tables with attributes in the recorded baseline). Method 2 is not
changed: its recorded lines must stay reproducible. Methods 4 and 5 are called with the
attributes. The reasons, fixed before any number of the fill exists:

- The design of ADR-0030 is a grid filled from a model of whole rows. The entity's
  attributes are part of what the fill is conditioned on, and part of the table it returns.
  A call that withholds them does not measure the model that was designed.
- Rule 10.3 of ADR-0030 was fixed before any run with row 2 (attribute coverage 100% on
  every table with attributes) and row 6 (`row_lgbm_all`, attributes included, against the
  table model). Both presuppose a fill that returns the attributes.
- Method 1 (`table`), which the fill is also compared with, keeps every column.

What follows for the measures, stated in advance:

- Every version-1 measure except `row_lgbm_all` and `attribute_coverage`, and every
  version-2 measure, is computed on the period and the measures only, for every method.
  These are on the same columns for the fill and for method 2. The fill may gain on them from an input that method 2's call does not have.
  That is a difference between the two calls, not between what is measured, and it is part
  of what is compared: each model called as it is meant to be called for a whole table.
- `row_lgbm_all` is computed on every column the output shares with the source. For
  methods 1, 4 and 5 that includes the attributes; for method 2 it does not. A verdict on
  `row_lgbm_all` between the fill and method 2 is therefore not on like columns. It is
  reported and marked so, and decides nothing. Rule 10.3 reads `row_lgbm_all` against the
  table model only.
- `attribute_coverage` is reported for every method.
- The attributes are passed as declared attributes, so the fill draws one value per entity.
  The attributes are constant within every entity of the seven pooled development tables,
  with one exception found by a check of the tables alone (no fit, no method): on
  `fdic-banks`, `STALP` takes more than one value in 8 of 1,621 pooled entities. For those
  entities the fill returns one value where the source has two. No call is changed for it.
- No form of the fill without the attributes is a method of this addendum. If one is ever
  run, it is a labelled diagnostic, it enters no verdict and no row of rule 10.3, and it
  does not replace methods 4 and 5.

## 2. The tables (ADR-0030, section 10.1, fixed 2026-11-28 before any run)

- **Tuning:** `ebrp-library` (few entities) and `ny-nursing` (weekly, three rules, zero runs,
  an entity-constant column), with the fabricated panels of ADR-0030. The variant is chosen
  there.
- **Judgment:** `co-retail`, `ct-prison`, `eurostat-nights`, `fdic-banks`, `tx-beverage`.
- **Sealed:** the three sealed panels. Someone else opens them once, at the release gate. They
  are not part of any run this addendum describes.

## 3. The tuning run, and what it may decide

The tuning run is made on `ebrp-library` and `ny-nursing` only, with seeds 0, 1 and 2 and the
methods `table`, `panel`, `suggestion`, `fill` and `fill_nolag`.

It decides one thing: the variant (ADR-0030, section 10.2). `fill_nolag` is compared with
`fill`, paired over the seeds with section 7, on the excess of `window`. **The variant without
the lag is chosen only if its `window` excess is not worse than the variant with the lag on
either table. Otherwise the variant with the lag is chosen.** Nothing else is tuned on these
two tables beyond making the implementation work. Each change made after looking at them is
listed in the record of the judgment run.

The tuning run may be repeated after a change to the code. Every tuning run is kept in the
record with its engine hash and its code hashes. The variant is read from the last one: the
tuning run made on the code that goes to the judgment run.

The run also reports, for the record, the paired verdicts of section 7 for `fill` against
`panel` and for `fill_nolag` against `panel`, on every version-1 and version-2 measure. These
verdicts decide nothing.

## 4. The judgment run

The judgment tables are run once, on the final code, when the integrator gives the word, with
the chosen variant and the three methods of version 1. The final code is the fill on an
engine that carries the corrections of the 0.3.1 release. No method of the grid-then-fill
model is run on a judgment table before that. A rerun after a bug fix is stated with the bug.
The rule by which the fill becomes the default (ADR-0030, section 10.3, and sections 11 and 13
of `PROTOCOL-v2.md`) is read on the judgment run together with the tuning run, and every
majority it asks for must also hold on the five judgment tables alone.

## 5. The engine and the code of a run

- Every run names its engine by its source hash. The engine is a copy of a commit's source
  (`git archive <commit> src`), imported first through `PYTHONPATH`. Every result line records
  `engine_src_hash`, `engine_path` and `engine_source` (the commit), as section 10 of
  `PROTOCOL-v2.md` states.
- All methods of a comparison run under one engine and one set of code hashes (the files of
  `HASHED`, this addendum included). The three methods of version 1 are therefore run again
  beside the fill, on the same engine, and are not taken from an earlier file. **Every verdict
  of the fill is read against the methods run beside it.**
- **The check.** The version-1 scores of the rerun baseline methods (`table`, `panel`,
  `suggestion`) and of the reference lines are compared with the recorded baseline,
  `results-panelbench-0.2.jsonl`, with the same entries left out as in section 10 of
  `PROTOCOL-v2.md` (`compare_v1.py`). Their version-2 values are compared with
  `results-panelbench-0.2-v2.jsonl`. The count of values compared and every difference are
  stated in the record.
- **On an engine whose released models are meant to be unchanged** (every tuning run made
  before the corrections of 0.3.1 are under the fill): the check must hold with no
  difference. If it fails, no verdict of the fill is read from the run until the integrator
  has ruled on the difference.
- **On an engine that carries the corrections of 0.3.1** (the judgment run, and the tuning
  run made on the same code): the released models are changed on purpose, so differences from
  the recorded baseline are expected. They are tabulated by table, method and measure. The
  reference lines must still be equal. Verdicts are read against the methods run beside the
  fill. Any row of rule 10.3 that would read differently against the recorded 0.2 baseline
  than against the methods run beside the fill is stated beside it, with both readings.

## 6. Decisions at the freeze (2026-11-28)

- **Attributes.** Methods 4 and 5 are defined with the table's attributes named in the
  `temporal` option (section 1.1). The draft's call without them is dropped: with it,
  attribute coverage is 0 and row 2 of rule 10.3 cannot hold. Method 2 is unchanged. The
  alternative of two forms as four named methods was considered and not taken: the form
  without the attributes is not a candidate for the default, and the measures on which the
  two calls are not alike are named in section 1.1.
- **Declared, not found.** The attributes are passed as declared attributes rather than
  added to `value_cols` for the fill to find the entity-constant columns itself. One call for
  every table; the benchmark's own table definitions name the attributes. The one known
  consequence (`fdic-banks`, `STALP`) is in section 1.1.
- **The comparison on changed code** (section 5): added at the freeze, because the judgment
  run is made after the corrections of 0.3.1 and the recorded baseline was made before them.
- **The variant is read from the last tuning run** (section 3): added at the freeze.
- **The name.** `PROTOCOL-v2-ADDENDUM-FILL.md`, as `HASHED` in `bench_run.py` already has it.
