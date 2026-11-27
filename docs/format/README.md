# The `.dfp` fingerprint format

**Format version:** 0.4.0, written by `ectype._version.FORMAT_VERSION`. Semantic
versioning applies independently of the package version. Readers refuse any other **major**
versions. A file from a **newer minor** version of the same major loads: fields this reader
does not know are dropped, and a `UserWarning` lists them. In a file of the reader's own (or
an older) minor version, unknown fields are an error. Changes per version are recorded in the
ADRs (0.2.0: [ADR-0004](../adr/0004-format-0.2.md); 0.3.0:
[ADR-0005](../adr/0005-structural-transforms.md); 0.4.0:
[ADR-0009](../adr/0009-orderings-by-dependence.md) for `model.orderings` and signed
differences, [ADR-0010](../adr/0010-pseudonymised-categoricals.md) for the `pseudonym` role,
[ADR-0011](../adr/0011-functional-columns.md) for the expression functions `quarter`, `weekday`,
`week`, `fiscal_year`, `lookup` and `step`, [ADR-0012](../adr/0012-weekly-calendars.md) for
`model.calendars`, [ADR-0013](../adr/0013-entity-groups.md) for `model.entities`,
`model.references` and the `reference` role,
[ADR-0014](../adr/0014-sums-and-shares.md) for `model.sums`).

## Container

A `.dfp` is a deterministic ZIP archive. Every member has a fixed timestamp, members are sorted,
and DEFLATE compression is used.

```text
manifest.json              canonical manifest (see manifest.schema.json)
arrays/<name>-<hash>.npy   NumPy arrays, numeric or fixed-width unicode only; object dtype is forbidden
targets/calibration.json   calibration targets (TargetSet)
targets/sealed.json        sealed targets (TargetSet), committed by manifest.targets.seal_hash
diagnostics/<name>.json    optional diagnostics (e.g. joint.json: which joint model was fitted and why)
checksums.sha256           "<sha256-hex>  <path>" for every other member
```

Every JSON member is canonical: sorted keys, compact separators, UTF-8, no NaN or Infinity.

Array file names are the sanitised logical name (characters outside `[A-Za-z0-9._-]` become
`_`, capped at 96 characters) followed by `-` and the first 12 hex digits of the SHA-256 of the
*original* name, so distinct names never share a file. Readers treat the paths as opaque: the
manifest's references are authoritative. Only arrays the manifest references are written, and
an archive holding an array the manifest does not reference is rejected.

The two target files have fixed paths: `targets.calibration_ref` must be
`targets/calibration.json` and `targets.sealed_ref` must be `targets/sealed.json`. Each file's
`kind` must match (`calibration` and `sealed`).

## Loading procedure (fail closed)

1. Open the archive. Reject absolute paths, `..`, backslashes, drive letters, nested
   directories, duplicate members, unexpected names and oversized members.
2. Decompress every member as a stream under hard limits, whatever sizes the archive
   declares: 1 GiB per member, 2 GiB in total, and a compression ratio of at most 250:1 for
   members over 8 MiB. A member that inflates past its declared size, or any ZIP/DEFLATE error,
   is an integrity error.
3. Require `manifest.json` and `checksums.sha256`. The checksum list must name exactly the
   other members, and every SHA-256 must match.
4. Parse the manifest and check `fingerprint_version` (same major version only), then validate
   it against the schema (permissively for a newer minor version, see above).
5. Require the fixed target paths, resolve every `ModelSpec.arrays` reference and both target
   references, and check each target file's `kind`.
6. Verify `sha256(targets/sealed.json) == manifest.targets.seal_hash`.
7. Reject arrays the manifest does not reference. For each referenced array, read the `.npy`
   header first and require `prod(shape) * itemsize` to equal the payload length (and no
   object dtype) before loading it with `allow_pickle=False`.

**Integrity, not authenticity.** The checksums and the seal hash detect accidental corruption
and partial edits. They are plain SHA-256 values that anyone can recompute, so they do not
prove who wrote a file or that it was not deliberately altered. Load fingerprints only from
sources you trust, or verify them out of band (for example, a signature over the whole `.dfp`
or a content hash recorded elsewhere).

The loader never imports or executes anything from the archive. Model `kind` strings resolve
only through the engine's registries. Expressions use a closed grammar that compiles to
vectorised operations.

## Manifest overview

| Section | Contents |
| --- | --- |
| `dataset` | Name, source row and column counts, grain. |
| `columns` | One `ColumnSchema` per source column: logical type, role (`feature`, `identifier`, `pseudonym`, `reference`, `constant`, `derived`, `excluded`), physical dtype, nullability, precision, policy-clipped support and inference confidence. |
| `disclosure_policy` | The policy the fingerprint was fitted under. It is part of the fingerprint's identity. |
| `disclosure_diagnostics` | Smallest stored support, pooled categories and warnings. |
| `model` | Marginals, encodings, joint model, missingness, identifiers, constants, derived columns, structural transforms (`transforms`, see below), orderings enforced without a transform (`orderings`, see below), the weekly patterns of date columns (`calendars`, see below), column order and generation order. Each model is a `ModelSpec` (`kind`, `params`, `arrays`). Format 0.4.0 also has the entity groups (`entities`, see below) and the surrogate-key specs of reference columns (`references`, see below). |
| `constraints` | `confirmed` (binding) and `suggested` (inferred, with evidence; never binding until confirmed). |
| `targets` | References and counts for calibration and sealed targets, the seal hash, sealed families and the partition seed. |
| `provenance` | Engine and dependency versions, fit configuration and its hash, fit seed, lineage (calibrate, mutate, merge). |
| `generation` | Default seed, chunk size and rejection budget. |
| `temporal`, `population`, `relational` | Sections for later stages; each carries a `kind` when present. |

The machine-readable schema is [`manifest.schema.json`](manifest.schema.json). Running
`ectype schema` regenerates it.

**The joint model.** `model.joint` is a `kind` plus parameters and array references, like
every model, and a reader dispatches on the kind. The profiler writes `chain_copula` unless
another model is asked for ([ADR-0015](../adr/0015-defaults-and-dirty-data.md)), so a reader
that only knows some kinds must fail closed on the others. This changes no schema: format 0.4.0 already allowed every kind. A chain
copula's `params` also record how its fit was limited (`work_budget`, `tree_work`,
`screen_work`, `unlimited_work`, `max_predictors`, `limited_columns`, `fit_rows`,
`source_rows`); they are a record and are not needed to generate. The same record, with the
reason the model was chosen, is in `diagnostics/joint.json`, and `provenance.config` carries
the fit's `joint`, `effort` and `joint_options`.

**Notes about dirty rows.** When a relationship that computes a column (a function, a sum, an
entity attribute, an ordering modeled with its out-of-order rows) holds on all but a few
source rows, the column's `notes` say what share of the rows break it, which tolerance let it
stand (`stray rows`, `isolated dirty rows`) and whether generation reproduces them; the
feature's entry in `manifest.diagnostics` carries the same verdict as `tolerance`
(`exact`, `stray`, `isolated`; `systematic` or `too_many` for a refusal). The share is
coarsened by the policy. ADR-0015 has the rule.

## Structural transforms (0.3.0)

`model.transforms` lists `TransformSpec {kind, target, inputs, params}` entries in topological
order: inputs come before the targets computed from them, a column is the target of at most
one transform, and there are no cycles. Two kinds exist:

| Kind | Meaning | `params` |
| --- | --- | --- |
| `difference` | `target = inputs[0] + sign * delta`, with `delta >= 0` unless `signed` is `true` (0.4.0: the source has a few out-of-order rows and the latent keeps their sign, so no ordering is guaranteed). The latent `delta` is modeled in place of the target: `model.marginals`, `model.encodings`, `model.missingness` and the joint model refer to it by `params.latent` (`__delta__<target>`), and the target has no marginal. | `latent`, `sign` (`1` or `-1`), `unit` (`num`, `d` for dates, `us` for timestamps: the epoch units below), `latent_type` (`continuous` or `discrete`); optional `decimals`, `strict`, `source`, `constraint`, `signed`. |
| `identity` | `target = inputs[0] op inputs[1]`, derived and rounded to `decimals`. Not modeled. | `op` (`+`, `-` or `*`); optional `decimals`, `source`, `constraint`. |

- **Latents are hidden.** They are not source columns: `columns` does not list them, their
  schema is rebuilt from the parameters (a `Float64` feature whose support starts at 0, or is
  unbounded below when `signed`), they
  never appear in generated output, and expressions cannot reference them. Targets stay in
  `columns` with their original schema, and targets are measured on them.
- **The parameters of each kind are closed.** A reader refuses to compile a transform with an
  unknown kind, a missing or unknown parameter, the wrong arity, unknown or incompatible
  columns or a cycle. It never generates something the writer did not mean.
- **Version rule.** A manifest that declares a version below 0.3.0 must not contain
  transforms, and such a file is rejected. 0.2.0 files load with `transforms` empty.

At generation the inverse transforms run right after decoding, before repairs, constants,
derived columns and constraint checks. Every hard constraint is still checked on every row.

## Orderings without a transform (0.4.0)

`model.orderings` lists `OrderingSpec {target, lower, upper, method, strict, source,
constraints}` entries: `target` is at least every column in `lower` and at most every column in
`upper` (`strict` excludes ties). Unlike the target of a transform, the target of an ordering is
a modeled feature with its own marginal, encoding and slot in the joint model. It is used for an
ordering whose gap depends on its base, which a `difference` would distort (see
[ADR-0009](../adr/0009-orderings-by-dependence.md)).

- **Enforcement.** Orderings run in one pass with the transforms right after decoding, each
  after whatever produces its bounds. A row that breaks one gets a new target value from the
  target's marginal truncated at the bound. With `method: "reflect"`, the only method, the new
  probability level is the old one reflected about the level of the bound (compressed when
  there is less room beyond the bound than before it), so the map is deterministic and leaves
  rows that satisfy the ordering alone.
- **`source` and `constraints` are informational**: where the ordering came from and the ids
  of the confirmed constraints or suggestions that state it.
- **Closed.** A reader refuses to compile an ordering with an unknown method, no bound, an
  unknown column, columns of different value domains, a target that a transform computes or
  that has a second ordering, or a cycle with the transforms.
- **Version rule.** A manifest that declares a version below 0.4.0 must contain neither
  orderings nor a `signed` difference. 0.3.0 files load with `orderings` empty. A 0.3 reader
  drops `orderings` from a 0.4 file with a warning and generates without them, and refuses to
  compile a `signed` difference.

## Calendars (0.4.0)

`model.calendars` lists `CalendarSpec {column, period, unit, method, profile, kernel, anchors,
base}` entries, in the order they run: the weekly pattern of a date column, restored on the
generated rows ([ADR-0012](../adr/0012-weekly-calendars.md)). The column's marginal, its
transform or ordering and the joint model are what they would be without the entry.

- **Slots.** The slot of a value is its day number modulo `period` (7). The day number is the
  value itself for `unit: "d"` (days since 1970-01-01, a Thursday) and `unit: "num"` (a
  whole-number column), and the whole UTC day for `unit: "us"` (epoch microseconds).
- **The move.** After the transforms and orderings, before repairs, constants and derived
  columns, a row in slot `j` draws its new slot from row `j` of `kernel` (7 rows of 7
  probabilities) and moves there by the shortest shift of whole days, at most 3
  (`method: "transport"`, the only method). `profile` holds the 7 slot shares the kernel aims
  at. `kernel` and `profile` are both present or both empty.
- **Anchors.** `anchors` are the columns the value is tied to. Specs run in the listed order,
  an anchor before the columns tied to it. A value that equals an anchor before any move takes
  the anchor's new value; a value before (after) an anchor stays strictly before (after) it,
  and takes the nearest allowed day when the drawn one is on the wrong side. `base`, one of
  the anchors or null, is the column the value was computed from: the value first moves by as
  much as that column did. A spec without a kernel only follows its anchors.
- **Random numbers.** One uniform number per row and spec, in the order of the specs, from
  the chunk's `decode` stream (`rng.stream(seed, "chunk", i, "decode")`).
- **What is stored.** `profile` is the share of source rows per slot: a slot held by fewer
  than `min_category_support` rows is stored as 0, the others are coarsened. `kernel` is
  computed from the profile and from rows drawn from the fitted model.
- **Closed.** A reader refuses to compile a calendar with an unknown method, a period other
  than 7, a column that is unknown, listed twice or not generated by decoding, a unit that
  does not match the column, a kernel on a column whose values are not whole days, a
  malformed profile or kernel, or an anchor that is unknown, of another value domain or
  listed later.
- **Version rule.** A manifest that declares a version below 0.4.0 must not contain
  calendars. Files without the field load with `calendars` empty. A 0.3 reader drops
  `calendars` from a 0.4 file with a warning and generates the dates as they are before the
  move: smooth over the week.

## Sums (0.4.0)

`model.sums` lists `SumSpec {total | constant, parts, signs, mode, latents, decimals, rounding,
tolerance, zero_as_null, fallback, source, constraint}` entries, in the order they run: a total
and the parts that add up to it, one side of which is computed on the generated rows
([ADR-0014](../adr/0014-sums-and-shares.md)). Exactly one of `total` (a column) and `constant`
(a number: percentages that add up to 100) is given.

| `mode` | What is computed | What is modeled |
| --- | --- | --- |
| `split` | Every part, from the total and a composition: `part = total * share`, the shares of a row scaled to add up to 1. | The total (unless another sum computes it) and, in place of each part, its share: a hidden column named in `latents` (`__share__<part>`) with a marginal, an encoding and a slot in the joint model. One part has no share (it is a copy of the total); of two parts only the first has one, and the second is the remainder; of more, every part has one. The parts have no marginal. |
| `scale` | Every part, in place: its decoded value is its weight, and the weights of a row are scaled to add up to 1. | The total and the parts themselves. `latents` is empty. |
| `sum` | The total: `sum(signs[i] * parts[i])` (`signs` empty: all `+1`), rounded to `decimals`. | The parts. The total has no marginal. |

- **Allocation.** With `rounding: "exact"` and `decimals` set, a `split` or `scale` allocates
  the total in units of `10 ** -decimals` by the largest-remainder rule: every part gets the
  whole units of `total * weight`, and the units left go to the largest fractional parts (ties
  to the earlier part). The parts add up to the total exactly, and a weight of zero gets
  nothing. With `decimals` null the parts are `total * weight`. With
  `rounding: "independent"` each part is `total * weight` rounded to its own column's
  precision, and the sum holds within `tolerance`.
- **`fallback`** holds one non-negative weight per part (the mean share of the part in the
  source): the weights of a row whose own weights are all zero, and the share of the total a
  missing part keeps.
- **Negative totals.** The total of a `split` or `scale` that is below zero is raised to zero
  (and written back) before it is allocated, unless a `sum` computes it: such a total is what
  its parts add up to, and is allocated with its sign.
- **Nulls.** A null total gives null parts. A part whose share (for `scale`: whose decoded
  value) is null is null; it keeps its `fallback` share of the total, and the other parts add
  up to the rest. The total of a `sum` is null when one of its parts is.
- **`zero_as_null`** lists the columns of the sum in which an empty cell stands for zero: a
  null input counts as 0, and a computed 0 is written as null.
- **Order.** Sums run after the transforms, the orderings and the calendars, a sum after the
  sums that compute its inputs, and before repairs, constants and derived columns. A column
  that a sum computes or scales is not the target of an ordering or a calendar and not the
  input of a transform; the total of a `split` or `scale` can be both.
- **`tolerance`** is the largest `abs(total - sum)` that counts as holding when a table is
  checked against the sum (`validate`, check `sums`). `source` (`detected` or `confirmed`) and
  `constraint` are informational.
- **What is stored.** Column names, the fields above, and `fallback`, coarsened to the
  policy's significant digits. The shares are modeled by the marginal models every numeric
  column gets, under the same policy.
- **Closed.** A reader refuses to compile a sum with an unknown mode or rounding, both or
  neither of `total` and `constant`, a wrong number of shares, signs other than `1` and `-1`,
  subtracted parts in a `split` or `scale`, unknown or non-numeric columns, a column computed
  more than once (by two sums, or by a sum and a transform, a derived column, an identifier or
  a constant), a share without a marginal, a computed column with one, or a cycle.
- **Version rule.** A manifest that declares a version below 0.4.0 must not contain sums.
  Files without the field load with `sums` empty. A 0.3 reader drops `sums` from a 0.4 file
  with a warning; it cannot then generate a file with a `split` (the shares have no column
  schema), and generates the parts of a `scale` unscaled and the total of a `sum` as nulls.

## Pseudonymised categoricals (0.4.0)

A column with `role: "pseudonym"` is a categorical whose labels are stand-in tokens.

- **Same model, different labels.** The column has `logical_type: "categorical"`, a
  `categorical` marginal (`labels`, `probs`), an encoding and a place in the joint model, like
  any categorical. Its stored labels, and every label of it in targets and diagnostics, are
  tokens assigned at fit time; the pooled `__other__` bucket, blank values and nulls are kept
  as they are. A reader generates the stored labels and needs nothing else.
- **No source label is in the file**, and no map from source values to tokens exists anywhere.
  Tokens are numbered or filled at random and are never a value of the source column; they are
  not derived from the value they replace. `diagnostics/pseudonymised_columns.json` records
  each column's `token_style`: `indexed` (`<column>_<tag>_<number>`), `email`
  (`<column>_<tag>_<number>@example.com`) or `shape` (random digits and letters in one of the
  column's common value shapes, for example `(999) 999-9999`). The `<tag>` differs per
  fingerprint and column: equal tokens in two fingerprints would mean nothing, so they are
  made not to occur.
- **`physical_dtype`.** An `Enum` source column is recorded as `String` (an `Enum` dtype lists
  the source labels). Integer columns keep their dtype and get integer tokens.
- **Comparing.** Targets of the column are keyed by tokens, so they match synthetic rows of the
  same fingerprint and nothing else. Against real rows, or between two fingerprints, readers
  compare `univariate.frequencies` as sorted level-frequency profiles and skip
  `bivariate.contingency`; scalar targets do not use labels.
- **Version rule.** A manifest that declares a version below 0.4.0 must not use the role, and
  such a file is rejected. A reader that only knows 0.3 rejects a file that uses it (an unknown
  role), and loads any other 0.4.0 file as a newer minor version (see the orderings
  above for what it then does with those).

## Entity groups (0.4.0)

`model.entities` lists `EntitySpec {key, keys, attributes, anchor, method, source}` entries in
the order they run ([ADR-0013](../adr/0013-entity-groups.md)). A group says that each value of
the `key` column has one value of each attribute column.

- **A step after decoding.** The key, the attributes and the anchor are ordinary modeled
  columns: each has its marginal, its encoding and its slot in the joint model. A reader
  decodes them as usual, runs the transforms, orderings, calendars and sums, and then runs
  each group on the decoded rows, before derived columns and constraints. (A column of a sum
  is never the key, an attribute or the anchor of a group written by this engine, so the two
  steps do not touch the same column.) Each group:
  1. *Anchor.* When the group has an `anchor`, a row whose key has an entry for another anchor
     value than the row holds gets a new key: one of the keys whose entry is the row's anchor
     value, with the probabilities of the key's marginal; the pooled key `__other__` when no
     key has that value and the key's marginal has that level. A row whose key is pooled or
     without an entry for the anchor is left alone. The anchor itself is changed only where
     it says nothing: a row whose anchor is empty while its key has a value for it (and no
     key has an empty anchor) takes that value, and a row whose key is empty takes the
     anchor's `missing_value`, or an empty cell, when `missing_state` says so. One uniform
     number per row is drawn from the chunk's decode stream. A group may have an anchor and
     no attributes.
  2. *Lookup.* For every attribute, a row whose key has an entry takes the entry: the value,
     or an empty cell. A row whose key is empty takes `missing_value` or an empty cell when
     `missing_state` says so.
  3. *Rest.* A row without an entry keeps the decoded value when it is one of `rest_levels`
     (or an empty cell while `rest_null > 0`). Otherwise the value is drawn from
     `rest_levels` with `rest_probs` (and an empty cell with `rest_null`), with one uniform
     number per row from the same stream. An attribute without `rest_levels` always keeps the
     decoded value.

  Uniform numbers are drawn per group in the listed order: first the anchor's (when there is
  one), then one array per attribute that has `rest_levels`, in attribute order, whether or
  not a row needs them.
- **The table.** `keys` is a text array of key labels (the labelling of category values: an
  integral number as `"12"`, a boolean as `"True"` / `"False"`). An `EntityAttribute
  {column, values, state, missing_state, missing_value, rest_levels, rest_probs, rest_null}`
  names two arrays aligned with `keys`: `state` (int8: `1` the attribute is `values[i]`, `2`
  it is empty, `0` no entry) and `values` (text; a value is converted to the dtype of the
  decoded column). An `EntityAnchor {column, values, state, missing_state, missing_value}`
  has the same for the anchor column.
- **Order.** The key of a group is a decoded column; it may be an attribute of an earlier
  group (a chain such as ZIP code, city, state), and only a key that no earlier group looks
  up may have an anchor.
- **What is stored.** Every entry `(key, value)` stands for at least `min_category_support`
  source rows that hold exactly that pair, and so do the entries of one key together. The
  labels of a `pseudonym` column in a table are its stand-in tokens.
- **Closed.** `method` is `"lookup"`. A reader refuses to compile a group with an unknown
  method, a key, attribute or anchor that is not a decoded column, an attribute that two
  groups look up, an anchor that another group looks up, or arrays whose lengths do not match
  `keys`.
- **Version rule.** A manifest that declares a version below 0.4.0 must not contain entity
  groups. Files without the field load with `entities` empty. A 0.3 reader drops the field
  from a 0.4 file with a warning and generates every column as decoded: attributes are then
  independent of their key.

## Reference keys (0.4.0)

A column with `role: "reference"` is a repeating key that is regenerated
([ADR-0013](../adr/0013-entity-groups.md)).

- **Modeled by group sizes.** The column has `logical_type: "discrete"`, and its marginal,
  encoding, missingness indicator, slot in the joint model and targets describe the *group
  size* of a row: the number of source rows that hold the same key (missing where the cell
  is empty). No key value is in the file. `physical_dtype` is the dtype the generated keys
  have (`String` for an `Enum` or `Categorical` source, whose dtype would list the keys).
- **Generation.** Decoding gives a group size (or an empty cell) per row. Once the rows of a
  chunk are accepted, the rows that drew size `s`, taken in a random order, are cut into
  groups of `s` (one group per size is smaller when the rows do not divide), and group `g` of
  the chunk gets the number `offset + p(g) + 1`: `offset` is the number of rows emitted before
  the chunk and `p` a random permutation of the chunk's row positions. The stream is
  `(seed, "chunk", i, "reference", column)`.
- **`model.references[column]`** is a `ModelSpec` that says how a number becomes a key:
  `surrogate_sequence` with `params.start` (an integer above every key of the source): the
  key is `start + number`, cast to `physical_dtype`; or `surrogate_token` with `params.prefix`:
  the key is the prefix followed by the number, zero-padded to six digits. Kinds and
  parameters are closed.
- **Comparing.** Targets are on group sizes. A reader that measures a table against them
  first replaces the keys of each reference column by the number of rows that share them.
- **Not an input.** A derived column or a constraint cannot reference such a column.
- **Version rule.** A manifest that declares a version below 0.4.0 must use neither the role
  nor `model.references`, and a column with the role must have an entry there. A reader that
  only knows 0.3 rejects a file with such a column (an unknown role).

## Expression functions (0.4.0)

Derived columns (`model.derived`) and constraints are expressions of a closed grammar. Format
0.4.0 adds six functions to it ([ADR-0011](../adr/0011-functional-columns.md)):

| Function | Value |
| --- | --- |
| `quarter(d)`, `weekday(d)`, `week(d)` | Calendar parts of a date or datetime, next to `year`, `month` and `day`: 1 to 4; the ISO weekday, Monday = 1 to Sunday = 7; the ISO week number. In the column's own time zone. |
| `fiscal_year(d, m)` | The fiscal year that starts in month `m` (an integer literal 1 to 12), named by the calendar year in which it ends: `year(d) + 1` from month `m` on, `year(d)` before. |
| `lookup(x, k1, v1, ..., kn, vn [, default])` | `vi` where `x == ki`; otherwise `default`, or null without one. |
| `step(x, v0, c1, v1, ..., cn, vn)` | A step function of a numeric `x`: `v0` below `c1`, `vi` from `ci` (included) up to the next cut point, `vn` from `cn` on. |

- **Tables are literals.** Every argument of `lookup` and `step` after the first is a literal:
  distinct keys of one kind (numbers, or strings for a string or categorical `x`), strictly
  increasing numeric cut points, values of one kind (numbers, strings or booleans; `null` is
  allowed). Both give null for a null `x`.
- **What the profiler writes with them.** A feature column that is a pure function of one other
  column (a weekday name, a fiscal year, a band) is recorded in `model.derived` and has no
  marginal, encoding or slot in the joint model. Unlike a user-declared derived column it keeps
  the role `feature` (or `pseudonym`), so targets are stored for it. Every entry of a stored
  table stands for at least `min_category_support` source rows; the table of a `pseudonym`
  column holds tokens only.
- **Closed.** An expression that uses a function the reader does not know, or a malformed table,
  fails when it is parsed. The manifest schema has no field for any of this: expressions are
  strings. A reader that only knows 0.3 refuses to compile a file whose expressions use these
  functions (`unknown function`).

## Value conventions

The engine models every column in a numeric value domain:

- **Numerics:** float64.
- **Booleans and categoricals (pseudonyms included):** integer codes, with the pooled `__other__` bucket last. A
  float NaN in a categorical column is a missing value, never a category. A string-coded
  boolean records its source spellings in `ColumnSchema.bool_labels` as
  `[false_label, true_label]` (for example `["N", "Y"]`); generated values decode to exactly
  those strings. Without it, decoding yields `pl.Boolean` (0/1 for integer-coded flags), and
  labels are read case-insensitively (`Y`, `yes`, `T`, `true`, `1` are true).
- **Integers:** decoded values outside the target dtype's range saturate at its bounds.
- **Datetimes:** epoch values (days for dates, microseconds otherwise). A `difference`
  transform between datetimes works in these units and converts its target back with the
  target's own schema (dtype, time zone, string format).

`ectype.io.values` is the single mapping to and from source dtypes.

## Content identity

`Fingerprint.content_hash()` hashes the canonical manifest (excluding
`provenance.created_at`), every array (dtype, shape and bytes) and both target sets. Generation
manifests record this hash.
