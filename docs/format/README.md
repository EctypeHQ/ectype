# The `.dfp` fingerprint format

**Format version:** 0.5.0, written by `ectype._version.FORMAT_VERSION`. Semantic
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
[ADR-0014](../adr/0014-sums-and-shares.md) for `model.sums`; 0.5.0:
[ADR-0017](../adr/0017-coordinate-pairs.md) for `model.coordinates`,
[ADR-0018](../adr/0018-time-of-day.md) for `model.intraday`,
[ADR-0019](../adr/0019-identifier-and-stand-in-shapes.md) for `model.stand_ins` and the
`formats` and `email` parameters of `string_token`,
[ADR-0021](../adr/0021-near-copies.md) for the `copy` transform,
[ADR-0022](../adr/0022-single-column-realism.md) for `model.date_numbers` and the written form
of numbers kept as text, [ADR-0023](../adr/0023-joint-realism.md) for the sum mode `ratio`,
[ADR-0025](../adr/0025-scenarios-keep-structure.md) for merged fingerprints that keep
structure, [ADR-0026](../adr/0026-panel-robustness.md) for panel section format 2,
[ADR-0028](../adr/0028-required-features.md) for `requires`). What an
engine that knows only format 0.4 does with each addition of 0.5.0 is in
[Reading 0.5.0 files with an older engine](#reading-050-files-with-an-older-engine).

## Required features (0.5.0)

`requires` is a top-level list of feature names, sorted: the features in the file that a reader
must understand to generate correctly ([ADR-0028](../adr/0028-required-features.md)). The writer
computes it from the content whenever the manifest is serialised, and writes it only when it is
not empty. A manifest that declares a version below 0.5.0 may not have it.

| Name | Present when |
| --- | --- |
| `coordinates` | `model.coordinates` is not empty |
| `stand_in_tokens` | a pool in `model.stand_ins` stores its tokens in an array (style `shape`) |
| `date_numbers` | `model.date_numbers` is not empty |
| `copy_transform` | a transform of kind `copy` |
| `ratio_sum` | a sum of mode `ratio` |
| `structured_mixture` | the joint kind `mixture_of_structured_fingerprints` |
| `panel_format_2` | a `panel` temporal section of format 2 |

- **Reading.** After the checksums and before the manifest is validated, a reader refuses a
  file whose `requires` names a feature it does not know, with `UnsupportedFeatureError` (a
  `VersionError`): the features, the engine and format version that wrote the file, and "read
  it with that version or later". No unknown-field warning or integrity error comes first.
  `requires` that is not a list of strings is an integrity error. `ectype inspect` on such a
  file prints the name, the versions and the features it requires, and exits with code 3.
- **Arrays of a dropped field.** When a reader drops an unknown field of a newer minor version,
  an array that only that field referred to (in the manifest as written) is skipped with a
  warning, not an integrity error. An array nothing refers to is still an integrity error.
- **The rule for every later format.** A feature that a reader without it would get wrong
  (wrong values, or a failure that does not say why) gets a name in `requires` in the release
  that adds it. A feature whose absence only takes something away is not named and follows the
  minor-version rule. `tests/unit/test_required_features.py` holds the decision for every
  version gate from 0.5 on.
- **Engines before 0.2** do not know the field: they drop it with one more unknown-field
  warning and otherwise behave as described in
  [Reading 0.5.0 files with an older engine](#reading-050-files-with-an-older-engine).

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

A target's `params` hold `n` (the rows its reference was measured on), `sample_size`,
`n_boot`, `noise_floor` and `arity`. From 0.3.2 a target whose value is computed from
magnitudes (`univariate.mean_std`, `univariate.wasserstein`, `bivariate.pearson`,
`bivariate.correlation_ratio`) may also hold `rank_only`: its reference was measured with that
many of the most extreme values on each side of a numeric column counted at the next value
([ADR-0031](../adr/0031-remainders-below-the-minimum.md)). A reader validating `N` rows
against it brings the `round(rank_only * N / n)` most extreme values on each side in the same
way. A target without `rank_only` was measured on the values as they are. Readers before
0.3.2 ignore the key and measure the candidate raw.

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
| `model` | Marginals, encodings, joint model, missingness, identifiers, constants, derived columns, structural transforms (`transforms`, see below), orderings enforced without a transform (`orderings`, see below), the weekly patterns of date columns (`calendars`, see below), column order and generation order. Each model is a `ModelSpec` (`kind`, `params`, `arrays`). Format 0.4.0 also has the entity groups (`entities`, see below) and the surrogate-key specs of reference columns (`references`, see below). Format 0.5.0 adds four optional sections, each written only when it is not empty: the time of day of timestamp columns (`intraday`), coordinate pairs (`coordinates`), fresh stand-ins for the pooled rows of pseudonymised columns (`stand_ins`) and the dates written as whole numbers (`date_numbers`), all below. |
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
one transform, and there are no cycles. Three kinds exist:

| Kind | Meaning | `params` |
| --- | --- | --- |
| `difference` | `target = inputs[0] + sign * delta`, with `delta >= 0` unless `signed` is `true` (0.4.0: the source has a few out-of-order rows and the latent keeps their sign, so no ordering is guaranteed). The latent `delta` is modeled in place of the target: `model.marginals`, `model.encodings`, `model.missingness` and the joint model refer to it by `params.latent` (`__delta__<target>`), and the target has no marginal. | `latent`, `sign` (`1` or `-1`), `unit` (`num`, `d` for dates, `us` for timestamps: the epoch units below), `latent_type` (`continuous` or `discrete`); optional `decimals`, `strict`, `source`, `constraint`, `signed`. |
| `identity` | `target = inputs[0] op inputs[1]`, derived and rounded to `decimals`. Not modeled. | `op` (`+`, `-` or `*`); optional `decimals`, `source`, `constraint`. |
| `copy` | (0.5.0, [ADR-0021](../adr/0021-near-copies.md).) A near-copy: `target = f(inputs[0])` on the rows where the latent is empty, and the latent's value where it is filled. `f` is the input itself, or for numbers `round(inputs[0] * scale, decimals)`. The latent (`params.latent`, `__copy__<target>`) has the target's own schema; it is modeled in place of the target like the latent of a `difference`, and its missingness says on which rows the target differs. | `latent`; optional `scale` (a positive number, numbers only), `decimals` (numbers only), `source`. |

- **Latents are hidden.** They are not source columns: `columns` does not list them, their
  schema is rebuilt from the parameters (a `Float64` feature whose support starts at 0, or is
  unbounded below when `signed`; for a `copy`, the target's schema under the latent's name),
  they
  never appear in generated output, and expressions cannot reference them. Targets stay in
  `columns` with their original schema, and targets are measured on them.
- **The parameters of each kind are closed.** A reader refuses to compile a transform with an
  unknown kind, a missing or unknown parameter, the wrong arity, unknown or incompatible
  columns or a cycle. It never generates something the writer did not mean.
- **Version rule.** A manifest that declares a version below 0.3.0 must not contain
  transforms, and such a file is rejected. 0.2.0 files load with `transforms` empty. A
  manifest that declares a version below 0.5.0 must not contain a `copy` transform. An engine
  that knows only format 0.4 loads a 0.5.0 file with one and refuses to generate from it:
  `fingerprint cannot be compiled: transform for 'kg': unknown kind 'copy' (this engine
  supports ['difference', 'identity'])`.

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
| `ratio` (0.5.0) | The one part: `part = total * ratio`, written on the part's lattice; 0 where the total is 0 ([ADR-0023](../adr/0023-joint-realism.md), replicate weights). Nothing adds up, and `validate` does not check it. | The total and, in place of the part, its ratio to the total: one hidden column named in `latents` (`__ratio__<part>`). |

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
  A manifest that declares a version below 0.5.0 must not contain a sum of mode `ratio`. An
  engine that knows only format 0.4 loads a 0.5.0 file with one and refuses to generate from
  it: `sum 'wt = wt1': unknown mode 'ratio' (this engine supports ['split', 'scale', 'sum'])`.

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
- **The table.** `keys` is a text array of key labels. A label names the value, whatever the
  column's stored form: a boolean is `"True"` / `"False"` (also when the source writes it as
  `0`/`1` or `0.0`/`1.0`), a whole number is `"12"` (also when stored as `12.0` or kept as text
  such as `"   12"`), any other number as a float is written (`"2.5"`), and text is itself.
  The decoded rows are labelled the same way before they are looked up, and a stored value is
  written into a row through the column's own codec. Labels written by an engine before this
  rule (`"0"` / `"1"` for a 0/1 boolean stored as numbers, `"1.0"` for a whole float) are read
  as the values they name ([ADR-0022](../adr/0022-single-column-realism.md), *Addendum*).
  An `EntityAttribute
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
- **Added in 0.5.0, without a new field** ([ADR-0023](../adr/0023-joint-realism.md)). An
  attribute may be a measured number that every row of a key repeats (a share, a rate), for a
  key that is not a `pseudonym` column; its stored value is held by at least
  `min_category_support` rows of that key, like any entry. With the chain copula an anchor
  may have up to 255 values when the group has no attribute of at most 64. Labels are written
  in the canonical form above. An engine that knows only format 0.4 reads all three as they
  are meant: on fabricated tables its generated rows held their key's entry on every row
  (a measured attribute, an anchor of 90 values, keys and anchors of whole numbers stored as
  floats).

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

## Time of day (0.5.0)

`model.intraday` lists `IntradaySpec {column, unit, method, step, levels, slots, bins, profile,
model, anchors, base}` entries in the order they run: the time of day of a timestamp column,
restored on the generated rows right after the calendars
([ADR-0018](../adr/0018-time-of-day.md)). The field is optional and is written only when it is
not empty.

- **The clock.** `unit` is `us` for a timestamp (epoch microseconds, read in UTC days; naive or
  UTC columns only) or `hhmm` for a whole-number column that writes a time as `HHMM` (minutes
  since midnight). A value is read as a day and a time of day; the day is kept.
- **The move.** With `model` and `profile` (both or neither): per weekday slot (`slots` is 1 or
  7), `model` is a quantile grid of the fitted model's time of day and `profile` the source's
  share of rows in each of `bins` equal parts of the day (288, 96, 48 or 24); a row at model
  level `u` moves to the profile's quantile at `u`. `levels` are heaping weights
  (`[level, weight]`: with probability `weight` the time is rounded to a multiple of
  `level`), and every generated time is a multiple of `step` (a `step` of a whole day is a date
  stored as a timestamp, always at midnight). `anchors` and `base` are those of a calendar.
- **Random numbers.** Two uniform numbers per row and spec, from the chunk's decode stream,
  after the calendars' draws.
- **What is stored.** `step` from a fixed list; heaping weights held by at least
  `max(min_category_support, 5)` rows; the shares of fixed, equal parts of the day, a part
  held by fewer than `min_category_support` rows stored as 0; `model` computed from rows drawn
  from the fitted model, never from source rows. Shares and weights are coarsened.
- **Closed.** A reader refuses to compile a spec with an unknown `method` (`transport`) or
  `unit`, a step not on the list, a malformed level, profile or grid, or an anchor that is
  unknown, not a timestamp or processed later.
- **Version rule.** A manifest that declares a version below 0.5.0 must not contain the
  section. An engine that knows only format 0.4 drops it from a 0.5.0 file with a warning
  and generates timestamps as it always did: on a fabricated table, start times on a quarter
  hour fell from 29% of the generated rows (the source's heaping, kept by this section) to
  0.2%, a date stored as a timestamp was at midnight on 4% of the rows instead of all, and 11%
  of the values of an `HHMM` column were not valid times.

## Coordinate pairs (0.5.0)

`model.coordinates` lists `CoordinateSpec {latitude, longitude, latent, kind, method, decimals,
bounds, smoothing, arrays, source}` entries: two columns that are the halves of one location,
modelled as one place ([ADR-0017](../adr/0017-coordinate-pairs.md)). The field is optional
and is written only when it is not empty, so a manifest without a pair is unchanged.

- **What is modeled.** Neither column has a marginal or an encoding. `latent`
  (`__place__<latitude>`) has them instead: a hidden column on `[0, 1)` with a slot in the
  joint model. `kind` is `geographic` (degrees; east-west distances are scaled by the cosine
  of the latitude) or `projected` (any planar pair); `method` is `cells`.
- **The cells.** `arrays` names eight arrays. The tree: `axis` (int8, per node: `0` splits the
  first column, `1` the second, `-1` is a leaf), `cut` (float64; a point goes to the second
  child when its value on the axis is at least the cut), `left` (int32; the first child, the
  second being `left + 1`; a child comes after its parent), `cell` (int32; the cell of a
  leaf). Per cell, numbered `0..k-1` along a depth-first walk that visits the first child
  first: `share` (float64, positive), `mean` (float64, `k x 2`), `sd` (float64, `k x 2`,
  non-negative), `corr` (float64, `|corr| < 1`), `atom_share` (float64, in `[0, 1]`) and
  `atom` (float64, `k x 2`): the share of the cell's points placed exactly on one location,
  and that location (a share of 0: none). `bounds` is the box the cells tile:
  `[lo, hi]` of the first column, then of the second.
- **Decoding.** Right after the joint model is decoded, before the transforms: the cells own
  consecutive intervals of `[0, 1)`, as long as their shares (normalised to add up to 1); a
  row's place picks the cell whose interval holds it, and the point is drawn from the normal
  density with that cell's `mean`, `sd` and `corr`, redrawn up to 16 times while it falls
  outside the cell's box, then clipped to it; with probability `atom_share` the point is the
  cell's `atom` instead. Each coordinate is rounded to its entry of
  `decimals` (`null`: not rounded). A null place gives two nulls. This step draws from the
  decoding stream of the chunk.
- **What is stored.** Column names, the fields above and the arrays: no point of the source,
  other than an `atom`, a location that at least `min_category_support` source rows share
  (a station, a dock). Every cell holds at least `min_category_support` rows and a fifth more, and its density
  describes at least `min_category_support` of them; means are multiples of the policy's
  resolution of the pair; shares and spreads are coarsened to the policy's significant digits.
  `smoothing` and `source` (`detected` or `declared`) are informational.
- **Closed.** A reader refuses to compile a pair with an unknown `method` or `kind`, an unknown
  or non-numeric column, a column in two pairs, a place named otherwise than
  `__place__<latitude>`, a place without a marginal and encoding, a column of a pair that has
  one, or that a transform, ordering, calendar, sum, derived column or entity group also
  produces; and a tree that is not a binary tree whose leaves are the cells.
- **The chain copula** sees the place through about one bin per cell:
  `model.joint.params.column_bins` gives single columns another number of bins than
  `n_bins`, and `first` names the columns generated before all others. Both are written only
  with a coordinate pair.
- **Version rule.** A manifest that declares a version below 0.5.0 must not contain pairs.
  An engine that knows only format 0.4 drops the field from a 0.5.0 file with a warning and
  then refuses to load it with an `IntegrityError` (`archive contains arrays the manifest
  does not reference: ['arrays/coordinates.latitude.atom-....npy', ...]`), because nothing it
  reads refers to the cells' arrays any more. The file is not damaged; read it with 0.2 or
  later.
## Identifier formats and fresh stand-ins (0.5.0)

Two optional additions ([ADR-0019](../adr/0019-identifier-and-stand-in-shapes.md)). Files
without them load and generate as before.

- **`string_token` parameters.** `params.formats` is a list of formats, each with `runs`
  (`{"literal": "CUST-"}` or `{"class": "digit", "length": 6}`; classes `digit`, `upper`,
  `lower`, `hex`, `HEX`, `alnum_upper`, `alnum_lower`, `alnum`, and `syllable`: consonants
  and vowels in turn), a `weight` and a `mode`. A `sequence` writes `start + g` for output
  row `g` in mixed radix over the variable positions (a format whose only variable run is
  digits keeps counting with more digits once its width is used up). A `random` format
  writes position `P_gen(g)` below `limit`, where `P_gen` is a keyed permutation of
  `[0, limit)` drawn from the run's identifier stream, mapped through the keyed permutation
  of the format's space given by `key` (and, for positions beyond 60 bits, `extra_key`). A
  row takes a format by a keyed hash of `g`, in proportion to the weights.
  `params.email` (instead of `formats`) holds `forms` (formats of the local part), `case`
  (`lower`, `upper` or `title`), `domains` and `stand_in_domains` (`{name, weight}`) and an
  optional `pool` (`weight`, `count`, `max_size`, `base`): the address is the local part,
  `@`, and a domain drawn by weight, a pooled row taking a stand-in domain
  `<word>.<base>`. `length` and `pattern` are kept for readers that do not know these
  parameters.
- **`model.stand_ins`** maps a `pseudonym` column to a `ModelSpec` of kind `rare_pool`:
  `style` (`indexed`, `email` or `shape`), `count`, `max_size`, `follows` (an entity key
  whose pool this column follows, or null), and for numbered styles `prefix`, `first`,
  `width` and `suffix` (stand-in `j` is `prefix + (first + j) zero-padded to width + suffix`)
  or for `shape` an array `tokens`. After decoding, every pooled `__other__` cell of the
  column is replaced by stand-in `j`, drawn by weight from the chunk stream
  `(seed, "chunk", i, "stand_in")`; the weights are sizes drawn once per run from
  `P(s) ~ 1 / s^2` on `1 .. max_size` (stream `(seed, "stand_in", column, "key")`). A
  following column pooled on a row whose key was drawn from the key's pool takes a stand-in
  given by a keyed permutation of the key's stand-in number. Kind and parameters are closed.
- **The legacy parameters.** `length` is the median length of the values, and `pattern` is
  the first format's shape in the 0.1.0 pattern language: `9` for a digit, `A` for a letter or
  any other variable position, other characters as they are. The letters and digits of a
  literal run are written as their class too (`AAAA-999999` for `CUST-` and six digits): an
  engine that fills the pattern at random would otherwise draw from the space the source
  keys are in. `pattern` is null for an e-mail column.
- **Version rule.** A manifest that declares a version below 0.5.0 must not contain
  `model.stand_ins`. The `string_token` parameters need no version: an engine that knows only
  format 0.4 ignores `formats` and `email` and generates the column from `length` and
  `pattern` (an e-mail column as letters and digits without an `@`). It drops
  `model.stand_ins` from a 0.5.0 file with a warning; with numbered styles (`indexed`,
  `email`) it then generates the pooled rows as `__other__`, as it always did. A pool of style
  `shape` stores its tokens in an array, and that engine then refuses to load the file with
  an `IntegrityError` (`archive contains arrays the manifest does not reference:
  ['arrays/stand_ins.company_phone.tokens-....npy']`). Such a pool is written by default for a
  pseudonymised column whose values have a common shape (phone numbers) and include rare
  values. The file is not damaged; read it with 0.2 or later, or fit with
  `rare_stand_ins="pool"` to write a file without pools.

## Dates written as numbers and the written form of numbers (0.5.0)

`model.date_numbers` lists the columns that are dates written as whole numbers `YYYYMMDD`
([ADR-0022](../adr/0022-single-column-realism.md)). The field is optional and is written only
when it is not empty.

- **The column.** `logical_type` is `datetime`, `is_date` is true, `datetime_unit` is `d`,
  `physical_dtype` is the numeric source type (`Int64`) and `pattern` is `%Y%m%d`. Its
  marginal, encoding and targets are over day numbers; `ectype.io.values` reads `20240131` as
  the day and writes a generated day back as that number. In expressions the column is a date.
- **Closed.** A reader refuses to compile a file where the list and the columns that have this
  form differ.
- **Version rule.** A manifest that declares a version below 0.5.0 must not contain the
  field. An engine that knows only format 0.4 drops it from a 0.5.0 file with a warning and
  then writes such a column as day numbers since 1970-01-01 (`19424` for 2023-03-08) instead
  of `YYYYMMDD` numbers: the values are wrong, and only the warning names the field. Read such
  a file with 0.2 or later.

The `pattern` of a column of numbers kept as text (`numeric_parse`, `numeric_parse:%`) may go
on, after a `;`, with the form its values are written in: `w=<n>` (padded with spaces to `n`
characters, right-aligned; a negative `n` is left-aligned), `d=<decade>:<decimals>,...`
(decimals written for values in each decade of magnitude, `floor(log10 |x|)`, with `-99` for
zero; other decades as before) and `na=<token>` (written for a missing value). Parts are
separated by `;`; unknown parts are ignored. A reader that reads only the parse rule writes the
numbers as before: an engine that knows only format 0.4 writes them unpadded (`6.2`,
`299693.0`) and a missing value as an empty cell.

Two other single-column models of ADR-0022 use kinds format 0.4 already had: a timestamp that
takes a few values is a `discrete_empirical` marginal of those values, and a date with spikes
a `mixed` marginal (for a date stored as a timestamp, on a lattice of one day). An engine that
knows only format 0.4 generates both as they are meant.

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
- **Datetimes:** epoch values (days for dates, microseconds otherwise). A date written as a
  whole number `YYYYMMDD` (`pattern` `%Y%m%d` on a numeric source type) is a day too. A `difference`
  transform between datetimes works in these units and converts its target back with the
  target's own schema (dtype, time zone, string format).

`ectype.io.values` is the single mapping to and from source dtypes.

## Content identity

`Fingerprint.content_hash()` hashes the canonical manifest (excluding
`provenance.created_at`), every array (dtype, shape and bytes) and both target sets. Generation
manifests record this hash.

## Merged fingerprints with structure (0.5.0)

A merged fingerprint ([ADR-0025](../adr/0025-scenarios-keep-structure.md)) holds each input's
model in a component section of `model.joint.params.components`. A section may carry, besides
the keys of earlier versions, `orderings`, `calendars`, `intraday`, `entities`, `sums`,
`coordinates` and `outputs` (schemas of the columns the component's sums and pairs compute);
each is written only when the input has it, and is run inside that component's sampling.

- **Joint kind.** `mixture_of_structured_fingerprints` when a section carries `sums` or
  `coordinates`, `mixture_of_fingerprints` otherwise; both run the same way.
- **Version rule.** Joint kinds are not versioned: a reader dispatches on the kind and fails
  closed on one it does not know. An engine that knows only format 0.4 loads a file with
  `mixture_of_structured_fingerprints` and refuses to generate from it
  (`fingerprint cannot be compiled: joint: unknown kind 'mixture_of_structured_fingerprints'`).
  With `mixture_of_fingerprints` it ignores the keys of a component section it does not know
  (`orderings`, `calendars`, `intraday`, `entities`): the merged fingerprint's own steps still
  hold the relationships it keeps (on a fabricated merge of two shops, every generated row
  kept its bank's city and its order before its ship date).

## Panel section format 2 (0.5.0)

A confirmed panel (`temporal.kind` `panel`) is written as section format 2: the model of
[ADR-0026](../adr/0026-panel-robustness.md) (each value column on a log scale or its own scale,
a discrete state for a column with one dominant value, truncated entity effects, bounded
innovations, the stored ranges and the panel targets). The `temporal` section is free-form, so
the schema does not change; ADR-0026 lists its fields. Format-1 sections, written by engines
up to 0.1.1, are still read and generated with their own model.

- **Version rule.** A manifest that declares a version below 0.5.0 must not contain a panel
  section of format 2. An engine that knows only format 0.4 loads such a file and generates
  rows from its table model, and refuses time-ordered generation
  (`unsupported panel section format 2`).

## Diagnostics added in 0.5.0

Diagnostics are a record, not needed to generate, and a reader that does not know a key
ignores it: `diagnostics.coordinates` (ADR-0017), `diagnostics.intraday` (ADR-0018),
`diagnostics.temporal` with suggested panels and series and their grid statement (ADR-0020,
ADR-0026), `diagnostics.copies` (ADR-0021), `diagnostics.ratios` and
`diagnostics.entities.checks` (ADR-0022, ADR-0023), `diagnostics.budget`, written when a fit
used a sample of the rows (ADR-0024), and `diagnostics.not_modelled` and the `limits` in the `scenario` diagnostics
file of a mutated fingerprint (ADR-0025).

## Reading 0.5.0 files with an older engine

Measured with the released 0.1.1 engine (format 0.4) on the compatibility fingerprints of
format 0.5.0 (`tests/compat/fingerprints/0.5.0/`, fabricated tables). It first warns that the
file was written by a newer minor format version and names each field it drops, `requires`
among them when the file has it; it does not know `requires`, so the table below is what it
does. Engines from 0.2 on refuse at load a file that requires a feature they do not know.

| The 0.5.0 file has | What an engine of format 0.4 does |
| --- | --- |
| `model.coordinates` | refuses to load it (`IntegrityError`: arrays the manifest does not reference) |
| `model.stand_ins` with a pool of style `shape` | refuses to load it (`IntegrityError`, as above) |
| `model.date_numbers` | loads and generates, and **writes those dates as day numbers, which is wrong** |
| `model.stand_ins` of numbered styles only | loads and generates; pooled rows come out as `__other__` |
| `model.intraday` | loads and generates timestamps without the time of day of their source |
| a `copy` transform, a sum of mode `ratio`, the joint kind `mixture_of_structured_fingerprints` | loads, and refuses to generate (unknown kind or mode) |
| a panel section of format 2 | loads and generates table rows; refuses time-ordered generation |
| identifier formats, the written form of numbers, measured attributes, wider anchors, component sections of `mixture_of_fingerprints`, diagnostics | loads and generates: identifiers and numbers kept as text as that engine always wrote them, entity groups as they are meant |

Read a file that has any of the first three with 0.2 or later.
