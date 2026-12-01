# File format

A `.dfp` file is the fingerprint on disk. This page summarises what is inside it and what
loading one guarantees. The normative description is the
[format specification](../format/README.md), with the machine-readable
[manifest schema](../format/manifest.schema.json).

## What is inside

A `.dfp` is a deterministic ZIP archive: fixed timestamps, sorted members, DEFLATE compression.
The same fingerprint always produces the same bytes.

```text
manifest.json              the manifest: schema, policy, model, constraints, provenance
arrays/<name>.npy          NumPy arrays (numeric or fixed-width text only, never objects)
targets/calibration.json   calibration targets
targets/sealed.json        sealed targets, committed by the manifest's seal_hash
diagnostics/<name>.json    optional fit diagnostics
checksums.sha256           SHA-256 of every other member
```

You can open it with any ZIP tool:

```python
import zipfile

import numpy as np
import polars as pl
import ectype

rng = np.random.default_rng(0)
fp = ectype.fit(pl.DataFrame({"x": rng.normal(size=500), "g": rng.choice(["a", "b"], 500)}))
fp.save("example.dfp")
names = sorted(zipfile.ZipFile("example.dfp").namelist())
joint = [n for n in names if n.startswith("arrays/joint")]
print([n for n in names if n not in joint])
print(len(joint), "arrays of the joint model, such as", joint[-1])
```

```text
['arrays/marginal.glabels-e09bd2b59da9.npy', 'arrays/marginal.gprobs-265b9058a059.npy', 'checksums.sha256', 'diagnostics/associations.json', 'diagnostics/excluded_columns.json', 'diagnostics/joint.json', 'diagnostics/marginal_selection.json', 'manifest.json', 'targets/calibration.json', 'targets/sealed.json']
28 arrays of the joint model, such as arrays/jointtree_offsets-21925a7ef33a.npy
```

The manifest's top-level sections:

| Section | Contents |
| --- | --- |
| `dataset` | Name, source row and column counts. |
| `columns` | One entry per source column: logical type, role, dtype, nullability, precision, policy-clipped support. |
| `disclosure_policy`, `disclosure_diagnostics` | The policy (part of the fingerprint's identity) and what it pooled or warned about. |
| `model` | Marginals, encodings, joint model, missingness, identifiers, constants, derived columns, structural transforms, column order. Each model is a `kind` plus parameters and array references. |
| `constraints` | `confirmed` (binding) and `suggested` (evidence only). |
| `targets` | Target counts, the seal hash, sealed families and the partition seed. |
| `provenance` | Engine and dependency versions, the fit configuration and its hash, the fit seed, and lineage (calibrate, mutate, merge, confirmed constraints). |
| `generation` | Default seed, chunk size and rejection budget. |
| `temporal`, `population`, `relational` | Optional sections for time series, mixtures and multi-table fingerprints. |

`ectype inspect FILE --format yaml` prints the manifest (without sealed target
values), and `ectype schema` prints its JSON Schema.

## Loading never runs code

Loading fails closed, in this order:

1. Path safety: absolute paths, `..`, backslashes, drive letters, nested directories, duplicate
   or unexpected members and oversized members are rejected. Decompression is bounded, so a
   ZIP bomb fails instead of filling memory.
2. Checksums: the list must name exactly the other members, and every hash must match.
3. The manifest is parsed, its format version checked, and it is validated against the schema.
4. Every array reference and both target files must resolve.
5. The sealed targets must hash to the committed `seal_hash`.
6. Arrays load with `allow_pickle=False`.

There is no pickle and no `eval`. Array headers are checked against their payload size before
anything is allocated, and an archive with arrays the manifest does not reference is rejected. Model `kind` strings resolve only through the engine's
registries, and expressions use a closed grammar. A tampered file raises an `IntegrityError`
(a `FingerprintError`):

```python
data = bytearray(open("example.dfp", "rb").read())
data[-200] ^= 0xFF                                     # flip one byte
open("tampered.dfp", "wb").write(bytes(data))
try:
    ectype.load("tampered.dfp")
except ectype.FingerprintError as e:
    print(type(e).__name__)
```

```text
IntegrityError
```

## Versions

The format is versioned separately from the package. `ectype.FORMAT_VERSION` is the version this
engine writes (0.5.0 in this release; `ectype --version` prints both).

- A different **major** version is refused with a `VersionError`.
- A newer **minor** version of the same major loads: unknown fields are dropped and listed in a
  `UserWarning`.
- Files written by formats 0.1.0 to 0.4.0 load unchanged in 0.5.0.
- A manifest that declares a version may not use a feature added after it: a file that
  declares 0.4.0 and has, say, `model.coordinates` is refused, with a message that names the
  feature and the version it needs.
- From format 0.5.0 a file lists in `requires` the features a reader must know to generate
  from it correctly ([ADR-0028](../adr/0028-required-features.md)). An engine that does not know
  one of them refuses the file when it loads it, with an `UnsupportedFeatureError` that names
  the features and the engine version that wrote the file; `ectype inspect` still shows what the
  file is and what it requires. A newer field that is not required is dropped with a warning,
  together with the arrays only it used.

Format 0.2.0 added `bool_labels` to columns, which records the original spellings of
string-coded booleans (`"Y"`/`"N"`) so generated output uses them too (see
[ADR-0004](../adr/0004-format-0.2.md)).

Format 0.3.0 added `model.transforms`, the structural relationships that are modeled directly:
a `difference` (`end = start + delta`, with the hidden `delta >= 0` modeled in place of `end`)
or an `identity` (`total = quantity * price`, derived). See
[Structural relationships](04-profiling.md#structural-relationships) and
[ADR-0005](../adr/0005-structural-transforms.md). A manifest that declares a version below
0.3.0 may not carry transforms. An engine that only knows format 0.2 can still inspect, compare
and validate a 0.3.0 file, but cannot generate from one that uses a `difference` transform; fit
with `structure="off"` to write a fingerprint such an engine can generate from.

Format 0.4.0 added `model.orderings` and the `signed` parameter of a `difference`
([ADR-0009](../adr/0009-orderings-by-dependence.md)). An ordering whose gap depends on its base
(`status >= issue` when `status` is the later of `issue` and a fixed date) is not modeled
as a difference: its target keeps its own marginal, and a generated row that breaks the ordering
gets a new value from that marginal truncated at the bound. A `signed` difference models an
ordering that a few source rows break, with those rows. A manifest that declares a version below
0.4.0 may carry neither. An engine that only knows format 0.3 drops the orderings with a warning
(they are then not enforced, except by rejection where you confirmed the constraint) and refuses
to generate from a file with a signed difference.

Format 0.4.0 also added `model.calendars`
([ADR-0012](../adr/0012-weekly-calendars.md)): the weekly pattern of a date column (its share of
rows per weekday, and a table that says where a generated row of each weekday goes), restored on
the generated rows after everything else. See
[Weekly patterns of dates](04-profiling.md#weekly-patterns-of-dates). A manifest that declares a
version below 0.4.0 may not carry calendars. An engine that only knows format 0.3 drops them
with a warning and generates dates that are smooth over the week.

Format 0.4.0 also added `model.sums` ([ADR-0014](../adr/0014-sums-and-shares.md)): a total and
the columns that add up to it, with what is computed on the generated rows: the parts from the
total and a composition (`split`: their modeled shares, hidden columns named `__share__<part>`;
`scale`: their own generated values), or the total from its parts (`sum`). See
[Totals and their parts](04-profiling.md#totals-and-their-parts). A manifest that declares a
version below 0.4.0 may not carry sums.

Format 0.4.0 also added the column role `pseudonym`: a categorical whose stored and generated
labels are stand-in tokens, so that no source label of the column is in the file. See
[Personal-looking columns](04-profiling.md#personal-looking-columns) and
[ADR-0010](../adr/0010-pseudonymised-categoricals.md). A manifest that declares a version below
0.4.0 may not use the role. An engine that only knows format 0.3 rejects a file that has such a
column; override the column's role to write a fingerprint such an engine accepts.

In format 0.4.0 the expression grammar of derived columns and constraints also has the functions
`quarter`, `weekday`, `week`, `fiscal_year`, `lookup` and `step`
([ADR-0011](../adr/0011-functional-columns.md)). The profiler uses them to record a column that
is a function of another (a weekday name, a fiscal year, a band) in `model.derived`. The
manifest schema is the same with or without them; an engine without these functions refuses to
generate from a file that uses them.

Format 0.4.0 also added `model.entities`, `model.references` and the column role `reference`
([ADR-0013](../adr/0013-entity-groups.md)). An entity group stores, for each kept value of a
key column, the value of each attribute column; the generator reads the attributes of a
generated row from that table (see [Entity groups](04-profiling.md#entity-groups)). A
`reference` column is modeled by group sizes and generated as fresh keys (see
[Reference keys](04-profiling.md#reference-keys)); `model.references` says how the keys are
written. A manifest that declares a version below 0.4.0 may use none of the three. An engine
that only knows format 0.3 drops the entity groups with a warning (attributes are then
generated independently of their key) and rejects a file that has a
`reference` column.

Format 0.5.0 added the following, each written only when a fit uses it, so a fingerprint
without them has the model section of format 0.4.0. A manifest that declares a version below
0.5.0 may carry none of them.

- `model.intraday` ([ADR-0018](../adr/0018-time-of-day.md)): the time of day of timestamp
  columns (the step every value is on, heaping shares, the share of rows in fixed parts of the
  day), restored on the generated rows after the calendars. See
  [Time of day of timestamps](04-profiling.md#time-of-day-of-timestamps).
- `model.coordinates` ([ADR-0017](../adr/0017-coordinate-pairs.md)): a latitude and a longitude
  modelled as one place, with the cells the points are drawn in. See
  [Coordinates](04-profiling.md#coordinates).
- `model.stand_ins` ([ADR-0019](../adr/0019-identifier-and-stand-in-shapes.md)): the fresh
  stand-ins that replace the pooled rows of a pseudonymised column. The identifier kind
  `string_token` also gained the optional parameters `formats` and `email` (no version
  needed). See [Identifier formats](04-profiling.md#identifier-formats).
- `model.date_numbers` ([ADR-0022](../adr/0022-single-column-realism.md)): the columns that are
  dates written as whole numbers (`20240131`). Such a column has the logical type `datetime`,
  its source type (`Int64`) as `physical_dtype` and the pattern `%Y%m%d`; its marginal is over
  day numbers, and generated days are written back as `YYYYMMDD` numbers. The section and the
  columns must agree, or the fingerprint does not compile.
- The transform kind `copy` ([ADR-0021](../adr/0021-near-copies.md)): a column that equals
  another on most rows, with a hidden column for where it differs. See
  [Copies and near-copies](04-profiling.md#copies-and-near-copies).
- The sum mode `ratio` ([ADR-0023](../adr/0023-joint-realism.md)): a replicate weight is its base
  weight times a hidden ratio. See [Replicate weights](04-profiling.md#replicate-weights).
- Panel section format 2 ([ADR-0026](../adr/0026-panel-robustness.md)): the panel model of this
  release, inside the free-form `temporal` section. Panel sections of format 1 still load and
  generate with their own model.
- `requires` ([ADR-0028](../adr/0028-required-features.md)): the features of the file that a
  reader must know: `coordinates`, `stand_in_tokens`, `date_numbers`, `copy_transform`,
  `ratio_sum`, `structured_mixture` and `panel_format_2`, each only when the file uses it.

Some additions need no version: the merged fingerprints of
[ADR-0025](../adr/0025-scenarios-keep-structure.md) use the joint kind
`mixture_of_structured_fingerprints` when they keep a sum or a coordinate pair; an entity group
may hold a measured number and, with the chain copula, an anchor of up to 255 values
(ADR-0023); the `pattern` of a column of numbers kept as text may go on with the form its
values are written in, separated by `;`: `w=12` (right-aligned to 12 characters; `w=-12`
left-aligned), `d=0:1,1:1,3:0` (decimals written per decade of magnitude: 1 from 1 to 100,
none from 1,000), `na=-` (the token written for a missing value); and the diagnostics gained
records of coordinates, time of day, near-copies, replicate weights, entity checks, the row
limit of a fit, suggested panels and what a fit does not model.

**Reading a 0.5.0 file with an engine before 0.2.** Such an engine knows format 0.4 and not
`requires`. It warns that the file is of a newer minor version and names each field it drops
(`requires` among them), and then:

- **refuses to load** a file with a coordinate pair, or with stand-ins of a column whose values
  have a common shape such as phone numbers (written by default when such a column has rare
  values). The message is an `IntegrityError`, "archive contains arrays the manifest does not
  reference", although the file is not damaged;
- **writes wrong values** for a date written as a number: it writes day numbers since 1970
  (`19424`) instead of `20230308`, and only the warning names the field;
- refuses to generate from a file with a near-copy, a replicate weight or a merged fingerprint
  that keeps a sum or a coordinate pair (unknown kind or mode), and refuses time-ordered
  generation from a confirmed panel;
- generates the rest as it always did: timestamps without their time of day, pooled rows of a
  pseudonymised column as `__other__`, identifiers in its own shape and e-mail addresses as
  random tokens, numbers kept as text without their written form. Measured attributes, wide
  anchors and merged fingerprints without sums or pairs generate as they are meant.

Read such files with 0.2 or later. [Versions and compatibility](20-versions-and-compatibility.md)
has the promise this is measured against.

The format is not frozen before 1.0; changes are recorded as architecture decisions.

## Integrity is not authenticity

The checksums and the seal hash are plain SHA-256 values. They detect corruption and accidental
or careless tampering, but anyone who edits a file can recompute them. If you need to know who
produced a fingerprint, sign the file, or keep it where only trusted people can write.

## Identity

`fp.content_hash()` hashes the canonical manifest (excluding the creation timestamp), every
array and both target sets. The manifest holds the library versions the fit recorded
(`provenance.dependencies`), so two fits of one table with other NumPy and SciPy versions have
different content hashes even where every stored array is equal. Two fingerprints with the
same content hash generate the same rows for the same seed and chunk size on one platform with
the same dependency versions and thread count (see
[Concepts](03-concepts.md#the-reproducibility-contract)). Every generation manifest records
it.

## Relational fingerprints

A `.dfpr` file bundles one complete `.dfp` per table with a `relational.json` section and its own
checksum list, and is loaded with the same fail-closed rules. See
[Multi-table](11-multi-table.md#the-dfpr-file).

Next: [Troubleshooting](17-troubleshooting.md).
