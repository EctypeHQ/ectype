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
engine writes (0.4.0 in this release; `ectype --version` prints both).

- A different **major** version is refused with a `VersionError`.
- A newer **minor** version of the same major loads: unknown fields are dropped and listed in a
  `UserWarning`.
- Files written by formats 0.1.0, 0.2.0 and 0.3.0 load unchanged in 0.4.0.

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

The format is not frozen before 1.0; changes are recorded as architecture decisions.

## Integrity is not authenticity

The checksums and the seal hash are plain SHA-256 values. They detect corruption and accidental
or careless tampering, but anyone who edits a file can recompute them. If you need to know who
produced a fingerprint, sign the file, or keep it where only trusted people can write.

## Identity

`fp.content_hash()` hashes the canonical manifest (excluding the creation timestamp), every
array and both target sets. Two fingerprints with the same content hash generate the same rows
for the same seed and chunk size. Every generation manifest records it.

## Relational fingerprints

A `.dfpr` file bundles one complete `.dfp` per table with a `relational.json` section and its own
checksum list, and is loaded with the same fail-closed rules. See
[Multi-table](11-multi-table.md#the-dfpr-file).

Next: [Troubleshooting](17-troubleshooting.md).
