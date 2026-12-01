# Versions and compatibility

A fingerprint is meant to be kept: in version control, next to a test suite, shared with another team. This
page says what you can rely on when the engine that reads it is newer or older than the engine
that wrote it, and how version numbers move.

## Two version numbers

Ectype has two versions, and `ectype --version` prints both:

```bash
ectype --version
```

```text
ectype 0.3.2 (format 0.5.0)
```

- The **package version** (`ectype.__version__`, 0.3.2 in this release) is the version of the
  library and the command-line tool.
- The **format version** (`ectype.FORMAT_VERSION`, 0.5.0) is the version of the `.dfp` file
  layout. It moves independently: it changes only when what a fingerprint file can hold
  changes, and every change to it has a written design record in [`docs/adr`](../adr/). Each
  fingerprint records the format version it was written in, and the engine version that wrote
  it.

```python
import numpy as np
import polars as pl
import ectype

rng = np.random.default_rng(0)
df = pl.DataFrame({"x": rng.normal(size=500), "g": rng.choice(["a", "b"], 500)})
fp = ectype.fit(df)
print(fp.manifest.fingerprint_version, fp.manifest.provenance.engine_version)
```

```text
0.5.0 0.3.2
```

The package stays at `0.x.y` until the format is frozen. Version 1.0 is the release in which
the format is frozen and these promises become long-term ones.

## What you can rely on

### A newer engine reads your fingerprints

A newer engine reads every fingerprint written by an older engine of the same major format
version: a fingerprint you save today keeps loading, reporting and generating as you upgrade.

This is tested, not only intended. The repository keeps saved fingerprints of every released
format version in `tests/compat/fingerprints/<format version>/`, written once when that version
is released and never regenerated. On every test run, each of them must load, render its
[profile report](18-profile-report.md) and generate rows with the current engine. A change
that breaks one of those files needs a new major format version.

### An older engine refuses what it cannot read

What an older engine does with a newer file depends on which part of the format version is
newer:

- **A newer major version** (a 1.x file given to a 0.x engine) is refused with a
  `VersionError` that names both versions:
  `fingerprint format 1.0.0 is not supported by this engine (supports 0.x); upgrade or downgrade ectype`.
  The engine does not try to read it, and `ectype` commands exit with code 3.
- **A newer minor version** of the same major (a 0.5.0 file given to a 0.4 engine) loads. Each
  field the older engine does not know is dropped, and a `UserWarning` names every one:
  `manifest.json was written by a newer minor format version; ignoring unknown field(s): model.widgets`.
  Everything the engine does read is still checked in full. A value its schema does not
  accept is refused at load with a `FingerprintError`, and a model it does not know is refused
  when you generate (`fingerprint cannot be compiled: joint: unknown kind '…'`). The
  [profile report](18-profile-report.md) of such a file says it was written by a newer format
  and lists the ignored fields under *What this page does not describe*.

A dropped field is a feature the older engine does not have, so what it generates lacks that
feature. Read the warning, and upgrade the engine when it names something you rely on.

**Features a reader must know.** From version 0.2 (format 0.5.0) a fingerprint lists in
`requires` the features that a reader without them would get wrong, and an engine from 0.2 on
refuses such a file when it loads it, with one message instead of a warning and wrong rows:
`UnsupportedFeatureError: this fingerprint requires feature(s) … that this engine (ectype 0.3.0,
format 0.5.0) does not know; it was written by ectype 0.3.0 (format 0.6.0): read it with that
version or later` (the versions here are an example). `ectype inspect` still shows the file's
name, versions and required features, and exits with code 3. Every later release keeps this
rule: a feature that an older reader would get wrong is named in `requires`
([ADR-0028](../adr/0028-required-features.md)). A newer field that is not required is dropped
with the warning above, together with the arrays only it used.

### Engines before 0.2 and the files of 0.2

Version 0.2 writes format 0.5.0. An engine before 0.2 (0.1.0 and 0.1.1, format 0.4) does not
know `requires`: it drops the field with one more warning and reads a 0.5.0 file as a newer
minor version, as described above, with three exceptions where it does worse than that. They were measured with 0.1.1 on the saved 0.5.0 fingerprints of the test
suite:

- **It cannot load a file with a coordinate pair** (a latitude and a longitude modelled as one
  place), **or with stand-ins for a column whose values have a common shape**, such as phone
  numbers. A default fit writes such stand-ins for a pseudonymised column of that kind with
  rare values. The engine stops with an `IntegrityError` ("archive contains arrays the
  manifest does not reference"), which reads like a damaged file. The file is not damaged.
- **It writes wrong values for a date written as a number** (`20230308`): it generates the
  column as day numbers since 1970 (`19424`). The only sign is the warning that names
  `model.date_numbers`.

Files with any of these should be read with 0.2 or later. To write a file that an engine
before 0.2 can load and that has none of the three, fit with `coordinates="off"` and
`rare_stand_ins="pool"`, and give a date written as a number the logical type of a whole
number (`overrides={"opened": {"logical_type": "discrete"}}`).

Everything else that 0.5.0 added either is refused clearly by an engine before 0.2 (a
near-copy, a replicate weight or a merged fingerprint that keeps a sum: `unknown kind` or
`unknown mode` when you generate; a confirmed panel: `unsupported panel section format 2`
when you generate time-ordered output) or is dropped with the warning, and the rows then
lack that feature: timestamps without their time of day, pooled rows of a pseudonymised
column as `__other__`, identifiers in the older engine's own shape, e-mail addresses as
random tokens, numbers kept as text without their written form.
[File format](16-file-format.md#versions) lists each addition.

### Version 0.2 and the files of 0.3

Version 0.3 writes the same format, 0.5.0, and fits the same models as 0.2. A fingerprint
fitted under `research` holds a [data quality](21-data-quality.md) record: the optional member
`diagnostics/quality.json`, kept beside the model and outside the content hash. Under
`standard` and `strict` the analysis stays with the data and the file holds none. Version 0.2
loads, inspects and reports a file written by 0.3, generates the same rows from it for the
same seed, and does not show the record. A fingerprint without a record (fitted under
`standard` or `strict`, with `--no-quality`, or by 0.2 or earlier) gives `fp.quality` `None`,
and `ectype quality FP.dfp` and the report's *Data quality* section say the fingerprint holds
no quality analysis; `ectype quality DATA` shows it from the table.


### The same inputs give the same rows

On one platform, the same fingerprint, seed, chunk size and engine version give the same
rows, byte for byte, whether you generate in one process or in parallel over several (see
[Parallel generation](05-generating.md#parallel-generation)). The versions of NumPy, SciPy,
Polars, PyArrow and Pydantic are part of that contract too, as is the number of threads, and the chunk size defaults to the
one stored in the fingerprint; [Concepts](03-concepts.md#the-reproducibility-contract) has the
full list.

Across engine versions the rows may differ, because improving a model changes what it
generates; the new rows are statistically equivalent, and the validator is how you check
that. Every generation run records the engine and dependency versions in its manifest, so you
can always tell which engine produced a file:

```python
gen = ectype.Generator(fp)
out = gen.generate(1000, seed=1)
print(gen.last_manifest.engine_version, sorted(gen.last_manifest.dependencies))
```

```text
0.3.2 ['numpy', 'polars', 'pyarrow', 'pydantic', 'scipy']
```

### Changes to the API are announced first

Anything in the public Python API or the command line that is removed or renamed keeps working,
with a warning that names its replacement, for at least one minor release before it goes.

### Privacy defaults only get safer

A release never makes a default less protective (a policy threshold, a column that is
pseudonymised or regenerated by default, what a fingerprint stores) without a new major
version and a prominent note in the [changelog](../../CHANGELOG.md). A release can make a
default more protective at any time; the changelog says so when it does.

## Keeping older files usable

- Keep the engine version with the fingerprint: it is in the file
  (`fp.manifest.provenance.engine_version`) and in every generation manifest.
- To reproduce a generated file exactly, pin the engine version and its dependencies (a lock
  file does both) along with the seed and chunk size.
- [File format](16-file-format.md#versions) lists what each format version added.

Next: back to the [guide index](README.md).
