# Concepts

This page explains the ideas the rest of the guide relies on: what a fingerprint contains, why
some of its measurements are sealed, what a disclosure policy does, when output is reproducible
and how values are represented internally.

## The workflow

```mermaid
flowchart LR
    S[(Source table)] -->|Profiler.fit| F
    subgraph F [Fingerprint .dfp]
        M[Model: marginals, encodings, joint model, constraints]
        TC[Calibration targets]
        TS[Sealed targets, hash-committed]
    end
    M -->|Generator| Y[(Synthetic rows)]
    Y --> V[validate]
    TC --> V
    TS --> V
    H[(Real holdout rows)] -.->|optional| V
    V --> R[Report: calibration, sealed and holdout kept separate]
    TC -->|calibrate| M
    TC --> CMP[compare]
    TS --> CMP
    F2[(Another fingerprint)] --> CMP
    CMP --> D[Drift report]
```

The source table is needed only to fit. Everything after that works from the `.dfp` file: you
can generate, validate and compare on a machine that never saw the data. Note which arrows
reach the sealed targets: validation and comparison read them, calibration never does.

## Targets versus model

A fingerprint holds two separate layers.

| Layer | What it is | Used by |
| --- | --- | --- |
| **Targets** | Measurements of the source: moments, quantiles, category frequencies, missing rates, pairwise associations (Pearson, Spearman, Kendall, mutual information, correlation ratio), tail behaviour. Each target records its metric, its value and a tolerance. | `validate`, `compare` |
| **Model** | The generative representation: one marginal model per column, the encoding into a latent space, a joint model (a copula), missingness, identifiers, derived columns and constraints. | `Generator`, `calibrate`, scenarios |

Keeping them apart has practical consequences:

- **Drift comparison needs targets only.** `compare` never builds or runs a model.
- **The model can change without invalidating the targets.** Calibration replaces model
  parameters, and the measurements it is judged against stay the same.
- **Every fidelity claim is auditable.** The targets a model was tuned on are listed in the file.

```python
import numpy as np
import polars as pl
import ectype

rng = np.random.default_rng(1)
n = 800
x = rng.normal(50, 10, n)
df = pl.DataFrame({
    "x": x,
    "y": np.round(0.8 * x + rng.normal(0, 6, n), 1),
    "group": rng.choice(["a", "b", "c"], n, p=[0.5, 0.3, 0.2]),
})
fp = ectype.fit(df, name="concepts")

t = fp.manifest.targets
print("calibration:", t.n_calibration, " sealed:", t.n_sealed)
print("sealed families:", t.sealed_families)
print("model:", {c: m.kind for c, m in fp.manifest.model.marginals.items()},
      fp.manifest.model.joint.kind)
```

```text
calibration: 13  sealed: 9
sealed families: ['bivariate.correlation_ratio', 'bivariate.kendall', 'bivariate.mutual_info', 'univariate.granularity', 'univariate.tail']
model: {'x': 'normal', 'y': 'normal', 'group': 'categorical'} chain_copula
```

## Sealed and calibration targets

At fit time the profiler measures a broad set of targets and splits them in two.

- **Calibration targets** are visible to the calibrator, which may tune the model to meet them.
  Passing them shows that the optimizer did its job. It is not evidence of fidelity.
- **Sealed targets** are written as committed bytes. Their SHA-256 (`seal_hash`) is recorded in
  the manifest, and only `Fingerprint.open_seal()` decodes them. The calibrator never receives
  them. Passing them is the primary evidence that the generator reconstructs the population.

The split is by property, not only by row. Whole metric families are always sealed (Kendall's
tau, mutual information, contingency and co-missingness tables, tail behaviour, and value
granularity: how finely a column's values are spaced). Of the remaining
pairwise targets, a fraction of column pairs (`sealed_fraction`, 0.3 by default) is sealed as a
group. The basic univariate families (mean and spread, Wasserstein, KS, frequencies, missing
rate) always stay in calibration.

Why bother: tuning a generator against measurements and then reporting fidelity against the same
measurements is circular. A large gap between the calibration pass rate and the sealed pass rate
means the generator is fitting the profile, not the population. Every validation report prints
that gap.

Opening the seal checks the committed hash, so a tampered seal is detected:

```python
sealed = fp.open_seal()
print(len(sealed.targets), "sealed targets, hash", fp.manifest.targets.seal_hash[:12])
```

```text
9 sealed targets, hash 21a09953f83b
```

`inspect` never prints sealed target values; they show counts and families only.

## Disclosure policies

Every fingerprint is fitted under a named disclosure policy. The policy is recorded in the
manifest and is part of the fingerprint's identity: the same data under two policies gives two
different fingerprints.

| Control | `strict` | `standard` (default) | `research` |
| --- | --- | --- | --- |
| Minimum category support: rarer categories are pooled into `__other__` | 20 | 10 | 1 |
| Maximum stored quantiles per marginal | 50 | 100 | 1000 |
| Tail clip: extremes beyond these quantiles are modeled, not stored | 1% / 99% | 0.5% / 99.5% | none |
| Rare-cell minimum for stored joint cells | 20 | 10 | 1 |
| Significant digits of stored statistics | 4 | 6 | 10 |
| Identifiers | regenerated | regenerated | regenerated |
| Flagged sensitive | no | no | **yes** |

```python
for name in ("strict", "standard", "research"):
    p = ectype.fit(df, policy=name).manifest.disclosure_policy
    print(name, p.min_category_support, p.quantile_resolution, p.tail_clip, p.sensitive)
```

```text
strict 20 50 (0.01, 0.99) False
standard 10 100 (0.005, 0.995) False
research 1 1000 (0.0, 1.0) True
```

**What a policy does.** It limits what the artifact stores: fewer, coarser quantiles; no exact
extremes; no rare categories or rare combinations; no source identifiers; rounded statistics.
That reduces what someone holding the `.dfp` can learn about individual rows.

**What a policy does not do.** It is **not differential privacy** and gives no formal guarantee.
A fingerprint fitted on a small table still describes that small table closely, and `research`
can store values seen only once. The artifact never claims otherwise. To measure risk on
generated output, use the attack suite in [Privacy](12-privacy.md); treat its results as
empirical evidence, not proof.

## The reproducibility contract

**Generating from a fingerprint.** A platform is one machine with its libraries: the operating
system, the processor and the builds of NumPy, SciPy and their linear algebra library, at the
same versions. Two machines with the same operating system are two platforms. On one platform,
output was byte-identical in every run we measured when all of these were the same:

- the machine (its processor and the builds of the numerical libraries),
- the fingerprint, by content hash (`fp.content_hash()`, which ignores the creation timestamp;
  [File format](16-file-format.md#identity) says what it covers),
- the seed,
- the chunk size,
- the engine version,
- the dependency versions (NumPy, SciPy, Polars, PyArrow, Pydantic),
- the number of threads (`POLARS_MAX_THREADS` and the thread settings of the linear-algebra
  libraries, such as `OMP_NUM_THREADS`).

The number of worker processes does not matter: parallel generation writes the same file as
sequential generation (see [Generating](05-generating.md#parallel-generation)). The chunk size
does matter, because random streams are keyed per chunk. The number of threads can matter: on
Linux, with Polars and the linear-algebra libraries set together to 1, 3, 8 and 20 threads, 5
of 7 test fingerprints (the default chain copula among them) generated identical rows at every
count, and with the forest and Gaussian copulas one or two decimal columns differed between
some counts; at each count the rows repeated exactly. On one development table (7,524 rows,
`research`), the default chain copula generated from one file at 3 and at 8 threads gave, for
one of three seeds, two cells of 7,524 rows x 153 columns that differed by 1.0e-09, one in
each of two decimal columns; at each count the rows repeated exactly. Keep the thread settings
fixed when you need byte-identical output.

Between machines the rows can differ, also between two machines with the same operating
system, and not only in their last digits. We generated the rows of the 27 test fingerprints
on three hosted machines (macOS on arm64, Windows and Linux on x86-64) and compared them with
the rows recorded on a fourth machine (Windows, x86-64), at equal dependency versions: 4, 6 and
13 of the 27 files differed in their bytes (Windows, Linux, macOS); floats differed by at most
1.79e-14 relative, and timestamps computed from them by 1 microsecond (one cell by 2); 0.3.1
gave the same rows as 0.3.2 on each machine. One file differed by more: the fingerprint of the
golden test (a fabricated table of 10 columns, fitted on the recording machine) generated its
500 rows byte for byte on Windows and Linux, and on macOS 2 of the 5,000 cells differed, both
in one decimal column (`income`), by up to 387 (27% of the cell's value). Those two rows were
routed to another leaf of the default joint model's tree and drew their values there. The
model sees a whole-number column whose values each hold many rows through bins with one edge
per value, computed with the normal CDF, whose results differ in their last bits between
machines; where two such values meet, those last bits decide whether their edges count as one
or as several, and every bin above is numbered one higher (`age`: 181 bins on macOS, 180 on the
two x86-64 machines). The thread count made no difference (3 threads and each machine's
default). The code that numbers the bins is the same in 0.3.1: 0.3.1 fits this table's `age`
as a smooth column without such bins, and its file generated the recorded rows on all three
machines; by reading, it numbers bins the same way wherever a count column's values each hold
many rows and meet, which was not measured. So fit and generate on the same
machine with the same dependency versions when the rows must be the same, and compare files
byte for byte only then; a file moved to another machine is the same model statistically,
which the validator checks (see below). Across Python versions, the rows we generated
were identical on Python 3.11 (NumPy 2.4.6, SciPy 1.17.1), 3.12 and 3.13 (NumPy 2.5.5, SciPy
1.18.1), measured on one table under `research` with 0.3.0, 0.3.1 and this version.

**Fitting a table twice.** A fit records the versions of the libraries it ran with
(`provenance.dependencies` in the manifest), and the content hash covers them: fits of one
table with NumPy 2.4.6 and SciPy 1.17.1 and with NumPy 2.5.5 and SciPy 1.18.1 have different
content hashes while every stored array is equal. A validation report of the same rows can
differ between those versions in the last digits of a distance (three distances, by about
1e-16; no verdict changed). A fit can also depend on the number of threads. Each of the 30
development tables was fitted under each of the three policies (90 pairs of a table and a
policy) four times at 3 threads and four times at 8, with Polars and the linear-algebra
libraries set together: in 82 pairs every fit and every generated sample was the same at both
counts, in 7 pairs (on five tables) a fit stored other content at 8 threads than at 3, and in
the remaining pair only a generated sample differed (see "Generating from a fingerprint"). In
none of the 7 did a choice differ (column types, encodings, model families, rules). On the
`standard` and `strict` pairs, read member by member, the differences are fitted numbers of
the default joint model (by 0.0097 to 1.29 in its grid where compared) and, on one table, the
shape of its tree (7 of about 17,500 leaves). Each fit repeated exactly at
its own thread count on one machine, and version 0.3.1 does the same on the pairs compared.
Keep the machine, the dependency versions and the thread settings fixed when you need the same
fingerprint: on another machine a fit can store another position of a split. Fitted on macOS
(arm64), the golden test's table stored one integer differently from the recording machine
(Windows, x86-64) and from hosted Windows and Linux machines: the position of one split of the
default joint model's tree (bin 130 where they store 129, for the reason above); no fitted
number, model family or column type differed, and that fit generated the recorded rows there.
0.3.1's fit of the same table was the same on all three machines. Versions 0.3.0 and 0.3.1 could store a few values differently on two fits of
the same table, where counts of text values tie and in a few grouped means; this version
repairs the cases that were found.

Outside that boundary, for example on another machine or after a NumPy upgrade, only
statistical equivalence is promised, and the validator is how you check it. Every generation
run records a manifest with the fingerprint hash, seed, chunk size, versions and enforcement
counts, so a run can be reproduced or audited later.

```python
gen = ectype.Generator(fp)
a = gen.generate(2000, seed=7)
b = gen.generate(2000, seed=7)
print(a.equals(b), gen.last_manifest.fingerprint_hash == fp.content_hash())
```

```text
True True
```

## Value conventions

Internally the engine models every column as numbers. You rarely see this, but it explains some
behaviour.

| Logical type | Internal value | Output |
| --- | --- | --- |
| `continuous`, `discrete` | float64 | the source dtype (for example `Int64` stays `Int64`) |
| `boolean` | integer code 0/1 | the source dtype; string-coded booleans (`"yes"`/`"no"`, `"Y"`/`"N"`) keep their original spellings |
| `categorical` | integer code, with the pooled `__other__` bucket last | the source labels, plus `__other__` when rare labels were pooled |
| `datetime` | epoch value: days for dates, microseconds otherwise | `Date` or `Datetime`, at the source resolution |
| `categorical` with the role `pseudonym` | integer code, like any categorical | stand-in tokens in place of the source labels (see [Personal-looking columns](04-profiling.md#personal-looking-columns)), plus `__other__` |
| `identifier` | not modeled | regenerated (`int_sequence`, `uuid4` or `string_token`), never copied |
| `discrete` with the role `reference` | the number of rows that share the key (see [Reference keys](04-profiling.md#reference-keys)) | fresh keys in the source dtype, grouped as the source's are; never a source key |
| `string`, `text` | not modeled | excluded from output, with a reason in the diagnostics |

Two consequences:

- **Pooled categories appear in output.** Labels rarer than the policy's minimum support are
  stored only as `__other__`, so generated data can contain the literal label `__other__`
  (it is generated as any stored label is; see [Privacy](12-privacy.md)). For a
  categorical column whose dtype cannot hold that string (for example integer codes), pooled
  values come out as null, and the generation manifest counts them in `pooled_to_null`.
  Pseudonymised columns are the exception: their pooled rows are written as fresh stand-in
  tokens (see [Personal-looking columns](04-profiling.md#personal-looking-columns)).
- **Missing values are modeled jointly.** A column with nulls gets a missingness indicator in the
  joint model, so missingness can depend on other columns.

The [format specification](../format/README.md#value-conventions) has the exact rules.

## Where to go next

- [Profiling](04-profiling.md) shows how to control what the profiler infers.
- [Validating](06-validating.md) shows how to read each report section.
- [Privacy](12-privacy.md) covers the policies and the attack suite in depth.
