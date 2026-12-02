# Troubleshooting

Answers to common questions, then the known limitations of this release.

## Installation and setup

**`ectype: command not found`.** The script is installed into your environment's
scripts directory. Activate the environment, or run `python -m ectype.cli`.

**`DuckDB is required for SQL sources: install the optional extra ...`.** Optional features
import their dependencies lazily and tell you which extra to install. See
[Installation](01-installation.md#optional-extras).

**Can I pass pandas DataFrames?** Yes, anywhere a table is accepted (install the `pandas`
extra). Results are Polars DataFrames; convert with `ectype.io.to_pandas(df)` or
`df.to_pandas()`.

## Profiling

**A column of numeric codes is modeled as a number.** Integer columns with few levels are
inferred as `discrete`. If the codes are labels (store ids, product codes), override them:
`overrides={"store": {"logical_type": "categorical"}}`, or `--override store=categorical`.

**A text column disappeared from the output.** Free text and other unmodelable columns get the
role `excluded`; the reason is in `fp.diagnostics["excluded_columns"]`.

**A suggested constraint has the expression `true`.** It is a uniqueness suggestion. The
expression grammar cannot state uniqueness, so it is recorded as evidence only. Confirming it
has no effect.

**Suggested constraints repeat my derived column's formula.** The profiler screens the data as
it is, including derived columns. A derived column already holds by construction, so you do not
need to confirm those suggestions.

**Which joint model did I get?** `ectype profile` prints it (`joint model: chain_copula
(effort="balanced", the default)`), and `fp.diagnostics["joint"]` holds the same: the model,
why that one, and any limit that kept the fit short. The default is the chain copula; name
another with `--joint` / `joint=`, or choose by time with `--effort` / `effort=` (see
[Joint models](04-profiling.md#joint-models)).

**Fitting is slow.** Most of the fit time goes into target tolerances (bootstrap resampling on
a subsample of at most 20,000 rows) and marginals; `joint="auto"` fits five joint models. On
a very wide table the chain copula's trees are the next cost, which is why its tree search
has a work budget (the output says when it was limited; see
[Wide and tall tables](04-profiling.md#wide-and-tall-tables)). `effort="fast"` fits the
Gaussian copula instead: the shortest fit, and clearly less faithful. For very large
sources, fit on a sample (see [SQL and scale](13-sql-and-scale.md)).

**`mutate(correlation=...)` raises `ScenarioError`, or `calibrate` leaves correlations as
they are.** Setting a correlation directly, adding missing values to a column that has none,
and calibrating pairwise dependence all edit the correlation matrix of a Gaussian copula. Fit
with `effort="fast"` (or `joint="gaussian_copula"`) for those. Every other scenario (shifts,
scales, category shares, missing rates of columns that have nulls, drift, merges) and
calibration of marginals and missing rates work whatever the joint model, the default
included.

## Generation

**`GenerationError: could not generate … rows … after … rejection rounds`.** The hard
constraints reject almost every candidate row. Check the constraints for typos and
contradictions (for example `a < b` and `b < a`), and check that the source data satisfies them:
the profiler does not test your rules against the data. If a rule is a formula, make it a
derived column instead.

**Same seed, different rows.** Output is byte-identical only on the same machine (its
processor and the builds of the numerical libraries) and for the same fingerprint content,
seed, **chunk size**, engine version, dependency versions and number of threads. A different
`chunk_size`, or an upgraded NumPy, gives statistically equivalent but different rows; another
machine, or with some models another thread count, can give different rows too. See
[Concepts](03-concepts.md#the-reproducibility-contract).

**Parallel generation hangs or fails in a script.** Workers start with `spawn`. Put the call
under `if __name__ == "__main__":` in scripts, and do not run it from code piped into the
interpreter through stdin: spawned workers need a main module they can import.

**The output contains `__other__`.** See [Known limitations](#known-limitations).

## Validation and drift

**Validation fails on a table I read back from CSV.** CSV does not keep dtypes: an integer column
with nulls, a date or a boolean can come back as another type, and the structural check compares
dtypes with the manifest. Validate the generator's output directly, or use Parquet.

```python
import numpy as np
import polars as pl
import ectype

rng = np.random.default_rng(0)
df = pl.DataFrame({"day": pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 12, 31), eager=True)
                          .sample(800, with_replacement=True, seed=1),
                   "x": rng.normal(size=800)})
fp = ectype.fit(df)
out = ectype.Generator(fp).generate(800, seed=1)
out.write_csv("out.csv")
print(pl.read_csv("out.csv").schema["day"], "->",
      ectype.validate(fp, pl.read_csv("out.csv")).structural_passed)
print(pl.read_csv("out.csv", try_parse_dates=True).schema["day"], "->",
      ectype.validate(fp, pl.read_csv("out.csv", try_parse_dates=True)).structural_passed)
```

```text
String -> False
Date -> True
```

**A few sealed targets fail on a small table.** Expected: with dozens of targets at fixed
tolerances, some fail by chance, and tail statistics are noisy below a few thousand rows. Look
at which targets fail and compare with a real holdout before acting. See
[Common failure patterns](06-validating.md#common-failure-patterns).

**`compare` warns that the policies differ.** The two fingerprints store summaries at different
resolutions, so small distances may be artefacts of the policy. Compare fingerprints fitted
under the same policy.

**`compare` reports drift between two snapshots that should match.** Two independent samples
of the same process differ by their own sampling noise, so with many targets an occasional small
exceedance is expected. Look at the localisation scores, and gate on a score threshold rather
than on any drift. See [Drift checks in CI](07-drift.md#drift-checks-in-ci).

**`compare --fail-on-drift` exited 1 but the result says `INCONCLUSIVE`.** Some targets could
not be compared. The command fails closed, because an inconclusive comparison is not evidence of
no drift. `report.errors` in Python lists the targets concerned.

## Time series and scenarios

**`generate_temporal` raises `FingerprintError`.** The fingerprint has no temporal section. Fit
with `Profiler(temporal="auto")` or a `temporal={...}` dict; detection returns no section for
cross-sectional data.

**`mutate` or `calibrate` exits 1 although it wrote a file.** The request was not fully
achieved (or calibration did not converge). The file holds the best result; read the summary,
then rerun with `--allow-partial` if it is acceptable.

**The LLM drafter ignores my request.** Without `ECTYPE_LLM_PROVIDER=anthropic` (and the `llm`
extra and `ANTHROPIC_API_KEY`), drafts use the offline rule-based provider, which understands
only simple phrasings. Unrecognised text gives an empty draft with an explanation.

## Known limitations

This is the full list for this release, each with what to do about it. The
[roadmap](../roadmap.md) says what is coming next, and [use cases](../use-cases.md) what
Ectype is and is not for.

**Pooled `__other__` labels appear in output.** Categories rarer than the policy's minimum
support are stored only as `__other__`, so generated data can contain that literal label. For a
categorical column whose dtype cannot hold the string (integer codes), pooled values become
null instead, counted in the generation manifest's `pooled_to_null`. A pseudonymised column
writes its pooled rows as fresh stand-in tokens instead.

```python
cities = ["Paris", "Lyon"] + [f"town_{i}" for i in range(30)]
p = np.r_[[0.5, 0.4], np.full(30, 0.1 / 30)]
people = pl.DataFrame({"city": rng.choice(cities, 1000, p=p), "x": rng.normal(size=1000)})
fp_city = ectype.fit(people)
print(fp_city.manifest.disclosure_diagnostics.pooled_categories)
print(ectype.Generator(fp_city).generate(1000, seed=1)["city"].value_counts().sort("city"))
```

```text
{'city': 28}
shape: (3, 2)
┌───────────┬───────┐
│ city      ┆ count │
│ ---       ┆ ---   │
│ str       ┆ u32   │
╞═══════════╪═══════╡
│ Lyon      ┆ 379   │
│ Paris     ┆ 528   │
│ __other__ ┆ 93    │
└───────────┴───────┘
```

If downstream code cannot handle `__other__`, map it after generation, use `research` inside a
trusted environment, or group rare labels yourself before fitting.

**Small tables are coarsened by policy.** Below 2,000 rows the profiler warns "small table (…
rows): stored quantiles are coarse by policy", the stored quantile grid is capped relative to
the row count, and more categories fall under the minimum support. Fidelity drops accordingly,
and tail targets in particular fail more often. This is deliberate: a fine-grained summary of a
small table comes close to describing its individual rows. A policy cannot make a small table
safe to describe; see [Privacy](12-privacy.md#what-the-measurements-do-and-do-not-show).

**The learned (neural) joint models are experimental.** The NumPy VAE runs everywhere.
Training a torch model needs the `[neural]` extra; generating from a trained one does not.

**Differential privacy is not wired into `Profiler`.** The DP mechanisms and the accountant are
tested building blocks, but no disclosure policy applies them during fitting. Fingerprints
fitted with `strict`, `standard` or `research` carry no formal privacy guarantee. See
[Privacy](12-privacy.md#differential-privacy-building-blocks).

**Conditional categoricals cannot be turned off from `Profiler`.** The dependence between
categorical columns is always modeled with conditional tables. This is rarely a problem, but it
means you cannot run that ablation from the public API.

**The Gaussian copula does not represent products of columns.** A column that is roughly the
product of two others (spend ≈ price × tenure) keeps that relationship under the default chain
model, but loses part of it under the Gaussian copula that `effort="fast"` fits (see the
example in [Validating](06-validating.md#reading-the-report)). Declare exact formulas as
derived columns.
