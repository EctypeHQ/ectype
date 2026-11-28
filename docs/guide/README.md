# Ectype user guide

This guide is for data scientists and engineers who use Ectype to fit fingerprints,
generate synthetic tables, validate them and watch datasets for drift. It does not cover the
internals; for those, see the [design document](../design.md) and the
[format specification](../format/README.md).

## How to read this guide

- **New to the tool?** Read [Installation](01-installation.md), the
  [Quickstart](02-quickstart.md) and [Concepts](03-concepts.md), in that order. Together they
  take about 20 minutes.
- **Doing a specific task?** Each page from 04 onwards is self-contained and starts from a small
  inline dataset, so you can jump straight to it.
- **Looking up a flag or a function?** Use the [CLI reference](14-cli-reference.md) and the
  [Python API reference](15-python-api.md).
- **Something looks wrong?** See [Troubleshooting](17-troubleshooting.md), which also lists the
  known limitations.
- **Only want to understand a table?** Fit it and read its
  [profile report](18-profile-report.md): one page that describes every column, how columns
  move together and what the policy did, made from the fingerprint alone.

Every Python and `ectype` example in this guide runs as written: the test suite
executes them (`tests/docs/test_guide_examples.py`). Outputs are pasted from real runs and
shortened where long; `…` marks a cut. Numbers in outputs (hashes, timings, distances) differ
from run to run and between versions.

Code blocks on one page build on each other: run them in order in one Python session.

## Contents

| Page | What it covers |
| --- | --- |
| [01 Installation](01-installation.md) | pip, the optional extras, supported Python versions, checking the install |
| [02 Quickstart](02-quickstart.md) | fit, save, generate, validate and compare in five minutes |
| [03 Concepts](03-concepts.md) | the fingerprint, sealed targets, disclosure policies, reproducibility, value conventions |
| [04 Profiling](04-profiling.md) | `Profiler` options, overrides, derived columns, constraints, joint models, diagnostics |
| [05 Generating](05-generating.md) | exact row counts, seeds, chunking, streaming, parallel runs, the run manifest, constraints |
| [06 Validating](06-validating.md) | reading the report, tolerances, the HTML report, holdouts, common failures |
| [07 Drift](07-drift.md) | `compare`, drift localisation, exit codes, drift checks in CI |
| [08 Calibration](08-calibration.md) | what calibration fixes, `calibrate()`, the convergence table |
| [09 Scenarios and authoring](09-scenarios-and-authoring.md) | mutate, merge, interpolate, extrapolate, specs, LLM-drafted scenarios |
| [10 Time series](10-time-series.md) | series, panels and events; temporal generation and validation |
| [11 Multi-table](11-multi-table.md) | related tables, foreign keys, cross-table constraints, `.dfpr` |
| [12 Privacy](12-privacy.md) | disclosure policies in depth, the attack suite, DP building blocks |
| [13 SQL and scale](13-sql-and-scale.md) | DuckDB sources, sketches, parallel generation, benchmark numbers |
| [14 CLI reference](14-cli-reference.md) | every command, every flag, exit codes |
| [15 Python API reference](15-python-api.md) | every public name with its signature |
| [16 File format](16-file-format.md) | what is inside a `.dfp` and how it is loaded |
| [17 Troubleshooting](17-troubleshooting.md) | FAQ and known limitations |
| [18 Profile report](18-profile-report.md) | one HTML page that describes a table, built from its fingerprint |
| [19 Using Ectype from an AI agent](19-agents-and-mcp.md) | calling the library or CLI from an agent's shell; the `ectype-mcp` server, with its seven tools and safety model |
| [20 Versions and compatibility](20-versions-and-compatibility.md) | package and format versions, what a newer or older engine does with a fingerprint, reproducibility across versions |
| [21 Data quality](21-data-quality.md) | six pillars of data quality scored from 0 to 100 at every fit, what each check flags, the formula, what is stored |

## Conventions

- `fp` is a `Fingerprint` and `df` a Polars `DataFrame`. Examples start with `import ectype`
  and call the package by its name (`ectype.fit`, `ectype.Generator`).
- The library works with Polars internally. It accepts pandas DataFrames, Arrow tables and file
  paths wherever it takes a table, and returns Polars DataFrames.
- Shell examples use the `ectype` command that pip installs. Use
  `python -m ectype.cli` if the command is not on your `PATH`.
