# Changelog

## 0.1.1 (2026-11-27)

A patch release: clearer messages, consistent exit codes, readable constraint names and one
authoring fix. Fitting and generation are unchanged: the same data, settings and seed give the
same model and the same rows as 0.1.0.

### Fixes
- A computed column in an authored spec (`"derived": {"total": "price * quantity"}`) no longer
  shows float noise such as 57.92999999999999: a float column computed by `+`, `-` and `*` from
  columns with known decimals is rounded to the decimals of its exact result (57.93). Values
  that were already exact are unchanged; divisions and expressions you round yourself are kept
  as written; a derived entry's new `decimals` key sets the rounding. Fingerprints fitted from
  data are not affected.
- The summary printed by `ectype validate` (and `ValidationReport.summary()`) is written for a
  reader who has not read the guide: each section says what it checked and whether it decides
  the result, distances and tolerances are spelled out, and the sealed verdict names its
  false-discovery rate as such (it was "FDR q"). Only the printed text changed: the JSON
  report, including its keys and `failure_reasons`, is as before.
- The type check (`mypy`) is clean on Python 3.11 as well as 3.12; continuous integration now
  runs it on every supported Python version.
- A misspelled option (`ectype generate fp.dfp --rows 10 --sed 3`) is now reported by the
  command itself: its usage, the unknown option and the closest valid one ("did you mean
  --seed?"), instead of the top-level usage. A misspelled required option is named as such
  rather than reported as missing. The exit code is still 2.
- Exit codes follow one rule in every command (guide page 14): 2 for a usage error or an input
  file that does not exist, 3 for anything else that goes wrong. Two cases changed: a bad option
  value found after parsing (`--seed -1`, `--shift amount=abc`, `--weights a,b`,
  `--correlation a,b=high`) now exits 2 instead of 3. An input that exists but cannot be read
  (a directory, a file that is not a valid table or JSON spec) or an output that cannot be
  written still exits 3, now with a one-line message that names the file instead of an internal
  error asking for `--debug`.
- Constraints have readable aliases derived from their rules: `start <= end` is
  `start_le_end`, the suggested identity `abs(total - price * quantity) <= 0.01` is
  `total_eq_price_times_quantity`. `ectype constraints` lists each constraint by its alias with
  the stored id in brackets, the profile report and the validation summary show them, and
  `--confirm` and `Fingerprint.confirm_constraint` accept an alias or an id
  (`Fingerprint.constraint_aliases()` and `constraint_id()` give the mapping). Nothing stored
  changes: the ids stay as they were, fingerprints from 0.1.0 get aliases too, and the JSON
  outputs still use the ids (the profile report's JSON gains an `alias` field).
- The summary printed by `ectype compare` (and `DriftReport.summary()`) uses the same plain
  wording: "4 of 86 statistics moved beyond sampling noise (sensitivity standard:
  false-discovery rate 0.05)", then the columns and pairs that moved most with their score and
  the number of statistics that moved. "No drift found" replaces "Drift none". Only the printed
  text changed; the JSON report is as before.

## 0.1.0 (2026-11-27)

The first public release of Ectype: a Python library and command-line tool that learns a
statistical fingerprint of a table, generates any number of synthetic rows from it, and
measures how faithful those rows are. Install it with `pip install ectype-data`; the import
name and the command are `ectype`. Python 3.11 to 3.13, on Linux, macOS and Windows, CPU only.

### The fingerprint
- A `.dfp` file holds everything needed to generate: canonical JSON, NumPy arrays and SHA-256
  checksums. Loading never runs code (no pickle, no `eval`) and fails closed on tampering and
  on malformed or oversized archives. The JSON Schema is published at
  `docs/format/manifest.schema.json`.
- The file format (0.4.0) is versioned separately from the package. A newer engine reads every
  fingerprint of the same major format version; a different major version is refused with a
  `VersionError`, and a newer minor version loads with a warning that names the fields the
  engine ignored. Saved fingerprints of each released format version (`tests/compat`) are
  loaded, reported and generated from on every test run. See guide page 20, *Versions and
  compatibility*.
- Every fit runs under a disclosure policy (`strict`, `standard` or `research`) that pools
  rare categories, caps the quantile grid, clips tails and leaves out rare combinations.

### Modeling
- Each column gets a marginal model chosen by held-out fit: normal, lognormal, gamma, beta,
  uniform, Poisson, negative binomial, categorical, mixed (point masses, round-number heaping
  and value granularity), and policy-limited empirical with parametric tails.
- The default joint model is the **chain copula**: a sequence of conditional trees, each column
  modeled on the columns before it. A work budget keeps its fit short on very wide or tall
  tables: once the remaining columns would exceed it, their trees choose among their
  best-screened earlier columns (at least 16), and if needed fewer rows are used (at least
  20,000). The budget counts work, not seconds, so what it limits does not depend on the
  machine.
- `effort="fast" | "balanced" | "best"` (`ectype profile --effort`) chooses by time: the
  Gaussian copula, the chain copula within its budget (the default), or the chain copula in
  full. `joint=` names a model instead: the Gaussian, forest, Gaussian mixture or truncated
  R-vine copula, or the independent baseline. `joint="auto"` fits five models starting from
  the chain, scores a generated sample from each on the calibration targets and the energy
  distance (never the sealed targets), and keeps the chain unless another is no worse on both
  and clearly better on one. The model, why it was chosen and any limit applied are in
  `fp.diagnostics["joint"]` and in the output of `ectype profile`.
- Mixed types, nulls and categories are modeled jointly (randomized PIT, frequency intervals,
  missingness indicators), with conditional tables for category-to-category dependence.
- Optional learned joint models: a NumPy VAE, and torch training with the `neural` extra.

### Relationships that hold by construction
- **Orderings** (`start <= end`): modeled as a non-negative gap where the gap does not depend
  on its base, and otherwise redrawn from the later column's marginal truncated at the bound.
  Same-day ties are kept.
- **Computed columns:** identities (`total = quantity * price`) and pure functions of another
  column (calendar parts of a date, fiscal years, bands, values modulo a period) are computed
  from the generated values. The expression grammar has `quarter`, `weekday`, `week`,
  `fiscal_year`, `lookup` and `step` for declaring them by hand.
- **Sums and shares:** totals and their parts, of any width (several partitions, nested
  totals, percentages that add up to 100), add up on every row, in whole units where the
  source is whole.
- **Entity groups:** when every value of a key has one value of another column (a company's
  phone number and city), a generated entity carries the same attributes on every row.
- **Reference keys:** a repeating key to another record is generated as fresh keys, grouped as
  the source's are, and never as a key of the source.
- **Weekly calendars:** generated dates keep their column's share of rows per weekday.
- One rule decides whether a relationship holds despite dirty rows, for all of the above: at
  most 0.5% of the rows may break it, or up to 2% when the exceptions are isolated. The
  column's notes say how many source rows break it and what generation does with them.
- `Profiler(structure="auto" | "confirmed" | "off")` chooses which relationships are found,
  and `ectype inspect` lists them. Inferred constraints are suggestions with
  multiplicity-aware confidence, and bind only once you confirm them.

### Privacy
- Columns that look personal (by column-name tokens such as `name`, `phone`, `email` and
  `address`, and by value patterns such as e-mail addresses and phone numbers) are
  **pseudonymised** by default under `strict`, `standard` and custom policies: modeled as
  categories, with stand-in tokens in place of every label, in the fingerprint and in the
  output. `overrides={"col": {"role": "feature"}}` keeps a column's real labels; `research`
  keeps them by default.
- Unique identifiers are regenerated, never copied.
- An attack suite (`run_privacy_suite`): membership inference, distance to closest record and
  attribute inference, judged against null distributions. `PrivacyReport.risk_level` and
  `PrivacyReport.risk_reasons` are properties: the overall level, and each indicator above
  `low` with its value and the threshold it crossed.
- Differential-privacy building blocks (the analytic Gaussian mechanism) with a privacy-budget
  accountant.

### Generation
- Exact row counts, deterministic output per seed and chunk size, constraints enforced by
  derivation, rejection or repair, streaming Parquet and CSV output, and parallel generation
  that writes the same file as sequential generation. Each run records a manifest with the
  fingerprint hash, the seed, the engine and dependency versions, and enforcement counts.

### Validation, drift and calibration
- `validate` reports calibration targets (seen by the optimizer), sealed targets (committed
  by hash at fit time and never seen by it) and an optional real holdout in separate
  sections, with verdicts that allow for sampling noise across many targets. A standalone
  HTML report, and exit codes for CI.
- `compare` measures drift between two fingerprints with no data and no generation, localises
  it to columns and pairs, and fails closed when a comparison is inconclusive.
- `calibrate` corrects the distortion that constraints, missingness and rounding introduce,
  reading calibration targets only.

### Profile report
- `ectype report data.dfp` and `ectype.report(fp)` write one self-contained HTML page that
  describes a table: each column's distribution, how columns move together, the structure the
  engine found, what the disclosure policy did, and alerts. It is built from the fingerprint
  alone, so its size does not grow with the data. Given a table, `ectype report` fits it first.
- `ectype report a.dfp b.dfp` (or `ectype.reporting.compare_report`) writes a comparison page
  of what drifted between two fingerprints.
- A size budget (5 MB by default, `--max-bytes`), and `--columns` for a selection.

### Beyond single tables
- Time series: regular series (trend, seasonality, AR), panels, and event processes (Poisson,
  renewal, Hawkes, calendar effects).
- Multi-table schemas (`.dfpr`) with full referential integrity and cross-table constraints.
- Scenarios: `mutate`, `merge`, `interpolate` and `extrapolate`, each reporting what it
  achieved against what was asked; fingerprints built from a spec with no source data; and an
  optional LLM drafter for scenario requests, with an offline rule-based drafter included.
- DuckDB SQL sources with read-only guards, and mergeable sketches for out-of-core profiling.
- CLI commands: `profile`, `inspect`, `constraints`, `generate`, `validate`, `compare`,
  `calibrate`, `timeseries`, `mutate`, `merge`, `author`, `relational`, `schema` and `report`.

### Good to know
- **The PyPI name is `ectype-data`.** Install with `pip install ectype-data`, then
  `import ectype` and use the `ectype` command.
- **Two scenario changes take `effort="fast"`.** Shifts, scales, category shares, missing
  rates of columns that have nulls, drift and merges work whatever the joint model. Setting a
  correlation directly, adding missing values to a column that has none, and calibrating
  pairwise dependence edit a Gaussian copula's correlation matrix, so they take a fingerprint
  fitted with `effort="fast"` (or `joint="gaussian_copula"`). On the default model they raise
  `ScenarioError`, with a message that names the Gaussian copula.
- **Fingerprints are larger with the chain model,** because its trees are stored: about twice the
  size of a Gaussian-copula fingerprint of the same table (1.6 and 1.9 times on two
  5,000-row tables).
  `effort="fast"` writes the smallest file.
- In a multi-table fit, child tables use the Gaussian copula, because their rows are drawn
  from its conditional given the parent's values.
