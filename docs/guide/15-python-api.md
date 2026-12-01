# Python API reference

Every name exported by `ectype` (its `__all__`), with the signature reported by
`inspect.signature` and a one-line description. Imports are lazy: `import ectype` is fast, and each name loads its module on first use.

Names are grouped by task. Methods of the main classes and the most useful names from
submodules follow the main table.

## Core loop

### `Profiler`

```text
Profiler(policy: 'str | DisclosurePolicySpec | None' = 'standard', *, sealed_fraction: 'float' = 0.3, seed: 'int' = 0, overrides: 'dict[str, dict[str, Any]] | None' = None, constraints: 'Iterable[str | Mapping[str, Any] | ConstraintSpec] | None' = None, derived: 'Mapping[str, str] | None' = None, joint: 'str | None' = None, name: 'str' = 'dataset', max_pairs: 'int' = 200, suggest_constraints: 'bool' = True, temporal: 'str | Mapping[str, Any] | Any | None' = None, suggest_temporal: 'bool' = True, structure: 'str' = 'auto', entities: 'Mapping[str, Iterable[str]] | None' = None, joint_options: 'Mapping[str, Any] | None' = None, effort: 'str' = 'balanced', coordinates: 'str | Iterable[tuple[str, str]]' = 'auto', rare_stand_ins: 'str' = 'expand', email_domains: 'str' = 'replace', copies: 'str' = 'auto', row_limit: 'int | None | str' = 'default', progress: 'ProgressCallback | None' = None, quality: 'str' = 'auto') -> 'None'
```

Learn a fingerprint from a source table. See [Profiling](04-profiling.md).

### `fit`

```text
fit(data: 'Any', *, name: 'str' = 'dataset', **kwargs: 'Any') -> 'Fingerprint'
```

Shortcut for `Profiler(name=name, **kwargs).fit(data)`. `name` is the dataset name recorded in the
manifest; `"dataset"` unless you pass one, also when `data` is a file path (a file's name is not
stored, because it can name a client or a project).

### `load`

```text
load(path: 'str') -> 'Fingerprint'
```

Load a `.dfp` with full integrity checks (checksums, schema, version, seal hash).

### `Fingerprint`

```text
Fingerprint(manifest: 'Manifest', arrays: 'ArrayStore' = <factory>, calibration: 'TargetSet' = <factory>, _sealed_bytes: 'bytes' = b'', diagnostics: 'dict[str, Any]' = <factory>) -> None
```

The fingerprint: manifest, arrays, calibration targets and the committed seal. Create it with `Profiler.fit` or `load`, not directly.

| Member | Description |
| --- | --- |
| `load(path: 'str \| os.PathLike[str]') -> 'Fingerprint'` | Load and fully validate a `.dfp` (same as `ectype.load`). |
| `save(self, path: 'str \| Path') -> 'Path'` | Write a deterministic `.dfp`; returns the path. |
| `content_hash(self) -> 'str'` | Identity of the fingerprint's content (ignores creation timestamp and arrays that nothing references, which are not saved; covers the library versions the fit recorded in `provenance.dependencies`). |
| `confirm_constraint(self, constraint_id: 'str') -> 'Fingerprint'` | Promote a suggested constraint to a confirmed hard constraint (returns a copy). |
| `suggested_constraints  (property)` | Inferred constraints with evidence; never enforced until confirmed. |
| `quality  (property)` | The data quality analysis of the source table stored in the fingerprint (`ectype.quality.QualityReport`: six pillar scores and the findings; ADR-0027), or `None` when it holds none. See [Data quality](21-data-quality.md). |
| `temporal_suggestions  (property)` | Panels, per-entity event sequences or a series the profiler found and did not apply (`ectype.temporal.suggest.TemporalSuggestion`, strongest evidence first; ADR-0020). Confirm one by fitting again: `Profiler(temporal=fp.temporal_suggestions[0])`. |
| `open_seal(self) -> 'TargetSet'` | Decode sealed targets (validation only). Verifies the committed hash. |
| `calibration_view(self) -> 'CalibrationView'` | The model and calibration targets only, without the seal (what `calibrate` sees). |
| `copy(self) -> 'Fingerprint'` | An independent copy. |
| `mutate(self, **changes: 'Any') -> 'Fingerprint'` | Return a mutated copy (see `ectype.scenarios.mutate` for the full `ScenarioResult` with achieved values and collateral diagnostics). |
| `merge(self, *others: 'Fingerprint', weights: 'list[float] \| None' = None) -> 'Fingerprint'` | Shortcut for `ectype.merge([self, *others], weights)`. |

### `Generator`

```text
Generator(fp: 'Fingerprint', plan: 'Plan | None' = None) -> 'None'
```

Generate rows from a fingerprint. See [Generating](05-generating.md).

| Member | Description |
| --- | --- |
| `from_fingerprint(fp_or_path: 'Fingerprint \| str \| Path') -> 'Generator'` | Build a generator from a `Fingerprint` or a `.dfp` path. |
| `generate(self, n: 'int', seed: 'int \| None' = None, *, chunk_size: 'int \| None' = None) -> 'pl.DataFrame'` | Generate exactly `n` rows. Sets `last_manifest`. |
| `generate_to(self, path: 'str \| Path', n: 'int', seed: 'int \| None' = None, *, chunk_size: 'int \| None' = None, format: 'str \| None' = None) -> 'GenerationManifest'` | Stream `n` rows to a Parquet or CSV file chunk by chunk (bounded memory). |
| `iter_chunks(self, n: 'int', seed: 'int \| None' = None, *, chunk_size: 'int \| None' = None) -> 'Iterator[pl.DataFrame]'` | Yield the output in chunks (memory bounded by `chunk_size`). |
| `generate_chunk(self, i: 'int', n: 'int', seed: 'int \| None' = None, *, chunk_size: 'int \| None' = None) -> 'tuple[pl.DataFrame, _RunStats]'` | Generate chunk `i` of an `n`-row run exactly as the sequential generator would. |

### `validate`

```text
validate(fp: 'Fingerprint', synthetic: 'Any', *, holdout: 'Any' = None, seed: 'int' = 0, include_multivariate: 'bool' = True, expected_rows: 'int | None' = None, sensitivity: 'str | float' = 'standard') -> 'ValidationReport'
```

Validate a synthetic table against a fingerprint. See [Validating](06-validating.md).

### `ValidationReport`

```text
ValidationReport(header: 'dict[str, Any]', structural: 'list[Check]', constraints: 'list[ConstraintResult]', calibration: 'Section', sealed: 'Section', holdout: 'Section | None' = None, title: 'str' = 'Validation report', sealed_decision: 'dict[str, Any] | None' = None) -> None
```

Result of `validate`: structural, constraints, calibration, sealed and holdout sections.

| Member | Description |
| --- | --- |
| `passed  (property)` | Structure ok, no hard-constraint violation and every sealed target within tolerance. |
| `sections  (property)` | `{'calibration': Section, 'sealed': Section, 'holdout': Section}` (holdout only when given). |
| `fidelity_gap  (property)` | Calibration minus sealed: pass rate and median distance/tolerance. |
| `failure_reasons(self) -> 'list[str]'` | Why the report failed, as readable strings. |
| `summary(self) -> 'str'` | Compact console text. |
| `to_dict(self, verbose: 'bool' = False) -> 'dict[str, Any]'` | The report as JSON-safe data; `verbose=True` adds every target result. |
| `to_json(self, path: 'str \| Path', *, verbose: 'bool' = False) -> 'Path'` | Write the report as JSON. |
| `to_html(self, path: 'str \| Path') -> 'Path'` | Write a self-contained HTML report. |

### `compare`

```text
compare(a: 'Fingerprint', b: 'Fingerprint', *, seed: 'int' = 0, sensitivity: 'str | float' = 'standard') -> 'DriftReport'
```

Drift between two fingerprints, no data needed. See [Drift](07-drift.md).

### `DriftReport`

```text
DriftReport(header: 'dict[str, Any]', schema: 'dict[str, Any]', policy_warnings: 'list[str]', targets: 'list[TargetResult]', sections: 'dict[str, str]', unmatched: 'dict[str, list[str]]', errors: 'list[dict[str, str]]' = <factory>, title: 'str' = 'Drift report', p_values: 'dict[str, float]' = <factory>, noise_thresholds: 'dict[str, float]' = <factory>, sensitivity: 'str' = 'standard', q: 'float' = 0.05) -> None
```

Result of `compare`: drifted targets, schema drift, localisation rankings.

| Member | Description |
| --- | --- |
| `drifted  (property)` | True when any target drifted or the schema changed. |
| `passed  (property)` | True only when no drift was found *and* every matched target could be compared (mirrors the validation report surface; errors fail closed). |
| `inconclusive  (property)` | True when some matched targets could not be compared (see `errors`). |
| `column_ranking(self) -> 'list[dict[str, Any]]'` | Columns ranked by normalised exceedance, worst first. |
| `pair_ranking(self) -> 'list[dict[str, Any]]'` | Column pairs ranked by normalised exceedance, worst first. |
| `summary(self) -> 'str'` | Compact console text. |
| `to_json(self, path: 'str \| Path', *, verbose: 'bool' = False) -> 'Path'` | Write the report as JSON. |
| `to_html(self, path: 'str \| Path') -> 'Path'` | Write a self-contained HTML report. |

## Calibration and scenarios

### `calibrate`

```text
calibrate(fp: 'Fingerprint', *, budget_iterations: 'int' = 10, n_samples: 'int | None' = None, seed: 'int' = 0, tolerance_scale: 'float' = 1.0, time_budget_s: 'float' = 120.0) -> 'CalibrationResult'
```

Correct post-processing distortion using calibration targets only. See [Calibration](08-calibration.md).

### `mutate`

```text
mutate(fp: 'Fingerprint', *, column: 'str | None' = None, shift: 'Any' = None, scale: 'Any' = None, mean_multiplier: 'Any' = None, correlation: 'Any' = None, category_probs: 'Any' = None, missing_rate: 'Any' = None, drift: 'Any' = None, seasonality_strength: 'Any' = None, temporal: 'str | None' = None, preserve_dependencies: 'bool' = True, seed: 'int' = 0, n_sample: 'int' = 20000) -> 'ScenarioResult'
```

Return a changed copy of a fingerprint with diagnostics (`ScenarioResult`). See [Mutate](09-scenarios-and-authoring.md#mutate).

### `merge`

```text
merge(fps: 'Sequence[Fingerprint]', weights: 'Sequence[float] | None' = None, *, seed: 'int' = 0, n_sample: 'int' = 20000, name: 'str | None' = None, _op: 'str' = 'merge', _extra: 'dict[str, Any] | None' = None) -> 'Fingerprint'
```

Population mixture of compatible fingerprints. See [Merge and interpolate](09-scenarios-and-authoring.md#merge-and-interpolate).

### `FingerprintBuilder`

```text
FingerprintBuilder(name: 'str' = 'authored', *, description: 'str | None' = None) -> 'None'
```

Build a fingerprint from stated distributions, with no source data. See [Schema-driven authoring](09-scenarios-and-authoring.md#schema-driven-authoring).

## Time series

### `generate_temporal`

```text
generate_temporal(fp: 'Fingerprint', request: 'TemporalRequest | dict[str, Any] | None' = None, seed: 'int | None' = None, **request_kwargs: 'Any') -> 'pl.DataFrame'
```

Time-ordered output from a fingerprint's temporal section. See [Time series](10-time-series.md).

### `validate_temporal`

```text
validate_temporal(fp: 'Fingerprint', synthetic: 'pl.DataFrame') -> 'dict[str, Any]'
```

Evaluate the stored temporal targets on time-ordered output.

## Multi-table

### `RelationalSchema`

```text
RelationalSchema(*, tables: dict[str, str], relationships: list[ectype.relational.schema.Relationship] = <factory>) -> None
```

Tables and their primary keys, plus foreign-key relationships. See [Multi-table](11-multi-table.md).

### `Relationship`

```text
Relationship(*, parent: str, parent_key: str, child: str, child_fk: str) -> None
```

One parent-to-many-children foreign key.

### `RelationalProfiler`

```text
RelationalProfiler(schema: 'RelationalSchema | Mapping[str, Any]', policy: 'str | DisclosurePolicySpec | None' = 'standard', *, seed: 'int' = 0, per_table_kwargs: 'Mapping[str, Mapping[str, Any]] | None' = None, k_parent_features: 'int' = 3, cross_constraints: 'Iterable[CrossTableConstraint | Mapping[str, Any]] | None' = None, stratify_counts: 'bool' = True) -> 'None'
```

Fit a `RelationalFingerprint` from a dict of tables.

### `RelationalFingerprint`

```text
RelationalFingerprint(section: 'RelationalSection', fingerprints: 'dict[str, Fingerprint]' = <factory>) -> None
```

Per-table fingerprints plus the relational section; saved as `.dfpr`.

### `RelationalGenerator`

```text
RelationalGenerator(rfp: 'RelationalFingerprint') -> 'None'
```

Generate related tables with referential integrity by construction.

### `validate_relational`

```text
validate_relational(rfp: 'RelationalFingerprint', synthetic_tables: 'dict[str, Any]', *, seed: 'int' = 0, association_tolerance: 'float' = 0.1, count_tolerance: 'float' = 0.15, per_table: 'bool' = True) -> 'RelationalReport'
```

Validate related tables: integrity, child counts, associations, cross-table constraints, per-table reports.

## Privacy and IO

### `run_privacy_suite`

```text
run_privacy_suite(fp_or_generator: 'Any', train: 'pl.DataFrame', holdout: 'pl.DataFrame', *, sensitive: 'list[str] | None' = None, quasi_ids: 'list[str] | None' = None, n_synthetic: 'int | None' = None, seed: 'int' = 0, max_rows: 'int' = 5000, n_bootstrap: 'int' = 200, exclude: 'Sequence[str]' = ()) -> 'PrivacyReport'
```

Run the empirical privacy attacks and return a `PrivacyReport`: `risk_level` (`low`, `elevated`
or `high`) and `risk_reasons` (one line per indicator above `low`) are properties, and
`summary()`, `to_dict()`, `to_json()` and `to_html()` render it. See [Privacy](12-privacy.md).

### `read_table`

```text
read_table(source: 'Any', *, columns: 'str | Sequence[str] | None' = None, format: 'str | None' = None) -> 'pl.DataFrame'
```

Load a path, pandas or Polars frame or Arrow table as a Polars DataFrame.

### `write_table`

```text
write_table(df: 'pl.DataFrame | pl.LazyFrame', path: 'str | os.PathLike[str]', *, format: 'str | None' = None) -> 'Path'
```

Write a frame to Parquet, CSV or Arrow IPC, by extension unless `format` is given.

### `manifest_json_schema`

```text
manifest_json_schema() -> 'dict[str, Any]'
```

The published JSON Schema of `manifest.json`.

## Profile report

### `report`

```text
report(source: 'Fingerprint | str | os.PathLike[str]', *, detail: 'str' = 'auto', columns: 'Sequence[str] | None' = None, max_bytes: 'int' = 5000000, title: 'str | None' = None, display_name: 'str | None' = None) -> 'ProfileReport'
```

The one-page HTML profile report of a fingerprint, or of the `.dfp` at a path, built from the fingerprint alone. `detail="auto"` draws full column cards up to 200 columns, compact ones up to 1,000 and a list beyond, one level lower while the page is over `max_bytes`; `"full"`, `"compact"` or `"list"` is drawn as asked. `columns` reports on a selection. `display_name` is the name shown when the fingerprint has no name of its own (stored as `dataset`); for a `.dfp` path it defaults to the file's name. Display only: nothing is stored. Raises `ValueError` for an unknown `detail` or column and a `max_bytes` below 100,000. See [Profile report](18-profile-report.md).

### `ProfileReport`

```text
ProfileReport(view: 'ReportView', alerts: 'list[Alert]' = <factory>, detail: 'str' = 'full', warnings: 'list[str]' = <factory>, title: 'str | None' = None, notices: 'list[str]' = <factory>) -> None
```

What `report` returns: the view the page is drawn from (`view`, plain data), its `alerts`, the level of detail drawn (`detail`) and the sentences about how the page was fitted to its budget (`warnings`).

| Member | Description |
| --- | --- |
| `summary(self, *, warnings: 'bool' = True) -> 'str'` | The short terminal summary, then one `warning:` line per warning. |
| `to_html_string(self) -> 'str'` | The page as one HTML document (rendered once). |
| `to_html(self, path: 'str \| os.PathLike[str]') -> 'Path'` | Write the page; creates parent folders. |
| `to_dict(self) -> 'dict[str, Any]'` | The view, alerts and warnings as plain data (strict JSON). |
| `to_json(self, path: 'str \| os.PathLike[str]', *, indent: 'int' = 2) -> 'Path'` | Write `to_dict()` as JSON. |
| `size_bytes  (property)` | Size of the page in UTF-8 bytes. |

### `ectype.reporting.compare_report`

```text
compare_report(a: 'Fingerprint | str | os.PathLike[str]', b: 'Fingerprint | str | os.PathLike[str]', *, sensitivity: 'str | float' = 'standard', max_bytes: 'int' = 5000000, title: 'str | None' = None) -> 'ComparisonReport'
```

The comparison report of two fingerprints (or `.dfp` paths): `a` is the reference, `b` is compared with it. The decision of what drifted is the one `compare` makes, with the same `sensitivity`; the page draws both fingerprints on one axis for every column that changed. While the page is over `max_bytes`, only the most changed columns are drawn with a chart. Imported from `ectype.reporting`. Raises `ValueError` for an unknown `sensitivity` and a `max_bytes` below 100,000. See [Compare two fingerprints](18-profile-report.md#compare-two-fingerprints).

### `ectype.reporting.ComparisonReport`

```text
ComparisonReport(view: 'DriftView', warnings: 'list[str]' = <factory>, charted: 'int | None' = None, title: 'str | None' = None) -> None
```

What `compare_report` returns: the view the page is drawn from (`view`, a `DriftView`: the two views and what moved between them), the sentences about how the page was fitted to its budget (`warnings`) and the number of changed columns drawn with a chart when the budget cut it (`charted`, `None` when all are).

| Member | Description |
| --- | --- |
| `verdict  (property)` | `"drift"`, `"none"` or `"inconclusive"`. |
| `summary(self, *, warnings: 'bool' = True) -> 'str'` | The short terminal summary, then one `warning:` line per warning. |
| `to_html_string(self) -> 'str'` | The page as one HTML document (rendered once). |
| `to_html(self, path: 'str \| os.PathLike[str]') -> 'Path'` | Write the page; creates parent folders. |
| `to_dict(self) -> 'dict[str, Any]'` | The view and warnings as plain data (strict JSON). |
| `to_json(self, path: 'str \| os.PathLike[str]', *, indent: 'int' = 2) -> 'Path'` | Write `to_dict()` as JSON. |
| `size_bytes  (property)` | Size of the page in UTF-8 bytes. |

## Data quality

### `ectype.quality.QualityReport`

What `Fingerprint.quality` returns: the data quality analysis stored in the fingerprint
(ADR-0027). `pillars` (each a `Pillar`: `name`, `title`, `question`, `status`, `score` from 0
to 100 or `None` with the `reason`, the score's inputs `R`, `C`, `E`, `K`, its `findings` and
`checks`), `findings` (each a `Finding`: `pillar`, `check`, `label`, `basis`, `weight`,
`columns`, `count` or `None` with `below` when the policy writes "fewer than N", `of`, `share`,
`points`, `text`), `rows`, `rows_checked`, `min_count`, `policy`, `lowest` (the lowest pillar
and its score) and `findings_not_listed`.

| Member | Description |
| --- | --- |
| `summary(self, top: 'int' = 3) -> 'str'` | The six scores and the `top` findings that cost the most points, as text. |
| `top(self, n: 'int' = 3) -> 'list[Finding]'` | The `n` scored findings that cost the most points. |
| `pillar(self, name: 'str') -> 'Pillar \| None'` | One pillar by name. |
| `for_column(self, name: 'str') -> 'list[Finding]'` | The findings about one column. |
| `scores  (property)` | `{pillar: score or None}`. |
| `to_dict(self) -> 'dict[str, Any]'` | The stored record, as JSON-ready data. |

### `ectype.quality.from_fingerprint`

```text
from_fingerprint(fp: 'Fingerprint') -> 'QualityReport | None'
```

The analysis stored in `fp` (the same as `fp.quality`), or `None`.

### `ectype.quality.details`

```text
details(data: 'Any', fp: 'Fingerprint', path: 'Any', **kwargs: 'Any') -> 'Any'
```

Read the table again and write a local HTML page (`ectype.quality.examples.write_details`) of example rows and values for each finding of
`fp.quality`; returns the path. The page holds values from the data, says so at the top, and is
not for sharing; nothing of it enters the fingerprint. See [Data quality](21-data-quality.md).

## Versions

### `FORMAT_VERSION`

```text
FORMAT_VERSION = '0.5.0'
```

The `.dfp` format version this engine writes.

### `__version__`

```text
__version__ = '0.3.2'
```

The package version.

## Errors

### `EctypeError`

```text
class EctypeError(Exception)
```

Base class of every library error.

### `FingerprintError`

```text
class FingerprintError(EctypeError)
```

A fingerprint is invalid, corrupt, tampered with or unsupported.

### `IntegrityError`

```text
class IntegrityError(FingerprintError)
```

A checksum or cross-reference check failed while loading.

### `VersionError`

```text
class VersionError(FingerprintError)
```

The fingerprint's format version is not supported by this engine.

### `UnsupportedFeatureError`

```text
class UnsupportedFeatureError(VersionError)
```

The fingerprint requires features this engine does not know (`manifest.requires`,
[ADR-0028](../adr/0028-required-features.md)). `features` lists them, `written_by` and
`format_version` say which engine and format wrote the file; read it with that version or
later.

### `PolicyError`

```text
class PolicyError(EctypeError)
```

A disclosure policy is invalid or would be violated.

### `ProfilingError`

```text
class ProfilingError(EctypeError)
```

Profiling failed on the supplied data (for example an empty table).

### `ExpressionError`

```text
class ExpressionError(EctypeError)
```

An expression failed to parse or type-check; carries a `position`.

### `ConstraintError`

```text
class ConstraintError(EctypeError)
```

Constraints are contradictory or cannot be satisfied within budget.

### `GenerationError`

```text
class GenerationError(EctypeError)
```

Generation could not produce the requested output (for example the rejection budget ran out).

### `ScenarioError`

```text
class ScenarioError(EctypeError)
```

A requested scenario is infeasible or invalid.

## Useful names in submodules

These are not re-exported at the top level; import them from their module.

| Name | Signature | Description |
| --- | --- | --- |
| `ectype.generation.parallel.generate_parallel` | `generate_parallel(fp_or_path: 'Fingerprint \| str \| Path', n: 'int', seed: 'int \| None' = None, *, chunk_size: 'int \| None' = None, workers: 'int' = 2, path: 'str \| Path', format: 'str \| None' = None, tmp_dir: 'str \| Path \| None' = None, threads_per_worker: 'int \| None' = 1) -> 'GenerationManifest'` | Multiprocess generation; writes the same file as `Generator.generate_to` for any worker count. |
| `ectype.scenarios.interpolate` | `interpolate(a: 'Fingerprint', b: 'Fingerprint', t: 'float', **kwargs: 'Any') -> 'Fingerprint'` | Population interpolation: `merge([a, b], [1 - t, t])`. |
| `ectype.scenarios.extrapolate` | `extrapolate(fp: 'Fingerprint', *, seed: 'int' = 0, **request: 'Any') -> 'ExtrapolationResult'` | Simulate a future period from a temporal section; returns data and assumptions. |
| `ectype.authoring.build_from_spec` | `build_from_spec(spec: 'Mapping[str, Any]', **build: 'Any') -> 'Fingerprint'` | Build a fingerprint from a spec dict. |
| `ectype.temporal.TemporalRequest` | `TemporalRequest(*, mode: Literal['new_period', 'resample'] = 'new_period', start: datetime.datetime \| datetime.date \| None = None, end: datetime.datetime \| datetime.date \| None = None, periods: Annotated[int \| None, Ge(ge=1)] = None, freq: str \| None = None, count_policy: Literal['fixed', 'natural'] = 'fixed', n_rows: Annotated[int \| None, Ge(ge=1)] = None, n_entities: Annotated[int \| None, Ge(ge=1)] = None, warmup_periods: Annotated[int, Ge(ge=0)] = 0) -> None` | The temporal generation request (window, cadence, entities, count policy). |
| `ectype.temporal.detect_temporal_shape` | `detect_temporal_shape(df: 'pl.DataFrame', time_col: 'str \| None' = None, entity_col: 'str \| None' = None) -> 'TemporalShape'` | Classify a table as series, panel, events or cross-sectional. |
| `ectype.relational.infer_relationships` | `infer_relationships(tables: 'dict[str, pl.DataFrame]', *, min_inclusion: 'float' = 0.99, require_name_match: 'bool' = True, primary_keys: 'dict[str, str] \| None' = None) -> 'list[RelationshipSuggestion]'` | Suggest foreign keys between tables. |
| `ectype.relational.CrossTableConstraint` | `CrossTableConstraint(*, id: str, child: str, expression: str, description: str \| None = None) -> None` | A hard rule over a child row joined with its parent row. |
| `ectype.relational.load_relational` | `load_relational(path: 'str \| os.PathLike[str]') -> 'RelationalFingerprint'` | Load a `.dfpr` with full integrity checks. |
| `ectype.io.sql.read_sql` | `read_sql(query_or_table: 'str \| Path', *, connection: 'Any' = None, database: 'str \| Path \| None' = None, sample_rows: 'int \| None' = None, seed: 'int' = 0) -> 'pl.DataFrame'` | Read-only DuckDB query, table or file into Polars, optionally sampled. |
| `ectype.io.sql.profile_sql` | `profile_sql(query_or_table: 'str \| Path', *, connection: 'Any' = None, database: 'str \| Path \| None' = None, sample_rows: 'int \| None' = 100000, seed: 'int' = 0, **profiler_kwargs: 'Any') -> 'Fingerprint'` | Read a sampled SQL source and fit a fingerprint. |
| `ectype.io.to_pandas` | `to_pandas(df: 'Any') -> 'pandas.DataFrame'` | Convert a Polars frame to pandas (needs the `pandas` extra). |
| `ectype.profiling.sketches.stream_profile` | `stream_profile(source: 'str \| Path \| pl.LazyFrame \| pl.DataFrame', columns: 'Sequence[str] \| None' = None, batch_size: 'int' = 100000, *, k: 'int' = 800, hll_p: 'int' = 12, seed: 'int' = 0) -> 'dict[str, ColumnSketch]'` | One-pass, bounded-memory column sketches over a file or LazyFrame. |
| `ectype.privacy.membership_inference` | `membership_inference(train: 'pl.DataFrame', holdout: 'pl.DataFrame', synthetic: 'pl.DataFrame', seed: 'int' = 0, *, max_rows: 'int' = 5000, n_bootstrap: 'int' = 200, exclude: 'Sequence[str]' = ()) -> 'MIAResult'` | Distance-based membership-inference attack. |
| `ectype.privacy.nn_distance_ratio` | `nn_distance_ratio(train: 'pl.DataFrame', holdout: 'pl.DataFrame', synthetic: 'pl.DataFrame', seed: 'int' = 0, *, max_rows: 'int' = 5000, exclude: 'Sequence[str]' = (), n_permutations: 'int' = 200) -> 'DCRResult'` | Distance-to-closest-record comparison, train versus holdout. |
| `ectype.privacy.attribute_inference` | `attribute_inference(train: 'pl.DataFrame', holdout: 'pl.DataFrame', synthetic: 'pl.DataFrame', sensitive: 'list[str]', quasi_ids: 'list[str] \| None' = None, seed: 'int' = 0, *, k: 'int' = 1, max_rows: 'int' = 5000, exclude: 'Sequence[str]' = ()) -> 'AttributeInferenceResult'` | Nearest-neighbour attribute-inference attack. |
| `ectype.privacy.PrivacyAccountant` | `PrivacyAccountant(epsilon: 'float', delta: 'float' = 0.0, log: 'list[dict[str, Any]]' = <factory>, adjacency: 'str' = 'add/remove one row; row count n treated as public', _tol: 'float' = 1e-12) -> None` | Sequential-composition budget for the DP building blocks. |
| `ectype.privacy.dp_categorical` | `dp_categorical(counts: 'np.ndarray', epsilon: 'float', rng: 'np.random.Generator', *, accountant: 'PrivacyAccountant \| None' = None, label: 'str \| None' = None) -> 'np.ndarray'` | ε-DP category probabilities (Laplace). |
| `ectype.privacy.dp_quantiles` | `dp_quantiles(x: 'np.ndarray', levels: 'np.ndarray', epsilon: 'float', bounds: 'tuple[float, float]', rng: 'np.random.Generator', *, n_bins: 'int' = 64, accountant: 'PrivacyAccountant \| None' = None, label: 'str \| None' = None) -> 'np.ndarray'` | ε-DP quantiles over public bounds (Laplace). |
| `ectype.privacy.dp_correlation` | `dp_correlation(z: 'np.ndarray', epsilon: 'float', rng: 'np.random.Generator', *, delta: 'float' = 1e-06, clip: 'float \| None' = None, accountant: 'PrivacyAccountant \| None' = None, label: 'str \| None' = None) -> 'np.ndarray'` | (ε, δ)-DP correlation matrix (analytic Gaussian mechanism). |
| `ectype.llm.ScenarioDraft` | `ScenarioDraft(text: 'str', target: 'str', payload: 'dict[str, Any]', errors: 'list[str]' = <factory>, notes: 'list[str]' = <factory>, diff: 'list[dict[str, Any]]' = <factory>, explanation: 'str \| None' = None, provider: 'str' = '', fingerprint_hash: 'str \| None' = None, raw: 'dict[str, Any] \| None' = None, applied: 'bool' = False) -> None` | A validated, unexecuted scenario drafted from text. |
| `ectype.llm.RuleBasedProvider` | `RuleBasedProvider()` | Offline, deterministic drafting provider. |
| `ectype.llm.AnthropicProvider` | `AnthropicProvider(model: 'str \| None' = None, *, max_tokens: 'int' = 4096, timeout: 'float' = 120.0, client: 'Any' = None) -> 'None'` | Claude-backed drafting provider; key from `ANTHROPIC_API_KEY` only. |
| `ectype.llm.provider_from_env` | `provider_from_env(env: 'Mapping[str, str] \| None' = None) -> 'Provider'` | Pick a provider from `ECTYPE_LLM_PROVIDER`. |
| `ectype.llm.manifest_summary` | `manifest_summary(fp: 'Fingerprint \| None') -> 'dict[str, Any]'` | The only fingerprint information a provider receives. |

Next: [File format](16-file-format.md).
