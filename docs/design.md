# ectype

> A statistical fingerprinting, reconstruction and simulation engine for tabular data.

**Document status:** Concept and proposed technical architecture  
**Version:** 0.2  
**Core workflow:** Profile → Encode → Reconstruct → Validate

**Changes in 0.2:**
- Named a primary user and added non-goals (§1.4, §1.5).
- Added a positioning section on existing tools (§1.6).
- Made the research question measurable as a size, fidelity and leakage frontier (§1.1, §10.4).
- Specified mixed-type encoding (§3.9).
- Split the fingerprint into separate target and model layers, with sealed targets (§4).
- Made a disclosure policy mandatory from version 0.1 of the format (§4.3).
- Treated inferred constraints as suggestions (§3.6).
- Narrowed the calibration scope (§6.2).
- Tightened the reproducibility contract (§5.3).
- Fixed the internal dataframe library and the container format (§4.4, §8).
- Narrowed the MVP to a single core loop (§9).
- Selected benchmark datasets up front (§10.1).

---

## 1. Vision

Build a Python-first synthetic tabular data generator that reverse-engineers the statistical structure of a source dataset into a portable, versioned, machine-readable fingerprint. The fingerprint becomes the blueprint for generating an arbitrary number of new records without requiring access to the original dataset at generation time.

Unlike a fake-data generator that primarily uses predefined types, independent distributions or LLM-generated records, ectype should learn the characteristics of a real population: its distributions, dependencies, temporal dynamics, constraints, subpopulations and imperfections.

Traditional exploratory data profiling tools such as YData Profiling provide inspiration: data types, descriptive statistics, skewness, kurtosis, correlations, missingness and time-series analysis. This project extends the concept from **describing a dataset** to **encoding enough information to reconstruct its statistical behavior**.

The core intellectual property is not merely the generator. It is the fingerprint representation, the method for learning it, the compilation process that makes it executable, and the validation framework that measures what it can reconstruct.

### 1.1 Guiding research question

> What is the minimum statistical representation of a dataset necessary to reconstruct its behavior to a specified degree of fidelity?

The project should investigate the trade-offs among fingerprint size, information retained, reconstruction fidelity, computational complexity, portability and privacy leakage.

The question is made measurable as a **size–fidelity–leakage frontier**. For a given dataset, fit fingerprints at increasing depths and plot fingerprint size (bytes) against held-out fidelity and disclosure risk. Depth here means quantile resolution, number of mixture components and dependency order. The frontier is a primary research output (§10.4), and it drives concrete design defaults such as how many quantiles to store and when a parametric family should replace an empirical sampler.

### 1.2 Design principles

- **Fingerprint-first:** Profiling and generation are independent, interoperable operations.
- **Statistical rigor:** Evaluate joint, conditional and temporal behavior, not just column-level averages.
- **Executable representations:** Store fitted parameters and sampling mechanisms alongside descriptive measurements.
- **Reproducibility:** Version the fingerprint, generator, configuration and random seed.
- **Scalability:** Support millions of records through vectorized and chunked execution where the model permits it.
- **Transparency:** Expose model choices, assumptions, diagnostics, uncertainties and unsupported structures.
- **Extensibility:** Allow new profilers, distributions, dependency models, validators and generators through registries.
- **Local-first:** Core functionality should not require an LLM, GPU, cloud service or access to source data after fitting.
- **Privacy-aware by default:** Never equate synthetic data or the absence of raw rows with anonymity. Every fingerprint carries an explicit disclosure policy (§4.3); there is no "no policy" state.
- **Fail visibly:** Report unattainable fidelity targets and unresolved constraints rather than silently declaring success.
- **Measure what you did not optimize:** Any target used for fitting or calibration cannot also serve as evidence of fidelity. Sealed targets (§4.2) are reserved for honest evaluation.
- **Suggest, don't assume:** Inferred semantics, keys and constraints are proposals with evidence. They become binding only when a user confirms them.

### 1.3 Generation modes

| Mode | Purpose |
| --- | --- |
| Data-driven (primary) | Learn a fingerprint from an existing dataset and generate statistically similar records. |
| Schema-driven | Construct a fingerprint from user-defined distributions, relationships and constraints without source data. |
| Hybrid | Learn a fingerprint, then alter selected assumptions, distributions or temporal behavior before generating. |

Data-driven single-table reconstruction is the recommended initial focus. The other modes can reuse the same fingerprint and execution interfaces.

### 1.4 Primary user

The initial target user is an **ML or data practitioner doing benchmarking and drift analysis**. They need two things:

- Controlled, statistically faithful tables to train and evaluate models on.
- A way to compare a dataset's statistical behavior across snapshots, environments or time periods.

This user rewards exactly what makes the project distinctive: joint fidelity, an inspectable fingerprint, and Compare/Diff. It also sets priorities for the MVP:

| Priority | Rationale |
| --- | --- |
| Joint (multivariate) fidelity | Benchmarks are only meaningful if dependencies survive. |
| Fingerprint comparison | Drift detection uses the fingerprint without generating any rows. |
| Honest validation | Practitioners need to know which properties are reliable. |
| Reproducibility | Benchmarks must be regenerable from a seed and a fingerprint. |
| Scale | Important, but secondary to correctness at 10k–1M rows. |

Other users are supported later and come with different priorities:

- **QA and test-data users** emphasize constraints and scale.
- **Data-sharing users** emphasize formal privacy.

The architecture serves them without letting them drive the MVP.

### 1.5 Non-goals (for v1)

- **LLM-generated records.** An LLM may author specifications (§8.2), but it never produces rows.
- **Causal claims.** Dependency graphs are statistical factorizations only.
- **Multi-table and relational synthesis.** This is Phase 4.
- **Free-text columns.** Long-form text is out of scope. Structured strings (codes, formats) are handled by pattern models, and arbitrary text columns are excluded with a diagnostic.
- **Formal privacy guarantees.** Disclosure policies reduce risk but do not claim differential privacy until a DP mechanism with accounting is actually implemented.
- **Perfect recovery.** The engine promises fidelity only to explicitly defined and measured properties.
- **A UI.** The library and CLI come first.

### 1.6 Relationship to existing tools

Established tools already cover parts of this space:

- **SDV** offers Gaussian copula, CTGAN and other synthesizers, plus metadata and SDMetrics quality reports.
- **Synthcity** offers a broad set of generative models and evaluation.
- **YData Profiling** offers descriptive profiling.

ectype is built from first principles rather than on top of them, and differs in four ways:

1. **A safe, portable, model-agnostic artifact.** Existing synthesizers typically persist as pickled Python objects, which are tied to a library version, are opaque, and can execute code when loaded. A `.dfp` is declarative data (JSON + arrays) that can be inspected, diffed, validated against a schema and loaded without executing code.
2. **The fingerprint is useful without generation.** Compare, Diff and Version support drift monitoring and dataset contracts on their own.
3. **Honest validation is built into the format.** Sealed targets separate the evidence from the objective (§4.2).
4. **Size, fidelity and leakage are first-class, measured trade-offs** rather than a single quality score.

Existing tools serve as **experimental baselines only, not dependencies**. Verify each tool's license before use; for example, recent SDV releases are distributed under the Business Source License rather than a permissive open-source license.

---

## 2. System architecture

```mermaid
flowchart TD
    A[Source dataset] --> B[Deep statistical profiler]
    B --> C[Statistical fingerprint]
    C --> D[Fingerprint compiler]
    D --> E[Generation engine]
    N[Record count, seed, scenario] --> E
    E --> F[Synthetic dataset]
    F --> G[Validation profiler]
    C --> H[Fingerprint comparison]
    G --> H
    H --> I{Fidelity and constraints satisfied?}
    I -->|No, budget remains| J[Recalibrate]
    J --> E
    I -->|Yes| K[Validated dataset and report]
    I -->|No, budget exhausted| L[Best candidate and explicit failures]
```

| Component | Responsibility |
| --- | --- |
| Source adapters | Read Pandas/Polars DataFrames, CSV, Parquet, Arrow and eventually SQL sources. |
| Deep profiler | Identify structure, fit statistical representations, detect dependencies and estimate uncertainty. |
| Fingerprint store | Persist portable metadata, fitted models, diagnostics and generation contracts. |
| Compiler | Resolve dependencies, select compatible sampling mechanisms and build an executable generation plan. |
| Generator | Produce records using the fingerprint and a reproducible random-number strategy. |
| Scenario engine | Apply controlled perturbations, distribution changes, drift and explicit interventions. |
| Validator | Compare synthetic characteristics against reference fingerprint targets and hard constraints. |
| Calibrator | Adjust eligible parameters within a computational budget to improve measured fidelity. |
| Export layer | Write generated records and manifests in interoperable formats. |

The fitting stage may access the original dataset. The generation stage must work with the fingerprint artifact alone. Independent evaluation against held-out real records can optionally take place in the original trusted environment.

---

## 3. Deep statistical fingerprint

The fingerprint should contain eight logical layers. Each layer should distinguish descriptive measurements, fitted representations, confidence or uncertainty, and validation targets.

| Layer | Characteristics |
| --- | --- |
| Structural | Data types, precision, cardinality, uniqueness, identifiers, formatting, semantic types and grain. |
| Univariate | Mean, variance, skewness, kurtosis, quantiles, fitted distributions, modality and tails. |
| Bivariate | Pearson, Spearman, Kendall, Cramér's V, mutual information, distance correlation and tail dependence. |
| Multivariate | Joint and conditional distributions, partial correlations, higher-order interactions and latent clusters. |
| Temporal | Trends, seasonality, autocorrelation, lagged dependencies, stationarity, changepoints and event arrival behavior. |
| Structural dependencies | Functional dependencies, deterministic formulas, hierarchy, conditional constraints and inferred business rules. |
| Data quality | Missingness, duplicates, anomalies, measurement noise, rounding and invalid-value patterns. |
| Population | Subpopulations, mixture weights, segment-specific distributions and within-group dependencies. |

### 3.1 Structural profiling

Determine how the dataset is organized before statistical fitting begins.

Capture physical and logical types, nullable fields, numeric precision, date/time formats, timezone, string patterns, distinct counts, uniqueness ratios, potential keys, categorical domains, entity identifiers and inferred row grain. Detect constant and near-constant variables, ID-like columns and potentially sensitive attributes.

Identifiers should normally be regenerated rather than sampled from source identifiers. High-cardinality categorical fields must have distinct policies from identifiers and low-cardinality categories. Inferred semantic types, keys and business constraints should have confidence scores and support user overrides.

### 3.2 Univariate distributions

For numeric columns, capture:

- Count, missing count, minimum, maximum and support.
- Mean, median, mode, variance and standard deviation.
- Skewness, excess kurtosis, median absolute deviation and interquartile range.
- Quantiles, empirical cumulative distribution functions and adaptive histograms.
- Modality, tail behavior, zero inflation, truncation, censoring and rounding.
- Candidate distribution families, fitted parameters, goodness-of-fit and uncertainty.

Candidate models should include normal, lognormal, gamma, beta, Weibull, exponential, Student's t, uniform, Poisson, negative binomial, Bernoulli, categorical, zero-inflated and hurdle models, truncated distributions, Gaussian mixtures, quantile-based empirical samplers and kernel density estimates.

For categorical variables, capture prevalence, entropy, rare-category mass, frequency rank, cardinality and support. For strings, distinguish arbitrary identifiers from meaningful categorical or structured text and consider regular-expression or token-pattern representations.

Select models using held-out goodness-of-fit, appropriate likelihood criteria where available, support correctness, tail performance and representation complexity. Where no compact parametric family fits adequately, fall back to a bounded nonparametric representation.

Nonparametric representations are also the main privacy exposure. An empirical CDF with fine quantiles on a small table is close to a sorted copy of the column. Quantile resolution, tail handling and kernel bandwidth are therefore governed by the disclosure policy (§4.3), not by fit quality alone.

### 3.3 Bivariate relationships

Build a type-aware dependency profile rather than relying on a single correlation matrix.

| Relationship | Candidate measurements |
| --- | --- |
| Numeric–numeric | Pearson, Spearman, Kendall, distance correlation, mutual information, tail dependence, conditional quantiles. |
| Categorical–categorical | Cramér's V, mutual information, contingency structure, conditional probabilities. |
| Numeric–categorical | Correlation ratio, conditional distributions, group quantiles, mutual information. |
| Temporal or ordered | Autocorrelation, lagged cross-correlation, transition probabilities and conditional dynamics. |

A key limitation of conventional profiling is illustrated by Anscombe's quartet: datasets can share nearly identical means, variances, Pearson correlations and fitted linear regressions while having radically different point-cloud shapes. Matching Pearson correlation is not equivalent to matching the joint distribution.

Consequently, store executable representations of relevant relationship shapes where practical, such as conditional distributions, regression with residual distributions, copula parameters or bivariate density approximations.

### 3.4 Multivariate relationships

Pairwise measurements are not sufficient to identify the full joint distribution. The fingerprint should progressively capture:

- Partial correlations and conditional independence candidates.
- Higher-order interactions and subgroup effects.
- Nonlinear and heteroskedastic conditional relationships.
- Latent clusters and mixture components.
- Shared latent variables and dimensionality reduction representations.
- Sparse dependency graphs and multivariate sampling models.

For example, if two independent binary variables `A` and `B` determine `C = A XOR B`, every pair can be independent while the three variables have a deterministic joint relationship. A pairwise-only generator would miss it.

Candidate representations include Gaussian copulas, vine copulas, conditional probability tables, mixture models, conditional regression, Bayesian networks and optional learned generative models. Mixed discrete/continuous variables, ties and sparse categories require explicit handling.

Use sparsity, candidate screening, held-out diagnostics and configurable depth to avoid a combinatorial explosion in high-dimensional datasets. An inferred dependency graph is a statistical factorization, not proof of causality.

### 3.5 Temporal fingerprinting

A datetime column should be treated as a potential dimension of the data-generating process rather than merely a distribution of timestamps.

First infer whether the dataset represents an ordered series, irregular events, cross-sectional observations with dates, or a panel with repeated measurements across entities. Detect timestamp resolution, cadence, gaps, duplicates, timezones, entity keys and potential aggregation grain. Let users override ambiguous time and entity columns.

| Analysis | Purpose |
| --- | --- |
| STL/MSTL decomposition | Estimate trend, seasonal components and residuals on suitable regular series. |
| FFT or spectral analysis | Detect dominant periodicities; use appropriate irregular-sampling methods where needed. |
| ACF/PACF | Identify temporal dependence and candidate autoregressive lags. |
| Lagged cross-correlation | Identify candidate dependencies between variables at different lags. |
| Stationarity diagnostics | Assess changing statistical properties over time. |
| Changepoint detection | Identify shifts in level, trend, variance or distribution. |
| Volatility modeling | Reproduce changing variance and clustered residual magnitude. |
| Event interval modeling | Reproduce interarrival times, burstiness and irregular transaction frequency. |
| Transition matrices | Reproduce sequential categorical behavior. |
| Panel data analysis | Capture entity-specific trends, seasonality, persistence and population heterogeneity. |
| Calendar effects | Learn day-of-week, month, holiday or other supplied event effects. |

For an additive decomposition, a useful conceptual representation is:

$$y_t = T_t + S_t + R_t$$

where $T_t$ is the trend, $S_t$ the seasonal component and $R_t$ the residual process. The fingerprint must store executable representations of these components, not merely declare that a trend or seasonality exists. Multiplicative or other models may be preferable where seasonal amplitude depends on the series level.

A retail example might learn weekend transaction volumes, annual holiday peaks, store-specific growth, regional product preferences, promotion-associated changes and residual persistence simultaneously. Observed lagged associations must not be mislabeled as causal effects.

#### Temporal generation contract

Generating N records is not always enough to define a temporal simulation. The generation request should additionally support:

- Historical resampling versus new-period simulation.
- Start/end date or duration and desired frequency.
- Fixed row count versus naturally sampled event counts.
- Number of entities and entity lifetimes.
- Preservation or modification of calendar effects and regime structure.
- Warm-up periods, initial states and treatment of lag boundaries.

When generating a future period, trend extrapolation is a modeling assumption, not a verified forecast. Irregular event data may need an intensity or interarrival model, while regular panel data may need a hierarchical temporal model. The compiler should choose accordingly.

### 3.6 Structural dependencies and constraints

Identify candidate deterministic and nearly deterministic relationships, including uniqueness, referential integrity, allowed value combinations, conditional nullability, mathematical identities, temporal ordering and hierarchical category mappings.

Examples:

```text
quantity > 0
unit_price >= 0
revenue == quantity * unit_price
start_date <= end_date
status == 'closed' implies closed_date is not null
```

Distinguish hard constraints explicitly confirmed or defined by the user from soft relationships inferred statistically. Generate derived columns from their prerequisites instead of independently sampling them. Account for rounding, exceptions and contradictory constraints. Do not assume a formula is a universal business rule solely because it held in the training sample.

**Inferred constraints are suggestions, never defaults.** Within a finite sample, relationships such as `a <= b` or `x == y * z` can hold by coincidence, especially across many candidate column pairs. The profiler therefore emits a `suggested_constraints` list. Each entry carries:

- **Support:** the number of rows the relationship was tested on.
- **Violation count and rate.**
- **A multiplicity-aware confidence score:** how many candidates were screened, and whether the relationship would plausibly hold by chance.
- **The candidate family it came from.**

A suggestion becomes a hard constraint only through explicit user confirmation, either in the API (`fingerprint.confirm_constraint(id)`) or by editing the manifest. Unconfirmed suggestions are recorded as soft targets, which can be measured but are never enforced.

Constraint enforcement has three distinct mechanisms, and the compiler records which one it used:

- **Derivation:** compute the column from its prerequisites.
- **Rejection:** resample rows that violate the constraint.
- **Repair:** minimally adjust values.

Rejection and repair distort the distributions they act on. That distortion is the primary thing calibration corrects (§6.2).

### 3.7 Data quality fingerprint

Capture imperfections when they are part of the dataset's intended behavior:

- Column-level and joint missingness patterns.
- Missingness dependent on observed covariates or temporal state.
- Duplicate rates and duplicate structures.
- Tail events, anomalies, measurement error and rounding.
- Invalid categories, format errors and operational exceptions, where explicitly permitted.

Support separate generation policies for clean data, realistic source-like imperfections and deliberately injected stress scenarios. Distinguish MCAR and MAR modeling assumptions from MNAR mechanisms, which generally cannot be identified from observed data alone without additional assumptions or information.

### 3.8 Population fingerprint

Detect whether the source contains heterogeneous subpopulations whose behavior cannot be represented adequately by a single distribution. Capture group prevalence, within-group distributions, conditional relationships, latent mixture membership and entity-level variation.

The generator should preserve meaningful group structure without reproducing source individuals. Rare groups require explicit smoothing, minimum-support and privacy policies. Cluster labels are statistical constructs and should not be automatically interpreted as real-world identities.

### 3.9 Mixed-type encoding for joint models

Joint models such as copulas assume continuous marginals. Real tables mix continuous, discrete, categorical, Boolean, datetime and missing values. How these are mapped into the joint model largely determines whether joint generation beats independent marginals, so the encoding is specified explicitly and recorded in the fingerprint:

| Data | Encoding into the latent (e.g., Gaussian) space | Decoding |
| --- | --- | --- |
| Continuous numeric | Probability integral transform through the fitted marginal CDF, then the standard normal quantile. | Inverse of the same chain. |
| Discrete numeric and ties | Randomized PIT: sample uniformly within the CDF jump `[F(x⁻), F(x)]`. | Map back through the discrete quantile function. |
| Categorical (low or moderate cardinality) | Frequency-interval encoding: each category owns an interval of [0, 1] proportional to its frequency, and the value is jittered within its interval. The category order is recorded, and a data-informed order (e.g., by mean of a correlated numeric) is preferred over an arbitrary one. | Interval lookup. |
| Boolean | Treated as a two-category categorical. | Interval lookup. |
| Datetime (cross-sectional) | Converted to a numeric epoch at the detected resolution, then treated as continuous. Calendar features are not inferred in v1. | Round back to the source resolution and timezone. |
| Missingness | A missingness indicator column is added to the joint model for each column with non-trivial missingness, so missingness can correlate with other variables (MAR-like behavior). The value itself is modeled on observed rows only. | The indicator is sampled jointly, and the value is masked where the indicator is set. |
| High-cardinality categorical | Top-k categories kept explicitly, with the remainder pooled into an "other" bucket backed by a separate sampler governed by the disclosure policy. | Bucket lookup, then the inner sampler. |

Known limitation: frequency-interval encoding makes the copula correlation depend on the category order. The fingerprint records the order, and validation reports categorical association (Cramér's V, conditional frequencies) directly rather than trusting the latent correlation.

---

## 4. The fingerprint artifact (.dfp)

Create a custom, versioned artifact format, provisionally named `.dfp` (Data Fingerprint Profile). Check the extension for collisions with established formats before v1.0 freezes it.

A fingerprint is **two things that must not be conflated**:

| Layer | What it is | Used by |
| --- | --- | --- |
| **Targets** | Measurements of the source: moments, quantiles, association matrices, missingness patterns, segment prevalence, constraint residuals. Each target records its metric definition, uncertainty (e.g., bootstrap interval) and tolerance. | Validator, Compare, Diff |
| **Model** | The executable generative representation: marginal models, encodings (§3.9), joint/copula parameters, conditional models, constraints, generation order. | Compiler, Generator, Calibrator |

They are kept in separate top-level sections of the manifest. Several things follow from the separation:

- Comparing two fingerprints for drift uses targets only and never needs a model.
- The model can be replaced (e.g., copula → mixture) without invalidating the targets.
- Calibration can be audited, because the targets it optimized against are explicit.

A fingerprint also contains:

- Dataset metadata and semantic schema, including user overrides and confirmed constraints.
- Suggested (unconfirmed) constraints with their evidence (§3.6).
- Fit diagnostics, known limitations and excluded variables, with reasons.
- The disclosure policy that governed fitting, and disclosure-risk diagnostics (§4.3).
- Model provenance, engine and package versions, training configuration and integrity hashes.

### 4.1 Illustrative fingerprint manifest

The following is an illustrative representation, shown in YAML for readability; the canonical on-disk manifest is JSON (§4.4). Values are invented, not derived from a real dataset.

```yaml
fingerprint_version: '0.1'

dataset:
  name: retail_transactions
  source_records: 2500000
  grain: transaction

schema:
  transaction_id: {dtype: string, role: identifier}
  quantity:       {dtype: int64, support: {min: 1}}
  unit_price:     {dtype: float64, support: {min: 0}}
  revenue:        {dtype: float64}
  region:         {dtype: category}

disclosure_policy:
  profile: standard            # strict | standard | research
  min_category_support: 10     # rarer categories are pooled into "other"
  quantile_resolution: 100     # maximum stored quantiles per marginal
  tail_clip: [0.005, 0.995]    # extreme tails modeled parametrically, not stored
  identifiers: regenerate      # source identifiers are never copied

model:
  marginals:
    quantity:
      method: shifted_negative_binomial
      shift: 1
      r: 2.0
      p: 0.6
    unit_price:
      method: lognormal
      log_mean: 3.5
      log_std: 0.6
    region:
      method: categorical
      encoding: frequency_interval
      categories_ref: arrays/region_categories.arrow
  joint:
    method: gaussian_copula
    variables: [quantity, unit_price, region, __missing__customer_segment]
    correlation_ref: arrays/copula_corr.npy
  derived:
    transaction_id: {method: synthetic_unique_id}
    revenue: {method: expression, expression: quantity * unit_price}
  generation_order: [joint, derived, missingness, constraints]

constraints:
  confirmed:
    - id: positive_quantity
      expression: quantity > 0
      severity: hard
      enforcement: support          # guaranteed by the marginal's support
    - id: revenue_identity
      expression: revenue == quantity * unit_price
      severity: hard
      enforcement: derivation
      tolerance: 0.000001
  suggested:
    - id: c_0007
      expression: unit_price <= 950
      support: 2500000
      violations: 0
      candidates_screened: 412
      confidence: low               # plausibly a sample artifact

targets:
  calibration:
    - metric: wasserstein_normalized
      column: revenue
      value: 0.0
      tolerance: 0.05
    - metric: spearman
      columns: [quantity, revenue]
      value: 0.91
      ci95: [0.905, 0.914]
      tolerance: 0.03
  sealed:
    seal_hash: sha256:...           # hash of the sealed set, committed at fit time
    ref: targets/sealed.json        # never read by the calibrator

generation:
  engine_version: '0.1'
  default_seed: 42
```

The descriptive values above are example targets, not claims that the other example parameters reproduce them. A real fingerprint must be internally consistent, and its referenced arrays must exist and pass schema and hash validation.

### 4.2 Sealed targets

Calibrating a generator against stored measurements and then reporting fidelity against those same measurements is circular: it shows only that the optimizer worked. To make fidelity claims meaningful:

1. At fit time, the profiler computes a broad target set, then partitions it into **calibration targets** and **sealed targets**.
2. The partition is by property, not just by row. Some metric families (e.g., three-way interaction statistics, conditional quantiles, a subset of column pairs) are entirely withheld from calibration.
3. Sealed targets are stored in a separate file, and their hash is committed in the manifest at fit time.
4. The calibrator has no access to sealed targets. The validator reports calibration-target fidelity and sealed-target fidelity **separately**, and only sealed-target results may be presented as evidence of generalization.
5. Where the source data is still available, an additional row-level holdout supports independent evaluation (§6.1).

A large gap between calibration and sealed fidelity indicates that the generator is overfitting the profile rather than reconstructing the population.

### 4.3 Disclosure policy

Every fingerprint is fitted under a named disclosure policy, recorded in the manifest, and the policy is part of the fingerprint's identity: the same data under two policies yields two different fingerprints. It is mandatory from format version 0.1, so every artifact ever produced documents how much it could reveal.

| Control | Purpose |
| --- | --- |
| Minimum category support | Pool categories rarer than k into an "other" bucket. |
| Quantile resolution | Cap the number of stored quantiles per marginal; coarser for smaller tables. |
| Tail clipping | Model extreme tails parametrically instead of storing exact extremes. |
| Rare-combination suppression | Do not store joint cells or segments with support below k. |
| Identifier policy | Regenerate identifiers; never copy source values. |
| Exact-value rounding | Coarsen stored statistics to a fixed precision. |

Profiles bundle these controls:

- **`strict`:** for sharing.
- **`standard`:** the default.
- **`research`:** finest resolution. It must be explicitly requested and is flagged as sensitive.

The fingerprint also records disclosure-risk diagnostics computed at fit time, such as the smallest stored cell support, the stored quantile count relative to row count, and nearest-neighbour distance ratios on a test generation.

These controls reduce risk. They are **not** differential privacy, and the artifact never claims otherwise. A DP mode (Phase 4) would be a separate policy type with a mechanism, budget and accounting.

### 4.4 Container format

A `.dfp` is a zip container:

```text
retail.dfp
├── manifest.json            # canonical manifest, validated against a published JSON Schema
├── arrays/                  # numeric arrays: .npy or Arrow IPC (.arrow)
├── targets/
│   ├── calibration.json
│   └── sealed.json
├── diagnostics/             # fit diagnostics, suggested constraints, disclosure-risk report
└── checksums.sha256         # SHA-256 of every file; manifest references are verified on load
```

Rules:

- **Declarative only.** No pickle, no serialized Python, no expressions evaluated with `eval`. Expressions use a small, whitelisted grammar parsed by the engine.
- **The schema is the contract.** The manifest is defined by Pydantic models that export a versioned JSON Schema. Loading validates the schema, checksums and cross-references before anything executes.
- **Human-readable rendering.** `ectype inspect retail.dfp` renders the manifest as YAML or a report; YAML is never the canonical format.
- **Versioning.** `fingerprint_version` follows semantic versioning; readers refuse major versions they do not support and warn on unknown minor fields.

### 4.5 Fingerprint operations

| Operation | Outcome |
| --- | --- |
| Fit | Learn a fingerprint from source data. |
| Generate | Produce N synthetic records. |
| Compare | Quantify statistical drift or reconstruction fidelity. |
| Mutate | Modify selected statistical assumptions and reconcile affected dependencies. |
| Merge | Construct a modeled mixture of compatible populations. |
| Interpolate | Define intermediate population characteristics under explicit assumptions. |
| Extrapolate | Simulate future statistical behavior under a specified model. |
| Version | Track changes to structure, parameters and statistical behavior. |
| Benchmark | Produce controlled data for ML, QA and statistical experiments. |
| Privacy-transform | Apply explicit disclosure-risk or differential privacy policies where implemented. |

Mutations must distinguish between requested changes and the dependent properties the engine can realistically preserve. For example, increasing mean income while preserving every debt-to-income distribution and marginal debt statistic may be infeasible. Return diagnostics rather than silently ignoring conflicts.

---

## 5. Generation engine

### 5.1 Compilation

Translate the fingerprint into a deterministic execution plan that identifies jointly generated variable groups, parent and child relationships, temporal and entity-level state, derived fields, constraints and missingness policies.

A conceptual generation sequence:

1. Validate fingerprint integrity and requested scenario.
2. Resolve the intended population, time domain and row grain.
3. Sample latent population or entity states, where applicable.
4. Generate timestamps and event counts, where applicable.
5. Sample jointly modeled or conditional variables.
6. Generate deterministic derived fields and synthetic identifiers.
7. Apply configured missingness and imperfection policies.
8. Enforce or verify hard constraints and reconcile dependent values.
9. Validate statistical fidelity and produce a generation manifest.

The actual execution order depends on the learned model. Avoid forcing all relationships into a directed acyclic graph if a joint sampler is the appropriate representation. Cyclic or mutually dependent components require explicit joint modeling or a justified constraint solver.

### 5.2 Candidate generation strategies

| Strategy | Best suited for |
| --- | --- |
| Independent parametric marginals | Baselines and genuinely independent columns. |
| Gaussian copula | Efficient multivariate dependence with flexible marginal distributions, subject to model limitations. |
| Vine copula | More flexible and asymmetric pair-copula dependence, at increased complexity. |
| Conditional sampling | Mixed types, group-specific behavior and directed dependency structures. |
| Mixture or latent models | Heterogeneous populations and multimodal behavior. |
| Autoregressive/state-space models | Ordered and temporal observations. |
| Event-process models | Irregular transaction arrival and burstiness. |
| Optional GAN, VAE or diffusion models | Complex distributions not sufficiently captured by simpler models. |
| Explicit rule/constraint engine | Deterministic business relationships and integrity requirements. |

The engine should start with interpretable statistical approaches and escalate only where validation demonstrates insufficient fidelity. Neural generation is an optional strategy, not a fundamental requirement.

### 5.3 Scalability and reproducibility

Use vectorized operations, columnar memory layouts and streaming writes. Chunk independent rows where possible; maintain state for temporal sequences, global uniqueness and cross-chunk constraints. Derive deterministic random streams by model component or entity. Define whether results are invariant to chunk size and worker count, and test that contract.

Expose fixed-count generation for ordinary tables and a separate event simulation policy when the row count is naturally stochastic. A requested N must be honored exactly when the selected mode promises fixed-count generation.

**Reproducibility contract.** NumPy and SciPy do not guarantee identical sampler output across versions, so "same seed, same output" needs an explicit boundary:

> Identical output (bit-for-bit) is the aim for the same fingerprint (by content hash), seed, generation configuration, chunk size, **engine version**, platform (one machine and its libraries) and thread count (measured: see the guide's reproducibility contract). Each engine release pins the numerical dependencies it was validated against.

Outside that boundary, for example on another machine or when NumPy is upgraded under the same engine, only statistical equivalence is promised, verified by the validator.

Implementation rules:

- Use the engine's own seeded `numpy.random.Generator` streams (PCG64), derived per component and per chunk with `SeedSequence.spawn`, never global RNG state.
- Prefer inverse-CDF sampling implemented in the engine over library convenience samplers whose algorithms may change between releases.
- Golden-file tests per engine version, run in CI against the pinned dependency set. On the machine of the record they assert byte-identical output (the golden table's fingerprint and generated files, and the generated rows of the saved earlier fingerprints). On any other machine at the pinned versions, two fits and generations must agree byte for byte, the golden table's fit must hold the record's stored choices (floats within 1e-9 relative; only the position of a split in the default joint model's trees may differ, by at most 3 bins), and the rows of the saved fingerprints must equal the recorded frames within a stated tolerance (floats 1e-12 relative, timestamps 10 microseconds).
- Every generation run writes a manifest with the fingerprint hash, seed, engine version, resolved dependency versions and configuration hash.

---

## 6. Validation and self-calibrating generation

The generator should not assume that fitting the correct-looking parameters guarantees that it produced the correct dataset. Profile the synthetic output and compare its characteristics to the reference fingerprint.

```mermaid
flowchart LR
    A[Reference fingerprint] --> C[Metric comparison]
    B[Synthetic fingerprint] --> C
    C --> D[Per-layer fidelity and constraints]
    D --> E[Optimization or acceptance]
    E --> F[Updated generator parameters]
    F --> G[New candidate sample]
    G --> B
```

### 6.1 Validation framework

| Evaluation layer | Candidate metrics |
| --- | --- |
| Structural fidelity | Schema/type checks, cardinality, support, uniqueness and format validity. |
| Univariate fidelity | KS statistic where appropriate, Wasserstein distance, quantile error, Jensen–Shannon divergence and tail errors. |
| Bivariate fidelity | Association-matrix error, conditional distribution distances and tail-dependence error. |
| Multivariate fidelity | Energy distance, MMD, classifier two-sample tests, conditional and higher-order interaction diagnostics. |
| Temporal fidelity | Trend and seasonal amplitude/phase errors, ACF/PACF errors, spectral distance, transition and event interval comparisons. |
| Constraint fidelity | Hard violations, soft violation rates and residual errors. |
| Population fidelity | Segment prevalence, within-segment distribution error and rare-group representation. |
| Data quality fidelity | Missingness pattern similarity, duplicate structure and anomaly rates. |
| ML utility (optional) | Train synthetic, test real (TSTR); compare with real-training baselines on held-out real data. |
| Privacy (optional) | Disclosure-risk evaluation, nearest-neighbor diagnostics, membership/attribute inference tests and formal privacy accounting where applicable. |
| Reproducibility | Seed, configuration hash, fingerprint version and engine version. |

Distance metrics must be compatible with data types, scaling, sample sizes and missing-value policies. Report effect sizes and uncertainty where feasible; hypothesis-test p-values alone are not meaningful fidelity scores. Very large samples can make negligible differences statistically significant.

Every validation report has three clearly separated sections:

1. **Calibration targets.** These show the optimizer did its job. They are not evidence of fidelity.
2. **Sealed targets** (§4.2). These are the primary evidence of fidelity.
3. **Row-level holdout.** This section is included only when evaluation runs in the trusted environment with source data available.

Reports never merge these sections into a single score.

### 6.2 Calibration objective

One conceptual formulation is:

$$\theta^* = \arg\min_{\theta \in \Theta} \sum_{i=1}^{k} w_i\,D_i(F_{\text{reference}}, F_{\theta})$$

Where:

- $\theta$ is the set of eligible generation parameters.
- $\Theta$ defines valid parameter space and hard constraints.
- $F_{\text{reference}}$ is the reference fingerprint.
- $F_{\theta}$ is the fingerprint of a synthetic sample produced using $\theta$.
- $D_i$ is a normalized distance for a specific statistical characteristic.
- $w_i$ is a configurable, documented importance weight.

The optimizer should use candidate sampling, analytic adjustments or other appropriate optimization approaches based on the model. Treat generation noise as part of the objective. Use separate calibration and evaluation seeds or batches, and independently evaluate against held-out source data when available to reduce overfitting to the stored profile. $F_{\text{reference}}$ here means **calibration targets only**; sealed targets are never visible to the optimizer.

**What calibration is actually for.** Calibration matters less than this formulation suggests, because much of the target set is matched by construction:

- A copula with empirical or well-fitted marginals reproduces each marginal exactly in expectation.
- Latent correlations map closely, though not identically, onto rank correlations.

Measurable drift is introduced mostly by the steps layered on top of the joint sampler:

| Source of drift | Example | Typical correction |
| --- | --- | --- |
| Constraint rejection | Rejecting rows with `start > end` thins the lower tail of `end`. | Pre-distort the marginal or the latent correlation so post-rejection statistics land on target. |
| Constraint repair | Clamping values to a support boundary creates a point mass. | Prefer derivation or rejection, or redistribute the repaired mass. |
| Missingness injection | Masking correlated with a variable shifts its observed mean. | Adjust the indicator's latent threshold. |
| Rounding and discretization | Integer rounding attenuates correlation. | Small latent-correlation inflation. |
| Categorical encoding | Frequency-interval ordering weakens association. | Re-order categories, or fit conditional tables for the affected pairs. |

Phase 3 calibration therefore targets **correcting distortion introduced by post-processing** using analytic or low-dimensional adjustments. General black-box optimization over all of θ is not a goal. This keeps calibration cheap, explainable and auditable: every adjustment is recorded in the generation manifest along with the drift it corrected.

### 6.3 Acceptance policy

Define per-metric tolerances and critical hard constraints. A weighted composite score may summarize progress, but cannot override hard violations or hide weak dimensions. Any composite fidelity target must have a documented definition, normalization and aggregation method before it is exposed as a percentage.

Account for finite-sample variation, uncertainty in source estimates and feasibility at the requested N. Stop when the agreed tolerance criteria are satisfied, the computational budget is exhausted, or convergence stalls. Return explicit unmet targets, the best eligible candidate and model limitations.

### 6.4 Illustrative convergence report

These values are hypothetical and are not benchmark results.

| Iteration | Normalized objective error (illustrative) |
| ---: | ---: |
| 1 | 32.0% |
| 2 | 24.0% |
| 3 | 17.0% |
| 4 | 11.0% |
| 5 | 8.0% |
| 6 | 5.0% |
| 7 | 3.2% |
| 8 | 2.1% |
| 9 | 1.4% |
| 10 | 0.8% |

A report should also expose disaggregated metrics, failed constraints, confidence intervals where appropriate, runtime, iterations, memory, generation seed and fingerprint identity. Convergence is not guaranteed and low profile error does not prove that unmeasured properties match.

---

## 7. Proposed Python API

The following examples describe the intended developer experience. They are interface proposals, not implemented or verified code.

```python
from ectype import Profiler, Generator, Fingerprint

# Learn a reusable statistical blueprint.
fingerprint = Profiler(
    depth="standard",
    disclosure_policy="standard",   # mandatory; "standard" is the default
    sealed_fraction=0.3,            # share of target families withheld from calibration
).fit(df)

# Review inferred constraints before they become binding.
for c in fingerprint.suggested_constraints:
    print(c.id, c.expression, c.support, c.confidence)
fingerprint = fingerprint.confirm_constraint("c_0003")

fingerprint.save("retail.dfp")

# The original source dataset is not required at generation time.
generator = Generator.from_fingerprint("retail.dfp")

synthetic = generator.generate(
    n=10_000_000,
    seed=42,
    optimize=True,
)

# Validate against the stored fingerprint: calibration and sealed targets
# are reported separately.
report = fingerprint.validate(synthetic)
report.show()

# Drift: compare two fingerprints directly, with no generation involved.
drift = Fingerprint.load("retail-2026-10.dfp").compare(
    Fingerprint.load("retail-2026-11.dfp")
)
drift.show()
```

### 7.1 Generation with explicit tolerances

```python
synthetic = generator.generate(
    n=1_000_000,
    seed=42,
    optimize=True,
    tolerances={
        "hard_constraint_violations": 0,
        "mean_absolute_correlation_error": 0.03,
        "max_normalized_wasserstein": 0.05,
    },
    max_iterations=20,
)
```

These tolerances are illustrative, not universal defaults. Define the metric normalization and feasibility criteria in the fingerprint or validation configuration.

### 7.2 Temporal generation (Phase 2)

```python
synthetic = generator.generate(
    n=500_000,
    seed=42,
    temporal={
        "mode": "new_period",
        "start": "2027-01-01",
        "end": "2027-12-31",
        "count_policy": "fixed",
    },
)
```

### 7.3 Fingerprint manipulation (Phase 3)

```python
fingerprint = Fingerprint.load("retail.dfp")

scenario = fingerprint.mutate(
    column="income",
    mean_multiplier=1.15,
    preserve_dependencies=True,
)

scenario = scenario.mutate(
    temporal="revenue",
    seasonality_strength=1.25,
)

synthetic = Generator(scenario).generate(n=5_000_000, seed=42)
```

The columns in this snippet are generic examples and need not exist in the illustrative retail manifest. Mutation should return a new fingerprint, validate feasibility and record provenance. `preserve_dependencies=True` is a requested policy, not a guarantee that all other statistics can remain unchanged.

### 7.4 CLI experience

```bash
ectype profile input.parquet --output retail.dfp --policy standard

ectype inspect retail.dfp                     # human-readable manifest
ectype constraints retail.dfp --confirm c_0003

ectype generate retail.dfp --rows 1000000 --seed 42 \
  --output synthetic.parquet

ectype validate retail.dfp synthetic.parquet --output report.json

ectype compare retail-v1.dfp retail-v2.dfp    # drift, no generation
```

---

## 8. Technology stack

| Component | Proposed technology |
| --- | --- |
| Core library | Python (3.11+) |
| Internal dataframe | **Polars only** |
| Numerical core | NumPy, Apache Arrow |
| Statistical modeling | SciPy (statsmodels for Phase 2 temporal work) |
| ML and preprocessing | scikit-learn (classifier two-sample tests, mixtures) |
| Probabilistic modeling (optional, later) | PyMC |
| Neural generation (optional, later) | PyTorch |
| Fingerprint schema | Pydantic v2 → exported JSON Schema |
| Container | zip + JSON + `.npy`/Arrow IPC + SHA-256 checksums (§4.4) |
| Tests | pytest, Hypothesis, golden-file reproducibility tests |
| Data storage and export | Parquet, CSV, Arrow |
| CLI | Typer or argparse |
| Baselines (benchmarks only, never runtime dependencies) | SDV, Synthcity, YData Profiling, after license review |
| API (later) | FastAPI |
| Visual designer (later) | React, TypeScript, React Flow |

**One internal dataframe library.** Supporting Polars and pandas internally would double the test matrix and invite subtle dtype divergence. Polars is the single internal representation. pandas DataFrames, CSV, Parquet and Arrow are accepted and returned through thin adapters in `io/`.

**Dependency footprint.** The v0.1 runtime dependencies are Polars, NumPy, SciPy, PyArrow and Pydantic. Everything else is optional or only used by benchmarks.

Treat existing packages as experimental baselines, not dependencies. Verify current capabilities, maintenance, licenses and redistribution terms before benchmarking against them, and keep baseline code isolated in `benchmarks/` so its licenses never touch the core package.

### 8.1 Suggested repository structure

```text
ectype/
├── pyproject.toml
├── README.md
├── src/ectype/
│   ├── profiling/
│   │   ├── structural.py
│   │   ├── univariate.py
│   │   ├── bivariate.py
│   │   ├── multivariate.py
│   │   ├── temporal.py
│   │   ├── constraints.py      # emits suggestions, never binding rules
│   │   ├── quality.py
│   │   └── population.py
│   ├── fingerprint/
│   │   ├── schema.py           # Pydantic models → JSON Schema
│   │   ├── container.py        # zip, checksums, safe loading
│   │   ├── targets.py          # calibration / sealed partition
│   │   ├── disclosure.py       # policies and risk diagnostics
│   │   ├── comparison.py
│   │   └── mutation.py
│   ├── models/
│   │   ├── marginals.py
│   │   ├── encoding.py         # mixed-type ↔ latent space (§3.9)
│   │   ├── copulas.py
│   │   ├── conditional.py
│   │   └── temporal.py
│   ├── compiler/
│   ├── generation/
│   ├── validation/
│   ├── calibration/
│   ├── privacy/
│   ├── io/
│   └── cli.py
├── tests/
│   ├── unit/
│   ├── property/
│   ├── integration/
│   └── statistical/
├── benchmarks/                 # baselines and datasets; isolated from the core package
├── examples/
└── docs/
```

Not every module exists in v0.1; see the Phase 1 scope (§9).

### 8.2 Optional LLM integration

Use an LLM as a specification author or explanatory assistant, not the record generator. For example, a natural-language scenario such as “increase seasonal sales amplitude, introduce regional preferences and add a small rate of fraudulent returns” could be translated into a validated configuration. A deterministic or statistical engine executes the resulting specification. Avoid exposing source rows to an external model by default.

---

## 9. MVP and implementation roadmap

### Phase 1 — The core loop: fit → .dfp → generate → validate

Phase 1 delivers the **smallest complete loop that proves the fingerprint concept**, done properly, rather than thin coverage of every layer. The scope is single-table, cross-sectional data with mixed types.

```text
DataFrame ──fit──▶ .dfp ──(separate process)──▶ generate N rows ──▶ validate ──▶ report
                     │                                                   ▲
                     └──────────── compare (fingerprint vs fingerprint) ─┘
```

In scope:

- Type detection for numeric (continuous and discrete), Boolean, categorical and datetime (treated as numeric epoch), with user overrides.
- Structural statistics, moments, quantiles and per-column missingness.
- Marginals: a small parametric family set (normal, lognormal, gamma, beta, Poisson, negative binomial, categorical) plus a policy-governed empirical quantile sampler, with held-out fit selection and diagnostics.
- Mixed-type encoding (§3.9), including missingness indicators in the joint model.
- One joint model: a Gaussian copula.
- **User-declared** constraints and derived columns only, enforced by derivation or rejection.
- Disclosure policies `standard` and `strict` (§4.3).
- Calibration and sealed target partition (§4.2).
- The `.dfp` container with JSON Schema, checksums and safe loading (§4.4).
- Seeded, fixed-N generation with golden-file reproducibility tests (§5.3).
- Validation reports with separated sections, plus fingerprint-to-fingerprint Compare.
- CLI: `profile`, `inspect`, `generate`, `validate`, `compare`.
- The benchmark harness, with the datasets selected in §10.1 and the independent-marginals baseline.

Explicitly deferred out of Phase 1:

- Constraint inference
- Temporal modeling
- Mixtures
- Calibration
- Mutation
- Free text
- Multi-table

### Phase 2 — Temporal, conditional and constraint intelligence

Add constraint *inference* as confirmable suggestions (§3.6).

Pick **one** temporal data shape first, likely a regular single-entity series, and establish correctness before adding the rest:

- time and entity detection
- trend and seasonality with executable components
- residual autocorrelation
- event arrival models
- transition probabilities
- panels

Also add conditional distributions for categorical association, and covariate-dependent missingness.

### Phase 3 — Adaptive generation

Add:

- Post-processing distortion calibration (§6.2).
- Candidate model selection.
- Configurable fidelity budgets.
- Vine copulas and mixture models.
- Higher-order interaction capture.
- Fingerprint mutation and controlled drift scenarios.
- The `research` disclosure profile.

### Phase 4 — Broader platform

Add multi-table relationships, hierarchical entities, optional advanced generative ML models, privacy-enhancing mechanisms, dataset and fingerprint version management, an API and an interactive visual designer for distributions, dependencies and temporal behavior.

### 9.1 MVP acceptance criteria

| Capability | Acceptance criterion |
| --- | --- |
| Portability | Fit a dataset, save the fingerprint, then generate in an isolated process without the source data. |
| Schema | Output columns, logical types and configured hard constraints match the contract. |
| Record count | Fixed-count mode generates exactly the requested N, including documented edge cases. |
| Reproducibility | Identical fingerprint, engine configuration and seed reproduce output under the stated execution contract. |
| Univariate fidelity | Predefined benchmark datasets meet documented, per-metric tolerances on **sealed** targets and row-level holdout. |
| Dependence fidelity | Joint generation beats the independent-marginals baseline on sealed dependency metrics on every benchmark where dependence exists. |
| Mixed types | Categorical–numeric and missingness–value associations survive generation measurably better than the baseline. |
| Validation | Reports separate calibration, sealed and holdout results, and identify passed and failed targets with enough detail to reproduce the evaluation. |
| Compare | Two fingerprints of the same dataset at different time periods (or with injected drift) produce a drift report that localizes the change to the columns and pairs actually altered. |
| Disclosure | Every fingerprint has a policy; under `standard`, no stored category or cell has support below the policy minimum, and the disclosure diagnostics are present. |
| Scalability | Benchmark runtime and peak memory on specified hardware for 10k, 100k, 1M and, where feasible, 10M rows. |
| Robustness | Invalid fingerprints, impossible constraints and incompatible requests produce actionable errors. |
| Safety | Loading never executes code: a tampered archive fails checksum validation, and an unknown expression fails grammar validation. Source identifiers are never copied. |

Quantitative fidelity and performance thresholds should be set after baseline measurements rather than inventing unsupported guarantees.

---

## 10. Research and benchmarking plan

Use controlled datasets with known data-generating processes to measure which fingerprint components are necessary for reconstruction. Then evaluate representative real datasets with held-out splits, using time-aware or entity-aware splits where appropriate.

### 10.1 Benchmark datasets (selected before implementation)

Datasets are fixed **before** any profiler code is written, so that defaults are not tuned to whatever data happens to be at hand. Each is checked for license and redistribution terms, then pinned by content hash in `benchmarks/datasets.toml`.

| Dataset | Why it is in the set |
| --- | --- |
| UCI Adult (Census Income) | De facto standard; mixed types, moderate cardinality, strong categorical–numeric dependence. |
| A credit-default dataset (e.g., UCI Default of Credit Card Clients) | Numeric-heavy, skewed amounts, correlated repayment history. |
| A dataset with substantial real missingness (to be selected) | Exercises missingness indicators and MAR-like structure. |
| A high-cardinality categorical dataset (to be selected) | Exercises top-k pooling and the disclosure policy. |
| A small table (< 2,000 rows) | Stress-tests disclosure risk where empirical samplers approach memorization. |
| Known-process synthetic suite (below) | Ground truth is known exactly, so recovery can be measured, not just similarity. |

Temporal datasets are selected at the start of Phase 2.

### 10.2 Controlled experiments

| Experiment | What it tests |
| --- | --- |
| Independent marginals | Distribution fitting and sample-size behavior. |
| Anscombe-like relationships | Ability to distinguish nonlinear or outlier-driven structure despite similar descriptive statistics. |
| XOR and higher-order interactions | Whether multivariate modeling improves over pairwise-only approaches. |
| Skewed and heavy-tailed populations | Fidelity of extremes and rare events. |
| Mixed-type and sparse categories | Discrete/continuous dependencies and rare groups. |
| Mixture populations | Segment-level and global fidelity. |
| Seasonal/autoregressive series | Trend, periodicity, phase and residual dependence. |
| Irregular event data | Interarrival and burstiness fidelity. |
| Missingness and deterministic rules | Joint missingness and structural integrity. |
| Regime shifts | Drift and changepoint behavior. |

### 10.3 Baselines and ablation

Compare independent marginal sampling, empirical or bootstrap baselines where privacy policy permits, simple copulas, conditional models and selected established synthetic data packages. Evaluate reconstruction on sealed targets and row-level holdout, never on calibration targets.

Remove fingerprint layers one at a time to quantify their incremental value. Vary source sample size, generated row count, number of columns, fingerprint storage size, model complexity and computational budget. Report fidelity, runtime, memory and privacy diagnostics as separate dimensions rather than relying on a single leaderboard score.

### 10.4 The size–fidelity–leakage frontier

This is the project's signature experiment and a primary published output.

For each benchmark dataset:

1. Fit fingerprints across a grid of depths: quantile resolution, marginal family set, copula versus independent, and later mixture components and dependency order.
2. For each fingerprint, record:
   - its **size** in bytes, total and per layer;
   - its **fidelity** on sealed targets and row-level holdout, reported per metric family rather than as one score;
   - its **leakage** under several measures: membership-inference advantage, nearest-neighbour distance ratios against holdout, and attribute-inference accuracy on designated sensitive columns.
3. Plot the frontier: the fingerprints for which no other configuration is smaller, more faithful and less leaky all at once.

The frontier answers the guiding research question (§1.1) empirically. It also justifies the `strict` / `standard` / `research` policy defaults with data rather than intuition.

### 10.5 Research hypotheses

- Executable distribution representations improve reconstruction compared with storing only conventional descriptive statistics.
- Type-aware dependency representations improve joint fidelity over Pearson-only or independent-marginal generation.
- Temporal fingerprints preserve ordered behavior that cross-sectional generators lose.
- Adaptive selection of model complexity can improve the fidelity/storage/runtime trade-off.
- Calibration against measured fingerprints improves targeted characteristics, but independent validation is necessary to assess generalization.
- Increasing fingerprint detail can improve fidelity while increasing privacy exposure; the relationship must be measured rather than assumed.
- The gap between calibration-target and sealed-target fidelity is a reliable early indicator of profile overfitting.
- For mixed-type tables, encoding choices (§3.9) matter more to joint fidelity than the choice of copula family.

---

## 11. Privacy, limitations and open design questions

A finite collection of summary statistics generally cannot uniquely identify the original joint probability distribution. Multiple data-generating processes can match the same fingerprint. Consequently, the engine should promise fidelity only to explicitly defined and measured properties, not perfect recovery of the original population or its causal mechanisms.

A fingerprint without raw records is not necessarily anonymous. Exact category frequencies, rare combinations, extreme values, empirical quantiles and fitted models can expose information about individuals. A portable fingerprint should be treated as a potentially sensitive derived artifact unless a suitable privacy assessment establishes otherwise.

The disclosure policy (§4.3) operationalizes this from the first release: minimum-support thresholds, category pooling, tail clipping, coarsened statistics and regenerated identifiers. Beyond that, consider bounded inputs, model leakage testing and differential privacy where justified. Formal differential privacy requires a defined adjacency model, mechanism, privacy budget and accounting across fitting operations; nearest-neighbor distance alone does not provide that guarantee.

Additional open design questions:

- How compact can a fingerprint be before it loses task-relevant information?
- Which dependency structures deserve explicit representation, and how should they be selected?
- How should the engine balance global, subgroup, tail and temporal fidelity when they conflict?
- How should time horizon, event volume and entity population be reconciled when N changes?
- How can calibration avoid overfitting the profile at the expense of unmeasured joint structure?
- Which aspects of temporal and structural behavior can be learned reliably without user-provided semantics?
- What serialization and interoperability standard best supports long-term model portability?
- What privacy guarantees are achievable for each model family and fingerprint depth?
- How should sealed target families be chosen so they are representative without starving calibration?
- What is the right category-ordering heuristic for frequency-interval encoding?
- Naming: "ectype" is descriptive but generic, and the fingerprint is the real product. Should the name reflect that? Should `.dfp` be kept after a collision check?

---

## 12. Product opportunities

A standardized statistical fingerprint is useful beyond synthetic record generation. The first two items below are the primary target (§1.4); the rest follow from the same artifact.

- **ML development and benchmarking:** Generate controlled datasets with known ground truth, confounders, signal strength and distribution shift.
- **Drift monitoring:** Compare fingerprints across snapshots, environments or time periods.
- **Software testing:** Produce realistic test data at arbitrary scale without copying production records.
- **Data engineering:** Stress-test pipelines, transformations, schemas and quality rules.
- **Scenario simulation:** Modify distributional assumptions and model alternative population behavior.
- **Research:** Quantify information retention and reconstruction under different model representations.
- **Data sharing:** Exchange approved statistical representations subject to privacy and governance controls.
- **Enterprise architecture:** Maintain versioned statistical contracts as complementary artifacts to schema and data catalogs.

A future visual interface could expose distribution fitting, conditional dependencies, temporal decomposition, fingerprint differences, scenario editing, constraint diagnostics and convergence plots. The underlying library should remain usable without the UI.

---

## 13. Positioning

**ectype is a statistical data compiler.**

Its primary purpose is to extract, encode and reconstruct measurable statistical behavior from tabular datasets. The synthetic dataset is a generated output; the fingerprint is the reusable representation.

```text
Source data → Statistical fingerprint → Synthetic population
                       ↓
          Compare · Mutate · Version · Validate
```

The long-term objective is to establish a portable statistical blueprint that is inspectable, configurable and executable: one that enables synthetic generation, simulation and comparison while making fidelity, limitations and privacy trade-offs explicit.

What sets it apart, in one line each:

- **Safe artifact:** declarative and checksummed, it never runs code on load.
- **Useful without generation:** Compare and Diff work for drift and dataset contracts.
- **Honest by construction:** sealed targets separate evidence from the objective.
- **Measured trade-offs:** size, fidelity and leakage are published as a frontier, not hidden in one score.

---

*This document consolidates the project concept into a proposed architecture. No code has been implemented, no empirical performance or fidelity results are claimed, and the package name, file format, API and phase ordering remain design proposals.*
