# CLI reference

Every command and flag of `ectype`, transcribed from its `--help` output. Run
`ectype COMMAND --help` for the same text on your installed version.

If the `ectype` script is not on your `PATH`, use `python -m ectype.cli`.

## Exit codes

Every command uses the same codes.

| Code | Meaning |
| --- | --- |
| 0 | Success. |
| 1 | A check failed: `validate` failed, `compare --fail-on-drift` found drift or was inconclusive, `relational validate` failed, or `mutate`/`calibrate` wrote a result that did not achieve the request (unless `--allow-partial`). |
| 2 | Usage error: an unknown option, a missing or bad argument or option value (`--seed -1`, `--shift amount=abc`), an unsupported output extension, or an input file that does not exist. |
| 3 | Any other error. An input file that exists but cannot be read (a directory, no permission, not a valid table, fingerprint or JSON file); an output that cannot be written; a library error such as a corrupt or tampered fingerprint or an infeasible constraint (any `EctypeError`); or an unexpected internal error, whose message asks you to rerun with `--debug`. |
| 130 | Interrupted (Ctrl+C). |

Errors print one line to stderr, starting with `ectype: error:`; an error in the arguments
prints the command's usage first, and an unknown option is named with the closest valid one.
Add `--debug` (to any command) for the full traceback.

## Commands

| Command | Purpose |
| --- | --- |
| [`profile`](#profile) | Fit a fingerprint to a table and write a `.dfp`. |
| [`inspect`](#inspect) | Print a fingerprint: a human summary (default), or the manifest as YAML or JSON. |
| [`constraints`](#constraints) | List confirmed and suggested constraints (the default action), or confirm suggestions by alias or id. |
| [`generate`](#generate) | Generate exactly `--rows` rows. |
| [`validate`](#validate) | Validate a synthetic table against a fingerprint, optionally with a real holdout. |
| [`compare`](#compare) | Drift between two fingerprints (`a` is the reference). |
| [`calibrate`](#calibrate) | Correct post-processing distortion using calibration targets only. |
| [`timeseries`](#timeseries) | Generate time-ordered output from a fingerprint with a temporal section. |
| [`mutate`](#mutate) | Create a scenario fingerprint. |
| [`merge`](#merge) | Mix compatible fingerprints into a population mixture. |
| [`author`](#author) | Build a fingerprint from a JSON spec with no source data. |
| [`schema`](#schema) | Print the manifest JSON Schema, or write it with `-o`. |
| [`relational`](#relational) | Multi-table fingerprints (`.dfpr`). |
| [`quality`](#quality) | Print the data quality analysis of a table (or of a `research` fingerprint); with `--details`, write a local page of examples read from the table. |
| [`report`](#report) | Write a one-page HTML profile of a fingerprint (or of a table fitted first), or a comparison page of two fingerprints. |

## Global options

```text
usage: ectype [-h] [--debug] [--version] COMMAND ...

Statistical fingerprinting and synthetic reconstruction for tables.

positional arguments:
  COMMAND
    profile    fit a fingerprint to a table
    inspect    show a fingerprint's manifest
    quality    data quality analysis of a table, by pillar
    constraints
               list suggested/confirmed constraints; confirm suggestions
    generate   generate synthetic rows
    validate   validate synthetic data against a fingerprint
    compare    drift between two fingerprints
    calibrate  correct post-processing distortion using calibration targets only
    timeseries
               generate time-ordered output from a temporal fingerprint
    mutate     create a scenario fingerprint
    merge      mix compatible fingerprints
    author     build a fingerprint from a JSON spec (schema-driven mode)
    relational
               multi-table fingerprints (.dfpr)
    schema     print the manifest JSON Schema
    report     one-page HTML profile of a fingerprint, or a comparison of two

options:
  -h, --help   show this help message and exit
  --debug      show full tracebacks on errors
  --version    show program's version number and exit

exit codes: 0 ok, 1 a check failed, 2 usage error or missing input, 3 any other error
```

## profile

Fit a fingerprint to a table and write a `.dfp`. Reads `.parquet`, `.csv`, `.arrow` and the other formats `read_table` accepts. `--override` sets a column's logical type and/or role (`store=categorical`, `comment=:excluded`, `zip=categorical:feature`); `name=:pseudonym` replaces a column's values by stand-in tokens and `name=:feature` keeps the real values of a column the profiler pseudonymised (see [Personal-looking columns](04-profiling.md#personal-looking-columns)). `--constraint` adds a hard constraint; `--derived` a computed column. `--structure` chooses which relationships are modeled directly, so that they hold by construction: with `auto` (the default) and `confirmed`, a constraint that orders two columns (`start <= end`) or states an identity (`total == qty * price`) is, and `auto` also takes the near-certain suggestions, computes columns that are a function of another column and keeps the weekly pattern of dates (see [Weekly patterns of dates](04-profiling.md#weekly-patterns-of-dates)); every other constraint, and every constraint with `off`, is enforced by rejection. `--effort` chooses how much fitting time to spend when you would rather not name a model (`fast`: the Gaussian copula; `balanced`, the default: the chain copula, with its tree search limited on very wide or tall tables; `best`: the chain copula in full); `--joint` names the joint model yourself and wins over `--effort`; `--joint-option` passes an option to the model's fit (see [Joint models](04-profiling.md#joint-models)). `--temporal time=COL[,entity=COL]` (or `--temporal auto`) fits a temporal section as well (see [Time series](10-time-series.md)); without it the profiler looks for a panel or series and prints what it suggests, and `--no-temporal-suggestions` turns that off (see [Suggested panels](10-time-series.md#suggested-panels)). Prints a summary, the joint model that was fitted and why (and what was limited to keep the fit short, if anything was), the number of suggested constraints and any disclosure warnings. See [Profiling](04-profiling.md) and [Structural relationships](04-profiling.md#structural-relationships). `name=:reference` models a repeating key by how many rows share it and generates fresh keys (see [Reference keys](04-profiling.md#reference-keys)). `--entity` declares an [entity group](04-profiling.md#entity-groups): `--entity branch=branch_town,branch_manager`. `--rare-stand-ins pool` writes the rows of a pseudonymised column that hold a rare value as `__other__` instead of fresh stand-ins (see [Personal-looking columns](04-profiling.md#personal-looking-columns)). `--email-domains providers` keeps the public mail providers of an identifier column of e-mail addresses, with their shares; by default (`replace`) nothing about its domains is stored (see [Privacy](12-privacy.md)). `--privacy-unit customer_id` names the column(s) whose distinct values are the entities the minimum support counts, at the levels `entity` and `strict` (an error at levels that count rows; see [Privacy units](12-privacy.md#privacy-units-counting-entities-not-rows)). `--no-copies` models a column that is a copy of another on most rows as two columns (see [Copies and near-copies](04-profiling.md#copies-and-near-copies)). The fit also analyses the data quality of the table and the summary ends with the six pillar scores and the three most important findings; under `standard` and `strict` the analysis stays with the data (shown here and by `ectype quality DATA`, never written to the fingerprint), under `research` it is stored; `--no-quality` skips the analysis (see [Data quality](21-data-quality.md)).

```text
usage: ectype profile [-h] [--debug] -o OUTPUT [--policy {research,standard,entity,strict}]
                      [--seed SEED] [--sealed-fraction SEALED_FRACTION] [--name NAME]
                      [--override COL=TYPE[:ROLE]] [--constraint EXPR] [--derived COL=EXPR]
                      [--entity KEY=ATTR[,ATTR...]] [--coordinates LAT,LON] [--no-coordinates]
                      [--no-copies] [--temporal time=COL[,entity=COL]]
                      [--no-temporal-suggestions] [--effort {fast,balanced,best}]
                      [--joint {chain_copula,gaussian_copula,forest_copula,gaussian_mixture_copula,vine_copula,auto,independent}]
                      [--joint-option KEY=VALUE] [--structure {auto,confirmed,off}]
                      [--privacy-unit COL[,COL]] [--rare-stand-ins {expand,pool}]
                      [--email-domains {replace,providers}] [--progress | --no-progress]
                      [--quality | --no-quality]
                      input

positional arguments:
  input                 source table (.parquet, .csv, .arrow, ...)

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  -o OUTPUT, --output OUTPUT
                        output fingerprint (.dfp)
  --policy {research,standard,entity,strict}
                        the disclosure level: research, standard (default), entity (counts a
                        known entity), strict (also a suggested one, minimum 20); you choose the
                        trade (ADR-0029)
  --seed SEED
  --sealed-fraction SEALED_FRACTION
  --name NAME           dataset name stored in the fingerprint (default: dataset; the input
                        file's name is not stored unless you pass it here)
  --override COL=TYPE[:ROLE]
                        override a column's logical type and/or role (repeatable)
  --constraint EXPR     hard constraint expression (repeatable)
  --derived COL=EXPR    derived column expression (repeatable)
  --entity KEY=ATTR[,ATTR...]
                        declare an entity group: every value of the key column has one value of
                        each attribute column, which is then looked up from the key (repeatable)
  --coordinates LAT,LON
                        declare a coordinate pair, modelled as one place (repeatable; any two
                        numeric columns, also projected coordinates). Without it, pairs are found
                        by name with --structure auto
  --no-coordinates      model latitude and longitude as separate columns (no pair is detected)
  --no-copies           do not look for copies and near-copies (a column that equals another on
                        most rows, ADR-0021): such a pair is modeled as two columns
  --temporal time=COL[,entity=COL]
                        fit a temporal model as well: a panel or per-entity events with an entity
                        column, a series without one (what the profiler suggests is printed after
                        a fit and by inspect; 'auto' detects the shape); generate time-ordered
                        output with the timeseries command
  --no-temporal-suggestions
                        do not look for a panel or series to suggest
  --effort {fast,balanced,best}
                        how much fitting time to spend, when you would rather not choose a model:
                        fast (the Gaussian copula: the shortest fit, the least faithful),
                        balanced (default: the chain copula, with its tree search limited to a
                        work budget on very wide or tall tables; the output says when) or best
                        (the chain copula in full, however long a wide table takes)
  --joint {chain_copula,gaussian_copula,forest_copula,gaussian_mixture_copula,vine_copula,auto,independent}
                        name the model of how columns move together yourself (default: chosen by
                        --effort, which fits chain_copula): chain_copula (sequential conditional
                        trees, the closest to the source), gaussian_copula (one correlation
                        matrix: the fastest and smallest), forest_copula,
                        gaussian_mixture_copula, vine_copula, auto (fit them all and keep the
                        default unless another is clearly better on the calibration targets;
                        several times slower) or independent (baseline: no dependence)
  --joint-option KEY=VALUE
                        an option of the joint model's fit (repeatable), e.g. max_predictors=32
                        or n_trees=3 for chain_copula; overrides what --effort sets
  --structure {auto,confirmed,off}
                        model orderings (a <= b) and identities (c == a * b) directly, so they
                        hold by construction: auto (default: confirmed constraints, and
                        suggestions that are all but certain), confirmed (confirmed constraints
                        only) or off (every column modeled separately, constraints enforced by
                        rejection)
  --privacy-unit COL[,COL]
                        the column(s) whose distinct values are the entities to protect, such as
                        a customer or a store (ADR-0029); counted at the levels entity and
                        strict, where a stored value then stands for that many distinct entities,
                        not rows
  --rare-stand-ins {expand,pool}
                        rows of a pseudonymised column whose value is below the support minimum:
                        expand (default: fresh stand-ins whose sizes are not learned from the
                        rare values) or pool (generated as __other__)
  --email-domains {replace,providers}
                        domains of an identifier column of e-mail addresses: replace (default:
                        every domain replaced by one reserved example domain; nothing about the
                        domains is stored) or providers (public mail providers held by enough
                        addresses are kept, with their shares; every other domain is replaced by
                        a stand-in)
  --progress, --no-progress
                        show the expected fit time and the step the fit is in, on standard error,
                        when the fit is expected to take more than 10 seconds (default: only when
                        standard error is a terminal)
  --quality, --no-quality
                        analyse the data quality of the table (six pillars scored from 0 to 100,
                        shown at every fit; stored in the fingerprint under research only;
                        default: on); --no-quality skips it
```

**Progress and quiet operation.** A fit that the engine expects to take more than 10 seconds
announces itself on standard error when standard error is a terminal: the size of the table, the
expected time on the reference machine, then one line as each step starts, and the time taken at
the end. Standard output is the same as without it, and nothing is printed when standard error is
redirected (a script, a pipe, a log), so scripts see no change. `--progress` turns the lines on
for a redirected standard error too (still only for a fit expected to take more than 10 seconds);
`--no-progress` turns them off on a terminal. An input file of 200 MB or more is announced while
it is read. For a table of 4.8 million rows by 18 columns: Exit codes are not affected.

```text
ectype: fitting 4,775,651 rows x 18 columns, statistics from 500,000 rows; expected to take about 2 min 19 s (estimate for the reference machine, ADR-0024)
ectype: [0:00] column types
ectype: [0:03] sampling rows
ectype: [0:03] structure
ectype: [0:16] marginals
ectype: [0:24] encoding
ectype: [0:43] joint model
ectype: [1:05] targets
ectype: fitted in 1 min 18 s
```

When a fit used fewer rows than the table has (see [Large tables](04-profiling.md#large-tables)),
the summary on standard output says so in a `budget:` line, and `ectype inspect` shows the same
note.

## inspect

Print a fingerprint: a human summary (default), or the manifest as YAML or JSON. Sealed target values are never printed, only their counts, families and seal hash. The summary ends with the whole data quality analysis of a `research` fingerprint, or a line saying the file holds none (see [Data quality](21-data-quality.md)); with `--format json` or `yaml` the analysis is under the key `quality`, next to the manifest. When the fingerprint models relationships directly, the summary lists them under `Transforms:` (target, kind, the base or inputs, and the rule), and the column table shows a computed column's effective model, such as `start + delta (gamma)` or `qty * price`.

```text
usage: ectype inspect [-h] [--debug] [--format {yaml,json,summary}] fingerprint

positional arguments:
  fingerprint

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  --format {yaml,json,summary}
```

## constraints

List confirmed and suggested constraints (the default action), or confirm suggestions by id. Each constraint is listed by its readable alias (`unit_price_le_revenue`), derived from its rule, with its stored id in brackets; `--confirm` takes either. `--confirm` is repeatable and needs `-o OUT.dfp` or `--in-place`; the file is written atomically. See [Suggested constraints](04-profiling.md#suggested-constraints).

```text
usage: ectype constraints [-h] [--debug] [--list] [--confirm ID] [-o OUTPUT] [--in-place]
                          fingerprint

positional arguments:
  fingerprint

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  --list                list constraints
  --confirm ID          confirm a suggested constraint by its alias or id (repeatable)
  -o OUTPUT, --output OUTPUT
                        write the updated fingerprint here
  --in-place            overwrite the input fingerprint
```

## generate

Generate exactly `--rows` rows. The format follows the output extension: `.parquet`/`.pq` and `.csv` are streamed chunk by chunk; `.arrow`/`.ipc`/`.feather` are built in memory. Without `--seed`, the fingerprint's default seed is used. `--manifest` writes the run manifest JSON. See [Generating](05-generating.md).

```text
usage: ectype generate [-h] [--debug] --rows ROWS [--seed SEED] [--chunk-size CHUNK_SIZE] -o
                       OUTPUT [--manifest MANIFEST]
                       fingerprint

positional arguments:
  fingerprint           fingerprint file (.dfp)

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  --rows ROWS           number of rows to generate
  --seed SEED           random seed (default: the seed stored in the fingerprint)
  --chunk-size CHUNK_SIZE
                        rows per generated chunk (default: the fingerprint's setting); the same
                        seed, chunk size and thread count give the same rows
  -o OUTPUT, --output OUTPUT
                        output (.parquet, .csv or .arrow)
  --manifest MANIFEST   write the run manifest JSON here
```

## validate

Validate a synthetic table against a fingerprint, optionally with a real holdout. Prints the summary and `RESULT: PASSED` or `RESULT: FAILED`. Exit 1 when validation fails: a structural check, a hard constraint, or a sealed target that fails beyond sampling noise under the multiplicity-controlled verdict. `--sensitivity` sets that verdict's false-discovery rate (`strict` q=0.20, `standard` q=0.05, `lenient` q=0.01, or a number). See [Validating](06-validating.md#the-sealed-verdict).

```text
usage: ectype validate [-h] [--debug] [--holdout HOLDOUT] [--json JSON] [--html HTML]
                       [--sensitivity SENSITIVITY]
                       fingerprint synthetic

positional arguments:
  fingerprint
  synthetic

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  --holdout HOLDOUT     real holdout table
  --json JSON           write the JSON report here
  --html HTML           write the HTML report here
  --sensitivity SENSITIVITY
                        false-discovery rate of the sealed verdict: strict (q=0.20), standard
                        (q=0.05, default), lenient (q=0.01), or a number in (0, 1)
```

## compare

Drift between two fingerprints (`a` is the reference). Prints the summary and `RESULT: DRIFT`, `RESULT: NO DRIFT` or `RESULT: INCONCLUSIVE` (some targets could not be compared and no drift was found among the rest). Exits 0 unless `--fail-on-drift` is given; then drift or an inconclusive comparison exits 1. Target drift is decided against the two-sample sampling noise with Benjamini-Hochberg control over all matched targets; `--sensitivity` sets the false-discovery rate (`strict` q=0.20, `standard` q=0.05, `lenient` q=0.01, or a number). See [Drift](07-drift.md#the-decision-rule).

```text
usage: ectype compare [-h] [--debug] [--json JSON] [--html HTML] [--fail-on-drift]
                      [--sensitivity SENSITIVITY]
                      a b

positional arguments:
  a
  b

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  --json JSON
  --html HTML
  --fail-on-drift       exit 1 if drift is found or the comparison is inconclusive
  --sensitivity SENSITIVITY
                        false-discovery rate of the target-drift decision: strict (q=0.20),
                        standard (q=0.05, default), lenient (q=0.01), or a number in (0, 1)
```

## calibrate

Correct post-processing distortion using calibration targets only. Writes the calibrated fingerprint even when calibration does not converge; in that case it exits 1 unless `--allow-partial` is given. `--report` writes the full result as JSON. A failing target on a column computed by a structural transform is corrected through its hidden gap; see [Calibration](08-calibration.md) and [Columns computed by a structural transform](08-calibration.md#columns-computed-by-a-structural-transform).

```text
usage: ectype calibrate [-h] [--debug] -o OUTPUT [--iterations ITERATIONS] [--samples SAMPLES]
                        [--seed SEED] [--tolerance-scale TOLERANCE_SCALE]
                        [--time-budget TIME_BUDGET] [--report REPORT] [--allow-partial]
                        fingerprint

positional arguments:
  fingerprint

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  -o OUTPUT, --output OUTPUT
  --iterations ITERATIONS
  --samples SAMPLES
  --seed SEED
  --tolerance-scale TOLERANCE_SCALE
  --time-budget TIME_BUDGET
  --report REPORT       write the calibration report JSON here
  --allow-partial       exit 0 even if calibration does not converge (the output is written
                        either way)
```

## timeseries

Generate time-ordered output from a fingerprint with a temporal section. `--start` with `--end` or `--periods` sets the window; `--freq` overrides the fitted cadence; `--rows` sets a fixed row count for event models; `--count-policy natural` lets event models sample the count; `--entities` sets the number of entities for panel and entity event models (default: as many as in the source; it is ignored, with a warning, for a model without entities). For a panel, a command with no window or size (no `--start`, `--end`, `--periods` or `--rows`) generates the source's shape: its window and cadence, as many new entities, lifetimes drawn like the source's, one row per entity per period. See [Time series](10-time-series.md).

```text
usage: ectype timeseries [-h] [--debug] -o OUTPUT [--start START] [--end END] [--periods PERIODS]
                         [--freq FREQ] [--rows ROWS] [--entities ENTITIES]
                         [--count-policy {fixed,natural}] [--seed SEED]
                         fingerprint

positional arguments:
  fingerprint

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  -o OUTPUT, --output OUTPUT
  --start START
  --end END
  --periods PERIODS
  --freq FREQ           polars duration, e.g. 1d, 1h
  --rows ROWS
  --entities ENTITIES   number of entities (panels / entity event streams); default: as many as
                        in the source
  --count-policy {fixed,natural}
                        default: fixed; for a panel with no window or size given, natural (the
                        source's shape)
  --seed SEED
```

## mutate

Create a scenario fingerprint. `--shift`, `--scale`, `--mean-multiplier`, `--missing-rate` and `--correlation` are repeatable; `--spec` reads any `mutate()` keyword arguments (including `category_probs` and `drift`) from a JSON file. The new fingerprint is written even if a change is not achieved within tolerance; then the command exits 1 unless `--allow-partial` is given. At least one change is required (exit 2 otherwise). A column computed by a structural transform is changed through its hidden gap, and a derived (identity) column through its inputs; a request that would break the relationship is a library error (exit 3). See [Mutate](09-scenarios-and-authoring.md#mutate) and [Scenarios and structural relationships](09-scenarios-and-authoring.md#scenarios-and-structural-relationships).

```text
usage: ectype mutate [-h] [--debug] -o OUTPUT [--shift COL=DELTA] [--scale COL=FACTOR]
                     [--mean-multiplier COL=M] [--missing-rate COL=RATE] [--correlation A,B=RHO]
                     [--spec SPEC] [--seed SEED] [--allow-partial]
                     fingerprint

positional arguments:
  fingerprint

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  -o OUTPUT, --output OUTPUT
  --shift COL=DELTA
  --scale COL=FACTOR
  --mean-multiplier COL=M
  --missing-rate COL=RATE
  --correlation A,B=RHO
  --spec SPEC           JSON file with mutate() keyword arguments
  --seed SEED
  --allow-partial       exit 0 even if a requested change is not achieved (the output is written
                        either way)
```

## merge

Mix compatible fingerprints into a population mixture. `--weights` defaults to equal weights. Each component keeps its own structural transforms, and the components may use different ones. See [Merge and interpolate](09-scenarios-and-authoring.md#merge-and-interpolate).

```text
usage: ectype merge [-h] [--debug] -o OUTPUT [--weights WEIGHTS] [--seed SEED]
                    fingerprints [fingerprints ...]

positional arguments:
  fingerprints

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  -o OUTPUT, --output OUTPUT
  --weights WEIGHTS     comma-separated, e.g. 0.3,0.7
  --seed SEED
```

## author

Build a fingerprint from a JSON spec with no source data. `--policy` overrides the spec's `build.policy`. See [Schema-driven authoring](09-scenarios-and-authoring.md#schema-driven-authoring).

```text
usage: ectype author [-h] [--debug] -o OUTPUT [--policy POLICY] [--seed SEED] spec

positional arguments:
  spec                  specification file (JSON)

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  -o OUTPUT, --output OUTPUT
                        write the fingerprint here (.dfp)
  --policy POLICY       disclosure policy: strict, standard or research (default: the spec's)
  --seed SEED           random seed for the build (default 0)
```

## schema

Print the manifest JSON Schema, or write it with `-o`.

```text
usage: ectype schema [-h] [--debug] [-o OUTPUT]

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  -o OUTPUT, --output OUTPUT
```

## relational

Multi-table fingerprints (`.dfpr`). See [Multi-table](11-multi-table.md).

```text
usage: ectype relational [-h] [--debug] ACTION ...

positional arguments:
  ACTION
    profile   fit a relational fingerprint
    generate  generate related tables
    validate  validate related tables

options:
  -h, --help  show this help message and exit
  --debug     show full tracebacks on errors
```

### relational profile

Fit a relational fingerprint. `--schema` is a JSON file with `tables` and `relationships`; give one `--table NAME=PATH` per table.

```text
usage: ectype relational profile [-h] [--debug] --schema SCHEMA [--table NAME=PATH] -o OUTPUT
                                 [--policy POLICY] [--seed SEED]

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  --schema SCHEMA       RelationalSchema JSON
  --table NAME=PATH
  -o OUTPUT, --output OUTPUT
  --policy POLICY
  --seed SEED
```

### relational generate

Generate every table into the output directory, one file per table. `--rows` is the row count of each root table.

```text
usage: ectype relational generate [-h] [--debug] --rows ROWS -o OUTPUT
                                  [--format {parquet,csv,arrow}] [--seed SEED]
                                  fingerprint

positional arguments:
  fingerprint

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  --rows ROWS           rows for each root table
  -o OUTPUT, --output OUTPUT
                        output directory
  --format {parquet,csv,arrow}
  --seed SEED
```

### relational validate

Validate related tables. Exit 0 when the relational sections (integrity, child counts, associations, cross-table constraints) pass, 1 otherwise; per-table results are reported but do not change the exit code.

```text
usage: ectype relational validate [-h] [--debug] [--table NAME=PATH] [--json JSON] fingerprint

positional arguments:
  fingerprint

options:
  -h, --help         show this help message and exit
  --debug            show full tracebacks on errors
  --table NAME=PATH
  --json JSON
```

## quality

Print the data quality analysis of a table: the six pillar scores with the inputs of each
(`R`, `C`, `E`, `K`), every finding most important first, and the checks that did not run and
why. INPUT is a table, fitted in memory first (`--policy` applies), or a `.dfp`: under
`standard` and `strict` the analysis stays with the data, so only a `research` fingerprint
holds one. `--json OUT.json` also writes the analysis. `--details OUT.html` reads the table again
(give it as INPUT, with `--fingerprint FP.dfp`) and writes a local page of example rows and
values for each finding; that page holds values from the data, says so at the top, and is not
for sharing. Nothing of it enters the fingerprint. See [Data quality](21-data-quality.md).

```text
usage: ectype quality [-h] [--debug] [--fingerprint FP.dfp] [--details OUT.html]
                      [--json OUT.json] [--policy {research,standard,entity,strict}]
                      INPUT

Print the data quality analysis of a table: six pillars (completeness, uniqueness, validity,
consistency, timeliness, plausibility), each scored from 0 to 100 from the shares its checks
flag, and the findings, most important first. Under standard and strict the analysis stays with
the data (give the table as INPUT); under research it is stored in the fingerprint, and a .dfp
shows it. With --details, read the table again and write a local page of example rows for each
finding: it holds values from the data and is not for sharing.

positional arguments:
  INPUT                 a fingerprint (.dfp), or a table (.csv, .parquet, ...) to analyse

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  --fingerprint FP.dfp  with a table as INPUT: the fingerprint fitted to it (default: fit one in
                        memory)
  --details OUT.html    write a local page of examples for each finding (needs the table)
  --json OUT.json       also write the analysis as JSON here
  --policy {research,standard,entity,strict}
                        disclosure policy of the fit, for a table without --fingerprint
```

## report

Write one self-contained HTML page that describes a table, built from its fingerprint alone: each column's distribution, how columns move together, the structure the engine found, what the disclosure policy did and the alerts worth a look. `INPUT` is a `.dfp`, or a table (any format `profile` reads), which is fitted in memory with the default settings and `--policy`, and not saved. The default output is `<input stem>-report.html` in the current folder; an existing file is overwritten, as by every other command (`--force` is still accepted and changes nothing), and the page is written atomically. `--detail auto` draws full column cards up to 200 columns, compact ones up to 1,000 and a list beyond, one level lower while the page is over `--max-bytes` (5,000,000 by default); a forced level is drawn as asked. `--columns` reports on a selection; an unknown name is a usage error. Prints the report's summary, the path, size, number of columns and level of detail, and one `warning:` line per warning. A missing input exits 2; a corrupt fingerprint exits 3.

Two fingerprints give a comparison page instead: the first is the reference, the second is compared with it, and the page shows what drifted, both drawn on one axis. The decision is the one `compare` makes, with the same `--sensitivity`. The default output is `<first stem>-vs-<second stem>-report.html`. `--columns`, `--detail` and `--policy` apply to one input and are a usage error with two; `--sensitivity` is a usage error with one. The command exits 0 whether or not drift is found; use `compare --fail-on-drift` to fail a pipeline on drift. When the page is over `--max-bytes`, only the most changed columns are drawn with a chart. See [Profile report](18-profile-report.md).

```text
usage: ectype report [-h] [--debug] [-o OUT.html] [--force] [--detail {auto,full,compact,list}]
                     [--columns A,B,C] [--max-bytes N] [--json OUT.json] [--title TEXT]
                     [--policy {research,standard,entity,strict}] [--sensitivity LEVEL] [--open]
                     INPUT [INPUT ...]

Write one self-contained HTML page that describes a table: each column, how columns move
together, the structure the engine found and what the disclosure policy did. The page is built
from the fingerprint alone, so its size does not grow with the data and it shows nothing the
fingerprint does not hold. Two fingerprints give a comparison page: what drifted between the
first (the reference) and the second, side by side.

positional arguments:
  INPUT                 a fingerprint (.dfp), or a table (.csv, .parquet, .arrow, ...) to fit in
                        memory first; or two fingerprints to compare

options:
  -h, --help            show this help message and exit
  --debug               show full tracebacks on errors
  -o OUT.html, --output OUT.html
                        the page to write (.html); default: INPUT's name with -report.html (for a
                        comparison, the two names joined by -vs-), in the current folder
  --force               accepted for compatibility; an existing output is overwritten, as by
                        every command
  --detail {auto,full,compact,list}
                        how each column is drawn: auto (default: full up to 200 columns, compact
                        up to 1,000, a list beyond, and one level lower while the page is over
                        --max-bytes), full, compact or list
  --columns A,B,C       report on these columns only (comma-separated)
  --max-bytes N         size budget of the page in bytes (default 5000000, at least 100000)
  --json OUT.json       also write the report's data as JSON here
  --title TEXT          heading of the page
  --policy {research,standard,entity,strict}
                        disclosure policy of the fit, for a table input only (default: the
                        profiler's default)
  --sensitivity LEVEL   for a comparison only, the false-discovery rate of the drift decision:
                        strict (q=0.20), standard (q=0.05, default), lenient (q=0.01), or a
                        number in (0, 1)
  --open                open the page in a browser
```

## Environment variables

| Variable | Used by |
| --- | --- |
| `ECTYPE_LLM_PROVIDER`, `ECTYPE_LLM_MODEL` | LLM provider for scenario drafts (see [Providers](09-scenarios-and-authoring.md#providers)). |
| `ANTHROPIC_API_KEY` | API key for the Anthropic provider; read from the environment only. |

Next: [Python API reference](15-python-api.md).
