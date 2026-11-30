# Changelog

## 0.3.1 (2026-11-30)

Version 0.3.1 repairs three faults in what a fingerprint stores. In the first, a column with
fewer filled cells than the policy's minimum was stored and generated from those cells. In
the second, for text columns of keys, the letter-and-digit layout of one key was stored as
the column's shape. In the third, one stored number of a panel varied between fits. Apart
from these repairs the models are those of 0.3.0. A fingerprint written by 0.3.1 records
the new engine version, so its hash differs from that of a 0.3.0 fit of the same table. The
fingerprint format stays 0.5.0: files written by 0.3.0 and by 0.3.1 load in either version.

### Privacy: a column with fewer filled cells than the minimum
- **What happened.** From 0.1.0 to 0.3.0, under `standard` and `strict`, a column that was
  empty but for a few rows was fitted from those rows. "A few" means fewer than the policy's
  minimum: 10 rows under `standard`, 20 under `strict`. When the filled rows held one value,
  the column became a constant. That value was stored as it was and written into every
  generated row, whether it was a number, a text or a date, even when a single row held it.
  When the rows held several values, the column's range and summary were stored from them:
  numbers rounded to the policy's significant digits, dates as they are. In our measurements
  on 0.3.0 with one row fewer than the minimum, each row holding another value, 112 to 415 of
  20,000 generated rows carried one of those numbers (at the policy's rounding) or dates. No
  generated row carried one of the texts or timestamps, and with two filled rows no generated
  row was filled at all. Two other routes led to the same result:
  - a column of numbers written as text, with missing-value texts (`""`, `"n/a"`, `"-"` and
    the like) in every other row. Where those texts were spelled in many ways, the numbers
    were stored (measured on 0.1.0, 0.1.1, 0.2.0 and 0.3.0). Where one such text filled every
    other row, the numbers were not stored. The fingerprint kept how many different numbers
    there were, and some generated rows held the stand-in label `__other__` in their place
    (measured on the same four versions);
  - a fit under a row limit (an option since 0.2.0), when the rows it read held only a few
    of a column's cells. The value of a single such cell was stored as the column's summary
    (measured on 0.2.0 and 0.3.0). In 0.3.0 with `joint="independent"` or
    `"gaussian_copula"`, 194 to 212 of 20,000 generated rows carried it at three generation
    seeds; with the default model none did in our runs. In 0.3.0 the fit failed when the rows
    read held none of the column's cells.
- **What 0.3.1 does.** Under `standard` and `strict`, four kinds of column are now fitted
  without the values of those few cells:
  - a column that has empty cells and fewer filled cells than the minimum is fitted as empty;
  - a column whose only value is held by fewer rows than the minimum is fitted as empty, also
    in a table of fewer rows than the minimum;
  - under a row limit, a column with fewer filled cells than the minimum among the rows the
    fit reads is fitted as empty, and the rows are read as for the same table with that column
    empty (a larger `row_limit`, or `effort="best"`, reads every row);
  - numbers written as text are counted after the missing-value texts are read as empty. A
    column of a few numbers beside one missing-value text, which the engine reads as
    categories, is fitted as a column of that text only.

  In our tests, each such fingerprint, every stored member included, is that of the same
  table with the column empty (or holding the missing-value text only), and the generated
  rows are those of that table. A fit that empties or replaces a column says so in a warning
  that names the column and the minimum; the warning is not stored. `research` keeps every
  value and fits as before.
- **What to do.** Fit again with 0.3.1, and replace the fingerprints and the generated files
  of tables that have such a column. A fingerprint written by 0.3.0 still loads in 0.3.1 and
  generates the same rows as before: those rows may hold the values.
- **Where the fix ends.**
  - A column with at least the minimum of filled cells is fitted as in 0.3.0, including one
    with between the minimum and twice the minimum. Its stored range and summary are computed
    from those cells and rounded to the policy's significant digits, and the dates of a range
    are stored as they are.
  - In a table with fewer rows than the minimum, a full column of different values is fitted
    as in 0.3.0, from a rounded summary of its rows. For a table of two rows, that means both
    values rounded to the policy's digits, and dates as they are.
  - A few numbers beside two or more spellings of missing-value texts are still read as
    categories when the column has fewer than 50 different texts, as in 0.3.0. No number is
    stored. The fingerprint still shows how many different numbers there were, and some
    generated rows hold `__other__` in their place.
  - Texts that are not numbers are not read this way. Dates written as text beside a
    missing-value text form a column of labels, as in 0.3.0: the missing-value text is one
    label among them, and labels held by fewer rows than the minimum are pooled into
    `__other__`. None of the pooled labels is stored or generated. The fingerprint still
    shows how many different labels were pooled.
  - Where the missing-value texts are spelled in many ways, the column is fitted as empty. Its
    fingerprint then shows that the column was emptied: it differs from that of a column of
    those texts only.
  - A column of linked tables follows the rule in each table's own fingerprint.
- **Changed behaviour.** Under `standard` and `strict`, a column of a small table that holds
  one value on every row is no longer generated as that value: fewer rows than the minimum
  hold it. Under a row limit, a column with fewer than the minimum of filled cells among the
  rows read is now generated empty. Before, it was fitted from those few cells, or the fit
  failed when there were none. A column of one missing-value text and a few numbers is now
  generated as that text only. Before, some generated rows held `__other__`. A fit that
  declares such a column a pseudonym, a reference key or a feature (by `overrides`), or an
  attribute of an entity group (`entities=`), now fails as it does for the same column
  without values, after the warning that names the column; in 0.3.0 most such fits ran and
  used those cells. The error keeps its message and adds the condition ("Column 'v' holds a
  value in fewer than 10 rows ... If the fit fails for that reason, remove the declaration for
  column 'v', or fit under the 'research' policy"), as it does for a declared coordinate pair
  and for an entity or value column of `temporal=`. A column
  declared an identifier of numbers or dates is fitted as empty and, as an empty column, cannot
  be generated; the warning says so. To fit the table, drop the declaration for that column,
  or fit under `research`.

### Privacy: the layout of one key stored as a column's shape
- **What happened.** From 0.1.0 to 0.3.0, under `standard` and `strict`, a text column of
  keys or codes stored the most common shape of its values (letters as `A`, digits as `9`,
  for example `AA-9999`) as the column's `pattern`, however few rows had that shape. When
  every key has a layout of its own, as UUIDs do, the stored pattern was the layout of one
  source key: which of its characters are letters and which are digits. The same happened
  when fewer keys than the policy's minimum shared a layout. The report page showed the
  stored pattern as the column's shape. Generated rows did not use it: in our measurements
  no generated key had the stored layout.
- **What 0.3.1 does.** A shape is stored only when at least the policy's minimum of rows
  have it: 10 rows under `standard`, 20 under `strict`. A column of keys that each have a
  layout of their own stores no shape. A shape that many keys share, such as `AA-9999` for
  all of them, is stored as before; where two shapes are about equally common, the one
  stored can differ from the one 0.3.0 stored. Generated rows do not change: in our
  measurements 0.3.1 generated the same rows as 0.3.0 for the same table, policy and seed.
  `research` stores the most common shape as before.
- **What to do.** Fit again with 0.3.1, and replace the fingerprints of tables that have
  such a key column. Files generated from them need not be replaced. A fingerprint written
  by 0.3.0 still loads in 0.3.1 and keeps its stored pattern until the table is fitted again.
- **Where the repair ends.** It concerns the stored shape of text columns only. How keys are
  generated is unchanged: as before, fresh keys that follow the formats many source keys
  share, or fresh UUIDs. The choice between the two is still made from the column's first 50
  values, so a single key of another layout among them changes it: the keys are then
  generated in the formats that enough source keys share, and a note states the share of
  keys whose format too few keys held (0.1% for one key in 1,000). That key's layout is not
  stored, and no generated key has it.

### Fixed
- **What happened.** In 0.2.0 and 0.3.0, when polars ran on four or more threads (by default
  it runs one per processor), the stored spread of a panel's out-of-range share (the `sd` of
  each `panel.range` target) varied between fits of the same table, and so did the
  fingerprint's hash. On one to three threads it did not.
- **What 0.3.1 does.** The value is now the same on every fit. In our measurements on four
  panels at 1 to 20 threads, every fit stored the value that 0.3.0 stores on one to three
  threads. In our measurements, two fits with different values generated the same rows with
  one seed, and `ectype validate` and `ectype compare` gave the same verdicts for both files;
  only that target's tolerance in the validation report differed.
- **What to do.** If you compare the fingerprint hashes of panel fits, fit again with 0.3.1.
  `ectype validate` reads this value as the tolerance of the panel's out-of-range check, so
  a validation report made against a fingerprint that 0.2.0 or 0.3.0 fitted on four or
  more threads can show another tolerance for that check than a report made against a new
  fit. Nothing else.

## 0.3.0 (2026-11-28)

Version 0.3 checks the table a fingerprint is learned from. Every fit scores the source
table's data quality in six pillars and lists what it found. Under `standard` and `strict`
the analysis stays with the data: shown at every fit and by `ectype quality DATA`, never
written to the fingerprint. Under `research` it is stored, so `ectype report` shows it
without the data. The models are those of 0.2: the same table, settings and seed give the
same rows as 0.2.0, and the benchmark results published for 0.2.0 stand. The fingerprint
format stays 0.5.0, and 0.2.0 reads files written by 0.3.0.

### Data quality, by pillar
- **A data quality analysis of the source table at every fit**
  ([ADR-0027](docs/adr/0027-data-quality.md)). Every fit now checks the table it learns from
  and scores six pillars from 0 to 100: completeness, uniqueness, validity, consistency,
  timeliness and plausibility. The checks reuse what the engine already finds while it models
  a table (orderings, totals, computed columns, keys and their attributes, near-copies, the
  grid and the outages of a panel) and add the ones no detector made (missing-value tokens and
  sentinels, duplicate rows and keys, text in number columns, unreadable and mixed dates,
  labels that differ only by case, gaps in time coverage, extreme values, heaping). A score is
  a stated function of the shares its checks flag, shown with its inputs so it can be
  recomputed; a pillar with nothing to check says "not applicable". It is shown by
  `ectype profile` (the six scores and the three most important findings), the new `ectype
  quality` command and `Fingerprint.quality` right after a fit. Under `standard` and `strict`
  it stays with the data and is never written to the fingerprint; under `research` it is
  stored, and `ectype inspect` and a *Data quality* section of the profile report and the
  comparison page show it from the fingerprint alone. `Profiler(quality="off")`
  (`--no-quality`) skips it. `ectype quality DATA --fingerprint FP.dfp --details OUT.html`
  writes a local page of example rows for each finding, marked as holding values from the data.

### Command line
- **The validation summary's note on the gap between calibration and sealed pass rates reads
  as an explanation, not a finding.** The line ended "(a large gap: fitted to the tuning
  targets, not the data)" whatever the gap was, so beside a gap of zero it looked like a
  verdict. It now ends "(a large positive gap means fitted to the tuning targets, not the
  data)". Nothing else in the summary changed.

## 0.2.0 (2026-11-28)

Version 0.2 models more of the structure real tables have: places, times of day, identifiers
in their own formats, columns that copy each other, entity attributes and replicate weights.
Tables with such structure are much harder to tell from real ones than under 0.1: on 30 public
development tables a classifier improved beyond noise on 16 and its median score fell from
0.793 to 0.682 (0.5 is chance). Tables without such structure are generated as before. Panels
keep their grid of one row per entity and period, and scenarios keep the relationships their inputs
share. Large tables fit faster and in bounded time, and the privacy report checks for copied
rows more strictly and says plainly what it found. Fingerprints are written in format 0.5.0;
files of 0.1 still load and generate.

### Realism: single columns
- **Columns a classifier told apart on their own now look like their source**
  ([ADR-0022](docs/adr/0022-single-column-realism.md)). A timestamp that takes a few values,
  each on many rows (the time a batch was exported), is generated as that set of times. A date
  keeps its spikes (a closing date, the end of a year). A whole-number column of `YYYYMMDD`
  dates is modeled as a date and generates valid dates only. Numbers kept as text keep their
  width, alignment, decimals per magnitude and missing-value token. A fitted family that would
  put a point mass where the data have none (a normal clipped at zero) is not used. Values are
  stored exactly only when at least `min_category_support` rows hold them, the rule for
  category labels. Measured on the development tables, the single-column classifier AUC of
  these columns fell from between 0.64 and 1.00 to between 0.50 and 0.55.
- A column whose rare values the minimum-support rule merges says so in a column note (profile
  output and report): how many distinct values were merged, their rows ("fewer than N" below
  the policy's support), and that `Profiler(policy="research")` keeps every value. This applies
  to a whole-number column modelled as a finite support and to a categorical with pooled
  labels.

### Realism: relationships between columns
- **Relations that hold on every row are found on wide tables too**
  ([ADR-0023](docs/adr/0023-joint-realism.md)). The constraint suggestions used to stop at
  their budget of 5,000 candidates, before the later column pairs and before any identity (an
  income that is never below another, a balance sheet whose sides agree). The orderings and
  identities beyond the budget are now screened together on a row sample and checked in full
  when the sample does not rule them out, and every suggestion reaches the structure planner
  (the fingerprint still lists the 50 strongest). A detected difference whose gap is most of its
  target (an ordering that holds by size) is enforced on the target's own model instead.
- **Copies and near-copies** ([ADR-0021](docs/adr/0021-near-copies.md)). With
  `structure="auto"` (the default) the profiler finds a column that equals another on most rows,
  or equals it times a power of ten, or rounded to its own decimals: a current and an original
  amount, a weight in grams and in kilograms, a timestamp exported twice, a mailing state next
  to a state. A copy that holds on every row, or on all but a few dirty rows, is computed like
  the other computed columns. A near-copy, which differs on more rows, is modeled as a copy plus
  a model of when and how it differs (a hidden column `__copy__<column>`), so the generated pair
  agrees about as often as the source pair and differs in about the same places. The values of
  the differing rows are kept only when there are at least ten times the policy's
  `min_category_support` of them (200 rows under `strict`, 100 under `standard`, 10 under
  `research`); the hidden column is modeled under the policy like any other column. What was
  found, and the candidates not used, are in `fp.manifest.diagnostics["copies"]` and in the
  columns' notes. `Profiler(copies="off")` (`ectype profile --no-copies`) models such a pair as
  two columns. Fingerprints of tables without copies are unchanged by this.

### Realism: identifiers and stand-ins ([ADR-0019](docs/adr/0019-identifier-and-stand-in-shapes.md))
- **Text identifiers are regenerated in the formats their values share**: a constant prefix
  such as `CUST-` and the class of every other position (digit, upper- or lower-case letter,
  hex digit). A format is stored only when `min_category_support` distinct values and 5% of the
  values have it. Keys that count up continue above the largest source key; random keys come
  from a permutation checked at fit time against every source value, so no generated
  identifier equals a source value.
- **E-mail addresses that are identifiers** (one address per row) are generated as e-mail
  addresses: the local part keeps its form and case, with letters that never spell a source
  local part. By default every address is at `example.com` and nothing about the source's
  domains is stored, as in 0.1. `Profiler(email_domains="providers")`
  (`ectype profile --email-domains providers`) keeps the public mail provider domains held by
  `min_category_support` addresses, with their shares, and replaces every other domain by a
  stand-in under `example.com`. It is not the default because it stores something 0.1 did not:
  which public providers the source uses and their shares. The option is recorded in the fit
  configuration only when it is `"providers"`, so a default fit keeps its configuration hash.
- **Rare values of a pseudonymised column become fresh stand-ins** of the column's style
  instead of `__other__`. How many stand-ins there are and their sizes follow from the pooled
  share and the policy only (see *Behaviour changes*).

### Realism: coordinates ([ADR-0017](docs/adr/0017-coordinate-pairs.md))
- **Latitude and longitude are modelled as one place.** A pair of columns whose names read as
  the halves of a location, and whose values agree on every row, is replaced in the model by
  one hidden column that names a cell of a tiling of the points. Every other column is
  generated given that place, and a generated point is drawn inside its cell, so points stay
  where the source has points (not in the sea or a lake). Measured on California Housing (a
  public table), the classifier AUC fell from 0.71 to 0.59 (mean of three seeds), with the
  membership AUC unchanged within its noise. `coordinates="off"` (`--no-coordinates`) keeps the
  earlier model; `coordinates=[("lat", "lon")]` (`--coordinates lat,lon`) declares a pair,
  projected coordinates included. What was found, and why a candidate was not used, is in
  `manifest.diagnostics["coordinates"]`.

### Realism: time of day ([ADR-0018](docs/adr/0018-time-of-day.md))
- **Generated timestamps keep the structure of their time of day** (`structure="auto"`): the
  step every source value is on (whole seconds, whole minutes, or midnight for a date stored as
  a timestamp), rounding to quarter hours and other heaping, and the shape of the day by
  weekday. Same-day ties and the order between timestamps are kept. A whole-number column of
  `HHMM` times generates valid times only.

### Realism: entity groups
- **Entity groups hold measured numbers and finer anchors**
  ([ADR-0023](docs/adr/0023-joint-realism.md)). An attribute may be a number every row of an
  entity repeats (a census tract's population share), for a key that is not a personal column;
  a stored value is held by at least the policy's minimum of rows, like a label. With the chain
  copula a group without an attribute of at most 64 values may be anchored by one of up to 255,
  so a key follows a ZIP code and the city drawn for that ZIP stays consistent with it.
- The fit checks its groups on rows drawn from the fitted model and notes a group that falls
  short ([ADR-0022](docs/adr/0022-single-column-realism.md), *Addendum*).

### Realism: replicate weights
- **Replicate weights are modelled through their ratio to the base weight**
  ([ADR-0023](docs/adr/0023-joint-realism.md)). A family of at least eight columns that rescale
  one base column per row becomes hidden ratio columns, and each replicate is the base times its
  ratio after generation (a sum of the new mode `ratio`; `manifest.diagnostics["ratios"]`).
  With the chain copula only.

### Panels and time series
- **The panel model keeps the grid, the scale and the range of business panels**
  ([ADR-0026](docs/adr/0026-panel-robustness.md)), for fingerprints fitted with `temporal=`:
  - Each value column is modelled on a log scale (non-negative, right-skewed, spread growing
    with the entity's level) or on its own scale (any negative value, or no such evidence), by
    a stated rule. A non-negative quantity with a few slightly negative readings (at most 1% of
    rows) can be modelled on a log scale. A whole-number column with one value on 95% of its
    rows (days open in a week) is a discrete state.
  - Panel output has one row per entity per period, whole numbers in whole-number columns and
    no values below zero in columns whose source has none; it applies bound rules (`col >= 0`)
    and stays within stored guards on the model scale. A stored bound held by at least
    `min_category_support` rows with no row beyond it (a percentage's 100, an hour's 23) is a
    hard limit, and an entity's level stays within the column's stored range.
  - Runs of zeros on entities whose values are otherwise far from zero (outages) and partial
    periods are left out of the fit and reported as counts; generated panels have no outages.
  - Entity levels are summarised with precision weights, so entities with a few periods do not
    widen the stored spread. The noise is an AR(1) whose variation within an entity and change
    between periods match the source's.
  - With no window and no size, panel output reproduces the source's shape (its window and
    cadence, as many new entities, lifetimes drawn like the source's; see *Behaviour changes*).
  - A confirmed panel fit is described in words in `ectype profile` and the report;
    seasonality that a short history cannot show is reported as "could not be assessed".
- **Panels and series are suggested, never applied silently**
  ([ADR-0020](docs/adr/0020-panel-suggestions.md)). An ordinary fit looks for a table of many
  rows per entity ordered in time (one row per station per day, many actions per contract) or
  one regular series, and suggests it: `Fingerprint.temporal_suggestions`, the output of
  `ectype profile` and `ectype inspect`, and the report's *Structure* section. The fit and the
  generated rows are unchanged until you confirm it by fitting again with
  `Profiler(temporal=suggestion)` or `ectype profile --temporal time=COL,entity=COL`. The
  evidence (a repeating key with one row per entity and time step, consecutive rows compared
  with time-matched and order shuffles, enough entities for the disclosure policy) is stored
  with each suggestion, under `manifest.diagnostics["temporal"]`, written only when there is
  one, so a table without a suggestion gets the same fingerprint as before.
  `Profiler(suggest_temporal=False)` (`--no-temporal-suggestions`) skips the search. See guide
  page 10.
- The suggestion says what was found and what confirming it is for ("For time-ordered output
  per entity, fit with --temporal time=COL,entity=COL (then generate with `ectype timeseries`).
  The table model is unchanged if you do nothing."), that the table has one row per entity per
  period, that ordinary generation produces duplicate and missing pairs, and the options that
  keep the grid. It does not present the panel as an improvement: on three public tables a
  confirmed panel gave an entity's rows a course from one period to the next and much lower
  membership scores, but rows that a classifier tells from real ones more easily, and its
  output has only the entity, the time and the numeric value columns.
- `ectype profile --temporal` fits a temporal section from the command line
  (`time=COL[,entity=COL]` or `auto`).

### Scenarios ([ADR-0025](docs/adr/0025-scenarios-keep-structure.md))
- **`merge` and `interpolate` keep the structure their inputs share.** They accept
  fingerprints with sums, entity groups, near-copies, coordinate pairs (with the same cells),
  replicate weights and dates written as numbers. Each input generates its rows with its own
  structure, and a relationship every input holds is kept by the merged fingerprint, so its
  rows satisfy it by construction, also after `mutate`. A relationship only some inputs hold is
  refused with a message that names it and the ways out, in Python and command-line form.
- `mutate` names a rule that ties a changed column to another and holds the change back
  (`ScenarioResult.limits`, `ectype.scenarios.check_rules`), and reports what moved per column
  (`ScenarioResult.effects`, `ectype.scenarios.effects`). A percent change on a whole-number
  column now moves its mean as requested.
- Scenario lineage records whether each input came from a spec or from data
  (`ectype.scenarios.origin`). Scenario error messages name columns and rules but no values or
  labels of the data (numbers are in `ScenarioError.details`).
- Fits with `structure="confirmed"` or `"off"` record the relationships they do not model
  (`manifest.diagnostics["not_modelled"]`), and `validate` reports how often generated rows keep
  them.
- `interpolate` is exported from `ectype`.

### Privacy report
- **Exact matches are checked on the full frames.** The size-matched exact-match rate
  subsamples the training rows to the holdout size, so with an 80/20 split a copied training
  row was found there only one time in four, and 1% of copied rows showed as an excess of about
  0.25%, below the 1% threshold. The new check compares every synthetic row with every training
  and holdout row, computes how many training-row matches chance explains given how often each
  row occurs among all real rows, and reports a significant excess (one-sided p < 0.001,
  z > 3.090) as the indicator `exact_match_beyond_chance`, the estimated share of copied rows:
  "elevated" for any such excess, "high" from 1%. The level is strict because the report is run
  often: at p < 0.01 a generator that copies nothing would be rated "elevated" in about one
  report in a hundred, at p < 0.001 in about one in a thousand, for a smallest detectable copy
  rate 22% to 45% higher. Measured on fabricated tables (40,000 training rows), it found 1% of
  copied rows in every repetition at the default sample size, 0.1% in 3 of 5 (in every
  repetition from 400,000 synthetic rows) and 0.01% at a million synthetic rows, and raised
  nothing in 155 samples that copy nothing, including low-variety rows where 99% of synthetic
  rows equal some training row by chance.
- Between one-sided p < 0.01 and p < 0.001 the excess is *suggestive*: no indicator is raised
  and the risk level does not change, but the statement says that the count is more than chance
  would usually give and not enough to call, and suggests a number of synthetic rows
  (`n_synthetic`, at most 10,000,000) at which copies of the estimated size would be found nine
  times in ten. On the fabricated tables, the two runs at 0.1% of copied rows that the stricter
  level does not flag at 40,000 synthetic rows are in this band.
- The report says in one plain sentence how many synthetic rows equal a training row, how many
  chance explains, and the smallest copy rate the sample size can detect
  (`exact_match_statement` in the JSON, a line in `summary()` and on the HTML page).
- The JSON report keeps every earlier key. The distance-to-closest-record section gains
  `n_synthetic_exact`, `n_train_exact`, `n_holdout_exact`, `train_match_count`,
  `holdout_match_count`, `train_match_expected`, `train_match_sd`, `exact_match_z`,
  `exact_match_beyond_chance`, `exact_match_suggestive`, `exact_match_suggested_n_synthetic`,
  `exact_match_detectable_rate` and `exact_match_statement`; `thresholds` gains
  `exact_match_beyond_chance`.
- **A rise in one membership score, explained.** On one public development table (Montgomery
  County food inspections) the membership score rose by 0.005 to 0.007 on each of three seeds
  (0.517 to 0.523), caused by the finer entity anchor of ADR-0023. No generated row equalled a
  training row, and every stored group entry is held by at least the policy's minimum of rows.

### Large tables and fit time ([ADR-0024](docs/adr/0024-fit-time.md))
- **Default fits are faster, with identical output**: 23% to 53% less time, measured on
  fabricated tables of 60,000 to 2,400,000 rows by 27 and 82 columns (a 2,400,000 x 82 table:
  4,928 s to 2,297 s). The fingerprints and generated rows of these fits are byte for byte what
  they were.
- **A fit learns its statistics from at most a fixed number of rows**, set by `effort`: 200,000
  for `"fast"`, 500,000 for `"balanced"` (the default), every row for `"best"`. A larger table is
  fitted on a simple random sample of that many rows, chosen by a seeded hash of each row's
  values and its occurrence among equal rows, so the choice depends neither on the order of the
  rows nor on the number of threads. Column types, reference keys, pseudonyms, identifiers and
  constants still see every row. Measured on fabricated tables, a default fit of 2,400,000 x 82
  takes 696 s (4,928 s before) and of 4,775,651 x 18 76 s (911 s), and the peak memory of the
  first falls from 11.7 to 4.1 GB. The fit records the decision in
  `manifest.diagnostics["budget"]`, and `ectype profile` and `ectype inspect` print it.
  `Profiler(row_limit=n)` sets the limit yourself; `row_limit=None` or `effort="best"`
  (`--effort best`) uses every row. Fits of tables within the limit are unchanged.
- `ectype profile` shows the expected fit time and the step the fit is in, on standard error,
  when the fit is expected to take more than 10 seconds and standard error is a terminal (or
  with `--progress`; `--no-progress` turns it off). Standard output and exit codes are
  unchanged. In Python, `Profiler(progress=callback)` receives the same steps
  (`ectype.budget.FitProgress`), and `ectype.budget.estimate_seconds(rows, columns)` gives the
  estimate.

### Reading files and the command line
- Reading a CSV no longer fails when a column changes kind after the rows polars guesses its
  type from: a whole-number column that later has decimals is read as numbers, and a column
  that later holds text (a code column with `XX` after thousands of numbers) as text, with one
  warning that names the column (`ectype profile` prints it as an `ectype: warning:` line).
- New options of `ectype profile`: `--coordinates`, `--no-coordinates`, `--no-copies`,
  `--rare-stand-ins`, `--email-domains`, `--temporal`, `--no-temporal-suggestions`,
  `--progress`; of `ectype timeseries`: `--count-policy` without a fixed default.

### Validation
- **`ectype.validate` checks panel output** (recognised, or `output="panel"`) against panel
  targets recorded at fit time: between-entity spread, within-entity variation, period-to-period
  change, lag-1 correlation, largest values against the entity's level, share outside the
  stored range and state shares, with structural checks for the grid, whole numbers and sign.
  Row-level output of a table with one row per entity and period gets an information line
  `grid` with the count of repeated pairs.
- Validation of an interpolated fingerprint discounts an interpolated step of a whole-number
  tail; the new tail rule is under *Behaviour changes*.
- A near-copy's target is validated like any other column: its targets are built on the source
  column, never on the hidden column.

### Reports
- The heading of a profile report is `--title` if given, else the fingerprint's stored name if
  it is not the default, else the name of the file the report was asked for (a table, or a
  `.dfp`). That is display only, at report time: nothing is stored in the fingerprint.
  `ectype.report(path)` does the same; `ectype.report(fp, display_name=...)` is new.
- The report and `ectype inspect` describe the new structure: near-copies with the computed
  columns, the time of day on each timestamp's card, coordinate pairs, replicate weights as the
  base times a ratio, and suggested panels.

### Format 0.5.0
Fingerprints are written in format 0.5.0. Every addition is written only when a fit uses it,
and a manifest that declares an earlier version may not use any of them (it is refused with a
message that names the feature). Files of formats 0.4.0 and earlier load and generate as
before. What was added, and what an engine before 0.2 (format 0.4) does with it, measured with
0.1.1 on fabricated fingerprints:

- `model.coordinates` (ADR-0017): that engine refuses to load the file, with an
  `IntegrityError` ("archive contains arrays the manifest does not reference") although the
  file is not damaged.
- `model.stand_ins` (ADR-0019): with stand-ins of a column whose values have a common shape
  (phone numbers, written by default for such a pseudonymised column with rare values), the
  same `IntegrityError`; with numbered stand-ins only, it drops the field with a warning and
  generates the pooled rows as `__other__`.
- `model.date_numbers` (ADR-0022): it drops the field with a warning and writes the column as
  day numbers since 1970 (`19424` instead of `20230308`): wrong values.
- `model.intraday` (ADR-0018): it drops the field with a warning and generates timestamps
  without their time of day.
- The transform kind `copy` (ADR-0021) and the sum mode `ratio` (ADR-0023): it refuses to
  generate (`unknown kind 'copy'`, `unknown mode 'ratio'`).
- Panel section format 2 (ADR-0026): it generates table rows and refuses time-ordered
  generation (`unsupported panel section format 2`).
- The joint kind `mixture_of_structured_fingerprints` (ADR-0025), used by a merge that keeps a
  sum or a coordinate pair: it refuses to generate (`unknown kind`). The new keys of a component
  section of `mixture_of_fingerprints` are ignored, and the merged fingerprint's own steps keep
  its relationships.
- Optional parameters that need no version: `formats` and `email` of the `string_token`
  identifier kind (ignored: that engine generates the column from `length` and `pattern`,
  which are written in its own pattern language with the letters and digits of a literal
  prefix as their class, so it does not draw from the space the source keys are in); the
  written form of numbers kept as text after the parse rule in `pattern` (ignored); measured
  attributes and anchors of up to 255 values in entity groups (read as meant); the chain
  copula's `column_bins` and `first` (only with a coordinate pair); and new diagnostics
  (`coordinates`, `intraday`, `copies`, `ratios`, `budget`, `not_modelled`, `temporal`
  suggestions, entity checks), which a reader ignores.

- `requires` ([ADR-0028](docs/adr/0028-required-features.md)): the features of the file that a
  reader must know (`coordinates`, `stand_in_tokens`, `date_numbers`, `copy_transform`,
  `ratio_sum`, `structured_mixture`, `panel_format_2`). From 0.2 on, an engine refuses at load a
  file that requires a feature it does not know, with `UnsupportedFeatureError` naming the
  features and the version that wrote the file, and `ectype inspect` still describes it; a newer
  field that is not required is dropped with a warning together with the arrays only it used.
  Every later release names in `requires` any feature an older reader would get wrong. Engines
  before 0.2 drop `requires` with a warning and behave as listed above.

Read a file with a coordinate pair, shape-style stand-ins or a date written as a number with 0.2
or later. Guide page 20 has the details and how to write a file an earlier engine can load.

### Behaviour changes
Every default that changed and every output that differs for the same input, with how to get
the earlier behaviour:

- **New fits model more structure by default**, so their fingerprints and generated rows
  differ from 0.1 for tables that have it: coordinate pairs (`coordinates="off"`,
  `--no-coordinates` keeps the earlier model); near-copies (`copies="off"`, `--no-copies`); the
  time of day of timestamps, relations beyond the suggestion budget, measured entity
  attributes and replicate weights (detected with `structure="auto"`, the default;
  `structure="confirmed"` or `"off"` detects none of them); few-valued timestamps, date spikes,
  dates written as numbers and the written form of numbers kept as text (override the column's
  logical type to keep it out of these rules, for example
  `overrides={"opened": {"logical_type": "discrete"}}`). Columns whose rare values are merged
  get a note, which changes their manifest. Stored fingerprints generate as before; fit again
  to get the new models.
- **Stored fingerprint name.** `ectype profile` stores `dataset` unless you name the
  fingerprint (`--name`, `Profiler(name=...)`, `ectype.fit(..., name=...)`); 0.1.0 stored the
  file's name without its extension (`orders.csv` gave `orders`). A file name can carry a client
  or project name into a file meant to be shared, and privacy defaults only get safer between
  releases. Pass `--name` to store a name. Without it, `ectype profile` prints one line
  suggesting a name made from the file's name (shown, never stored):
  `name: dataset (give the fingerprint a name with --name orders)`. `ectype.fit` now lists
  `name=` in its signature.
- **`ectype report` overwrites** an existing output file, as every other command already did,
  instead of refusing with exit 2. `--force` is still accepted and changes nothing. A script
  that relied on the refusal should check for the file itself.
- **The missing-value token of numbers kept as text.** A column of numbers kept as text whose
  missing values are all written with one token (`-`, `N/A`) is generated with that token in
  its missing cells, not with nulls, once fitted again. A script that tested for nulls should
  test for the token, or parse the column.
- **The whole-number tail rule of `validate`** (ADR-0025, section 3). For the 1% and 99% points
  of a whole-number column (counts, whole amounts, dates), a move of one unit is forgiven only
  when the distribution has a step there, so that samples of one population give either value
  (a 99% point between 13 and 14). Before, one unit was forgiven whenever both quantiles were
  whole numbers, and never when one was interpolated (13.01). A small count whose 99% point
  really moved by one (3 generated as 4) now fails where it passed, and an interpolated step no
  longer fails. On six fabricated whole-number columns over 20 seeds the verdict changed for 1
  of 240 tail checks (a failure became a pass); holdout results do not change. `compare` keeps
  the earlier rule.
- **The default row limit.** A default fit of a table with more than 500,000 rows learns its
  statistics from a sample of 500,000. Pass `effort="best"` (`--effort best`) or
  `row_limit=None` to use every row.
- **Panel defaults.** GARCH volatility and per-entity trends are opt-in
  (`volatility="auto"` keeps GARCH only when it wins on held-out periods too, with persistence
  at most 0.95; `entity_trend=True` restores a trend, shrunk and with bounded drift), and the
  per-entity seasonal scale is no longer fitted. With no window and no size,
  `generate_temporal(fp)` and `ectype timeseries FP -o OUT` give the source's shape for a panel
  instead of an error, and `ectype timeseries --count-policy` defaults to `natural` in that case
  and to `fixed` otherwise (before: always `fixed`); pass a window or a size, and
  `--count-policy fixed`, for the earlier output shape. Panel fingerprints of 0.1 (section
  format 1) still load and generate with their own model, now with generation guards
  (stationary AR, GARCH persistence at most 0.95, values within the stored range widened by
  half and not below zero where the stored minimum is not, one row per entity and period). Fit
  again to get the new model. With `temporal=` and no `value_cols`, columns that are constant
  within every entity are no longer modelled.
- **Near-copy columns in `mutate` and `calibrate`.** On a table with a near-copy, the column
  that copies is generated from its base: it has no marginal of its own, `mutate` on it asks
  for its base instead, and `calibrate` leaves it to its base. `copies="off"` models the pair
  as two columns, as before.
- **E-mail and text identifiers** are generated in the formats of their values and as e-mail
  addresses, not as tokens of the most common shape. There is no option for the 0.1 shape.
- **Stand-ins for pooled rows.** Rows of a pseudonymised column whose value is below the
  support minimum are generated as fresh stand-ins, not `__other__`, and the zero-padding width
  of numbered tokens no longer depends on the number of rare values. `rare_stand_ins="pool"`
  (`--rare-stand-ins pool`) keeps the 0.1 output.
- **Entity anchors on wide tables.** With the chain copula, a group without an attribute of at
  most 64 values may be anchored by one of up to 255, which changes the generated rows of such
  tables. With any other joint model (for example `effort="fast"`, the Gaussian copula) the
  limit stays 64.
- **The exact-match level.** The privacy report raises `exact_match_beyond_chance`
  ("elevated", or "high" from 1%) when the full-frame check finds copies beyond chance at
  one-sided p < 0.001, so a synthetic table that passed in 0.1 can now be rated "elevated".
  There is no option to turn the check off: it is the stricter check.
- **CSV columns read as text.** Such a column (see *Reading files*) is read as text, with a
  warning, where 0.1 stopped `ectype profile` with exit 3. To read it otherwise, clean it or
  read the file yourself and pass a frame.

### Fixes
- Entity groups whose anchor or key is a 0/1 number stored as floats no longer send every
  generated row to the pooled key (on the flights table, one value of `WheelsOff` on every row).
  The fit and the generator label a value the same way, a boolean as `True`/`False` and a whole
  number without a decimal point, whatever form the column is stored in; the tables of
  fingerprints written before are read correctly, so fitting again is not needed
  ([ADR-0022](docs/adr/0022-single-column-realism.md), *Addendum*).
- A difference target no longer rounds across its base (ADR-0023).
- With `temporal=` set and no `value_cols`, a panel no longer fails on columns that are
  constant within every entity (a station's coordinates); they are left out.
- `merge`'s share check measures enough accepted rows when rules reject most of them.
- Numbers are compared as numbers in the privacy report's exact-match checks: `3` stored as an
  integer equals `3.0` stored as a float.

### Benchmark and tools
- The public head-to-head was rerun on this version (nine datasets, five seeds). A classifier's
  mean score falls from 0.700 to 0.671; five datasets score as before, and the gain comes from
  California Housing (0.712 to 0.571, with coordinates modelled as a pair; this table was used
  in development), Beijing PM2.5 (0.700 to 0.682) and Covertype (0.866 to 0.769). Quality and
  utility are unchanged within seed noise, and the worst-case membership score is 0.505 (0.508
  before). See [the report](docs/results/compete.md).
- [Privacy measured with outside tools](docs/results/privacy-reference.md): this version scored
  with Anonymeter and NIST's SDNist next to the engine's own attack suite, on the nine benchmark
  tables over three seeds, against real rows the engine never saw.
- `benchmarks/compete/giveaways.py`: what a classifier uses to tell generated rows from real
  ones (columns, column pairs, the missing-value pattern, row-level relations, near-collinear
  pairs), with counts and scores only.
- `benchmarks/fit_stages.py`: the time and memory of every stage of a fit.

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
