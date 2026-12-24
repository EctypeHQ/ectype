# Changelog

## 0.4.0 (2026-12-24)

Fingerprints made with 0.3.2 or 0.3.3 at `standard` or `strict`: fit the table again (see Privacy).

### Privacy
- **Minimum support counted in privacy units** ([ADR-0029](docs/adr/0029-privacy-units.md)).
  Where one entity owns many rows (a store, a customer, a patient), one entity could reach the
  policy's minimum of rows on its own, and a value only it holds was stored and generated. You
  choose the level: a new level `entity` (minimum 10, between `standard` and `strict`) counts
  distinct entities where the entity is known: a declared `privacy_unit="customer_id"` (also
  `ectype.fit` and `ectype profile --privacy-unit`), reference keys and the entity of a
  confirmed `temporal=`. Every stored category, discrete value, quantile interval, clip bound,
  cell of a stored target or conditional table and chain-copula leaf then stands for at least
  `min_category_support` entities (`rare_cell_min` for cells). `strict` counts them too, and
  also the entity of a suggested panel or event sequence. `research` and `standard` count
  rows, as before. A unit's size counts like any other value: of
  the entities larger than the minimum-th largest, only that many rows (a seeded draw) enter
  the fit. A declared unit column becomes a reference key, so none of its values is stored.
  What was counted and withheld is in `manifest.diagnostics["privacy_unit"]`; the profile
  output, `inspect` and the report state at every level what it protects and, for an entity it
  does not count, which level counts it. A fingerprint at `entity` names the feature
  `entity_level`, so an older engine refuses it by name. Validation compares a target stored
  under units with generated rows under the target's own rule. This is not differential
  privacy.
- **`ectype.privacy.audit_support`** recounts, from the training rows, the distinct units
  behind every stored label, value, interval, bound, cell and tree leaf of a fingerprint and
  reports what is below the minimum.
- **Two exact values per numeric column are no longer stored.** 0.3.2 and 0.3.3 wrote the
  10th smallest and 10th largest value of a continuous column (the 20th at `strict`) into the
  fingerprint's validation targets exactly as they stood in the table, although fewer rows than
  the policy's minimum held them. They were not used to generate data. Fingerprints made with
  those two versions at `standard` or `strict` keep these values until they are fitted again;
  0.3.1 and older versions did not store them, and `research` stores exact values by design.

### Added
- **A panel filled from the table model, on request**
  ([ADR-0030](docs/adr/0030-panels-grid-then-fill.md)). `temporal={"time_col": ...,
  "entity_col": ..., "model": "fill"}` builds the grid of entities and periods first and draws
  each row's values from the table model given the entity, its attributes and levels, the
  season and the row before. It counts in entities at `standard`, `entity` and `strict`. The
  panel model of 0.3 stays the default. Such a fingerprint names the feature `panel_format_3`,
  so an older engine refuses it by name. It keeps stores of different seasons apart,
  which the panel model blends, when a column tells them apart, and its output has every column.
  On seven public panels it held 7 of the 15 conditions set for a new default, fixed before the
  run: the course over time was often worse and a fit slower ([guide](docs/guide/10-time-series.md)).

### Fixed
- **A stored label that was generated in no row.** Under `standard` and `strict`, a label held
  by the minimum number of rows or a little more could be missing from every generated row,
  because the default joint model's tree split its rows over groups that each held fewer. It is
  now generated ([ADR-0031](docs/adr/0031-remainders-below-the-minimum.md)). Fits of tables with
  such a label store and generate something else than before; `research` is unchanged, and older
  fingerprints generate as before. Labels can still be missing for other reasons, such as the
  size limit of the tree: on ten public tables 40 of 11,631 stored labels, down from 77.
- **Fewer rows than the policy's minimum tip fewer model choices.** A few far or broken rows no
  longer hide a sum of columns; a count column's candidates, its held-out distinct count and
  its tail check leave a margin of that many rows; and the seasons a single series' spectrum
  shows must stand without them. A season carried by one month a year over ten years or fewer
  is no longer found under `standard` and `strict`. In 5,408 fabricated cases the choices that so
  few rows tip fell from 63 to 25; the rest is a known limit. `research` is unchanged.
- **Amounts in large tables with heavy tails and small groups**
  ([ADR-0032](docs/adr/0032-heavy-tails-and-rare-labels.md)). Where the largest values fall off
  slowly, the stored tail is now a power tail, so totals no longer come out too low (at
  `research`, too high). A small group that differs clearly, a store with 1% of the rows, keeps
  its own amounts. This changes the output at `research` too: for tables with a text column of
  more than 16 values and for large tables with very heavy tails. Where privacy units are
  counted, the tail is as before. Two nearly equal columns can agree less in their most extreme
  rows. Such a fingerprint names the feature `power_tail`, so an older engine refuses it by name.
  On 30 public tables the output is on average as close to the source as before or a little
  closer; one with 4,888 rows and 117 columns fails about 80 of 917 of its checks, before 72.
  A panel's period-to-period changes can get such a tail too, so a panel fit can generate other
  rows than before; on seven public panels no measure got better or worse.
- A disclosure policy of one's own (`DisclosurePolicySpec`) can fit a panel: 0.3.3 raised
  `PolicyError` while it wrote the panel's description.

### What changes at `strict`
- A `strict` fit of a table with a reference key, a confirmed panel or event entity, or a
  suggested one counts those entities where 0.3 counted rows, and stores less.
- A confirmed panel with fewer than 20 entities alive in any one period is refused at `strict`
  (fewer than 10 at `entity`), with a message that says so; 0.3 fitted it by rows. `standard`
  still does, and so does a custom policy with `strict`'s minimum.

## 0.3.3 (2026-12-23)

Fixes for panels and drift. The fingerprint format version is unchanged.

### Fixed

- **A yearly season that is a short peak is found.** In weekly data of three or four years a
  holiday peak was not recognised as a season, and generated panels and series had none. The
  known periods of a cadence (from 12 steps up) are now also tested by whether their cycles
  repeat one another, with and without the few rows that carry most of the pattern: fewer rows
  than the policy's minimum do not make a season. Fits of
  series and panels with such a season store and generate something else than before.
- **Harmonics of a yearly peak are no longer reported as seasons of their own** (a half-year or
  a 3.5-week period beside the yearly one); a quarter that comes back four times a
  year stays.
- **Two samples of one table are no longer "drift" because of rare labels.** A label stored in
  one fingerprint and pooled in the other, as chance allows, is listed apart and does not
  decide the verdict or the exit code of `ectype compare`. On 280 random halves of fabricated
  tables the category sets were called changed 270 times before and 2 times now.

### Added

- **`panel.season`**, a check of panel output against the same time one season earlier, in
  `validate` and `validate_temporal`. Panel output that lost its season used to pass.
- **A warning when a key of an entity group belongs to two values** (one site code used by
  two regions): the rows of one of them are not generated.
- **The error for fingerprints that cannot be merged says what differs**: the column, and
  whether it is missing, of another logical type, of another role or in another order.

### Known limits

- Three years of monthly data are too short for the new test, and so is a panel of fewer than
  about ten entities, or a single series, whose only season is a peak of two or three weeks in
  three or four years: under `standard` and `strict` it rests on too few rows.
- A panel has one seasonal shape for all entities. Where groups peak at different times,
  `panel.season` fails.

## 0.3.2 (2026-12-01)

0.3.2 closes 198 of the 314 places where fewer rows than the policy's minimum changed what a
fingerprint stores or what is generated from it, measured against 0.3.0 by a differential test
of 5,408 fabricated cases (a table shape, a kind of planted rows, fewer planted rows than the
minimum, both policies, 150 and 1,000 rows); no new place appears. In each of the 2,536 cases
judged by whether a fit with the planted rows stores the same file as one without them, it
does (on 0.3.0, 2,515 of 2,600 did not). The four ways in which a few rows reached the file
are in every released version, 0.1.0 to 0.3.1, and are closed by one rule, stated in
[ADR-0031](docs/adr/0031-remainders-below-the-minimum.md): fewer rows than the policy's
minimum are to decide nothing that is stored or generated. Two costs come with the rule: a
label held by exactly the minimum number of rows is not always generated, and a numeric
column whose values pass a family's acceptance test is generated from that family. The 116
places still open are named by class under "Known limits"; ADR-0031 ("Open places") lists
them with their counts, and "Outside the rule, by design" lists what the rule leaves out on
purpose. The fix changes what a fit stores and
generates; see "What changes in your output" below. The fingerprint format version is
unchanged; one feature name is added to `requires` (see "Fixed").

### Privacy fixes
- **A combination of two labels held by fewer rows than the minimum left a trace**
  ([ADR-0031](docs/adr/0031-remainders-below-the-minimum.md)). The policy promises that a
  combination held by fewer than `rare_cell_min` rows (10 under `standard`, 20 under
  `strict`) is not stored. Two stored objects broke that promise for combinations of labels
  that are each common: the conditional table of a categorical column rounded the rows of its
  suppressed cells *up* to the minimum and put them on those cells, and the chain copula (the
  default model) did the same from half the minimum. A reader of a fingerprint could see, from
  one row on, that a combination of two labels exists which fewer rows hold than the minimum;
  the generated rows showed it too (from one row with `effort="fast"` and the other copulas,
  from half the minimum with the default model). On a fabricated table of 5,000 rows, one row of a pair made
  its stored share 0.0078 instead of 0.0001 and gave 209 rows of the pair per 100,000
  generated with `effort="fast"`; it now gives 0.0001 and 3, as without that row. Such rows
  are now dropped where they are fewer than the minimum together; a pool of at least the
  minimum is still spread as before. The same fix applies to the transition tables of event
  marks, and a coordinate cell that is one exact location no longer stores the spread of the
  few rows beside it.
- **Stored numbers gave back counts below the minimum.** With 3 empty cells in a column of
  10,000 rows, a fingerprint stored the share of empty cells as 0.0003 and the row count as
  10,000, so a reader got the 3. The same held for the number of rows holding rare labels
  (through `__other__`, which was stored even for one such row), the number of distinct values
  of a column, the number of pooled labels, a rare boolean level, and the number of rows
  breaking a suggested rule. Now one rule, applied in one place, governs every stored count:
  a count below the minimum is stored as none, a count that falls short of its total by less
  than the minimum is stored as the total, and every other count is a multiple of the minimum.
  The number of rows of the table is treated as known and stored as it is. Fewer empty cells
  in a column than the minimum are left out and not counted: the column gets no share of
  empty cells, no missingness model and no missing-value target, and rules, sums, orderings
  and entity groups are judged on the rows that have a value. In the same way, fewer rows
  than the minimum that break a sum, an ordering, a dependency, an entity group or a suggested
  rule are counted as none: the relationship is stored as exact, and generated so.

- **A few rows beyond the range of the others decided a bound.** A whole-number column whose
  values run from 18 to 89 had its maximum stored as a hard bound; with one row at 90 the
  bound was dropped and about 0.8% of the generated rows came out above 89, and from 9 such
  rows a stored target held the value 90 itself. The same held at the lower end (one negative
  value made negative values appear) and for other properties a few rows could break: the
  number of decimals, whole numbers, the step of the time of day (one timestamp at 13:37
  among midnights), a value outside the unit interval, and the box of a pair of coordinates
  (one far point set it, and so told roughly where that point is). A reader could learn that
  a few rows lie outside what the others keep, and sometimes their value. Now fewer rows than
  the minimum that break such a property are treated as none: the bound or property holds,
  and such rows are not generated.
- **One extreme value's magnitude reached the file.** On a small table (60 rows) one value
  of 1,000,000 among values around 50 turned the stored summary of the column into one from
  which that value can be read back to within about 20%, and made the generated maximum
  11,524; on a larger table it changed the model family. Now the most extreme values of a
  column (one fewer than the minimum on each side) enter every fitted moment, family and score
  only by their rank: a value of 1,000,000 has the same effect as a value just beyond the
  others.

- **Also under the rule.** The rows of a rare combination are fitted, by every joint model,
  as rows of the combinations the table keeps (the forest and mixture copulas could otherwise
  still reproduce a few); a few rare values of a pseudonymised column leave no stand-in pool
  and no note; notes and diagnostics that quote a share of rows quote it as a stored count;
  a temporal suggestion (ADR-0020) says nothing of a few short-lived entities, repeated or
  off-grid rows; a step function's breakpoint is not moved by a few rows deep in the gap;
  which pair targets a fingerprint holds no longer depends on a level held by a few rows;
  label counts with a few rows of a withheld label are rounded as if those rows held kept
  labels; the share of round values in a column is a stored count; a few rows no longer
  decide whether a column is a boolean, a number or a date written as text, a date written as
  a number, an identifier, or how its missing values are written; a few empty cells no longer
  change which model a column gets.
- **Two known defects of 0.3.0's quality record are repaired by the rule.** One text value
  among numbers written as text no longer turns the column into a text column in the record.
  A relation measured on the rows where a sparse key is filled no longer changes in the record
  when fewer rows than the minimum break it.

### Crash fixed
- **Generation could return dates no date can hold, or fail.** On a table with sentinel dates
  such as 9999-12-31 ("no end date"), generation could place half of a small table's dates
  centuries away, return years beyond 9999 that raised an error when the column was used
  ("year 66120 is out of range"), or fail while writing the column. A date column is now
  generated within its stored range and a small margin beyond it, and never outside the
  years 1 to 9999 (or the range of its time unit).
- **A fit could fail to return on a count column of huge, widely spread values.** Under
  `standard` and `strict` a whole-number column of mostly zeros and a few values in the tens
  of billions (2,000 rows, 5% between 10^10 and 10^11) asked scipy's negative binomial
  quantile at parameters where it does not return. Such a quantile is now computed by the
  engine itself where the library's was measured not to return.

### Fixed
- **A column of one value plus empty cells was generated without its empty cells.** Such a
  column is stored as a constant, and the generator wrote the value in every row: on a
  fabricated table with 840 empty cells in 1,000 rows, none of 4,000 generated cells was
  empty. Under `standard` and `strict`, where its empty cells and its filled cells both
  number at least the policy's minimum, a fit now models whether such a cell is empty in the
  joint model, as for any column with empty cells, and writes the value in the other rows:
  the empty cells go with the other columns (a column that is empty exactly where another
  column holds one label is generated so). With fewer empty cells than the minimum the value
  is written in every row; with fewer filled cells the column is fitted empty.
  A fingerprint written by an earlier version has no such model and generates as before
  (on the same machine, with the same dependency versions): the fix needs a new fit. A
  fingerprint written by this version that holds it names the feature
  `constant_empty_indicator` in `requires`; version 0.3.1 refuses to load it, with an error
  that names the feature and the version that wrote the file.

### Known limits of `research`
- `research` keeps the released computations, including this one: a fit under `research` of
  one whole-number column of 2,000 rows, 90% zeros and 10% values between 10^12 and
  2 x 10^12, does not return in 0.3.0, 0.3.1 or this version (in 0.3.0 it stopped in scipy's
  negative binomial quantile at p = 2e-14 and u = 1 - 1e-12). It is one column's case: another
  column of the same description returned in about two seconds. Which columns of this kind
  reach that call is not characterised further. Under `standard` and `strict` the same column
  fits in about two seconds.
- Under `research` a column of one value plus empty cells is generated as released: the
  value in every row, without its empty cells (see "Fixed", which covers `standard` and
  `strict`).
- Under `research` a fit fails with polars' `DuplicateError` when a text column is named
  `__n`, as in 0.3.1 (under `standard` and `strict` such a column now fits), or when a column
  is named `__n__`, as in 0.3.0.

### Known limits
- A fit fails with polars' `DuplicateError`, under every policy, when the engine tests the
  table for a panel or a series (a date column, with or without an entity column) and a value
  column is named `t`, or, beside a panel, `k`. Measured on 0.3.1 and on this version;
  renaming the column avoids it.
- Labels not generated. Under `standard` and `strict`, a label held by the minimum number of
  rows, or a little more, is stored; it is generated where the model's groups each hold at
  least the minimum of its rows, and otherwise it is not. Over the 30 development tables
  (a label is counted when no row of nine generated samples holds it although its stored
  share expects at least five rows in each), under `standard` 61 of 18,290 stored labels, in
  41 columns of 16 tables, are generated in no row; they hold 10 to 83 rows, in the median
  table such labels are held by 0.02% of the rows, and on a table of 148 rows one label held
  by 11 rows is generated in no row. Under `strict`, 75 of 15,232 stored labels in 47 columns
  of 15 tables (20 to 176 rows; median 0.02%, at most 180 of 5,488 rows). Released 0.3.1
  already generates some stored labels in no row on the same tables: 35 of 18,293 under
  `standard` (19 columns of 8 tables; labels of 1 to 83 rows) and 44 of 15,224 under `strict`
  (25 columns of 10 tables). Under `research`, 41 of 37,552 stored labels in 25 columns of 6
  tables are generated in no row, on 0.3.1 and on this version alike (labels of 1 to 26
  rows). The cause of 0.3.1's and of `research`'s has not been traced.
- Under `standard` and `strict`, a numeric column whose values pass the family's acceptance
  test is generated from the fitted family and not from its observed values; `research` keeps
  the observed values. Measured on two of the 30 development tables by detection AUC (how well
  a classifier tells generated rows from source rows; 0.5 is best; median of 9 runs), from
  0.3.1 to this version: NOAA's monthly CO2 at Mauna Loa (`noaa-mauna-loa-co2-monthly`) 0.5721
  to 0.959 under `standard` and 0.6532 to 0.911 under `strict`; the Census county population
  by age and sex (`census-county-agesex-2023`) 0.76 to 0.8534 under `standard` and 0.7649 to
  0.856 under `strict`. Under `research` both versions read the same (0.5389 and 0.7441).
- A model choice that fewer rows than the minimum can tip: the acceptance test of a
  parametric family, the distinct count of the held-out split on a step, a count family
  against a column's observed shares, a few fractions in a count column, and a panel's scale
  chosen by skew (in the differential test: 63 cases in 20 places); see ADR-0031's open places.
- The default model's tree can split differently because of fewer rows than the minimum: one
  row of a new label changed the tree of another column (in the differential test: 35 cases
  in 21 places); see
  ADR-0031's open places.
- Stored numbers the rule has not reached yet: the distinct count of columns with more than 20
  values, suggested rules, column notes, the selection's diagnostics, temporal suggestions, and
  rows that break an entity group, a sum or an ordering beyond the suggested rules (in the
  differential test: 304 cases in 86 places); see ADR-0031, "Not done in ADR-0031" and "Open places".
- Far rows: fewer far rows than the minimum change numbers of the default model (its cells,
  atoms and tilt) and of the association diagnostics and targets, which a control with the
  same rows at the edge of the column's range does not (in the differential test: 148 cases in
  18 places).
- Fresh keys start at the next power of ten above the largest source key, so one row decides
  how many digits fresh keys have; a fresh key never equals a source key.
- A stand-in of a pseudonym column is never a source value: a drawn stand-in that equals one is
  drawn again, so a value held by fewer rows than the minimum can change one generated
  stand-in; the change cannot be traced back from the fingerprint.
- Where stored counts tie, the order of identical columns in the default model is decided by
  their label names: three identical pseudonym columns differ in their stored gains by 5.3e-6.
- Eight checks of the quality record take a decision that one or two rows can turn (the named
  missing-value word, sentinels, a column's type from a few codes or numbers, the day/month
  order of dates kept as text, the ordering screen's sampled rate); see ADR-0027.
- A null row of a categorical column is coded as `__other__` when the column has a pooled
  level and as missing when it has none.
- A panel's number of entities and steps is stored as known, like the row count; under a
  minimum above 1, in a panel of fewer than the minimum of entities each entity decides what
  its rows may decide (counting entities is a later level; see ADR-0031, the panel stage).
- Not met: zero-heavy count columns of 100 rows under `standard` and 200 under `strict` are
  generated wider than their source (1.37 and 1.13 times its spread on average over 40
  tables), and a count column offset from 0 is generated wider, with 1.6% to 1.7% of its rows
  below its origin (see ADR-0031, "Count columns").
- The same file, seed, version, platform and thread count give the same rows. A platform is
  one machine and its libraries. Between machines, also two with the same operating system,
  rows can differ, and not only in their last digits. Measured at equal dependency versions on
  three hosted machines (macOS on arm64, Windows and Linux on x86-64) against the recording
  machine (Windows, x86-64): the rows of 27 test fingerprints differed in floats by at most
  1.79e-14 relative and in timestamps by 1 or 2 microseconds. The golden test's fingerprint,
  fitted on the recording machine, generated its 500 rows byte for byte on Windows and Linux;
  on macOS 2 of its 5,000 cells differed, both in one decimal column (`income`), by up to 387
  (27% of the cell's value): the two rows were routed to another leaf of the default joint
  model's tree and drew their values there. Fitted on macOS, the same table stored one
  integer differently (the position of one split of that tree: bin 130 where the recording
  machine stores 129; no fitted number, model family or column type differed), and that fit
  generated the recorded rows there. The cause is the numbering of a column's bins, whose
  edges differ in their last bits between machines; that code is the same in 0.3.1. 0.3.1
  fits this table's `age` as a smooth column without such bins, and its file generated the
  recorded rows on all three machines; by reading, 0.3.1 numbers bins the same way wherever a
  count column's values each hold many rows and meet, which was not measured. Fit and generate
  on the same machine when the rows must be the same; on another machine a file is the same
  model statistically, and `ectype validate` is the check. Generating from 7 fingerprints of
  fabricated test tables (the largest of 20,000 rows) at 1, 3, 8 and 20 threads, 5 of the 7
  gave the same rows at every count, and the two fitted with the forest and Gaussian copulas
  differed between some counts in one or two decimal columns (on Linux; each count repeated
  exactly). On one development table (7,524 rows, `research`), the default chain copula
  generated from one file at 3 and at 8 threads gave, for one of three seeds, two cells that
  differed by 1.0e-09; at each count the rows repeated exactly. See the guide, the
  reproducibility contract.
- A fit and the thread count. The 30 development tables were each fitted under the three
  policies (90 pairs) four times at 3 threads and four times at 8: in 7 pairs (3 under
  `standard`, 1 under `strict`, 3 under `research`; five tables) a fit stored other content at
  8 threads than at 3, and no choice of the fit differed in any of them; on the `standard` and
  `strict` pairs, read member by member, the differences are fitted numbers of the default
  joint model and, on one table, the shape of its tree. Each fit repeats exactly at its own
  thread count on one machine; 0.3.1 does the same on the pairs compared. See the guide, the
  reproducibility contract.
- Under `standard`, the event process of a panel with events reads the values of its smallest
  and largest gaps, so fewer than the minimum of closely spaced pairs of events move its
  stored shape and scale slightly (measured: shape 0.793609 against 0.795984 with 9 pairs);
  under `strict` they are equal.
- Validation has no target for the share of empty cells of a column of one value. On a
  fabricated table of 6,000 rows (the value in 1,242), the validation report was the same
  whether the generated column was filled in 1,290 or in 6,000 of 6,000 rows.

### What changes in your output
- A fit with nothing below the minimum still changes where counts are now rounded to a
  multiple of the minimum: label frequencies of categorical and boolean columns, shares of
  empty cells and missing rates, the stored targets that count labels, cells and empty cells,
  the support of suggested rules, `n_unique` of columns with up to 20 values, and
  `pooled_categories`. With `research` (minimum 1) nothing changes.
- A column whose rare labels together hold fewer rows than the minimum no longer has an
  `__other__` level; its rare rows are generated as kept labels.
- A column with fewer empty cells than the minimum is generated without empty cells; a
  boolean level held by fewer rows than the minimum is not generated.
- A boolean written as text keeps a spelling only when at least the minimum of rows write it,
  otherwise its lower-case form or, with fewer rows still, `False` / `True`: a small table's
  yes/no column may now be generated as `False` / `True`.
- A few rows that write a boolean's level in another spelling ("NO" beside "Yes" / "No") are
  read as that level and generated in the column's own spelling.
- At `standard` and `strict`, every stand-in token of a pseudonym column changes (another tag,
  numbering and codes, in the same style, width and number): the tokens are now drawn from what
  the fingerprint stores and the values of at least the minimum of rows, so a few rows of rare
  values no longer change them. With `research` nothing changes. The number of fresh
  stand-ins for a pseudonym column's rare values follows the stored count of those rows (a
  multiple of the minimum), so it may change slightly (110 to 100 on a fabricated table).
- E-mail identifiers keep a local-part form only when its share holds without the minimum's
  worth of rows, and weight the forms by rounded counts: a form near 0.5% of the addresses may
  no longer be generated, and the weights move by about 0.001.
- Bounds that a few rows broke are hard; the most extreme values of a numeric column are
  modelled by rank, which narrows the stored scale of small tables slightly (the summary of a
  small table is corrected for it).
- Fresh keys of reference and identifier columns start at the next power of ten above the
  largest source key (a key column up to 1,200 gets fresh keys from 10,000, not 1,200; a
  formatted `CUST-005100` becomes `CUST-010000`): one source key then decides only how many
  digits fresh keys have.
- A suggested rule that fewer rows than the minimum break reads as exact; its description
  says so ("holds on all rows, or on all but fewer than 10"). A step function whose boundary
  values are held by fewer rows than the minimum each may no longer be found.
- At `standard` and `strict`, a text column of numbers or dates with a few stray values (an
  "abc" among numbers, a "not a date" among dates) is now read as numbers or dates, with those
  cells empty; the column's notes say so. Before, one such value made it a text column.
- Dates are generated within the column's stored range and a margin of stored size beyond
  it: on a daily series of two years, up to about 19 days beyond the last and first day under
  `standard` (about 0.5% of generated rows after the last day), up to about 41 under
  `strict`.
- A column of shares (values between 0 and 1) is no longer modelled by a family that can
  exceed 1. A column on a step (multiples of 5) keeps its step when fewer rows than the
  minimum are off it. A column whose outer stored quantiles are tied now has a tail instead of
  piling those rows on one value.
- A table with fewer rows than twice the minimum (20 under `standard`, 40 under `strict`)
  generates each numeric and date column as one value, and a table with fewer rows than the
  minimum generates every column as one value. Such a table is still fitted, with a warning
  that names `Profiler(policy="research")` (CLI `--policy research`) as the level that keeps
  the values of tables this small; its fingerprint is then sensitive. From
  twice the minimum on, the spread of a normal column is right on average over many tables,
  while that of one small table varies widely (at 25 rows under `standard`, from half to one
  and a half times the source's in nine tables of ten); a skewed column of fewer than six
  times the minimum of rows is generated narrower than the source (about 0.8 of its spread on
  average), and the fit warns about it from twice to six times the minimum (see ADR-0031,
  "Small tables").
- Count columns (small whole numbers) keep the spread of their source as before when the
  values are Poisson-like, negative binomial or on a step of 2, from four times the minimum
  of rows on (measured over 40 fabricated tables per size, see ADR-0031, "Count columns").
  The default model now generates such a column's values beyond its most extreme ones from
  the column's fitted family. A count column that starts near 0 keeps 0 as its origin, and
  a count family must fit the column's body where its observed shares cannot be compared; a
  whole-number column whose values a finite support cannot hold may get the spike-and-slab
  model. A generated value never lies beyond a bound the fit stored as hard, also after
  rounding to the column's step.
  Under `standard` and `strict`, whether a whole-number column has few values (at most 50)
  is read on its values with the most extreme ones counted by rank (ADR-0031, "Count
  columns", item 7), so a column with somewhat more than 50 distinct values can now be given
  a count family: a column of whole numbers from 18 to 79 is stored as a negative binomial
  where 0.3.1 stored a normal. Under `research` nothing changes.
- Validation and calibration measure the mean and spread, the quantile distance, the Pearson
  correlation and the correlation ratio of generated rows the way the file measured them on
  the source: on each side of a numeric column the most extreme values count as the next
  value (on the source one fewer than the minimum, 9 under `standard`; on generated rows the
  same share of their number). Before, generated rows were measured as they
  are against references measured that way, so a model that reproduced the source exactly
  could fail those targets. How far beyond the others a generated value lies is still seen
  by the tail targets. The tolerance of a spread target is now tighter, so a small error of a
  model that passed before can now fail: a validation report of an unchanged model can read
  differently.
- The benchmark as a whole: on the 30 development tables under `standard` and `strict`, seven
  readings per table and policy (structural failures, the two-sample classifier test, the
  energy distance, detection AUC, feature-column detection AUC, membership AUC and the
  exact-match excess; 420 readings), 9 runs each of 0.3.1 and this version. A reading counts as
  better or worse when this version's median lies outside 0.3.1's range over its nine runs: 31
  are better, 45 worse, 296 within 0.3.1's range, and 48 are not judged by the protocol
  (`standard` 13, 17, 157, 23; `strict` 18, 28, 139, 25); 14 tables have a better reading, 19
  a worse one, 9 both. The largest moves are of the detection AUC (0.5 means a classifier
  cannot tell generated rows from source rows) and are improvements: `bls-laus-states-monthly`
  (its series file) 0.9999 to 0.509 under `standard`; `ghcn-daily-nyc-central-park` 1.00 to
  0.636 and 0.662 (`standard`, `strict`); the person file of `acs2022-pums-vermont` 1.00 to
  0.664 and 0.677; `sf-registered-businesses` 0.994 to 0.719 and 0.997 to 0.877. The first,
  second and fourth are the three tables of the next item. Of the 45 worse readings, 13 are on
  the two tables named under "Known limits" for the family that replaces observed values, 6 are
  the privacy readings of the three tables of the next item, and for the other 26, on 15
  tables, which rule of this release moves them has not been traced. Among those 26 the largest
  move of a detection reading is the feature-column detection AUC of the housing file of
  `acs2022-pums-vermont`, 0.640 to 0.674 under `standard` (its detection AUC on the same table
  is better, 0.721 to 0.674); two are membership readings, `montgomery-food-inspections` under
  `strict` (see the next item) and `bts-ontime-2023-01` under `strict`, 0.497 on 0.3.1 and
  0.502 on this version, where every run's 95% interval of both versions contains 0.5. Under
  `research` the readings are unchanged from 0.3.1 on the tables measured.
- A privacy report can read higher on a table that has a column of one value plus empty cells:
  0.3.1 wrote the value into every generated row, so such rows equalled few rows of the table,
  and 0.3.2 generates the column's empty cells (see "Fixed"). Measured on three of the 30
  development tables (median of 9 runs). On the series file of `bls-laus-states-monthly`
  (`la.series.tsv`, `standard`), whose `footnote_codes` holds 11 filled cells in 27,188
  fitted rows, the exact-match excess (the share of generated rows equal to a training row
  minus the share equal to a held-out row) is 0.00035 on 0.3.1 and 0.0030 on 0.3.2: 0.04%
  and 0.01% of the generated rows equalled a training and a held-out row on 0.3.1, 89.5% and
  89.3% on 0.3.2. With that column left out of the comparison, 0.3.1 reads 0.0032 and 0.3.2
  reads 0.0031. Both are below the report's first threshold for that measure (0.01); in one
  of the nine runs on 0.3.2 the count of generated rows equal to a training row is
  significant at the report's 0.1% level (z 3.90, median z 2.45), and with the column left
  out on 0.3.1 in none (median z 2.33, largest 3.01). On `ghcn-daily-nyc-central-park`,
  where 48 columns (43 under `strict`) hold one value plus empty cells, the membership AUC
  (0.5 means members and non-members are not told apart) is 0.50 on 0.3.1 under both
  policies and 0.516 and 0.515 on 0.3.2 (`standard`, `strict`); with those columns left out,
  0.3.1 reads 0.515 under both policies and 0.3.2 reads 0.515 and 0.516 (one run each). On
  the same table under `strict` the exact-match excess reads 0 on 0.3.1, which generated no
  row equal to a row of the table, and 0.000015 on 0.3.2: 3 to 10 of 46,130 generated rows
  equal a training row and 0 or 1 a held-out row, in no run significant at the report's 0.1%
  level (z at most 1.32). On `sf-registered-businesses`, whose `administratively_closed` holds one value plus empty cells,
  the membership AUC is 0.5025 on 0.3.1 and 0.5069 on 0.3.2 under `standard` (higher in 9 of 9
  runs with the same seeds) and 0.5024 and 0.5067 under `strict` (8 of 9); with that column,
  and one column 0.3.1 does not generate, left out, 0.3.1 reads 0.5067 and 0.3.2 reads 0.5077
  under `standard`, and both read 0.5062 under `strict`. On the three tables the two versions
  read alike once those columns are left out: the difference between the versions is in those
  columns. Where the remaining difference between training and held-out rows comes from in the
  model has not been traced. Not of this kind: on `montgomery-food-inspections` under
  `strict`, where both versions generate the same columns, the membership AUC reads 0.5093 on
  0.3.1 and 0.5132 on 0.3.2 (0.3.2 higher in 7 of 9 seed pairs); no column that carries it was
  found.
- The same table, settings and seed therefore give different rows than 0.3.0 and 0.3.1.

### Changed behaviour
- A declared coordinate pair (`Profiler(coordinates=...)`) is no longer refused when fewer
  rows than the minimum hold one half without the other: those rows are left out of the pair,
  as empty cells are. From the minimum on it is refused as before, and the reason quotes
  stored counts. Under `research` as before (one such row refuses the pair).
- A count column with fewer rows than the minimum below its lowest well-held value (for
  example a few zeros in a column of counts around 6) is no longer modelled as a Poisson
  when that value is above 0: it is stored as a negative binomial starting at that value,
  and no smaller value is generated. Measured on a Poisson(6) column of 1,000 rows: no 0 is
  generated under `standard` (0.25% of the source), no 0 or 1 under `strict` (about 1.7%);
  mean and variance stay within 0.12 and 0.06 of the source's. Under `research` as before.

### Outside the rule, by design
- The number of rows of the table, the column names and the declared types are stored as
  they are.
- Statistics over at least the minimum of rows that move a little with any row: quantiles,
  correlations, the moments of the model's leaves and components (not where a tree splits,
  which is a known limit). A few rows beyond the others move a stored quantile as ordinary
  rows in the tail do, by their rank and not by how far out they lie.
- Not yet closed: the counts a column's model stores are multiples of the minimum, but the
  shares the joint model stores are not rounded. A reader who combines them can read a count
  of at least the minimum back to within a row or so (on a fabricated table, a label held by
  39 rows read back as 39.02, where the column's model stores 40). Rows below the minimum
  are not affected.

### What to do
- Validation reports of files made with this version are to be read with this version or
  later. An earlier version loads such a file (unless it names `constant_empty_indicator` in
  `requires`, see "Fixed"), generates from it and validates against it, but measures the targets above on the generated values as they are (on a fabricated table,
  17 of 18 such targets gave another distance, the largest by 0.020, and no target changed
  its verdict).
- Fit again with this version to get a fingerprint without these traces. A fingerprint
  written by an earlier version keeps the numbers it was written with, loads and generates
  exactly as before on the same machine with the same dependency versions (a column of one
  value plus empty cells too: its empty cells need a new fit). The engine version that wrote
  a file is in its manifest (`provenance.engine_version`; `ectype inspect FILE` shows it).

### Benchmark and documentation
- The README's head-to-head summary uses the report's ranking of 11 methods (Ectype's four
  configurations included): Ectype is "second of 11 ranked methods", and the table's mean
  ranks of ARF, TVAE, CTGAN and the SDV Gaussian copula are the report's (6.9, 8.7, 8.4,
  9.9). It said "second of ten" and ranked without the independent-marginals baseline.
- The README counts 30 further public tables, the number of the development set; it said 29.
- The benchmark report says that its `arf` and `synthcity-ddpm` rows come from a synthcity
  environment that is not in the repository: from a clone, TabDDPM is unavailable and ARF
  runs through arfpy. The privacy reference README lists what a clone can and cannot rerun.
- [ADR-0027](docs/adr/0027-data-quality.md) names the publishers of the 14 public development
  tables it reports on.
- The comment in `benchmarks/compete/pyproject.toml` listed sdmetrics under the Business
  Source License; sdmetrics 0.33.1, the pinned version, is MIT, as the report says.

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
