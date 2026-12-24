# ADR-0016: The profile report reads a fingerprint through one adapter and never fails on what it does not know

**Status:** Accepted (2026-11-26). No format change: the report reads fingerprints and does not alter them. `FORMAT_VERSION` stays at 0.4.0.

## Context
Many people want to understand a table and never generate one. `ectype inspect` prints a text summary; there was no page that shows what a fingerprint holds: each column's distribution, how columns move together, the structure the engine found, what the disclosure policy did.

A fingerprint already contains all of that, and it contains it under a policy: rare values pooled, tails clipped, personal columns replaced by stand-ins, no rows. A report built **from the fingerprint, and from nothing else,** inherits three properties that a report built from the rows cannot have:

- **Its size does not grow with the data.** A fingerprint of ten million rows is as large as one of ten thousand, so the page is too. Tools that profile rows warn that a table is too much data and ask for a sample. That warning has no counterpart here: the only step that reads rows is the fit, which already ran.
- **It shows nothing the fingerprint does not hold.** The page cannot leak a rare value, a personal value or a row, because none of them reached it. Whoever may see the fingerprint may see the page.
- **It can be made anywhere.** A machine that never saw the data can render it from the `.dfp`.

The cost of this choice is the report's exposure to the engine. The manifest gains sections with nearly every ADR (transforms, orderings, calendars, entities, sums in the last five). A report that reads `manifest.model` directly, all over its rendering code, breaks with each of them, or worse, silently stops showing what it does not know. The owner's requirement is that the report is resilient to engine and format changes.

## Decision

### 1. Four layers, one of which knows the engine
The report is the package `ectype.reporting`:

| module | knows | imports |
| --- | --- | --- |
| `view` | nothing: dataclasses of plain values (the *view model*) | standard library |
| `adapter` | the fingerprint: manifest field names, model kinds, array names, diagnostics | the engine, `view` |
| `findings` | what is worth saying: the overview paragraph, the alerts and their thresholds | `view` |
| `charts`, `fmt`, `style`, `render` | how to draw and word a view as one HTML page | `view`, `findings` |
| `select` | how to cut a view down to chosen columns | `view` |
| `drift` | how to draw the comparison of two fingerprints (a view of its own, `DriftView`) | `view`, `render`; the comparison itself is fetched by the adapter |

`ectype.reporting.report()` joins them: `adapter.build_view(fp)` then `findings` then `render`. `ectype.reporting.compare_report(a, b)` does the same for two fingerprints: `adapter.compare_view(a, b)` then `drift.render_drift`.

**All knowledge of the fingerprint lives in `adapter.py`.** No other module of the package imports anything of `ectype` outside `ectype.reporting` (two exceptions, both constants and both leaf modules: `ectype._version` and `ectype.errors`). A test parses the imports of every module of the package and fails on any other (`tests/report/test_report_boundary.py`); the same test pins the engine modules the adapter itself may import, so that widening its reach is a decision somebody makes in review, not an accident. Today those are eight: `ectype._version`, `ectype.fingerprint.core` (`Fingerprint`, `ArrayStore`), `ectype.fingerprint.schema` (`ModelSpec`, to hand a stored spec to the model code), `ectype.models.base` (`marginal_from_spec`, the registry of marginal kinds), `ectype.plugins` (`load_builtin_plugins`, so the kinds that only mutate, merge and calibrate register are known) for the comparison page, `ectype.fingerprint.comparison` (`compare` and its two sensitivity helpers) and, added after 0.1.0, `ectype.fingerprint.aliases` (`constraint_aliases`, the readable names of constraint ids, which the page shows where it lists rules; they are derived from the rules and never stored). Added with ADR-0029: `ectype.fingerprint.levels` (`level_lines`, the sentences that say what a fingerprint's disclosure level protects and which entity it does not count; derived from stored fields, imports only `ectype.fingerprint.schema`).

The view model is plain data on purpose. It can be written by hand in a test, dumped as JSON (`ProfileReport.to_json`), and rendered without a fingerprint, so the page layout is tested without fitting anything, and a renderer bug cannot be an engine bug.

### 2. The adapter reads data, not objects
`build_view(fp)` takes the manifest as the JSON it is stored as (`manifest.model_dump(mode="json")`), the arrays as a mapping of names to arrays, the two diagnostics dictionaries and the calibration targets, and passes them to `view_from_parts(...)`, which works on dictionaries and lists only. It does not walk pydantic objects. Two reasons:

- A renamed or removed field is a `KeyError` on an attribute and a default on a dictionary. Every read in the adapter goes through helpers that return a default for a missing key and for a value of the wrong type.
- `view_from_parts` accepts a manifest the schema would reject. That is what makes the resilience testable: a test can delete, rename and add fields on a copy of a manifest (which `Fingerprint.load` would refuse, the schema being strict) and still ask the report to render it. It is also what a future, looser reader would need.

**Sealed targets are not read.** `inspect` never prints them and the report does not either: a page meant to be passed around must not carry the values the validator holds back. Calibration targets may be read; today they supply only the direction of a rank correlation.

**Column distributions are rebuilt by the engine's own model code.** For a numeric or date column the adapter builds the fitted column model (`models.base.marginal_from_spec`) and evaluates its quantile function on an even grid of 4,000 probabilities; bins, point masses and quantiles all come from that grid. The adapter therefore has no formula for a gamma or a negative binomial of its own, and a marginal kind the engine gains tomorrow is drawn the day it is registered. Categories are read from the model's labels and probabilities. A model that holds a single value is shown as that value, without bins. If the engine cannot build the model (an unknown kind, a missing array), the adapter falls back to the two array shapes every stored-distribution model has used so far (`quantiles` with `levels`; `labels` with `probs`), says so under the chart, and otherwise shows the column without one.

### 3. The resilience rules
1. **Nothing the adapter meets may raise.** Each column and each section is read inside its own guard. A failure becomes an `Unread` record (where, what, how many entries, the error text), and the rest of the page is built.
2. **Nothing is dropped silently.** The adapter has a list of the manifest keys it reads at each level (top level, `model`, `disclosure_policy`, each diagnostics dictionary). Any other key it finds becomes an `Unread` record. The page lists them all under *What this page does not describe*: "`model.widgets`: a section this version of the report does not describe: 3 entries". The terminal summary counts them.
3. **Unknown vocabulary is shown, not guessed.** A role, a logical type, a model kind, an association measure, a transform kind or a sum mode the report has no words for is printed as the string the fingerprint holds, in a neutral sentence.
4. **Older and newer formats.** The engine loads older formats itself; their manifests simply lack the newer sections, which the adapter treats as empty. A fingerprint of a newer minor version loads with a warning that names the fields the engine ignored; `report()` captures that warning and lists the fields as unread. A different major version is the engine's `VersionError`, reported as it is.
5. **The renderer trusts nothing.** Every string of the view is escaped. Every optional field may be `None`. A chart with no data is a sentence.

### 4. How an engine change is caught in the same commit
- **A table that exercises everything** (`tests/report/report_table.py`: identifier, constant, pseudonym, reference key, ordering by gap and by redraw, computed columns, a weekly calendar, an entity group, a sum, mixed and parametric marginals, pooled rare categories, dates, missing values) is fitted with each joint model that fits quickly. The test asserts that the view of each fingerprint has **no unread record** and that every structure the manifest holds appears in the view. An engine change that adds a section, a role or a marginal kind fails this test until the adapter describes it or lists it as deliberately not shown.
- **The schema is checked without fitting:** every property of the manifest's JSON Schema at the levels the adapter tracks must be in the adapter's lists (`test_report_adapter_covers_the_schema`). Adding a field to `ModelSection` fails this test in under a second.
- **Fuzzed manifests:** for every key of a real manifest, at every depth up to four, the test deletes it, renames it, replaces its value by a value of another type and adds an unknown sibling, then also changes every model kind and every role to an unknown string. Each mutant must render to a complete page (all seven sections present), and a mutant with an unknown key or kind must be named on the page.
- **Saved fingerprints:** `tests/compat/fingerprints/<format version>/*.dfp` holds fingerprints written by each format version. A test loads and reports every file there. They are written once per release by `tests/compat/make_fingerprints.py` and never regenerated: the files of an old version are the proof that a new engine still reads and reports them. The folder also serves the project's compatibility promise for `load` and `generate`.
- **The boundary test** of section 1.

All of it runs in the engine's ordinary test suite.

### 5. One page, a fixed size budget
The page is one self-contained HTML file: inline CSS, charts as inline SVG, no JavaScript needed to read it (a short inline script adds a column filter and opens collapsed notes for printing), no external request, light and dark from `prefers-color-scheme`.

**The page explains itself.** Its reader may never have used the engine, so the last section (*How to read this page*) says what a fingerprint, the engine and the policy are, what each mark of a chart means and what each word on a column card means (stored quantiles, modeled as a gap, heaps); the overview links to it in its second paragraph. Cards flow in as many columns as fit (one at phone width, two on a tablet and on A4 paper), and a chart is never scaled beyond 460 px wide, so its text stays near its nominal size in print.

**The default budget is 5 MB** (`max_bytes`, `--max-bytes`). What grows a page is the number of columns, never the number of rows, so the budget is met by drawing columns in less detail:

| detail | each column | used by `auto` for |
| --- | --- | --- |
| `full` | a card: chart, key figures, notes | up to 200 columns |
| `compact` | a smaller card: chart, one line of figures, notes collapsed | up to 1,000 columns |
| `list` | a table row, no chart | more |

`auto` picks the level by column count, renders, and steps down while the page is over budget. When it has stepped below `full` the report carries a warning with advice (`--columns` to report on a selection in full detail, `--detail` to force a level), which the command prints. `list` is the floor: a page over budget at `list` is still written, with a warning that says so.

Pairs are capped independently of the table's width, because pairs grow with its square: the page states at most 40 pairs, strongest first, and draws a matrix of at most 24 columns (276 cells) chosen from the strongest pairs. A 300-column table has 44,850 pairs; the page says how many were measured and shows the ones that matter.

**Columns that move as one are stated once.** Real tables have blocks of columns that are nearly the same column: a call number and nine timestamps of the same call, 75 population counts that all scale with the size of a county. Their pairs (66 and 2,775 in those two tables) would fill the 40 places with one fact. The adapter therefore forms groups: two groups merge on a pair of strength 0.98 or more only if every measured pair across them is at least 0.95, and only on measures that treat both columns alike (rank correlation, Cramér's V; a correlation ratio of 1 says a category fixes a number, not the reverse). A group is one sentence, the pairs inside it are left out, and of the pairs between a group and another column only the strongest is stated, marked as standing for the group. Long formulas, long notes, the suggested constraints and the list of structures the engine turned down are capped too, each with a count of what is not shown.

### 6. Colour
The site's palette: ground `#f4f3f8`, ink `#1d1530`, purple `#4a1d7a`, teal `#0a6b70`, rose `#b4235a`. Purple draws the data (the original), rose marks what the reader should notice inside a chart (point masses, the pooled bucket) and on the page (alerts), teal draws relationships and structure. Purple against rose keeps a colour-vision-deficiency distance of 13 (OKLab x 100, protan) in light and 12.7 in dark; teal against rose does not (7.9 and 5.7), so the two never carry a distinction inside one chart, and a rose mark always differs in shape or label as well. Dark mode has its own steps of the three hues (`#a18ae0`, `#35a6aa`, `#e2638f`). Body text and secondary text meet WCAG AA on both grounds.

### 7. The comparison page
`ectype report a.dfp b.dfp` renders two fingerprints side by side: the verdict and the ranking come from `ectype.fingerprint.comparison.compare` (public names only, fetched in the adapter, and read as the plain dictionary of `DriftReport.to_dict()`, which holds distances and thresholds and no target value), and each column that drifted or changed shows both distributions on one axis, the first as filled purple bars and the second as a teal outline. Columns that did not move are a table without charts, so a comparison of two wide tables stays small: only what changed is drawn. The page has the same size budget as the profile report: while it is over, fewer of the changed columns are drawn with a chart (the most changed first) and the rest are listed in a table, and the page says so. The command exits 0 whether or not drift is found, because it writes a report; `ectype compare --fail-on-drift` remains the gate. If the comparison itself fails, the page is still built from the two views and says the result is inconclusive. It reuses the page shell, the charts and the adapter; it adds one view type (`DriftView`), one chart (two label distributions side by side) and one renderer module.

## Alternatives considered
- **Render straight from the manifest objects.** Shortest code, and every ADR breaks it. Rejected: this is the failure the requirement names.
- **Draw distributions from the stored arrays only,** without building the engine's models. Independent of the model code, but it needs a formula for every parametric family in the report, kept in step by hand, and shows nothing for a new kind. The adapter uses the arrays only as the fallback.
- **Draw distributions from generated rows** (generate 10,000 rows, profile them). Shows computed columns too, but it makes the page depend on the whole generator, takes seconds to minutes on wide tables, and adds sampling noise to a page whose point is that it shows the fitted model. Rejected; a computed column shows its formula, and a column modeled as a gap shows the gap.
- **A JavaScript application with the view as JSON.** Smaller pages for wide tables and richer interaction, but the page would be empty without scripts, unprintable, and harder to audit for what it can reveal. Rejected.
- **Subclassing the validation report's shell.** It would tie the page's look to the validation report and import engine code into the renderer. The profile report keeps the method names (`summary`, `to_html`, `to_html_string`, `to_json`, `to_dict`) and nothing else.

## Consequences
- A new manifest section costs one adapter function, one view dataclass and one renderer function, and the tests say so before the change merges. Until then the page lists the section as not described instead of failing.
- The adapter depends on `MarginalModel.ppf` and on `marginal_from_spec`. A change to either is caught by the fitted-table test; the fallback keeps the page alive.
- A fingerprint that was mutated, merged or calibrated is drawn like any other, because the adapter loads the engine's built-in model kinds first. The page says that such a fingerprint was made from another one and does not show the detail of how.
- Columns without a model of their own (computed columns, the target of a gap, the parts of a split sum, a total computed from its parts) have no chart of their own values. The page says how each is computed and draws what is modeled in its place.
- The page states the association strengths the profiler stored in the fingerprint's diagnostics. A fingerprint without them (hand-authored, or written by a future engine that drops the diagnostic) has an empty relationships section that says why.
- The report adds no runtime dependency.
