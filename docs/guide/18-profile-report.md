# Profile report

A profile report is one HTML page that describes a table: what each column holds, how columns
move together, the rules the engine found and what the disclosure policy did. It is drawn from
a fingerprint and from nothing else. This page covers making one, what it shows, why its size
does not depend on the number of rows, how it stays small for wide tables, what it cannot
show, the comparison page for two fingerprints, and the Python API.

The report is for anyone who wants to understand a table, including people who never
generate a row from it: an analyst meeting a new dataset, a reviewer deciding whether a
fingerprint may leave the building, a data owner checking what the profiler made of their
columns.

The examples use 400 made-up orders of a small shop:

```python
import datetime as dt

import numpy as np
import polars as pl
import ectype

rng = np.random.default_rng(7)
n = 400
first = ["Ada", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun"]
last = ["Brook", "Carr", "Dale", "Ennis", "Frost", "Grey"]
items = rng.poisson(2, n) + 1
unit_price = np.round(rng.gamma(3.0, 6.0, n), 2)
orders = pl.DataFrame({
    "order_day": [dt.date(2025, 1, 1) + dt.timedelta(days=int(d))
                  for d in rng.integers(0, 180, n)],
    "customer_name": rng.choice([f"{a} {b}" for a in first for b in last], n),
    "region": pl.Series(rng.choice(["north", "south", "east", "west", None], n,
                                   p=[0.35, 0.3, 0.2, 0.1, 0.05])),
    "items": items,
    "unit_price": unit_price,
    "total": np.round(items * unit_price, 2),
    "returned": rng.random(n) < 0.08,
})
orders.write_csv("orders.csv")
fp = ectype.fit(orders, name="orders")
fp.save("orders.dfp")
```

## Make one

On the command line, give `ectype report` a fingerprint:

```bash
ectype report orders.dfp
```

```text
orders: 400 rows x 7 columns
Policy standard, format 0.5.0
Columns: 5 modeled, 1 computed, 1 with stand-in tokens
Structure: 1 computed column
Alerts: 2 worth acting on, 1 note
  - customer_name looks personal: its values are replaced by stand-in tokens.
  - Small table (400 rows): stored quantiles are coarse by policy.
wrote orders-report.html (57 KB, 7 columns, full detail)
```

The page is written to the folder you run the command from, as `<name>-report.html`; `-o` names
another file. Its heading is `--title` if you give one, else the fingerprint's stored name
(here `orders`), else, for a fingerprint fitted without a name (stored as `dataset`), the name
of the file you report on. That is display only: the report never changes the fingerprint. An existing file is overwritten, as by every other command. Open the page in
any browser.

In Python, `ectype.report` takes a fingerprint or the path of a `.dfp`:

```python
rep = ectype.report(fp)
print(rep.summary())
rep.to_html("orders.html")
```

```text
orders: 400 rows x 7 columns
Policy standard, format 0.5.0
Columns: 5 modeled, 1 computed, 1 with stand-in tokens
Structure: 1 computed column
Alerts: 2 worth acting on, 1 note
  - customer_name looks personal: its values are replaced by stand-in tokens.
  - Small table (400 rows): stored quantiles are coarse by policy.
```

## What the page shows

The sections come in this order, and a rail on the left links to each.

- **Overview.** The table's name, rows and columns, the policy, the format and engine
  versions, the date of the fit and a short id of the fingerprint. A paragraph says what was
  found ("a table of 400 rows and 7 columns: …"), the alerts worth acting on are listed first,
  and a strip with one cell per column shows how full each column is and which ones the model
  leaves out.
- **Data quality.** A scorecard of six pillars (completeness, uniqueness, validity,
  consistency, timeliness, plausibility), each scored from 0 to 100 by the share of the table
  its checks flag, with a thin bar, the question it answers and, one tap away, *What it is made
  of*: the formula with this table's numbers. Below it, each pillar's findings, most points
  first, each in a sentence with its share and count, the check, its weight and the columns
  (linked to their cards), then the findings that are stated and not scored and the list of
  the pillar's checks with any that did not run and why. A pillar with nothing to check says
  "not applicable". The section is drawn from the analysis stored in the fingerprint, which
  a fit under `research` writes; a fingerprint without one says so. See
  [Data quality](21-data-quality.md).
- **Columns.** One card per column, in table order. A chart rebuilt from the model fitted to
  the column: a histogram for numbers and dates (point masses such as an exact 0 drawn apart
  from the bars, a triangle at the median), bars for categories with the pooled rare values as
  one bar. Next to it the key figures (empty cells, distinct values, quantiles, the most common
  value), how the column is produced (modeled, computed, a regenerated key, stand-in tokens,
  left out) and the engine's own notes, and up to two data quality findings about the column. The card of a timestamp also says what its time of
  day keeps (the step its values are on, rounding to quarter hours and the like, midnight for
  a date stored as a timestamp) and draws its rows per hour of the day. A filter box narrows
  the cards by name.
- **Relationships.** How strongly pairs of columns move together, strongest first, each
  stated in a sentence ("quote and final_amount rise together, strongly"), with a tag when a
  rule the engine found explains it. Columns that move as one are stated once, as a group. A
  matrix of the strongest pairs follows, and the name of the model of how columns move
  together.
- **Structure.** The rules generated rows obey: values that stay in order, computed columns
  and their formulas, totals and their parts, entities and their attributes, repeating keys,
  weekly patterns of dates, confirmed and suggested constraints, and the structures the
  engine considered and turned down, with its reason.
- **Privacy.** What the policy did: the pooling threshold, how numbers are stored, which
  columns were replaced by stand-ins, regenerated or left out, and which had rare values
  pooled. See [Privacy](12-privacy.md) for the policies themselves.
- **Alerts.** Everything worth a second look, in two levels: worth acting on (a column left
  out, a personal-looking column, a nearly empty column, an engine warning) and notes (columns
  that are near duplicates, a constant, a key, a skewed or zero-heavy column, an exact value
  far outside the others that may be a placeholder for a missing value, heavy pooling, a type
  inferred with low confidence). Each alert says what to do about it.
- **How to read this page.** What a fingerprint is, what each mark of the charts and each
  word on a column card means (stored quantiles, modeled as a gap, heaps and the rest), what
  the page cannot show (see [below](#what-the-page-cannot-show)), anything in the fingerprint
  it does not describe, and the fingerprint's identity. A reader who has never used Ectype
  can start there; the overview links to it.

## Built from the fingerprint only

The page reads the fingerprint and nothing else: no row of the source table, and not the
sealed targets that `validate` keeps for checking generated data. Three things follow.

- **Its size does not grow with the data.** A fingerprint of ten million rows is about as
  large as one of ten thousand, and so is its page.
- **It shows nothing the fingerprint does not hold.** Rare values were pooled at the fit, so
  the page shows the pooled bar, not the values. A personal-looking column appears as
  stand-in tokens with their frequencies, a key as a count of distinct values, a column left
  out of the model as its name. There are no rows on it. Whoever may see the fingerprint may
  see the page.
- **It can be made anywhere.** A machine that never saw the data can render it from the
  `.dfp`.

### Why there is no "too much data" warning

Tools that profile a table read its rows, so on a large table they ask for a sample or switch
to a reduced mode. Here the only step that reads rows is the fit, and it has already run when
the report is made. What grows the page is the number of columns, and that is what the size
budget bounds.

## The size budget and wide tables

The page has a budget of 5 MB by default. A column is drawn at one of three levels of detail:

| Detail | Each column | `auto` uses it for |
| --- | --- | --- |
| `full` | a card with its chart, key figures and notes | up to 200 columns |
| `compact` | a smaller card: chart, one line of figures, notes folded | 201 to 1,000 columns |
| `list` | one row of a table, no chart | more than 1,000 columns |

With `auto` (the default), a page that is still over the budget is drawn one level lower,
until it fits or the level is `list`. The relationships section is capped whatever the
width, because pairs grow with the square of the number of columns: at most 40 pairs are
stated and the matrix has at most 24 columns. A table of 300 columns has 44,850 pairs; the
page says how many were measured and states the strongest.

When the page is drawn below full detail, it says why, at the top of the page and in the
terminal. For a table of 287 columns:

```text
warning: This table has 287 columns, so each column is drawn in compact detail to keep the page small. For full detail on some of them, select them (`ectype report FILE --columns A,B,C`, or `columns=[...]`), or force it with `--detail full`.
```

Three options change this:

- `--columns A,B,C` (`columns=[...]`) reports on a selection. Its pairs, rules and privacy rows
  are the ones that concern the selected columns, and the page says "Showing 3 of 7 columns."
- `--detail full`, `compact` or `list` (`detail=`) draws every column at that level, whatever
  the size. A page that is then over the budget is still written, with a warning.
- `--max-bytes N` (`max_bytes=`) sets another budget, of at least 100,000 bytes.

```bash
ectype report orders.dfp -o prices.html --columns items,unit_price,total --detail full
```

```text
orders: 400 rows x 7 columns
…
wrote prices.html (36 KB, 3 columns, full detail)
```

```python
rep = ectype.report(fp, columns=["items", "unit_price", "total"], detail="compact")
print(rep.detail, len(rep.view.columns), rep.warnings)
```

```text
compact 3 []
```

## What the page cannot show

What the fingerprint does not hold, the page cannot show:

- the rows themselves, and whether any single record is correct;
- the exact smallest and largest value of a number: the policy clips the tails, and the axis
  ends where it does;
- values seen in fewer rows than the policy allows: they are pooled;
- any value of a column that was left out of the model;
- how three or more columns depend on each other jointly: the model holds it, the page states
  pairs;
- the distribution of a column computed from others: the page gives its formula instead;
- the sealed targets kept for checking generated data.

## When the engine changes

The page never fails on a fingerprint it only partly understands. A section, a model kind or
a role this version of the report has no words for is shown as the fingerprint stores it, and
anything it does not read is listed under "What this page does not describe", with where it
is and how many entries it holds. A fingerprint of an older format reports as it loads: the
sections it lacks are simply empty. A fingerprint of a newer minor format loads with a
warning, and the fields the engine ignored are listed on the page. The design is in
[ADR-0016](../adr/0016-profile-report.md); versions are explained in
[File format](16-file-format.md#versions).

## Reporting on a table directly

`ectype report` also takes a table (anything `ectype profile` reads): it fits a fingerprint in
memory with the default settings, then reports on it.

```bash
ectype report orders.csv -o orders-from-table.html
```

```text
orders: 400 rows x 7 columns
…
wrote orders-from-table.html (57 KB, 7 columns, full detail)
fitted in memory; the fingerprint was not saved (ectype profile keeps one)
```

`--policy` sets the policy of that fit. The page is headed with the file's name (`orders`)
unless `--title` gives another heading. The name is used for this page only; the fingerprint
fitted in memory has the default name `dataset`, as with `ectype profile`, and is not kept. To keep one, so that you
can report on it again, compare it with a later snapshot (see [Drift](07-drift.md)) or
generate from it, fit it with `ectype profile` and report on the `.dfp`.

## Compare two fingerprints

Give `ectype report` two fingerprints and it writes a comparison page instead: the first is
the reference, the second is compared with it. The page also sets the two tables' data quality scores side
by side and lists the quality findings that appeared in the second and the ones that went
away. Here the second is a later batch of orders,
with higher prices and a different mix of regions:

```python
rng = np.random.default_rng(8)
items = rng.poisson(2, n) + 1
unit_price = np.round(rng.gamma(3.0, 6.0, n) * 1.4, 2)
later = pl.DataFrame({
    "order_day": [dt.date(2025, 7, 1) + dt.timedelta(days=int(d))
                  for d in rng.integers(0, 180, n)],
    "customer_name": rng.choice([f"{a} {b}" for a in first for b in last], n),
    "region": pl.Series(rng.choice(["north", "south", "east", "west", None], n,
                                   p=[0.15, 0.3, 0.2, 0.3, 0.05]).tolist(), dtype=pl.String),
    "items": items,
    "unit_price": unit_price,
    "total": np.round(items * unit_price, 2),
    "returned": rng.random(n) < 0.08,
})
ectype.fit(later, name="orders").save("orders-later.dfp")
```

```bash
ectype report orders.dfp orders-later.dfp
```

```text
Two fingerprints of orders
Drift found: 15 of 72 measured properties moved by more than sampling noise explains.
Columns: 4 drifted, 3 steady
Most changed: order_day, unit_price, total and region
wrote orders-vs-orders-later-report.html (40 KB, comparison of two fingerprints)
```

The page opens with the verdict and how the decision was made, then:

- **What changed.** One card per column that drifted or changed, most changed first. Its
  chart draws both fingerprints on one axis, the first as filled purple bars and the second
  as a teal outline, with the key figures of each side by side and how far beyond its
  threshold the worst property moved. Columns only in the second, and columns only in the
  first, are listed after.
- **Relationships.** The pairs of columns whose joint behaviour moved.
- **Schema and policy.** Columns added or removed, types, roles and category sets that
  differ, and the two policies when they are not the same.
- **Steady columns.** Every other column, as one row each.
- **How to read this page.** The marks, the words, and what a comparison of two fingerprints
  cannot tell.

The decision of what drifted is the engine's, the same one `ectype compare` prints (see
[Drift](07-drift.md)): each measured property is compared against the sampling noise of two
tables of these sizes. `--sensitivity strict`, `lenient` or a number sets the false-discovery
rate, as it does there. The page adds the picture: where the distribution moved, and by how
much. Like the profile report it reads only the two fingerprints, so it can be made where
neither table is.

`ectype report` exits 0 whether or not drift is found. To fail a pipeline on drift, use
`ectype compare --fail-on-drift`.

A column of stand-in tokens (a personal-looking column) is compared by how concentrated it
is, not by its labels, because each fingerprint replaces the labels on its own. `--columns`,
`--detail` and `--policy` belong to the report of one input and are refused here. When a
comparison of two wide tables is over the size budget, only the most changed columns are
drawn with a chart and the rest are listed in a table; the page and the terminal say so.

In Python:

```python
from ectype.reporting import compare_report

cmp = compare_report("orders.dfp", "orders-later.dfp")
print(cmp.verdict, [c.name for c in cmp.view.columns if c.status == "drifted"])
cmp.to_html("orders-compared.html")
```

```text
drift ['order_day', 'unit_price', 'total', 'region']
```

## The Python API

`ectype.report(source, *, detail="auto", columns=None, max_bytes=5_000_000, title=None,
display_name=None)` returns a `ProfileReport`. `display_name` is the name the page and the
summary show when the fingerprint has no name of its own (stored as `dataset`); for a `.dfp`
path it defaults to the file's name.

| Member | What it is |
| --- | --- |
| `view` | The `ReportView`: everything the page shows, as plain data. |
| `alerts` | The alerts, worth acting on first; each has `kind`, `severity`, `columns`, `text` (the finished sentence) and `advice`. `message` is the same sentence with `{cols}` where the column names go. |
| `detail` | The level actually drawn: `full`, `compact` or `list`. |
| `warnings` | Sentences about how the page was fitted to its budget (also on the page). |
| `summary()` | The short summary the command prints. |
| `to_html(path)`, `to_html_string()` | The page, written to a file or as a string. |
| `to_json(path)`, `to_dict()` | The view, the alerts and the warnings, as JSON. |
| `size_bytes` | The size of the page in bytes. |

```python
full = ectype.report("orders.dfp")
print(full.detail, full.view.overview.rows, [c.name for c in full.view.columns][:3])
print([(a.severity, a.kind) for a in full.alerts])
full.to_json("orders-report.json")
```

```text
full 400 ['order_day', 'customer_name', 'region']
[('act', 'personal'), ('act', 'engine_warning'), ('note', 'pooled_heavy')]
```

The JSON is the view the page is drawn from, so another tool can use the same facts. Every
flag of the command is in the [CLI reference](14-cli-reference.md#report).

`compare_report(a, b, *, sensitivity="standard", max_bytes=5_000_000, title=None)`, imported
from `ectype.reporting`, returns a `ComparisonReport` with the same `summary()`, `to_html`,
`to_html_string`, `to_json`, `to_dict`, `size_bytes` and `warnings`. Its `view` is a
`DriftView` (the two views and what moved between them), `verdict` is `"drift"`, `"none"` or
`"inconclusive"`, and `charted` is the number of changed columns drawn with a chart when the
budget cut it (`None` when all are).

## Sharing and printing

The page is one file. Styles and charts are inside it, and it makes no request to the
network, so it opens the same offline, attached to an e-mail or from a shared folder. It
follows the reader's light or dark setting. Charts need no script; a short script adds the
column filter and opens every folded note before printing, so a printed page holds all of it.
