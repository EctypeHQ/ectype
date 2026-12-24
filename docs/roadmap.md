# Roadmap

What Ectype does today, what is coming next, and where it is heading. Updated with each release.

## Available now

- **Fingerprint:** the `.dfp` format (declarative, checksummed, safe to load), fitted under a
  mandatory disclosure policy. A newer engine reads files written by an older one.
- **Models:**
  - a column model chosen for each column by held-out fit, including point masses, round-number
    heaping and value granularity;
  - a chain model of sequential conditional trees for the closest match to the source;
  - Gaussian, mixture, vine and forest copulas, with `joint="auto"` to choose by measured fit.
- **Relationships found for you, and holding by construction:**
  - dates that stay in order, with same-day ties preserved;
  - columns computed from another column: weekday, month, year, fiscal year, bands;
  - parts that add up to their total, and shares that sum to 100;
  - attributes of a repeated entity, so a company keeps its phone number and city;
  - the working-week pattern of dates;
  - latitude and longitude modelled as one place, so generated points keep the outline of
    the map and the other columns follow where a row is.
- **Privacy by default:**
  - personal columns (names, phone numbers, e-mail and postal addresses) replaced with
    consistent stand-ins;
  - unique keys regenerated, and keys that point to another record issued fresh, never copied;
  - rare values pooled and exact extremes kept out;
  - minimum support counted per customer, store or patient, not per row, where you name the
    entity (the `entity` and `strict` levels);
  - an attack suite: membership inference, distance to closest record, attribute inference.
- **Validation:** sealed targets, an optional real holdout, and verdicts that account for
  sampling noise and for testing many targets at once.
- **Drift:** fingerprint-to-fingerprint comparison with no data and no generation.
- **Profile report:** `ectype report data.dfp` writes one page describing a table: each
  column's distribution, how columns move together, what is missing, the relationships the
  engine found and what the policy did. It is built from the fingerprint alone, so its size
  does not grow with the data and it shows nothing the fingerprint does not hold. Two
  fingerprints give a comparison page: what drifted between them, side by side.
- **Beyond single tables:** time series (regular series, panels, event streams), with panels
  detected and offered as a suggestion, and multi-table
  schemas.
- **Scenarios:** mutate, merge and interpolate; authoring a fingerprint from a specification.
- **Scale:** DuckDB sources, out-of-core profiling sketches, and parallel generation that is
  byte-identical to sequential.
- **Data quality:** every fit scores the source table in six pillars (completeness,
  uniqueness, validity, consistency, timeliness, plausibility) and lists its findings, shown
  to whoever holds the data and stored in the fingerprint under `research`; see
  [Data quality](guide/21-data-quality.md).
- **For AI agents:** [`ectype-mcp`](https://github.com/EctypeHQ/ectype-mcp), an MCP server in
  a separate package, so an agent can create a table from a spec, profile a real one, generate
  more rows and check the result itself. Tested with Claude Code; see
  [Using Ectype from an AI agent](guide/19-agents-and-mcp.md).

Measured results against established synthesizers are in the
[benchmark report](results/compete.md). Privacy measured with outside tools (Anonymeter and NIST
SDNist) is in [privacy reference points](results/privacy-reference.md).

## Next

Ordered by what users ask for.

- **More from the data quality page:** the scorecard page straight from a table at every policy
  level, limits you can set so a pipeline stops on bad data, a comparison of two runs, and
  rules of your own beside the built-in checks.
- **Linked tables, measured and improved:** a benchmark of how well keys, children per parent
  and relationships across tables are kept, then work on the largest gaps, and quality checks
  across tables.
- **Data for training models:** a check that trains on generated rows, tests on real ones and
  says how much accuracy is kept for the column you want to predict; then better results on the
  tables where too much is lost today.
- **A second public benchmark** on government, health and finance tables.

## Later

- An audit report for every output, and stronger detection of personal and sensitive columns.
- Panels: closer movement from one period to the next.
- A formal differential-privacy mode built on the existing mechanisms and budget accountant.
- A stable `1.0` fingerprint format with a long-term compatibility promise.

## Good to know

- Ectype works on tables. Free text, images and documents are out of scope; text columns are
  left out of the output or replaced with stand-ins.
- Disclosure policies and the attack suite reduce and measure risk. They are not a formal
  guarantee and not a compliance determination.
- Rare one-off cases are deliberately not reproduced.
- Detection of personal columns relies on column names and value patterns in English. A column
  with an uninformative name can be marked by hand.

The full list of what Ectype is and is not for is in [use cases](use-cases.md).
