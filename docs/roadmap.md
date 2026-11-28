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
  - an attack suite: membership inference, distance to closest record, attribute inference.
- **Validation:** sealed targets, an optional real holdout, and verdicts that account for
  sampling noise and for testing many targets at once.
- **Drift:** fingerprint-to-fingerprint comparison with no data and no generation.
- **Profile report:** `ectype report data.dfp` writes one page describing a table: each
  column's distribution, how columns move together, what is missing, the relationships the
  engine found and what the policy did. It is built from the fingerprint alone, so its size
  does not grow with the data and it shows nothing the fingerprint does not hold. Two
  fingerprints give a comparison page: what drifted between them, side by side.
- **Beyond single tables:** time series (regular series, panels, event streams) and multi-table
  schemas.
- **Scenarios:** mutate, merge and interpolate; authoring a fingerprint from a specification.
- **Scale:** DuckDB sources, out-of-core profiling sketches, and parallel generation that is
  byte-identical to sequential.
- **Data quality:** every fit scores the source table in six pillars (completeness,
  uniqueness, validity, consistency, timeliness, plausibility) and lists its findings, shown
  to whoever holds the data and stored in the fingerprint under `research`; see
  [Data quality](guide/21-data-quality.md). Next: storing it under `standard` and `strict`
  as counts rounded to the policy's minimum.
- **For AI agents:** [`ectype-mcp`](https://github.com/EctypeHQ/ectype-mcp), an MCP server in
  a separate package, so an agent can create a table from a spec, profile a real one, generate
  more rows and check the result itself. Tested with Claude Code; see
  [Using Ectype from an AI agent](guide/19-agents-and-mcp.md).

Measured results against established synthesizers are in the
[benchmark report](results/compete.md). Privacy measured with outside tools (Anonymeter and NIST
SDNist) is in [privacy reference points](results/privacy-reference.md).

## Next

- **Panels detected automatically,** with time series and keys offered as suggestions.
- **A second public benchmark** on government, health and finance tables.

## Later

- A formal differential-privacy mode built on the existing mechanisms and budget accountant.
- Stronger detection of personal and sensitive columns, and an audit report for every output.
- From tables to databases: closer fidelity across many linked tables.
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
