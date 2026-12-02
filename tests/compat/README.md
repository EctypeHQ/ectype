# Compatibility fingerprints

This folder is the project's compatibility promise, kept as files. Every fingerprint here must
still load, report and generate with every later engine. `test_compat_fingerprints.py` checks
that for each file, in the ordinary test suite:

- it loads with `ectype.load`, and its manifest's `fingerprint_version` is the name of its
  folder;
- `ectype.report(path)` renders a page with all seven sections, under 2 MB, and, for a format
  version the engine knows, with nothing listed as not described;
- `Generator.from_fingerprint(fp).generate(50, seed=1)` returns 50 rows with the
  fingerprint's generated columns.

## The rule

- One folder per format version: `fingerprints/<FORMAT_VERSION>/`.
- Add a folder when `FORMAT_VERSION` changes, and when a release is cut.
- Never regenerate or edit the files of a released version. They are the evidence that a new
  engine still reads what an old one wrote.
- If a later engine can no longer read one of these files, that is a breaking change. It needs
  a new major format version (see [ADR-0016](../../docs/adr/0016-profile-report.md) and the
  "Versions" section of the [file format page](../../docs/guide/16-file-format.md)); it is not
  a reason to write the file again.

There are no files of formats older than 0.4.0. The package has not been released, and
formats 0.1.0 to 0.3.0 were steps of its development: no engine that wrote them was ever
published, so no genuine file of those versions exists to keep. Relabelling a 0.4.0 file as an
older version would prove nothing, so this folder does not do it. The first folder is 0.4.0.

## Adding a version at release time

1. Check that `ectype._version.FORMAT_VERSION` is the version being released, and that
   `tests/compat/fingerprints/<that version>/` does not exist yet.
2. From the repository root, run:

   ```bash
   POLARS_MAX_THREADS=4 python tests/compat/make_fingerprints.py
   ```

   It writes the files listed below into the new folder. It refuses to overwrite a file that
   exists (it lists them and exits with code 1). `--force` overwrites, and is only for a
   format version that has not been released.
3. Run `python -m pytest tests/compat -q`. Every folder, old and new, must pass.
4. Commit the new folder with the release. From then on its files are never changed.

If the feature table (`tests/report/report_table.py`) or the list of joint models changes
later, the new files of the next version carry the change; the old folders stay as they were.

## What each file contains

Every value in these files is made up. They hold fingerprints only: no rows.

| File | Contents |
| --- | --- |
| `features-gaussian_copula.dfp` | The feature table of `tests/report/report_table.py` (1,500 made-up parcel shipments, 27 columns), fitted with `joint="gaussian_copula"`. It holds every feature the profile report describes: an identifier, a constant, a pseudonymised phone number, a reference key, an ordering modeled as a gap and one enforced by redraw, two computed columns, a weekly calendar, an entity group, a sum, mixed and parametric column models, pooled rare categories, dates and timestamps, missing values and an excluded free-text column. |
| `features-independent.dfp` | The same table fitted with `joint="independent"` (no dependence between columns). |
| `features-chain_copula.dfp` | The same table fitted with `joint="chain_copula"`. |
| `features-gaussian_mixture_copula.dfp` | The same table fitted with `joint="gaussian_mixture_copula"`. |
| `features-vine_copula.dfp` | The same table fitted with `joint="vine_copula"`. |
| `features-forest_copula.dfp` | The same table fitted with `joint="forest_copula"`. |
| `plain.dfp` | A small plain table fitted with the defaults: 500 made-up shop orders with six columns (a date, a region with some empty cells, a count of items, an amount with some empty cells, a rating from 1 to 5 and a yes / no flag). |

From format 0.5.0 on, the folder also holds one file per addition of that format
(`feature_tables.py`; every value made up):

| File | Contents |
| --- | --- |
| `coordinates.dfp` | A latitude and a longitude modelled as one place (ADR-0017). |
| `time-of-day.dfp` | Timestamps with a working-day clock and heaping, a date stored as a timestamp and an `HHMM` column (ADR-0018). |
| `identifiers.dfp` | A key with a constant prefix, one e-mail address per row, and pseudonymised columns with stand-ins, one of them of style `shape` (ADR-0019). |
| `single-columns.dfp` | A date written as `YYYYMMDD`, a fixed-width text column of numbers with a missing-value token, a few-valued export timestamp and a date with spikes (ADR-0022). |
| `near-copy.dfp` | Near-copies: an amount, a weight in two units, a timestamp exported twice, a mailing state (ADR-0021). |
| `replicate-weights.dfp` | A base weight and 16 replicate weights, as sums of mode `ratio` (ADR-0023). |
| `entities-measured.dfp` | An entity group with a measured attribute (ADR-0023). |
| `entities-wide-anchor.dfp` | An entity group anchored on a ZIP code of 90 values (ADR-0023). |
| `entity-labels.dfp` | Entity groups whose key and anchor are whole numbers stored as floats, in canonical labels (ADR-0022, *Addendum*). |
| `row-limit.dfp` | A fit on a sample of its rows, with `diagnostics.budget` (ADR-0024). |
| `panel.dfp` | A confirmed panel, section format 2 (ADR-0026). |
| `merged-structured.dfp` | A merge that keeps a sum, an entity group and an ordering (`mixture_of_structured_fingerprints`, ADR-0025). |
| `merged-entities.dfp` | A merge without a sum (`mixture_of_fingerprints` with component sections that carry entity groups and orderings, ADR-0025). |

## Files written by released engines (`earlier_engines/`)

`earlier_engines/<engine version>/constant-<policy>.dfp` are fingerprints written by the
released engines 0.3.0 and 0.3.1 (not by the engine of this tree) for a made-up table whose
columns hold one value in some rows and are empty in the others, with the 200 rows the same
engine generated from each (`earlier_engines/frames/`) and `record.json`.
`make_constant_files.py` wrote them, run once per engine with an export of the release tag
first on `PYTHONPATH`; like every file here they are never regenerated or edited. They are
generated as the released engine generated them, every column (a constant with a value and a
stored share of empty cells too: with the value in every row; the empty cells of such a
column need a new fit, whose joint model holds their indicator). The record's hash was taken
without those columns; `test_old_files_generate_as_before.py` compares them in the frame,
and `test_old_files_constant_empty_cells.py` asserts them on 10,000 rows.

## Exact hashes and frames: the same machine and dependency versions

`generation_hashes.json` and `earlier_engines/record.json` hold the SHA-256 of generated rows,
recorded on one machine. Generated floats can differ in their last bits between machines at
the same dependency versions, so each record carries a machine key (`machine_key.py`: the
first 16 hex digits of a SHA-256 of the operating system, the processor architecture, the CPU
features numpy finds and numpy's BLAS name and version; nothing readable about the machine),
added to both records after they were written. `test_old_files_generate_as_before.py` compares
the exact hash only on the machine of the record at the recorded dependency versions; every
machine at those versions compares the generated frame with the recorded one (`frames/`):
floats to a relative 1e-12, Datetime, Time and Duration columns to 10 microseconds, Date
columns and every other column exactly.
