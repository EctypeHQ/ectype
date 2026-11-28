# ADR-0028: A file names the features a reader must know

Status: accepted (2026-11-27). Format 0.5.0.

## Context

A reader of format 0.4 (ectype 0.1.0 and 0.1.1) reads a file of a newer minor version
permissively: it drops every field it does not know, warns, and goes on (guide page 20). That
rule is right for a field whose absence only takes a feature away (the time of day of
timestamps: they come out as in 0.1), and wrong for two other kinds, which the measurement of
the 0.5.0 compatibility fingerprints with 0.1.1 found:

- **A dropped field whose absence changes the meaning of the rest.** A date written as a number
  (`model.date_numbers`, ADR-0022) is a date column with a numeric source type; without the
  field the reader writes day numbers (`19424` for 2023-03-08). Nothing fails; the warning
  names the field and the values are wrong.
- **A dropped field that owned arrays.** Coordinate cells (ADR-0017) and shape-style stand-in
  tokens (ADR-0019) are arrays only the new field refers to. After dropping the field the reader
  finds arrays nothing references and refuses the file with an `IntegrityError` ("archive
  contains arrays the manifest does not reference"), which reads as a damaged file.

A kind or mode a reader does not know (`copy`, `ratio`, `mixture_of_structured_fingerprints`)
is refused when it compiles the file. That is safe but late, and the message names a kind, not
the version to use.

Engines 0.1.0 and 0.1.1 are released and cannot be changed. The question is what every reader
from 0.2 on does with a file of a later format, so that 0.2 is the last release whose readers
cannot fail clearly on a later file.

## Decision

### 1. `requires`: the features a reader must know

The manifest has a top-level field `requires`: a sorted list of feature names, one for each
feature in the file that a reader must understand to generate correctly. The writer computes it
from the file's content (`ectype.fingerprint.features.required_features`) every time the
manifest is serialised, so it cannot go stale and it is part of the content hash. It is written
only when it is not empty, and a manifest that declares a version below 0.5.0 may not have it.

The names of format 0.5.0 (`ectype.fingerprint.features.KNOWN_FEATURES`):

| name | present when | what a reader without it would do |
| --- | --- | --- |
| `coordinates` | `model.coordinates` is not empty (ADR-0017) | drop the pair, then fail on its cells or on the hidden place |
| `stand_in_tokens` | a `model.stand_ins` pool stores tokens in an array (style `shape`, ADR-0019) | drop the pool, then fail on its array |
| `date_numbers` | `model.date_numbers` is not empty (ADR-0022) | write day numbers instead of `YYYYMMDD`: wrong values |
| `copy_transform` | a transform of kind `copy` (ADR-0021) | refuse at compile time (`unknown kind`) |
| `ratio_sum` | a sum of mode `ratio` (ADR-0023) | refuse at compile time (`unknown mode`) |
| `structured_mixture` | the joint kind `mixture_of_structured_fingerprints` (ADR-0025) | refuse at compile time (`unknown kind`) |
| `panel_format_2` | a `panel` temporal section of format 2 (ADR-0026) | refuse time-ordered generation |

The last four are refused by an older reader anyway; naming them makes the refusal happen at
load, with one message that says which version to use. Features whose absence is harmless are
never listed: the time of day (`model.intraday`), numbered stand-ins, identifier formats, the
written form of numbers kept as text, measured entity attributes and wider anchors, component
sections a reader may ignore, diagnostics.

### 2. What a reader does

On load, after the checksums (the file is intact) and before the manifest is validated, a
reader compares `requires` with the names it knows. A file that names one it does not know is
refused with `UnsupportedFeatureError` (a `VersionError`): which features, which engine and
format version wrote the file, and "read it with ectype <that version> or later". Nothing else
is read, so no unknown-field warning and no integrity error comes first. `requires` that is not
a list of strings is an `IntegrityError`.

`ectype inspect` on such a file prints what it can read without the model: the name, the
format and engine version that wrote it and the features it requires, and exits with code 3.

### 3. A dropped field takes its arrays with it

When a reader drops an unknown field of a newer minor version, an array that only that field
referred to is not an integrity error: it is skipped (not loaded) and a warning names how many
arrays were skipped with the dropped fields. An array that nothing in the manifest as written
refers to is still an integrity error. The rule needs no naming convention for arrays: the
reader walks the manifest as written, before dropping anything, and compares.

### 4. The rule for every later format

A feature that a reader without it would get wrong (wrong values, or a failure that does not
say why) is listed in `requires` under a new name, in the same release that adds it. A release
never adds such a feature without naming it. A feature whose absence only takes something away
is not listed and follows the minor-version rule (dropped with a warning). Every version gate
added from format 0.5 on (`*_SINCE` in `ectype.fingerprint.schema`) is either mapped to a
`requires` name or listed as harmless to older readers in
`tests/unit/test_required_features.py`, so a new gate cannot be added without that decision.

## What this does not fix

Engines 0.1.0 and 0.1.1. They do not know `requires`: they drop it with one more
unknown-field warning and behave as measured before (guide page 20): they refuse to load a file
with coordinates or shape-style stand-ins with an `IntegrityError`, and write wrong values for
a date written as a number. Files with those features should be read with 0.2 or later.

## Consequences

- From 0.2 on, a reader refuses a file it would get wrong with one clear message at load,
  provided every later release keeps the rule of section 4.
- A reader from 0.2 on reads a later file whose new fields are all harmless, even when those
  fields own arrays.
- Fingerprints with any of the features above carry `requires`; others are unchanged.
- Tests: `tests/unit/test_required_features.py` (the names, the computation, the gates, a
  simulated later file with an unknown section that owns an array, and one with an unknown
  `requires` name, through `ectype.load` and `ectype inspect`).
