# ADR-0002: The fingerprint format is declarative; loading never executes code

**Status:** Accepted (2026-11-25)

## Context
Existing synthesizers commonly persist fitted models as pickles. Pickles are opaque, tied to library versions, and execute code on load.

## Decision
A `.dfp` is a deterministic zip containing:
- `manifest.json`, validated by Pydantic and published as JSON Schema
- `.npy` arrays, loaded with `allow_pickle=False`
- JSON targets and diagnostics
- a SHA-256 checksum list

Loading fails closed in this order: path safety, then the allow-list, then checksums, schema, version, cross-references and the seal hash. Models are referenced by a registry `kind` string; unknown kinds fail. Expressions use a closed grammar compiled to Polars expressions, never `eval`.

## Consequences
- Every model must implement `to_spec`/`from_spec`.
- Format changes require an ADR, a JSON Schema update and a `FORMAT_VERSION` bump.
