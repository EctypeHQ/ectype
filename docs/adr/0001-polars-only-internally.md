# ADR-0001: Polars is the only internal dataframe library

**Status:** Accepted (2026-11-25)

## Context
Users bring pandas, Polars, Arrow, CSV and Parquet data. Supporting several dataframe libraries internally doubles the test matrix and invites subtle dtype divergence (nullable ints, categoricals, timezones).

## Decision
All internal code operates on `polars.DataFrame` and NumPy arrays. Conversion happens only at the edges, in `ectype.io` (`read_table`, `write_table`, `to_pandas`). The mapping between column values and the engine's numeric value domain lives only in `ectype.io.values`.

## Consequences
- pandas is an optional dependency (`[pandas]` extra).
- Every component can assume Polars dtypes.
