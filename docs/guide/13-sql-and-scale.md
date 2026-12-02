# SQL and scale

This page covers reading from SQL sources through DuckDB, profiling data that does not fit in
memory with mergeable sketches, generating large outputs in parallel, and what the measured
throughput looks like.

## Read from SQL with DuckDB

Install the `sql` extra. `read_sql` runs a read-only query (or reads a table, view or file)
through DuckDB and returns a Polars DataFrame. It accepts:

- a `SELECT`, `WITH` or `FROM`-first query;
- a table or view name (`orders`, `main.orders`);
- a file path or glob DuckDB can scan: Parquet, CSV/TSV or JSON.

It runs against a DuckDB database file (`database=`, opened read-only), an existing connection
(`connection=`), or a fresh in-memory connection.

```python
import duckdb
import numpy as np
import polars as pl
import ectype
from ectype.io.sql import profile_sql, read_sql

rng = np.random.default_rng(0)
orders = pl.DataFrame({
    "order_id": np.arange(20_000),
    "region": rng.choice(["north", "south", "east"], 20_000),
    "amount": np.round(rng.gamma(2.0, 40.0, 20_000), 2),
})
con = duckdb.connect()                     # in memory
con.register("orders", orders.to_arrow())

big = read_sql("SELECT region, amount FROM orders WHERE amount > 10", connection=con)
sample = read_sql("orders", connection=con, sample_rows=5_000, seed=1)
print(big.height, sample.height)
```

```text
19447 5000
```

`sample_rows` draws a reservoir sample inside DuckDB (`USING SAMPLE reservoir(n ROWS) REPEATABLE
(seed)`, single-threaded), so the same seed gives the same rows and only the sample crosses into
Python.

`profile_sql` reads a sampled source and fits in one call. It samples 100,000 rows by default and
passes the remaining arguments to `Profiler`:

```python
fp = profile_sql("orders", connection=con, sample_rows=5_000, seed=0, name="orders")
print(fp.manifest.dataset.source_records, fp.manifest.model.joint.kind)
```

```text
5000 chain_copula
```

Note that `source_records` is the sample size, and the targets describe the sample.

Files work without any database:

```python
orders.write_parquet("orders.parquet")
print(read_sql("SELECT count(*) AS n FROM 'orders.parquet'")["n"][0])
```

```text
20000
```

**The read-only guard.** Queries are checked before they run: one statement only, starting with
`SELECT`, `WITH` or `FROM`, and no keywords that write or change state (`INSERT`, `COPY`,
`ATTACH`, `PRAGMA`, `SET`, …) outside string literals. Anything else raises
`ReadOnlyViolation`. This is a guard rail, not a sandbox: for untrusted SQL, also open the
database file read-only.

```python
from ectype.io.sql import ReadOnlyViolation

try:
    read_sql("DELETE FROM orders", connection=con)
except ReadOnlyViolation as e:
    print("refused:", e)
```

```text
refused: only read-only queries starting with SELECT/WITH/FROM are allowed, got 'DELETE'
```

## Sketches for out-of-core data

When a source does not fit in memory, profile it in two parts:

1. **Stream the full source through mergeable sketches** to get exact row and null counts,
   moments, distinct counts, top-k categories and quantile grids, in one pass with bounded
   memory.
2. **Fit the dependence structure on a bounded uniform sample**, for example with
   `read_sql(..., sample_rows=...)`. Joint models need rows; a sample of 100,000 is usually
   plenty for the copula.

| Sketch | Gives | Accuracy |
| --- | --- | --- |
| `QuantileSketch` (KLL) | Quantiles and ranks | Rank error about 1.7/k worst case; the default k=800 gives about 0.2–0.35% on a million values. |
| `HyperLogLog` | Distinct counts | Standard error 1.04/√(2^p): 1.6% at the default p=12. |
| `Moments` | Count, mean, variance, skewness, kurtosis, min, max | Exact. |
| `FrequencySketch` | Top-k categories | Count-min sketch with a bounded heavy-hitter set. |

`stream_profile` drives them over a Parquet or CSV file (one pass, in batches) or a Polars
`LazyFrame`, and returns one `ColumnSketch` per column. Memory is the batch in flight plus a few
kilobytes to a few hundred kilobytes per column, independent of the row count.

```python
from ectype.profiling.sketches import stream_profile

sketches = stream_profile("orders.parquet", batch_size=5_000)
amount = sketches["amount"]
print(amount.count, amount.null_count, round(amount.moments.mean, 2))
print([round(float(v), 1) for v in amount.quantiles.quantile([0.5, 0.9, 0.99])])
print(round(sketches["region"].distinct.estimate(), 2))
```

```text
20000 0 80.08
[67.5, 155.6, 273.5]
3.0
```

Sketches **merge**: profile each partition (or file, or worker) separately and combine them.
The merged sketch is equivalent to one built over all the data.

```python
orders.head(10_000).write_parquet("part-1.parquet")
orders.tail(10_000).write_parquet("part-2.parquet")
a = stream_profile("part-1.parquet")["amount"]
b = stream_profile("part-2.parquet")["amount"]
a.merge(b)
print(a.count, round(a.moments.mean, 2) == round(amount.moments.mean, 2))
```

```text
20000 True
```

`empirical_spec_from_sketch` turns a numeric column sketch into the same `empirical` marginal
spec that fitting on the full column would store, under the disclosure policy. Sketches are
deterministic for the same batches in the same order. String hashing is stable within one Polars
version, so merge string sketches built in the same environment.

## Parallel generation

`generate_parallel` writes the same file as sequential `generate_to` with the same seed and
chunk size, whatever the number of workers, so a run on one machine can use more processes
without changing its output. A laptop and a server are two platforms, and their files can
differ (see [Concepts](03-concepts.md#the-reproducibility-contract)). The details are in
[Generating](05-generating.md#parallel-generation).

The output still depends on the chunk size. Pick a chunk size once (the default is 100,000) and
keep it fixed for reproducible output.

## Scale numbers

From `benchmarks/scale.py`, run on Windows 11 with Python 3.12 (one machine, one seed, chunk size
100,000). The source is a mixed-type table with continuous, skewed, count, categorical, boolean,
date and id columns, with some nulls.

| Rows | Fit | Generate (1 worker) | Generate (2 workers) | Parallel output identical |
| ---: | ---: | ---: | ---: | --- |
| 10,000 | 11.1 s | 0.27 s (37,700 rows/s) | 0.27 s (37,500 rows/s) | yes |
| 100,000 | 7.4 s | 1.9 s (54,000 rows/s) | 2.3 s (44,100 rows/s) | yes |
| 1,000,000 | 39.8 s | 18.4 s (54,200 rows/s) | 5.5 s (180,600 rows/s) | yes |

How to read them:

- Fit time is dominated by building target tolerances (bootstrap resampling), which is capped at
  a 20,000-row subsample, so it grows slowly with size. The 10,000-row fit includes one-time
  import and warm-up costs.
- Streaming generation runs at about 54,000 rows per second per process on this table. Parallel
  generation pays off from about a million rows; below that, starting worker processes costs more
  than it saves.
- Peak Python-heap memory (tracemalloc) stayed under 30 MB for generation at every size, because
  output is streamed chunk by chunk. Memory allocated natively by Polars and Arrow is not included
  in that figure; the 1M-row fit peaked at about 250 MB of Python heap.

Run the benchmark on your own hardware with `python -m benchmarks.scale --workers 2` from a
source checkout. Numbers depend heavily on column count and types.

Next: [CLI reference](14-cli-reference.md).
