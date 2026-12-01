# Generating

A `Generator` turns a fingerprint into rows. It needs only the `.dfp` file, never the source
data. This page covers row counts, seeds, chunking, streaming to files, parallel runs, the run
manifest, how constraints are enforced and how identifiers are made.

Set up a fingerprint to generate from:

```python
import numpy as np
import polars as pl
import ectype

rng = np.random.default_rng(5)
n = 1000
satisfaction = rng.integers(1, 6, n).astype(float)
satisfaction[rng.random(n) < 0.2] = np.nan               # 20% did not answer
tickets = pl.DataFrame({
    "ticket_id": np.arange(1, n + 1),
    "priority": rng.choice(["low", "medium", "high"], n, p=[0.5, 0.35, 0.15]),
    "hours_to_close": np.round(rng.gamma(2.0, 10.0, n) + 0.5, 1),
    "reopened": rng.random(n) < 0.1,
    "satisfaction": satisfaction,
}).with_columns(pl.col("satisfaction").fill_nan(None).cast(pl.Int64))
fp = ectype.fit(tickets, name="tickets", constraints=["hours_to_close >= 0.5"])
fp.save("tickets.dfp")
```

## Exact row counts and seeds

`generate(n, seed)` returns exactly `n` rows as a Polars DataFrame, with the source column
order and dtypes. `n=0` gives an empty frame with the right schema.

```python
gen = ectype.Generator.from_fingerprint("tickets.dfp")   # or ectype.Generator(fp)
out = gen.generate(2500, seed=42)
print(out.height, gen.generate(0, seed=1).schema == out.schema)
print(out.head(3))
```

```text
2500 True
shape: (3, 5)
┌───────────┬──────────┬────────────────┬──────────┬──────────────┐
│ ticket_id ┆ priority ┆ hours_to_close ┆ reopened ┆ satisfaction │
│ ---       ┆ ---      ┆ ---            ┆ ---      ┆ ---          │
│ i64       ┆ str      ┆ f64            ┆ bool     ┆ i64          │
╞═══════════╪══════════╪════════════════╪══════════╪══════════════╡
│ 1         ┆ medium   ┆ 19.1           ┆ false    ┆ null         │
│ 2         ┆ medium   ┆ 17.3           ┆ false    ┆ 1            │
│ 3         ┆ low      ┆ 32.2           ┆ false    ┆ null         │
└───────────┴──────────┴────────────────┴──────────┴──────────────┘
```

The same seed gives the same rows on one platform with the same versions and thread count
(see [Concepts](03-concepts.md#the-reproducibility-contract)). Without a seed, the fingerprint's default seed
(`manifest.generation.default_seed`, 42 unless changed) is used, so output is still
deterministic. Pass different seeds to get independent samples.

```python
print(out.equals(gen.generate(2500, seed=42)), out.equals(gen.generate(2500, seed=43)))
```

```text
True False
```

## Chunking

Rows are produced in chunks of `chunk_size` (default 100,000, from
`manifest.generation.chunk_size`). Each chunk draws from its own random stream, keyed by the seed
and the chunk index. Two things follow:

- Memory is bounded by the chunk size, not by `n`.
- **Output depends on the chunk size.** The same seed with a different `chunk_size` gives
  different (statistically equivalent) rows. Keep the chunk size and the thread count fixed
  when you need byte-identical output.

```python
a = gen.generate(2500, seed=42, chunk_size=1000)
print(a.equals(out), a.equals(gen.generate(2500, seed=42, chunk_size=1000)))
```

```text
False True
```

To process rows without holding them all, iterate over chunks:

```python
total = 0
for chunk in gen.iter_chunks(2500, seed=42, chunk_size=1000):
    total += chunk.height          # write, aggregate or upload each chunk here
print(total)
```

```text
2500
```

## Streaming to Parquet or CSV

`generate_to` writes chunk by chunk, so memory stays bounded however large `n` is. The format
comes from the file extension unless you pass `format=`. It returns the run manifest.

```python
manifest = gen.generate_to("tickets.parquet", 20_000, seed=1, chunk_size=5_000)
print(manifest.n_rows, manifest.n_chunks, manifest.output_path)
gen.generate_to("tickets.csv", 1_000, seed=1)
print(pl.read_parquet("tickets.parquet").height)
```

```text
20000 4 tickets.parquet
20000
```

The CLI `generate` streams Parquet and CSV the same way; `.arrow`/`.ipc`/`.feather` outputs are
built in memory and then written.

```bash
ectype generate tickets.dfp --rows 20000 --seed 1 --chunk-size 5000 -o tickets-cli.parquet --manifest run.json
```

```text
wrote 20000 rows to tickets-cli.parquet
  seed=1 chunk_size=5000 chunks=4 acceptance=1.000 time=…s
  manifest: run.json
```

Because the fingerprint, seed and chunk size match, the CLI file has the same rows as the
`generate_to` call above:

```python
print(pl.read_parquet("tickets-cli.parquet").equals(pl.read_parquet("tickets.parquet")))
```

```text
True
```

## Parallel generation

`generate_parallel` spreads chunks over worker processes and writes **exactly the same file** as
the sequential `generate_to` with the same seed and chunk size, for any number of workers. Each
chunk's randomness depends only on the seed and the chunk index, and the parent writes chunks in
order.

```python
from ectype.generation.parallel import generate_parallel

m = generate_parallel("tickets.dfp", 20_000, seed=1, chunk_size=5_000, workers=2,
                      path="tickets-par.parquet")
print(m.notes)
print(open("tickets-par.parquet", "rb").read() == open("tickets.parquet", "rb").read())
```

```text
['generated in parallel: 2 worker process(es), 4 chunks; worker-count invariant']
True
```

Workers start with the `spawn` method, which costs a few seconds per run, so parallel
generation pays off only for large outputs (see the numbers in
[SQL and scale](13-sql-and-scale.md#scale-numbers)). When you call it from a script, put the call
under `if __name__ == "__main__":`, as `spawn` requires.

## The generation manifest

Every run records a manifest. After `generate`, read it from `gen.last_manifest`; `generate_to`
and `generate_parallel` return it; the CLI writes it with `--manifest`.

```python
gen.generate(2500, seed=42)
print(gen.last_manifest.to_json())
```

```text
{
  "acceptance_rate": 1.0,
  "chunk_size": 100000,
  "chunk_size_invariant": false,
  "config": {
    "chunk_size": 100000,
    "format": null,
    "max_rejection_rounds": 50,
    "n": 2500,
    "seed": 42,
    "zero_acceptance_rounds": 5
  },
  "config_hash": "b67a4ebbf2c3d970e9865169b85aae90ed4937ceb21585196e59ca216997c0f5",
  "constraints": {
    "user_1": {
      "enforcement": "rejection",
      "repaired": 0,
      "violations": 0
    }
  },
  "dependencies": {
    "numpy": "2.5.5",
    "polars": "2.2.0",
    …
  },
  "engine_version": "0.3.2",
  "fingerprint_hash": "…",
  …
}
```

| Field | Meaning |
| --- | --- |
| `fingerprint_hash` | `fp.content_hash()` of the fingerprint used |
| `seed`, `n_rows`, `chunk_size`, `n_chunks` | The request |
| `engine_version`, `dependencies` | Versions that bound the reproducibility contract |
| `config`, `config_hash` | The full generation configuration and its hash |
| `rows_sampled`, `acceptance_rate` | Candidate rows drawn, and the share that passed the constraints |
| `constraints` | Per constraint: enforcement used, rows rejected (`violations`) and values clamped (`repaired`) |
| `chunk_size_invariant` | Whether this output would be the same at any chunk size (false for modeled columns) |
| `pooled_to_null` | Per column, pooled `__other__` values that the output dtype could not hold and that became null |
| `notes`, `wall_time_s`, `output_path`, `format` | Run details |

## Constraint enforcement

Hard constraints hold on every output row. How they get there depends on the enforcement
recorded for each one:

| Enforcement | How it works | Side effect |
| --- | --- | --- |
| `derivation` | The column is computed from its inputs, so the rule holds by construction. | None. Prefer it whenever a column is a formula. |
| `rejection` (default) | Rows where the expression is `false` are dropped and replaced with new draws from the same chunk stream. | Thins the region the rule cuts away, which shifts marginals. [Calibration](08-calibration.md) corrects this. |
| `repair` | Values are clamped to the bound. Only for simple bounds (`col >= c`, `col < c`, conjunctions of them) on a sampled numeric column; other rules fall back to rejection. | Creates a point mass at the bound. |
| `support` | Expected to hold by the marginal's support. | None. |

Every hard constraint is also checked on every output row whatever its enforcement, as a safety
net. Constraints marked `soft` are measured, never enforced.

**Nulls count as satisfied.** As in a SQL `CHECK` constraint, a row whose expression evaluates
to `null` (because an operand is null) passes. Write `is_not_null(x) and x > 0` if a null should
fail.

```python
rule = ectype.fit(tickets, constraints=["satisfaction >= 3"])
sample = ectype.Generator(rule).generate(2000, seed=1)
print(sample["satisfaction"].min(), sample["satisfaction"].null_count() > 0)
```

```text
3 True
```

**The rejection budget.** If too few candidates pass, the generator keeps drawing for at most
`manifest.generation.max_rejection_rounds` rounds (50 by default) and then raises a
`GenerationError` that names the acceptance rate and the violated constraint. A rule that almost
no modeled row satisfies fails fast:

```python
strict_rule = ectype.fit(tickets, constraints=["hours_to_close > 500"])
try:
    ectype.Generator(strict_rule).generate(100, seed=1)
except ectype.GenerationError as e:
    print(type(e).__name__, str(e)[:160])
```

```text
GenerationError could not generate 100 rows for chunk 0 after 5 rejection rounds: accepted 0 of 1700 candidates (acceptance rate 0.0000%). Violated constraints (most violations
```

The full message ends with the violation counts per constraint and "The constraints may be
infeasible under the model, or contradictory." When no row at all passes in the first five
rounds, the generator stops early instead of using the full budget.

## Identifiers

Identifier columns are always regenerated, never copied from the source. The profiler picks one
of three kinds:

| Kind | Used for | Output |
| --- | --- | --- |
| `int_sequence` | Integer keys | `start + row index` (start is 1). Unique across chunks. |
| `uuid4` | UUID strings | RFC 4122 version-4 UUIDs, deterministic for a seed and chunk layout. |
| `string_token` | Other string keys | Values in the formats the source values share: constant parts such as a `CUST-` prefix are kept, and each other position keeps its class (digit, upper- or lower-case letter, hex digit). Keys that count up continue above the largest source key (`CUST-030000` after `CUST-029998`); random keys are drawn from a permutation checked at fit time against every source value. A column of e-mail addresses gets e-mail addresses. Unique, never equal to a source value, and independent of the chunk size. See [Identifier formats](04-profiling.md#identifier-formats). |

```python
print(fp.manifest.model.identifiers["ticket_id"].kind)
print(out["ticket_id"].head(3).to_list(), out["ticket_id"].n_unique() == out.height)
```

```text
int_sequence
[1, 2, 3] True
```

Next: [Validating](06-validating.md).
