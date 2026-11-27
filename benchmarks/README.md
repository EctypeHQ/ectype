# Benchmarks

Run everything from the repository root with the project venv
(`.venv/Scripts/python` on Windows).

## Real datasets

`datasets.toml` pins each source by URL, license and the sha256 of the downloaded bytes.

| Name | Source | License | Shape |
| --- | --- | --- | --- |
| `adult` | UCI Adult, `adult.data` (training split) | CC BY 4.0 | 32561 x 15 |
| `credit_default` | UCI Default of Credit Card Clients (`.xls`) | CC BY 4.0 | 30000 x 25 |

```bash
python -m benchmarks.fetch            # download to benchmarks/data/ and verify hashes
python -m benchmarks.fetch adult --force
```

```python
from benchmarks.fetch import load_dataset
df = load_dataset("adult")            # downloads on first use
```

- `adult`: `?` becomes null, and the spaces after the commas are stripped.
- `credit_default`: UCI only ships a legacy `.xls` file. pandas cannot read it without
  `xlrd` or `calamine`, which are not project dependencies, so `_xls.py` (a small stdlib-only
  BIFF8 reader) parses it. The result is cached as `benchmarks/data/credit_default.<hash>.parquet`.
  The second spreadsheet row holds the column names.
- If a hash is left empty, `fetch` prints the hash instead of verifying it. If an upstream file
  changes, fetch fails with `HashMismatchError`. Re-pin only on purpose.

## Synthetic suite

`synthetic_suite.SUITE[name](n_rows, seed) -> (df, ground_truth)`. The output is fully
determined by the seed. `ground_truth` records the generating process: marginals, correlation
matrices, mixture parameters, the missingness model and the rules.

| Name | What it plants |
| --- | --- |
| `independent` | independent marginals of several kinds |
| `anscombe` | four x/y pairs: noisy linear, exact quadratic, outliers, leverage point |
| `xor` | `c = a xor b` and `sign(y) = sign(x1*x2)`: pairwise independent, jointly dependent |
| `heavy_tail` | Pareto, Student t, lognormal, a rare event, a zero-inflated amount |
| `mixed_types` | Gaussian copula over int, float, categorical, boolean and date columns |
| `mixture` | 3-component bivariate Gaussian mixture plus a component-dependent categorical |
| `missing_mar` | income missingness that is logistic in age (MAR), and region MCAR |
| `rules` | `start_date <= end_date`, `total = round(qty*price, 2)`, discount bounds, product -> category |
| `small_table` | at most 1500 rows (the memorisation stress case) |
| `high_cardinality` | Zipf city over 5000 levels, nested region, a near-unique merchant |

## Runner

```bash
python -m benchmarks.run independent xor adult --n-rows 5000 --seeds 0 1
```

```python
from benchmarks.run import run
path = run(["xor", "rules"], my_fn, seeds=[0, 1])   # my_fn(df, *, dataset, seed, ground_truth) -> dict
```

Results go to `benchmarks/results/<run_id>.parquet` in long format, one row per metric. Failures
are recorded as `status="error"` rows.
