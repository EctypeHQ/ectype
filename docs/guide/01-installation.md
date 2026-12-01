# Installation

## Requirements

- Python 3.11, 3.12 or 3.13.
- Any operating system that the core dependencies support (Linux, macOS, Windows).

The core install has five dependencies: Polars, NumPy, SciPy, PyArrow and Pydantic. Everything
else is optional.

## Install with pip

```bash
pip install ectype-data
```

The package is published on PyPI as `ectype-data`. The import name is `ectype` and the command-line tool is `ectype`.

From a source checkout:

```bash
pip install .
pip install -e ".[all]"     # editable, with every extra except neural
```

## Optional extras

Install an extra only for the features you use. The library imports each optional dependency
lazily and tells you which extra to install when a feature needs it.

| Extra | Installs | Enables |
| --- | --- | --- |
| `temporal` | statsmodels | MSTL decomposition for regular time series. Without it, seasonality falls back to a Fourier fit. See [Time series](10-time-series.md). |
| `sql` | duckdb | `read_sql` and `profile_sql` over DuckDB databases, Parquet/CSV globs and queries. See [SQL and scale](13-sql-and-scale.md). |
| `pandas` | pandas | Passing pandas DataFrames in and converting results back with `ectype.io.to_pandas`. |
| `llm` | anthropic | Drafting scenarios from natural language with Claude. An offline rule-based drafter works without it. See [Scenarios and authoring](09-scenarios-and-authoring.md#llm-drafted-scenarios). |
| `neural` | torch | Training the optional learned joint models. Generating from a trained model runs in NumPy and does not need torch. |
| `all` | temporal, sql, pandas, llm | Everything except `neural`. |

```bash
pip install "ectype-data[temporal]"
pip install "ectype-data[sql,pandas]"
pip install "ectype-data[all]"
```

The quotes stop shells such as zsh from expanding the square brackets.

## Verify the install

Check the version and the fingerprint format version. The two are versioned separately: the
format version changes only when the `.dfp` file layout changes.

```bash
ectype --version
```

```text
ectype 0.3.2 (format 0.5.0)
```

Then run a short round trip in Python. It fits a fingerprint, generates rows from it and checks
them, in a few seconds:

```python
import numpy as np
import polars as pl
import ectype

print(ectype.__version__, ectype.FORMAT_VERSION)

rng = np.random.default_rng(0)
df = pl.DataFrame({"x": rng.normal(size=500), "g": rng.choice(["a", "b"], 500)})
fp = ectype.fit(df)
out = ectype.Generator(fp).generate(1000, seed=1)
print(out.shape, ectype.validate(fp, out).passed)
```

```text
0.3.2 0.5.0
(1000, 2) True
```

To see which optional dependencies are present:

```python
import importlib.util

for module, extra in [("statsmodels", "temporal"), ("duckdb", "sql"), ("pandas", "pandas"),
                      ("anthropic", "llm"), ("torch", "neural")]:
    found = importlib.util.find_spec(module) is not None
    print(f"{extra:<9} {'installed' if found else 'missing'}")
```

## If the command is not found

pip installs the `ectype` script into your environment's scripts directory. If your
shell cannot find it, activate the environment or call the module directly:

```bash
python -m ectype.cli --help
```

Next: the [Quickstart](02-quickstart.md).
