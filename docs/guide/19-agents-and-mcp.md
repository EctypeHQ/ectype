# Using Ectype from an AI agent

An AI agent that needs a table usually invents one. It reasons about distributions, writes a
NumPy script, runs it and checks nothing. Ectype gives the agent a better path:

- **One call instead of an improvised script.** The agent states the table as a short spec:
  columns, distributions, rules and correlations. Ectype does the sampling.
- **Rules hold on every row.** A rule such as `date_diff_days(ship_date, order_date) >= 1` is
  enforced at generation, and validation confirms it on every row.
- **The result is checked against what was asked.** Validation reports structure, rules and
  sealed targets, so the agent writes no checking code.
- **Same seed, same file.** The same spec, row count and seed give the same rows on one platform with the same versions and thread count.
- **Local.** Authoring, generation and validation run on the machine, with no network.

An agent with a shell calls the library or the CLI directly: see
[Calling the library or the CLI directly](#calling-the-library-or-the-cli-directly). The MCP
server `ectype-mcp`, a separate package, puts the same steps behind seven tools.

## The MCP server

[`ectype-mcp`](https://github.com/EctypeHQ/ectype-mcp) is an MCP (Model Context Protocol)
server built on this engine. An MCP client hands its tools to the model, and the model calls
them like functions. It is a separate package: install it with `pip install ectype-mcp`.
This section describes version 0.1.0; its own README is the full reference.

### The seven tools

| Tool | Does | Writes |
| --- | --- | --- |
| `create_table_from_spec` | spec (no data) to rows file, fingerprint and checks | yes |
| `profile_table` | real table to fingerprint and description | yes |
| `generate_rows` | fingerprint to rows file | yes |
| `validate_rows` | rows (and an optional real holdout) against a fingerprint, to a verdict | no |
| `compare_fingerprints` | fingerprint against fingerprint, to a drift verdict | no |
| `describe_table` | real table to description, without its values | no |
| `inspect_fingerprint` | fingerprint to what it holds | no |

Results are small JSON objects: paths, counts, names and verdicts, never table rows.

### Configure a client

The server speaks MCP over stdio. Most clients take a configuration of this shape:

```json
{
  "mcpServers": {
    "ectype": {
      "command": "ectype-mcp",
      "args": ["--root", "/path/to/project"]
    }
  }
}
```

The exact file and keys depend on your client; check its documentation. Every file the server
reads or writes must be inside a `--root` folder. Repeat `--root` for more folders.

Tested with Claude Code.

### The safety model

- **Files stay inside the roots.** Every path is resolved (`..`, symlinks and junctions
  followed) and must end up inside a `--root` folder.
- **No silent overwrite, no partial files.** An existing file is refused unless the call says
  `overwrite: true`. Outputs are written to a temporary file and moved into place at the end.
- **No network, no code execution.** Expressions go to the engine's closed grammar, and loading
  a fingerprint never runs code.
- **No real cell values in results.** For real tables, results carry counts, names, types,
  roles and verdicts. The engine's privacy defaults are kept.

### A worked example

The request: 50,000 orders for 2024, each shipped one to seven days after it was placed, 70% web
and 30% store, 3% returned, with a total per order. The agent calls `create_table_from_spec`
(spec abbreviated):

```json
{
  "output_path": "orders.parquet",
  "rows": 50000,
  "seed": 42,
  "spec": {
    "name": "orders",
    "columns": [
      {"name": "order_id", "type": "identifier", "kind": "int_sequence"},
      {"name": "order_date", "type": "datetime", "start": "2024-01-01", "end": "2024-12-31"},
      {"name": "channel", "type": "categorical", "probs": {"web": 0.7, "store": 0.3}},
      "…"
    ],
    "derived": {"total": "round(quantity * unit_price, 2)"},
    "constraints": ["date_diff_days(ship_date, order_date) >= 1",
                    "date_diff_days(ship_date, order_date) <= 7"]
  }
}
```

The result starts with a line to act on, then the checks:

```json
{
  "summary": "Wrote 50,000 rows to orders.parquet and the fingerprint to orders.dfp. All 9 checks match the spec. Validation passed.",
  "spec_status": "matches",
  "checks": [
    {"item": "channel", "asked": "web 0.7, store 0.3", "got": "web 0.697, store 0.303", "ok": true, "by_rules": false},
    {"item": "returned", "asked": "share true 0.03", "got": "0.0315", "ok": true, "by_rules": false},
    "…"
  ]
}
```

A follow-up `generate_rows` call makes 500,000 more rows from the saved `orders.dfp`, and
`validate_rows` confirms them.

## Calling the library or the CLI directly

An agent that has a shell and Python can call the engine itself, after
`pip install ectype-data` (see [Installation](01-installation.md)). The spec is the engine's
authoring spec (see [Schema-driven authoring](09-scenarios-and-authoring.md#schema-driven-authoring)).
The server takes the same format, checks it before building and works out the types of derived
columns; the example below runs either way.

From Python, `build_from_spec` turns the spec into a fingerprint:

```python
import json
import ectype
from ectype.authoring import build_from_spec

spec = {
    "name": "orders",
    "columns": [
        {"name": "order_id", "type": "identifier", "kind": "int_sequence"},
        {"name": "customer_id", "type": "numeric", "dist": "uniform", "lo": 0.5, "hi": 5000.5,
         "decimals": 0, "dtype": "Int64"},
        {"name": "order_date", "type": "datetime", "start": "2024-01-01", "end": "2024-12-31"},
        {"name": "ship_date", "type": "datetime", "start": "2024-01-02", "end": "2025-01-07"},
        {"name": "quantity", "type": "numeric", "dist": "negbinom", "mean": 1.5, "r": 3, "shift": 1},
        {"name": "unit_price", "type": "numeric", "dist": "lognormal", "mu": 3.4, "sigma": 0.6,
         "decimals": 2},
        {"name": "channel", "type": "categorical", "probs": {"web": 0.7, "store": 0.3}},
        {"name": "returned", "type": "boolean", "p": 0.03},
    ],
    "derived": {"total": "round(quantity * unit_price, 2)"},
    "constraints": ["date_diff_days(ship_date, order_date) >= 1",
                    "date_diff_days(ship_date, order_date) <= 7"],
    "correlations": [{"columns": ["quantity", "unit_price"], "rho": -0.3}],
}

fp = build_from_spec(spec)
fp.save("orders.dfp")

df = ectype.Generator(fp).generate(5_000, seed=42)
gap = (df["ship_date"] - df["order_date"]).dt.total_days()
assert gap.min() >= 1 and gap.max() <= 7
assert df.equals(ectype.Generator(fp).generate(5_000, seed=42))

print(ectype.validate(fp, df).summary())
```

```text
Validation PASSED  fingerprint ce45b36a45c0  policy=standard  rows=5000
  structural   5/5 checks ok (columns, types, identifiers, row count)
  constraints  2/2 hard constraints hold on every row
  calibration  43/43 statistics within tolerance (100.0%); used in tuning, so not part of the result
  sealed       40/40 statistics within tolerance (100.0%); never used in tuning: these decide the result
               0 fail beyond sampling noise (sensitivity standard: false-discovery rate 0.05)
  calibration minus sealed: +0.0 points (a large positive gap means fitted to the tuning targets, not the data)
```

On the command line, the same spec as a JSON file:

```python
with open("orders-spec.json", "w") as f:
    json.dump(spec, f)
```

```bash
ectype author orders-spec.json -o orders-cli.dfp
ectype generate orders-cli.dfp --rows 5000 --seed 42 -o orders.parquet
ectype validate orders-cli.dfp orders.parquet  # exit 0|1
```

`validate` ends with `RESULT: PASSED` or `RESULT: FAILED` and exits 1 on failure, so an agent
can branch on the exit code.

A derived column that gives text or true/false needs its type stated when you call the engine
directly; without it, the column is a number. Use the list form of `derived` with a `dtype`
(the server infers these types for you):

```python
accounts = build_from_spec({
    "name": "accounts",
    "columns": [
        {"name": "plan", "type": "categorical",
         "probs": {"free": 0.6, "pro": 0.3, "enterprise": 0.1}},
        {"name": "seats", "type": "numeric", "dist": "negbinom", "mean": 4, "r": 2, "shift": 1},
    ],
    "derived": [
        {"column": "price", "dtype": "Int64",
         "expression": "lookup(plan, 'free', 0, 'pro', 29, 'enterprise', 299)"},
        {"column": "large", "expression": "seats >= 10", "dtype": "Boolean"},
        {"column": "tier", "expression": "step(seats, 'small', 5, 'medium', 20, 'large')",
         "dtype": "String"},
    ],
})
rows = ectype.Generator(accounts).generate(1_000, seed=0)
print(rows.schema)
```

```text
Schema({'plan': String, 'seats': Int64, 'price': Int64, 'large': Boolean, 'tier': String})
```

## What to ask for

A spec can state:

- **Column types:** numeric, categorical, boolean, datetime (dates or timestamps) and
  identifier (`int_sequence` or `uuid4`).
- **Distributions:** normal, lognormal, gamma, beta, uniform, poisson and negbinom, with
  `decimals` and an `Int64` dtype for whole numbers.
- **Empty cells:** a `missing` share per column.
- **Computed columns:** arithmetic, rounding, date parts, `date_diff_days`, `lookup` (a value
  per category) and `step` (a value per range).
- **Rules every row obeys:** comparisons, `and`, `or`, `not`, `implies` and `x in [...]`.
- **Correlations:** rank correlations between two columns, or `method: latent` for rare
  booleans and categories.
- **Reproducibility:** a seed, given when you generate.

## Where the limits are

What the engine does not model is listed once, in
[Known limitations](17-troubleshooting.md#known-limitations). The `ectype-mcp` package has
[its own guide for models](https://github.com/EctypeHQ/ectype-mcp/blob/main/docs/for-agents.md),
including the spec features its tools accept.

Next: [Versions and compatibility](20-versions-and-compatibility.md).
