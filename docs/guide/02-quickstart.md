# Quickstart

This walkthrough takes about five minutes. You fit a fingerprint to a small table, save it,
generate new rows from it, validate those rows and compare two fingerprints for drift. You do
it once in Python and once with the command line.

Every example runs as written. The data is built inline, so nothing is downloaded.

## Make a small dataset

The table has 1,000 customers: an identifier, an age and an income, a segment, a quantity and
a unit price, two dates and a total that is computed from other columns.

```python
import numpy as np
import polars as pl
import ectype

def make_customers(seed: int = 7, n: int = 1000) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 80, n)
    return pl.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "age": age,
        "income": np.round(np.exp(10.3 + 0.01 * (age - 45) + rng.normal(0, 0.5, n)), 2),
        "segment": rng.choice(["retail", "business", "premium"], n, p=[0.6, 0.3, 0.1]),
        "quantity": rng.poisson(3, n) + 1,
        "unit_price": np.round(rng.gamma(4.0, 6.0, n), 2),
        "signup_days": rng.integers(0, 1460, n),
        "gap_days": rng.integers(0, 400, n),
    }).select(
        "customer_id", "age", "income", "segment", "quantity", "unit_price",
        signup_date=pl.date(2020, 1, 1) + pl.duration(days="signup_days"),
        last_order_date=pl.date(2020, 1, 1)
        + pl.duration(days=pl.col("signup_days") + pl.col("gap_days")),
    ).with_columns(total=pl.col("quantity") * pl.col("unit_price"))

df = make_customers()
print(df.head(3))
```

```text
shape: (3, 9)
┌─────────────┬─────┬──────────┬─────────┬───┬────────────┬─────────────┬─────────────────┬───────┐
│ customer_id ┆ age ┆ income   ┆ segment ┆ … ┆ unit_price ┆ signup_date ┆ last_order_date ┆ total │
│ ---         ┆ --- ┆ ---      ┆ ---     ┆   ┆ ---        ┆ ---         ┆ ---             ┆ ---   │
│ i64         ┆ i64 ┆ f64      ┆ str     ┆   ┆ f64        ┆ date        ┆ date            ┆ f64   │
╞═════════════╪═════╪══════════╪═════════╪═══╪════════════╪═════════════╪═════════════════╪═══════╡
│ 1           ┆ 76  ┆ 58893.21 ┆ retail  ┆ … ┆ 16.81      ┆ 2020-09-05  ┆ 2021-04-22      ┆ 84.05 │
│ 2           ┆ 56  ┆ 50020.55 ┆ retail  ┆ … ┆ 20.63      ┆ 2021-03-28  ┆ 2022-01-02      ┆ 82.52 │
│ 3           ┆ 60  ┆ 21361.43 ┆ retail  ┆ … ┆ 27.65      ┆ 2020-07-19  ┆ 2021-07-23      ┆ 110.6 │
└─────────────┴─────┴──────────┴─────────┴───┴────────────┴─────────────┴─────────────────┴───────┘
```

## Fit, save and generate (Python)

`Profiler.fit` learns the fingerprint. You state what you know about the data up front: a hard
rule that must hold in every generated row, and a column that is computed rather than modeled.

```python
fp = ectype.Profiler(
    policy="standard",                              # disclosure policy (standard is the default)
    constraints=["signup_date <= last_order_date"],  # hard rule, enforced at generation
    derived={"total": "quantity * unit_price"},     # computed from other columns
    name="customers",
).fit(df)

fp.save("customers.dfp")
```

The profiler also infers rules that held in the sample. They are only suggestions until you
confirm them (see [Profiling](04-profiling.md#suggested-constraints)):

```python
aliases = fp.constraint_aliases()      # readable names of the stored ids
for s in fp.suggested_constraints:
    print(aliases[s.id], s.family, s.confidence_label, s.expression)
```

```text
total_eq_quantity_times_unit_price identity high abs(total - quantity * unit_price) <= 0.01
unit_price_le_total ordering high unit_price <= total
customer_id_unique unique high true
quantity_ge_1 bound high quantity >= 1
signup_date_lt_last_order_date ordering medium signup_date < last_order_date
```

Generation needs only the `.dfp` file, not the source data. You get exactly the number of rows
you ask for, and the same seed gives the same rows on one platform with the same versions and
thread count (see [Concepts](03-concepts.md#the-reproducibility-contract)).

```python
gen = ectype.Generator.from_fingerprint("customers.dfp")
synthetic = gen.generate(5_000, seed=42)

assert synthetic.height == 5_000
assert synthetic.equals(gen.generate(5_000, seed=42))
assert (synthetic["signup_date"] <= synthetic["last_order_date"]).all()
```

## Validate (Python)

`validate` checks the synthetic rows against the fingerprint. Calibration and sealed targets are
reported in separate sections, and only the sealed section counts as evidence of fidelity (see
[Concepts](03-concepts.md#sealed-and-calibration-targets)).

```python
report = ectype.validate(fp, synthetic)
print(report.summary())
report.to_html("report.html")
```

```text
Validation PASSED  fingerprint 19f9bc3d9701  policy=standard  rows=5000
  structural   5/5 checks ok (columns, types, identifiers, row count)
  constraints  1/1 hard constraints hold on every row
  calibration  44/46 statistics within tolerance (95.7%); used in tuning, so not part of the result
  sealed       39/40 statistics within tolerance (97.5%); never used in tuning: these decide the result
               0 fail beyond sampling noise (sensitivity standard: false-discovery rate 0.05)
  calibration minus sealed: -1.8 points (a large positive gap means fitted to the tuning targets, not the data)
  furthest outside tolerance:
    calibration  bivariate.spearman:income|unit_price  distance 0.08688, tolerance 0.06108
    calibration  bivariate.spearman:age|unit_price  distance 0.08874, tolerance 0.07828
    sealed       bivariate.kendall:income|unit_price  distance 0.05335, tolerance 0.05
```

If you still have real rows that the profiler never saw, pass them as `holdout=` for an
independent check. [Validating](06-validating.md) explains every section.

## Read the profile report (Python)

The fingerprint also describes the table. `ectype.report` turns it into one HTML page: each
column's distribution, how columns move together, the structure the engine found, and what
the policy did. Open `customers-profile.html` in any browser.

```python
ectype.report(fp).to_html("customers-profile.html")
```

[Profile report](18-profile-report.md) shows what each section of the page says.

## Compare two fingerprints (Python)

`compare` measures drift between two fingerprints without generating anything. Here the second
snapshot has incomes 30% higher.

```python
later = make_customers(seed=8).with_columns(pl.col("income") * 1.3)
fp_later = ectype.fit(later, derived={"total": "quantity * unit_price"}, name="customers")

drift = ectype.compare(fp, fp_later)
print(drift.summary())
```

```text
Drift DETECTED  19f9bc3d9701 -> 324a96f8f085
  4 of 86 statistics moved beyond sampling noise (sensitivity standard: false-discovery rate 0.05)
  columns that moved most (score: how far beyond sampling noise, summed):
    income               score 7.8, 4 statistics moved
```

The report names `income`, and nothing else: the second snapshot is a different random sample
(seed 8), and the other columns' sampling differences stay within tolerance.
[Drift](07-drift.md) shows how to read the rest.

## The same loop on the command line

The CLI reads Parquet, CSV and Arrow files. Write the table to disk first:

```python
df.write_parquet("customers.parquet")
later.write_parquet("customers-later.parquet")
```

Then fit, inspect, report, generate, validate and compare:

```bash
ectype profile customers.parquet -o customers.dfp --policy standard --constraint "signup_date <= last_order_date" --derived "total=quantity * unit_price"
ectype inspect customers.dfp
ectype report customers.dfp
ectype generate customers.dfp --rows 5000 --seed 42 -o synthetic.parquet
ectype validate customers.dfp synthetic.parquet --html report.html  # exit 0|1
ectype profile customers-later.parquet -o customers-later.dfp --derived "total=quantity * unit_price"
ectype compare customers.dfp customers-later.dfp
```

`profile` prints a short summary, says which joint model it fitted and why, and points you at
the suggested constraints. The fingerprint is named `dataset` unless you pass `--name`: the
file's name is not stored, because it can name a client or a project and a fingerprint is
meant to be shared.

```text
wrote customers.dfp
  name: dataset (give the fingerprint a name with --name customers)
  1000 rows x 9 columns, policy=standard, targets=46 calibration + 40 sealed
  joint model: chain_copula (effort="balanced", the default)
  5 suggested constraints (review with: ectype constraints customers.dfp --list)
  warning: small table (1000 rows): stored quantiles are coarse by policy
```

`validate` ends with `RESULT: PASSED` or `RESULT: FAILED` and exits 1 on failure, so you can
use it in scripts. `compare` exits 1 on drift only when you add `--fail-on-drift`:

```bash
ectype compare customers.dfp customers-later.dfp --fail-on-drift  # exit 1
```

## Next steps

- [Concepts](03-concepts.md): what is inside a fingerprint and what the policy guarantees.
- [Profiling](04-profiling.md): overrides, constraints and joint models.
- [Generating](05-generating.md): large outputs, streaming and parallel generation.
- [Profile report](18-profile-report.md): the one-page description of a table.
