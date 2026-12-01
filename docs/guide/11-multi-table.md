# Multi-table

Related tables (customers and their orders, accounts and their transactions) need more than one
fingerprint each: the number of children per parent, the link between parent attributes and
child values, and referential integrity all have to survive generation. This page covers the
relational schema, relationship inference, fitting, cross-table constraints, generation,
validation, the `.dfpr` file and the `relational` command.

Two related tables:

```python
import numpy as np
import polars as pl
import ectype

rng = np.random.default_rng(3)
n_customers = 1000
customers = pl.DataFrame({
    "customer_id": np.arange(1, n_customers + 1),
    "age": rng.integers(18, 80, n_customers),
    "segment": rng.choice(["retail", "business"], n_customers, p=[0.7, 0.3]),
    "signup_day": rng.integers(0, 365, n_customers),
})
# business customers place more orders, and nobody orders before signing up
n_orders = rng.poisson(3, n_customers) + 2 * (customers["segment"] == "business").to_numpy()
owner = np.repeat(customers["customer_id"].to_numpy(), n_orders)
signup = np.repeat(customers["signup_day"].to_numpy(), n_orders)
orders = pl.DataFrame({
    "order_id": np.arange(1, len(owner) + 1),
    "customer_id": owner,
    "amount": np.round(rng.gamma(2.0, 30.0, len(owner)), 2),
    "order_day": signup + rng.integers(0, 200, len(owner)),
})
print(customers.height, orders.height)
```

```text
1000 3593
```

## Describe the schema

A `RelationalSchema` names each table's primary key and the foreign-key relationships. Each
relationship is one parent to many children.

```python
schema = ectype.RelationalSchema(
    tables={"customers": "customer_id", "orders": "order_id"},
    relationships=[ectype.Relationship(parent="customers", parent_key="customer_id",
                                   child="orders", child_fk="customer_id")],
)
```

## Infer relationships

If you do not know the keys, `infer_relationships` suggests foreign keys: a child column whose
values are (almost) all contained in a parent's unique key column, preferably with a matching
name. Suggestions are not binding; review them and put the ones you accept in the schema.

```python
from ectype.relational import infer_relationships

for s in infer_relationships({"customers": customers, "orders": orders}):
    print(s.relationship, round(s.score, 3))
    print("  ", s.evidence)
```

```text
parent='customers' parent_key='customer_id' child='orders' child_fk='customer_id' 1.596
   ['100.00% of orders.customer_id values found in customers.customer_id', '96% of customers keys referenced', '100% of orders rows have a non-null customer_id', 'name rule: same_name']
```

`min_inclusion` (default 0.99) sets how many child values must match, `require_name_match`
(default `True`) whether the column names must correspond, and `primary_keys` pins the key of
each table.

## Fit a relational fingerprint

`RelationalProfiler` fits one ordinary fingerprint per table, plus a relational section:

- **Child counts conditioned on the parent.** Each parent row gets a helper column with its
  number of children, so the parent's copula carries "business customers have more orders".
- **Child values conditioned on the parent.** The `k_parent_features` (default 3) parent columns
  most associated with the child are joined onto the child rows and fitted with them.
- **Relational targets.** Child-count quantiles and parent-child associations, stored under the
  disclosure policy.

A [pseudonymised column](04-profiling.md#personal-looking-columns) is modeled inside its own
table. It is not among the parent columns joined onto child rows, and child counts are not
stratified by it, since both would carry its labels from one table into another.

A column of a table that looks like a key to a record *outside* the fit (a parcel number on
order lines, say) gets the role `reference` as in a single-table fit: fresh keys, with the
repeat structure of the source ([Reference keys](04-profiling.md#reference-keys)). The keys
you declare in the schema are not affected: a primary key is regenerated as an identifier and
a foreign key points to the generated parent rows.

### Cross-table constraints

A `CrossTableConstraint` is a hard rule over a child row joined with its parent row. Refer to
parent columns as `parent.<column>`. It is enforced by rejection per child row.

```python
rfp = ectype.RelationalProfiler(
    schema,
    policy="standard",
    seed=0,
    cross_constraints=[{"id": "after_signup", "child": "orders",
                        "expression": "order_day >= parent.signup_day"}],
).fit({"customers": customers, "orders": orders})
rfp.save("shop.dfpr")
```

| Option | Default | Meaning |
| --- | --- | --- |
| `schema` | | A `RelationalSchema`, or a dict in the same shape. |
| `policy` | `"standard"` | Disclosure policy for every table and for the relational targets. |
| `seed` | 0 | Fit seed; per-table seeds are derived from it. |
| `per_table_kwargs` | `None` | Extra `Profiler` options per table, e.g. `{"orders": {"constraints": ["amount > 0"]}}`. A table without a parent gets the profiler's default joint model (the chain copula); a child table gets `joint="gaussian_copula"` unless you name another here, because its rows are drawn from the Gaussian conditional given the parent's values. |
| `k_parent_features` | 3 | Parent columns joined onto child rows. |
| `cross_constraints` | `None` | `CrossTableConstraint` objects or dicts. |
| `stratify_counts` | `True` | Store per-category child-count quantiles, so category-to-count relations are not attenuated. |

## Generate related tables

Parents come first. Every generated parent row gets as many children as its generated count, and
each child is drawn conditionally on its parent. Primary keys are fresh; each foreign key is the
key of the synthetic parent the child was generated for, so referential integrity holds by
construction.

```python
tables = ectype.RelationalGenerator(rfp).generate(n_root=2000, seed=42)
print({name: df.shape for name, df in tables.items()})

joined = tables["orders"].join(tables["customers"], on="customer_id")
print((joined["order_day"] >= joined["signup_day"]).all())
```

```text
{'customers': (2000, 4), 'orders': (7157, 4)}
True
```

`n_root` is the row count of each root table (an int for all roots, or a dict per table); the
default is the source sizes. Child sizes follow from the generated counts. Output is
deterministic for a fingerprint, `n_root` and seed (on one platform with the same versions and
thread count).

## Validate

`validate_relational` checks the relational structure and runs the ordinary validator on every
table:

| Section | What it checks |
| --- | --- |
| Referential integrity | Every foreign key resolves to a parent key (must be 100%); null foreign keys; duplicate primary keys. |
| Child-count distribution | Wasserstein distance between synthetic children-per-parent and the stored count quantiles. |
| Parent-child associations | Spearman (numeric parent column) or correlation ratio (categorical parent column) between parent attributes and child aggregates, against stored values. |
| Cross-table constraints | Violations on child rows joined with their parents. |
| Per-table reports | `ectype.validate` for each table. |

```python
rep = ectype.validate_relational(rfp, tables)
print(rep.summary())
print(rep.relational_passed, rep.passed)
```

```text
Relational validation PASSED  (relational ok, tables ok)
Referential integrity: 100.00%
  [ok] customers.customer_id->orders.customer_id: 100.00% (0 orphans, 0 null FKs)
Child-count distribution (W1 / max(mean, 1)):
  [ok] customers.customer_id->orders.customer_id: 0.000 (tol 0.15); mean 3.58 vs 3.59
Parent-child associations: 9/9 within tolerance
  [ok] customers.customer_id->orders.customer_id spearman(age, count): 0.033 vs -0.025
  [ok] customers.customer_id->orders.customer_id spearman(age, mean:order_day): -0.025 vs 0.029
  [ok] customers.customer_id->orders.customer_id spearman(signup_day, mean:amount): -0.034 vs 0.014
  [ok] customers.customer_id->orders.customer_id spearman(age, mean:amount): -0.017 vs 0.029
  [ok] customers.customer_id->orders.customer_id eta(segment, mean:order_day): 0.001 vs 0.021
  [ok] customers.customer_id->orders.customer_id spearman(signup_day, count): 0.028 vs 0.009
  [ok] customers.customer_id->orders.customer_id spearman(signup_day, mean:order_day): 0.958 vs 0.947
  [ok] customers.customer_id->orders.customer_id eta(segment, mean:amount): 0.023 vs 0.027
  [ok] cross after_signup (orders): 0 violations
Table customers: PASSED
Table orders: PASSED
True True
```

Read it section by section. Every foreign key resolves, the children-per-parent distribution
matches (a mean of 3.58 orders per customer against 3.59 in the source), customers who sign up
later still order later (`spearman(signup_day, mean:order_day)` 0.958 against 0.947), the
cross-table rule has no violations, and both tables pass their own validation. The summary
lists eight of the nine associations; `rep.to_dict()` has all of them, and
`rep.tables["orders"].summary()` shows each table's report.

`relational_passed` covers the relational sections only; `passed` also requires every per-table
report to pass.

## The `.dfpr` file

A `.dfpr` is a deterministic zip of one complete `.dfp` per table (`tables/<name>.dfp`), a
`relational.json` section and a checksum list. Loading fails closed like a `.dfp`: path safety,
an allow-list of members, checksums, the section schema, and each inner fingerprint's own
checks; the content hash of every table must match the one committed in `relational.json`.

```python
from ectype.relational import load_relational

again = load_relational("shop.dfpr")
print(sorted(again.fingerprints), again.schema.tables)
```

```text
['customers', 'orders'] {'customers': 'customer_id', 'orders': 'order_id'}
```

## The `relational` command

The CLI takes the schema as JSON and each table as `NAME=PATH`:

```python
import json

with open("schema.json", "w") as f:
    json.dump(schema.model_dump(), f)
customers.write_parquet("customers.parquet")
orders.write_parquet("orders.parquet")
```

```bash
ectype relational profile --schema schema.json --table customers=customers.parquet --table orders=orders.parquet -o shop-cli.dfpr
ectype relational generate shop-cli.dfpr --rows 2000 -o synthetic-shop --seed 42
ectype relational validate shop-cli.dfpr --table customers=synthetic-shop/customers.parquet --table orders=synthetic-shop/orders.parquet --json relational.json  # exit 0|1
```

```text
wrote shop-cli.dfpr
wrote 2000 rows to …/synthetic-shop/customers.parquet
wrote 7157 rows to …/synthetic-shop/orders.parquet
Relational validation PASSED  (relational ok, tables ok)
…
```

`relational generate` writes one file per table into the output directory (`--format parquet`,
`csv` or `arrow`). `relational validate` exits 0 when the relational sections pass and 1
otherwise. Cross-table constraints are available in Python only.

Next: [Privacy](12-privacy.md).
