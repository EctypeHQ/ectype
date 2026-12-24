# Profiling

Profiling turns a source table into a fingerprint. This page covers the `Profiler` options,
how to correct what the profiler infers, how to declare derived columns and constraints, how to
choose a joint model, and how to read the fit diagnostics.

The examples share one table:

```python
import numpy as np
import polars as pl
import ectype

rng = np.random.default_rng(11)
n = 1000
qty = rng.poisson(2, n) + 1
price = np.round(rng.gamma(3.0, 8.0, n), 2)
orders = pl.DataFrame({
    "order_id": [f"ORD-{i:06d}" for i in range(n)],
    "store": rng.choice([101, 102, 103, 104], n),            # numeric codes, really a category
    "channel": rng.choice(["web", "store", "phone"], n, p=[0.6, 0.3, 0.1]),
    "quantity": qty,
    "unit_price": price,
    "discount": np.round(rng.uniform(0, 0.3, n), 2),
    "revenue": np.round(qty * price, 2),
    "comment": rng.choice(["fast delivery please", "gift wrap", None], n),
})
```

## Profiler options

`ectype.Profiler(...).fit(data)` and the shortcut `ectype.fit(data, **options)` take the same options.
`data` can be a Polars or pandas DataFrame, an Arrow table or a file path.

| Option | Default | What it does |
| --- | --- | --- |
| `policy` | `"standard"` | The disclosure level: `"research"`, `"standard"`, `"entity"` (counts a known entity) or `"strict"`, or a `DisclosurePolicySpec`; you choose the trade. See [Concepts](03-concepts.md#disclosure-policies). |
| `sealed_fraction` | `0.3` | Share of pairwise column groups sealed away from calibration. |
| `seed` | `0` | Fit seed: holdout splits for model selection, the target partition, randomized encodings. |
| `overrides` | `None` | Per-column structural corrections, `{"col": {"logical_type": ..., "role": ...}}`. |
| `constraints` | `None` | Hard constraints: expression strings, dicts or `ConstraintSpec` objects. |
| `derived` | `None` | Columns computed from others, `{"col": "expression"}`. They are not modeled. |
| `joint` | `None`: the chain copula | Joint model by name: `"chain_copula"`, `"gaussian_copula"`, `"forest_copula"`, `"gaussian_mixture_copula"`, `"vine_copula"`, `"independent"` or `"auto"`. Left at `None`, `effort` chooses, and fits the chain copula unless you ask for `"fast"`. See [Joint models](#joint-models). |
| `effort` | `"balanced"` | How much fitting time to spend, when you would rather not name a model: `"fast"`, `"balanced"` or `"best"`. An explicit `joint` wins. See [Joint models](#joint-models). |
| `joint_options` | `None` | Options of the joint model's fit, e.g. `{"work_budget": None}` to fit a very wide table with the chain copula in full. See [Wide and tall tables](#wide-and-tall-tables). |
| `name` | `"dataset"` | Dataset name recorded in the manifest, shown by `ectype inspect` and in reports. The default is `"dataset"` also when the table is given as a file path: a file name can carry a client or project name, so it is stored only when you pass it. `ectype.fit` takes it too; `ectype profile` takes `--name` and, without it, prints the file's name as a suggestion. |
| `row_limit` | `"default"`: by `effort` | The most rows the statistics are learned from: 200,000 for `"fast"`, 500,000 for `"balanced"`, every row for `"best"`; `None` uses every row. See [Large tables](#large-tables). |
| `progress` | `None` | A callable that receives each step of the fit and the expected fit time (`ectype.budget.FitProgress`). See [Large tables](#large-tables). |
| `quality` | `"auto"` | `"auto"` analyses the data quality of the table while it is fitted (six pillars scored from 0 to 100, shown at the fit and stored in the fingerprint under `research`); `"off"` skips it. See [Data quality](21-data-quality.md). |
| `privacy_unit` | `None` | The column(s) whose distinct values are the entities to protect (`"customer_id"`, `["customer_id", "store_id"]`). Counted at the levels `entity` and `strict` (with the reference keys and a confirmed panel's entity; `strict` also a suggested entity), where a stored category, value, interval, bound, cell or tree leaf stands for that many distinct entities, not rows; naming a column at `research` or `standard` is an error. See [Privacy units](12-privacy.md#privacy-units-counting-entities-not-rows). |
| `max_pairs` | `200` | Cap on the number of column pairs that get bivariate targets. |
| `suggest_constraints` | `True` | Infer candidate constraints (never binding until confirmed). |
| `temporal` | `None` | `"auto"`, `{"time_col": ..., "entity_col": ..., "value_cols": [...]}` or a suggestion from `fp.temporal_suggestions`. See [Time series](10-time-series.md). |
| `suggest_temporal` | `True` | With `temporal` unset, look for a panel, per-entity events or a series and record it as a suggestion (never applied until confirmed). See [Suggested panels](10-time-series.md#suggested-panels). |
| `structure` | `"auto"` | Model orderings and identities directly, make totals and their parts add up, compute columns that are a function of another, keep the weekly pattern of dates and the time of day of timestamps, and keep the attributes of a repeated entity together: `"auto"`, `"confirmed"` or `"off"`. See [Structural relationships](#structural-relationships). |
| `entities` | `None` | Entity groups you declare, `{"key_col": ["attribute_col", ...]}`. See [Entity groups](#entity-groups). |
| `coordinates` | `"auto"` | With `structure="auto"`, find a latitude and longitude pair by name and model it as one place (`"auto"`), declare pairs yourself, `[("lat", "lon")]` (projected coordinates too), or model them as separate columns (`"off"`). See [Coordinates](#coordinates). |
| `rare_stand_ins` | `"expand"` | Rows of a pseudonymised column whose value is below the support minimum: fresh stand-ins whose sizes are not learned from the rare values (`"expand"`), or `"__other__"` as in 0.1.0 (`"pool"`). See [Personal-looking columns](#personal-looking-columns). |
| `email_domains` | `"replace"` | Domains of an identifier column of e-mail addresses: `"replace"` writes every address at one reserved example domain and stores nothing about the source's domains; `"providers"` keeps public mail providers held by `min_category_support` addresses, with their shares. See [Identifier formats](#identifier-formats). |
| `copies` | `"auto"` | With `structure="auto"`, look for copies and near-copies of a column (`"auto"`) or not (`"off"`). See [Copies and near-copies](#copies-and-near-copies). |

## What the profiler infers

Fit with defaults and look at the result:

```python
fp = ectype.fit(orders, name="orders")
for c in fp.manifest.columns:
    print(f"{c.name:<11} {c.logical_type.value:<11} {c.role.value:<10} {c.confidence:.2f}")
```

```text
order_id    string      identifier 1.00
store       discrete    feature    0.70
channel     categorical feature    1.00
quantity    discrete    feature    0.70
unit_price  continuous  feature    1.00
discount    continuous  feature    1.00
revenue     continuous  feature    1.00
comment     categorical feature    1.00
```

Each column gets a logical type, a role and a confidence for the inference:

- **Logical types:** `continuous`, `discrete`, `boolean`, `categorical`, `datetime`, `string`,
  `text`.
- **Roles:** `feature` (modeled), `identifier` (regenerated in the format of its values,
  never copied, see [Identifier formats](#identifier-formats)), `pseudonym`
  (modeled as a categorical whose labels are replaced by stand-in tokens, see
  [Personal-looking columns](#personal-looking-columns)), `reference` (a repeating key:
  modeled by how many rows share it and generated as fresh keys, see
  [Reference keys](#reference-keys)), `constant`, `derived` (computed) and `excluded` (left
  out of the output).

Under `standard` and `strict`, a few filled cells do not shape a column. The policy's minimum is
10 rows under `standard` and 20 under `strict`. A column with empty cells and fewer filled cells
than the minimum is empty in the fingerprint and in the generated rows. So is a column whose one
value fewer rows than the minimum hold, and, under a row limit, a column with fewer filled cells
than the minimum among the rows the fit reads. A few numbers beside one missing-value text
(`"-"`, `"n/a"`, `""` and the like) are fitted as that text. The fit names such columns in a
warning. A full column of different values in a table of fewer rows than the minimum is still
fitted from a rounded summary of its rows. `research` keeps every value.

The profiler got one thing wrong here: `store` holds numeric codes that are really labels.
`revenue` keeps the role `feature`, but it is not modeled on its own: the profiler found that it
is the product of two other columns and computes it from them (see
[Structural relationships](#structural-relationships)).

### Values a column takes as they are written

A few kinds of column hold values whose form matters as much as their distribution. The
profiler recognises them from the data, and each column's notes say what was found
([ADR-0022](../adr/0022-single-column-realism.md)):

- **Times shared by many rows.** A timestamp or date that takes a few values, each on many rows
  (the time a batch of records was exported or loaded), is generated as that set of times,
  with their shares. It applies when the times held by at least `min_category_support` rows
  (and at least 5) cover 98% of the rows, and there are no more of them than the policy's
  quantile grid would store (101 under `standard`). A time is stored exactly only under that
  rule, the rule for a category label; the few rows on rarer times take the nearest kept one.
- **Dates with spikes.** A date column (or a timestamp whose every value is at midnight) with
  days that hold far more rows than the days around them (a closing date, the end of a year)
  keeps those days and their shares, with the same rule for what is stored. The other rows
  follow the quantile model. The spikes must hold at least 5% of the rows.
- **Dates written as whole numbers.** A whole-number column in which every value is a valid
  date written as `YYYYMMDD` (`20240131`), with at least 30 distinct values over two months
  or more, is modeled as a date and written back as such numbers, so every generated value
  is a valid date. In expressions (derived columns, constraints) the column is a date:
  `year(opened) >= 2020`, not `opened >= 20200101`.
- **Numbers kept as text.** A text column of numbers keeps the form its values share: the
  width and alignment of a fixed-width file, the number of decimals written in each decade
  (`4.0` for a rate beside `123456` for a count), and the token written for a missing value
  (`-`, `N/A`).

A fitted family is also checked against the data for a point mass of its own: a normal
fitted to a positive amount near zero would put the mass it has below zero on zero, a
value no source row holds. Such a family is not used, and the column's notes say so.

To keep a column out of these rules, override its logical type (`overrides={"opened":
{"logical_type": "discrete"}}` keeps `YYYYMMDD` numbers as plain integers).

## Structural overrides

Overrides correct the logical type, the role or both. Use them for numeric codes that are
categories, free text you want to drop, or a column that only looks like an identifier.

```python
fp = ectype.fit(
    orders,
    name="orders",
    overrides={
        "store": {"logical_type": "categorical"},
        "comment": {"role": "excluded"},
    },
)
print(fp.manifest.model.marginals["store"].kind)
print(fp.diagnostics["excluded_columns"])
```

```text
categorical
{'comment': []}
```

On the command line, `--override COL=TYPE[:ROLE]` does the same and can be repeated:

```python
orders.write_parquet("orders.parquet")
```

```bash
ectype profile orders.parquet -o orders.dfp --override store=categorical --override comment=:excluded
```

```text
wrote orders.dfp
  name: dataset (give the fingerprint a name with --name orders)
  1000 rows x 8 columns, policy=standard, targets=29 calibration + 26 sealed
  joint model: chain_copula (effort="balanced", the default)
  3 suggested constraints (review with: ectype constraints orders.dfp --list)
  warning: small table (1000 rows): stored quantiles are coarse by policy
```

`comment=:excluded` sets only the role; `store=categorical` sets only the type.

## Identifier formats

An identifier is never copied: every value is regenerated. A text identifier keeps the format
its values share, so the output looks like the source:

```python
rng3 = np.random.default_rng(5)
providers = ["gmail.com", "yahoo.com", "outlook.com"]
syllables = ["ka", "lo", "mi", "ne", "ru", "sa", "to", "vi"]
addresses = []
for i in range(2000):
    local = "".join(rng3.choice(syllables, 2)) + "." + "".join(rng3.choice(syllables, 3))
    domain = providers[i % 3] if i % 4 else f"firm{i % 40}.example.org"
    addresses.append(f"{local}{i}@{domain}")
accounts = pl.DataFrame({
    "account_id": [f"CUST-{i:06d}" for i in range(100, 2100)],
    "email": addresses,
    "balance": np.round(rng3.gamma(2.0, 300.0, 2000), 2),
})
fp_accounts = ectype.fit(accounts, name="accounts")
for col in ("account_id", "email"):
    print(fp_accounts.manifest.column(col).notes[-1])
out_accounts = ectype.Generator(fp_accounts).generate(4, seed=1)
print(out_accounts.select("account_id", "email").rows())
```

```text
identifier generated in 1 format(s) learned from its values: 'CUST-' then 6 digits (a sequence from 'CUST-002100', above every source value); no generated value equals a source value
e-mail addresses generated in 4 local-part form(s) learned from their run lengths (lower case; letters are pronounceable syllables, never a source local part); every domain replaced by example.com (email_domains='replace': nothing about the source's domains is stored)
[('CUST-002100', 'buto.pizite14@example.com'), ('CUST-002101', 'bebu.saniri332@example.com'), ('CUST-002102', 'tibu.kurusu329@example.com'), ('CUST-002103', 'fami.jelumi5662@example.com')]
```

**What is learned.** Values are grouped by their skeleton (letters and digits replaced by a
placeholder, punctuation kept). A group is a *format* when at least `min_category_support`
distinct values (10 under `standard`, 20 under `strict`) and 5% of the values have it. Inside a
format, a run of letters or digits is kept as written only when every value of the format has
it: `CUST-` and the year of `INV-2023-00012` are kept, a prefix shared by a handful of values
is not stored at all. Every other position keeps its class: a digit, an upper- or lower-case
letter, a hex digit.

**What is generated.** Keys that count up continue above the largest source key, rounded up to
two significant digits; random keys are drawn from a permutation of the format's space whose
key is checked at fit time, so that no source value can come out. Either way no generated
identifier equals a source value.

**E-mail addresses** that are identifiers (one per row) are generated as e-mail addresses: the
local part keeps its form (letter runs, digit runs and punctuation, with their lengths) and its
case, with pronounceable letters that never spell a source local part. By default every
address is at `example.com`, a name reserved for examples, and nothing about the source's
domains is stored, as in 0.1.0.

`email_domains="providers"` (CLI `--email-domains providers`) keeps the domains that are public
mail providers (`gmail.com`, `outlook.com` and the like) held by `min_category_support`
addresses, with their shares. Every other domain says where someone works or lives and is
replaced by a stand-in under `example.com`; here the 25% of addresses at `firm*.example.org`
come out at stand-in domains. The fingerprint then stores which public providers the source
uses and how often:

```python
fp_providers = ectype.fit(accounts, name="accounts", email_domains="providers")
print(fp_providers.manifest.column("email").notes[-1])
print(ectype.Generator(fp_providers).generate(4, seed=1)["email"].to_list())
```

```text
e-mail addresses generated in 4 local-part form(s) learned from their run lengths (lower case; letters are pronounceable syllables, never a source local part); domains kept: gmail.com, outlook.com, yahoo.com (public mail providers held by at least 10 addresses); 25.0% of the addresses had another domain, replaced by stand-in domains under example.com
['buto.pizite14@gmail.com', 'bebu.saniri332@tefisu.example.com', 'tibu.kurusu329@tefisu.example.com', 'fami.jelumi5662@yahoo.com']
```

## Personal-looking columns

Names, phone numbers, e-mail addresses and postal addresses are a special case. Their values
repeat (one contractor files many permits), so the column is worth modeling as a category: how
many distinct parties there are, how unevenly the rows are spread over them, how they relate to
the other columns. The labels themselves are personal data, and a name that occurs ten times is
still a name.

Such a column gets the role `pseudonym`. It is modeled exactly like a categorical, but every
value is replaced by a stand-in token before anything is fitted. The fingerprint holds no real
value of the column, and neither does the output.

```python
rng2 = np.random.default_rng(7)
k = 120
w = 1.0 / np.arange(1, k + 1)
who = rng2.choice(k, 3000, p=w / w.sum())
visits = pl.DataFrame({
    "customer_name": [f"Customer {i:03d} Example" for i in who],
    "phone": [f"(555) 01{i % 10}-{1000 + i}" for i in who],
    "plan_name": np.where(who % 3 == 0, "premium", "basic"),
    "spend": np.round(rng2.gamma(2.0, 20.0 + who % 7), 2),
})
fp_visits = ectype.fit(visits, name="visits")
for c in fp_visits.manifest.columns:
    print(f"{c.name:<14} {c.logical_type.value:<11} {c.role.value}")
for note in fp_visits.manifest.column("phone").notes:
    print(note)
print(ectype.Generator(fp_visits).generate(4, seed=1))
```

```text
customer_name  categorical pseudonym
phone          categorical pseudonym
plan_name      categorical feature
spend          continuous  feature
looks like personal data (phone number: values look like formatted phone numbers); role 'pseudonym' by default under the standard policy (override role to 'feature' to keep the real values)
pseudonymised: every value replaced by stand-in codes that keep the column's common shape(s) '(999) 999-9999' with random digits and letters; no source value of this column is stored or generated
values held by fewer than 10 rows (10.8% of the filled rows) are pooled by the model and generated as 180 fresh stand-ins of this column's style, with sizes of 1 to 9 rows drawn from a fixed law (not learned from the rare values); rare_stand_ins='pool' generates them as '__other__'
attribute of 'customer_name' (detected entity group): a generated row whose key has an entry takes this column from the key
shape: (4, 4)
┌────────────────────────┬────────────────┬───────────┬───────┐
│ customer_name          ┆ phone          ┆ plan_name ┆ spend │
│ ---                    ┆ ---            ┆ ---       ┆ ---   │
│ str                    ┆ str            ┆ str       ┆ f64   │
╞════════════════════════╪════════════════╪═══════════╪═══════╡
│ customer_name_m8n5_029 ┆ (432) 241-1746 ┆ basic     ┆ 80.21 │
│ customer_name_m8n5_037 ┆ (188) 290-2185 ┆ premium   ┆ 39.94 │
│ customer_name_m8n5_046 ┆ (028) 419-8718 ┆ basic     ┆ 35.05 │
│ customer_name_m8n5_044 ┆ (916) 685-6705 ┆ premium   ┆ 29.19 │
└────────────────────────┴────────────────┴───────────┴───────┘
```

The last note is there because each customer has one phone number: the profiler found that
the two columns form an [entity group](#entity-groups), so a generated customer keeps one phone
token on every row.

**Tokens.** The same real value always becomes the same token within one fingerprint, so the
level structure survives. Tokens are handed out in random order and are never a value of the
source column; they are not computed from the value they replace, so they cannot be reversed,
and no map from real values to tokens is kept anywhere.

| Values | Token | Example |
| --- | --- | --- |
| Names, addresses, other text | `<column>_<tag>_<number>` | `customer_name_m8n5_037` |
| E-mail addresses | `<column>_<tag>_<number>@example.com` | `email_k2xw_0042@example.com` |
| Code-like values (digits and punctuation: phone and licence numbers); integer columns | Random digits and letters in one of the column's common shapes | `(687) 655-5130` |

The four-character tag differs in every fingerprint and column: tokens of two fingerprints (or
of a refit with another seed) are unrelated, and the tag keeps anyone from joining on them.
Shape-preserving codes are random, so one can coincide with somebody's real number; it is only
guaranteed not to be a value of the source column. Empty cells stay empty.

**Rare values.** A value held by fewer than `min_category_support` rows is pooled by the model,
as for any categorical, and each pooled row is then written as a fresh stand-in of the
column's style, with 1 to `min_category_support - 1` rows each. How many stand-ins there are
follows from the pooled share and the policy alone, their sizes follow a fixed law, and no
stand-in is tied to a rare value: nothing about the rare values is learned beyond how many
rows they hold together, which the pooled share already showed. When the column is the key of
an entity group, a rare customer's stand-in keeps one phone stand-in on every row. The
column's notes say how many stand-ins the pooled rows are spread over.
`Profiler(rare_stand_ins="pool")` (CLI `--rare-stand-ins pool`) writes the pooled rows as
`__other__` instead, as 0.1.0 did.

**What is detected.** The profiler looks at column names and value formats; it never looks
values up.

- *By values, whatever the name:* e-mail addresses, formatted phone numbers, and the
  `999-99-9999` shape.
- *By name, confirmed by the values:* `email`; `phone`, `mobile`, `fax`, `ssn`, `passport`,
  `license` (values must contain digits); `dob` / `birth_date`; `name` together with a word for
  a person (`first_name`, `owner_name`, `applicant_name`, `contact_name`, ...).
- *By name alone, only with more than 20 distinct values:* `name`, `company_name` and the like,
  `address`, `street`, and a party named by its role (`owner`, `applicant`, `contact`,
  `contractor`, `customer`, ...).

Names are split into words, and only whole words count. A column that describes a property is
not caught: `filename`, `product_name`, `address_zip`, `address_state`, `owner_type`,
`license_status`, `contact_method`, `phone_type`, `patient_diagnosis`. Above, `plan_name` stays
a feature. The detector is deliberately narrow, so check the roles of a new table: a column of
names called `col_17` is not caught.

**What happens by default.** Under `strict` and `standard` (and custom policies), a detected
column never keeps its real values:

| The column would otherwise be | It becomes |
| --- | --- |
| a categorical | a `pseudonym` |
| excluded as text because it has too many distinct values, or modeled as numbers | a `pseudonym` when at least 10% of its filled rows hold a value seen often enough to be kept (10 times under `standard`); otherwise excluded |
| an identifier | an identifier, as before (regenerated, never copied) |

The decision does not depend on the size of the table: a column of contractor names is a
pseudonym on a 300,000-row sample and on the full 2.4 million rows, where an ordinary text
column would be excluded on the first and become a categorical on the second. Under `research`
real labels are kept, and the column's notes say that it looks personal. Every decision is
recorded in `fp.manifest.column(name).notes`, and `ectype profile` lists the pseudonymised
columns.

**Overrides decide either way.** `{"role": "feature"}` keeps the real labels of a detected
column; `{"role": "pseudonym"}` pseudonymises any text or integer-coded column, under any
policy.

```python
fp_real = ectype.fit(
    visits,
    name="visits",
    overrides={
        "customer_name": {"role": "feature"},      # keep the real names
        "plan_name": {"role": "pseudonym"},        # hide the plan labels too
    },
)
out = ectype.Generator(fp_real).generate(1000, seed=1)
print(out["customer_name"][0], "|", sorted(out["plan_name"].unique()))
```

```text
Customer 044 Example | ['plan_name_mt7q_01', 'plan_name_mt7q_02']
```

```python
visits.write_parquet("visits.parquet")
```

```bash
ectype profile visits.parquet -o visits.dfp --override customer_name=:feature
```

```text
wrote visits.dfp
  name: dataset (give the fingerprint a name with --name visits)
  3000 rows x 4 columns, policy=standard, targets=14 calibration + 13 sealed
  joint model: chain_copula (effort="balanced", the default)
  2 suggested constraints (review with: ectype constraints visits.dfp --list)
  pseudonymised (values replaced by stand-in tokens): phone (keep real values with --override COLUMN=:feature)
  entity group: customer_name -> phone (anchor: plan_name)
```

Things to know:

- Constraints and derived expressions see the tokens, not the real values. Do not write a real
  label into an expression for a pseudonymised column: it would match nothing, and the
  expression is stored in the fingerprint.
- Validation against real rows, drift comparison and the privacy attacks treat these columns
  specially; see [Validating](06-validating.md#using-a-real-holdout), [Drift](07-drift.md) and
  [Privacy](12-privacy.md#pseudonymised-columns).
- In a [multi-table](11-multi-table.md) fit a pseudonymised column is modeled inside its own
  table; it is not used to condition child rows on their parent.
- Pseudonymised is not anonymous. See [Privacy](12-privacy.md#pseudonymised-columns).

## Reference keys

A *reference key* points to another record and occurs on several rows: the order number on
its order lines, a parent or master record, a household on its members. It is not unique, so it
is not an identifier, and it is not a measurement either. What such a column holds is a repeat
structure: how many rows share a key, which rows have none, and how both relate to the other
columns.

A column with the role `reference` is modeled by exactly that. Each key is replaced, before
anything is fitted, by the number of rows that share it; the model learns that number like any
count (and the empty cells like any missing value); and generated rows get **fresh keys**:
rows that drew the same group size are grouped at random, and every group gets a key that is
not a key of the source.

```python
rng = np.random.default_rng(3)
lines_per_order = rng.choice([1, 2, 3, 4, 6], 2500, p=[0.4, 0.3, 0.15, 0.1, 0.05])
order = np.repeat(rng.permutation(np.arange(700_000, 702_500)), lines_per_order)
lines = pl.DataFrame({
    "order_ref": order,
    "sku": rng.choice([f"SKU-{i:03d}" for i in range(40)], order.size),
    "quantity": rng.poisson(1.5, order.size) + 1,
})
fp_lines = ectype.fit(lines, name="lines")
col = fp_lines.manifest.column("order_ref")
print(col.role.value, "|", fp_lines.manifest.model.references["order_ref"].params)
print(col.notes[0])
```

```text
reference | {'start': 710000}
looks like a reference key (column name token 'ref'; its values repeat, but only 0% of its rows hold a value seen at least 10 times); role 'reference' by default under the standard policy (override role to 'feature' to model the values themselves)
```

```python
out = ectype.Generator(fp_lines).generate(lines.height, seed=1)
print(out["order_ref"].is_in(lines["order_ref"].implode()).sum(), "source keys in the output")


def rows_per_key(frame):
    sizes = frame.group_by("order_ref").len()["len"].value_counts().sort("len")
    return dict(sizes.iter_rows())


print(rows_per_key(lines))
print(rows_per_key(out))
```

```text
0 source keys in the output
{1: 1033, 2: 721, 3: 375, 4: 250, 6: 121}
{1: 1040, 2: 742, 3: 368, 4: 243, 6: 121}
```

**What is detected.** The detector is conservative: a ZIP code or a product code that you
want kept must not be caught. All of the following must hold.

- *The name says it is a key:* a whole word `id`, `key`, `ref`, `reference`, `fk`, `uuid` or
  `guid` (`parent_id`, `orderKey`, `master_ref`), or `parent` / `master` with `no`, `number`,
  `num`, `nbr`, `record` or `rec`. A name that describes a property or a quantity is never
  caught: `ref_type`, `id_count`, `parent_income`, `key_value`.
- *The values are whole numbers, codes or categories* that repeat (a unique column is an
  identifier), at least 50 of them with more than 20 distinct ones.
- *Most rows hold a rare value:* fewer than half of them hold a value seen 10 times or more
  (`min_category_support` when the policy asks for more). A product code, a store number or a
  ZIP code has levels worth keeping, because nearly all of their rows hold a frequent value;
  a parent record or an order number has few or none.

Under `strict`, `standard` and custom policies such a column gets the role. Under `research`
it is left as detected, and its notes say what it looks like. `ectype profile` lists the
reference keys it found.

**Overrides decide either way.** `{"role": "reference"}` gives the role to any text or
whole-number column, under any policy; any other explicit role (or an explicit
`logical_type`) keeps a detected column as it was.

```python
fp_plain = ectype.fit(lines, name="lines", overrides={"order_ref": {"role": "feature"}})
print(fp_plain.manifest.column("order_ref").role.value)
```

```text
feature
```

Things to know:

- **Fresh keys.** Whole-number keys (also as text of digits) continue above the largest key
  of the source, from a round number; other text keys are tokens such as
  `order_ref_k7q2_000123`. No key value of the source is stored in the fingerprint.
- **A group lives inside one chunk** of generated rows (100,000 by default), and group sizes
  are counts: a table generated at another size has groups as large as the source's, and
  more or fewer of them. The rows of a group share their key and nothing else.
- **A reference cannot be an input** of a derived column or a constraint, like an identifier.
- **Validation and drift compare group sizes**, never key values; see
  [Validating](06-validating.md#using-a-real-holdout) and [Drift](07-drift.md).
- **A sample is not the table.** Sampling rows thins the groups: on a small sample of a large
  table most keys occur once, and the column is an identifier. Fit on the whole table, or on
  a sample of whole groups.
- In a [multi-table](11-multi-table.md) fit, the foreign key you declare is generated from the
  parent table. The role is for a key whose parent table is not part of the fit.
- With `temporal=` set, no column gets the role by default: the temporal models have entity
  keys of their own.

## Derived columns

A derived column is computed from other columns at generation time instead of being sampled.
Declare it whenever a column is a formula of others: the relationship then holds exactly in the
output, which a statistical model cannot promise.

```python
fp = ectype.fit(
    orders,
    name="orders",
    overrides={"store": {"logical_type": "categorical"}, "comment": {"role": "excluded"}},
    derived={"revenue": "round(quantity * unit_price, 2)"},
)
out = ectype.Generator(fp).generate(1000, seed=1)
print((out["revenue"] - (out["quantity"] * out["unit_price"]).round(2)).abs().max())
```

```text
0.0
```

Expressions use a small, safe grammar that compiles to Polars expressions; nothing is passed to
`eval`. It has arithmetic (`+ - * / %`), comparisons, `and`, `or`, `not`, `implies`,
`x in [...]`, `null`, backquoted column names for unusual names, and these functions: `abs`,
`round`, `min`, `max`, `coalesce`, `is_null`, `is_not_null`, `floor`, `ceil`, `log`, `exp`,
`sqrt`, `date_diff_days`, the calendar parts `year`, `quarter`, `month`, `day`, `weekday`
(Monday is 1, Sunday is 7), `week` (ISO week) and `fiscal_year(d, m)` (the fiscal year that
starts in month `m`, named by the year it ends in), and two functions that hold a table:

- `lookup(x, k1, v1, ..., kn, vn)` gives `vi` where `x == ki` (and null elsewhere, or a
  default given as a last argument): `lookup(weekday(issued), 1, 'Mon', 2, 'Tue', ...)`.
- `step(x, v0, c1, v1, ..., cn, vn)` is a step function of a number: `v0` below `c1`, `vi`
  from `ci` up to the next cut: `step(amount, 'small', 1000, 'medium', 50000, 'large')`.

With `structure="auto"` (the default) you rarely have to write these yourself: a column that is
a function of one other column is found and computed for you (see
[Computed columns](#computed-columns)).

## User constraints

A constraint is a rule every generated row must satisfy. Pass strings for the common case: each
becomes a hard constraint enforced by rejection (rows that violate it are discarded and
replaced).

```python
fp = ectype.fit(
    orders,
    name="orders",
    overrides={"store": {"logical_type": "categorical"}, "comment": {"role": "excluded"}},
    derived={"revenue": "round(quantity * unit_price, 2)"},
    constraints=[
        "unit_price > 0",
        "channel == 'store' implies discount <= 0.2",
        {"id": "max_discount", "expression": "discount <= 0.25", "enforcement": "repair"},
    ],
)
for c in fp.manifest.constraints.confirmed:
    print(c.id, c.enforcement.value, c.expression)
```

```text
user_1 rejection unit_price > 0
user_2 rejection channel == 'store' implies discount <= 0.2
max_discount repair discount <= 0.25
```

Use the dict form to set the `id`, the `enforcement` (`rejection`, `repair`, `derivation`,
`support`), a `tolerance` for equality constraints, or a `description`. `repair` clamps values to
a simple bound and works only for bounds on a sampled numeric column; anything else falls back to
rejection. [Generating](05-generating.md#constraint-enforcement) explains the semantics,
including how nulls are treated.

> A constraint that the source data violates still gets enforced. The profiler does not check
> your rules against the data, so a wrong rule silently reshapes the output. Validation reports
> the side effects as failing calibration targets; [Calibration](08-calibration.md) can correct
> some of them.

## Suggested constraints

The profiler also screens candidate rules (bounds, orderings, identities, uniqueness) and keeps
those that held in the sample and are unlikely to hold by chance. They are **suggestions**: they
are stored with their evidence and never enforced until you confirm them, because a rule that
held in one sample may not be a business rule.

```python
for s in fp.suggested_constraints:
    print(f"{s.id}  {s.family:<9} {s.confidence_label:<6} "
          f"support={s.support} violations={s.violations}  {s.expression}")
```

```text
c_5678074bd0be  identity  high   support=1000 violations=0  abs(revenue - quantity * unit_price) <= 0.01
c_0a488763f5e1  ordering  high   support=1000 violations=0  unit_price <= revenue
c_90195a0064af  bound     high   support=1000 violations=0  quantity >= 1
```

Each suggestion records its `support` (rows tested), `violations`, the `family` it came from, a
`confidence` with a multiplicity correction for the number of candidates screened, and an
`evidence` dict. Suggestions can involve derived columns, as the first two do here; those are
already guaranteed by the derivation, so there is no need to confirm them. Uniqueness suggestions have the expression `true`: the expression grammar cannot
state uniqueness, so they are evidence only.

Every constraint also has an **alias**, a readable name derived from its rule:
`unit_price <= revenue` is `unit_price_le_revenue`, and an identity stored as
`abs(revenue - quantity * unit_price) <= 0.01` is `revenue_eq_quantity_times_unit_price`. An id
you chose yourself (`max_discount`) is its own alias. Aliases are worked out when they are shown
and never stored, so the fingerprint does not change and fingerprints from earlier releases have
them too. No two constraints share one: when two rules give the same alias, the one whose stored
id sorts first keeps it and the others get `_2`, `_3` in the order of their ids. Wherever an id
is accepted, so is its alias.

```python
for cid, alias in fp.constraint_aliases().items():
    print(f"{cid:<15} {alias}")
```

```text
user_1          unit_price_gt_0
user_2          channel_eq_store_implies_discount_le_0_2
max_discount    max_discount
c_5678074bd0be  revenue_eq_quantity_times_unit_price
c_0a488763f5e1  unit_price_le_revenue
c_90195a0064af  quantity_ge_1
```

Confirm a suggestion to make it binding. `confirm_constraint` returns a new fingerprint; the
original is unchanged.

```python
bound = next(s for s in fp.suggested_constraints if s.family == "bound")
fp2 = fp.confirm_constraint(bound.id)
print(len(fp.manifest.constraints.confirmed), "->", len(fp2.manifest.constraints.confirmed))
fp2.save("orders.dfp")
```

```text
3 -> 4
```

On the command line, list the constraints and confirm by alias (or stored id). `--confirm` needs
`-o` or `--in-place`:

```bash
ectype constraints orders.dfp --list
```

```text
Confirmed constraints (4):
  unit_price_gt_0                          (user_1)         hard  rejection  unit_price > 0
  channel_eq_store_implies_discount_le_0_2 (user_2)         hard  rejection  channel == 'store' implies discount <= 0.2
  max_discount                                              hard  repair     discount <= 0.25
  quantity_ge_1                            (c_90195a0064af) hard  rejection  quantity >= 1
Suggested constraints (2):
  revenue_eq_quantity_times_unit_price     (c_5678074bd0be) identity   high   support=1000 violations=0  abs(revenue - quantity * unit_price) <= 0.01
  unit_price_le_revenue                    (c_0a488763f5e1) ordering   high   support=1000 violations=0  unit_price <= revenue
(alias, then stored id; --confirm accepts either)
```

```bash
ectype constraints orders.dfp --confirm unit_price_le_revenue -o orders-confirmed.dfp
```

The CLI writes the new file atomically (through a temporary file), so an interrupted run never
leaves a half-written fingerprint.

## Structural relationships

Many columns are tied to others by a rule: an end date after a start date, a last order after
the signup, a total that is a quantity times a price. Modeling each column separately and
discarding the generated rows that break the rule distorts exactly the columns the rule involves
(see [Calibration](08-calibration.md#what-calibration-fixes-and-what-it-doesnt)). The profiler
therefore models these relationships directly, so they hold by construction:

- **Difference.** For an ordering `start <= end`, the gap `end - start` is modeled in place of
  `end`, as a hidden column named `__delta__end` that never appears in the output, and `end` is
  generated as `start + gap` with a gap that is never negative. Dates and timestamps work the
  same way, in days or microseconds. A chain `a <= b <= c` becomes `b = a + gap1` and
  `c = b + gap2`, so `a <= c` holds too.
- **Ordering by redraw.** A difference is only a good model when the gap has little to do with
  the column it is added to. For `status >= issue`, where `status` is the later of `issue` and
  a fixed migration date, the gap *is* `issue` for every old record, and modeling it would
  spread `status` far outside its real range. The profiler measures this (it rebuilds the
  target from gaps that keep only their rank correlation with the base, and compares it with
  the real one) and then leaves the target its own marginal: a generated row that breaks the
  ordering gets a new value from that marginal truncated at the bound.
- **Identity.** For `total == quantity * unit_price` (or `+`, `-`), `total` is not modeled at
  all: it is computed from the generated inputs and rounded to its source precision.

On a wide table the suggestions screen a fixed number of candidates (5,000) in a fixed order
of families, which used to end before the later column pairs and before any identity was
reached: an income that is never below another income, or a balance sheet whose two sides
agree, went unnoticed when the two columns sat far apart in a table of a hundred columns. The
orderings and identities the budget does not reach are now looked at all at once on a sample
of rows, and the ones that sample does not rule out are checked like any other suggestion.
Every candidate looked at counts in the confidence of all of them, and the fingerprint still
lists the 50 strongest suggestions; all of them are considered for the structure.

`structure` decides which relationships are modeled:

| `structure=` | Modeled |
| --- | --- |
| `"auto"` (default) | Your confirmed orderings and identities, always. Suggestions too when they are near-certain: no violations and high confidence, and for an ordering a Spearman correlation of at least 0.3 between columns whose values overlap. An ordering that a few rows break is modeled as well (see [Dirty rows](#dirty-rows)), as a difference whose gap may be negative: the synthetic data then has about as many out-of-order rows as the source. Confirm the ordering if no row should break it. Sums are searched for as well (see [Totals and their parts](#totals-and-their-parts)). |
| `"confirmed"` | Your confirmed constraints only, declared sums included. |
| `"off"` | Nothing: every column is modeled separately and rules are enforced by rejection only. |

With `"confirmed"` or `"off"` the profiler still looks for what `"auto"` would model (sums,
entity groups, orderings, identities, computed columns, near-copies) and records what it finds
and does not model in `manifest.diagnostics["not_modelled"]`: the kind, the columns and the
expression. `validate` then adds an informational check, `not_modelled`, that says how often
the validated rows keep each of them; it never fails the report. The search adds about 5% to a
fit (0.2 s on 4,000 rows, 0.8 s on 40,000 rows of a ten-column table).

`structure` also governs things that are found in the data, not declared as rules:
[computed columns](#computed-columns), [weekly patterns of dates](#weekly-patterns-of-dates),
[the time of day of timestamps](#time-of-day-of-timestamps) and
[entity groups](#entity-groups), next to the sums described below. These four are
detected with `"auto"` only. Each structure keeps to its own columns: a column that takes
part in a sum, a transform or a calendar is never the key or an attribute of an entity group.

```python
rng = np.random.default_rng(5)
days = rng.integers(0, 1000, 2000)
jobs = pl.DataFrame({
    "start": pl.Series(np.datetime64("2024-01-01") + days.astype("timedelta64[D]")),
    "end": pl.Series(np.datetime64("2024-01-01")
                     + (days + rng.gamma(2.0, 5.0, 2000).round()).astype("timedelta64[D]")),
})
fp_jobs = ectype.fit(jobs, constraints=["start <= end"], name="jobs")
for t in fp_jobs.manifest.model.transforms:
    print(t.kind, t.target, t.inputs, t.params["latent"])
print(fp_jobs.manifest.diagnostics["structure"]["applied"][0]["reason"])

gen = ectype.Generator(fp_jobs)
out = gen.generate(2000, seed=1)
print(out.columns, (out["start"] <= out["end"]).all(), gen.last_manifest.acceptance_rate)
```

```text
difference end ['start'] __delta__end
confirmed ordering start <= end: end = start + __delta__end with __delta__end >= 0 modeled in place of 'end'
['start', 'end'] True 1.0
```

The constraint is still checked on every generated row, as a safety net, but no row is rejected.
Targets and validation are computed on the original columns, so the validation report measures
the real output, `end` included.

`fp.manifest.diagnostics["structure"]` records what was applied and why (with the
dependence of each gap on its base), which orderings are enforced by redraw (`enforced`), what
holds through a chain (`implied`), and what was skipped or not selected. An ordering whose
difference cannot be planned (its target is already computed by another transform, it would
create a cycle, the null patterns do not fit, or its gap depends on its base) is enforced by
redraw when you confirmed it or no source row breaks it. `fp.manifest.model.orderings` lists
those.

A column computed by a transform has no marginal of its own, so `mutate` and `calibrate`
cannot adjust it directly; mutating its inputs moves it with them. The target of an ordering
enforced by redraw is an ordinary modeled column. Pass `structure="off"` (or
`"confirmed"`) when you need every column modeled separately. Constraints you confirm after
fitting are enforced by rejection; fit again with them to model them structurally.

### Computed columns

Some columns are another column read differently: the weekday or the year of a date, a fiscal
year, a band of an amount. Drawn from a model, a weekday name agrees with its date one time in
seven. With `structure="auto"` the profiler finds a column that is a pure function of one other
column and computes it from the generated value, as if you had declared it under `derived`:

- **calendar parts of a date or timestamp**: the year, quarter, month, day, weekday or ISO
  week, as a number or under any labels (`MONDAY`, `Mon`, a numbering that starts on Sunday),
  and a fiscal year whose start month is learned from the data;
- **a function of an integer modulo a small period**: the weekday of a date stored as a day
  number, a parity, a last digit;
- **a step function of a number**: a band, or a year computed from a day number, with cut
  points learned from the data.

```python
rng = np.random.default_rng(6)
day = np.datetime64("2021-01-01") + rng.integers(0, 1200, 3000).astype("timedelta64[D]")
amount = np.round(np.exp(rng.normal(8, 1.3, 3000)), 2)
visits = pl.DataFrame({"day": day, "amount": amount}).with_columns(
    pl.col("day").dt.strftime("%A").alias("weekday"),
    (pl.col("day").dt.year() + (pl.col("day").dt.month() >= 7)).alias("fiscal_year"),
    pl.when(pl.col("amount") < 1000).then(pl.lit("low")).when(pl.col("amount") < 20000)
    .then(pl.lit("mid")).otherwise(pl.lit("high")).alias("band"))
fp_visits = ectype.fit(visits, name="visits")
for d in fp_visits.manifest.model.derived:
    print(d.column, "=", d.expression)
out = ectype.Generator(fp_visits).generate(3000, seed=1)
print((out["weekday"] == out["day"].dt.strftime("%A")).all())
```

```text
band = step(amount, 'low', 1000, 'mid', 20000, 'high')
fiscal_year = fiscal_year(day, 7)
weekday = lookup(weekday(day), 1, 'Monday', 2, 'Tuesday', 3, 'Wednesday', 4, 'Thursday', 5, 'Friday', 6, 'Saturday', 7, 'Sunday')
True
```

A function is accepted when it holds on all but a few rows (see [Dirty rows](#dirty-rows):
at most 0.5% of the rows wherever they are, up to 2% when they are isolated, none in a table
of fewer than 200 rows) and its base takes at least 30 distinct values, three or more per
value of the function. The generated column follows the function on every row: rows of the
source that do not (typing errors) are counted in the column's notes and in
`fp.manifest.diagnostics["functions"]`, not reproduced. A column that only tends to follow
another (the year of a later date) stays modeled.

A computed column is still a feature of the table: its targets are measured and validated like
any other. It has no model of its own, so `mutate` and `calibrate` act on its base. Nothing
that fewer than `min_category_support` rows hold is stored in a table: a rarer label or band
is left out, and a year computed from a day number stops at the last year with enough rows.
With `structure="confirmed"` or `"off"` nothing is detected, and `derived={...}` is how you
declare such a column yourself.

### Copies and near-copies

A table often carries a column that is another column with small changes: a current and an
original amount that differ on a few rows, a weight in grams next to the weight in kilograms,
a timestamp exported twice, a mailing state next to a state. Modeled as two dependent
columns, the generated pair agrees far less often than the real one. With
`structure="auto"` the profiler looks for a column that equals another, or the other times a
power of ten, or rounded to its own decimals, on most rows:

- **A copy that holds** on every row, or on all but a few dirty rows (see
  [Dirty rows](#dirty-rows)), is a computed column like those above: `current = original`,
  `grams = round(kg * 1000, 0)`. The rows that are not a copy are counted in the notes and not
  reproduced.
- **A near-copy**, one that agrees on most rows (at least half, and far more often than the
  two columns' own distributions would by chance) but differs on more rows than the dirty-row
  rule allows, is modeled as a copy plus a model of when and how it differs: a hidden column
  `__copy__<column>` holds the column's value on the rows where it differs and is empty where
  it is a copy. The joint model learns when a row differs, together with every other column,
  and what the value is then. The generated pair agrees about as often as the source pair, and
  differs in about the same places.

```python
rng = np.random.default_rng(7)
n = 4000
segment = rng.choice(["retail", "wholesale"], n, p=[0.8, 0.2])
original = np.round(np.exp(rng.normal(6, 0.8, n)), 2)
revised = rng.random(n) < np.where(segment == "wholesale", 0.2, 0.03)
orders = pl.DataFrame({
    "segment": segment, "original": original,
    "current": np.where(revised, np.round(original * rng.uniform(0.7, 1.3, n), 2), original),
})
fp_orders = ectype.fit(orders, name="orders")
for t in fp_orders.manifest.model.transforms:
    print(t.kind, t.target, t.inputs, t.params["latent"])
out = ectype.Generator(fp_orders).generate(n, seed=1)
for df in (orders, out):
    same = df.group_by("segment").agg((pl.col("original") == pl.col("current")).mean())
    print({k: round(v, 3) for k, v in same.sort("segment").iter_rows()})
```

```text
copy original ['current'] __copy__original
{'retail': 0.974, 'wholesale': 0.809}
{'retail': 0.972, 'wholesale': 0.805}
```

Either column of a pair can be the base: the one with more distinct values is (here `current`,
which has the revised values too), and the other is a copy of it where they agree.

What is found and why is in `fp.manifest.diagnostics["copies"]`: each copy with its function,
the share of rows on which it agrees, the agreement the two columns would have by chance, and
the candidates that were not used, with the reason. The agreeing rows must hold at least 30
distinct values: two columns with few values that often agree (two yes/no flags) are a
dependence the joint model already reproduces.

A near-copy keeps the differing values only when there are enough of them for the disclosure
policy: at least ten times `min_category_support` rows (200 under `strict`, 100 under
`standard`, 10 under `research`). Its hidden column is then modeled like any other column under
the policy, so a differing value is stored only as a policy-safe distribution, and a label only
when that many differing rows hold it. With fewer differing rows the two columns are modeled as
before. A column that is a near-copy is generated from its base, so `mutate` acts on the base.
`merge` and `interpolate` keep a near-copy that every input has (see
[Merging fingerprints with structure](09-scenarios-and-authoring.md#merging-fingerprints-with-structure)).
Fit with `copies="off"` (`ectype profile --no-copies`) to model such pairs as two
columns, as before. With `structure="confirmed"` or `"off"` nothing is detected either.

```python
fp_two = ectype.fit(orders, name="orders", copies="off")
print([t.kind for t in fp_two.manifest.model.transforms])
```

```text
[]
```

### Totals and their parts

Counts and amounts come with their sums: residents by sex and by payer, a population and its
age bands, a subtotal and its lines, percentages that add up to 100. Modeled as separate
columns the parts do not add up to the total, and they lose most of what ties them to each
other. With `structure="auto"` the profiler finds such sums, whatever the number of parts, and
computes one side of each after the rows are generated, so that every sum it adopts holds on
every row:

- **a total and a composition.** The total is modeled, and so is how it divides. As a rule
  the parts keep their own model and their generated values are scaled to the total (`scale`).
  With the chain copula (the default joint model) and parts whose values mostly repeat (small
  counts, many zeros), the *share* of each part in the total takes the place of the part in
  the model (`split`).
  Either way the total is then allocated to the parts in whole units, so parts that are whole
  numbers stay whole numbers, a part that is often zero is still often zero, and the mix
  keeps its dependence on the other columns;
- **several partitions of one total** each add up to that total, and a part that is itself a
  total is divided in turn;
- **a total computed from its parts**, where a composition does not exist: a subtotal whose
  lines can be negative, or the second margin of a two-way table;
- **shares of a constant**: columns that add up to 100 or to 1. Published percentages are
  rounded one by one and add up to 99.9 as often as to 100; the generated ones do the same.

```python
rng = np.random.default_rng(8)
kind = rng.choice(["nursing", "rehab"], 3000, p=[0.7, 0.3])
residents = rng.integers(20, 200, 3000)
medicare = rng.binomial(residents, np.where(kind == "rehab", 0.6, 0.15))
private = rng.binomial(residents - medicare, 0.3)
female = rng.binomial(residents, 0.65)
wards = pl.DataFrame({
    "kind": kind, "residents": residents, "medicaid": residents - medicare - private,
    "medicare": medicare, "private": private, "female": female, "male": residents - female})
fp_wards = ectype.fit(wards, name="wards")
for s in fp_wards.manifest.model.sums:
    print(s.mode, s.total, "=", " + ".join(s.parts))

out = ectype.Generator(fp_wards).generate(3000, seed=1)
print((out["residents"] == out["medicaid"] + out["medicare"] + out["private"]).all(),
      (out["residents"] == out["female"] + out["male"]).all())
share = (pl.col("medicare").sum() / pl.col("residents").sum()).round(2)
print(wards.group_by("kind").agg(share).sort("kind").rows(),
      out.group_by("kind").agg(share).sort("kind").rows())
print(next(c.message for c in ectype.validate(fp_wards, out).structural if c.name == "sums"))
```

```text
split residents = female + male
split residents = medicaid + medicare + private
True True
[('nursing', 0.15), ('rehab', 0.6)] [('nursing', 0.16), ('rehab', 0.59)]
2 sum(s) hold on every row that has their columns
```

A sum is adopted when at least 30 rows have its columns present and not all zero, and it holds
on all but a few of them (see [Dirty rows](#dirty-rows): at most 0.5% of those rows wherever
they are, up to 2% when they are isolated). Whole numbers must add up exactly; decimal columns
may differ by the rounding of each term (half a unit of its last decimal). The total must take
at least 10 distinct values, and the sum must stop holding when the total is shuffled across
the rows, so columns that are merely correlated, or that are zero almost everywhere, are not
turned into a sum. The few source rows that break an adopted sum are counted in the notes of
the columns it computes and in `fp.manifest.diagnostics["sums"]`, and not reproduced.

Not every sum that holds can be computed next to the others. When two groupings of the same
total overlap without nesting, one of them is computed and the sum that ties the other to it
is listed under `not_enforced` in the diagnostics, with the reason. A total is not computed
from its parts either when that would cost it its distribution (a margin that is a small
difference of large columns): it then keeps its own model, and the sum is reported the same
way.

Declare a sum yourself as a hard constraint with three parts or more, or with a number on one
side: `"total == a + b + c"`, `"net == gross - tax - fee"`, `"a + b == 100"`. A declared sum is
computed in every mode but `"off"`, and with `structure="confirmed"` it is the only kind that
is. (`"c == a + b"` between three columns is an identity, as above, and the columns of an
ordering or identity you confirm are left to that constraint: a detected sum does not compute
them.)

```python
declared = ectype.fit(wards, structure="confirmed", name="wards",
                  constraints=["residents == medicaid + medicare + private"])
print([(s.mode, s.source, s.total) for s in declared.manifest.model.sums])
```

```text
[('split', 'confirmed', 'residents')]
```

A column that a sum computes (a part given by its share, or a total added up from its parts)
has no model of its own: `mutate` asks you to change the total or the parts instead, and
`calibrate` leaves its targets alone. A scaled part keeps its model; a change you make to it is
then partly taken back when the parts are scaled to the total, so change the total to move
them all. The targets of all these columns are still measured and validated, and
`validate` adds a structural check, `sums`, that counts how often each recorded sum holds in
the validated rows (and in the holdout, when you pass one). `ectype inspect` lists the sums.
`merge` keeps a sum that every input computes, and refuses one that only some inputs compute.
[ADR-0014](../adr/0014-sums-and-shares.md) has the rules, the search and the measurements.

### Replicate weights

Survey microdata carry a base weight and dozens of *replicate weights*: the base weight times
a factor that the replication design sets per row (in successive difference replication one of
about three values, 0.3, 1 and 1.7, before raking). Modeled as separate numbers, a replicate
comes out as a smooth function of the base weight, and the rays the real rows lie on, one per
factor, are smeared into a cloud. With the chain copula (the default) and `structure="auto"`,
the profiler finds such *families* (a base column and at least eight columns whose ratio to it
has a median between 0.8 and 1.25, a rank correlation of at least 0.5 with it, and that are zero
where it is zero) and models each member through its ratio to the base: a hidden column
`__ratio__<column>` takes its place in the model, and the column is the base times that ratio
after the rows are generated. `fp.manifest.diagnostics["ratios"]` lists the families, and
`ectype inspect` shows such a column as "`<base>` times a ratio". Nothing is stored about the
rows beyond what any column's model stores: the ratio has a marginal under the disclosure
policy like every other column. [ADR-0023](../adr/0023-joint-realism.md) has the
measurements.

### Weekly patterns of dates

Events happen on working days, and a model of dates does not know it: a marginal is smooth
over the week, and a date computed as another date plus a gap lands on any weekday. Two
generated dates in seven would fall on a weekend. With `structure="auto"` a date column whose
rows are clearly not spread evenly over the week gets a *calendar*: after everything else is
generated, the rows on weekdays the column has too many of are moved, by at most three days, to
the nearest weekdays it has too few of.

```python
rng = np.random.default_rng(8)
monday = np.datetime64("2022-01-03") + 7 * rng.integers(0, 150, 4000).astype("timedelta64[D]")
weekday = rng.choice(5, 4000, p=[0.3, 0.2, 0.2, 0.2, 0.1])          # Monday to Friday
opened = monday + weekday.astype("timedelta64[D]")
days = rng.integers(0, 15, 4000) * (rng.random(4000) < 0.6)        # 40% close the same day
closed = np.busday_offset(opened, days, roll="forward")            # ... or n working days on
tickets = pl.DataFrame({"opened": opened, "closed": closed})


def weekend(df, column):
    return round(float((df[column].dt.weekday() >= 6).mean()), 3)


fp_tickets = ectype.fit(tickets, name="tickets")
for c in fp_tickets.manifest.model.calendars:
    print(c.column, "tied to", c.anchors, [round(x, 2) for x in c.profile])
out = ectype.Generator(fp_tickets).generate(4000, seed=1)
smooth = ectype.Generator(ectype.fit(tickets, structure="confirmed")).generate(4000, seed=1)
print("weekend rows:", weekend(tickets, "opened"), weekend(out, "opened"), weekend(smooth, "opened"))
print("Mondays:", round(float((tickets["opened"].dt.weekday() == 1).mean()), 2),
      round(float((out["opened"].dt.weekday() == 1).mean()), 2))
print("same day:", round(float((tickets["opened"] == tickets["closed"]).mean()), 2),
      round(float((out["opened"] == out["closed"]).mean()), 2))
```

```text
opened tied to [] [0.21, 0.1, 0.0, 0.0, 0.29, 0.21, 0.2]
closed tied to ['opened'] [0.21, 0.16, 0.0, 0.0, 0.23, 0.21, 0.2]
weekend rows: 0.0 0.0 0.272
Mondays: 0.29 0.27
same day: 0.44 0.44
```

The seven numbers are the column's share of rows per day number modulo 7. Day 0 is
1970-01-01, a Thursday, so they read Thursday to Wednesday and the two zeros are Saturday and
Sunday.

- **What qualifies.** At least 200 rows over 26 weeks, some weekday at least 2 points off what
  a smooth week would give, and the same pattern, significantly, in the even weeks and in the
  odd weeks (a heap on a single day is not a weekly pattern). The test reads values, not
  dtypes: dates, timestamps (as whole UTC days) and whole-number columns of day numbers
  qualify alike. `fp.manifest.diagnostics["calendars"]` lists what was found, what came close
  and why not.
- **Related dates stay related.** A date that is computed from another one (`closed = opened +
  gap`) or bounded by it is *tied* to it: it moves with it, a same-day tie stays a tie, and a
  date after its anchor stays after it. Out-of-order rates and same-day shares are exactly
  what they are without calendars.
- **Computed columns follow.** A weekday name or a year computed from the date (see above) is
  computed from the date as moved.
- **What is stored.** Seven shares per column, none for fewer than `min_category_support`
  rows, and a table of probabilities fitted on rows drawn from the model.
- **What is not modeled.** Holidays, the day of the month, and a weekday that depends on
  another column. One profile per column, for all years.

With `structure="confirmed"` or `"off"` no column gets a calendar. `ectype inspect` lists
them, and [ADR-0012](../adr/0012-weekly-calendars.md) has the details and the measurements.

### Time of day of timestamps

A timestamp is modeled as one number, so a generated one lands anywhere in its day, to the
microsecond. Real timestamps have a working day, minutes rounded to the quarter hour, seconds
that are always zero in some sources, a spike at midnight where a date was stored as a
timestamp, and a day that looks different at the weekend. With `structure="auto"` the time of
day is restored after everything else is generated; the day each row got is kept.

```python
rng = np.random.default_rng(9)
n = 12000
days = rng.integers(0, 120, n)
weekend = days % 7 < 2                              # 2024-03-02 was a Saturday
hour = np.where(weekend, rng.normal(13, 2, n),
                np.where(rng.random(n) < 0.5, rng.normal(8.5, 1, n), rng.normal(17.5, 1, n)))
seconds = np.clip(hour * 3600, 0, 86399).astype(int)
seconds = np.where(rng.random(n) < 0.3, (seconds // 900) * 900, seconds)   # 30% on a quarter
start = (np.datetime64("2024-03-02T00:00:00") + days.astype("timedelta64[D]")
         + seconds.astype("timedelta64[s]"))
trips = pl.DataFrame({
    "start": start.astype("datetime64[us]"),
    "end": (start + rng.gamma(2, 300, n).astype(int).astype("timedelta64[s]")).astype(
        "datetime64[us]"),
    "booked": (np.datetime64("2024-01-01") + rng.integers(0, 200, n).astype(
        "timedelta64[D]")).astype("datetime64[us]"),             # a date, stored at midnight
})


def quarter(df, column):
    s = df[column]
    return round(float(((s.dt.minute() % 15 == 0) & (s.dt.second() == 0)).mean()), 2)


fp_trips = ectype.fit(trips, name="trips")
for d in fp_trips.manifest.model.intraday:
    print(d.column, d.step, d.levels, d.slots, d.base)
out = ectype.Generator(fp_trips).generate(n, seed=1)
smooth = ectype.Generator(ectype.fit(trips, structure="confirmed")).generate(n, seed=1)
print("on a quarter hour:", quarter(trips, "start"), quarter(out, "start"),
      quarter(smooth, "start"))
print("booked at midnight:", bool((out["booked"].dt.hour() == 0).all()),
      bool((smooth["booked"].dt.hour() == 0).all()))
print("whole seconds:", bool((out["start"].dt.microsecond() == 0).all()))
print("end before start:", int((out["end"] < out["start"]).sum()))
```

```text
start 1000000 [[900000000.0, 0.300222]] 7 None
booked 86400000000 [] 1 None
end 1000000 [] 1 start
on a quarter hour: 0.3 0.3 0.0
booked at midnight: True False
whole seconds: True
end before start: 0
```

Steps and heaping levels are in microseconds: `start` is on whole seconds, 30% of its rows are
rounded to 15 minutes, and its day has a shape of its own on each weekday (`slots` 7); `booked`
is a date stored as a timestamp; `end` follows `start`.

- **What is found.** The *step*: the coarsest of a microsecond, a millisecond, a second, 1, 5,
  15, 30 and 60 minutes and a whole day that the time of every source row is a multiple of.
  It holds on every row, so every generated value is on it too. *Heaping*: the share of rows
  rounded to a coarser time (whole minutes, quarter hours, hours, midnight), counted so that
  a time rounded to 15 minutes, which is on the hour one time in four, is not taken for an
  hourly one. *The shape of the day*: the share of rows in each part of the day, kept per
  weekday when the weekdays differ.
- **Related timestamps stay related.** As for the weekly pattern: a timestamp computed from
  another (`end = start + gap`) moves with it, so trip durations are what the model drew, a
  same-second tie stays a tie, and a timestamp after its anchor stays after it. A column whose
  base moves gets a day shape of its own only when following its base is clearly not enough.
- **Times written as numbers.** A whole-number column in which every value is a valid time
  written as `HHMM` (`1435` for 14:35), with enough variety, is treated the same way and
  generates valid times only (no "minutes" from 60 to 99).
- **Time zones.** Days are UTC days, as for the weekly pattern, so the time of day is restored
  on naive timestamps and on timestamps in UTC. A column in another time zone (with its
  daylight-saving changes) is left as before, and its notes say so.
- **What is stored.** The step, the heaping shares, and the share of rows in fixed parts of
  the day (at most 15 minutes under `standard`, 30 minutes under `strict` and 5 minutes
  under `research`, coarser on smaller tables and per weekday), none for fewer than `min_category_support` rows; and a
  grid fitted on rows drawn from the model. No source timestamp is stored.
- **What is not modeled.** A time of day that depends on another column (a shop that opens
  later on one site), changes of the day's shape over the months, and holidays.

With `structure="confirmed"` or `"off"` nothing is detected. Each column's notes say what was
found, `fp.manifest.diagnostics["intraday"]` has the statistics, and
[ADR-0018](../adr/0018-time-of-day.md) has the details and the measurements.

### Entity groups

A table often repeats an entity on many rows: the branch on every loan, the contractor on
every permit, the hospital on every stay. Next to the column that names the entity are columns
that describe it, and each entity has one value of each. Modeled as separate columns they
come apart: a generated row names one branch with the town of a second and the manager of a
third.

```python
rng = np.random.default_rng(5)
n, k = 8000, 120
towns = np.array([f"Town {i:03d}" for i in rng.integers(0, 400, k)])
regions = np.array(["north", "south", "east", "west"])[rng.integers(0, 4, k)]
managers = np.array([f"M{i:03d}" for i in rng.permutation(k)])
branch = rng.choice(k, n, p=np.arange(k, 0, -1) / np.arange(k, 0, -1).sum())
loans = pl.DataFrame({
    "branch": [f"{b:04d}" for b in branch],
    "branch_town": towns[branch],
    "branch_region": regions[branch],
    "branch_manager": managers[branch],
    "amount": np.round(rng.lognormal(9.0, 0.6, n), 2),
})
fp_loans = ectype.fit(loans, name="loans")
for group in fp_loans.manifest.model.entities:
    print(group.key, "->", [a.column for a in group.attributes],
          "| anchor:", group.anchor.column if group.anchor else None)
```

```text
branch -> ['branch_town', 'branch_manager'] | anchor: branch_region
```

With `structure="auto"` the profiler finds the group: `branch` is the *key*, and the other
three columns are its *attributes*. Every column is still modeled as before. After a row is
generated, its attributes are read from a table of the key's values, so a branch has the same
town and manager on every row.

```python
real = loans.unique().select(pl.all().cast(pl.String))


def mixed_up(frame):
    return frame.select(pl.all().exclude("amount").cast(pl.String)).join(
        real, on=["branch", "branch_town", "branch_region", "branch_manager"],
        how="anti").height / frame.height


grouped = ectype.Generator(fp_loans).generate(n, seed=1)
separate = ectype.Generator(ectype.fit(loans, name="loans", structure="off")).generate(n, seed=1)
print(f"{mixed_up(separate):.1%} of the rows mix two branches without the group, "
      f"{mixed_up(grouped):.1%} with it")
```

```text
57.1% of the rows mix two branches without the group, 0.6% with it
```

- **What qualifies.** The key is a categorical column; an attribute is a categorical, boolean
  or whole-number column, or a measured number (a census tract's population share, a site's
  elevation) when the key is not a personal column and the number is not half of a
  [coordinate pair](#coordinates). At least 30 key values must be seen often enough to be kept (10
  times under `standard`), holding at least half of the rows on which the key or the
  attribute is filled: a column that is mostly empty where the attribute has a value does
  not own it. The attribute must vary: a nearly constant column is a function of anything.
  `fp.manifest.diagnostics["entities"]` lists what was found and what came close.
- **Checked when fitted.** The fit draws rows from the fitted model and checks that their
  keys meet the stored table as the source's do: how often a key has an entry, and how often
  a row holds another anchor value than its key's. A group that falls clearly short gets a
  note on its key column; the figures are under `diagnostics["entities"]["checks"]`.
- **Dirt.** Real directories are not clean. Up to 0.5% of the rows may hold another value
  than most rows of their key do, wherever they are. Up to 2% may, when the disagreement is
  confined to a few keys (a company with a second phone line, two firms under one name) and
  at least nine kept keys in ten are consistent on their own. A relationship that leaks a
  little in most keys (a ZIP code and its county) is not a group. Generated rows carry the
  usual value of their key: the exceptions are not reproduced, and their share is in the
  column's notes. When a key belongs to two values for good (one site code used by two
  regions), the fit warns and names it: give each its own key before fitting. This is the rule of [Dirty rows](#dirty-rows), with "isolated" read as
  "confined to a few keys".
- **The key.** When two columns determine each other (a company and its phone, a name and a
  registration number), the key is the one that is the better key of the other columns both
  determine: of a bank name shared by two banks and their streets, the street; of a company
  and its two phone lines, the company. Otherwise it is the one with fewer empty cells, then
  the first in the table. A table may have several groups, and a key may be an attribute of
  another key: `zip -> city -> state` is a chain, and a row whose ZIP code is too rare to
  keep still gets the state of its city.
- **The anchor.** One attribute with few values (at most 64; the one with the most among
  them) is not overwritten: `branch_region` above. Other columns often depend on such a
  column directly, and the model holds a column of few levels well. When no attribute has
  that few values and the joint model is the chain copula (the default), an attribute of up
  to 255 values can be the anchor (the one whose values are shared by the fewest keys): a ZIP
  code beside a street address, on which a city name depends. The key follows it
  instead: a generated row whose branch belongs to another region gets a branch of its own
  region, drawn by how frequent the branches are. A group may consist of a key and its
  anchor alone (`ectype inspect` then shows `key -> (no looked-up attribute) (anchor: ...)`).
- **Rare entities.** A table entry is stored only when `min_category_support` rows stand
  behind it. An entity seen less often has no entry: its key is pooled into `__other__`, as
  for any category, and its attributes are what the model generates for such rows (mostly
  `__other__` for a name, a common value for a region).
- **Personal data.** A [pseudonymised](#personal-looking-columns) key or attribute is in the
  table under its stand-in tokens: an entity has one name token and one phone token on every
  row, and no real value is stored.

With `structure="confirmed"` nothing is detected; declare the groups you want with
`entities=` (or `--entity KEY=ATTR[,ATTR...]` on the command line). A declared group is used as
stated, also in `"auto"` mode, next to the detected ones. `structure="off"` switches entity
groups off.

```python
fp_declared = ectype.fit(loans, name="loans", structure="confirmed",
                     entities={"branch": ["branch_town", "branch_manager"]})
print([(g.key, g.source) for g in fp_declared.manifest.model.entities])
```

```text
[('branch', 'declared')]
```

```python
loans.write_parquet("loans.parquet")
```

```bash
ectype profile loans.parquet -o loans.dfp
```

```text
wrote loans.dfp
  name: dataset (give the fingerprint a name with --name loans)
  8000 rows x 5 columns, policy=standard, targets=19 calibration + 21 sealed
  joint model: chain_copula (effort="balanced", the default)
  6 suggested constraints (review with: ectype constraints loans.dfp --list)
  entity group: branch -> branch_town, branch_manager (anchor: branch_region)
```

Scenario operations: `mutate` keeps the groups (change an entity's share through the key;
an attribute follows it), and `merge` keeps a group that every input has, with the union of
their tables (a key the inputs give different attributes is refused). [ADR-0013](../adr/0013-entity-groups.md) has the details and the
measurements.

### Coordinates

A latitude and a longitude are the two halves of one location. Modeled as two columns, each
generated point is plausible on each axis and often not on the map: in the sea, in a lake,
between two towns where nobody lives. With `structure="auto"` the profiler finds such a pair
and models it as one place:

- the source points are divided into cells, each holding at least `min_category_support`
  rows and a fifth more (12 under `standard`), smaller where the points are dense;
- the pair is replaced in the model by one hidden column, `__place__<latitude>`, that names a
  cell. The chain copula generates it first, so every other column is generated given where
  the row is;
- a generated point is drawn inside its cell, from a normal density with the mean and
  spread of the cell's rows, and rounded to the source's decimals.

```python
rng = np.random.default_rng(9)
n = 6000
# homes on the shore of a round lake, nobody in the water
angle = rng.uniform(0, 2 * np.pi, n)
radius = 0.10 + rng.gamma(2.0, 0.02, n)
homes = pl.DataFrame({
    "lat": np.round(46.0 + radius * np.sin(angle), 5),
    "lon": np.round(8.0 + radius * np.cos(angle) / np.cos(np.radians(46)), 5),
    "price": np.round(900 - 2500 * (radius - 0.1) + rng.normal(0, 40, n)),
})
fp_homes = ectype.fit(homes, name="homes")
print([(x.latitude, x.longitude, x.kind) for x in fp_homes.manifest.model.coordinates])
print(fp_homes.manifest.diagnostics["coordinates"]["applied"][0]["cells"], "cells")


def in_lake(frame):
    dy = frame["lat"].to_numpy() - 46.0
    dx = (frame["lon"].to_numpy() - 8.0) * np.cos(np.radians(46))
    return float(np.mean(np.hypot(dx, dy) < 0.095))


paired = ectype.Generator(fp_homes).generate(n, seed=1)
apart = ectype.Generator(ectype.fit(homes, name="homes", coordinates="off")).generate(n, seed=1)
print(f"in the lake: source {in_lake(homes):.1%}, two columns {in_lake(apart):.1%}, "
      f"one place {in_lake(paired):.1%}")
```

```text
[('lat', 'lon', 'geographic')]
368 cells
in the lake: source 0.0%, two columns 2.3%, one place 0.0%
```

- **What qualifies.** Two numeric columns whose names read as the halves of one location:
  `lat` or `latitude` with `lon`, `lng`, `long` or `longitude`, with the same words around
  them (`pickup_lat` and `pickup_lng`; a table may have several pairs), or `northing` with
  `easting`. Order and case do not matter. The data must agree on every row: both halves
  present or both empty, latitudes within ±90 and longitudes within ±180, neither column
  constant, and at least 30 distinct locations. `x`/`y` and other names are never guessed.
- **What is not used, and why.** `fp.manifest.diagnostics["coordinates"]` lists each pair
  found (`applied`, with the number of cells) and each candidate that was not used, with the
  reason: one half missing without the other, a latitude beyond ±90 (it also says when the
  two columns look swapped), a constant column, too few locations, or a name with no partner.
  A pair whose columns are attributes of an [entity group](#entity-groups) (a station's
  position on every reading) stays in the group, which gives each key one location.
- **Declaring a pair, and turning it off.** `coordinates=[("lat", "lon")]` models the pairs you
  name and detects no others; this works for any two numeric columns, projected coordinates
  in metres too, with `structure="auto"` or `"confirmed"`. A declared pair must still have
  both halves present or both empty on every row. `coordinates="off"` models every column on
  its own, as before; so does `structure="off"`. On the command line: `--coordinates
  LAT,LON` and `--no-coordinates`.
- **Privacy.** Nothing in the fingerprint is a point of the source: a cell stores its share
  of the rows, a mean rounded to the policy's precision, two spreads and a correlation, all
  summarising at least `min_category_support` rows. A location far from every other row is
  left out of its cell's density, so no generated point comes near it. See
  [Privacy](12-privacy.md#coordinates).

`mutate` refuses a request on either column (fit with `coordinates="off"` to mutate one), and
`merge` keeps a pair only when every input has the same cells (a fit and the scenarios made
from it); fingerprints of two fits are refused, since their cells differ. [ADR-0017](../adr/0017-coordinate-pairs.md) has the
details and the measurements.

## Dirty rows

Orderings, computed columns, sums and entity groups all have to decide whether a relationship
*holds* in a table where a few rows break it. They use one rule
([ADR-0015](../adr/0015-defaults-and-dirty-data.md)):

| The rows that break it | Verdict |
| --- | --- |
| none | holds (`exact`) |
| at most 0.5% of the rows, wherever they are | holds (`stray`): a handful of rows is dirt |
| at most 2% of the rows, and isolated | holds (`isolated`) |
| at most 2% of the rows, but gathered in one place | refused (`systematic`): that place follows a rule of its own |
| more than 2% | refused (`too_many`); confirm the relationship if it is one |

*Isolated* means the exceptions look like typing errors, not like a second rule. For a
relationship between the columns of a row (an ordering, a function, a sum), the profiler looks
for a place where the relationship is broken as a rule: a category of some column, or a
stretch of the values of some column (the largest totals, a placeholder date, the empty
cells, a block of rows of the file), in which at least a quarter of the rows break it. When
half of the exceptions or more lie in such places, they are not dirt. For an entity group the
exceptions must be confined to a few keys. In a table of fewer than 200 rows no exception is
tolerated.

What generation does with the exceptions is decided once, too. An unconfirmed ordering keeps
them: its gap is modeled with its sign, so about the source's share of out-of-order rows is
generated. A computed column, a sum and an entity attribute do not: the generated rows all
follow the relationship, because the only way to generate an exception to an equality would
be to invent a wrong value. Anything you confirm holds on every generated row. In every case
the share of source rows that break the relationship is in the notes of the column it
computes, and the verdict (`tolerance`) is in the feature's diagnostics:

```python
r = np.random.default_rng(11)
n = 4000
parts = r.poisson([30.0, 12.0, 5.0], (n, 3))
billed = parts.sum(axis=1)
typos = r.choice(n, 40, replace=False)                 # 1% of the rows, scattered
billed[typos] += r.integers(1, 9, 40)
invoices = pl.DataFrame({"billed": billed, "labour": parts[:, 0], "material": parts[:, 1],
                         "travel": parts[:, 2], "region": r.choice(["n", "s", "e", "w"], n)})
fp_dirty = ectype.fit(invoices, name="invoices", suggest_constraints=False)
rec = fp_dirty.manifest.diagnostics["sums"]["applied"][0]
print(rec["sum"], rec["violation_rate"], rec["tolerance"])
print(next(c for c in fp_dirty.manifest.columns if c.name == "labour").notes[-1])
```

```text
billed = labour + material + travel 0.01 isolated
detected sum 'billed = labour + material + travel': allocated from the total by its modeled share; 1.00% of 4000 source rows break the sum (isolated dirty rows); they are not reproduced
```

## Joint models

The joint model carries the dependence between columns. Marginals are encoded into a latent
normal space (see [Concepts](03-concepts.md#value-conventions)) and the joint model is fitted
there.

| `joint=` | Use it when |
| --- | --- |
| `"chain_copula"` (default) | Almost always. Sequential conditional trees: every column gets a model of its own, conditioned on the columns before it. The closest to the source of the built-in models in the [head-to-head](../results/compete.md). |
| `"gaussian_copula"` | You want the shortest fit and the smallest fingerprint, or you will change correlations afterwards: `calibrate` adjusts pairwise dependence, and `mutate` changes correlations and adds missingness to a complete column, only on this model. |
| `"forest_copula"` | You want a density (`logpdf`) next to tree-based fidelity. |
| `"gaussian_mixture_copula"` | The population has a few distinct subgroups and you want a parametric model of them. |
| `"vine_copula"` | Dependence is asymmetric or concentrated in the tails, between a handful of continuous columns. |
| `"auto"` | The table is unusual and you can wait. Every candidate is fitted, a sample is generated from each and scored against the calibration targets (never the sealed ones) and by its energy distance to the source. The default is kept unless another model is no worse on both and clearly better on one. Several times slower. |
| `"independent"` | Baseline only: every column sampled independently. |

If you would rather choose by time than by model name, use `effort`:

| `effort=` | Fits | On the nine benchmark tables ([ADR-0015](../adr/0015-defaults-and-dirty-data.md)) |
| --- | --- | --- |
| `"fast"` | The Gaussian copula. | Median fit 15 s; 85.9% of sealed targets passed; a classifier tells its rows from real ones with AUC 0.91. |
| `"balanced"` (default) | The chain copula, with its tree search limited on very wide or tall tables. | Median fit 19 s; 94.2% of sealed targets; AUC 0.70 (0.5 would be indistinguishable). |
| `"best"` | The chain copula in full, however long a wide table takes. | The same as `balanced`: none of these tables reaches the limit. |

An explicit `joint=` wins over `effort`. `ectype profile` takes `--effort` and `--joint`.

Which model a fingerprint was fitted with, and why, is recorded:

```python
print(fp.diagnostics["joint"]["kind"], "|", fp.diagnostics["joint"]["reason"])
quick = ectype.fit(orders, name="orders", effort="fast")
print(quick.diagnostics["joint"]["kind"], "|", quick.diagnostics["joint"]["reason"])
```

```text
chain_copula | effort="balanced", the default
gaussian_copula | effort="fast"
```

Here is `auto` on a small table with two clusters:

```python
rng = np.random.default_rng(3)
k = rng.integers(0, 2, 600)
clusters = pl.DataFrame({
    "a": np.where(k == 0, rng.normal(0, 1, 600), rng.normal(5, 1, 600)),
    "b": np.where(k == 0, rng.normal(0, 1, 600), rng.normal(-4, 1, 600)),
})
fp_auto = ectype.fit(clusters, joint="auto")
choice = fp_auto.diagnostics["marginal_selection"]["__joint_selection__"]
print(choice["chosen"], choice["baseline"], choice["method"])
for model, scores in choice["models"].items():
    print(f"  {model:<24} calibration passed={scores['calibration_passed']} "
          f"energy={scores['energy']:.4f}")
print(fp_auto.diagnostics["joint"]["reason"])
```

```text
chain_copula chain_copula calibration_targets+energy
  chain_copula             calibration passed=10 energy=0.0006
  gaussian_copula          calibration passed=9 energy=0.0054
  gaussian_mixture_copula  calibration passed=9 energy=0.0024
  vine_copula              calibration passed=9 energy=0.0028
  forest_copula            calibration passed=10 energy=0.0009
joint="auto": no candidate clearly beat chain_copula (the default) on the calibration targets and the energy distance
```

The first model listed is the baseline, the default. Here it is kept: no model passes more
calibration targets, and it is the closest to the source in energy distance (lower is closer;
the Gaussian copula, which cannot hold two clusters, is nine times farther). Another model
replaces the default only when it passes clearly more calibration targets without being
farther from the source in energy distance, or is clearly closer and passes about as many.

### Wide and tall tables

The chain copula grows a tree for every column on the columns before it, so its work grows
with the square of the number of columns. To keep a fit from taking long by surprise, the
tree search has a work budget, about a minute of tree growing. The fit counts the work it
does as it goes. While what is left of the budget covers the columns still to come, they are
fitted in full. Once it does not, the trees of the remaining columns choose among their
best-screened earlier columns only: as many as the budget allows, and at least 16. If even
that could not fit, fewer rows are used (at least 20,000). The budget counts work, not
seconds, so what is limited does not depend on how fast or how busy the machine is.

As a guide: on the public tables of ADR-0015 the limit was first reached at 83 latent
columns with 48,000 rows fitted, and at 193 with 4,900 (latent columns are the modeled
columns, plus one for each that has missing values). It comes sooner in a table whose trees
grow deep. Most tables never reach it.

The fit tells you when this happened, in `fp.diagnostics["joint"]["limits"]` and in the output
of `ectype profile` and `ectype inspect`. This is a public mortgage table of 99 columns
(48,000 rows fitted, 111 latent columns):

```text
joint model: chain_copula (effort="balanced", the default); to keep the fit within its work budget, the trees of 68 of the model's 111 columns chose among their best-screened earlier columns (at least 16 each) (effort="best" fits in full)
```

`effort="best"` (or `joint_options={"work_budget": None}`) fits in full;
`joint_options={"max_predictors": 32}` gives every column the same number yourself. On the
public tables measured in ADR-0015 the limited fit stayed far closer to the source than the
Gaussian copula and within about a point of the full fit's pass rates, above it as often as
below, for a fifth less fitting time.

### Large tables

A fit learns its statistics from at most a fixed number of rows, set by `effort`
([ADR-0024](../adr/0024-fit-time.md)):

| `effort=` | Rows the statistics are learned from |
| --- | --- |
| `"fast"` | 200,000 |
| `"balanced"` (default) | 500,000 |
| `"best"` | every row |

A table with more rows is fitted on a simple random sample of that many of them. Which rows is
decided by a seeded hash of each row's values and its occurrence among equal rows (so a value
held by 30% of the rows is about 30% of the sample), and the choice does not depend on the order of the rows, on the machine or
on the number of threads: the same table, settings and seed give the same sample (for the fit
itself, see the [reproducibility contract](03-concepts.md#the-reproducibility-contract)). Some
things are still learned from every row, because a sample would get them wrong: the column
types, the group sizes of [reference keys](#reference-keys), the stand-in tokens of
[personal-looking columns](#personal-looking-columns), [identifier formats](#identifier-formats)
(a regenerated identifier must not equal any source value) and constant columns.

The fit says when this happened. `fp.manifest.diagnostics["budget"]` holds the rows of the
table, the rows used and a note, `ectype profile` prints the note in a `budget:` line and
`ectype inspect` shows it. A fit of a table within the limit records nothing, and its
fingerprint is the same as before the limit existed. `row_limit=` sets the limit yourself
(`row_limit=None` uses every row; `ectype profile --effort best` does the same).

How long a default fit takes, on the reference machine of ADR-0024 (a 20-thread desktop, the
fit given 6 threads), reading the file not included:

| Table (rows x columns) | Default fit | With `row_limit=None` (every row) |
| --- | --- | --- |
| 60,000 x 27 | 1 min | 1 min |
| 300,000 x 82 | 9 to 11 min | 9 to 11 min |
| 1,000,000 x 27 | 3 to 4 min | 4 to 6 min |
| 1,000,000 x 82 | 11 to 13 min | 19 to 22 min |
| 2,400,000 x 27 | 3 min | 9 min |
| 2,400,000 x 82 | 12 min | 38 min |
| 6,860 x 287 | 4 to 5 min | 4 to 5 min |

As a rule of thumb, a default fit of a table of up to about 80 columns takes at most about
12 minutes on that machine however many rows it has; more columns cost roughly with their
square. `ectype.budget.estimate_seconds(rows, columns)` gives the engine's own estimate.

A fit that is expected to take more than 10 seconds says so: `ectype profile` prints the
estimate and each step on standard error when that is a terminal (or with `--progress`), and
`Profiler(progress=callback)` hands the same steps to your code:

```python
from ectype.profiler import Profiler

steps = []
traced = Profiler(name="orders", progress=steps.append).fit(orders)
print([s.stage for s in steps])

limited = Profiler(name="orders", row_limit=600).fit(orders)
print(limited.manifest.diagnostics["budget"]["notes"][0])
```

```text
['column types', 'structure', 'marginals', 'encoding', 'joint model', 'targets', 'done']
fitted on 600 of the 1,000 rows (the row_limit given): a simple random sample, chosen by a seeded hash of each row's values and its occurrence among equal rows. Column types, reference keys, pseudonyms, identifiers and constants are learned from every row; every other statistic from the sample. effort='best' or row_limit=None uses every row (ADR-0024)
```

## Reading the diagnostics

`fp.diagnostics` holds what the profiler decided and why:

| Key | Contents |
| --- | --- |
| `marginal_selection` | Per column: the candidate families tried, their held-out log-likelihood, KS and tail checks, the reasons any were rejected, and the one chosen. `__joint_selection__` appears with `joint="auto"`. |
| `joint` | Which joint model was fitted (`kind`), why (`reason`, `effort`, `requested`), the options passed, and for the chain copula what its work budget limited (`limits`). |
| `associations` | The pairwise association screen used to pick bivariate targets. |
| `excluded_columns` | Each excluded column and why. |

```python
sel = fp.diagnostics["marginal_selection"]["unit_price"]
print(sel["chosen"], "-", sel.get("reason", ""))
for family, cand in sel["candidates"].items():
    print(f"  {family:<12} passed={cand['passed']} {cand['reject_reasons']}")
```

```text
gamma - best penalized held-out log-likelihood among parametric candidates passing KS and tail checks (-3.951; next lognormal -3.974)
  normal       passed=False ['KS p-value 0.00837 < 0.01', 'tail error 0.221 > 0.2']
  lognormal    passed=True []
  gamma        passed=True []
  uniform      passed=False ['zero likelihood on held-out values (support mismatch)', 'KS p-value 9.48e-22 < 0.01']
  empirical    passed=True []
  mixed        passed=False ["no point masses or granularity beyond the column's rounding: same as empirical"]
```

Marginals are chosen by held-out fit. A parametric family must pass a KS test and a tail
check on the held-out values. For a whole-number column with few distinct values, it must
also fit the held-out values at least as well as the column's observed shares do
(`discrete_empirical`), with the cost of its extra parameters counted. When no parametric
family passes, the profiler uses a policy-limited non-parametric marginal
(`discrete_empirical`, `mixed` or `empirical`), which is normal and not an error.

The manifest also carries `disclosure_diagnostics`: the pooled categories per column and
warnings such as "small table (… rows): stored quantiles are coarse by policy".

```python
print(fp.manifest.disclosure_diagnostics.pooled_categories,
      fp.manifest.disclosure_diagnostics.warnings)
```

```text
{} ['small table (1000 rows): stored quantiles are coarse by policy']
```

## Inspect a fingerprint

`inspect` prints a summary, or the full manifest as YAML or JSON. Sealed target values are never
included.

```bash
ectype inspect orders.dfp
ectype inspect orders.dfp --format yaml
```

```text
Fingerprint: orders
  format version : 0.5.0
  engine version : 0.4.0
  created        : …
  source         : 1000 rows x 8 columns
  policy         : standard
  joint model    : chain_copula
  targets        : 21 calibration, 16 sealed
  sealed families: bivariate.contingency, bivariate.correlation_ratio, bivariate.cramers_v, bivariate.kendall, bivariate.mutual_info, univariate.granularity, univariate.tail
  constraints    : 4 confirmed, 2 suggested

Columns:
  name        type         role         nulls  model
  order_id    string       identifier    0.0%  string_token
  store       categorical  feature       0.0%  categorical
  channel     categorical  feature       0.0%  categorical
  quantity    discrete     feature       0.0%  negbinom
  unit_price  continuous   feature       0.0%  gamma
  discount    continuous   feature       0.0%  mixed
  revenue     continuous   derived       0.0%  derived
  comment     categorical  excluded     32.5%  -

Derived:
  revenue = round(quantity * unit_price, 2)

Warnings:
  - small table (1000 rows): stored quantiles are coarse by policy
```

The YAML and JSON forms show the whole manifest: columns, policy, model specs, constraints with
their evidence, target counts, provenance (engine and dependency versions, the fit
configuration and its hash, lineage) and generation defaults.

Next: [Generating](05-generating.md).
