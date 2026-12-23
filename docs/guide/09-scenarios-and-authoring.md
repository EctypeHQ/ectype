# Scenarios and authoring

A fingerprint is a model you can edit. This page covers changing a fitted fingerprint
(`mutate`), mixing populations (`merge`, `interpolate`), simulating a future period
(`extrapolate`), building a fingerprint with no source data (schema-driven authoring), and
drafting scenarios from plain-language requests with an LLM.

Every operation returns a **new** fingerprint and records its parent in
`manifest.provenance.lineage`, so you can always tell where a scenario came from. The parent is never modified.

Shifts, scales, multipliers, category probabilities, missing rates, drift, merges and
interpolation work whatever the joint model, the default included. Two changes edit a correlation matrix, and so take a
fingerprint fitted with `effort="fast"` (the Gaussian copula): setting a correlation directly,
and giving missing values to a column that has none. The example fits with `effort="fast"` so
that it can show all of them:

```python
import numpy as np
import polars as pl
import ectype

def loans(seed: int, n: int = 1500, income_mu: float = 10.6) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    income = np.round(np.exp(rng.normal(income_mu, 0.4, n)), 0)
    debt = np.round(income * rng.beta(2, 6, n), 0)
    return pl.DataFrame({
        "income": income,
        "debt": debt,
        "region": rng.choice(["north", "south", "east", "west"], n, p=[0.4, 0.3, 0.2, 0.1]),
        "late_payments": rng.poisson(0.5 + 3 * debt / income, n),
    })

fp = ectype.fit(loans(seed=1), name="loans", effort="fast")
```

## Mutate

`mutate(fp, **changes)` returns a `ScenarioResult`: the new fingerprint plus diagnostics that
separate what you asked for from what the engine achieved.

```python
result = ectype.mutate(
    fp,
    mean_multiplier={"income": 1.10},                 # incomes 10% higher
    category_probs={"region": {"west": 0.25}},       # more customers in the west
    missing_rate={"late_payments": 0.05},            # 5% unreported
    correlation={("income", "debt"): 0.6},           # stronger income-debt link
)
print(result.summary())
scenario = result.fingerprint
```

```text
scenario: all requested changes achieved
  [ok ] mean_multiplier[income]: requested 1.1, achieved 1.1018397452871154 (tolerance 0.020900571561929447)
  [ok ] correlation[income,debt]: requested 0.6, achieved 0.6 (tolerance 0.001)
  [ok ] category_probs[region][west]: requested 0.25, achieved 0.25075 (tolerance 0.014185586535436917)
  [ok ] missing_rate[late_payments]: requested 0.05, achieved 0.05035 (tolerance 0.009623310502226732)
  targets were recomputed on a sample generated from the mutated model
```

A mutated share moves **rows** between categories; the values of the numeric columns stay as they
were and are dealt out again. Twenty percent more rows for one category therefore does not
raise total sales. `mutate` makes test data; a planning question ("what if this category grows
by 20%?") is answered by arithmetic on the real table.

### Every option

Each change is a `{column: value}` mapping, or a scalar together with `column="..."`.

| Option | Effect |
| --- | --- |
| `shift={col: delta}` | Adds `delta` to every value. Datetime deltas are in the column's epoch unit (days for dates, microseconds otherwise) or a `datetime.timedelta`. |
| `scale={col: factor}` | Scales the spread about the mean: `x -> mu + factor * (x - mu)`. The mean is kept. |
| `mean_multiplier={col: m}` | Multiplies every value: `x -> m * x`. The mean scales by `m`, the shape and coefficient of variation are kept, and a positive column stays positive. |
| `correlation={(a, b): rho}` | Sets the latent (copula) correlation of a pair, then re-projects to the nearest valid correlation matrix. Targets missed by more than 0.05 raise `ScenarioError`; smaller compromises are listed in `result.infeasible`. Needs a fingerprint fitted with `effort="fast"` (or `joint="gaussian_copula"`); on another joint model it raises `ScenarioError`. |
| `category_probs={col: {label: p}}` | Sets the named labels' probabilities (labels must exist) and rescales the rest. Conditional categorical tables are refitted so dependence on parent columns is kept. |
| `missing_rate={col: r}` | Sets the null rate, `0 <= r < 1`. A column that already has nulls can be changed on any fingerprint. A column without nulls gets a new missingness indicator, independent of everything else; that takes a fingerprint fitted with `effort="fast"` (or the independent baseline). |
| `drift={col: {...}}` | Gradual drift over `periods` (default 1) with `mean_rate`, `shift_per_period`, `scale_rate` and `missing_rate_per_period`. The result describes the population **at the end** of the drift; the cross-sectional model has no time axis. |
| `seasonality_strength={col: f}` | Scales the seasonal profile of a temporal fingerprint (regular series and panels only). Also `temporal=col, seasonality_strength=f`. |
| `preserve_dependencies` | `True` (default): latent correlations stay as they were, apart from the ones you request. |
| `seed`, `n_sample` | Seed and size (default 20,000) of the sample used to measure the result and recompute targets. |

When several of `mean_multiplier`, `scale` and `shift` apply to one column they compose in that
order.

On a column of whole numbers (a count), a change that does not map whole numbers to whole
numbers (`mean_multiplier`, `scale`, a fractional `shift`) is written by stochastic rounding:
`1.1 * 3 = 3.3` is written as 3 on 70% of such rows and as 4 on 30%. The mean then moves exactly
as requested, which rounding to the nearest whole number does not do for small counts
(`round(1.1 * k)` is `k` up to 4). The cost is spread: the rounding adds its own variance, so
+10% on a count of mean 1.5 raises the standard deviation by about 13% instead of 10%. Values
stay whole, and a value that keeps a column's hard bound in the parent (`qty >= 1`) is never
rounded past it. `result.notes` says which columns were rounded this way, and
`result.effects[col]["rounding"]` is `"stochastic"`. A column that the profiler computes from another one (`end = start + gap`) is changed
through its gap; see
[Scenarios and structural relationships](#scenarios-and-structural-relationships).

### Reading the result

| Attribute | Meaning |
| --- | --- |
| `requested` | The normalized request, keyed like `mean_multiplier[income]`. |
| `achieved` | The value measured on a sample generated from the new fingerprint. |
| `checks` | Per key: requested, achieved, tolerance and `within_tolerance`. |
| `collateral` | Parent calibration targets that moved beyond tolerance although you did not ask for them to. |
| `expected_to_move` | Targets the engine expected to move as a consequence of the request. |
| `infeasible` | Requests met only approximately, with an explanation. |
| `effects` | Per column, its statistics before and after (mean and spread, category shares, missing share) and how they moved, measured on the two samples `mutate` generates anyway. For a merge, `ectype.scenarios.effects([a, b], merged)` gives the same, from the model where it has the numbers in closed form. |
| `limits` | Rules that tie a changed column to another column and hold the change back: the rule, the share of rows the change makes break it, the expected and the achieved value, and the request that moves the columns together. |
| `ok` | True when every check is within tolerance and nothing is infeasible. |

A rule that ties two columns (`ship_date` between 1 and 7 days after `order_date`) holds back a
change of one of them: the rows the change moves out of the rule are redrawn, and the population
that remains moved less. `mutate` checks such rules before it generates and names the rule in
`infeasible` and `limits`, with the expected result and the request that moves both columns
(`shift={"order_date": 30, "ship_date": 30}`; `ectype mutate --shift order_date=30 --shift
ship_date=30`). `ectype.scenarios.check_rules(fp, shift={...})` runs that check alone, without
building anything.

A change rarely stays local. Raising incomes while keeping debt fixed changes the debt-to-income
ratio, and anything that depends on it. `collateral` is how the engine tells you instead of
silently ignoring the conflict. The scenario's targets are **recomputed** on a sample from the
mutated model (the parent's no longer describe it), so validate scenario output against the
scenario fingerprint.

```python
out = ectype.Generator(scenario).generate(5000, seed=1)
print(round(out["income"].mean() / ectype.Generator(fp).generate(5000, seed=1)["income"].mean(), 3))
print(out["region"].value_counts(normalize=True).sort("region"))
```

```text
1.114
shape: (4, 2)
┌────────┬────────────┐
│ region ┆ proportion │
│ ---    ┆ ---        │
│ str    ┆ f64        │
╞════════╪════════════╡
│ east   ┆ 0.1658     │
│ north  ┆ 0.332      │
│ south  ┆ 0.25       │
│ west   ┆ 0.2522     │
└────────┴────────────┘
```

The two 5,000-row samples carry their own noise, so the ratio is close to, not exactly, 1.10.
`west` went from 10% to 25% and the other regions shrank in proportion.

### Mutate on the command line

`--shift`, `--scale`, `--mean-multiplier`, `--missing-rate` and `--correlation` are repeatable;
`--spec` reads any `mutate()` keyword arguments from a JSON file.

```python
fp.save("loans.dfp")
import json
with open("mutation.json", "w") as f:
    json.dump({"category_probs": {"region": {"west": 0.25}}, "drift": {"income": {"periods": 12, "mean_rate": 0.005}}}, f)
```

```bash
ectype mutate loans.dfp -o loans-high-income.dfp --mean-multiplier income=1.1 --correlation income,debt=0.6
ectype mutate loans.dfp -o loans-drift.dfp --spec mutation.json
```

```text
scenario: all requested changes achieved
  [ok ] mean_multiplier[income]: requested 1.1, achieved 1.1000000230107192 (tolerance 0.02079854041102827)
  [ok ] correlation[income,debt]: requested 0.6, achieved 0.6 (tolerance 0.001)
  targets were recomputed on a sample generated from the mutated model
wrote loans-high-income.dfp
scenario: all requested changes achieved
  [ok ] mean_multiplier[income]: requested 1.0616778118644983, achieved 1.0616777983800159 (tolerance 0.0200739535604603)
  [ok ] category_probs[region][west]: requested 0.25, achieved 0.2479 (tolerance 0.014185586535436917)
  targets were recomputed on a sample generated from the mutated model
wrote loans-drift.dfp
```

The drift spec compounds 0.5% a month over 12 months into a single mean multiplier of 1.0617.

`mutate` prints the summary and writes the new fingerprint. When a requested change is not
achieved within tolerance, the file is **still written**, the command explains why on stderr
and exits 1; pass `--allow-partial` to accept the result with exit 0.

## Merge and interpolate

`merge(fps, weights)` builds a population **mixture**: each generated row comes from component
`k` with probability `w_k` and then follows that component's full model, marginals and
dependence. The components must be compatible: same columns, logical types, roles and disclosure
policy.

```python
fp_city = ectype.fit(loans(seed=2, income_mu=11.0), name="loans")
mixed = ectype.merge([fp, fp_city], [0.7, 0.3])
print(mixed.manifest.population.weights, mixed.manifest.population.interpretation)
```

```text
[0.7, 0.3] population mixture: each row comes from one component with probability equal to its weight (not parameter interpolation)
```

Constraints are scoped to the component they belong to. Each component's confirmed hard
constraints are enforced while that component's rows are sampled, so its rows always obey its own
rules, and rules from one component never reject another's rows. The scoping is recorded in
`manifest.diagnostics["merge_scoped_constraints"]`.

A constraint that cannot be scoped is dropped with a `UserWarning` and listed in
`manifest.diagnostics["merge_dropped_constraints"]`. The shares achieved after enforcement are in
`manifest.diagnostics["merge_component_shares"]`. If they deviate from the requested weights by
more than two percentage points beyond sampling noise (three standard errors of the estimate, which is measured on enough rows that the rules accept), `merge` raises `ScenarioError`.

`interpolate(a, b, t)` is `merge([a, b], [1 - t, t])`. It is **population interpolation**, not
parameter interpolation: a share `t` of rows comes from `b`. Means move linearly, but a
mixture of two unimodal populations can be bimodal, which is not "halfway between" them.

```python
from ectype.scenarios import interpolate

halfway = interpolate(fp, fp_city, 0.5)
```

```bash
ectype merge loans.dfp loans-high-income.dfp -o loans-mixed.dfp --weights 0.5,0.5
```

A merged fingerprint can still be mutated with `shift`, `scale`, `category_probs` and
`missing_rate`; `correlation` needs a Gaussian copula and is refused.

## Scenarios and structural relationships

When the profiler models a relationship directly (see
[Structural relationships](04-profiling.md#structural-relationships)), a column such as `end` is
*computed*, as `end = start + gap` with a hidden, non-negative gap modeled in its place. Scenarios
respect that structure: the relationship holds in every scenario fingerprint, and a request
always describes the change of the column it names.

```python
def projects(seed: int, n: int = 2000) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    start = rng.uniform(0, 100, n)
    return pl.DataFrame({"start": start, "end": start + rng.gamma(2.0, 3.0, n)})

fp_jobs = ectype.fit(projects(seed=7), constraints=["start <= end"], name="jobs")

later = ectype.mutate(fp_jobs, shift={"start": 10})          # end moves with its base
print(later.notes[0])
print(later.expected_to_move)

longer = ectype.mutate(fp_jobs, shift={"end": 5})            # start stays, the gap grows
print(longer.notes[0])
```

```text
end: computed as end = start + delta; it moves with 'start' (every value shifts by 10; its gap is unchanged)
['univariate.ks:end', 'univariate.mean_std:end', 'univariate.wasserstein:end']
end: computed as end = start + delta; shift[end] = 5 with 'start' unchanged is met by changing its gap (the hidden column __delta__end, shifted by 5)
```

| Request | What happens |
| --- | --- |
| Any change of the **base** (`start`) | The computed column moves with it and the gap is left alone. The move is named in `notes`, listed in `expected_to_move` and, where a parent target now fails, in `collateral` with `"expected": True`. |
| `shift` on the computed column | Every value moves by the requested amount, through the gap. If the base is shifted in the same request, the gap changes by the difference only. |
| `mean_multiplier` on the computed column | The gap is multiplied so that the column's mean is multiplied as requested. The gap keeps its shape and stays non-negative. |
| `scale` on the computed column | The gap is rescaled about its mean so that the column's standard deviation is scaled as requested. |
| `missing_rate` on the computed column | Set through the gap's own missingness indicator. The column is missing whenever its base is, so a rate below the base's is refused. |
| `correlation` with the computed column | Set on its gap, with the transform's sign: what the column inherits from its base is unchanged. A pair that is linked by the transform itself (`start` and `end`) has no correlation parameter and is refused; the error names the hidden column to address instead. |
| Anything on an **identity** column (`total == quantity * price`) | Refused: the column is derived and has no model. Change its inputs; it is recomputed from them. |

The gap can never become negative, or `start <= end` would no longer hold by construction. A
request that needs a negative gap raises a `ScenarioError` that says what to ask for instead. Its
message names columns and the request but no statistic of the data; the share of rows that would
break the ordering, and the smallest gap the model generates, are in `details`:

```python
try:
    ectype.mutate(fp_jobs, shift={"end": -5})                # would put end before start
except ectype.ScenarioError as e:
    print(str(e).split(". ")[0])
    print(round(e.details["broken_share"], 3))
```

```text
infeasible: shift[end] = -5 with 'start' unchanged needs a negative gap between 'end' and 'start' on some rows (end < start; their share is in the error's details)
0.496
```

`mean_multiplier` and `scale` on a computed column are solved on a sample generated from the
parent, because they depend on how the base and the gap vary together; the achieved value is
measured and reported like any other. Datetime columns support `shift` only, computed or not.

`merge` generates every component by its own model, transforms included, so each component's
rows keep their own gaps and the hidden columns never appear in the output:

```python
other = ectype.fit(projects(seed=8), constraints=["start <= end"], name="jobs")
both = ectype.merge([fp_jobs, other], [0.5, 0.5])
gen = ectype.Generator(both)
out = gen.generate(5000, seed=1)
print([(t.kind, t.target) for t in both.manifest.model.transforms])
print(out.columns, (out["start"] <= out["end"]).all(), gen.last_manifest.acceptance_rate)
```

```text
[('difference', 'end')]
['start', 'end'] True 1.0
```

- A transform that **every** component applies in the same way is kept by the mixture, with the
  exact mixture of the components' gaps. The relationship then holds by construction in the
  merged fingerprint too, and it can be mutated like a fitted one.
- Components may also use **different** transforms, or none (`structure="off"`). A column that
  only some of them compute is modeled directly by the mixture; for a component that computes
  it, its distribution is measured on a sample generated from that component. A rule that
  holds by construction in one component and is enforced by rejection in another is enforced
  inside the latter's own sampling, so the weights are kept.
  `manifest.diagnostics["merge_transforms"]` records which transforms were kept and which
  columns were measured.

```python
plain = ectype.fit(projects(seed=8), constraints=["start <= end"], structure="off", name="jobs")
mixed = ectype.merge([fp_jobs, plain], [0.5, 0.5])
print(mixed.manifest.diagnostics["merge_transforms"])
print(mixed.manifest.diagnostics["merge_component_shares"]["achieved"])
```

```text
{'shared': [], 'measured': {'0': ['end']}}
[0.5, 0.5]
```

### Merging fingerprints with structure

Every component generates its rows with its own structure (sums, entity groups, near-copies,
coordinate pairs, the time of day, orderings), so each component's rows hold its own
relationships. A relationship that **every** input holds in the same way is also kept by the
merged fingerprint, so its rows satisfy it by construction, also after a later `mutate`:

| Structure | In a merge |
| --- | --- |
| Orderings and computed columns (`end = start + gap`, `total = qty * price`) | Kept when every input has them; otherwise the column is modeled directly (above). |
| Near-copies | Kept when every input has them; otherwise modeled directly, like a transform. |
| Totals and parts (sums) | Kept when every input computes the sum; refused otherwise. |
| Entity groups | Kept when every input has the group, with the union of their tables; refused when only some inputs have it, or when two inputs give one key different attributes. |
| Columns computed from one other column (`weekday`, bands) | Kept when every input computes them in the same way; refused otherwise. |
| Weekly calendars | Restored for all rows when every input has one, with the weighted mean of their kernels; otherwise in the rows of the inputs that have one. |
| Time of day | Restored in each input's rows; the merged fingerprint keeps the step. |
| Coordinate pairs | Kept when every input has the same cells (a fit and the scenarios made from it); refused for two fits, whose cells differ. |
| Dates written as numbers, reference keys | Kept. |
| Stand-ins of pooled rows | Kept when every input has the same pool; otherwise the pooled rows are generated as `__other__`. |

A refusal names the relationship, the inputs that have it and those that do not, and the ways
out: state the relationship in every fit (for a sum, `constraints=["total == a + b + c"]`,
`ectype profile --constraint "total == a + b + c"`), or fit every input without the
relationships the profiler finds by itself (`structure="confirmed"`,
`ectype profile --structure confirmed`). [ADR-0025](../adr/0025-scenarios-keep-structure.md) has
the decisions per kind.

## Extrapolate

`extrapolate` simulates a future period from a fingerprint with a temporal section (see
[Time series](10-time-series.md)). It returns the data together with the modeling assumptions it
relied on: extending a trend is an assumption, not a forecast.

```python
from ectype.scenarios import extrapolate
import datetime as dt

rng = np.random.default_rng(4)
t = np.arange(365)
daily = pl.DataFrame({
    "day": pl.date_range(dt.date(2024, 1, 1), dt.date(2024, 12, 30), eager=True),
    "orders": 200 + 0.3 * t + 25 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 8, 365),
})
fp_daily = ectype.Profiler(temporal="auto").fit(daily)
future = extrapolate(fp_daily, periods=30, seed=1)
print(future.data.head(3))
print(future.assumptions[0])
```

```text
shape: (3, 2)
┌────────────┬────────────┐
│ day        ┆ orders     │
│ ---        ┆ ---        │
│ date       ┆ f64        │
╞════════════╪════════════╡
│ 2024-12-31 ┆ 338.003463 │
│ 2025-01-01 ┆ 327.753712 │
│ 2025-01-02 ┆ 326.738317 │
└────────────┴────────────┘
new_period generation extrapolates the fitted linear trend of 'orders' beyond the training window (2024-01-01 .. 2024-12-30); this is a modeling assumption, not a verified forecast
```

By default the new period starts right after the fitted history.

## Schema-driven authoring

Schema-driven authoring builds a fingerprint from stated distributions, correlations and rules,
with no source data. Use it for test data, for prototyping before data exists, or to share a
data shape without sharing data.

A spec is a plain dict (or a JSON file):

```python
spec = {
    "name": "customers",
    "columns": [
        {"name": "customer_id", "type": "identifier", "kind": "int_sequence"},
        {"name": "age", "type": "numeric", "dist": "normal", "mean": 41, "sd": 12, "decimals": 0},
        {"name": "income", "type": "numeric", "dist": "lognormal", "mu": 10.5, "sigma": 0.6,
         "decimals": 2, "missing": 0.05},
        {"name": "orders", "type": "numeric", "dist": "poisson", "lam": 3},
        {"name": "segment", "type": "categorical",
         "probs": {"retail": 0.6, "business": 0.3, "premium": 0.1}},
        {"name": "vip", "type": "boolean", "p": 0.1},
        {"name": "joined", "type": "datetime", "start": "2020-01-01", "end": "2024-12-31"},
    ],
    "correlations": [{"columns": ["income", "age"], "rho": 0.4}],
    "constraints": ["age >= 18"],
    "derived": {"income_k": "income / 1000"},
    "build": {"policy": "standard", "n_reference": 5000, "seed": 0},
}

from ectype.authoring import build_from_spec

authored = build_from_spec(spec)
print(ectype.Generator(authored).generate(3, seed=1))
```

```text
shape: (3, 8)
┌─────────────┬──────┬──────────┬────────┬──────────┬───────┬────────────┬──────────┐
│ customer_id ┆ age  ┆ income   ┆ orders ┆ segment  ┆ vip   ┆ joined     ┆ income_k │
│ ---         ┆ ---  ┆ ---      ┆ ---    ┆ ---      ┆ ---   ┆ ---        ┆ ---      │
│ i64         ┆ f64  ┆ f64      ┆ i64    ┆ str      ┆ bool  ┆ date       ┆ f64      │
╞═════════════╪══════╪══════════╪════════╪══════════╪═══════╪════════════╪══════════╡
│ 1           ┆ 38.0 ┆ 71088.2  ┆ 2      ┆ retail   ┆ false ┆ 2023-10-18 ┆ 71.0882  │
│ 2           ┆ 39.0 ┆ 39922.07 ┆ 4      ┆ business ┆ false ┆ 2020-05-17 ┆ 39.92207 │
│ 3           ┆ 61.0 ┆ 33745.9  ┆ 4      ┆ business ┆ true  ┆ 2022-03-01 ┆ 33.7459  │
└─────────────┴──────┴──────────┴────────┴──────────┴───────┴────────────┴──────────┘
```

`age` has `decimals: 0` but stays a float column; add `"dtype": "Int64"` to the column entry
when you need an integer dtype.

### The spec format

| Key | Contents |
| --- | --- |
| `name` | Dataset name. |
| `columns` | A list of column entries, or a mapping `{name: entry}`. |
| `correlations` | `[{"columns": [a, b], "rho": r}]` or `[a, b, r]`. Rank (Spearman) correlations by default; add `"method": "latent"` to set the copula correlation directly. |
| `constraints` | Expression strings, or `{"id", "expression"}` dicts. |
| `derived` | `{"col": "expression"}`, or a list of `{"column", "expression"}` dicts (optional keys `dtype`, `logical_type` and `decimals`). A float column computed by `+`, `-` and `*` from columns with known decimals and number literals is rounded to the decimals its exact result has (`price * quantity` with prices in cents gives cents, so 19.31 × 3 is 57.93 rather than 57.92999999999999); `decimals` sets the rounding yourself. A division, or an expression already wrapped in `round(...)`, is kept as written. |
| `missing` | `{"col": rate}`, an alternative to the per-column `missing`. |
| `build` | `policy`, `n_reference` (rows used to measure targets, default 10,000) and `seed`. |

| Column `type` | Parameters |
| --- | --- |
| `numeric` | `dist` and its parameters: `normal` (`mu`/`mean`, `sigma`/`sd`), `lognormal` (`mu`, `sigma`, `shift`), `gamma` (`a`/`shape`, `scale`, `loc`), `beta` (`a`, `b`, `lo`, `hi`), `uniform` (`lo`, `hi`), `poisson` (`lam`), `negbinom` (`r`, `mu`, `shift`). Optional `decimals`, `dtype`, `missing`. Parameters can also go under `"params"`. |
| `categorical` | `probs`: `{label: probability}`. |
| `boolean` | `p`: probability of `true`. |
| `datetime` | `start`, `end`: uniform between them (dates give a `Date` column). |
| `identifier` | `kind`: `int_sequence`, `uuid4` or `string_token`. |

`poisson` and `negbinom` produce integer columns. For a categorical column, "higher" in a
correlation means a later label in the `probs` order. Contradictory correlations fail with an
`AuthoringError` that names the conflicting pairs.

The targets of an authored fingerprint are measured on `n_reference` rows generated from it:
they describe your stated intentions as the engine realises them, not a real population.

The same spec as a fluent builder:

```python
b = (ectype.FingerprintBuilder("orders")
     .identifier("order_id")
     .numeric("amount", "gamma", a=2.0, scale=30.0, decimals=2)
     .categorical("channel", {"web": 0.7, "store": 0.3})
     .correlation("amount", "channel", 0.2)
     .constraint("amount > 0"))
orders_fp = b.build(n_reference=5000)
print(b.to_spec()["columns"][1])
```

```text
{'name': 'amount', 'type': 'numeric', 'dist': 'gamma', 'params': {'a': 2.0, 'scale': 30.0}, 'decimals': 2}
```

On the command line:

```python
with open("customers-spec.json", "w") as f:
    json.dump(spec, f)
```

```bash
ectype author customers-spec.json -o customers-authored.dfp --policy strict
```

## LLM-drafted scenarios

You can describe a scenario in plain language and have it turned into a `mutate` request (or a
spec). The model drafts a **specification**, never rows, and nothing runs until you apply the
draft.

```python
from ectype.llm import RuleBasedProvider, ScenarioDraft

draft = ScenarioDraft.from_text(
    "increase income by 10% and set the missing rate of late_payments to 5%",
    fp, provider=RuleBasedProvider())
print(draft.diff_text())
```

```text
draft (mutate) for: increase income by 10% and set the missing rate of late_payments to 5%
  income: mean 42,750 -> 47,025 (x1.1)
  late_payments: missing rate 0 -> 0.05
  note: income: integer-valued column; mutated values are rounded to integers at generation
  note: late_payments: new missingness indicator, independent of all other columns
  status: valid; nothing has been executed (call apply)
```

Review the draft, then apply it explicitly:

```python
if draft.valid:
    applied = draft.apply(fp)            # runs mutate(); returns a ScenarioResult
    print(applied.ok)
print(draft.python_snippet())
```

```text
True
from ectype.scenarios import mutate

result = mutate(fp,
    mean_multiplier={'income': 1.1},
    missing_rate={'late_payments': 0.05},
    seed=0)
print(result.summary())
```

`python_snippet()` gives the equivalent code, so an approved draft can go into a script or a
review without the LLM in the loop.

A request that does not fit the fingerprint is rejected with readable reasons, not guessed at:

```python
bad = ScenarioDraft.from_text("increase salary by 10%", fp, provider=RuleBasedProvider())
print(bad.valid, bad.errors)
```

```text
False ["shift/scale/mean_multiplier: unknown column 'salary'; columns are ['debt', 'income', 'late_payments', 'region']"]
```

### Providers

| Provider | Use |
| --- | --- |
| `RuleBasedProvider` | Deterministic and offline. Understands simple phrasings: "increase/decrease *col* by *n*%", "shift *col* by *n*", "scale *col* by *f*", "set the missing rate of *col* to *n*%", "set the correlation between *a* and *b* to *r*", "set the share of *label* in *col* to *n*%". Used when no LLM is configured. |
| `AnthropicProvider` | Claude through the `anthropic` SDK (`pip install "ectype-data[llm]"`). Handles free-form requests. |

`provider_from_env()` picks one from the environment: `ECTYPE_LLM_PROVIDER=anthropic` selects
`AnthropicProvider` (with the model from `ECTYPE_LLM_MODEL` if set); anything else gives
`RuleBasedProvider`.

```python no-run
import os
from ectype.llm import AnthropicProvider, provider_from_env

# The API key is read from the ANTHROPIC_API_KEY environment variable only.
os.environ["ECTYPE_LLM_PROVIDER"] = "anthropic"
provider = provider_from_env()                    # or AnthropicProvider()
draft = ScenarioDraft.from_text(
    "simulate a recession: incomes 8% lower, more late payments in the south", fp,
    provider=provider)
print(draft.diff_text(), draft.errors)
```

### The safety model

- **No rows reach the model.** The provider receives only `manifest_summary(fp)`: column names,
  logical types, roles, category labels already stored in the fingerprint, and constraint
  expressions. No values, quantiles, moments, targets or sealed data.
- **The key comes from the environment only.** `AnthropicProvider` reads `ANTHROPIC_API_KEY`
  and never logs or echoes it. There is no parameter to pass a key in code.
- **Drafts are validated like hand-written requests.** A mutate draft is dry-run through the
  scenario engine's own checks (unknown columns, out-of-range values, unknown labels,
  correlation feasibility, constraint feasibility); a spec draft goes through the spec
  validator. Problems appear in `draft.errors`.
- **Nothing is applied automatically.** Creating a draft never mutates, builds, generates or
  saves. Only `draft.apply(fp)` does.

You can see exactly what a provider would receive:

```python
from ectype.llm import manifest_summary

summary = manifest_summary(fp)
print(sorted(summary), summary["columns"][2])
```

```text
['columns', 'constraints', 'dataset', 'derived', 'joint_model', 'suggested_constraints', 'temporal'] {'name': 'region', 'type': 'categorical', 'role': 'feature', 'modeled': True, 'labels': ['north', 'south', 'east', 'west']}
```

Note that `draft.diff_text()` shows you stored statistics (such as a mean) so you can judge the
change; that text is built locally and is not sent to the provider.

Next: [Time series](10-time-series.md).
