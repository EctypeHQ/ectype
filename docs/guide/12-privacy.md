# Privacy

This page explains what Ectype does to limit disclosure, how to measure risk on
generated output, and what those measurements show. Read
[what the measurements do and do not show](#what-the-measurements-do-and-do-not-show) before
you share a fingerprint or synthetic data outside a trusted environment.

There are two separate questions:

1. **What does the `.dfp` file reveal?** It stores statistics, not rows. The disclosure policy
   controls how fine those statistics are.
2. **What does the synthetic output reveal?** Generated rows might sit too close to real rows.
   The attack suite measures this empirically.

## Disclosure policies in depth

Every fingerprint is fitted under a policy, and every component that stores a data-derived value
goes through it.

| Control | What it prevents | `strict` | `standard` | `research` |
| --- | --- | --- | --- | --- |
| `min_category_support` | Storing a category seen fewer than k times. Rarer labels are pooled into `__other__` when together they hold at least the minimum of rows; a smaller pool is not stored at all. | 20 | 10 | 1 |
| `quantile_resolution` | Storing a quantile grid fine enough to reconstruct individual values. The grid is also capped at rows ÷ `min_category_support`, so each stored quantile summarises at least that many rows. | 50 | 100 | 1000 |
| `tail_clip` | Storing exact extremes (the largest salary). Tails beyond these levels are modeled parametrically. | 1% / 99% | 0.5% / 99.5% | none |
| `rare_cell_min` | Storing joint cells (combinations) with fewer than k rows. The cells left out of an entry are dropped while together they hold fewer than k rows; from k rows on they are stored as one pooled mass. | 20 | 10 | 1 |
| `significant_digits` | Storing statistics to full precision. | 4 | 6 | 10 |
| `identifiers` | Copying source keys. They are always regenerated. | regenerate | regenerate | regenerate |
| `sensitive` | `research` is flagged sensitive in the manifest and in `inspect`. | no | no | yes |

You can see the policy at work:

```python
import numpy as np
import polars as pl
import ectype

rng = np.random.default_rng(0)
n = 1200
cities = ["Paris", "Lyon", "Nice"] + [f"town_{i}" for i in range(40)]
weights = np.r_[[0.4, 0.3, 0.2], np.full(40, 0.1 / 40)]
people = pl.DataFrame({
    "age": rng.integers(18, 90, n),
    "salary": np.round(np.exp(rng.normal(10.5, 0.6, n)), 0),
    "city": rng.choice(cities, n, p=weights),
    "smoker": rng.random(n) < 0.2,
})
train, holdout = people.head(800), people.tail(400)

for policy in ("strict", "standard", "research"):
    fp = ectype.fit(train, policy=policy)
    d = fp.manifest.disclosure_diagnostics
    print(f"{policy:<9} pooled={d.pooled_categories} warnings={d.warnings}")
```

```text
strict    pooled={'city': 40} warnings=['small table (800 rows): stored quantiles are coarse by policy']
standard  pooled={'city': 30} warnings=['small table (800 rows): stored quantiles are coarse by policy']
research  pooled={} warnings=['research profile: fingerprint is sensitive', 'small table (800 rows): stored quantiles are coarse by policy']
```

Under `strict` and `standard`, the small towns (34 of them, each seen only a handful of times)
become one `__other__` bucket, and the
synthetic data contains the label `__other__` instead of town names. Under `research`, every town
seen at least once is stored. `pooled_categories` is itself a count, so it is stored like every
other count (below): 34 pooled towns read as 30 under `standard` and 40 under `strict`.

### Small counts and remainders

The minimums also govern what happens to the rows they leave out, and every number that
counts rows (ADR-0031):

- **Rows left out are dropped, never rounded up.** When an entry stores some combinations and
  leaves out the ones held by fewer than `rare_cell_min` rows (a conditional table's row, a
  leaf of the chain copula, a transition table), the left-out rows are dropped while together
  they are fewer than the minimum: what is stored for those combinations is what is stored
  when no row holds them. From the minimum on they are stored as one pooled mass, spread
  without regard to which combination holds how many. In the same way, rare labels that
  together hold fewer rows than the minimum leave no `__other__` behind; their rows are
  counted in the kept labels.
- **Every stored count is 0, the total or a multiple of the minimum.** A count below the
  minimum (`max(min_category_support, rare_cell_min)`) is stored as none; a count that falls
  short of its total by less than the minimum is stored as the total; any other count is
  rounded to the nearest multiple of the minimum, halves up. This covers label frequencies,
  shares of empty cells and missing rates, the cells of stored tables, the number of distinct
  values of a column with up to 20 of them, `pooled_categories`, and the support and
  violations of suggested rules. Two stored counts therefore never differ by, or add up to, a
  number below the minimum.
- **Fewer empty cells than the minimum are fitted as none.** Those cells take values drawn
  from the column's own values before the fit, so the fingerprint has no missingness for the
  column and the output has no empty cells in it. A column with fewer values than the minimum
  is fitted as empty.
- **A few rows decide no property.** Fewer rows than the minimum beyond a bound, below zero,
  above one in a column of shares, written with more decimals, not whole, off the step of the
  time of day, or far from the other points of a coordinate pair are treated as none: the
  bound or property is stored as holding, and no such row is generated.
- **Extreme values count by their rank.** The `m - 1` most extreme values on each side of a
  numeric column (`m` the minimum) enter every fitted moment, model family and score only by
  their rank: a value of 1,000,000 among values around 50 has the effect of a value just
  beyond the others. A quantile that keeps at least the minimum of rows beyond it still moves
  when rows cross it, as it does for ordinary rows in the tail.
- **Fresh keys start at a power of ten.** Reference keys and identifiers are generated above
  the largest source key, from the next power of ten (keys up to 1,200 are followed by fresh
  keys from 10,000): the only thing one key decides is how many digits fresh keys have.
- **The number of rows of the table is treated as known** and stored as it is
  (`dataset.source_records`), as are column names and declared types; statistics over at
  least the minimum of rows move a little with any row.

The step at the minimum stays: a combination or label held by exactly the minimum of rows is
stored, one row fewer is not. A label held by the minimum number of rows is generated where
the model's groups each hold at least the minimum of its rows, and otherwise it is not: over
the 30 development tables, 61 of 18,290 stored labels under `standard` (75 of 15,232 under
`strict`) are generated in no row, 0.02% of the rows in the median table; on a table of 148
rows, one label held by 11 rows is generated in no row. Released 0.3.1 already generates some
stored labels in no row on the same tables (35 under `standard`, 44 under `strict`), and so
does `research` on both versions (41 of 37,552); their cause has not been traced (see the
changelog's known limits). A numeric column whose values pass the family's
acceptance test is generated from the fitted family and not from its observed values under
`standard` and `strict`; `research` keeps the observed values. `research` (minimum 1) stores every count as it
is. Under `research` a column of one value plus empty cells is generated as in 0.3.0 and
0.3.1: the value in every row, without its empty cells (under `strict` and `standard` its
empty cells are kept where they and its values both number at least the minimum).
Fingerprints written by versions up to 0.3.1 keep the counts they were written with; fit
again to store them under this rule.

You can also pass a custom `DisclosurePolicySpec` (for example `standard` with
`quantile_resolution=50`). The policy is part of the fingerprint's identity, and comparing
fingerprints fitted under different policies prints a warning.

## Pseudonymised columns

The policy controls above limit how *fine* the stored statistics are. They do not ask what the
values *are*: a contractor's name or phone number that occurs ten times passes
`min_category_support` and would be stored like any category label, and generated as one is. For columns
that look personal, Ectype therefore replaces the labels altogether. The column gets the role
`pseudonym`: it is modeled as a categorical, and every value becomes a stand-in token before
anything is fitted. [Profiling](04-profiling.md#personal-looking-columns) describes what is
detected, the token formats and the overrides.

```python
rng_c = np.random.default_rng(3)
k = 60
w = 1.0 / np.arange(1, k + 1)
who = rng_c.choice(k, n, p=w / w.sum())
clients = people.with_columns(
    pl.Series("client_name", [f"Client {i:02d} Example" for i in who]),
    pl.Series("phone", [f"555-01{i % 10}-{1000 + i}" for i in who]),
)
fp = ectype.fit(clients.head(800), policy="standard")
print({c.name: c.role.value for c in fp.manifest.columns})
out = ectype.Generator(fp).generate(800, seed=0)
real = set(clients["client_name"]) | set(clients["phone"])
print(len(real & (set(out["client_name"]) | set(out["phone"]))))
print(out.select("client_name", "phone").head(3))
```

```text
{'age': 'feature', 'salary': 'feature', 'city': 'feature', 'smoker': 'feature', 'client_name': 'pseudonym', 'phone': 'pseudonym'}
0
shape: (3, 2)
┌──────────────────────┬──────────────┐
│ client_name          ┆ phone        │
│ ---                  ┆ ---          │
│ str                  ┆ str          │
╞══════════════════════╪══════════════╡
│ client_name_jnct_029 ┆ 391-359-1287 │
│ client_name_jnct_004 ┆ 239-766-5633 │
│ client_name_jnct_003 ┆ 905-855-0363 │
└──────────────────────┴──────────────┘
```

What this does for the two questions at the top of the page:

- **The `.dfp` file** holds no value of a pseudonymised column: not in the model, the targets,
  the diagnostics or the schema. It holds the tokens, how often each level occurs (rare levels
  pooled as usual) and how the levels relate to other columns. No map from real values to tokens
  is stored, and tokens are not computed from the values they replace, so there is nothing to
  reverse or to brute-force.
- **The synthetic output** carries the same tokens. A token never equals a value of the source
  column. Rows whose value is rare (pooled by the policy) carry fresh stand-ins of the same
  style. How many there are and how many rows each gets follow from the pooled share and the
  policy alone, so they show nothing about the rare values that the pooled share did not;
  `Profiler(rare_stand_ins="pool")` writes such rows as `__other__`.

**E-mail addresses that are identifiers** (one per row) are generated as fresh addresses whose
local parts keep only the lengths of their letter and digit runs and their case. By default
nothing about the domains is stored: every generated address is at one reserved domain
(`example.com`), as in 0.1.0. `Profiler(email_domains="providers")` (CLI
`--email-domains providers`) keeps a domain when it is a public mail provider (`gmail.com`,
`outlook.com`, ...) that at least `min_category_support` distinct addresses use, with its
share; every other domain (an employer, a school, a private domain) is replaced by a stand-in
under `example.com`, keeping its share when enough addresses use it. The fingerprint then
holds which public providers the source uses and their shares, which a default fit does not.

The default applies under `strict` and `standard` and under custom policies. `research` keeps
real labels and notes on the column that it looks personal; opt in with
`overrides={"client_name": {"role": "pseudonym"}}`.

`run_privacy_suite` leaves pseudonymised columns out of the attacks, as it does identifiers,
and lists them in `report.notes`: their synthetic values cannot match a real row, and counting
them would only add the same mismatch to every distance. When you pass synthetic rows directly
instead of a fingerprint, name such columns in `exclude`.

```python
report = ectype.run_privacy_suite(fp, clients.head(800), clients.tail(400), seed=0)
print(report.risk_level, [n for n in report.notes if "pseudonymised" in n])
```

```text
low ["pseudonymised columns not attacked (synthetic rows carry stand-in tokens, never source values): ['client_name', 'phone']"]
```

**Pseudonymised is not anonymous.** The token hides the label, not the statistics. The
fingerprint and the output still show that one party accounts for 4% of the rows and works in
one district only; someone who knows the data may recognise that party under any token. Rare
levels are pooled by the policy, which protects the long tail, but a column's largest levels
are exactly the ones a pseudonym keeps. If a level must not be recognisable at all, exclude the
column or coarsen it before fitting.

## Reference keys and entity tables

Two more things are decided by what a column *is*, not by how often its values occur.

**Reference keys.** A key to another record that repeats on a few rows (a parent record, an
order number on its lines) would carry real key values into the output if it were modeled as a
number. Such a column gets the role `reference`
([Profiling](04-profiling.md#reference-keys)): its keys are replaced by group sizes before
anything is fitted, so the `.dfp` holds no key value, and generated keys are fresh ones above
the source's (or tokens, for text keys). `run_privacy_suite` leaves these columns out of the
attacks, like identifiers. What is stored and reproduced is the distribution of group sizes
and its relation to the other columns: a parent that holds a large share of the rows shows as
a group of about that size (the very largest sizes are clipped by the policy, like any
extreme). Detection is by column name (`id`, `key`, `ref`, ...) and by how the values repeat, and
it is conservative; give the role to a key the detector missed with
`{"role": "reference"}`.

**Entity tables.** For an [entity group](04-profiling.md#entity-groups) the fingerprint stores
a table: for each kept value of the key column, the value of each attribute. An entry is
stored only when `min_category_support` rows hold that pair, and the entries of one key only
as far as that many rows hold all of them together, so nothing in the table stands for fewer
rows than a category label does. Rare entities have no entry. For pseudonymised columns the
table holds the stand-in tokens. What the table adds to the file is exactness: which kept
levels of several columns belong to one entity. If that link itself must not be shared, fit
with `structure="off"`.

## Coordinates

A precise location can be a home. When a latitude and a longitude are modelled as one place
([Profiling](04-profiling.md#coordinates)), the fingerprint stores a tiling of the points into
cells, and what it stores is set by the policy:

| | `strict` | `standard` | `research` |
| --- | --- | --- | --- |
| rows in a cell, at least | 24 | 12 | 6 |
| rows a cell's density describes, at least | 20 | 10 | 5 |
| a cell's mean is rounded to (counted on the extent of the points) | 4 significant digits | 6 | 10 |

A cell stores its share of the rows, the mean and the spread of its rows and their
correlation; the tree that divides the points stores, for each split, a number in the gap
between two rows, never a row's value. The box the cells cover is the range of the points
rounded outward to one digit of its extent, so no extreme is stored either.

What the generated points show is the density of the cells: a town is where it is, and a
region with many rows has many generated points. What they do not show:

- **A single location.** Rows that lie far from the others of their cell (beyond three robust
  standard deviations) take no part in its density, so an isolated home is not where its
  cell's points are drawn.
- **Exact source points.** A coordinate with few decimals repeats, and a generated point can
  equal a source location by chance. Each cell's density is widened by four steps of the
  source's precision, so that a generated row equals a source location no more often than a
  fresh row of the same population does, for locations held by fewer rows than the policy
  minimum (the tests check this on a table at two decimals, under each policy, and under
  `strict` and `standard` for all locations together). Coordinates with six decimals are not reproduced at all, with one
  exception: a location that at least `min_category_support` rows share (a bike dock, a
  station, a point a publisher snaps records to) is kept as it is, like a category label
  held by that many rows.

`coordinates="off"` restores the earlier model, which describes each coordinate by its own
marginal; it spreads generated points more widely, including where no source point lies.

## Run the attack suite

`run_privacy_suite` generates a synthetic sample and runs three attacks against it, using real
rows the profiler saw (`train`, the "members") and real rows it did not see (`holdout`):

| Attack | Question | Value when the attack finds nothing |
| --- | --- | --- |
| Distance to closest record (DCR) | Are synthetic rows closer to training rows than to unseen rows? Includes exact-match rates. | ratio ≈ 1, closer-to-train share ≈ 0.5 |
| Membership inference (MIA) | Can an attacker tell members from non-members by their distance to the synthetic data? | AUC ≈ 0.5, advantage ≈ 0 |
| Attribute inference | Does a nearest-neighbour model trained on synthetic data predict a sensitive column better for members than for non-members? | gap ≈ 0 |

```python
fp = ectype.fit(train, policy="standard")
report = ectype.run_privacy_suite(fp, train, holdout,
                              sensitive=["salary", "smoker"], quasi_ids=["age", "city"], seed=0)
print(report.summary())
report.to_html("privacy.html")
```

```text
Privacy attack report: risk LOW (train=800, holdout=400, synthetic=800)
  membership inference: AUC 0.517 [0.482, 0.560], advantage 0.073
  DCR: median train/holdout ratio 0.956, closer-to-train share 0.519, exact matches 0.00% (holdout baseline 0.00%)
  exact matches, full frames: None of the 800 synthetic rows equals a training row on the compared columns. At this sample size, copies of rare training rows would be detected at a rate of about 4.778% of synthetic rows or more.
  attribute 'salary': member acc 0.102, non-member 0.070, baseline 0.117, gap +0.032
  attribute 'smoker': member acc 0.680, non-member 0.652, baseline 0.790, gap +0.028
  Note: These are empirical attack results against one synthetic sample, not formal privacy guarantees: a distance-based membership test against a holdout, checks for copied rows and an attribute-inference test, each with a detection limit. They can show a problem and cannot prove its absence: a low risk level means that these attacks found none. Only a differential-privacy mechanism with stated adjacency, budget and accounting gives a formal guarantee.
```

Every indicator is near the value it has when the attack finds nothing: the AUC interval
contains 0.5, and synthetic rows are as close to unseen rows as to training rows. That is what
these attacks can show: they found no signal in this sample, which is not proof that there is
none.

| Option | Meaning |
| --- | --- |
| `fp_or_generator` | A fingerprint or a `Generator`. |
| `train`, `holdout` | Real rows used for fitting, and real rows that were not. Holdout must not overlap train. |
| `sensitive`, `quasi_ids` | Columns for the attribute-inference attack. |
| `n_synthetic` | Synthetic rows to generate (default: as many as `train`). |
| `max_rows` | Every side is subsampled to at most this many rows (default 5000). |
| `n_bootstrap` | Bootstrap and permutation rounds for confidence intervals. |
| `exclude` | Columns to leave out, such as identifiers. |

### Reading the risk level

`report.risk_level` is `low`, `elevated` or `high`: the worst level reached by any single
indicator. `report.risk_reasons` lists the indicators above `low`, each with its value and the
threshold it crossed; it is empty when the level is `low`:

```python
print(report.risk_level, report.risk_reasons)
```

```text
low []
```

| Indicator | Elevated if | High if |
| --- | --- | --- |
| MIA AUC (only when its 95% CI excludes 0.5) | ≥ 0.60 | ≥ 0.70 |
| MIA advantage (only above its permutation null) | ≥ 0.15 | ≥ 0.30 |
| Excess exact-match rate (train minus holdout) | ≥ 0.01 | ≥ 0.05 |
| Exact matches beyond chance (full frames, one-sided p < 0.001) | any | ≥ 0.01 |
| DCR closer-to-train share | ≥ 0.60 | ≥ 0.75 |
| DCR median ratio (train / holdout) | ≤ 0.85 | ≤ 0.50 |
| Attribute-inference accuracy gap | ≥ 0.10 | ≥ 0.25 |

The confidence-interval and permutation conditions stop small-sample noise on tiny tables from
raising the level on its own.

### Exact matches

On tables with few columns and small category sets, many synthetic rows equal some real row
by chance, and they equal unseen holdout rows about as often as training rows. The suite
therefore judges exact matches against chance, in two ways:

- The excess exact-match rate compares the synthetic rows with train and holdout references
  of the same size (the larger side is subsampled).
- The full-frame check compares every synthetic row with every train and every holdout row.
  It counts the synthetic rows equal to a training row and the number expected without any
  copying, given how often those rows occur among all real rows. Only a count significantly
  above that expectation (one-sided p < 0.001, z > 3.090) is reported as "beyond chance",
  together with the estimated share of copied rows. Subsampling would hide rare copies, so
  this check does not subsample.

The level is strict on purpose. The report is meant to be run often, and at p < 0.01 a
generator that copies nothing would be rated "elevated" in about one report in a hundred; at
p < 0.001 that is about one in a thousand, and fewer in practice because the variance used is
conservative. The price is a smallest detectable copy rate 22% to 45% higher at the same
sample size (measured on fabricated tables of 40,000 training rows: 0.20% of copied rows at
40,000 synthetic rows, 0.026% at 400,000, 0.013% at 1,000,000).

Between the two levels the report says what it saw without raising anything. When the count
is significant at p < 0.01 but not at p < 0.001 (z between 2.326 and 3.090), the indicator
stays unset and the risk level does not change, but the statement says that the count is more
than chance would usually give and not enough to call, and suggests a number of synthetic
rows at which copies of the estimated size would be found nine times in ten (at most
10,000,000; a larger need is named, not suggested). In the JSON this is
`exact_match_suggestive` and `exact_match_suggested_n_synthetic`. Run the suite again with
that `n_synthetic` to settle it. A generator that copies nothing lands in this band in at most
about one report in a hundred, and less often when only a few rows equal a real row by chance
(measured on fabricated tables).

Values are compared as stored, without rounding, on every attacked column. Identifier,
reference-key, excluded and pseudonymised columns are left out, as for the other attacks.
`report.summary()` says in one sentence how many synthetic rows matched, how many matches
chance explains, and the smallest copy rate this sample size can detect. Copies are easier to
detect in a larger sample: pass `n_synthetic` (for example ten times the training rows) when
rare copies matter. Copies of rows that recur among real records cannot be told apart from
chance, and they disclose little about any one record.

For contrast, here is what a leaky "generator" looks like: one that copies training rows.

```python
leaky = train.sample(800, seed=1)
from ectype.privacy import membership_inference, nn_distance_ratio

mia = membership_inference(train, holdout, leaky, seed=0)
dcr = nn_distance_ratio(train, holdout, leaky, seed=0)
print(round(mia.auc, 3), round(dcr.closer_to_train_share, 3))
```

```text
1.0 0.756
```

Copying rows gives a perfect membership AUC. The same attacks on the fingerprint's output gave
0.517.

## What the measurements do and do not show

Ectype measured with outside tools, Anonymeter and NIST SDNist, on the benchmark tables is in
[privacy reference points](../results/privacy-reference.md).

- **Empirical, not formal.** A `low` risk level means these specific attacks did not succeed
  against one synthetic sample. Stronger attacks may succeed. The membership score is the
  result of one attack, a distance-based membership test against a holdout, and the exact-match
  checks look for copied rows; each has a detection limit (the report states the one for
  copies). They can show a problem and cannot prove its absence.
- **The attacks look at output, not at the artifact.** They do not measure what the `.dfp`
  itself discloses: exact extremes when the tail clip is `(0, 1)`, or categories and cells with
  support 1 under `research`. In the [frontier study](../results/frontier.md), `research`
  fingerprints showed no measurable membership signal against these attacks, yet they store
  values seen once. That is why `research` is flagged sensitive.
- **Small tables.** A fingerprint of a few hundred rows describes those rows closely, however
  coarse the policy. The policy coarsens more for small tables and warns, but it cannot make a
  small table safe to describe.
- **Policies are not differential privacy.** No policy gives an ε, and the artifact never claims
  one.
- **Reference keys are detected by column name and repeat pattern only.** A repeating key
  called `batch` or `case` is modeled as a number or a category, and its values can appear in
  the output. Check the roles and opt it in with `{"role": "reference"}`.
- **Personal data is detected by column name and value format only.** A column the detector
  misses is treated like any other: under `standard` its labels are stored and generated once
  they occur ten times. Check the roles of every new table (`fp.manifest.columns`) and opt
  columns in with `{"role": "pseudonym"}`. Free text that mentions people is excluded as text,
  not pseudonymised.

## Differential-privacy building blocks

The `ectype.privacy` package contains tested DP mechanisms and a privacy accountant, for
releasing statistics with a stated budget in your own pipeline. They are separate from the
disclosure policies: a fingerprint fitted with `strict`, `standard` or `research` is not
differentially private.

| Function | Mechanism |
| --- | --- |
| `dp_categorical(counts, epsilon, rng)` | ε-DP category probabilities: Laplace(1/ε) noise on histogram counts. The category list must be public. |
| `dp_quantiles(x, levels, epsilon, bounds, rng)` | ε-DP quantiles from a noisy histogram over public `bounds`. |
| `dp_correlation(z, epsilon, rng, delta=...)` | (ε, δ)-DP correlation matrix of latent scores, with rows clipped in L2 norm and the analytic Gaussian mechanism. |
| `PrivacyAccountant(epsilon, delta)` | Basic sequential composition: ε and δ add up. A spend that would exceed the budget raises `BudgetExceededError` before anything is released. |

All mechanisms assume add/remove-one-row adjacency, with the row count treated as public.

```python
from ectype.privacy import PrivacyAccountant, BudgetExceededError, dp_categorical, dp_quantiles

acct = PrivacyAccountant(epsilon=1.0)
gen = np.random.default_rng(42)
counts = train["city"].value_counts().sort("city")["count"].to_numpy()
probs = dp_categorical(counts, 0.5, gen, accountant=acct, label="city")
q = dp_quantiles(train["age"].to_numpy().astype(float), np.array([0.25, 0.5, 0.75]), 0.4,
                 (18.0, 90.0), gen, accountant=acct, label="age quartiles")
print(np.round(q, 1), acct.spent_epsilon, acct.remaining_epsilon)
try:
    dp_categorical(counts, 0.5, gen, accountant=acct, label="one too many")
except BudgetExceededError as e:
    print("refused:", e)
```

```text
[36.7 55.  73.1] 0.9 0.09999999999999998
refused: privacy budget exceeded by 'one too many': spent ε=0.9, δ=0; requested ε=0.5, δ=0; budget ε=1, δ=0
```

## Recommendations

- Share with `strict` unless you need finer resolution. In the frontier study it cost at most
  three points of holdout pass rate for 10–15% smaller files.
- Treat `research` fingerprints like the source data: keep them inside the trusted environment.
- Exclude or override columns you would not share: free text, quasi-identifiers you do not need,
  exact dates where a month would do.
- Read the column roles after the first fit. Names, phone numbers and addresses should show the
  role `pseudonym` (or `identifier`, or `excluded`); give the role to any the detector missed.
- Run `run_privacy_suite` on the output you intend to share, with a real holdout, and keep the
  report with the data.
- Watch the warnings: "small table" and `pooled_categories` tell you how much the policy had to
  coarsen.
- If you need a formal guarantee, these tools do not provide one yet.

Next: [SQL and scale](13-sql-and-scale.md).
