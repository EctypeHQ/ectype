# ADR-0009: Format 0.4.0 (orderings represented by dependence)

**Status:** Accepted (2026-11-26). Amends the detection rules of [ADR-0005](0005-structural-transforms.md) (items 7, 9 and 10) and adds to its format.

**Amended by [ADR-0015](0015-defaults-and-dirty-data.md):** how many out-of-order rows an unconfirmed ordering may have is now the shared rule of that ADR (0.5% wherever they are, up to 2% when they are isolated).

## Context
ADR-0005 models an ordering `lo <= hi` as a `difference` transform, `hi = lo + delta` with the hidden `delta >= 0` modeled in place of `hi`. `structure="auto"` adopted one for a suggested ordering that no source row breaks, and for every confirmed ordering. A real table with five date columns showed that "never violated" is the wrong test. For each pair: the share of rows in order, the share with a zero gap, and the Spearman correlation of the base with the gap and with the target.

| base → target | in order | gap = 0 | Spearman(base, gap) | Spearman(base, target) |
| --- | --- | --- | --- | --- |
| applied → issue | 0.9997 | 0.514 | +0.65 | +1.00 |
| issue → status | 1.0000 | 0.003 | −0.83 | +0.81 |
| issue → expires | 0.9992 | 0.005 | −0.11 | +0.97 |
| issue → completed | 0.9981 | 0.008 | +0.00 | +1.00 |
| applied → completed | 0.9988 | 0.006 | +0.18 | +1.00 |

- **The one transform adopted was the worst candidate.** Only `issue <= status` holds on every row, so only `status = issue + delta` was modeled. But `status` is roughly `max(issue, a fixed migration date) + small lag`: for every older record the gap is the migration date minus `issue`, a function of the base. The joint model keeps a rank correlation of that, not the function, and what it misses lands in the target on the scale of the gap: synthetic `status` ran from 1983 to 2046 against 2007 to 2026, and a classifier told that single column from the real one with an AUC of 0.85 to 0.91.
- **The good candidates were refused.** The gaps of the other pairs have little to do with their base, but 0.03 to 0.2% of the rows are out of order (typing errors), so none qualified. Modeled separately, 37% of the synthetic rows had `issue < applied` under the Gaussian copula (9% under the chain copula), against 0.03%.
- **With `structure="off"`** the `status` marginal was right and 20% of the rows broke `status >= issue` (3.5% with the chain copula). Confirming the constraint would enforce it by rejection, which is the distortion ADR-0005 set out to remove.

## Decision
`FORMAT_VERSION` is now **0.4.0**. An ordering is represented by what the data says about its gap, and guaranteed by what the user (or the data) says about the ordering. These are separate questions.

### 1. A difference is used when it does not distort its target
`profiling.structure.gap_dependence` simulates what the transform would do. For `target = base + sign * gap`:

1. the pair `(base, gap)` is given the dependence a rank correlation can carry, a bivariate Gaussian copula fitted to the normal scores of the two (ties broken at random);
2. gaps are drawn from it for the observed bases (4 replicates, at most 50,000 rows);
3. `target_ks` is the Kolmogorov-Smirnov distance between the rebuilt targets `base + sign * gap'` and the real ones.

The transform is used when `target_ks <= 0.03 + 1 / sqrt(rows)` (at most 0.15). 0.03 is the distance beyond which `profiling.univariate` rejects a marginal model (`KS_STAT_MAX`): a representation that puts the target further from the data than any accepted marginal may is not a better model of it. `1 / sqrt(rows)` is the sampling noise of the statistic (measured: up to 0.9 / sqrt(rows) when the gap is as wide as the base).

**Why not a threshold on Spearman(base, gap).** The task is to tell `applied → issue` (+0.65, harmless) from `issue → status` (−0.83, ruinous), and neither a threshold nor a comparison with Spearman(base, target) does it with a margin: 0.65 against 0.83, and 0.83 against 0.81. The correlation measures the wrong thing twice over.

- *It ignores scale.* A gap that is small against the spread of its target cannot hurt the target however dependent it is. `hi = lo * (1 + U)` has a gap correlated at +0.75 with its base and a `target_ks` of 0.016; `applied → issue` has +0.65 and 0.005.
- *It ignores shape.* A gap with a U-shaped dependence on its base has a correlation of 0 and a `target_ks` of 0.05, which a rank-correlation model cannot repair.

The statistic is the harm itself, in the unit the rest of the engine uses for a marginal. Measured on fabricated data (4,000 rows unless noted):

| relationship | Spearman(base, gap) | `target_ks` | limit | used |
| --- | --- | --- | --- | --- |
| `end = start + gamma` (independent) | 0.00 | 0.004 | 0.046 | yes |
| `last = signup + U(0, 50)`, signup `U(0, 50)` | −0.01 | 0.012 | 0.046 | yes |
| `hi = lo * (1 + U(0, 1))` | +0.75 | 0.016 | 0.046 | yes |
| `issue = applied + gap` (permit table, 20,000 rows) | +0.65 | 0.005 | 0.037 | yes |
| `issue = status − gap` (permit table, the other direction of the last row) | −0.66 | 0.061 | 0.037 | no |
| gap `= 40 |x|` (U-shaped) | −0.01 | 0.051 | 0.046 | no |
| `y = max(x, 50) + lag` | −0.84 | 0.233 | 0.046 | no |
| `status = issue + gap` (permit table, 20,000 rows) | −0.79 | 0.253 | 0.037 | no |

The Gaussian copula in the statistic is the least any joint model here keeps of a pair, so the test is conservative for the richer ones. The criterion is applied per direction (`hi = lo + delta`, then `lo = hi − delta`), after the structural checks of ADR-0005 (target free, no cycle, compatible nulls), and it **applies to confirmed orderings too**: confirming an ordering says that it must hold, not that its gap is independent of its base. `diagnostics["structure"]` records `gap_spearman`, `target_spearman` and `target_ks` for every applied difference, and the reason for every direction that was refused.

### 2. A few out-of-order rows: a signed difference
In auto mode an unconfirmed ordering that at most **0.5%** of the rows break (`AUTO_MAX_VIOLATION`; more than none) is a candidate too. The profiler's suggestions stop at 0.1% of violations, so `plan_structure` scans the pairs of modelable columns itself (at most 1,250 pairs, the budget of the suggestions) and asks for the same evidence as for a suggestion: the chance of so few out-of-order rows between unrelated columns (independent draws of the two; Bonferroni over the candidates screened) is below 0.01, `|Spearman| >= 0.3`, and the columns overlap (`P(lo > hi) >= 0.1` for independent draws). A pair that passes section 1 becomes a `difference` with the new parameter **`signed: true`**:

- the latent is `sign * (target − base)` as it is, negative for the out-of-order rows (no clamp), and its schema has no lower bound;
- nothing else changes: the latent's marginal, encoding and slot in the joint model are fitted as for any column. In practice the marginal is `mixed` (ADR-0007): the zero gaps and the recurring terms are atoms, the rest is the slab.

**Why 0.5%.** It is the lower tail-clip level of the standard policy, so on the whole column the out-of-order gaps lie in the clipped tail, below the first quantile a marginal may store. It is 2.5 times the largest rate in the table above. And beyond it the rows are no longer noise around an ordering: a relationship one row in a hundred breaks is for the user to judge, by confirming it (the rows are then repaired) or not.

**Disclosure.** No new statistic is stored. The gap is fitted like any source column, so the policy's rules hold for it as they are: a stored quantile has `min_category_support` rows beyond it, an atom that many rows on it, tails are clipped and extrapolated, values are coarsened. On the fabricated table the gap with 6 out-of-order rows in 20,000 stores no negative value at all; the gap of `expires`, whose slab holds 7% of the rows (the rest are atoms at 180 and 365 days) and 16 out-of-order ones, stores one negative quantile, with 10 rows below it. The magnitudes of the out-of-order gaps are therefore not reproduced where they are rare, by design: the tail generates small negative gaps at about the right rate. The violation rate, the two correlations and the distance in the diagnostics are coarsened aggregates over all rows.

**Reproduce or clamp.** An unconfirmed ordering is evidence about the data, and the data has out-of-order rows: synthetic output **reproduces** them, at a rate close to the source's. The rate is not a fitted parameter. It comes from the lower tail of the gap's marginal, which the policy resolves no finer than its tail-clip level, so it is within a few tenths of a percentage point of the source's, not equal to it. A **confirmed** ordering is a statement of the user: the transform is not signed, source rows that break it are clamped to `delta = 0` at the fit (counted, as before), and no synthetic row breaks it.

A strict suggestion with violations and no out-of-order row (`lo < hi` with a few ties) is the ordering `lo <= hi` holding on every row; it is treated as such.

### 3. An ordering that holds but gets no transform: the truncated redraw
`model.orderings` (new, default `[]`) lists `OrderingSpec {target, lower, upper, method, strict, source, constraints}`: `target` is at least every `lower` column and at most every `upper` column. The target is a modeled feature that **keeps its marginal** and its slot in the joint model. Right after decoding, in one pass with the transforms and in dependency order, a row that breaks the ordering gets a new target value (`profiling.structure.redraw`, method `reflect`):

- with `h = P(X < L)` for the bound `L` and `u = F(value)`, the new level is `h + s (h − u)`, `s = min(1, (1 − h) / h)`, and the new value is the marginal's quantile there;
- that is a value of the target's marginal truncated to `[L, max]`, as far inside the bound as the old one was outside (squeezed where there is less room above than below);
- the bound is first moved onto the lattice the target is written on (whole days, the column's decimals), past the bound itself when `strict`;
- an upper bound is the mirror image; rows that satisfy the ordering, and nulls, are not touched.

The map uses no random numbers and is idempotent, so chunked, parallel and repeated generation are unaffected, and `Generator.rejection_mask` applies it too.

An ordering gets one when it is confirmed, or when in auto mode it qualifies as before (a suggestion without violations, confidence >= 0.99, `|Spearman| >= 0.3`, overlap >= 0.1), and no difference was planned for it: section 1 refused both directions, or the target was taken, a cycle would arise, or the nulls do not fit. The larger side is redrawn; the smaller one when the larger is computed by a transform. Several bounds on one target share a spec. Orderings are planned after all transforms, so a column is never both computed and redrawn.

**Should an unconfirmed ordering be enforced?** Under `structure="auto"`, yes, and only there. ADR-0005 already made an unconfirmed ordering hold in the output whenever it met the auto criteria, by modeling it as a difference. The set of orderings auto guarantees is unchanged; what changed is how each is represented. `"confirmed"` enforces confirmed orderings only, and `"off"` nothing (confirmed constraints are then enforced by rejection, as in 0.2). An ordering with out-of-order rows (section 2) whose difference is refused is not enforced: the data does not keep it.

**Against `generation.enforce`.** Up to 0.3 the generator had two ways to make a row satisfy a constraint.

- *Rejection* (`violation_masks`) drops the row and draws another. It conditions every column on the constraint, thins one tail of each side, and costs candidates: 28% of them for `issue <= status` under the Gaussian copula.
- *Repair* (`apply_repairs`) clamps a column to a constant bound (`col >= 0`). It does not handle a bound that is another column, and pushed onto the bound every repaired row becomes a tie.

The redraw is a repair for a column bound that keeps the row, changes one value, and leaves no pile of ties. It is recorded with the model, not as an `enforcement` of a constraint, because auto mode needs it for orderings nobody confirmed, and it has to run in dependency order with the transforms (the bound may be computed by one). Every hard constraint is still checked on every row afterwards, so a confirmed ordering has the rejection of ADR-0005 as its safety net (it rejects about nothing).

**Why reflect, and not a fresh draw from the truncated marginal.** Measured on the fabricated permit table (20,000 rows; `status` against `issue`, 27.6% of the rows to repair under the Gaussian copula and 9.1% under the chain copula):

| repair | KS(`status`), Gaussian | KS(`status`), chain | rows with `status = issue` added (Gaussian, chain) |
| --- | --- | --- | --- |
| none | 0.005 | 0.005 | none (the ordering is broken) |
| push onto the bound | 0.055 | 0.006 | 27.6%, 9.1%: every repaired row |
| **reflect** | **0.095** | **0.007** | 0.1%, 0.4% |
| uniform draw on `[F(L), 1]` | 0.141 | 0.035 | 0.0%, 0.0% |

(Both columns modeled separately, `structure="off"`, and the repair applied to the output; 1.8% of the source rows have `status = issue`.) Any method that only moves the rows that break the ordering moves them up, by at least the distance to the bound: 0.055 is a floor for the Gaussian copula on this table, and it is reached only by turning a quarter of the rows into ties. A uniform draw throws a row that was a week early anywhere in the remaining range. Reflecting keeps it a week late.

### Schema (`manifest.schema.json`)
1. **`ModelSection.orderings`** (new, default `[]`): a list of `OrderingSpec`. `method` is closed: a reader rejects an ordering whose method it does not know at compile time, as it rejects an ordering on an unknown column, on a column a transform computes, with no bound, with a second spec for the same target, or in a cycle with the transforms.
2. **`difference.params.signed`** (new, optional): `true` when the latent may be negative. The rebuilt latent schema then has `min_value = null`.
3. **A manifest that declares a version below 0.4.0 may carry neither**; such a file is mislabeled and is rejected.

### Compatibility
- **A 0.4 reader loads 0.3 files unchanged**: `model.orderings` defaults to `[]`, and a difference without `signed` is the difference of ADR-0005.
- **A 0.3 reader** treats 0.4 as a newer minor version. It strips `model.orderings` with a `UserWarning` and generates without the redraw: the target has its marginal, an unconfirmed ordering is simply not enforced, and a confirmed one is enforced by rejection. It refuses to compile a file with a `signed` difference (an unknown parameter), as ADR-0005 requires of new transform semantics.
- **Scenario operations.** `mutate` keeps `model.orderings`; the redraw uses the target's marginal as mutated. The gap of a signed difference may be moved below zero by `mutate` and by `calibrate` (it guarantees no ordering), and `Structure.implies` does not count it. `merge` keeps an ordering that every component enforces on a column the mixture models directly, and says so when it drops one.

## Consequences
**The fabricated permit table** (`tests/statistical/test_date_ordering.py`; 20,000 rows, `Profiler(seed=0)`, `generate(20000, seed=1)`). Out-of-order rates of the source: `applied > issue` 0.03%, `issue > expires` 0.08%, `issue > completed` 0.21%, `issue > status` 0.

| | Gaussian, before | Gaussian, after | chain, before | chain, after |
| --- | --- | --- | --- | --- |
| modeled as a difference | `status` | `issue`, `completed`, `expires` (signed) | `status` | `issue`, `completed`, `expires` (signed) |
| `applied > issue` | 43.1% | 0.11% | 2.5% | 0.10% |
| `issue > expires` | 17.5% | 0.10% | 0.4% | 0.11% |
| `issue > completed` | 19.8% | 0.25% | 3.3% | 0.30% |
| `issue > status` | 0 | 0 | 0 | 0 |
| KS(`status`) | 0.246 | 0.094 | 0.103 | 0.011 |
| earliest `status` (source: 2007-03-15) | 1981-12-23 | 2007-03-15 | 2004-10-24 | 2007-03-15 |
| KS of the other four dates | <= 0.006 | <= 0.008 | <= 0.007 | <= 0.007 |

For comparison, `structure="off"` gives KS(`status`) 0.005 with 27.6% (Gaussian) and 9.1% (chain) of the rows breaking `issue <= status`.

**What is not solved.** With the Gaussian copula `status` is still at KS 0.094. That copula cannot hold "equal to `issue` after the migration date, unrelated to it before", so it draws `status` before `issue` in 28% of the rows, and no repair of those rows alone gets below 0.055. The chain copula breaks the ordering in 9% of the rows and ends at 0.011. (The chain copula has a fault of its own on this table, older than this change and untouched by it: it generates `status = issue` in 23% of the rows, against 1.8%.) A transform for a floored target, `target = max(base, floor) + delta`, would model this relationship for any joint model; it is not part of this change.

**Behaviour changes for existing fingerprints** (fit again to get them; stored fingerprints generate as before).

- A confirmed ordering whose gap depends on its base is no longer a difference. Either the other direction is used (for `a <= b` with an unrelated `b` far above `a`, `a = b − delta` instead of `b = a + delta`, which smeared `b` over the range of `a`), or the ordering is enforced by redraw and its target keeps its marginal. `mutate` and `calibrate` then act on that column directly, not on a gap.
- A confirmed ordering whose difference could not be planned (target taken, cycle, nulls) is redrawn first and rejected only as a safety net: acceptance rates go up.
- In auto mode, orderings with up to 0.5% of out-of-order rows are now modeled, and a strict suggestion broken only by ties counts as holding.
- Where nothing of this applies the fitted model is the same. Content hashes change with the format version and the diagnostics.

**Golden file.** Generated bytes are unchanged (the golden Parquet and CSV hashes are identical); the golden fingerprint hash was re-recorded for the format version.

**Open.** A redraw does not report how many rows it changed (decoding has no channel for it); the generation manifest shows 0 violations for the constraint and the plan notes name the redraw. `TARGET_KS_NOISE` and the 0.15 cap were set on the cases above, not derived.

## Addendum (2026-11-26): a chain is rooted where every ordering can be modeled
On the real table the planner modeled `applied` as `expires − gap`. Nothing tied `issue` to `expires` any more, and 7.8% of the synthetic rows had `expires < issue` under the Gaussian copula (1.2% under the chain copula; 0.08% in the source).

The plan has this shape whenever a difference is refused in the middle of a chain. `issue = applied + gap` is planned first. If `expires = issue + gap` is then refused (section 1, or the null patterns), the other direction, `issue = expires − gap`, is refused as well, because `issue` is already computed. The longer ordering `applied <= expires` is tried next, and whichever direction fits makes `applied` and `expires` functions of each other with a gap of their own. A fabricated table reproduces the plan: licences that all expire at the end of a five-year cycle, so that `expires` has a calendar of its own which `issue + gap` would smear (`target_ks` 0.083 against a limit of 0.037).

When no direction of an ordering is free and fits, the planner now tries to **turn around the difference that is in the way** (`_Planner._turn`): `issue = applied + gap` becomes `applied = issue − gap`, which frees `issue` for `issue = expires − gap`. It does so only when both differences pass every check in the new direction (null patterns, section 1, no cycle) and the old base is not computed itself. The chain is then rooted at `expires` and each of its orderings is modeled. A plan in which the natural direction fits is unchanged.

Not verified on the real table: the fabricated table reproduces the plan, not the 7.8% (its gaps to `expires` are years long, so the two-gap plan broke the ordering in 0.06% of its rows; turned, in none). If `expires = issue + gap` was refused there for another reason than distortion, `manifest.diagnostics["structure"]["not_selected"]` names it in the entry for `issue <= expires`.
