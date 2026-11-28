# ADR-0025: Scenarios keep the structure every input shares, and say what they did

**Status:** Proposed (2026-11-27), for 0.2. Changes what `merge`, `interpolate` and `mutate` accept and record; adds the joint kind `mixture_of_structured_fingerprints` and optional keys in the component sections of a merged fingerprint (see *Format*). Builds on [ADR-0005](0005-structural-transforms.md), [ADR-0009](0009-orderings-by-dependence.md), [ADR-0011](0011-functional-columns.md), [ADR-0012](0012-weekly-calendars.md), [ADR-0013](0013-entity-groups.md), [ADR-0014](0014-sums-and-shares.md), [ADR-0017](0017-coordinate-pairs.md), [ADR-0018](0018-time-of-day.md), [ADR-0019](0019-identifier-and-stand-in-shapes.md), [ADR-0021](0021-near-copies.md) and [ADR-0022](0022-single-column-realism.md).

## Context

A team building agent tools on `mutate` and `merge` measured the scenario functions of 0.1.0 and found gaps. This record takes them one at a time. Each was first reproduced on the 0.2 branch, on fabricated tables, before it was changed.

## 1. A merge keeps a relationship that every input holds

**Before.** `merge` refused fingerprints with entity groups, sums, coordinate pairs or near-copies, and its message suggested fitting with `structure="off"` (or `copies="off"`, `coordinates="off"`). Fitted that way, a merge does not keep relationships nobody stated. On a fabricated table of orders (a bank and its city, three counts and their total, a ship date 1 to 7 days after the order date; two fits of 3,000 rows, merged 0.5/0.5, 20,000 generated rows):

| | default fit | `structure="confirmed"`, merged |
| --- | --- | --- |
| `merge` | refused (entity group) | accepted |
| total = a + b + c holds | | 36% of rows |
| ship date after order date | | 97.7% of rows |
| one city per bank | | 100% (the bank's city is a frequent pair the chain copula keeps) |

**Mechanism.** A row of a merged fingerprint comes from one component and is decoded by that component's model. Each component section now carries its own structure (transforms, orderings, sums, coordinate pairs, the time of day, entity groups and the weekly patterns the mixture does not restore for all rows), and the mixture runs it inside the component's sampling, so the component's rows are what its own generator writes, rejection by constraints aside (constraints are scoped, as before). The rows are then re-encoded with the merged (top-level) model, and the merged generator decodes them again: what the top-level model keeps of the structure holds on every merged row by construction, also after a later `mutate` of the merged fingerprint.

The top level keeps a relationship that every input holds in the same way (same kind, same columns, same roles). Its hidden columns (a gap, a near-copy's difference, a share, a place) are mixed like any other column: the top-level marginal is the exact mixture of the components' marginals, and the re-encoding derives the hidden column from the row (`forward`), as for the gaps of ADR-0005. A column that the top level models directly but that a component computes or rescales has its marginal there measured on a sample generated from that component, as before for transform targets.

**Per kind.**

| Kind | Decision | Why |
| --- | --- | --- |
| Difference and identity transforms (orderings, `total = qty * price`, ADR-0005) | kept when every input has the same transform; otherwise the column is modeled directly (measured where a component computes it) | as before: a gap is a column, and a mixture of gaps is a mixture |
| Orderings enforced by a redraw (ADR-0009) | kept at the top when every input has them; each component now also enforces its own in its rows | a redraw is a no-op on rows that hold it |
| Near-copies (`copy`, ADR-0021) | kept when every input has the same near-copy; otherwise modeled directly | the hidden column is the target's value where it differs and empty where it is a copy; its mixture is the mixture of the inputs' differences and copy shares |
| Totals and parts (`model.sums`, ADR-0014) | kept when every input computes the same sum (total or constant, parts, signs); refused when only some inputs do. Inputs that model the sum in the same mode keep it; inputs that differ (`split` in one, `scale` in another) are kept as `scale`, the parts and the total modeled directly | a share is a column on [0, 1], and the mixture of the components' shares gives every component's compositions; the rows hold the sum exactly, so scaling them to their total changes nothing |
| Replicate weights (`ratio` sums, ADR-0023) | kept when every input models the same column as the same base times a ratio; the merged fingerprint mixes the hidden ratio columns, like a split's shares. Refused, naming the replicate weight, when only some inputs have it (a family is found in the data, so the way out is to fit every input with `effort="fast"` or `structure="confirmed"`). A `ratio` has a key of its own and never matches a one-part sum | a ratio is a column; the mixture of the inputs' ratios is the mixture of their replication designs, and every component keeps its own rows on its rays (`tests/unit/test_joint_realism.py`) |
| Entity groups (ADR-0013) | kept when every input has the group (same key, attributes and anchor), with the union of the inputs' tables (a measured attribute of ADR-0023 and an anchor of up to 255 values are merged like any attribute: their entries are labels); refused when only some have it, or when two inputs give one key different values | the table is a function from key to attributes; a union of functions is a function only where they agree. The rest of an attribute (values a row without an entry may hold) is the union of the inputs' rests with their weighted shares |
| Columns computed from one other column (`model.derived`, ADR-0011) | kept when every input computes them with the same expression; refused otherwise | an expression is the same function in every component or it is not |
| Weekly calendars (ADR-0012) | restored for all rows when every input has a calendar of the same form, with the weighted mean of their kernels (as before); otherwise each component restores its own in its rows | a kernel moves the model's weekdays onto the source's; the weighted mean moves the mixture's |
| Time of day (ADR-0018) | each component restores its own (map, heaping, step) in its rows; the top level keeps the finest step all inputs' steps are multiples of, and the ties | a map was fitted to its own model, and the mixture of maps is not one map; the step holds on every row |
| Coordinate pairs (ADR-0017) | kept when every input has the same pair with identical cells (a fit and the scenarios made from it); refused otherwise | a place names a cell of one fit's tiling; two fits tile differently, so their places mean different things |
| Dates written as numbers (ADR-0022) | kept (the column lists are equal when the schemas are) | the merge dropped `model.date_numbers` before, which the compiler then refuses |
| Reference keys (ADR-0013) | kept, numbered above every input's keys (as before) | keys are regenerated |
| Stand-ins of pooled rows (ADR-0019) | kept when every input has the same pool; otherwise the pooled rows are generated as `__other__` (as before) | two fits number their tokens on their own, so one fit's stand-in can be another fit's kept token of a different entity |

**After** (the table above, default fits, merged 0.6/0.4, 10,000 rows): the sum, the date order and one city per bank hold on 100% of the rows, also after `mutate(merged, mean_multiplier={"total": 1.2})`. Each component's rows follow that input (means within four standard errors of rows generated from the input, category shares within 0.03), and the component shares are the weights within 0.015 (`tests/unit/test_merge_structure.py`). Two fits of a table with heaped times of day (40% and 10% of the rows on a quarter hour) merge to the weighted share of quarter hours (30%); before this change a merge kept only the step.

**Refusals.** A refusal names the relationship, the inputs that have it and those that do not, and the ways out in their Python and command-line forms: state it in every fit (for a sum, `Profiler(constraints=["total == a + b + c"])`, `ectype profile --constraint "total == a + b + c"`; for a group, `entities=`, `--entity`), or fit every input without the relationships the profiler finds by itself (`structure="confirmed"`, `--structure confirmed`). `structure="confirmed"` rather than `"off"`: it keeps the relationships the user stated, which a merge can then keep. For coordinate pairs of two fits the way out is `coordinates="off"` (`--no-coordinates`), since stating the pair in every fit still gives two tilings.

**What a merged fingerprint stores, and why it is no more revealing than its inputs.** It stores the inputs' model sections (copied), the weights, and what is computed from those alone: the union of the inputs' category labels with weighted probabilities, mixtures of the inputs' marginals (stored as references to the copies), the union of the inputs' entity tables, weighted means of their stored shares and kernels, and marginals measured on rows generated from an input. Every value and label in it is one an input stores, and every statistic is a function of what the inputs store (rows generated from a fingerprint are a function of the fingerprint), so the merge stores nothing that the inputs' policy did not already allow. Inputs fitted under different policies are refused, as before: the merge does not choose which policy the result is held to.

## 2. A percent change on a whole-number column is met

**Reproduced.** Two spec fingerprints with a Poisson column `qty` (means 1.5 and 2.5), merged 0.7/0.3; `mutate(fp, mean_multiplier={"qty": 1.10})`, measured on 20,000 generated rows: the single fingerprint reached x1.012, the merge x1.026 (the 0.1.0 measurement, x1.062, was on other means). Decimal (`price`, two decimals) and float (`weight`) columns were met (x1.100) on both.

**Cause.** Neither the mixture nor the mean target: the change is the affine map `a + b * k` on the column's quantile function, and the generator rounds the result to the nearest whole number. For small counts `round(1.1 * k) == k` up to `k = 4`, so most rows did not move. The merge only differs by its larger counts. The check accepted the single fingerprint's shortfall at higher means (x1.093 at mean 4) because its tolerance is 1% plus three standard errors.

**Fix.** A whole-number marginal under a map that does not take whole numbers to whole numbers is written by stochastic rounding (`"spread": true` on the `affine` marginal): `y = a + b * k` becomes `floor(y)` or `floor(y) + 1`, the upper one with probability `y - floor(y)`, decided by the row's level within its step of the quantile function (no new random numbers, so parallel generation equals sequential). The mean is then `a + b * mean` exactly. The spread rises by the rounding's own variance (x1.13 for x1.10 at mean 1.5), which a whole-number column cannot avoid; values stay whole and never fall below the parent's range. A shift by a whole number is unchanged and exact. A row whose parent value keeps the column's single-column hard bounds (`qty >= 1`) is never rounded past them (`params.lower` / `params.upper` on the marginal): at `x0.9` a row at 1 is written at 1, not at 0 with probability 0.1, so rounding adds no rejection; the mean then falls as far as the bound allows (x0.922 for a count of mean 1.5 with `qty >= 1`). A multiplier below 1 on a column of mostly zeros and ones (x0.7 on mean 0.5) is met within noise and writes no negative value. `mutate` says so: a note per column (`... changed by stochastic rounding ...`) and `effects[col]["rounding"] == "stochastic"`.

**After.** x1.098 (single) and x1.099 (merge) as checked by `mutate`, x1.100 and x1.101 measured on 20,000 rows (`tests/unit/test_scenario_fixes.py`).

**Format.** `params.spread` (and with it `params.lower` / `params.upper`) on an `affine` marginal is optional and written only when used. An engine that does not know it may ignore it: it then rounds to the nearest whole number, as 0.1.0 did, and the change falls short as before.

## 3. A merge's whole-number tails pass validation

**Reproduced.** Two spec fingerprints with a Poisson column `qty` (means 4 and 8), merged 0.7/0.3; 5,000 generated rows validated against the merge, 24 seeds: `univariate.tail:qty` (sealed) failed in 4 of 24. Each input and a merge of an input with itself passed in 24 of 24.

**Cause.** Neither the merged targets nor the merged tails are wrong: the merged population has `P(qty <= 13) = 0.9899`, its 99% point sits right at a step between 13 and 14, and the generated rows reproduce that (0.98992 on 200,000 rows). A sample's quantile is interpolated between two order statistics, so one sample gives 14 and the next 13.01. The sealed verdict discounts one unit of an integer column's quantiles (`comparison.resolution_step`), but only when all four quantiles are whole numbers; 13.01 is not, so a one-unit move counted in full (1/14 against a decision distance of 0.05). The inputs' 99% points are not at a step, so their quantiles are whole.

**Fix.** For a column of whole numbers by its schema (`integer_valued`, discrete, or a date), `validate` discounts one unit of a moved 1% or 99% point only when the move is a step of the distribution: for the level `p` and the lower of the two values `a`, the validated rows' share at or below `a` is within three standard errors of `p` (`sqrt(p (1 - p) (1/n + 1/n'))`, both samples' quantile errors; `validation.validator.tail_step`). Other columns keep the earlier rule (one unit when all four quantiles are whole); `compare`, which has no rows to look at, keeps it too. **After:** 0 of 24.

**This changes validation for every whole-number column, not only merges.** One unit was forgiven before whenever both quantiles were whole, also where it is a third of the column's range. The rule now asks whether the move could be noise. Over 20 seeds, on a default fit of a fabricated table with six whole-number columns (5,000 rows each), validated against generated rows and against fresh rows of the same generator, with a holdout of fresh rows:

| column | generated rows: fails, old / new | of which changed | fresh rows: fails, old / new | of which changed | discount applied, old / new (generated) |
| --- | --- | --- | --- | --- | --- |
| count, mean 1.5 | 0 / 0 | 0 | 0 / 0 | 0 | 20 / 0 |
| count, mean 40 | 0 / 0 | 0 | 0 / 0 | 0 | 17 / 18 |
| zero-inflated count (70% zeros) | 0 / 0 | 0 | 0 / 0 | 0 | 17 / 8 |
| whole-number money, heavy tail | 0 / 0 | 0 | 0 / 0 | 0 | 0 / 20 |
| id-like whole number (1 to 20,000) | 0 / 0 | 0 | 0 / 0 | 0 | 20 / 0 |
| whole numbers stored as float (mean 5) | 0 / 0 | 0 | 1 / 0 | 1 (fail to pass) | 19 / 1 |

One verdict of 240 changed, a failure that became a pass; no pass became a failure; holdout verdicts did not change (they compare each target with its own tolerance, without the discount). "Discount applied" counts the validations in which one unit was taken off: the old rule took it off whenever the quantiles were whole, also when nothing moved (the count of mean 1.5, the id-like column); the new rule takes it only for a move that a step explains (the money column's interpolated quantiles, never before).

**Small-valued columns.** A count of mean 0.6 has its 99% point at 3 (`P(k <= 2) = 0.977`, `P(k <= 3) = 0.997`). Rows of mean 1.1 have it at 4 (`P(k <= 3) = 0.974`): a real move, a third of the range. The old rule forgave it and the sealed verdict passed; the new rule tests it in full and it fails, which is the intent: one unit is noise only where the population can give either value. Rows of the population itself pass in 12 of 12 seeds, and a 99% point of 6 (mean 2) fails either way (`tests/unit/test_scenario_fixes.py`). Where the population's own 99% point sits at a step, the target's stored noise floor already covers a one-unit move (0.41 for a count of mean 0.82).

## 4. A rule that ties two columns is named before generating

**Reproduced.** A spec of orders with `date_diff_days(ship_date, order_date)` between 1 and 7; `mutate(fp, shift={"order_date": 30})` achieved +17.2 days. The result said only that the check failed ("constraints or discretisation interfere"); the feasibility check looked at single-column constraints.

**Cause.** Rejection: the shifted order dates put most rows outside the rule, those rows are redrawn from the shifted model, and the rows that remain are the ones whose order date moved least relative to the ship date.

**Fix.** Before generating, `mutate` applies the change to candidate rows drawn from the parent (before rejection, as the generator draws them; more rounds until the rules keep 2,000 rows after the change, at most 400,000 rows) and evaluates every hard constraint that ties a changed column to another column. A rule that rejects at least 2% more of the candidates after the change is reported in `ScenarioResult.infeasible` and in the new field `ScenarioResult.limits` (per request key and rule: the rule, the tied columns, the share of rows it now breaks, the expected value measured on the candidates the rules keep, the achieved value, and the request that moves the tied columns together, in Python and command-line form). `ectype.scenarios.check_rules(fp, shift=...)` runs the same check alone. **After:** the example reports rule `user_1`, `ship_date`, expected +18.4 days (achieved +17.2), and suggests `shift={"order_date": 30, "ship_date": 30}`, which is met (`tests/unit/test_scenario_fixes.py`).

**A helper that moves a tied pair** is not built. It needs new API (a request option, for example `mutate(fp, shift={"order_date": 30}, carry="rules")`, that adds the same change to every column a binding rule ties to a changed one), and the choice it makes is not always the right one: a rule `discount <= price` tied to a price increase may or may not mean that discounts rise. The engine names the rule and the request; the caller decides. If the option is wanted, it should apply only to `shift` (where moving both keeps the rule) and only to rules that compare the two columns' difference to constants.

## 5. The share check of `merge` accounts for rejection

**Reproduced.** The orders spec of section 4 (its rules keep about 2% of the rows) merged with itself, 0.5/0.5, `n_sample=5000`: refused in 5 of 6 seeds ("component 0 was requested at 0.5000 but would make up 0.4629"), although the components are identical.

**Cause.** The achieved shares were estimated from one mixture sample of `max(n_sample, 2000)` rows; with 2% accepted, each component's acceptance rested on about 50 accepted rows, a standard error of about 3.5 points against a tolerance of 2.

**Fix.** Each component's acceptance is measured on rows drawn from that component alone, in rounds, until the merged rules accept 2,000 of them (at most 400,000 rows per component). The standard error of each share follows from the binomial errors of the rates (delta method), and a share is refused only when it is off its weight by more than the tolerance plus three standard errors. `merge_component_shares` records the rows drawn and the standard errors. **After:** 0 of 6 seeds refused (standard error 0.008), and a merge whose shared rule really rejects one component more (`price < 40` on two price levels) is still refused (`tests/unit/test_scenario_fixes.py`). Cost: about 220,000 component rows for this spec (18 s); a spec whose rules keep most rows draws one round per component, as before.

## 6. Scenarios record what their inputs were

**Reproduced.** `mutate` of a spec fingerprint keeps `provenance.config` (`mode: schema_driven` and the spec) and adds a lineage entry that does not say whether that spec still describes the result; a merge writes `mode: merge` and the input hashes, not whether an input was a spec or a fit.

**Fix.** `ectype.scenarios.origin(fp)` reads, from the manifest alone, what a fingerprint was made from (`source`: `spec`, `data`, or for a merge its inputs' common source, `mixed` when they differ) and whether the stored spec still describes it (`spec_current`: made from a spec and no step since changed the model). Every `mutate` lineage entry carries `origin`, the parent's, with `config: "parent"` (the stored configuration describes an ancestor, not this fingerprint); a merge records each input's origin in `population.components[k].origin` and in its lineage entry (`origins`). `provenance.config` is left as it was: it is the configuration hash's input, and a reader that knows nothing of scenarios should keep reading what it read before.

**Format.** No format note is needed: lineage entries are free-form JSON and `population` is an open section, so an older reader keeps the new keys as they are and ignores them, and a fingerprint without a scenario step is unchanged.

## 7. Scenario messages name columns and rules, never the data

**Reproduced.** On a fitted table with distinctive labels, `ScenarioError` messages listed a column's labels (`labels are [...]`), and quoted statistics of the model: the smallest gap and the largest possible shift, the share of rows a change breaks, the mean of a base and the multiplier limit, the floor of a spread, a base's null rate, the nearest valid correlation, the matrix's own entries and eigenvalue, a discrete support's range, a merged component's achieved share. Advice named Python arguments only (`structure='off'`, `effort='fast'`, `coordinates='off'`).

**Fix.** Every scenario message names columns, rules and the request, never a value, a label or a statistic of the data. What a caller may want to show for a fingerprint it is allowed to describe (a spec fingerprint, its own data) is in the new `ScenarioError.details` dict: `smallest_gap`, `largest_shift`, `broken_share`, `base_mean`, `limit_multiplier`, `smallest_std`, `base_rate`, `nearest`, the label that was given, the component shares. Advice on how to fit gives the Python and the command-line form (`Profiler(effort='fast')`, `ectype profile --effort fast`), and suggests `structure='confirmed'` rather than `'off'`. `category_probs` on a true/false column also accepts `true` and `false`. **Test:** `tests/unit/test_scenario_messages.py` fits a table with planted labels, triggers thirteen error paths of `mutate` and `merge`, and asserts that no planted label and no number in `details` appears in any message, and that every Python fitting hint has its command-line form.

## 8. `validate` reports relationships a fit did not model

**Before.** A fit with `structure="confirmed"` or `"off"` (as the merge advice of 0.1.0 asked for) dropped what it found, and nothing recorded it; `validate` had nothing to check it against. On the orders table of section 1 fitted with `"confirmed"`, `total = a + b + c` held on 49% of 5,000 generated rows, `weekday(order_date)` on 15%, the date order on 98%, and nothing said so.

**Fix.** With `"confirmed"` or `"off"`, the profiler runs the detectors of `"auto"` once more (computed columns, sums, orderings and identities from the suggestions, near-copies, entity groups) and records what they find that the fit does not model in `manifest.diagnostics["not_modelled"]`: the kind, the column names and, for an expression, the expression, as an auto fit would store it under the same disclosure rules (an entity group is recorded by its key and attribute names only, not its table). `validate` adds an informational structural check, `not_modelled`, with the share of the validated rows that keep each relationship; it always passes. A default (`"auto"`) fit records nothing and is unchanged byte for byte.

**Cost.** The search adds 0.2 s to a 5.4 s fit of 4,000 rows and 0.8 s to a 15 s fit of 40,000 rows of a ten-column table (about 5%); `validate` adds one pass over the rows per relationship. **Test:** `tests/unit/test_scenario_fixes.py`.

**Format.** A diagnostics key, written only when it is not empty; diagnostics are free-form JSON that readers keep and ignore.

## 9. What a scenario changed, in numbers

**Before.** `ScenarioResult` held checks on the requested keys and the ids of collateral targets; a caller that wanted means and shares before and after generated rows from both fingerprints (10,000 each in the agent tools).

**Shape.** Per column: `{"before": stats, "after": stats, "change": ..., "source": "model" | "sample", "n": rows}`, where `stats` holds `mean` and `std` for numbers and dates (dates in days), `shares` of the at most 20 most frequent labels for categories and flags, and `missing` for every column; `change` holds the mean difference and ratio, the spread ratio, the share differences and the missing-share difference.

**Built (additive).**

- `ScenarioResult.effects` (`mutate`): measured on the parent's and the new fingerprint's samples that `mutate` generates anyway (`n_sample` rows each), so it costs nothing. It is in `ScenarioResult.to_dict()` but not in the `scenario` diagnostics written into the fingerprint (`to_dict(effects=False)`): statistics of generated rows are no more revealing than the fingerprint's own targets, but they would make every scenario fingerprint larger for no reader of the file.
- `ectype.scenarios.summarize(fp)` and `ectype.scenarios.effects(before, after)`: per column from the model in closed form (the marginal's mean and spread by quadrature on its quantile function, a categorical's probabilities, the missingness indicator's rate) when nothing after decoding changes the column (no hard constraint names it, no transform, ordering, calendar, time of day, sum, entity group or stand-in touches it), otherwise from `n` generated rows (10,000 by default, stated in `n`). For a merge, `before` is one summary per input and `change` is measured against their weighted mixture.

**Test:** `tests/unit/test_scenario_fixes.py` (a mean +10% and a share from 0.25 to 0.5 read back from `effects`; a merge's category shares equal the weighted mixture of its inputs' exactly, and its mean matches 40,000 generated rows).

## Format

Additive and optional; fingerprints that do not use them are unchanged byte for byte.

- **Component sections** (`model.joint.params.components[k]` of a merged fingerprint) may carry `orderings`, `calendars`, `intraday`, `entities`, `sums`, `coordinates` and `outputs` (the schemas of the columns a component's sums and pairs compute). They are written only when the input has them.
- **Joint kind `mixture_of_structured_fingerprints`.** Used instead of `mixture_of_fingerprints` when a component carries `sums` or `coordinates`; it runs the same way. An engine that does not know the kind refuses the file; one that knew only `mixture_of_fingerprints` would otherwise fail to find the computed columns. An engine that does not know `orderings`, `calendars`, `intraday` or `entities` in a component section may ignore them: the merged fingerprint's own steps still hold its kept relationships, and the components' rows lose only their own extra patterns.
- **`ScenarioResult.effects`** is a field of the result only, never written into a fingerprint.
- **`ScenarioResult.limits`** is a field of the result, not of the fingerprint; it is also written in the `scenario` diagnostics of a mutated fingerprint when it is not empty.
- **`ScenarioError.details`** is an attribute of the exception, not part of any file.
- **Top level.** A merged fingerprint may now have `model.sums`, `model.entities`, `model.coordinates`, `model.date_numbers` and `model.stand_ins`, with the meaning and version rules they have in any fingerprint.

No format version change is needed: every addition is either optional with an ignore rule or a new kind that older engines refuse.
