# Calibration

Calibration corrects the distortion that post-processing adds on top of the joint model. It
adjusts a few model parameters until the **calibration** targets pass, and it never sees the
sealed targets. This page explains what it can and cannot fix, how to run it and how to read its
report.

## What calibration fixes, and what it doesn't

A copula with well-fitted marginals reproduces each marginal and most rank correlations by
construction. Measurable drift comes mostly from the steps that run after the joint sampler:

| Source of drift | Example | Calibration's adjustment |
| --- | --- | --- |
| Constraint rejection | Rejecting rows with `start > end` removes low values of `end`, so its mean moves up. | Shift or rescale the marginal before rejection (`marginal_affine`). |
| Missingness injection | Masking that depends on another column changes a missing rate. | Adjust the missingness indicator's rate. |
| Rounding and discrete encoding | Rounding attenuates a correlation. | Nudge the latent correlation of that numeric pair. |

The first two work on every fingerprint. The third adjusts a correlation matrix, which only the
Gaussian copula has: fit with `effort="fast"` (or `joint="gaussian_copula"`) when you want
calibration to tune pairwise dependence as well.

Calibration does **not**:

- fix a wrong model. If the copula cannot represent a relationship (see the example in
  [Validating](06-validating.md#reading-the-report)), calibration cannot invent it;
- run a black-box search over every parameter. Each adjustment is a small, named, analytic
  change, recorded in the report and in the fingerprint's lineage;
- touch temporal models;
- prove fidelity. It optimizes calibration targets, so passing them afterwards is expected.
  Judge the result by the sealed and holdout sections of a fresh validation.

## Why it never sees sealed targets

The calibrator receives `fp.calibration_view()`: the model and the calibration targets only. It
cannot open the seal. The calibrated fingerprint carries the original sealed bytes and seal hash
unchanged, so after calibration the sealed section is still an independent check. If the
calibrator could see the sealed targets, a good sealed result would only show that the optimizer
worked (see [Concepts](03-concepts.md#sealed-and-calibration-targets)).

## Run `calibrate()`

The classic case: a hard ordering constraint enforced by rejection. `end` is only a little after
`start`, so the copula draws some rows with `start > end`, and rejecting them pushes `end`
upwards. By default the profiler avoids this by modeling the ordering directly (see
[Structural relationships](04-profiling.md#structural-relationships)); the examples on this page
pass `structure="off"` to show the distortion calibration corrects. They also name the
Gaussian copula as the joint model: the default chain copula draws almost no row with
`start > end` on this table (99.4% of its candidates are accepted), which leaves nothing to
calibrate, and only a Gaussian copula's pairwise dependence can be adjusted.

```python
import numpy as np
import polars as pl
import ectype

rng = np.random.default_rng(1)
start = rng.normal(50, 10, 3000)
jobs = pl.DataFrame({"start": start, "end": start + rng.gamma(2.0, 3.0, 3000)})

fp = ectype.Profiler(constraints=["start <= end"], seed=0, structure="off",
                 joint="gaussian_copula").fit(jobs)
result = ectype.calibrate(fp, seed=0, time_budget_s=30)
print(result.summary())
```

```text
Calibration: converged after 1 iteration(s), 1 adjustment(s), 0.1 s, 3 generations
Calibration-target failures: 2 -> 0 of 10; objective 0.8533 -> 0.0000
Parent 08d85a9bb815 -> dfbe328932f8

| Iteration | Objective | Normalized error | Failing targets | Rejection acceptance | Accepted |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.8533 | 8.5% | 2 | 90.3% | - |
| 1 | 0.0000 | 0.0% | 0 | 86.2% | marginal_affine:end |

Adjustments:
  it1 model.marginals.end: {'center': 56.1381, 'scale': 1.0, 'shift': 0.0} -> {'center': 56.1381, 'scale': 1.0, 'shift': -0.800762} [affine_ppf, step 1.0] for univariate.ks:end, univariate.mean_std:end, univariate.wasserstein:end
```

Rejection pushed `end` up; the calibrator shifted the marginal of `end` down by 0.8 before
rejection, so that after rejection it lands on target.

`result.fingerprint` is the calibrated fingerprint; the original is unchanged.

| Option | Default | Meaning |
| --- | --- | --- |
| `budget_iterations` | 10 | Maximum number of iterations. |
| `n_samples` | `None` | Rows generated per evaluation. `None` uses the source row count, clamped to 2,000–10,000. |
| `seed` | 0 | Seed of the calibration and evaluation streams. |
| `tolerance_scale` | 1.0 | Multiply every tolerance; above 1 stops earlier. |
| `time_budget_s` | 120 | Wall-clock cap. A run cut short by it is not reproducible. |

Now check the result the way it should be judged, on fresh seeds, with the sealed section:

```python
for label, f in [("before", fp), ("after", result.fingerprint)]:
    rep = ectype.validate(f, ectype.Generator(f).generate(3000, seed=101), include_multivariate=False)
    cal, sealed = rep.sections["calibration"], rep.sections["sealed"]
    print(f"{label:<7} calibration {cal.n_passed}/{cal.n}  sealed {sealed.n_passed}/{sealed.n}")
```

```text
before  calibration 8/10  sealed 6/6
after   calibration 10/10  sealed 6/6
```

## Reading the convergence table

Each row is one iteration:

| Column | Meaning |
| --- | --- |
| Objective | Sum over calibration targets of the normalized exceedance, `max(0, distance / (tolerance × tolerance_scale) - 1)`, capped at 100 per target. Zero means every calibration target passes. |
| Normalized error | The objective as a percentage, for reading at a glance. |
| Failing targets | Calibration targets out of tolerance on the evaluation stream. |
| Rejection acceptance | Share of candidate rows that passed the hard constraints. It often falls as calibration compensates for rejection; that is expected. |
| Accepted | The adjustment accepted in this iteration, as `kind:columns`. |

The loop uses two fixed random streams: steps are computed on a *calibration* stream and accepted
only if they lower the objective on a separate *evaluation* stream. That limits overfitting to a
single sample. It stops when every calibration target passes (`converged`), or on the iteration
budget, the time budget, a stall, or when nothing is adjustable. A run that does not converge
still returns the best model found and lists the failing targets.

```python
print(result.converged, result.stopped_reason,
      [t.id for t in result.failing_before], "->", [t.id for t in result.failing_after])
for a in result.adjustments:
    print(a.iteration, a.kind, a.parameter, a.after)
```

```text
True converged ['univariate.mean_std:end', 'univariate.wasserstein:end'] -> []
1 marginal_affine model.marginals.end {'center': 56.1381, 'scale': 1.0, 'shift': -0.800762}
```

## When calibration cannot converge

Calibration refuses an adjustment that would cost too much elsewhere. Make the gap between
`start` and `end` much tighter and rejection removes a third of the candidates; shifting `end`
far enough to fix its mean would then reject even more rows, so the calibrator stops and says
why:

```python
tight = pl.DataFrame({"start": start, "end": start + rng.gamma(0.3, 3.0, 3000)})
fp_tight = ectype.Profiler(constraints=["start <= end"], seed=0, structure="off",
                       joint="gaussian_copula").fit(tight)
partial = ectype.calibrate(fp_tight, seed=0, time_budget_s=30)
print(partial.converged, partial.stopped_reason)
text = partial.summary()
print(text[text.index("Still failing"):])
```

```text
False stalled
Still failing (calibration targets):
  univariate.mean_std:end: distance/tolerance = 1.47
  univariate.wasserstein:end: distance/tolerance = 1.16

Diagnostics:
  target unreachable under constraint: univariate.mean_std:end: the adjustment would lower the rejection acceptance rate from 65.8% to 51.0% (more than 10 percentage points)
  target unreachable under constraint: univariate.wasserstein:end: the adjustment would lower the rejection acceptance rate from 65.8% to 51.0% (more than 10 percentage points)
```

In this situation, model the relationship instead of rejecting it: `end = start + duration`,
with the duration modeled in place of `end`, removes the rejection and its distortion entirely.
That is what the profiler does by default (`structure="auto"`, see
[Structural relationships](04-profiling.md#structural-relationships)).

## Columns computed by a structural transform

When the profiler models `start <= end` directly, `end` has no marginal of its own: it is
generated as `start + gap`, and the hidden, non-negative gap is modeled in its place (see
[Structural relationships](04-profiling.md#structural-relationships)). The ordering then needs
no rejection, but other rules still can. Calibration targets are measured on the source
columns, `end` included, so when a target on a computed column fails the calibrator adjusts
what stands for that column in the model: its gap.

Here a second rule, a cap on the duration that depends on the budget, is not an ordering of two
columns and is enforced by rejection. It discards long projects with small budgets, which pulls
`end` down:

```python
rng = np.random.default_rng(1)
begin = rng.normal(50, 3, 3000)
duration = rng.gamma(2.0, 3.0, 3000)
projects = pl.DataFrame({
    "start": begin,
    "end": begin + duration,
    "budget": 0.8 * duration + rng.gamma(1.0, 2.0, 3000),
})
fp_projects = ectype.Profiler(
    constraints=["start <= end", "end - start <= budget * 1.25"], seed=0,
    joint="gaussian_copula").fit(projects)
print([(t.kind, t.target, t.inputs) for t in fp_projects.manifest.model.transforms])

structural = ectype.calibrate(fp_projects, seed=0, time_budget_s=30)
print(structural.converged, [t.id for t in structural.failing_before])
for a in structural.adjustments:
    print(a.iteration, a.kind, a.parameter, a.after)

out = ectype.Generator(structural.fingerprint).generate(3000, seed=101)
print((out["start"] <= out["end"]).all())
```

```text
[('difference', 'end', ['start'])]
True ['univariate.mean_std:end', 'univariate.wasserstein:end']
1 delta_affine model.marginals.__delta__end {'center': 0.0, 'scale': 1.05395, 'shift': 0.0}
2 delta_affine model.marginals.__delta__end {'center': 0.0, 'scale': 1.07629, 'shift': 0.0}
3 delta_affine model.marginals.__delta__end {'center': 0.0, 'scale': 1.09106, 'shift': 0.0108597}
4 delta_affine model.marginals.__delta__end {'center': 0.0, 'scale': 1.10221, 'shift': 0.0224446}
True
```

The `delta_affine` adjustment stretches the gap by about 10% before rejection, so that after
rejection the mean and spread of `end` land on target. `start` is left alone, and the ordering
still holds on every row, because the gap stays non-negative.

| Failing target on a computed column | Adjustment |
| --- | --- |
| Mean, spread or distribution of a `base ± gap` column | Location and scale of the gap (`delta_affine`), solved from how base and gap vary together in the generated sample. A change that would make the gap negative is replaced by a pure rescaling of the gap. |
| Its missing rate | The rate of the gap's missingness indicator (the column is also missing wherever its base is). |
| A correlation with it | The latent correlation of the gap, with the transform's sign. |

Where nothing well-defined can be adjusted, the target is skipped and, if it still fails at the
end, listed under `Diagnostics` as `transform target not adjustable` with the reason: a column
derived by an identity (`total == quantity * price`) has no parameter of its own, only its
inputs do; a date or integer column has no affine pre-distortion, computed or not; and a mean
on the wrong side of the base cannot be reached by any non-negative gap.

## Calibrate on the command line

```python
fp.save("jobs.dfp")
fp_tight.save("jobs-tight.dfp")
```

```bash
ectype calibrate jobs.dfp -o jobs-calibrated.dfp --time-budget 30 --report calibration.json
```

The command prints the same summary and writes the calibrated fingerprint. If calibration does
not converge, the best fingerprint found is **still written**, a message goes to stderr and the
command exits 1. Pass `--allow-partial` to accept a non-converged result with exit 0:

```bash
ectype calibrate jobs-tight.dfp -o jobs-tight-calibrated.dfp  # exit 1
ectype calibrate jobs-tight.dfp -o jobs-tight-calibrated.dfp --allow-partial
```

The first command ends with this line on stderr and exits 1:

```text
ectype: calibration did not converge (stalled); the best fingerprint found was still written to jobs-tight-calibrated.dfp; pass --allow-partial to accept it
```

With `--allow-partial` the last line goes to stdout instead and the exit code is 0:

```text
note: calibration did not converge (stalled); the best fingerprint found was still written to jobs-tight-calibrated.dfp (--allow-partial: exit 0)
```

## When to calibrate

- Run it when validation shows failing **calibration** targets on columns touched by
  constraints, missingness or rounding.
- Skip it when the calibration section already passes: it will stop after one evaluation
  (`converged after 0 iteration(s)`) and return an equivalent fingerprint.
- Re-validate afterwards, on a seed the calibrator did not use, and look at the sealed section
  and the calibration-minus-sealed gap.

Next: [Scenarios and authoring](09-scenarios-and-authoring.md).
