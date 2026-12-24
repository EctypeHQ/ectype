"""Post-processing distortion calibration (design §6.2, M25).

``calibrate(fp)`` corrects the drift that post-processing (constraint rejection and repair,
missingness injection, rounding, categorical encoding) adds on top of the joint sampler, using
the analytic, low-dimensional adjustments of :mod:`ectype.calibration.adjustments`.

Visibility
    The calibrator works from ``fp.calibration_view()`` only: the model and the *calibration*
    targets. It never opens the seal. The returned fingerprint is ``fp.copy()`` with the adjusted
    model section and arrays swapped in, so the sealed bytes and the committed seal hash are
    carried over untouched (the content hash changes, as it must).

Loop
    0. Evaluate the starting model on the **evaluation** stream (``rng.stream(seed,
       "evaluation")``); the objective is ``sum_i min(max(0, d_i / (tol_i * tolerance_scale)
       - 1), 100)`` over the calibration targets (normalized exceedance; 0 iff all pass).
    1. Generate a sample on the **calibration** stream (``rng.stream(seed, "calibration")``) and
       measure every calibration target on it.
    2. For targets failing on either stream, propose the linked adjustments:
       ``univariate.mean_std`` (plus ``wasserstein``/``ks`` on the same continuous column) ->
       affine marginal pre-distortion; ``univariate.missing_rate`` -> indicator rate;
       ``bivariate.pearson``/``spearman`` on a numeric pair -> latent copula correlation. Step
       sizes are computed from the calibration-stream measurements only.

       Targets are measured on source columns. A column computed by a structural transform
       (format 0.3, ADR-0005) has no marginal, indicator or copula column of its own, so a
       failing target on it is mapped to the model column that stands for it: for the target
       of a ``difference`` transform (``target = base + sign * delta``) the hidden ``delta``.
       Its mean/std drift becomes a location/scale change of delta that keeps ``delta >= 0``
       (``delta_affine``), its missing rate the rate of delta's indicator, and a correlation
       with it the latent correlation of delta (with the transform's sign). Where there is
       nothing well-defined to adjust -- the target of an ``identity`` transform is derived,
       a non-continuous column has no affine pre-distortion, a mean on the wrong side of the
       base cannot be reached with a non-negative delta -- the target is skipped and, if it is
       still failing at the end, listed in ``CalibrationResult.diagnostics`` as
       "transform target not adjustable".
    3. Try the combined step, then each proposal alone (largest exceedance first), then each
       at half step. A candidate is accepted only if it lowers the evaluation-stream objective.
       A candidate that lowers the rejection acceptance rate by more than
       ``MAX_ACCEPTANCE_LOSS`` (10 points) below the starting model's is rejected whatever its
       objective, and marginal affine adjustments are capped cumulatively (scale in [0.5, 2],
       shift within +-1 std). Targets left failing because of either limit are reported as
       "target unreachable under constraint" in ``CalibrationResult.diagnostics``.
    4. Stop when every calibration target passes (``converged``), on ``iteration_budget``,
       ``time_budget``, ``stalled`` (nothing improved) or ``no_adjustable_parameters``.

Both streams use fixed seeds across iterations (common random numbers), so candidate
comparisons are not swamped by generation noise; keeping the evaluation stream separate from
the one the steps are computed on limits overfitting to a single sample. The result is
deterministic for a given fingerprint and arguments, unless the time budget cuts a run short.
Non-convergence still returns the best model found plus the explicit failing targets.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ectype.calibration.adjustments import (
    Adjustment,
    State,
    adjust_correlation,
    adjust_delta_affine,
    adjust_marginal_affine,
    adjust_missing_rate,
    latent_slot,
)
from ectype.errors import ConstraintError, FingerprintError, GenerationError
from ectype.fingerprint.core import ArrayStore, CalibrationView, Fingerprint
from ectype.fingerprint.disclosure import RANK_ONLY_PARAM, resolve_policy
from ectype.fingerprint.schema import (
    ColumnSchema,
    DisclosurePolicySpec,
    Manifest,
    Target,
    TransformSpec,
)
from ectype.rng import stream
from ectype.types import LogicalType
from ectype.validation.metrics import (  # noqa: F401  (registration side effects)
    bivariate,
    missingness,
    univariate,
)
from ectype.validation.metrics.base import METRICS

EXCEEDANCE_CAP = 100.0
MAX_TRIALS_PER_ITERATION = 8
#: Steps aim at ``target + clip(measured - target, +-TARGET_AIM * tolerance)``: inside the
#: tolerance band with a margin, not at the exact target value. The smallest adjustment that
#: fixes a target disturbs unmeasured (e.g. sealed) structure least.
TARGET_AIM = 0.5
#: A candidate that lowers the constraint-rejection acceptance rate by more than this (absolute,
#: relative to the uncalibrated model) is rejected: past that point calibration is fighting a
#: truncating constraint, not correcting post-processing distortion.
MAX_ACCEPTANCE_LOSS = 0.10
_AFFINE_METRICS = ("univariate.mean_std", "univariate.wasserstein", "univariate.ks")
_CORR_METRICS = ("bivariate.pearson", "bivariate.spearman")
_NUMERIC = (LogicalType.CONTINUOUS, LogicalType.DISCRETE, LogicalType.DATETIME)


# ---------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------


@dataclass
class TargetEval:
    id: str
    metric: str
    columns: list[str]
    distance: float
    tolerance: float
    ratio: float                      # distance / (tolerance * tolerance_scale)
    measured: Any = None

    @property
    def passed(self) -> bool:
        return self.ratio <= 1.0 + 1e-12

    @property
    def exceedance(self) -> float:
        if not math.isfinite(self.ratio):
            return EXCEEDANCE_CAP
        return min(max(0.0, self.ratio - 1.0), EXCEEDANCE_CAP)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "metric": self.metric, "columns": list(self.columns),
                "distance": _finite(self.distance), "tolerance": self.tolerance,
                "ratio": _finite(self.ratio)}


@dataclass
class Evaluation:
    targets: dict[str, TargetEval]
    error: str | None = None
    acceptance_rate: float | None = None      # constraint-rejection acceptance of the sample
    #: per target column of a ``difference`` transform: how its base and its hidden delta vary
    #: on the sample (see :func:`_gap_moments`)
    structure: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def objective(self) -> float:
        if self.error is not None:
            return math.inf
        return float(sum(t.exceedance for t in self.targets.values()))

    @property
    def failing(self) -> list[TargetEval]:
        return sorted((t for t in self.targets.values() if not t.passed),
                      key=lambda t: (-_key(t.ratio), t.id))


def _finite(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


def _aim(measured: float, target: float, residual: float) -> float:
    return target + max(-residual, min(residual, measured - target))


def _raw_aim(aim: dict[str, float], measured: dict[str, float],
             moments: dict[str, float]) -> dict[str, float]:
    """The aim of a ``mean_std`` target measured with values brought in by rank (ADR-0031),
    in the raw moments that ``adjust_delta_affine`` solves with: the raw mean and standard
    deviation of the column moved by what the measured ones must move (the same first-order
    model as every step: the difference between the two measures is invariant to it). Solving
    the raw moments for the rank-only aim itself would land short of it by that difference at
    every step."""
    out = dict(aim)
    for k, raw in (("mean", "mean_target"), ("std", "std_target")):
        if raw in moments and math.isfinite(float(moments[raw])):
            out[k] = float(moments[raw]) + float(aim[k]) - float(measured[k])
    return out


def _key(x: float) -> float:
    return x if math.isfinite(x) else 1e300


def _measure_targets(targets: list[Target], df: pl.DataFrame,
                     columns: dict[str, ColumnSchema], policy: DisclosurePolicySpec,
                     tolerance_scale: float) -> dict[str, TargetEval]:
    """Same semantics as ``fingerprint.targets.evaluate_target``, keeping the measurement: a
    target of the fourth form measures ``df`` as its reference was measured (ADR-0031)."""
    from ectype.fingerprint.targets import CandidateFrames

    frames = CandidateFrames(df, columns)
    out: dict[str, TargetEval] = {}
    for t in targets:
        try:
            metric = METRICS.get(t.metric)()
        except KeyError:
            continue
        if getattr(metric, "requires_data", False):
            continue
        tol = float(t.tolerance if t.tolerance is not None else metric.default_tolerance)
        cand: Any = None
        if any(c not in df.columns or c not in columns for c in t.columns):
            d = math.inf
        else:
            try:
                from ectype.validation.metrics.base import measure_target

                cand = measure_target(metric, t, frames.get(t),
                                      [columns[c] for c in t.columns], policy)
                d = float(metric.distance(t.value, cand))
            except Exception:  # a metric failure is a failed target, not a crash
                d = math.inf
            if math.isnan(d):
                d = math.inf
        denom = tol * tolerance_scale
        ratio = d / denom if denom > 0 else (0.0 if d == 0 else math.inf)
        out[t.id] = TargetEval(t.id, t.metric, list(t.columns), d, tol, ratio, cand)
    return out


def _gap_moments(df: pl.DataFrame, manifest: Manifest, columns: dict[str, ColumnSchema]
                 ) -> dict[str, dict[str, float]]:
    """For the target column of every ``difference`` transform: the null rate of its base and,
    over the rows where both are present, the moments of the base and of the hidden
    ``delta = sign * (target - base)`` as generated (``mean_base``, ``mean_delta``,
    ``var_base``, ``var_delta``, ``cov``). They are what a drift of the *target's* mean, spread
    or missing rate is translated into an adjustment of delta with."""
    from ectype.io.values import column_to_values

    out: dict[str, dict[str, float]] = {}
    for t in manifest.model.transforms:
        if t.kind != "difference" or len(t.inputs) != 1:
            continue
        target, base = t.target, t.inputs[0]
        if any(c not in df.columns or c not in columns for c in (target, base)):
            continue
        try:
            y = np.asarray(column_to_values(df[target], columns[target]), dtype=np.float64)
            x = np.asarray(column_to_values(df[base], columns[base]), dtype=np.float64)
        except Exception:  # noqa: BLE001 - nothing to measure: the target is skipped later
            continue
        ok = np.isfinite(x) & np.isfinite(y)
        rec = {"n": float(ok.sum()),
               "null_base": float(np.mean(~np.isfinite(x))) if x.size else 0.0}
        yf = y[np.isfinite(y)]
        if yf.size:
            # the target column's own raw moments: a target measured by rank (ADR-0031) is
            # aimed at through them (``_raw_aim``)
            rec.update(mean_target=float(yf.mean()), std_target=float(yf.std()))
        if ok.sum() >= 3:
            delta = float(t.params.get("sign", 1)) * (y[ok] - x[ok])  # type: ignore[arg-type]
            c = np.cov(x[ok], delta, bias=True)
            rec.update(mean_base=float(x[ok].mean()), mean_delta=float(delta.mean()),
                       var_base=float(c[0, 0]), var_delta=float(c[1, 1]), cov=float(c[0, 1]))
        out[target] = rec
    return out


class _Evaluator:
    def __init__(self, view: CalibrationView, n: int, tolerance_scale: float) -> None:
        self.view = view
        self.n = n
        self.tolerance_scale = tolerance_scale
        self.policy = resolve_policy(view.manifest.disclosure_policy)
        self.n_generations = 0

    def __call__(self, state: State, seed: int) -> Evaluation:
        from ectype.generation.generator import Generator
        from ectype.profiling.reference import model_view

        self.n_generations += 1
        # A candidate fingerprint built from the view only: no sealed bytes at all.
        fp = Fingerprint(manifest=state.manifest, arrays=state.arrays,
                         calibration=self.view.calibration)
        try:
            gen = Generator(fp)
            # (reference keys are measured as group sizes, like their targets: ADR-0013)
            df = model_view(gen.generate(self.n, seed=seed), state.manifest)
        except (GenerationError, FingerprintError, ConstraintError, ValueError) as exc:
            return Evaluation({}, error=f"{type(exc).__name__}: {exc}")
        columns = {c.name: c for c in state.manifest.columns}
        acc = gen.last_manifest.acceptance_rate if gen.last_manifest is not None else None
        return Evaluation(_measure_targets(list(self.view.calibration.targets), df, columns,
                                           self.policy, self.tolerance_scale),
                          acceptance_rate=acc,
                          structure=_gap_moments(df, state.manifest, columns))


# ---------------------------------------------------------------------------------------------
# Proposals
# ---------------------------------------------------------------------------------------------


@dataclass
class _Proposal:
    key: str
    targets: list[str]
    priority: float
    apply: Callable[[State, float], Adjustment | None]
    history_key: str = ""
    measured: float = math.nan


def _describe(t: TransformSpec) -> str:
    """``"end = start + delta"`` / ``"total = qty * price"``."""
    if t.kind == "difference" and t.inputs:
        op = "+" if float(t.params.get("sign", 1)) > 0 else "-"  # type: ignore[arg-type]
        return f"{t.target} = {t.inputs[0]} {op} delta"
    if t.kind == "identity" and len(t.inputs) == 2:
        return f"{t.target} = {t.inputs[0]} {t.params.get('op')} {t.inputs[1]}"
    if t.kind == "copy" and t.inputs:
        return f"{t.target} = a near-copy of {t.inputs[0]}"
    return f"{t.target} = {t.kind}({', '.join(t.inputs)})"


def _proposals(state: State, cal: Evaluation, ev: Evaluation, targets: dict[str, Target],
               history: dict[str, list[tuple[float, float]]],
               policy: DisclosurePolicySpec, tolerance_scale: float,
               skipped: dict[str, str] | None = None) -> list[_Proposal]:
    """Adjustments linked to the failing targets. ``skipped`` collects, per target id, why a
    target on a column computed by a structural transform has nothing to adjust."""
    model = state.manifest.model
    skipped = {} if skipped is None else skipped
    computed = {t.target: t for t in model.transforms}

    def band(tid: str) -> float:
        # Residual (in metric distance units) a step may leave: minimal-change calibration.
        return TARGET_AIM * cal.targets[tid].tolerance * tolerance_scale

    schemas = {c.name: c for c in state.manifest.columns}
    failing = {t.id for t in cal.failing} | {t.id for t in ev.failing}
    by_col: dict[str, list[str]] = defaultdict(list)
    by_pair: dict[tuple[str, str], list[str]] = defaultdict(list)
    for tid in sorted(failing):
        t = targets.get(tid)
        if t is None or tid not in cal.targets:
            continue
        if len(t.columns) == 1:
            by_col[t.columns[0]].append(tid)
        elif len(t.columns) == 2 and t.metric in _CORR_METRICS:
            by_pair[(t.columns[0], t.columns[1])].append(tid)

    def prio(ids: list[str]) -> float:
        return sum(cal.targets[i].exceedance + (ev.targets[i].exceedance if i in ev.targets
                                                else 0.0) for i in ids)

    def skip(ids: list[str], reason: str) -> None:
        for tid in ids:
            skipped[tid] = reason

    out: list[_Proposal] = []
    paired = {c for x in model.coordinates for c in (x.latitude, x.longitude)}
    summed = {c: spec for spec in model.sums
              for c in (spec.parts if spec.mode in ("split", "ratio")
                        else [spec.total] if spec.mode == "sum" else [])}
    for col in sorted(by_col):
        ids = by_col[col]
        schema = schemas.get(col)
        if col in paired:
            # one half of a coordinate pair (ADR-0017): its place is modeled, not the column
            skip(ids, f"{col!r} is one half of a coordinate pair: it has no parameter of its "
                      f"own")
            continue
        if col in summed:
            # computed by a sum (ADR-0014): no marginal or indicator of its own to adjust
            skip(ids, f"{col!r} is computed by a sum (mode {summed[col].mode}): it has no "
                      f"parameter of its own")
            continue
        # (c) affine marginal pre-distortion, driven by the column's mean_std target.
        aff = [i for i in ids if targets[i].metric in _AFFINE_METRICS]
        ms_id = f"univariate.mean_std:{col}"
        ms = targets.get(ms_id)
        if not ms or ms_id not in cal.targets:
            ms = next((t for t in targets.values()
                       if t.metric == "univariate.mean_std" and t.columns == [col]), None)
        transform = computed.get(col)
        if transform is not None:
            # A computed column has no marginal or indicator of its own: adjust the hidden
            # delta that stands for it, where that is well-defined.
            mr = [i for i in ids if targets[i].metric == "univariate.missing_rate"]
            rule = _describe(transform)
            if transform.kind != "difference":
                skip([*aff, *mr], f"{col!r} is derived ({rule}): it has no parameter of its "
                                  f"own, only its inputs do")
                continue
            latent = str(transform.params.get("latent"))
            moments = cal.structure.get(col, {})
            if aff:
                continuous = (schema is not None
                              and schema.logical_type == LogicalType.CONTINUOUS
                              and transform.params.get("latent_type") == "continuous")
                if not continuous:
                    skip(aff, f"{col!r} is computed as {rule}; the location and scale of a "
                              f"latent are only adjusted for continuous columns")
                elif (ms is None or ms.id not in cal.targets
                      or not isinstance(cal.targets[ms.id].measured, dict)
                      or not isinstance(ms.value, dict)):
                    skip(aff, f"{col!r} is computed as {rule}; adjusting its latent needs the "
                              f"column's mean/std calibration target, which is not available")
                elif "var_delta" not in moments or latent not in model.marginals:
                    skip(aff, f"{col!r} is computed as {rule}, but too few generated rows have "
                              f"both columns present to measure the latent")
                else:
                    meas = dict(cal.targets[ms.id].measured)
                    sref = float(ms.value["std"]) or 1.0
                    r = band(ms.id) * sref
                    tval = {k: _aim(float(meas[k]), float(ms.value[k]), r)
                            for k in ("mean", "std")}
                    if RANK_ONLY_PARAM in ms.params:
                        tval = _raw_aim(tval, meas, moments)

                    def apply_delta(s: State, step: float, t: TransformSpec = transform,
                                    tv: dict[str, float] = tval,
                                    mo: dict[str, float] = moments,
                                    ids: list[str] = aff) -> Adjustment | None:
                        why: list[str] = []
                        adj = adjust_delta_affine(s, t, tv, mo, policy, step, why)
                        if adj is None and why:
                            skip(ids, f"{t.target!r} is computed as {_describe(t)}: {why[-1]}")
                        return adj

                    out.append(_Proposal(key=f"delta_affine:{col}", targets=aff,
                                         priority=prio(aff), apply=apply_delta))
            for tid in mr:
                meas_v = cal.targets[tid].measured
                if meas_v is None:
                    continue
                if latent not in model.missingness:
                    skip([tid], f"{col!r} is computed as {rule} and its latent has no "
                                f"missingness indicator: it is missing only where "
                                f"{transform.inputs[0]!r} is")
                    continue
                # missing = base missing, or the latent's own indicator: work in the
                # indicator's own rate
                base_rate = min(float(moments.get("null_base", 0.0)), 1.0 - 1e-9)
                mv = max((float(meas_v) - base_rate) / (1.0 - base_rate), 0.0)
                aim = (_aim(float(meas_v), float(targets[tid].value), band(tid))
                       - base_rate) / (1.0 - base_rate)
                if aim <= 0.0 and mv <= 1e-9:
                    skip([tid], f"{col!r} is computed as {rule}: its target missing rate is "
                                f"not above that of {transform.inputs[0]!r}, which it "
                                f"inherits")
                    continue
                hk = f"missing_rate:{col}"

                def apply_gap_missing(s: State, step: float, name: str = latent,
                                      c: str = col, m: float = mv, tv: float = max(aim, 0.0),
                                      hk: str = hk) -> Adjustment | None:
                    adj = adjust_missing_rate(s, name, m, tv, history[hk], policy, step)
                    if adj is not None:
                        adj.columns = [c]
                    return adj

                out.append(_Proposal(key=hk, targets=[tid], priority=prio([tid]),
                                     history_key=hk, measured=mv, apply=apply_gap_missing))
            continue
        if (aff and ms is not None and ms.id in cal.targets and schema is not None
                and schema.logical_type == LogicalType.CONTINUOUS and col in model.marginals
                and isinstance(cal.targets[ms.id].measured, dict)
                and isinstance(ms.value, dict)):
            meas = dict(cal.targets[ms.id].measured)
            sref = float(ms.value["std"]) or 1.0
            r = band(ms.id) * sref
            tval = {k: _aim(float(meas[k]), float(ms.value[k]), r) for k in ("mean", "std")}

            def apply_affine(s: State, step: float, c: str = col, m: dict[str, float] = meas,
                             tv: dict[str, float] = tval) -> Adjustment | None:
                return adjust_marginal_affine(s, c, m, tv, policy, step)

            out.append(_Proposal(
                key=f"marginal_affine:{col}", targets=aff, priority=prio(aff),
                apply=apply_affine))
        # (b) missingness indicator rate.
        mr = [i for i in ids if targets[i].metric == "univariate.missing_rate"]
        for tid in mr:
            meas_v = cal.targets[tid].measured
            if meas_v is None:
                continue
            hk = f"missing_rate:{col}"
            mv = float(meas_v)
            aim = _aim(mv, float(targets[tid].value), band(tid))

            def apply_missing(s: State, step: float, c: str = col, m: float = mv,
                              tv: float = aim, hk: str = hk) -> Adjustment | None:
                return adjust_missing_rate(s, c, m, tv, history[hk], policy, step)

            out.append(_Proposal(
                key=hk, targets=[tid], priority=prio([tid]), history_key=hk, measured=mv,
                apply=apply_missing))
    joint = model.joint
    if joint is not None and joint.kind == "gaussian_copula":
        jcols = {str(c) for c in joint.params.get("columns", [])}  # type: ignore[union-attr]
        for (a, b) in sorted(by_pair):
            sa, sb = schemas.get(a), schemas.get(b)
            ids = by_pair[(a, b)]
            # the joint-model columns that stand for the two measured ones: themselves, or the
            # hidden delta of a difference transform (with its sign)
            if a in summed or b in summed:
                skip(ids, f"{a if a in summed else b!r} is computed by a sum: it has no column "
                          f"in the joint model whose correlation could be adjusted")
                continue
            slot_a, slot_b = latent_slot(state.manifest, a), latent_slot(state.manifest, b)
            if slot_a is None or slot_b is None:
                derived = a if slot_a is None else b
                skip(ids, f"{derived!r} is derived ({_describe(computed[derived])}): it has no "
                          f"column in the joint model whose correlation could be adjusted")
                continue
            (la, ga), (lb, gb) = slot_a, slot_b
            if (sa is None or sb is None or sa.logical_type not in _NUMERIC
                    or sb.logical_type not in _NUMERIC or la not in jcols or lb not in jcols):
                continue
            worst = max(ids, key=lambda i: (_key(cal.targets[i].ratio), i))
            meas_v = cal.targets[worst].measured
            if meas_v is None or not math.isfinite(float(meas_v)):
                continue
            hk = f"latent_correlation:{a}|{b}|{targets[worst].metric}"
            mv = float(meas_v)
            aim = _aim(mv, float(targets[worst].value), band(worst))

            def apply_corr(s: State, step: float, a: str = la, b: str = lb, m: float = mv,
                           tv: float = aim, hk: str = hk, sign: float = ga * gb,
                           cols: tuple[str, str] = (a, b),
                           direct: bool = (la, lb) == (a, b)) -> Adjustment | None:
                return adjust_correlation(s, a, b, m, tv, history[hk], policy, step,
                                          sign=sign, proportional=direct, columns=list(cols))

            out.append(_Proposal(
                key=f"latent_correlation:{a}|{b}", targets=ids, priority=prio(ids),
                history_key=hk, measured=mv, apply=apply_corr))
    out.sort(key=lambda p: (-p.priority, p.key))
    return out


# ---------------------------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------------------------


@dataclass
class IterationRecord:
    iteration: int
    objective: float                     # evaluation-stream objective after the iteration
    n_failing: int
    n_targets: int
    accepted: list[str] = field(default_factory=list)
    trials: int = 0
    elapsed_s: float = 0.0
    acceptance_rate: float | None = None     # rejection acceptance on the evaluation sample

    def to_dict(self) -> dict[str, Any]:
        return {"iteration": self.iteration, "objective": _finite(self.objective),
                "n_failing": self.n_failing, "n_targets": self.n_targets,
                "accepted": list(self.accepted), "trials": self.trials,
                "acceptance_rate": self.acceptance_rate,
                "elapsed_s": round(self.elapsed_s, 3)}


@dataclass
class CalibrationResult:
    fingerprint: Fingerprint
    parent_hash: str
    history: list[IterationRecord]
    adjustments: list[Adjustment]
    failing_before: list[TargetEval]
    failing_after: list[TargetEval]
    n_targets: int
    converged: bool
    stopped_reason: str
    config: dict[str, Any]
    runtime_s: float
    n_generations: int
    diagnostics: list[dict[str, Any]] = field(default_factory=list)

    @property
    def objective_before(self) -> float:
        return self.history[0].objective if self.history else math.nan

    @property
    def objective_after(self) -> float:
        return self.history[-1].objective if self.history else math.nan

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_hash": self.parent_hash,
            "content_hash": self.fingerprint.content_hash(),
            "converged": self.converged,
            "stopped_reason": self.stopped_reason,
            "n_calibration_targets": self.n_targets,
            "objective_before": _finite(self.objective_before),
            "objective_after": _finite(self.objective_after),
            "history": [h.to_dict() for h in self.history],
            "adjustments": [a.to_dict() for a in self.adjustments],
            "failing_before": [t.to_dict() for t in self.failing_before],
            "failing_after": [t.to_dict() for t in self.failing_after],
            "config": dict(self.config),
            "runtime_s": round(self.runtime_s, 3),
            "n_generations": self.n_generations,
            "diagnostics": [dict(d) for d in self.diagnostics],
            "notes": ["Calibration targets only: sealed fidelity is measured by the validator "
                      "(see ValidationReport.fidelity_gap)."],
        }

    def convergence_rows(self) -> list[dict[str, Any]]:
        n = max(self.n_targets, 1)
        return [{"iteration": h.iteration, "objective": h.objective,
                 "normalized_error": h.objective / n, "n_failing": h.n_failing,
                 "acceptance_rate": h.acceptance_rate,
                 "accepted": ", ".join(h.accepted) or "-"} for h in self.history]

    def convergence_table(self) -> str:
        """Markdown table in the shape of design §6.4 (iteration 0 is the uncalibrated model).
        ``normalized error`` is the objective divided by the number of calibration targets."""
        lines = ["| Iteration | Objective | Normalized error | Failing targets | "
                 "Rejection acceptance | Accepted |",
                 "| ---: | ---: | ---: | ---: | ---: | --- |"]
        for r in self.convergence_rows():
            obj = r["objective"]
            o = f"{obj:.4f}" if math.isfinite(obj) else "inf"
            ne = f"{100 * r['normalized_error']:.1f}%" if math.isfinite(obj) else "inf"
            acc = r["acceptance_rate"]
            a = f"{100 * acc:.1f}%" if acc is not None else "-"
            lines.append(f"| {r['iteration']} | {o} | {ne} | {r['n_failing']} | {a} | "
                         f"{r['accepted']} |")
        return "\n".join(lines)

    def summary(self) -> str:
        status = "converged" if self.converged else f"not converged ({self.stopped_reason})"
        out = [f"Calibration: {status} after {len(self.history) - 1} iteration(s), "
               f"{len(self.adjustments)} adjustment(s), {self.runtime_s:.1f} s, "
               f"{self.n_generations} generations",
               f"Calibration-target failures: {len(self.failing_before)} -> "
               f"{len(self.failing_after)} of {self.n_targets}; objective "
               f"{self.objective_before:.4f} -> {self.objective_after:.4f}",
               f"Parent {self.parent_hash[:12]} -> {self.fingerprint.content_hash()[:12]}",
               "", self.convergence_table()]
        if self.adjustments:
            out += ["", "Adjustments:"]
            for a in self.adjustments:
                out.append(f"  it{a.iteration} {a.parameter}: {a.before} -> {a.after} "
                           f"[{a.method}, step {a.step}] for {', '.join(a.targets)}")
        if self.failing_after:
            out += ["", "Still failing (calibration targets):"]
            for t in self.failing_after:
                r = f"{t.ratio:.2f}" if math.isfinite(t.ratio) else "inf"
                out.append(f"  {t.id}: distance/tolerance = {r}")
        if self.diagnostics:
            out += ["", "Diagnostics:"]
            for d in self.diagnostics:
                out.append(f"  {d['kind']}: {d['target']}: {d['detail']}")
        return "\n".join(out)

    def __str__(self) -> str:
        return self.summary()


# ---------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------


def _seed(seed: int, name: str) -> int:
    return int(stream(seed, name).integers(0, 2**31 - 1))


def calibrate(fp: Fingerprint, *, budget_iterations: int = 10, n_samples: int | None = None,
              seed: int = 0, tolerance_scale: float = 1.0,
              time_budget_s: float = 120.0) -> CalibrationResult:
    """Correct post-processing drift on calibration targets; see the module docstring.

    Returns a :class:`CalibrationResult` whose ``fingerprint`` is a new fingerprint (the input
    is not modified) carrying the adjusted specs and a ``provenance.lineage`` entry
    ``{"op": "calibrate", "parent": <content hash>, "adjustments": [...]}``.
    """
    if budget_iterations < 0:
        raise ValueError("budget_iterations must be >= 0")
    if not tolerance_scale > 0:
        raise ValueError("tolerance_scale must be > 0")
    t0 = time.perf_counter()
    view = fp.calibration_view()
    parent_hash = fp.content_hash()
    if n_samples is None:
        n_samples = int(min(max(view.manifest.dataset.source_records, 2000), 10_000))
    n_samples = int(n_samples)
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    cal_seed, eval_seed = _seed(seed, "calibration"), _seed(seed, "evaluation")
    targets = {t.id: t for t in view.calibration.targets}
    evaluator = _Evaluator(view, n_samples, float(tolerance_scale))
    policy = evaluator.policy

    current = State(view.manifest.model_copy(deep=True), ArrayStore(view.arrays.as_dict()))
    ev = evaluator(current, eval_seed)
    if ev.error is not None:
        raise GenerationError(f"calibration could not generate from the fingerprint: {ev.error}")
    n_t = len(ev.targets)
    failing_before = ev.failing
    history = [IterationRecord(0, ev.objective, len(ev.failing), n_t,
                               elapsed_s=time.perf_counter() - t0,
                               acceptance_rate=ev.acceptance_rate)]
    adjustments: list[Adjustment] = []
    secant: dict[str, list[tuple[float, float]]] = defaultdict(list)
    reason = "iteration_budget"
    acc0 = ev.acceptance_rate
    # target id -> why an adjustment for it was limited (acceptance loss or a cumulative cap)
    limited: dict[str, str] = {}
    # target id -> why a target on a column computed by a structural transform has no
    # well-defined adjustment (it is skipped, never an error)
    skipped: dict[str, str] = {}

    for it in range(1, budget_iterations + 1):
        if ev.objective <= 0.0:
            reason = "converged"
            break
        if time.perf_counter() - t0 > time_budget_s:
            reason = "time_budget"
            break
        cal = evaluator(current, cal_seed)
        props = _proposals(current, cal, ev, targets, secant, policy, float(tolerance_scale),
                           skipped)
        if not props:
            reason = "no_adjustable_parameters"
            break
        trials: list[tuple[list[_Proposal], float]] = []
        if len(props) > 1:
            trials.append((props, 1.0))
        trials += [([p], 1.0) for p in props] + [([p], 0.5) for p in props]
        trials = trials[:MAX_TRIALS_PER_ITERATION]
        accepted: list[Adjustment] = []
        n_trials = 0
        out_of_time = False
        for group, step in trials:
            if time.perf_counter() - t0 > time_budget_s:
                out_of_time = True
                break
            cand = current.clone()
            made: list[tuple[_Proposal, Adjustment]] = []
            for p in group:
                adj = p.apply(cand, step)
                if adj is not None:
                    made.append((p, adj))
            if not made:
                continue
            n_trials += 1
            for p, adj in made:
                if adj.drift.get("capped"):
                    for tid in p.targets:
                        limited.setdefault(tid, "the marginal adjustment reached its cumulative "
                                                "cap (scale in [0.5, 2], shift within +-1 std)")
            cev = evaluator(cand, eval_seed)
            if (acc0 is not None and cev.acceptance_rate is not None
                    and cev.acceptance_rate < acc0 - MAX_ACCEPTANCE_LOSS):
                for p in group:
                    for tid in p.targets:
                        limited[tid] = (f"the adjustment would lower the rejection acceptance "
                                        f"rate from {acc0:.1%} to {cev.acceptance_rate:.1%} "
                                        f"(more than {100 * MAX_ACCEPTANCE_LOSS:.0f} percentage points)")
                continue
            if cev.objective < ev.objective - 1e-12:
                for p, adj in made:
                    adj.targets = list(p.targets)
                    adj.iteration = it
                    adj.objective_before = ev.objective
                    adj.objective_after = cev.objective
                    if p.history_key:
                        before = next(iter(adj.before.values()))
                        secant[p.history_key].append((float(before), p.measured))
                    accepted.append(adj)
                current, ev = cand, cev
                break
        adjustments += accepted
        history.append(IterationRecord(it, ev.objective, len(ev.failing), n_t,
                                       [a.key() for a in accepted], n_trials,
                                       time.perf_counter() - t0, ev.acceptance_rate))
        if not accepted:
            reason = "time_budget" if out_of_time else "stalled"
            break
    else:
        if ev.objective <= 0.0:
            reason = "converged"
    if ev.objective <= 0.0:
        reason = "converged"

    config = {"budget_iterations": int(budget_iterations), "n_samples": n_samples,
              "seed": int(seed), "calibration_seed": cal_seed, "evaluation_seed": eval_seed,
              "tolerance_scale": float(tolerance_scale), "time_budget_s": float(time_budget_s)}
    new = fp.copy()
    new.manifest = current.manifest
    new.arrays = current.arrays
    new.manifest.provenance.lineage.append({
        "op": "calibrate",
        "parent": parent_hash,
        "adjustments": [a.to_dict() for a in adjustments],
        "converged": reason == "converged",
        "stopped_reason": reason,
        "objective": [_finite(h.objective) for h in history],
        "failing_calibration_targets": [t.id for t in ev.failing],
        "config": config,
    })
    diagnostics = [{"kind": "target unreachable under constraint", "target": t.id,
                    "detail": limited[t.id]} for t in ev.failing if t.id in limited]
    diagnostics += [{"kind": "transform target not adjustable", "target": t.id,
                     "detail": skipped[t.id]} for t in ev.failing
                    if t.id in skipped and t.id not in limited]
    if diagnostics:
        new.manifest.provenance.lineage[-1]["diagnostics"] = [dict(d) for d in diagnostics]
    return CalibrationResult(
        fingerprint=new, parent_hash=parent_hash, history=history, adjustments=adjustments,
        failing_before=failing_before, failing_after=ev.failing, n_targets=n_t,
        converged=reason == "converged", stopped_reason=reason, config=config,
        runtime_s=time.perf_counter() - t0, n_generations=evaluator.n_generations,
        diagnostics=diagnostics)


__all__ = ["CalibrationResult", "IterationRecord", "TargetEval", "calibrate"]
