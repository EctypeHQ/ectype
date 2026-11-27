"""Low-dimensional, analytic calibration adjustments (design §6.2, M25).

Every adjustment acts on a *copy* of a model section and returns an :class:`Adjustment` record
that says which parameter moved, from what to what, and which calibration targets it addressed.
Four kinds exist:

* ``latent_correlation`` -- one off-diagonal entry of a ``gaussian_copula`` correlation matrix,
  updated by a secant step (multiplicative when no secant history exists) toward the target
  correlation, then re-projected to the nearest positive-definite correlation matrix.
* ``missing_rate`` -- the ``rate`` of a ``bernoulli_indicator`` missingness spec (i.e. the
  indicator's latent threshold ``Phi^-1(1 - rate)``), secant or multiplicative step.
* ``marginal_affine`` -- an affine pre-distortion of a continuous marginal's quantile function,
  stored as the wrapper marginal kind ``"calibrated"`` (:class:`CalibratedMarginal`). It offsets
  the location/scale drift that constraint rejection causes by thinning one tail.
* ``delta_affine`` -- the same pre-distortion applied to the hidden latent of a ``difference``
  transform (format 0.3, ADR-0005). A column computed as ``base + sign * delta`` has no
  marginal of its own, so a drift of *its* mean and standard deviation is corrected through
  the location and scale of ``delta`` (:func:`adjust_delta_affine`), keeping ``delta >= 0``.

A target on a computed column is mapped to the model column that stands for it
(:func:`latent_slot`): its ``delta`` for a ``difference`` target, also for its missing rate and
its correlations; an ``identity`` target (``a op b``) has none and cannot be adjusted.

The ``"calibrated"`` marginal
-----------------------------
``x' = center + scale * (x - center) + shift`` where ``x`` is the inner marginal's value. The
spec is::

    ModelSpec(kind="calibrated",
              params={"inner_kind": ..., "inner_params": {...},
                      "center": c, "scale": a, "shift": b},
              arrays={"inner.<name>": "arrays/..."})

Inner arrays are hoisted into the outer ``arrays`` map (prefixed ``inner.``) so the container's
and the compiler's reference checks see them. The inner model is rebuilt through the
``MARGINALS`` registry, so any registered marginal can be wrapped; ``ppf``/``cdf``/``cdf_left``
are transformed exactly, so the mixed-type encoder works with it unchanged. Re-calibrating an
already calibrated marginal updates the affine parameters rather than nesting wrappers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import coarsen, coarsen_array
from ectype.fingerprint.schema import (
    ColumnSchema,
    DisclosurePolicySpec,
    Manifest,
    ModelSpec,
    TransformSpec,
)
from ectype.models import marginals as _register_marginals  # noqa: F401
from ectype.models.base import MARGINALS, MarginalModel, marginal_from_spec
from ectype.models.copulas import MIN_EIGENVALUE, nearest_correlation

KIND_CALIBRATED = "calibrated"
_INNER = "inner."
#: smallest quantile level the encoder decodes (``models.encoding.EPS``): the lower end of
#: what a latent can generate, used to keep the delta of a difference transform non-negative
_SUPPORT_LEVEL = 1e-9

#: Bounds on a single step, so one noisy measurement cannot throw a parameter far away.
MAX_SCALE_STEP = 2.0
MAX_RATE_STEP = 4.0
MAX_CORR_STEP = 0.25
#: Bounds on the *cumulative* affine pre-distortion of a marginal: scale in
#: [1 / MAX_AFFINE_SCALE, MAX_AFFINE_SCALE], shift within +-MAX_AFFINE_SHIFT_STD target std.
#: Beyond them the drift is not "post-processing distortion" any more (typically a truncating
#: constraint), and widening the marginal only feeds more rows to rejection.
MAX_AFFINE_SCALE = 2.0
MAX_AFFINE_SHIFT_STD = 1.0
CORR_LIMIT = 0.995
RATE_LIMIT = 1e-6


# ---------------------------------------------------------------------------------------------
# The "calibrated" wrapper marginal
# ---------------------------------------------------------------------------------------------


@MARGINALS.register()
class CalibratedMarginal(MarginalModel):
    """Affine pre-distortion of an inner marginal's quantile function (see module doc)."""

    kind = KIND_CALIBRATED

    def __init__(self, inner: MarginalModel, center: float = 0.0, scale: float = 1.0,
                 shift: float = 0.0) -> None:
        if not (math.isfinite(scale) and scale > 0):
            raise ValueError(f"calibrated marginal scale must be positive, got {scale!r}")
        if not (math.isfinite(center) and math.isfinite(shift)):
            raise ValueError("calibrated marginal center/shift must be finite")
        self.inner = inner
        self.center = float(center)
        self.scale = float(scale)
        self.shift = float(shift)
        self.discrete = bool(getattr(inner, "discrete", False))  # type: ignore[misc]

    # -- transform -----------------------------------------------------------------------
    def _forward(self, x: np.ndarray) -> np.ndarray:
        return self.center + self.scale * (np.asarray(x, dtype=float) - self.center) + self.shift

    def _inverse(self, y: np.ndarray) -> np.ndarray:
        return (np.asarray(y, dtype=float) - self.center - self.shift) / self.scale + self.center

    # -- MarginalModel -------------------------------------------------------------------
    @classmethod
    def fit(cls, x: np.ndarray, *, column: ColumnSchema, policy: DisclosurePolicySpec,
            rng: np.random.Generator) -> CalibratedMarginal:
        raise NotImplementedError("calibrated marginals are produced by calibrate(), not fit")

    def cdf(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.inner.cdf(self._inverse(x)), dtype=float)

    def cdf_left(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.inner.cdf_left(self._inverse(x)), dtype=float)

    def ppf(self, u: np.ndarray) -> np.ndarray:
        return self._forward(self.inner.ppf(u))

    def logpdf(self, x: np.ndarray) -> np.ndarray | None:
        lp = self.inner.logpdf(self._inverse(x))
        if lp is None:
            return None
        return np.asarray(lp, dtype=float) - math.log(self.scale)

    @property
    def n_parameters(self) -> int:
        return self.inner.n_parameters + 3

    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        inner = self.inner.to_spec(store, prefix)
        return wrap_spec(inner, center=self.center, scale=self.scale, shift=self.shift)

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> CalibratedMarginal:
        p = spec.params
        return cls(marginal_from_spec(inner_spec(spec), store),
                   center=float(p.get("center", 0.0)),  # type: ignore[arg-type]
                   scale=float(p.get("scale", 1.0)),  # type: ignore[arg-type]
                   shift=float(p.get("shift", 0.0)))  # type: ignore[arg-type]

    def __getattr__(self, name: str) -> Any:
        # Only reached for attributes not set on the wrapper: expose the inner model's extras.
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


def wrap_spec(inner: ModelSpec, *, center: float, scale: float = 1.0,
              shift: float = 0.0) -> ModelSpec:
    """Wrap ``inner`` in a ``"calibrated"`` spec (inner arrays hoisted with ``inner.``)."""
    if inner.kind == KIND_CALIBRATED:
        raise ValueError("refusing to nest calibrated marginals; update the existing wrapper")
    return ModelSpec(kind=KIND_CALIBRATED,
                     params={"inner_kind": inner.kind,
                             "inner_params": dict(inner.params),
                             "center": float(center), "scale": float(scale),
                             "shift": float(shift)},
                     arrays={f"{_INNER}{k}": v for k, v in inner.arrays.items()})


def inner_spec(spec: ModelSpec) -> ModelSpec:
    """The wrapped model's spec of a ``"calibrated"`` spec."""
    if spec.kind != KIND_CALIBRATED:
        raise ValueError(f"not a calibrated marginal spec: {spec.kind!r}")
    p = spec.params
    return ModelSpec(kind=str(p["inner_kind"]),
                     params=dict(p.get("inner_params") or {}),  # type: ignore[arg-type]
                     arrays={k[len(_INNER):]: v for k, v in spec.arrays.items()
                             if k.startswith(_INNER)})


# ---------------------------------------------------------------------------------------------
# Adjustment records
# ---------------------------------------------------------------------------------------------


@dataclass
class Adjustment:
    """One accepted (or proposed) parameter change."""

    kind: str                          # latent_correlation | missing_rate | marginal_affine
    parameter: str                     # manifest path, e.g. "model.missingness.y.rate"
    columns: list[str]
    before: dict[str, Any]
    after: dict[str, Any]
    targets: list[str]                 # calibration target ids this adjustment addresses
    drift: dict[str, Any] = field(default_factory=dict)   # measured vs target before the step
    method: str = ""
    step: float = 1.0                  # damping factor actually used
    iteration: int = 0
    objective_before: float | None = None
    objective_after: float | None = None

    def key(self) -> str:
        return f"{self.kind}:{'|'.join(self.columns)}"

    def to_dict(self) -> dict[str, Any]:
        return {"iteration": self.iteration, "kind": self.kind, "parameter": self.parameter,
                "columns": list(self.columns), "before": _json(self.before),
                "after": _json(self.after), "targets": list(self.targets),
                "drift": _json(self.drift), "method": self.method, "step": self.step,
                "objective_before": self.objective_before,
                "objective_after": self.objective_after}


def _json(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        out[k] = v
    return out


@dataclass
class State:
    """A candidate model: a manifest plus its array store (both owned, never shared)."""

    manifest: Manifest
    arrays: ArrayStore

    def clone(self) -> State:
        return State(self.manifest.model_copy(deep=True), ArrayStore(self.arrays.as_dict()))


# ---------------------------------------------------------------------------------------------
# Update rules
# ---------------------------------------------------------------------------------------------


def secant_step(history: list[tuple[float, float]], current: float, measured: float,
                target: float, *, fallback: float) -> tuple[float, str]:
    """Next parameter value aiming ``measured -> target``.

    Uses the last two distinct ``(param, measured)`` points when their slope is positive (all
    adjustable parameters here increase the statistic they drive); otherwise ``fallback``.
    """
    pts = [(p, m) for p, m in history if math.isfinite(p) and math.isfinite(m)]
    pts.append((current, measured))
    if len(pts) >= 2:
        (p0, m0), (p1, m1) = pts[-2], pts[-1]
        if abs(p1 - p0) > 1e-9:
            slope = (m1 - m0) / (p1 - p0)
            if math.isfinite(slope) and slope > 1e-6:
                return p1 + (target - m1) / slope, "secant"
    return fallback, "multiplicative"


def _damp(old: float, new: float, step: float) -> float:
    return old + step * (new - old)


def adjust_correlation(state: State, a: str, b: str, measured: float, target: float,
                       history: list[tuple[float, float]], policy: DisclosurePolicySpec,
                       step: float = 1.0, *, sign: float = 1.0, proportional: bool = True,
                       columns: list[str] | None = None) -> Adjustment | None:
    """Move the latent correlation of ``(a, b)`` so the measured correlation hits ``target``.

    For a pair that involves a column computed by a ``difference`` transform, ``a`` / ``b``
    are the model columns that stand for the measured ones (:func:`latent_slot`), ``sign``
    the product of their directions (the measured correlation then grows with
    ``sign * latent``) and ``columns`` the measured columns, for the record. The measured
    correlation of a computed column also carries what it inherits from its base, so it is
    not proportional to the latent one: pass ``proportional=False`` to start from an additive
    step instead of the multiplicative one.
    """
    joint = state.manifest.model.joint
    if joint is None or joint.kind != "gaussian_copula" or "correlation" not in joint.arrays:
        return None
    cols = [str(c) for c in joint.params.get("columns", [])]  # type: ignore[union-attr]
    if a not in cols or b not in cols:
        return None
    i, j = cols.index(a), cols.index(b)
    ref = joint.arrays["correlation"]
    r = np.array(state.arrays.get(ref), dtype=np.float64)
    raw = float(r[i, j])
    old = sign * raw
    if proportional and abs(measured) > 0.05 and measured * target > 0:
        fb = old * float(np.clip(target / measured, 1 / MAX_SCALE_STEP, MAX_SCALE_STEP))
    else:
        fb = old + (target - measured)
    points = history if sign == 1.0 else [(sign * p, m) for p, m in history]
    new, method = secant_step(points, old, measured, target, fallback=fb)
    if not proportional and method == "multiplicative":
        method = "additive"
    new = float(np.clip(new, old - MAX_CORR_STEP, old + MAX_CORR_STEP))
    new = float(np.clip(_damp(old, new, step), -CORR_LIMIT, CORR_LIMIT))
    if abs(new - old) < 1e-6:
        return None
    r[i, j] = r[j, i] = sign * new
    r = nearest_correlation(r)
    r = coarsen_array(r, policy)
    np.fill_diagonal(r, 1.0)
    r = 0.5 * (r + r.T)
    if np.min(np.linalg.eigvalsh(r)) < MIN_EIGENVALUE * 0.5:
        r = nearest_correlation(r)
    arrays = state.arrays.as_dict()
    arrays[ref] = r  # same ref, so the joint spec stays valid
    state.arrays = ArrayStore(arrays)
    return Adjustment(kind="latent_correlation", parameter=f"model.joint.correlation[{a},{b}]",
                      columns=list(columns or [a, b]), before={"latent": raw},
                      after={"latent": float(r[i, j])},
                      targets=[], drift={"measured": measured, "target": target},
                      method=f"{method}+nearest_pd", step=step)


def adjust_missing_rate(state: State, column: str, measured: float, target: float,
                        history: list[tuple[float, float]], policy: DisclosurePolicySpec,
                        step: float = 1.0) -> Adjustment | None:
    """Move the indicator rate (latent threshold) of ``column``'s missingness spec."""
    spec = _missing_spec(state.manifest, column)
    if spec is None or "rate" not in spec.params:
        return None
    old = float(spec.params["rate"])  # type: ignore[arg-type]
    if measured > 1e-9:
        fb = old * float(np.clip(target / measured, 1 / MAX_RATE_STEP, MAX_RATE_STEP))
    else:
        fb = old + (target - measured)
    new, method = secant_step(history, old, measured, target, fallback=fb)
    new = float(np.clip(new, old / MAX_RATE_STEP, min(1.0, old * MAX_RATE_STEP)))
    new = _damp(old, new, step)
    new = float(np.clip(coarsen(new, policy), RATE_LIMIT, 1.0 - RATE_LIMIT))
    if abs(new - old) < 1e-9:
        return None
    spec.params["rate"] = new
    return Adjustment(kind="missing_rate", parameter=f"model.missingness.{column}.rate",
                      columns=[column], before={"rate": old}, after={"rate": new}, targets=[],
                      drift={"measured": measured, "target": target}, method=method, step=step)


def _missing_spec(manifest: Manifest, column: str) -> ModelSpec | None:
    for key, spec in manifest.model.missingness.items():
        if str(spec.params.get("column", key)) == column or key == column:
            return spec
    return None


def adjust_marginal_affine(state: State, column: str, measured: dict[str, float],
                           target: dict[str, float], policy: DisclosurePolicySpec,
                           step: float = 1.0) -> Adjustment | None:
    """Affine pre-distortion of ``column``'s marginal so the post-processing mean/std land on
    the target. First-order model: the post-processing distortion is invariant to the step."""
    spec = state.manifest.model.marginals.get(column)
    if spec is None:
        return None
    m, s = float(measured["mean"]), float(measured["std"])
    tm, ts = float(target["mean"]), float(target["std"])
    if not all(math.isfinite(v) for v in (m, s, tm, ts)) or s <= 0 or ts <= 0:
        return None
    if spec.kind == KIND_CALIBRATED:
        c = float(spec.params.get("center", tm))  # type: ignore[arg-type]
        a = float(spec.params.get("scale", 1.0))  # type: ignore[arg-type]
        b = float(spec.params.get("shift", 0.0))  # type: ignore[arg-type]
        base = inner_spec(spec)
    else:
        c, a, b, base = coarsen(tm, policy), 1.0, 0.0, spec
    a_new = a * float(np.clip(ts / s, 1 / MAX_SCALE_STEP, MAX_SCALE_STEP))
    # Effective inner mean after post-processing: m = c + a (mu - c) + b.
    mu_minus_c = (m - c - b) / a
    b_new = tm - c - a_new * mu_minus_c
    a_new = _damp(a, a_new, step)
    b_new = _damp(b, b_new, step)
    a_cap = float(np.clip(a_new, 1.0 / MAX_AFFINE_SCALE, MAX_AFFINE_SCALE))
    b_lim = MAX_AFFINE_SHIFT_STD * ts
    b_cap = float(np.clip(b_new, -b_lim, b_lim))
    capped = a_cap != a_new or b_cap != b_new
    a_new = coarsen(a_cap, policy)
    b_new = coarsen(b_cap, policy)
    if a_new <= 0 or (abs(a_new - a) < 1e-9 and abs(b_new - b) < 1e-9 * max(1.0, abs(tm))):
        return None
    state.manifest.model.marginals[column] = wrap_spec(base, center=c, scale=a_new,
                                                       shift=b_new)
    return Adjustment(kind="marginal_affine", parameter=f"model.marginals.{column}",
                      columns=[column], before={"center": c, "scale": a, "shift": b},
                      after={"center": c, "scale": a_new, "shift": b_new}, targets=[],
                      drift={"measured_mean": m, "measured_std": s, "target_mean": tm,
                             "target_std": ts, "capped": bool(capped)},
                      method="affine_ppf" + ("+capped" if capped else ""), step=step)


# ---------------------------------------------------------------------------------------------
# Columns computed by a structural transform (format 0.3, ADR-0005)
# ---------------------------------------------------------------------------------------------


def transform_of(manifest: Manifest, column: str) -> TransformSpec | None:
    """The structural transform that computes ``column`` (``None`` for a modeled column)."""
    return next((t for t in manifest.model.transforms if t.target == column), None)


def latent_slot(manifest: Manifest, column: str) -> tuple[str, float] | None:
    """The column of the joint model that stands for ``column``, and the direction in which
    ``column`` moves with it: ``(column, 1.0)`` for a modeled column, ``(latent, sign)`` for
    the target of a ``difference`` transform (``target = base + sign * latent``), ``None`` for
    a column that has no model of its own (the target of an ``identity`` transform)."""
    t = transform_of(manifest, column)
    if t is None:
        return column, 1.0
    if t.kind == "difference" and "latent" in t.params:
        return str(t.params["latent"]), float(t.params.get("sign", 1))  # type: ignore[arg-type]
    return None


def adjust_delta_affine(state: State, transform: TransformSpec, target: dict[str, float],
                        moments: dict[str, float], policy: DisclosurePolicySpec,
                        step: float = 1.0, why: list[str] | None = None) -> Adjustment | None:
    """Affine pre-distortion of the hidden latent ``delta`` of a ``difference`` transform so
    that the post-processing mean/std of its *target column* land on ``target``.

    The column is ``base + sign * delta``. With the base left alone its mean and variance are
    ``E[base] + sign E[delta']`` and ``V[base] + V[delta'] + 2 sign Cov(base, delta')``, so
    ``delta' = alpha + beta * delta`` is solved from the two requirements, with the moments of
    base and delta measured on the calibration sample (``moments``: ``mean_base``,
    ``mean_delta``, ``var_base``, ``var_delta``, ``cov``). Same first-order model as
    :func:`adjust_marginal_affine`: the post-processing distortion is invariant to the step.

    ``delta >= 0`` has to survive: it is what makes the transform's ordering hold by
    construction. When the solved map would push the lower end of the latent below zero, only
    the mean is corrected, by rescaling delta (``delta' = beta * delta``), which cannot. When
    even that is impossible (the target mean lies on the wrong side of the base's mean) nothing
    is adjusted, and the reason is appended to ``why``.
    """
    def skip(reason: str) -> None:
        if why is not None:
            why.append(reason)

    name = transform.target
    latent = str(transform.params.get("latent"))
    sign = float(transform.params.get("sign", 1))  # type: ignore[arg-type]
    spec = state.manifest.model.marginals.get(latent)
    if spec is None:
        skip(f"the latent {latent!r} of {name!r} has no marginal")
        return None
    tm, ts = float(target["mean"]), float(target["std"])
    try:
        mb, md = float(moments["mean_base"]), float(moments["mean_delta"])
        vb, vd, cv = (float(moments[k]) for k in ("var_base", "var_delta", "cov"))
    except (KeyError, TypeError, ValueError):
        skip(f"too few rows with both {name!r} and {transform.inputs[0]!r} present to "
                    f"measure how they vary together")
        return None
    if not all(math.isfinite(v) for v in (tm, ts, mb, md, vb, vd, cv)) or vd <= 0 or ts <= 0:
        skip(f"the gap between {name!r} and {transform.inputs[0]!r} does not vary, so "
                    f"its location and scale are not identified")
        return None
    if spec.kind == KIND_CALIBRATED:
        c = float(spec.params.get("center", 0.0))  # type: ignore[arg-type]
        a = float(spec.params.get("scale", 1.0))  # type: ignore[arg-type]
        b = float(spec.params.get("shift", 0.0))  # type: ignore[arg-type]
        base = inner_spec(spec)
    else:
        c, a, b, base = 0.0, 1.0, 0.0, spec
    inner = marginal_from_spec(base, state.arrays)
    low = float(np.asarray(inner.ppf(np.array([_SUPPORT_LEVEL])), dtype=np.float64)[0])

    def lower_end(scale: float, shift: float) -> float:
        return c + scale * (low - c) + shift

    floor = min(0.0, lower_end(a, b))           # never below what the model already allows
    if transform.params.get("signed") is True:
        floor = -math.inf                       # a signed gap guarantees no ordering
    b_lim = MAX_AFFINE_SHIFT_STD * ts

    def settle(alpha: float, beta: float) -> tuple[float, float, bool] | None:
        """Compose ``delta' = alpha + beta * delta`` with the current wrapper, apply the
        cumulative caps, and refuse a result whose lower end falls below the floor."""
        a_new, b_new = beta * a, alpha + beta * (c + b) - c
        a_cap = float(np.clip(a_new, 1.0 / MAX_AFFINE_SCALE, MAX_AFFINE_SCALE))
        b_cap = float(np.clip(b_new, -b_lim, b_lim))
        capped = a_cap != a_new or b_cap != b_new
        a_new, b_new = coarsen(a_cap, policy), coarsen(b_cap, policy)
        if a_new <= 0 or lower_end(a_new, b_new) < floor - 1e-9 * max(abs(low), abs(b_new), 1.0):
            return None
        return a_new, b_new, capped

    # mean and standard deviation: beta from the variance, alpha from the mean
    beta = 1.0
    disc = cv * cv - vd * (vb - ts * ts)
    if disc >= 0:
        root = (-sign * cv + math.sqrt(disc)) / vd
        if root > 0:
            beta = float(np.clip(root, 1.0 / MAX_SCALE_STEP, MAX_SCALE_STEP))
    alpha = sign * (tm - mb) - beta * md
    method = "affine_ppf"
    done = settle(step * alpha, 1.0 + step * (beta - 1.0))
    if done is None:
        # the mean alone, by rescaling the gap: delta stays non-negative whatever the factor
        k = sign * (tm - mb) / md if md > 0 else -1.0
        if not k > 0:
            side = "below" if sign > 0 else "above"
            skip(f"the target mean of {name!r} ({tm:g}) lies {side} the mean of its "
                        f"base {transform.inputs[0]!r} ({mb:g}); no non-negative gap gives it")
            return None
        k = float(np.clip(k, 1.0 / MAX_SCALE_STEP, MAX_SCALE_STEP))
        method = "scale_ppf"
        done = settle(0.0, 1.0 + step * (k - 1.0))
        if done is None:
            skip(f"no change of the gap between {name!r} and "
                        f"{transform.inputs[0]!r} keeps it non-negative")
            return None
    a_new, b_new, capped = done
    if abs(a_new - a) < 1e-9 and abs(b_new - b) < 1e-9 * max(1.0, abs(tm)):
        return None
    state.manifest.model.marginals[latent] = wrap_spec(base, center=c, scale=a_new,
                                                       shift=b_new)
    return Adjustment(kind="delta_affine", parameter=f"model.marginals.{latent}",
                      columns=[name], before={"center": c, "scale": a, "shift": b},
                      after={"center": c, "scale": a_new, "shift": b_new}, targets=[],
                      drift={"measured_mean": mb + sign * md,
                             "measured_std": math.sqrt(max(vb + vd + 2.0 * sign * cv, 0.0)),
                             "target_mean": tm, "target_std": ts, "capped": bool(capped)},
                      method=method + ("+capped" if capped else ""), step=step)


__all__ = [
    "KIND_CALIBRATED",
    "MAX_AFFINE_SCALE",
    "MAX_AFFINE_SHIFT_STD",
    "Adjustment",
    "CalibratedMarginal",
    "State",
    "adjust_correlation",
    "adjust_delta_affine",
    "adjust_marginal_affine",
    "adjust_missing_rate",
    "inner_spec",
    "latent_slot",
    "secant_step",
    "transform_of",
    "wrap_spec",
]
