"""``mutate``: change selected statistical assumptions of a fingerprint (M26, design doc 4.5/7.3).

``mutate(fp, **changes) -> ScenarioResult`` returns a *new* fingerprint plus diagnostics. The
parent is never modified. Supported changes (each a ``{column: value}`` mapping, or a scalar
together with ``column=...``):

``shift={col: delta}``
    Adds ``delta`` to every value (continuous, discrete or datetime; datetime deltas are in the
    column's epoch unit, or a ``datetime.timedelta``). Implemented with the registered wrapper
    marginal kind ``"affine"`` (``value = a + b * inner``), so the inner model is untouched and
    the copula's rank dependence is preserved exactly.
``scale={col: factor}``
    Scales the *spread* about the current mean: ``x -> mu + factor * (x - mu)`` (mean kept).
``mean_multiplier={col: m}``
    Multiplies every value by ``m`` (``x -> m x``): the mean is multiplied by ``m`` and the shape
    and coefficient of variation are preserved, so a positive column stays positive.
    When several of these apply to one column they compose in the order mean_multiplier,
    scale, shift.
``correlation={(a, b): rho}``
    Sets the *latent* (Gaussian copula) correlation of ``a`` and ``b``, re-projects the matrix
    to the nearest positive-definite correlation and reports the achieved value. With
    ``preserve_dependencies=True`` the requested entries are held fixed and the other entries
    absorb the adjustment; otherwise the plain nearest correlation is used. Entries that cannot
    be reached within 0.05 raise :class:`ScenarioError`; smaller compromises are listed in
    ``ScenarioResult.infeasible``.
``category_probs={col: {label: p}}``
    Sets the probabilities of the named labels (which must exist) and rescales the others
    proportionally so the total is 1. If the column is a child in the encoder's conditional
    categorical tree, its conditional table is re-fitted to the new marginal by iterative
    proportional fitting (the dependence on its parent is kept); if it is a parent, its
    children's marginals shift accordingly (reported as expected collateral).
``missing_rate={col: r}``
    Sets the null rate (``0 <= r < 1``). A column without a missingness indicator gets one,
    independent of everything else in the copula.
``drift={col: {...}}``
    Convenience for gradual drift. Keys: ``periods`` (default 1) and any of ``mean_rate``
    (compounded relative mean change per period), ``shift_per_period``, ``scale_rate``
    (compounded spread change per period) and ``missing_rate_per_period``. **In v1 the drift is
    applied to the whole population**: the mutated fingerprint describes the population at the
    end of the drift (there is no within-sample gradient, because the cross-sectional model has
    no time axis).
``seasonality_strength={col: factor}`` (or ``temporal=col, seasonality_strength=factor``)
    Scales the Fourier coefficients of the temporal section's seasonal profiles. Only for
    fingerprints with ``manifest.temporal`` in a section format whose seasonal coefficients are
    stored as arrays (``regular_series`` and ``panel``); otherwise ``ScenarioError``.

``preserve_dependencies=True`` (default) keeps the latent correlations unchanged (except the
requested ones); the Gaussian copula then preserves rank dependence automatically.
``ScenarioResult.expected_to_move`` lists the measured calibration targets that are
nevertheless expected to move. It is a requested policy, not a guarantee (design doc 7.3).

Columns computed by a structural transform (format 0.3, ADR-0005)
-----------------------------------------------------------------
A ``difference`` target is generated as ``target = base + sign * delta`` with a hidden latent
``delta >= 0`` (the *gap*) modeled in its place; an ``identity`` target is ``a op b``. A request
always describes the change of the column it names, relative to the parent, whether or not that
column is computed:

* **A column that is not requested moves with its inputs.** Shifting ``start`` shifts
  ``end = start + delta`` by the same amount and leaves the gap alone. The computed columns
  that move are named in ``notes``, listed in ``expected_to_move`` and, where a parent target
  now fails, in ``collateral`` with ``"expected": True``.
* **A request on a difference target is met by changing its gap**, net of what the target
  inherits from its base in the same request:

  - ``shift`` adds the requested amount to every value of the target (``delta`` is shifted by
    ``sign * (shift - shift of the base)``);
  - ``mean_multiplier`` multiplies the gap so that the target's mean is multiplied as
    requested (the gap keeps its shape and stays non-negative);
  - ``scale`` rescales the gap about its mean so that the target's standard deviation is
    scaled as requested (its mean is kept).

  ``mean_multiplier`` and ``scale`` are solved on a sample generated from the parent, since
  they depend on how base and gap vary together. The gap must stay non-negative, or the
  ordering the transform guarantees would break: a request that needs a negative gap anywhere
  (a shift towards the base beyond the smallest gap, a ``scale`` above 1 on a gap that starts
  at 0, a mean on the wrong side of the base's mean) raises :class:`ScenarioError` with the
  share of rows affected and what to request instead. Datetime targets support ``shift`` only,
  like every datetime column.
* ``missing_rate`` on a difference target sets the rate of the gap's missingness indicator so
  that the target's null rate is the requested one. The target is missing whenever its base
  is, so a rate below the base's raises :class:`ScenarioError`.
* ``correlation`` with a difference target is translated to the latent that stands for it in
  the copula, its gap (with the transform's sign): what the target inherits from its base is
  left as it is. Between two structurally linked columns (a target and a column it is computed
  from, or two targets sharing an input) the dependence is structural, not a correlation
  parameter, and the request raises :class:`ScenarioError`. The hidden latent can still be
  addressed by its own name (``correlation={("__delta__end", "start"): 0.3}``).
* **An identity target is derived**: it has no model of its own, and every request on it
  raises :class:`ScenarioError` naming the inputs to change instead.

Targets: the parent's targets no longer describe the mutated population, so the calibration
*and* sealed targets of the result are **recomputed on a sample generated from the mutated
model** (seed stream ``"scenario"``). ``manifest.diagnostics["targets_source"]`` records this,
and ``provenance.lineage`` gets ``{"op": "mutate", "parent": <content hash>, "changes": ...}``.
"""

from __future__ import annotations

import datetime as _dt
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ectype.errors import ScenarioError
from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.schema import (
    ColumnSchema,
    Manifest,
    ModelSpec,
    ReservedSection,
    TargetSet,
    TransformSpec,
)
from ectype.models import marginals as _marginals  # noqa: F401 (registers kinds)
from ectype.models.base import MARGINALS, MarginalModel, marginal_from_spec
from ectype.models.copulas import GaussianCopula, IndependentJoint
from ectype.rng import stream
from ectype.scenarios.feasibility import (
    PIN_RAISE,
    PIN_REPORT,
    Structure,
    check_rho,
    constraint_violation_share,
    explain_not_pd,
    marginal_mean,
    pinned_correlation,
    value_violation_share,
)
from ectype.types import LogicalType, Role

MISSING_PREFIX = "__missing__"
_NUMERIC = (LogicalType.CONTINUOUS, LogicalType.DISCRETE)
_CATEGORY = (LogicalType.CATEGORICAL, LogicalType.BOOLEAN)

#: metrics unchanged by a positive affine change of one of their columns
AFFINE_INVARIANT = frozenset({
    "bivariate.spearman", "bivariate.kendall", "bivariate.pearson",
    "bivariate.correlation_ratio", "bivariate.mutual_info", "missingness.co_missing",
    "univariate.missing_rate",
})
#: share of mass violating a single-column hard constraint above which a request is refused
VIOLATION_RAISE = 0.5
VIOLATION_REPORT = 0.005
DEFAULT_SAMPLE = 20_000
#: smallest quantile level the encoder decodes (``models.encoding.EPS``): the lower end of
#: what a marginal can generate, used to check that a changed gap stays non-negative
_SUPPORT_LEVEL = 1e-9
#: change kinds that are an exact positive-affine map of the column's values ...
_AFFINE_KINDS = frozenset({"affine", "shifted"})
#: ... and those that only change how often the column is null
_MISSING_KINDS = frozenset({"missing", "missing_dependent"})


def _missing_name(col: str) -> str:
    return f"{MISSING_PREFIX}{col}"


# ---------------------------------------------------------------------------------------------
# the "affine" wrapper marginal
# ---------------------------------------------------------------------------------------------


@MARGINALS.register()
class AffineMarginal(MarginalModel):
    """``value = a + b * inner`` with ``b > 0`` (a monotone wrapper around any marginal).

    Spec: ``params = {"a", "b", "inner": {"kind", "params"}}`` and the inner model's arrays
    under ``"inner.<name>"``. Nested affine wrappers are collapsed by :func:`affine_spec`.

    A whole-number (discrete) inner model under a map that does not take whole numbers to
    whole numbers (``b != 1``, or ``a`` not a whole number) has ``"spread": true``: the value
    ``y = a + b * k`` of a draw ``k`` is written as ``floor(y)`` or ``floor(y) + 1``, the upper
    one with probability ``y - floor(y)``, decided by the draw's position within its step of
    the quantile function (the level ``u`` the decoder already has). The mean is then exactly
    ``a + b * mean``; rounding ``y`` to the nearest whole number instead keeps small counts
    where they were (``round(1.1 * k) == k`` for ``k <= 4``), and a requested change fell short.
    """

    kind = "affine"

    def __init__(self, inner: MarginalModel, a: float = 0.0, b: float = 1.0, *,
                 spread: bool = False, lower: float | None = None,
                 upper: float | None = None) -> None:
        if not (math.isfinite(a) and math.isfinite(b)) or b <= 0:
            raise ValueError(f"affine marginal needs finite a and b > 0, got a={a}, b={b}")
        self.inner = inner
        self.a = float(a)
        self.b = float(b)
        self.discrete = bool(getattr(inner, "discrete", False))
        self.spread = bool(spread) and self.discrete
        #: whole numbers a spread value is never written below or above (the column's
        #: single-column hard bounds: rounding never breaks them)
        self.lower = None if lower is None else float(lower)
        self.upper = None if upper is None else float(upper)
        self._pmf: tuple[np.ndarray, np.ndarray] | None = None

    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None) -> AffineMarginal:  # noqa: D102
        raise NotImplementedError("affine marginals are built by scenarios.mutate, not fitted")

    def _y(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.a) / self.b

    # -- stochastic rounding of a whole-number inner model ------------------------------------
    def _spread_pmf(self) -> tuple[np.ndarray, np.ndarray]:
        """Support and probabilities of the written whole numbers."""
        if self._pmf is None:
            k = discrete_support(self.inner)
            cum = np.asarray(self.inner.cdf(k), dtype=np.float64)
            p = np.clip(np.diff(np.concatenate([[0.0], cum])), 0.0, None)
            y = self.a + self.b * k
            lo = np.floor(y)
            up = y - lo
            vals = self._bounded(np.concatenate([lo, lo + 1.0]), np.concatenate([k, k]))
            mass = np.concatenate([p * (1.0 - up), p * up])
            support, inv = np.unique(vals, return_inverse=True)
            self._pmf = support, np.bincount(inv, weights=mass, minlength=support.size)
        return self._pmf

    def _bounded(self, v: np.ndarray, k: np.ndarray) -> np.ndarray:
        """Rounding of a row whose parent value ``k`` keeps the bounds never breaks them: a
        value written below ``lower`` (above ``upper``) is written at it. A row whose parent
        value was out of bounds already is left as it is (the rules reject it, as before)."""
        if self.lower is not None:
            v = np.where((k >= self.lower) & (v < self.lower), self.lower, v)
        if self.upper is not None:
            v = np.where((k <= self.upper) & (v > self.upper), self.upper, v)
        return v

    def _spread_cdf(self, x: Any) -> np.ndarray:
        support, pmf = self._spread_pmf()
        cum = np.cumsum(pmf)
        j = np.searchsorted(support, np.floor(np.asarray(x, dtype=np.float64) + 1e-9),
                            side="right")
        return np.asarray(np.where(j > 0, cum[np.maximum(j - 1, 0)], 0.0), dtype=np.float64)

    def cdf(self, x):
        if self.spread:
            return self._spread_cdf(x)
        return self.inner.cdf(self._y(x))

    def cdf_left(self, x):
        if self.spread:
            return self._spread_cdf(np.ceil(np.asarray(x, dtype=np.float64) - 1e-9) - 1.0)
        return self.inner.cdf_left(self._y(x))

    def ppf(self, u):
        if not self.spread:
            return self.a + self.b * np.asarray(self.inner.ppf(u), dtype=np.float64)
        u = np.asarray(u, dtype=np.float64)
        k = np.asarray(self.inner.ppf(u), dtype=np.float64)
        lo_u = np.asarray(self.inner.cdf_left(k), dtype=np.float64)
        hi_u = np.asarray(self.inner.cdf(k), dtype=np.float64)
        width = hi_u - lo_u
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.where(width > 0, (u - lo_u) / np.where(width > 0, width, 1.0), 0.5)
        v = np.clip(v, 0.0, 1.0)
        y = self.a + self.b * k
        lo = np.floor(y)
        return self._bounded(lo + (v >= 1.0 - (y - lo)), k)

    def logpdf(self, x):
        if self.spread:
            support, pmf = self._spread_pmf()
            xs = np.asarray(x, dtype=np.float64)
            j = np.clip(np.searchsorted(support, xs), 0, support.size - 1)
            with np.errstate(divide="ignore"):
                return np.where(support[j] == xs, np.log(pmf[j]), -np.inf)
        lp = self.inner.logpdf(self._y(x))
        if lp is None:
            return None
        return lp if self.discrete else lp - math.log(self.b)

    @property
    def n_parameters(self) -> int:
        return self.inner.n_parameters + 2

    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        inner = self.inner.to_spec(store, f"{prefix}inner.")
        return affine_spec(inner, self.a, self.b, spread=self.spread, lower=self.lower,
                           upper=self.upper)

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> AffineMarginal:
        p = spec.params
        inner = p["inner"]
        if not isinstance(inner, dict):
            raise ValueError("affine marginal spec has no inner model")
        ispec = ModelSpec(kind=str(inner["kind"]), params=dict(inner.get("params", {})),
                          arrays={k[len("inner."):]: v for k, v in spec.arrays.items()
                                  if k.startswith("inner.")})
        return cls(marginal_from_spec(ispec, store), float(p["a"]),  # type: ignore[arg-type]
                   float(p["b"]), spread=bool(p.get("spread", False)),  # type: ignore[arg-type]
                   lower=_opt(p.get("lower")), upper=_opt(p.get("upper")))

    def __repr__(self) -> str:
        return f"AffineMarginal({self.a:.6g} + {self.b:.6g} * {self.inner!r})"


#: widest whole-number range a spread affine marginal enumerates
MAX_SPREAD_GRID = 5_000_000


def discrete_support(m: MarginalModel) -> np.ndarray:
    """Sorted support points of a whole-number marginal (its values, a mixture's grid, or the
    whole numbers between its 1e-12 quantiles)."""
    grid = getattr(m, "_grid", None)
    if grid is not None:
        return np.asarray(grid, dtype=np.float64)
    if isinstance(m, AffineMarginal):
        if m.spread:
            return m._spread_pmf()[0]
        return m.a + m.b * discrete_support(m.inner)
    vals = getattr(m, "values", None)
    if vals is not None:
        return np.unique(np.asarray(vals, dtype=np.float64))
    lo = float(np.asarray(m.ppf(np.array([1e-12])))[0])
    hi = float(np.asarray(m.ppf(np.array([1 - 1e-12])))[0])
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi - lo > MAX_SPREAD_GRID:
        raise ScenarioError(f"the support of the whole-number marginal {m.kind!r} is too wide "
                            f"to rescale")
    return np.arange(math.floor(lo), math.ceil(hi) + 1, dtype=np.float64)


def needs_spread(inner: MarginalModel, a: float, b: float) -> bool:
    """Whether ``a + b * inner`` on a whole-number inner model is written by stochastic
    rounding (the map does not take whole numbers to whole numbers)."""
    if not getattr(inner, "discrete", False):
        return False
    return not (b == 1.0 and float(a).is_integer())


def _opt(x: Any) -> float | None:
    return None if x is None else float(x)


def affine_spec(inner: ModelSpec, a: float, b: float, *, spread: bool = False,
                lower: float | None = None, upper: float | None = None) -> ModelSpec:
    """Spec of ``a + b * inner`` built from an existing spec (no array copies). An ``affine``
    inner spec is collapsed: ``a + b (a0 + b0 y) = (a + b a0) + (b b0) y``; the result is
    spread when either is (see :class:`AffineMarginal`)."""
    if inner.kind == AffineMarginal.kind:
        a0, b0 = float(inner.params["a"]), float(inner.params["b"])  # type: ignore[arg-type]
        params: dict[str, Any] = {"a": a + b * a0, "b": b * b0, "inner": inner.params["inner"]}
        if spread or inner.params.get("spread"):
            params["spread"] = True
        _bounds(params, lower, upper)
        return ModelSpec(kind=AffineMarginal.kind, params=params, arrays=dict(inner.arrays))
    params = {"a": float(a), "b": float(b),
              "inner": {"kind": inner.kind, "params": dict(inner.params)}}
    if spread:
        params["spread"] = True
        _bounds(params, lower, upper)
    return ModelSpec(kind=AffineMarginal.kind, params=params,
                     arrays={f"inner.{k}": v for k, v in inner.arrays.items()})


def _bounds(params: dict[str, Any], lower: float | None, upper: float | None) -> None:
    if lower is not None:
        params["lower"] = float(lower)
    if upper is not None:
        params["upper"] = float(upper)


def written_bounds(new: MarginalModel, col: ColumnSchema,
                   constraints: Sequence[Any]) -> tuple[float | None, float | None]:
    """The whole numbers a spread change may write, as ``(lower, upper)``: the smallest and
    largest values of its support that every single-column hard constraint on ``col``
    allows, where a constraint excludes some at an end (``None`` where it does not).
    Rounding down (or up) then never writes a value the rules reject."""
    from ectype.scenarios.feasibility import single_column_constraints, value_violation_share

    if not isinstance(new, AffineMarginal) or not new.spread:
        return None, None
    if not single_column_constraints(constraints, col.name):
        return None, None
    support = new._spread_pmf()[0]
    ok = np.array([not any(v > 0 for v in value_violation_share(
        np.array([x]), col, constraints).values()) for x in support])
    if ok.all() or not ok.any():
        return None, None
    allowed = support[ok]
    lower = float(allowed.min()) if not ok[0] else None
    upper = float(allowed.max()) if not ok[-1] else None
    return lower, upper


# ---------------------------------------------------------------------------------------------
# result
# ---------------------------------------------------------------------------------------------


@dataclass
class ScenarioResult:
    """A mutated fingerprint plus the diagnostics of the mutation.

    * ``requested``: the normalized request, keyed like ``"shift[income]"``.
    * ``achieved``: the value measured on a sample generated from the mutated fingerprint.
    * ``checks``: per key ``{"requested", "achieved", "tolerance", "within_tolerance"}``.
    * ``collateral``: parent calibration targets that passed on a sample of the parent but fail
      (moved beyond tolerance) on a sample of the mutated model, excluding the targets the
      request changes on purpose. Each entry says whether the move was ``expected``.
    * ``expected_to_move``: target ids the analysis expected to move (see
      ``preserve_dependencies``). A column computed by a structural transform moves with its
      inputs: when only an input is requested, the computed column's targets are listed here
      (and in ``collateral``, as expected, where they now fail).
    * ``infeasible``: empty, or explanations of requests that could only be met approximately
      (requests that cannot be met at all raise :class:`ScenarioError`).
    * ``effects``: per column, its statistics before and after (mean, spread, category shares,
      missing share) and how they moved, measured on the same two samples as ``achieved``.
    * ``limits``: the hard constraints that tie a changed column to other columns and hold
      the change back (ADR-0025, section 4): per request key and rule, the share of rows the
      change makes break it, the expected and the achieved value, and the request that moves
      the tied columns together.
    """

    fingerprint: Fingerprint
    requested: dict[str, Any]
    achieved: dict[str, Any]
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    collateral: list[dict[str, Any]] = field(default_factory=list)
    expected_to_move: list[str] = field(default_factory=list)
    infeasible: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    limits: list[dict[str, Any]] = field(default_factory=list)
    #: per column ``{"before", "after", "change", "source", "n"}``: what moved, measured on
    #: the parent's and the new fingerprint's samples (ADR-0025, ``scenarios.effects``)
    effects: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.infeasible and all(c["within_tolerance"] for c in self.checks.values())

    def to_dict(self, *, effects: bool = True) -> dict[str, Any]:
        """The result as JSON. ``effects=False`` leaves out the per-column statistics (the
        mutated fingerprint's ``scenario`` diagnostics are written that way)."""
        return json_safe({
            **({"effects": self.effects} if effects and self.effects else {}),
            "requested": self.requested, "achieved": self.achieved, "checks": self.checks,
            "collateral": self.collateral, "expected_to_move": self.expected_to_move,
            "infeasible": self.infeasible, "notes": self.notes,
            **({"limits": self.limits} if self.limits else {}),
        })

    def summary(self) -> str:
        lines = ["scenario: " + ("all requested changes achieved" if self.ok else
                                 "some requested changes were not fully achieved")]
        for k, c in self.checks.items():
            flag = "ok " if c["within_tolerance"] else "OFF"
            lines.append(f"  [{flag}] {k}: requested {c['requested']!r}, achieved "
                         f"{c['achieved']!r} (tolerance {c['tolerance']!r})")
        if self.collateral:
            lines.append(f"  collateral: {len(self.collateral)} calibration target(s) moved "
                         f"beyond tolerance: " + ", ".join(t["id"] for t in self.collateral[:10]))
        for msg in self.infeasible:
            lines.append(f"  infeasible: {msg}")
        lines.append("  targets were recomputed on a sample generated from the mutated model")
        return "\n".join(lines)


def json_safe(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {(",".join(map(str, k)) if isinstance(k, tuple) else str(k)): json_safe(v)
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, _dt.timedelta | _dt.date):
        return str(obj)
    return obj


# ---------------------------------------------------------------------------------------------
# target recomputation (shared with merge and authoring)
# ---------------------------------------------------------------------------------------------


def sample_seed(seed: int, *names: str) -> int:
    return int(stream(int(seed), "scenario", *names).integers(0, 2**31 - 1))


def untargeted(manifest: Manifest, arrays: ArrayStore,
               diagnostics: dict[str, Any] | None = None) -> Fingerprint:
    """A fingerprint with empty target sets (only for generating its reference sample)."""
    return Fingerprint.build(manifest, arrays, TargetSet(kind="calibration"),
                             TargetSet(kind="sealed"), diagnostics=diagnostics)


def retarget(fp: Fingerprint, *, n: int, seed: int, op: str,
             sample: pl.DataFrame | None = None,
             max_pairs: int | None = None) -> tuple[Fingerprint, pl.DataFrame]:
    """Recompute calibration and sealed targets of ``fp`` on a sample generated from ``fp``
    itself (``seed`` is the generation seed) and record that in
    ``manifest.diagnostics["targets_source"]``."""
    from ectype.fingerprint.targets import build_targets
    from ectype.generation.generator import Generator
    from ectype.profiling.reference import model_view

    if sample is None:
        # (measured as the targets are: reference keys as group sizes, ADR-0013; a sample a
        # caller passes in is in that form already)
        sample = model_view(Generator(fp).generate(int(n), seed=int(seed)), fp.manifest)
    m = fp.manifest.model_copy(deep=True)
    if max_pairs is None:
        max_pairs = int(m.provenance.config.get("max_pairs", 200) or 200)  # type: ignore[arg-type]
    calib, sealed = build_targets(sample, m.columns, m.disclosure_policy,
                                  seed=m.targets.partition_seed,
                                  sealed_fraction=m.targets.sealed_fraction, max_pairs=max_pairs)
    m.diagnostics["targets_source"] = {
        "kind": "generated_sample", "op": op, "n": int(sample.height),
        "generation_seed": int(seed), "seed_stream": "scenario",
        "note": "targets describe the modeled (mutated/merged/authored) population, measured on "
                "a sample generated from this fingerprint; they are not source measurements",
    }
    out = Fingerprint.build(m, fp.arrays, calib, sealed, diagnostics=fp.diagnostics)
    return out, sample


# ---------------------------------------------------------------------------------------------
# normalisation of the request
# ---------------------------------------------------------------------------------------------


def _per_column(name: str, value: Any, column: str | None) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {str(k): v for k, v in value.items()}
    if column is None:
        raise ScenarioError(f"{name}={value!r} needs a column: pass {{column: value}} or "
                            f"column=...")
    return {column: value}


def _number(x: Any, what: str) -> float:
    if isinstance(x, bool):
        raise ScenarioError(f"{what}: expected a number, got {x!r}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ScenarioError(f"{what}: expected a number, got {x!r}") from None
    if not math.isfinite(v):
        raise ScenarioError(f"{what}: must be finite, got {v}")
    return v


def current_missing_rates(fp: Fingerprint) -> dict[str, float]:
    """The null rate per column that ``drift`` starts from: the rate of the missingness
    indicator for a modeled column and, for a column computed by a structural transform (it
    has no indicator of its own), the null fraction recorded in its schema."""
    out = {c: float(s.params.get("rate", 0.0))  # type: ignore[arg-type]
           for c, s in fp.manifest.model.missingness.items()}
    schemas = {c.name: c for c in fp.manifest.columns}
    for t in fp.manifest.model.transforms:
        if t.target in schemas:
            out[t.target] = float(schemas[t.target].null_fraction)
    return out


def linked_groups(fp: Fingerprint, columns: Sequence[str]) -> list[list[str]]:
    """The requested ``columns`` split into the groups that have to be checked together:
    structurally linked columns form one group, because a request on a computed column is met
    net of what its inputs do in the same request. Without structural transforms every column
    is its own group."""
    structure = Structure(fp.manifest)
    groups: list[list[str]] = []
    for col in dict.fromkeys(columns):
        linked = [g for g in groups if any(structure.related(col, other) for other in g)]
        if not linked:
            groups.append([col])
            continue
        for g in linked[1:]:
            linked[0].extend(g)
            groups.remove(g)
        linked[0].append(col)
    return groups


_DRIFT_KEYS = {"periods", "mean_rate", "shift_per_period", "scale_rate",
               "missing_rate_per_period"}


def _expand_drift(drift: dict[str, Any], mm: dict[str, float], sc: dict[str, float],
                  sh: dict[str, Any], mr: dict[str, float], current_rate: dict[str, float],
                  notes: list[str]) -> None:
    for col, spec in drift.items():
        if not isinstance(spec, Mapping):
            raise ScenarioError(f"drift[{col!r}] must be a mapping of {sorted(_DRIFT_KEYS)}")
        bad = set(spec) - _DRIFT_KEYS
        if bad:
            raise ScenarioError(f"drift[{col!r}]: unknown keys {sorted(bad)}; allowed "
                                f"{sorted(_DRIFT_KEYS)}")
        periods = _number(spec.get("periods", 1), f"drift[{col!r}].periods")
        if periods < 0:
            raise ScenarioError(f"drift[{col!r}].periods must be >= 0")
        if "mean_rate" in spec:
            r = _number(spec["mean_rate"], f"drift[{col!r}].mean_rate")
            if r <= -1:
                raise ScenarioError(f"drift[{col!r}].mean_rate must be > -1")
            mm[col] = mm.get(col, 1.0) * (1.0 + r) ** periods
        if "scale_rate" in spec:
            r = _number(spec["scale_rate"], f"drift[{col!r}].scale_rate")
            if r <= -1:
                raise ScenarioError(f"drift[{col!r}].scale_rate must be > -1")
            sc[col] = sc.get(col, 1.0) * (1.0 + r) ** periods
        if "shift_per_period" in spec:
            d = _number(spec["shift_per_period"], f"drift[{col!r}].shift_per_period")
            sh[col] = _number(sh.get(col, 0.0), "shift") + d * periods
        if "missing_rate_per_period" in spec:
            if col in mr:
                raise ScenarioError(f"missing_rate and drift both set the null rate of {col!r}")
            d = _number(spec["missing_rate_per_period"], f"drift[{col!r}]")
            mr[col] = current_rate.get(col, 0.0) + d * periods
    if drift:
        notes.append("drift is applied to the whole population in v1: the result describes the "
                     "population at the end of the drift (no within-sample time gradient)")


# ---------------------------------------------------------------------------------------------
# mutate
# ---------------------------------------------------------------------------------------------


@dataclass
class _GapMoments:
    """What a request on a difference target is solved from: the mean of its base *after* the
    changes applied so far, of its gap and of the target itself and, when measured on rows, the
    second moments."""

    mean_base: float
    mean_gap: float
    mean_target: float
    var_base: float | None = None
    var_gap: float | None = None
    cov: float | None = None                    # of the changed base and the gap
    std_target: float | None = None


class _Rows:
    """A sample of the parent's rows in the value domain, and the values the same rows take
    after the changes applied so far: ``a + b * value`` for a plain column, the new base plus
    the changed gap for a difference target, the recomputed formula for an identity target.
    That is exact (rounding aside) while the joint model is unchanged, which is what lets a
    request on a computed column be solved on data."""

    def __init__(self, st: _State, frame: pl.DataFrame) -> None:
        self.st = st
        self.frame = frame
        self._parent: dict[str, np.ndarray] = {}

    def parent(self, col: str) -> np.ndarray:
        if col not in self._parent:
            from ectype.io.values import column_to_values

            self._parent[col] = np.asarray(
                column_to_values(self.frame.get_column(col), self.st.columns[col]),
                dtype=np.float64)
        return self._parent[col]

    def gap(self, t: TransformSpec) -> np.ndarray:
        return Structure.sign(t) * (self.parent(t.target) - self.parent(t.inputs[0]))

    def new(self, col: str) -> np.ndarray:
        t = self.st.structure.transform(col)
        if t is None:
            a, b = self.st.affine.get(col, (0.0, 1.0))
            return a + b * self.parent(col)
        if t.kind == "difference":
            a, b = self.st.affine.get(Structure.latent(t), (0.0, 1.0))
            return self.new(t.inputs[0]) + Structure.sign(t) * (a + b * self.gap(t))
        if t.kind == "copy":                    # the copies move with their base
            scale = float(t.params.get("scale", 1))  # type: ignore[arg-type]
            old = self.parent(col)
            same = np.isclose(old, self.parent(t.inputs[0]) * scale, rtol=1e-12, atol=0.0)
            return np.where(same, self.new(t.inputs[0]) * scale, old)
        x, y = (self.new(c) for c in t.inputs)
        op = t.params.get("op")
        with np.errstate(all="ignore"):
            return x + y if op == "+" else (x - y if op == "-" else x * y)


class _State:
    """Mutable working copy of the fingerprint's model.

    ``reference`` supplies a sample generated from the parent, for the requests that are
    solved on data (``mean_multiplier`` / ``scale`` on a column computed by a transform). It is
    called at most once, and only when such a request is made. Without it nothing is ever
    generated (a dry run): those requests are then checked for form only.
    """

    def __init__(self, fp: Fingerprint,
                 reference: Callable[[], pl.DataFrame] | None = None) -> None:
        self.parent = fp
        self.manifest = fp.manifest.model_copy(deep=True)
        self.arrays = ArrayStore(fp.arrays.as_dict())
        self.model = self.manifest.model
        self.columns = {c.name: c for c in self.manifest.columns}
        self.notes: list[str] = []
        self.infeasible: list[str] = []
        self.requested: dict[str, Any] = {}
        self.expected: dict[str, float] = {}          # key -> expected measured value
        self.changed: dict[str, set[str]] = {}        # column -> change kinds
        #: which columns are computed by a structural transform, and from what
        self.structure = Structure(self.manifest)
        #: the change ``value -> a + b * value`` this request applies, per column of the joint
        #: model (plain columns and the hidden gaps of difference targets)
        self.affine: dict[str, tuple[float, float]] = {}
        #: whole-number columns changed by stochastic rounding (``AffineMarginal.spread``)
        self.rounded: set[str] = set()
        #: correlation requests translated to a hidden gap: ``"a,b" -> (slot a, slot b, sign)``
        self.translated: dict[str, tuple[str, str, float]] = {}
        self._reference = reference
        self._rows: _Rows | None = None

    def feature(self, col: str, what: str) -> ColumnSchema:
        """The schema of a column that can be mutated: a modeled feature, or a column computed
        by a ``difference`` transform (modeled through its hidden gap)."""
        if col not in self.columns:
            raise ScenarioError(f"{what}: unknown column {col!r}; columns are "
                                f"{sorted(self.columns)}")
        t = self.structure.transform(col)
        if t is not None:
            if t.kind == "identity":
                raise ScenarioError(
                    f"{what}: column {col!r} is derived ({Structure.formula(t)}, an identity "
                    f"transform): it has no model of its own and cannot be mutated directly. "
                    f"Mutate its input(s) {', '.join(repr(c) for c in t.inputs)} instead; "
                    f"{col!r} is recomputed from them")
            if t.kind == "copy":
                raise ScenarioError(
                    f"{what}: column {col!r} is a near-copy of {t.inputs[0]!r} (a copy "
                    f"transform, ADR-0021): it is a copy of its base on most rows and cannot "
                    f"be mutated on its own. Mutate {t.inputs[0]!r} instead; the copies move "
                    f"with it")
            if t.kind != "difference" or Structure.latent(t) not in self.model.marginals:
                raise ScenarioError(f"{what}: column {col!r} is computed by a {t.kind!r} "
                                    f"transform that this engine cannot mutate")
            return self.columns[col]
        for pair in self.model.coordinates:
            if col in (pair.latitude, pair.longitude):
                raise ScenarioError(
                    f"{what}: column {col!r} is one half of the coordinate pair "
                    f"({pair.latitude!r}, {pair.longitude!r}), modelled as one place "
                    f"(ADR-0017): it has no model of its own and cannot be mutated directly. "
                    f"Fit with the pair as two columns to model the column itself (Python: "
                    f"Profiler(coordinates='off'); command line: ectype profile "
                    f"--no-coordinates)")
        for spec in self.model.sums:
            # a column a sum computes (ADR-0014) has no model of its own
            made = (spec.parts if spec.mode in ("split", "ratio")
                    else [spec.total] if spec.mode == "sum" else [])
            if col in made:
                from ectype.profiling.sums import sum_text

                hint = (f"Mutate its base {spec.total!r} instead: the column keeps its ratio "
                        f"to it (a replicate weight, ADR-0023)" if spec.mode == "ratio"
                        else f"Mutate its total {spec.total!r} instead: the parts keep their "
                        f"shares of it" if spec.mode == "split" and spec.total is not None
                        else "Mutate its parts instead" if spec.mode == "sum"
                        else "Its share of the constant total is modeled, not the column")
                raise ScenarioError(
                    f"{what}: column {col!r} is computed by a sum ({sum_text(spec)}, mode "
                    f"{spec.mode}): it has no model of its own and cannot be mutated directly. "
                    f"{hint}, or fit without the sums the profiler finds by itself to model "
                    f"the column itself (Python: Profiler(structure='confirmed'); command "
                    f"line: ectype profile --structure confirmed; a sum you declared stays)")
        if col not in self.model.marginals or col not in self.model.encodings:
            raise ScenarioError(f"{what}: column {col!r} is not a modeled feature (role "
                                f"{self.columns[col].role!s}); only modeled columns can be "
                                f"mutated")
        return self.columns[col]

    def marginal(self, col: str) -> MarginalModel:
        return marginal_from_spec(self.model.marginals[col], self.arrays)

    def mark(self, col: str, kind: str) -> None:
        self.changed.setdefault(col, set()).add(kind)

    # -- structural transforms -----------------------------------------------------------------
    def rows(self) -> _Rows | None:
        """Parent rows to solve a request on, or ``None`` in a dry run (no ``reference``)."""
        if self._rows is None and self._reference is not None:
            self._rows = _Rows(self, self._reference())
        return self._rows

    def shift_of(self, col: str) -> float | None:
        """The amount the request so far adds to every value of ``col`` (0.0 when it does not
        move), or ``None`` when ``col`` changes in any other way."""
        t = self.structure.transform(col)
        if t is None:
            a, b = self.affine.get(col, (0.0, 1.0))
            return a if b == 1.0 else None
        shifts = [self.shift_of(c) for c in t.inputs]
        if any(s is None for s in shifts):
            return None
        if t.kind == "difference":
            a, b = self.affine.get(Structure.latent(t), (0.0, 1.0))
            return shifts[0] + Structure.sign(t) * a if b == 1.0 else None  # type: ignore[operator]
        op = t.params.get("op") if t.kind == "identity" else None
        if op == "+":
            return shifts[0] + shifts[1]  # type: ignore[operator]
        if op == "-":
            return shifts[0] - shifts[1]  # type: ignore[operator]
        return 0.0 if all(s == 0.0 for s in shifts) else None

    def model_mean(self, col: str, *, new: bool) -> float | None:
        """Mean of ``col`` from the marginals alone (no data): of the parent, or with
        ``new=True`` after the changes applied so far. ``None`` where it has no closed form (a
        product)."""
        t = self.structure.transform(col)
        if t is None or t.kind == "difference":
            name = col if t is None else Structure.latent(t)
            spec = self.parent.manifest.model.marginals.get(name)
            if spec is None:
                return None
            mu = marginal_mean(marginal_from_spec(spec, self.parent.arrays))
            if new:
                a, b = self.affine.get(name, (0.0, 1.0))
                mu = a + b * mu
            if t is None:
                return mu
            base = self.model_mean(t.inputs[0], new=new)
            return None if base is None else base + Structure.sign(t) * mu
        means = [self.model_mean(c, new=new) for c in t.inputs]
        op = t.params.get("op") if t.kind == "identity" else None
        if any(m is None for m in means) or op not in ("+", "-"):
            return None
        return means[0] + means[1] if op == "+" else means[0] - means[1]  # type: ignore[operator]

    def gap_moments(self, t: TransformSpec) -> _GapMoments | None:
        """Moments for a request on the difference target of ``t``: measured on the parent rows
        when there are any, else the means the marginals give (no second moments)."""
        base, sign = t.inputs[0], Structure.sign(t)
        rows = self.rows()
        if rows is not None:
            b_new, gap, target = rows.new(base), rows.gap(t), rows.parent(t.target)
            ok = np.isfinite(b_new) & np.isfinite(gap) & np.isfinite(target)
            if int(ok.sum()) < 3:
                return None
            b_new, gap, target = b_new[ok], gap[ok], target[ok]
            c = np.cov(b_new, gap, bias=True)
            return _GapMoments(float(b_new.mean()), float(gap.mean()), float(target.mean()),
                               float(c[0, 0]), float(c[1, 1]), float(c[0, 1]),
                               float(target.std()))
        mean_new, mean_old = self.model_mean(base, new=True), self.model_mean(base, new=False)
        spec = self.parent.manifest.model.marginals.get(Structure.latent(t))
        if mean_new is None or mean_old is None or spec is None:
            return None
        mean_gap = marginal_mean(marginal_from_spec(spec, self.parent.arrays))
        return _GapMoments(mean_new, mean_gap, mean_old + sign * mean_gap)


ROUNDING_NOTE = (
    "{col}: a whole-number column changed by stochastic rounding: each value a + b * k is "
    "written as one of the two whole numbers next to it, with the chance that keeps the mean, "
    "so the mean moves exactly as requested and the spread grows by the rounding's own "
    "variance (about x1.13 instead of x1.10 for +10% on a count of mean 1.5)")


def _datetime_delta(delta: Any, col: ColumnSchema) -> float:
    if isinstance(delta, _dt.timedelta):
        if col.is_date or col.datetime_unit == "d":
            return delta.total_seconds() / 86400.0
        return delta.total_seconds() * 1e6
    return _number(delta, f"shift[{col.name!r}]")


def _check_single_column_constraints(st: _State, col: str, shares: dict[str, float],
                                     before: dict[str, float]) -> None:
    """Refuse a change that makes most of ``col`` violate one of its single-column hard
    constraints; report one that makes rejection truncate it."""
    for cid, share in shares.items():
        extra = share - before.get(cid, 0.0)
        if share >= VIOLATION_RAISE:
            raise ScenarioError(
                f"infeasible: after the change most of {col!r}'s distribution violates hard "
                f"constraint {cid!r}; rejection sampling would have to discard most of the "
                f"population, so the requested change cannot be met. Relax or remove the "
                f"constraint, or request a smaller change",
                details={"column": col, "rule": cid, "violating_share": share})
        if extra > VIOLATION_REPORT:
            st.infeasible.append(
                f"{col}: {share:.1%} of the mutated distribution violates hard constraint "
                f"{cid!r} and will be rejected at generation, so the achieved distribution "
                f"is truncated relative to the request")


def _moved_bounds(cs: ColumnSchema, shift: float | None) -> dict[str, Any]:
    """Support bounds of a computed column after a change: moved by an exact ``shift``, unknown
    (``None``) after any other change."""
    return {name: (None if shift is None else value + shift)
            for name, value in (("min_value", cs.min_value), ("max_value", cs.max_value))
            if value is not None}


def _lower_end(m: MarginalModel) -> float:
    """The smallest value the generator can decode from ``m``."""
    return float(np.asarray(m.ppf(np.array([_SUPPORT_LEVEL])), dtype=np.float64)[0])


def _apply_affine_target(st: _State, col: str, cs: ColumnSchema, t: TransformSpec,
                         shift: dict[str, Any], scale: dict[str, float],
                         mult: dict[str, float]) -> None:
    """``shift`` / ``scale`` / ``mean_multiplier`` on the target of a ``difference`` transform:
    the hidden gap is changed so that the *target* changes as requested, given what its base
    does in the same request (see the module docstring)."""
    from ectype.profiling.structure import latent_schema

    base, latent, sign = t.inputs[0], Structure.latent(t), Structure.sign(t)
    plain = Structure.formula(t, hidden=False)
    spec0 = st.model.marginals[latent]
    m0 = marginal_from_spec(spec0, st.arrays)
    k = f = d = None
    if col in mult:
        k = _number(mult[col], f"mean_multiplier[{col!r}]")
        if k <= 0:
            raise ScenarioError(f"mean_multiplier[{col!r}] must be > 0, got {k}")
        st.requested[f"mean_multiplier[{col}]"] = k
    if col in scale:
        f = _number(scale[col], f"scale[{col!r}]")
        if f <= 0:
            raise ScenarioError(f"scale[{col!r}] must be > 0, got {f}")
        st.requested[f"scale[{col}]"] = f
    if col in shift:
        d = (_datetime_delta(shift[col], cs) if cs.logical_type == LogicalType.DATETIME
             else _number(shift[col], f"shift[{col!r}]"))
        st.requested[f"shift[{col}]"] = d
    what = ", ".join(f"{name}[{col}] = {v:g}" for name, v in
                     (("mean_multiplier", k), ("scale", f), ("shift", d)) if v is not None)
    base_shift = st.shift_of(base)
    given = (f"with {base!r} unchanged" if base_shift == 0.0
             else f"together with the requested change of {base!r}")
    unit = {"d": " days", "us": " microseconds"}.get(str(t.params.get("unit")), "")

    st.mark(col, "affine")
    st.requested.setdefault("__affine_params__", {})[col] = {
        "a": d or 0.0, "b": k or 1.0, "mean0": None}
    gap_shift, gap_scale = 0.0, 1.0
    exact = k is None and f is None and base_shift is not None    # every value moves by d
    if exact:
        gap_shift = sign * (float(d or 0.0) - float(base_shift or 0.0))
    else:
        mom = st.gap_moments(t)
        if mom is None or (f is not None and mom.var_gap is None):
            if st.rows() is not None:
                raise ScenarioError(
                    f"{what}: {col!r} is computed as {plain} and the request is solved on a "
                    f"sample generated from the fingerprint, but that sample has too few rows "
                    f"in which both {col!r} and {base!r} are present")
            st.mark(col, "gap")
            st.notes.append(f"{col}: computed as {plain}; the change of its gap that meets "
                            f"{what} is solved on a sample generated from the fingerprint when "
                            f"the request is applied")
            return
        st.requested["__affine_params__"][col]["mean0"] = mom.mean_target
        wanted_mean = (k or 1.0) * mom.mean_target + (d or 0.0)
        if k is not None and abs(mom.mean_target) < 1e-12:
            raise ScenarioError(f"mean_multiplier[{col!r}]: the column's mean is 0, so a "
                                f"multiplier cannot change it; use shift")
        if f is not None:
            assert mom.var_base is not None and mom.var_gap is not None
            assert mom.cov is not None and mom.std_target is not None
            wanted_std = f * (k or 1.0) * mom.std_target
            if mom.var_gap <= 0.0 or mom.std_target <= 0.0:
                raise ScenarioError(f"scale[{col!r}]: the gap between {col!r} and {base!r} is "
                                    f"constant, so its spread cannot be rescaled; use shift")
            disc = mom.cov ** 2 - mom.var_gap * (mom.var_base - wanted_std ** 2)
            root = (-sign * mom.cov + math.sqrt(disc)) / mom.var_gap if disc >= 0 else -1.0
            if root <= 0:
                floor = math.sqrt(max(mom.var_base - mom.cov ** 2 / mom.var_gap, 0.0))
                raise ScenarioError(
                    f"infeasible: {what} asks for a spread of {col!r} below what {base!r} "
                    f"alone gives it: {col!r} is computed as {plain}, and {given} its "
                    f"standard deviation cannot go that low. Scale {base!r} as well (Python: "
                    f"scale={{{base!r}: ..., {col!r}: ...}}; command line: ectype mutate "
                    f"--scale {base}=... --scale {col}=...)",
                    details={"column": col, "base": base, "requested_std": wanted_std,
                             "smallest_std": floor,
                             "smallest_factor": floor / ((k or 1.0) * mom.std_target)})
            gap_scale = root
            gap_shift = sign * (wanted_mean - mom.mean_base) - gap_scale * mom.mean_gap
        elif k is not None:
            if mom.mean_gap <= 1e-12 * max(abs(mom.mean_target), 1.0):
                raise ScenarioError(f"mean_multiplier[{col!r}]: the gap between {col!r} and "
                                    f"{base!r} is zero on average, so it cannot be "
                                    f"multiplied; use shift")
            gap_scale = sign * (k * mom.mean_target - mom.mean_base) / mom.mean_gap
            if gap_scale <= 0:
                side = "below" if sign > 0 else "above"
                raise ScenarioError(
                    f"infeasible: {what} asks for a mean of {col!r} {side} the mean of "
                    f"{base!r}, but {col!r} is computed as {plain} with delta >= 0, so {given} "
                    f"its mean cannot go {side} the mean of {base!r}. Change {base!r} as well "
                    f"(Python: mean_multiplier={{{base!r}: {k:g}, {col!r}: {k:g}}}; command "
                    f"line: ectype mutate --mean-multiplier {base}={k:g} --mean-multiplier "
                    f"{col}={k:g})",
                    details={"column": col, "base": base,
                             "requested_mean": k * mom.mean_target,
                             "base_mean": mom.mean_base,
                             "limit_multiplier": mom.mean_base / mom.mean_target})
            gap_shift = sign * (d or 0.0)
        else:
            gap_shift = sign * (wanted_mean - mom.mean_base) - mom.mean_gap

    # delta >= 0 is what makes the ordering hold by construction: it has to survive the change
    # (a signed gap models out-of-order rows and guarantees no ordering: nothing to keep)
    gap_spread = needs_spread(m0, gap_shift, gap_scale)
    if gap_spread:
        st.rounded.add(col)
        st.notes.append(ROUNDING_NOTE.format(col=col))
    new_spec = affine_spec(spec0, gap_shift, gap_scale, spread=gap_spread,
                           lower=0.0 if gap_spread and not Structure.signed(t) else None)
    new = marginal_from_spec(new_spec, st.arrays)
    low0, low = _lower_end(m0), _lower_end(new)
    tolerance = 1e-9 * max(abs(low0), abs(gap_shift), 1e-300)
    if not Structure.signed(t) and low < min(0.0, low0) - tolerance:
        share = float(np.asarray(m0.cdf_left(np.array([-gap_shift / gap_scale])))[0])
        wrong = f"{col} < {base}" if sign > 0 else f"{col} > {base}"
        details: dict[str, object] = {"column": col, "base": base, "broken_share": share}
        if exact:
            limit = float(base_shift or 0.0) - sign * low0
            details.update(smallest_gap=low0, largest_shift=limit)
            per = f", in{unit}" if unit else ""
            hint = (f"The largest shift in that direction is the smallest gap the model "
                    f"generates (in the error's details{per}). Shift {base!r} by the same amount, "
                    f"so the gap is unchanged (Python: shift={{{base!r}: ..., {col!r}: ...}}; "
                    f"command line: ectype mutate --shift {base}=... --shift {col}=...), or use "
                    f"mean_multiplier (--mean-multiplier), which rescales the gap and keeps it "
                    f"non-negative")
        elif f is not None:
            hint = ("Widening the spread about the mean pushes the smallest gaps below zero. "
                    f"Scale {base!r} instead, or use mean_multiplier (--mean-multiplier), which "
                    f"rescales the gap and keeps it non-negative")
        else:
            hint = (f"Request a change of {col!r} that leaves room for the gap, or change "
                    f"{base!r} to match")
        raise ScenarioError(
            f"infeasible: {what} {given} needs a negative gap between {col!r} and {base!r} "
            f"on some rows ({wrong}; their share is in the error's details). {col!r} is "
            f"computed as {plain} with delta >= 0, and a request on {col!r} is met by "
            f"changing delta. {hint}", details=details)
    st.model.marginals[latent] = new_spec
    st.affine[latent] = (gap_shift, gap_scale)
    rows = st.rows()
    if rows is not None:        # the target's own hard constraints, on the rows it will take
        hard = st.manifest.constraints.confirmed
        after, before = rows.new(col), rows.parent(col)
        _check_single_column_constraints(
            st, col, value_violation_share(after[np.isfinite(after)], cs, hard),
            value_violation_share(before[np.isfinite(before)], cs, hard))
    moved = st.shift_of(col)
    if moved is None:
        st.mark(col, "gap")
    bounds = _moved_bounds(cs, moved)
    if bounds:
        st.columns[col] = cs.model_copy(update=bounds)
    change = (f"shifted by {gap_shift:g}{unit}" if gap_scale == 1.0 else
              f"multiplied by {gap_scale:.6g}" if gap_shift == 0.0 else
              f"mapped to {gap_shift:.6g} + {gap_scale:.6g} * delta")
    st.notes.append(f"{col}: computed as {plain}; {what} {given} is met by changing its gap "
                    f"(the hidden column {latent}, {change})")
    if latent_schema(t).integer_valued and col not in st.rounded \
            and (gap_scale != 1.0 or gap_shift != round(gap_shift)):
        st.notes.append(f"{col}: its gap is integer-valued; mutated values are rounded to "
                        f"integers at generation")


def _propagate_moves(st: _State) -> None:
    """Computed columns that were not requested themselves move with their inputs: say so,
    mark them (``expected_to_move`` / ``collateral``) and move their support bounds."""
    for t in st.structure.transforms:
        col = t.target
        if "affine" in st.changed.get(col, set()) or col not in st.columns:
            continue
        moved = st.shift_of(col)
        if moved == 0.0:
            continue
        causes = [c for c in sorted(st.structure.inputs(col))
                  if "affine" in st.changed.get(c, set())]
        st.mark(col, "shifted" if moved is not None else "dependent")
        how = (f"every value shifts by {moved:g}" if moved is not None
               else "its distribution changes")
        keeps = "; its gap is unchanged" if t.kind == "difference" else ""
        st.notes.append(f"{col}: computed as {Structure.formula(t, hidden=False)}; it moves "
                        f"with {', '.join(repr(c) for c in causes)} ({how}{keeps})")
        bounds = _moved_bounds(st.columns[col], moved)
        if bounds:
            st.columns[col] = st.columns[col].model_copy(update=bounds)


def _apply_affine(st: _State, shift: dict[str, Any], scale: dict[str, float],
                  mult: dict[str, float]) -> None:
    # plain columns first, then computed ones in dependency order: a request on a computed
    # column is met net of what its base does in the same request
    cols = st.structure.ordered(list(dict.fromkeys([*mult, *scale, *shift])))
    for col in cols:
        cs = st.feature(col, "shift/scale/mean_multiplier")
        lt = cs.logical_type
        if lt in _CATEGORY:
            raise ScenarioError(f"cannot shift or scale {lt!s} column {col!r}; use "
                                f"category_probs")
        if lt == LogicalType.DATETIME and (col in mult or col in scale):
            raise ScenarioError(f"datetime column {col!r} supports shift only")
        if lt not in (*_NUMERIC, LogicalType.DATETIME):
            raise ScenarioError(f"column {col!r} of type {lt!s} cannot be shifted or scaled")
        target = st.structure.transform(col)
        if target is not None:
            _apply_affine_target(st, col, cs, target, shift, scale, mult)
            continue
        m0 = st.marginal(col)
        mu0 = marginal_mean(m0)
        a, b = 0.0, 1.0
        if col in mult:
            k = _number(mult[col], f"mean_multiplier[{col!r}]")
            if k <= 0:
                raise ScenarioError(f"mean_multiplier[{col!r}] must be > 0, got {k}")
            if abs(mu0) < 1e-12:
                raise ScenarioError(f"mean_multiplier[{col!r}]: the column's mean is 0, so a "
                                    f"multiplier cannot change it; use shift")
            a, b = a * k, b * k
            st.requested[f"mean_multiplier[{col}]"] = k
        if col in scale:
            f = _number(scale[col], f"scale[{col!r}]")
            if f <= 0:
                raise ScenarioError(f"scale[{col!r}] must be > 0, got {f}")
            mu = a + b * mu0
            a, b = mu + f * (a - mu), b * f
            st.requested[f"scale[{col}]"] = f
        if col in shift:
            d = (_datetime_delta(shift[col], cs) if lt == LogicalType.DATETIME
                 else _number(shift[col], f"shift[{col!r}]"))
            a += d
            st.requested[f"shift[{col}]"] = d
        spread = needs_spread(m0, a, b)
        spec = affine_spec(st.model.marginals[col], a, b, spread=spread)
        new = marginal_from_spec(spec, st.arrays)
        if spread:
            lower, upper = written_bounds(new, cs, st.manifest.constraints.confirmed)
            if lower is not None or upper is not None:
                spec = affine_spec(st.model.marginals[col], a, b, spread=True, lower=lower,
                                   upper=upper)
                new = marginal_from_spec(spec, st.arrays)
            st.rounded.add(col)
            st.notes.append(ROUNDING_NOTE.format(col=col))
        # feasibility against the single-column hard constraints
        _check_single_column_constraints(
            st, col, constraint_violation_share(new, cs, st.manifest.constraints.confirmed),
            constraint_violation_share(m0, cs, st.manifest.constraints.confirmed))
        st.model.marginals[col] = spec
        st.affine[col] = (a, b)
        # support bounds move with the affine map
        upd: dict[str, Any] = {}
        if cs.min_value is not None:
            upd["min_value"] = a + b * cs.min_value
        if cs.max_value is not None:
            upd["max_value"] = a + b * cs.max_value
        if upd:
            st.columns[col] = cs.model_copy(update=upd)
        if cs.integer_valued and (b != 1.0 or a != round(a)) and col not in st.rounded:
            st.notes.append(f"{col}: integer-valued column; mutated values are rounded to "
                            f"integers at generation")
        st.mark(col, "affine")
        st.requested.setdefault("__affine_params__", {})[col] = {"a": a, "b": b, "mean0": mu0}
    _propagate_moves(st)


def _probs(m: MarginalModel) -> np.ndarray:
    p = np.clip(np.asarray(m.probs, dtype=np.float64), 0, None)  # type: ignore[attr-defined]
    return p / p.sum()


def _label_key(x: Any) -> str:
    if isinstance(x, bool):
        return "True" if x else "False"
    return str(x)


def _ipf(cpt: np.ndarray, p_parent: np.ndarray, target: np.ndarray,
         iters: int = 500) -> np.ndarray:
    """Closest (KL) conditional table to ``cpt`` whose implied marginal is ``target``."""
    t = np.clip(np.asarray(cpt, dtype=float), 0, None) + 1e-12
    t = t / t.sum(axis=1, keepdims=True)
    for _ in range(iters):
        marg = p_parent @ t
        ratio = np.where(marg > 0, target / np.where(marg > 0, marg, 1.0), 0.0)
        t = t * ratio
        s = t.sum(axis=1, keepdims=True)
        t = np.where(s > 0, t / np.where(s > 0, s, 1.0), target)
        if np.max(np.abs(p_parent @ t - target)) < 1e-10:
            break
    return t


def _conditional(spec: ModelSpec) -> dict[str, Any] | None:
    cond = spec.params.get("conditional")
    if isinstance(cond, dict) and cond.get("kind", "cpt_tree") == "cpt_tree" \
            and "cpt" in spec.arrays:
        return cond
    return None


def _apply_category_probs(st: _State, req: dict[str, Any], preserve: bool) -> None:
    from ectype.models.marginals import CategoricalMarginal

    for col, probs in req.items():
        cs = st.feature(col, "category_probs")
        if cs.logical_type not in _CATEGORY:
            raise ScenarioError(f"category_probs: column {col!r} is {cs.logical_type!s}, not "
                                f"categorical/boolean")
        if not isinstance(probs, Mapping) or not probs:
            raise ScenarioError(f"category_probs[{col!r}] must be a non-empty {{label: p}} "
                                f"mapping")
        m = st.marginal(col)
        if not isinstance(m, CategoricalMarginal):
            raise ScenarioError(f"category_probs: marginal of {col!r} is {m.kind!r}, not "
                                f"categorical")
        labels = [str(x) for x in m.labels]
        p_old = _probs(m)
        want: dict[int, float] = {}
        for lab, p in probs.items():
            key = _label_key(lab)
            if cs.logical_type == LogicalType.BOOLEAN and key.lower() in ("true", "false"):
                key = key.capitalize()          # a true/false column's labels: True, False
            if key not in labels:
                raise ScenarioError(
                    # the label quoted is the one the caller asked for, which the fingerprint
                    # does not hold; labels the fingerprint does hold are never quoted
                    f"category_probs[{col!r}]: label {key!r} does not exist in {col!r} "
                    f"(labels are case-sensitive; the column's labels are listed by Python: "
                    f"fp.manifest.model.marginals, and on the command line by ectype "
                    f"inspect)", details={"column": col, "label": key})
            v = _number(p, f"category_probs[{col!r}][{key!r}]")
            if not 0.0 <= v <= 1.0:
                raise ScenarioError(f"category_probs[{col!r}][{key!r}] must be in [0, 1], "
                                    f"got {v}")
            want[labels.index(key)] = v
        total = sum(want.values())
        if total > 1.0 + 1e-9:
            raise ScenarioError(f"category_probs[{col!r}]: requested probabilities sum to "
                                f"{total:.6g} > 1")
        rest = [i for i in range(len(labels)) if i not in want]
        p_new = np.zeros(len(labels))
        for i, v in want.items():
            p_new[i] = v
        if not rest:
            if abs(total - 1.0) > 1e-6:
                raise ScenarioError(f"category_probs[{col!r}]: every label was given but the "
                                    f"probabilities sum to {total:.6g}, not 1")
            p_new = p_new / total
        else:
            rest_mass = float(p_old[rest].sum())
            if 1.0 - total > 1e-12:
                if rest_mass <= 0:
                    raise ScenarioError(
                        f"category_probs[{col!r}]: the unspecified labels have zero probability, "
                        f"so the remaining mass {1 - total:.6g} cannot be distributed; specify "
                        f"every label")
                p_new[rest] = p_old[rest] / rest_mass * (1.0 - total)
            elif rest_mass > 0:
                st.notes.append(f"{col}: the requested probabilities sum to 1, so the "
                                f"unspecified labels get probability 0")
        if p_new.sum() <= 0:
            raise ScenarioError(f"category_probs[{col!r}]: all probabilities are zero")
        p_new = p_new / p_new.sum()
        new = CategoricalMarginal(np.asarray(labels), p_new)
        st.model.marginals[col] = new.to_spec(st.arrays, f"scenario.marginal.{col}.")
        for i, v in want.items():
            st.requested[f"category_probs[{col}][{labels[i]}]"] = v
        for i, lab in enumerate(labels):
            st.expected[f"__cat__[{col}][{lab}]"] = float(p_new[i])
        st.mark(col, "category")
        # conditional tree: refit this column's table, and move its children's marginals
        enc = st.model.encodings[col]
        cond = _conditional(enc)
        if cond is not None:
            parent = str(cond["parent"])
            p_par = _probs(st.marginal(parent))
            cpt = np.asarray(st.arrays.get(enc.arrays["cpt"]), dtype=float)
            if cpt.shape == (p_par.size, p_new.size):
                new_cpt = _ipf(cpt, p_par, p_new)
                arrays = dict(enc.arrays)
                arrays["cpt"] = st.arrays.put(f"scenario.encoding.{col}.cpt", new_cpt)
                st.model.encodings[col] = enc.model_copy(update={"arrays": arrays})
                st.notes.append(f"{col}: conditional table given {parent!r} re-fitted to the new "
                                f"marginal (iterative proportional fitting)")
            else:
                st.notes.append(f"{col}: conditional table shape {cpt.shape} does not match; "
                                f"left unchanged")
        elif enc.params.get("conditional") is not None:
            st.notes.append(f"{col}: encoding has an unrecognised conditional model; passed "
                            f"through unchanged")
        for child, cspec in st.model.encodings.items():
            ccond = _conditional(cspec)
            if ccond is None or str(ccond["parent"]) != col:
                continue
            cpt = np.asarray(st.arrays.get(cspec.arrays["cpt"]), dtype=float)
            if cpt.shape[0] != p_new.size:
                continue
            cm = st.marginal(child)
            implied = p_new @ (cpt / np.clip(cpt.sum(axis=1, keepdims=True), 1e-300, None))
            if preserve and isinstance(cm, CategoricalMarginal):
                st.model.marginals[child] = CategoricalMarginal(cm.labels, implied).to_spec(
                    st.arrays, f"scenario.marginal.{child}.")
            st.mark(child, "category_collateral")
            st.notes.append(f"{child}: depends on {col!r} through the conditional tree; its "
                            f"category frequencies move with {col!r}")


def _propagate_missing(st: _State, before: dict[str, float]) -> None:
    """A computed column is missing whenever one of its inputs is: after a change of an
    input's null rate, update the null rate of the computed columns that were not requested
    themselves (``before`` holds every column's null fraction before the request)."""
    for t in st.structure.transforms:
        col = t.target
        if col not in st.columns or "missing" in st.changed.get(col, set()):
            continue
        keep = 1.0
        for name in t.inputs:
            old, new = before.get(name, 0.0), float(st.columns[name].null_fraction)
            keep *= (1.0 - new) / (1.0 - old) if old < 1.0 else 1.0
        if abs(keep - 1.0) < 1e-12:
            continue
        cs = st.columns[col]
        rate = min(max(1.0 - (1.0 - before.get(col, 0.0)) * keep, 0.0), 1.0)
        st.columns[col] = cs.model_copy(
            update={"null_fraction": rate, "nullable": rate > 0 or cs.nullable})
        st.mark(col, "missing_dependent")
        st.notes.append(f"{col}: computed as {Structure.formula(t, hidden=False)}, so it is "
                        f"missing whenever an input is; its null rate moves to about "
                        f"{rate:.4g}")


def _apply_missing(st: _State, req: dict[str, Any]) -> None:
    before = {name: float(c.null_fraction) for name, c in st.columns.items()}
    for col in st.structure.ordered(list(req)):        # a base before what is computed from it
        r = req[col]
        cs = st.feature(col, "missing_rate")
        rate = _number(r, f"missing_rate[{col!r}]")
        if not 0.0 <= rate < 1.0:
            raise ScenarioError(f"missing_rate[{col!r}] must be in [0, 1), got {rate}")
        t = st.structure.transform(col)
        # the column of the model that carries the indicator, and the rate it needs
        name, model_rate = col, rate
        if t is not None:
            base, name = t.inputs[0], Structure.latent(t)
            base_rate = float(st.columns[base].null_fraction)
            if rate < base_rate - 1e-9:
                raise ScenarioError(
                    f"infeasible: missing_rate[{col!r}] = {rate:g} is below the null rate of "
                    f"{base!r}. {col!r} is computed as {Structure.formula(t, hidden=False)}, "
                    f"so it is missing whenever {base!r} is; lower missing_rate[{base!r}] as "
                    f"well (command line: ectype mutate --missing-rate {base}=...)",
                    details={"column": col, "base": base, "base_rate": base_rate})
            # missing = base missing, or the gap's own indicator (independent of it)
            model_rate = min(max((rate - base_rate) / (1.0 - base_rate), 0.0), 1.0 - 1e-12)
        spec = st.model.missingness.get(name)
        if spec is not None:
            st.model.missingness[name] = spec.model_copy(
                update={"params": {**spec.params, "rate": model_rate}})
        elif t is None or model_rate > 0.0:
            joint = st.model.joint
            latent = _missing_name(name)
            if joint is None:
                pass
            elif joint.kind == GaussianCopula.kind:
                cop = GaussianCopula.from_spec(joint, st.arrays)
                d = len(cop.columns)
                r_new = np.eye(d + 1)
                r_new[:d, :d] = cop.corr
                st.model.joint = GaussianCopula([*cop.columns, latent], r_new,
                                                cop.shrinkage).to_spec(st.arrays,
                                                                       "scenario.joint.")
            elif joint.kind == IndependentJoint.kind:
                cols = [str(c) for c in joint.params.get("columns", [])]  # type: ignore[union-attr]
                st.model.joint = IndependentJoint([*cols, latent]).to_spec(st.arrays, "joint")
            else:
                raise ScenarioError(f"missing_rate[{col!r}]: the column has no missingness "
                                    f"indicator and the joint model {joint.kind!r} cannot be "
                                    f"extended with one (a Gaussian copula can: fit with it, "
                                    f"(Python: Profiler(effort='fast') or Profiler(joint='gaussian_copula'); command line: ectype profile --effort fast, or --joint gaussian_copula))")
            st.model.missingness[name] = ModelSpec(
                kind="bernoulli_indicator",
                params={"column": name, "rate": model_rate, "latent_column": latent})
            st.notes.append(f"{col}: new missingness indicator, independent of all other "
                            f"columns")
        if t is not None:
            st.notes.append(
                f"{col}: computed as {Structure.formula(t, hidden=False)}; its null rate is "
                f"set through the missingness indicator of its gap (the hidden column {name}, "
                f"rate {model_rate:.4g}), on top of the rows where {t.inputs[0]!r} is missing")
        st.columns[col] = st.columns[col].model_copy(
            update={"null_fraction": rate, "nullable": rate > 0 or cs.nullable})
        st.requested[f"missing_rate[{col}]"] = rate
        st.expected[f"__miss__[{col}]"] = rate
        st.mark(col, "missing")
    _propagate_missing(st, before)


def _apply_correlation(st: _State, req: Any, preserve: bool) -> dict[str, float]:
    items: list[tuple[str, str, Any]] = []
    if isinstance(req, Mapping):
        for k, v in req.items():
            if isinstance(k, str):
                parts = [p.strip() for p in k.split(",")]
                if len(parts) != 2:
                    raise ScenarioError(f"correlation key {k!r} must be a pair (a, b)")
                k = tuple(parts)
            if not isinstance(k, tuple) or len(k) != 2:
                raise ScenarioError(f"correlation key {k!r} must be a pair (a, b)")
            items.append((str(k[0]), str(k[1]), v))
    else:
        for it in req:
            a, b, v = it
            items.append((str(a), str(b), v))
    joint = st.model.joint
    if joint is None or joint.kind != GaussianCopula.kind:
        raise ScenarioError(f"correlation changes need a gaussian_copula joint model; this "
                            f"fingerprint has {None if joint is None else joint.kind!r} "
                            f"(fit with a Gaussian copula to change correlations, "
                            f"(Python: Profiler(effort='fast') or Profiler(joint='gaussian_copula'); command line: ectype profile --effort fast, or --joint gaussian_copula))")
    cop = GaussianCopula.from_spec(joint, st.arrays)
    pos = {c: i for i, c in enumerate(cop.columns)}
    structure = st.structure

    def slot(c: str) -> tuple[str, float]:
        """The copula column that stands for ``c`` and the direction ``c`` moves with it."""
        t = structure.transform(c)
        if c in pos or t is None:
            if c not in pos:
                raise ScenarioError(f"correlation: column {c!r} is not in the copula; latent "
                                    f"columns are {list(cop.columns)}")
            return c, 1.0
        st.feature(c, "correlation")            # an identity target has no model: explains why
        return Structure.latent(t), Structure.sign(t)

    pinned: dict[tuple[int, int], float] = {}
    spec_pairs: dict[tuple[str, str], float] = {}
    slots: dict[tuple[str, str], tuple[str, str, float]] = {}
    for a, b, v in items:
        (pa, sa), (pb, sb) = slot(a), slot(b)
        for c in (pa, pb):
            if c not in pos:
                raise ScenarioError(f"correlation: column {c!r} is not in the copula; latent "
                                    f"columns are {list(cop.columns)}")
        if a == b:
            raise ScenarioError(f"correlation: ({a}, {b}) is a diagonal entry")
        if (pa, pb) != (a, b) and structure.related(a, b):
            why = "; ".join(Structure.formula(t, hidden=False)
                            for t in (structure.transform(a), structure.transform(b))
                            if t is not None)
            raise ScenarioError(
                f"correlation: ({a}, {b}) cannot be set: the two columns are structurally "
                f"linked ({why}), so their dependence follows from the transform and is not a "
                f"correlation parameter of the model. What the model does have is the "
                f"dependence of a gap on the other columns of the copula: address the hidden "
                f"latent by name, e.g. correlation={{({pa!r}, {pb!r}): rho}}")
        rho = check_rho(v, f"correlation[({a}, {b})]")
        pinned[(pos[pa], pos[pb])] = sa * sb * rho
        spec_pairs[(a, b)] = rho
        slots[(a, b)] = (pa, pb, sa * sb)
    new = pinned_correlation(cop.corr, pinned, preserve=preserve)
    achieved: dict[str, float] = {}
    naive = cop.corr.copy()
    for (i, j), v in pinned.items():
        naive[i, j] = naive[j, i] = v
    slot_pairs = {(pa, pb): sign * spec_pairs[key] for key, (pa, pb, sign) in slots.items()}
    for (a, b), rho in spec_pairs.items():
        pa, pb, sign = slots[(a, b)]
        got = sign * float(new[pos[pa], pos[pb]])
        achieved[f"{a},{b}"] = got
        st.requested[f"correlation[{a},{b}]"] = rho
        if abs(got - rho) > PIN_RAISE:
            raise ScenarioError(
                f"infeasible: correlation ({a}, {b}) = {rho:+.3f} cannot be reached together "
                f"with the {'requested' if len(spec_pairs) > 1 else 'existing'} dependence "
                f"(the nearest valid value is in the error's details). "
                + explain_not_pd(naive, cop.columns, slot_pairs, values=False),
                details={"pair": [a, b], "requested": rho, "nearest": got})
        if abs(got - rho) > PIN_REPORT:
            st.infeasible.append(f"correlation ({a}, {b}): requested {rho:+.4f}, achieved "
                                 f"{got:+.4f} after projection to a valid correlation matrix")
        st.mark(a, "correlation")
        st.mark(b, "correlation")
        if (pa, pb) != (a, b):
            st.translated[f"{a},{b}"] = (pa, pb, sign)
            for c, p in ((a, pa), (b, pb)):
                t = structure.transform(c)
                if t is not None and p != c:
                    st.notes.append(
                        f"correlation ({a}, {b}): {c!r} is computed as "
                        f"{Structure.formula(t, hidden=False)}, so the request sets the latent "
                        f"correlation of its gap (the hidden column {p}); what {c!r} inherits "
                        f"from {t.inputs[0]!r} is unchanged")
        # computed columns fed by the changed entry: their dependence on other columns moves,
        # and their own distribution too when both ends feed them
        for t in structure.transforms:
            feeds = structure.feeds(t.target)
            if {pa, pb} <= feeds and "gap" in st.changed.get(t.target, set()):
                st.notes.append(
                    f"{t.target}: its mean_multiplier / scale request was solved with the "
                    f"parent's dependence between {pa!r} and {pb!r}, which this request also "
                    f"changes; see the achieved value")
            if t.target in (a, b) or not {pa, pb} & feeds:
                continue
            st.mark(t.target, "dependent" if {pa, pb} <= feeds else "correlation")
    moved = np.abs(new - cop.corr)
    for (i, j) in pinned:
        moved[i, j] = moved[j, i] = 0.0
    if float(moved.max(initial=0.0)) > 1e-6:
        k = int(np.sum(np.triu(moved, 1) > 1e-6))
        st.notes.append(f"correlation: {k} other latent correlation(s) adjusted to keep the "
                        f"matrix positive definite (max change {float(moved.max()):.4f})")
    st.model.joint = GaussianCopula(cop.columns, new, cop.shrinkage).to_spec(
        st.arrays, "scenario.joint.")
    return achieved


def _apply_seasonality(st: _State, req: dict[str, Any]) -> dict[str, float]:
    sec = st.manifest.temporal
    if sec is None or not sec.enabled:
        raise ScenarioError("seasonality_strength needs a temporal section; this fingerprint "
                            "has none (manifest.temporal is absent)")
    data = sec.model_dump()
    kind = data.get("kind")
    applied: dict[str, float] = {}
    for col, f in req.items():
        factor = _number(f, f"seasonality_strength[{col!r}]")
        if factor < 0:
            raise ScenarioError(f"seasonality_strength[{col!r}] must be >= 0, got {factor}")
        if kind == "regular_series":
            holder = data.get("columns", {}).get(col)
        elif kind == "panel":
            holder = data.get("global", {}).get(col)
        else:
            raise ScenarioError(f"seasonality_strength: not supported for this temporal model "
                                f"(section kind {kind!r})")
        if holder is None:
            raise ScenarioError(f"seasonality_strength: {col!r} is not a temporal value column "
                                f"of this {kind} section")
        seasonal = holder.get("seasonal") or []
        if not seasonal:
            st.notes.append(f"{col}: no seasonal component; seasonality_strength has no effect")
        for s in seasonal:
            ref = s.get("coefficients")
            if not isinstance(ref, str) or ref not in st.arrays:
                raise ScenarioError("seasonality_strength: not supported for this temporal "
                                    "model (seasonal coefficients are not stored as arrays)")
            coef = np.asarray(st.arrays.get(ref), dtype=np.float64) * factor
            name = ref.removeprefix("arrays/").removesuffix(".npy")
            s["coefficients"] = st.arrays.put(f"scenario.{name}", coef)
            if isinstance(s.get("amplitude"), int | float):
                s["amplitude"] = float(s["amplitude"]) * factor
        applied[col] = factor
        st.requested[f"seasonality_strength[{col}]"] = factor
    st.manifest.temporal = ReservedSection.model_validate(data)
    return applied


#: a rule tying a changed column to another is reported when the change makes at least this
#: share more of the candidate rows break it
RULE_REPORT = 0.02
#: candidate rows the rule check draws from the parent per round, at most
RULE_ROWS = 20_000
#: ... until the rules keep this many of them after the change, or this many were drawn
RULE_KEPT = 2_000
RULE_MAX_ROWS = 400_000


def _moved_columns(st: _State) -> list[str]:
    """Source columns whose values the request changes (requested, or moving with an input)."""
    kinds = {"affine", "shifted", "dependent", "gap"}
    return [c for c in st.columns if st.changed.get(c, set()) & kinds]


def _request_form(name: str, cols: Sequence[str], value: float) -> tuple[str, str]:
    """``(python, command line)`` of one request applied to several columns."""
    py = {"shift": "shift", "mean_multiplier": "mean_multiplier", "scale": "scale"}[name]
    flag = {"shift": "--shift", "mean_multiplier": "--mean-multiplier", "scale": "--scale"}[name]
    args = ", ".join(f"{c!r}: {value:g}" for c in cols)
    return f"{py}={{{args}}}", " ".join(f"{flag} {c}={value:g}" for c in cols)


def rule_limits(st: _State, *, n: int, seed: int) -> list[dict[str, Any]]:
    """How the hard constraints that tie a changed column to other columns hold the change
    back (ADR-0025, section 4).

    The change is applied to candidate rows drawn from the parent model before rejection
    (what the generator draws, constraints not yet applied). A rule is reported when it
    rejects at least ``RULE_REPORT`` more of them after the change than before: those rows are
    redrawn at generation, so the population that remains has moved less than requested. For
    each requested change, the expected result is measured on the candidates the rules keep,
    before and after. Returns one entry per (request key, rule)."""
    from ectype.generation.enforce import violation_masks
    from ectype.generation.generator import Generator, _RunStats
    from ectype.io.values import values_to_column

    moved = _moved_columns(st)
    if not moved:
        return []
    gen = Generator(st.parent)
    hard = list(gen.plan.constraints)
    ties = [c for c in hard if len(c.columns) >= 2 and c.columns & set(moved)]
    if not ties:
        return []
    joint_rng = stream(seed, "scenario", "rules", "joint")
    decode_rng = stream(seed, "scenario", "rules", "decode")
    schemas = {c.name: c for c in st.parent.manifest.columns}
    parts: list[pl.DataFrame] = []
    drawn = kept_after = 0
    # draw until the rules keep enough rows after the change to measure what remains
    while True:
        part = gen._candidates(int(n), joint_rng, decode_rng, _RunStats())
        parts.append(part.drop([c for c in part.columns if c.startswith("__")]))
        drawn += part.height
        frame = pl.concat(parts, how="vertical_relaxed")
        rows = _Rows(st, frame)
        changed = frame.with_columns([
            values_to_column(rows.new(c), schemas[c]).alias(c).cast(frame.schema[c],
                                                                     strict=False)
            for c in moved if c in frame.columns])
        before, after = violation_masks(frame, hard), violation_masks(changed, hard)
        kept0 = ~np.any(np.stack(list(before.values())), axis=0)
        kept1 = ~np.any(np.stack(list(after.values())), axis=0)
        kept_after = int(kept1.sum())
        if kept_after >= RULE_KEPT or drawn >= RULE_MAX_ROWS or part.height == 0:
            break
    out: list[dict[str, Any]] = []
    params = st.requested.get("__affine_params__", {})
    for c in ties:
        extra = float(after[c.id].mean() - before[c.id].mean())
        if extra < RULE_REPORT:
            continue
        for col in sorted(set(params) & c.columns):
            others = sorted(c.columns - {col} - set(params))
            x0 = rows.parent(col)[kept0]
            x1 = rows.new(col)[kept1]
            x0, x1 = x0[np.isfinite(x0)], x1[np.isfinite(x1)]
            if x0.size == 0 or x1.size == 0:
                continue
            for name in ("mean_multiplier", "scale", "shift"):
                key = f"{name}[{col}]"
                if key not in st.requested:
                    continue
                want = float(st.requested[key])
                if name == "shift":
                    got = float(x1.mean() - x0.mean())
                elif name == "mean_multiplier":
                    got = float(x1.mean() / x0.mean()) if x0.mean() else float("nan")
                else:
                    got = float(x1.std() / x0.std()) if x0.std() else float("nan")
                py, cli = _request_form(name, [col, *others], want)
                out.append({"key": key, "rule": c.id, "expression": c.spec.expression,
                            "column": col, "tied_to": others, "requested": want,
                            "expected": got, "broken_share": extra,
                            "suggest_python": py, "suggest_cli": f"ectype mutate {cli}"})
    return out


def _limit_text(lim: dict[str, Any]) -> str:
    tied = ", ".join(repr(c) for c in lim["tied_to"]) or "the other columns of the rule"
    return (f"{lim['key']}: hard constraint {lim['rule']!r} ({lim['expression']}) ties "
            f"{lim['column']!r} to {tied}; after the change {lim['broken_share']:.0%} more of "
            f"the rows break it and are redrawn at generation, so about {lim['expected']:.4g} of "
            f"the requested {lim['requested']:.4g} is expected. To move them together, change "
            f"{tied} as well ({lim['suggest_python']}; command line: {lim['suggest_cli']})")


# ---------------------------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------------------------


def _values(df: pl.DataFrame, cs: ColumnSchema) -> np.ndarray:
    from ectype.io.values import column_to_values

    v = column_to_values(df[cs.name], cs) if cs.logical_type not in _CATEGORY else np.array([])
    return v[np.isfinite(v)]


def _normal_scores(x: np.ndarray) -> np.ndarray:
    from scipy import special, stats

    return special.ndtri(stats.rankdata(x) / (x.size + 1.0))


def _measure(st: _State, base: pl.DataFrame, new: pl.DataFrame,
             corr_achieved: dict[str, float], seasonal: dict[str, float]
             ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    from ectype.io.values import category_labels

    achieved: dict[str, Any] = {}
    checks: dict[str, dict[str, Any]] = {}
    n = max(new.height, 1)

    def check(key: str, req: Any, got: Any, tol: float) -> None:
        achieved[key] = got
        ok = got is not None and abs(float(got) - float(req)) <= tol
        checks[key] = {"requested": req, "achieved": got, "tolerance": tol,
                       "within_tolerance": bool(ok)}

    for col, p in st.requested.get("__affine_params__", {}).items():
        cs = st.columns[col]
        xb, xn = _values(base, cs), _values(new, cs)
        if xb.size == 0 or xn.size == 0:
            continue
        mb, mn = float(xb.mean()), float(xn.mean())
        sb, sn = float(xb.std()), float(xn.std())
        se = 3.0 * max(sb, sn) / math.sqrt(xn.size)
        k = st.requested.get(f"mean_multiplier[{col}]")
        d = st.requested.get(f"shift[{col}]")
        f = st.requested.get(f"scale[{col}]")
        if k is not None:
            got = (mn - (d or 0.0)) / mb if abs(mb) > 1e-12 else None
            check(f"mean_multiplier[{col}]", k, got, 0.01 * k + se / max(abs(mb), 1e-12))
        if f is not None:
            got = sn / (sb * (k or 1.0)) if sb > 0 else None
            check(f"scale[{col}]", f, got, 0.02 * f + 3.0 / math.sqrt(xn.size))
        if d is not None:
            expected_mean = p["a"] + p["b"] * mb
            got = mn - (expected_mean - d)
            check(f"shift[{col}]", d, got, max(0.01 * abs(d), se, 1e-9))
    for key, rho in corr_achieved.items():
        a, b = key.split(",")
        req = st.requested[f"correlation[{a},{b}]"]
        ca, cb = st.columns.get(a), st.columns.get(b)
        measured = None
        if ca is not None and cb is not None and all(
                c.logical_type in (LogicalType.CONTINUOUS, LogicalType.DATETIME)
                for c in (ca, cb)):
            from ectype.io.values import column_to_values
            va, vb = column_to_values(new[a], ca), column_to_values(new[b], cb)
            ok = np.isfinite(va) & np.isfinite(vb)
            if ok.sum() > 10:
                measured = float(np.corrcoef(_normal_scores(va[ok]),
                                             _normal_scores(vb[ok]))[0, 1])
        if key in st.translated:
            # the request was translated to a hidden gap: what was set, and is checked, is the
            # latent correlation; the correlation of the computed column itself also carries
            # what it inherits from its base, so it is reported but not compared
            pa, pb, sign = st.translated[key]
            check(f"correlation[{a},{b}]", req, rho, PIN_REPORT)
            achieved[f"correlation[{a},{b}]"] = {"latent": rho,
                                                 "measured_normal_scores": measured}
            checks[f"correlation[{a},{b}]"].update(
                {"latent": rho, "translated_to": [pa, pb], "sign": sign,
                 "measured_normal_scores": measured})
        elif measured is None:
            check(f"correlation[{a},{b}]", req, rho, PIN_REPORT)
            achieved[f"correlation[{a},{b}]"] = {"latent": rho, "measured_normal_scores": None}
        else:
            tol = 0.03 + 3.0 * (1 - rho * rho) / math.sqrt(n)
            check(f"correlation[{a},{b}]", req, measured, tol)
            achieved[f"correlation[{a},{b}]"] = measured
            checks[f"correlation[{a},{b}]"]["latent"] = rho
    for key, v in st.requested.items():
        if key.startswith("category_probs["):
            col, lab = key[len("category_probs["):-1].split("][", 1)
            s = new[col].drop_nulls()
            m = max(s.len(), 1)
            got = float((category_labels(s) == lab).sum()) / m
            target = st.expected[f"__cat__[{col}][{lab}]"]
            check(key, v, got, 0.005 + 3.0 * math.sqrt(target * (1 - target) / m))
        elif key.startswith("missing_rate["):
            col = key[len("missing_rate["):-1]
            got = float(new[col].null_count()) / n
            check(key, v, got, 0.005 + 3.0 * math.sqrt(v * (1 - v) / n))
    for col, f in seasonal.items():
        check(f"seasonality_strength[{col}]", f, f, 0.0)
    return achieved, checks


def _intended(target: Any, st: _State) -> bool:
    """Targets the request changes on purpose (never collateral)."""
    cols = list(target.columns)
    if len(cols) == 1 and st.changed.get(cols[0], set()) & {"affine", "category", "missing"}:
        return True
    if target.metric == "univariate.missing_rate" and "missing" in st.changed.get(cols[0], set()):
        return True
    if len(cols) == 2:
        key = {f"correlation[{cols[0]},{cols[1]}]", f"correlation[{cols[1]},{cols[0]}]"}
        if key & st.requested.keys():
            return True
    return False


def _expected_to_move(st: _State) -> list[str]:
    out = []
    for t in st.parent.calibration.targets:
        if _intended(t, st):
            continue
        kinds = set().union(*(st.changed.get(c, set()) for c in t.columns))
        if not kinds:
            continue
        # "shifted" / "dependent" / "missing_dependent": a computed column that moves with an
        # input (an exact shift, any other change, or only its null rate)
        if kinds <= _AFFINE_KINDS and t.metric in AFFINE_INVARIANT:
            continue
        if t.metric == "univariate.missing_rate" and not kinds & _MISSING_KINDS:
            continue
        if kinds <= {"correlation"} and len(t.columns) == 1:
            continue
        if kinds <= _MISSING_KINDS and (
                (len(t.columns) == 2 and t.metric not in ("missingness.co_missing",))
                or (len(t.columns) == 1 and t.metric != "univariate.missing_rate")):
            continue
        out.append(t.id)
    return out


def _collateral(st: _State, base: pl.DataFrame, new: pl.DataFrame,
                expected: list[str]) -> list[dict[str, Any]]:
    from ectype.fingerprint.targets import evaluate_target

    policy = st.parent.manifest.disclosure_policy
    cols = {c.name: c for c in st.parent.manifest.columns}
    out = []
    exp = set(expected)
    for t in st.parent.calibration.targets:
        if _intended(t, st):
            continue
        try:
            d0, ok0 = evaluate_target(t, base, cols, policy)
            d1, ok1 = evaluate_target(t, new, cols, policy)
        except Exception:  # noqa: BLE001 - a metric that cannot be evaluated is skipped
            continue
        if ok0 and not ok1:
            out.append({"id": t.id, "metric": t.metric, "columns": list(t.columns),
                        "distance_before": d0, "distance_after": d1,
                        "tolerance": t.tolerance, "expected": t.id in exp})
    return out


# ---------------------------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------------------------


def mutate(fp: Fingerprint, *, column: str | None = None, shift: Any = None, scale: Any = None,
           mean_multiplier: Any = None, correlation: Any = None, category_probs: Any = None,
           missing_rate: Any = None, drift: Any = None, seasonality_strength: Any = None,
           temporal: str | None = None, preserve_dependencies: bool = True, seed: int = 0,
           n_sample: int = DEFAULT_SAMPLE) -> ScenarioResult:
    """Return a mutated copy of ``fp`` with diagnostics (see the module docstring)."""
    from ectype.generation.generator import Generator
    from ectype.profiling.reference import model_view

    if n_sample < 100:
        raise ScenarioError(f"n_sample must be >= 100, got {n_sample}")
    gen_seed = sample_seed(seed)
    # the parent sample the result is measured against; a request on a column computed by a
    # structural transform is also solved on it, so it is generated on first use
    st = _State(fp, reference=lambda: model_view(
        Generator(fp).generate(int(n_sample), seed=gen_seed), fp.manifest))
    sh = _per_column("shift", shift, column)
    sc = _per_column("scale", scale, column)
    mm = _per_column("mean_multiplier", mean_multiplier, column)
    mr = _per_column("missing_rate", missing_rate, column)
    if drift is None:
        dr: dict[str, Any] = {}
    elif isinstance(drift, Mapping) and all(isinstance(v, Mapping) for v in drift.values()):
        dr = {str(k): v for k, v in drift.items()}
    elif column is not None:
        dr = {column: drift}
    else:
        raise ScenarioError("drift needs {column: {...}} or column=...")
    if category_probs is None:
        cp: dict[str, Any] = {}
    elif column is not None and isinstance(category_probs, Mapping) and not any(
            isinstance(v, Mapping) for v in category_probs.values()):
        cp = {column: category_probs}
    else:
        cp = _per_column("category_probs", category_probs, column)
    seas_col = temporal or column
    if seasonality_strength is None:
        ss: dict[str, Any] = {}
    elif isinstance(seasonality_strength, Mapping):
        ss = {str(k): v for k, v in seasonality_strength.items()}
    elif seas_col is not None:
        ss = {seas_col: seasonality_strength}
    else:
        sec = fp.manifest.temporal
        cols = list((sec.model_dump().get("value_cols") or []) if sec is not None else [])
        if not cols:
            raise ScenarioError("seasonality_strength needs a temporal section; this "
                                "fingerprint has none (manifest.temporal is absent)")
        ss = {c: seasonality_strength for c in cols}

    if dr:
        _expand_drift(dr, mm, sc, sh, mr, current_missing_rates(fp), st.notes)
        st.requested["drift"] = json_safe(dr)
    if not any((sh, sc, mm, mr, cp, correlation, ss)):
        raise ScenarioError("mutate: no change requested")

    _apply_affine(st, sh, sc, mm)
    _apply_category_probs(st, cp, preserve_dependencies)
    _apply_missing(st, mr)
    corr_achieved = _apply_correlation(st, correlation, preserve_dependencies) \
        if correlation else {}
    seasonal = _apply_seasonality(st, ss) if ss else {}

    st.manifest.columns = [st.columns[c.name] for c in st.manifest.columns]
    affine_params = st.requested.pop("__affine_params__", {})
    requested_public = json_safe({k: v for k, v in st.requested.items()})
    st.requested["__affine_params__"] = affine_params
    parent_hash = fp.content_hash()
    from ectype.scenarios.provenance import origin

    # what the parent was; provenance.config stays the first fingerprint's (ADR-0025)
    parent_origin = {**origin(fp), "config": "parent"}
    st.manifest.provenance.lineage = [*fp.manifest.provenance.lineage, {
        "op": "mutate", "parent": parent_hash, "changes": requested_public,
        "preserve_dependencies": bool(preserve_dependencies), "seed": int(seed),
        "origin": json_safe(parent_origin)}]

    # two-column rules that hold the change back, measured before generating (ADR-0025)
    limits = rule_limits(st, n=min(int(n_sample), RULE_ROWS), seed=gen_seed)
    for lim in limits:
        st.infeasible.append(_limit_text(lim))

    draft = untargeted(st.manifest, st.arrays, fp.diagnostics)
    try:
        new_sample = model_view(Generator(draft).generate(int(n_sample), seed=gen_seed),
                                draft.manifest)
    except Exception as exc:  # noqa: BLE001
        raise ScenarioError(f"infeasible: the mutated fingerprint cannot generate data: "
                            f"{exc}") from exc
    rows = st.rows()
    assert rows is not None
    base_sample = rows.frame
    achieved, checks = _measure(st, base_sample, new_sample, corr_achieved, seasonal)
    for lim in limits:
        lim["achieved"] = checks.get(lim["key"], {}).get("achieved")
    expected = _expected_to_move(st) if preserve_dependencies else []
    collateral = _collateral(st, base_sample, new_sample, expected)
    for key, c in checks.items():
        if not c["within_tolerance"] and not any(key in msg for msg in st.infeasible):
            st.infeasible.append(f"{key}: requested {c['requested']!r}, achieved "
                                 f"{c['achieved']!r} (tolerance {c['tolerance']:.4g}); the "
                                 f"generated population does not meet the request (constraints "
                                 f"or discretisation interfere)")
    st.notes.append("calibration and sealed targets were recomputed on a sample generated from "
                    "the mutated model (seed stream 'scenario'); the parent's targets no longer "
                    "describe this population")
    result = ScenarioResult(fingerprint=draft, requested=requested_public, achieved=achieved,
                            checks=checks, collateral=collateral, expected_to_move=expected,
                            infeasible=list(st.infeasible), notes=list(st.notes),
                            limits=json_safe(limits))
    from ectype.scenarios.effects import change, sample_stats

    for cs in st.manifest.columns:
        if cs.name in base_sample.columns and cs.name in new_sample.columns and                 cs.role in (Role.FEATURE, Role.PSEUDONYM, Role.DERIVED):
            b = sample_stats(base_sample.get_column(cs.name), fp.manifest.column(cs.name))
            a = sample_stats(new_sample.get_column(cs.name), cs)
            result.effects[cs.name] = {"before": b, "after": a, "change": change(b, a),
                                       "source": "sample", "n": int(new_sample.height)}
            if cs.name in st.rounded:
                result.effects[cs.name]["rounding"] = "stochastic"
    diags = dict(fp.diagnostics)
    diags["scenario"] = result.to_dict(effects=False)
    draft = untargeted(st.manifest, st.arrays, diags)
    out, _ = retarget(draft, n=n_sample, seed=gen_seed, op="mutate", sample=new_sample)
    result.fingerprint = out
    return result


def check_rules(fp: Fingerprint, *, column: str | None = None, shift: Any = None,
                scale: Any = None, mean_multiplier: Any = None, seed: int = 0,
                n_sample: int = 5000) -> list[dict[str, Any]]:
    """Dry run of the rule check of ``mutate`` (ADR-0025, section 4): which hard constraints
    that tie a column to others would hold ``shift`` / ``scale`` / ``mean_multiplier`` back,
    by how much, and what to request instead. Nothing is built; ``n_sample`` rows are drawn
    from ``fp`` (candidates before rejection, and a sample for changes of a computed column).
    Raises :class:`ScenarioError` for a request ``mutate`` would refuse."""
    from ectype.generation.generator import Generator
    from ectype.profiling.reference import model_view

    gen_seed = sample_seed(seed)
    st = _State(fp, reference=lambda: model_view(
        Generator(fp).generate(int(n_sample), seed=gen_seed), fp.manifest))
    _apply_affine(st, _per_column("shift", shift, column), _per_column("scale", scale, column),
                  _per_column("mean_multiplier", mean_multiplier, column))
    return json_safe(rule_limits(st, n=min(int(n_sample), RULE_ROWS), seed=gen_seed))


__all__ = ["AFFINE_INVARIANT", "check_rules", "AffineMarginal", "ScenarioResult", "affine_spec",
           "discrete_support", "needs_spread",
           "current_missing_rates", "json_safe", "linked_groups", "mutate", "retarget",
           "sample_seed", "untargeted"]
