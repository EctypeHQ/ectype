"""Feasibility analysis for scenarios and authored fingerprints (M26/M27).

Every helper here either returns a diagnostic or raises :class:`ScenarioError` with an
actionable explanation; nothing silently compromises a request (design doc section 4.5).

* :func:`pinned_correlation` - re-project a correlation matrix to positive definite while
  holding requested entries fixed (alternating projections with Dykstra's correction), and
  report the entries actually achieved.
* :func:`explain_not_pd` / :func:`require_pd` - name the pairs that make a requested
  correlation matrix contradictory.
* :func:`marginal_mean` / :func:`marginal_std` - deterministic moments of a marginal by
  quadrature on its quantile function (no sampling).
* :func:`constraint_violation_share` - the share of a (mutated) marginal's mass that violates
  the single-column hard constraints of a fingerprint.
* :func:`spearman_to_latent` - the Gaussian-copula latent correlation for a target Spearman.
* :class:`Structure` - the structural transforms of a manifest (format 0.3, ADR-0005) as the
  scenario operations need them: which columns are computed (``end = start + delta``,
  ``total = qty * price``) and from what, which hidden latent stands for a column in the joint
  model, and which constraints hold by construction.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import polars as pl

from ectype.errors import ExpressionError, FingerprintError, ScenarioError
from ectype.fingerprint.schema import ColumnSchema, ConstraintSpec, Manifest, TransformSpec
from ectype.models.base import MarginalModel
from ectype.types import Severity

MIN_EIGENVALUE = 1e-6
#: requested correlation entries that move more than this after projection raise
PIN_RAISE = 0.05
#: ... and more than this are reported as a compromise in ``ScenarioResult.infeasible``
PIN_REPORT = 1e-3
_GRID = 4001

Pair = tuple[str, str]


# ---------------------------------------------------------------------------------------------
# correlation matrices
# ---------------------------------------------------------------------------------------------


def _psd_clip(r: np.ndarray, min_eig: float) -> np.ndarray:
    w, v = np.linalg.eigh(0.5 * (r + r.T))
    return (v * np.maximum(w, min_eig)) @ v.T


def min_eigenvalue(r: np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    return float(np.linalg.eigvalsh(0.5 * (r + r.T)).min()) if r.size else 1.0


def pinned_correlation(r: np.ndarray, pinned: Mapping[tuple[int, int], float], *,
                       preserve: bool = True, min_eig: float = MIN_EIGENVALUE,
                       max_iter: int = 2000, tol: float = 1e-10) -> np.ndarray:
    """Nearest correlation matrix to ``r`` with the ``pinned`` entries set.

    With ``preserve=True`` the pinned entries are held fixed (Higham-style alternating
    projections with Dykstra's correction onto {PSD} and {unit diagonal, pinned entries}), so
    the *other* entries absorb the adjustment and move as little as possible. With
    ``preserve=False`` the pinned entries are written in and the whole matrix is clipped to the
    nearest PD correlation (every entry, pinned or not, may move). Either way the result is
    symmetric, unit-diagonal and has eigenvalues >= ~``min_eig``; callers compare the pinned
    entries of the result with the request.
    """
    y = np.array(r, dtype=float, copy=True)
    y = 0.5 * (y + y.T)
    idx = [(i, j) for (i, j) in pinned]
    vals = [float(v) for v in pinned.values()]

    def fix(m: np.ndarray) -> np.ndarray:
        np.fill_diagonal(m, 1.0)
        for (i, j), v in zip(idx, vals):
            m[i, j] = m[j, i] = v
        return m

    y = fix(y)
    if min_eigenvalue(y) >= min_eig:
        return y
    if preserve:
        ds = np.zeros_like(y)
        for _ in range(max_iter):
            rk = y - ds
            x = _psd_clip(rk, min_eig)
            ds = x - rk
            y_new = fix(x.copy())
            if np.max(np.abs(y_new - y)) < tol:
                y = y_new
                break
            y = y_new
        if min_eigenvalue(y) >= 0.5 * min_eig:
            return 0.5 * (y + y.T)
    # plain nearest correlation (pinned entries may move)
    x = _psd_clip(y, min_eig)
    d = np.sqrt(np.clip(np.diag(x), 1e-300, None))
    x = x / np.outer(d, d)
    x = 0.5 * (x + x.T)
    np.fill_diagonal(x, 1.0)
    return x


def explain_not_pd(r: np.ndarray, names: Sequence[str],
                   specified: Mapping[Pair, float] | None = None, *,
                   values: bool = True) -> str:
    """Human explanation of why ``r`` is not positive definite: the eigen-direction that fails
    and the specified pairs among its columns, marking the pairs whose removal (set to 0)
    alone would make the matrix valid. With ``values=False`` (a fingerprint fitted to data)
    the explanation quotes only the specified values, never the matrix's own entries or its
    eigenvalue."""
    r = np.asarray(r, dtype=float)
    w, v = np.linalg.eigh(0.5 * (r + r.T))
    vec = v[:, int(np.argmin(w))]
    big = np.abs(vec) >= 0.2 * np.abs(vec).max()
    involved = [names[int(i)] for i in np.flatnonzero(big)]
    pos = {n: i for i, n in enumerate(names)}
    spec = dict(specified or {})
    rows = []
    for (a, b), rho in spec.items():
        if a in involved and b in involved:
            t = r.copy()
            i, j = pos[a], pos[b]
            t[i, j] = t[j, i] = 0.0
            fixes = min_eigenvalue(t) > 0
            rows.append(f"({a}, {b}) = {rho:+.3f}" + (" [removing it resolves the conflict]"
                                                      if fixes else ""))
    if not rows:
        rows = [f"({a}, {b})" + (f" = {r[pos[a], pos[b]]:+.3f}" if values else "")
                for k, a in enumerate(involved) for b in involved[k + 1:]]
    eig = f" (smallest eigenvalue {float(w.min()):.4g})" if values else ""
    return (f"the correlation matrix is not positive definite{eig}; the conflict involves "
            f"columns {involved}. Conflicting pairs: " + "; ".join(rows) + ". Correlations "
            "must be jointly consistent (e.g. if a~b and b~c are both strongly positive, a~c "
            "cannot be strongly negative).")


def require_pd(r: np.ndarray, names: Sequence[str], specified: Mapping[Pair, float],
               *, error: type[Exception] = ScenarioError, min_eig: float = 1e-8) -> None:
    if r.size and min_eigenvalue(r) < min_eig:
        raise error("contradictory correlation spec: " + explain_not_pd(r, names, specified))


def spearman_to_latent(rho_s: float) -> float:
    """Latent (Gaussian copula) correlation giving Spearman ``rho_s`` for continuous margins:
    ``2 sin(pi rho_s / 6)``."""
    return float(2.0 * math.sin(math.pi * float(rho_s) / 6.0))


def latent_to_spearman(rho: float) -> float:
    return float(6.0 / math.pi * math.asin(float(rho) / 2.0))


def check_rho(rho: float, what: str) -> float:
    try:
        x = float(rho)
    except (TypeError, ValueError):
        raise ScenarioError(f"{what}: correlation must be a number, got {rho!r}") from None
    if not math.isfinite(x) or not -1.0 < x < 1.0:
        raise ScenarioError(f"{what}: correlation must lie strictly inside (-1, 1), got {x}")
    return x


# ---------------------------------------------------------------------------------------------
# marginal moments
# ---------------------------------------------------------------------------------------------


def _grid_values(m: MarginalModel, n: int = _GRID) -> np.ndarray:
    u = (np.arange(n, dtype=float) + 0.5) / n
    return np.asarray(m.ppf(u), dtype=float)


def marginal_mean(m: MarginalModel) -> float:
    """Mean of a marginal by midpoint quadrature on its quantile function."""
    return float(np.mean(_grid_values(m)))


def marginal_std(m: MarginalModel) -> float:
    return float(np.std(_grid_values(m)))


# ---------------------------------------------------------------------------------------------
# constraints
# ---------------------------------------------------------------------------------------------


def single_column_constraints(constraints: Sequence[ConstraintSpec], column: str
                              ) -> list[ConstraintSpec]:
    """Hard constraints whose expression references ``column`` only."""
    from ectype.fingerprint import expressions as ex

    out = []
    for c in constraints:
        if c.severity != Severity.HARD:
            continue
        try:
            refs = ex.referenced_columns(c.expression)
        except ExpressionError:
            continue
        if refs == {column}:
            out.append(c)
    return out


def value_violation_share(values: np.ndarray, column: ColumnSchema,
                          constraints: Sequence[ConstraintSpec]) -> dict[str, float]:
    """``{constraint_id: share of values violating it}`` for the single-column hard constraints
    on ``column``. ``values`` are in the engine's value domain; a null result counts as
    satisfied."""
    from ectype.fingerprint import expressions as ex
    from ectype.io.values import values_to_column

    cons = single_column_constraints(constraints, column.name)
    if not cons or np.size(values) == 0:
        return {}
    df = pl.DataFrame([values_to_column(np.asarray(values, dtype=np.float64), column)])
    out: dict[str, float] = {}
    for c in cons:
        try:
            ok = df.select(ex.to_polars(c.expression, {column.name: column}).alias("ok"))["ok"]
        except Exception:  # noqa: BLE001 - a constraint we cannot evaluate is not checked here
            continue
        out[c.id] = float((ok == False).sum()) / df.height  # noqa: E712 (null = satisfied)
    return out


def constraint_violation_share(marginal: MarginalModel, column: ColumnSchema,
                               constraints: Sequence[ConstraintSpec]) -> dict[str, float]:
    """``{constraint_id: share of the marginal's mass violating it}`` for the single-column
    hard constraints on ``column`` (stratified quantile grid; deterministic)."""
    if not single_column_constraints(constraints, column.name):
        return {}
    return value_violation_share(_grid_values(marginal, 2000), column, constraints)


# ---------------------------------------------------------------------------------------------
# structural transforms
# ---------------------------------------------------------------------------------------------


class Structure:
    """The structural transforms of a manifest (``model.transforms``, ADR-0005) as the scenario
    operations need them.

    A *target* is a column computed by a transform. A ``difference`` target is
    ``base + sign * delta``, where the hidden latent ``delta`` is modeled in its place
    (``delta >= 0``, unless the transform is ``signed``: it then models the source's few
    out-of-order rows and guarantees no ordering, ADR-0009); an ``identity`` target is
    ``a op b`` and has no model at all. Every other column is *plain*, including the target of
    an ordering enforced without a transform (``model.orderings``): it keeps its own marginal.

    Nothing here validates the transforms (the compiler does). A manifest without transforms
    gives an empty structure in which every column is plain.
    """

    def __init__(self, manifest: Manifest | None = None,
                 transforms: Sequence[TransformSpec] | None = None) -> None:
        raw = list(transforms if transforms is not None
                   else (manifest.model.transforms if manifest is not None else []))
        try:
            from ectype.profiling.structure import order_transforms

            raw = order_transforms(raw)
        except FingerprintError:            # a cycle: the compiler reports it
            pass
        #: transforms in topological order (inputs before the targets computed from them)
        self.transforms: list[TransformSpec] = raw
        self.by_target: dict[str, TransformSpec] = {t.target: t for t in raw}
        #: hidden latent column -> its ``difference`` or ``copy`` transform
        self.by_latent: dict[str, TransformSpec] = {
            str(t.params["latent"]): t for t in raw
            if t.kind in ("difference", "copy") and "latent" in t.params}

    def __bool__(self) -> bool:
        return bool(self.transforms)

    # -- one transform ----------------------------------------------------------------------
    def transform(self, column: str) -> TransformSpec | None:
        """The transform that computes ``column`` (``None`` for a plain column)."""
        return self.by_target.get(column)

    @staticmethod
    def latent(t: TransformSpec) -> str:
        return str(t.params["latent"])

    @staticmethod
    def sign(t: TransformSpec) -> float:
        return float(t.params.get("sign", 1))  # type: ignore[arg-type]

    @staticmethod
    def signed(t: TransformSpec) -> bool:
        """Whether the latent of a ``difference`` transform may be negative (no ordering is
        guaranteed, so nothing has to keep it non-negative)."""
        return t.kind == "difference" and t.params.get("signed") is True

    @staticmethod
    def formula(t: TransformSpec, *, hidden: bool = True) -> str:
        """``"end = start + __delta__end"`` or ``"total = qty * price"``. With
        ``hidden=False`` the latent is written ``delta``."""
        if t.kind == "difference":
            op = "+" if Structure.sign(t) > 0 else "-"
            lat = str(t.params.get("latent", "delta")) if hidden else "delta"
            return f"{t.target} = {t.inputs[0]} {op} {lat}"
        if t.kind == "identity" and len(t.inputs) == 2:
            return f"{t.target} = {t.inputs[0]} {t.params.get('op')} {t.inputs[1]}"
        if t.kind == "copy" and len(t.inputs) == 1:
            lat = str(t.params.get("latent", "difference")) if hidden else "difference"
            return f"{t.target} = {t.inputs[0]}, or {lat} where that is filled"
        return f"{t.target} = {t.kind}({', '.join(t.inputs)})"

    # -- the dependency graph -----------------------------------------------------------------
    def inputs(self, column: str) -> set[str]:
        """Every column ``column`` is computed from, transitively (empty for a plain one)."""
        out: set[str] = set()
        stack = [column]
        while stack:
            t = self.by_target.get(stack.pop())
            for name in (t.inputs if t is not None else ()):
                if name not in out:
                    out.add(name)
                    stack.append(name)
        return out

    def dependents(self, column: str) -> list[str]:
        """The targets computed from ``column``, transitively, in topological order."""
        return [t.target for t in self.transforms if column in self.inputs(t.target)]

    def related(self, a: str, b: str) -> bool:
        """Whether ``a`` and ``b`` are structurally linked: one is computed from the other, or
        both are computed from a common column."""
        return bool(({a} | self.inputs(a)) & ({b} | self.inputs(b)))

    def ordered(self, columns: Sequence[str]) -> list[str]:
        """``columns`` with the plain ones first (in the given order) and the targets after
        them in topological order, so a base is always handled before what is computed from
        it."""
        plain = [c for c in columns if c not in self.by_target]
        return plain + [t.target for t in self.transforms if t.target in columns]

    # -- the joint model ----------------------------------------------------------------------
    def slot(self, column: str) -> tuple[str, float] | None:
        """The column of the joint model that stands for ``column``, and the direction in which
        ``column`` moves with it: ``(column, 1.0)`` for a plain column, ``(latent, sign)`` for
        a ``difference`` target, ``None`` for a target without a model of its own
        (``identity``; a near-copy, ``copy``, moves with its base)."""
        t = self.by_target.get(column)
        if t is None:
            return column, 1.0
        if t.kind == "difference" and "latent" in t.params:
            return self.latent(t), self.sign(t)
        return None

    def feeds(self, column: str) -> set[str]:
        """The joint-model columns ``column`` is computed from: its own slot and the slots of
        everything it is computed from."""
        out: set[str] = set()
        for name in {column} | self.inputs(column):
            s = self.slot(name)
            if s is not None:
                out.add(s[0])
        return out

    # -- constraints --------------------------------------------------------------------------
    def implies(self, expression: str) -> bool:
        """Whether a constraint holds by construction: an ordering ``lo <= hi`` guaranteed by a
        chain of ``difference`` transforms (not ``signed`` ones), or the identity an
        ``identity`` transform computes. A strict ordering holds up to ties (``delta == 0``)."""
        from ectype.profiling.structure import identity_form, ordering_form

        try:
            order = ordering_form(expression)
            ident = identity_form(expression) if order is None else None
        except Exception:  # noqa: BLE001 - not an expression this engine parses
            return False
        if order is not None:
            lo, hi, _strict = order
            le: dict[str, set[str]] = {}
            for t in self.transforms:
                if t.kind != "difference" or self.signed(t):
                    continue
                a, b = (t.inputs[0], t.target) if self.sign(t) > 0 else (t.target, t.inputs[0])
                le.setdefault(a, set()).add(b)
            seen, stack = {lo}, [lo]
            while stack:
                for nxt in le.get(stack.pop(), ()):
                    if nxt == hi:
                        return True
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            return False
        if ident is not None:
            target, op, a, b = ident
            spec = self.by_target.get(target)
            if spec is None or spec.kind != "identity" or spec.params.get("op") != op:
                return False
            return list(spec.inputs) == [a, b] or (op in "+*" and list(spec.inputs) == [b, a])
        return False


def generated_columns(manifest: Manifest) -> set[str]:
    """The source columns the model itself generates: the encoded features (without the hidden
    latents of ``difference`` and ``copy`` transforms, the shares of sums and the places of
    coordinate pairs) plus the transform targets, the columns the sums compute and both
    halves of every coordinate pair."""
    from ectype.profiling.sums import computed_columns

    structure = Structure(manifest)
    model = manifest.model
    hidden = set(structure.by_latent) | {x for s in model.sums for x in s.latents} \
        | {p.latent for p in model.coordinates}
    return ((set(model.encodings) - hidden) | set(structure.by_target)
            | set(computed_columns(model.sums))
            | {c for p in model.coordinates for c in (p.latitude, p.longitude)})


__all__ = [
    "MIN_EIGENVALUE", "PIN_RAISE", "PIN_REPORT", "Structure", "check_rho",
    "constraint_violation_share", "explain_not_pd", "generated_columns", "latent_to_spearman",
    "marginal_mean", "marginal_std", "min_eigenvalue", "pinned_correlation", "require_pd",
    "single_column_constraints", "spearman_to_latent", "value_violation_share",
]
