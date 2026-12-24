"""Structural relationships modeled in value space (format 0.3, ADR-0005; orderings represented
by dependence, format 0.4, ADR-0009).

Real tables are full of relationships such as ``end = start + duration``,
``last_order >= signup`` or ``total = qty * price``. Modeling both sides separately and enforcing
the rule by *rejecting* rows distorts the distributions the rule acts on (design section 6.2).
This module models such relationships directly, so they hold by construction:

``difference``
    ``target = base + sign * delta`` with ``delta >= 0``. The latent ``delta`` (a hidden column
    named :func:`delta_name`, ``__delta__<target>``) is modeled *in place of* the target: it
    has the marginal, the encoding and the slot in the joint model; the target has no marginal.
    ``sign`` is ``+1`` when the target is the larger side (``end = start + delta``) and ``-1``
    when it is the smaller one (``start = end - delta``), so the latent always has support
    ``[0, inf)``. Numeric and datetime columns are supported; datetimes are differenced in the
    epoch units of :mod:`ectype.io.values` (days for dates, microseconds otherwise) and the
    target is converted back with ``values_to_column`` and its own schema. With the parameter
    ``signed`` the latent keeps its sign: the source has a few out-of-order rows, they are
    part of the model, and no ordering is guaranteed.
``identity``
    ``target = a op b`` with ``op`` in ``+ - *``. The target is derived, not modeled, and is
    rounded to its source precision (``decimals``).
``copy``
    A near-copy (ADR-0021): ``target = f(base)`` on the rows where the hidden latent (named
    :func:`copy_name`, ``__copy__<target>``) is empty, and the latent's value elsewhere.
    ``f`` is the base itself, or for numbers ``round(base * scale, decimals)``. The latent has
    the target's own type and schema: its marginal is the target's values on the rows where
    it differs from ``f(base)``, and its missingness indicator, modeled jointly with the other
    columns, says when it differs. Detected by :mod:`ectype.profiling.copies`.

A transform is recorded in ``manifest.model.transforms`` as a
:class:`~ectype.fingerprint.schema.TransformSpec` (``kind``, ``target``, ``inputs``, ``params``);
the parameters of each kind are closed (:data:`PARAMS`), so a reader rejects a transform it does
not fully understand instead of generating something else.

An ordering can also be enforced *without* a transform (``manifest.model.orderings``,
:class:`~ectype.fingerprint.schema.OrderingSpec`): its target keeps its own marginal, and a
generated row that breaks the ordering gets a new target value from that marginal truncated at
the bound (:func:`redraw`).

Which representation an ordering gets
-------------------------------------
A difference stores the marginal of the gap and leaves the dependence between base and gap to
the joint model. That is the right model when the gap has little to do with the base, and a bad
one when the gap is made of it (``status = max(issue, c) + lag``): what the joint model misses
of the dependence lands in the target. :func:`gap_dependence` measures it: the target is
rebuilt from gaps that keep only their rank correlation with the base, and its
Kolmogorov-Smirnov distance to the real target must stay within :func:`target_ks_limit`
(``MAX_TARGET_KS`` plus sampling noise). This decides for confirmed orderings too.

* A difference that passes is used: guaranteed (``delta >= 0``; source rows that break a
  confirmed ordering are clamped) for a confirmed ordering and for one no source row breaks,
  ``signed`` for an unconfirmed ordering that a few rows break.
* An ordering that holds (confirmed, or on every source row) and gets no difference is
  enforced by redraw.
* An unconfirmed ordering with out-of-order rows and a dependent gap is left alone.

Detection (:func:`plan_transforms`)
-----------------------------------
* A confirmed hard ordering constraint between two numeric or two datetime feature columns
  (``a <= b``, ``a < b``, ``b - a >= 0`` and mirrored forms), whether user-declared or a
  confirmed suggestion, is **always** guaranteed: by a ``difference`` when one passes the
  dependence test above, by redraw otherwise.
* ``identity`` is applied for a confirmed hard identity constraint (``c == a op b`` or the
  tolerance form ``abs(c - a op b) <= tol`` of the suggestions).
* In mode ``"auto"`` (the default), suggestions are used too: an ordering with confidence
  ``>= AUTO_MIN_CONFIDENCE``, no violations and ``|Spearman| >= AUTO_MIN_SPEARMAN``, and an
  identity with no violations and confidence ``>= AUTO_MIN_CONFIDENCE``. A suggested ordering
  must also be one the separate models would actually break: when the columns barely overlap
  (``P(lo > hi) < AUTO_MIN_NULL_VIOLATION`` for independent draws, e.g. ``debt <= income``
  with debt a quarter of income) it is nearly implied by the marginals, so a transform buys
  little and would cost the target its own marginal (it could no longer be mutated or
  calibrated). Confirmed constraints are applied whatever these statistics.
* In mode ``"auto"`` an ordering that a few rows break is a candidate for a ``signed``
  difference, on the same evidence (:func:`_scan_orderings`; the suggestions themselves stop
  at 0.1% of violations). "A few" is the rule every relationship is held to
  (:mod:`ectype.profiling.tolerance`, ADR-0015): more than none and at most
  ``AUTO_MAX_VIOLATION`` of the rows wherever they are, or up to ``tolerance.DIRTY`` of them
  when the out-of-order rows are isolated (not gathered in a stretch of either column, such
  as a placeholder date, or in a category of another column).
* Identities are planned before orderings (an exact formula is the stronger structure), confirmed
  before suggested. Orderings are planned shortest span first (the transitive reduction of the
  ordering graph), so a chain ``a <= b <= c`` becomes ``b = a + d1``, ``c = b + d2`` and the
  implied ``a <= c`` holds by construction. A target gets at most one transform, the
  dependency graph stays acyclic, and both columns must be modeled features (internal ``__*``
  columns are never transformed).
* A direction is not used, with a diagnostic, when the null patterns are incompatible: more
  than :data:`MAX_NULL_MISMATCH` of the rows have a null base (any null input) but a present
  target, or, for an identity, a null target with every input present (a derived column cannot
  carry its own missingness).
* When no direction of an ordering is free and fits, the difference that occupies its target
  is turned around (``issue = applied + gap`` becomes ``applied = issue - gap``) if that frees
  the target and both differences still pass every check: a chain is rooted where each of its
  orderings can be modeled (``_Planner._turn``).
* Orderings by redraw are planned after every transform, so a column is never both computed and
  redrawn. The larger side is redrawn, or the smaller one when the larger is computed.

What was applied, enforced by redraw, implied, skipped or not selected, and why, is returned as
diagnostics (recorded by the profiler in ``manifest.diagnostics["structure"]``).

Fit and generation
------------------
At fit time :func:`working_frame` adds the latent columns (``delta = sign * (target - base)``;
source rows that violate the ordering are clamped to ``delta = 0``, a minimal repair that is
counted in the diagnostics, unless the transform is ``signed``); marginals, encoder and joint
are fitted on the working columns. Targets and validation stay on the original columns. At
generation time :func:`apply_structure` recomputes the targets and enforces the orderings, in
dependency order (:func:`order_steps`), and :class:`StructuredEncoder` wraps the fitted encoder
so that every consumer of ``Generator.encoder`` sees the original columns only: hidden latents
never leave it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from scipy import special, stats

from ectype.errors import FingerprintError
from ectype.fingerprint.disclosure import (
    clip_bounds,
    coarsen,
    count_minimum,
    resolve_policy,
    stored_count,
    stored_rate,
)
from ectype.fingerprint.expressions import Binary, Call, Column, Literal, Node, Unary, parse
from ectype.fingerprint.expressions import referenced_columns as _refs
from ectype.fingerprint.schema import (
    CalendarSpec,
    ColumnSchema,
    ConstraintSpec,
    DisclosurePolicySpec,
    IntradaySpec,
    OrderingSpec,
    SuggestedConstraint,
    SumSpec,
    TransformSpec,
)
from ectype.io.values import column_to_values, values_to_column
from ectype.profiling import tolerance
from ectype.profiling.calendar import apply_calendars
from ectype.types import Enforcement, LogicalType, Role, Severity

if TYPE_CHECKING:
    from ectype.models.base import MarginalModel
    from ectype.models.encoding import MixedEncoder
    from ectype.profiling.coordinates import CoordinateTable

__all__ = [
    "AUTO_MAX_VIOLATION",
    "COPY_PREFIX",
    "AUTO_MIN_CONFIDENCE",
    "AUTO_MIN_NULL_VIOLATION",
    "AUTO_MIN_SPEARMAN",
    "KINDS",
    "LATENT_PREFIX",
    "MAX_NULL_MISMATCH",
    "MAX_TARGET_KS",
    "MODES",
    "ORDERING_METHODS",
    "PARAMS",
    "StructurePlan",
    "StructuredEncoder",
    "WorkingFrame",
    "apply_inverse",
    "apply_structure",
    "check_orderings",
    "copy_differs",
    "copy_name",
    "copy_values",
    "has_latent",
    "check_transforms",
    "delta_name",
    "forward",
    "gap_dependence",
    "identity_form",
    "latent_schema",
    "order_steps",
    "order_transforms",
    "ordering_form",
    "plan_structure",
    "plan_transforms",
    "redraw",
    "target_ks_limit",
    "working_frame",
]

#: prefix of the hidden latent column of a ``difference`` transform
LATENT_PREFIX = "__delta__"
#: prefix of the hidden latent column of a ``copy`` transform (ADR-0021)
COPY_PREFIX = "__copy__"
KINDS = ("difference", "identity", "copy")
MODES = ("auto", "confirmed", "off")
#: auto mode: minimum suggestion confidence (the "high" label) and |Spearman| for an ordering
AUTO_MIN_CONFIDENCE = 0.99
AUTO_MIN_SPEARMAN = 0.3
#: auto mode: minimum P(lo > hi) for independent draws of the two columns (marginal overlap)
AUTO_MIN_NULL_VIOLATION = 0.1
#: largest share of rows with a null base (input) but a present target that is still accepted
MAX_NULL_MISMATCH = 0.01
#: auto mode: largest share of out-of-order rows, wherever they are, with which an
#: unconfirmed ordering is still modeled as a (signed) difference: the shared rule of
#: ``profiling.tolerance``, which also allows ``tolerance.DIRTY`` of isolated rows
AUTO_MAX_VIOLATION = tolerance.STRAY
#: a difference is used only when the target it implies stays this close to the real one
#: (Kolmogorov-Smirnov distance; the bound of ``profiling.univariate`` for a marginal model),
#: plus ``TARGET_KS_NOISE / sqrt(rows)`` of sampling noise, and at most ``TARGET_KS_CAP``
MAX_TARGET_KS = 0.03
TARGET_KS_NOISE = 1.0
TARGET_KS_CAP = 0.15
#: the implied target is simulated on at most this many rows, this many times
DEPENDENCE_MAX_ROWS = 50_000
DEPENDENCE_REPLICATES = 4
#: auto mode: at most this many column pairs are scanned for orderings with a few
#: out-of-order rows (the budget of the constraint suggestions)
MAX_SCAN_PAIRS = 1250
# rows of the vectorised look that picks the pairs to scan on a wide table (``_orderable``)
SCAN_SAMPLE_ROWS = 2000
#: a detected numeric difference ``target = base +- gap`` is applied only when the gap is at
#: most this share of the target on the median row; beyond, the target is mostly gap, and an
#: ordering that holds because one column is much larger than the other (ages 5 to 13 below
#: ages 16 and over) is enforced on the target's own model instead (ADR-0023)
MAX_GAP_SHARE = 0.5
#: how an ordering without a transform is enforced (``OrderingSpec.method``)
ORDERING_METHODS = ("reflect",)

#: the closed parameter set of each kind: (required, optional)
PARAMS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "difference": (frozenset({"latent", "sign", "unit", "latent_type"}),
                   frozenset({"strict", "decimals", "source", "constraint", "signed"})),
    "identity": (frozenset({"op"}), frozenset({"decimals", "source", "constraint"})),
    "copy": (frozenset({"latent"}), frozenset({"scale", "decimals", "source"})),
}
_UNITS = ("num", "d", "us")
_IDENTITY_OPS = ("+", "-", "*")
_NUMERIC = (LogicalType.CONTINUOUS, LogicalType.DISCRETE)
_ORDER_OPS = ("<", "<=", ">", ">=")


def delta_name(target: str) -> str:
    """Name of the hidden latent column that models ``target`` (``__delta__<target>``)."""
    return f"{LATENT_PREFIX}{target}"


def copy_name(target: str) -> str:
    """Name of the hidden latent column of a near-copy (``__copy__<target>``, ADR-0021)."""
    return f"{COPY_PREFIX}{target}"


def has_latent(spec: TransformSpec) -> bool:
    """Whether the transform's target is generated through a hidden latent column
    (``difference`` and ``copy``) rather than computed from its inputs alone."""
    return spec.kind in ("difference", "copy")


# ---------------------------------------------------------------------------------------------
# Expression forms
# ---------------------------------------------------------------------------------------------


def _col(node: Node) -> str | None:
    return node.name if isinstance(node, Column) else None


def _is_zero(node: Node) -> bool:
    if isinstance(node, Unary) and node.op == "-":
        return _is_zero(node.operand)
    return (isinstance(node, Literal) and node.kind in ("int", "float")
            and float(node.value) == 0.0)  # type: ignore[arg-type]


def ordering_form(node: Node | str) -> tuple[str, str, bool] | None:
    """``(lo, hi, strict)`` when ``node`` states ``lo <= hi`` (``lo < hi`` if strict) between
    two columns: ``a <= b``, ``b >= a``, ``b - a >= 0``, ``0 <= b - a``, ``a - b <= 0`` and the
    strict variants. ``None`` otherwise."""
    if isinstance(node, str):
        node = parse(node)
    if not (isinstance(node, Binary) and node.op in _ORDER_OPS):
        return None
    op, left, right = node.op, node.left, node.right
    a, b = _col(left), _col(right)
    if a is not None and b is not None and a != b:
        return (a, b, op == "<") if op in ("<", "<=") else (b, a, op == ">")
    # normalise "0 op (x - y)" to "(x - y) op' 0"
    if _is_zero(left) and isinstance(right, Binary):
        op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}[op]
        left, right = right, left
    if _is_zero(right) and isinstance(left, Binary) and left.op == "-":
        x, y = _col(left.left), _col(left.right)
        if x is not None and y is not None and x != y:
            # x - y >= 0  <=>  y <= x ;  x - y <= 0  <=>  x <= y
            return (y, x, op == ">") if op in (">", ">=") else (x, y, op == "<")
    return None


def _formula(node: Node) -> tuple[str, str, str] | None:
    if isinstance(node, Binary) and node.op in _IDENTITY_OPS:
        a, b = _col(node.left), _col(node.right)
        if a is not None and b is not None and a != b:
            return node.op, a, b
    return None


def identity_form(node: Node | str) -> tuple[str, str, str, str] | None:
    """``(target, op, a, b)`` when ``node`` states ``target == a op b`` (``op`` in ``+ - *``):
    the exact form ``c == a op b`` (either side) or the tolerance form of the suggestions,
    ``abs(c - a op b) <= tol`` (``tol`` may reference only ``c``). ``None`` otherwise."""
    if isinstance(node, str):
        node = parse(node)
    if isinstance(node, Binary) and node.op == "==":
        for lhs, rhs in ((node.left, node.right), (node.right, node.left)):
            c, f = _col(lhs), _formula(rhs)
            if c is not None and f is not None and c not in f[1:]:
                return c, f[0], f[1], f[2]
        return None
    if isinstance(node, Binary) and node.op in ("<=", "<"):
        lhs = node.left
        if not (isinstance(lhs, Call) and lhs.name == "abs" and len(lhs.args) == 1):
            return None
        inner = lhs.args[0]
        if not (isinstance(inner, Binary) and inner.op == "-"):
            return None
        for x, y in ((inner.left, inner.right), (inner.right, inner.left)):
            c, f = _col(x), _formula(y)
            if c is not None and f is not None and c not in f[1:] \
                    and _refs(node.right) <= {c}:
                return c, f[0], f[1], f[2]
    return None


# ---------------------------------------------------------------------------------------------
# Schemas and units
# ---------------------------------------------------------------------------------------------


def _unit(col: ColumnSchema) -> str | None:
    """Epoch unit of a modelable numeric/datetime column (``io.values`` conventions)."""
    if col.logical_type in _NUMERIC:
        return "num"
    if col.logical_type == LogicalType.DATETIME:
        return "d" if (col.is_date or col.datetime_unit == "d") else "us"
    return None


def _eligible(col: ColumnSchema | None) -> str | None:
    """Why ``col`` cannot take part in a transform (``None`` when it can)."""
    if col is None:
        return "not a source column"
    if col.name.startswith("__"):
        return "internal column"
    if col.role != Role.FEATURE:
        return f"role {col.role.value}"
    if _unit(col) is None:
        return f"logical type {col.logical_type.value}"
    return None


def _decimals(col: ColumnSchema) -> int | None:
    if col.integer_valued:
        return 0
    return col.decimals


def latent_schema(spec: TransformSpec,
                  schemas: Mapping[str, ColumnSchema] | None = None) -> ColumnSchema:
    """The :class:`ColumnSchema` of a transform's hidden latent. For a ``difference``, rebuilt
    from its parameters alone (the generator needs nothing else): a ``Float64`` feature whose
    support starts at 0, or has no lower bound when the transform is ``signed``. For a
    ``copy``, the target's own schema (``schemas[target]``) under the latent's name: the
    latent holds the target's values on the rows where it is not a copy."""
    p = spec.params
    if spec.kind == "copy":
        if schemas is None or spec.target not in schemas:
            raise FingerprintError(f"the latent of the copy transform for {spec.target!r} "
                                   f"needs the schema of its target")
        tgt = schemas[spec.target]
        return tgt.model_copy(update={
            "name": str(p["latent"]), "role": Role.FEATURE, "nullable": True,
            "overridden": False,
            "notes": [f"hidden latent of the near-copy of {spec.inputs[0]!r} in "
                      f"{spec.target!r}: the target's value where it differs, empty where it "
                      f"is a copy"]})
    discrete = str(p.get("latent_type")) == LogicalType.DISCRETE.value
    dec = p.get("decimals")
    signed = _signed(spec)
    return ColumnSchema(
        name=str(p["latent"]),
        logical_type=LogicalType.DISCRETE if discrete else LogicalType.CONTINUOUS,
        role=Role.FEATURE,
        physical_dtype="Float64",
        integer_valued=discrete,
        decimals=0 if discrete else (None if dec is None else int(dec)),  # type: ignore[arg-type]
        min_value=None if signed else 0.0,
        notes=[f"hidden latent of the {'signed ' if signed else ''}difference transform for "
               f"{spec.target!r}"],
    )


def _signed(spec: TransformSpec) -> bool:
    """Whether a ``difference`` transform models the source's out-of-order rows (its latent may
    be negative) instead of guaranteeing the ordering."""
    return spec.kind == "difference" and spec.params.get("signed") is True


# ---------------------------------------------------------------------------------------------
# Validation and ordering of recorded transforms
# ---------------------------------------------------------------------------------------------


def order_transforms(transforms: Sequence[TransformSpec]) -> list[TransformSpec]:
    """Topological order (inputs before the targets computed from them), stable in the given
    order. Raises :class:`FingerprintError` on a cycle."""
    by_target = {t.target: t for t in transforms}
    out: list[TransformSpec] = []
    state: dict[str, int] = {}

    def visit(t: TransformSpec, path: list[str]) -> None:
        s = state.get(t.target, 0)
        if s == 2:
            return
        if s == 1:
            cyc = " -> ".join([*path[path.index(t.target):], t.target])
            raise FingerprintError(f"transforms form a cycle: {cyc}")
        state[t.target] = 1
        for name in t.inputs:
            dep = by_target.get(name)
            if dep is not None:
                visit(dep, [*path, t.target])
        state[t.target] = 2
        out.append(t)

    for t in transforms:
        visit(t, [])
    return out


def check_transforms(transforms: Sequence[TransformSpec], schemas: Mapping[str, ColumnSchema]
                     ) -> list[str]:
    """Problems with recorded transforms that make a fingerprint unusable by this engine: an
    unknown kind, missing or unknown parameters (the parameter set of each kind is closed),
    wrong arity, unknown or incompatible columns, a target used twice, a latent name that
    collides with a column, or a cycle. Empty when everything is understood."""
    problems: list[str] = []
    seen: set[str] = set()
    latents: set[str] = set()
    for t in transforms:
        what = f"transform for {t.target!r}"
        if t.kind not in PARAMS:
            problems.append(f"{what}: unknown kind {t.kind!r} (this engine supports "
                            f"{list(KINDS)})")
            continue
        required, optional = PARAMS[t.kind]
        missing = sorted(required - set(t.params))
        unknown = sorted(set(t.params) - required - optional)
        if missing:
            problems.append(f"{what}: missing parameter(s) {missing}")
        if unknown:
            problems.append(f"{what}: parameter(s) {unknown} are not understood by this "
                            f"engine version")
        if t.target in seen:
            problems.append(f"{what}: the column is the target of more than one transform")
        seen.add(t.target)
        dec = t.params.get("decimals")
        if dec is not None and (isinstance(dec, bool) or not isinstance(dec, int) or dec < 0):
            problems.append(f"{what}: decimals must be null or a non-negative integer")
        for flag in ("strict", "signed"):
            if not isinstance(t.params.get(flag, False), bool):
                problems.append(f"{what}: {flag} must be a boolean")
        arity = 1 if t.kind in ("difference", "copy") else 2
        if len(t.inputs) != arity or len(set(t.inputs)) != arity or t.target in t.inputs:
            problems.append(f"{what}: {t.kind} needs {arity} distinct input column(s) other "
                            f"than the target, got {t.inputs}")
            continue
        for name in [t.target, *t.inputs]:
            if name not in schemas:
                problems.append(f"{what}: unknown column {name!r}")
        if any(name not in schemas for name in [t.target, *t.inputs]) or missing:
            continue
        units = {_unit(schemas[name]) for name in [t.target, *t.inputs]}
        if t.kind == "difference":
            unit = t.params.get("unit")
            if units != {unit} or unit not in _UNITS:
                problems.append(f"{what}: unit {unit!r} does not match the columns' value "
                                f"domain {sorted(str(u) for u in units)}")
            if t.params.get("sign") not in (1, -1):
                problems.append(f"{what}: sign must be 1 or -1")
            if t.params.get("latent_type") not in (LogicalType.CONTINUOUS.value,
                                                   LogicalType.DISCRETE.value):
                problems.append(f"{what}: latent_type must be 'continuous' or 'discrete'")
            latent = str(t.params.get("latent"))
            if latent in schemas or latent in latents or not latent.startswith(LATENT_PREFIX):
                problems.append(f"{what}: latent column name {latent!r} must be unique, start "
                                f"with {LATENT_PREFIX!r} and not name a source column")
            latents.add(latent)
        elif t.kind == "copy":
            problems += _check_copy(t, schemas, latents)
            latents.add(str(t.params.get("latent")))
        else:
            if t.params.get("op") not in _IDENTITY_OPS:
                problems.append(f"{what}: identity op must be one of {list(_IDENTITY_OPS)}")
            if units != {"num"}:
                problems.append(f"{what}: identity transforms need numeric columns")
    if not problems:
        try:
            order_transforms(transforms)
        except FingerprintError as exc:
            problems.append(str(exc))
    return problems


def _copy_family(col: ColumnSchema) -> str | None:
    """The value domain in which a column can be a copy of another: ``"num"``, ``"d"`` or
    ``"us"`` (as for a difference), or ``"label"`` for a categorical."""
    if col.logical_type == LogicalType.CATEGORICAL:
        return "label"
    return _unit(col)


def _check_copy(t: TransformSpec, schemas: Mapping[str, ColumnSchema],
                latents: set[str]) -> list[str]:
    what = f"transform for {t.target!r}"
    out: list[str] = []
    fams = {_copy_family(schemas[name]) for name in (t.target, *t.inputs)}
    if len(fams) != 1 or None in fams:
        out.append(f"{what}: a copy needs two columns of one value domain (numbers, dates, "
                   f"timestamps or categories), got {sorted(str(f) for f in fams)}")
    scale = t.params.get("scale", 1)
    if isinstance(scale, bool) or not isinstance(scale, int | float) \
            or not math.isfinite(float(scale)) or float(scale) <= 0:
        out.append(f"{what}: scale must be a positive number")
    elif (float(scale) != 1 or t.params.get("decimals") is not None) and fams != {"num"}:
        out.append(f"{what}: scale and decimals apply to numbers only")
    latent = str(t.params.get("latent"))
    if latent in schemas or latent in latents or not latent.startswith(COPY_PREFIX):
        out.append(f"{what}: latent column name {latent!r} must be unique, start with "
                   f"{COPY_PREFIX!r} and not name a source column")
    return out


def check_orderings(orderings: Sequence[OrderingSpec], transforms: Sequence[TransformSpec],
                    schemas: Mapping[str, ColumnSchema]) -> list[str]:
    """Problems with recorded orderings (``model.orderings``, format 0.4) that make a
    fingerprint unusable by this engine: an unknown method, no bound, unknown or incompatible
    columns, a target that a transform computes (it has no marginal to redraw from) or that is
    listed twice, or a cycle with the transforms. Empty when everything is understood."""
    problems: list[str] = []
    computed = {t.target for t in transforms}
    seen: set[str] = set()
    for o in orderings:
        what = f"ordering for {o.target!r}"
        if o.method not in ORDERING_METHODS:
            problems.append(f"{what}: unknown method {o.method!r} (this engine supports "
                            f"{list(ORDERING_METHODS)})")
        bounds = [*o.lower, *o.upper]
        if not bounds or len(set(bounds)) != len(bounds) or o.target in bounds:
            problems.append(f"{what}: needs at least one bound column, each listed once and "
                            f"none of them the target, got lower={o.lower}, upper={o.upper}")
            continue
        if o.target in seen:
            problems.append(f"{what}: the column is the target of more than one ordering")
        seen.add(o.target)
        unknown = [name for name in [o.target, *bounds] if name not in schemas]
        if unknown:
            problems.append(f"{what}: unknown column(s) {unknown}")
            continue
        if o.target in computed:
            problems.append(f"{what}: the column is computed by a transform and has no "
                            f"marginal of its own to redraw from")
        units = {_unit(schemas[name]) for name in [o.target, *bounds]}
        if len(units) != 1 or None in units:
            problems.append(f"{what}: the columns' value domains differ "
                            f"({sorted(str(u) for u in units)})")
    if not problems:
        try:
            order_steps(transforms, orderings)
        except FingerprintError as exc:
            problems.append(str(exc))
    return problems


def order_steps(transforms: Sequence[TransformSpec], orderings: Sequence[OrderingSpec]
                ) -> list[TransformSpec | OrderingSpec]:
    """The transforms and orderings in the order they run after decoding: a transform after the
    transforms that compute its inputs and after the orderings that redraw them; an ordering
    after whatever produces its bounds. Stable in the given order (transforms first). Raises
    :class:`FingerprintError` on a cycle."""
    steps: list[TransformSpec | OrderingSpec] = [*transforms, *orderings]
    made_by: dict[str, list[int]] = {}
    for i, step in enumerate(steps):
        made_by.setdefault(step.target, []).append(i)
    out: list[TransformSpec | OrderingSpec] = []
    state: dict[int, int] = {}

    def needs(step: TransformSpec | OrderingSpec) -> list[str]:
        return list(step.inputs) if isinstance(step, TransformSpec) else [*step.lower,
                                                                         *step.upper]

    def visit(i: int, path: list[str]) -> None:
        step = steps[i]
        if state.get(i, 0) == 2:
            return
        if state.get(i, 0) == 1:
            cyc = " -> ".join([*path[path.index(step.target):], step.target])
            raise FingerprintError(f"transforms and orderings form a cycle: {cyc}")
        state[i] = 1
        for name in needs(step):
            for j in made_by.get(name, ()):
                visit(j, [*path, step.target])
        state[i] = 2
        out.append(step)

    for i in range(len(steps)):
        visit(i, [])
    return out


# ---------------------------------------------------------------------------------------------
# Value-space application
# ---------------------------------------------------------------------------------------------


def _values(df: pl.DataFrame, name: str, schemas: Mapping[str, ColumnSchema]) -> np.ndarray:
    return np.asarray(column_to_values(df.get_column(name), schemas[name]), dtype=np.float64)


def _latent_values(df: pl.DataFrame, name: str) -> np.ndarray:
    return np.asarray(df.get_column(name).cast(pl.Float64).fill_null(np.nan).to_numpy(),
                      dtype=np.float64)


def _identity_values(t: TransformSpec, df: pl.DataFrame,
                     schemas: Mapping[str, ColumnSchema]) -> np.ndarray:
    a, b = (_values(df, name, schemas) for name in t.inputs)
    op = t.params["op"]
    with np.errstate(all="ignore"):
        out = a + b if op == "+" else (a - b if op == "-" else a * b)
    dec = t.params.get("decimals")
    if dec is not None:
        out = np.round(out, int(dec))  # type: ignore[call-overload]
    return np.asarray(out, dtype=np.float64)


def apply_inverse(df: pl.DataFrame, transforms: Sequence[TransformSpec],
                  schemas: Mapping[str, ColumnSchema]) -> pl.DataFrame:
    """Compute each transform's target from its inputs, in the given (topological) order:
    ``target = base + sign * delta`` (converted back through ``values_to_column`` with the
    target's schema) and ``target = a op b`` rounded to ``decimals``. A target that is already a
    column of ``df``, or whose inputs are not, is left alone; latent columns are kept (drop
    them by name, as :meth:`StructuredEncoder.decode` does)."""
    for t in transforms:
        needed = [*t.inputs, *([str(t.params["latent"])] if has_latent(t) else [])]
        if t.target in df.columns or any(c not in df.columns for c in needed):
            continue
        if t.kind == "copy":
            df = df.with_columns(_copy_inverse(t, df, schemas))
            continue
        if t.kind == "difference":
            base = _values(df, t.inputs[0], schemas)
            delta = _latent_values(df, str(t.params["latent"]))
            sign = float(t.params["sign"])  # type: ignore[arg-type]
            vals = base + sign * delta
            if not _signed(t):
                vals = _keep_side(vals, base, sign, schemas[t.target],
                                  bool(t.params.get("strict")))
        else:
            vals = _identity_values(t, df, schemas)
        df = df.with_columns(values_to_column(vals, schemas[t.target]).alias(t.target))
    return df


def _keep_side(vals: np.ndarray, base: np.ndarray, sign: float, col: ColumnSchema,
               strict: bool) -> np.ndarray:
    """``target = base + sign * delta`` with ``delta >= 0`` is on the right side of its base,
    but the target is then written on its own lattice (``io.values``: its decimals, whole
    numbers), which can round it across a base that has more decimals (a daily maximum of one
    decimal below a mean of six). Such a value is moved to the nearest lattice value on the
    allowed side (:func:`_snap`), so the ordering the transform stands for holds on every
    generated row."""
    step = _value_step(col)
    if step is None:
        return vals
    with np.errstate(invalid="ignore"):
        written = np.round(vals / step) * step
        if sign > 0:
            crossed = (written < base) | ((written == base) & strict)
        else:
            crossed = (written > base) | ((written == base) & strict)
    crossed &= np.isfinite(vals) & np.isfinite(base)
    if not crossed.any():
        return vals
    out = vals.copy()
    out[crossed] = _snap(base[crossed], step, up=sign > 0, strict=strict)
    return out


def forward(df: pl.DataFrame, transforms: Sequence[TransformSpec],
            schemas: Mapping[str, ColumnSchema], *, clamp: bool = True
            ) -> tuple[pl.DataFrame, dict[str, int]]:
    """Add every ``difference`` latent ``delta = sign * (target - base)`` as a ``Float64`` column
    (null where either side is null). Identity targets missing from ``df`` but needed as a base
    are derived first. With ``clamp`` negative deltas (rows violating the ordering) become 0,
    except for a ``signed`` transform, whose latent keeps them. Returns the frame and the
    number of clamped rows per target."""
    clamped: dict[str, int] = {}
    for t in transforms:
        if t.kind == "copy":
            df = df.with_columns(_copy_latent(t, df, schemas))
            continue
        if t.kind == "identity":
            if t.target not in df.columns and all(c in df.columns for c in t.inputs):
                vals = _identity_values(t, df, schemas)
                df = df.with_columns(values_to_column(vals, schemas[t.target]).alias(t.target))
            continue
        base, target = t.inputs[0], t.target
        if base not in df.columns or target not in df.columns:
            delta = np.full(df.height, np.nan)      # unknown: the latent is missing
        else:
            delta = float(t.params["sign"]) * (  # type: ignore[arg-type]
                _values(df, target, schemas) - _values(df, base, schemas))
        neg = np.isfinite(delta) & (delta < 0) & (not _signed(t))
        if clamp and neg.any():
            delta = np.where(neg, 0.0, delta)
        # fewer clamped rows than the minimum are none (ADR-0031)
        clamped[target] = int(neg.sum()) if int(neg.sum()) >= tolerance.MINIMUM.get() else 0
        s = pl.Series(str(t.params["latent"]), delta, dtype=pl.Float64).fill_nan(None)
        df = df.with_columns(s)
    return df, clamped


# ---------------------------------------------------------------------------------------------
# Near-copies (ADR-0021)
# ---------------------------------------------------------------------------------------------


def _copy_numbers(t: TransformSpec, base: np.ndarray) -> np.ndarray:
    """``round(base * scale, decimals)`` on numbers (NaN: empty)."""
    scale = float(t.params.get("scale", 1))  # type: ignore[arg-type]
    with np.errstate(all="ignore"):
        out = base * scale if scale != 1.0 else base.copy()
    dec = t.params.get("decimals")
    if dec is not None:
        out = np.round(out, int(dec))  # type: ignore[call-overload]
    return np.asarray(out, dtype=np.float64)


def _labels(s: pl.Series) -> pl.Series:
    return s.cast(pl.String, strict=False)


def copy_values(t: TransformSpec, df: pl.DataFrame, schemas: Mapping[str, ColumnSchema]
                ) -> np.ndarray | pl.Series:
    """``f(base)`` of a ``copy`` transform: floats in the epoch or number domain of the target
    (NaN: empty) for numbers, dates and timestamps, the base's labels as text for a
    categorical."""
    if _copy_family(schemas[t.target]) == "label":
        return _labels(df.get_column(t.inputs[0]))
    return _copy_numbers(t, _values(df, t.inputs[0], schemas))


def copy_differs(t: TransformSpec, df: pl.DataFrame, schemas: Mapping[str, ColumnSchema]
                 ) -> np.ndarray:
    """Rows on which the target is not ``f(base)``: a different value, or a value where the
    other is empty (rows where both are empty agree)."""
    fa = copy_values(t, df, schemas)
    if isinstance(fa, pl.Series):
        b = _labels(df.get_column(t.target))
        same = (fa == b).fill_null(False) | (fa.is_null() & b.is_null())
        return ~np.asarray(same.to_numpy(), dtype=bool)
    b_vals = _values(df, t.target, schemas)
    same_v = (fa == b_vals) | (np.isnan(fa) & np.isnan(b_vals))
    return ~np.asarray(same_v, dtype=bool)


def _copy_latent(t: TransformSpec, df: pl.DataFrame,
                 schemas: Mapping[str, ColumnSchema]) -> pl.Series:
    """The latent of a ``copy`` transform: the target's value where it is not a copy of its
    base, empty where it is. (A row whose target is empty although ``f(base)`` is not has no
    value to keep: it is empty here too, and is generated as a copy; the detector admits a
    near-copy only when such rows are few.) Unknown, all empty, when a side is missing."""
    name = str(t.params["latent"])
    if t.target not in df.columns or t.inputs[0] not in df.columns:
        return pl.repeat(None, df.height, dtype=df.schema.get(t.target, pl.Float64),
                         eager=True).alias(name)
    differs = pl.Series(copy_differs(t, df, schemas))
    target = df.get_column(t.target)
    return target.zip_with(differs, pl.repeat(None, df.height, dtype=target.dtype,
                                              eager=True)).alias(name)


def _copy_inverse(t: TransformSpec, df: pl.DataFrame,
                  schemas: Mapping[str, ColumnSchema]) -> pl.Series:
    """The target of a ``copy`` transform from its base and decoded latent."""
    col = schemas[t.target]
    latent = df.get_column(str(t.params["latent"]))
    fa = copy_values(t, df, schemas)
    if isinstance(fa, pl.Series):
        lat = _labels(latent)
        out = lat.zip_with(lat.is_not_null(), fa).alias(t.target)
        return values_like(out, col)
    lat_schema = col.model_copy(update={"name": latent.name})
    lv = np.asarray(column_to_values(latent, lat_schema), dtype=np.float64)
    vals = np.where(np.isnan(lv), fa, lv)
    return values_to_column(vals, col).alias(t.target)


def values_like(labels: pl.Series, col: ColumnSchema) -> pl.Series:
    """Text labels in the physical form of a categorical column (text, ``Categorical`` or
    numbers), as the encoder decodes it."""
    if col.physical_dtype.startswith("Categorical"):
        return labels.cast(pl.Categorical)
    if col.physical_dtype.startswith(("Int", "UInt", "Float")):
        dtype = getattr(pl, col.physical_dtype.split("(")[0], None)
        if dtype is not None:
            return labels.cast(dtype, strict=False)
    return labels


def _value_step(col: ColumnSchema) -> float | None:
    """Spacing of the values the column's codec writes (``io.values``): 1 for integers and
    datetimes, ``10^-decimals`` for a rounded column, ``None`` when it does not round."""
    if col.integer_valued or col.logical_type in (LogicalType.DATETIME, LogicalType.DISCRETE):
        return 1.0
    if col.decimals is not None and 0 <= int(col.decimals) <= 12:
        return float(10.0 ** -int(col.decimals))
    return None


def _snap(bound: np.ndarray, step: float | None, *, up: bool, strict: bool) -> np.ndarray:
    """The nearest value the target can take on the allowed side of ``bound``: at or above it
    (``up``) or at or below it, on the lattice the target is written on; with ``strict`` the
    bound itself is excluded."""
    b = np.asarray(bound, dtype=np.float64)
    if step is None:
        return np.nextafter(b, np.inf if up else -np.inf) if strict else b
    k = b / step
    # a bound that is a lattice value up to float noise is that value, not the next one
    near = np.rint(k)
    on = np.abs(k - near) <= np.minimum(np.maximum(1e-9, 4e-15 * np.abs(near)), 0.25)
    k = np.where(on, near, np.ceil(k) if up else np.floor(k))
    if strict:
        k = np.where(on, k + (1.0 if up else -1.0), k)
    return np.asarray(k * step, dtype=np.float64)


def redraw(values: np.ndarray, lower: np.ndarray | None, upper: np.ndarray | None,
           marginal: MarginalModel, column: ColumnSchema, *, strict: bool = False
           ) -> tuple[np.ndarray, int]:
    """Enforce ``lower <= values <= upper`` row by row with new values from ``marginal``
    truncated to the allowed side of the bound (the ``reflect`` method of an
    :class:`~ectype.fingerprint.schema.OrderingSpec`). Returns the values and the number of
    rows changed.

    A row below its lower bound ``L`` sits at level ``u = F(value)`` under ``h = P(X < L)``.
    Its new level is ``h + s (h - u)``: the violation is reflected about the bound in the
    target's own probability scale, with ``s = min(1, (1 - h) / h)`` so that the image of
    ``[0, h)`` fits in the room above the bound. The new value is the quantile at that level,
    hence a value of the marginal truncated to ``[L, max]`` that is as far inside as the old
    one was outside: a row that was slightly out of order lands slightly on the right side
    instead of on the bound (no pile of ties) or anywhere in the truncated range (which moves
    far more mass than the ordering asks for). Rows that satisfy the bound are not touched, so
    applying the function twice changes nothing, and it uses no random numbers. An upper
    bound is the mirror image. NaN (null) values and bounds are left alone, and so is a row
    whose bounds leave no value (``lower > upper``).
    """
    v = np.asarray(values, dtype=np.float64)
    out = v.copy()
    step = _value_step(column)
    n = v.size
    lo = np.full(n, np.nan) if lower is None else _snap(lower, step, up=True, strict=strict)
    hi = np.full(n, np.nan) if upper is None else _snap(upper, step, up=False, strict=strict)
    has_lo, has_hi = np.isfinite(lo), np.isfinite(hi)
    feasible = np.isfinite(v) & ~(has_lo & has_hi & (lo > hi))
    tiny = 1e-300
    below = feasible & has_lo & (v < lo)
    if below.any():
        bound = lo[below]
        h = np.asarray(marginal.cdf_left(bound), dtype=np.float64)
        u = np.asarray(marginal.cdf(v[below]), dtype=np.float64)
        top = np.where(has_hi[below], np.asarray(marginal.cdf(np.where(
            has_hi[below], hi[below], bound)), dtype=np.float64), 1.0)
        room = np.clip(top - h, 0.0, None)
        scale = np.minimum(1.0, room / np.maximum(h, tiny))
        new = np.asarray(marginal.ppf(np.clip(h + scale * np.clip(h - u, 0.0, None), 0.0, 1.0)),
                         dtype=np.float64)
        new = np.maximum(new, bound)
        out[below] = np.where(has_hi[below], np.minimum(new, hi[below]), new)
    above = feasible & has_hi & (v > hi)
    if above.any():
        bound = hi[above]
        h = np.asarray(marginal.cdf(bound), dtype=np.float64)
        u = np.asarray(marginal.cdf_left(v[above]), dtype=np.float64)
        bottom = np.where(has_lo[above], np.asarray(marginal.cdf_left(np.where(
            has_lo[above], lo[above], bound)), dtype=np.float64), 0.0)
        room = np.clip(h - bottom, 0.0, None)
        scale = np.minimum(1.0, room / np.maximum(1.0 - h, tiny))
        new = np.asarray(marginal.ppf(np.clip(h - scale * np.clip(u - h, 0.0, None), 0.0, 1.0)),
                         dtype=np.float64)
        new = np.minimum(new, bound)
        out[above] = np.where(has_lo[above], np.maximum(new, lo[above]), new)
    return out, int(below.sum() + above.sum())


def _bound(df: pl.DataFrame, names: Sequence[str], schemas: Mapping[str, ColumnSchema], *,
           lower: bool) -> np.ndarray | None:
    """The tightest of several bound columns per row (NaN where every one is null)."""
    cols = [_values(df, name, schemas) for name in names if name in df.columns]
    if not cols:
        return None
    stacked = np.vstack(cols)
    some = np.isfinite(stacked).any(axis=0)
    best = np.where(np.isfinite(stacked), stacked, -np.inf if lower else np.inf)
    best = best.max(axis=0) if lower else best.min(axis=0)
    return np.asarray(np.where(some, best, np.nan), dtype=np.float64)


def apply_ordering(df: pl.DataFrame, spec: OrderingSpec, schemas: Mapping[str, ColumnSchema],
                   marginal: MarginalModel | None) -> tuple[pl.DataFrame, int]:
    """Enforce one :class:`~ectype.fingerprint.schema.OrderingSpec` on ``df`` (see
    :func:`redraw`). Nothing happens when the target, its marginal or every bound column is
    missing. Returns the frame and the number of rows changed."""
    if marginal is None or spec.target not in df.columns:
        return df, 0
    lower = _bound(df, spec.lower, schemas, lower=True)
    upper = _bound(df, spec.upper, schemas, lower=False)
    if lower is None and upper is None:
        return df, 0
    vals = _values(df, spec.target, schemas)
    new, changed = redraw(vals, lower, upper, marginal, schemas[spec.target],
                          strict=spec.strict)
    if not changed:
        return df, 0
    col = values_to_column(new, schemas[spec.target]).alias(spec.target)
    return df.with_columns(col.cast(df.schema[spec.target], strict=False)), changed


def apply_structure(df: pl.DataFrame, steps: Sequence[TransformSpec | OrderingSpec],
                    schemas: Mapping[str, ColumnSchema],
                    marginals: Mapping[str, MarginalModel] | None = None) -> pl.DataFrame:
    """Run transforms and orderings in the given order (:func:`order_steps`) on decoded
    columns: each transform computes its target (:func:`apply_inverse`) and each ordering
    redraws the rows of its target that break it (:func:`apply_ordering`, from
    ``marginals[target]``)."""
    for step in steps:
        if isinstance(step, TransformSpec):
            df = apply_inverse(df, [step], schemas)
        else:
            df, _ = apply_ordering(df, step, schemas, (marginals or {}).get(step.target))
    return df


@dataclass
class WorkingFrame:
    """The fit-time view of a source table under its transforms (:func:`working_frame`).

    ``frame`` holds the latents with nulls wherever the base or the target is null (marginals
    are fitted on its observed values). ``encoded`` is what the encoder is fitted on: a latent
    whose base is null carries no information (the target is null whatever it is), so those
    rows get a value drawn from the latent's observed values. The latent's missingness
    indicator then means "target missing although its base is present", and the joint model
    reproduces the target's null rate (a missing base makes the target missing by itself).
    ``columns`` are the modeled columns (each ``difference`` target replaced in place by its
    latent, ``identity`` targets removed); ``clamped`` counts the source rows per target that
    violated the ordering and were clamped to ``delta = 0``."""

    frame: pl.DataFrame
    encoded: pl.DataFrame
    columns: list[ColumnSchema]
    clamped: dict[str, int]


def _null(s: pl.Series) -> np.ndarray:
    m = s.is_null()
    if s.dtype.is_float():
        m = m | s.is_nan().fill_null(True)
    return np.asarray(m.to_numpy(), dtype=bool)


def working_frame(df: pl.DataFrame, features: Sequence[ColumnSchema],
                  transforms: Sequence[TransformSpec], policy: DisclosurePolicySpec | str | None,
                  seed: int = 0) -> WorkingFrame:
    """The fit-time working frame of ``df`` (see :class:`WorkingFrame`)."""
    from ectype.rng import stream

    pol = resolve_policy(policy)
    schemas = {c.name: c for c in features}
    by_target = {t.target: t for t in transforms}
    work, clamped = forward(df, transforms, schemas)
    encoded = work
    modeled: list[ColumnSchema] = []
    for c in features:
        t = by_target.get(c.name)
        if t is None:
            modeled.append(c)
            continue
        if t.kind == "copy":
            lat = latent_schema(t, schemas)
            col_ = work.get_column(lat.name)
            nulls = int(col_.null_count())
            modeled.append(lat.model_copy(update={
                "nullable": nulls > 0,
                "null_fraction": float(nulls / max(work.height, 1)),
                "n_unique": int(col_.drop_nulls().n_unique())}))
            continue
        if t.kind != "difference":
            continue
        lat = latent_schema(t)
        vals = _latent_values(work, lat.name)
        obs = vals[np.isfinite(vals)]
        fill = _null(work.get_column(t.inputs[0])) & ~np.isfinite(vals)
        if fill.any() and obs.size:
            rng = stream(seed, "structure", "fill", t.target)
            filled = vals.copy()
            filled[fill] = rng.choice(obs, size=int(fill.sum()), replace=True)
            encoded = encoded.with_columns(
                pl.Series(lat.name, filled, dtype=pl.Float64).fill_nan(None))
        nulls = int(_null(encoded.get_column(lat.name)).sum())
        hi = None
        if obs.size:
            upper = clip_bounds(obs, pol)[1]
            hi = float(upper) if math.isfinite(upper) else None
        modeled.append(lat.model_copy(update={
            "nullable": nulls > 0,
            "null_fraction": float(nulls / max(work.height, 1)),
            "max_value": hi}))
    return WorkingFrame(work, encoded, modeled, clamped)


# ---------------------------------------------------------------------------------------------
# Encoder facade
# ---------------------------------------------------------------------------------------------


class StructuredEncoder:
    """The original-column view of a :class:`~ectype.models.encoding.MixedEncoder` fitted on a
    working frame. ``decode`` returns the source columns (targets recomputed, orderings
    enforced by :func:`redraw`, hidden latents dropped) and ``encode`` accepts them (latents
    derived with :func:`forward`, unclamped), so every consumer of ``Generator.encoder`` keeps
    working with source columns only. ``latent_columns`` are the inner encoder's (they match
    the joint model).

    With ``calendars`` (format 0.4, ADR-0012) ``decode`` then restores the weekly pattern of
    the date columns (:func:`~ectype.profiling.calendar.apply_calendars`). That step draws
    one uniform number per row and calendar from the ``rng`` given to ``decode``. With
    ``intraday`` (ADR-0018) the time of day of timestamp columns is restored next
    (:func:`~ectype.profiling.intraday.apply_intraday`, two uniform numbers per row and spec
    from the same ``rng``); nothing else in decoding is random. ``complete`` runs neither.

    With ``sums`` (format 0.4, ADR-0014) the columns a sum computes are computed last, from
    the final value of their total or parts (:func:`~ectype.profiling.sums.apply_sums`); the
    hidden shares are handled like the latents of a difference (``schemas`` must hold
    theirs).

    With ``coordinates`` (ADR-0017) each pair's place is decoded first, into its two columns
    (:func:`~ectype.profiling.coordinates.apply_coordinates`), before the transforms; that
    step draws two normal numbers per row and pair from the ``rng`` given to ``decode``."""

    def __init__(self, inner: MixedEncoder, transforms: Sequence[TransformSpec],
                 schemas: Mapping[str, ColumnSchema],
                 orderings: Sequence[OrderingSpec] = (),
                 calendars: Sequence[CalendarSpec] = (),
                 sums: Sequence[SumSpec] = (),
                 intraday: Sequence[IntradaySpec] = (),
                 coordinates: Sequence[CoordinateTable] = ()) -> None:
        from ectype.profiling.sums import computed_columns, order_sums

        self.inner = inner
        self.coordinates = list(coordinates)
        self.transforms = order_transforms(transforms)
        self.orderings = list(orderings)
        self.calendars = list(calendars)
        self.intraday = list(intraday)
        self.sums = order_sums(sums)
        #: transforms and orderings in the order they run after decoding
        self.steps = order_steps(self.transforms, self.orderings)
        self.schemas = dict(schemas)
        to_target = {str(t.params["latent"]): t.target for t in self.transforms
                     if has_latent(t)}
        to_target.update({latent: part for spec in self.sums
                          for latent, part in zip(spec.latents, spec.parts)})
        to_target.update({t.spec.latent: t.spec.latitude for t in self.coordinates})
        self.hidden = set(to_target)
        second = {t.spec.latent: t.spec.longitude for t in self.coordinates}
        #: source columns the encoder consumes (each latent replaced by its target, a place by
        #: both halves of its pair)
        self.columns = [x for c in inner.columns
                        for x in ([to_target[c], second[c]] if c in second
                                  else [to_target.get(c, c)])]
        self._derived = [t.target for t in self.transforms if t.kind == "identity"]
        self._derived += [c for c in computed_columns(self.sums) if c not in self.columns]

    @property
    def latent_columns(self) -> list[str]:
        return list(self.inner.latent_columns)

    @property
    def conditional_parents(self) -> dict[str, str]:
        return self.inner.conditional_parents

    @property
    def missing_rates(self) -> dict[str, float]:
        return self.inner.missing_rates

    @property
    def missing_columns(self) -> list[str]:
        return self.inner.missing_columns

    def encode(self, df: pl.DataFrame, rng: np.random.Generator,
               policy: DisclosurePolicySpec | None = None) -> np.ndarray:
        if self.coordinates:
            from ectype.profiling.coordinates import forward as places
            df = places(df, self.coordinates, rng)
        work, _ = forward(df, self.transforms, self.schemas, clamp=False)
        if self.sums:
            from ectype.profiling.sums import sums_forward
            work, _ = sums_forward(work, self.sums, self.schemas)
        return self.inner.encode(work, rng, policy)

    def encode_columns(self, df: pl.DataFrame, names: list[str] | tuple[str, ...],
                       rng: np.random.Generator) -> np.ndarray:
        """The latent scores of the latent columns ``names`` that no structural step
        replaces (the conditioning columns of a panel fill, ADR-0030, which no step takes as
        a target): the inner encoder's :meth:`MixedEncoder.encode_columns`. A hidden latent
        of a step (a difference, a share, a ratio, a place) is refused: it is computed from
        a target that is not given."""
        hidden = sorted(c for c in names if c in self.hidden)
        if hidden:
            raise ValueError(f"latent columns of a structural step cannot be given: {hidden}")
        return self.inner.encode_columns(df, names, rng)

    def complete(self, df: pl.DataFrame) -> pl.DataFrame:
        """Compute the transform targets that ``df`` lacks, enforce the orderings, in step
        order, and compute what the sums compute. Idempotent on a frame that went through it.
        (Calendars are not applied here: they move rows at random, once, in
        :meth:`decode`.)"""
        out = self._places(df, None)
        out = apply_structure(out, self.steps, self.schemas, self.inner.marginals)
        return self._sums(out)

    def _places(self, df: pl.DataFrame, rng: np.random.Generator | None) -> pl.DataFrame:
        if not self.coordinates:
            return df
        from ectype.profiling.coordinates import apply_coordinates
        return apply_coordinates(df, self.coordinates, self.schemas, rng)

    def _sums(self, df: pl.DataFrame) -> pl.DataFrame:
        if not self.sums:
            return df
        from ectype.profiling.sums import apply_sums
        return apply_sums(df, self.sums, self.schemas)

    def decode(self, z: np.ndarray, rng: np.random.Generator | None = None) -> pl.DataFrame:
        out = apply_structure(self._places(self.inner.decode(z, rng), rng), self.steps,
                              self.schemas, self.inner.marginals)
        if self.calendars:
            out = apply_calendars(out, self.calendars, self.schemas, rng)
        if self.intraday:
            from ectype.profiling.intraday import apply_intraday
            # only for columns whose encoding a fit under a minimum above 1 marked inward
            # (ADR-0031: a file written earlier keeps its numbers)
            hard = self.inner.inward_bounds
            out = apply_intraday(out, self.intraday, self.schemas, rng,
                                 keep_day=[c.column for c in self.calendars],
                                 bounds={s.column: hard[s.column]
                                         for s in self.intraday if s.column in hard})
        out = self._sums(out)
        order = [*self.columns, *[c for c in self._derived if c not in self.columns]]
        return out.select(order)


# ---------------------------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------------------------


def target_ks_limit(rows: int) -> float:
    """Largest distance :func:`gap_dependence` may report for a difference to be used:
    ``MAX_TARGET_KS`` plus the sampling noise of the statistic on ``rows`` rows."""
    return float(min(MAX_TARGET_KS + TARGET_KS_NOISE / math.sqrt(max(int(rows), 1)),
                     TARGET_KS_CAP))


def _normal_scores(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Normal scores of the ranks of ``x``, ties broken at random (a randomized PIT)."""
    n = x.size
    rank = np.empty(n, dtype=np.float64)
    rank[np.lexsort((rng.random(n), x))] = np.arange(n)
    return np.asarray(special.ndtri((rank + 0.5) / n), dtype=np.float64)


def _ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / a.size
                               - np.searchsorted(b, grid, side="right") / b.size)))


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return 0.0
    rho = float(stats.spearmanr(x, y).statistic)
    return rho if math.isfinite(rho) else 0.0


def gap_dependence(base: np.ndarray, target: np.ndarray, sign: int = 1, *, clamp: bool = False,
                   rng: np.random.Generator | None = None) -> dict[str, float]:
    """What modeling ``target = base + sign * gap`` would do to the target's distribution.

    A difference transform stores the marginal of the gap and leaves the dependence between
    base and gap to the joint model. When the gap is (nearly) independent of the base that is
    all there is to know, and the target comes out right. When the gap depends strongly on the
    base, e.g. ``target = max(base, c) + lag``, whatever the joint model misses of that
    dependence lands in the target, on the scale of the gap.

    The statistic measures exactly that. The pair ``(base, gap)`` is given the dependence a
    rank correlation can carry (a bivariate Gaussian copula fitted to the normal scores of
    the two, the least any joint model here keeps), gaps are drawn from it for the observed
    bases, and ``target_ks`` is the Kolmogorov-Smirnov distance between the rebuilt targets
    ``base + sign * gap'`` and the real ones. It is 0 when gap and base are independent, stays
    small when the gap is small against the spread of the target however dependent it is, and
    is large exactly when the transform would visibly distort the target. Two rank
    correlations are returned for the record (``gap_spearman`` between base and gap,
    ``target_spearman`` between base and target), with the rows used and the ``limit`` of
    :func:`target_ks_limit`. With ``clamp`` negative gaps count as 0, as they are modeled for
    a confirmed ordering. NaN rows are ignored; at most ``DEPENDENCE_MAX_ROWS`` rows are
    used.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    b = np.asarray(base, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    ok = np.isfinite(b) & np.isfinite(t)
    b, t = b[ok], t[ok]
    if b.size > DEPENDENCE_MAX_ROWS:
        keep = np.sort(rng.choice(b.size, size=DEPENDENCE_MAX_ROWS, replace=False))
        b, t = b[keep], t[keep]
    n = int(b.size)
    gap = float(sign) * (t - b)
    if clamp:
        gap = np.maximum(gap, 0.0)
        t = b + float(sign) * gap
    out = {"rows": float(n), "gap_spearman": 0.0, "target_spearman": 0.0, "target_ks": 0.0,
           "limit": target_ks_limit(n)}
    if n < 3 or np.ptp(gap) == 0 or np.ptp(b) == 0:
        return out                       # a constant gap (or base) leaves nothing to get wrong
    out["gap_spearman"] = _spearman(b, gap)
    out["target_spearman"] = _spearman(b, t)
    zb, zg = _normal_scores(b, rng), _normal_scores(gap, rng)
    rho = float(np.corrcoef(zb, zg)[0, 1])
    rho = float(np.clip(rho, -1.0, 1.0)) if math.isfinite(rho) else 0.0
    resid = math.sqrt(max(1.0 - rho * rho, 0.0))
    ordered = np.sort(gap)
    rebuilt = []
    for _ in range(DEPENDENCE_REPLICATES):
        u = special.ndtr(rho * zb + resid * rng.standard_normal(n))
        rebuilt.append(b + float(sign) * ordered[np.minimum((u * n).astype(np.int64), n - 1)])
    out["target_ks"] = _ks_distance(t, np.concatenate(rebuilt))
    return out


@dataclass
class StructurePlan:
    """What :func:`plan_structure` chose for a source table: the transforms in topological
    order, the orderings enforced without a transform, and the diagnostics."""

    transforms: list[TransformSpec]
    orderings: list[OrderingSpec]
    diagnostics: dict[str, Any]
    #: a note for the target of each ordering modeled with its out-of-order rows: the share of
    #: source rows that break it and that about that share is generated
    notes: dict[str, str] = field(default_factory=dict)


@dataclass
class _Cand:
    kind: str                      # "difference" | "identity"
    source: str                    # "confirmed" | "suggested"
    ref: str                       # constraint or suggestion id
    expression: str
    confirmed: bool
    lo: str = ""                   # ordering lo <= hi
    hi: str = ""
    strict: bool = False
    target: str = ""               # identity target = a op b
    op: str = ""
    a: str = ""
    b: str = ""
    confidence: float | None = None
    spearman: float | None = None
    null_rate: float | None = None
    violation_rate: float | None = None   # share of out-of-order rows (signed candidates)
    signed: bool = False           # model the out-of-order rows instead of guaranteeing lo <= hi
    index: int = 0                 # declaration (or suggestion) order: the final tie-breaker
    #: how the out-of-order rows were judged (``profiling.tolerance``)
    verdict: tolerance.Verdict | None = None

    def record(self) -> dict[str, Any]:
        out: dict[str, Any] = {"expression": self.expression, "source": self.source,
                               "constraint": self.ref}
        if self.violation_rate is not None:
            out["violation_rate"] = self.violation_rate
        if self.verdict is not None and self.verdict.exceptions:
            out["tolerance"] = self.verdict.tier
        if self.confidence is not None:
            out["confidence"] = self.confidence
        if self.spearman is not None:
            out["spearman"] = self.spearman
        if self.null_rate is not None:
            out["null_violation_rate"] = self.null_rate
        return out


class _Planner:
    #: columns never made the target of a transform or of an enforced ordering (they may be
    #: an input): the conditioning columns of a panel fill, given at generation (ADR-0030)
    not_targets: frozenset[str] = frozenset()

    def __init__(self, df: pl.DataFrame, columns: Sequence[ColumnSchema],
                 policy: DisclosurePolicySpec, seed: int = 0) -> None:
        self.df = df
        self.policy = policy
        self.seed = int(seed)
        self.context = tolerance.Context(df, columns, policy)
        self.notes: dict[str, str] = {}
        self.by_name = {c.name: c for c in columns if c.name in df.columns}
        self.n = df.height
        self._values: dict[str, np.ndarray] = {}
        self._dependence: dict[tuple[str, str, int, bool], dict[str, float]] = {}
        self._sorted: dict[str, np.ndarray] = {}
        self.specs: list[TransformSpec] = []
        self.orderings: dict[str, OrderingSpec] = {}  # target -> ordering without a transform
        self.deps: dict[str, set[str]] = {}          # target -> inputs
        self.le: dict[str, set[str]] = {}            # x -> {y: x <= y by construction}
        self.le_soft: dict[str, set[str]] = {}       # ... or but for the out-of-order rows
        self.applied: list[dict[str, Any]] = []
        self.enforced: list[dict[str, Any]] = []
        self.implied: list[dict[str, Any]] = []
        self.skipped: list[dict[str, Any]] = []
        self.not_selected: list[dict[str, Any]] = []
        self.pending: list[tuple[_Cand, list[str]]] = []
        self.planned: dict[str, _Cand] = {}          # difference target -> its candidate

    # -- data ---------------------------------------------------------------------------------
    def values(self, name: str) -> np.ndarray:
        if name not in self._values:
            self._values[name] = np.asarray(
                column_to_values(self.df.get_column(name), self.by_name[name]), dtype=float)
        return self._values[name]

    def spearman(self, a: str, b: str) -> float:
        x, y = self.values(a), self.values(b)
        ok = np.isfinite(x) & np.isfinite(y)
        return _spearman(x[ok], y[ok])

    def dependence(self, base: str, target: str, sign: int, clamp: bool) -> dict[str, float]:
        """:func:`gap_dependence` of ``target = base + sign * gap`` (cached)."""
        from ectype.rng import stream

        key = (base, target, sign, clamp)
        if key not in self._dependence:
            self._dependence[key] = gap_dependence(
                self.values(base), self.values(target), sign, clamp=clamp,
                rng=stream(self.seed, "structure", "dependence", base, target))
        return self._dependence[key]

    def null_violation(self, lo: str, hi: str) -> float:
        """``P(lo > hi)`` for independent draws of the two columns' observed values (how
        often separate models with no dependence would break ``lo <= hi``)."""
        x = self.values(lo)
        x = x[np.isfinite(x)]
        if hi not in self._sorted:
            y = self.values(hi)
            self._sorted[hi] = np.sort(y[np.isfinite(y)])
        y = self._sorted[hi]
        if x.size == 0 or y.size == 0:
            return 0.0
        return float(np.mean(np.searchsorted(y, x, side="left")) / y.size)

    def _share(self, rows: np.ndarray) -> float:
        """The share of the rows ``rows`` marks: under a minimum above 1 the share of their
        stored count (fewer than the minimum are none: they decide nothing; ADR-0031), as
        released otherwise."""
        if count_minimum(self.policy) > 1:
            return stored_count(int(rows.sum()), self.n, self.policy) / self.n
        return float(np.mean(rows))

    def null_mismatch(self, inputs: Sequence[str], target: str) -> float:
        """Share of rows with a null input but a present target."""
        if self.n == 0:
            return 0.0
        tnull = ~np.isfinite(self.values(target))
        inull = np.zeros(self.n, dtype=bool)
        for name in inputs:
            inull |= ~np.isfinite(self.values(name))
        return self._share(inull & ~tnull)

    def target_only_nulls(self, inputs: Sequence[str], target: str) -> float:
        """Share of rows with every input present but a null target."""
        if self.n == 0:
            return 0.0
        present = np.ones(self.n, dtype=bool)
        for name in inputs:
            present &= np.isfinite(self.values(name))
        return self._share(present & ~np.isfinite(self.values(target)))

    def c(self, x: float) -> float:
        return coarsen(float(x), self.policy)

    # -- graph --------------------------------------------------------------------------------
    def depends_on(self, x: str, y: str) -> bool:
        """Whether ``x`` is (transitively) computed from ``y``."""
        stack, seen = [x], set()
        while stack:
            node = stack.pop()
            for dep in self.deps.get(node, ()):
                if dep == y:
                    return True
                if dep not in seen:
                    seen.add(dep)
                    stack.append(dep)
        return False

    def ordered(self, lo: str, hi: str, *, soft: bool = False) -> list[str] | None:
        """A chain ``lo <= ... <= hi`` guaranteed by what is planned, if any. With ``soft``
        the chain may also use signed differences, which hold but for the out-of-order rows
        they model."""
        graph = self.le_soft if soft else self.le
        prev: dict[str, str] = {}
        stack = [lo]
        while stack:
            node = stack.pop()
            for nxt in sorted(graph.get(node, ())):
                if nxt in prev or nxt == lo:
                    continue
                prev[nxt] = node
                if nxt == hi:
                    path = [hi]
                    while path[-1] != lo:
                        path.append(prev[path[-1]])
                    return path[::-1]
                stack.append(nxt)
        return None

    def skip(self, cand: _Cand, reason: str) -> None:
        self.skipped.append({**cand.record(), "kind": cand.kind, "reason": reason})

    # -- planning -----------------------------------------------------------------------------
    def plan_identity(self, cand: _Cand) -> None:
        names = [cand.target, cand.a, cand.b]
        for name in names:
            why = _eligible(self.by_name.get(name))
            if why is None and _unit(self.by_name[name]) != "num":
                why = "not numeric"
            if why is not None:
                return self.skip(cand, f"column {name!r} cannot take part ({why})")
        if any(t.target == cand.target for t in self.specs):
            return self.skip(cand, f"{cand.target!r} is already the target of a transform")
        if cand.target in self.not_targets:
            return self.skip(cand, f"{cand.target!r} is an input of the fit, never computed")
        if any(self.depends_on(x, cand.target) for x in (cand.a, cand.b)):
            return self.skip(cand, "would create a cycle")
        mismatch = self.null_mismatch([cand.a, cand.b], cand.target)
        if mismatch > MAX_NULL_MISMATCH:
            return self.skip(cand, f"incompatible nulls: "
                                   f"{stored_rate(mismatch, self.n, self.policy):.2%} of rows "
                                   f"have a null input but a present {cand.target!r}")
        own = self.target_only_nulls([cand.a, cand.b], cand.target)
        if own > MAX_NULL_MISMATCH:
            return self.skip(cand, f"incompatible nulls: {cand.target!r} is null in "
                                   f"{stored_rate(own, self.n, self.policy):.2%} "
                                   f"of the rows where every input is present")
        dec = _decimals(self.by_name[cand.target])
        params: dict[str, Any] = {"op": cand.op, "decimals": dec, "source": cand.source,
                                  "constraint": cand.ref}
        self.specs.append(TransformSpec(kind="identity", target=cand.target,
                                        inputs=[cand.a, cand.b], params=params))
        self.deps[cand.target] = {cand.a, cand.b}
        rec = {**cand.record(), "kind": "identity", "target": cand.target,
               "inputs": [cand.a, cand.b],
               "reason": f"{'confirmed' if cand.confirmed else 'suggested'} identity "
                         f"{cand.target} = {cand.a} {cand.op} {cand.b}: {cand.target!r} is "
                         f"derived (rounded to {dec if dec is not None else 'full'} decimals),"
                         f" not modeled"}
        if mismatch:
            rec["null_mismatch_rate"] = self.c(mismatch)
        self.applied.append(rec)

    def plan_ordering(self, cand: _Cand) -> None:
        lo, hi = cand.lo, cand.hi
        for name in (lo, hi):
            why = _eligible(self.by_name.get(name))
            if why is not None:
                return self.skip(cand, f"column {name!r} cannot take part ({why})")
        ulo, uhi = _unit(self.by_name[lo]), _unit(self.by_name[hi])
        if ulo != uhi:
            return self.skip(cand, f"incompatible value domains ({ulo} vs {uhi})")
        if self._implied(cand):
            return None
        reasons: list[str] = []
        taken: list[tuple[str, str, int]] = []
        for target, base, sign in ((hi, lo, 1), (lo, hi, -1)):
            if target in self.not_targets:
                reasons.append(f"{target!r} is an input of the fit, never computed")
                continue
            if any(t.target == target for t in self.specs):
                reasons.append(f"{target!r} is already the target of a transform")
                taken.append((target, base, sign))
                continue
            if self.depends_on(base, target):
                reasons.append(f"{target} = {base} {'+' if sign > 0 else '-'} delta would "
                               f"create a cycle")
                continue
            fit = self._fits(cand, target, base, sign)
            if isinstance(fit, str):
                reasons.append(fit)
                continue
            self._add_difference(cand, target, base, sign, ulo or "num", *fit)
            return None
        # no direction is free and fits: one may fit once the difference in its way is turned
        for target, base, sign in taken:
            if self._turn(cand, target, base, sign, ulo or "num"):
                return None
        if cand.signed:
            # not an ordering the data keeps on every row: nothing to enforce without a model
            self.not_selected.append({**cand.record(), "kind": "difference",
                                      "reason": "; ".join(reasons)})
            return None
        self.pending.append((cand, reasons))
        return None

    def _fits(self, cand: _Cand, target: str, base: str, sign: int
              ) -> tuple[float, Mapping[str, float]] | str:
        """Whether ``target = base + sign * delta`` can stand for ``cand``: the null patterns
        allow it, it does not distort the target (:func:`gap_dependence`), and the gap is not
        most of the target (:data:`MAX_GAP_SHARE`). The null mismatch rate and the dependence
        record, or the reason it is refused."""
        if not cand.confirmed and _unit(self.by_name[target]) == "num":
            t, b = self.values(target), self.values(base)
            ok = np.isfinite(t) & np.isfinite(b) & (t != 0)
            if ok.sum() >= 30:
                share = float(np.median(np.abs(t[ok] - b[ok]) / np.abs(t[ok])))
                if share > MAX_GAP_SHARE:
                    return (f"{target} = {base} {'+' if sign > 0 else '-'} delta would put most "
                            f"of {target!r} in the gap (the gap is {self.c(share):.3g} of "
                            f"{target!r} on the median row): the ordering holds by size, and "
                            f"{target!r} keeps its own model")
        mismatch = self.null_mismatch([base], target)
        if mismatch > MAX_NULL_MISMATCH:
            return (f"incompatible nulls: {stored_rate(mismatch, self.n, self.policy):.2%} of "
                    f"rows have a null {base!r} but a present {target!r}")
        dep = self.dependence(base, target, sign, cand.confirmed)
        if dep["target_ks"] > dep["limit"]:
            return (f"{target} = {base} {'+' if sign > 0 else '-'} delta would distort "
                    f"{target!r}: the gap depends on {base!r} (Spearman "
                    f"{dep['gap_spearman']:+.2f}, against {dep['target_spearman']:+.2f} for "
                    f"{target!r} itself), and rebuilt from gaps with that rank dependence "
                    f"{target!r} is at KS distance {dep['target_ks']:.3g} from the source "
                    f"(limit {dep['limit']:.3g})")
        return mismatch, dep

    def _turn(self, cand: _Cand, target: str, base: str, sign: int, unit: str) -> bool:
        """``target = base + sign * delta`` is refused only because ``target`` is already
        computed, as ``target = root +/- delta``. Turn that difference around
        (``root = target -/+ delta``), which frees ``target`` for ``cand``, when both
        differences fit that way and ``root`` is not computed itself.

        Without this a chain is rooted wherever its first ordering was planned. For
        ``applied <= issue <= expires``, ``issue = applied + gap`` comes first; when
        ``expires = issue + gap`` would distort ``expires`` (expiry dates that follow a
        calendar of their own) nothing ties ``issue`` to ``expires`` any more, and the longer
        ordering ``applied <= expires`` then makes ``applied`` or ``expires`` a function of the
        other: the two gaps are modeled apart and ``issue <= expires`` breaks in the output.
        Rooted at ``expires`` (``issue = expires - gap``, ``applied = issue - gap``) every
        ordering of the chain is modeled."""
        old = next((t for t in self.specs if t.target == target), None)
        first = self.planned.get(target)
        if old is None or old.kind != "difference" or first is None:
            return False
        root, old_sign = old.inputs[0], int(old.params["sign"])  # type: ignore[call-overload]
        if (root == base or root in self.not_targets or any(t.target == root for t in self.specs)
                or self.depends_on(base, target) or self.depends_on(base, root)):
            return False
        new_fit = self._fits(cand, target, base, sign)
        old_fit = self._fits(first, root, target, -old_sign)
        if isinstance(new_fit, str) or isinstance(old_fit, str):
            return False
        self.specs = [t for t in self.specs if t.target != target]
        self.applied = [r for r in self.applied if r.get("target") != target]
        del self.deps[target]
        self._add_difference(first, root, target, -old_sign, str(old.params["unit"]), *old_fit,
                             note=f"turned around, so that {target!r} can be computed from "
                                  f"{base!r}")
        self._add_difference(cand, target, base, sign, unit, *new_fit)
        return True

    def _implied(self, cand: _Cand) -> bool:
        """Record ``cand`` as implied when what is planned already gives its ordering."""
        chain = self.ordered(cand.lo, cand.hi)
        if chain is not None:
            self.implied.append({**cand.record(), "kind": "difference",
                                 "reason": "holds by construction through "
                                           + " <= ".join(chain)})
            return True
        if cand.signed:
            chain = self.ordered(cand.lo, cand.hi, soft=True)
            if chain is not None:
                self.implied.append({**cand.record(), "kind": "difference",
                                     "reason": "modeled, with its out-of-order rows, through "
                                               + " <= ".join(chain)})
                return True
        return False

    def plan_enforcement(self, cand: _Cand, reasons: list[str]) -> None:
        """An ordering that holds (confirmed, or on every source row) but got no transform:
        enforce it at generation by a truncated redraw of one side from its own marginal."""
        if self._implied(cand):
            return None
        lo, hi = cand.lo, cand.hi
        why = list(reasons)
        computed = {t.target for t in self.specs}
        for target, bound, side in ((hi, lo, "lower"), (lo, hi, "upper")):
            if target in computed:
                continue                  # no marginal of its own to redraw from
            if target in self.not_targets:
                why.append(f"{target!r} is an input of the fit, never redrawn")
                continue
            if self.depends_on(bound, target):
                why.append(f"redrawing {target!r} against {bound!r} would create a cycle")
                continue
            old = self.orderings.get(target)
            spec = old if old is not None else OrderingSpec(
                target=target, strict=cand.strict, source=cand.source)
            names = [*getattr(spec, side), bound]
            update: dict[str, Any] = {
                side: names, "strict": spec.strict and cand.strict,
                "constraints": [*spec.constraints, *([cand.ref] if cand.ref else [])]}
            if cand.confirmed:
                update["source"] = cand.source
            self.orderings[target] = spec.model_copy(update=update)
            self.deps.setdefault(target, set()).add(bound)
            for graph in (self.le, self.le_soft):
                graph.setdefault(lo, set()).add(hi)
            rel = ">=" if side == "lower" else "<="
            self.enforced.append({
                **cand.record(), "kind": "ordering", "target": target, side: [bound],
                "method": "reflect",
                "reason": f"{'confirmed' if cand.confirmed else 'suggested'} ordering "
                          f"{lo} {'<' if cand.strict else '<='} {hi}: {target!r} keeps its own "
                          f"marginal, and a generated row that breaks {target} {rel} {bound} "
                          f"gets a new {target!r} from that marginal truncated at {bound!r}",
                "no_transform": "; ".join(reasons)})
            return None
        return self.skip(cand, "; ".join(why) or "both columns are computed by a transform")

    def _add_difference(self, cand: _Cand, target: str, base: str, sign: int, unit: str,
                        mismatch: float, dep: Mapping[str, float], note: str = "") -> None:
        tcol, bcol = self.by_name[target], self.by_name[base]
        dec: int | None
        if unit == "d" or (unit == "num" and tcol.integer_valued and bcol.integer_valued):
            ltype, dec = LogicalType.DISCRETE.value, 0
        else:
            ltype = LogicalType.CONTINUOUS.value
            dt, db = _decimals(tcol), _decimals(bcol)
            dec = None if unit == "us" or dt is None or db is None else max(dt, db)
        latent = delta_name(target)
        params: dict[str, Any] = {"latent": latent, "sign": sign, "strict": cand.strict,
                                  "unit": unit, "latent_type": ltype, "decimals": dec,
                                  "source": cand.source, "constraint": cand.ref}
        if cand.signed:
            params["signed"] = True
        self.specs.append(TransformSpec(kind="difference", target=target, inputs=[base],
                                        params=params))
        self.deps[target] = {base}
        self.planned[target] = cand
        lo, hi = (base, target) if sign > 0 else (target, base)
        for graph in ((self.le_soft,) if cand.signed else (self.le, self.le_soft)):
            graph.setdefault(lo, set()).add(hi)
        op = "+" if sign > 0 else "-"
        if cand.signed:
            reason = (f"ordering {cand.lo} <= {cand.hi} with "
                      f"{cand.violation_rate or 0.0:.3g} of the rows out of order: {target} = "
                      f"{base} {op} {latent}, with the signed {latent} modeled in place of "
                      f"{target!r} (the out-of-order rows are part of the model, not repaired)")
        else:
            reason = (f"{'confirmed' if cand.confirmed else 'suggested'} ordering "
                      f"{cand.lo} {'<' if cand.strict else '<='} {cand.hi}: {target} = "
                      f"{base} {op} {latent} with {latent} >= 0 modeled in place of "
                      f"{target!r}")
        if note:
            reason += f" ({note})"
        if cand.signed and cand.verdict is not None:
            self.notes[target] = (
                f"modeled as {base} {op} a signed gap (detected ordering {cand.lo} <= "
                f"{cand.hi}); " + tolerance.note(cand.verdict, self.policy,
                                                 breaks="are out of order", reproduced=True))
        rec = {**cand.record(), "kind": "difference", "target": target, "inputs": [base],
               "latent": latent, "reason": reason,
               "gap_spearman": self.c(dep["gap_spearman"]),
               "target_spearman": self.c(dep["target_spearman"]),
               "target_ks": self.c(dep["target_ks"])}
        if mismatch:
            rec["null_mismatch_rate"] = self.c(mismatch)
        self.applied.append(rec)


def _confirmed_candidates(constraints: Sequence[ConstraintSpec]) -> list[_Cand]:
    out: list[_Cand] = []
    for spec in constraints:
        if spec.severity != Severity.HARD or spec.enforcement == Enforcement.NONE:
            continue
        try:
            node = parse(spec.expression)
        except Exception:  # noqa: BLE001 - invalid expressions are reported by the profiler
            continue
        ident = identity_form(node)
        if ident is not None:
            c, op, a, b = ident
            out.append(_Cand("identity", "confirmed", spec.id, spec.expression, True,
                             target=c, op=op, a=a, b=b))
            continue
        order = ordering_form(node)
        if order is not None:
            lo, hi, strict = order
            out.append(_Cand("difference", "confirmed", spec.id, spec.expression, True,
                             lo=lo, hi=hi, strict=strict))
    return out


def _suggested_candidates(planner: _Planner, suggestions: Sequence[SuggestedConstraint],
                          ) -> tuple[list[_Cand], list[dict[str, Any]]]:
    """Suggestions that meet the auto-mode criteria, the orderings with a few out-of-order
    rows found by :func:`_scan_orderings`, and a record of the orderings and identities
    between modelable columns that did not qualify (``not_selected``)."""
    out: list[_Cand] = []
    passed_over: list[dict[str, Any]] = []
    soft: dict[tuple[str, str], SuggestedConstraint] = {}
    for s in suggestions:
        if s.family not in ("ordering", "identity"):
            continue
        try:
            node = parse(s.expression)
        except Exception:  # noqa: BLE001 - suggestions always parse; be defensive anyway
            continue
        ident = identity_form(node) if s.family == "identity" else None
        order = ordering_form(node) if s.family == "ordering" else None
        if ident is not None:
            names = [ident[0], ident[2], ident[3]]
        elif order is not None:
            names = [order[0], order[1]]
        else:
            continue
        if any(_eligible(planner.by_name.get(x)) is not None for x in names):
            continue                       # e.g. a user-derived column: nothing to model
        conf = float(s.confidence)
        rec = {"expression": s.expression, "source": "suggested", "constraint": s.id,
               "kind": "identity" if ident is not None else "difference",
               "confidence": planner.c(conf)}
        if order is not None and s.violations > 0:
            soft.setdefault((order[0], order[1]), s)      # the scan below measures the pair
            continue
        if s.violations > 0 or conf < AUTO_MIN_CONFIDENCE:
            passed_over.append({**rec, "reason": f"auto mode needs 0 violations and confidence"
                                                 f" >= {AUTO_MIN_CONFIDENCE} (got "
                                                 f"{s.violations} violations, confidence "
                                                 f"{conf:.3g})"})
            continue
        if ident is not None:
            c, op, a, b = ident
            out.append(_Cand("identity", "suggested", s.id, s.expression, False, target=c,
                             op=op, a=a, b=b, confidence=planner.c(conf)))
            continue
        assert order is not None
        lo, hi, strict = order
        rho = planner.spearman(lo, hi)
        if abs(rho) < AUTO_MIN_SPEARMAN:
            passed_over.append({**rec, "spearman": planner.c(rho),
                                "reason": f"|Spearman| {abs(rho):.3g} < {AUTO_MIN_SPEARMAN}: "
                                          f"the ordering may be a coincidence of the "
                                          f"marginals"})
            continue
        p0 = planner.null_violation(lo, hi)
        if p0 < AUTO_MIN_NULL_VIOLATION:
            passed_over.append({**rec, "spearman": planner.c(rho),
                                "null_violation_rate": planner.c(p0),
                                "reason": f"the columns barely overlap: independent draws give "
                                          f"{lo} > {hi} in {p0:.3g} of pairs (< "
                                          f"{AUTO_MIN_NULL_VIOLATION}), so separate models "
                                          f"rarely break the ordering"})
            continue
        out.append(_Cand("difference", "suggested", s.id, s.expression, False, lo=lo, hi=hi,
                         strict=strict, confidence=planner.c(conf), spearman=planner.c(rho),
                         null_rate=planner.c(p0)))
    screened = max([int(s.candidates_screened) for s in suggestions], default=1)
    found, more = _scan_orderings(planner, soft, {(c.lo, c.hi) for c in out}, screened)
    for pair, s in soft.items():
        if not any((c.lo, c.hi) == pair for c in found) and \
                not any(r.get("constraint") == s.id for r in more):
            more.append({"expression": s.expression, "source": "suggested", "constraint": s.id,
                         "kind": "difference", "confidence": planner.c(float(s.confidence)),
                         "reason": f"auto mode needs 0 violations and confidence >= "
                                   f"{AUTO_MIN_CONFIDENCE}, or at most {AUTO_MAX_VIOLATION:.1%} "
                                   f"of the rows out of order ({tolerance.DIRTY:.0%} when "
                                   f"they are isolated; got {s.violations} violations "
                                   f"on {s.support} rows)"})
    return out + found, passed_over + more


def _where(planner: _Planner, broken: np.ndarray, both: np.ndarray, lo: str, hi: str,
           x: np.ndarray, y: np.ndarray) -> Callable[[], tolerance.Isolation]:
    """The test of where the out-of-order rows of ``lo <= hi`` are, for ``tolerance.judge``:
    scattered, or gathered in a stretch of either column or a category of another one."""
    def test() -> tolerance.Isolation:
        return planner.context.scattered(broken, [lo, hi], scope=both, ranges={lo: x, hi: y})
    return test


def _orderable(planner: _Planner, pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """The pairs of ``pairs``, in their order, that a row sample of :data:`SCAN_SAMPLE_ROWS`
    does not rule out as an ordering in either direction: out of order on at most twice the
    share the shared rule of ``profiling.tolerance`` allows, plus two rows. One vectorised
    look at every pair, so that on a wide table :func:`_scan_orderings` spends its
    :data:`MAX_SCAN_PAIRS` on pairs that may hold."""
    from ectype.rng import stream

    n = planner.df.height
    if n == 0:
        return []
    rng = stream(planner.seed, "structure", "scan-sample")
    idx = np.sort(rng.choice(n, size=min(n, SCAN_SAMPLE_ROWS), replace=False))
    names = sorted({x for p in pairs for x in p})
    pos = {c: i for i, c in enumerate(names)}
    X = np.column_stack([planner.values(c)[idx] for c in names])
    ok = np.isfinite(X)
    allow = 2.0 * tolerance.DIRTY * len(idx) + 2
    keep = np.zeros(len(pairs), dtype=bool)
    by_first: dict[str, list[int]] = {}
    for t, (a, _) in enumerate(pairs):
        by_first.setdefault(a, []).append(t)
    for a, ts in by_first.items():
        js = np.array([pos[pairs[t][1]] for t in ts], dtype=np.int64)
        both = ok[:, [pos[a]]] & ok[:, js]
        with np.errstate(invalid="ignore"):
            gt = ((X[:, [pos[a]]] > X[:, js]) & both).sum(axis=0)
            lt = ((X[:, [pos[a]]] < X[:, js]) & both).sum(axis=0)
        keep[np.asarray(ts)] = (gt <= allow) | (lt <= allow)
    return [p for p, k in zip(pairs, keep) if k]


def _scan_orderings(planner: _Planner, soft: Mapping[tuple[str, str], SuggestedConstraint],
                    taken: set[tuple[str, str]], screened: int
                    ) -> tuple[list[_Cand], list[dict[str, Any]]]:
    """Orderings ``lo <= hi`` between modelable columns that hold on all but a few rows of
    those where both are present: more than none, and few by the shared rule of
    ``profiling.tolerance`` (at most ``AUTO_MAX_VIOLATION`` of them anywhere, or up to
    ``tolerance.DIRTY`` when the out-of-order rows are isolated).

    Such a pair is a candidate for a *signed* difference when the same evidence as for a
    suggestion is there: the chance of so few out-of-order rows if the columns were unrelated
    (independent draws of their values; Bonferroni over the candidates screened) is below
    ``1 - AUTO_MIN_CONFIDENCE``, ``|Spearman| >= AUTO_MIN_SPEARMAN``, and the columns
    overlap (``AUTO_MIN_NULL_VIOLATION``). ``soft`` maps a pair to its suggestion, when the
    profiler made one with violations (it only does for at most 0.1% of them); ``taken`` are
    pairs that are candidates already. A suggested pair without a single out-of-order row is
    the strict ordering ``lo < hi`` with a few ties: ``lo <= hi`` holds on every row, and it
    is a candidate like any other suggestion that does (not signed). Returns the candidates
    and the pairs passed over, with reasons (a pair without that evidence is only recorded
    when the profiler suggested it)."""
    from ectype.fingerprint.expressions import unparse

    names = [n for n, c in planner.by_name.items() if _eligible(c) is None]
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
             if _unit(planner.by_name[a]) == _unit(planner.by_name[b])]
    if len(pairs) > MAX_SCAN_PAIRS:
        # a wide table: the pairs whose ordering could hold, not the first ones in column order
        pairs = _orderable(planner, pairs)
    pairs = pairs[:MAX_SCAN_PAIRS]
    m = max(int(screened), 2 * len(pairs), 1)
    minimum = count_minimum(planner.policy)
    out: list[_Cand] = []
    passed_over: list[dict[str, Any]] = []
    for a, b in pairs:
        x, y = planner.values(a), planner.values(b)
        ok = np.isfinite(x) & np.isfinite(y)
        n = int(ok.sum())
        allowed = tolerance.dirty_limit(n)     # the most any tier of the rule allows
        for lo, hi, v in ((a, b, int(np.sum(x[ok] > y[ok]))), (b, a, int(np.sum(y[ok] > x[ok])))):
            # fewer out-of-order rows than the minimum are none (ADR-0031, third form): the
            # scan records of such a pair what it records of one no row breaks
            v = v if v >= minimum else 0
            s = soft.get((lo, hi))
            if v > allowed or (lo, hi) in taken or (v == 0 and s is None) or n < 3:
                continue
            expr = unparse(Binary("<=", Column(lo), Column(hi)))
            p0 = planner.null_violation(lo, hi)
            log_p = float(stats.binom.logcdf(v, n, min(max(p0, 1e-300), 1.0)))
            conf = max(float(-math.expm1(min(0.0, math.log(m) + log_p))), 0.0)
            if conf < AUTO_MIN_CONFIDENCE and s is None:
                continue                  # unrelated columns that happen to overlap a little
            rho = planner.spearman(lo, hi)
            rec = {"expression": expr, "source": "suggested" if s is not None else "detected",
                   "constraint": s.id if s is not None else "", "kind": "difference",
                   "confidence": planner.c(conf), "spearman": planner.c(rho),
                   "null_violation_rate": planner.c(p0)}
            if v:
                rec["violation_rate"] = planner.c(v / n)
            if conf < AUTO_MIN_CONFIDENCE:
                why = (f"confidence {conf:.3g} < {AUTO_MIN_CONFIDENCE} that so few "
                       f"out-of-order rows are not a coincidence")
            elif abs(rho) < AUTO_MIN_SPEARMAN:
                why = (f"|Spearman| {abs(rho):.3g} < {AUTO_MIN_SPEARMAN}: the ordering may be "
                       f"a coincidence of the marginals")
            elif p0 < AUTO_MIN_NULL_VIOLATION:
                why = (f"the columns barely overlap: independent draws give {lo} > {hi} in "
                       f"{p0:.3g} of pairs (< {AUTO_MIN_NULL_VIOLATION}), so separate models "
                       f"rarely break the ordering")
            else:
                # the evidence is there: are the out-of-order rows few enough, and where?
                vx, vy = (x, y) if lo == a else (y, x)
                broken = ok & (vx > vy)
                verdict = tolerance.judge(v, n, _where(planner, broken, ok, lo, hi, vx, vy))
                if verdict.holds:
                    out.append(_Cand("difference", str(rec["source"]), str(rec["constraint"]),
                                     expr, False, lo=lo, hi=hi, strict=False,
                                     confidence=planner.c(conf), spearman=planner.c(rho),
                                     null_rate=planner.c(p0),
                                     violation_rate=(planner.c(verdict.exceptions / n)
                                                     if verdict.exceptions else None),
                                     signed=verdict.exceptions > 0, verdict=verdict))
                    continue
                why = verdict.reason("are out of order", planner.policy)
                rec.update({k: val for k, val in verdict.record(planner.policy).items()
                            if k != "exception_rate"})
            passed_over.append({**rec, "reason": why})
    return out, passed_over


def _spans(edges: Sequence[tuple[str, str]]) -> dict[tuple[str, str], int]:
    """Length of the longest path ``lo -> ... -> hi`` for every edge of a DAG (edges in a
    cycle get 0)."""
    succ: dict[str, set[str]] = {}
    for lo, hi in edges:
        succ.setdefault(lo, set()).add(hi)

    def reach(src: str, dst: str) -> bool:
        stack, seen = [src], {src}
        while stack:
            node = stack.pop()
            for nxt in succ.get(node, ()):
                if nxt == dst:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    cyclic = {e for e in edges if reach(e[1], e[0])}
    dag = {lo: {hi for hi in his if (lo, hi) not in cyclic} for lo, his in succ.items()}
    memo: dict[tuple[str, str], int] = {}

    def longest(src: str, dst: str) -> int:
        """Longest path length src -> dst in the DAG (-1 if unreachable)."""
        key = (src, dst)
        if key not in memo:
            best = -1
            for nxt in dag.get(src, ()):
                if nxt == dst:
                    best = max(best, 1)
                else:
                    sub = longest(nxt, dst)
                    if sub >= 0:
                        best = max(best, sub + 1)
            memo[key] = best
        return memo[key]

    return {e: (0 if e in cyclic else max(longest(*e), 1)) for e in edges}


def plan_structure(df: pl.DataFrame, columns: Sequence[ColumnSchema],
                   policy: DisclosurePolicySpec | str | None,
                   confirmed_constraints: Sequence[ConstraintSpec],
                   suggestions: Sequence[SuggestedConstraint] | None,
                   mode: str = "auto", seed: int = 0, *,
                   not_targets: Sequence[str] = ()) -> StructurePlan:
    """Choose how the structural relationships of a source table are modeled (see the module
    docstring): the transforms in topological order, the orderings enforced without a
    transform, and a JSON-safe record of what was applied, enforced, what holds by
    construction through other transforms (``implied``), and what was skipped or not selected
    and why. ``suggestions=None`` (no screening was done) leaves auto mode with the confirmed
    constraints only. ``seed`` keys the random numbers of :func:`gap_dependence`.
    ``not_targets`` names columns that may be the input of a transform or the bound of an
    ordering but are never computed or redrawn (the conditioning columns of a panel fill).
    """
    if mode not in MODES:
        raise ValueError(f"structure must be one of {list(MODES)}, got {mode!r}")
    pol = resolve_policy(policy)
    diag: dict[str, Any] = {"mode": mode, "applied": [], "enforced": [], "implied": [],
                            "skipped": []}
    if mode == "off":
        return StructurePlan([], [], diag)
    planner = _Planner(df, columns, pol, seed)
    if not_targets:
        planner.not_targets = frozenset(not_targets)
    cands = _confirmed_candidates(confirmed_constraints)
    if mode == "auto":
        sugg, passed_over = (_suggested_candidates(planner, suggestions)
                             if suggestions is not None else ([], []))
        planner.not_selected = passed_over
        cands += sugg
    for i, cand in enumerate(cands):
        cand.index = i
    if cands:
        diag["thresholds"] = {"min_confidence": AUTO_MIN_CONFIDENCE,
                              "min_abs_spearman": AUTO_MIN_SPEARMAN,
                              "min_null_violation_rate": AUTO_MIN_NULL_VIOLATION,
                              "max_null_mismatch": MAX_NULL_MISMATCH,
                              "max_violation_rate": AUTO_MAX_VIOLATION,
                              "max_dirty_rate": tolerance.DIRTY,
                              "dense_rate": tolerance.DENSE_RATE,
                              "systematic_share": tolerance.SYSTEMATIC_SHARE,
                              "max_target_ks": MAX_TARGET_KS}

    # identities first (exact formulas), confirmed before suggested
    idents = [c for c in cands if c.kind == "identity"]
    seen_ident: set[tuple[str, str, frozenset[str]]] = set()
    for cand in sorted(idents, key=lambda c: (not c.confirmed, -(c.confidence or 1.0),
                                              c.index)):
        ikey = (cand.target, cand.op, frozenset((cand.a, cand.b)))
        if ikey in seen_ident:
            continue
        seen_ident.add(ikey)
        planner.plan_identity(cand)

    # orderings: one candidate per pair (confirmed wins), shortest span first; among equals
    # an ordering that holds before one that is modeled with its out-of-order rows
    by_pair: dict[tuple[str, str], _Cand] = {}
    for cand in (c for c in cands if c.kind == "difference"):
        key = (cand.lo, cand.hi)
        old = by_pair.get(key)
        if old is None or (cand.confirmed and not old.confirmed):
            by_pair[key] = cand
    spans = _spans(list(by_pair))
    order = sorted(by_pair.values(), key=lambda c: (
        spans[(c.lo, c.hi)] == 0, spans[(c.lo, c.hi)], not c.confirmed, c.signed,
        -abs(c.spearman if c.spearman is not None else 1.0), c.index))
    for cand in order:
        if spans[(cand.lo, cand.hi)] == 0:
            planner.skip(cand, "cyclic orderings: the columns are equal on every row or the "
                               "orderings contradict each other")
            continue
        planner.plan_ordering(cand)
    # an ordering that holds but got no transform is enforced by redrawing one of its sides;
    # only now, so that a column is never both redrawn and computed
    for cand, reasons in planner.pending:
        planner.plan_enforcement(cand, reasons)

    transforms = order_transforms(planner.specs)
    orderings = list(planner.orderings.values())
    order_steps(transforms, orderings)                  # raises on a cycle (a planner bug)
    diag["applied"] = planner.applied
    diag["enforced"] = planner.enforced
    diag["implied"] = planner.implied
    diag["skipped"] = planner.skipped
    if mode == "auto":
        diag["not_selected"] = planner.not_selected
    kept = {t.target for t in transforms}
    return StructurePlan(transforms, orderings, diag,
                         {k: v for k, v in planner.notes.items() if k in kept})


def plan_transforms(df: pl.DataFrame, columns: Sequence[ColumnSchema],
                    policy: DisclosurePolicySpec | str | None,
                    confirmed_constraints: Sequence[ConstraintSpec],
                    suggestions: Sequence[SuggestedConstraint] | None,
                    mode: str = "auto", seed: int = 0
                    ) -> tuple[list[TransformSpec], dict[str, Any]]:
    """``(transforms, diagnostics)`` of :func:`plan_structure`, for callers that only need the
    transforms. The orderings enforced without a transform are listed in
    ``diagnostics["enforced"]``; use :func:`plan_structure` to get their specs."""
    plan = plan_structure(df, columns, policy, confirmed_constraints, suggestions, mode, seed)
    return plan.transforms, plan.diagnostics
