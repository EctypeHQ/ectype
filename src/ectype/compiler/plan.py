"""Compile a fingerprint into a deterministic generation plan (§5.1).

``compile_plan(fp)``:

1. validates that every model kind in the manifest is registered (marginals, joint, encodings,
   missingness, identifiers);
2. topologically sorts derived columns by the columns their expressions reference and fails
   with :class:`ConstraintError` on a cycle;
3. type-checks every derived expression and hard constraint (``expressions.check``) and
   compiles it to a native Polars expression;
4. classifies constraints by the enforcement the generator will actually use;
5. records the output column order (``model.column_order``; derived columns stay where the
   source had them, derived columns unknown to the source are appended);
6. validates the structural transforms (``model.transforms``, format 0.3, ADR-0005) and orders
   them topologically. A ``difference`` target is modeled through its hidden latent
   (``params["latent"]``, an encoded feature that never appears in the output); an
   ``identity`` target is derived. Both are produced columns that derived expressions and
   constraints may reference; the latents are not. A transform this engine does not fully
   understand (unknown kind or parameter) is a :class:`FingerprintError`;
7. validates the orderings enforced without a transform (``model.orderings``, format 0.4,
   ADR-0009) and merges them with the transforms into the steps that run after decoding
   (``Plan.steps``): the target of an ordering is a modeled feature that keeps its marginal,
   and rows that break the ordering get a new value from that marginal truncated at the
   bound. An ordering with a method this engine does not know is a :class:`FingerprintError`;
8. validates the calendars (``model.calendars``, format 0.4, ADR-0012): the weekly pattern of
   date columns, restored on the decoded rows after the transforms and orderings
   (``Plan.calendars``, in the order they run). A calendar with a method or period this
   engine does not know is a :class:`FingerprintError`. The time-of-day specs
   (``model.intraday``, ADR-0018) are validated the same way and run right after the
   calendars (``Plan.intraday``);
9. validates the entity groups (``model.entities``, format 0.4, ADR-0013) and loads their
   tables (``Plan.entities``, in the order they run): the key and the attributes are decoded
   columns, and after decoding (and after the calendars) an attribute of a row is replaced by
   the entry of its key. A group with a method this engine does not know is a
   :class:`FingerprintError`;
10. validates the reference keys (``model.references``, format 0.4, ADR-0013): a
    ``reference`` column is an encoded feature holding group sizes until the generator writes
    fresh keys for the accepted rows, so, like an identifier, it cannot be an input of a
    derived column or a constraint;
11. validates the sums (``model.sums``, format 0.4, ADR-0014) and orders them: the parts of a
    ``split`` are computed from their total and the hidden shares (encoded features that never
    appear in the output, like the latent of a difference), the total of a ``sum`` from its
    parts, after the calendars and before the entity groups (``Plan.sums``). A sum with a
    mode or rounding this engine does not know is a :class:`FingerprintError`.
12. validates the coordinate pairs (``model.coordinates``, ADR-0017) and loads their cells
    (``Plan.coordinates``): each pair's hidden place is an encoded feature that never appears
    in the output, and right after decoding, before the transforms, it becomes the pair's two
    columns. A pair with a method or kind this engine does not know is a
    :class:`FingerprintError`.

Enforcement semantics (recorded per constraint in ``Plan.enforcement``):

* ``rejection`` -- rows whose expression evaluates to ``false`` are dropped and replaced.
* ``repair`` -- supported for simple bounds on a sampled numeric column (``col >= c``,
  ``col <= c``, ``col > c``, ``col < c``, mirrored forms, and ``and``-conjunctions of them):
  values are clamped to the bound. Any other repair constraint falls back to ``rejection``.
* ``derivation`` -- the constraint is expected to hold by construction because it involves a
  derived column; if it references no derived column it falls back to ``rejection``.
* ``support`` -- expected to hold by the model's support.

Every *hard* constraint is additionally checked on every generated row whatever its
enforcement, and violating rows are rejected (a safety net, so hard constraints hold on 100% of
output rows; residual violations are counted in the generation manifest). Soft constraints and
``enforcement == none`` are measured only and never enforced.

**Null semantics:** like SQL ``CHECK``, a constraint whose expression evaluates to ``null`` for
a row (for example because an operand is null) counts as *satisfied*.

A non-zero ``tolerance`` on a constraint of the form ``a == b`` is compiled to
``abs(a - b) <= tolerance``; tolerance is ignored for other forms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import polars as pl

from ectype.errors import ConstraintError, ExpressionError, FingerprintError
from ectype.fingerprint import expressions as ex
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.schema import (
    CalendarSpec,
    ColumnSchema,
    ConstraintSpec,
    IntradaySpec,
    ModelSpec,
    OrderingSpec,
    SumSpec,
    TransformSpec,
)
from ectype.io.values import DATE_NUMBER_PATTERN, is_date_number_column
from ectype.profiling.calendar import check_calendars
from ectype.profiling.coordinates import CoordinateTable, check_coordinates, place_schema
from ectype.profiling.coordinates import array_refs as coordinate_refs
from ectype.profiling.coordinates import load_tables as load_coordinates
from ectype.profiling.entity import EntityTable, array_refs, check_entities, load_tables
from ectype.profiling.intraday import check_intraday
from ectype.profiling.reference import check_references
from ectype.profiling.structure import (
    check_orderings,
    check_transforms,
    has_latent,
    latent_schema,
    order_steps,
    order_transforms,
)
from ectype.profiling.sums import (
    check_sums,
    computed_columns,
    order_sums,
    scaled_columns,
    share_schemas,
    sum_text,
)
from ectype.types import Enforcement, LogicalType, Role, Severity

ENCODING_KINDS = {"pit", "randomized_pit", "frequency_interval"}
MISSINGNESS_KINDS = {"bernoulli_indicator"}

_FLIP = {">=": "<=", "<=": ">=", ">": "<", "<": ">"}


@dataclass(frozen=True)
class Bound:
    """One clamp: ``column (op) value`` with ``op`` in ``>= <= > <``."""

    column: str
    op: str
    value: float


@dataclass
class CompiledConstraint:
    spec: ConstraintSpec
    expr: pl.Expr
    columns: set[str]
    enforcement: Enforcement            # effective enforcement used by the generator
    bounds: list[Bound] = field(default_factory=list)   # repair only

    @property
    def id(self) -> str:
        return self.spec.id


@dataclass
class CompiledDerived:
    column: str
    expression: str
    expr: pl.Expr
    depends_on: set[str]


@dataclass
class Plan:
    fingerprint_hash: str
    schemas: dict[str, ColumnSchema]
    feature_columns: list[str]                  # encoded columns (incl. hidden latents)
    identifiers: dict[str, ModelSpec]
    constants: dict[str, Any]
    unmodeled: list[str]                        # in column_order but no generator: null-filled
    derived: list[CompiledDerived]              # topological order
    constraints: list[CompiledConstraint]       # all hard constraints, checked on every row
    measured: list[ConstraintSpec]              # soft / enforcement none: never enforced
    output_columns: list[str]
    notes: list[str] = field(default_factory=list)
    #: structural transforms in topological order (applied right after decoding)
    transforms: list[TransformSpec] = field(default_factory=list)
    #: schemas of the hidden latent columns of ``difference`` transforms (never output)
    latent_schemas: dict[str, ColumnSchema] = field(default_factory=dict)
    #: orderings enforced by a truncated redraw of their target (format 0.4)
    orderings: list[OrderingSpec] = field(default_factory=list)
    #: transforms and orderings in the order they run right after decoding
    steps: list[TransformSpec | OrderingSpec] = field(default_factory=list)
    #: weekly patterns restored on the decoded rows after the steps, in the order they run
    calendars: list[CalendarSpec] = field(default_factory=list)
    #: time of day of timestamp columns, restored after the calendars (ADR-0018)
    intraday: list[IntradaySpec] = field(default_factory=list)
    #: entity groups with their tables, in the order they run after decoding (format 0.4)
    entities: list[EntityTable] = field(default_factory=list)
    #: surrogate-key specs of the ``reference`` columns (format 0.4)
    references: dict[str, ModelSpec] = field(default_factory=dict)
    #: totals and parts computed last, in the order they run (format 0.4, ADR-0014); the
    #: schemas of their hidden shares are in ``latent_schemas``
    sums: list[SumSpec] = field(default_factory=list)
    #: coordinate pairs with their cells (ADR-0017), decoded first; the schemas of their
    #: hidden places are in ``latent_schemas``
    coordinates: list[CoordinateTable] = field(default_factory=list)
    #: pools of fresh stand-ins for the pooled rows of pseudonymised columns (ADR-0019)
    stand_ins: dict[str, ModelSpec] = field(default_factory=dict)

    @property
    def hidden_columns(self) -> list[str]:
        """Encoded latent columns that never appear in the output."""
        return list(self.latent_schemas)

    @property
    def decoded_columns(self) -> list[str]:
        """Source columns produced by decoding: encoded features (without the hidden latents)
        plus the transform targets and the columns the sums compute."""
        out = [c for c in self.feature_columns if c not in self.latent_schemas]
        out += [c for t in self.coordinates for c in (t.spec.latitude, t.spec.longitude)]
        out += [t.target for t in self.transforms if t.target not in out]
        return out + [c for c in computed_columns(self.sums) if c not in out]

    def schema_of(self, column: str) -> ColumnSchema:
        """The schema of a source column or of a hidden latent."""
        return self.schemas[column] if column in self.schemas else self.latent_schemas[column]

    @property
    def enforcement(self) -> dict[str, str]:
        out = {c.id: c.enforcement.value for c in self.constraints}
        out.update({c.id: Enforcement.NONE.value for c in self.measured})
        return out

    def by_enforcement(self, e: Enforcement) -> list[CompiledConstraint]:
        return [c for c in self.constraints if c.enforcement == e]

    @property
    def repairs(self) -> list[CompiledConstraint]:
        return self.by_enforcement(Enforcement.REPAIR)

    def describe(self) -> dict[str, Any]:
        return {
            "fingerprint_hash": self.fingerprint_hash,
            "feature_columns": list(self.feature_columns),
            "identifiers": {k: v.kind for k, v in self.identifiers.items()},
            "constants": sorted(self.constants),
            "unmodeled": list(self.unmodeled),
            "derived_order": [d.column for d in self.derived],
            "transforms": [{"kind": t.kind, "target": t.target, "inputs": list(t.inputs)}
                           for t in self.transforms],
            "orderings": [{"target": o.target, "lower": list(o.lower), "upper": list(o.upper),
                           "method": o.method} for o in self.orderings],
            "calendars": [{"column": c.column, "anchors": list(c.anchors),
                           "moves": bool(c.kernel)} for c in self.calendars],
            "intraday": [{"column": c.column, "anchors": list(c.anchors),
                          "step": c.step, "maps": bool(c.model)} for c in self.intraday],
            "entities": [{"key": g.key, "attributes": [a.column for a in g.attributes],
                          "anchor": g.anchor.column if g.anchor is not None else None}
                         for g in self.entities],
            "references": {c: s.kind for c, s in self.references.items()},
            "sums": [{"mode": x.mode, "total": x.total if x.total is not None else x.constant,
                      "parts": list(x.parts)} for x in self.sums],
            "coordinates": [{"columns": [t.spec.latitude, t.spec.longitude],
                             "kind": t.spec.kind, "cells": int(t.cells.share.size)}
                            for t in self.coordinates],
            "constraints": self.enforcement,
            "output_columns": list(self.output_columns),
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------------------------


def _ensure_registered() -> None:
    # Registration side effects for every built-in plug-in kind.
    from ectype.plugins import load_builtin_plugins

    load_builtin_plugins()


def _validate_kinds(fp: Fingerprint) -> None:
    from ectype.generation.identifiers import IDENTIFIERS
    from ectype.models.base import JOINTS, MARGINALS

    _ensure_registered()
    model = fp.manifest.model
    problems: list[str] = []
    for col, spec in model.marginals.items():
        if spec.kind not in MARGINALS:
            problems.append(f"marginal {col!r}: unknown kind {spec.kind!r}")
    if model.joint is not None and model.joint.kind not in JOINTS:
        problems.append(f"joint: unknown kind {model.joint.kind!r}")
    for col, spec in model.encodings.items():
        if spec.kind not in ENCODING_KINDS:
            problems.append(f"encoding {col!r}: unknown kind {spec.kind!r}")
    for col, spec in model.missingness.items():
        if spec.kind not in MISSINGNESS_KINDS:
            problems.append(f"missingness {col!r}: unknown kind {spec.kind!r}")
    for col, spec in model.identifiers.items():
        if spec.kind not in IDENTIFIERS:
            problems.append(f"identifier {col!r}: unknown kind {spec.kind!r}")
    for col in model.encodings:
        if col not in model.marginals:
            problems.append(f"encoding {col!r} has no marginal")
    if model.conditional:
        problems.append("conditional models are not supported by this engine version")
    for ref in _all_array_refs(fp):
        if ref not in fp.arrays:
            problems.append(f"missing array {ref!r}")
    if problems:
        raise FingerprintError("fingerprint cannot be compiled: " + "; ".join(problems))


def _all_array_refs(fp: Fingerprint) -> list[str]:
    m = fp.manifest.model
    specs = [*m.marginals.values(), *m.encodings.values(), *m.missingness.values(),
             *m.identifiers.values(), *m.stand_ins.values()] + (
                 [m.joint] if m.joint is not None else [])
    return ([ref for s in specs for ref in s.arrays.values()] + array_refs(m.entities)
            + coordinate_refs(m.coordinates))


def _output_schema(col: ColumnSchema) -> ColumnSchema:
    numeric = col.physical_dtype.startswith(("Int", "UInt", "Float"))
    if col.logical_type == LogicalType.CATEGORICAL and numeric:
        return col.model_copy(update={"logical_type": (LogicalType.DISCRETE if
                                                       col.physical_dtype[0] in "IU" else
                                                       LogicalType.CONTINUOUS)})
    return col


def _toposort(derived: dict[str, set[str]]) -> list[str]:
    """Depth-first order over derived->derived edges; stable in declaration order."""
    order: list[str] = []
    state: dict[str, int] = {}

    def visit(node: str, path: list[str]) -> None:
        s = state.get(node, 0)
        if s == 2:
            return
        if s == 1:
            cyc = " -> ".join([*path[path.index(node):], node])
            raise ConstraintError(f"derived columns form a cycle: {cyc}")
        state[node] = 1
        for dep in sorted(derived[node] & derived.keys()):
            visit(dep, [*path, node])
        state[node] = 2
        order.append(node)

    for node in derived:
        visit(node, [])
    return order


def _numeric_literal(node: ex.Node) -> float | None:
    if isinstance(node, ex.Literal) and node.kind in ("int", "float"):
        return float(node.value)  # type: ignore[arg-type]
    if isinstance(node, ex.Unary) and node.op == "-":
        v = _numeric_literal(node.operand)
        return None if v is None else -v
    return None


def _bounds(node: ex.Node) -> list[Bound] | None:
    """Clamp bounds equivalent to ``node``, or ``None`` if it is not a simple bound."""
    if isinstance(node, ex.Binary) and node.op == "and":
        left, right = _bounds(node.left), _bounds(node.right)
        return None if left is None or right is None else left + right
    if isinstance(node, ex.Binary) and node.op in _FLIP:
        if isinstance(node.left, ex.Column):
            v = _numeric_literal(node.right)
            if v is not None:
                return [Bound(node.left.name, node.op, v)]
        if isinstance(node.right, ex.Column):
            v = _numeric_literal(node.left)
            if v is not None:
                return [Bound(node.right.name, _FLIP[node.op], v)]
    return None


def _with_tolerance(node: ex.Node, tol: float) -> ex.Node:
    if tol > 0 and isinstance(node, ex.Binary) and node.op == "==":
        diff = ex.Binary("-", node.left, node.right)
        return ex.Binary("<=", ex.Call("abs", (diff,)), ex.Literal(float(tol), "float"))
    return node


def enforced_node(spec: ConstraintSpec) -> ex.Node:
    """The expression the generator enforces for ``spec`` (hard constraints: ``a == b`` with a
    non-zero tolerance becomes ``abs(a - b) <= tolerance``). Shared with the validator so both
    check exactly the same predicate."""
    node = ex.parse(spec.expression)
    if spec.severity == Severity.SOFT:
        return node
    return _with_tolerance(node, float(spec.tolerance))


def enum_downgrades(fp: Fingerprint) -> dict[str, list[str]]:
    """Enum columns whose generated labels do not all fit the recorded ``Enum`` categories.

    Maps column -> labels outside the categories (typically the pooled ``"__other__"``
    bucket). Those columns are generated as ``String`` instead of ``Enum`` (a documented
    downgrade: recorded in the plan notes and accepted by the validator's dtype check).
    """
    from ectype.generation.enforce import enum_categories

    out: dict[str, list[str]] = {}
    model = fp.manifest.model
    for col in fp.manifest.columns:
        cats = enum_categories(col.physical_dtype)
        if cats is None:
            continue
        spec = model.marginals.get(col.name)
        labels: list[str] = []
        ref = spec.arrays.get("labels") if spec is not None else None
        if ref is not None and ref in fp.arrays:
            labels = [str(x) for x in fp.arrays.get(ref).tolist()]
        extra = [lb for lb in labels if lb not in set(cats)]
        if extra:
            out[col.name] = extra
    return out


def compile_plan(fp: Fingerprint) -> Plan:
    """Compile ``fp`` into a :class:`Plan` (see the module docstring)."""
    _validate_kinds(fp)
    manifest = fp.manifest
    model = manifest.model
    schemas = {c.name: c for c in manifest.columns}
    notes: list[str] = []

    # -- structural transforms ----------------------------------------------------------------
    problems = check_transforms(model.transforms, schemas)
    excluded = {c.name for c in manifest.columns if c.role == Role.EXCLUDED}
    transforms = order_transforms(model.transforms) if not problems else []
    latents: dict[str, ColumnSchema] = {}
    for t in transforms:
        if t.target in excluded:
            problems.append(f"transform target {t.target!r} is an excluded column")
        if has_latent(t):
            lat = latent_schema(t, schemas)
            latents[lat.name] = lat
            if lat.name not in model.encodings or lat.name not in model.marginals:
                problems.append(f"transform for {t.target!r}: its latent {lat.name!r} has no "
                                f"marginal and encoding (the model does not generate it)")
        if t.target in model.encodings or t.target in model.marginals:
            problems.append(f"transform target {t.target!r} also has a marginal or encoding; "
                            f"it must be produced by the transform only")
    # -- sums: computed last; their hidden shares are encoded features ---------------------
    sums: list[SumSpec] = []
    if not problems:
        problems += check_sums(model.sums, schemas, [
            *[t.target for t in transforms], *[d.column for d in model.derived],
            *model.identifiers, *model.constants])
    if not problems:
        sums = order_sums(model.sums)
        shares = share_schemas(sums)
        for name in shares:
            if name not in model.encodings or name not in model.marginals:
                problems.append(f"sum share column {name!r} has no marginal and encoding (the "
                                f"model does not generate it)")
        latents.update(shares)
        redrawn = {o.target for o in model.orderings}
        moved = {c.column for c in model.calendars} | {c.column for c in model.intraday}
        scaled = scaled_columns(sums)
        for c in scaled:
            if c not in model.encodings or c not in model.marginals:
                problems.append(f"column {c!r} is scaled to its total by a sum but has no "
                                f"marginal and encoding (the model does not generate it)")
        for c in [*computed_columns(sums), *scaled]:
            if c in excluded:
                problems.append(f"sum column {c!r} is an excluded column")
            if c not in scaled and (c in model.encodings or c in model.marginals):
                problems.append(f"column {c!r} is computed by a sum and also has a marginal or "
                                f"encoding; it must be produced by the sum only")
            if c in redrawn or c in moved:
                problems.append(f"column {c!r} is computed by a sum and cannot be the target "
                                f"of an ordering or a calendar")
            used = [t.target for t in transforms if c in t.inputs]
            used += [o.target for o in model.orderings if c in [*o.lower, *o.upper]]
            if used:
                problems.append(f"column {c!r} is computed by a sum, after the transforms and "
                                f"orderings run: it cannot be an input of {used}")
    # -- coordinate pairs: decoded first; their hidden places are encoded features --------
    pairs = list(model.coordinates)
    paired: list[str] = []
    if not problems and pairs:
        problems += check_coordinates(pairs, schemas)
        for pair in pairs:
            latents[pair.latent] = place_schema(pair)
            if pair.latent not in model.encodings or pair.latent not in model.marginals:
                problems.append(f"coordinate pair {pair.latitude!r}: its place {pair.latent!r} has "
                                f"no marginal and encoding (the model does not generate it)")
            for c in (pair.latitude, pair.longitude):
                paired.append(c)
                if c in excluded:
                    problems.append(f"coordinate column {c!r} is an excluded column")
                if c in model.encodings or c in model.marginals:
                    problems.append(f"coordinate column {c!r} also has a marginal or encoding; "
                                    f"it must be produced by its pair only")
        made = {*(t.target for t in transforms), *(o.target for o in model.orderings),
                *(c.column for c in model.calendars), *computed_columns(model.sums),
                *scaled_columns(model.sums), *(d.column for d in model.derived),
                *(a.column for g in model.entities for a in g.attributes)}
        for c in paired:
            if c in made:
                problems.append(f"coordinate column {c!r} is produced by its pair and cannot "
                                f"also be computed, redrawn or looked up")
    # a constant's empty-cell indicator (ADR-0031): a hidden boolean column of the joint
    # model; the generator writes the constant where it is false
    from ectype.profiling.structural import empty_name, empty_schema
    for c in model.constants:
        flag = empty_name(c)
        if flag in model.encodings and flag not in schemas:
            latents[flag] = empty_schema(c)
            if flag not in model.marginals:
                problems.append(f"constant {c!r}: its empty-cell indicator {flag!r} has no "
                                f"marginal (the model does not generate it)")
    orphans = [c for c in model.encodings if c not in schemas and c not in latents]
    if orphans and not problems:
        problems.append(f"encoded column(s) {orphans} are neither source columns nor the "
                        f"latent of a transform (a 0.3 manifest whose model.transforms was "
                        f"removed?)")
    if not problems:
        problems += check_orderings(model.orderings, transforms, schemas)
        for o in model.orderings:
            if o.target not in model.encodings or o.target not in model.marginals:
                problems.append(f"ordering for {o.target!r}: the column has no marginal and "
                                f"encoding of its own to redraw from")
    if problems:
        raise FingerprintError("fingerprint cannot be compiled: " + "; ".join(problems))
    targets = {t.target: t for t in transforms}
    orderings = list(model.orderings)

    # -- what each column comes from ------------------------------------------------------
    order = list(model.column_order) or [c.name for c in manifest.columns
                                         if c.role != Role.EXCLUDED]
    # encoded features in source order, each latent where its target sits
    latent_of = {t.target: str(t.params["latent"]) for t in transforms
                 if has_latent(t)}
    latent_of.update({part: latent for x in sums for latent, part in zip(x.latents, x.parts)})
    latent_of.update({pair.latitude: pair.latent for pair in pairs})
    features: list[str] = []
    for col_schema in manifest.columns:
        name = col_schema.name
        if name in model.encodings:
            features.append(name)
        elif latent_of.get(name) in model.encodings:
            features.append(latent_of[name])
    features += [c for c in model.encodings if c not in features]
    derived_specs = {d.column: d for d in model.derived}
    summed = computed_columns(sums)
    if len(derived_specs) != len(model.derived):
        raise ConstraintError("a derived column is declared more than once")
    produced: dict[str, str] = {}
    for kind, cols in (("feature", [f for f in features if f not in latents] + paired),
                       ("transform", list(targets)), ("sum", summed),
                       ("identifier", list(model.identifiers)),
                       ("constant", list(model.constants)), ("derived", list(derived_specs))):
        for c in cols:
            if c in produced:
                raise FingerprintError(f"column {c!r} is both {produced[c]} and {kind}")
            produced[c] = kind
    for t in transforms:
        bad = [c for c in t.inputs if produced.get(c) not in ("feature", "transform")]
        if bad:
            raise FingerprintError(
                f"transform for {t.target!r}: input(s) {bad} are not generated before the "
                f"transforms run (inputs must be modeled features or transform targets)")
    for o in orderings:
        bad = [c for c in [*o.lower, *o.upper] if produced.get(c) not in ("feature", "transform")]
        if bad:
            raise FingerprintError(
                f"ordering for {o.target!r}: bound column(s) {bad} are not generated before "
                f"the orderings run (bounds must be modeled features or transform targets)")
    problems = check_calendars(model.calendars, schemas, [
        c for c, kind in produced.items() if kind in ("feature", "transform")])
    problems += check_intraday(model.intraday, schemas, [
        c for c, kind in produced.items() if kind in ("feature", "transform")])
    problems += check_entities(model.entities, schemas, [
        c for c, kind in produced.items() if kind in ("feature", "transform")])
    problems += check_references(model.references, schemas)
    if model.stand_ins:
        from ectype.generation.stand_ins import check_stand_ins
        problems += check_stand_ins(
            model.stand_ins, {c for c, sc in schemas.items() if sc.role == Role.PSEUDONYM},
            fp.arrays)
        for c in model.stand_ins:
            if produced.get(c) != "feature":
                problems.append(f"stand-ins {c!r}: the column is not decoded from the model "
                                f"(only a modeled column has pooled rows)")
    for c in model.references:
        if produced.get(c) != "feature":
            problems.append(f"reference {c!r}: the column has no marginal and encoding (the "
                            f"model does not generate its group sizes)")
    for col_schema in schemas.values():
        if col_schema.role == Role.REFERENCE and col_schema.name not in model.references:
            problems.append(f"reference column {col_schema.name!r} has no entry in "
                            f"model.references")
    # -- dates written as whole numbers (ADR-0022): the schema and the section agree -----
    numbered = {c.name for c in schemas.values() if is_date_number_column(c)}
    listed = set(model.date_numbers)
    for c in sorted(listed - numbered):
        problems.append(f"model.date_numbers lists {c!r}, which is not a date column written "
                        f"as whole numbers (pattern {DATE_NUMBER_PATTERN!r} on a numeric "
                        f"source type)")
    for c in sorted(numbered - listed):
        problems.append(f"column {c!r} is a date written as whole numbers but is not listed "
                        f"in model.date_numbers")
    if problems:
        raise FingerprintError("fingerprint cannot be compiled: " + "; ".join(problems))
    entities = load_tables(model.entities, fp.arrays, schemas)
    coordinates = load_coordinates(pairs, fp.arrays)
    for x in sums:
        needed = ([x.total] if x.total is not None else []) + list(x.parts)
        bad = [c for c in needed if produced.get(c) not in ("feature", "transform", "sum")]
        if bad:
            raise FingerprintError(
                f"sum {sum_text(x)!r}: column(s) {bad} are not generated before the sums run "
                f"(they must be modeled features, transform targets or computed by a sum)")
    for c in order:
        if c in excluded and c not in produced:
            raise FingerprintError(f"excluded column {c!r} appears in model.column_order")
    order = [c for c in order if c not in excluded or c in produced]
    unmodeled = [c for c in order if c not in produced]
    for c in unmodeled:
        produced[c] = "unmodeled"
        notes.append(f"column {c!r} has no generator; emitted as nulls of its source dtype")
    for c in derived_specs:
        if c not in order:
            order.append(c)
            notes.append(f"derived column {c!r} is not in column_order; appended")
    for c in features + list(targets) + summed + list(model.identifiers) \
            + list(model.constants):
        if c not in order and c not in latents:
            order.append(c)

    # Schemas for type checking and compilation: everything generated, typed as it appears in
    # the *output* (integer-coded categoricals are integers there, so they compare and
    # compute as numbers).
    check_schemas = {c: _output_schema(schemas[c]) for c in produced if c in schemas}

    # -- derived columns ---------------------------------------------------------------------
    deps: dict[str, set[str]] = {}
    nodes: dict[str, ex.Node] = {}
    for col, d in derived_specs.items():
        node = ex.parse(d.expression)
        refs = ex.referenced_columns(node)
        missing = sorted(refs - produced.keys())
        if missing:
            raise ConstraintError(f"derived column {col!r} references columns that are not "
                                  f"generated: {missing}")
        ids = sorted(refs & model.identifiers.keys())
        if ids:
            raise ConstraintError(f"derived column {col!r} references identifier columns "
                                  f"{ids}; identifiers are regenerated and cannot be inputs")
        keys = sorted(refs & model.references.keys())
        if keys:
            raise ConstraintError(f"derived column {col!r} references reference-key columns "
                                  f"{keys}; their keys are regenerated and cannot be inputs")
        if col in refs:
            raise ConstraintError(f"derived columns form a cycle: {col} -> {col}")
        deps[col] = refs
        nodes[col] = node
    topo = _toposort(deps)
    derived: list[CompiledDerived] = []
    for col in topo:
        d = derived_specs[col]
        known = {k: v for k, v in check_schemas.items() if k in deps[col]}
        if set(deps[col]) <= known.keys():
            ex.check(d.expression, known)
            expr = ex.to_polars(nodes[col], known)
        else:  # references derived columns with no schema: check by literals only
            expr = ex.to_polars(nodes[col])
        derived.append(CompiledDerived(col, d.expression, expr, deps[col]))

    # -- constraints -------------------------------------------------------------------------
    compiled: list[CompiledConstraint] = []
    measured: list[ConstraintSpec] = []
    seen_ids: set[str] = set()
    # difference targets are sampled (through their latent); identity targets are derived
    sampled = features + [t.target for t in transforms if has_latent(t)]
    sampled_numeric = {c for c in sampled if c in check_schemas and
                       check_schemas[c].logical_type in
                       (LogicalType.CONTINUOUS, LogicalType.DISCRETE)}
    computed = derived_specs.keys() | {t.target for t in transforms if t.kind == "identity"} \
        | set(summed)
    for spec in manifest.constraints.confirmed:
        if spec.id in seen_ids:
            raise ConstraintError(f"duplicate constraint id {spec.id!r}")
        seen_ids.add(spec.id)
        try:
            node = ex.parse(spec.expression)
            refs = ex.referenced_columns(node)
            missing = sorted(refs - produced.keys())
            if missing:
                raise ConstraintError(f"constraint {spec.id!r} references columns that are "
                                      f"not generated: {missing}")
            ids = sorted(refs & (model.identifiers.keys() | model.references.keys()))
            if ids:
                raise ConstraintError(f"constraint {spec.id!r} references identifier columns "
                                      f"{ids}; identifiers are regenerated after enforcement")
            if refs <= check_schemas.keys():
                ex.check(spec.expression, {k: check_schemas[k] for k in refs})
        except ExpressionError as exc:
            raise ConstraintError(f"constraint {spec.id!r} is invalid: {exc}") from exc
        if spec.severity == Severity.SOFT or spec.enforcement == Enforcement.NONE:
            measured.append(spec)
            continue
        node_t = enforced_node(spec)
        kinds = {k: check_schemas[k] for k in refs if k in check_schemas}
        expr = ex.to_polars(node_t, kinds if refs <= kinds.keys() else None)
        eff = spec.enforcement
        bounds: list[Bound] = []
        if eff == Enforcement.REPAIR:
            b = _bounds(node)
            if b is not None and all(x.column in sampled_numeric for x in b):
                bounds = b
            else:
                eff = Enforcement.REJECTION
                notes.append(f"constraint {spec.id!r}: repair is only implemented for simple "
                             f"bounds on sampled numeric columns; using rejection")
        elif eff == Enforcement.DERIVATION and not (refs & computed):
            eff = Enforcement.REJECTION
            notes.append(f"constraint {spec.id!r}: derivation requested but it references no "
                         f"derived column; using rejection")
        compiled.append(CompiledConstraint(spec, expr, refs, eff, bounds))

    by_id = {c.id: c for c in compiled}
    for t in transforms:
        src = by_id.get(str(t.params.get("constraint")))
        if src is None:
            continue
        how = (f"{t.target} = {t.inputs[0]} {'+' if t.params['sign'] == 1 else '-'} "
               f"{t.params['latent']}" if t.kind == "difference"
               else f"{t.target} = {t.inputs[0]} {t.params['op']} {t.inputs[1]}")
        if t.params.get("signed") is True:
            continue                      # a signed difference guarantees nothing
        notes.append(f"constraint {src.id!r} holds by construction ({t.kind} transform "
                     f"{how}); still checked on every row")
    for x in sums:
        if x.constraint is not None and x.constraint in by_id:
            notes.append(f"constraint {x.constraint!r} holds by construction (the sum "
                         f"{sum_text(x)} is computed, mode {x.mode}); still checked on every "
                         f"row")
    for o in orderings:
        for cid in o.constraints:
            if cid in by_id:
                notes.append(f"constraint {cid!r} is enforced by redrawing {o.target!r} from "
                             f"its marginal truncated at its bound ({o.method}); still "
                             f"checked on every row")

    for col, extra in enum_downgrades(fp).items():
        notes.append(f"dtype downgrade: column {col!r} is Enum in the source but the model can "
                     f"emit labels outside its categories ({extra[:5]}); generated as String")

    return Plan(
        fingerprint_hash=fp.content_hash(),
        schemas=schemas,
        feature_columns=features,
        identifiers=dict(model.identifiers),
        constants=dict(model.constants),
        unmodeled=unmodeled,
        derived=derived,
        constraints=compiled,
        measured=measured,
        output_columns=order,
        notes=notes,
        transforms=transforms,
        latent_schemas=latents,
        orderings=orderings,
        steps=order_steps(transforms, orderings),
        calendars=list(model.calendars),
        intraday=list(model.intraday),
        entities=entities,
        references=dict(model.references),
        sums=sums,
        coordinates=coordinates,
        stand_ins=dict(model.stand_ins),
    )


__all__ = ["Bound", "CompiledConstraint", "CompiledDerived", "Plan", "compile_plan",
           "enforced_node", "enum_downgrades"]
