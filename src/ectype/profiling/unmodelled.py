"""Relationships the profiler finds but a fit does not model (ADR-0025, section 8).

With ``structure="confirmed"`` or ``"off"`` a fit models only what the user stated (or
nothing), and relationships that hold in the table (a total of its parts, an entity's
attributes, a date that follows another, a column computed from another, a near-copy) are
not kept by the generated rows. Nothing said so: ``validate`` had no record to check them
against.

:func:`found_not_modelled` runs the detectors of ``structure="auto"`` on the source once
more and lists what they find that the fit did not adopt. The profiler writes the list to
``manifest.diagnostics["not_modelled"]`` (only when it is not empty), with column names, the
kind and, where the relationship is an expression, the expression (as the auto fit would have
stored it, under the same disclosure rules). ``validate`` then reports how often the
generated rows satisfy each, as information that never fails the report
(``validation.validator.not_modelled_checks``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl

from ectype.fingerprint.schema import (
    ColumnSchema,
    ConstraintSpec,
    DisclosurePolicySpec,
    OrderingSpec,
    SuggestedConstraint,
    SumSpec,
    TransformSpec,
)
from ectype.types import Role

#: kinds of relationship recorded
KINDS = ("sum", "entity", "ordering", "identity", "function", "copy")


def _sum_expr(s: SumSpec) -> str:
    from ectype.scenarios.shared import _sum_expression

    return _sum_expression(s)


def found_not_modelled(df: pl.DataFrame, columns: Sequence[ColumnSchema],
                       policy: DisclosurePolicySpec, *,
                       constraints: Sequence[ConstraintSpec],
                       suggestions: Sequence[SuggestedConstraint] | None,
                       exclude: Sequence[str], seed: int, joint: str,
                       sums: Sequence[SumSpec], entities: Sequence[Any],
                       transforms: Sequence[TransformSpec],
                       orderings: Sequence[OrderingSpec],
                       functions: Sequence[str]) -> list[dict[str, Any]]:
    """What ``structure="auto"`` would model on ``df`` that the fit (``sums``, ``entities``,
    ``transforms``, ``orderings``, ``functions``) does not."""
    from ectype.profiling.copies import detect_copies
    from ectype.profiling.entity import plan_entities
    from ectype.profiling.functional import detect_functions
    from ectype.profiling.structure import plan_structure
    from ectype.profiling.sums import plan_sums, sum_columns
    from ectype.scenarios.shared import sum_key

    out: list[dict[str, Any]] = []
    found_f, _ = detect_functions(df, columns, policy, exclude=exclude)
    for f in found_f:
        if f.column not in functions:
            out.append({"kind": "function", "columns": [f.column, f.base],
                        "expression": f"{f.column} == {f.expression}"})
    computed = [f.column for f in found_f]
    auto_sums, _ = plan_sums(df, columns, policy, constraints, mode="auto",
                             exclude=[*exclude, *computed], seed=seed, joint=joint)
    have = {sum_key(s) for s in sums}
    for s in auto_sums:
        if sum_key(s) not in have:
            out.append({"kind": "sum", "columns": [c for c in [s.total, *s.parts] if c],
                        "expression": _sum_expr(s)})
    # (a column of a sum takes no part in a transform or an ordering, as in an auto fit)
    taken = {*computed, *sum_columns(auto_sums)}
    plannable = [c.model_copy(update={"role": Role.DERIVED}) if c.name in taken else c
                 for c in columns]
    plan = plan_structure(df, plannable, policy, constraints, suggestions, mode="auto",
                          seed=seed)
    have_t = {(t.kind, t.target, tuple(t.inputs)) for t in transforms}
    have_o = {o.target for o in orderings}
    for t in plan.transforms:
        if (t.kind, t.target, tuple(t.inputs)) in have_t or t.target in have_o:
            continue
        if t.kind == "difference" and t.params.get("signed") is not True:
            lo, hi = (t.inputs[0], t.target) if float(t.params.get("sign", 1)) > 0 \
                else (t.target, t.inputs[0])   # type: ignore[arg-type]
            out.append({"kind": "ordering", "columns": [lo, hi],
                        "expression": f"{lo} <= {hi}"})
        elif t.kind == "identity" and len(t.inputs) == 2:
            out.append({"kind": "identity", "columns": [t.target, *t.inputs],
                        "expression": f"{t.target} == {t.inputs[0]} {t.params.get('op')} "
                                      f"{t.inputs[1]}"})
    for o in plan.orderings:
        if o.target in have_o or any(t.target == o.target for t in transforms):
            continue
        for lo in o.lower:
            out.append({"kind": "ordering", "columns": [lo, o.target],
                        "expression": f"{lo} <= {o.target}"})
        for hi in o.upper:
            out.append({"kind": "ordering", "columns": [o.target, hi],
                        "expression": f"{o.target} <= {hi}"})
    copies, _ = detect_copies(df, columns, policy,
                              exclude=[*exclude, *computed, *sum_columns(auto_sums)],
                              seed=seed)
    for cp in copies:
        if not any(t.kind == "copy" and t.target == cp.column for t in transforms):
            out.append({"kind": "copy", "columns": [cp.column, cp.base],
                        "scale": float(cp.scale), "decimals": cp.decimals})
    groups = plan_entities(df, columns, policy, mode="auto", exclude=list(exclude), seed=seed)
    have_g = {(g.key, tuple(sorted(a.column for a in g.attributes))) for g in entities}
    for g in groups.tables:
        attrs = sorted(a.column for a in g.attributes)
        if g.anchor is not None:
            attrs = sorted([*attrs, g.anchor.column])
        if (g.key, tuple(sorted(a.column for a in g.attributes))) not in have_g and attrs:
            out.append({"kind": "entity", "columns": [g.key, *attrs], "key": g.key,
                        "attributes": attrs})
    return out


__all__ = ["KINDS", "found_not_modelled"]
