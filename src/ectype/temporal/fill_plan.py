"""The plan of a panel fill's row columns on their raw values (ADR-0030, decision 5).

Identities live on the raw columns: ``total = acc + sen`` holds between the source's values
and not between their ratios to three different entity levels. So before any column is made
relative to its entity's level, the table model's structure detection runs on the raw row
columns alone (:func:`plan_row_columns`, a fit of the table model on those columns, counted
in the panel's entities like the fill). What it finds decides which columns are *computed*:

* a function of other row columns (``model.derived``: ADR-0011's functions and ADR-0021's
  exact copies), computed from its base;
* a linear identity that held on every row (a suggested ``identity`` ``x == a + b - c``
  with no violation, or a total of ADR-0014's ``sum`` mode), computed for one of its terms:
  the total when no step already depends on it, else a part.

A column is computed by at most one step and never from itself (the steps are taken in
order, a step that would close a cycle is skipped and tried for another of its terms). The
other row columns are *free*: only they are filled (relative to the level, where they are
continuous series), and the computed ones follow after the back-transform. Orderings between
row columns that held on every row (``a <= b``, ``a < b``) are kept as rules: a generated row
that breaks one is drawn again. Nothing per entity is stored: the expressions are the table
model's own (their breakpoints counted in entities), the rules name columns only.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ectype.fingerprint.schema import DisclosurePolicySpec

#: a linear identity between named columns: ``x == a + b - c``
_TERM = r"[A-Za-z_][A-Za-z0-9_]*"
_LINEAR = re.compile(rf"^\s*({_TERM})\s*==\s*({_TERM}(?:\s*[+-]\s*{_TERM})*)\s*$")
_ORDER = re.compile(rf"^\s*({_TERM})\s*(<=|<|>=|>)\s*({_TERM})\s*$")


@dataclass
class RowPlan:
    """What the plan decided (see the module doc)."""

    #: ``(column, expression)`` in the order they are computed
    computed: list[tuple[str, str]] = field(default_factory=list)
    #: orderings between row columns, as expressions (a row breaking one is drawn again)
    rules: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def computed_columns(self) -> list[str]:
        return [c for c, _ in self.computed]

    def to_dict(self) -> dict[str, Any]:
        return {"computed": [{"column": c, "expression": e} for c, e in self.computed],
                "rules": list(self.rules), "notes": list(self.notes)}

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> RowPlan:
        d = d or {}
        return cls([(str(x["column"]), str(x["expression"])) for x in d.get("computed", [])],
                   [str(r) for r in d.get("rules", [])], [str(n) for n in d.get("notes", [])])


def _linear_terms(expr: str) -> tuple[str, list[tuple[int, str]]] | None:
    """``x == a + b - c`` as ``("x", [(+1, "a"), (+1, "b"), (-1, "c")])``."""
    m = _LINEAR.match(expr)
    if not m:
        return None
    rhs = re.findall(rf"([+-]?)\s*({_TERM})", m.group(2))
    return m.group(1), [(-1 if s == "-" else 1, t) for s, t in rhs]


def _solve(lhs: str, terms: list[tuple[int, str]], target: str) -> str | None:
    """The linear identity ``lhs == sum(terms)`` solved for ``target``."""
    if target == lhs:
        parts = list(terms)
    else:
        sign = next((s for s, t in terms if t == target), None)
        if sign is None:
            return None
        # target = sign * (lhs - sum(others))
        parts = [(1, lhs)] + [(-s, t) for s, t in terms if t != target]
        if sign < 0:
            parts = [(-s, t) for s, t in parts]
    text = " ".join(f"{'+' if s > 0 else '-'} {t}" for s, t in parts)
    return text[2:] if text.startswith("+ ") else f"0 {text}"


def _depends(col: str, graph: dict[str, set[str]], on: str) -> bool:
    """Whether ``col`` is computed, directly or through other computed columns, from ``on``."""
    seen, todo = set(), [col]
    while todo:
        c = todo.pop()
        if c == on:
            return True
        if c in seen:
            continue
        seen.add(c)
        todo.extend(graph.get(c, ()))
    return False


def plan_row_columns(rows: pl.DataFrame, numeric: list[str], policy: DisclosurePolicySpec,
                     seed: int, units: np.ndarray, *, effort: str = "fast") -> RowPlan:
    """The plan of the row columns ``rows`` (raw values, one row per source cell) from a fit
    of the table model on them, counted in ``units`` (one entity code per row). ``numeric``:
    the numeric row columns (the identities and orderings are looked for between them)."""
    from ectype.fingerprint.disclosure import count_minimum
    from ectype.fingerprint.expressions import referenced_columns
    from ectype.profiler import Profiler
    from ectype.profiling.tolerance import fit_minimum

    plan = RowPlan()
    if rows.width < 2:
        return plan
    with warnings.catch_warnings(), fit_minimum(count_minimum(policy)):
        warnings.simplefilter("ignore")
        fp = Profiler(policy=policy, seed=seed, suggest_temporal=False, effort=effort,
                      quality="off")._fit(rows, units=units, targets=False)
    m = fp.manifest
    cols = set(rows.columns)
    graph: dict[str, set[str]] = {}

    def take(target: str, expr: str, why: str) -> bool:
        inputs = referenced_columns(expr)
        if target in graph or not inputs or not inputs <= cols or target in inputs:
            return False
        if any(_depends(i, graph, target) for i in inputs):
            return False
        graph[target] = set(inputs)
        plan.computed.append((target, expr))
        plan.notes.append(f"{target}: computed ({why})")
        return True

    for d in m.model.derived:
        take(d.column, d.expression, "a function of other row columns")
    identities: list[tuple[str, list[tuple[int, str]]]] = []
    for s in m.model.sums:
        if s.mode == "sum" and s.total is not None:
            signs = list(s.signs) or [1] * len(s.parts)
            identities.append((s.total, [(int(g), p) for g, p in zip(signs, s.parts)]))
    for sc in m.constraints.suggested:
        if sc.family == "identity" and sc.violations == 0:
            lin = _linear_terms(sc.expression)
            if lin is not None and {lin[0], *(t for _, t in lin[1])} <= set(numeric):
                identities.append(lin)
    for lhs, terms in identities:
        names = [lhs, *(t for _, t in terms)]
        if sum(n in graph for n in names) >= len(names) - 1:
            continue                    # (every term but one is computed: it holds already)
        # the total first, unless a step depends on it; then a part
        for target in sorted(names, key=lambda n: (n != lhs, any(n in v for v in
                                                                 graph.values()))):
            if target in graph:
                continue
            expr = _solve(lhs, terms, target)
            if expr is not None and take(target, expr, "an identity of the row columns"):
                break
    for sc in [*m.constraints.suggested]:
        if sc.family == "ordering" and sc.violations == 0:
            o = _ORDER.match(sc.expression)
            if o and o.group(1) in numeric and o.group(3) in numeric:
                plan.rules.append(sc.expression.strip())
    for cs in m.constraints.confirmed:
        o = _ORDER.match(cs.expression)
        if o and o.group(1) in numeric and o.group(3) in numeric:
            plan.rules.append(cs.expression.strip())
    plan.rules = list(dict.fromkeys(plan.rules))
    return plan


def compute(frame: pl.DataFrame, plan: RowPlan, dtypes: dict[str, Any]) -> pl.DataFrame:
    """The computed columns of ``plan`` on ``frame`` (the free columns on their raw scale), in
    order, each cast to its dtype in ``dtypes``."""
    from ectype.fingerprint.expressions import evaluate
    from ectype.generation.enforce import cast_to

    for col, expr in plan.computed:
        s = evaluate(expr, frame).alias(col)
        frame = frame.with_columns(cast_to(s, dtypes.get(col)))
    return frame


def broken(frame: pl.DataFrame, rules: list[str]) -> np.ndarray:
    """Rows of ``frame`` that break one of the ``rules`` (a null counts as kept)."""
    from ectype.fingerprint.expressions import evaluate

    bad = np.zeros(frame.height, dtype=bool)
    for r in rules:
        try:
            ok = evaluate(r, frame)
        except Exception:  # noqa: BLE001 - a rule on columns the frame does not have
            continue
        ok = ok.cast(pl.Boolean)
        bad |= ~(ok.to_numpy() if ok.null_count() == 0 else ok.fill_null(True).to_numpy())
    return bad


__all__ = ["RowPlan", "broken", "compute", "plan_row_columns"]
