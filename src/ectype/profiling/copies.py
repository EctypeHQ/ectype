"""Columns that are a copy of another column on most rows (ADR-0021).

A table often carries a column that is another column with small changes: a current and an
original amount that differ on a few percent of the rows, the same quantity in another unit or
rounded, a timestamp exported twice, a mailing state next to a state. Modeled as two dependent
columns, the generated pair agrees far less often than the source pair, and a classifier
separates real from synthetic rows on the pair at once.

:func:`detect_copies` finds such pairs and decides, by the engine's rule, what each one is:

* **A copy that holds** on every row, or despite a few dirty rows by the shared rule of
  :mod:`ectype.profiling.tolerance` (ADR-0015), is a *computed column*, exactly like the
  functions of ADR-0011: its expression (``base``, ``base * 1000``, ``round(base, 2)``) goes to
  ``manifest.model.derived`` and the generated column follows it on every row.
* **A near-copy** (it agrees on most rows, far more often than its marginals alone would, but
  the rows that differ are more than the rule tolerates) is a *dependence*, never enforced: a
  ``copy`` transform (:mod:`ectype.profiling.structure`) whose hidden latent holds the
  target's value on the rows where it differs and is empty where it is a copy. The joint model
  learns when a row differs (the latent's missingness indicator, with every other column) and
  what it is then (the latent's marginal and its place in the joint model). About the source's
  share of differing rows is generated, wherever the model puts them.

The copy function
-----------------
``f(base)`` is fixed, not fitted: the base itself (numbers, dates, timestamps of one unit,
categories as text), or for numbers ``round(base * 10**k, d)`` with ``k`` in :data:`SCALES`
and ``d`` the target's own decimals (another unit, cents and units, a rounding). The candidates
are few and named in advance, so detection is a count of equal rows, not a search.

Acceptance
----------
* **Evidence.** The target agrees with ``f(base)`` on at least :data:`MIN_AGREEMENT` of the
  rows in which either is filled, Cohen's kappa against the agreement the two marginals give
  by chance (independent draws) is at least :data:`MIN_KAPPA`, and that agreement is not
  plausible by chance after a Bonferroni correction over the candidates screened (confidence
  :data:`MIN_CONFIDENCE`). The agreeing rows hold at least :data:`MIN_DISTINCT` distinct
  values: a dependence between low-cardinality columns is the joint model's (ADR-0011's
  rule), however close.
* **Computed or modeled.** ``tolerance.judge`` over the rows that differ: exact, stray or
  isolated: a computed column (its exceptions are not reproduced); systematic or more: a
  near-copy, when the rows that differ are at least :data:`DIFFERING_SUPPORT` times the
  policy's ``min_category_support`` (below that the differing values are too few rows for a
  distribution the policy lets the fingerprint store, and both columns stay modeled as
  before).
* **Empty cells.** A row whose target is empty while ``f(base)`` is not cannot be kept by a
  near-copy (its latent would be empty, which means "a copy"). A near-copy is refused when
  more such rows exist than ``tolerance.stray_limit``; within it they are generated as
  copies and counted in the note.

Planning
--------
One base per column and no chains: a column is the target of at most one copy, and a target is
never a base. Candidates are taken by agreement, then the base with the most distinct values
(the finer of two columns is the base of the coarser), then the table's order. A column that a
function (ADR-0011), a sum (ADR-0014), a transform or an ordering (ADR-0005, ADR-0009) already
computes or redraws is never a target (the profiler lets a copy replace a signed difference,
which guarantees nothing; ADR-0021 section 4), and a column computed after decoding (a
function, a sum) is never a base, so a relationship is never claimed twice. A computed copy cannot be the input
of a transform, an ordering or a sum (derived columns are computed after them); a near-copy
can.

Disclosure
----------
A computed copy stores its expression: two column names, a power of ten and a number of
decimals. A near-copy stores the transform (the same) and a latent column modeled like any
other: a marginal of the differing values under the policy (category labels need
``min_category_support`` differing rows, quantiles that many rows each, the policy's tail
clip), and a missingness rate in the encoder and the joint model's leaves, which hold
``rare_cell_min`` rows or more. The diagnostics record coarsened rates only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from ectype.fingerprint.disclosure import (
    coarsen,
    count_minimum,
    count_without,
    distinct_kept,
    resolve_policy,
    stored_count,
    stored_rate,
)
from ectype.fingerprint.expressions import Binary, Call, Column, Literal, Node, unparse
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, TransformSpec
from ectype.io.values import column_to_values
from ectype.profiling import tolerance
from ectype.profiling.functional import MIN_DISTINCT_BASE
from ectype.rng import stream
from ectype.types import LogicalType, Role

__all__ = [
    "DIFFERING_SUPPORT",
    "MIN_AGREEMENT",
    "MIN_CONFIDENCE",
    "MIN_DISTINCT",
    "MIN_KAPPA",
    "SCALES",
    "Copy",
    "detect_copies",
    "differing_floor",
]

#: powers of ten tried as ``scale`` for numbers (1 first: a plain copy)
SCALES = (1.0, 10.0, 100.0, 1000.0, 1e6, 0.1, 0.01, 0.001, 1e-6)
#: least share of the rows (where either column is filled) on which the target is a copy
MIN_AGREEMENT = 0.5
#: least Cohen's kappa against chance agreement
MIN_KAPPA = 0.5
#: least confidence that the agreement is not a coincidence (Bonferroni over candidates)
MIN_CONFIDENCE = 0.99
#: fewest distinct values among the agreeing rows (as for the base of a function)
MIN_DISTINCT = MIN_DISTINCT_BASE
#: a near-copy needs at least this many times ``min_category_support`` differing rows
DIFFERING_SUPPORT = 10
#: rows screened per candidate, and the agreement on them that earns a full count
SCREEN_ROWS = 1000
SCREEN_AGREEMENT = 0.4

_NUMERIC = (LogicalType.CONTINUOUS, LogicalType.DISCRETE)


def differing_floor(policy: DisclosurePolicySpec) -> int:
    """Fewest rows that must differ for a near-copy to be modeled under ``policy``: the rows
    below which a marginal of them would be stored as a coarse summary rather than a
    distribution (``disclosure.SUMMARY_CLIP_LEVEL``)."""
    return DIFFERING_SUPPORT * max(int(policy.min_category_support), 1)


@dataclass
class Copy:
    """One copy: ``column`` is ``f(base)`` on most rows."""

    column: str
    base: str
    family: str                   # "num", "d", "us" or "label"
    scale: float
    decimals: int | None
    rows: int                     # source rows
    compared: int                 # rows where either column is filled
    agreeing: int                 # ... of which the target is a copy
    chance: float                 # agreement expected from the marginals alone
    distinct: int                 # distinct values among the agreeing rows
    target_only_nulls: int        # rows where the target is empty and f(base) is not
    verdict: tolerance.Verdict
    base_decimals: int | None = None
    confidence: float = 1.0
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def exceptions(self) -> int:
        return self.verdict.exceptions

    @property
    def differing(self) -> int:
        """Rows whose own value a near-copy keeps: those that differ, less those whose target
        is empty while ``f(base)`` is not (generated as copies)."""
        return self.exceptions - self.target_only_nulls

    @property
    def agreement(self) -> float:
        return self.agreeing / max(self.compared, 1)

    @property
    def kappa(self) -> float:
        return (self.agreement - self.chance) / (1.0 - self.chance) if self.chance < 1 else 0.0

    @property
    def computed(self) -> bool:
        """A copy that holds (computed column) rather than a near-copy (modeled)."""
        return self.verdict.holds

    @property
    def rounds(self) -> bool:
        """Whether ``f`` rounds: a number read to the target's decimals, after a change of
        unit or from a base with more (or unknown) decimals."""
        if self.family != "num" or self.decimals is None:
            return False
        return (self.scale != 1.0 or self.base_decimals is None
                or self.base_decimals > self.decimals)

    def node(self) -> Node:
        node: Node = Column(self.base)
        if self.scale != 1.0:
            lit = Literal(int(self.scale), "int") if self.scale >= 1 else \
                Literal(self.scale, "float")
            node = Binary("*", node, lit)
        if self.rounds:
            node = Call("round", (node, Literal(int(self.decimals or 0), "int")))
        return node

    @property
    def expression(self) -> str:
        """The function as an expression of the grammar (``manifest.model.derived``)."""
        return unparse(self.node())

    def function_text(self) -> str:
        if self.scale == 1.0 and not self.rounds:
            return "a copy"
        parts = []
        if self.scale != 1.0:
            parts.append(f"times {self.scale:g}")
        if self.rounds:
            parts.append(f"rounded to {self.decimals} decimals")
        return "a copy " + " and ".join(parts)

    def transform(self) -> TransformSpec:
        """The ``copy`` transform of a near-copy."""
        from ectype.profiling.structure import copy_name

        params: dict[str, Any] = {"latent": copy_name(self.column), "source": "near_copy"}
        if self.scale != 1.0:
            params["scale"] = int(self.scale) if self.scale >= 1 else self.scale
        if self.rounds:
            params["decimals"] = int(self.decimals or 0)
        return TransformSpec(kind="copy", target=self.column, inputs=[self.base],
                             params=params)

    def note(self, policy: DisclosurePolicySpec | str | None = None) -> str:
        pol = resolve_policy(policy)
        if self.computed:
            text = f"computed from {self.base!r} (copy): {self.expression}"
            if self.exceptions:
                text += "; " + tolerance.note(self.verdict, pol, breaks="are not a copy")
            return text
        # stored counts (ADR-0031): the rows compared and the share that agrees
        compared = stored_count(self.compared, self.rows, pol)
        share = float(coarsen(stored_rate(self.agreement, self.compared, pol), pol))
        text = (f"a near-copy of {self.base!r} ({self.function_text()}): equal on "
                f"{share:.1%} of the {compared} source rows where either is filled; "
                f"where it differs its value is modeled (hidden column "
                f"{self.transform().params['latent']}), and about that share of generated "
                f"rows differ")
        empty = stored_count(self.target_only_nulls, self.rows, pol)     # R6
        if empty:
            text += (f"; {empty} rows where it is empty and "
                     f"{self.base!r} is not are generated as copies")
        return text

    def record(self, policy: DisclosurePolicySpec) -> dict[str, Any]:
        out: dict[str, Any] = {
            "column": self.column, "base": self.base,
            "form": "computed" if self.computed else "near_copy",
            "function": self.expression,
            "agreement": coarsen(stored_rate(self.agreement, self.compared, policy), policy),
            "chance_agreement": coarsen(self.chance, policy),
            "kappa": coarsen(self.kappa, policy),
            "rows": stored_count(self.compared, self.rows, policy),
            **self.verdict.record(policy)}
        if not self.computed:
            out["latent"] = self.transform().params["latent"]
        if stored_count(self.target_only_nulls, self.rows, policy):
            out["target_only_nulls"] = stored_count(self.target_only_nulls, self.rows, policy)
        return out


# ---------------------------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------------------------


def _family(col: ColumnSchema) -> str | None:
    if col.logical_type in _NUMERIC:
        return "num" if col.physical_dtype.startswith(("Int", "UInt", "Float")) else None
    if col.logical_type == LogicalType.DATETIME:
        return "d" if (col.is_date or col.datetime_unit == "d") else "us"
    if col.logical_type == LogicalType.CATEGORICAL:
        return "label"
    return None


def _decimals(col: ColumnSchema) -> int | None:
    if col.integer_valued:
        return 0
    return col.decimals


class _Values:
    """The candidate columns as floats (numbers, epochs; NaN: empty) or label codes over one
    dictionary (``-1``: empty, as floats with NaN), cached."""

    def __init__(self, df: pl.DataFrame, schemas: dict[str, ColumnSchema]) -> None:
        self.df = df
        self.schemas = schemas
        self._v: dict[str, np.ndarray] = {}
        self._labels: dict[str, int] = {}

    def get(self, name: str) -> np.ndarray:
        if name not in self._v:
            col = self.schemas[name]
            if _family(col) == "label":
                s = self.df.get_column(name).cast(pl.String, strict=False)
                codes = np.full(s.len(), np.nan)
                vals = s.to_list()
                for i, v in enumerate(vals):
                    if v is not None:
                        codes[i] = self._labels.setdefault(v, len(self._labels))
                self._v[name] = codes
            else:
                self._v[name] = np.asarray(column_to_values(self.df.get_column(name), col),
                                           dtype=np.float64)
        return self._v[name]


def _apply(x: np.ndarray, scale: float, decimals: int | None) -> np.ndarray:
    with np.errstate(all="ignore"):
        y = x * scale if scale != 1.0 else x
        return np.round(y, decimals) if decimals is not None else y


def _same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a == b) | (np.isnan(a) & np.isnan(b))


def _chance(fa: np.ndarray, b: np.ndarray, keep: np.ndarray) -> float:
    """Agreement of two independent draws from the marginals of ``fa`` and ``b`` (an empty
    cell is one more value) over the rows ``keep``."""
    x, y = fa[keep], b[keep]
    n = x.size
    if n == 0:
        return 0.0
    vx, cx = np.unique(np.where(np.isnan(x), np.inf, x), return_counts=True)
    vy, cy = np.unique(np.where(np.isnan(y), np.inf, y), return_counts=True)
    _, ix, iy = np.intersect1d(vx, vy, return_indices=True)
    return float((cx[ix] / n * cy[iy] / n).sum())


# ---------------------------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------------------------


def detect_copies(df: pl.DataFrame, columns: Sequence[ColumnSchema],
                  policy: DisclosurePolicySpec | str | None = None, *,
                  exclude: Sequence[str] = (), not_targets: Sequence[str] = (),
                  inputs: Sequence[str] = (),
                  edges: Mapping[str, Sequence[str]] | None = None,
                  modeled_pairs: Mapping[tuple[str, str], str] | None = None, seed: int = 0
                  ) -> tuple[list[Copy], dict[str, Any]]:
    """The copies of ``df`` (see the module docstring): computed copies and near-copies, one
    base per target, bases before targets, and a JSON-safe record of what was found and of
    the candidates refused.

    ``exclude``: columns that are neither base nor target (computed after decoding: functions,
    sums, declared derived columns, reference keys). ``not_targets``: columns that may be a
    base but not a target (computed or redrawn by a transform or an ordering). ``inputs``:
    columns used by a transform, an ordering or a sum, which a computed copy (evaluated after
    them) may not produce. ``edges``: for each column a transform or an ordering computes or
    redraws, the columns it depends on; a copy whose base depends on its target would close a
    cycle and is refused. ``modeled_pairs``: ``(base, target)`` pairs another relationship
    already models in a way that reproduces a copy (a difference whose gap is zero on the
    copied rows), with the reason a copy of that pair is refused."""
    pol = resolve_policy(policy)
    n = df.height
    diag: dict[str, Any] = {
        "applied": [], "not_selected": [],
        "thresholds": {**tolerance.thresholds(), "min_agreement": MIN_AGREEMENT,
                       "min_kappa": MIN_KAPPA, "min_distinct": MIN_DISTINCT,
                       "min_differing_rows": differing_floor(pol)}}
    skip = set(exclude)
    schemas = {c.name: c for c in columns
               if c.name in df.columns and c.role == Role.FEATURE
               and not c.name.startswith("__") and c.name not in skip
               and _family(c) is not None}
    few = count_minimum(pol)

    def n_distinct(s: pl.Series) -> int:
        """Distinct values of ``s``; under a minimum above 1 with ``m - 1`` rows taken away,
        the rarest first (ADR-0031, R3)."""
        if few <= 1:
            return int(s.drop_nulls().n_unique())
        # (unique_counts: a bare series of counts, so no result column can meet the
        # column's own name)
        return distinct_kept(s.drop_nulls().unique_counts().to_numpy(), pol)

    many = [name for name in schemas if n_distinct(df.get_column(name)) >= MIN_DISTINCT]
    if n < 2 or len(many) < 2:
        return [], diag
    vals = _Values(df, schemas)
    rng = stream(seed, "copies", "screen")
    idx = np.sort(rng.choice(n, size=min(SCREEN_ROWS, n), replace=False))
    groups: dict[str, list[str]] = {}
    for name in many:
        groups.setdefault(str(_family(schemas[name])), []).append(name)

    # -- screen: equality on a row sample, every direction and scale at once -------------------
    screened: list[tuple[str, str, float, int | None]] = []
    for fam, members in groups.items():
        if len(members) < 2:
            continue
        sample = np.column_stack([vals.get(m)[idx] for m in members])
        filled = ~np.isnan(sample)
        scales = SCALES if fam == "num" else (1.0,)
        for scale in scales:
            scaled = sample * scale if scale != 1.0 else sample
            by_dec: dict[int | None, np.ndarray] = {}
            for j, tgt in enumerate(members):
                dec = _decimals(schemas[tgt]) if fam == "num" else None
                if scale != 1.0 and dec is None:
                    continue                 # another unit is only read to the target's digits
                if dec not in by_dec:
                    by_dec[dec] = _apply(scaled, 1.0, dec)
                f = by_dec[dec]
                either = filled | filled[:, j:j + 1]
                same = (f == sample[:, j:j + 1]) & either
                share = same.sum(axis=0) / np.maximum(either.sum(axis=0), 1)
                for i in np.flatnonzero(share >= SCREEN_AGREEMENT):
                    if int(i) != j:
                        screened.append((members[int(i)], tgt, scale,
                                         dec if fam == "num" else None))
    if not screened:
        return [], diag
    tested = len(screened)

    # -- count on every row ----------------------------------------------------------------
    floor = differing_floor(pol)
    found: list[Copy] = []
    refused: dict[tuple[str, str], str] = {}
    best: dict[tuple[str, str], Copy] = {}
    none_of: dict[tuple[str, str], np.ndarray] = {}
    for base, tgt, scale, dec in screened:
        a, b = vals.get(base), vals.get(tgt)
        fa = _apply(a, scale, dec)
        same = _same(fa, b)
        either = ~(np.isnan(fa) & np.isnan(b))
        # fewer differing rows than the minimum are none (ADR-0031, third form): every number
        # of the candidate (agreement, chance agreement, kappa, distinct values, empty cells)
        # reads the target as the copy on them
        differ = either & ~same
        none = np.zeros(n, dtype=bool)
        if 0 < int(differ.sum()) < few:
            none = differ
        elif few > 1:
            # so are fewer than m rows whose target is empty where f(base) is not (R1): read
            # as copies, they decide neither the direction nor the numbers of the copy
            empty = np.isnan(b) & ~np.isnan(fa)
            if 0 < int(empty.sum()) < few:
                none = empty
        if none.any():
            b = np.where(none, fa, b)
            same = _same(fa, b)
            either = ~(np.isnan(fa) & np.isnan(b))
        compared = int(either.sum())
        agreeing = int((same & either).sum())
        if compared == 0 or agreeing / compared < MIN_AGREEMENT:
            continue
        kept_b = b[same & ~np.isnan(b)]
        if few <= 1:
            distinct = int(np.unique(kept_b).size)
        else:                                      # R3, as for the columns above
            distinct = distinct_kept(np.unique(kept_b, return_counts=True)[1], pol)
        chance = _chance(fa, b, either)
        cand = Copy(tgt, base, str(_family(schemas[tgt])), scale, dec, n, compared, agreeing,
                    chance, distinct, int((np.isnan(b) & ~np.isnan(fa)).sum()),
                    tolerance.Verdict("too_many", int((~same).sum()), n),
                    base_decimals=_decimals(schemas[base]))
        key = (base, tgt)
        if key in best and best[key].agreeing >= cand.agreeing:
            continue
        best[key] = cand
        none_of[key] = none
    contexts: list[tolerance.Context] = []

    def judge(wrong: np.ndarray | None, own: list[str]) -> tolerance.Verdict:
        """The dirty-row rule over the rows ``wrong``, with the isolation test of a row-level
        relationship (ADR-0015) over the pair and the table's other columns."""
        if wrong is None or not wrong.any():
            return tolerance.Verdict("exact", 0, n)
        if not contexts:
            contexts.append(tolerance.Context(df, columns, pol))
        return tolerance.judge(int(wrong.sum()), n,
                               lambda: contexts[0].scattered(wrong, own))

    for (base, tgt), cand in best.items():
        why = _evidence(cand, tested, pol)
        if why:
            refused[(base, tgt)] = why
            continue
        wrong = None
        if cand.exceptions:
            wrong = ~_same(_apply(vals.get(base), cand.scale, cand.decimals), vals.get(tgt))
            if none_of[(base, tgt)].any():
                wrong &= ~none_of[(base, tgt)]       # the rows that are none (above)
        cand.verdict = judge(wrong, [base, tgt])
        if cand.computed:
            # a computed copy is checked with the generator's own arithmetic: the expression
            # evaluated on the source rows (a rounded half may go the other way than numpy's)
            wrong_x = _expression_wrong(cand, df, schemas)
            if wrong_x is None:
                continue
            if none_of[(base, tgt)].any():
                wrong_x &= ~none_of[(base, tgt)]
            if wrong is None or int(wrong_x.sum()) != int(wrong.sum()):
                verdict = judge(wrong_x, [base, tgt])
                cand.verdict = verdict if verdict.holds else tolerance.Verdict(
                    "too_many", cand.exceptions, n)
        found.append(cand)

    # -- plan: one base per target, no chains ----------------------------------------------
    order = {c.name: i for i, c in enumerate(columns)}
    distinct_of = {name: df.get_column(name).drop_nulls().n_unique() for name in many}
    targets: dict[str, Copy] = {}
    bases: set[str] = set()
    blocked = set(not_targets)
    graph = {k: list(v) for k, v in (edges or {}).items()}

    def depends(name: str, on: str) -> bool:
        seen, stack = set(), [name]
        while stack:
            for nxt in graph.get(stack.pop(), ()):
                if nxt == on:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    def fineness(c: Copy) -> int:
        """Distinct values of the base; two columns whose counts differ by fewer than the
        minimum are equally fine (ADR-0031, third form: a few rows of new values decide no
        direction), and the table's order decides."""
        d_b, d_t = distinct_of[c.base], distinct_of.get(c.column, distinct_of[c.base])
        return min(d_b, d_t) if abs(d_b - d_t) < few else d_b

    found.sort(key=lambda c: (-c.agreeing, c.target_only_nulls, -fineness(c),
                              order.get(c.base, 0), order.get(c.column, 0)))
    for cand in found:
        key = (cand.base, cand.column)
        if cand.column in blocked:
            refused[key] = "the column is already computed or redrawn by another relationship"
            continue
        if (cand.base, cand.column) in (modeled_pairs or {}):
            refused[key] = (modeled_pairs or {})[(cand.base, cand.column)]
            continue
        if depends(cand.base, cand.column):
            refused[key] = (f"{cand.base!r} is computed from {cand.column!r} by another "
                            f"relationship: a copy would close a cycle")
            continue
        if cand.column in targets or cand.column in bases or cand.base in targets:
            continue                          # another copy of the pair, or a chain
        if cand.computed and cand.column in inputs:
            refused[key] = ("the column is an input of a transform, an ordering or a sum, "
                            "which run before a computed column")
            continue
        if not cand.computed:
            # the floor holds with m - 1 rows taken away (ADR-0031, R3), the empty targets'
            # allowance is never below m - 1 rows (R1), and the reasons quote stored counts
            # (R6); under ``research`` all three are as released
            if count_without(cand.differing, pol) < floor:
                head = f"{cand.differing} rows differ" if few <= 1 else "too few rows differ"
                refused[key] = (f"{head}: fewer than the {floor} a near-copy needs under the "
                                f"{pol.profile} policy ({DIFFERING_SUPPORT} x "
                                f"min_category_support)")
                continue
            allowed = max(tolerance.stray_limit(n), few - 1)
            if cand.target_only_nulls > allowed:
                head = (f"{cand.target_only_nulls} rows have" if few <= 1 else
                        "more rows than that have")
                refused[key] = (f"{head} an empty {cand.column!r} where {cand.base!r} is "
                                f"filled: more than a near-copy can keep ({allowed})")
                continue
        targets[cand.column] = cand
        bases.add(cand.base)
    out = [c for c in found if targets.get(c.column) is c]
    for c in out:
        diag["applied"].append(c.record(pol))
    diag["not_selected"] = [
        {"column": tgt, "base": base, "reason": why}
        for (base, tgt), why in sorted(refused.items())
        if tgt not in targets and not (tgt in bases and why.startswith("the column is"))]
    return out, diag


def _expression_wrong(c: Copy, df: pl.DataFrame, schemas: dict[str, ColumnSchema]
                      ) -> np.ndarray | None:
    """Rows on which the computed copy's expression, evaluated as the generator evaluates
    it, does not give the target's value (``None`` when it does not compile)."""
    from ectype.fingerprint.expressions import check, to_polars

    try:
        check(c.expression, schemas)
        got = df.select(to_polars(c.node(), schemas).alias("r")).to_series()
        want = df.get_column(c.column)
        if c.family == "num":
            a, b = got.cast(pl.Float64).fill_nan(None), want.cast(pl.Float64).fill_nan(None)
        elif c.family == "label":
            a, b = got.cast(pl.String), want.cast(pl.String)
        else:
            a, b = got.cast(want.dtype), want
    except Exception:  # noqa: BLE001 - a copy that does not compile is no computed copy
        return None
    return np.asarray(a.ne_missing(b).to_numpy(), dtype=bool)


def _evidence(c: Copy, tested: int, policy: DisclosurePolicySpec | None = None) -> str:
    """Why ``c`` is not evidence of a copy (empty when it is). Under a ``policy`` whose count
    minimum is above 1 the texts quote no count and the share of agreeing rows as the share of
    its stored count (ADR-0031, R6); otherwise as released."""
    stored = policy is not None and count_minimum(policy) > 1
    agreement = (float(coarsen(stored_rate(c.agreement, c.compared, policy), policy))
                 if stored and policy is not None else c.agreement)
    if c.agreement < MIN_AGREEMENT:
        return f"a copy on {agreement:.1%} of the rows only"
    if c.distinct < MIN_DISTINCT:
        held = ("fewer distinct values than " if stored else
                f"{c.distinct} distinct values (fewer than ")
        return (f"the agreeing rows hold {held}{MIN_DISTINCT}{'' if stored else ')'}: a "
                f"dependence of few values is the joint model's")
    if c.kappa < MIN_KAPPA:
        return (f"agreement {agreement:.1%} is close to what the marginals give by chance "
                f"({c.chance:.1%})")
    p = float(stats.binom.sf(c.agreeing - 1, c.compared, min(max(c.chance, 1e-12), 1.0)))
    c.confidence = 1.0 - min(1.0, p * max(tested, 1))
    if c.confidence < MIN_CONFIDENCE:
        return f"the agreement could be chance (confidence {c.confidence:.3f})"
    if not math.isfinite(c.kappa):
        return "no agreement to measure"
    return ""
