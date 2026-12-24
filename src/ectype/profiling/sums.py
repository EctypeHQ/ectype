"""Totals and their parts (format 0.4, ADR-0014).

Tables of counts and amounts are full of sums: a population and its age bands, residents by
sex and by payer, a subtotal and its lines, percentages that add up to 100. Modeled as
separate columns the parts do not add up, and what a joint model keeps of their dependence is
far less than the arithmetic that ties them. This module finds such sums, decides which side
of each is computed, and computes it after decoding, so the sum holds on every generated row.

A sum is recorded in ``manifest.model.sums`` as a
:class:`~ectype.fingerprint.schema.SumSpec`, in one of three modes. In the first two the total
is generated first (it is modeled, or computed by another sum) and allocated to the parts by a
*composition*, a weight per part; the weights of a row are scaled to add up to 1 and the total
is allocated in whole units by the largest-remainder rule (:func:`allocate`), so parts that are
whole numbers in the source are whole numbers that add up, and a weight of zero stays a part of
zero.

``split``
    The weight of a part is its *share* of the total, a hidden column (:func:`share_name`,
    ``__share__<part>``) that is modeled in place of the part: it has the marginal, the
    encoding, the missingness indicator and the slot in the joint model, so the composition
    keeps its dependence on every other column (a facility's payer mix depends on its type),
    and the part has none. That every part scales with the total then holds by construction,
    whatever the joint model keeps. Used with the chain copula for parts whose values mostly
    repeat (small counts, many zeros: :data:`MIN_REPEATED`), where it was measured to help
    (:meth:`_Planner.compose`).
``scale``
    The parts stay modeled columns and their decoded values are the weights: each part keeps
    the model it would have without the sum (its marginal, its place in the joint model), and
    the correction is small as long as the joint model holds the dependence between the parts
    and the total. Used everywhere else.
``sum``
    The total is computed from its parts (``total = sum(sign * part)``) and has no marginal.
    Used where a composition does not exist (a part can be negative: an allowance stored as
    a negative line) or where the parts are already computed (the second margin of a two-way
    table), and only when the total keeps its distribution that way
    (:func:`sum_dependence`).

Detection (:func:`plan_sums`)
-----------------------------
Candidates are the numeric feature columns. A relation ``T = P1 + ... + Pk`` is *accepted*
(:class:`_Table.measure`) when

* it is supported by at least :data:`MIN_SUPPORT` rows in which the columns are present and
  not all zero, and it holds on them by the rule every relationship is held to
  (:mod:`ectype.profiling.tolerance`, ADR-0015): at most :data:`MAX_VIOLATION` of those rows
  break it wherever they are, or up to ``tolerance.DIRTY`` of them when the rows are
  isolated (not gathered in a stretch of one of its columns, in the rows where some other
  numeric column is filled, which would be a part the sum leaves out, or in a category of
  another column). Whole numbers must add up exactly; decimal columns that do not are given
  the rounding of each term (half a unit of its last decimal), which is how published shares
  add up to 99.9;
* the total takes at least :data:`MIN_TOTAL_DISTINCT` values, and the relation fails on most
  rows once the total (for a constant total: the most variable part) is shuffled across rows
  (:data:`MAX_SHUFFLED_HOLD`). Columns that are merely correlated, or that agree because all
  of them are almost always zero, do not pass;
* at most :data:`MAX_NULL_MISMATCH` of the rows have one of its columns missing next to
  another that is present (if need be with the empty cells of a column that has no zero
  counted as zeros), and every part is non-zero in at least ``min_category_support`` rows.

The search is linear algebra on a row sample (:data:`SEARCH_ROWS` rows, each scaled by its
total), then an exact count on every row. For a total ``T`` the least-squares solution of
``T = sum(beta * candidate)`` is computed; when the candidates are independent it is the
0/1 vector of the parts. When they are not (several partitions of one total, nested totals),
the largest candidate that leaves a non-negative remainder still in the span of the others
is taken and the remainder is searched in turn (:meth:`_Search.solve`). The number of
least-squares problems per table is capped (:data:`MAX_SOLVES`).

Not every sum that holds can be computed: a column is computed once, and nothing may depend
on itself. Columns are visited as totals from the smallest to the largest
(:meth:`_Planner.visit`):

1. **Compositions.** Every partition of the total among the columns nothing computes yet
   becomes a composition (``split`` or ``scale``): several partitions of one total stay
   consistent with it, and a part that was divided earlier keeps its parts (nested totals).
2. **Sums.** A total without such a partition is expressed over the *leaves* (columns that
   are not the total of an adopted sum) and computed from them: the second margin of a
   two-way table, a subtotal of a statement. When several sets of leaves add up to it, the
   choice waits for the end of the pass and follows the largest tree of compositions
   (:meth:`_Planner.resolve`). A difference between columns that are never negative is not
   computed: it could come out negative.

Then sets of columns that add up to 100 or to 1 are searched among the columns left
(:meth:`_Planner.constants`), and every total is searched once more among all columns, so
that a sum that holds and is neither adopted nor implied by the adopted ones is reported
(:meth:`_Planner.review`, ``not_enforced``). A declared sum (a confirmed hard constraint
``total == a + b + c``, :func:`sum_form`) is adopted before any detection, in every mode but
``"off"``; the columns of a confirmed ordering or identity are left to the transform of that
constraint.

Fit and generation
------------------
:func:`sums_working` replaces, in the working frame the models are fitted on, each computed
column by its share (or drops it). A share is unknown where the total is null or zero; those
rows get a value drawn from the observed shares, so the share's missingness indicator means
"the part is missing although the total is present". :func:`apply_sums` computes the columns
after decoding, transforms, orderings and calendars. A part whose weight is missing is null
and keeps its mean share of the total (a suppressed cell); a total of a composition that is
below zero is raised to zero. :func:`sum_hold` counts on any table how often a recorded sum
holds (the validator's ``sums`` check).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from ectype.errors import FingerprintError
from ectype.fingerprint.disclosure import (
    allowed_strays,
    coarsen,
    count_minimum,
    count_without,
    distinct_kept,
    few,
    rank_only,
    resolve_policy,
    stored_count,
)
from ectype.fingerprint.expressions import Binary, Call, Column, Literal, Node, Unary, parse
from ectype.fingerprint.schema import (
    ColumnSchema,
    ConstraintSpec,
    DisclosurePolicySpec,
    SumSpec,
)
from ectype.io.values import column_to_values, values_to_column
from ectype.profiling import tolerance as _tolerance
from ectype.types import Enforcement, LogicalType, Role, Severity

if TYPE_CHECKING:
    from ectype.profiling.structure import WorkingFrame

__all__ = [
    "CONSTANTS",
    "MAX_PARTS",
    "MAX_SHUFFLED_HOLD",
    "MAX_SOLVES",
    "MAX_VIOLATION",
    "MIN_REPEATED",
    "MIN_SUPPORT",
    "MIN_TOTAL_DISTINCT",
    "MODES",
    "ROUNDINGS",
    "SEARCH_ROWS",
    "SHARE_JOINTS",
    "SHARE_PREFIX",
    "allocate",
    "apply_sums",
    "check_sums",
    "computed_columns",
    "order_sums",
    "plan_sums",
    "scaled_columns",
    "share_name",
    "share_schemas",
    "sum_columns",
    "sum_dependence",
    "sum_form",
    "sum_hold",
    "sum_text",
    "sums_forward",
    "sums_working",
]

#: prefix of the hidden column that models the share of a part in its total
SHARE_PREFIX = "__share__"
#: prefix of the hidden column that models a column as a multiple of another (``ratio``,
#: ADR-0023)
RATIO_PREFIX = "__ratio__"
MODES = ("split", "scale", "sum", "ratio")
ROUNDINGS = ("exact", "independent")
#: largest share of the supporting rows that may break a detected sum wherever they are (the
#: shared rule of ``profiling.tolerance``, which also allows ``tolerance.DIRTY`` of isolated
#: rows)
MAX_VIOLATION = _tolerance.STRAY
#: a sum needs this many rows in which its columns are present and not all zero
MIN_SUPPORT = 30
#: a detected total takes at least this many distinct values
MIN_TOTAL_DISTINCT = 10
#: a detected sum has at most this many parts
MAX_PARTS = 48
#: at most this many partitions of one total are searched
MAX_PARTITIONS = 8
#: rows of the sample the linear search runs on (the acceptance count uses every row)
SEARCH_ROWS = 1000
#: least-squares problems solved per table, at most
MAX_SOLVES = 4000
#: ... and per search of one total
MAX_NODES = 80
#: totals of a set of shares that are searched for (percentages, proportions)
CONSTANTS = (100.0, 1.0)
#: largest share of rows in which a column of a sum is missing while another is present
MAX_NULL_MISMATCH = 0.01
#: a detected sum may hold on at most this share of the rows once its total is shuffled
MAX_SHUFFLED_HOLD = 0.2
#: a part is added to a found sum when it repairs at least this many rows that break it (and
#: at least ``min_category_support`` rows)
MIN_PART_ROWS = 3
#: with a joint model in :data:`SHARE_JOINTS`, the parts of a composition are modeled through
#: their shares (``split``) when the values of the typical part mostly repeat: among
#: :data:`SEARCH_ROWS` sampled rows, at least this share of the values of the median part
#: occur more than once. Otherwise the parts are modeled themselves and scaled to the total
#: (``scale``)
MIN_REPEATED = 0.8
#: joint models for which shares were measured to beat scaled parts on repetitive parts
SHARE_JOINTS = ("chain_copula",)
#: a value is far when it is beyond this many times the ``m``-th largest of its column (in
#: size): its row takes no part in the search, whose least squares one such row can turn
FAR = 3.0
_NUMERIC = (LogicalType.CONTINUOUS, LogicalType.DISCRETE)
_REL = 1e-9


def share_name(part: str) -> str:
    """Name of the hidden column that models the share of ``part`` in its total."""
    return f"{SHARE_PREFIX}{part}"


def n_latents(n_parts: int) -> int:
    """Shares a ``split`` of ``n_parts`` parts models: none for a copy, one for a pair (the
    second part is the remainder), one per part otherwise."""
    return 0 if n_parts <= 1 else (1 if n_parts == 2 else n_parts)


def computed_columns(sums: Sequence[SumSpec]) -> list[str]:
    """The columns the sums compute (parts of a ``split``, the total of a ``sum``): they have
    no marginal and no slot in the joint model."""
    out: list[str] = []
    for s in sums:
        if s.mode in ("split", "ratio"):
            out += list(s.parts)
        elif s.mode == "sum" and s.total:
            out.append(s.total)
    return out


def scaled_columns(sums: Sequence[SumSpec]) -> list[str]:
    """The parts of the ``scale`` sums: modeled columns whose decoded values are scaled to add
    up to their total."""
    return [p for s in sums if s.mode == "scale" for p in s.parts]


def sum_columns(sums: Sequence[SumSpec]) -> list[str]:
    """Every column that takes part in a sum, computed or not."""
    out: dict[str, None] = {}
    for s in sums:
        for c in ([s.total] if s.total else []) + list(s.parts):
            out[c] = None
    return list(out)


def _inputs(s: SumSpec) -> list[str]:
    if s.mode in ("split", "scale", "ratio"):
        return [s.total] if s.total else []
    return list(s.parts)


def _outputs(s: SumSpec) -> list[str]:
    if s.mode in ("split", "scale", "ratio"):
        return list(s.parts)
    return [s.total] if s.total else []


def _signs(s: SumSpec) -> list[int]:
    return [int(x) for x in s.signs] if s.signs else [1] * len(s.parts)


def sum_text(s: SumSpec) -> str:
    """``total = a + b - c`` (or ``100 = a + b``), for messages and reports; a ``ratio`` is
    ``part = total * ratio``."""
    if s.mode == "ratio":
        return f"{', '.join(s.parts)} = {s.total} * ratio"
    terms = ""
    for sign, part in zip(_signs(s), s.parts):
        terms += (" - " if sign < 0 else (" + " if terms else "")) + part
    left = s.total if s.total is not None else f"{float(s.constant or 0.0):g}"
    return f"{left} = {terms}"


def share_schemas(sums: Sequence[SumSpec]) -> dict[str, ColumnSchema]:
    """The :class:`ColumnSchema` of every hidden share column, rebuilt from the specs alone: a
    ``Float64`` feature on ``[0, 1]``."""
    out: dict[str, ColumnSchema] = {}
    for s in sums:
        if s.mode == "ratio":
            for latent, part in zip(s.latents, s.parts):
                out[latent] = ColumnSchema(
                    name=latent, logical_type=LogicalType.CONTINUOUS, role=Role.FEATURE,
                    physical_dtype="Float64", min_value=0.0,
                    notes=[f"hidden ratio of {part!r} to {s.total!r}"])
            continue
        for latent, part in zip(s.latents, s.parts):
            out[latent] = ColumnSchema(
                name=latent, logical_type=LogicalType.CONTINUOUS, role=Role.FEATURE,
                physical_dtype="Float64", min_value=0.0, max_value=1.0,
                notes=[f"hidden share of {part!r} in "
                       f"{s.total if s.total is not None else s.constant!r}"])
    return out


def order_sums(sums: Sequence[SumSpec]) -> list[SumSpec]:
    """Topological order (a sum after the sums that compute its inputs), stable in the given
    order. Raises :class:`FingerprintError` on a cycle."""
    made_by: dict[str, int] = {}
    for i, s in enumerate(sums):
        for c in _outputs(s):
            made_by.setdefault(c, i)
    out: list[SumSpec] = []
    state: dict[int, int] = {}

    def visit(i: int) -> None:
        if state.get(i, 0) == 2:
            return
        if state.get(i, 0) == 1:
            raise FingerprintError(f"sums form a cycle through {sum_text(sums[i])!r}")
        state[i] = 1
        for c in _inputs(sums[i]):
            j = made_by.get(c)
            if j is not None and j != i:
                visit(j)
        state[i] = 2
        out.append(sums[i])

    for i in range(len(sums)):
        visit(i)
    return out


def check_sums(sums: Sequence[SumSpec], schemas: Mapping[str, ColumnSchema],
               computed_elsewhere: Sequence[str] = ()) -> list[str]:
    """Problems with recorded sums that make a fingerprint unusable by this engine: an unknown
    mode or rounding, a missing total, the wrong number of shares, unknown or non-numeric
    columns, a column computed twice (by two sums, or by a sum and a transform or derived
    column in ``computed_elsewhere``), or a cycle. Empty when everything is understood."""
    problems: list[str] = []
    made: set[str] = set(computed_elsewhere)
    latents: set[str] = set()
    for s in sums:
        what = f"sum {sum_text(s)!r}"
        if s.mode not in MODES:
            problems.append(f"{what}: unknown mode {s.mode!r} (this engine supports "
                            f"{list(MODES)})")
            continue
        if s.rounding not in ROUNDINGS:
            problems.append(f"{what}: unknown rounding {s.rounding!r} (this engine supports "
                            f"{list(ROUNDINGS)})")
        if (s.total is None) == (s.constant is None):
            problems.append(f"{what}: exactly one of total and constant must be given")
        if s.total is None and s.mode == "sum":
            problems.append(f"{what}: a sum that computes its total needs a total column")
        if not s.parts or len(set(s.parts)) != len(s.parts) or s.total in s.parts:
            problems.append(f"{what}: the parts must be distinct columns other than the total")
            continue
        if s.signs and (len(s.signs) != len(s.parts) or any(x not in (1, -1) for x in s.signs)):
            problems.append(f"{what}: signs must be 1 or -1, one per part")
        if s.decimals is not None and (isinstance(s.decimals, bool) or s.decimals < 0):
            problems.append(f"{what}: decimals must be null or a non-negative integer")
        if not (math.isfinite(s.tolerance) and s.tolerance >= 0):
            problems.append(f"{what}: tolerance must be a non-negative number")
        names = ([s.total] if s.total is not None else []) + list(s.parts)
        for name in names:
            col = schemas.get(name)
            if col is None:
                problems.append(f"{what}: unknown column {name!r}")
            elif col.logical_type not in _NUMERIC:
                problems.append(f"{what}: column {name!r} is not numeric")
        if any(c not in names for c in s.zero_as_null):
            problems.append(f"{what}: zero_as_null names a column that is not in the sum")
        if s.mode == "scale":
            if any(x < 0 for x in _signs(s)):
                problems.append(f"{what}: the parts of a scaled sum cannot be subtracted")
            if s.latents:
                problems.append(f"{what}: only a split has share columns")
            if s.fallback and (len(s.fallback) != len(s.parts)
                               or any(not (math.isfinite(x) and x >= 0) for x in s.fallback)):
                problems.append(f"{what}: fallback must be one non-negative weight per part")
        elif s.mode == "split":
            if any(x < 0 for x in _signs(s)):
                problems.append(f"{what}: the parts of a split cannot be subtracted")
            want = n_latents(len(s.parts))
            if len(s.latents) != want:
                problems.append(f"{what}: a split of {len(s.parts)} part(s) has {want} "
                                f"share column(s), got {len(s.latents)}")
            for latent in s.latents:
                if (not latent.startswith(SHARE_PREFIX) or latent in schemas
                        or latent in latents):
                    problems.append(f"{what}: share column name {latent!r} must be unique, "
                                    f"start with {SHARE_PREFIX!r} and not name a source column")
                latents.add(latent)
            if s.fallback and (len(s.fallback) != len(s.parts)
                               or any(not (math.isfinite(x) and x >= 0) for x in s.fallback)):
                problems.append(f"{what}: fallback must be one non-negative weight per part")
        elif s.mode == "ratio":
            if s.total is None or len(s.parts) != 1 or any(x < 0 for x in _signs(s)):
                problems.append(f"{what}: a ratio has a total column and one part")
            if len(s.latents) != 1 or not s.latents[0].startswith(RATIO_PREFIX) \
                    or s.latents[0] in schemas or s.latents[0] in latents:
                problems.append(f"{what}: a ratio has one hidden column whose name is unique, "
                                f"starts with {RATIO_PREFIX!r} and names no source column")
            latents.update(s.latents)
        elif s.latents:
            problems.append(f"{what}: only a split has share columns")
        for c in _outputs(s):
            if c in made:
                problems.append(f"{what}: column {c!r} is computed more than once")
            made.add(c)
    if not problems:
        try:
            order_sums(sums)
        except FingerprintError as exc:
            problems.append(str(exc))
    return problems


# ---------------------------------------------------------------------------------------------
# Value-space application
# ---------------------------------------------------------------------------------------------


def allocate(total: np.ndarray, weights: np.ndarray, decimals: int) -> np.ndarray:
    """Split each ``total`` over the columns of ``weights`` (rows that add up to 1) in whole
    units of ``10 ** -decimals``, by the largest-remainder rule: every part gets the whole
    units of its exact share and the units left go to the largest fractional parts (ties to
    the earlier part). The parts of a row add up to its total exactly, a weight of zero gets
    nothing, and a negative total is allocated as its absolute value with the sign put back.
    A row whose total is NaN is NaN."""
    total = np.asarray(total, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    out = np.full(w.shape, np.nan)
    ok = np.isfinite(total)
    if not ok.any():
        return out
    scale = 10.0 ** int(decimals)
    units = np.rint(total[ok] * scale)
    mag = np.abs(units)
    raw = mag[:, None] * w[ok]
    base = np.floor(raw + 1e-9)
    left = np.clip(np.rint(mag - base.sum(axis=1)), 0, w.shape[1])
    frac = raw - base
    order = np.argsort(-frac, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(w.shape[1]), order.shape), axis=1)
    out[ok] = (base + (rank < left[:, None])) * np.sign(units)[:, None] / scale
    return out


def _numbers(df: pl.DataFrame, name: str, schemas: Mapping[str, ColumnSchema]) -> np.ndarray:
    col = schemas.get(name)
    s = df.get_column(name)
    if col is None or col.logical_type not in _NUMERIC:
        return np.asarray(s.cast(pl.Float64, strict=False).fill_null(np.nan).to_numpy(),
                          dtype=np.float64)
    return np.asarray(column_to_values(s, col), dtype=np.float64)


def _total_values(df: pl.DataFrame, s: SumSpec, schemas: Mapping[str, ColumnSchema]
                  ) -> np.ndarray:
    if s.total is None:
        return np.full(df.height, float(s.constant or 0.0))
    t = _numbers(df, s.total, schemas)
    if s.total in s.zero_as_null:
        t = np.where(np.isnan(t), 0.0, t)
    return t


def _part_values(df: pl.DataFrame, s: SumSpec, schemas: Mapping[str, ColumnSchema]
                 ) -> np.ndarray:
    cols = []
    for part in s.parts:
        p = _numbers(df, part, schemas)
        if part in s.zero_as_null:
            p = np.where(np.isnan(p), 0.0, p)
        cols.append(p)
    return np.column_stack(cols) if cols else np.zeros((df.height, 0))


def _weights(df: pl.DataFrame, s: SumSpec) -> tuple[np.ndarray, np.ndarray]:
    """The weights of a split's parts on each row (rows add up to 1) and the mask of the
    parts that are missing (their share is null)."""
    n, k = df.height, len(s.parts)
    if s.mode == "scale":
        shares = np.column_stack([
            np.asarray(df.get_column(c).cast(pl.Float64, strict=False).fill_null(np.nan)
                       .to_numpy(), dtype=np.float64) for c in s.parts])
        missing = np.isnan(shares)
        for j, part in enumerate(s.parts):
            if part in s.zero_as_null:
                missing[:, j] = False
        shares = np.where(np.isnan(shares) & ~missing, 0.0, shares)
    elif k == 1:
        return np.ones((n, 1)), np.zeros((n, 1), dtype=bool)
    else:
        shares = np.column_stack([
            np.asarray(df.get_column(c).cast(pl.Float64).fill_null(np.nan).to_numpy(),
                       dtype=np.float64) for c in s.latents])
        missing = np.isnan(shares)
    fb = np.asarray(s.fallback if len(s.fallback) == k else np.full(k, 1.0 / k),
                    dtype=np.float64)
    fb = fb / fb.sum() if fb.sum() > 0 else np.full(k, 1.0 / k)
    if k == 2 and s.mode == "split":
        first = np.clip(np.where(missing[:, 0], fb[0], shares[:, 0]), 0.0, 1.0)
        return np.column_stack([first, 1.0 - first]), np.column_stack(
            [missing[:, 0], np.zeros(n, dtype=bool)])
    w = np.clip(np.where(missing, 0.0, shares), 0.0, None)
    tot = w.sum(axis=1)
    empty = tot <= 0
    if empty.any():
        alt = np.where(missing[empty], 0.0, fb[None, :])
        flat = alt.sum(axis=1) <= 0
        alt[flat] = np.where(missing[empty][flat], 0.0, 1.0)
        w[empty] = alt
        tot = w.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(tot[:, None] > 0, w / tot[:, None], 0.0)
    # a missing part (a suppressed cell) holds its mean share of the total: the parts that
    # are present add up to the rest
    hidden = np.where(missing, fb[None, :], 0.0)
    held = np.minimum(hidden.sum(axis=1), 0.9)
    partial = missing.any(axis=1) & ~missing.all(axis=1)
    if partial.any():
        scale = np.where(hidden.sum(axis=1) > 0, held / np.maximum(hidden.sum(axis=1), 1e-300),
                         0.0)
        w[partial] = (w[partial] * (1.0 - held[partial])[:, None]
                      + hidden[partial] * scale[partial][:, None])
    return w, missing


def _split_values(df: pl.DataFrame, s: SumSpec, schemas: Mapping[str, ColumnSchema]
                  ) -> np.ndarray:
    t = _total_values(df, s, schemas)
    w, missing = _weights(df, s)
    if s.rounding == "exact" and s.decimals is not None:
        vals = allocate(t, w, int(s.decimals))
    else:
        vals = t[:, None] * w
    vals[missing] = np.nan
    # every part of a row is missing (all shares null): nothing was allocated
    vals[missing.all(axis=1)] = np.nan
    return vals


def _floor_total(df: pl.DataFrame, s: SumSpec, schemas: Mapping[str, ColumnSchema]
                 ) -> pl.DataFrame:
    """The total of a composition is never negative (its parts are not): a generated total
    below zero, which the target of a ``difference`` transform can be, is raised to zero."""
    if s.total is None or s.total not in df.columns:
        return df
    t = _numbers(df, s.total, schemas)
    with np.errstate(invalid="ignore"):
        low = t < 0
    if not low.any():
        return df
    return df.with_columns(values_to_column(np.where(low, 0.0, t), schemas[s.total])
                           .alias(s.total))


def apply_sums(df: pl.DataFrame, sums: Sequence[SumSpec],
               schemas: Mapping[str, ColumnSchema]) -> pl.DataFrame:
    """Compute what each sum computes, in the given (topological) order: the parts of a
    ``split`` from its total and the hidden shares, the parts of a ``scale`` from its total
    and their own decoded values, the total of a ``sum`` from its parts. A column that is
    already in ``df`` (other than the parts of a ``scale``), or whose inputs are not, is left
    alone; the hidden share columns are kept (drop them by name, as
    ``StructuredEncoder.decode`` does). The total of a composition that is below zero is
    raised to zero first, unless a ``sum`` computes it (it is then what its parts add up to,
    and is allocated with its sign)."""
    added_up = {s.total for s in sums if s.mode == "sum"}
    for s in sums:
        if s.mode not in ("sum", "ratio") and s.total not in added_up:
            df = _floor_total(df, s, schemas)
    for s in sums:
        if s.mode == "ratio":
            df = _apply_ratio(df, s, schemas)
            continue
        if s.mode == "sum":
            if s.total is None or s.total in df.columns or \
                    any(p not in df.columns for p in s.parts):
                continue
            vals = _part_values(df, s, schemas) @ np.asarray(_signs(s), dtype=np.float64)
            if s.decimals is not None:
                vals = np.round(vals, int(s.decimals))
            if s.total in s.zero_as_null:
                vals = np.where(vals == 0, np.nan, vals)
            df = df.with_columns(values_to_column(vals, schemas[s.total]).alias(s.total))
            continue
        needed = list(s.latents) + ([s.total] if s.total is not None else [])
        if s.mode == "scale":
            # the decoded parts are the weights: scaled in place (a no-op once they add up)
            if any(c not in df.columns for c in [*needed, *s.parts]):
                continue
        elif all(p in df.columns for p in s.parts) or any(c not in df.columns for c in needed):
            continue
        if s.total not in added_up:
            df = _floor_total(df, s, schemas)
        vals = _split_values(df, s, schemas)
        new = []
        for j, part in enumerate(s.parts):
            if part in df.columns and s.mode != "scale":
                continue
            v = vals[:, j]
            if part in s.zero_as_null:
                v = np.where(v == 0, np.nan, v)
            new.append(values_to_column(v, schemas[part]).alias(part))
        df = df.with_columns(new)
    return df


def _apply_ratio(df: pl.DataFrame, s: SumSpec, schemas: Mapping[str, ColumnSchema]
                 ) -> pl.DataFrame:
    """``part = total * ratio`` (ADR-0023): the part is written on its own lattice
    (``io.values``); a total of zero gives a part of zero, a missing ratio or total a missing
    part."""
    part, latent = s.parts[0], s.latents[0]
    if part in df.columns or latent not in df.columns or s.total not in df.columns:
        return df
    t = _total_values(df, s, schemas)
    r = np.asarray(df.get_column(latent).cast(pl.Float64).fill_null(np.nan).to_numpy(),
                   dtype=np.float64)
    with np.errstate(invalid="ignore"):
        vals = np.where(t == 0, 0.0, t * np.clip(r, 0.0, None))
    return df.with_columns(values_to_column(vals, schemas[part]).alias(part))


def sums_forward(df: pl.DataFrame, sums: Sequence[SumSpec],
                 schemas: Mapping[str, ColumnSchema]
                 ) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    """Add every hidden share ``part / total`` as a ``Float64`` column, clipped to ``[0, 1]``
    and null where the part is null. Where the total is null or zero the share is unknown: it
    is null too, and the returned masks (per share column) mark those rows."""
    unknown: dict[str, np.ndarray] = {}
    new = []
    for s in sums:
        if s.mode == "ratio" and s.latents and s.total is not None:
            part, latent = s.parts[0], s.latents[0]
            t = (_total_values(df, s, schemas) if s.total in df.columns
                 else np.full(df.height, np.nan))
            p = _numbers(df, part, schemas) if part in df.columns else np.full(df.height, np.nan)
            known = np.isfinite(t) & (t > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                r = np.where(known, np.clip(p / np.where(known, t, 1.0), 0.0, None), np.nan)
                # a negative part has no ratio, as an empty one has none: a detected family
                # holds only fewer than m such rows, which are none for it (ADR-0031, R1;
                # ratios.plan_ratios)
                r = np.where(p < 0, np.nan, r)
            unknown[latent] = ~known
            new.append(pl.Series(latent, r, dtype=pl.Float64).fill_nan(None))
            continue
        if s.mode != "split" or not s.latents:
            continue
        have = s.total is None or s.total in df.columns
        t = _total_values(df, s, schemas) if have else np.full(df.height, np.nan)
        known = np.isfinite(t) & (t != 0)
        for latent, part in zip(s.latents, s.parts):
            if part in df.columns:
                p = _numbers(df, part, schemas)
                if part in s.zero_as_null:
                    p = np.where(np.isnan(p), 0.0, p)
            else:
                p = np.full(df.height, np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                share = np.where(known, np.clip(p / np.where(known, t, 1.0), 0.0, 1.0), np.nan)
            unknown[latent] = ~known
            new.append(pl.Series(latent, share, dtype=pl.Float64).fill_nan(None))
    return (df.with_columns(new) if new else df), unknown


def sums_working(working: WorkingFrame, df: pl.DataFrame, sums: Sequence[SumSpec],
                 schemas: Mapping[str, ColumnSchema], seed: int = 0) -> WorkingFrame:
    """The working frame of ``profiling.structure.working_frame`` with the sums applied: every
    computed column is replaced in place by its hidden share, or dropped when it has none. In
    ``encoded`` a share that is unknown (total null or zero) gets a value drawn from the
    observed shares, so that only a part that is missing next to a present total counts as a
    missing share."""
    from ectype.profiling.structure import WorkingFrame
    from ectype.rng import stream

    if not sums:
        return working
    made = set(computed_columns(sums))
    latent_of = {part: latent for s in sums for latent, part in zip(s.latents, s.parts)}
    lat = share_schemas(sums)
    shares, unknown = sums_forward(df.select(sum_columns(sums)), sums, schemas)
    frame = working.frame.with_columns([shares.get_column(c) for c in lat])
    encoded = working.encoded
    filled = []
    stats: dict[str, tuple[bool, float]] = {}
    for name in lat:
        vals = np.asarray(shares.get_column(name).fill_null(np.nan).to_numpy(), dtype=np.float64)
        obs = vals[np.isfinite(vals)]
        fill = unknown[name] & ~np.isfinite(vals)
        if fill.any() and obs.size:
            rng = stream(seed, "sums", "fill", name)
            vals = vals.copy()
            vals[fill] = rng.choice(obs, size=int(fill.sum()), replace=True)
        nulls = int(np.isnan(vals).sum())
        stats[name] = (nulls > 0, float(nulls / max(df.height, 1)))
        filled.append(pl.Series(name, vals, dtype=pl.Float64).fill_nan(None))
    encoded = encoded.with_columns(filled)
    columns: list[ColumnSchema] = []
    for c in working.columns:
        if c.name not in made:
            columns.append(c)
        elif c.name in latent_of:
            name = latent_of[c.name]
            columns.append(lat[name].model_copy(update={
                "nullable": stats[name][0], "null_fraction": stats[name][1]}))
    drop = [c for c in made if c in frame.columns]
    return WorkingFrame(frame.drop(drop), encoded.drop([c for c in made if c in encoded.columns]),
                        columns, working.clamped)


def sum_hold(df: pl.DataFrame, s: SumSpec, schemas: Mapping[str, ColumnSchema]
             ) -> tuple[int, int]:
    """``(rows, holding)``: the rows of ``df`` in which every column of the sum is present
    (an empty cell of a ``zero_as_null`` column is a zero) and not all are zero, and how many
    of them satisfy ``abs(total - sum(parts)) <= tolerance``. ``(0, 0)`` when a column is not
    in ``df``."""
    names = ([s.total] if s.total is not None else []) + list(s.parts)
    if s.mode == "ratio" or any(c not in df.columns for c in names):
        return 0, 0                      # a ratio adds nothing up: there is nothing to hold
    t = _total_values(df, s, schemas)
    parts = _part_values(df, s, schemas)
    with np.errstate(invalid="ignore"):
        resid = t - parts @ np.asarray(_signs(s), dtype=np.float64)
        complete = np.isfinite(resid)
        active = complete & ((t != 0) | (parts != 0).any(axis=1))
        size = np.abs(t) + np.abs(parts).sum(axis=1)
        ok = np.abs(resid) <= float(s.tolerance) + _REL * np.where(complete, size, 0.0)
    return int(active.sum()), int((active & ok).sum())


def sum_dependence(parts: np.ndarray, signs: Sequence[int], total: np.ndarray,
                   rng: np.random.Generator | None = None) -> dict[str, float]:
    """What computing ``total = sum(sign * part)`` would do to the total's distribution.

    A total that is computed has no marginal: it is whatever the generated parts add up to,
    and the dependence between the parts is left to the joint model. Parts that move together
    add up to the right total. A total that is a small difference of large parts (a margin),
    or that is empty exactly when all its parts are, comes out wrong by whatever the joint
    model misses.

    As :func:`~ectype.profiling.structure.gap_dependence` does for a difference, the parts are
    given the dependence rank correlations can carry (a Gaussian copula fitted to their normal
    scores), drawn anew with their own values, and added up; ``target_ks`` is the
    Kolmogorov-Smirnov distance between those totals and the real ones, and ``limit`` the
    largest distance with which the sum is computed
    (:func:`~ectype.profiling.structure.target_ks_limit`). Rows with a NaN are ignored (pass
    zeros for the empty cells that stand for zero)."""
    from scipy import special

    from ectype.profiling.structure import (
        DEPENDENCE_MAX_ROWS,
        _ks_distance,
        _normal_scores,
        target_ks_limit,
    )

    rng = np.random.default_rng(0) if rng is None else rng
    P = np.asarray(parts, dtype=np.float64)
    t = np.asarray(total, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(P).all(axis=1)
    P, t = P[ok], t[ok]
    if t.size > DEPENDENCE_MAX_ROWS // 2:
        keep = np.sort(rng.choice(t.size, size=DEPENDENCE_MAX_ROWS // 2, replace=False))
        P, t = P[keep], t[keep]
    n, k = P.shape
    out = {"rows": float(n), "target_ks": 0.0, "limit": target_ks_limit(n)}
    if n < 3 or k < 2:
        return out
    Z = np.column_stack([_normal_scores(P[:, j], rng) for j in range(k)])
    corr = np.nan_to_num(np.corrcoef(Z, rowvar=False), nan=0.0)
    np.fill_diagonal(corr, 1.0)
    values, vectors = np.linalg.eigh(corr)
    root = vectors * np.sqrt(np.clip(values, 0.0, None))
    ordered = np.sort(P, axis=0)
    weights = np.asarray(signs, dtype=np.float64)
    rebuilt = []
    for _ in range(2):
        u = special.ndtr(rng.standard_normal((n, k)) @ root.T)
        idx = np.minimum((u * n).astype(np.int64), n - 1)
        rebuilt.append(np.take_along_axis(ordered, idx, axis=0) @ weights)
    out["target_ks"] = _ks_distance(t, np.concatenate(rebuilt))
    return out


# ---------------------------------------------------------------------------------------------
# Declared sums
# ---------------------------------------------------------------------------------------------


def _terms(node: Node, sign: int = 1) -> list[tuple[int, str]] | None:
    """The signed columns of a chain ``a + b - c``; ``None`` when ``node`` is anything else."""
    if isinstance(node, Column):
        return [(sign, node.name)]
    if isinstance(node, Unary) and node.op == "-":
        return _terms(node.operand, -sign)
    if isinstance(node, Binary) and node.op in ("+", "-"):
        left = _terms(node.left, sign)
        right = _terms(node.right, sign if node.op == "+" else -sign)
        if left is None or right is None:
            return None
        return left + right
    return None


def _number(node: Node) -> float | None:
    if isinstance(node, Literal) and node.kind in ("int", "float"):
        return float(node.value)  # type: ignore[arg-type]
    return None


def sum_form(node: Node | str) -> tuple[str | None, float | None, list[tuple[int, str]]] | None:
    """``(total, constant, [(sign, part), ...])`` when ``node`` declares a sum: a column or a
    number on one side of ``==`` and a chain of added and subtracted columns on the other
    (``total == a + b + c``, ``a + b + c == 100``), or the tolerance form
    ``abs(total - (a + b + c)) <= tol``. Needs at least three distinct columns in all, or two
    for a constant total: ``c == a + b`` between three columns is the ``identity`` transform of
    ADR-0005. ``None`` otherwise."""
    if isinstance(node, str):
        node = parse(node)
    sides: list[tuple[Node, Node]] = []
    if isinstance(node, Binary) and node.op == "==":
        sides = [(node.left, node.right), (node.right, node.left)]
    elif isinstance(node, Binary) and node.op in ("<=", "<") and _number(node.right) is not None:
        lhs = node.left
        if isinstance(lhs, Call) and lhs.name == "abs" and len(lhs.args) == 1:
            inner = lhs.args[0]
            if isinstance(inner, Binary) and inner.op == "-":
                sides = [(inner.left, inner.right), (inner.right, inner.left)]
    for head, chain in sides:
        terms = _terms(chain)
        if terms is None or len({name for _, name in terms}) != len(terms):
            continue
        constant = _number(head)
        if isinstance(head, Column) and head.name not in {n for _, n in terms} \
                and len(terms) >= 3:
            return head.name, None, terms
        if constant is not None and len(terms) >= 2 and all(s > 0 for s, _ in terms):
            return None, constant, terms
    return None


# ---------------------------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------------------------


@dataclass
class _Relation:
    total: int | None                 # column index; None for a constant total
    constant: float | None
    parts: list[int]
    signs: list[int]
    stats: dict[str, Any] = field(default_factory=dict)
    mode: str = ""
    source: str = "detected"
    constraint: str | None = None


class _Table:
    """The numeric feature columns of a table as a matrix, with what the search needs to know
    about each."""

    def __init__(self, df: pl.DataFrame, columns: Sequence[ColumnSchema],
                 exclude: Sequence[str], policy: DisclosurePolicySpec | None = None) -> None:
        skip = set(exclude)
        self.schemas = {c.name: c for c in columns}
        self.context = _tolerance.Context(df, columns, policy)
        #: (ADR-0031) under a minimum above 1 the rows a sum leaves incomplete and the empty
        #: cells that make a column ``blank`` are stored counts: fewer than it decide nothing
        self.policy = policy
        self.minimum = count_minimum(resolve_policy(policy)) if policy is not None else 1
        self.names = [c.name for c in columns
                      if c.name in df.columns and c.name not in skip
                      and not c.name.startswith("__") and c.role == Role.FEATURE
                      and c.logical_type in _NUMERIC]
        self.index = {name: j for j, name in enumerate(self.names)}
        self.n = df.height
        p = len(self.names)
        self.V = np.empty((self.n, p), dtype=np.float64)
        for j, name in enumerate(self.names):
            self.V[:, j] = _numbers(df, name, self.schemas)
        self.null = np.isnan(self.V)
        self.X = np.where(self.null, 0.0, self.V)
        present = np.maximum((~self.null).sum(axis=0), 1)
        #: mean absolute value, an empty cell counted as zero: totals are visited in this order
        self.size = np.abs(self.X).mean(axis=0) if self.n else np.zeros(p)
        #: the rows any allowance of the search leaves standing: never fewer than m - 1
        #: (ADR-0031, R1)
        self.strays = allowed_strays(0, 0.0, policy)
        #: rows with a far value (:data:`FAR`), and the sizes with the ``m - 1`` most extreme
        #: values by rank only (fourth form); none, and the sizes as they are, under a
        #: minimum of 1
        self.far = np.zeros(self.n, dtype=bool)
        if self.n > self.strays > 0:
            assert policy is not None
            for j in range(p):
                v = np.abs(self.X[:, j])
                top = float(np.partition(v, self.n - 1 - self.strays)[self.n - 1 - self.strays])
                if top > 0:
                    self.far |= v > FAR * top
                    self.size[j] = float(np.abs(rank_only(self.X[:, j], policy)).mean())
        negative = (self.X < 0).sum(axis=0)
        # fewer than m negative values beside at least m others refuse nothing (R1); with
        # fewer than m others the test is as it was (the support side)
        self.nonneg = (negative <= _tolerance.STRAY * present) | np.array(
            [negative[j] <= self.strays and not few(int(present[j] - negative[j]), policy)
             for j in range(p)], dtype=bool)
        zeros = ((self.X == 0) & ~self.null).sum(axis=0)
        #: a column with empty cells and no zero: an empty cell may stand for zero
        nulls = self.null.sum(axis=0)
        #: the rows holding an empty cell of a column with fewer empty cells than the minimum
        #: (none as a stored count): left out of the search's rows, as such cells are left out
        #: of every step that judges rows (ADR-0031); none under a minimum of 1
        self.withheld = np.zeros(self.n, dtype=bool)
        if self.minimum > 1:
            assert self.policy is not None
            stored = np.array([stored_count(int(v), self.n, self.policy) for v in nulls])
            for k in np.flatnonzero((nulls > 0) & (stored == 0)):
                self.withheld |= self.null[:, k]
            nulls = stored
        #: fewer than m explicit zeros beside at least m empty cells are none (ADR-0031, R2;
        #: detectors B's place 5, with the trunk's stored count of the empty cells)
        self.blank = (nulls > 0) & ((zeros == 0) | np.array(
            [few(int(zeros[j]), policy) and not few(int(nulls[j]), policy)
             for j in range(p)], dtype=bool))
        # distinct values with m - 1 rows taken away (R3)
        self.distinct = np.array(
            [distinct_kept(np.unique(self.V[~self.null[:, j], j], return_counts=True)[1],
                           policy) for j in range(p)], dtype=int)
        self.integer = np.array([bool(self.schemas[c].integer_valued) for c in self.names])
        self.decimals: list[int | None] = [
            0 if self.schemas[c].integer_valued else self.schemas[c].decimals
            for c in self.names]

    def unit(self, j: int) -> float:
        d = self.decimals[j]
        return 0.0 if d is None else 10.0 ** -d

    def isolation(self, broken: np.ndarray, active: np.ndarray, cols: Sequence[int]
                  ) -> Callable[[], _tolerance.Isolation]:
        """The test of where the rows that break a sum over ``cols`` are, for
        ``tolerance.judge``: in a stretch of one of its own columns, in the rows where
        another numeric column of the table is filled (a part the sum leaves out), in a
        category or a stretch of another column of the table, or scattered."""
        def test() -> _tolerance.Isolation:
            own = [self.names[j] for j in cols]
            others = [j for j in range(len(self.names)) if j not in set(cols)]
            filled = (self.X[:, others] != 0) if others else None
            return self.context.scattered(
                broken, own, scope=active,
                ranges={self.names[j]: self.V[:, j] for j in cols},
                flags=None if filled is None else (
                    [f"the rows in which {self.names[j]!r} is filled" for j in others],
                    filled))
        return test

    def measure(self, total: int | None, constant: float | None, parts: Sequence[int],
                signs: Sequence[int], rng: np.random.Generator | None = None
                ) -> dict[str, Any]:
        """How well ``total = sum(sign * part)`` holds on every row: under the convention that
        an empty cell is missing, and, when too many rows are incomplete that way, under the
        convention that an empty cell of a column without zeros is a zero. The first that
        leaves few incomplete rows is reported. With ``rng`` (a detected sum) the rows that
        break it are judged by the shared rule and the coincidence guard runs; without it (a
        declared sum) they are only counted."""
        cols = list(parts) + ([total] if total is not None else [])
        best: dict[str, Any] = {}
        for zero in (False, True):
            if zero and not self.blank[cols].any():
                break
            blank = [j for j in cols if zero and self.blank[j]]
            null = self.null[:, cols].copy()
            for i, j in enumerate(cols):
                if j in blank:
                    null[:, i] = False
            scope = ~self.null[:, cols].all(axis=1)
            complete = ~null.any(axis=1) & scope
            n_scope, n_incomplete = int(scope.sum()), int((scope & ~complete).sum())
            incomplete = float(n_incomplete / max(n_scope, 1))
            # the rows with a column missing: the larger of the share and m - 1 rows (R1)
            few_incomplete = n_incomplete <= max(MAX_NULL_MISMATCH * n_scope, self.strays)
            P = self.X[:, list(parts)]
            t = self.X[:, total] if total is not None else np.full(self.n, float(constant or 0))
            resid = t - P @ np.asarray(signs, dtype=np.float64)
            active = complete & ((t != 0) | (P != 0).any(axis=1))
            support = int(active.sum())
            size = np.abs(t) + np.abs(P).sum(axis=1)
            exact = np.abs(resid) <= _REL * size
            limit = max(int(math.floor(MAX_VIOLATION * support)), self.strays)   # R1
            out: dict[str, Any] = {
                "support": support, "incomplete": incomplete, "limit": limit,
                "incomplete_rows": n_incomplete, "scope_rows": n_scope,
                "few_incomplete": few_incomplete,
                "zero_as_null": blank, "rounding": "exact", "tolerance": 0.0,
                "violations": int((active & ~exact).sum())}
            holds = exact
            whole = all(self.integer[j] for j in cols)
            if out["violations"] > limit and (not whole or total is None):
                tol = 0.5 * sum(self.unit(j) for j in cols)
                if tol > 0:
                    near = np.abs(resid) <= tol * (1 + 1e-9) + _REL * size
                    out.update(rounding="independent", tolerance=tol,
                               violations=int((active & ~near).sum()))
                    holds = near
            out["negative"] = int((active & holds & ((P < 0).any(axis=1) | (t < 0))).sum())
            # the rows the sum is fitted on (ADR-0031, R1): it holds on them, no member is
            # missing, and no member has a negative value its column's allowance leaves
            # standing; the rest are none. Used only under a minimum above 1
            stray = (self.X[:, cols] < 0) & self.nonneg[cols][None, :]
            out["fitted_rows"] = active & holds & ~stray.any(axis=1)
            # the support with m - 1 rows taken away (R3)
            fits = count_without(support, self.policy) >= MIN_SUPPORT and few_incomplete
            broken = active & ~holds
            verdict = _tolerance.judge(
                out["violations"], support,
                self.isolation(broken, active, cols) if fits and rng is not None else None)
            out["verdict"] = verdict
            out["violations"] = verdict.exceptions          # fewer than the minimum: none
            out["accepted"] = fits and verdict.holds
            if out["accepted"] and rng is not None:
                # the coincidence guard: shuffle the total (or the most variable part)
                idx = np.flatnonzero(active)
                moved = total if total is not None else int(
                    parts[int(np.argmax(self.X[np.ix_(idx, np.asarray(parts, dtype=np.intp))].std(axis=0)))])
                perm = rng.permutation(idx)
                delta = self.X[perm, moved] - self.X[idx, moved]
                shifted = resid[idx] + (delta if total is not None else -delta)
                tol = float(out["tolerance"])
                again = np.abs(shifted) <= tol * (1 + 1e-9) + _REL * size[idx]
                out["shuffled_hold"] = float(again.mean()) if idx.size else 1.0
                out["accepted"] = out["shuffled_hold"] <= MAX_SHUFFLED_HOLD
            if out["accepted"] or not best:
                best = out
            if out["accepted"] or few_incomplete:
                break
        return best


class _Search:
    """The linear search for the parts of one total on a row sample (rows scaled by the
    total)."""

    def __init__(self, table: _Table, rows: np.ndarray, target: np.ndarray, slack: float,
                 budget: list[int]) -> None:
        scale = np.maximum(np.abs(target), 1e-300)
        self.A = table.X[rows] / scale[:, None]
        self.y = target / scale
        #: per-row tolerance in scaled units (float error, and rounding for decimal columns)
        self.tol = 1e-7 + slack / scale
        self.size = np.abs(self.A).mean(axis=0)
        self.budget = budget
        self.nodes = MAX_NODES
        self.kept: np.ndarray | None = None
        #: sampled rows any allowance leaves standing: never fewer than m - 1 (ADR-0031, R1)
        self.strays = table.strays

    def fit(self, y: np.ndarray, cand: Sequence[int]) -> np.ndarray | None:
        """Least-squares coefficients of ``y`` on the candidates when ``y`` is in their span
        on all but a few rows of the sample (dirty rows are trimmed twice), else ``None``."""
        if not cand or self.budget[0] <= 0:
            return None
        M = self.A[:, list(cand)]
        # columns on one scale: a candidate far larger than the total must not cost digits
        width = np.maximum(np.abs(M).max(axis=0), 1e-300)
        M = M / width
        keep = np.ones(y.size, dtype=bool)
        for attempt in range(3):
            self.budget[0] -= 1
            beta = np.linalg.lstsq(M[keep], y[keep], rcond=1e-10)[0]
            res = np.abs(M @ beta - y)
            if not (res[keep] > 3 * self.tol[keep]).any():
                self.kept = keep
                return np.asarray(beta / width, dtype=np.float64)
            if attempt == 0:
                first = res
            if attempt == 2 or int(keep.sum()) < 4 * max(len(cand), 10):
                break
            cut = np.quantile(res[keep], 0.98)
            keep &= res < cut
        # a sample so small that the two cuts take fewer rows than the m - 1 that may break
        # the sum (ADR-0031, R1): the rows farthest from the solution are left out at once, and
        # chosen again from each solution of the others
        out = self.strays + int(0.02 * y.size)
        if self.strays <= 0.04 * y.size or y.size - out < 4 * max(len(cand), 10):
            return None
        res = first
        for _ in range(10):
            keep = np.zeros(y.size, dtype=bool)
            keep[np.argsort(res, kind="stable")[:y.size - out]] = True
            self.budget[0] -= 1
            beta = np.linalg.lstsq(M[keep], y[keep], rcond=1e-10)[0]
            res = np.abs(M @ beta - y)
            if not (res[keep] > 3 * self.tol[keep]).any():
                self.kept = keep
                return np.asarray(beta / width, dtype=np.float64)
        return None

    def few_rows(self, broken: np.ndarray) -> bool:
        """At most 1% of the sampled rows, or fewer than the minimum (ADR-0031, R1)."""
        return bool(np.mean(broken) <= 0.01 or int(np.count_nonzero(broken)) <= self.strays)

    def dominated(self, y: np.ndarray, cand: Sequence[int]) -> list[int]:
        """The candidates that fit inside a non-negative remainder on almost every row."""
        out = []
        for c in cand:
            x = self.A[:, c]
            outside = (x < -self.tol) | (x > y + self.tol)
            if self.few_rows(outside):
                out.append(c)
        return out

    def solve(self, y: np.ndarray, cand: Sequence[int]) -> list[int] | None:
        """Columns among ``cand`` that add up to ``y`` (all non-negative): the least-squares
        solution when it is a 0/1 vector; otherwise the largest candidate that leaves a
        remainder the others can still make up, and the solution of that remainder."""
        if self.nodes <= 0:
            return None
        self.nodes -= 1
        beta = self.fit(y, cand)
        if beta is None:
            return None
        r = np.rint(beta)
        if np.all(np.abs(beta - r) <= 0.1) and np.all((r == 0) | (r == 1)) and r.sum() >= 1:
            return [c for c, v in zip(cand, r) if v == 1]
        if not self.reachable(y, cand):
            return None
        left = sorted(cand, key=lambda c: (-self.size[c], c))
        for c in list(left):
            rest = y - self.A[:, c]
            left.remove(c)
            if not self.few_rows(rest < -self.tol):
                continue
            if self.few_rows(np.abs(rest) > self.tol):
                return [c]
            sol = self.solve(rest, self.dominated(rest, left))
            if sol is not None:
                return [c, *sol]
            if self.nodes <= 0 or self.fit(y, left) is None:
                return None
        return None

    def integral(self, cand: Sequence[int], beta: np.ndarray) -> list[tuple[int, int]] | None:
        """``[(column, sign)]`` when ``beta`` is a vector of 0, +1 and -1."""
        r = np.rint(beta)
        if np.all(np.abs(beta - r) <= 0.1) and np.all(np.abs(r) <= 1) and np.any(r != 0):
            return [(c, int(v)) for c, v in zip(cand, r) if v != 0]
        return None

    def signed(self, cand: Sequence[int]) -> list[tuple[int, int]] | None:
        """``[(column, sign)]`` when the least-squares solution over ``cand`` is a vector of
        0, +1 and -1."""
        beta = self.fit(self.y, cand)
        return None if beta is None else self.integral(cand, beta)

    def reachable(self, y: np.ndarray, cand: Sequence[int]) -> bool:
        """Whether ``y`` is a non-negative combination of the candidates on the rows the last
        fit kept (a remainder that needs a column subtracted is a dead end)."""
        from scipy.optimize import nnls

        if not cand or self.budget[0] <= 0:
            return False
        self.budget[0] -= 1
        keep = self.kept if self.kept is not None and self.kept.size == y.size else slice(None)
        M = self.A[:, list(cand)][keep]
        if M.shape[0] == 0:              # the last fit kept no row: nothing to show it
            return False
        width = np.maximum(np.abs(M).max(axis=0), 1e-300)
        try:
            beta, _ = nnls(M / width, y[keep], maxiter=20 * len(cand) + 50)
        except RuntimeError:
            return True
        res = np.abs((M / width) @ beta - y[keep])
        return self.few_rows(res > 3 * self.tol[keep])


class _Planner:
    def __init__(self, df: pl.DataFrame, columns: Sequence[ColumnSchema],
                 policy: DisclosurePolicySpec, exclude: Sequence[str], seed: int,
                 joint: str | None = None) -> None:
        from ectype.rng import stream

        self.joint = joint
        self.table = _Table(df, columns, exclude, policy)
        self.policy = policy
        self.seed = int(seed)
        self.stream = stream
        self.budget = [MAX_SOLVES]
        self.adopted: list[_Relation] = []
        self.producer: dict[int, int] = {}       # column -> index of the relation computing it
        self.deps: dict[int, set[int]] = {}      # column -> the columns it is computed from
        self.totals: set[int] = set()            # totals of adopted relations
        self.used: set[int] = set()              # columns of adopted constant sums
        self.reserved: set[int] = set()          # totals waiting for resolve()
        self.claimed: set[int] = set()           # modeled by a confirmed ordering or identity
        #: (total, relation, ambiguous): sums that wait for the end of the main pass
        self.pending: list[tuple[int, _Relation, bool]] = []
        self.rejected: list[dict[str, Any]] = []
        self.not_enforced: list[dict[str, Any]] = []
        self.reported: set[tuple[int, ...]] = set()   # canonical forms in not_enforced
        self.refused: set[tuple[int, ...]] = set()    # canonical forms in rejected

    # -- graph --------------------------------------------------------------------------------
    def depends_on(self, x: int, y: int) -> bool:
        stack, seen = [x], {x}
        while stack:
            for dep in self.deps.get(stack.pop(), ()):
                if dep == y:
                    return True
                if dep not in seen:
                    seen.add(dep)
                    stack.append(dep)
        return False

    def descendants(self, root: int) -> set[int]:
        """Columns computed (directly or not) from ``root`` by a split."""
        out: set[int] = set()
        stack = [root]
        while stack:
            node = stack.pop()
            for rel in self.adopted:
                if rel.mode == "split" and rel.total == node:
                    for part in rel.parts:
                        if part not in out:
                            out.add(part)
                            stack.append(part)
        return out

    def implied(self, rel: _Relation) -> bool:
        """Whether ``rel`` is a linear consequence of the adopted sums."""
        rows = [self.vector(r) for r in self.adopted if r.total is not None]
        if not rows or rel.total is None:
            return False
        base = np.vstack(rows)
        return bool(np.linalg.matrix_rank(np.vstack([base, self.vector(rel)]))
                    == np.linalg.matrix_rank(base))

    def vector(self, rel: _Relation) -> np.ndarray:
        v = np.zeros(len(self.table.names))
        if rel.total is not None:
            v[rel.total] = 1.0
        for sign, part in zip(rel.signs, rel.parts):
            v[part] -= sign
        return v

    # -- adoption -----------------------------------------------------------------------------
    def describe(self, rel: _Relation) -> str:
        names = self.table.names
        terms = ""
        for sign, part in zip(rel.signs, rel.parts):
            terms += (" - " if sign < 0 else (" + " if terms else "")) + names[part]
        left = names[rel.total] if rel.total is not None else f"{float(rel.constant or 0):g}"
        return f"{left} = {terms}"

    def record(self, rel: _Relation) -> dict[str, Any]:
        st = rel.stats
        out: dict[str, Any] = {
            "sum": self.describe(rel), "source": rel.source, "parts": len(rel.parts),
            # rows checked: a stored count over the table's rows (ADR-0031)
            "support": stored_count(int(st.get("support", 0)), self.table.n, self.policy),
            "violation_rate": coarsen(st.get("violations", 0) / max(st.get("support", 0), 1),
                                      self.policy)}
        verdict = st.get("verdict")
        if verdict is not None and rel.source != "confirmed":
            judged = verdict.record(self.policy)
            out["tolerance"] = judged["tolerance"]
            if "isolation" in judged:
                out["isolation"] = judged["isolation"]
        if rel.constraint is not None:
            out["constraint"] = rel.constraint
        if st.get("rounding") == "independent":
            out["tolerance"] = float(st.get("tolerance", 0.0))
        if st.get("zero_as_null"):
            out["zero_as_null"] = [self.table.names[j] for j in st["zero_as_null"]]
        if "shuffled_hold" in st:
            out["shuffled_hold_rate"] = coarsen(float(st["shuffled_hold"]), self.policy)
        if "repeated" in st:
            out["repeated_values"] = coarsen(float(st["repeated"]), self.policy)
        if "target_ks" in st:
            out["target_ks"] = coarsen(float(st["target_ks"]), self.policy)
        return out

    def _incomplete_share(self, st: dict[str, Any]) -> float:
        """The share of rows with a column missing as a reason may quote it (ADR-0031, R6):
        formed from stored counts."""
        scope = int(st.get("scope_rows", 0))
        if scope <= 0:
            return float(st.get("incomplete", 0.0))
        rows = stored_count(int(st.get("incomplete_rows", 0)), scope, self.policy)
        return rows / scope

    def can_split(self, rel: _Relation) -> str | None:
        """Why ``rel`` cannot be a split (``None`` when it can)."""
        t = self.table
        if any(s < 0 for s in rel.signs):
            return "a part is subtracted"
        cols = list(rel.parts) + ([rel.total] if rel.total is not None else [])
        if not all(t.nonneg[j] for j in cols) or \
                rel.stats.get("negative", 0) > rel.stats.get("limit", 0):
            return "a column takes negative values"
        if any(p in self.producer or p in self.used for p in rel.parts):
            return "a part is already computed"
        if any(p in self.claimed for p in rel.parts):
            return "a part is modeled by a confirmed constraint"
        if rel.total is not None and any(self.depends_on(rel.total, p) or p == rel.total
                                         for p in rel.parts):
            return "the total is computed from a part"
        return None

    def can_sum(self, rel: _Relation) -> str | None:
        if rel.total is None:
            return "the total is a constant"
        if rel.total in self.producer or rel.total in self.used:
            return "the total is already computed"
        if rel.total in self.claimed:
            return "the total is modeled by a confirmed constraint"
        if any(self.depends_on(p, rel.total) or p == rel.total for p in rel.parts):
            return "a part is computed from the total"
        return None

    def distorted(self, rel: _Relation) -> str | None:
        """Why the total of a detected sum is not computed from its parts although it could
        be: added up from parts that keep only their rank correlations it would not have its
        own distribution (:func:`sum_dependence`). ``None`` when it would."""
        if rel.total is None or rel.source == "confirmed" or len(rel.parts) < 2:
            return None
        t = self.table
        cols = [rel.total, *rel.parts]
        blank = set(rel.stats.get("zero_as_null", []))
        V = np.column_stack([t.X[:, j] if j in blank else t.V[:, j] for j in cols])
        dep = sum_dependence(V[:, 1:], rel.signs, V[:, 0],
                             self.stream(self.seed, "sums", "dependence", t.names[rel.total]))
        rel.stats["target_ks"] = dep["target_ks"]
        if dep["target_ks"] <= dep["limit"]:
            return None
        return (f"added up from separately modeled parts the total would be distorted "
                f"(Kolmogorov-Smirnov distance {dep['target_ks']:.3f} to its own "
                f"distribution, limit {dep['limit']:.3f})")

    def adopt(self, rel: _Relation, mode: str) -> None:
        rel.mode = mode
        k = len(self.adopted)
        self.adopted.append(rel)
        if rel.total is not None:
            self.totals.add(rel.total)
        if mode == "split":
            for part in rel.parts:
                self.producer[part] = k
                self.deps[part] = {rel.total} if rel.total is not None else set()
            if rel.total is None:
                self.used.update(rel.parts)
        else:
            assert rel.total is not None
            self.producer[rel.total] = k
            self.deps[rel.total] = set(rel.parts)

    # -- search -------------------------------------------------------------------------------
    def search(self, t: int | None, constant: float | None = None) -> _Search | None:
        table = self.table
        name = table.names[t] if t is not None else f"={constant:g}"
        rng = self.stream(self.seed, "sums", "rows", name)
        if t is not None:
            rows = np.flatnonzero(~table.null[:, t] & (table.X[:, t] != 0) & ~table.withheld)
        else:
            rows = np.flatnonzero(~table.withheld)
        near = rows[~table.far[rows]]
        if count_without(int(near.size), self.policy) >= MIN_SUPPORT:
            rows = near
        if count_without(int(rows.size), self.policy) < MIN_SUPPORT:
            return None
        if rows.size > SEARCH_ROWS:
            rows = np.sort(rng.choice(rows, size=SEARCH_ROWS, replace=False))
        target = table.X[rows, t] if t is not None else np.full(rows.size, float(constant or 0))
        # rounding slack: a few units of the last decimal of a total that has decimals, or
        # of the coarsest column for a constant total
        if t is None:
            slack = min(4.0 * max((table.unit(j) for j in range(len(table.names))),
                                  default=0.0), 0.05 * float(constant or 0.0))
        else:
            slack = 0.0 if table.integer[t] else 4.0 * table.unit(t)
        return _Search(table, rows, target, slack, self.budget)

    def complete(self, rel: _Relation, cand: Sequence[int]) -> None:
        """Add the parts the row sample could not show: a candidate that is zero on most rows
        and repairs the rows in which the found parts fall short of the total."""
        t = self.table
        if rel.total is None or t.decimals[rel.total] is None:
            return
        total = t.X[:, rel.total]
        for _ in range(MAX_PARTS):
            resid = total - t.X[:, rel.parts] @ np.asarray(rel.signs, dtype=np.float64)
            ok = ~t.null[:, rel.total]
            short = ok & (np.abs(resid) > _REL * np.abs(total))
            if int(short.sum()) < max(MIN_PART_ROWS, self.policy.min_category_support):
                return
            best, gain = None, 0
            for c in cand:
                if c in rel.parts or c == rel.total:
                    continue
                x = t.X[:, c]
                fixed = int((short & (x != 0) & (np.abs(resid - x) <= _REL * np.abs(total))
                             ).sum())
                broken = int((ok & ~short & (x != 0)).sum())
                if fixed - broken > gain and fixed >= max(MIN_PART_ROWS,
                                                          self.policy.min_category_support):
                    best, gain = c, fixed - broken
            if best is None:
                return
            rel.parts.append(best)
            rel.signs.append(1)

    def accept(self, rel: _Relation, quiet: bool = False) -> bool:
        t = self.table
        name = t.names[rel.total] if rel.total is not None else "constant"
        # a part stands for at least min_category_support rows; a rarer one is left out and
        # its rows count as rows that break the sum
        keep = [i for i, j in enumerate(rel.parts)
                if int((t.X[:, j] != 0).sum()) >= self.policy.min_category_support]
        if not keep:
            return False
        if len(keep) < len(rel.parts):
            rel.parts = [rel.parts[i] for i in keep]
            rel.signs = [rel.signs[i] for i in keep]
        rel.stats = t.measure(rel.total, rel.constant, rel.parts, rel.signs,
                              self.stream(self.seed, "sums", "shuffle", name))
        if not rel.stats.get("accepted") or len(rel.parts) > MAX_PARTS:
            st = rel.stats
            verdict = st.get("verdict")
            if not quiet and st.get("support", 0) >= MIN_SUPPORT and \
                    st.get("violations", 0) <= _tolerance.NEAR_MISS * st.get("support", 0):
                why = (f"holds on a shuffled total in {st['shuffled_hold']:.0%} of the rows"
                       if st.get("shuffled_hold", 0) > MAX_SHUFFLED_HOLD else
                       f"{self._incomplete_share(st):.1%} of the rows have a column missing"
                       if not st.get("few_incomplete", True) else
                       verdict.reason("break it", self.policy) if verdict is not None
                       and not verdict.holds else
                       f"{len(rel.parts)} parts (at most {MAX_PARTS})")
                key = self.canonical(rel)
                if key not in self.refused:       # once, from whichever column it was found
                    self.refused.add(key)
                    self.rejected.append({**self.record(rel), "reason": why})
            return False
        return True

    def eligible_total(self, t: int) -> bool:
        table = self.table
        return bool(table.distinct[t] >= MIN_TOTAL_DISTINCT
                    and count_without(int((~table.null[:, t]).sum()), self.policy)
                    >= MIN_SUPPORT)

    def free(self, t: int) -> list[int]:
        """Columns a split of ``t`` may compute: nothing computes them yet, and ``t`` is not
        computed from them."""
        table = self.table
        return [c for c in range(len(table.names))
                if c != t and c not in self.producer and c not in self.used
                and c not in self.reserved and c not in self.claimed and table.nonneg[c]
                and not self.depends_on(t, c)]

    def leaves(self, t: int) -> list[int]:
        """Columns a sum for ``t`` may add up: not the total of an adopted sum, not waiting to
        become one, and not computed from ``t``."""
        own = self.descendants(t)
        return [c for c in range(len(self.table.names))
                if c != t and c not in self.totals and c not in own and c not in self.used
                and c not in self.reserved and not self.depends_on(c, t)]

    def root(self, c: int) -> int:
        seen = {c}
        while c in self.producer and self.adopted[self.producer[c]].mode == "split":
            parent = self.adopted[self.producer[c]].total
            if parent is None or parent in seen:
                break
            seen.add(parent)
            c = parent
        return c

    def remainder(self, rel: _Relation) -> bool:
        """``T = A - B - ...``: the sum ``A = T + B + ...`` seen from one of its parts."""
        return sum(s > 0 for s in rel.signs) == 1 and len(rel.parts) > 1

    def visit(self, t: int) -> None:
        """The main pass for the column ``t`` as a total (columns are visited from the
        smallest to the largest).

        (a) Every partition of ``t`` among the columns nothing computes yet becomes a split.
        (b) Otherwise ``t`` is expressed over the leaves and computed from them: at once when
        the expression over the smaller leaves is unique; after the pass (:meth:`resolve`)
        when it is not, so that it can follow the largest tree of splits, or when it needs a
        larger column (a difference such as net income)."""
        table = self.table
        if t in self.used or not self.eligible_total(t):
            return
        search = self.search(t)
        if search is None:
            return
        if table.nonneg[t]:
            free = self.free(t)
            cand = search.dominated(search.y, [c for c in free if search.size[c] > 0])
            for _ in range(MAX_PARTITIONS):
                search.nodes = MAX_NODES
                sol = search.solve(search.y, cand)
                if sol is None:
                    break
                rel = _Relation(t, None, list(sol), [1] * len(sol))
                self.complete(rel, free)
                if self.accept(rel) and self.can_split(rel) is None:
                    self.adopt(rel, "split")
                    cand = [c for c in cand if c not in rel.parts]
                else:
                    # drop the largest part of the failed solution and look again
                    cand = [c for c in cand if c != sol[0]]
        if t in self.producer or t in self.claimed:
            return
        leaves = [c for c in self.leaves(t) if search.size[c] > 0]
        small = [c for c in leaves if table.size[c] <= 1.05 * table.size[t]]
        beta = search.fit(search.y, small)
        if beta is not None:
            found = search.integral(small, beta)
            if found is None:
                # not unique. When some set of leaves does add up to t, t waits for the trees
                # of splits to be complete (resolve) and is nobody's part meanwhile
                if table.nonneg[t]:
                    search.nodes = MAX_NODES
                    plain = [c for c in small if table.nonneg[c]]
                    sol = search.solve(search.y, search.dominated(search.y, plain))
                    if sol is not None:
                        rel = _Relation(t, None, list(sol), [1] * len(sol))
                        if self.accept(rel, quiet=True):
                            self.reserved.add(t)
                            self.pending.append((t, rel, True))
                return
            rel = _Relation(t, None, [c for c, _ in found], [s for _, s in found])
            if all(s > 0 for s in rel.signs):
                self.complete(rel, [c for c in small if table.nonneg[c]])
            elif len(rel.parts) == 1:
                return
            elif table.nonneg[t]:
                # a column that is never negative, computed by a subtraction: wait, a larger
                # total may turn out to be split into it
                self.pending.append((t, rel, False))
                return
            if self.accept(rel):
                self.try_sum(rel)
            return
        found = search.signed(leaves)
        if found is not None and len(found) > 1:
            rel = _Relation(t, None, [c for c, _ in found], [s for _, s in found])
            if self.remainder(rel) or table.nonneg[t]:
                self.pending.append((t, rel, False))
            elif self.accept(rel):
                self.try_sum(rel)

    def try_sum(self, rel: _Relation, why: str | None = None) -> None:
        """Compute the total of ``rel`` from its parts when that is possible and leaves the
        total its distribution; otherwise report the sum as not enforced, unless the adopted
        sums imply it."""
        why = why or self.can_sum(rel) or self.distorted(rel)
        if why is None:
            self.adopt(rel, "sum")
        elif not self.implied(rel):
            key = self.canonical(rel)
            if key not in self.reported:
                self.reported.add(key)
                self.not_enforced.append({**self.record(rel), "reason": why})

    def resolve(self) -> None:
        """After the main pass: the totals whose expression over the leaves was not unique
        follow the largest tree of splits that can express them; the differences are adopted
        unless another sum already states them."""
        table = self.table
        for t, rel, ambiguous in self.pending:
            if ambiguous:
                self.reserved.discard(t)
                search = self.search(t)
                if search is None or t in self.producer:
                    continue
                leaves = [c for c in self.leaves(t) if search.size[c] > 0
                          and table.size[c] <= 1.05 * table.size[t]]
                roots = sorted({self.root(c) for c in leaves if c in self.producer},
                               key=lambda r: (-len(self.descendants(r)), r))
                for root in roots:
                    below = self.descendants(root)
                    tree = [c for c in leaves if c in below]
                    if len(tree) < 2 or search.fit(search.y, tree) is None:
                        continue
                    search.nodes = MAX_NODES
                    sol = search.solve(search.y, search.dominated(
                        search.y, [c for c in tree if table.nonneg[c]]))
                    if sol is not None:
                        inside = _Relation(t, None, list(sol), [1] * len(sol))
                        if self.accept(inside, quiet=True):
                            rel = inside
                            break
                self.try_sum(rel)
                continue
            if t in self.producer or self.implied(rel) or not self.accept(rel):
                continue
            why = None
            if all(table.nonneg[j] for j in [t, *rel.parts]):
                why = ("a difference between columns that are never negative: computed from "
                       "separately generated columns it could be negative")
            self.try_sum(rel, why)

    def canonical(self, rel: _Relation) -> tuple[int, ...]:
        """The relation as a signed column vector, the same whichever of its columns it was
        found from."""
        v = self.vector(rel)
        first = int(np.flatnonzero(v)[0]) if np.any(v) else 0
        return tuple(int(x) for x in (v if v[first] > 0 else -v))

    def review(self) -> None:
        """Look once more for a partition of every total among all smaller columns, computed
        or not: a sum that holds in the source and is neither adopted nor a consequence of
        the adopted sums is reported (``not_enforced``)."""
        table = self.table
        known = {(r.total, frozenset(r.parts)) for r in self.adopted}
        for t in sorted(range(len(table.names)), key=lambda j: (table.size[j], j)):
            if not table.nonneg[t] or not self.eligible_total(t) or t in self.used:
                continue
            search = self.search(t)
            if search is None:
                continue
            cand = [c for c in range(len(table.names))
                    if c != t and table.nonneg[c] and search.size[c] > 0 and c not in self.used]
            search.nodes = MAX_NODES
            sol = search.solve(search.y, search.dominated(search.y, cand))
            if sol is None or (t, frozenset(sol)) in known:
                continue
            rel = _Relation(t, None, list(sol), [1] * len(sol))
            if self.accept(rel, quiet=True) and not self.implied(rel) \
                    and self.canonical(rel) not in self.reported:
                self.reported.add(self.canonical(rel))
                why = self.can_split(rel) or "its columns are computed by other sums"
                self.not_enforced.append({**self.record(rel), "reason": why})

    def constants(self) -> None:
        """Sets of columns that add up to 100 or to 1, among the columns left."""
        table = self.table
        for constant in CONSTANTS:
            free = [c for c in range(len(table.names))
                    if c not in self.producer and c not in self.totals and c not in self.used
                    and c not in self.claimed and table.nonneg[c] and table.distinct[c] >= 3
                    and not (constant == 1.0 and table.integer[c])
                    and float(np.quantile(table.X[~table.null[:, c], c], 0.995)
                              if (~table.null[:, c]).any() else 0.0) <= constant * 1.005]
            if len(free) < 2:
                continue
            search = self.search(None, constant)
            if search is None:
                continue
            cand = search.dominated(search.y, [c for c in free if search.size[c] > 0])
            for _ in range(MAX_PARTITIONS):
                search.nodes = MAX_NODES
                sol = search.solve(search.y, cand) if len(cand) >= 2 else None
                if sol is None:
                    break
                rel = _Relation(None, constant, list(sol), [1] * len(sol))
                if len(sol) >= 2 and self.accept(rel) and self.can_split(rel) is None:
                    self.adopt(rel, "split")
                    cand = [c for c in cand if c not in rel.parts]
                else:
                    cand = [c for c in cand if c != sol[0]]

    def declared(self, constraints: Sequence[ConstraintSpec]) -> list[dict[str, Any]]:
        """Adopt the sums the user declared (confirmed hard constraints)."""
        skipped: list[dict[str, Any]] = []
        table = self.table
        for spec in constraints:
            if spec.severity != Severity.HARD or spec.enforcement == Enforcement.NONE:
                continue
            try:
                form = sum_form(spec.expression)
            except Exception:  # noqa: BLE001 - invalid expressions are reported elsewhere
                continue
            if form is None:
                continue
            total, constant, terms = form
            names = ([total] if total is not None else []) + [name for _, name in terms]
            rec = {"sum": spec.expression, "source": "confirmed", "constraint": spec.id}
            missing = [c for c in names if c not in table.index]
            if missing:
                skipped.append({**rec, "reason": f"column(s) {missing} cannot take part (not "
                                                 f"numeric feature columns)"})
                continue
            rel = _Relation(table.index[total] if total is not None else None, constant,
                            [table.index[name] for _, name in terms],
                            [sign for sign, _ in terms], source="confirmed",
                            constraint=spec.id)
            rel.stats = table.measure(rel.total, rel.constant, rel.parts, rel.signs)
            # a declared sum holds exactly: its constraint is checked on every generated row
            rel.stats.update(rounding="exact", tolerance=0.0)
            if self.can_split(rel) is None:
                self.adopt(rel, "split")
            elif self.can_sum(rel) is None:
                self.adopt(rel, "sum")
            elif self.implied(rel):
                skipped.append({**rec, "reason": "holds by construction through other sums"})
            else:
                skipped.append({**rec, "reason": f"cannot be computed ("
                                                 f"{self.can_split(rel)}; {self.can_sum(rel)})"
                                                 f": enforced by rejection"})
        return skipped

    # -- output -------------------------------------------------------------------------------
    def compose(self, rel: _Relation) -> str:
        """How the parts of a composition are modeled.

        ``"scale"`` (the parts themselves, scaled to the total) keeps for every part the model
        it would have without the sum, and is the rule. ``"split"`` (their shares of the
        total, in their place) is used where it was measured to do better: for a joint model
        in :data:`SHARE_JOINTS` (or an unknown one, ``joint=None``), when the values of the
        median part mostly repeat (:data:`MIN_REPEATED`). A copy is always a split: it needs
        no share."""
        if len(rel.parts) < 2:
            return "split"
        if self.joint is not None and self.joint not in SHARE_JOINTS:
            return "scale"
        table = self.table
        rng = self.stream(self.seed, "sums", "repeated", self.describe(rel))
        shares = []
        for j in rel.parts:
            values = table.V[~table.null[:, j], j]
            if values.size > SEARCH_ROWS:
                values = rng.choice(values, size=SEARCH_ROWS, replace=False)
            _, counts = np.unique(values, return_counts=True)
            # a stored share: formed from the stored count of the rows of repeated values
            # (ADR-0031, R6), which fewer than m rows of a value of their own do not move
            held = stored_count(int(counts[counts >= 2].sum()), int(values.size), self.policy)
            shares.append(float(held / max(values.size, 1)))
        rel.stats["repeated"] = float(np.median(shares))
        return "split" if rel.stats["repeated"] >= MIN_REPEATED else "scale"

    def spec(self, rel: _Relation) -> SumSpec:
        t = self.table
        names = t.names
        parts = [names[j] for j in rel.parts]
        total = names[rel.total] if rel.total is not None else None
        decs = {t.decimals[j] for j in rel.parts}
        tdec = t.decimals[rel.total] if rel.total is not None else None
        rounding = str(rel.stats.get("rounding", "exact"))
        fallback: list[float] = []
        latents: list[str] = []
        if rel.mode == "split":
            # exact allocation needs one unit for every part, no finer than the total's
            dec = next(iter(decs)) if len(decs) == 1 else None
            if dec is None or (rel.total is not None and (tdec is None or tdec > dec)) or \
                    (rel.constant is not None
                     and abs(rel.constant * 10 ** dec - round(rel.constant * 10 ** dec)) > 1e-9):
                dec = None
            if dec is None and rel.total is not None and len(decs) == 1 \
                    and next(iter(decs)) is None and tdec is None:
                rounding = "exact"                 # floats: the parts are total * share
            elif dec is None and rounding == "exact" and rel.source != "confirmed":
                rounding = "independent"
            mode = self.compose(rel)
            if mode == "split":
                latents = [share_name(p) for p in parts[:n_latents(len(parts))]]
            if len(parts) >= 2:
                tot = t.X[:, rel.total] if rel.total is not None else np.full(
                    t.n, float(rel.constant or 0))
                ok = np.isfinite(tot) & (tot > 0)
                fitted = rel.stats.get("fitted_rows")
                if t.strays > 0 and fitted is not None and (ok & fitted).any():
                    # the rows that are none for the sum are left out of its fallback (R1)
                    ok &= fitted
                with np.errstate(invalid="ignore", divide="ignore"):
                    shares = t.X[np.ix_(ok, np.asarray(rel.parts, dtype=np.intp))] / tot[ok, None]
                    # each part's share by rank only at its extremes (ADR-0031)
                    mean = np.array([rank_only(shares[:, j], self.policy).mean()
                                     for j in range(shares.shape[1])]) \
                        if ok.any() else np.ones(len(parts))
                fallback = [max(coarsen(float(x), self.policy), 0.0) for x in mean]
        else:
            dec = tdec
            mode = rel.mode
        tolerance = float(rel.stats.get("tolerance", 0.0))
        if rounding == "independent" and tolerance == 0.0:
            tolerance = 0.5 * sum(t.unit(j) for j in rel.parts)
        return SumSpec(
            total=total, constant=rel.constant, parts=parts,
            signs=list(rel.signs) if any(s < 0 for s in rel.signs) else [],
            mode=mode, latents=latents, decimals=dec, rounding=rounding,
            tolerance=tolerance,
            zero_as_null=[names[j] for j in rel.stats.get("zero_as_null", [])],
            fallback=fallback, source=rel.source, constraint=rel.constraint)


def _claimed(constraints: Sequence[ConstraintSpec]) -> list[str]:
    """Columns of the confirmed hard constraints that state an ordering or an identity
    (``a <= b``, ``c == a * b``, ``c == a + b``). The transform of that constraint models them
    (ADR-0005, ADR-0009), so a detected sum neither computes nor scales them; they can still
    be the total of a composition or a part of a computed total."""
    from ectype.fingerprint.expressions import referenced_columns
    from ectype.profiling.structure import identity_form, ordering_form

    out: dict[str, None] = {}
    for spec in constraints:
        if spec.severity != Severity.HARD or spec.enforcement == Enforcement.NONE:
            continue
        try:
            node = parse(spec.expression)
        except Exception:  # noqa: BLE001 - invalid expressions are reported elsewhere
            continue
        if sum_form(node) is None and (identity_form(node) is not None
                                       or ordering_form(node) is not None):
            for name in sorted(referenced_columns(node)):
                out[name] = None
    return list(out)


def plan_sums(df: pl.DataFrame, columns: Sequence[ColumnSchema],
              policy: DisclosurePolicySpec | str | None,
              confirmed_constraints: Sequence[ConstraintSpec] = (), mode: str = "auto",
              exclude: Sequence[str] = (), seed: int = 0, joint: str | None = None
              ) -> tuple[list[SumSpec], dict[str, Any]]:
    """The sums of a source table that are computed at generation, in the order they run, and
    a JSON-safe record of what was adopted (``applied``), what was found but cannot be computed
    next to the adopted sums (``not_enforced``), and the near misses (``not_selected``).

    ``mode`` ``"off"`` plans nothing; ``"confirmed"`` adopts the declared sums only (hard
    constraints of the form :func:`sum_form` accepts); ``"auto"`` also searches the table (see
    the module docstring). ``exclude`` names columns that take no part (user-derived and
    computed columns). The columns of a confirmed ordering or identity are modeled by the
    transform of that constraint: a detected sum neither computes nor scales them. ``seed``
    keys the row samples and the shuffles. ``joint`` is the kind of the joint model the
    columns will be given to; it decides how a composition is modeled
    (:meth:`_Planner.compose`)."""
    pol = resolve_policy(policy)
    diag: dict[str, Any] = {"mode": mode, "applied": [], "not_enforced": [], "not_selected": [],
                            "skipped": []}
    if mode == "off":
        return [], diag
    planner = _Planner(df, columns, pol, exclude, seed, joint)
    diag["skipped"] = planner.declared(confirmed_constraints)
    table = planner.table
    planner.claimed = {table.index[c] for c in _claimed(confirmed_constraints)
                       if c in table.index}
    if mode == "auto" and len(table.names) >= 2 and table.n >= MIN_SUPPORT:
        for t in sorted(range(len(table.names)), key=lambda j: (table.size[j], j)):
            planner.visit(t)
        planner.resolve()
        planner.constants()
        planner.review()
        diag["thresholds"] = {
            "max_violation_rate": MAX_VIOLATION, **_tolerance.thresholds(),
            "min_support": MIN_SUPPORT,
            "min_total_distinct": MIN_TOTAL_DISTINCT, "max_parts": MAX_PARTS,
            "max_shuffled_hold_rate": MAX_SHUFFLED_HOLD, "search_rows": SEARCH_ROWS,
            "max_solves": MAX_SOLVES}
        diag["searched"] = {"columns": len(table.names),
                            "least_squares_problems": MAX_SOLVES - planner.budget[0],
                            "budget_exhausted": planner.budget[0] <= 0}
    specs = [planner.spec(rel) for rel in planner.adopted]
    by_text = {sum_text(s): rel for s, rel in zip(specs, planner.adopted)}
    ordered = order_sums(specs)
    notes: dict[str, str] = {}
    for s in ordered:
        rel = by_text[sum_text(s)]
        rec = {**planner.record(rel), "mode": s.mode, "rounding": s.rounding}
        if s.mode == "split":
            rec["shares"] = len(s.latents)
        diag["applied"].append(rec)
        verdict = rel.stats.get("verdict")
        what = {"split": "allocated from the total by its modeled share",
                "scale": "its modeled value is scaled so that the parts add up",
                "sum": "computed from its parts"}[s.mode]
        text = f"{'declared' if rel.source == 'confirmed' else 'detected'} sum " \
               f"{sum_text(s)!r}: {what}"
        if verdict is not None and verdict.exceptions:
            text += "; " + _tolerance.note(verdict, pol, breaks="break the sum")
        for column in (*computed_columns([s]), *scaled_columns([s])):
            notes.setdefault(column, text)
    diag["notes"] = notes
    diag["not_enforced"] = planner.not_enforced
    diag["not_selected"] = planner.rejected[:50]
    return ordered, diag
