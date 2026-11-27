"""Constraint enforcement on generated frames: clamp repair and rejection masks.

See :mod:`ectype.compiler.plan` for the enforcement semantics. In short: a row
satisfies a constraint unless its expression evaluates to ``false`` -- a ``null`` result counts
as satisfied (SQL ``CHECK`` semantics).
"""

from __future__ import annotations

import ast
import math
import re

import numpy as np
import polars as pl

from ectype.compiler.plan import Bound, CompiledConstraint

_DT_RE = re.compile(r"time_unit='(\w+)'(?:,\s*time_zone=(?:'([^']*)'|None))?")
_ENUM_RE = re.compile(r"^Enum\(categories=(\[.*\])\)$", re.S)


def enum_categories(s: str | None) -> list[str] | None:
    """Categories of a stored ``Enum(categories=[...])`` dtype string (``None`` otherwise)."""
    if not s:
        return None
    m = _ENUM_RE.match(s.strip())
    if m is None:
        return None
    try:
        cats = ast.literal_eval(m.group(1))
    except (ValueError, SyntaxError):
        return None
    if not isinstance(cats, list) or not all(isinstance(c, str) for c in cats):
        return None
    return cats


def dtype_from_string(s: str | None) -> pl.DataType | None:
    """Parse a stored polars dtype string (``ColumnSchema.physical_dtype``); ``None`` if
    unknown."""
    if not s:
        return None
    name = s.split("(")[0].strip()
    if name == "Datetime":
        m = _DT_RE.search(s)
        unit = m.group(1) if m else "us"
        tz = m.group(2) if m else None
        return pl.Datetime(unit, tz)  # type: ignore[arg-type]
    if name == "Duration":
        m = _DT_RE.search(s)
        return pl.Duration(m.group(1) if m else "us")  # type: ignore[arg-type]
    if name in ("Utf8", "String"):
        return pl.String()
    if name == "Enum":
        cats = enum_categories(s)
        return pl.Enum(cats) if cats is not None else None
    if name in ("List", "Array", "Struct", "Decimal", "Object"):
        return None
    obj = getattr(pl, name, None)
    if isinstance(obj, type) and issubclass(obj, pl.DataType):
        try:
            return obj()
        except TypeError:
            return None
    return None


def cast_to(s: pl.Series, dtype: pl.DataType | None) -> pl.Series:
    """Cast to ``dtype``, rounding floats first when the target is an integer type."""
    if dtype is None or s.dtype == dtype:
        return s
    if s.dtype == pl.String and dtype.is_numeric():
        s = s.cast(pl.Float64, strict=False)
    if dtype.is_integer() and s.dtype.is_float():
        s = s.round(0)
    if s.dtype == pl.String and dtype == pl.Date:
        return s.str.to_date(strict=False)
    if s.dtype == pl.String and isinstance(dtype, pl.Datetime):
        return s.str.to_datetime(strict=False, time_unit=dtype.time_unit or "us",
                                 time_zone=dtype.time_zone)
    return s.cast(dtype, strict=False)


# ---------------------------------------------------------------------------------------------
# Repair
# ---------------------------------------------------------------------------------------------


def _clamp_value(b: Bound, dtype: pl.DataType) -> float | int:
    v = b.value
    if dtype.is_integer():
        if b.op == ">=":
            return math.ceil(v)
        if b.op == ">":
            return math.floor(v) + 1
        if b.op == "<=":
            return math.floor(v)
        return math.ceil(v) - 1
    # Strict bounds step to the adjacent representable value *in the column's precision*:
    # a float64 nextafter rounds back onto the bound when stored as Float32.
    ftype = np.float32 if dtype == pl.Float32 else np.float64
    if b.op in (">", "<"):
        direction = np.inf if b.op == ">" else -np.inf
        x = ftype(v)
        # the rounded bound itself may already lie on the wrong side of v
        if (b.op == ">" and float(x) <= v) or (b.op == "<" and float(x) >= v):
            x = np.nextafter(x, ftype(direction))
        return float(x)
    if b.op in (">=", "<=") and ftype is np.float32:
        x = np.float32(v)
        if (b.op == ">=" and float(x) < v) or (b.op == "<=" and float(x) > v):
            x = np.nextafter(x, np.float32(np.inf if b.op == ">=" else -np.inf))
        return float(x)
    return v


def apply_repairs(df: pl.DataFrame, constraints: list[CompiledConstraint]
                  ) -> tuple[pl.DataFrame, dict[str, int]]:
    """Clamp each bound of each repair constraint; returns the frame and rows changed per
    constraint id. Nulls are left alone."""
    counts: dict[str, int] = {}
    for c in constraints:
        changed = np.zeros(df.height, dtype=bool)
        for b in c.bounds:
            s = df.get_column(b.column)
            v = _clamp_value(b, s.dtype)
            lower = b.op in (">=", ">")
            bad = (s < v) if lower else (s > v)
            bad = bad.fill_null(False)
            if not bad.any():
                continue
            changed |= bad.to_numpy()
            fixed = (s.clip(lower_bound=v) if lower else s.clip(upper_bound=v))
            df = df.with_columns(cast_to(fixed, s.dtype).alias(b.column))
        counts[c.id] = int(changed.sum())
    return df, counts


# ---------------------------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------------------------


def violation_masks(df: pl.DataFrame, constraints: list[CompiledConstraint]
                    ) -> dict[str, np.ndarray]:
    """Per-constraint boolean arrays, ``True`` where the row *violates* the constraint (the
    expression is ``false``; ``null`` counts as satisfied)."""
    if not constraints or df.height == 0:
        return {c.id: np.zeros(df.height, dtype=bool) for c in constraints}
    out = df.select([(c.expr.cast(pl.Boolean) == pl.lit(False)).fill_null(False)
                     .alias(f"__c{i}") for i, c in enumerate(constraints)])
    res = {}
    for i, c in enumerate(constraints):
        col = out.get_column(f"__c{i}")
        arr = col.to_numpy().astype(bool) if col.len() == df.height else \
            np.full(df.height, bool(col[0]))
        res[c.id] = arr
    return res


__all__ = ["apply_repairs", "cast_to", "dtype_from_string", "enum_categories",
           "violation_masks"]
