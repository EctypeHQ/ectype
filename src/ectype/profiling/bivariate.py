"""Bivariate association profiler (M9).

``association_matrix`` computes a pairwise association *strength* in [0, 1] with the
type-appropriate measure and ranks candidate dependent pairs. It is diagnostic: it is used to
prioritise which pairs get bivariate targets and is not stored as a target itself.

Measures:

* numeric-like x numeric-like (continuous, discrete, datetime, boolean): ``|spearman|``
* categorical x categorical/boolean: bias-corrected Cramer's V
* categorical x numeric: bias-corrected correlation ratio (eta)

Rows with a null in either column are dropped per pair. Data are subsampled deterministically
to at most ``max_rows`` rows (default 20000).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import combinations
from typing import Any

import numpy as np
import polars as pl

from ectype.fingerprint.disclosure import coarsen, resolve_policy
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.rng import stream
from ectype.types import LogicalType
from ectype.validation.metrics.bivariate import (
    correlation_ratio,
    cramers_v,
    spearman,
)
from ectype.validation.metrics.univariate import (
    category_codes_from_data,
    is_category,
    is_numeric_like,
    numeric_values,
)


def _measure_for(a: ColumnSchema, b: ColumnSchema) -> str | None:
    cat_a = a.logical_type == LogicalType.CATEGORICAL
    cat_b = b.logical_type == LogicalType.CATEGORICAL
    if is_numeric_like(a) and is_numeric_like(b):
        return "spearman"
    if (cat_a or cat_b) and is_category(a) and is_category(b):
        return "cramers_v"
    if (cat_a and is_numeric_like(b)) or (cat_b and is_numeric_like(a)):
        return "correlation_ratio"
    return None


_CACHE: ContextVar[dict[tuple[Any, ...], dict[str, Any]] | None] = ContextVar(
    "ectype_association_cache", default=None)


@contextmanager
def association_cache() -> Iterator[None]:
    """Within the block, :func:`association_matrix` computes the strength of a pair of
    columns once per frame, seed and row cap, however many times it is asked (the fit asks
    twice: for the target pairs and for its diagnostics). Results are identical with or
    without the cache."""
    token = _CACHE.set({})
    try:
        yield
    finally:
        _CACHE.reset(token)


def association_matrix(df: pl.DataFrame, columns: list[ColumnSchema],
                       policy: DisclosurePolicySpec | str | None = None, *,
                       max_pairs: int = 200, max_rows: int = 20_000, seed: int = 0
                       ) -> dict[str, Any]:
    """Pairwise association strengths and ranked candidate dependent pairs.

    Returns a JSON-safe dict::

        {"columns": [...], "matrix": [[...]],        # symmetric strengths (diag 1, NaN -> 0)
         "pairs": [{"columns": [a, b], "measure": m, "strength": s}, ...],   # all, sorted desc
         "candidates": [...],                         # dependent pairs (s > threshold), <= max_pairs
         "diagnostics": {"n_rows_used", "n_pairs", "threshold", "skipped_columns", ...}}
    """
    pol = resolve_policy(policy)
    cache = _CACHE.get()
    memo: dict[str, Any] = {"df": df, "strength": {}, "num": {}, "cat": {}}
    if cache is not None:
        key = (id(df), df.height, int(seed), int(max_rows), pol.model_dump_json())
        hit = cache.get(key)
        if hit is not None and hit["df"] is df:
            memo = hit
        else:
            cache[key] = memo
    usable = [c for c in columns if is_numeric_like(c) or is_category(c)]
    skipped = [c.name for c in columns if c not in usable]
    if df.height > max_rows:
        idx = np.sort(stream(seed, "association", df.height).choice(df.height, max_rows,
                                                                    replace=False))
        sub = df.select([c.name for c in usable])[idx]
    else:
        sub = df.select([c.name for c in usable])
    n = sub.height

    num: dict[str, np.ndarray] = {}
    cat: dict[str, tuple[np.ndarray, int]] = {}
    for c in usable:
        ck = (c.name, c.logical_type)
        if is_numeric_like(c):
            if ck not in memo["num"]:
                memo["num"][ck] = numeric_values(sub[c.name], c)
            num[c.name] = memo["num"][ck]
        if c.logical_type in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
            if ck not in memo["cat"]:
                labels, codes, _ = category_codes_from_data(sub[c.name], pol)
                memo["cat"][ck] = (codes, len(labels))
            cat[c.name] = memo["cat"][ck]

    names = [c.name for c in usable]
    pos = {nm: i for i, nm in enumerate(names)}
    mat = np.eye(len(names))
    pairs: list[dict[str, Any]] = []
    for a, b in combinations(usable, 2):
        m = _measure_for(a, b)
        if m is None:
            continue
        pk = (a.name, a.logical_type, b.name, b.logical_type)
        if pk in memo["strength"]:
            s = memo["strength"][pk]
        elif m == "spearman":
            s = abs(spearman(num[a.name], num[b.name]))
        elif m == "cramers_v":
            ca, ka = cat[a.name]
            cb, kb = cat[b.name]
            ok = np.isfinite(ca) & np.isfinite(cb)
            s = cramers_v(ca[ok].astype(np.int64), cb[ok].astype(np.int64), ka, kb,
                          bias_correct=True)
        else:
            ccol, ncol = (a, b) if a.logical_type == LogicalType.CATEGORICAL else (b, a)
            codes, k = cat[ccol.name]
            y = num[ncol.name]
            ok = np.isfinite(codes) & np.isfinite(y)
            s = correlation_ratio(codes[ok].astype(np.int64), y[ok], k, bias_correct=True)
        if pk not in memo["strength"]:
            s = float(np.clip(s if np.isfinite(s) else 0.0, 0.0, 1.0))
            s = coarsen(s, pol)
            memo["strength"][pk] = s
        mat[pos[a.name], pos[b.name]] = mat[pos[b.name], pos[a.name]] = s
        pairs.append({"columns": [a.name, b.name], "measure": m, "strength": s})

    pairs.sort(key=lambda p: (-p["strength"], p["columns"][0], p["columns"][1]))
    threshold = float(max(0.05, 3.0 / np.sqrt(max(n, 1))))
    candidates = [p for p in pairs if p["strength"] > threshold][:max_pairs]
    return {
        "columns": names,
        "matrix": [[float(v) for v in row] for row in mat],
        "pairs": pairs,
        "candidates": candidates,
        "diagnostics": {
            "n_rows_used": int(n),
            "n_pairs": len(pairs),
            "n_candidates": len(candidates),
            "threshold": coarsen(threshold, pol),
            "skipped_columns": skipped,
            "max_pairs": int(max_pairs),
        },
    }
