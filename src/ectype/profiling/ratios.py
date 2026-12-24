"""Columns that are another column times a factor of their own (ADR-0023).

A survey's replicate weights are the row's base weight times a replicate factor: in successive
difference replication the factor is one of about three values (0.3, 1, 1.7) before the
replicate is raked, so each replicate's ratio to the base weight sits in three clusters, and
the factors of the replicates of one row follow a fixed design. Modelled as separate numeric
columns, a replicate is a smooth function of the base weight's normal score plus noise: the
clusters are smeared, and a classifier given the base and one replicate draws the rays of the
real rows through the origin and finds the generated rows between them.

Such a column is modelled through its *ratio* to the base: a hidden column ``__ratio__<part>``
takes its place in the working frame (marginal, encoding, slot in the joint model), and after
decoding ``part = base * ratio`` (:func:`ectype.profiling.sums.apply_sums`, mode ``ratio``).
The ratio's marginal holds the clusters, and the joint model holds how the ratios of one row
go together, which is where the replication design is.

Detection (:func:`plan_ratios`) looks for *families*: a base column and at least
:data:`MIN_FAMILY` columns that measure the same quantity rescaled per row. A column ``t`` is
in the family of a base ``b`` when, on the rows where both are present:

* both are never negative, and ``t`` is zero (or empty) wherever ``b`` is zero (or empty), up
  to the shared rule for dirty rows of ``profiling.tolerance``;
* the median of ``t / b`` lies within :data:`MEDIAN_BAND` (the same quantity on the same scale)
  and Spearman's rho between them is at least :data:`MIN_SPEARMAN`;
* the ratio does not distort the column: the rows rebuilt as ``b * r`` with ``r`` drawn with
  the dependence a rank correlation can carry stay within the distance ADR-0009 allows a
  difference (``structure.gap_dependence`` on the logarithms).

A column belongs to one family; the base of the largest family is taken first and a base is
never a member. Nothing is stored about rows: the spec names two columns, and the ratio column
is fitted like any column, under the disclosure policy.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

from ectype.fingerprint.disclosure import (
    allowed_strays,
    coarsen,
    count_without,
    distinct_kept,
    few,
    resolve_policy,
    stored_count,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, SumSpec
from ectype.io.values import column_to_values
from ectype.profiling import tolerance
from ectype.rng import stream
from ectype.types import LogicalType, Role

__all__ = ["MEDIAN_BAND", "MIN_FAMILY", "MIN_SPEARMAN", "plan_ratios", "ratio_name"]

#: fewest members of a family (a base and at least this many rescaled copies): replicate
#: designs have 4 to 160 replicates, 80 in the ACS and the Household Pulse Survey; a handful
#: of related amounts (six monthly bills) is not a replication design
MIN_FAMILY = 8
#: the median of ``member / base`` lies in this band: a replicate estimates the same total as
#: its base, so its typical factor is 1
MEDIAN_BAND = (0.8, 1.25)
#: Spearman's rho between a member and its base, at least
MIN_SPEARMAN = 0.5
#: rows of the sample the search runs on (the acceptance counts use every row)
SEARCH_ROWS = 2000
#: a column needs this many distinct values to take part
MIN_DISTINCT = 30
#: rows on which a member and its base are both present and the base is positive
MIN_ROWS = 50


def ratio_name(part: str) -> str:
    from ectype.profiling.sums import RATIO_PREFIX

    return f"{RATIO_PREFIX}{part}"


def _ranks(x: np.ndarray) -> np.ndarray:
    out = np.full(x.shape, np.nan)
    for j in range(x.shape[1]):
        ok = np.isfinite(x[:, j])
        if ok.sum() > 1:
            out[ok, j] = np.argsort(np.argsort(x[ok, j], kind="stable"), kind="stable")
    return out


def _corr(r: np.ndarray) -> np.ndarray:
    """Pearson correlation of the columns of ``r`` on the rows where both are present."""
    m = np.isfinite(r).astype(np.float64)
    z = np.where(m > 0, r, 0.0)
    n = m.T @ m
    sx = z.T @ m
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = z.T @ z - sx * sx.T / n
        vx = (z * z).T @ m - sx * sx / n
        c = cov / np.sqrt(vx * vx.T)
    c[~np.isfinite(c)] = 0.0
    c[n < MIN_ROWS] = 0.0
    return c


def plan_ratios(df: pl.DataFrame, columns: Sequence[ColumnSchema],
                policy: DisclosurePolicySpec | str | None, *, mode: str = "auto",
                exclude: Sequence[str] = (), seed: int = 0, not_targets: Sequence[str] = ()
                ) -> tuple[list[SumSpec], dict[str, Any]]:
    """The ratio specs (``SumSpec`` with mode ``ratio``) of ``df`` and a JSON-safe record of
    the families found (``applied``) and of the members refused (``not_selected``). Only in
    ``mode="auto"``; ``exclude`` names columns that take part in other structure;
    ``not_targets`` columns that may be a base but never a member (a member is computed)."""
    from ectype.profiling.structure import gap_dependence

    pol = resolve_policy(policy)
    diag: dict[str, Any] = {"applied": [], "not_selected": [],
                            "thresholds": {"min_family": MIN_FAMILY,
                                           "median_band": list(MEDIAN_BAND),
                                           "min_spearman": MIN_SPEARMAN}}
    if mode != "auto" or df.height < MIN_ROWS:
        return [], diag
    skip = set(exclude)
    cands = [c for c in columns
             if c.role == Role.FEATURE and c.name in df.columns and c.name not in skip
             and not c.name.startswith("__")
             and c.logical_type in (LogicalType.CONTINUOUS, LogicalType.DISCRETE)]
    vals: dict[str, np.ndarray] = {}
    for c in cands:
        v = np.asarray(column_to_values(df.get_column(c.name), c), dtype=np.float64)
        with np.errstate(invalid="ignore"):
            neg = np.isfinite(v) & (v < 0)
        if neg.any():
            # fewer than m negative values beside at least m that are not are none for a
            # ratio (ADR-0031, R1): left out of the search and of the member tests here,
            # and of the ratio's own column (sums.sums_forward)
            n_neg = int(neg.sum())
            if not few(n_neg, pol) or few(int(np.isfinite(v).sum()) - n_neg, pol):
                continue
            v = np.where(neg, np.nan, v)
        fin = v[np.isfinite(v)]
        # rows and distinct values with m - 1 rows taken away (R3)
        held = np.unique(fin[:20_000], return_counts=True)[1]
        if count_without(fin.size, pol) < MIN_ROWS or distinct_kept(held, pol) < MIN_DISTINCT:
            continue
        vals[c.name] = v
    names = list(vals)
    if len(names) < MIN_FAMILY + 1:
        return [], diag
    rng = stream(seed, "ratios", "sample")
    idx = np.sort(rng.choice(df.height, size=min(df.height, SEARCH_ROWS), replace=False))
    X = np.column_stack([vals[c][idx] for c in names])
    rho = _corr(_ranks(X))
    lo, hi = MEDIAN_BAND
    # candidate members of each base on the sample
    cand: dict[int, list[int]] = {}
    for b in range(len(names)):
        xb = X[:, b]
        for t in (int(x) for x in np.flatnonzero(rho[b] >= MIN_SPEARMAN)):
            if t == b or names[t] in not_targets:
                continue
            ok = np.isfinite(xb) & np.isfinite(X[:, t]) & (xb > 0)
            if count_without(int(ok.sum()), pol) < MIN_ROWS:
                continue
            med = float(np.median(X[ok, t] / xb[ok]))
            if lo <= med <= hi:
                cand.setdefault(b, []).append(int(t))
    # the base is the column the others vary least around: the replicates of one design are
    # near-copies of each other too, but the ratio of a replicate to another one is the ratio
    # of two factors and spreads more than its ratio to the base weight
    spread: dict[int, float] = {}
    for b, members in cand.items():
        xb = X[:, b]
        s: list[float] = []
        for t in members:
            ok = np.isfinite(xb) & np.isfinite(X[:, t]) & (xb > 0) & (X[:, t] > 0)
            s.append(float(np.std(np.log(X[ok, t] / xb[ok])))
                     if count_without(int(ok.sum()), pol) >= MIN_ROWS
                     else np.inf)
        spread[b] = float(np.median(s)) if s else np.inf
    specs: list[SumSpec] = []
    taken: set[int] = set()
    bases: set[int] = set()
    for b in sorted((k for k in cand if len(cand[k]) >= MIN_FAMILY),
                    key=lambda k: (spread[k], -len(cand[k]), k)):
        if b in taken:
            continue
        members = [t for t in cand[b] if t not in taken and t not in bases]
        if len(members) < MIN_FAMILY:
            continue
        kept: list[tuple[int, str | None]] = []
        refused: list[tuple[int, str | None]] = []
        for t in members:
            why = _member(vals[names[b]], vals[names[t]], seed, names[t], gap_dependence,
                          pol)
            (refused if why else kept).append((t, why))
        if len(kept) < MIN_FAMILY:
            continue
        bases.add(b)
        for t, _ in kept:
            taken.add(t)
            specs.append(SumSpec(total=names[b], parts=[names[t]], mode="ratio",
                                 latents=[ratio_name(names[t])], rounding="independent",
                                 source="detected"))
        diag["applied"].append({"base": names[b], "members": [names[t] for t, _ in kept],
                                "spearman_min": coarsen(float(min(rho[b, t] for t, _ in kept)),
                                                        pol)})
        for t, why in refused:
            diag["not_selected"].append({"base": names[b], "column": names[t], "reason": why})
    return specs, diag


def _rows_text(count: int, total: int, policy: DisclosurePolicySpec) -> str:
    """A number of rows as a reason may quote it (ADR-0031, R6): a stored count, and "fewer
    than m" for 0 to ``m - 1`` (one text for none and for a few). Under ``research`` the
    count. (The wording of ``profiling.coordinates``.)"""
    from ectype.profiling.coordinates import _rows_text as text

    return text(count, total, policy)


def _member(base: np.ndarray, part: np.ndarray, seed: int, name: str,
            gap_dependence: Any, policy: DisclosurePolicySpec | None = None) -> str | None:
    """Why ``part`` is not modelled as ``base * ratio`` (None: it is), on every row."""
    pol = resolve_policy(policy)
    pres_b, pres_t = np.isfinite(base), np.isfinite(part)
    both = pres_b & pres_t
    n = int(both.sum())
    # nulls: the part is empty where the base is (a ratio of an empty base is unknown); the
    # allowance is never below m - 1 rows (ADR-0031, R1)
    mismatch = int((pres_t & ~pres_b).sum())
    if mismatch > max(tolerance.STRAY * max(n, 1), allowed_strays(0, 0.0, pol)):
        return (f"present without its base on "
                f"{_rows_text(mismatch, int(pres_t.sum()), pol)} row(s)")
    zero = both & (base == 0)
    lost = int((zero & (part != 0)).sum())
    verdict = tolerance.judge(lost, n)
    if not verdict.holds:
        return (f"not zero where the base is zero on {_rows_text(lost, n, pol)} of "
                f"{stored_count(n, base.size, pol)} row(s)")
    pos = both & (base > 0) & (part > 0)
    if count_without(int(pos.sum()), pol) < MIN_ROWS:
        return "too few rows on which both are positive"
    rng = stream(seed, "ratios", "dependence", name)
    dep = gap_dependence(np.log(base[pos]), np.log(part[pos]), 1, clamp=False, rng=rng)
    if dep["target_ks"] > dep["limit"]:
        return (f"the ratio would distort the column (distance {dep['target_ks']:.3g} > "
                f"{dep['limit']:.3g})")
    return None
