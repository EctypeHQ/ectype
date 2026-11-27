"""Chow-Liu trees and conditional probability tables over categorical columns (M17).

One Gaussian latent per nominal column cannot represent an arbitrary contingency table, so the
encoder (``models/encoding.py``) decodes some categorical columns *conditionally* on a parent
categorical column (a Rosenblatt-style conditional-interval decode). This module learns which
parent each column gets and the table ``P(child | parent)``:

* :func:`chow_liu_parents` -- a maximum spanning forest on pairwise mutual information (Chow &
  Liu, 1968). Edges need MI above ``min_mi`` plus the plug-in bias ``(ka - 1)(kb - 1) / 2n``.
  Only columns with at most ``max_parent_levels`` levels may be parents: the spanning forest is
  built over those, then each higher-cardinality column is attached as a leaf to its
  best-MI low-cardinality neighbour. Each tree is rooted at its highest-degree node and
  oriented away from the root.
* :func:`fit_cpt` -- ``P(child | parent)`` from counts, with disclosure controls: parent levels
  with fewer than ``policy.rare_cell_min`` rows back off to the child marginal entirely; inside
  a parent level, cells below ``rare_cell_min`` are suppressed, and their pooled mass (rounded
  up to at least ``rare_cell_min``, as in ``pool_categories``) is redistributed over the
  suppressed cells in proportion to the child marginal. The row is then smoothed toward the
  marginal with ``pseudo_count`` pseudo-observations and coarsened to the policy's significant
  digits.

All inputs are integer codes (float arrays, NaN for null) aligned with each column's
categorical marginal labels, including the trailing ``"__other__"`` code. Pure numpy; no
randomness.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ectype.fingerprint.disclosure import coarsen, coarsen_array
from ectype.fingerprint.schema import DisclosurePolicySpec

KIND_CPT_TREE = "cpt_tree"
MAX_PARENT_LEVELS = 50
MIN_MI = 0.005          # nats, on top of the plug-in bias
PSEUDO_COUNT = 1.0
MI_MAX_ROWS = 200_000   # deterministic stride subsample for the MI matrix


@dataclass
class ConditionalTable:
    """``probs[p, c] = P(child = c | parent = p)`` over marginal codes (rows sum to 1)."""

    child: str
    parent: str
    probs: np.ndarray
    backed_off: np.ndarray          # bool per parent level: row is the child marginal
    mutual_information: float
    pseudo_count: float


def _complete_codes(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(a) & np.isfinite(b)
    return a[ok].astype(np.int64), b[ok].astype(np.int64)


def contingency(a: np.ndarray, b: np.ndarray, ka: int, kb: int) -> np.ndarray:
    """Counts table (ka, kb) of complete pairs of codes."""
    x, y = _complete_codes(np.asarray(a, float), np.asarray(b, float))
    x, y = np.clip(x, 0, ka - 1), np.clip(y, 0, kb - 1)
    return np.bincount(x * kb + y, minlength=ka * kb).reshape(ka, kb).astype(float)


def mutual_information(table: np.ndarray) -> float:
    """Plug-in mutual information (nats) of a counts table."""
    n = table.sum()
    if n <= 0:
        return 0.0
    p = table / n
    pa = p.sum(axis=1, keepdims=True)
    pb = p.sum(axis=0, keepdims=True)
    nz = p > 0
    return float(np.sum(p[nz] * np.log(p[nz] / (pa @ pb)[nz])))


def _stride(n: int, cap: int) -> np.ndarray:
    if n <= cap:
        return np.arange(n)
    return np.linspace(0, n - 1, cap).astype(np.int64)


def chow_liu_parents(codes: Mapping[str, np.ndarray], levels: Mapping[str, int], *,
                     max_parent_levels: int = MAX_PARENT_LEVELS, min_mi: float = MIN_MI,
                     root_priority: Mapping[str, float] | None = None,
                     ) -> tuple[dict[str, str], dict[str, float]]:
    """Chow-Liu forest over ``codes`` (iteration order = tie-break order).

    Each tree is rooted at its node with the largest ``root_priority`` (then highest degree).
    The encoder passes each column's strongest numeric association (eta^2): the root keeps
    its marginal latent, so its numeric relations pass through the copula unchanged.

    Returns ``(parents, mi)``: ``parents[child] = parent`` for every non-root column, and the
    MI of each chosen edge keyed by child.
    """
    names = list(codes)
    if len(names) < 2:
        return {}, {}
    n_all = len(next(iter(codes.values())))
    idx = _stride(n_all, MI_MAX_ROWS)
    sub = {c: np.asarray(codes[c], float)[idx] for c in names}
    edges: list[tuple[float, int, int]] = []
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            b = names[j]
            ka, kb = int(levels[a]), int(levels[b])
            if ka < 2 or kb < 2:
                continue
            if ka > max_parent_levels and kb > max_parent_levels:
                continue
            t = contingency(sub[a], sub[b], ka, kb)
            n = t.sum()
            if n <= 0:
                continue
            mi = mutual_information(t)
            if mi > min_mi + (ka - 1) * (kb - 1) / (2.0 * n):
                edges.append((mi, i, j))
    edges.sort(key=lambda e: (-e[0], e[1], e[2]))
    low = [levels[c] <= max_parent_levels for c in names]

    # Kruskal over low-cardinality nodes.
    root = list(range(len(names)))

    def find(x: int) -> int:
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    adj: dict[int, list[int]] = {i: [] for i in range(len(names))}
    edge_mi: dict[frozenset[int], float] = {}
    for mi, i, j in edges:
        if not (low[i] and low[j]):
            continue
        ri, rj = find(i), find(j)
        if ri != rj:
            root[ri] = rj
            adj[i].append(j)
            adj[j].append(i)
            edge_mi[frozenset((i, j))] = mi
    # High-cardinality columns become leaves of their best low-cardinality neighbour.
    leaf_parent: dict[int, int] = {}
    for mi, i, j in edges:
        if low[i] and low[j]:
            continue
        hi_node, lo_node = (j, i) if low[i] else (i, j)
        if hi_node not in leaf_parent:
            leaf_parent[hi_node] = lo_node
            edge_mi[frozenset((i, j))] = mi

    parents: dict[str, str] = {}
    mi_out: dict[str, float] = {}
    seen: set[int] = set()
    for start in range(len(names)):
        if start in seen or not low[start]:
            continue
        comp, stack = [], [start]
        seen.add(start)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        if len(comp) == 1:
            continue
        prio = root_priority or {}
        r = min(comp, key=lambda x: (-round(float(prio.get(names[x], 0.0)), 3),
                                     -len(adj[x]), x))
        queue, done = [r], {r}
        while queue:
            x = queue.pop(0)
            for y in sorted(adj[x]):
                if y not in done:
                    done.add(y)
                    parents[names[y]] = names[x]
                    mi_out[names[y]] = edge_mi[frozenset((x, y))]
                    queue.append(y)
    for h, p in leaf_parent.items():
        parents[names[h]] = names[p]
        mi_out[names[h]] = edge_mi[frozenset((h, p))]
    return parents, mi_out


def fit_cpt(child: np.ndarray, parent: np.ndarray, marginal: np.ndarray, k_parent: int,
            policy: DisclosurePolicySpec, *, pseudo_count: float = PSEUDO_COUNT
            ) -> tuple[np.ndarray, np.ndarray]:
    """``(probs, backed_off)`` for ``P(child | parent)`` (see the module docstring)."""
    marginal = np.asarray(marginal, float)
    marginal = marginal / marginal.sum()
    kc = marginal.size
    counts = contingency(parent, child, k_parent, kc)
    rare = float(policy.rare_cell_min)
    probs = np.tile(marginal, (k_parent, 1))
    backed = np.ones(k_parent, dtype=bool)
    for p in range(k_parent):
        row = counts[p]
        n_p = row.sum()
        if n_p < max(rare, 1.0):
            continue
        small = row < rare
        kept = np.where(small, 0.0, row)
        pooled = float(row[small].sum())
        if pooled > 0:
            pooled = max(pooled, rare)
            w = np.where(small, marginal, 0.0)
            kept = kept + pooled * w / w.sum() if w.sum() > 0 else kept
        total = kept.sum() + pseudo_count
        probs[p] = (kept + pseudo_count * marginal) / total
        backed[p] = False
    probs = coarsen_array(probs, policy)
    probs = np.clip(probs, 0.0, None)
    sums = probs.sum(axis=1, keepdims=True)
    probs = np.where(sums > 0, probs / np.where(sums > 0, sums, 1.0), marginal)
    return probs, backed


def fit_cpt_tree(codes: Mapping[str, np.ndarray], marginals: Mapping[str, np.ndarray],
                 policy: DisclosurePolicySpec, *, max_parent_levels: int = MAX_PARENT_LEVELS,
                 min_mi: float = MIN_MI, pseudo_count: float = PSEUDO_COUNT,
                 root_priority: Mapping[str, float] | None = None,
                 ) -> dict[str, ConditionalTable]:
    """Learn the Chow-Liu forest and a :class:`ConditionalTable` for every non-root column.

    ``codes[c]`` are marginal codes (NaN for null), ``marginals[c]`` the marginal probabilities
    per code. Returned dict iterates parents before children.
    """
    levels = {c: int(np.size(marginals[c])) for c in codes}
    parents, mi = chow_liu_parents(codes, levels, max_parent_levels=max_parent_levels,
                                   min_mi=min_mi, root_priority=root_priority)
    out: dict[str, ConditionalTable] = {}
    for child in tree_order(list(codes), parents):
        if child not in parents:
            continue
        par = parents[child]
        probs, backed = fit_cpt(codes[child], codes[par], marginals[child], levels[par],
                                policy, pseudo_count=pseudo_count)
        out[child] = ConditionalTable(child=child, parent=par, probs=probs, backed_off=backed,
                                      mutual_information=coarsen(mi[child], policy),
                                      pseudo_count=pseudo_count)
    return out


def tree_order(names: Sequence[str], parents: Mapping[str, str]) -> list[str]:
    """``names`` reordered so every parent precedes its children (stable by depth)."""
    def depth(c: str) -> int:
        d, seen = 0, {c}
        while c in parents:
            c = parents[c]
            if c in seen:
                raise ValueError("conditional parents contain a cycle")
            seen.add(c)
            d += 1
        return d
    return sorted(names, key=depth)


__all__ = ["KIND_CPT_TREE", "ConditionalTable", "chow_liu_parents", "contingency", "fit_cpt",
           "fit_cpt_tree", "mutual_information", "tree_order"]
