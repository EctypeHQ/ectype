"""Forest-partitioned copula (kind ``"forest_copula"``) over latent standard-normal scores.

An adversarial random forest (ARF; Watson, Blesch, Kapar & Wright, AISTATS 2023) is grown in
the latent space of the mixed-type encoder and its leaves are turned into a density, as in the
paper's FORDE step. Everything is numpy; nothing is pickled.

* **Coordinates.** The forest works on whitened scores ``w = A^-1 z`` with ``A = R^(1/2)``, the
  symmetric square root of the latent sample correlation, and its draws are mapped back as
  ``z = M w``. ``M = A`` by default; when the encoder's rank moments are passed (``hermite`` /
  ``attenuation``, as for the Gaussian copula) ``M = R*^(1/2)`` with ``R*`` the Gaussian
  copula's rank-moment (polychoric-type) correlation, which undoes the dilution that jittering
  inside category intervals causes. Axis-aligned leaves with independent columns cannot hold
  a strong linear chain (credit's monthly bills, at latent correlation 0.87, came out at 0.70);
  in whitened coordinates the chain is carried by ``M`` and the forest models what is left.
  ``whiten=False`` is plain ARF on ``z``.
* **Bins.** Every coordinate is cut at the same ``n_bins - 1`` edges ``Phi^-1(k / n_bins)``.
  They are constants of the model, not statistics of the data, and every split threshold is
  one of them (stored as a bin index).
* **Trees.** Histogram Gini classification trees grown level by level: a bootstrap sample of
  the real + synthetic rows, ``floor(sqrt(d))`` candidate coordinates per split (or
  ``max_features``), at least ``min_samples_leaf`` bootstrap rows per leaf (``2 * leaf_min``:
  about half of a leaf is real), depth at most ``max_depth``.
* **Adversarial loop.** The first synthetic table permutes each coordinate independently (the
  product of the marginals); a forest learns to tell it from the real rows. While the
  out-of-bag accuracy exceeds ``0.5 + delta`` (at most ``max_iters`` rounds; ``early_stop``
  ends the loop when the accuracy stops falling) the next synthetic table is drawn from the
  current forest's leaf model -- pruned and fitted exactly as the stored model, so the
  discriminator sees the leaves' truncated-normal smoothing -- and a new forest is trained
  against it. The leaf model whose table the next discriminator found hardest to tell from
  the real rows is kept.
* **Disclosure.** ``leaf_min = max(policy.min_category_support, 5)``. The kept forest is pruned
  on all real fit rows: a leaf holding 1 to ``leaf_min - 1`` of them is removed by replacing
  its parent with its sibling, until every leaf describes at least ``leaf_min`` real rows or
  none. A leaf without real rows describes nobody: it stays in the tree as an empty region
  with zero weight (a suppressed zero cell), so the forest can exclude regions the data never
  visits. Coverages, leaf parameters and ``M`` are coarsened to the policy's significant
  digits; leaf locations are further rounded to multiples of ``LOC_QUANTUM`` and scales and
  coverages to ``STORE_BITS`` significant bits (coarser than any profile; it also lets the
  float32 arrays compress about 2:1). No row-level value is stored.
* **Leaves (FORDE).** A leaf stores its *coverage* (its share of the real rows) and, per
  coordinate, a truncated normal on the leaf's box (the splits on its path, intersected with
  ``[-Z_LIMIT, Z_LIMIT]``) fitted to its real rows by maximum likelihood, which for a
  truncated normal matches their mean and variance (Newton in the natural parameters).
* **Sampling.** Pick a leaf with probability ``coverage / n_trees`` (a tree uniformly, then a
  leaf in proportion to its coverage), draw each coordinate independently from its truncated
  normal by inverse CDF (in log space), map back with ``M``, and **re-standardise** every
  column to exactly N(0, 1) through the model's own marginal: ``z = Phi^-1(F_j(x))`` with
  ``F_j`` a quantile grid computed at fit time from ``GRID_SAMPLE`` seeded draws of the model
  (model-derived, not data) and linear interpolation in it. The output is the copula of the
  forest density, as for the mixture copula.

Spec: ``params`` hold the columns, the hyper-parameters, the iteration count and out-of-bag
accuracies; ``arrays`` hold ``bin_edges``, ``leaf_coverage``, ``leaf_loc``, ``leaf_scale``,
``mixing`` (``M``) and ``marginal_quantiles`` (float32), ``nodes`` (int32 ``(nodes, 4)``:
coordinate, threshold bin, left, right; a leaf has coordinate ``-1`` and its row in the leaf
arrays in ``left``, ``-1`` when empty; the trees are concatenated with node ids local to each
tree) and ``tree_offsets`` (int32).
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
from scipy import special

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import rank_only
from ectype.fingerprint.schema import DisclosurePolicySpec, ModelSpec
from ectype.models.base import JOINTS, JointModel
from ectype.models.copulas import _check_z, nearest_correlation, sample_correlation

DEFAULT_TREES = 10
DEFAULT_BINS = 64
DEFAULT_MAX_DEPTH = 48
DEFAULT_DELTA = 0.01
DEFAULT_MAX_ITERS = 10
#: fit rows above this are subsampled (fit time and leaf count grow with the row count)
MAX_FIT_ROWS = 50_000
#: smallest leaf the disclosure rule allows, whatever the policy says
MIN_LEAF_FLOOR = 5
#: latent scores are clipped to about +-6.1 by the encoder; boxes are cut at this bound
Z_LIMIT = 8.5
#: the marginal quantile grid: ``GRID_POINTS`` normal scores evenly spaced on
#: ``[-GRID_Z, GRID_Z]``, estimated from ``GRID_SAMPLE`` seeded model draws
GRID_POINTS = 151
GRID_Z = 3.75
GRID_SAMPLE = 1 << 17
#: grid steps used for the slope of the linear extrapolation beyond the grid
_EXTRAP_STEPS = 10
#: smallest stored truncated-normal scale (latent units)
MIN_SCALE = 1e-3
#: truncated-normal fit: data-standardised bounds beyond this do not bind
_FREE = 5.0
#: ... the quadrature domain is cut at this many data standard deviations
_SPAN = 8.0
#: ... and the parent scale / location are kept within these (data standard deviations)
_MAX_PARENT_SCALE = 8.0
_MAX_PARENT_SHIFT = 30.0
_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
#: whitening: eigenvalues of the latent correlation are floored here before the square root
MIN_WHITEN_EIGENVALUE = 1e-3
#: a latent column whose rank variance ``12 * sum(coef^2)`` (encoder moments) is below this is
#: jittered (ties, categories, indicators, imputed missing scores)
CONTINUOUS_RANK_VARIANCE = 0.95
#: stored leaf locations are multiples of ``LOC_QUANTUM``; scales and coverages keep
#: ``STORE_BITS`` significant bits (coarser than any profile's significant digits, and the
#: zeroed low mantissa bits make the float32 arrays compress about 2:1)
LOC_QUANTUM = 2.0 ** -10
STORE_BITS = 10


class _Tree(NamedTuple):
    feature: np.ndarray     # int64 (m,), -1 for a leaf
    threshold: np.ndarray   # int64 (m,), go left iff bin <= threshold
    left: np.ndarray        # int64 (m,)
    right: np.ndarray       # int64 (m,)
    value: np.ndarray       # float64 (m,), share of real rows (training only)


def leaf_min_for(policy: DisclosurePolicySpec) -> int:
    """The smallest number of real rows a stored leaf may describe."""
    return max(int(policy.min_category_support), MIN_LEAF_FLOOR)


def _coarsen(a: np.ndarray, policy: DisclosurePolicySpec) -> np.ndarray:
    """Vectorised ``disclosure.coarsen``: round to the policy's significant digits."""
    a = np.asarray(a, dtype=np.float64)
    out = a.copy()
    ok = np.isfinite(a) & (a != 0)
    if ok.any():
        e = np.floor(np.log10(np.abs(a[ok])))
        scale = 10.0 ** (int(policy.significant_digits) - 1 - e)
        out[ok] = np.round(a[ok] * scale) / scale
    return out


def _f32(a: np.ndarray) -> np.ndarray:
    """The float64 values a float32 array stores (fit and load see identical numbers)."""
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def bin_edges(n_bins: int) -> np.ndarray:
    """Interior bin edges ``Phi^-1(k / n_bins)``, ``k = 1..n_bins-1`` (float32 values). They are
    constants of the model, not statistics of the data, so the policy has nothing to coarsen."""
    k = np.arange(1, n_bins, dtype=np.float64)
    return _f32(special.ndtri(k / n_bins))


def _binize(z: np.ndarray, edges: np.ndarray) -> np.ndarray:
    out = np.empty(z.shape, dtype=np.uint8)
    for j in range(z.shape[1]):
        out[:, j] = np.searchsorted(edges, z[:, j], side="right")
    return out


# ---------------------------------------------------------------------------------------------
# Trees: histogram-based Gini classification trees, grown level by level
# ---------------------------------------------------------------------------------------------

def _grow(xb: np.ndarray, y: np.ndarray, weight: np.ndarray, rng: np.random.Generator, *,
          m_try: int, min_leaf: int, max_depth: int, n_bins: int) -> _Tree:
    """One classification tree on the rows with bootstrap count ``weight > 0``.

    Splits go left when ``bin <= threshold``. A node is split by the best Gini decrease among
    ``m_try`` random columns (fresh per node) and every threshold that leaves at least
    ``min_leaf`` (weighted) bootstrap rows on both sides; pure nodes, nodes with fewer than
    ``2 * min_leaf`` rows and nodes at ``max_depth`` are leaves.
    """
    d = xb.shape[1]
    nb = int(n_bins)
    rows = np.flatnonzero(weight > 0)
    r_w = weight[rows].astype(np.float64)
    r_w1 = r_w * y[rows]
    r_pos = np.zeros(rows.size, dtype=np.int64)       # position of the row's node in level
    n_level = 1
    first_id = 0
    feats_out: list[np.ndarray] = []
    thr_out: list[np.ndarray] = []
    left_out: list[np.ndarray] = []
    right_out: list[np.ndarray] = []
    value_out: list[np.ndarray] = []
    slots = np.arange(m_try, dtype=np.int64)
    depth = 0
    while n_level:
        tw = np.bincount(r_pos, weights=r_w, minlength=n_level)
        t1 = np.bincount(r_pos, weights=r_w1, minlength=n_level)
        feature = np.full(n_level, -1, dtype=np.int64)
        threshold = np.full(n_level, -1, dtype=np.int64)
        left = np.full(n_level, -1, dtype=np.int64)
        right = np.full(n_level, -1, dtype=np.int64)
        value = np.divide(t1, tw, out=np.zeros(n_level), where=tw > 0)
        can = (tw >= 2 * min_leaf) & (t1 > 1e-9) & (tw - t1 > 1e-9)
        if depth >= max_depth:
            can[:] = False
        sub = np.flatnonzero(can)
        split = np.zeros(n_level, dtype=bool)
        n_next = 0
        if sub.size:
            s = sub.size
            where = np.full(n_level, -1, dtype=np.int64)
            where[sub] = np.arange(s)
            sel = np.flatnonzero(can[r_pos])
            sp = where[r_pos[sel]]
            feats = np.argpartition(rng.random((s, d)), m_try - 1, axis=1)[:, :m_try] \
                if m_try < d else np.tile(np.arange(d), (s, 1))
            vals = xb[rows[sel][:, None], feats[sp]]
            key = ((sp[:, None] * m_try + slots[None, :]) * nb + vals).ravel()
            size = s * m_try * nb
            hw = np.bincount(key, weights=np.repeat(r_w[sel], m_try), minlength=size)
            h1 = np.bincount(key, weights=np.repeat(r_w1[sel], m_try), minlength=size)
            cw = np.cumsum(hw.reshape(s, m_try, nb), axis=2)[:, :, :-1]
            c1 = np.cumsum(h1.reshape(s, m_try, nb), axis=2)[:, :, :-1]
            tot_w = tw[sub][:, None, None]
            tot_1 = t1[sub][:, None, None]
            rw = tot_w - cw
            r1 = tot_1 - c1
            valid = (cw >= min_leaf) & (rw >= min_leaf)
            with np.errstate(divide="ignore", invalid="ignore"):
                score = (c1 * c1 + (cw - c1) ** 2) / cw + (r1 * r1 + (rw - r1) ** 2) / rw
            score = np.where(valid, score, -np.inf).reshape(s, -1)
            best = np.argmax(score, axis=1)
            best_score = score[np.arange(s), best]
            t0 = tw[sub] - t1[sub]
            parent = (t1[sub] ** 2 + t0 ** 2) / tw[sub]
            ok = np.isfinite(best_score) & (best_score - parent > 1e-9 * tw[sub])
            if ok.any():
                k = np.flatnonzero(ok)
                nodes = sub[k]
                slot, thr = np.divmod(best[k], nb - 1)
                feature[nodes] = feats[k, slot]
                threshold[nodes] = thr
                split[nodes] = True
                n_split = nodes.size
                base = first_id + n_level
                left[nodes] = base + 2 * np.arange(n_split)
                right[nodes] = left[nodes] + 1
                n_next = 2 * n_split
        feats_out.append(feature)
        thr_out.append(threshold)
        left_out.append(left)
        right_out.append(right)
        value_out.append(value)
        if not n_next:
            break
        # route the rows of split nodes to the children (positions in the next level)
        keep = split[r_pos]
        rows, r_w, r_w1, r_pos = rows[keep], r_w[keep], r_w1[keep], r_pos[keep]
        f = feature[r_pos]
        go_right = xb[rows, f] > threshold[r_pos]
        rank = np.cumsum(split) - 1                     # index of the split among the level's
        r_pos = 2 * rank[r_pos] + go_right
        first_id += n_level
        n_level = n_next
        depth += 1
    return _Tree(np.concatenate(feats_out), np.concatenate(thr_out),
                 np.concatenate(left_out), np.concatenate(right_out),
                 np.concatenate(value_out))


def _route(tree: _Tree | tuple[np.ndarray, ...], xb: np.ndarray,
           rows: np.ndarray | None = None) -> np.ndarray:
    """Node id of the leaf each row (of ``xb``, or of ``xb[rows]``) falls into."""
    feature, threshold, left, right = tree[0], tree[1], tree[2], tree[3]
    n = xb.shape[0] if rows is None else rows.size
    node = np.zeros(n, dtype=np.int64)
    idx = np.arange(n)
    while idx.size:
        nd = node[idx]
        f = feature[nd]
        inner = f >= 0
        if not inner.all():
            idx, nd, f = idx[inner], nd[inner], f[inner]
            if not idx.size:
                break
        r = idx if rows is None else rows[idx]
        node[idx] = np.where(xb[r, f] <= threshold[nd], left[nd], right[nd])
    return node


def _train(xb_real: np.ndarray, xb_syn: np.ndarray, rng: np.random.Generator, *,
           n_trees: int, m_try: int, min_leaf: int, max_depth: int,
           n_bins: int) -> tuple[list[_Tree], float]:
    """Train the discriminator forest; returns ``(trees, out-of-bag accuracy)``."""
    xb = np.vstack([xb_real, xb_syn])
    y = np.concatenate([np.ones(len(xb_real)), np.zeros(len(xb_syn))])
    n = len(y)
    trees: list[_Tree] = []
    vote = np.zeros(n)
    count = np.zeros(n)
    for _ in range(n_trees):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        tree = _grow(xb, y, w, rng, m_try=m_try, min_leaf=min_leaf, max_depth=max_depth,
                     n_bins=n_bins)
        oob = np.flatnonzero(w == 0)
        vote[oob] += tree.value[_route(tree, xb, oob)]
        count[oob] += 1.0
        trees.append(tree)
    seen = count > 0
    if not seen.any():
        return trees, 1.0
    p = vote[seen] / count[seen]
    real = y[seen] == 1
    correct = np.where(p > 0.5, real, np.where(p < 0.5, ~real, 0.5)).astype(np.float64)
    return trees, float(correct.mean())


# ---------------------------------------------------------------------------------------------
# Pruning (disclosure), leaf boxes and the leaf model (FORDE)
# ---------------------------------------------------------------------------------------------

def _reachable(feature: np.ndarray, left: np.ndarray, right: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
    """Breadth-first node order from the root and each listed node's depth."""
    order = [np.zeros(1, dtype=np.int64)]
    depth = [np.zeros(1, dtype=np.int64)]
    frontier = order[0]
    level = 0
    while frontier.size:
        inner = frontier[feature[frontier] >= 0]
        level += 1
        frontier = np.column_stack([left[inner], right[inner]]).ravel()
        if frontier.size:
            order.append(frontier)
            depth.append(np.full(frontier.size, level, dtype=np.int64))
    return np.concatenate(order), np.concatenate(depth)


def _prune(tree: _Tree, xb_real: np.ndarray, leaf_min: int) -> _Tree:
    """Remove every leaf holding between 1 and ``leaf_min - 1`` real rows by replacing its
    parent with its sibling (its rows then fall into the sibling's subtree), then renumber the
    surviving nodes breadth-first. Leaves without real rows stay: they describe nobody and
    become empty regions of the tree (zero weight), like a suppressed zero cell."""
    feature, threshold = tree.feature.copy(), tree.threshold.copy()
    left, right = tree.left.copy(), tree.right.copy()
    m = feature.size
    parent = np.full(m, -1, dtype=np.int64)
    inner = np.flatnonzero(feature >= 0)
    parent[left[inner]] = inner
    parent[right[inner]] = inner
    while True:
        cur = (feature, threshold, left, right)
        counts = np.bincount(_route(cur, xb_real), minlength=m)
        nodes, depth = _reachable(feature, left, right)
        is_leaf = feature[nodes] < 0
        c = counts[nodes]
        small = is_leaf & (c > 0) & (c < leaf_min) & (parent[nodes] >= 0)
        if not small.any():
            break
        cand = nodes[small][np.argsort(-depth[small], kind="stable")]
        touched = np.zeros(m, dtype=bool)
        for s in cand:
            p = parent[s]
            if touched[s] or touched[p]:
                continue
            sib = left[p] if right[p] == s else right[p]
            feature[p], threshold[p] = feature[sib], threshold[sib]
            left[p], right[p] = left[sib], right[sib]
            if feature[sib] >= 0:
                parent[left[sib]] = p
                parent[right[sib]] = p
            touched[[p, s, sib]] = True
    nodes, _ = _reachable(feature, left, right)
    new_id = np.full(m, -1, dtype=np.int64)
    new_id[nodes] = np.arange(nodes.size)
    f = feature[nodes]
    inner_new = f >= 0
    lft = np.where(inner_new, new_id[np.where(inner_new, left[nodes], 0)], -1)
    rgt = np.where(inner_new, new_id[np.where(inner_new, right[nodes], 0)], -1)
    return _Tree(f, np.where(inner_new, threshold[nodes], -1), lft, rgt,
                 np.zeros(nodes.size))


def _leaf_boxes(tree: _Tree | tuple[np.ndarray, ...], d: int, n_bins: int
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leaf node ids (breadth-first) and their boxes as bin ranges ``[lo, hi)`` per column."""
    feature, threshold, left, right = tree[0], tree[1], tree[2], tree[3]
    m = feature.size
    lo = np.zeros((m, d), dtype=np.int64)
    hi = np.full((m, d), n_bins, dtype=np.int64)
    nodes, _ = _reachable(feature, left, right)
    for k in nodes:                                    # parents precede children
        f = feature[k]
        if f < 0:
            continue
        lo[left[k]], hi[left[k]] = lo[k], hi[k]
        lo[right[k]], hi[right[k]] = lo[k], hi[k]
        hi[left[k], f] = threshold[k] + 1
        lo[right[k], f] = threshold[k] + 1
    leaves = nodes[feature[nodes] < 0]
    return leaves, lo[leaves], hi[leaves]


class _Forde(NamedTuple):
    """The leaf model of a pruned forest (FORDE)."""

    trees: list[_Tree]       # a leaf's ``left`` is its row in the arrays below, -1 if empty
    tree_of: np.ndarray      # (L,) tree of each leaf
    support: np.ndarray      # (L,) real rows per leaf (>= leaf_min)
    lo: np.ndarray           # (L, d) leaf box in whitened units
    hi: np.ndarray
    loc: np.ndarray          # (L, d) truncated-normal parent location and scale
    scale: np.ndarray

    def weights(self) -> np.ndarray:
        """Mixture weight of every leaf: a tree uniformly, then its coverage."""
        tot = np.bincount(self.tree_of, weights=self.support, minlength=len(self.trees))
        return self.support / tot[self.tree_of] / len(self.trees)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        cum = np.cumsum(self.weights())
        leaf = np.minimum(np.searchsorted(cum / cum[-1], rng.random(n), side="right"),
                          cum.size - 1)
        u = rng.random((n, self.lo.shape[1]))
        return _tn_sample(self.lo[leaf], self.hi[leaf], self.loc[leaf], self.scale[leaf], u)


def _forde_fit(forest: list[_Tree], w: np.ndarray, xb: np.ndarray, leaf_min: int,
               ext: np.ndarray) -> _Forde:
    """Prune every tree on the real rows, then fit each non-empty leaf's coverage and its
    per-column truncated normals (moments of the leaf's real rows, box from the splits)."""
    n, d = w.shape
    n_bins = ext.size - 1
    trees: list[_Tree] = []
    tree_of, cnt_l, lo_l, hi_l, mean_l, var_l = [], [], [], [], [], []
    n_leaf = 0
    for t, tree in enumerate(forest):
        pruned = _prune(tree, xb, leaf_min)
        leaves, lo_b, hi_b = _leaf_boxes(pruned, d, n_bins)
        node_leaf = np.full(pruned.feature.size, -1, dtype=np.int64)
        node_leaf[leaves] = np.arange(leaves.size)
        row_leaf = node_leaf[_route(pruned, xb)]
        cnt = np.bincount(row_leaf, minlength=leaves.size).astype(np.float64)
        s1 = np.empty((leaves.size, d))
        s2 = np.empty((leaves.size, d))
        for j in range(d):
            s1[:, j] = np.bincount(row_leaf, weights=w[:, j], minlength=leaves.size)
            s2[:, j] = np.bincount(row_leaf, weights=w[:, j] ** 2, minlength=leaves.size)
        keep = cnt > 0
        k = int(keep.sum())
        mean = s1[keep] / cnt[keep, None]
        index = np.full(leaves.size, -1, dtype=np.int64)
        index[keep] = n_leaf + np.arange(k)
        left = pruned.left.copy()
        left[leaves] = index
        trees.append(pruned._replace(left=left))
        tree_of.append(np.full(k, t, dtype=np.int64))
        cnt_l.append(cnt[keep])
        lo_l.append(ext[lo_b[keep]])
        hi_l.append(ext[hi_b[keep]])
        mean_l.append(mean)
        var_l.append(np.maximum(s2[keep] / cnt[keep, None] - mean ** 2, 0.0))
        n_leaf += k
    lo, hi = np.vstack(lo_l), np.vstack(hi_l)
    loc, scale = fit_truncnorm(lo.ravel(), hi.ravel(), np.vstack(mean_l).ravel(),
                               np.vstack(var_l).ravel())
    return _Forde(trees, np.concatenate(tree_of), np.concatenate(cnt_l), lo, hi,
                  loc.reshape(n_leaf, d), np.maximum(scale, MIN_SCALE).reshape(n_leaf, d))


# ---------------------------------------------------------------------------------------------
# Truncated normals
# ---------------------------------------------------------------------------------------------

def _log_partition(eta1: np.ndarray, eta2: np.ndarray, x: np.ndarray, x2: np.ndarray,
                   wq: np.ndarray) -> np.ndarray:
    e = eta1[:, None] * x + eta2[:, None] * x2
    top = e.max(axis=1)
    return np.log((wq * np.exp(e - top[:, None])).sum(axis=1)) + top


def _max_step(eta1: np.ndarray, eta2: np.ndarray, s1: np.ndarray, s2: np.ndarray,
              eta2_max: float) -> np.ndarray:
    """Largest step along ``(s1, s2)`` that keeps ``eta2 <= eta2_max`` and
    ``|eta1| <= -2 * _MAX_PARENT_SHIFT * eta2`` (parent scale and shift bounds)."""
    c = 2.0 * _MAX_PARENT_SHIFT
    tau = np.ones_like(eta1)
    for slack, rate in ((eta2_max - eta2, s2), (-c * eta2 - eta1, s1 + c * s2),
                        (-c * eta2 + eta1, -s1 + c * s2)):
        hit = rate > 0
        tau = np.where(hit, np.minimum(tau, np.maximum(slack, 0.0) / np.where(hit, rate, 1.0)),
                       tau)
    return tau


def fit_truncnorm(lo: np.ndarray, hi: np.ndarray, mean: np.ndarray, var: np.ndarray, *,
                  iters: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Parent ``(loc, scale)`` of the normal whose truncation to ``[lo, hi]`` has the given
    mean and variance: the maximum-likelihood truncated normal of rows with those moments.

    The truncated normal is an exponential family in ``(x, x^2)``, so the log-likelihood is
    concave in the natural parameters ``(mu / s^2, -1 / (2 s^2))``: vectorised Newton steps
    with an Armijo backtracking line search, the moments by 32-point Gauss-Legendre
    quadrature in units of the data's standard deviation (domain cut at ``_SPAN``). The parent
    is kept within ``_MAX_PARENT_SCALE`` and ``_MAX_PARENT_SHIFT`` data standard deviations.
    Bounds more than ``_FREE`` standard deviations away do not bind (``loc = mean``,
    ``scale = sd``). Moments that no truncated normal reaches (rows piled at both edges, or
    more steeply than exponentially against one) end at the nearest allowed parent.
    """
    lo, hi, mean = (np.asarray(v, dtype=np.float64) for v in (lo, hi, mean))
    sd = np.sqrt(np.maximum(np.asarray(var, dtype=np.float64), MIN_SCALE ** 2))
    loc, scale = mean.copy(), sd.copy()
    with np.errstate(invalid="ignore"):
        a = (lo - mean) / sd
        b = (hi - mean) / sd
    bind = (a > -_FREE) | (b < _FREE)
    if not bind.any():
        return loc, scale
    a = np.clip(a[bind], -_SPAN, 0.0)
    b = np.clip(b[bind], 0.0, _SPAN)
    half, mid = 0.5 * (b - a), 0.5 * (b + a)
    x = mid[:, None] + half[:, None] * _GL_X[None, :]
    wq = half[:, None] * _GL_W[None, :]
    x2 = x * x
    k = a.size
    eta1, eta2 = np.zeros(k), np.full(k, -0.5)
    eta2_max = -0.5 / _MAX_PARENT_SCALE ** 2
    active = np.ones(k, dtype=bool)
    for _ in range(iters):
        idx = np.flatnonzero(active)
        if not idx.size:
            break
        xi, xi2, wi = x[idx], x2[idx], wq[idx]
        e1, e2 = eta1[idx], eta2[idx]
        e = e1[:, None] * xi + e2[:, None] * xi2
        top = e.max(axis=1)
        p = wi * np.exp(e - top[:, None])
        zsum = p.sum(axis=1)
        p /= zsum[:, None]
        log_z = np.log(zsum) + top
        px = p * xi
        px2 = px * xi
        m1, m2 = px.sum(axis=1), px2.sum(axis=1)
        m3, m4 = (px2 * xi).sum(axis=1), (px2 * xi2).sum(axis=1)
        g1, g2 = -m1, 1.0 - m2                       # gradient of the log-likelihood
        done = (np.abs(g1) < 1e-9) & (np.abs(g2) < 1e-9)
        c11, c12, c22 = m2 - m1 * m1, m3 - m1 * m2, m4 - m2 * m2
        det = c11 * c22 - c12 * c12
        safe = (det > 1e-300) & ~done
        s1 = np.where(safe, (c22 * g1 - c12 * g2) / np.where(safe, det, 1.0), 0.0)
        s2 = np.where(safe, (c11 * g2 - c12 * g1) / np.where(safe, det, 1.0), 0.0)
        ll = e2 - log_z                               # loglik per row at t = (0, 1)
        slope = g1 * s1 + g2 * s2                     # >= 0 (positive-definite Hessian)
        # stay strictly inside the bounds: an iterate on the boundary whose Newton direction
        # points outwards could not move again, even when the optimum is interior
        tau = _max_step(e1, e2, s1, s2, eta2_max)
        tau = np.where(tau < 1.0, 0.5 * tau, 1.0)
        accept = np.zeros(idx.size, dtype=bool)
        new1, new2 = e1.copy(), e2.copy()
        for _ in range(12):
            todo = np.flatnonzero(safe & ~accept & (tau > 1e-9))
            if not todo.size:
                break
            t1 = e1[todo] + tau[todo] * s1[todo]
            t2 = np.minimum(e2[todo] + tau[todo] * s2[todo], eta2_max)
            ll_new = t2 - _log_partition(t1, t2, xi[todo], xi2[todo], wi[todo])
            ok = ll_new >= ll[todo] + 1e-4 * tau[todo] * slope[todo] - 1e-12
            hit = todo[ok]
            new1[hit], new2[hit] = t1[ok], t2[ok]
            accept[hit] = True
            tau[todo[~ok]] *= 0.25
        eta1[idx], eta2[idx] = new1, new2
        active[idx[~safe | ~accept]] = False
    sig2 = -0.5 / eta2
    loc[bind] = mean[bind] + sd[bind] * eta1 * sig2
    scale[bind] = sd[bind] * np.sqrt(sig2)
    return loc, scale
    a = np.clip(a[bind], -_SPAN, 0.0)
    b = np.clip(b[bind], 0.0, _SPAN)
    half, mid = 0.5 * (b - a), 0.5 * (b + a)
    x = mid[:, None] + half[:, None] * _GL_X[None, :]
    wq = half[:, None] * _GL_W[None, :]
    x2 = x * x
    k = a.size
    eta1, eta2 = np.zeros(k), np.full(k, -0.5)
    eta2_max = -0.5 / _MAX_PARENT_SCALE ** 2
    active = np.ones(k, dtype=bool)
    for _ in range(iters):
        idx = np.flatnonzero(active)
        if not idx.size:
            break
        xi, xi2, wi = x[idx], x2[idx], wq[idx]
        e1, e2 = eta1[idx], eta2[idx]
        e = e1[:, None] * xi + e2[:, None] * xi2
        top = e.max(axis=1)
        p = wi * np.exp(e - top[:, None])
        zsum = p.sum(axis=1)
        p /= zsum[:, None]
        log_z = np.log(zsum) + top
        m1 = (p * xi).sum(axis=1)
        m2 = (p * xi2).sum(axis=1)
        m3 = (p * xi2 * xi).sum(axis=1)
        m4 = (p * xi2 * xi2).sum(axis=1)
        g1, g2 = -m1, 1.0 - m2                       # gradient of the log-likelihood
        c11, c12, c22 = m2 - m1 * m1, m3 - m1 * m2, m4 - m2 * m2
        det = c11 * c22 - c12 * c12
        safe = det > 1e-300
        s1 = np.where(safe, (c22 * g1 - c12 * g2) / np.where(safe, det, 1.0), 0.0)
        s2 = np.where(safe, (c11 * g2 - c12 * g1) / np.where(safe, det, 1.0), 0.0)
        ll = e2 - log_z                               # loglik per row at t = (0, 1)
        slope = g1 * s1 + g2 * s2                     # >= 0 (positive-definite Hessian)
        # stay strictly inside the bounds: an iterate on the boundary whose Newton direction
        # points outwards could not move again, even when the optimum is interior
        tau = _max_step(e1, e2, s1, s2, eta2_max)
        tau = np.where(tau < 1.0, 0.5 * tau, 1.0)
        accept = np.zeros(idx.size, dtype=bool)
        new1, new2 = e1.copy(), e2.copy()
        for _ in range(30):
            todo = np.flatnonzero(~accept & (tau > 1e-12))
            if not todo.size:
                break
            t1 = e1[todo] + tau[todo] * s1[todo]
            t2 = np.minimum(e2[todo] + tau[todo] * s2[todo], eta2_max)
            ll_new = t2 - _log_partition(t1, t2, xi[todo], xi2[todo], wi[todo])
            ok = ll_new >= ll[todo] + 1e-4 * tau[todo] * slope[todo] - 1e-13
            hit = todo[ok]
            new1[hit], new2[hit] = t1[ok], t2[ok]
            accept[hit] = True
            tau[todo[~ok]] *= 0.5
        moved = np.abs(new1 - e1) + np.abs(new2 - e2)
        eta1[idx], eta2[idx] = new1, new2
        converged = (np.abs(g1) < 1e-10) & (np.abs(g2) < 1e-10)
        active[idx[converged | ~safe | ~accept | (moved < 1e-14)]] = False
    sig2 = -0.5 / eta2
    loc[bind] = mean[bind] + sd[bind] * eta1 * sig2
    scale[bind] = sd[bind] * np.sqrt(sig2)
    return loc, scale


def _tn_sample(lo: np.ndarray, hi: np.ndarray, loc: np.ndarray, scale: np.ndarray,
               u: np.ndarray) -> np.ndarray:
    """Inverse-CDF draws from ``N(loc, scale^2)`` truncated to ``[lo, hi]`` (vectorised). The
    box is mirrored into the lower half and the CDF handled in log space
    (``log_ndtr`` / ``ndtri_exp``), so boxes deep in a tail neither cancel nor underflow."""
    a = (lo - loc) / scale
    b = (hi - loc) / scale
    flip = (a + b) > 0.0
    a2 = np.where(flip, -b, a)
    b2 = np.where(flip, -a, b)
    la, lb = special.log_ndtr(a2), special.log_ndtr(b2)
    with np.errstate(divide="ignore"):
        lp = lb + np.log(u + (1.0 - u) * np.exp(np.minimum(la - lb, 0.0)))
    t = special.ndtri_exp(np.minimum(lp, 0.0))
    t = np.where(flip, -t, t)
    return np.clip(loc + scale * t, lo, hi)


def _tn_logpdf(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, loc: np.ndarray,
               scale: np.ndarray) -> np.ndarray:
    a = (lo - loc) / scale
    b = (hi - loc) / scale
    flip = (a + b) > 0.0
    a2 = np.where(flip, -b, a)
    b2 = np.where(flip, -a, b)
    la, lb = special.log_ndtr(a2), special.log_ndtr(b2)
    with np.errstate(divide="ignore"):
        log_z = lb + np.log1p(-np.exp(np.minimum(la - lb, 0.0)))
    t = (x - loc) / scale
    out = -0.5 * t * t - 0.5 * math.log(2.0 * math.pi) - np.log(scale) - log_z
    return np.where((x >= lo) & (x <= hi), out, -np.inf)


def _interp(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Piecewise-linear map through ``(xp, fp)`` with linear extrapolation beyond the ends
    (slope over the last ``_EXTRAP_STEPS`` grid steps)."""
    y = np.interp(x, xp, fp)
    k = min(_EXTRAP_STEPS, xp.size - 1)
    below, above = x < xp[0], x > xp[-1]
    if below.any():
        s = (fp[k] - fp[0]) / max(xp[k] - xp[0], 1e-12)
        y[below] = fp[0] + (x[below] - xp[0]) * s
    if above.any():
        s = (fp[-1] - fp[-1 - k]) / max(xp[-1] - xp[-1 - k], 1e-12)
        y[above] = fp[-1] + (x[above] - xp[-1]) * s
    return y


def _strictly_increasing_f32(q: np.ndarray) -> np.ndarray:
    """Cast a sorted grid to float32 and nudge ties up by one float32 step."""
    out = np.asarray(q, dtype=np.float32).copy()
    for row in out.reshape(-1, out.shape[-1]):
        for i in range(1, row.size):
            if row[i] <= row[i - 1]:
                row[i] = np.nextafter(row[i - 1], np.float32(np.inf))
    return out


# ---------------------------------------------------------------------------------------------
# Storage quantisation and whitening
# ---------------------------------------------------------------------------------------------

def _round_abs(a: np.ndarray, quantum: float) -> np.ndarray:
    return np.round(np.asarray(a, dtype=np.float64) / quantum) * quantum


def _round_rel(a: np.ndarray, bits: int) -> np.ndarray:
    """Round to ``bits`` significant binary digits (exact in float32, compresses well)."""
    m, e = np.frexp(np.asarray(a, dtype=np.float64))
    return np.ldexp(np.round(m * 2.0 ** bits) / 2.0 ** bits, e)


def _sqrt_correlation(r: np.ndarray, policy: DisclosurePolicySpec) -> np.ndarray:
    """Symmetric square root of a correlation matrix (policy-coarsened, eigenvalues floored at
    ``MIN_WHITEN_EIGENVALUE``), as float32 values."""
    r = _coarsen(0.5 * (r + r.T), policy)
    np.fill_diagonal(r, 1.0)
    ev, vec = np.linalg.eigh(r)
    a = (vec * np.sqrt(np.maximum(ev, MIN_WHITEN_EIGENVALUE))) @ vec.T
    return _f32(_coarsen(0.5 * (a + a.T), policy))


def whitening_matrix(z: np.ndarray, policy: DisclosurePolicySpec) -> np.ndarray:
    """``A = R^(1/2)`` of the latent sample correlation ``R``: ``w = A^-1 z`` has uncorrelated
    columns (see ``_sqrt_correlation``)."""
    return _sqrt_correlation(nearest_correlation(sample_correlation(z)), policy)


def rank_mixing_matrix(z: np.ndarray, columns: list[str], policy: DisclosurePolicySpec,
                       moments: Any) -> np.ndarray:
    """Square root of the latent correlation with the jitter dilution undone.

    Jittering inside a value's interval (ties, categories, missingness indicators, imputed
    missing scores) makes a column's latent sample correlations weaker than its association.
    For every pair involving such a column the correlation is the Gaussian copula's
    rank-moment estimate ``R*`` (tie-aware Spearman / polychoric-type inversion, see
    ``GaussianCopula.fit``); pairs of continuous columns keep the sample correlation, since
    ``R*`` assumes Gaussian dependence and would bend the structure the forest models. A
    column counts as jittered when its rank variance ``12 * sum(coef^2)`` (1 for a continuous,
    fully observed column) is below ``CONTINUOUS_RANK_VARIANCE``.
    """
    from ectype.models.copulas import GaussianCopula

    star = np.asarray(GaussianCopula.fit(z, columns, policy=policy, hermite=moments).corr,
                      dtype=np.float64)
    jit = 12.0 * np.sum(np.asarray(moments.coef, dtype=np.float64) ** 2, axis=1) \
        < CONTINUOUS_RANK_VARIANCE
    r = np.where(jit[:, None] | jit[None, :], star, sample_correlation(z))
    return _sqrt_correlation(nearest_correlation(r), policy)


# ---------------------------------------------------------------------------------------------
# The joint model
# ---------------------------------------------------------------------------------------------

@JOINTS.register()
class ForestCopula(JointModel):
    kind = "forest_copula"

    def __init__(self, columns: list[str], *, edges: np.ndarray, nodes: np.ndarray,
                 tree_offsets: np.ndarray, coverage: np.ndarray, loc: np.ndarray,
                 scale: np.ndarray, mixing: np.ndarray | None = None,
                 quantiles: np.ndarray | None = None, grid_z: float = GRID_Z,
                 info: dict[str, Any] | None = None) -> None:
        self.columns = list(columns)
        d = len(self.columns)
        self.edges = _f32(np.asarray(edges, dtype=np.float64).ravel())
        self.n_bins = self.edges.size + 1
        self.nodes = np.asarray(nodes, dtype=np.int64).reshape(-1, 4)
        self.tree_offsets = np.asarray(tree_offsets, dtype=np.int64).ravel()
        self.coverage = _f32(np.asarray(coverage, dtype=np.float64).ravel())
        n_leaves = self.coverage.size
        self.loc = _f32(np.asarray(loc, dtype=np.float64).reshape(n_leaves, d))
        self.scale = _f32(np.asarray(scale, dtype=np.float64).reshape(n_leaves, d))
        self.mixing = np.eye(d) if mixing is None else _f32(
            np.asarray(mixing, dtype=np.float64).reshape(d, d))
        self.grid_z = float(grid_z)
        self.info = dict(info or {})
        self._validate()
        self.grid_levels = np.linspace(-self.grid_z, self.grid_z, GRID_POINTS)
        if quantiles is None:
            self.quantiles = np.tile(self.grid_levels, (d, 1))
        else:
            self.quantiles = _f32(np.asarray(quantiles, dtype=np.float64).reshape(d, -1))
            if self.quantiles.shape[1] != GRID_POINTS or not np.all(
                    np.diff(self.quantiles, axis=1) > 0):
                raise ValueError("forest marginal grid must be strictly increasing with "
                                 f"{GRID_POINTS} points per column")
        # boxes in whitened units, and the leaf mixture weights (tree uniform x coverage)
        ext = np.concatenate([[-Z_LIMIT], np.clip(self.edges, -Z_LIMIT, Z_LIMIT), [Z_LIMIT]])
        self._lo = np.empty((n_leaves, d))
        self._hi = np.empty((n_leaves, d))
        weights = np.zeros(n_leaves)
        n_trees = self.tree_offsets.size - 1
        for t in range(n_trees):
            tree = self._tree(t)
            leaves, lo_b, hi_b = _leaf_boxes(tree, d, self.n_bins)
            ids = tree[2][leaves]
            full = ids >= 0                               # empty leaves carry no weight
            ids = ids[full]
            self._lo[ids], self._hi[ids] = ext[lo_b[full]], ext[hi_b[full]]
            cov = self.coverage[ids]
            weights[ids] = cov / max(float(cov.sum()), 1e-300) / n_trees
        self._weights = weights
        self._cum = np.cumsum(weights)
        self._cum /= self._cum[-1]

    # -- structure ----------------------------------------------------------------------------
    def _tree(self, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nd = self.nodes[self.tree_offsets[t]:self.tree_offsets[t + 1]]
        return nd[:, 0], nd[:, 1], nd[:, 2], nd[:, 3]

    def _validate(self) -> None:
        d = len(self.columns)
        nodes, off = self.nodes, self.tree_offsets
        n_leaves = self.coverage.size
        if off.size < 2 or off[0] != 0 or off[-1] != len(nodes) or np.any(np.diff(off) < 1):
            raise ValueError("invalid forest tree offsets")
        if not np.all(np.diff(self.edges) > 0):
            raise ValueError("forest bin edges must be strictly increasing")
        if self.n_bins > 256:
            raise ValueError("forest supports at most 256 bins")
        seen = np.zeros(n_leaves, dtype=np.int64)
        for t in range(off.size - 1):
            f, thr, lft, rgt = (np.asarray(c) for c in self._tree(t))
            m = f.size
            inner = f >= 0
            ids = np.arange(m)
            if np.any(f >= d) or np.any(f < -1):
                raise ValueError("forest split refers to an unknown column")
            if np.any(inner & ((thr < 0) | (thr >= self.n_bins - 1))):
                raise ValueError("forest split threshold outside the bins")
            if np.any(inner & ((lft <= ids) | (rgt <= ids) | (lft >= m) | (rgt >= m))):
                raise ValueError("forest children must follow their parent within the tree")
            kids = np.concatenate([lft[inner], rgt[inner]])
            if kids.size != np.unique(kids).size or kids.size != m - 1:
                raise ValueError("forest tree is not a binary tree")
            leaf_ids = lft[~inner]                      # -1: an empty leaf (no real rows)
            if np.any((leaf_ids < -1) | (leaf_ids >= n_leaves)) or not np.any(leaf_ids >= 0):
                raise ValueError("forest leaf index out of range")
            np.add.at(seen, leaf_ids[leaf_ids >= 0], 1)
        if np.any(seen != 1):
            raise ValueError("every forest leaf must belong to exactly one tree")
        if np.any(self.coverage <= 0) or not np.all(np.isfinite(self.coverage)):
            raise ValueError("forest leaf coverage must be positive")
        if not (np.all(np.isfinite(self.loc)) and np.all(np.isfinite(self.scale))
                and np.all(self.scale > 0)):
            raise ValueError("forest leaf parameters must be finite with positive scale")
        if not np.all(np.isfinite(self.mixing)) or (
                d and np.linalg.matrix_rank(self.mixing) < d):
            raise ValueError("forest mixing matrix must be finite and invertible")

    @property
    def n_trees(self) -> int:
        return int(self.tree_offsets.size - 1)

    @property
    def n_leaves(self) -> int:
        return int(self.coverage.size)

    @property
    def n_parameters(self) -> int:
        d = len(self.columns)
        n_inner = int(np.sum(self.nodes[:, 0] >= 0))
        return (2 * n_inner + self.n_leaves * (1 + 2 * d) + d * GRID_POINTS
                + d * (d - 1) // 2)

    def split_counts(self) -> dict[str, int]:
        """Number of splits on each (whitened) latent coordinate, by column name."""
        f = self.nodes[:, 0]
        counts = np.bincount(f[f >= 0], minlength=len(self.columns))
        return {c: int(k) for c, k in zip(self.columns, counts)}

    # -- fitting ------------------------------------------------------------------------------
    @classmethod
    def fit(cls, z: np.ndarray, columns: list[str], *, policy: DisclosurePolicySpec,
            rng: np.random.Generator | None = None, n_trees: int = DEFAULT_TREES,
            n_bins: int = DEFAULT_BINS, max_depth: int = DEFAULT_MAX_DEPTH,
            min_samples_leaf: int | None = None, delta: float = DEFAULT_DELTA,
            max_iters: int = DEFAULT_MAX_ITERS, early_stop: bool = True,
            whiten: bool = True, max_features: int | None = None,
            max_rows: int = MAX_FIT_ROWS, attenuation: np.ndarray | None = None,
            hermite: Any = None, **kwargs: Any) -> ForestCopula:
        """Fit an adversarial random forest to latent normal scores (see the module doc).

        ``min_samples_leaf`` (bootstrap rows per training leaf) defaults to
        ``2 * leaf_min``: about half of a training leaf's rows are real. ``max_features``
        (candidate columns per split) defaults to ``floor(sqrt(d))``. ``whiten=False`` grows
        the forest on the latent scores themselves (plain ARF). When the encoder's rank moments
        are given -- ``hermite`` (a ``LatentMoments``) or ``attenuation`` carrying
        ``.moments``, the keywords ``GaussianCopula.fit`` takes -- draws are mixed back with
        the square root of the rank-moment correlation instead of the sample one.
        """
        z = _check_z(z, columns)
        # the leaves fit moments of the latent scores: the m - 1 most extreme scores of every
        # column enter by rank only (ADR-0031, fourth form)
        z = np.column_stack([rank_only(z[:, j], policy) for j in range(z.shape[1])])             if z.size else z
        rng = rng if rng is not None else np.random.default_rng(0)
        n_trees, n_bins, max_depth = int(n_trees), int(n_bins), int(max_depth)
        if n_trees < 1 or not 2 <= n_bins <= 256 or max_depth < 0:
            raise ValueError("forest needs n_trees >= 1, 2 <= n_bins <= 256, max_depth >= 0")
        n, d = z.shape
        leaf_min = leaf_min_for(policy)
        msl = int(min_samples_leaf) if min_samples_leaf is not None else 2 * leaf_min
        if msl < 1:
            raise ValueError("min_samples_leaf must be >= 1")
        if n > max_rows:
            z = z[np.sort(rng.choice(n, int(max_rows), replace=False))]
            n = z.shape[0]
        edges = bin_edges(n_bins)
        info: dict[str, Any] = {"n_trees": n_trees, "n_bins": n_bins, "max_depth": max_depth,
                                "leaf_min": leaf_min, "min_samples_leaf": msl,
                                "delta": float(delta), "max_iters": int(max_iters),
                                "early_stop": bool(early_stop), "whiten": bool(whiten),
                                "fit_rows": int(n), "iterations": 0, "oob_accuracy": [],
                                "converged": True}
        if d == 0 or n < max(leaf_min, 2):
            return cls._trivial(columns, edges, info)
        mixing = np.eye(d)
        w = np.clip(z, -Z_LIMIT, Z_LIMIT)
        if whiten:
            unmix = whitening_matrix(z, policy)
            w = np.clip(z @ np.linalg.inv(unmix).T, -Z_LIMIT, Z_LIMIT)
            moments = hermite if hermite is not None else getattr(attenuation, "moments", None)
            mixing = (unmix if moments is None
                      else rank_mixing_matrix(z, list(columns), policy, moments))
            info["mixing_source"] = "sample_correlation" if moments is None else "rank_moments"
        xb = _binize(w, edges)
        m_try = int(max_features) if max_features else max(1, int(math.floor(math.sqrt(d))))
        m_try = min(max(m_try, 1), d)
        kw = {"n_trees": n_trees, "m_try": m_try, "min_leaf": msl, "max_depth": max_depth,
              "n_bins": n_bins}
        ext = np.concatenate([[-Z_LIMIT], np.clip(edges, -Z_LIMIT, Z_LIMIT), [Z_LIMIT]])
        # -- adversarial loop, starting from the product of the marginals --------------------
        # The synthetic table of round k is drawn from forest k's leaf model (pruned, truncated
        # normals: exactly what the fitted model samples) and judged by forest k+1. The leaf
        # model whose table was hardest to tell from the real rows is kept.
        syn = np.column_stack([xb[rng.permutation(n), j] for j in range(d)])
        forest, acc = _train(xb, syn, rng, **kw)
        accs = [acc]
        best: _Forde | None = None
        best_acc = math.inf
        converged = acc <= 0.5 + delta
        rounds = 0
        while not converged and rounds < max_iters:
            leaves = _forde_fit(forest, w, xb, leaf_min, ext)
            syn = _binize(leaves.sample(n, rng), edges)
            forest, acc = _train(xb, syn, rng, **kw)
            accs.append(acc)
            rounds += 1
            if acc < best_acc:
                best, best_acc = leaves, acc
            converged = acc <= 0.5 + delta
            if converged or (early_stop and acc >= accs[-2]):
                break
        if best is None:
            best = _forde_fit(forest, w, xb, leaf_min, ext)
        info.update(iterations=rounds, converged=bool(converged),
                    oob_accuracy=[float(v) for v in _coarsen(np.array(accs), policy)])
        return cls._build(columns, best, n, edges, mixing, policy, rng, info)

    @classmethod
    def _trivial(cls, columns: list[str], edges: np.ndarray,
                 info: dict[str, Any]) -> ForestCopula:
        """One leaf of N(0, 1) columns: the independence copula (no data stored)."""
        d = len(columns)
        model = cls(columns, edges=edges, nodes=np.array([[-1, -1, 0, -1]]),
                    tree_offsets=np.array([0, 1]), coverage=np.ones(1), loc=np.zeros((1, d)),
                    scale=np.ones((1, d)), info={**info, "n_trees": 1, "whiten": False,
                                                    "n_leaves": 1})
        model.quantiles = _f32(_strictly_increasing_f32(model.quantiles))
        return model

    @classmethod
    def _build(cls, columns: list[str], leaves: _Forde, n: int, edges: np.ndarray,
               mixing: np.ndarray, policy: DisclosurePolicySpec, rng: np.random.Generator,
               info: dict[str, Any]) -> ForestCopula:
        """Coarsen and quantise a fitted leaf model, then estimate the marginal grid from a
        seeded sample of the stored model."""
        loc = _round_abs(_coarsen(leaves.loc, policy), LOC_QUANTUM)
        scale = _round_rel(_coarsen(leaves.scale, policy), STORE_BITS)
        coverage = _round_rel(_coarsen(leaves.support / n, policy), STORE_BITS)
        node_rows = [np.column_stack([t.feature, t.threshold, t.left, t.right])
                     for t in leaves.trees]
        offsets = np.concatenate([[0], np.cumsum([len(r) for r in node_rows])])
        model = cls(columns, edges=edges, nodes=np.vstack(node_rows), tree_offsets=offsets,
                    coverage=coverage, loc=loc, scale=scale, mixing=mixing,
                    info={**info, "n_leaves": int(coverage.size)})
        model.quantiles = cls._grid(model, policy, rng)
        return model

    @staticmethod
    def _grid(model: ForestCopula, policy: DisclosurePolicySpec,
              rng: np.random.Generator) -> np.ndarray:
        """Quantiles of every raw model column at ``Phi(grid_levels)`` from ``GRID_SAMPLE``
        seeded model draws (model-derived, not data)."""
        raw = model.sample_raw(GRID_SAMPLE, rng)
        raw.sort(axis=0)
        pos = special.ndtr(model.grid_levels) * (GRID_SAMPLE - 1)
        i0 = np.floor(pos).astype(np.int64)
        i1 = np.minimum(i0 + 1, GRID_SAMPLE - 1)
        frac = (pos - i0)[:, None]
        q = (raw[i0] * (1.0 - frac) + raw[i1] * frac).T        # (d, G)
        return _f32(_strictly_increasing_f32(q))

    # -- sampling / density -------------------------------------------------------------------
    def sample_forest(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draws of the forest density in whitened coordinates."""
        d = len(self.columns)
        leaf = np.minimum(np.searchsorted(self._cum, rng.random(n), side="right"),
                          self.n_leaves - 1)
        u = rng.random((n, d))
        return _tn_sample(self._lo[leaf], self._hi[leaf], self.loc[leaf], self.scale[leaf], u)

    def sample_raw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draws in latent coordinates before re-standardisation (``z = A w``)."""
        return self.sample_forest(n, rng) @ self.mixing.T

    def _to_normal(self, x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x)
        for j in range(x.shape[1]):
            out[:, j] = _interp(x[:, j], self.quantiles[j], self.grid_levels)
        return np.clip(out, -Z_LIMIT, Z_LIMIT)

    def _from_normal(self, z: np.ndarray) -> np.ndarray:
        out = np.empty_like(z)
        for j in range(z.shape[1]):
            out[:, j] = _interp(z[:, j], self.grid_levels, self.quantiles[j])
        return out

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if not self.columns:
            return np.zeros((n, 0))
        return self._to_normal(self.sample_raw(n, rng))

    def logpdf(self, z: np.ndarray) -> np.ndarray:
        """Log density of latent scores ``z`` under the sampled distribution: the forest
        density of ``w = A^-1 x``, with ``x`` the inverse of the piecewise-linear
        re-standardisation, times both Jacobians. The leaves of one tree partition the space,
        so each tree contributes the one leaf whose box holds ``w``."""
        z = np.asarray(z, dtype=np.float64)
        n, d = z.shape
        x = self._from_normal(z)
        log_jac = np.zeros(n)
        for j in range(d):
            q = self.quantiles[j]
            idx = np.clip(np.searchsorted(self.grid_levels, z[:, j]) - 1, 0, q.size - 2)
            log_jac += np.log(q[idx + 1] - q[idx]) - np.log(
                self.grid_levels[idx + 1] - self.grid_levels[idx])
        log_jac -= float(np.linalg.slogdet(self.mixing)[1])
        w = x @ np.linalg.inv(self.mixing).T
        xb = _binize(np.clip(w, -Z_LIMIT, Z_LIMIT), self.edges)
        terms = np.empty((self.n_trees, n))
        for t in range(self.n_trees):
            tree = self._tree(t)
            leaf = tree[2][_route(tree, xb)]
            full = leaf >= 0                               # an empty leaf has no density
            safe = np.where(full, leaf, 0)
            with np.errstate(divide="ignore"):
                dens = np.log(self._weights[safe]) + _tn_logpdf(
                    w, self._lo[safe], self._hi[safe], self.loc[safe],
                    self.scale[safe]).sum(axis=1)
            terms[t] = np.where(full, dens, -np.inf)
        return np.asarray(special.logsumexp(terms, axis=0)) + log_jac

    # -- serialisation ------------------------------------------------------------------------
    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        def put(name: str, a: np.ndarray, dtype: type) -> str:
            return store.put(f"{prefix}{name}", np.ascontiguousarray(a, dtype=dtype))

        arrays = {
            "bin_edges": put("bin_edges", self.edges, np.float32),
            "nodes": put("nodes", self.nodes, np.int32),
            "tree_offsets": put("tree_offsets", self.tree_offsets, np.int32),
            "leaf_coverage": put("leaf_coverage", self.coverage, np.float32),
            "leaf_loc": put("leaf_loc", self.loc, np.float32),
            "leaf_scale": put("leaf_scale", self.scale, np.float32),
            "mixing": put("mixing", self.mixing, np.float32),
            "marginal_quantiles": put("marginal_quantiles", self.quantiles, np.float32),
        }
        params: dict[str, Any] = {"columns": list(self.columns), "grid_z": self.grid_z,
                                  "grid_points": GRID_POINTS, **self.info}
        return ModelSpec(kind=self.kind, params=params, arrays=arrays)

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> ForestCopula:
        p = spec.params
        cols = [str(c) for c in p.get("columns", [])]  # type: ignore[union-attr]
        if int(p.get("grid_points", GRID_POINTS)) != GRID_POINTS:  # type: ignore[arg-type]
            raise ValueError("unsupported forest marginal grid size")

        def arr(name: str) -> np.ndarray:
            return np.asarray(store.get(spec.arrays[name]))

        info = {k: v for k, v in p.items() if k not in ("columns", "grid_z", "grid_points")}
        return cls(cols, edges=arr("bin_edges"), nodes=arr("nodes"),
                   tree_offsets=arr("tree_offsets"), coverage=arr("leaf_coverage"),
                   loc=arr("leaf_loc"), scale=arr("leaf_scale"), mixing=arr("mixing"),
                   quantiles=arr("marginal_quantiles"),
                   grid_z=float(p.get("grid_z", GRID_Z)),  # type: ignore[arg-type]
                   info=info)
