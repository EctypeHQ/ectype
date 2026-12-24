"""Chain copula (kind ``"chain_copula"``): sequential conditional trees over latent scores.

The joint distribution of the encoder's latent columns is factorised along a recorded order,
``p(z) = p(z_1) p(z_2 | z_1) ... p(z_d | z_1..z_{d-1})``, and every factor is a small set of
regression trees whose leaves hold a policy-coarsened conditional distribution. It is the
latent-space, disclosure-governed counterpart of a sequential CART synthesizer: the trees are
NumPy histogram trees, nothing is pickled, and no leaf stores a real value.

* **Atoms.** A latent score that was jittered inside the interval of a tied value (a category,
  a discrete value, a missingness indicator, the spike of a zero-inflated amount) carries no
  information beyond *which* interval it is in. Given the encoder's interval tables
  (``MixedEncoder.latent_atoms``, passed as ``atoms=``) a column is one of

  - *nominal* / *ordinal*: its intervals tile ``[0, 1]`` (at most ``MAX_ATOMS``). The model
    predicts the atom and draws the score uniformly inside it, so the encoder decodes exactly
    the value the leaf chose. A conditionally encoded child (``LatentAtoms.parent``) uses the
    interval row of its parent's sampled atom, and draws only among the atoms that value of
    the parent allows (``PARENT_MIN_LIFT``: a leaf that is not pure in the parent holds atoms
    of several parent values; a leaf with none of the allowed ones falls back on the parent's
    own table);
  - *continuous*: everything else. Its up to ``MAX_MAJOR`` widest atoms of at least
    ``MAJOR_MASS`` are modelled as atoms; the rest is modelled as a density in *excised*
    coordinates (the normal score of the column with those atoms cut out).

  Without ``atoms`` every column is continuous.
* **Order.** ``chain_order``: a column follows its missingness indicator and its conditional
  parent; among the columns that may come next, indicators go first, then low-cardinality
  atomic columns, then the other atomic columns, then the continuous ones, and inside a tier
  the column best predicted (linear ``R^2`` of the de-jittered scores) by those already
  placed. The order is stored in the spec.
* **Predictors.** An earlier column is seen through fixed bins: one per atom, or
  ``n_bins`` equal-probability bins of its excised score with every major atom a bin of its
  own, plus a bin for "missing". The edges are constants of the encoder's intervals, not data.
  Its *score* is the latent score with the jitter taken out (the mean of the atom's interval).
* **Ridges.** Given the marginals' quantile functions (``MixedEncoder.latent_values``, passed
  as ``values=``), the rows of a continuous column that have exactly the value of an earlier
  column (a payment equal to the bill) are found, and a partner that at least ``RIDGE_SHARE``
  of the rows copy becomes a *ridge* of the column (at most ``MAX_RIDGES``): a cell of its
  leaves, like an atom, whose score is drawn in the column's interval for the partner's value
  (a sampled row whose partner is missing, or has a value outside the column's range or on
  one of the column's own atoms, has nothing to copy and takes the leaf's density). The
  interval tables come from the two marginals, not from rows.
* **Base of a continuous column.** A ridge regression on all earlier scores (``beta``) is used
  when its residual takes fewer nats to describe (entropy at ``ENTROPY_STEP``) than both the
  column itself and its residual from a trimmed line on the single most correlated score.
  When that single line wins, the column mostly follows one other column: it gets no linear
  base (which would smear that dependence over the other predictors) and its trees are grown
  on that line's residual.
* **Trees.** For each column, ``n_trees`` trees are grown on a random ``subsample`` of the rows
  where the column is observed, by multi-output variance reduction: the Gini decrease over the
  classes of the target (up to ``MAX_CLASSES`` atoms or groups of atoms; for a continuous
  column its atoms, its ridges and ``RESIDUAL_CLASSES`` bins of its residual) plus the
  variance decrease of its score. Candidates are all bin boundaries of all earlier columns
  that leave ``leaf_min`` rows on both sides; depth is at most ``max_depth``. Splits are then
  pruned bottom-up by the predictive log-likelihood of the rows left out of the subsample (a
  split stays when it, or a split below it, predicts those rows better), and to at most
  ``max_leaves`` leaves.
* **Leaves.** Fitted on all rows that reach the leaf. A row is in one *cell*: its atom; for a
  continuous column its atom, a ridge, or "continuous".

  - a cell with at least ``cell_min`` of the leaf's rows is stored with its share;
  - the other rows are pooled into a *rest*. A rest below ``cell_min`` is dropped (the leaf is
    what it is when no row holds those cells); a rest of ``cell_min`` rows or more is kept as
    it is. Nothing is rounded up. A cell of ``cell_min`` rows that no leaf could draw because
    of this is stored in the leaves below the first node with ``cell_min`` of its rows, at
    that node's share (:func:`_split_cells`). Under ``research`` (a minimum of 1; ``cell_min`` is the leaf
    floor) the released rule holds: under ``cell_min / 2`` rows are dropped, more count as at
    least ``cell_min``;
  - the rest of a nominal or continuous column is spread over the other cells like its parent
    node's distribution (recursively, ending at the marginal); the rest of an ordinal column
    is spread by a density over its atoms;
  - a density (an ordinal column's rest, a continuous column's "continuous" cell): the rows
    are sorted and cut into ``min(rows // cell_min, MAX_BLOCKS)`` equal-count blocks, and the
    density is the equal-weight mixture of normals with the blocks' means and standard
    deviations (it has the rows' mean and variance, and a block of tied rows is a spike).
    With fewer than ``cell_min`` such rows the moments of the whole leaf, or of its nearest
    ancestor with enough of them, are used;
  - a continuous leaf whose rows lie along a line in one earlier column's score (``LINE_R2``
    of their variance; least trimmed squares, so the line follows the rows on a ridge) stores
    that column and the slope, and its density describes what the line leaves.

  Every stored number is therefore a share, a mean, a standard deviation or a slope of at
  least ``cell_min`` real rows, rounded to the policy's significant digits and to
  ``LOC_QUANTUM`` / ``STORE_BITS``.
* **Sampling.** In chain order: pick one of the column's trees uniformly, drop the row down it,
  draw a cell and then the score from the leaf. Where the column's indicator says "missing"
  the score is an independent N(0, 1) draw, as in the encoder.
* **Re-standardisation.** At fit time ``GRID_SAMPLE`` seeded rows are drawn through the chain
  (model-derived, not data). Column by column, the leaf probabilities are tilted by one
  factor per atom until the model's atom frequencies equal the encoder's (iterative
  proportional fitting; an atom of a nominal or ordinal column that the drawn rows never get
  although the marginal stores it is first added to every leaf at its marginal share, but not under ``research``), and the
  density draws are mapped through a ``GRID_POINTS`` quantile
  grid so that the continuous part is exactly N(0, 1), as in ``forest_copula`` (copies stay
  copies: the grid sends the other draws to what N(0, 1) leaves beside them). A draw beyond
  the grid's ends (``GRID_Z``, about one in 11,000 on either side) gets a score from N(0, 1)'s
  own tail: a dozen seeded draws do not show how the model's draws are distributed out there.
  Later columns see the corrected values.

Spec: ``params`` hold the columns, the order and the hyper-parameters; ``arrays`` are int32 /
float32. Per column: ``col_kind``, ``col_parent``, ``col_indicator``, the atom tables
(``atom_shape``, ``atom_lower`` / ``atom_upper`` as normal scores), ``beta``, ``tilt``,
``grid`` and the ridges (``ridge_offsets``, ``ridge_col``, ``ridge_lower`` / ``ridge_upper``
as normal scores). Trees: ``nodes`` (``(n, 4)``: column, bin threshold, left, right; a leaf
has column ``-1`` and its distribution row in ``left``), ``tree_offsets``, ``col_trees``.
Distribution rows (``col_dists``): ``rest``, ``parent`` row, ``line_col`` / ``line_slope`` and
the ragged ``cell_atom`` / ``cell_prob`` (``cell_offsets``) and ``means`` / ``sds``
(``mean_offsets``).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
from scipy import special, stats

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import count_minimum
from ectype.fingerprint.schema import DisclosurePolicySpec, ModelSpec
from ectype.models.base import JOINTS, JointModel
from ectype.models.copulas import _check_z
from ectype.models.forest import (
    GRID_POINTS,
    GRID_SAMPLE,
    GRID_Z,
    LOC_QUANTUM,
    MIN_SCALE,
    STORE_BITS,
    Z_LIMIT,
    _coarsen,
    _f32,
    _round_abs,
    _round_rel,
    _route,
    _strictly_increasing_f32,
    leaf_min_for,
)

DEFAULT_TREES = 1
DEFAULT_BINS = 128
#: most bins of a continuous predictor (bins are stored as uint16)
MAX_BINS = 4096
DEFAULT_MAX_DEPTH = 24
DEFAULT_MAX_LEAVES = 2048
DEFAULT_SUBSAMPLE = 0.7
DEFAULT_PRUNE = 0.0
#: fit rows above this are subsampled
MAX_FIT_ROWS = 100_000
#: The work budget of a fit (ADR-0015). Growing a column's tree makes, at every level, one
#: pass over the rows of the nodes that can still be split for every earlier column, so a
#: table costs about ``rows x columns^2 / 2`` passes per level. A fit counts the passes it
#: makes (row-predictor units, :func:`_grow`), and once the columns still to come would take
#: it over the budget their trees are limited (:func:`ChainCopula.fit`), so that nobody gets a
#: slow fit by surprise. The count is of work, not of seconds, so what is limited does not
#: depend on the machine or its load. What a pass costs in seconds, and so the budget in seconds
#: of tree growing, is measured in ADR-0015. A fit also spends 0.1 to 0.2 s per latent
#: column outside the trees.
DEFAULT_WORK_BUDGET = 1.0e9
#: what a pass over one predictor costs whatever the row count, in rows (measured: 700 to
#: 1,600, by regression of the time of 572 trees on rows and predictors)
WORK_ROW_OVERHEAD = 2000
#: levels a tree is taken to search before any tree of the fit has been grown (after that the
#: fit's own trees say: 2 to 10 on the tables of ADR-0015)
WORK_LEVELS = 6.0
#: a limited fit lets a column's trees choose among at least this many earlier columns ...
MIN_PREDICTORS = 16
#: ... and, when that is not enough, is fitted on at least this many rows
MIN_BUDGET_ROWS = 20_000
#: rows on which the predictors of a column are screened (evenly spaced among its rows), and
#: the levels of the screening tree. 1: the root only. Three levels were measured on two wide
#: tables and kept no more of the fidelity for 10 to 20 s more per fit (ADR-0015)
SCREEN_ROWS = 20_000
SCREEN_LEVELS = 1
#: what a pass of screening costs, in passes of tree growing (measured on three wide public
#: tables: 20 to 25 ns against 56 to 90 ns per row and predictor, ADR-0015)
SCREEN_PASS = 0.3
#: a column whose intervals tile [0, 1] is atomic when it has at most this many atoms
MAX_ATOMS = 255
#: atoms of a continuous column modelled as atoms: the widest ones of at least this mass
MAX_MAJOR = 64
MAJOR_MASS = 0.005
#: rows that copy an earlier column ("ridges"): at most this many partners per column, each
#: copied by at least this share of the column's rows outside its atoms; a copy is told from
#: a near miss within one step of the tabulated quantile functions
MAX_RIDGES = 3
RIDGE_SHARE = 0.01
#: fewest tabulated levels of a quantile function for it to be used
MIN_VALUE_LEVELS = 16
#: classes of the split criterion (the most frequent atoms, or groups of adjacent atoms)
MAX_CLASSES = 16
#: a small group of rows that differs clearly in a continuous column is split off before its
#: tree is grown: at most this share of the rows and at least this many times the leaf minimum,
#: with a gain of at least ``GROUP_GAIN`` per row of the group, and at most ``GROUP_MOST`` times
GROUP_SHARE = 0.05
GROUP_LEAVES = 10
GROUP_GAIN = 0.25
GROUP_MOST = 8
#: classes the less frequent atoms of a nominal column are dealt over when it has more than
#: ``MAX_CLASSES``. In one common class a tree cannot see that a group of rows holds other rare
#: atoms than its neighbours: of 201 stores it saw 15
OTHER_CLASSES = 8
#: bins of a continuous target's residual used as classes of the split criterion
RESIDUAL_CLASSES = 8
#: most equal-count blocks a leaf stores for its rest
MAX_BLOCKS = 32
#: atomic columns with at most this many atoms come before the other atomic columns
LOW_CARDINALITY = 16
#: ridge penalty of the linear base, relative to the row count
RIDGE = 1e-3
#: rows needed per coefficient before a linear base is fitted
LINEAR_ROWS_PER_COEFFICIENT = 20
#: residuals are compared at this resolution (latent units), and a base must save this many
#: nats over no base to be used
ENTROPY_STEP = 1.0 / 64.0
BASE_GAIN = 0.02
#: a continuous target's leaves hold at least this many times ``cell_min`` rows, so that
#: their rest density has several blocks
CONTINUOUS_LEAF_BLOCKS = 1
#: a leaf gets a local line when an earlier column explains this share of its rows' variance
#: (low on purpose: inside a leaf that is narrow in that column the share is small even on a
#: ridge; 0.25 gave a detection AUC of 0.709 on Credit Default, 0.1 gives 0.679)
LINE_R2 = 0.1
#: least-trimmed-squares passes of a line fit
TRIM_PASSES = 2
#: under privacy units (ADR-0029) a leaf keeps its line only when the ``u_min - 1`` units that
#: hold the most of the rows its trimmed fit keeps hold at most this share of them (and those
#: rows come from at least ``u_min`` units): fewer than the minimum of units never hold the
#: majority of the rows that decide a line (ruling of 2026-11-28)
LINE_TOP_SHARE = 0.5
#: pseudo-count of the parent distribution in the predictive class probabilities (pruning)
PRUNE_PSEUDO_COUNT = 1.0
#: tolerance (latent ``u``) when a score is assigned to an atom: above the error of the
#: float32 edges, below any atom the policy lets a marginal store
ATOM_TOL = 4e-8
#: scores are drawn this share of an atom's width away from its edges
ATOM_MARGIN = 1e-3
#: a conditionally encoded child does not draw an atom that the sampled value of its parent
#: makes more than twenty times rarer than the atom is in the whole column: a city of another
#: state, a depot of another zone (a judgement; a combination that never occurs has a lift of
#: about 1e-3 in the encoder's smoothed tables, a real dependence rarely one below 0.2)
PARENT_MIN_LIFT = 0.05
#: latent ``u`` is kept inside ``[U_EPS, 1 - U_EPS]``, as in the encoder
U_EPS = 1e-9
#: fewest seeded draws from which a re-standardisation grid is estimated
MIN_GRID_ROWS = 2000
#: iterations of the proportional fitting of the atom frequencies
TILT_ITERATIONS = 6
MAX_TILT = 1e3
#: a cell counts as not drawn when the calibration rows give it less than this part of its
#: marginal share after the proportional fitting
UNDRAWN = 0.1

KIND_CONTINUOUS, KIND_NOMINAL, KIND_ORDINAL = 0, 1, 2
MISSING_PREFIX = "__missing__"

_TINY = 1e-300


# ---------------------------------------------------------------------------------------------
# Columns: the fixed structure a latent column gets from the encoder's interval tables
# ---------------------------------------------------------------------------------------------

def _edge_z(u: np.ndarray) -> np.ndarray:
    """Latent ``u`` edges as the float32 normal scores that are stored."""
    with np.errstate(divide="ignore"):
        z = special.ndtri(np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0))
    return _f32(np.clip(z, -Z_LIMIT, Z_LIMIT))


def _edge_u(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.where(z <= -Z_LIMIT, 0.0, np.where(z >= Z_LIMIT, 1.0, special.ndtr(z)))


def _interval_mean(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """``E[Z | Phi(Z) in [lo, hi]]`` for a standard normal ``Z`` (the de-jittered score)."""
    w = hi - lo
    with np.errstate(divide="ignore"):
        za, zb = special.ndtri(lo), special.ndtri(hi)
    dens = np.exp(-0.5 * za * za) - np.exp(-0.5 * zb * zb)          # exp(-inf) = 0
    mid = special.ndtri(np.clip(0.5 * (lo + hi), U_EPS, 1.0 - U_EPS))
    return np.where(w > 1e-12, dens / math.sqrt(2.0 * math.pi) / np.where(w > 1e-12, w, 1.0),
                    mid)


def _ndtri(u: np.ndarray) -> np.ndarray:
    return special.ndtri(np.clip(u, U_EPS, 1.0 - U_EPS))


class _Column:
    """One latent column: its atoms, its bins as a predictor and its de-jittered score."""

    def __init__(self, kind: int, lower_z: np.ndarray, upper_z: np.ndarray, parent: int,
                 indicator: int, n_bins: int) -> None:
        self.kind = int(kind)
        self.parent = int(parent)
        self.indicator = int(indicator)
        self.lower = _edge_u(lower_z)                                  # (rows, atoms)
        self.upper = np.maximum(_edge_u(upper_z), self.lower)
        self.width = self.upper - self.lower
        self.n_rows, self.n_atoms = self.lower.shape
        self.mean = _interval_mean(self.lower, self.upper)
        if self.kind == KIND_CONTINUOUS:
            w = self.width[0] if self.n_rows else np.zeros(0)
            self.below = np.concatenate([[0.0], np.cumsum(w)])
            self.cont_mass = float(max(1.0 - self.below[-1], 1e-12))
            lo = self.lower[0] if self.n_rows else np.zeros(0)
            self.cut = np.clip((lo - self.below[:-1]) / self.cont_mass, 0.0, 1.0)
            grid = np.arange(1, int(n_bins), dtype=np.float64) / int(n_bins)
            self.cuts = np.unique(np.concatenate([grid, self.cut]))
            self.atom_bin = (np.searchsorted(self.cuts, self.cut, side="left") + 1
                             + np.arange(self.n_atoms))
            self.n_bins = int(self.cuts.size + 1 + self.n_atoms)
            self.target = np.concatenate([w, [self.cont_mass]])
        else:
            self.n_bins = int(self.n_atoms)
            self.target = self.width[-1].copy()
        self.target = self.target / max(float(self.target.sum()), _TINY)
        self.n_cells = int(self.target.size)
        #: number of bin values, including the bin of a missing value
        self.n_values = self.n_bins + (1 if self.indicator >= 0 else 0)

    # -- training rows -> model coordinates ---------------------------------------------------
    def assign(self, u: np.ndarray, prow: np.ndarray) -> np.ndarray:
        """Atom of each latent ``u`` (``-1``: none, continuous columns only)."""
        if self.kind == KIND_CONTINUOUS:
            if not self.n_atoms:
                return np.full(u.shape[0], -1, dtype=np.int64)
            k = np.minimum(np.searchsorted(self.upper[0] + ATOM_TOL, u, side="left"),
                           self.n_atoms - 1)
            inside = (u > self.lower[0][k] + ATOM_TOL) & (u <= self.upper[0][k] + ATOM_TOL)
            return np.where(inside, k, -1)
        if self.n_rows == 1:
            out = np.searchsorted(self.upper[0] + ATOM_TOL, u, side="left")
        else:
            out = np.zeros(u.shape[0], dtype=np.int64)
            for p in np.unique(prow):
                sel = prow == p
                out[sel] = np.searchsorted(self.upper[p] + ATOM_TOL, u[sel], side="left")
        return np.minimum(out, self.n_atoms - 1)

    def excise(self, u: np.ndarray) -> np.ndarray:
        """Latent ``u`` outside the major atoms -> ``u'`` in [0, 1] with the atoms cut out."""
        if not self.n_atoms:
            return u
        m = np.searchsorted(self.lower[0] + ATOM_TOL, u, side="left")
        return np.clip((u - self.below[m]) / self.cont_mass, 0.0, 1.0)

    def unexcise(self, up: np.ndarray) -> np.ndarray:
        if not self.n_atoms:
            return up
        m = np.searchsorted(self.cut, up, side="right")
        u = up * self.cont_mass + self.below[m]
        floor = np.where(m > 0, self.upper[0][np.maximum(m - 1, 0)] + 2.0 * ATOM_TOL, 0.0)
        return np.maximum(u, floor)

    def table_rows(self, atom: np.ndarray, missing: np.ndarray) -> np.ndarray:
        """Interval row of every data row: the parent's atom, the last row when it is missing."""
        if self.n_rows <= 1 or self.parent < 0:
            return np.zeros(atom.shape[0], dtype=np.int64)
        p = atom[:, self.parent].astype(np.int64)
        gone = missing[:, self.parent] | (p < 0) | (p >= self.n_rows - 1)
        return np.where(gone, self.n_rows - 1, p)

    # -- model coordinates of a drawn or encoded value ----------------------------------------
    def within(self, prow: np.ndarray, atom: np.ndarray, v: np.ndarray) -> np.ndarray:
        """A score inside the interval of ``atom`` (``v`` uniform)."""
        lo, w = self.lower[prow, atom], self.width[prow, atom]
        pad = np.minimum(np.maximum(ATOM_MARGIN * w, 2.0 * ATOM_TOL), 0.25 * w)
        return _ndtri(lo + pad + (w - 2.0 * pad) * v)

    def bin_score(self, atom: np.ndarray, z: np.ndarray, up: np.ndarray, prow: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
        """Predictor bin and de-jittered score (``up``: excised ``u`` of continuous rows)."""
        if self.kind != KIND_CONTINUOUS:
            return atom, self.mean[prow, atom]
        cont = atom < 0
        b = np.empty(atom.shape[0], dtype=np.int64)
        s = np.empty(atom.shape[0], dtype=np.float64)
        upc = up[cont]
        b[cont] = (np.searchsorted(self.cuts, upc, side="right")
                   + np.searchsorted(self.cut, upc, side="right"))
        s[cont] = z[cont]
        if not cont.all():
            a = atom[~cont]
            b[~cont] = self.atom_bin[a]
            s[~cont] = self.mean[0][a]
        return b, s


class _State:
    """Rows in model coordinates: latent score, atom, predictor bin, de-jittered score."""

    def __init__(self, n: int, d: int) -> None:
        self.z = np.zeros((n, d), dtype=np.float64)
        self.atom = np.full((n, d), -1, dtype=np.int16)
        self.bins = np.zeros((n, d), dtype=np.uint16)
        self.score = np.zeros((n, d), dtype=np.float64)
        self.missing = np.zeros((n, d), dtype=bool)
        #: excised uniform of the rows in a continuous column's continuous part (else NaN)
        self.up = np.full((n, d), np.nan, dtype=np.float64)

    def put(self, j: int, col: _Column, z: np.ndarray, atom: np.ndarray, up: np.ndarray,
            prow: np.ndarray, missing: np.ndarray | None) -> None:
        b, s = col.bin_score(atom, z, up, prow)
        if missing is not None and missing.any():
            b = np.where(missing, col.n_bins, b)
            s = np.where(missing, 0.0, s)
            atom = np.where(missing, -1, atom)
            self.missing[:, j] = missing
        self.z[:, j], self.atom[:, j], self.bins[:, j], self.score[:, j] = z, atom, b, s
        self.up[:, j] = up


def _encode(z: np.ndarray, cols: list[_Column], order: Sequence[int]) -> _State:
    """Training rows in model coordinates (parents and indicators come first in ``order``)."""
    n, d = z.shape
    st = _State(n, d)
    u = special.ndtr(z)
    for j in order:
        _put_given(st, j, cols[j], z[:, j], u[:, j])
    return st


def _put_given(st: _State, j: int, col: _Column, z: np.ndarray, u: np.ndarray) -> None:
    """Column ``j`` of ``st`` from given latent scores ``z`` (``u = Phi(z)``): its atom, its
    predictor bin and de-jittered score, missing where its indicator (already in ``st``) says
    so, its interval row from its parent's atom. How training rows enter the model, and how a
    given prefix enters a conditional draw (:meth:`ChainCopula.sample_given`)."""
    missing = st.atom[:, col.indicator] == 1 if col.indicator >= 0 else None
    prow = col.table_rows(st.atom, st.missing)
    atom = col.assign(u, prow)
    up = np.full(z.shape[0], np.nan)
    if col.kind == KIND_CONTINUOUS:
        cont = atom < 0
        up[cont] = col.excise(u[cont])
    st.put(j, col, z, atom, up, prow, missing)


def _layout(columns: list[str], atoms: Mapping[str, Any] | None
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """``(kind, parent, indicator, lower_z, upper_z)`` per column from the encoder's atoms."""
    d = len(columns)
    index = {c: j for j, c in enumerate(columns)}
    kind = np.full(d, KIND_CONTINUOUS, dtype=np.int64)
    parent = np.full(d, -1, dtype=np.int64)
    indicator = np.full(d, -1, dtype=np.int64)
    lower: list[np.ndarray] = [np.zeros((1, 0)) for _ in range(d)]
    upper: list[np.ndarray] = [np.zeros((1, 0)) for _ in range(d)]
    for j, name in enumerate(columns):
        a = (atoms or {}).get(name)
        if a is None:
            continue
        lo = np.atleast_2d(np.asarray(a.lower, dtype=np.float64))
        hi = np.atleast_2d(np.asarray(a.upper, dtype=np.float64))
        if lo.shape != hi.shape or lo.shape[1] == 0 or not (
                np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError(f"atoms of {name!r} must be finite (rows, atoms) interval tables")
        lo, hi = np.clip(lo, 0.0, 1.0), np.clip(np.maximum(hi, lo), 0.0, 1.0)
        par = index.get(getattr(a, "parent", None) or "", -1) if lo.shape[0] > 1 else -1
        if lo.shape[0] > 1 and par < 0:                    # parent not modelled: marginal row
            lo, hi = lo[-1:], hi[-1:]
        k = lo.shape[1]
        tiles = bool(np.all(np.abs((hi - lo).sum(axis=1) - 1.0) < 1e-6))
        if tiles and k <= MAX_ATOMS:
            kind[j] = KIND_NOMINAL if bool(getattr(a, "nominal", False)) else KIND_ORDINAL
            parent[j] = par
            # close the rounding gaps: the intervals of one row are consecutive
            lo = np.concatenate([np.zeros((lo.shape[0], 1)), hi[:, :-1]], axis=1)
            hi = hi.copy()
            hi[:, -1] = 1.0
        elif lo.shape[0] == 1:
            w = (hi - lo)[0]
            top = np.sort(np.argsort(-w, kind="stable")[:MAX_MAJOR])
            top = top[w[top] >= MAJOR_MASS]
            lo, hi = lo[:, top], hi[:, top]
        else:                                              # row-dependent, too many atoms
            lo, hi = np.zeros((1, 0)), np.zeros((1, 0))
        lower[j], upper[j] = _edge_z(lo), _edge_z(hi)
    for j, name in enumerate(columns):
        if not name.startswith(MISSING_PREFIX):
            continue
        target = index.get(name[len(MISSING_PREFIX):], -1)
        if target >= 0 and kind[j] != KIND_CONTINUOUS and lower[j].shape == (1, 2):
            indicator[target] = j
    for j in range(d):          # conditional rows need an atomic parent with matching atoms
        p = parent[j]
        if p >= 0 and (kind[p] == KIND_CONTINUOUS or parent[p] == j
                       or lower[j].shape[0] != lower[p].shape[1] + 1):
            parent[j] = -1
            lower[j], upper[j] = lower[j][-1:], upper[j][-1:]
    return kind, parent, indicator, lower, upper


def chain_order(cols: list[_Column], score: np.ndarray, first: Sequence[int] = ()
                ) -> list[int]:
    """The order in which the columns are generated (see the module doc). The columns in
    ``first`` come before all others, in that order, each behind its indicator and parent."""
    d = len(cols)
    if d == 0:
        return []
    x = score - score.mean(axis=0)
    sd = x.std(axis=0)
    x = np.where(sd > 0, x / np.where(sd > 0, sd, 1.0), 0.0)
    r = x.T @ x / max(len(x), 1)
    np.fill_diagonal(r, 1.0)
    indicators = {c.indicator for c in cols if c.indicator >= 0}
    tier = []
    for j, c in enumerate(cols):
        if j in indicators:
            tier.append(0)
        elif c.kind == KIND_CONTINUOUS:
            tier.append(3)
        else:
            tier.append(1 if c.n_atoms <= LOW_CARDINALITY else 2)
    need = [{p for p in (c.indicator, c.parent) if p >= 0} for c in cols]
    placed: list[int] = []
    done = np.zeros(d, dtype=bool)

    def place(j: int) -> None:
        if done[j]:
            return
        done[j] = True
        for p in sorted(need[j]):
            place(p)
        placed.append(j)

    for j in first:
        place(int(j))
    while len(placed) < d:
        free = [j for j in range(d) if not done[j] and all(done[p] for p in need[j])]
        if not free:                                       # cyclic prerequisites: give up on them
            free = [j for j in range(d) if not done[j]]
        best_tier = min(tier[j] for j in free)
        cand = [j for j in free if tier[j] == best_tier]
        if placed:
            s = np.array(placed)
            inv = np.linalg.inv(r[np.ix_(s, s)] + 1e-3 * np.eye(s.size))
            gain = [float(r[j, s] @ inv @ r[s, j]) for j in cand]
        else:
            gain = [float(np.sum(r[j] ** 2)) for j in cand]
        pick = cand[int(np.argmax(np.round(gain, 9)))]
        placed.append(pick)
        done[pick] = True
    return placed


# ---------------------------------------------------------------------------------------------
# Trees: multi-output variance-reduction trees on binned predictors, grown level by level
# ---------------------------------------------------------------------------------------------

class _Tree(NamedTuple):
    feature: np.ndarray     # int64 (m,), -1 for a leaf
    threshold: np.ndarray   # int64 (m,), go left iff bin <= threshold
    left: np.ndarray        # int64 (m,); the distribution row of a fitted leaf
    right: np.ndarray       # int64 (m,)


class _Target(NamedTuple):
    """What a column's trees predict: a class per row and, optionally, a score."""

    cls: np.ndarray                 # int64 (n,)
    n_classes: int
    y: np.ndarray | None            # float64 (n,), standardised
    wy: np.ndarray | None           # float64 (n,), 1 where the row has a score


def _grow(xb: np.ndarray, feats: Sequence[int], n_values: np.ndarray, rows: np.ndarray,
          target: _Target, *, min_leaf: int, max_depth: int,
          work: list[float] | None = None) -> _Tree:
    """One tree on ``rows``. A node is split at the bin boundary with the largest decrease of
    the classes' Gini impurity plus the score's variance (both in rows), among all predictors
    and all boundaries that leave ``min_leaf`` rows on both sides; candidates are found by
    sorting the node's rows on (node, bin), so the cost does not depend on the bin count."""
    q = int(target.n_classes)
    r = np.asarray(rows, dtype=np.int64)
    pos = np.zeros(r.size, dtype=np.int64)
    c_r = target.cls[r]
    use_y = target.y is not None and target.wy is not None
    w_r = target.wy[r] if use_y else np.zeros(0)            # type: ignore[index]
    y_r = target.y[r] * w_r if use_y else np.zeros(0)       # type: ignore[index]
    levels: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    n_level, first_id, depth = 1, 0, 0
    while True:
        cnt = np.bincount(pos, minlength=n_level).astype(np.float64)
        cc = np.bincount(pos * q + c_r, minlength=n_level * q).reshape(n_level, q).astype(
            np.float64)
        par = (cc * cc).sum(axis=1) / np.maximum(cnt, 1.0)
        if use_y:
            ny = np.bincount(pos, weights=w_r, minlength=n_level)
            sy = np.bincount(pos, weights=y_r, minlength=n_level)
            par = par + sy * sy / np.maximum(ny, 1.0)
        feature = np.full(n_level, -1, dtype=np.int64)
        threshold = np.full(n_level, -1, dtype=np.int64)
        left = np.full(n_level, -1, dtype=np.int64)
        right = np.full(n_level, -1, dtype=np.int64)
        split = np.zeros(n_level, dtype=bool)
        can = cnt >= 2 * min_leaf
        if depth >= max_depth or not len(feats):
            can[:] = False
        sub = np.flatnonzero(can)
        if sub.size:
            n_sub = sub.size
            where = np.full(n_level, -1, dtype=np.int64)
            where[sub] = np.arange(n_sub)
            sel = np.flatnonzero(can[pos])
            if work is not None:                          # one pass per predictor at this level
                work[0] += float(len(feats)) * (sel.size + WORK_ROW_OVERHEAD)
            sp, rs, cs = where[pos[sel]], r[sel], c_r[sel]
            cnt_s, cc_s, par_s = cnt[sub], cc[sub], par[sub]
            if use_y:
                ws, ys, ny_s, sy_s = w_r[sel], y_r[sel], ny[sub], sy[sub]
            best_gain = np.full(n_sub, 1e-9)
            best_f = np.full(n_sub, -1, dtype=np.int64)
            best_t = np.full(n_sub, -1, dtype=np.int64)
            node_ids = np.arange(n_sub)
            for f in feats:
                nb = int(n_values[f])
                key = sp * nb + xb[rs, f]
                o = np.argsort(key, kind="stable")
                ks = key[o]
                new = np.empty(ks.size, dtype=bool)
                new[0] = True
                np.not_equal(ks[1:], ks[:-1], out=new[1:])
                run_start = np.flatnonzero(new)
                n_runs = run_start.size
                if n_runs <= n_sub:                       # one bin per node: nothing to split
                    continue
                run_node = ks[run_start] // nb
                cand = np.flatnonzero(run_node[:-1] == run_node[1:])
                first_run = np.searchsorted(run_node, node_ids)
                g = run_node[cand]
                nl = (run_start[cand + 1] - run_start[first_run[g]]).astype(np.float64)
                nr = cnt_s[g] - nl
                ok = (nl >= min_leaf) & (nr >= min_leaf)
                if not ok.any():
                    continue
                cand, g, nl, nr = cand[ok], g[ok], nl[ok], nr[ok]
                run_id = np.cumsum(new) - 1
                cum = np.cumsum(np.bincount(run_id * q + cs[o], minlength=n_runs * q).reshape(
                    n_runs, q), axis=0, dtype=np.float64)
                has_base = first_run > 0
                base = np.zeros((n_sub, q))
                base[has_base] = cum[first_run[has_base] - 1]
                lc = cum[cand] - base[g]
                rc = cc_s[g] - lc
                score = (lc * lc).sum(axis=1) / nl + (rc * rc).sum(axis=1) / nr
                if use_y:
                    cw = np.cumsum(np.bincount(run_id, weights=ws[o], minlength=n_runs))
                    cy = np.cumsum(np.bincount(run_id, weights=ys[o], minlength=n_runs))
                    bw, by = np.zeros(n_sub), np.zeros(n_sub)
                    bw[has_base] = cw[first_run[has_base] - 1]
                    by[has_base] = cy[first_run[has_base] - 1]
                    lw, ly = cw[cand] - bw[g], cy[cand] - by[g]
                    rw, ry = ny_s[g] - lw, sy_s[g] - ly
                    score = (score + np.where(lw > 0, ly * ly / np.maximum(lw, 1e-12), 0.0)
                             + np.where(rw > 0, ry * ry / np.maximum(rw, 1e-12), 0.0))
                gain = score - par_s[g]
                top = np.full(n_sub, -np.inf)
                np.maximum.at(top, g, gain)
                hit = np.flatnonzero(gain >= top[g])
                nodes, first = np.unique(g[hit], return_index=True)
                pick = hit[first]
                better = gain[pick] > best_gain[nodes]
                nodes, pick = nodes[better], pick[better]
                best_gain[nodes] = gain[pick]
                best_f[nodes] = f
                best_t[nodes] = ks[run_start[cand[pick]]] % nb
            done = np.flatnonzero(best_f >= 0)
            if done.size:
                nodes = sub[done]
                feature[nodes], threshold[nodes] = best_f[done], best_t[done]
                split[nodes] = True
                left[nodes] = first_id + n_level + 2 * np.arange(done.size)
                right[nodes] = left[nodes] + 1
        levels.append((feature, threshold, left, right))
        n_split = int(split.sum())
        if not n_split:
            break
        keep = split[pos]
        r, pos, c_r = r[keep], pos[keep], c_r[keep]
        if use_y:
            w_r, y_r = w_r[keep], y_r[keep]
        go_right = xb[r, feature[pos]] > threshold[pos]
        pos = 2 * (np.cumsum(split) - 1)[pos] + go_right.astype(np.int64)
        first_id += n_level
        n_level = 2 * n_split
        depth += 1
    return _Tree(*(np.concatenate([lv[i] for lv in levels]) for i in range(4)))


def _grow_groups(xb: np.ndarray, feats: Sequence[int], n_values: np.ndarray, rows: np.ndarray,
                 target: _Target, *, groups: Sequence[int], min_leaf: int, max_depth: int,
                 work: list[float] | None = None) -> _Tree:
    """:func:`_grow`, with the small groups that differ clearly split off first. A group is
    given by the labels of one of the predictors ``groups``, not by the end of a number's range.

    A greedy tree takes the split that gains most over all rows, so a group of 1% of the rows is
    first cut along the splits of the other 99%, and pruning then finds its pieces too small to
    keep. Here a group is found while it is whole; the tree goes on in it and in the rest."""
    r = np.asarray(rows, dtype=np.int64)
    top: list[tuple[int, int, bool, np.ndarray]] = []
    floor = GROUP_LEAVES * min_leaf
    while target.y is not None and len(groups) and len(top) < min(GROUP_MOST, max_depth):
        most = int(GROUP_SHARE * r.size)
        if most < floor:
            break
        if work is not None:
            work[0] += float(len(groups)) * (r.size + WORK_ROW_OVERHEAD)
        gains, cuts = _node_gains(xb, groups, n_values, r, target, floor, most, GROUP_GAIN)
        best = int(np.argmax(np.round(gains, 9)))
        if gains[best] <= 1e-9:
            break
        f, t = int(groups[best]), int(cuts[best])
        left = xb[r, f] <= t
        small = 2 * int(np.count_nonzero(left)) <= r.size
        top.append((f, t, small, r[left] if small else r[~left]))
        r = r[~left] if small else r[left]
    k = len(top)
    parts = [_grow(xb, feats, n_values, g, target, min_leaf=min_leaf,
                   max_depth=max_depth - i - 1, work=work) for i, (_, _, _, g) in enumerate(top)]
    parts.append(_grow(xb, feats, n_values, r, target, min_leaf=min_leaf,
                       max_depth=max_depth - k, work=work))
    if not k:
        return parts[0]
    at = k + np.concatenate([[0], np.cumsum([p.feature.size for p in parts])])
    rest = [i + 1 if i + 1 < k else int(at[k]) for i in range(k)]
    side = [(int(at[i]), rest[i]) if g[2] else (rest[i], int(at[i])) for i, g in enumerate(top)]

    def child(a: np.ndarray, i: int) -> np.ndarray:
        return np.where(a >= 0, a + at[i], a)

    return _Tree(
        np.concatenate([[g[0] for g in top], *(p.feature for p in parts)]).astype(np.int64),
        np.concatenate([[g[1] for g in top], *(p.threshold for p in parts)]).astype(np.int64),
        np.concatenate([[a for a, _ in side],
                        *(child(p.left, i) for i, p in enumerate(parts))]).astype(np.int64),
        np.concatenate([[b for _, b in side],
                        *(child(p.right, i) for i, p in enumerate(parts))]).astype(np.int64))


def _node_gains(xb: np.ndarray, feats: Sequence[int], n_values: np.ndarray, r: np.ndarray,
                target: _Target, min_leaf: int, most: int | None = None, per_row: float = 0.0
                ) -> tuple[np.ndarray, np.ndarray]:
    """For the node holding the rows ``r``: the gain of the best split on each predictor (the
    criterion of :func:`_grow`: the classes' Gini decrease plus the score's variance decrease,
    in rows, over every bin boundary that leaves ``min_leaf`` rows on both sides; 0 when
    there is none) and its threshold. With ``most``, only the splits whose smaller side has at
    most that many rows and gains at least ``per_row`` for each of them, and the gain is the
    gain per row of that side: the most distinct group, not the largest."""
    q = int(target.n_classes)
    c_r = target.cls[r]
    n = float(r.size)
    cc = np.bincount(c_r, minlength=q).astype(np.float64)
    par = float((cc * cc).sum() / max(n, 1.0))
    use_y = target.y is not None and target.wy is not None
    if use_y:
        w_r = target.wy[r]                                  # type: ignore[index]
        y_r = target.y[r] * w_r                             # type: ignore[index]
        ny, sy = float(w_r.sum()), float(y_r.sum())
        par += sy * sy / max(ny, 1.0)
    gains = np.zeros(len(feats))
    cuts = np.full(len(feats), -1, dtype=np.int64)
    for i, f in enumerate(feats):
        nb = int(n_values[f])
        b = xb[r, f].astype(np.int64)
        lc = np.cumsum(np.bincount(b * q + c_r, minlength=nb * q).reshape(nb, q), axis=0,
                       dtype=np.float64)[:-1]
        nl = lc.sum(axis=1)
        nr = n - nl
        ok = np.flatnonzero((nl >= min_leaf) & (nr >= min_leaf)
                            & (np.minimum(nl, nr) <= (n if most is None else most)))
        if not ok.size:
            continue
        lc, nl, nr = lc[ok], nl[ok], nr[ok]
        rc = cc - lc
        score = (lc * lc).sum(axis=1) / nl + (rc * rc).sum(axis=1) / nr
        if use_y:
            lw = np.cumsum(np.bincount(b, weights=w_r, minlength=nb))[:-1][ok]
            ly = np.cumsum(np.bincount(b, weights=y_r, minlength=nb))[:-1][ok]
            rw, ry = ny - lw, sy - ly
            score = (score + np.where(lw > 0, ly * ly / np.maximum(lw, 1e-12), 0.0)
                     + np.where(rw > 0, ry * ry / np.maximum(rw, 1e-12), 0.0))
        if per_row > 0:                                   # the gain per row of the smaller side
            gain = (score - par) / np.minimum(nl, nr)
            score = np.where(gain >= per_row, gain, 0.0) + par
        k = int(np.argmax(score))
        gains[i], cuts[i] = max(float(score[k]) - par, 0.0), int(ok[k])
    return gains, cuts


def _screen(xb: np.ndarray, feats: Sequence[int], n_values: np.ndarray, rows: np.ndarray,
            target: _Target, *, min_leaf: int, keep: int) -> list[int]:
    """The ``keep`` predictors among ``feats`` that the top of a tree on ``rows`` would use,
    in the order of ``feats``.

    A tree is grown greedily for ``SCREEN_LEVELS`` levels with every predictor allowed, and
    each predictor is credited with the gain of its best split in every one of those nodes
    (:func:`_node_gains`). With one level, the default, that is the root: the ``keep``
    predictors whose best single split of the rows gains most. (More levels look below the
    root, where a predictor that repeats what the root's split said gains nothing and the
    ones that explain what is left come forward; that was measured and did not pay.) At most
    ``SCREEN_ROWS`` evenly spaced rows are looked at. Ties go to the earlier predictor. Uses
    no random numbers."""
    feats = list(feats)
    if keep <= 0 or len(feats) <= keep:
        return feats
    r = np.asarray(rows, dtype=np.int64)
    if r.size > SCREEN_ROWS:
        r = r[np.linspace(0, r.size - 1, SCREEN_ROWS).astype(np.int64)]
    total = np.zeros(len(feats))
    nodes = [r]
    for _ in range(max(int(SCREEN_LEVELS), 1)):
        below: list[np.ndarray] = []
        for node in nodes:
            if node.size < 2 * min_leaf:
                continue
            gains, cuts = _node_gains(xb, feats, n_values, node, target, min_leaf)
            total += gains
            best = int(np.argmax(np.round(gains, 9)))
            if gains[best] <= 1e-9:
                continue
            left = xb[node, feats[best]] <= cuts[best]
            below += [node[left], node[~left]]
        nodes = below
        if not nodes:
            break
    top = np.argsort(-np.round(total, 9), kind="stable")[:keep]
    return [feats[i] for i in np.sort(top)]


def _span(a: int, b: int) -> int:
    """``a + (a + 1) + ... + b`` (0 when ``a > b``)."""
    return (a + b) * (b - a + 1) // 2 if b >= a else 0


def _pairs(first: int, d: int, k: int) -> int:
    """Predictors searched by the columns at chain positions ``first .. d - 1`` when each may
    split on at most ``k`` of its earlier columns (``k`` 0: all of them)."""
    a, b = max(int(first), 0), int(d) - 1
    if b < a:
        return 0
    if k <= 0 or k >= b:
        return _span(a, b)
    return _span(a, min(b, k)) + k * (b - max(a, k + 1) + 1)


def tree_work(rows: int, d: int, max_predictors: int = 0, *,
              subsample: float = DEFAULT_SUBSAMPLE, n_trees: int = DEFAULT_TREES,
              levels: float = WORK_LEVELS, first: int = 0) -> float:
    """The tree-growing work a fit to ``rows`` rows and ``d`` latent columns is expected to
    take, in passes (row-predictor units): for every column from chain position ``first``,
    the earlier columns its trees may split on (all, or ``max_predictors``) times the rows a
    tree is grown on (plus ``WORK_ROW_OVERHEAD``), times the ``levels`` a tree searches,
    times the trees per column. Before a fit ``levels`` is a guess (``WORK_LEVELS``); during
    it, what the fit's own trees took."""
    per = (float(subsample) * max(int(rows), 0) + WORK_ROW_OVERHEAD) * float(levels)
    return float(n_trees) * _pairs(first, d, int(max_predictors or 0)) * per


def screen_work(rows: int, d: int, max_predictors: int, *, first: int = 0) -> float:
    """The work that choosing the predictors takes (:func:`_screen`), in passes of tree
    growing: a column that has more than ``max_predictors`` earlier columns looks at every
    one of them once, on at most ``SCREEN_ROWS`` rows, and such a look costs ``SCREEN_PASS``
    of a pass. Nothing when there is no limit."""
    k = int(max_predictors or 0)
    if k <= 0:
        return 0.0
    per = (min(max(int(rows), 0), SCREEN_ROWS) + WORK_ROW_OVERHEAD) * max(int(SCREEN_LEVELS), 1)
    return float(_span(max(int(first), k + 1), int(d) - 1)) * per * SCREEN_PASS


def fit_work(rows: int, d: int, max_predictors: int = 0, *,
             subsample: float = DEFAULT_SUBSAMPLE, n_trees: int = DEFAULT_TREES,
             levels: float = WORK_LEVELS, first: int = 0) -> float:
    """:func:`tree_work` plus :func:`screen_work`: every pass a work budget pays for."""
    return (tree_work(rows, d, max_predictors, subsample=subsample, n_trees=n_trees,
                      levels=levels, first=first)
            + screen_work(rows, d, max_predictors, first=first))


def affordable_predictors(remaining: float, rows: int | Sequence[int] | np.ndarray, d: int,
                          first: int, *, levels: float,
                          subsample: float = DEFAULT_SUBSAMPLE,
                          n_trees: int = DEFAULT_TREES) -> int:
    """The most predictors per column that the columns at chain positions ``first .. d - 1``
    can be given within ``remaining`` passes, the passes of choosing them included: 0 when
    they can have them all, else the largest number that fits, not below
    ``MIN_PREDICTORS``. (0 too in the rare fit whose trees search so few levels that choosing
    ``MIN_PREDICTORS`` predictors would cost more than searching them all.)

    ``rows`` is the rows a column's trees are fitted on: one number, or one for every chain
    position (a column that is mostly empty costs little, one that is not fitted nothing)."""
    d, first = int(d), max(int(first), 0)
    if d - first <= 0:
        return 0
    r = np.broadcast_to(np.asarray(rows, dtype=np.float64), (d,))[first:]
    t = np.arange(first, d, dtype=np.float64)
    fitted = r > 0
    # per predictor: the passes of one level of the column's trees, and of choosing
    unit = np.where(fitted, float(n_trees) * float(levels) * (
        float(subsample) * r + WORK_ROW_OVERHEAD), 0.0)
    look = np.where(fitted, (np.minimum(r, SCREEN_ROWS) + WORK_ROW_OVERHEAD)
                    * max(int(SCREEN_LEVELS), 1) * SCREEN_PASS, 0.0)
    full = float((t * unit).sum())
    if full <= remaining:
        return 0
    hi = d - 2
    if hi < MIN_PREDICTORS:
        return 0                                          # no column has more predictors
    # need(k) for k = MIN_PREDICTORS .. d - 2: columns up to position k keep all their
    # predictors, the later ones search k and look at all of theirs once
    ks = np.arange(MIN_PREDICTORS, hi + 1)
    below = np.concatenate([[0.0], np.cumsum(t * unit)])           # positions < first + i
    units = np.concatenate([[0.0], np.cumsum(unit)])
    looks = np.concatenate([[0.0], np.cumsum(t * look)])
    cut = np.clip(ks + 1 - first, 0, d - first)                    # positions <= k
    need = below[cut] + ks * (units[-1] - units[cut]) + (looks[-1] - looks[cut])
    fits = np.flatnonzero(need <= remaining)
    if fits.size:
        return int(ks[fits[-1]])
    return MIN_PREDICTORS if need[0] < full else 0


def plan_work(rows: int, d: int, budget: float | None = DEFAULT_WORK_BUDGET, *,
              max_rows: int = MAX_FIT_ROWS, subsample: float = DEFAULT_SUBSAMPLE,
              n_trees: int = DEFAULT_TREES) -> dict[str, Any]:
    """What can be said before a fit to ``rows`` rows and ``d`` latent columns about keeping
    it within ``budget`` passes (``None`` or 0: no budget), with trees taken to search
    ``WORK_LEVELS`` levels.

    The predictors are limited during the fit, column by column, from the passes the fit has
    actually made (:func:`ChainCopula.fit`); this function decides the one thing that has to
    be decided first, the rows. They are subsampled (not below ``MIN_BUDGET_ROWS``) only when
    even ``MIN_PREDICTORS`` predictors per column would not fit. Returns ``fit_rows``, the
    work ``expected`` in full, the ``max_predictors`` the expectation would allow (0: all;
    the fit decides for itself) and whether a limit is ``expected``."""
    rows, d = max(int(rows), 0), max(int(d), 0)
    fit_rows = min(rows, int(max_rows))

    def work(n: int, k: int = 0) -> float:
        return fit_work(n, d, k, subsample=subsample, n_trees=n_trees)

    plan: dict[str, Any] = {"fit_rows": fit_rows, "max_predictors": 0,
                            "expected": work(fit_rows), "limited": False}
    if not budget or plan["expected"] <= budget:
        return plan
    floor = min(fit_rows, MIN_BUDGET_ROWS)
    if work(fit_rows, MIN_PREDICTORS) > budget and fit_rows > floor:
        lo, hi = floor, fit_rows                          # the most rows that fit
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if work(mid, MIN_PREDICTORS) <= budget:
                lo = mid
            else:
                hi = mid - 1
        fit_rows = lo
    plan.update(fit_rows=fit_rows, limited=True, max_predictors=affordable_predictors(
        float(budget), fit_rows, d, 0, levels=WORK_LEVELS, subsample=subsample,
        n_trees=n_trees))
    return plan


def _walk(tree: _Tree, xb: np.ndarray, rows: np.ndarray) -> Iterator[tuple[np.ndarray,
                                                                            np.ndarray]]:
    """``(index into rows, node)`` for every node on every row's path, one level at a time."""
    idx = np.arange(rows.size)
    node = np.zeros(rows.size, dtype=np.int64)
    while idx.size:
        nd = node[idx]
        yield idx, nd
        f = tree.feature[nd]
        inner = f >= 0
        idx, nd, f = idx[inner], nd[inner], f[inner]
        if not idx.size:
            break
        node[idx] = np.where(xb[rows[idx], f] <= tree.threshold[nd], tree.left[nd],
                             tree.right[nd])


def _parents(tree: _Tree) -> np.ndarray:
    parent = np.full(tree.feature.size, -1, dtype=np.int64)
    inner = np.flatnonzero(tree.feature >= 0)
    parent[tree.left[inner]] = inner
    parent[tree.right[inner]] = inner
    return parent


def _depths(tree: _Tree) -> np.ndarray:
    """Depth of every node (children follow their parents in the arrays)."""
    depth = np.zeros(tree.feature.size, dtype=np.int64)
    frontier = np.zeros(1, dtype=np.int64)
    level = 0
    while frontier.size:
        depth[frontier] = level
        inner = frontier[tree.feature[frontier] >= 0]
        frontier = np.concatenate([tree.left[inner], tree.right[inner]])
        level += 1
    return depth


def _collapse(tree: _Tree, keep: np.ndarray) -> _Tree:
    """Make leaves of the inner nodes not in ``keep`` and renumber the rest breadth-first."""
    feature = np.where(keep, tree.feature, -1)
    order = [np.zeros(1, dtype=np.int64)]
    frontier = order[0]
    while frontier.size:
        inner = frontier[feature[frontier] >= 0]
        frontier = np.column_stack([tree.left[inner], tree.right[inner]]).ravel()
        if frontier.size:
            order.append(frontier)
    nodes = np.concatenate(order)
    new_id = np.full(feature.size, -1, dtype=np.int64)
    new_id[nodes] = np.arange(nodes.size)
    f = feature[nodes]
    split = f >= 0
    return _Tree(f, np.where(split, tree.threshold[nodes], -1),
                 np.where(split, new_id[np.where(split, tree.left[nodes], 0)], -1),
                 np.where(split, new_id[np.where(split, tree.right[nodes], 0)], -1))


def _t_logpdf(y: np.ndarray, mu: np.ndarray, s2: np.ndarray, nu: np.ndarray) -> np.ndarray:
    return (special.gammaln(0.5 * (nu + 1.0)) - special.gammaln(0.5 * nu)
            - 0.5 * np.log(nu * math.pi * s2)
            - 0.5 * (nu + 1.0) * np.log1p((y - mu) ** 2 / (nu * s2)))


def _prune(tree: _Tree, xb: np.ndarray, grown: np.ndarray, held: np.ndarray, target: _Target,
           *, penalty: float, max_leaves: int) -> _Tree:
    """Reduced-error pruning by predictive log-likelihood.

    Every node is scored as a leaf on the held-out rows that reach it: the class probabilities
    are the grown rows' counts smoothed towards the parent node's, the score density is the
    Student-t predictive of the grown rows' mean and variance. A split stays when the best
    pruning of its two subtrees beats the node as a leaf by more than ``penalty`` (so a split
    without a gain of its own survives when a split below it has one). ``penalty`` is raised
    until at most ``max_leaves`` leaves are left.
    """
    m, q = tree.feature.size, int(target.n_classes)
    use_y = target.y is not None and target.wy is not None
    cnt = np.zeros(m)
    cc = np.zeros((m, q))
    ny, sy, syy = np.zeros(m), np.zeros(m), np.zeros(m)
    for idx, nd in _walk(tree, xb, grown):
        rr = grown[idx]
        cnt += np.bincount(nd, minlength=m)
        cc += np.bincount(nd * q + target.cls[rr], minlength=m * q).reshape(m, q)
        if use_y:
            w, y = target.wy[rr], target.y[rr]          # type: ignore[index]
            ny += np.bincount(nd, weights=w, minlength=m)
            sy += np.bincount(nd, weights=w * y, minlength=m)
            syy += np.bincount(nd, weights=w * y * y, minlength=m)
    parent, depth = _parents(tree), _depths(tree)
    prob = np.empty((m, q))
    mu, s2, nu = np.zeros(m), np.ones(m), np.ones(m)
    for level in range(int(depth.max()) + 1):
        nodes = np.flatnonzero(depth == level)
        base = prob[parent[nodes]] if level else np.full((nodes.size, q), 1.0 / q)
        prob[nodes] = (cc[nodes] + PRUNE_PSEUDO_COUNT * base) / (
            cnt[nodes] + PRUNE_PSEUDO_COUNT)[:, None]
        if use_y:
            own = ny[nodes] >= 3
            k = nodes[own]
            mu[k] = sy[k] / ny[k]
            nu[k] = ny[k] - 1.0
            s2[k] = np.maximum((syy[k] - sy[k] * mu[k]) / nu[k], 1e-6) * (1.0 + 1.0 / ny[k])
            if level:
                k = nodes[~own]
                mu[k], s2[k], nu[k] = mu[parent[k]], s2[parent[k]], nu[parent[k]]
    ll = np.zeros(m)
    for idx, nd in _walk(tree, xb, held):
        rr = held[idx]
        v = np.log(prob[nd, target.cls[rr]])
        if use_y:
            v = v + target.wy[rr] * _t_logpdf(target.y[rr], mu[nd], s2[nd], nu[nd])  # type: ignore[index]
        ll += np.bincount(nd, weights=v, minlength=m)
    inner = np.flatnonzero(tree.feature >= 0)[::-1]
    left, right = tree.left, tree.right

    def solve(pen: float) -> tuple[np.ndarray, int]:
        best = ll.copy()
        keep = np.zeros(m, dtype=bool)
        size = np.ones(m, dtype=np.int64)
        for v in inner:
            s = best[left[v]] + best[right[v]] - pen
            if s > best[v]:
                best[v], keep[v] = s, True
                size[v] = size[left[v]] + size[right[v]]
        return keep, int(size[0])

    keep, n_leaves = solve(float(penalty))
    if n_leaves > max_leaves:
        lo, hi = float(penalty), max(1.0, abs(float(penalty)))
        while solve(hi)[1] > max_leaves:
            lo, hi = hi, 2.0 * hi + 1.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if solve(mid)[1] > max_leaves:
                lo = mid
            else:
                hi = mid
        keep, n_leaves = solve(hi)
    return _collapse(tree, keep)


# ---------------------------------------------------------------------------------------------
# Ridges: rows of a continuous column that copy an earlier column
# ---------------------------------------------------------------------------------------------

class _Ridges(NamedTuple):
    """The earlier columns a continuous column copies and where a copy sits: for each partner,
    the latent ``u`` interval of the column in which it has the partner's value, tabulated at
    evenly spaced latent levels of the partner. Derived from the two marginals' quantile
    functions (``MixedEncoder.latent_values``), not from rows."""

    cols: np.ndarray        # (R,) partner columns
    lower: np.ndarray       # (R, levels) latent u of the column
    upper: np.ndarray

    @property
    def n(self) -> int:
        return int(self.cols.size)

    def interval(self, r: int, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The column's interval for a copy of partner ``r`` whose latent level is ``u``."""
        n = self.lower.shape[1]
        x = np.clip(u * n - 0.5, 0.0, n - 1.0)
        i = np.minimum(x.astype(np.int64), n - 2)
        f = x - i
        lo = self.lower[r, i] * (1.0 - f) + self.lower[r, i + 1] * f
        hi = self.upper[r, i] * (1.0 - f) + self.upper[r, i + 1] * f
        return lo, np.maximum(hi, lo)

    def outside(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Whether an interval is the degenerate one of a partner value below the column's
        lowest or above its highest tabulated value: the column has nothing to copy there."""
        edge = 0.25 / self.lower.shape[1]
        return (hi < edge) | (lo > 1.0 - edge)

    def which(self, u: np.ndarray, score: np.ndarray, missing: np.ndarray) -> np.ndarray:
        """The first partner each latent ``u`` of the column is a copy of (``-1``: none), given
        the rows' de-jittered scores of all columns and which of them are missing. (A partner
        is looked up inside the interval of its tied value: the encoder puts every row of a
        tied float value on the interval's edge, where the table changes to the next value.)"""
        out = np.full(u.size, -1, dtype=np.int64)
        if not self.n:
            return out
        tol = 1.0 / self.lower.shape[1]
        for r in range(self.n):
            lo, hi = self.interval(r, special.ndtr(score[:, self.cols[r]]))
            on = (~missing[:, self.cols[r]] & ~self.outside(lo, hi)
                  & (u >= lo - tol) & (u <= hi + tol))
            out[on & (out < 0)] = r
        return out


def _no_ridges(levels: int = 2) -> _Ridges:
    return _Ridges(np.zeros(0, dtype=np.int64), np.zeros((0, levels)), np.zeros((0, levels)))


def _copy_intervals(v_partner: np.ndarray, v_target: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray]:
    """For every tabulated level of the partner, the latent ``u`` interval in which the target
    has the partner's value. Both arguments are quantile functions at the same evenly spaced
    levels ``(k + 1/2) / n``; a value the target's table holds (a tied value, a lattice step)
    gets the whole run of levels with that value, any other value a point between two."""
    n = v_target.size
    lv = (np.arange(n) + 0.5) / n
    i_lo = np.searchsorted(v_target, v_partner, side="left")
    i_hi = np.searchsorted(v_target, v_partner, side="right") - 1
    held = i_hi >= i_lo
    a, b = np.clip(i_hi, 0, n - 1), np.clip(i_lo, 0, n - 1)
    span = v_target[b] - v_target[a]
    f = np.where(span > 0, (v_partner - v_target[a]) / np.where(span > 0, span, 1.0), 0.5)
    point = lv[a] + np.clip(f, 0.0, 1.0) * (lv[b] - lv[a])
    point = np.where(i_lo == 0, 0.0, np.where(i_hi == n - 1, 1.0, point))
    lo = np.where(held, lv[np.clip(i_lo, 0, n - 1)] - 0.5 / n, point)
    hi = np.where(held, lv[np.clip(i_hi, 0, n - 1)] + 0.5 / n, point)
    return np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0)


def _find_ridges(j: int, preds: Sequence[int], st: _State, values: Mapping[int, np.ndarray],
                 rows: np.ndarray, cell_min: int) -> _Ridges:
    """The earlier columns that the rows ``rows`` of column ``j`` (those outside its atoms)
    copy: a partner qualifies when at least ``RIDGE_SHARE`` of them (and ``5 * cell_min``) have
    exactly its value and they outnumber the near misses around them. At most ``MAX_RIDGES``,
    the most copied first."""
    vt = values.get(j)
    if vt is None or not rows.size:
        return _no_ridges()
    u = special.ndtr(st.z[rows, j])
    z, missing = st.score[rows], st.missing[rows]
    found = []
    for p in preds:
        vp = values.get(p)
        if vp is None:
            continue
        lo, hi = _copy_intervals(vp, vt)
        one = _Ridges(np.array([p], dtype=np.int64), _edge_u(_edge_z(lo))[None, :],
                      _edge_u(_edge_z(hi))[None, :])
        on = one.which(u, z, missing) == 0
        n_on = int(on.sum())
        if n_on < max(RIDGE_SHARE * rows.size, 5 * cell_min):
            continue
        wide = _Ridges(one.cols, np.maximum(one.lower - 3.0 / vt.size, 0.0),
                       np.minimum(one.upper + 3.0 / vt.size, 1.0))
        if int((wide.which(u, z, missing) == 0).sum()) - n_on < n_on:
            found.append((-n_on, int(p), one))
    found.sort(key=lambda t: t[:2])
    keep = [t[2] for t in found[:MAX_RIDGES]]
    if not keep:
        return _no_ridges(vt.size)
    return _Ridges(np.concatenate([k.cols for k in keep]), np.vstack([k.lower for k in keep]),
                   np.vstack([k.upper for k in keep]))


# ---------------------------------------------------------------------------------------------
# Leaf distributions
# ---------------------------------------------------------------------------------------------

class _Dists(NamedTuple):
    """Distribution rows of one column: cells (atom, share), the rest and how it is spread."""

    rest: np.ndarray            # (R,) share of the pooled rest
    parent: np.ndarray          # (R,) row the rest of a nominal column is spread like, or -1
    line_col: np.ndarray        # (R,) earlier column a continuous leaf's line runs along, or -1
    line_slope: np.ndarray      # (R,) slope of that line in the column's de-jittered score
    cell_offsets: np.ndarray    # (R + 1,)
    cell_atom: np.ndarray
    cell_prob: np.ndarray
    mean_offsets: np.ndarray    # (R + 1,)
    means: np.ndarray           # block means of the rest (ordinal / continuous columns)
    sds: np.ndarray             # block standard deviations

    @property
    def n(self) -> int:
        return int(self.rest.size)


def _pool(counts: np.ndarray, total: np.ndarray, cell_min: int,
          policy: DisclosurePolicySpec | None = None
          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shares of the cells with at least ``cell_min`` rows and of the pooled rest.

    Under a policy with a minimum above 1 a rest below ``cell_min`` is dropped: the leaf is
    then what it is when no row holds those cells. A rest of ``cell_min`` rows or more is kept
    as it is. Under a minimum of 1 (``research``; ``cell_min`` is then the leaf floor) the
    released rule holds, bit for bit: fewer than ``cell_min / 2`` rows are dropped, more count
    as at least ``cell_min`` (ADR-0031). Without a policy the rule of a minimum above 1 (the
    call of 0.3.2's first form, before the research repair a9469e1). Returns
    ``(big, share, rest)``.
    """
    big = counts >= cell_min
    kept = np.where(big, counts, 0.0)
    rest = total - kept.sum(axis=1)
    if policy is not None and count_minimum(policy) <= 1:
        rest = np.where(rest < 0.5 * cell_min, 0.0, np.maximum(rest, float(cell_min)))
    else:
        rest = np.where(rest < cell_min, 0.0, rest)
    denom = np.maximum(kept.sum(axis=1) + rest, 1.0)
    return big, kept / denom[:, None], rest / denom


def _split_cells(tree: _Tree, counts: np.ndarray, total: np.ndarray, big: np.ndarray,
                 rest: np.ndarray, density: bool) -> np.ndarray:
    """Shares (nodes x cells) for the cells of ``cell_min`` rows or more that the tree split
    over leaves which each hold fewer of them and drop their rest (:func:`_pool`), so that no
    leaf with rows of the cell could draw it; 0 for every other cell.

    Such a cell is judged at the lowest nodes that hold ``cell_min`` of its rows: every leaf
    below such a node gets the node's share, whether or not it holds one of the rows (which
    leaf does is a fact about fewer rows than the minimum); the rows elsewhere are fewer than
    the minimum there and stay dropped. ``density``: a rest is spread by a density over the
    atoms (ordinal columns), not like the parent node."""
    parent, leaf = _parents(tree), tree.feature < 0
    drawn = big.copy()                                      # what a draw from a node can give
    for v in range(tree.feature.size):                      # parents precede their children
        if rest[v] > 0:
            drawn[v] |= counts[v] > 0 if density else (parent[v] < 0) | drawn[parent[v]]
    lost = big[0] & ~(drawn & (counts > 0))[leaf].any(axis=0)
    lowest = big & lost
    lowest[~leaf] &= ~(big[tree.left[~leaf]] | big[tree.right[~leaf]])
    out = np.where(lowest, counts / np.maximum(total, 1.0)[:, None], 0.0)
    for v in range(1, tree.feature.size):
        out[v] += out[parent[v]]
    return np.where(leaf[:, None], out, 0.0)


def _add_cells(ds: _Dists, cells: np.ndarray, shares: np.ndarray) -> _Dists:
    """``ds`` with ``cells`` at ``shares`` in every row that does not have them (a row's
    shares are relative: :meth:`_Runtime._dense` divides by their sum)."""
    row = np.repeat(np.arange(ds.n), np.diff(ds.cell_offsets))
    has = np.zeros((ds.n, cells.size), dtype=bool)
    at, i = np.nonzero(ds.cell_atom[:, None] == cells[None, :])
    has[row[at], i] = True
    new, i = np.nonzero(~has)
    row = np.concatenate([row, new])
    atom = np.concatenate([ds.cell_atom, cells[i]])
    o = np.lexsort((atom, row))
    return ds._replace(
        cell_offsets=np.concatenate([[0], np.cumsum(np.bincount(row, minlength=ds.n))]),
        cell_atom=atom[o], cell_prob=np.concatenate([ds.cell_prob, shares[i]])[o])


def _line_fit(group: np.ndarray, n_groups: int, s: np.ndarray, v: np.ndarray,
              w: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
    """Per group, the least-squares line of ``v`` on ``s``: ``(rows, slope, intercept, r2)``
    (slope 0 where ``s`` does not vary)."""
    if w is None:
        w = np.ones(v.size)
    n = np.bincount(group, weights=w, minlength=n_groups)
    safe = np.maximum(n, 1.0)
    ms = np.bincount(group, weights=w * s, minlength=n_groups) / safe
    mv = np.bincount(group, weights=w * v, minlength=n_groups) / safe
    ds, dv = s - ms[group], v - mv[group]
    vs = np.bincount(group, weights=w * ds * ds, minlength=n_groups) / safe
    vv = np.bincount(group, weights=w * dv * dv, minlength=n_groups) / safe
    cov = np.bincount(group, weights=w * ds * dv, minlength=n_groups) / safe
    ok = (vs > 1e-8) & (vv > 1e-12)
    slope = np.where(ok, cov / np.where(ok, vs, 1.0), 0.0)
    r2 = np.where(ok, cov * cov / np.where(ok, vs * vv, 1.0), 0.0)
    return n, slope, mv - slope * ms, r2


def _trim_lines(group: np.ndarray, n_groups: int, s: np.ndarray, v: np.ndarray,
                slope: np.ndarray, icpt: np.ndarray, min_rows: int
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least-trimmed-squares refinement of per-group lines: twice, refit every line on the
    half of its group's rows nearest to it, so that a line follows the rows that lie on a
    ridge instead of being pulled off it by the others. Groups with fewer than ``min_rows``
    rows keep their line (their half would describe too few rows). Also returns which rows
    the final line of their group was fitted on (all rows of a group not refitted)."""
    size = np.bincount(group, minlength=n_groups)
    start = np.concatenate([[0], np.cumsum(size)[:-1]])
    refit = size >= min_rows
    kept = np.ones(v.size, dtype=bool)
    for _ in range(TRIM_PASSES):
        r = np.abs(v - slope[group] * s - icpt[group])
        o = np.lexsort((r, group))
        rank = np.empty(v.size, dtype=np.int64)
        rank[o] = np.arange(v.size) - start[group[o]]
        near = (rank < (size[group] + 1) // 2).astype(np.float64)
        _, a, b, _ = _line_fit(group, n_groups, s, v, near)
        moved = refit & (a != 0)
        slope, icpt = np.where(moved, a, slope), np.where(moved, b, icpt)
        kept = np.where(moved[group], near > 0, kept)
    return slope, icpt, kept


def _top_share(units: Any, group: np.ndarray, n_groups: int, top: int) -> np.ndarray:
    """Per group, the share of its rows held by the ``top`` units that hold the most of them
    (the largest share over the unit columns; ``units`` aligned with ``group``)."""
    out = np.zeros(n_groups)
    size = np.bincount(group, minlength=n_groups).astype(np.float64)
    if top <= 0 or not group.size:
        return out
    for j in range(units.units.shape[1]):
        u = units.units[:, j].astype(np.int64)
        nu = int(u.max()) + 1
        pair, count = np.unique(group * nu + u, return_counts=True)
        g = pair // nu
        o = np.lexsort((-count, g))
        g, count = g[o], count[o]
        first = np.concatenate([[0], np.flatnonzero(g[1:] != g[:-1]) + 1])
        rank = np.arange(g.size) - np.repeat(first, np.diff(np.append(first, g.size)))
        top_rows = rank < top
        held = np.bincount(g[top_rows], weights=count[top_rows], minlength=n_groups)
        out = np.maximum(out, held / np.maximum(size, 1.0))
    return out


def _local_lines(row: np.ndarray, n_rows: int, v: np.ndarray, scores: np.ndarray,
                 cand: Sequence[int], cell_min: int, units: Any = None, u_min: int = 0,
                 record: list[dict[str, Any]] | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    """For every leaf, the earlier column along which its rows' values ``v`` lie closest to a
    line, and that line's slope (``-1`` / 0 when no column explains ``LINE_R2`` of their
    variance or the leaf has fewer than ``cell_min`` scored rows).

    ``row`` is each scored row's leaf, ``scores`` the candidates' de-jittered scores. A leaf
    of rows that copy another column (a bill equal to last month's) is then drawn *relative
    to that column*, which a distribution of the value alone cannot say.

    With privacy units (``units`` aligned with the scored rows, ADR-0029) a leaf keeps its line
    only when the rows its trimmed fit keeps come from at least ``u_min`` units and the
    ``u_min - 1`` units holding the most of them hold at most ``LINE_TOP_SHARE`` of them.
    ``record`` (the fit state, for the audit; never stored) gets every leaf's line: the
    positions of those rows among the scored rows, their units, that share, the verdict.
    """
    col = np.full(n_rows, -1, dtype=np.int64)
    slope, icpt = np.zeros(n_rows), np.zeros(n_rows)
    best = np.full(n_rows, LINE_R2)
    pick = np.zeros(n_rows, dtype=np.int64)
    for i in range(len(cand)):
        n, a, b, r2 = _line_fit(row, n_rows, scores[:, i], v)
        better = (r2 > best) & (n >= cell_min)
        best[better], pick[better] = r2[better], i
        slope[better], icpt[better] = a[better], b[better]
        col[better] = cand[i]
    if not (col >= 0).any():
        return col, slope
    s = scores[np.arange(v.size), pick[row]]
    slope, _, kept = _trim_lines(row, n_rows, s, v, slope, icpt, 2 * cell_min)
    if units is not None:
        lined = col >= 0
        on = kept & lined[row]
        held = units.take(on).per_code(row[on], n_rows)
        share = _top_share(units.take(on), row[on], n_rows, u_min - 1)
        ok = (held >= u_min) & (share <= LINE_TOP_SHARE)
        units.tally("local_lines", int((lined & ~ok).sum()))
        if record is not None:
            for leaf in np.flatnonzero(lined).tolist():
                record.append({"leaf": int(leaf), "rows": np.flatnonzero(on & (row == leaf)),
                               "units": int(held[leaf]), "top_share": float(share[leaf]),
                               "kept": bool(ok[leaf]),
                               "why": None if ok[leaf] else (
                                   "units" if held[leaf] < u_min else "share")})
        col = np.where(ok, col, -1)
    return col, np.where(col >= 0, slope, 0.0)


def _unit_min(units: Any) -> int:
    """The privacy units a leaf, a cell, a density block or a fallback moment of the chain
    stands for (ADR-0029): ``max(min_category_support, rare_cell_min)``."""
    return int(max(units.minimum, units.cell_minimum, 1))


def _node_units(tree: _Tree, xb: np.ndarray, rows: np.ndarray, units: Any,
                pick: np.ndarray | None = None) -> np.ndarray:
    """Distinct privacy units among the rows (of ``pick``, a mask over ``rows``) that reach
    each node of ``tree``. Every node is reached at one depth only, so each is counted once."""
    m = tree.feature.size
    out = np.zeros(m, dtype=np.int64)
    for idx, nd in _walk(tree, xb, rows):
        if pick is not None:
            keep = pick[idx]
            idx, nd = idx[keep], nd[keep]
        if not idx.size:
            continue
        cnt = units.take(rows[idx]).per_code(nd, m)
        reached = np.unique(nd)
        out[reached] = cnt[reached]
    return out


def _unit_collapse(tree: _Tree, xb: np.ndarray, rows: np.ndarray, units: Any,
                   u_min: int) -> _Tree:
    """Keep a split only when both of its sides hold at least ``u_min`` privacy units among
    ``rows`` (ADR-0029): after growth and pruning, with ``_collapse``. Every leaf of the
    result then holds ``u_min`` units: its parent's split was kept, or it is the root."""
    inner = tree.feature >= 0
    if not inner.any():
        return tree
    held = _node_units(tree, xb, rows, units)
    keep = inner.copy()
    keep[inner] = (held[tree.left[inner]] >= u_min) & (held[tree.right[inner]] >= u_min)
    if bool((keep == inner).all()):
        return tree
    out = _collapse(tree, keep)
    units.tally("tree_splits", int((tree.feature >= 0).sum() - (out.feature >= 0).sum()))
    return out


def _merge_blocks(key: np.ndarray, rows_o: np.ndarray, lr_o: np.ndarray, mean_off: np.ndarray,
                  n_leaf: int, units: Any, u_min: int) -> tuple[np.ndarray, np.ndarray]:
    """Merge each leaf's consecutive density blocks until every block holds ``u_min`` privacy
    units (a short last block joins the one before): ``(new key per row, new offsets)``. A
    merged block is a union of the row rule's blocks (ADR-0029)."""
    new_key = np.empty_like(key)
    counts = np.zeros(n_leaf, dtype=np.int64)
    k = units.units.shape[1]
    for leaf in range(n_leaf):
        lo, hi = int(mean_off[leaf]), int(mean_off[leaf + 1])
        if hi <= lo:
            continue
        here = np.flatnonzero((key >= lo) & (key < hi))
        if not here.size:
            counts[leaf] = hi - lo
            new_key[np.flatnonzero(lr_o == leaf)] = 0
            continue
        u = units.units[rows_o[here]]
        groups: list[int] = []
        seen: list[set[int]] = [set() for _ in range(k)]
        g = 0
        for b in range(lo, hi):
            sel = key[here] == b
            for jj in range(k):
                seen[jj].update(u[sel, jj].tolist())
            groups.append(g)
            if min(len(x) for x in seen) >= u_min:
                g += 1
                seen = [set() for _ in range(k)]
        if min(len(x) for x in seen) < u_min and g > 0 and groups[-1] == g:
            groups = [min(x, g - 1) for x in groups]       # the short last block joins
        n_groups = max(groups) + 1
        counts[leaf] = n_groups
        new_key[here] = np.asarray(groups, dtype=np.int64)[key[here] - lo]
    new_off = np.concatenate([[0], np.cumsum(counts)])
    use = np.isin(lr_o, np.flatnonzero(counts > 0))
    new_key[use] = new_key[use] + new_off[lr_o[use]]
    return new_key, new_off


def _fit_dists(tree: _Tree, xb: np.ndarray, rows: np.ndarray, kind: int, n_cells: int,
               atom: np.ndarray, value: np.ndarray, policy: DisclosurePolicySpec,
               cell_min: int, scores: np.ndarray | None = None,
               cand: Sequence[int] = (), units: Any = None,
               u_min: int = 0, lines: list[dict[str, Any]] | None = None
               ) -> tuple[_Tree, _Dists]:
    """Fit the distribution of every leaf (and of the ancestors a nominal or continuous
    column's rest is spread like) on ``rows``. ``atom`` is each row's cell: an atom of an
    atomic column; an atom, "continuous" or a ridge of a continuous one. ``value`` is the
    score a density describes (the latent score of an ordinal column, the residual of the
    rows in a continuous column's "continuous" cell; NaN where the row has none). With
    ``scores`` (rows x columns) and candidate columns ``cand`` every leaf of a continuous
    column may get a local line (with privacy units, under the rule of :func:`_local_lines`;
    ``lines`` gets its record, rows as positions in the fit frame)."""
    m, k = tree.feature.size, int(n_cells)
    a_r, v_r = atom[rows], value[rows].copy()
    counts = np.zeros((m, k))
    total = np.zeros(m)
    nv, sv1, sv2 = np.zeros(m), np.zeros(m), np.zeros(m)
    leaf = np.zeros(rows.size, dtype=np.int64)
    has_v = np.isfinite(v_r)
    v0 = np.where(has_v, v_r, 0.0)
    for idx, nd in _walk(tree, xb, rows):
        total += np.bincount(nd, minlength=m)
        if k:
            ok = a_r[idx] >= 0
            counts += np.bincount(nd[ok] * k + a_r[idx][ok], minlength=m * k).reshape(m, k)
        if kind != KIND_NOMINAL:                   # per-node moments, for the fallback below
            nv += np.bincount(nd, weights=has_v[idx].astype(np.float64), minlength=m)
            sv1 += np.bincount(nd, weights=v0[idx], minlength=m)
            sv2 += np.bincount(nd, weights=v0[idx] ** 2, minlength=m)
        leaf[idx] = nd
    if units is not None:
        # (ADR-0029) a cell needs ``u_min`` privacy units: the others join the rest
        ucell = np.zeros((m, k))
        for idx, nd in _walk(tree, xb, rows):
            ok = a_r[idx] >= 0
            if k and ok.any():
                c = units.take(rows[idx][ok]).per_code(nd[ok] * k + a_r[idx][ok], m * k)
                reached = np.unique(nd[ok])
                ucell[reached] = c.reshape(m, k)[reached]
        poor = (counts >= cell_min) & (ucell < u_min)
        units.tally("cells", int(poor[tree.feature < 0].sum()))
        counts = np.where(poor, 0.0, counts)
    big, share, rest = _pool(counts, total, cell_min, policy)
    if units is not None:
        # the rest of a node is stored only when ``u_min`` units hold it (``Support.remainder``)
        r_units = np.zeros(m, dtype=np.int64)
        for idx, nd in _walk(tree, xb, rows):
            aa = a_r[idx]
            isbig = np.zeros(idx.size, dtype=bool)
            okk = aa >= 0
            if k:
                isbig[okk] = big[nd[okk], aa[okk]]
            sel = ~isbig
            if sel.any():
                c = units.take(rows[idx][sel]).per_code(nd[sel], m)
                reached = np.unique(nd[sel])
                r_units[reached] = c[reached]
        for vr in np.flatnonzero(rest > 0).tolist():
            if units.remainder(int(r_units[vr]), float(rest[vr])) == 0.0:
                kept_sum = float(share[vr].sum())
                if kept_sum > 0:
                    share[vr] = share[vr] / kept_sum
                    rest[vr] = 0.0
    if k and count_minimum(policy) > 1:                     # research: as released
        share = share + _split_cells(tree, counts, total, big, rest, kind == KIND_ORDINAL)
    parent = _parents(tree)
    needed = tree.feature < 0
    inherits = kind != KIND_ORDINAL               # the rest is spread like the parent node's
    if inherits:
        for v in range(m - 1, 0, -1):
            if needed[v] and rest[v] > 0:
                needed[parent[v]] = True
    nodes = np.flatnonzero(needed)
    is_leaf = tree.feature[nodes] < 0
    row_of = np.full(m, -1, dtype=np.int64)
    row_of[nodes] = np.arange(nodes.size)
    n_rows = nodes.size
    d_parent = np.full(n_rows, -1, dtype=np.int64)
    if inherits:
        up = (rest[nodes] > 0) & (parent[nodes] >= 0)
        d_parent[up] = row_of[parent[nodes[up]]]
    lr = row_of[leaf]
    # -- local lines (continuous columns): the density then describes what they leave ---------
    line_col = np.full(n_rows, -1, dtype=np.int64)
    line_slope = np.zeros(n_rows)
    if kind == KIND_CONTINUOUS and scores is not None and len(cand) and has_v.any():
        sv = scores[np.ix_(rows[has_v], list(cand))]
        rec: list[dict[str, Any]] | None = [] if lines is not None else None
        line_col, line_slope = _local_lines(
            lr[has_v], n_rows, v_r[has_v], sv, cand, cell_min,
            units=units.take(rows[has_v]) if units is not None else None, u_min=u_min,
            record=rec)
        if lines is not None and rec:
            scored = rows[has_v]
            lines.extend(dict(r, rows=scored[r["rows"]]) for r in rec)
        line_slope = _f32(_round_rel(_coarsen(line_slope, policy), STORE_BITS))
        on = line_col[lr[has_v]]
        v_r[has_v] -= line_slope[lr[has_v]] * scores[rows[has_v], np.maximum(on, 0)] * (on >= 0)
    # -- the density: equal-count blocks of a leaf's scored rows (an ordinal column: those
    #    outside its cells; a continuous column: those of its "continuous" cell) --------------
    means, sds = np.zeros(0), np.zeros(0)
    mean_off = np.zeros(n_rows + 1, dtype=np.int64)
    if kind != KIND_NOMINAL:
        outside = has_v.copy()
        if kind == KIND_ORDINAL:
            in_cell = a_r >= 0
            outside[in_cell] &= ~big[leaf[in_cell], a_r[in_cell]]
        lr_o, v_o = lr[outside], v_r[outside]
        o = np.lexsort((v_o, lr_o))
        lr_o, v_o = lr_o[o], v_o[o]
        n_o = np.bincount(lr_o, minlength=n_rows)
        start = np.concatenate([[0], np.cumsum(n_o)[:-1]])
        cap = max(1, min(MAX_BLOCKS, int(policy.quantile_resolution)))
        g = np.where(n_o >= cell_min, np.clip(n_o // cell_min, 1, cap), 0)
        rows_o = rows[outside][o]
        if units is not None:
            # (ADR-0029) a leaf whose scored rows come from fewer than ``u_min`` units has no
            # density of its own (it takes the fallback below)
            held_o = np.zeros(n_rows, dtype=np.int64)
            if lr_o.size:
                c = units.take(rows_o).per_code(lr_o, n_rows)
                held_o[:] = c
            g = np.where(held_o >= u_min, g, 0)
        # a leaf whose cells may send a draw to the density always has one
        fallback = (g == 0) & is_leaf & ((rest[nodes] > 0) | (kind == KIND_CONTINUOUS))
        mean_off = np.concatenate([[0], np.cumsum(np.where(fallback, 1, g))])
        means, sds = np.zeros(int(mean_off[-1])), np.ones(int(mean_off[-1]))
        use = g[lr_o] > 0
        rank = np.arange(v_o.size) - start[lr_o]
        key = mean_off[lr_o[use]] + (rank[use] * g[lr_o[use]]) // np.maximum(n_o[lr_o[use]], 1)
        if units is not None and use.any():
            # merge each leaf's blocks until every block holds ``u_min`` units
            blocks = np.where(fallback, 1, g)
            new_key, new_off = _merge_blocks(key, rows_o[use], lr_o[use], mean_off, n_rows,
                                             units, u_min)
            merged = np.diff(new_off)
            units.tally("density_blocks", int(blocks.sum() - merged.sum()))
            g = np.where(fallback, 0, merged)
            mean_off = new_off
            key = new_key
            means, sds = np.zeros(int(mean_off[-1])), np.ones(int(mean_off[-1]))
        size = np.bincount(key, minlength=means.size)
        filled = size > 0
        means[filled] = np.bincount(key, weights=v_o[use], minlength=means.size)[filled] \
            / size[filled]
        centred = v_o[use] - means[key]
        sds[filled] = np.sqrt(np.bincount(key, weights=centred * centred,
                                          minlength=means.size)[filled] / size[filled])
        fb = np.flatnonzero(fallback)
        if fb.size:
            # too few rows outside the cells for a density of their own: every scored row of
            # the leaf, or of its nearest ancestor with at least ``cell_min`` of them
            anc = nodes[fb].copy()
            nvu = (_node_units(tree, xb, rows, units, pick=has_v) if units is not None
                   else nv)
            need_u = u_min if units is not None else cell_min
            for _ in range(m):
                short = ((nv[anc] < cell_min) | (nvu[anc] < need_u)) & (parent[anc] >= 0)
                if not short.any():
                    break
                anc[short] = parent[anc[short]]
            okf = (nv[anc] >= cell_min) & (nvu[anc] >= need_u)
            mu = np.where(okf, sv1[anc] / np.maximum(nv[anc], 1.0), 0.0)
            var = np.where(okf, sv2[anc] / np.maximum(nv[anc], 1.0) - mu * mu, 1.0)
            means[mean_off[fb]] = mu
            sds[mean_off[fb]] = np.sqrt(np.maximum(var, 0.0))
            line_col[fb], line_slope[fb] = -1, 0.0      # an ancestor's moments have no line
    if lines is not None:
        for r in lines:
            r["stored"] = bool(line_col[r["leaf"]] >= 0)
    # -- coarsen -------------------------------------------------------------------------------
    share_n, rest_n = share[nodes], rest[nodes]
    ci, ca = np.nonzero(share_n > 0) if k else (np.zeros(0, np.int64), np.zeros(0, np.int64))
    cell_prob = _round_rel(_coarsen(share_n[ci, ca], policy), STORE_BITS) if k else np.zeros(0)
    cell_off = np.concatenate([[0], np.cumsum(np.bincount(ci, minlength=n_rows))])
    dists = _Dists(
        rest=_f32(_round_rel(_coarsen(rest_n, policy), STORE_BITS)), parent=d_parent,
        line_col=line_col, line_slope=_f32(line_slope),
        cell_offsets=cell_off.astype(np.int64), cell_atom=ca.astype(np.int64),
        cell_prob=_f32(cell_prob), mean_offsets=mean_off.astype(np.int64),
        means=_f32(_round_abs(_coarsen(means, policy), LOC_QUANTUM)),
        sds=_f32(_round_rel(_coarsen(np.maximum(sds, MIN_SCALE), policy), STORE_BITS)))
    left = tree.left.copy()
    left[nodes[is_leaf]] = row_of[nodes[is_leaf]]
    return tree._replace(left=left), dists


def _root_dists(kind: int) -> _Dists:
    """One row that says nothing about the data: all rest, spread like the marginal (N(0, 1)
    for a continuous column)."""
    blocks = 0 if kind == KIND_NOMINAL else 1
    return _Dists(rest=np.ones(1), parent=np.full(1, -1, dtype=np.int64),
                  line_col=np.full(1, -1, dtype=np.int64), line_slope=np.zeros(1),
                  cell_offsets=np.zeros(2, dtype=np.int64), cell_atom=np.zeros(0, np.int64),
                  cell_prob=np.zeros(0), mean_offsets=np.array([0, blocks], dtype=np.int64),
                  means=np.zeros(blocks), sds=np.ones(blocks))


def _stump() -> _Tree:
    return _Tree(np.array([-1]), np.array([-1]), np.array([0]), np.array([-1]))


def _stack(trees: list[_Tree], dists: list[_Dists]) -> tuple[np.ndarray, np.ndarray, _Dists]:
    """Concatenate a column's trees and their distribution rows (rows renumbered)."""
    node_rows, parts = [], []
    row0 = cell0 = mean0 = 0
    for t, ds in zip(trees, dists):
        leaf = t.feature < 0
        node_rows.append(np.column_stack([t.feature, t.threshold,
                                          np.where(leaf, t.left + row0, t.left), t.right]))
        parts.append(ds._replace(parent=np.where(ds.parent >= 0, ds.parent + row0, -1),
                                 cell_offsets=ds.cell_offsets[:-1] + cell0,
                                 mean_offsets=ds.mean_offsets[:-1] + mean0))
        row0 += ds.n
        cell0 += int(ds.cell_offsets[-1])
        mean0 += int(ds.mean_offsets[-1])
    offsets = np.concatenate([[0], np.cumsum([len(r) for r in node_rows])])
    merged = _Dists(*[np.concatenate([getattr(p, f) for p in parts]) for f in _Dists._fields])
    merged = merged._replace(cell_offsets=np.append(merged.cell_offsets, cell0),
                             mean_offsets=np.append(merged.mean_offsets, mean0))
    return np.vstack(node_rows), offsets, merged


# ---------------------------------------------------------------------------------------------
# Runtime: dense leaf distributions and the draws of one column
# ---------------------------------------------------------------------------------------------

def _mix_draw(ds: _Dists, rows: np.ndarray, v: np.ndarray) -> np.ndarray:
    """A draw from the rest density of each of ``rows``: one of its blocks, uniformly, then
    normal with the block's mean and standard deviation (both from the one uniform ``v``).
    The mixture has the mean and the variance of the rows it was fitted on."""
    g = np.diff(ds.mean_offsets)[rows]
    gg = np.maximum(g, 1)
    k = np.minimum((v * gg).astype(np.int64), gg - 1)
    t = special.ndtri(np.clip(v * gg - k, 1e-12, 1.0 - 1e-12))
    if not ds.means.size:
        return t
    idx = np.minimum(ds.mean_offsets[rows] + k, ds.means.size - 1)
    return np.where(g > 0, ds.means[idx] + ds.sds[idx] * t, t)


def _mix_cdf(ds: _Dists, x: np.ndarray) -> np.ndarray:
    """CDF of every row's rest density at the points ``x`` (shape ``(rows, len(x))``)."""
    g = np.diff(ds.mean_offsets)
    out = np.tile(special.ndtr(x), (g.size, 1))
    for gv in np.unique(g[g > 0]):
        rows = np.flatnonzero(g == gv)
        acc = np.zeros((rows.size, x.size))
        for k in range(int(gv)):
            idx = ds.mean_offsets[rows] + k
            acc += special.ndtr((x[None, :] - ds.means[idx, None]) / ds.sds[idx, None])
        out[rows] = acc / gv
    return out


class _Runtime:
    """One column of the fitted chain, ready to be sampled."""

    def __init__(self, j: int, col: _Column, nodes: np.ndarray, tree_offsets: np.ndarray,
                 ds: _Dists, beta: np.ndarray, tilt: np.ndarray, grid: np.ndarray,
                 grid_levels: np.ndarray, ridges: _Ridges | None = None) -> None:
        self.j, self.col, self.ds = j, col, ds
        self.ridges = ridges if ridges is not None else _no_ridges()
        # cells: the column's own (atoms; atoms and "continuous") and one per ridge, which
        # shares the tilt factor of "continuous" and has no mass in the marginal
        self.n_cells = col.n_cells + self.ridges.n
        self.group = np.concatenate([np.arange(col.n_cells),
                                     np.full(self.ridges.n, col.n_cells - 1)]).astype(np.int64)
        self.target = np.concatenate([col.target, np.zeros(self.ridges.n)])
        nd = np.asarray(nodes, dtype=np.int64).reshape(-1, 4)
        self.trees = [(nd[a:b, 0], nd[a:b, 1], nd[a:b, 2], nd[a:b, 3])
                      for a, b in zip(tree_offsets[:-1], tree_offsets[1:])]
        self.beta = np.asarray(beta, dtype=np.float64)
        self.preds = np.flatnonzero(self.beta != 0.0)
        self.lined = bool(np.any(ds.line_col >= 0))
        self.grid_levels = grid_levels
        self.grid = np.asarray(grid, dtype=np.float64)
        #: for a conditionally encoded child: the atoms each value of its parent allows. The
        #: encoder's conditional table gives every atom an interval in every parent row (a
        #: combination that never occurs gets a sliver), so "allowed" is: not made
        #: ``PARENT_MIN_LIFT`` times rarer by the parent than the atom is overall. A leaf that
        #: is not pure in the parent holds atoms of several parent values; a row draws among
        #: those its own parent allows
        self.feasible: np.ndarray | None = None
        if col.kind != KIND_CONTINUOUS and col.n_rows > 1 and not self.ridges.n:
            self.feasible = col.width >= PARENT_MIN_LIFT * col.width[-1][None, :]
        self.base = self._dense()
        #: share of every cell among the calibration rows (set by :meth:`fit_tilt`)
        self.drawn = self.target[:col.n_cells]
        self.set_tilt(tilt)

    def _dense(self) -> np.ndarray:
        """Cell probabilities of every row before the tilt: all atoms of an atomic column; the
        major atoms, "continuous" and the ridges of a continuous one."""
        col, ds = self.col, self.ds
        n, k = ds.n, self.n_cells
        p = np.zeros((n, k))
        ri = np.repeat(np.arange(n), np.diff(ds.cell_offsets))
        p[ri, ds.cell_atom] = ds.cell_prob
        is_cell = np.zeros((n, k), dtype=bool)
        is_cell[ri, ds.cell_atom] = True
        rest = ds.rest.astype(np.float64)
        if col.kind == KIND_ORDINAL:
            with np.errstate(divide="ignore"):
                edges = np.clip(special.ndtri(np.concatenate([col.lower[-1], [1.0]])),
                                -Z_LIMIT, Z_LIMIT)
            cdf = _mix_cdf(ds, edges)
            cdf[:, 0], cdf[:, -1] = 0.0, 1.0
            spread = np.where(is_cell, 0.0, np.maximum(np.diff(cdf, axis=1), 0.0))
            p += rest[:, None] * self._share(spread, is_cell)
        else:
            level = np.zeros(n, dtype=np.int64)
            for r in np.flatnonzero(ds.parent >= 0):        # parents precede their children
                level[r] = level[ds.parent[r]] + 1
            for lv in range(int(np.max(level, initial=0)) + 1):
                rows = np.flatnonzero(level == lv)
                par = ds.parent[rows]
                like = np.where((par >= 0)[:, None], p[np.maximum(par, 0)], self.target[None, :])
                spread = np.where(is_cell[rows], 0.0, like)
                p[rows] += rest[rows, None] * self._share(spread, is_cell[rows])
        total = p.sum(axis=1, keepdims=True)
        return np.where(total > 0, p / np.where(total > 0, total, 1.0), self.target[None, :])

    def _share(self, spread: np.ndarray, is_cell: np.ndarray) -> np.ndarray:
        """Normalise how a rest is spread over the atoms outside the row's cells (the marginal
        when the density puts nothing there)."""
        total = spread.sum(axis=1, keepdims=True)
        alt = np.where(is_cell, 0.0, self.target[None, :])
        alt_total = alt.sum(axis=1, keepdims=True)
        alt = alt / np.where(alt_total > 0, alt_total, 1.0)
        return np.where(total > 1e-12, spread / np.where(total > 1e-12, total, 1.0), alt)

    def set_tilt(self, tilt: np.ndarray) -> None:
        self.tilt = np.asarray(tilt, dtype=np.float64)
        p = self.base * self.tilt[self.group][None, :]
        total = p.sum(axis=1, keepdims=True)
        p = np.where(total > 0, p / np.where(total > 0, total, 1.0), self.base)
        cdf = np.cumsum(p, axis=1)
        cdf[:, -1] = 1.0
        self._flat = (cdf + np.arange(cdf.shape[0])[:, None]).ravel()
        self._flat_rows: dict[int, np.ndarray] = {}

    def _allowed(self, tilt: np.ndarray, r: int) -> np.ndarray:
        """Cell probabilities of every distribution row for a data row whose parent is at
        interval row ``r``: the tilted leaf, restricted to the atoms that parent value allows.
        A leaf with none of them falls back on the parent's own table (the widths of its
        intervals: the encoder's conditional distribution)."""
        assert self.feasible is not None
        p = self.base * tilt[self.group][None, :] * self.feasible[r][None, :]
        total = p.sum(axis=1, keepdims=True)
        width = self.col.width[r]
        table = width / max(float(width.sum()), _TINY)
        return np.where(total > 0, p / np.where(total > 0, total, 1.0), table[None, :])

    def _row_flat(self, r: int) -> np.ndarray:
        if r not in self._flat_rows:
            p = self._allowed(self.tilt, r)
            cdf = np.cumsum(p, axis=1)
            # from its last allowed atom on, a row's cumulative share is 1: no draw lands on
            # an atom the parent does not allow
            last = p.shape[1] - 1 - np.argmax(p[:, ::-1] > 0, axis=1)
            cdf[np.arange(p.shape[1])[None, :] >= last[:, None]] = 1.0
            self._flat_rows[r] = (cdf + np.arange(cdf.shape[0])[:, None]).ravel()
        return self._flat_rows[r]

    def fit_tilt(self, leaf: np.ndarray, prow: np.ndarray | None = None) -> np.ndarray:
        """One factor per cell that makes the cell frequencies of the rows in ``leaf`` (model
        draws; ``prow``: their parent's interval rows, for a conditionally encoded child) equal
        to the column's marginal (iterative proportional fitting)."""
        want = self.col.target
        tilt = np.ones(want.size)
        if self.feasible is not None and prow is not None:
            n_rows = self.feasible.shape[0]
            share = np.bincount(prow * self.ds.n + leaf, minlength=n_rows * self.ds.n
                                ).reshape(n_rows, self.ds.n) / max(leaf.size, 1)
            used = np.flatnonzero(share.sum(axis=1) > 0)
        else:
            share = (np.bincount(leaf, minlength=self.ds.n) / max(leaf.size, 1))[None, :]
            used = np.zeros(1, dtype=np.int64)
        for _ in range(TILT_ITERATIONS):
            got = np.zeros(want.size)
            for r in used:
                if self.feasible is not None and prow is not None:
                    p = self._allowed(tilt, int(r))
                else:
                    p = self.base * tilt[self.group][None, :]
                    p /= np.maximum(p.sum(axis=1, keepdims=True), _TINY)
                got += np.bincount(self.group, weights=share[r] @ p, minlength=want.size)
            tilt *= np.where(got > 1e-12, want / np.maximum(got, 1e-12), 1.0)
            tilt = np.clip(tilt, 1.0 / MAX_TILT, MAX_TILT)
        self.drawn = got
        return tilt / max(float(np.max(tilt)), _TINY)

    # -- draws ----------------------------------------------------------------------------------
    def leaves(self, bins: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Distribution row of every row: one of the column's trees, uniformly."""
        n_trees = len(self.trees)
        if n_trees == 1:
            tree = self.trees[0]
            return tree[2][_route(tree, bins)]
        pick = np.minimum((v * n_trees).astype(np.int64), n_trees - 1)
        out = np.zeros(bins.shape[0], dtype=np.int64)
        for t, tree in enumerate(self.trees):
            rows = np.flatnonzero(pick == t)
            if rows.size:
                out[rows] = tree[2][_route(tree, bins, rows)]
        return out

    def cells(self, leaf: np.ndarray, v: np.ndarray, prow: np.ndarray | None = None
              ) -> np.ndarray:
        """The cell each row draws from its leaf at the uniform ``v``. For a conditionally
        encoded child (``prow``: the parent's interval row of every row) only among the atoms
        its parent's value allows."""
        k = self.n_cells
        at = leaf + np.minimum(v, 1.0 - 1e-12)
        if self.feasible is None or prow is None:
            idx = np.searchsorted(self._flat, at, side="right")
            return np.clip(idx - leaf * k, 0, k - 1)
        out = np.zeros(leaf.shape[0], dtype=np.int64)
        for r in np.unique(prow):
            rows = np.flatnonzero(prow == r)
            idx = np.searchsorted(self._row_flat(int(r)), at[rows], side="right")
            out[rows] = np.clip(idx - leaf[rows] * k, 0, k - 1)
        return out

    def base_value(self, st: _State, rows: np.ndarray, leaf: np.ndarray) -> np.ndarray:
        """What the residual of a continuous column is added to at ``rows``: the column's
        linear base plus the line of each row's leaf."""
        out = np.zeros(rows.size)
        if self.preds.size:
            out += st.score[np.ix_(rows, self.preds)] @ self.beta[self.preds]
        if self.lined:
            along = self.ds.line_col[leaf]
            on = along >= 0
            out[on] += self.ds.line_slope[leaf[on]] * st.score[rows[on], along[on]]
        return out

    def to_normal(self, raw: np.ndarray, w: np.ndarray) -> np.ndarray:
        """``raw`` through the grid. A draw beyond the grid's ends gets a score from N(0, 1)'s
        own tail out there, at the uniform ``w``: the grid cannot tell how the model's draws
        are distributed where only a dozen of the seeded rows fell, and the conditional model
        is not to be trusted there either (a leaf of a few rows with a wide block reaches far
        beyond the scores it was fitted on). The order among those draws is not kept."""
        grid, levels = self.grid, self.grid_levels
        out = np.interp(raw, grid, levels)
        beyond = float(special.ndtr(levels[0]))              # N(0, 1) mass beyond either end
        below, above = raw < grid[0], raw > grid[-1]
        if below.any():
            out[below] = special.ndtri(beyond * w[below])
        if above.any():
            out[above] = -special.ndtri(beyond * w[above])
        return np.clip(out, -Z_LIMIT, Z_LIMIT)


def _draw(rt: _Runtime, st: _State, v: np.ndarray, calibrate: bool = False) -> None:
    """Draw column ``rt.j`` for every row of ``st`` from the uniforms ``v`` (4 x rows). With
    ``calibrate`` the column's tilt and grid are first estimated from these very rows (those
    where the column is not missing: the others do not keep their draw)."""
    j, col = rt.j, rt.col
    n = st.z.shape[0]
    missing = st.atom[:, col.indicator] == 1 if col.indicator >= 0 else None
    kept = np.ones(n, dtype=bool) if missing is None else ~missing
    leaf = rt.leaves(st.bins, v[0])
    prow = col.table_rows(st.atom, st.missing)
    if calibrate:
        rt.set_tilt(_f32(_round_rel(rt.fit_tilt(leaf[kept], prow[kept]), STORE_BITS)))
    cell = rt.cells(leaf, v[1], prow)
    up = np.full(n, np.nan)
    if col.kind == KIND_CONTINUOUS:
        m = col.n_atoms
        atom = np.where(cell < m, cell, -1)
        z = np.empty(n)
        other = np.flatnonzero(cell < m)
        if other.size:
            z[other] = col.within(prow[other], cell[other], v[2][other])
        dense = cell == m
        copied = np.zeros(n, dtype=bool)
        for r in range(rt.ridges.n):                         # copies of an earlier column
            partner = int(rt.ridges.cols[r])
            rows = np.flatnonzero(cell == m + 1 + r)
            lo, hi = rt.ridges.interval(r, special.ndtr(st.score[rows, partner]))
            u = np.clip(lo + (hi - lo) * v[2][rows], U_EPS, 1.0 - U_EPS)
            # nothing to copy: the partner is missing, has a value the column never takes, or
            # has one of the column's atoms (such rows are in the atom's cell, and a copy on
            # top of them would be mass the tilt does not see). Such a row takes the density.
            gone = (st.missing[rows, partner] | rt.ridges.outside(lo, hi)
                    | (col.assign(u, prow[rows]) >= 0))
            dense[rows[gone]] = True
            rows, u = rows[~gone], u[~gone]
            z[rows] = special.ndtri(u)
            up[rows] = col.excise(u)
            copied[rows] = True
        cont = np.flatnonzero(dense)
        raw = _mix_draw(rt.ds, leaf[cont], v[2][cont]) + rt.base_value(st, cont, leaf[cont])
        if calibrate and int(kept[cont].sum()) >= MIN_GRID_ROWS:
            # the grid makes the whole continuous part N(0, 1) while the copies stay copies
            rt.grid = _quantile_grid(raw[kept[cont]], rt.grid_levels, special.ndtri(np.clip(
                up[copied & kept], 1e-12, 1.0 - 1e-12)))
        upc = np.clip(special.ndtr(rt.to_normal(raw, v[3][cont])), 1e-12, 1.0 - 1e-12)
        up[cont] = upc
        z[cont] = _ndtri(col.unexcise(upc))
    else:
        atom = cell
        z = col.within(prow, cell, v[2])
    if missing is not None and missing.any():                # the encoder's imputation: N(0, 1)
        z = np.where(missing, _ndtri(v[3]), z)
    st.put(j, col, z, atom, up, prow, missing)


def _quantile_grid(raw: np.ndarray, levels: np.ndarray, fixed: np.ndarray | None = None
                   ) -> np.ndarray:
    """The grid that sends ``raw`` (model draws) to N(0, 1): its quantiles at ``Phi(levels)``,
    strictly increasing float32. With ``fixed`` draws that are not mapped (copies of another
    column), ``raw`` is sent to what N(0, 1) leaves once they are taken out, so that the two
    together are N(0, 1): quantiles at ``(Phi - w F_fixed) / (1 - w)``."""
    x = np.sort(raw)
    prob = special.ndtr(levels)
    if fixed is not None and fixed.size:
        w = fixed.size / (fixed.size + raw.size)
        taken = np.searchsorted(np.sort(fixed), levels, side="right") / fixed.size
        prob = np.maximum.accumulate(np.clip((prob - w * taken) / (1.0 - w), 0.0, 1.0))
    pos = prob * (x.size - 1)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, x.size - 1)
    frac = pos - i0
    return _f32(_strictly_increasing_f32(x[i0] * (1.0 - frac) + x[i1] * frac))


# ---------------------------------------------------------------------------------------------
# Fitting one column
# ---------------------------------------------------------------------------------------------

def _group_classes(count: np.ndarray, nominal: bool) -> np.ndarray:
    """Class of every atom for the split criterion: the atoms themselves when few; otherwise
    the most frequent ones and the rest dealt by position over ``OTHER_CLASSES`` (nominal) or
    runs of adjacent atoms of about equal mass, atoms of at least a class's share on their own
    (ordinal)."""
    k = count.size
    if k <= MAX_CLASSES:
        return np.arange(k, dtype=np.int64)
    if nominal:
        out = MAX_CLASSES - 1 + np.arange(k, dtype=np.int64) % OTHER_CLASSES
        top = np.argsort(-count, kind="stable")[:MAX_CLASSES - 1]
        out[top] = np.arange(MAX_CLASSES - 1)
        return out
    share = count / max(float(count.sum()), 1.0)
    out = np.zeros(k, dtype=np.int64)
    full = 1.0 / MAX_CLASSES
    cls, acc = 0, 0.0
    for a in range(k):
        alone = share[a] >= full
        if a and (alone or acc >= full) and cls < MAX_CLASSES - 1:
            cls, acc = cls + 1, 0.0
        out[a] = cls
        acc = full if alone else acc + share[a]          # an atom on its own closes its class
    return out


def _entropy(e: np.ndarray) -> float:
    """Entropy (nats) of residuals at a resolution of ``ENTROPY_STEP``: how many nats it takes
    to say where a row is. A sharper residual, or one piled on a ridge, takes fewer."""
    _, count = np.unique(np.floor(e / ENTROPY_STEP).astype(np.int64), return_counts=True)
    p = count / max(int(count.sum()), 1)
    return float(-(p * np.log(p)).sum())


def _line_residual(zt: np.ndarray, scores: np.ndarray) -> np.ndarray | None:
    """Residual of ``zt`` from its trimmed line on the single most correlated score column:
    what is left of a column that mostly copies one other column (``None`` without one)."""
    sc, zc = scores - scores.mean(axis=0), zt - zt.mean()
    denom = np.sqrt((sc * sc).sum(axis=0) * float(zc @ zc))
    corr = np.where(denom > 0, np.abs(sc.T @ zc) / np.where(denom > 0, denom, 1.0), 0.0)
    if not corr.size or float(corr.max()) <= 0:
        return None
    s = scores[:, int(np.argmax(corr))]
    one = np.zeros(zt.size, dtype=np.int64)
    _, a, b, _ = _line_fit(one, 1, s, zt)
    a, b, _ = _trim_lines(one, 1, s, zt, a, b, 2)
    return zt - a[0] * s - b[0]


class _Fitted(NamedTuple):
    nodes: np.ndarray
    tree_offsets: np.ndarray
    dists: _Dists
    beta: np.ndarray
    ridges: _Ridges
    whole: bool = False         # the cells no model row got have been added (once)


def _fit_column(j: int, preds: list[int], st: _State, cols: list[_Column], n_values: np.ndarray,
                policy: DisclosurePolicySpec, rng: np.random.Generator, *, n_trees: int,
                leaf_min: int, cell_min: int, max_depth: int, max_leaves: int,
                subsample: float, prune: float, lines: bool, linear: bool,
                leaf_blocks: int, values: Mapping[int, np.ndarray],
                max_predictors: int = 0, work: list[float] | None = None,
                units: Any = None, cells: dict[int, np.ndarray] | None = None,
                lines_state: dict[int, list[dict[str, Any]]] | None = None) -> _Fitted:
    col = cols[j]
    n, d = st.z.shape
    beta = np.zeros(d)
    ridges = _no_ridges()
    rows = np.flatnonzero(~st.missing[:, j])
    atom = st.atom[:, j].astype(np.int64)
    u_min = _unit_min(units) if units is not None else 0
    if rows.size < leaf_min or (units is not None
                                and units.unit_count(rows) < u_min):
        # nothing may be stored about them
        nodes, offsets, ds = _stack([_stump()], [_root_dists(col.kind)])
        return _Fitted(nodes, offsets, ds, beta, ridges)
    cand: list[int] = []
    n_cells = col.n_atoms
    if col.kind == KIND_CONTINUOUS:
        free = np.flatnonzero((atom < 0) & ~st.missing[:, j])
        ridges = _find_ridges(j, preds, st, values, free, cell_min)
        copy = ridges.which(special.ndtr(st.z[free, j]), st.score[free], st.missing[free])
        # cells: the atoms, "continuous", then one per ridge
        atom[free] = np.where(copy >= 0, col.n_atoms + 1 + copy, col.n_atoms)
        n_cells = col.n_atoms + 1 + ridges.n
        cont = free[copy < 0]
        zt = special.ndtri(np.clip(st.up[cont, j], 1e-12, 1.0 - 1e-12))
        value = np.full(n, np.nan)
        value[cont] = zt
        grow = zt                                         # what the trees are grown on
        if preds and cont.size >= LINEAR_ROWS_PER_COEFFICIENT * len(preds):
            # the base: a linear one over all earlier columns, unless the column is better
            # described as following a single one (then its leaves get local lines instead)
            x = st.score[np.ix_(cont, np.asarray(preds, dtype=np.int64))]
            best = _entropy(zt) - BASE_GAIN
            single = _line_residual(zt, x) if lines else None
            if single is not None and _entropy(single) < best:
                best, grow = _entropy(single), single
            if linear:
                gram = x.T @ x + RIDGE * cont.size * np.eye(len(preds))
                coef = _f32(_coarsen(np.linalg.solve(gram, x.T @ zt), policy))
                e = zt - x @ coef
                if _entropy(e) < best:
                    grow, value[cont] = e, e
                    beta[preds] = coef
        if lines:
            # (with privacy units a leaf's line must have enough units behind the rows its
            # trimmed fit keeps, :func:`_local_lines`)
            cand = list(preds)
        # classes: the atoms, bins of the residual, the ridges
        cls = np.where(atom > col.n_atoms, atom + RESIDUAL_CLASSES - 1, atom)
        y, wy = np.zeros(n), np.zeros(n)
        if cont.size:
            cuts = np.quantile(grow, np.arange(1, RESIDUAL_CLASSES) / RESIDUAL_CLASSES)
            cls[cont] = col.n_atoms + np.searchsorted(cuts, grow, side="right")
            y[cont] = special.ndtri((stats.rankdata(grow) - 0.5) / grow.size)
            wy[cont] = 1.0
        target = _Target(cls, col.n_atoms + RESIDUAL_CLASSES + ridges.n, y, wy)
        leaf_min = max(leaf_min, int(leaf_blocks) * cell_min)
    else:
        value = st.z[:, j].copy()
        value[st.missing[:, j]] = np.nan
        groups = _group_classes(np.bincount(atom[rows], minlength=col.n_atoms),
                                col.kind == KIND_NOMINAL)
        cls = groups[np.maximum(atom, 0)]
        if col.kind == KIND_ORDINAL:
            s = st.score[:, j]
            sd = float(s[rows].std())
            y = (s - s[rows].mean()) / (sd if sd > 0 else 1.0)
            target = _Target(cls, int(groups.max()) + 1, y, np.ones(n))
        else:
            target = _Target(cls, int(groups.max()) + 1, None, None)
    if cells is not None:
        cells[j] = atom.copy()
    trees: list[_Tree] = []
    dists: list[_Dists] = []
    n_grow = int(round(subsample * rows.size))
    feats: list[int] | None = None
    row0 = 0
    for _ in range(n_trees):
        tree = _stump()
        perm = rng.permutation(rows.size)
        if preds and rows.size - n_grow >= 1 and n_grow >= 2 * leaf_min:
            grown, held = rows[np.sort(perm[:n_grow])], rows[np.sort(perm[n_grow:])]
            if feats is None:                             # the predictors the trees may use
                feats = _screen(st.bins, preds, n_values, rows, target, min_leaf=leaf_min,
                                keep=max_predictors)
                if work is not None and len(feats) < len(preds):     # a pass to choose them
                    work[2] += float(len(preds)) * max(int(SCREEN_LEVELS), 1) * SCREEN_PASS * (
                        min(rows.size, SCREEN_ROWS) + WORK_ROW_OVERHEAD)
            if work is not None:                          # predictor-rows offered to a tree
                work[1] += float(len(feats)) * (grown.size + WORK_ROW_OVERHEAD)
                work[3] += float(len(preds)) * (grown.size + WORK_ROW_OVERHEAD)
            labels = ([f for f in feats if cols[f].kind == KIND_NOMINAL]
                      if col.kind == KIND_CONTINUOUS else [])
            tree = _grow_groups(st.bins, feats, n_values, grown, target, groups=labels,
                                min_leaf=leaf_min, max_depth=max_depth, work=work)
            tree = _prune(tree, st.bins, grown, held, target, penalty=prune,
                          max_leaves=max_leaves)
            if units is not None:
                tree = _unit_collapse(tree, st.bins, rows, units, u_min)
        rec: list[dict[str, Any]] | None = [] if lines_state is not None else None
        fitted, ds = _fit_dists(tree, st.bins, rows, col.kind, n_cells, atom, value, policy,
                                cell_min, st.score, cand, units=units, u_min=u_min, lines=rec)
        if lines_state is not None and rec:
            lines_state.setdefault(j, []).extend(dict(r, leaf=r["leaf"] + row0) for r in rec)
        row0 += ds.n
        trees.append(fitted)
        dists.append(ds)
    nodes, offsets, merged = _stack(trees, dists)
    return _Fitted(nodes, offsets, merged, beta, ridges)


# ---------------------------------------------------------------------------------------------
# The joint model
# ---------------------------------------------------------------------------------------------

_DIST_FLOAT = ("rest", "line_slope", "cell_prob", "means", "sds")
_DIST_INT = ("parent", "line_col", "cell_atom")


@JOINTS.register()
class ChainCopula(JointModel):
    kind = "chain_copula"

    def __init__(self, columns: list[str], *, order: np.ndarray, col_kind: np.ndarray,
                 col_parent: np.ndarray, col_indicator: np.ndarray, atom_shape: np.ndarray,
                 atom_lower: np.ndarray, atom_upper: np.ndarray, nodes: np.ndarray,
                 tree_offsets: np.ndarray, col_trees: np.ndarray, col_dists: np.ndarray,
                 rest: np.ndarray, parent: np.ndarray, line_col: np.ndarray,
                 line_slope: np.ndarray, cell_offsets: np.ndarray, cell_atom: np.ndarray,
                 cell_prob: np.ndarray, mean_offsets: np.ndarray, means: np.ndarray,
                 sds: np.ndarray, beta: np.ndarray, tilt: np.ndarray, grid: np.ndarray,
                 ridge_offsets: np.ndarray, ridge_col: np.ndarray, ridge_lower: np.ndarray,
                 ridge_upper: np.ndarray, n_bins: int = DEFAULT_BINS, grid_z: float = GRID_Z,
                 info: dict[str, Any] | None = None) -> None:
        self.columns = list(columns)
        d = len(self.columns)
        self.n_bins = int(n_bins)
        self.grid_z = float(grid_z)
        self.info = dict(info or {})
        i64 = np.int64

        def ints(a: np.ndarray) -> np.ndarray:
            return np.asarray(a, dtype=i64).ravel()

        def floats(a: np.ndarray) -> np.ndarray:
            return _f32(np.asarray(a, dtype=np.float64).ravel())

        self.order = ints(order)
        self.col_kind = ints(col_kind)
        self.col_parent = ints(col_parent)
        self.col_indicator = ints(col_indicator)
        self.atom_shape = np.asarray(atom_shape, dtype=i64).reshape(-1, 2)
        self.atom_lower, self.atom_upper = floats(atom_lower), floats(atom_upper)
        self.nodes = np.asarray(nodes, dtype=i64).reshape(-1, 4)
        self.tree_offsets = ints(tree_offsets)
        self.col_trees, self.col_dists = ints(col_trees), ints(col_dists)
        self.dists = _Dists(rest=floats(rest), parent=ints(parent), line_col=ints(line_col),
                            line_slope=floats(line_slope), cell_offsets=ints(cell_offsets),
                            cell_atom=ints(cell_atom), cell_prob=floats(cell_prob),
                            mean_offsets=ints(mean_offsets), means=floats(means),
                            sds=floats(sds))
        self.beta = _f32(np.asarray(beta, dtype=np.float64).reshape(d, d))
        self.ridge_offsets, self.ridge_col = ints(ridge_offsets), ints(ridge_col)
        n_ridges = max(int(self.ridge_col.size), 1)
        self.ridge_lower = _f32(np.asarray(ridge_lower, dtype=np.float64).reshape(n_ridges, -1)
                                )[:self.ridge_col.size]
        self.ridge_upper = _f32(np.asarray(ridge_upper, dtype=np.float64).reshape(n_ridges, -1)
                                )[:self.ridge_col.size]
        self.tilt = floats(tilt)
        self.grid = _f32(np.asarray(grid, dtype=np.float64).reshape(d, GRID_POINTS))
        self.grid_levels = np.linspace(-self.grid_z, self.grid_z, GRID_POINTS)
        self._validate()
        sizes = self.atom_shape[:, 0] * self.atom_shape[:, 1]
        self._atom_off = np.concatenate([[0], np.cumsum(sizes)]).astype(i64)
        self._cols = [self._column(j) for j in range(d)]
        self._tilt_off = np.concatenate([[0], np.cumsum([c.n_cells for c in self._cols])]
                                        ).astype(i64)
        if self.tilt.size != self._tilt_off[-1] or np.any(self.tilt <= 0) or not np.all(
                np.isfinite(self.tilt)):
            raise ValueError("chain tilt factors must be positive, one per cell")
        self._check_trees()
        self._runtime = [self._column_runtime(j) for j in range(d)]

    # -- structure ----------------------------------------------------------------------------
    def _column(self, j: int) -> _Column:
        shape = (int(self.atom_shape[j, 0]), int(self.atom_shape[j, 1]))
        a, b = self._atom_off[j], self._atom_off[j + 1]
        return _Column(int(self.col_kind[j]), self.atom_lower[a:b].reshape(shape),
                       self.atom_upper[a:b].reshape(shape), int(self.col_parent[j]),
                       int(self.col_indicator[j]), self._bins_of(j))

    def _bins_of(self, j: int) -> int:
        """Bins of column ``j`` as a predictor: ``n_bins``, or its own count from
        ``params["column_bins"]`` (the place of a coordinate pair, ADR-0017)."""
        own = self.info.get("column_bins") or {}
        return int(own.get(self.columns[j], self.n_bins)) if isinstance(own, dict) \
            else self.n_bins

    def _column_dists(self, j: int) -> _Dists:
        a, b = int(self.col_dists[j]), int(self.col_dists[j + 1])
        ds = self.dists
        c0, c1 = int(ds.cell_offsets[a]), int(ds.cell_offsets[b])
        m0, m1 = int(ds.mean_offsets[a]), int(ds.mean_offsets[b])
        return _Dists(rest=ds.rest[a:b],
                      parent=np.where(ds.parent[a:b] >= 0, ds.parent[a:b] - a, -1),
                      line_col=ds.line_col[a:b], line_slope=ds.line_slope[a:b],
                      cell_offsets=ds.cell_offsets[a:b + 1] - c0, cell_atom=ds.cell_atom[c0:c1],
                      cell_prob=ds.cell_prob[c0:c1], mean_offsets=ds.mean_offsets[a:b + 1] - m0,
                      means=ds.means[m0:m1], sds=ds.sds[m0:m1])

    def _column_ridges(self, j: int) -> _Ridges:
        a, b = int(self.ridge_offsets[j]), int(self.ridge_offsets[j + 1])
        return _Ridges(self.ridge_col[a:b], _edge_u(self.ridge_lower[a:b]),
                       _edge_u(self.ridge_upper[a:b]))

    def _column_runtime(self, j: int) -> _Runtime:
        t0, t1 = int(self.col_trees[j]), int(self.col_trees[j + 1])
        n0 = int(self.tree_offsets[t0])
        nodes = self.nodes[n0:int(self.tree_offsets[t1])].copy()
        leaf = nodes[:, 0] < 0
        nodes[leaf, 2] -= int(self.col_dists[j])
        return _Runtime(j, self._cols[j], nodes, self.tree_offsets[t0:t1 + 1] - n0,
                        self._column_dists(j), self.beta[j],
                        self.tilt[self._tilt_off[j]:self._tilt_off[j + 1]], self.grid[j],
                        self.grid_levels, self._column_ridges(j))

    def _validate(self) -> None:
        d = len(self.columns)
        ds = self.dists
        n_rows = ds.n
        if sorted(self.order.tolist()) != list(range(d)):
            raise ValueError("chain order must be a permutation of the columns")
        for name, arr in (("kind", self.col_kind), ("parent", self.col_parent),
                          ("indicator", self.col_indicator)):
            if arr.size != d:
                raise ValueError(f"chain column {name} array does not match the columns")
            if name != "kind" and np.any((arr < -1) | (arr >= d)):
                raise ValueError(f"chain {name} refers to an unknown column")
        if np.any((self.col_kind < 0) | (self.col_kind > 2)):
            raise ValueError("unknown chain column kind")
        rank = np.empty(d, dtype=np.int64)
        rank[self.order] = np.arange(d)
        for before in (self.col_parent, self.col_indicator):
            has = before >= 0
            if np.any(rank[before[has]] >= rank[np.flatnonzero(has)]):
                raise ValueError("a chain column must follow its parent and its indicator")
        self._rank = rank
        if not 2 <= self.n_bins <= MAX_BINS:
            raise ValueError(f"chain supports 2 to {MAX_BINS} bins")
        own = self.info.get("column_bins", {})
        if not isinstance(own, dict) or any(
                c not in self.columns or not isinstance(v, int) or isinstance(v, bool)
                or not 2 <= v <= MAX_BINS for c, v in own.items()):
            raise ValueError(f"chain column_bins must map columns to 2 to {MAX_BINS} bins")
        shape = self.atom_shape
        if shape.shape[0] != d or np.any(shape[:, 0] < 1) or np.any(shape[:, 1] < 0) \
                or self.atom_lower.size != int((shape[:, 0] * shape[:, 1]).sum()) \
                or self.atom_upper.size != self.atom_lower.size:
            raise ValueError("chain atom tables do not match their shapes")
        if not (np.all(np.isfinite(self.atom_lower)) and np.all(np.isfinite(self.atom_upper))
                and np.all(self.atom_upper >= self.atom_lower)):
            raise ValueError("chain atom intervals must be finite and ordered")
        atomic = self.col_kind != KIND_CONTINUOUS
        if np.any(shape[atomic, 1] < 1) or np.any(shape[atomic, 1] > MAX_ATOMS) or np.any(
                shape[~atomic, 1] > MAX_MAJOR) or np.any(shape[~atomic, 0] != 1):
            raise ValueError("chain atom count outside the supported range")
        has = self.col_parent >= 0
        if np.any(~atomic[has]) or np.any(~atomic[self.col_parent[has]]) or np.any(
                shape[has, 0] != shape[self.col_parent[has], 1] + 1) or np.any(
                shape[~has, 0] != 1):
            raise ValueError("chain conditional intervals do not match the parent's atoms")
        has = self.col_indicator >= 0
        if np.any(shape[self.col_indicator[has], 1] != 2) or np.any(
                ~atomic[self.col_indicator[has]]):
            raise ValueError("a chain missingness indicator must have two atoms")
        for name, off, size in (("tree", self.col_trees, self.tree_offsets.size - 1),
                                ("distribution", self.col_dists, n_rows)):
            if off.size != d + 1 or off[0] != 0 or off[-1] != size or np.any(np.diff(off) < 1):
                raise ValueError(f"invalid chain {name} offsets")
        toff = self.tree_offsets
        if toff.size < 1 or toff[0] != 0 or toff[-1] != len(self.nodes) or np.any(
                np.diff(toff) < 1):
            raise ValueError("invalid chain tree offsets")
        for name, off, size in (("cell", ds.cell_offsets, ds.cell_atom.size),
                                ("mean", ds.mean_offsets, ds.means.size)):
            if off.size != n_rows + 1 or off[0] != 0 or off[-1] != size or np.any(
                    np.diff(off) < 0):
                raise ValueError(f"invalid chain {name} offsets")
        if not (ds.parent.size == ds.line_col.size == ds.line_slope.size == n_rows) \
                or ds.cell_prob.size != ds.cell_atom.size or ds.sds.size != ds.means.size:
            raise ValueError("chain distribution arrays do not match")
        if not all(np.all(np.isfinite(a)) for a in (ds.rest, ds.cell_prob, ds.means, ds.sds,
                                                    ds.line_slope, self.beta, self.grid)):
            raise ValueError("chain arrays must be finite")
        if np.any(ds.rest < 0) or np.any(ds.rest > 1.0 + 1e-6) or np.any(ds.cell_prob <= 0) \
                or np.any(ds.cell_prob > 1.0 + 1e-6) or np.any(ds.sds <= 0):
            raise ValueError("chain shares must lie in (0, 1] and scales be positive")
        if np.any(np.diff(ds.mean_offsets) > MAX_BLOCKS):
            raise ValueError("chain distribution has too many blocks")
        if np.any(self.beta[rank[:, None] <= rank[None, :]] != 0) or np.any(
                self.beta[atomic] != 0):
            raise ValueError("a continuous chain column is regressed on earlier columns only")
        roff, rcol = self.ridge_offsets, self.ridge_col
        if roff.size != d + 1 or roff[0] != 0 or roff[-1] != rcol.size or np.any(
                np.diff(roff) < 0) or np.any(np.diff(roff) > MAX_RIDGES) or np.any(
                np.diff(roff)[atomic] > 0):
            raise ValueError("invalid chain ridge offsets")
        owner = np.repeat(np.arange(d), np.diff(roff))
        if np.any((rcol < 0) | (rcol >= d)) or np.any(rank[rcol] >= rank[owner]):
            raise ValueError("a chain ridge copies an earlier column")
        if self.ridge_lower.shape != self.ridge_upper.shape or (rcol.size and (
                self.ridge_lower.shape[1] < MIN_VALUE_LEVELS
                or not np.all(np.isfinite(self.ridge_lower))
                or not np.all(np.isfinite(self.ridge_upper))
                or np.any(self.ridge_upper < self.ridge_lower))):
            raise ValueError("chain ridge intervals must be finite and ordered")
        if self.grid.shape != (d, GRID_POINTS) or (d and not np.all(
                np.diff(self.grid, axis=1) > 0)):
            raise ValueError(f"chain grid must be strictly increasing with {GRID_POINTS} points "
                             f"per column")

    def _check_trees(self) -> None:
        ds = self.dists
        d = len(self.columns)
        n_values = np.array([c.n_values for c in self._cols], dtype=np.int64)
        seen = np.zeros(ds.n, dtype=np.int64)
        for j in range(d):
            col = self._cols[j]
            a, b = int(self.col_dists[j]), int(self.col_dists[j + 1])
            cells = ds.cell_atom[int(ds.cell_offsets[a]):int(ds.cell_offsets[b])]
            n_ridges = int(self.ridge_offsets[j + 1] - self.ridge_offsets[j])
            if np.any((cells < 0) | (cells >= col.n_cells + n_ridges)):
                raise ValueError("chain cell refers to an unknown atom")
            par = ds.parent[a:b]
            if np.any((par >= 0) & ((par < a) | (par >= a + np.arange(b - a)))):
                raise ValueError("a chain distribution's parent row must precede it")
            blocks = np.diff(ds.mean_offsets[a:b + 1])
            if col.kind == KIND_NOMINAL:
                if np.any(blocks != 0):
                    raise ValueError("a nominal chain column stores no densities")
            elif col.kind == KIND_ORDINAL and (
                    np.any(par >= 0) or np.any((blocks == 0) & (ds.rest[a:b] > 0))):
                raise ValueError("an ordinal chain rest needs a density of its own")
            along = ds.line_col[a:b]
            lined = along >= 0
            if np.any(along < -1) or np.any(along >= d) or (
                    lined.any() and (col.kind != KIND_CONTINUOUS or np.any(
                        self._rank[along[lined]] >= self._rank[j]))):
                raise ValueError("a chain line runs along an earlier column of a continuous "
                                 "column's leaf")
            for t in range(int(self.col_trees[j]), int(self.col_trees[j + 1])):
                nd = self.nodes[self.tree_offsets[t]:self.tree_offsets[t + 1]]
                f, thr, lft, rgt = nd[:, 0], nd[:, 1], nd[:, 2], nd[:, 3]
                m = f.size
                inner = f >= 0
                ids = np.arange(m)
                if np.any(f >= d) or np.any(f < -1):
                    raise ValueError("chain split refers to an unknown column")
                fi = f[inner]
                if np.any(self._rank[fi] >= self._rank[j]):
                    raise ValueError("a chain tree may only split on earlier columns")
                if np.any((thr[inner] < 0) | (thr[inner] >= n_values[fi] - 1)):
                    raise ValueError("chain split threshold outside the bins")
                if np.any(inner & ((lft <= ids) | (rgt <= ids) | (lft >= m) | (rgt >= m))):
                    raise ValueError("chain children must follow their parent within the tree")
                kids = np.concatenate([lft[inner], rgt[inner]])
                if kids.size != np.unique(kids).size or kids.size != m - 1:
                    raise ValueError("chain tree is not a binary tree")
                rows = lft[~inner]
                if np.any((rows < a) | (rows >= b)):
                    raise ValueError("chain leaf refers to a distribution of another column")
                if col.kind == KIND_CONTINUOUS and np.any(blocks[rows - a] == 0):
                    raise ValueError("a continuous chain leaf needs a density")
                np.add.at(seen, rows, 1)
        if np.any(seen > 1):
            raise ValueError("every chain distribution belongs to at most one leaf")

    @property
    def n_trees(self) -> int:
        return int(self.tree_offsets.size - 1)

    @property
    def n_leaves(self) -> int:
        return int(np.sum(self.nodes[:, 0] < 0))

    @property
    def n_parameters(self) -> int:
        ds = self.dists
        n_inner = int(np.sum(self.nodes[:, 0] >= 0))
        return int(2 * n_inner + ds.n + 2 * ds.cell_atom.size + 2 * ds.means.size
                   + 2 * int(np.sum(ds.line_col >= 0)) + np.count_nonzero(self.beta)
                   + self.tilt.size + self.grid.size + self.ridge_col.size)

    def split_counts(self) -> dict[str, int]:
        """Number of splits on each latent column, by column name."""
        f = self.nodes[:, 0]
        counts = np.bincount(f[f >= 0], minlength=len(self.columns))
        return {c: int(k) for c, k in zip(self.columns, counts)}

    def leaf_rows(self, z: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """For every column, the distribution rows the latent scores ``z`` fall into (one array
        per tree, ``-1`` where the column is missing) and the cell of every score (an atom;
        for a continuous column the atoms, then "continuous", then its ridges; ``-1`` where
        missing): what a leaf was fitted on, for audits of the leaf and cell minimums."""
        z = _check_z(z, self.columns)
        st = _encode(z, self._cols, [int(j) for j in self.order])
        u = special.ndtr(st.z)
        out = []
        for j in range(len(self.columns)):
            rt = self._runtime[j]
            leaves = np.stack([tree[2][_route(tree, st.bins)] for tree in rt.trees])
            leaves = np.where(st.missing[:, j][None, :], -1, leaves)
            cell = st.atom[:, j].astype(np.int64)
            if rt.col.kind == KIND_CONTINUOUS:
                copy = rt.ridges.which(u[:, j], st.z, st.missing)
                cell = np.where(cell >= 0, cell, rt.col.n_atoms + 1 + copy)
            out.append((leaves, np.where(st.missing[:, j], -1, cell)))
        return out

    # -- fitting ------------------------------------------------------------------------------
    @classmethod
    def fit(cls, z: np.ndarray, columns: list[str], *, policy: DisclosurePolicySpec,
            rng: np.random.Generator | None = None, atoms: Mapping[str, Any] | None = None,
            n_trees: int = DEFAULT_TREES, n_bins: int = DEFAULT_BINS,
            max_depth: int = DEFAULT_MAX_DEPTH, max_leaves: int = DEFAULT_MAX_LEAVES,
            min_samples_leaf: int | None = None, subsample: float = DEFAULT_SUBSAMPLE,
            prune: float = DEFAULT_PRUNE, lines: bool = True, linear: bool = True,
            leaf_blocks: int = CONTINUOUS_LEAF_BLOCKS,
            values: Mapping[str, Any] | None = None,
            order: Sequence[str] | None = None, first: Sequence[str] = (),
            conditioning: Sequence[str] = (),
            column_bins: Mapping[str, int] | None = None,
            max_rows: int = MAX_FIT_ROWS, max_predictors: int | None = None,
            work_budget: float | None = DEFAULT_WORK_BUDGET,
            support: Any = None, keep_state: bool = False, **kwargs: Any) -> ChainCopula:
        """Fit the chain to latent normal scores (see the module doc).

        ``atoms`` maps latent column names to their tied-value intervals
        (``MixedEncoder.latent_atoms``); columns absent from it, and every column without it,
        are continuous. ``values`` maps numeric latent column names to their quantile functions
        at evenly spaced latent levels (``MixedEncoder.latent_values``); with them, rows of a
        continuous column that copy an earlier column are modelled as copies.
        ``min_samples_leaf`` may only raise the policy's leaf minimum
        ``max(min_category_support, rare_cell_min, 5)``; a continuous column's leaves hold
        ``leaf_blocks`` times the cell minimum. ``prune`` is the log-likelihood a split must
        gain on the held-out rows (negative keeps more splits). ``lines=False`` and
        ``linear=False`` take the local lines and the linear base away from the continuous
        columns. ``order`` overrides the generation order (column names; prerequisites are
        still honoured). ``first`` names columns that the heuristic order puts before all
        others (the place of a coordinate pair, ADR-0017); names that are not columns are
        ignored. ``column_bins`` gives single columns another number of bins as a predictor
        than ``n_bins`` (the place of a coordinate pair is seen through about one bin per
        cell, ADR-0017); it is stored in ``params["column_bins"]``.

        ``conditioning`` names columns that are given at generation, never drawn
        (:meth:`sample_given`; the inputs of a panel fill, ADR-0030): they lead the order,
        before ``first``, with their indicators and parents, which must be named too (a
        ``ValueError`` otherwise), and ``order`` must not be given with them. Their trees are
        stored as stumps (the marginal), so nothing about how they depend on each other is
        stored. Their trees are still grown during the fit, for the seeded draws that fit
        the tilt and the grid of the columns after them, so those columns are calibrated on
        model draws of the prefix as in a fit with ``first``, and are stored exactly as such
        a fit stores them. The prefix is recorded in ``params["conditioning"]``.

        ``work_budget`` keeps the fit of a wide or tall table from taking long by surprise.
        The fit counts the passes its tree growing makes. Before each column it works out,
        from the levels its trees have taken so far, what the columns still to come would
        cost; when that exceeds what is left of the budget, their trees split only on the
        earlier columns whose best single split gains most (:func:`_screen`), as many as fit
        and at least ``MIN_PREDICTORS`` (the linear base, the local lines and the copies
        still see every earlier column). Only when even that could not fit are fewer rows
        used (:func:`plan_work`). ``work_budget=None`` fits in full. ``max_predictors`` sets
        the number of predictors per column yourself (0: no limit) and ``max_rows`` the most
        rows the chain is fitted on; with ``max_predictors`` given the budget is not
        applied. What was done is in the spec (``params``: ``work_budget``, ``tree_work``
        and ``screen_work`` (the passes made growing trees and choosing predictors),
        ``unlimited_work`` (what the fit would have taken in full, at the levels its trees
        took), ``max_predictors`` (the fewest any column got; 0: none was limited),
        ``limited_columns``, ``fit_rows``, ``source_rows``). Other
        keywords (the Gaussian copula's ``attenuation`` / ``hermite``)
        are accepted and ignored.
        """
        z = _check_z(z, columns)
        columns = list(columns)
        rng = rng if rng is not None else np.random.default_rng(0)
        n_trees, n_bins, max_depth = int(n_trees), int(n_bins), int(max_depth)
        if n_trees < 1 or not 2 <= n_bins <= MAX_BINS or max_depth < 0 or int(max_leaves) < 1:
            raise ValueError(f"chain needs n_trees >= 1, 2 <= n_bins <= {MAX_BINS}, "
                             f"max_depth >= 0 and max_leaves >= 1")
        if not 0.0 < float(subsample) < 1.0:
            raise ValueError("subsample must lie strictly between 0 and 1")
        if (max_predictors is not None and int(max_predictors) < 0) or int(max_rows) < 1 \
                or (work_budget is not None and float(work_budget) < 0):
            raise ValueError("chain needs max_predictors >= 0, max_rows >= 1 and "
                             "work_budget >= 0")
        n, d = z.shape
        source_rows = int(n)
        budget = float(work_budget or 0.0) if max_predictors is None else 0.0
        if max_predictors is None:
            fixed_k = 0
            max_rows = int(plan_work(n, d, budget, max_rows=int(max_rows),
                                     subsample=float(subsample), n_trees=n_trees)["fit_rows"])
        else:
            fixed_k = int(max_predictors) if int(max_predictors) < d - 1 else 0
        cell_min = max(leaf_min_for(policy), int(policy.rare_cell_min))
        leaf_min = max(cell_min, int(min_samples_leaf or 0))
        units = support if support is not None and support.counts_units else None
        picked = None
        if n > max_rows:
            picked = np.sort(rng.choice(n, int(max_rows), replace=False))
            z = z[picked]
            n = z.shape[0]
            units = units.take(picked) if units is not None else None
        kind, parent, indicator, lower, upper = _layout(columns, atoms)
        own_bins = {str(c): int(v) for c, v in (column_bins or {}).items() if c in columns}
        if any(not 2 <= v <= MAX_BINS for v in own_bins.values()):
            raise ValueError(f"column_bins must lie between 2 and {MAX_BINS}")
        cols = [_Column(int(kind[j]), lower[j], upper[j], int(parent[j]), int(indicator[j]),
                        own_bins.get(columns[j], n_bins)) for j in range(d)]
        info: dict[str, Any] = {"n_trees": n_trees, "max_depth": max_depth,
                                "max_leaves": int(max_leaves), "leaf_min": leaf_min,
                                "cell_min": cell_min, "subsample": float(subsample),
                                "prune": float(prune), "lines": bool(lines),
                                "linear": bool(linear), "leaf_blocks": int(leaf_blocks),
                                "fit_rows": int(n), "source_rows": source_rows,
                                "work_budget": budget}
        if units is not None:
            info["unit_min"] = _unit_min(units)
        # indicators and parents first, so that every row can be put in model coordinates
        st = _encode(z, cols, _topological(cols))
        lead = [columns.index(c) for c in first if c in columns]
        given = _given_columns(columns, conditioning, order)
        chain = _named_order(columns, order, cols) if order is not None else chain_order(
            cols, st.score, [*given, *(j for j in lead if j not in given)])
        if given:
            _check_given(columns, chain, given)
            info["conditioning"] = [columns[j] for j in chain[:len(given)]]
        if lead:
            info["first"] = [columns[j] for j in lead]
        if own_bins:
            info["column_bins"] = own_bins
        n_values = np.array([c.n_values for c in cols], dtype=np.int64)
        tables = _value_tables(columns, values)
        levels = np.linspace(-GRID_Z, GRID_Z, GRID_POINTS)
        cal = _State(GRID_SAMPLE, d)
        fitted: list[_Fitted | None] = [None] * d
        tilts: list[np.ndarray] = [np.ones(0)] * d
        grid = np.tile(_f32(levels), (d, 1))
        # the work budget: [passes made growing trees, predictor-rows offered to them, passes
        # made choosing predictors, predictor-rows a fit in full would have offered]. The
        # ratio of the first two is the levels a tree of this fit searches, and prices the
        # columns still to come, each on the rows it has
        work = [0.0, 0.0, 0.0, 0.0]
        prior = MIN_PREDICTORS * (float(subsample) * n + WORK_ROW_OVERHEAD)
        present = (~st.missing).sum(axis=0)[np.asarray(chain, dtype=np.int64)]
        grown_rows = np.round(float(subsample) * present)
        col_rows = np.where((present - grown_rows >= 1) & (grown_rows >= 2 * leaf_min),
                            present, 0)
        limits: list[int] = []
        cells: dict[int, np.ndarray] = {}
        lines_state: dict[int, list[dict[str, Any]]] = {}
        for step, j in enumerate(chain):
            k = fixed_k
            if budget:
                took = (work[0] + WORK_LEVELS * prior) / (work[1] + prior)
                k = affordable_predictors(budget - work[0] - work[2], col_rows, d, step,
                                          levels=took, subsample=float(subsample),
                                          n_trees=n_trees)
            if k and step > k:
                limits.append(k)
            fit = _fit_column(j, chain[:step], st, cols, n_values, policy, rng,
                              n_trees=n_trees, leaf_min=leaf_min, cell_min=cell_min,
                              max_depth=max_depth, max_leaves=int(max_leaves),
                              subsample=float(subsample), prune=float(prune), lines=lines,
                              linear=linear, leaf_blocks=int(leaf_blocks), values=tables,
                              max_predictors=k, work=work, units=units,
                              cells=cells if keep_state else None,
                              lines_state=lines_state if keep_state else None)
            v = rng.random((4, GRID_SAMPLE))
            while True:
                rt = _Runtime(j, cols[j], fit.nodes, fit.tree_offsets, fit.dists, fit.beta,
                              np.ones(cols[j].n_cells), grid[j], levels, fit.ridges)
                _draw(rt, cal, v, calibrate=True)
                want = cols[j].target
                undrawn = np.flatnonzero((rt.drawn < UNDRAWN * want) & (
                    want * present[step] * source_rows / n >= cell_min - 0.5))
                if count_minimum(policy) <= 1 or cols[j].kind == KIND_CONTINUOUS or fit.whole \
                        or not undrawn.size:
                    break
                # a label stored in the marginal that the model's own rows (almost) never get,
                # because none reaches its leaves: every leaf gets it at its marginal share
                fit = fit._replace(whole=True, dists=_add_cells(
                    fit.dists, undrawn, _f32(_round_rel(want[undrawn], STORE_BITS))))
            fitted[j], tilts[j], grid[j] = fit, _f32(rt.tilt), rt.grid
        for j in given:             # given at generation: grown for the draws above, kept as stumps
            fitted[j], tilts[j], grid[j] = _given_stump(cols[j], d), _f32(
                np.ones(cols[j].n_cells)), _f32(levels)
        took = work[0] / work[1] if work[1] > 0 else WORK_LEVELS
        info.update({
            "tree_work": float(work[0]), "screen_work": float(work[2]),
            "unlimited_work": float(work[0] if not limits else took * work[3]),
            "max_predictors": int(min(limits)) if limits else 0,
            "limited_columns": len(limits)})
        model = cls._assemble(columns, chain, cols, lower, upper, fitted, tilts, grid, n_bins,
                              info)
        if keep_state:
            # (for the support audit only, never stored: the binned predictors, the missing
            # cells and every column's cells the trees were fitted on, the rows used, and
            # every leaf line considered: its distribution row, the rows its trimmed fit kept)
            given_set = set(given)
            vars(model)["fit_state"] = {
                "bins": st.bins, "missing": st.missing, "cells": cells, "rows": picked,
                "lines": None if units is None else [
                    dict(r, column=columns[j], row=int(model.col_dists[j]) + r["leaf"])
                    for j in sorted(lines_state) if j not in given_set
                    for r in lines_state[j]]}
        return model

    @classmethod
    def _assemble(cls, columns: list[str], chain: list[int], cols: list[_Column],
                  lower: list[np.ndarray], upper: list[np.ndarray],
                  fitted: list[_Fitted | None], tilts: list[np.ndarray], grid: np.ndarray,
                  n_bins: int, info: dict[str, Any]) -> ChainCopula:
        d = len(columns)
        nodes, tree_sizes, col_trees, col_dists = [], [], [0], [0]
        parts: list[_Dists] = []
        row0 = cell0 = mean0 = 0
        for j in range(d):
            fit = fitted[j]
            assert fit is not None
            nd = fit.nodes.copy()
            leaf = nd[:, 0] < 0
            nd[leaf, 2] += row0
            nodes.append(nd)
            tree_sizes.extend(np.diff(fit.tree_offsets).tolist())
            ds = fit.dists
            parts.append(ds._replace(parent=np.where(ds.parent >= 0, ds.parent + row0, -1),
                                     cell_offsets=ds.cell_offsets[:-1] + cell0,
                                     mean_offsets=ds.mean_offsets[:-1] + mean0))
            row0 += ds.n
            cell0 += int(ds.cell_offsets[-1])
            mean0 += int(ds.mean_offsets[-1])
            col_trees.append(len(tree_sizes))
            col_dists.append(row0)
        merged = {f: (np.concatenate([getattr(p, f) for p in parts]) if parts else np.zeros(0))
                  for f in _Dists._fields}
        merged["cell_offsets"] = np.append(merged["cell_offsets"], cell0)
        merged["mean_offsets"] = np.append(merged["mean_offsets"], mean0)
        flat = [np.zeros(0)]
        ridges = [f.ridges for f in fitted if f is not None and f.ridges.n]
        ridge_off = np.concatenate([[0], np.cumsum([f.ridges.n if f is not None else 0
                                                    for f in fitted])]).astype(np.int64)
        return cls(
            columns, order=np.array(chain, dtype=np.int64),
            col_kind=np.array([c.kind for c in cols], dtype=np.int64),
            col_parent=np.array([c.parent for c in cols], dtype=np.int64),
            col_indicator=np.array([c.indicator for c in cols], dtype=np.int64),
            atom_shape=np.array([lo.shape for lo in lower], dtype=np.int64).reshape(d, 2),
            atom_lower=np.concatenate(flat + [a.ravel() for a in lower]),
            atom_upper=np.concatenate(flat + [a.ravel() for a in upper]),
            nodes=np.vstack(nodes) if nodes else np.zeros((0, 4), dtype=np.int64),
            tree_offsets=np.concatenate([[0], np.cumsum(tree_sizes)]).astype(np.int64),
            col_trees=np.array(col_trees, dtype=np.int64),
            col_dists=np.array(col_dists, dtype=np.int64),
            beta=np.vstack([f.beta for f in fitted]) if d else np.zeros((0, 0)),  # type: ignore[union-attr]
            tilt=np.concatenate(flat + tilts), grid=grid, n_bins=n_bins,
            ridge_offsets=ridge_off,
            ridge_col=np.concatenate([np.zeros(0, dtype=np.int64)] + [r.cols for r in ridges]),
            ridge_lower=_edge_z(np.vstack([r.lower for r in ridges])) if ridges else np.zeros(0),
            ridge_upper=_edge_z(np.vstack([r.upper for r in ridges])) if ridges else np.zeros(0),
            info={**info, "order": [columns[j] for j in chain],
                  "n_leaves": int(sum(int(np.sum(nd[:, 0] < 0)) for nd in nodes))},
            **merged)  # type: ignore[arg-type]

    # -- sampling -----------------------------------------------------------------------------
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        d = len(self.columns)
        n = int(n)
        if not d or not n:
            return np.zeros((n, d))
        st = _State(n, d)
        for j in self.order:
            _draw(self._runtime[j], st, rng.random((4, n)))
        return st.z

    def prefix_of(self, names: Sequence[str]) -> int:
        """How many leading columns of the chain order the latent columns ``names`` are.

        ``names`` must be columns of the chain, each named once, and exactly the first
        ``len(names)`` columns of ``order``, in any order; raises ``ValueError`` otherwise
        (an unknown name, a column placed after one outside ``names``, or a missingness
        indicator or conditional parent of a named column left out: those come before the
        column in the order)."""
        names = [str(c) for c in names]
        index = {c: j for j, c in enumerate(self.columns)}
        unknown = [c for c in names if c not in index]
        if unknown:
            raise ValueError(f"not latent columns of the chain: {unknown}")
        if len(set(names)) != len(names):
            raise ValueError(f"a column is named more than once: {names}")
        k = len(names)
        head = [self.columns[int(j)] for j in self.order[:k]]
        if set(head) != set(names):
            raise ValueError(f"{sorted(names)} are not the first {k} columns of the chain order "
                             f"(those are {head})")
        return k

    def sample_given(self, prefix: Sequence[str], z_prefix: np.ndarray,
                     rng: np.random.Generator) -> np.ndarray:
        """Latent rows whose columns ``prefix`` are ``z_prefix`` (rows x ``len(prefix)``,
        columns in the order of ``prefix``) and whose other columns are drawn from the chain
        given them; all columns, in :attr:`columns` order.

        ``prefix`` must be exactly the first ``len(prefix)`` columns of :attr:`order`, in any
        order (:meth:`prefix_of`; raises otherwise). The prefix enters the sampling state as a
        training row enters the fit (its atom, predictor bin, de-jittered score, missingness
        from its indicator, the interval row of its parent), and the columns after it are
        drawn as :meth:`sample` draws them, with four uniforms per column and row from
        ``rng``, in order. Nothing is fitted or stored: with the prefix of rows ``sample``
        drew and ``rng`` advanced by the uniforms ``sample`` used for the prefix columns
        (``len(prefix)`` draws of ``rng.random((4, n))``), the rows are ``sample``'s, bit for
        bit. The tilt and the grid of every column were fitted on unconditional draws and are
        used unchanged."""
        prefix = [str(c) for c in prefix]
        k = self.prefix_of(prefix)
        z_prefix = np.asarray(z_prefix, dtype=np.float64)
        if z_prefix.ndim != 2 or z_prefix.shape[1] != k:
            raise ValueError(f"expected latent prefix rows of shape (n, {k}), got "
                             f"{z_prefix.shape}")
        if not np.all(np.isfinite(z_prefix)):
            raise ValueError("latent prefix scores must be finite")
        n, d = z_prefix.shape[0], len(self.columns)
        if not n:
            return np.zeros((0, d))
        st = _State(n, d)
        index = {c: j for j, c in enumerate(self.columns)}
        given = {index[c]: i for i, c in enumerate(prefix)}
        u = special.ndtr(z_prefix)
        for j in (int(j) for j in self.order[:k]):      # indicators and parents come first
            i = given[j]
            _put_given(st, j, self._cols[j], z_prefix[:, i], u[:, i])
        for j in self.order[k:]:
            _draw(self._runtime[int(j)], st, rng.random((4, n)))
        return st.z

    # -- serialisation ------------------------------------------------------------------------
    _INT_ARRAYS = ("order", "col_kind", "col_parent", "col_indicator", "atom_shape", "nodes",
                   "tree_offsets", "col_trees", "col_dists", "ridge_offsets", "ridge_col")
    _FLOAT_ARRAYS = ("atom_lower", "atom_upper", "beta", "tilt", "grid", "ridge_lower",
                     "ridge_upper")

    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        def put(name: str, a: np.ndarray, dtype: type) -> str:
            return store.put(f"{prefix}{name}", np.ascontiguousarray(a, dtype=dtype))

        ds = self.dists
        arrays = {name: put(name, getattr(self, name), np.int32) for name in self._INT_ARRAYS}
        arrays.update({name: put(name, getattr(self, name), np.float32)
                       for name in self._FLOAT_ARRAYS})
        arrays.update({name: put(name, getattr(ds, name), np.int32)
                       for name in (*_DIST_INT, "cell_offsets", "mean_offsets")})
        arrays.update({name: put(name, getattr(ds, name), np.float32) for name in _DIST_FLOAT})
        params: dict[str, Any] = {"columns": list(self.columns), "n_bins": self.n_bins,
                                  "grid_z": self.grid_z, "grid_points": GRID_POINTS,
                                  **self.info}
        return ModelSpec(kind=self.kind, params=params, arrays=arrays)

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> ChainCopula:
        p = spec.params
        cols = [str(c) for c in p.get("columns", [])]  # type: ignore[union-attr]
        if int(p.get("grid_points", GRID_POINTS)) != GRID_POINTS:  # type: ignore[arg-type]
            raise ValueError("unsupported chain grid size")
        names = (*cls._INT_ARRAYS, *cls._FLOAT_ARRAYS, *_DIST_INT, *_DIST_FLOAT,
                 "cell_offsets", "mean_offsets")
        arrays = {name: np.asarray(store.get(spec.arrays[name])) for name in names}
        info = {k: v for k, v in p.items()
                if k not in ("columns", "n_bins", "grid_z", "grid_points")}
        return cls(cols, n_bins=int(p.get("n_bins", DEFAULT_BINS)),  # type: ignore[arg-type]
                   grid_z=float(p.get("grid_z", GRID_Z)), info=info,  # type: ignore[arg-type]
                   **arrays)  # type: ignore[arg-type]


def _value_tables(columns: list[str], values: Mapping[str, Any] | None
                  ) -> dict[int, np.ndarray]:
    """Usable quantile-function tables by column index: finite, non-decreasing, and all of the
    length of the first one (they are compared level by level)."""
    out: dict[int, np.ndarray] = {}
    size = 0
    for j, name in enumerate(columns):
        table = (values or {}).get(name)
        if table is None:
            continue
        v = np.asarray(table, dtype=np.float64).ravel()
        if v.size < MIN_VALUE_LEVELS or not np.all(np.isfinite(v)) or np.any(np.diff(v) < 0):
            continue
        size = size or v.size
        if v.size == size:
            out[j] = v
    return out


def _topological(cols: list[_Column]) -> list[int]:
    """Columns with every indicator and parent before the column that needs it."""
    d = len(cols)
    done = np.zeros(d, dtype=bool)
    out: list[int] = []
    while len(out) < d:
        free = [j for j in range(d) if not done[j]
                and all(done[p] for p in (cols[j].indicator, cols[j].parent) if p >= 0)]
        if not free:
            free = [j for j in range(d) if not done[j]]
        for j in free:
            done[j] = True
        out.extend(free)
    return out


def _named_order(columns: list[str], order: Sequence[str], cols: list[_Column]) -> list[int]:
    """A caller's order, with every column moved behind its indicator and parent."""
    index = {c: j for j, c in enumerate(columns)}
    if sorted(order) != sorted(columns):
        raise ValueError("order must list every latent column exactly once")
    out: list[int] = []

    def place(j: int) -> None:
        if j in out:
            return
        for p in (cols[j].indicator, cols[j].parent):
            if p >= 0:
                place(p)
        out.append(j)

    for name in order:
        place(index[name])
    return out


def _given_columns(columns: list[str], conditioning: Sequence[str],
                   order: Sequence[str] | None) -> list[int]:
    """The indices of the conditioning columns of a fit (see :meth:`ChainCopula.fit`)."""
    names = [str(c) for c in conditioning]
    if not names:
        return []
    if order is not None:
        raise ValueError("conditioning columns lead the order; do not give order= with them")
    unknown = [c for c in names if c not in columns]
    if unknown or len(set(names)) != len(names):
        raise ValueError(f"conditioning columns must be latent columns, each named once: "
                         f"{names}")
    return [columns.index(c) for c in names]


def _check_given(columns: list[str], chain: list[int], given: list[int]) -> None:
    """The conditioning columns are exactly the first columns of the order: none of them
    needs an indicator or a parent that is not given."""
    head = chain[:len(given)]
    if set(head) != set(given):
        extra = [columns[j] for j in head if j not in given]
        raise ValueError(f"conditioning columns need columns that are not given (their "
                         f"missingness indicators or conditional parents): {extra}")


def _given_stump(col: _Column, d: int) -> _Fitted:
    """The stored model of a column that is given at generation: one leaf with the marginal,
    no linear base, no copies."""
    nodes, offsets, ds = _stack([_stump()], [_root_dists(col.kind)])
    return _Fitted(nodes, offsets, ds, np.zeros(d), _no_ridges())
