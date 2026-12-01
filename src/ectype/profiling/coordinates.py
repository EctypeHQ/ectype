"""Latitude and longitude modelled as one place (ADR-0017).

Two numeric columns that are the two halves of a location are not two variables: a value of
one says little without the other, and a model that draws each from its own marginal, or one
given a coarse view of the other, puts points where no source point lies (in the sea, in the
gaps between towns). Here such a pair is replaced, before anything is fitted, by one hidden
column, the *place* (``__place__<latitude>``): a position along a set of cells that tile the
area of the source points.

**Cells.** The source points are split recursively, k-d style: a node is cut across its wider
side (east-west distances are scaled by the cosine of the latitude) at the roundest number in
the gap next to its median, as long as both sides keep at least ``min_rows`` rows. A cut is
never finer than the policy's resolution of the pair (``quantum``). The leaves are the cells;
every cell holds at least ``min_rows`` source rows and they tile a bounding box that is the
range of the points rounded outward to one significant digit of its extent.

**The place.** Cells are numbered in the order of a depth-first walk of the tree (neighbours
in that order are neighbours on the map), and cell ``j`` owns the interval
``[F_j, F_j + w_j)`` of ``[0, 1)``, where ``w_j`` is its share of the rows. A source row in
cell ``j`` has the place ``F_j + w_j * u`` with ``u`` uniform: the place is uniform, and the
joint model sees one ordinary continuous column. Its bins as a predictor are groups of
neighbouring cells, and the chain copula generates it first, so every other column is drawn
given where the row is.

**Decoding.** A generated place falls in one cell; the point is drawn from that cell's
density: a normal distribution with the mean and covariance of the cell's rows, with a
variance of ``LATTICE_VARIANCE`` squared steps of the source precision added to each
coordinate, truncated to the cell, and rounded to the source's decimals. The rows that
lie far from the rest of their cell (beyond ``TRIM_DISTANCE`` robust standard deviations) take
no part in that density, as long as at least ``cell_min`` rows remain: an isolated location
does not pull its cell's points toward it.

**Point masses.** A location that at least ``cell_min`` rows of a cell's core share (a dock,
a station, a point that a publisher snaps records to) is kept exactly, with its share of the
cell; the density then describes the cell's other rows when there are ``cell_min`` of them.

**Disclosure.** A cell holds at least ``min_rows`` rows (``cell_min`` of the chain copula plus
a fifth) and its density describes at least ``cell_min`` of them. What is stored per cell: its
share (policy digits, 10 bits), its mean (in multiples of ``quantum``: the policy's significant
digits counted on the extent of the points), two standard deviations (policy digits, 10 bits)
and a correlation (multiples of 2**-10). The tree stores the axis and the cut of each split.
No point, extreme or order statistic is stored.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ectype.errors import FingerprintError, ProfilingError
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import (
    coarsen,
    count_minimum,
    count_without,
    distinct_kept,
    few,
    rank_only,
    resolve_policy,
    stored_count,
)
from ectype.fingerprint.schema import (
    ColumnSchema,
    CoordinateSpec,
    DisclosurePolicySpec,
)
from ectype.types import LogicalType, Role

PREFIX = "__place__"
METHODS = ("cells",)
KINDS = ("geographic", "projected")
#: the variance of a cell's density is its core rows' covariance times this (recorded in the
#: spec; 1: the rows' own spread, which keeps the outline of the points)
SMOOTHING = 1.0
#: a row farther than this many robust standard deviations from its cell's median takes no
#: part in the cell's density (about the 99% point of a two-dimensional normal)
TRIM_DISTANCE = 3.0
#: evidence a pair needs before it is detected: distinct locations
MIN_DISTINCT = 30
#: cells per pair beyond which the tree stops splitting (a cap on the stored size)
MAX_CELLS = 65_536
#: rounds of redrawing a point that falls outside its cell before it is clipped to it
REDRAWS = 16
#: variance added to a cell's density per coordinate, in squared steps of the source
#: precision (a standard deviation of four steps): the density does not resolve the single
#: source locations of a coordinate given to a few decimals, so a generated point equals a
#: source location no more often than a fresh row of the same population does (ADR-0017,
#: *Privacy*)
LATTICE_VARIANCE = 16.0
#: a location is a point mass when this many times ``cell_min`` rows of a cell's core share it
#: (1: the policy minimum; ADR-0017 measures half and double)
POINT_MASS_FACTOR = 1.0
CORR_QUANTUM = 2.0 ** -10
STORE_BITS = 10

LAT_TOKENS = frozenset({"lat", "latitude"})
LON_TOKENS = frozenset({"lon", "lng", "long", "longitude"})
NORTH_TOKENS = frozenset({"northing"})
EAST_TOKENS = frozenset({"easting"})
_NUMERIC = (LogicalType.CONTINUOUS, LogicalType.DISCRETE)


def place_name(latitude: str) -> str:
    """The hidden column that stands for the pair whose first half is ``latitude``."""
    return f"{PREFIX}{latitude}"


def cell_min_for(policy: DisclosurePolicySpec) -> int:
    """The fewest rows a cell's density describes: the chain copula's cell minimum."""
    return max(int(policy.min_category_support), int(policy.rare_cell_min), 5)


def min_rows_for(policy: DisclosurePolicySpec) -> int:
    """The fewest rows of a cell: ``cell_min`` and a fifth more, so that a few isolated rows
    can be left out of its density."""
    m = cell_min_for(policy)
    return m + max(1, math.ceil(m / 5))


def coordinate_columns(specs: Sequence[CoordinateSpec]) -> list[str]:
    """Every source column a pair produces."""
    return [c for s in specs for c in (s.latitude, s.longitude)]


def place_schema(spec: CoordinateSpec) -> ColumnSchema:
    """The :class:`ColumnSchema` of a pair's hidden place, rebuilt from the spec alone."""
    return ColumnSchema(
        name=spec.latent, logical_type=LogicalType.CONTINUOUS, role=Role.FEATURE,
        physical_dtype="Float64", min_value=0.0, max_value=1.0,
        notes=[f"hidden place of the coordinate pair ({spec.latitude!r}, {spec.longitude!r})"])


def array_refs(specs: Sequence[CoordinateSpec]) -> list[str]:
    return [ref for s in specs for ref in s.arrays.values()]


# ---------------------------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------------------------


def _tokens(name: str) -> list[str]:
    """Lower-case words of a column name: ``"pickupLatitude"`` -> ``["pickup", "latitude"]``."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return [t for t in re.split(r"[^0-9A-Za-z]+", spaced.lower()) if t]


def _role_of(name: str) -> tuple[str, str] | None:
    """``(half, stem)`` when exactly one word of ``name`` names a coordinate: ``half`` is
    ``"lat"``, ``"lon"``, ``"north"`` or ``"east"`` and ``stem`` is the name with that word
    replaced by ``*`` (the partner has the same stem)."""
    words = _tokens(name)
    hits = [(i, half) for i, w in enumerate(words)
            for half, vocab in (("lat", LAT_TOKENS), ("lon", LON_TOKENS),
                                ("north", NORTH_TOKENS), ("east", EAST_TOKENS)) if w in vocab]
    if len(hits) != 1:
        return None
    i, half = hits[0]
    stem = " ".join("*" if k == i else w for k, w in enumerate(words))
    return half, stem


def name_pairs(names: Iterable[str]) -> tuple[list[tuple[str, str, str]], list[dict[str, Any]]]:
    """Pairs of column names that read as the two halves of a location: ``(first, second,
    kind)`` with the latitude (northing) first; and the names that read as one half without
    a single partner, with the reason."""
    by_stem: dict[tuple[str, str], list[str]] = {}
    for n in names:
        r = _role_of(n)
        if r is not None:
            by_stem.setdefault((r[1], r[0]), []).append(n)
    pairs: list[tuple[str, str, str]] = []
    lone: list[dict[str, Any]] = []
    done: set[str] = set()
    for (stem, half), cols in sorted(by_stem.items()):
        other = {"lat": "lon", "lon": "lat", "north": "east", "east": "north"}[half]
        kind = "geographic" if half in ("lat", "lon") else "projected"
        partners = by_stem.get((stem, other), [])
        if half in ("lon", "east") or not partners:
            if not partners:
                lone.extend({"columns": [c], "reason": "no partner column with a matching "
                             "name"} for c in cols)
            continue
        if len(cols) != 1 or len(partners) != 1:
            lone.append({"columns": sorted([*cols, *partners]),
                         "reason": "more than one column could be each half; declare the "
                                   "pairs with coordinates=[(latitude, longitude), ...]"})
            done.update([*cols, *partners])
            continue
        pairs.append((cols[0], partners[0], kind))
        done.update([cols[0], partners[0]])
    return pairs, lone


# ---------------------------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------------------------


def _values(df: pl.DataFrame, name: str) -> np.ndarray:
    s = df.get_column(name)
    if s.dtype.is_float():
        s = s.fill_nan(None)
    return np.asarray(s.cast(pl.Float64).fill_null(np.nan).to_numpy(), dtype=np.float64)


def _rows_text(count: int, total: int, policy: DisclosurePolicySpec) -> str:
    """A number of rows (or of distinct locations) as a reason may quote it (ADR-0031, R6): a
    stored count, and "fewer than m" for 0 to ``m - 1`` (a stored text is the same for no row
    and for fewer than m). Under ``research`` the count."""
    m = count_minimum(policy)
    if m > 1 and count < m:
        return f"fewer than {m}"
    return str(stored_count(int(count), int(max(total, count)), policy))


def _out_of_range(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rows of a geographic pair beyond ±90 (first half) or ±180 (second half)."""
    with np.errstate(invalid="ignore"):
        return (np.abs(a) > 90.0) | (np.abs(b) > 180.0)


def broken_rows(a: np.ndarray, b: np.ndarray, kind: str,
                policy: DisclosurePolicySpec | None) -> np.ndarray:
    """The rows that are none for the pair (ADR-0031, R1): one half missing without the other,
    or, for a geographic pair, a half beyond its range, when fewer than the policy's count
    minimum of rows are so and at least that minimum of rows have both halves in range (the
    support side). They are left out of the pair's fit and have no place (the pair does not
    reproduce them). Otherwise, and under a minimum of 1, no row (the pair is refused, or
    holds on every row)."""
    na, nb = np.isnan(a), np.isnan(b)
    bad = na != nb
    if kind == "geographic":
        bad |= ~(na | nb) & _out_of_range(a, b)
    good = int((~(na | nb) & ~bad).sum())
    if not bad.any() or not few(int(bad.sum()), policy) or few(good, policy):
        return np.zeros(a.size, dtype=bool)
    return bad


def pair_problem(df: pl.DataFrame, first: ColumnSchema | None, second: ColumnSchema | None,
                 kind: str, policy: DisclosurePolicySpec) -> str | None:
    """Why ``(first, second)`` cannot be modelled as a pair (``None`` when it can). Checked
    on every row: both columns numeric features, missing on exactly the same rows, not
    constant, enough distinct locations; for a geographic pair the first within ±90 and the
    second within ±180 on every row. Fewer than the policy's count minimum of rows that break
    the pair are none for it (``broken_rows``); the row and location minimums hold with
    ``m - 1`` rows taken away (ADR-0031, R1 and R3), and the counts a reason quotes are stored
    counts (R6)."""
    for c in (first, second):
        if c is None:
            return "not a source column"
        if c.role != Role.FEATURE:
            return f"{c.name!r} has the role {c.role.value}"
        if c.logical_type not in _NUMERIC:
            return f"{c.name!r} is not numeric ({c.logical_type.value})"
    assert first is not None and second is not None
    a, b = _values(df, first.name), _values(df, second.name)
    bad = broken_rows(a, b, kind, policy)
    a, b = np.where(bad, np.nan, a), np.where(bad, np.nan, b)
    na, nb = np.isnan(a), np.isnan(b)
    total = int(a.size)
    need = 4 * min_rows_for(policy)
    good = int((~(na | nb)).sum())
    if count_minimum(policy) > 1 and few(good, policy):
        # fewer than the minimum of rows with both halves: one reason for none and for a few,
        # whatever the other rows hold (R6; under research the checks below, in their order)
        return (f"{_rows_text(good, total, policy)} row(s) with both halves; a pair needs "
                f"{need} (four cells)")
    if (na != nb).any():
        return (f"one half is missing without the other on "
                f"{_rows_text(int((na != nb).sum()), total, policy)} row(s) "
                f"({_rows_text(int((na & ~nb).sum()), total, policy)} without "
                f"{first.name!r}, {_rows_text(int((nb & ~na).sum()), total, policy)} without "
                f"{second.name!r})")
    ok = ~na
    if not ok.any():
        return "no row has both halves"
    for c, v in ((first, a[ok]), (second, b[ok])):
        # constant but for fewer than the minimum of rows beside at least the minimum on one
        # value (R1; under a minimum of 1, every row on one value)
        held = int(np.unique(v, return_counts=True)[1].max())  # type: ignore[call-overload]
        if held == v.size or (few(v.size - held, policy) and not few(held, policy)):
            return f"{c.name!r} is constant"
    if kind == "geographic":
        if np.abs(a[ok]).max() > 90.0:
            swapped = np.abs(b[ok]).max() <= 90.0 and np.abs(a[ok]).max() <= 180.0
            return (f"{first.name!r} has values beyond ±90, so it is not a latitude"
                    + ("; the values look swapped with " + repr(second.name)
                       + " (declare the pair to model it anyway)" if swapped else ""))
        if np.abs(b[ok]).max() > 180.0:
            return f"{second.name!r} has values beyond ±180, so it is not a longitude"
    n = int(ok.sum())
    if count_without(n, policy) < need:
        return f"{_rows_text(n, total, policy)} row(s) with both halves; a pair needs {need} " \
               f"(four cells)"
    _, sizes = np.unique(np.stack([a[ok], b[ok]], axis=1), axis=0, return_counts=True)
    distinct = distinct_kept(sizes, policy)
    if distinct < MIN_DISTINCT:
        return f"{_rows_text(distinct, n, policy)} distinct location(s); a pair needs " \
               f"{MIN_DISTINCT}"
    return None


def detect_pairs(df: pl.DataFrame, columns: Sequence[ColumnSchema],
                 policy: DisclosurePolicySpec | str | None, *,
                 declared: Sequence[tuple[str, str]] | None = None,
                 exclude: Iterable[str] = ()) -> tuple[list[tuple[str, str, str, str]],
                                                       dict[str, Any]]:
    """The pairs to model, as ``(first, second, kind, source)``, and the diagnostics.

    ``declared`` pairs (``coordinates=[...]``) are taken as stated, in order, after the
    checks of :func:`pair_problem` without the range test; a declared pair that fails one is
    a :class:`ProfilingError`. Without ``declared``, pairs are found by name
    (:func:`name_pairs`) and kept when they pass every check."""
    pol = resolve_policy(policy)
    by_name = {c.name: c for c in columns}
    skip = set(exclude)
    diag: dict[str, Any] = {"applied": [], "not_selected": []}
    out: list[tuple[str, str, str, str]] = []
    if declared is not None:
        seen: set[str] = set()
        for pair in declared:
            if len(pair) != 2:
                raise ProfilingError(f"coordinates: {pair!r} is not a (latitude, longitude) "
                                     f"pair")
            a, b = str(pair[0]), str(pair[1])
            if a == b or a in seen or b in seen:
                raise ProfilingError(f"coordinates: column(s) of ({a!r}, {b!r}) appear in "
                                     f"more than one pair")
            kind = "geographic" if _plausible_degrees(df, by_name, a, b, pol) else "projected"
            why = pair_problem(df, by_name.get(a), by_name.get(b), "projected", pol)
            if why is None and (a in skip or b in skip):
                why = "a column of the pair is declared derived or is a reference key"
            if why is not None:
                raise ProfilingError(f"coordinates: the declared pair ({a!r}, {b!r}) cannot "
                                     f"be modelled: {why}")
            seen.update([a, b])
            out.append((a, b, kind, "declared"))
        return out, diag
    pairs, lone = name_pairs([c.name for c in columns])
    # (a name that only reads as one half is worth a note when it is a numeric feature)
    diag["not_selected"].extend(
        r for r in lone if all(by_name[c].role == Role.FEATURE
                               and by_name[c].logical_type in _NUMERIC for c in r["columns"]))
    for a, b, kind in pairs:
        why = ("a column of the pair is declared derived or is a reference key"
               if a in skip or b in skip
               else pair_problem(df, by_name.get(a), by_name.get(b), kind, pol))
        if why is not None:
            diag["not_selected"].append({"columns": [a, b], "kind": kind, "reason": why})
            continue
        out.append((a, b, kind, "detected"))
    return out, diag


def _plausible_degrees(df: pl.DataFrame, by_name: Mapping[str, ColumnSchema], a: str,
                       b: str, policy: DisclosurePolicySpec | None = None) -> bool:
    """Whether a declared pair is in degrees: every row with both halves within ±90 / ±180,
    but for fewer than the policy's count minimum of rows beside at least that minimum within
    (ADR-0031, R1: those rows are none for the pair, ``broken_rows``)."""
    if a not in df.columns or b not in df.columns:
        return False
    va, vb = _values(df, a), _values(df, b)
    ok = ~(np.isnan(va) | np.isnan(vb))
    if not ok.any():
        return False
    beyond = _out_of_range(va[ok], vb[ok])
    if not beyond.any():
        return True
    return few(int(beyond.sum()), policy) and not few(int((~beyond).sum()), policy)


# ---------------------------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------------------------


def _roundest(lo: float, hi: float, quantum: float) -> float | None:
    """The roundest number strictly between ``lo`` and ``hi`` that is a multiple of
    ``quantum`` (``None`` when the gap holds no such multiple): never a value of a row."""
    if not hi > lo:
        return None
    top = math.floor(math.log10(hi - lo)) + 1
    bottom = round(math.log10(quantum))
    for k in range(top, bottom - 1, -1):
        step = 10.0 ** k
        c = (math.floor(lo / step) + 1) * step
        if k < 0:
            c = round(c, -k)
        if c <= lo:
            c = round(c + step, max(0, -k))
        if lo < c < hi:
            return float(c)
    return None


def _cut(v: np.ndarray, m: int, quantum: float) -> tuple[float, int] | None:
    """A cut of the sorted values ``v`` with at least ``m`` values on either side, as close
    to the median as the gaps allow: the roundest number in the gap (a multiple of
    ``quantum``; where the gap holds no such multiple, as between two neighbouring values of a
    column given at that resolution, its midpoint). ``(cut, rows below)`` or ``None``."""
    n = v.size
    gaps = np.flatnonzero(v[1:] > v[:-1])
    below = gaps + 1
    ok = (below >= m) & (n - below >= m)
    gaps, below = gaps[ok], below[ok]
    if gaps.size == 0:
        return None
    for g in gaps[np.argsort(np.abs(below - n / 2.0), kind="stable")][:16]:
        c = _roundest(float(v[g]), float(v[g + 1]), quantum)
        if c is None:                    # a gap of at most one step of the resolution
            c = (float(v[g]) + float(v[g + 1])) / 2.0
        k = int(np.searchsorted(v, c, side="left"))
        if m <= k <= n - m and (k == n or v[k] != c):
            return c, k
    return None


def _outer(lo: float, hi: float) -> tuple[float, float]:
    """``[lo, hi]`` rounded outward to one significant digit of its extent."""
    q = 10.0 ** math.floor(math.log10(hi - lo)) if hi > lo else 1.0
    return float(math.floor(lo / q) * q), float(math.ceil(hi / q) * q)


def _quantum(lo: float, hi: float, policy: DisclosurePolicySpec) -> float:
    """The policy's resolution of one coordinate: its significant digits counted on the
    extent of the bounding box."""
    return 10.0 ** (math.floor(math.log10(hi - lo)) - (int(policy.significant_digits) - 1))


def _round_rel(a: np.ndarray, bits: int) -> np.ndarray:
    m, e = np.frexp(np.asarray(a, dtype=np.float64))
    return np.ldexp(np.round(m * 2.0 ** bits) / 2.0 ** bits, e)


@dataclass
class Cells:
    """A fitted cell model: the tree (``axis`` per node, -1 for a leaf; ``cut``; ``left``
    child, the right child is ``left + 1``; ``cell`` of a leaf) and per cell its ``share``,
    ``mean``, ``sd`` and ``corr``. ``lower``/``upper`` (the cells' boxes) and the place
    intervals are derived from the tree and the shares."""

    axis: np.ndarray
    cut: np.ndarray
    left: np.ndarray
    cell: np.ndarray
    share: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    corr: np.ndarray
    bounds: np.ndarray                      # (2, 2): [[lo0, hi0], [lo1, hi1]]
    #: per cell, the share of its rows on one shared location (0: none) and that location
    atom_share: np.ndarray = field(default_factory=lambda: np.zeros(0))
    atom: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    lower: np.ndarray = field(init=False)
    upper: np.ndarray = field(init=False)
    start: np.ndarray = field(init=False)
    width: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.atom_share.size == 0:
            self.atom_share = np.zeros(self.share.size)
            self.atom = np.zeros((self.share.size, 2))
        self.validate()
        k = self.share.size
        self.lower = np.tile(self.bounds[:, 0], (k, 1))
        self.upper = np.tile(self.bounds[:, 1], (k, 1))
        stack = [(0, self.bounds[:, 0].copy(), self.bounds[:, 1].copy())]
        while stack:
            node, lo, hi = stack.pop()
            ax = int(self.axis[node])
            if ax < 0:
                j = int(self.cell[node])
                self.lower[j], self.upper[j] = lo, hi
                continue
            c = float(self.cut[node])
            left = int(self.left[node])
            hl, lr = hi.copy(), lo.copy()
            hl[ax], lr[ax] = c, c
            stack.append((left, lo, hl))
            stack.append((left + 1, lr, hi))
        w = self.share / self.share.sum()
        self.width = w
        self.start = np.concatenate([[0.0], np.cumsum(w)[:-1]])

    def validate(self) -> None:
        m = self.axis.size
        k = self.share.size
        if m == 0 or k == 0 or self.cut.size != m or self.left.size != m or self.cell.size != m:
            raise FingerprintError("coordinate cells: the tree arrays do not match")
        if self.mean.shape != (k, 2) or self.sd.shape != (k, 2) or self.corr.shape != (k,) \
                or self.atom_share.shape != (k,) or self.atom.shape != (k, 2):
            raise FingerprintError("coordinate cells: the cell arrays do not match")
        if self.bounds.shape != (2, 2) or not np.all(np.isfinite(self.bounds)) or np.any(
                self.bounds[:, 1] <= self.bounds[:, 0]):
            raise FingerprintError("coordinate cells: invalid bounding box")
        inner = self.axis >= 0
        if np.any((self.axis < -1) | (self.axis > 1)):
            raise FingerprintError("coordinate cells: unknown split axis")
        nodes = np.arange(m)
        if np.any(self.left[inner] <= nodes[inner]) or np.any(self.left[inner] + 1 >= m):
            raise FingerprintError("coordinate cells: a child must follow its parent")
        leaves = self.cell[~inner]
        if sorted(leaves.tolist()) != list(range(k)):
            raise FingerprintError("coordinate cells: every cell must be one leaf")
        children = np.concatenate([self.left[inner], self.left[inner] + 1])
        if np.unique(children).size != children.size or 0 in children:
            raise FingerprintError("coordinate cells: the tree is not a tree")
        if not (np.all(np.isfinite(self.cut[inner])) and np.all(np.isfinite(self.share))
                and np.all(self.share > 0) and np.all(np.isfinite(self.mean))
                and np.all(np.isfinite(self.sd)) and np.all(self.sd >= 0)
                and np.all(np.abs(self.corr) < 1) and np.all(np.isfinite(self.atom))
                and np.all((self.atom_share >= 0) & (self.atom_share <= 1))):
            raise FingerprintError("coordinate cells: values must be finite, shares positive, "
                                   "standard deviations non-negative and |corr| < 1")

    # -- arrays ---------------------------------------------------------------------------
    def to_arrays(self, store: ArrayStore, prefix: str) -> dict[str, str]:
        return {
            "axis": store.put(f"{prefix}.axis", self.axis.astype(np.int8)),
            "cut": store.put(f"{prefix}.cut", self.cut.astype(np.float64)),
            "left": store.put(f"{prefix}.left", self.left.astype(np.int32)),
            "cell": store.put(f"{prefix}.cell", self.cell.astype(np.int32)),
            "share": store.put(f"{prefix}.share", self.share.astype(np.float64)),
            "mean": store.put(f"{prefix}.mean", self.mean.astype(np.float64)),
            "sd": store.put(f"{prefix}.sd", self.sd.astype(np.float64)),
            "corr": store.put(f"{prefix}.corr", self.corr.astype(np.float64)),
            "atom_share": store.put(f"{prefix}.atom_share", self.atom_share.astype(np.float64)),
            "atom": store.put(f"{prefix}.atom", self.atom.astype(np.float64)),
        }

    @classmethod
    def from_spec(cls, spec: CoordinateSpec, store: ArrayStore) -> Cells:
        need = ("axis", "cut", "left", "cell", "share", "mean", "sd", "corr", "atom_share",
                "atom")
        missing = [k for k in need if k not in spec.arrays]
        if missing:
            raise FingerprintError(f"coordinate pair {spec.latitude!r}: arrays {missing} are "
                                   f"missing")
        try:
            a = {k: np.asarray(store.get(spec.arrays[k])) for k in need}
        except KeyError as exc:
            raise FingerprintError(f"coordinate pair {spec.latitude!r}: missing array "
                                   f"{exc}") from None
        if len(spec.bounds) != 4:
            raise FingerprintError(f"coordinate pair {spec.latitude!r}: bounds need four "
                                   f"numbers")
        return cls(axis=a["axis"].astype(np.int64).ravel(),
                   cut=a["cut"].astype(np.float64).ravel(),
                   left=a["left"].astype(np.int64).ravel(),
                   cell=a["cell"].astype(np.int64).ravel(),
                   share=a["share"].astype(np.float64).ravel(),
                   mean=a["mean"].astype(np.float64).reshape(-1, 2),
                   sd=a["sd"].astype(np.float64).reshape(-1, 2),
                   corr=a["corr"].astype(np.float64).ravel(),
                   atom_share=a["atom_share"].astype(np.float64).ravel(),
                   atom=a["atom"].astype(np.float64).reshape(-1, 2),
                   bounds=np.asarray(spec.bounds, dtype=np.float64).reshape(2, 2))

    # -- lookups -----------------------------------------------------------------------------
    def locate(self, p: np.ndarray) -> np.ndarray:
        """The cell of every point of ``p`` (``(n, 2)``, finite)."""
        node = np.zeros(p.shape[0], dtype=np.int64)
        while True:
            ax = self.axis[node]
            inner = ax >= 0
            if not inner.any():
                return self.cell[node]
            rows = np.flatnonzero(inner)
            a = ax[rows]
            go_right = p[rows, a] >= self.cut[node[rows]]
            node[rows] = self.left[node[rows]] + go_right.astype(np.int64)

    def places(self, p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Places of the points ``p``: ``start + width * u`` of their cell, ``u`` uniform."""
        j = self.locate(p)
        u = rng.uniform(0.001, 0.999, size=j.size)
        return self.start[j] + self.width[j] * u

    def cell_of_place(self, s: np.ndarray) -> np.ndarray:
        s = np.clip(np.asarray(s, dtype=np.float64), 0.0, np.nextafter(1.0, 0.0))
        return np.clip(np.searchsorted(self.start, s, side="right") - 1, 0, self.share.size - 1)

    def draw(self, s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Points for the places ``s``: from the density of each place's cell, truncated to the
        cell (redrawn up to ``REDRAWS`` times, then clipped to it)."""
        j = self.cell_of_place(s)
        n = j.size
        out = np.empty((n, 2))
        todo = np.arange(n)
        m, sd, r = self.mean[j], self.sd[j], self.corr[j]
        for _ in range(REDRAWS):
            z = rng.standard_normal((todo.size, 2))
            x0 = m[todo, 0] + sd[todo, 0] * z[:, 0]
            x1 = m[todo, 1] + sd[todo, 1] * (r[todo] * z[:, 0]
                                             + np.sqrt(1.0 - r[todo] ** 2) * z[:, 1])
            out[todo, 0], out[todo, 1] = x0, x1
            lo, hi = self.lower[j[todo]], self.upper[j[todo]]
            inside = np.all((out[todo] >= lo) & (out[todo] <= hi), axis=1)
            todo = todo[~inside]
            if todo.size == 0:
                break
        if todo.size:
            out[todo] = np.clip(out[todo], self.lower[j[todo]], self.upper[j[todo]])
        # a location that at least the policy minimum of rows share is a point mass
        at = rng.random(n) < self.atom_share[j]
        out[at] = self.atom[j[at]]
        return out


def _without_far_points(p: np.ndarray, pol: DisclosurePolicySpec) -> np.ndarray:
    """``p`` with the points beyond the order statistics that keep the policy's count minimum
    of points at or beyond them, on either axis, given the place of another point instead (each
    other point equally likely, a seeded stream; ADR-0031). The box the cells cover is the
    range of the points rounded outward, so fewer than the minimum of far points would set it
    (and say roughly where they are); they decide nothing now. Under a minimum of 1 nothing
    changes."""
    m = count_minimum(pol)
    n = p.shape[0]
    if m <= 1 or n < 2 * m + 1:
        return p
    far = np.zeros(n, dtype=bool)
    for a in (0, 1):
        s = np.sort(p[:, a])
        far |= (p[:, a] < s[m - 1]) | (p[:, a] > s[n - m])
    if not far.any() or far.all():
        return p
    from ectype.rng import stream

    out = p.copy()
    pick = stream(0, "far points").choice(np.flatnonzero(~far), size=int(far.sum()))
    out[far] = p[pick]
    return out


def fit_cells(p: np.ndarray, kind: str, policy: DisclosurePolicySpec,
              decimals: Sequence[int | None] = (None, None)) -> tuple[Cells, dict[str, Any]]:
    """The cells of the points ``p`` (``(n, 2)``, finite) under ``policy`` (module doc)."""
    pol = resolve_policy(policy)
    n = p.shape[0]
    min_rows = min_rows_for(pol)
    cell_min = cell_min_for(pol)
    rule = count_minimum(pol) > 1          # research (a minimum of 1) fits as released
    p = _without_far_points(p, pol)
    bounds = np.array([_outer(float(p[:, a].min()), float(p[:, a].max())) for a in (0, 1)])
    if kind == "geographic":
        bounds[0] = np.clip(bounds[0], -90.0, 90.0)
        bounds[1] = np.clip(bounds[1], -180.0, 180.0)
    quantum = np.array([_quantum(bounds[a, 0], bounds[a, 1], pol) for a in (0, 1)])
    scale = np.ones(2)
    if kind == "geographic":
        scale[1] = max(math.cos(math.radians(float(np.median(p[:, 0])))), 0.05)
    axis: list[int] = [-1]
    cut: list[float] = [0.0]
    left: list[int] = [0]
    cell: list[int] = [-1]
    leaves: list[np.ndarray] = []
    # depth-first, left child first: cells are numbered along the walk
    stack: list[tuple[int, np.ndarray]] = [(0, np.arange(n))]
    while stack:
        node, idx = stack.pop()
        split = None
        if idx.size >= 2 * min_rows and len(leaves) + len(stack) + 2 <= MAX_CELLS:
            pts = p[idx]
            # the node's extent on each axis with its m - 1 most extreme points on each
            # side by rank only (ADR-0031, R5): fewer than the minimum of points never
            # decide across which side a node is cut
            spread = np.array([float(np.ptp(rank_only(pts[:, a], pol)))
                               for a in (0, 1)]) * scale
            for a in np.argsort(-spread, kind="stable"):
                if spread[a] <= 0:
                    continue
                v = np.sort(pts[:, a])
                got = _cut(v, min_rows, float(quantum[a]))
                if got is not None:
                    split = (int(a), got[0])
                    break
        if split is None:
            axis[node], cell[node] = -1, len(leaves)
            leaves.append(idx)
            continue
        a, c = split
        child = len(axis)
        axis += [-1, -1]
        cut += [0.0, 0.0]
        left += [0, 0]
        cell += [-1, -1]
        axis[node], cut[node], left[node] = a, c, child
        lo_rows = idx[p[idx, a] < c]
        hi_rows = idx[p[idx, a] >= c]
        stack.append((child + 1, hi_rows))
        stack.append((child, lo_rows))
    k = len(leaves)
    share = np.empty(k)
    mean = np.empty((k, 2))
    sd = np.empty((k, 2))
    corr = np.zeros(k)
    atom_share = np.zeros(k)
    atom = np.zeros((k, 2))
    trimmed = 0
    deq = np.array([(10.0 ** -d) ** 2 * LATTICE_VARIANCE if d is not None else 0.0
                    for d in decimals])
    for j, idx in enumerate(leaves):
        x = p[idx]
        keep = _core(x, cell_min, pol)
        trimmed += int(x.shape[0] - keep.sum())
        x = x[keep]
        # the location most of the core shares, when at least cell_min rows share it: kept as
        # a point mass, and the density describes the other rows when there are enough
        locs, inverse, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
        top = int(np.argmax(counts))
        if counts[top] >= max(1, math.ceil(cell_min * POINT_MASS_FACTOR)):
            atom_share[j] = counts[top] / x.shape[0]
            atom[j] = locs[top]
            on = np.asarray(inverse).ravel() == top
            if int((~on).sum()) >= cell_min:
                x = x[~on]
            else:
                # fewer than cell_min rows beside the point: they are dropped (ADR-0031), and
                # the cell stores what it stores when no row lies beside the point; under a
                # minimum of 1 (research) the released cell, all its rows
                atom_share[j] = 1.0
                if rule:
                    x = x[on]
        mu = x.mean(axis=0)
        # (points that all share one place have no spread: exactly 0, not rounding noise;
        # under a minimum of 1 the released np.cov, signed zeros included)
        cov = (np.cov(x.T, ddof=1) if x.shape[0] > 1
               and (not rule or np.ptp(x, axis=0).max() > 0) else np.zeros((2, 2)))
        cov = cov * SMOOTHING + np.diag(deq)
        s = np.sqrt(np.maximum(np.diag(cov), 0.0))
        share[j] = idx.size / n
        mean[j] = mu
        sd[j] = s
        if s[0] > 0 and s[1] > 0:
            corr[j] = cov[0, 1] / (s[0] * s[1])
    # -- coarsen ------------------------------------------------------------------------
    share = _round_rel(np.array([coarsen(float(x), pol) for x in share]), STORE_BITS)
    mean = np.round(mean / quantum) * quantum
    sd = np.where(sd > 0, _round_rel(np.array([coarsen(float(x), pol) for x in sd.ravel()]
                                              ).reshape(-1, 2), STORE_BITS), 0.0)
    corr = np.clip(np.round(corr / CORR_QUANTUM) * CORR_QUANTUM, -1 + CORR_QUANTUM,
                   1 - CORR_QUANTUM)
    atom_share = np.where(atom_share > 0, np.minimum(_round_rel(np.array(
        [coarsen(float(x), pol) for x in atom_share]), STORE_BITS), 1.0), 0.0)
    cells = Cells(axis=np.asarray(axis, dtype=np.int64), cut=np.asarray(cut, dtype=np.float64),
                  left=np.asarray(left, dtype=np.int64), cell=np.asarray(cell, dtype=np.int64),
                  share=share, mean=mean, sd=sd, corr=corr, bounds=bounds,
                  atom_share=atom_share, atom=atom)
    sizes = np.array([i.size for i in leaves])
    diag = {"cells": k, "rows": int(n), "min_rows": min_rows, "cell_min": cell_min,
            "smallest_cell": int(sizes.min()), "median_cell": float(np.median(sizes)),
            "trimmed_rows": trimmed, "point_masses": int((atom_share > 0).sum()),
            "quantum": [float(q) for q in quantum],
            "bounds": [float(x) for x in bounds.ravel()]}
    return cells, diag


def _core(x: np.ndarray, cell_min: int,
          policy: DisclosurePolicySpec | None = None) -> np.ndarray:
    """Rows of a cell that take part in its density: all but those beyond
    ``TRIM_DISTANCE`` robust standard deviations of the median, farthest first, keeping at
    least ``cell_min``. With a policy, the standard deviation in the scale is that of the
    values with the ``m - 1`` most extreme per side by rank only (ADR-0031, R5): fewer than the
    minimum of far rows in a cell never widen the scale that trims the others."""
    n = x.shape[0]
    keep = np.ones(n, dtype=bool)
    if n <= cell_min:
        return keep
    med = np.median(x, axis=0)
    mad = 1.4826 * np.median(np.abs(x - med), axis=0)
    sd = (x.std(axis=0) if policy is None
          else np.array([rank_only(x[:, a], policy).std() for a in range(x.shape[1])]))
    s = np.maximum(mad, 0.5 * sd)
    live = s > 0
    if not live.any():
        return keep
    d = np.sqrt((((x[:, live] - med[live]) / s[live]) ** 2).sum(axis=1))
    far = np.flatnonzero(d > TRIM_DISTANCE)
    far = far[np.argsort(-d[far], kind="stable")][:n - cell_min]
    keep[far] = False
    return keep


# ---------------------------------------------------------------------------------------------
# Fit, forward and decode
# ---------------------------------------------------------------------------------------------


@dataclass
class CoordinateTable:
    """A pair's spec with its cells loaded (what decoding needs)."""

    spec: CoordinateSpec
    cells: Cells

    @classmethod
    def from_spec(cls, spec: CoordinateSpec, store: ArrayStore) -> CoordinateTable:
        return cls(spec, Cells.from_spec(spec, store))


def load_tables(specs: Sequence[CoordinateSpec], store: ArrayStore) -> list[CoordinateTable]:
    return [CoordinateTable.from_spec(s, store) for s in specs]


def fit_pair(df: pl.DataFrame, first: ColumnSchema, second: ColumnSchema, kind: str,
             source: str, policy: DisclosurePolicySpec, store: ArrayStore
             ) -> tuple[CoordinateTable, dict[str, Any]]:
    """Fit the cells of one pair and write their arrays to ``store``. The rows without both
    halves, and those of a geographic pair beyond its range (fewer than the policy's count
    minimum, ``broken_rows``), are left out."""
    a, b = _values(df, first.name), _values(df, second.name)
    ok = ~(np.isnan(a) | np.isnan(b))
    if kind == "geographic":
        ok &= ~_out_of_range(a, b)
    p = np.stack([a[ok], b[ok]], axis=1)
    dec = [_decimals(first), _decimals(second)]
    cells, diag = fit_cells(p, kind, policy, dec)
    if count_minimum(policy) > 1:
        # the counts of rows the diagnostics hold are stored counts (ADR-0031): the points
        # against the table's rows (rows of one half only, fewer than the minimum, are none),
        # the cells' sizes and the trimmed rows against the stored points
        rows = stored_count(p.shape[0], df.height, policy)
        diag = {**diag, "rows": rows,
                **{key: stored_count(diag[key], rows, policy)
                   for key in ("smallest_cell", "median_cell", "trimmed_rows")}}
    latent = place_name(first.name)
    spec = CoordinateSpec(latitude=first.name, longitude=second.name, latent=latent, kind=kind,
                          source=source, decimals=dec,
                          bounds=[float(x) for x in cells.bounds.ravel()],
                          smoothing=SMOOTHING,
                          arrays=cells.to_arrays(store, f"coordinates.{first.name}"))
    return CoordinateTable(spec, cells), {"columns": [first.name, second.name], "kind": kind,
                                          "source": source, **diag}


def _decimals(col: ColumnSchema) -> int | None:
    if col.integer_valued:
        return 0
    return col.decimals


def note(diag: Mapping[str, Any], other: str, policy: DisclosurePolicySpec) -> str:
    """The note a column of a pair carries in the manifest."""
    return (f"modelled with {other!r} as one place (ADR-0017, {diag['source']}): "
            f"{diag['cells']} cells of at least {diag['min_rows']} rows; generated points are "
            f"drawn inside the cells, never at a stored location")


def forward(df: pl.DataFrame, tables: Sequence[CoordinateTable], rng: np.random.Generator
            ) -> pl.DataFrame:
    """``df`` with each pair replaced by its place (null where the pair is, and where a row is
    none for the pair: one half missing, or beyond the range of a geographic pair)."""
    out = df
    for t in tables:
        s = t.spec
        if s.latitude not in out.columns or s.longitude not in out.columns:
            continue
        a, b = _values(out, s.latitude), _values(out, s.longitude)
        ok = ~(np.isnan(a) | np.isnan(b))
        if s.kind == "geographic":
            # (rows beyond the range are none for the pair, ADR-0031: they have no place)
            ok &= ~_out_of_range(a, b)
        place = np.full(a.size, np.nan)
        if ok.any():
            place[ok] = t.cells.places(np.stack([a[ok], b[ok]], axis=1), rng)
        out = out.with_columns(pl.Series(s.latent, place, dtype=pl.Float64).fill_nan(None))
        out = out.drop([s.latitude, s.longitude])
    return out


def apply_coordinates(df: pl.DataFrame, tables: Sequence[CoordinateTable],
                      schemas: Mapping[str, ColumnSchema], rng: np.random.Generator | None
                      ) -> pl.DataFrame:
    """Decode every pair: the latitude and longitude of each row from its place (both null
    where the place is), written where the place was; the place is dropped."""
    from ectype.io.values import values_to_column
    from ectype.rng import stream

    out = df
    for t in tables:
        s = t.spec
        if s.latent not in out.columns:
            continue
        g = rng if rng is not None else stream(0, "coordinates", s.latent)
        place = _values(out, s.latent)
        ok = np.isfinite(place)
        pts = np.full((place.size, 2), np.nan)
        if ok.any():
            pts[ok] = t.cells.draw(place[ok], g)
        cols = []
        for i, name in enumerate((s.latitude, s.longitude)):
            v = pts[:, i]
            d = s.decimals[i] if i < len(s.decimals) else None
            if d is not None:
                v = np.round(v, int(d))
            if s.kind == "geographic":
                v = np.clip(v, -90.0, 90.0) if i == 0 else np.clip(v, -180.0, 180.0)
            schema = schemas.get(name)
            cols.append(values_to_column(v, schema).alias(name) if schema is not None
                        else pl.Series(name, v, dtype=pl.Float64).fill_nan(None))
        at = out.columns.index(s.latent)
        names = [*out.columns[:at], s.latitude, s.longitude, *out.columns[at + 1:]]
        out = out.drop(s.latent).with_columns(cols).select(names)
    return out


def check_coordinates(specs: Sequence[CoordinateSpec], schemas: Mapping[str, ColumnSchema]
                      ) -> list[str]:
    """Problems that make ``specs`` unusable (empty when they are fine)."""
    problems: list[str] = []
    seen: set[str] = set()
    for s in specs:
        what = f"coordinate pair ({s.latitude!r}, {s.longitude!r})"
        if s.method not in METHODS:
            problems.append(f"{what}: unknown method {s.method!r}")
        if s.kind not in KINDS:
            problems.append(f"{what}: unknown kind {s.kind!r}")
        for c in (s.latitude, s.longitude):
            if c not in schemas:
                problems.append(f"{what}: unknown column {c!r}")
            elif schemas[c].logical_type not in _NUMERIC:
                problems.append(f"{what}: column {c!r} is not numeric")
            if c in seen:
                problems.append(f"{what}: column {c!r} is in more than one pair")
            seen.add(c)
        if s.latent != place_name(s.latitude):
            problems.append(f"{what}: the place column must be named {place_name(s.latitude)!r}")
        if len(s.decimals) != 2 or len(s.bounds) != 4:
            problems.append(f"{what}: decimals need two entries and bounds four")
    return problems


@dataclass
class CoordinatePlan:
    """What the profiler adopted: the fitted pairs and the diagnostics."""

    tables: list[CoordinateTable] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=lambda: {"applied": [],
                                                                 "not_selected": []})

    @property
    def specs(self) -> list[CoordinateSpec]:
        return [t.spec for t in self.tables]

    @property
    def columns(self) -> list[str]:
        return coordinate_columns(self.specs)

    @property
    def latents(self) -> list[str]:
        return [t.spec.latent for t in self.tables]

    def drop(self, columns: Iterable[str], reason: str) -> CoordinatePlan:
        """The plan without the pairs that have one of ``columns`` (moved to
        ``not_selected`` with ``reason``)."""
        cols = set(columns)
        keep: list[CoordinateTable] = []
        gone: list[CoordinateTable] = []
        for t in self.tables:
            (gone if {t.spec.latitude, t.spec.longitude} & cols else keep).append(t)
        if not gone:
            return self
        diag = dict(self.diagnostics)
        # (in the plan's order: a set of names is iterated in an order drawn in each process)
        names = list(dict.fromkeys((t.spec.latitude, t.spec.longitude) for t in gone))
        diag["applied"] = [r for r in diag["applied"] if tuple(r["columns"]) not in names]
        diag["not_selected"] = [*diag["not_selected"],
                                *({"columns": list(n), "reason": reason} for n in names)]
        return CoordinatePlan(keep, diag)


def plan_coordinates(df: pl.DataFrame, columns: Sequence[ColumnSchema],
                     policy: DisclosurePolicySpec | str | None, store: ArrayStore, *,
                     mode: str = "auto", declared: Sequence[tuple[str, str]] | None = None,
                     exclude: Iterable[str] = ()) -> CoordinatePlan:
    """Detect (``mode="auto"``, no ``declared``) or take the declared pairs, and fit them."""
    pol = resolve_policy(policy)
    if declared is None and mode != "auto":
        return CoordinatePlan()
    pairs, diag = detect_pairs(df, columns, pol, declared=declared, exclude=exclude)
    by_name = {c.name: c for c in columns}
    tables = []
    for a, b, kind, source in pairs:
        t, d = fit_pair(df, by_name[a], by_name[b], kind, source, pol, store)
        tables.append(t)
        diag["applied"].append(d)
    return CoordinatePlan(tables, diag)


def working(frame: pl.DataFrame, encoded: pl.DataFrame, modeled: Sequence[ColumnSchema],
            df: pl.DataFrame, plan: CoordinatePlan, seed: int = 0
            ) -> tuple[pl.DataFrame, pl.DataFrame, list[ColumnSchema]]:
    """The working frames with each pair replaced by its place: the place sits where the
    first half was, the second half is dropped."""
    from ectype.rng import stream

    if not plan.tables:
        return frame, encoded, list(modeled)
    cols = coordinate_columns(plan.specs)
    places = forward(df.select(cols), plan.tables, stream(seed, "coordinates", "place"))
    first = {t.spec.latitude: t.spec for t in plan.tables}
    out_cols: list[ColumnSchema] = []
    for c in modeled:
        if c.name in first:
            spec = first[c.name]
            nulls = int(places.get_column(spec.latent).is_null().sum())
            out_cols.append(place_schema(spec).model_copy(update={
                "nullable": nulls > 0, "null_fraction": float(nulls / max(df.height, 1))}))
        elif c.name not in cols:
            out_cols.append(c)
    add = [places.get_column(t.spec.latent) for t in plan.tables]
    frame = frame.with_columns(add).drop([c for c in cols if c in frame.columns])
    encoded = encoded.with_columns(add).drop([c for c in cols if c in encoded.columns])
    return frame, encoded, out_cols


__all__ = ["CoordinatePlan", "CoordinateTable", "Cells", "apply_coordinates", "array_refs",
           "check_coordinates", "coordinate_columns", "detect_pairs", "fit_cells", "fit_pair",
           "forward", "load_tables", "name_pairs", "note", "pair_problem", "place_name",
           "place_schema", "plan_coordinates", "working"]
