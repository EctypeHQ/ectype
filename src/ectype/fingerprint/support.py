"""The support layer: every minimum-support count of a fit goes through here (ADR-0029).

The disclosure policy says that every stored statistic stands for at least
``min_category_support`` (``rare_cell_min`` for cells) of something. Without a known privacy
unit that something is the row, and :class:`Support` gives exactly the results of the row
primitives of :mod:`ectype.fingerprint.disclosure`. With a unit column it is the number of
distinct units among the rows a statistic summarises; with several unit columns the smallest
of those counts; a row whose unit is null is a unit of its own.

A :class:`Support` holds the policy and dense unit codes aligned with the rows of the frame a
component fits on. :meth:`Support.take` follows a component's row masks and subsets, so the
codes stay aligned. Two ways of honouring the unit:

* **exact**: the primitives below count units (categories, discrete values, clip bounds,
  quantile grids, cells, the coarse-summary decision);
* **bounded**: :meth:`Support.bounded_policy` multiplies both minima by the rows of the
  largest unit, ``r``. A component whose rule is "every stored object stands for at least
  ``m`` rows" then stores only objects of at least ``m * r`` rows, hence of at least ``m``
  units, with no change inside it. Sound and coarse.

Every rule is applied after the row rule and can only remove, merge or move inward
(ADR-0029, section 9). Not differential privacy.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ectype.fingerprint import disclosure as D
from ectype.fingerprint.schema import DisclosurePolicySpec

__all__ = ["Support", "UnitInfo", "unit_codes", "resolve_unit_option",
           "round_sig_up", "round_sig", "size_cap", "size_trim"]

#: the words a record uses for how the unit was found (which sources a level counts:
#: ``fingerprint.levels.UNIT_SOURCES``)
SOURCE_DECLARED = "declared"
SOURCE_REFERENCE = "reference key"
SOURCE_PANEL = "confirmed panel"
SOURCE_EVENTS = "confirmed events"
SOURCE_SUGGESTED_PANEL = "suggested panel"
SOURCE_SUGGESTED_EVENTS = "suggested events"


def resolve_unit_option(value: Any) -> list[str] | None:
    """Validate a ``privacy_unit=`` value: ``None`` (no column declared), a column name or a
    list of names (kept in the order given, without repeats). It names columns and nothing
    else: how much is withheld about them is the level (``policy=``)."""
    if value is None:
        return None
    if isinstance(value, str):
        if not value:
            raise ValueError("privacy_unit must be a column name or a list of column names, "
                             "got ''")
        return [value]
    if isinstance(value, (list, tuple)):
        names: list[str] = []
        for v in value:
            if not isinstance(v, str) or not v:
                raise ValueError(f"privacy_unit columns must be names, got {v!r}")
            if v not in names:
                names.append(v)
        if not names:
            raise ValueError("privacy_unit=[] names no column")
        return names
    raise ValueError(f"privacy_unit must be a column name or a list of column names, got "
                     f"{type(value).__name__}")


def unit_codes(series: Any) -> np.ndarray:
    """Dense integer codes of a unit column (polars Series): equal values share a code, and
    every null gets a code of its own (a row without a unit is a unit of its own)."""
    import polars as pl

    s = series
    if s.dtype.is_float():
        s = s.fill_nan(None)
    nulls = s.is_null().to_numpy()
    if s.dtype in (pl.Categorical,) or isinstance(s.dtype, pl.Enum):
        s = s.cast(pl.String)
    codes = np.zeros(s.len(), dtype=np.int64)
    if (~nulls).any():
        codes[~nulls] = s.filter(~pl.Series(nulls)).rank("dense").cast(pl.Int64).to_numpy() - 1
    top = int(codes[~nulls].max()) + 1 if (~nulls).any() else 0
    codes[nulls] = top + np.arange(int(nulls.sum()), dtype=np.int64)
    return codes


def size_cap(sizes: np.ndarray, minimum: int) -> int | None:
    """``c``, the number of rows of the ``minimum``-th largest unit (``sizes``: rows per unit);
    ``None`` with fewer units than the minimum."""
    s = np.asarray(sizes)
    s = s[s > 0]
    m = max(int(minimum), 1)
    if s.size < m:
        return None
    return int(np.sort(s)[::-1][m - 1])


def size_trim(units: np.ndarray, minimum: int, seed: int, *, keys: Sequence[Any],
              times: np.ndarray | None = None) -> np.ndarray:
    """The rows a fit keeps under the size rule (ADR-0029): of every unit with more rows than
    ``c`` (:func:`size_cap`), ``c`` rows drawn at random; every other row. ``units``: one code
    per row, or one column per unit column (each column is capped in turn until none exceeds
    its own ``c``); ``keys``: per unit column, the column's values aligned with the rows
    (polars Series or arrays). Fewer units than the minimum: every row is kept (nothing can be
    stored then, and the record stores no size). A boolean mask aligned with the rows.

    Each unit draws from a stream of its own, ``rng.stream(seed, "privacy_unit", "size",
    column, value, round)``, keyed by the unit's own value (as text) and not by its code: a
    code is a rank among the units present and shifts when another unit appears or goes,
    a value does not. The draw permutes the unit's rows in the order they come in the table,
    so the rows kept of one unit depend on its own rows only, never on the other units.

    ``times`` (one number per row, NaN for none): the rows have an order that a later stage
    reads (a confirmed time column). A unit then keeps ``c`` rows that follow each other in
    time, from a drawn start: rows left out in between would put events side by side that
    never were (A, B, C read as A, C), and gaps into a series."""
    from ectype.rng import stream

    u = np.asarray(units)
    if u.ndim == 1:
        u = u[:, None]
    keep = np.ones(u.shape[0], dtype=bool)
    if u.shape[0] == 0 or int(minimum) <= 1:
        return keep
    if len(keys) != u.shape[1]:
        raise ValueError("size_trim needs one key column per unit column")
    texts = [np.asarray([None if v is None else str(v) for v in
                         (k.to_list() if hasattr(k, "to_list") else list(k))], dtype=object)
             for k in keys]
    for rnd in range(16):                        # (a fixed point: rows only ever leave)
        changed = False
        for j in range(u.shape[1]):
            idx = np.flatnonzero(keep)
            codes = u[idx, j]
            sizes = np.bincount(codes)
            c = size_cap(sizes, minimum)
            if c is None:
                continue
            over = np.flatnonzero(sizes > c)
            if over.size == 0:
                continue
            order = np.argsort(codes, kind="stable")
            starts = np.searchsorted(codes[order], over, side="left")
            for code, start in zip(over.tolist(), starts.tolist()):
                rows = idx[order[start:start + int(sizes[code])]]   # in table order
                value = texts[j][rows[0]]
                rng = stream(int(seed), "privacy_unit", "size", f"column:{j}",
                             f"value:{value}", int(rnd))
                if times is None:
                    drop = rng.permutation(rows.size)[c:]
                else:
                    # (ties and rows without a time in table order, the latter last)
                    first = int(rng.integers(0, rows.size - c + 1))
                    by_time = np.argsort(np.asarray(times)[rows], kind="stable")
                    drop = np.delete(by_time, np.s_[first:first + c])
                keep[rows[drop]] = False
            changed = True
        if not changed:
            break
    return keep


def round_sig(x: float, digits: int = 2) -> int:
    """``x`` rounded to ``digits`` significant digits (an integer)."""
    if x <= 0:
        return 0
    step = 10 ** max(int(math.floor(math.log10(x))) + 1 - digits, 0)
    return int(round(x / step) * step)


def round_sig_up(x: float, digits: int = 2) -> int:
    """``x`` rounded up to ``digits`` significant digits (an integer)."""
    if x <= 0:
        return 0
    step = 10 ** max(int(math.floor(math.log10(x))) + 1 - digits, 0)
    return int(math.ceil(x / step) * step)


@dataclass
class UnitInfo:
    """How the unit of a fit was found, and what it counted (``manifest.diagnostics
    ["privacy_unit"]``)."""

    columns: list[str]
    source: str
    units: int = 0                    # distinct units (the smallest count over the columns)
    rows_per_unit: float = 0.0        # median rows per unit (of the column with fewest units)
    largest_unit_rows: int = 0        # rows of the largest unit (largest over the columns)
    one_row_each: bool = False        # every unit has one row: counted as rows
    coarsened: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    #: the cost figures: rows of category cells and those whose label the unit rule pooled
    #: (only where the pooled rows come from at least the minimum of units), quantile
    #: intervals the level's grid allows and those stored; each stored object counted once
    label_rows: int = 0
    pooled_label_rows: int = 0
    grid_full: int = 0
    grid_kept: int = 0
    seen: set[Any] = field(default_factory=set)

    def tally(self, kind: str, n: int = 1) -> None:
        if n:
            self.coarsened[kind] = self.coarsened.get(kind, 0) + int(n)

    def once(self, key: Any) -> bool:
        """True the first time ``key`` is seen (an object fitted twice is counted once)."""
        if key in self.seen:
            return False
        self.seen.add(key)
        return True

    def record(self, policy: DisclosurePolicySpec) -> dict[str, Any]:
        m = int(policy.min_category_support)
        below = bool(self.units < m) if not self.one_row_each else False
        out: dict[str, Any] = {
            "columns": list(self.columns), "source": self.source,
            # (fewer units than the minimum: a count below it, stored as none)
            "units": None if below else round_sig(self.units),
            "rows_per_unit": None if below else round_sig(self.rows_per_unit),
            # (the size rule: after the trim at the door the largest unit holds c rows, the
            # rows of the m-th largest unit, which m units hold; with fewer units than the
            # minimum no size is stored)
            "largest_unit_rows": None if below else round_sig_up(self.largest_unit_rows),
            # (what the level withheld beyond the row rule, by kind: stored counts, so a kind
            # with fewer than the minimum is not listed)
            "withheld": {k: int(v) for k, v in sorted(self.coarsened.items()) if v >= m},
            "cost": {
                "pooled_label_share": (round(self.pooled_label_rows / self.label_rows, 2)
                                       if self.label_rows and self.pooled_label_rows
                                       else (0.0 if self.label_rows else None)),
                "grid_intervals": ([int(self.grid_kept), int(self.grid_full)]
                                   if self.grid_full else None),
            },
            "below_minimum": below,
            # (the units trimmed to c rows are at most m - 1: a count below the minimum,
            # stored as none)
            "trimmed_units": None,
        }
        if self.one_row_each:
            out["counted_as"] = "rows (one row per unit)"
            out.pop("trimmed_units")
        else:
            out["bounded_minimum"] = (None if below else
                                      int(max(1, m) * max(1, self.largest_unit_rows))
                                      if m > 1 else m)
        if self.notes:
            out["notes"] = list(self.notes)
        return out


def _distinct(a: np.ndarray) -> np.ndarray:
    """The sorted distinct values of an integer array: ``np.unique(a)`` by a plain sort (the
    hash path of ``np.unique`` is many times slower on these arrays)."""
    s = np.sort(np.asarray(a).ravel())
    if s.size < 2:
        return s
    return s[np.concatenate(([True], s[1:] != s[:-1]))]


def _as_2d(units: np.ndarray) -> np.ndarray:
    u = np.asarray(units)
    if u.ndim == 1:
        u = u[:, None]
    out = np.empty(u.shape, dtype=np.int64)
    for j in range(u.shape[1]):
        out[:, j] = np.unique(u[:, j], return_inverse=True)[1].ravel()
    return out


class Support:
    """The policy plus unit codes aligned with the rows of a frame (see the module doc).

    ``Support(policy)`` counts rows. ``Support(policy, units=codes)`` counts distinct units
    (``codes``: one integer per row, or one column per unit column). A layout in which every
    unit has one row, or a policy whose minima are 1, counts rows: the results are then those
    of the row primitives exactly."""

    def __init__(self, policy: DisclosurePolicySpec, units: np.ndarray | None = None,
                 info: UnitInfo | None = None) -> None:
        self.policy = policy
        self.info = info
        self.units: np.ndarray | None = None
        self._r = 1
        if units is not None and np.asarray(units).size:
            u = _as_2d(units)
            sizes = [np.bincount(u[:, j]) for j in range(u.shape[1])]
            self._r = int(max(int(np.max(s)) for s in sizes))
            if self._r > 1 and (int(policy.min_category_support) > 1
                                or int(policy.rare_cell_min) > 1):
                self.units = u

    # -- shape ---------------------------------------------------------------------------------
    @classmethod
    def rows(cls, policy: DisclosurePolicySpec) -> Support:
        return cls(policy)

    @property
    def counts_units(self) -> bool:
        """Whether counts are distinct units (otherwise rows)."""
        return self.units is not None

    @property
    def minimum(self) -> int:
        """The policy's ``min_category_support``, in units when a unit is in force."""
        return int(self.policy.min_category_support)

    @property
    def cell_minimum(self) -> int:
        """The policy's ``rare_cell_min``, in units when a unit is in force."""
        return int(self.policy.rare_cell_min)

    @property
    def largest_unit_rows(self) -> int:
        return self._r if self.units is not None else 1

    def take(self, rows: Any) -> Support:
        """The support of a subset of the rows: a boolean mask or integer positions."""
        if self.units is None:
            return self
        out = Support.__new__(Support)
        out.policy, out.info, out._r = self.policy, self.info, self._r
        out.units = self.units[np.asarray(rows)]
        return out

    def silent(self) -> Support:
        """The same support without its record: for fits whose result is not stored (model
        selection, bootstrap resamples), so the record counts each stored object once."""
        if self.info is None:
            return self
        out = Support.__new__(Support)
        out.policy, out.info, out._r, out.units = self.policy, None, self._r, self.units
        return out

    def with_policy(self, policy: DisclosurePolicySpec) -> Support:
        """The same units under another policy."""
        out = Support.__new__(Support)
        out.policy, out.info, out._r, out.units = policy, self.info, self._r, self.units
        if int(policy.min_category_support) <= 1 and int(policy.rare_cell_min) <= 1:
            out.units = None
        return out

    def bounded_policy(self) -> DisclosurePolicySpec:
        """The policy with both minima multiplied by the rows of the largest unit: a component
        whose stored objects each stand for that many rows stores only objects of at least the
        minimum of units (module doc). The policy itself when rows count."""
        if self.units is None:
            return self.policy
        r = int(self._r)
        return self.policy.model_copy(update={
            "min_category_support": int(self.policy.min_category_support) * r,
            "rare_cell_min": int(self.policy.rare_cell_min) * r})

    def tally(self, kind: str, n: int = 1) -> None:
        """Count objects the row rule would have stored and the unit rule did not."""
        if self.info is not None:
            self.info.tally(kind, n)

    # -- counting -----------------------------------------------------------------------------
    def unit_count(self, mask: np.ndarray | None = None) -> int:
        """Distinct units (rows without a unit) among the rows of ``mask`` (all rows)."""
        if self.units is None:
            if mask is None:
                return -1
            m = np.asarray(mask)
            return int(m.sum()) if m.dtype == bool else int(m.size)
        u = self.units if mask is None else self.units[np.asarray(mask)]
        if u.shape[0] == 0:
            return 0
        return int(min(_distinct(u[:, j]).size for j in range(u.shape[1])))

    # -- the forms of ADR-0031, in units ------------------------------------------------------
    @property
    def count_minimum(self) -> int:
        """``disclosure.count_minimum``: the fewest rows, and units where they count, that
        decide anything."""
        return D.count_minimum(self.policy)

    def few(self, mask: np.ndarray) -> bool:
        """``disclosure.few`` of the rows of the boolean ``mask``: fewer rows than the count
        minimum, or rows of fewer units than it (the third form)."""
        m = np.asarray(mask, dtype=bool)
        n = int(np.count_nonzero(m))
        if D.few(n, self.policy):
            return True
        if n > (self.count_minimum - 1) * int(self._r):
            return False              # (no unit holds more than r rows: at least m units)
        return self.units is not None and self.unit_count(m) < self.count_minimum

    def stored_count(self, mask: np.ndarray, total: float) -> int:
        """``disclosure.stored_count`` of the rows of ``mask`` out of ``total``; with a unit,
        rows of fewer units than the minimum are none, and a complement of fewer units than
        the minimum makes the count the total. What is stored is a multiple of the minimum of
        rows, as the row rule stores it."""
        m = np.asarray(mask, dtype=bool)
        if self.units is not None:
            if self.few(m):
                return 0
            if self.few(~m):
                return int(round(float(total)))
        return D.stored_count(int(np.count_nonzero(m)), total, self.policy)

    def stored_share(self, mask: np.ndarray, total: float) -> float:
        """``disclosure.stored_share`` with :meth:`stored_count`."""
        t = float(total)
        return D.coarsen(self.stored_count(mask, t) / t, self.policy) if t > 0 else 0.0

    def rank_range(self, values: np.ndarray) -> tuple[float, float] | None:
        """The range the finite ``values`` (aligned with the support's rows) keep when the
        values of the ``m - 1`` most extreme units on each side count by rank only (ADR-0031,
        fourth form, in units): the ``m``-th smallest of the units' minima and the ``m``-th
        largest of their maxima; the middle value twice where these cross, as for fewer than
        ``2 m - 1`` rows. ``None`` when rows count, and with fewer units than the minimum."""
        v = np.asarray(values, dtype=np.float64)
        if self.units is None or v.size == 0:
            return None
        lo, hi = self._unit_bounds(v, self.units, self.count_minimum)
        if lo is None or hi is None:
            return None
        if lo > hi:
            lo = hi = float(np.sort(v)[(v.size - 1) // 2])
        return float(lo), float(hi)

    def rank_only(self, values: np.ndarray) -> np.ndarray:
        """``disclosure.rank_only`` of finite ``values`` (aligned with the support's rows);
        with a unit, brought in to :meth:`rank_range` as well. With fewer units than the
        minimum in all, the row rule alone (ADR-0029: such a fit stores coarse summaries only,
        and says so)."""
        v = np.asarray(values, dtype=np.float64)
        ranked = D.rank_only(v, self.policy)
        within = self.rank_range(v)
        return ranked if within is None else np.clip(ranked, *within)

    def per_code(self, codes: np.ndarray, n_codes: int) -> np.ndarray:
        """Support of each code ``0 .. n_codes - 1`` of ``codes`` (aligned with the rows;
        negative codes are ignored): rows, or distinct units."""
        c = np.asarray(codes).astype(np.int64, copy=False)
        ok = c >= 0
        if self.units is None:
            return np.bincount(c[ok], minlength=n_codes)[:n_codes]
        best: np.ndarray | None = None
        for j in range(self.units.shape[1]):
            u = self.units[ok, j]
            nu = int(u.max()) + 1 if u.size else 1
            pairs = _distinct(c[ok] * nu + u)
            cnt = np.bincount(pairs // nu, minlength=n_codes)[:n_codes]
            best = cnt if best is None else np.minimum(best, cnt)
        return best if best is not None else np.zeros(n_codes, dtype=np.int64)

    def per_cell(self, a: np.ndarray, b: np.ndarray, na: int, nb: int) -> np.ndarray:
        """Support of every cell ``(a, b)`` (codes aligned with the rows; negative ignored)."""
        a = np.asarray(a).astype(np.int64, copy=False)
        b = np.asarray(b).astype(np.int64, copy=False)
        code = np.where((a >= 0) & (b >= 0), a * nb + b, -1)
        return self.per_code(code, na * nb).reshape(na, nb)

    def per_value(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(distinct values, rows, support)`` of the finite ``values`` (aligned with the
        rows)."""
        v = np.asarray(values, dtype=np.float64)
        ok = np.isfinite(v)
        uniq, inv, rows = np.unique(v[ok], return_inverse=True, return_counts=True)
        if self.units is None:
            return uniq, rows, rows
        sup = self.take(ok).per_code(inv.ravel(), uniq.size)
        return uniq, rows, sup

    def per_label(self, row_labels: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Support of each of ``labels`` among rows whose label is ``row_labels`` (strings)."""
        lab = np.asarray(labels).astype(str)
        rl = np.asarray(row_labels).astype(str)
        if lab.size == 0 or rl.size == 0:
            return self.per_code(np.full(rl.size, -1, dtype=np.int64), lab.size)
        # (vectorised lookup: a repeated label takes its last position, as a dict would)
        order = np.argsort(lab, kind="stable")
        ordered = lab[order]
        pos = np.searchsorted(ordered, rl, side="right") - 1
        safe = np.maximum(pos, 0)
        hit = (pos >= 0) & (ordered[safe] == rl)
        codes = np.where(hit, order[safe], -1).astype(np.int64)
        return self.per_code(codes, lab.size)

    # -- primitives --------------------------------------------------------------------------
    def pool_categories(self, labels: np.ndarray, counts: np.ndarray, *,
                        row_labels: np.ndarray | None = None, total: float | None = None
                        ) -> tuple[np.ndarray, np.ndarray, int]:
        """``disclosure.pool_categories``; with a unit, a label is kept only when the minimum
        of units holds it. ``row_labels`` are the rows' labels (strings), aligned with the
        support's rows."""
        if self.units is None or row_labels is None:
            return D.pool_categories(labels, counts, self.policy, total=total)
        lab = np.asarray(labels).astype(str)
        sup = self.per_label(row_labels, lab)
        ok = sup >= self.minimum
        # a pool that fewer than the minimum of units hold is none (ADR-0031 in units)
        kept = lab[ok & (np.asarray(counts) >= self.minimum) & (lab != D.OTHER)]
        rest = ~np.isin(np.asarray(row_labels).astype(str), kept)
        out = D.pool_categories_where(lab, counts, self.policy, ok, total=total,
                                      pool_eligible=not self.few(rest))
        base = D.pool_categories(lab, counts, self.policy, total=total)
        self.tally("categories", int(out[2]) - int(base[2]))
        info = self.info
        if info is not None and info.once(("labels", lab.tobytes(),
                                           np.asarray(counts).tobytes())):
            # (the cost figure: rows whose label the row rule keeps and the unit rule pools,
            # counted only when they come from at least the minimum of units)
            newly = sorted((set(base[0].tolist()) - set(out[0].tolist())) - {D.OTHER})
            rl = np.asarray(row_labels).astype(str)
            rows = np.isin(rl, np.asarray(newly, dtype=str)) if newly else np.zeros(rl.size, bool)
            info.label_rows += int(rl.size)
            if rows.any() and self.unit_count(rows) >= self.minimum:
                info.pooled_label_rows += int(rows.sum())
        return out

    def eligible_values(self, values: np.ndarray, minimum: int | None = None
                        ) -> tuple[np.ndarray, np.ndarray]:
        """``(distinct finite values, whether the minimum of units holds each)``; with rows,
        every value is eligible (the caller's own row rule decides)."""
        uniq, rows, sup = self.per_value(values)
        if self.units is None:
            return uniq, np.ones(uniq.size, dtype=bool)
        m = self.minimum if minimum is None else int(minimum)
        return uniq, sup >= m

    def consecutive_groups(self, values: np.ndarray, distinct: np.ndarray) -> list[list[int]]:
        """Consecutive runs of the sorted ``distinct`` values of ``values`` (aligned with the
        rows), each held by at least the minimum of rows and of units; a short last run joins
        the one before. The discrete model stores one value per run when no single value has
        the support."""
        m = max(1, self.minimum)
        v = np.asarray(values, dtype=np.float64)
        idx = np.searchsorted(distinct, v)
        order = np.argsort(idx, kind="stable")
        groups: list[list[int]] = [[]]
        counts = np.bincount(idx, minlength=distinct.size)
        if self.units is None:
            acc = 0
            for i, c in enumerate(counts):
                groups[-1].append(i)
                acc += int(c)
                if acc >= m:
                    groups.append([])
                    acc = 0
        else:
            k = self.units.shape[1]
            us = self.units[order]
            starts = np.concatenate([[0], np.cumsum(counts)])
            seen: list[set[int]] = [set() for _ in range(k)]
            acc = 0
            for i in range(distinct.size):
                groups[-1].append(i)
                block = us[starts[i]:starts[i + 1]]
                for j in range(k):
                    seen[j].update(block[:, j].tolist())
                acc += int(counts[i])
                if acc >= m and min(len(x) for x in seen) >= m:
                    groups.append([])
                    acc = 0
                    seen = [set() for _ in range(k)]
        if not groups[-1]:
            groups.pop()
        if len(groups) > 1:
            last = groups[-1]
            rows_last = int(counts[last].sum())
            short = rows_last < m
            if self.units is not None and not short:
                mask = np.isin(idx, last)
                short = self.unit_count(mask) < m
            if short:
                groups.pop()
                groups[-1].extend(last)
        return groups

    def remainder(self, units: int, legacy: float) -> float:
        """The mass a pooled remainder of suppressed cells is stored with: every component
        that pools a remainder asks here (ADR-0029). Counting rows: ``legacy``, the
        component's own row rule (which ADR-0031 sets). With a unit: a remainder that fewer
        than ``rare_cell_min`` units hold is dropped (0): never rounded up, never spread over
        cells the entry does not store."""
        if self.units is None:
            return float(legacy)
        if int(units) < self.cell_minimum:
            self.tally("remainders")
            return 0.0
        return float(legacy)

    def suppress_counts(self, counts: np.ndarray, cell_support: np.ndarray | None = None
                        ) -> np.ndarray:
        """``disclosure.suppress_counts``; with a unit, a cell also needs ``rare_cell_min``
        units (``cell_support``, from :meth:`per_cell`)."""
        c = D.suppress_counts(counts, self.policy)
        if self.units is not None and cell_support is not None:
            low = (np.asarray(cell_support) < self.cell_minimum) & (c > 0)
            self.tally("cells", int(low.sum()))
            c[low] = 0
        return c

    def clip_bounds(self, values: np.ndarray) -> tuple[float, float]:
        """``disclosure.clip_bounds``; with a unit, each bound moves inward until at least the
        minimum of units hold a value at or beyond it. ``(nan, nan)`` when no value has that
        many units on both sides: then no bound is stored."""
        v = np.asarray(values, dtype=float)
        base = D.clip_bounds(v, self.policy)
        if self.units is None:
            return base
        ok = np.isfinite(v)
        if not ok.any():
            return base
        lo, hi = self._unit_bounds(v[ok], self.units[ok])
        b_lo, b_hi = base
        n_lo = max(b_lo, lo) if lo is not None else None
        n_hi = min(b_hi, hi) if hi is not None else None
        if n_lo is None or n_hi is None or n_lo > n_hi:
            # no value has the minimum of units at or beyond it on both sides (fewer units
            # than the minimum, or units in disjoint ranges): no bound can be stored
            self.tally("clip_bounds", 2)
            return float("nan"), float("nan")
        out_lo = inward_bound(n_lo, self.policy, up=True) if n_lo != b_lo else b_lo
        out_hi = inward_bound(n_hi, self.policy, up=False) if n_hi != b_hi else b_hi
        out_lo, out_hi = min(out_lo, n_hi), max(out_hi, n_lo)
        if out_lo > out_hi:
            out_lo = out_hi = n_lo
        self.tally("clip_bounds", int(out_lo != b_lo) + int(out_hi != b_hi))
        return float(out_lo), float(out_hi)

    def _unit_bounds(self, v: np.ndarray, u: np.ndarray, minimum: int | None = None
                     ) -> tuple[float | None, float | None]:
        """The smallest lower and the largest upper bound that the minimum of units reach:
        the m-th smallest of the units' minima and the m-th largest of their maxima (the most
        restrictive over unit columns). ``None`` when fewer units than the minimum."""
        m = max(1, self.minimum if minimum is None else int(minimum))
        lo: float | None = -math.inf
        hi: float | None = math.inf
        for j in range(u.shape[1]):
            codes = u[:, j]
            n_u = int(codes.max()) + 1
            mins = np.full(n_u, np.inf)
            maxs = np.full(n_u, -np.inf)
            np.minimum.at(mins, codes, v)
            np.maximum.at(maxs, codes, v)
            present = np.isfinite(mins)
            mins, maxs = np.sort(mins[present]), np.sort(maxs[present])[::-1]
            if mins.size < m:
                return None, None
            lo = max(lo, float(mins[m - 1])) if lo is not None else None
            hi = min(hi, float(maxs[m - 1])) if hi is not None else None
        return lo, hi

    def quantile_levels(self, values: np.ndarray, rows: int | None = None) -> np.ndarray:
        """``disclosure.quantile_levels`` for the finite ``values``; with a unit, the row
        grid's levels thinned (ADR-0029, section 4): the outer levels move inward until each
        tail holds the minimum of units, then a level is kept only when the rows between it
        and the last kept level come from that many units; a short last interval is merged
        into the one before. A subset of the row grid's levels. ``rows``: the count that sizes
        the row grid (the stored count of a column's filled rows, ADR-0031) in place of the
        number of values."""
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)] if self.units is None else v
        if self.units is None:
            return D.quantile_levels(int(v.size) if rows is None else int(rows), self.policy)
        ok = np.isfinite(v)
        levels = D.quantile_levels(int(ok.sum()) if rows is None else int(rows), self.policy)
        kept = self._thin(v[ok], self.units[ok], levels)
        info = self.info
        if info is not None and info.once(("grid", v.tobytes())):
            # (each grid counted once, however often a fit asks for it)
            info.tally("quantile_levels", int(levels.size - kept.size))
            info.grid_full += max(int(levels.size) - 1, 0)
            info.grid_kept += max(int(kept.size) - 1, 0)
        return kept

    def clip_levels(self, values: np.ndarray, rows: int | None = None
                    ) -> tuple[float, float]:
        """``disclosure.support_clip_levels``; with a unit, the outer levels of the thinned
        grid (both at the median level when none is left)."""
        v = np.asarray(values, dtype=float)
        n = int(np.isfinite(v).sum()) if rows is None else int(rows)
        if self.units is None:
            return D.support_clip_levels(n, self.policy)
        kept = self.quantile_levels(v, rows)
        if kept.size < 2:
            return 0.5 - D._MIN_LEVEL_GAP, 0.5 + D._MIN_LEVEL_GAP
        return float(kept[0]), float(kept[-1])

    def needs_coarse_summary(self, values: np.ndarray, rows: int | None = None) -> bool:
        """``disclosure.needs_coarse_summary``; with a unit, also when the thinned grid keeps
        fewer than two intervals (three levels). A thinned grid of two or more intervals is
        kept even when its outer levels lie beyond the row rule's summary level
        (``disclosure.SUMMARY_CLIP_LEVEL``): each of its intervals and tails holds the
        minimum of units, and its levels are a subset of the row grid's (ADR-0029)."""
        v = np.asarray(values, dtype=float)
        n = int(np.isfinite(v).sum()) if rows is None else int(rows)
        if D.needs_coarse_summary(n, self.policy):
            return True
        if self.units is None:
            return False
        lo, hi = self.policy.tail_clip
        if lo <= 0.0 and hi >= 1.0:
            return False
        kept = self.quantile_levels(v, rows)
        return bool(kept.size < 3)

    def _thin(self, v: np.ndarray, u: np.ndarray, levels: np.ndarray) -> np.ndarray:
        m = max(1, self.minimum)
        n = v.size
        if n == 0 or levels.size == 0:
            return levels[:0]
        order = np.argsort(v, kind="stable")
        us = u[order]
        vs = v[order]
        # the rows each stored quantile delimits, on the values as stored (rounded to the
        # policy's digits): an interval holds the rows between its two quantiles, both ends
        # included; a tail the rows at or beyond its quantile
        q = np.maximum.accumulate(D.coarsen_array(np.quantile(vs, levels), self.policy))
        lo_r = np.searchsorted(vs, q, side="left").astype(np.int64)
        hi_r = (np.searchsorted(vs, q, side="right") - 1).astype(np.int64)
        lo_r = np.minimum(lo_r, n - 1)
        hi_r = np.maximum(hi_r, 0)
        k = us.shape[1]
        r = max(int(self._r), 1)

        def units(a: int, b: int) -> int:
            """distinct units (smallest over columns) among sorted rows a..b inclusive"""
            if b < a:
                return 0
            if b - a + 1 >= m * r:
                return m           # (at least m units: no unit holds more than r rows)
            return int(min(_distinct(us[a:b + 1, j]).size for j in range(k)))

        # the outer levels: the clip rule (at least m units at or beyond)
        first = next((i for i in range(levels.size) if units(0, int(hi_r[i])) >= m), None)
        last = next((i for i in range(levels.size - 1, -1, -1)
                     if units(int(lo_r[i]), n - 1) >= m), None)
        if first is None or last is None or first >= last:
            return levels[:0]
        kept = [first]
        # walk the rows once per unit column, counting units since the last kept level
        seen = np.zeros((k, int(us.max()) + 1), dtype=bool)
        touched: list[np.ndarray] = []
        count = np.zeros(k, dtype=np.int64)
        start = int(lo_r[first])
        added_to = start - 1

        def reset(from_row: int) -> None:
            nonlocal added_to
            for t in touched:
                seen[np.arange(k)[:, None], t.T] = False
            touched.clear()
            count[:] = 0
            added_to = from_row - 1

        def add(to_row: int) -> None:
            nonlocal added_to
            if to_row <= added_to:
                return
            block = us[added_to + 1:to_row + 1]
            for j in range(k):
                fresh = _distinct(block[:, j])
                fresh = fresh[~seen[j, fresh]]
                seen[j, fresh] = True
                count[j] += fresh.size
            touched.append(block)
            added_to = to_row

        reset(start)
        for t in range(first + 1, last + 1):
            if int(hi_r[t]) - start + 1 >= m * r:
                # (at least m * r rows since the last kept level: at least m units, since no
                # unit holds more than r rows; the same decision as counting them)
                kept.append(t)
                start = int(lo_r[t])
                reset(start)
                continue
            add(int(hi_r[t]))
            if int(np.min(count)) >= m:
                kept.append(t)
                start = int(lo_r[t])
                reset(start)
        if kept[-1] != last:
            if len(kept) > 1:
                kept[-1] = last          # a short last interval joins the one before
            else:
                kept.append(last)
        if len(kept) == 2 and units(int(lo_r[kept[0]]), int(hi_r[kept[1]])) < m:
            return levels[:0]
        return levels[np.asarray(kept, dtype=np.int64)]


def coarse(x: float, policy: DisclosurePolicySpec) -> float:
    """A value rounded to at most 3 significant digits (the coarse summary's precision)."""
    pol = policy.model_copy(update={"significant_digits": min(policy.significant_digits, 3)})
    return float(D.coarsen(float(x), pol))


def inward_bound(x: float, policy: DisclosurePolicySpec, *, up: bool) -> float:
    """``x`` rounded to the policy's significant digits, never outward: a lower bound is
    rounded up, an upper bound down."""
    c = float(D.coarsen(float(x), policy))
    if c == x or not math.isfinite(x) or x == 0:
        return c
    step = 10.0 ** (math.floor(math.log10(abs(x))) - policy.significant_digits + 1)
    if up and c < x:
        c = float(D.coarsen(c + step, policy))
    elif not up and c > x:
        c = float(D.coarsen(c - step, policy))
    return c


def unit_support(policy: DisclosurePolicySpec, frame: Any, columns: Sequence[str],
                 source: str) -> Support:
    """The support of a fit whose unit is ``columns`` of ``frame`` (polars, rows aligned with
    the fit), with its :class:`UnitInfo`."""
    codes = np.column_stack([unit_codes(frame.get_column(c)) for c in columns])
    info = UnitInfo(columns=list(columns), source=source)
    counts = [np.bincount(codes[:, j]) for j in range(codes.shape[1])]
    j_min = int(np.argmin([c.size for c in counts]))
    info.units = int(counts[j_min].size)
    info.rows_per_unit = float(np.median(counts[j_min])) if counts[j_min].size else 0.0
    info.largest_unit_rows = (int(max(int(np.max(c)) for c in counts)) if frame.height
                              else 0)
    info.one_row_each = info.largest_unit_rows <= 1
    return Support(policy, units=None if info.one_row_each else codes, info=info)
