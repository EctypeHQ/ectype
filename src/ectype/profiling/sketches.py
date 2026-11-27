"""Mergeable streaming sketches for out-of-core profiling (M32).

Every sketch here has bounded memory, an ``update(array)`` that consumes one batch at a time,
and a ``merge(other)`` that combines two sketches built over disjoint parts of the data (in any
order, e.g. one per file, partition or worker). Together they let the coordinator profile a
source that does not fit in RAM:

* :class:`QuantileSketch` - a KLL sketch (Karnin, Lang & Liberty 2016) in numpy. Rank error is
  about ``1.7 / k`` in the worst case and well under that typically (the default ``k=800``
  gives about 0.2-0.35% on 1e6 values).
* :class:`HyperLogLog` - distinct counts, standard error ``1.04 / sqrt(2**p)`` (1.6% at p=12).
* :class:`Moments` - exact count, mean, variance, skewness and kurtosis (Welford / Pebay
  pairwise update, mergeable), plus min/max.
* :class:`FrequencySketch` - count-min sketch plus a bounded heavy-hitter candidate set for
  categorical top-k.

:func:`stream_profile` drives them over a Parquet/CSV file (pyarrow dataset batches, one pass)
or a polars ``LazyFrame`` and returns one :class:`ColumnSketch` per column.
:func:`empirical_spec_from_sketch` turns a numeric column sketch into a ``ModelSpec`` for the
registered ``"empirical"`` marginal, with exactly the levels, arrays and params that
``EmpiricalMarginal.fit`` would store.

Larger-than-RAM sources
-----------------------
Memory use is ``O(batch_size * n_columns)`` for the batch in flight plus a few KB to a few
hundred KB per column for the sketches; it does not grow with the number of rows. A coordinator
can therefore (1) call ``stream_profile`` on the full source to get exact row/null counts,
moments, distinct counts, top-k categories and quantile grids; (2) build ``empirical``
marginals with :func:`empirical_spec_from_sketch`; and (3) fit the dependence structure
(joint model), which needs rows, on a bounded uniform sample (e.g. ``io.sql.read_sql(...,
sample_rows=...)``). Because sketches merge, a partitioned source can be profiled with one
``stream_profile`` call per partition (in separate processes if wanted) and the per-column
sketches combined with ``ColumnSketch.merge``.

Determinism: the KLL compactor offsets come from ``rng.stream(seed, "kll")``, so the same input
batches in the same order give the same sketch. String hashing uses polars' ``Series.hash``
with fixed seeds; it is stable within a polars version, so only merge string sketches built
under the same engine environment (numeric hashing is pure numpy and fully stable).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import (
    coarsen_array,
    quantile_levels,
    resolve_policy,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, ModelSpec
from ectype.rng import stream
from ectype.types import LogicalType

__all__ = [
    "ColumnSketch",
    "FrequencySketch",
    "HyperLogLog",
    "Moments",
    "QuantileSketch",
    "empirical_spec_from_sketch",
    "hash64",
    "stream_profile",
]

_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


# ---------------------------------------------------------------------------------------------
# hashing
# ---------------------------------------------------------------------------------------------


def _splitmix64(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def hash64(values: Any) -> np.ndarray:
    """64-bit hashes of the non-null values of ``values`` (numpy array or polars Series).

    Numbers hash by their float64 bit pattern (so ``1`` and ``1.0`` collide, ``-0.0 == 0.0``);
    everything else hashes by its string form via polars.
    """
    s = values if isinstance(values, pl.Series) else pl.Series("v", values)
    s = s.drop_nulls()
    if s.dtype.is_numeric() or s.dtype == pl.Boolean:
        a = s.cast(pl.Float64).to_numpy().astype(np.float64)
        a = a[~np.isnan(a)] + 0.0  # -0.0 -> 0.0
        return _splitmix64(a.view(np.uint64))
    h = s.cast(pl.String).hash(0x5EED)
    return _splitmix64(h.to_numpy().astype(np.uint64))


# ---------------------------------------------------------------------------------------------
# quantiles: KLL
# ---------------------------------------------------------------------------------------------


class QuantileSketch:
    """KLL quantile sketch over float64 values (non-finite values are ignored).

    Level ``h`` holds items of weight ``2**h``. Level capacities decay geometrically by ``c``
    from the top, so memory is ``O(k)`` items (about ``k / (1 - c)`` plus ``2`` per level).
    """

    def __init__(self, k: int = 800, *, c: float = 2.0 / 3.0, seed: int = 0) -> None:
        if k < 8:
            raise ValueError(f"k must be >= 8, got {k}")
        self.k = int(k)
        self.c = float(c)
        self.seed = int(seed)
        self.n = 0
        self.min = math.inf
        self.max = -math.inf
        self.levels: list[np.ndarray] = [np.empty(0, dtype=np.float64)]
        self._compactions = 0

    def _capacity(self, h: int) -> int:
        depth = len(self.levels) - 1 - h
        return max(2, int(math.ceil(self.k * self.c ** depth)))

    def _compact(self) -> None:
        h = 0
        while h < len(self.levels):
            lv = self.levels[h]
            if lv.size > self._capacity(h):
                if h + 1 == len(self.levels):
                    self.levels.append(np.empty(0, dtype=np.float64))
                lv = np.sort(lv, kind="stable")
                keep = lv[:1] if lv.size % 2 else lv[:0]
                body = lv[1:] if lv.size % 2 else lv
                off = int(stream(self.seed, "kll", self._compactions).integers(0, 2))
                self._compactions += 1
                self.levels[h] = keep
                self.levels[h + 1] = np.concatenate([self.levels[h + 1], body[off::2]])
                h = 0 if h == 0 else h - 1  # capacities shift when a level is added
                continue
            h += 1

    def update(self, values: Any) -> QuantileSketch:
        a = np.asarray(values, dtype=np.float64).ravel()
        a = a[np.isfinite(a)]
        if a.size == 0:
            return self
        self.n += int(a.size)
        self.min = min(self.min, float(a.min()))
        self.max = max(self.max, float(a.max()))
        self.levels[0] = np.concatenate([self.levels[0], a])
        self._compact()
        return self

    def merge(self, other: QuantileSketch) -> QuantileSketch:
        """Absorb ``other`` (in place); returns ``self``."""
        while len(self.levels) < len(other.levels):
            self.levels.append(np.empty(0, dtype=np.float64))
        for h, lv in enumerate(other.levels):
            self.levels[h] = np.concatenate([self.levels[h], lv])
        self.n += other.n
        self.min = min(self.min, other.min)
        self.max = max(self.max, other.max)
        self._compactions += other._compactions
        self._compact()
        return self

    @property
    def size(self) -> int:
        """Number of stored items (the memory footprint in float64 values)."""
        return int(sum(lv.size for lv in self.levels))

    def _sorted(self) -> tuple[np.ndarray, np.ndarray]:
        items = np.concatenate(self.levels)
        weights = np.concatenate([np.full(lv.size, 2.0 ** h) for h, lv in enumerate(self.levels)])
        order = np.argsort(items, kind="stable")
        return items[order], np.cumsum(weights[order])

    def quantile(self, q: Any) -> Any:
        """Approximate quantile(s) at probability level(s) ``q`` (scalar or array)."""
        qa = np.asarray(q, dtype=np.float64)
        if self.n == 0:
            out = np.full(qa.shape, np.nan)
            return float(out) if out.ndim == 0 else out
        items, cw = self._sorted()
        total = cw[-1]
        idx = np.searchsorted(cw, np.clip(qa, 0.0, 1.0) * total, side="left")
        out = items[np.clip(idx, 0, items.size - 1)]
        out = np.where(qa <= 0.0, self.min, np.where(qa >= 1.0, self.max, out))
        return float(out) if out.ndim == 0 else out

    def rank(self, x: Any) -> Any:
        """Approximate normalised rank (CDF) of value(s) ``x``."""
        xa = np.asarray(x, dtype=np.float64)
        if self.n == 0:
            return np.full(xa.shape, np.nan)
        items, cw = self._sorted()
        i = np.searchsorted(items, xa, side="right")
        out = np.where(i > 0, cw[np.maximum(i - 1, 0)], 0.0) / cw[-1]
        return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------------------------------------
# distinct counts: HyperLogLog
# ---------------------------------------------------------------------------------------------


def _leading_zeros64(w: np.ndarray) -> np.ndarray:
    w = w.astype(np.uint64).copy()
    n = np.zeros(w.shape, dtype=np.int64)
    for shift in (32, 16, 8, 4, 2, 1):
        mask = w < (np.uint64(1) << np.uint64(64 - shift))
        n += np.where(mask, shift, 0)
        w = np.where(mask, w << np.uint64(shift), w)
    n += (w == 0).astype(np.int64)  # all-zero word: 64 leading zeros
    return n


class HyperLogLog:
    """HyperLogLog distinct-count sketch with ``2**p`` 6-bit registers (stored as uint8)."""

    def __init__(self, p: int = 12) -> None:
        if not 4 <= p <= 18:
            raise ValueError(f"p must be in [4, 18], got {p}")
        self.p = int(p)
        self.m = 1 << self.p
        self.registers = np.zeros(self.m, dtype=np.uint8)

    def update(self, values: Any) -> HyperLogLog:
        return self.update_hashes(hash64(values))

    def update_hashes(self, h: np.ndarray) -> HyperLogLog:
        if h.size == 0:
            return self
        h = h.astype(np.uint64)
        idx = (h >> np.uint64(64 - self.p)).astype(np.int64)
        w = h << np.uint64(self.p)
        rho = np.minimum(_leading_zeros64(w) + 1, 64 - self.p + 1).astype(np.uint8)
        np.maximum.at(self.registers, idx, rho)
        return self

    def merge(self, other: HyperLogLog) -> HyperLogLog:
        if other.p != self.p:
            raise ValueError(f"cannot merge HyperLogLog with p={other.p} into p={self.p}")
        np.maximum(self.registers, other.registers, out=self.registers)
        return self

    def estimate(self) -> float:
        m = float(self.m)
        alpha = {16: 0.673, 32: 0.697, 64: 0.709}.get(self.m, 0.7213 / (1 + 1.079 / m))
        e = alpha * m * m / float(np.sum(np.ldexp(1.0, -self.registers.astype(np.int64))))
        zeros = int(np.count_nonzero(self.registers == 0))
        if e <= 2.5 * m and zeros:
            e = m * math.log(m / zeros)
        return float(e)


# ---------------------------------------------------------------------------------------------
# moments
# ---------------------------------------------------------------------------------------------


@dataclass
class Moments:
    """Exact streaming central moments (count, mean, M2, M3, M4), min and max."""

    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    m3: float = 0.0
    m4: float = 0.0
    min: float = math.inf
    max: float = -math.inf

    def update(self, values: Any) -> Moments:
        a = np.asarray(values, dtype=np.float64).ravel()
        a = a[np.isfinite(a)]
        if a.size == 0:
            return self
        mu = float(a.mean())
        d = a - mu
        d2 = d * d
        other = Moments(int(a.size), mu, float(d2.sum()), float((d2 * d).sum()),
                        float((d2 * d2).sum()), float(a.min()), float(a.max()))
        return self.merge(other)

    def merge(self, o: Moments) -> Moments:
        """Pebay (2008) pairwise combination; exact up to floating-point rounding."""
        if o.n == 0:
            return self
        if self.n == 0:
            self.n, self.mean, self.m2, self.m3, self.m4 = o.n, o.mean, o.m2, o.m3, o.m4
            self.min, self.max = o.min, o.max
            return self
        na, nb = float(self.n), float(o.n)
        n = na + nb
        delta = o.mean - self.mean
        d_n = delta / n
        m2 = self.m2 + o.m2 + delta * d_n * na * nb
        m3 = (self.m3 + o.m3 + delta * d_n * d_n * na * nb * (na - nb)
              + 3.0 * d_n * (na * o.m2 - nb * self.m2))
        m4 = (self.m4 + o.m4
              + delta * d_n ** 3 * na * nb * (na * na - na * nb + nb * nb)
              + 6.0 * d_n * d_n * (na * na * o.m2 + nb * nb * self.m2)
              + 4.0 * d_n * (na * o.m3 - nb * self.m3))
        self.mean = self.mean + d_n * nb
        self.n, self.m2, self.m3, self.m4 = int(n), m2, m3, m4
        self.min, self.max = min(self.min, o.min), max(self.max, o.max)
        return self

    @property
    def variance(self) -> float:
        """Sample variance (ddof=1)."""
        return self.m2 / (self.n - 1) if self.n > 1 else float("nan")

    @property
    def std(self) -> float:
        return math.sqrt(self.variance) if self.n > 1 else float("nan")

    @property
    def skewness(self) -> float:
        """Population (biased) skewness, as ``scipy.stats.skew``."""
        if self.n < 2 or self.m2 <= 0:
            return float("nan")
        return math.sqrt(self.n) * self.m3 / self.m2 ** 1.5

    @property
    def kurtosis(self) -> float:
        """Excess (Fisher) kurtosis, biased, as ``scipy.stats.kurtosis``."""
        if self.n < 2 or self.m2 <= 0:
            return float("nan")
        return self.n * self.m4 / (self.m2 * self.m2) - 3.0


# ---------------------------------------------------------------------------------------------
# frequencies: count-min + heavy hitters
# ---------------------------------------------------------------------------------------------


class FrequencySketch:
    """Count-min sketch (``depth x width``) plus up to ``capacity`` heavy-hitter candidates.

    Candidate labels are kept as strings; their counts are count-min estimates (upper bounds,
    overestimating by at most ``e * n / width`` with probability ``1 - e**-depth``).
    """

    def __init__(self, width: int = 2048, depth: int = 5, capacity: int = 256) -> None:
        self.width = int(width)
        self.depth = int(depth)
        self.capacity = int(capacity)
        self.table = np.zeros((self.depth, self.width), dtype=np.int64)
        self.n = 0
        self.candidates: dict[str, np.uint64] = {}  # label -> hash

    def _cells(self, h: np.ndarray) -> np.ndarray:
        h1 = h & np.uint64(0xFFFFFFFF)
        h2 = (h >> np.uint64(32)) | np.uint64(1)
        rows = np.arange(self.depth, dtype=np.uint64)[:, None]
        with np.errstate(over="ignore"):
            return ((h1[None, :] + rows * h2[None, :]) % np.uint64(self.width)).astype(np.int64)

    def update(self, values: Any) -> FrequencySketch:
        s = values if isinstance(values, pl.Series) else pl.Series("v", values)
        s = s.drop_nulls()
        if s.dtype.is_float():
            s = s.filter(~s.is_nan())
        if s.len() == 0:
            return self
        vc = s.value_counts(name="__count__")
        keys = vc.get_column(vc.columns[0])
        counts = vc.get_column("__count__").to_numpy().astype(np.int64)
        h = hash64(keys)
        cells = self._cells(h)
        for d in range(self.depth):
            np.add.at(self.table[d], cells[d], counts)
        self.n += int(counts.sum())
        order = np.argsort(-counts, kind="stable")[: self.capacity]
        labels = keys.gather(order).cast(pl.String).to_list()
        for lab, i in zip(labels, order, strict=True):
            self.candidates.setdefault(str(lab), h[i])
        self._prune()
        return self

    def _estimate_hashes(self, h: np.ndarray) -> np.ndarray:
        if h.size == 0:
            return np.zeros(0, dtype=np.int64)
        cells = self._cells(h)
        return np.min(self.table[np.arange(self.depth)[:, None], cells], axis=0)

    def _prune(self) -> None:
        if len(self.candidates) <= self.capacity:
            return
        labels = list(self.candidates)
        est = self._estimate_hashes(np.array([self.candidates[x] for x in labels],
                                             dtype=np.uint64))
        order = sorted(range(len(labels)), key=lambda i: (-int(est[i]), labels[i]))
        self.candidates = {labels[i]: self.candidates[labels[i]]
                           for i in order[: self.capacity]}

    def merge(self, other: FrequencySketch) -> FrequencySketch:
        if (other.width, other.depth) != (self.width, self.depth):
            raise ValueError("cannot merge count-min sketches of different shapes")
        self.table += other.table
        self.n += other.n
        for k, v in other.candidates.items():
            self.candidates.setdefault(k, v)
        self._prune()
        return self

    def estimate(self, values: Any) -> np.ndarray:
        """Count-min estimates for ``values`` (an upper bound on each true count)."""
        return self._estimate_hashes(hash64(values))

    def top_k(self, k: int = 20) -> list[tuple[str, int]]:
        """``k`` most frequent labels as ``(label, estimated_count)``, by count then label."""
        labels = list(self.candidates)
        est = self._estimate_hashes(np.array([self.candidates[x] for x in labels],
                                             dtype=np.uint64))
        order = sorted(range(len(labels)), key=lambda i: (-int(est[i]), labels[i]))
        return [(labels[i], int(est[i])) for i in order[:k]]


# ---------------------------------------------------------------------------------------------
# per-column sketch + streaming driver
# ---------------------------------------------------------------------------------------------


def _is_numeric_dtype(dt: pl.DataType) -> bool:
    return dt.is_numeric() or dt in (pl.Date,) or isinstance(dt, pl.Datetime)


def _numeric_values(s: pl.Series) -> np.ndarray:
    """Engine value convention: Date -> days, Datetime -> epoch microseconds, else float64."""
    if s.dtype == pl.Date:
        s = s.cast(pl.Int32)
    elif isinstance(s.dtype, pl.Datetime):
        if (s.dtype.time_unit or "us") != "us":
            s = s.dt.cast_time_unit("us")
        s = s.cast(pl.Int64)
    elif s.dtype == pl.Boolean:
        s = s.cast(pl.Int8)
    return s.cast(pl.Float64, strict=False).fill_null(np.nan).to_numpy().astype(np.float64)


@dataclass
class ColumnSketch:
    """All sketches for one column. Numeric columns (incl. date/datetime) carry moments and a
    quantile sketch; every column carries a distinct-count and a frequency sketch."""

    name: str
    dtype: str
    numeric: bool
    count: int = 0
    null_count: int = 0
    distinct: HyperLogLog = field(default_factory=HyperLogLog)
    frequencies: FrequencySketch = field(default_factory=FrequencySketch)
    moments: Moments | None = None
    quantiles: QuantileSketch | None = None

    @classmethod
    def new(cls, name: str, dtype: pl.DataType, *, k: int = 800, hll_p: int = 12,
            seed: int = 0) -> ColumnSketch:
        numeric = _is_numeric_dtype(dtype)
        return cls(name=name, dtype=str(dtype), numeric=numeric, distinct=HyperLogLog(hll_p),
                   moments=Moments() if numeric else None,
                   quantiles=QuantileSketch(k, seed=seed) if numeric else None)

    def update(self, s: pl.Series) -> ColumnSketch:
        self.count += s.len()
        nulls = s.null_count()
        if self.numeric:
            v = _numeric_values(s)
            finite = np.isfinite(v)
            nulls = int((~finite).sum())  # nulls and NaN alike
            v = v[finite]
            assert self.moments is not None and self.quantiles is not None
            self.moments.update(v)
            self.quantiles.update(v)
            h = _splitmix64((v + 0.0).view(np.uint64))
            self.distinct.update_hashes(h)
            self.frequencies.update(pl.Series(self.name, v))
        else:
            self.distinct.update(s)
            self.frequencies.update(s)
        self.null_count += int(nulls)
        return self

    def merge(self, other: ColumnSketch) -> ColumnSketch:
        if other.numeric != self.numeric:
            raise ValueError(f"cannot merge sketches of column {self.name!r}: numeric mismatch")
        self.count += other.count
        self.null_count += other.null_count
        self.distinct.merge(other.distinct)
        self.frequencies.merge(other.frequencies)
        if self.moments is not None and other.moments is not None:
            self.moments.merge(other.moments)
        if self.quantiles is not None and other.quantiles is not None:
            self.quantiles.merge(other.quantiles)
        return self

    @property
    def non_null(self) -> int:
        return self.count - self.null_count

    def summary(self, policy: str | DisclosurePolicySpec | dict | None = "standard",
                top_k: int = 20) -> dict[str, Any]:
        """Plain-dict summary. Quantiles are taken at ``disclosure.quantile_levels`` for the
        policy, so they can seed an ``empirical`` marginal directly."""
        pol = resolve_policy(policy)
        out: dict[str, Any] = {
            "name": self.name, "dtype": self.dtype, "numeric": self.numeric,
            "count": self.count, "null_count": self.null_count,
            "null_fraction": (self.null_count / self.count) if self.count else 0.0,
            "distinct_estimate": self.distinct.estimate(),
            "top_k": self.frequencies.top_k(top_k),
        }
        if self.numeric and self.moments is not None and self.quantiles is not None:
            m = self.moments
            out.update(mean=m.mean, std=m.std, skewness=m.skewness, kurtosis=m.kurtosis,
                       min=m.min, max=m.max)
            if self.non_null:
                levels = quantile_levels(self.non_null, pol)
                out["quantile_levels"] = levels
                out["quantiles"] = np.asarray(self.quantiles.quantile(levels))
        return out


def _iter_batches(source: Any, columns: list[str] | None, batch_size: int
                  ) -> Iterator[pl.DataFrame]:
    if isinstance(source, pl.DataFrame):
        df = source.select(columns) if columns else source
        for off in range(0, df.height, batch_size):
            yield df.slice(off, batch_size)
        return
    if isinstance(source, pl.LazyFrame):
        lf = source.select(columns) if columns else source
        if hasattr(lf, "collect_batches"):
            yield from lf.collect_batches(chunk_size=batch_size)
            return
        n = int(lf.select(pl.len()).collect().item())  # pragma: no cover (older polars)
        for off in range(0, n, batch_size):  # pragma: no cover
            yield lf.slice(off, batch_size).collect()
        return
    import pyarrow.dataset as ds

    from ectype.io.adapters import infer_format

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"no such table file: {str(path)!r}")
    fmt = infer_format(path) if path.is_file() else "parquet"
    if fmt not in ("parquet", "csv", "tsv", "ipc"):
        raise ValueError(f"stream_profile supports parquet, csv, tsv and ipc, not {fmt!r}")
    if fmt == "tsv":
        import pyarrow.csv as pacsv

        file_format: Any = ds.CsvFileFormat(parse_options=pacsv.ParseOptions(delimiter="\t"))
    else:
        file_format = {"ipc": "ipc", "csv": "csv"}.get(fmt, "parquet")
    dataset = ds.dataset(str(path), format=file_format)
    for rb in dataset.to_batches(columns=columns, batch_size=batch_size):
        if rb.num_rows:
            yield pl.from_arrow(rb)  # type: ignore[misc]


def stream_profile(source: str | Path | pl.LazyFrame | pl.DataFrame,
                   columns: Sequence[str] | None = None, batch_size: int = 100_000, *,
                   k: int = 800, hll_p: int = 12, seed: int = 0) -> dict[str, ColumnSketch]:
    """Profile ``source`` batch by batch with bounded memory.

    ``source`` is a Parquet/CSV/TSV/IPC file (or a directory of Parquet files), read in
    ``batch_size``-row record batches through ``pyarrow.dataset`` in a single pass, or a
    polars ``LazyFrame`` (streamed with ``collect_batches``) or ``DataFrame``. Returns
    ``{column: ColumnSketch}``; call ``.summary(policy)`` for a plain dict, or pass a numeric
    sketch to :func:`empirical_spec_from_sketch`.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    cols = list(columns) if columns is not None else None
    sketches: dict[str, ColumnSketch] = {}
    for batch in _iter_batches(source, cols, int(batch_size)):
        for name in batch.columns:
            s = batch.get_column(name)
            sk = sketches.get(name)
            if sk is None:
                sk = sketches[name] = ColumnSketch.new(name, s.dtype, k=k, hll_p=hll_p,
                                                       seed=int(stream(seed, "sketch", name)
                                                                .integers(0, 2**31)))
            sk.update(s)
    if cols is not None:
        missing = [c for c in cols if c not in sketches]
        if missing and sketches:
            raise ValueError(f"column(s) {missing!r} not found in source")
    return sketches


# ---------------------------------------------------------------------------------------------
# sketch -> empirical marginal spec
# ---------------------------------------------------------------------------------------------


def empirical_spec_from_sketch(sketch: ColumnSketch | QuantileSketch,
                               column: str | ColumnSchema,
                               policy: str | DisclosurePolicySpec | dict | None,
                               store: ArrayStore) -> ModelSpec:
    """``ModelSpec`` for the registered ``"empirical"`` marginal, built from a sketch.

    Mirrors ``EmpiricalMarginal.fit`` exactly (same quantile levels, coarsening, bound and
    exponential-tail rules) with the exact quantiles replaced by sketch quantiles. The array
    prefix is ``marginal.<column>``, the same one the profiler passes to ``to_spec``.
    """
    import math as _m

    from ectype.models.marginals import EmpiricalMarginal, _c

    qs = sketch.quantiles if isinstance(sketch, ColumnSketch) else sketch
    if qs is None or qs.n == 0:
        name = sketch.name if isinstance(sketch, ColumnSketch) else "?"
        raise ValueError(f"column {name!r} has no numeric values to build an empirical marginal")
    pol = resolve_policy(policy)
    name = column.name if isinstance(column, ColumnSchema) else str(column)
    col = column if isinstance(column, ColumnSchema) else None
    levels = quantile_levels(qs.n, pol)
    q = np.maximum.accumulate(coarsen_array(np.asarray(qs.quantile(levels)), pol))
    lo_x, hi_x = qs.min, qs.max
    lower, upper = -_m.inf, _m.inf
    if col is not None:
        if col.logical_type in (LogicalType.CONTINUOUS, LogicalType.DISCRETE) and lo_x >= 0.0:
            lower = 0.0
        if col.min_value is not None and lo_x >= col.min_value:
            lower = max(lower, float(col.min_value))
        if col.max_value is not None and hi_x <= col.max_value:
            upper = float(col.max_value)
    elif lo_x >= 0.0:
        lower = 0.0
    lower, upper = min(lower, q[0]), max(upper, q[-1])
    b_lo = b_hi = 0.0
    if levels[0] > 0 and q[1] > q[0] and q[0] > lower:
        b_lo = (q[1] - q[0]) / _m.log(levels[1] / levels[0])
    if levels[-1] < 1 and q[-1] > q[-2] and q[-1] < upper:
        b_hi = (q[-1] - q[-2]) / _m.log((1 - levels[-2]) / (1 - levels[-1]))
    model = EmpiricalMarginal(levels, q, _c(b_lo, pol), _c(b_hi, pol), lower, upper)
    return model.to_spec(store, f"marginal.{name}")
