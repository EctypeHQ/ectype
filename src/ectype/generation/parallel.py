"""Multiprocess generation with a chunk- and worker-invariance contract (M32).

Contract
--------
For a fixed fingerprint (content hash), seed, ``chunk_size``, engine version and pinned
dependencies, :func:`generate_parallel` writes **exactly the same file** as the sequential
``Generator.generate_to`` with the same ``chunk_size``, for any number of workers. This holds
because

* chunk ``i`` covers global rows ``[i * chunk_size, min(n, (i + 1) * chunk_size))``; every
  chunk except the last is full, so a chunk's global row offset is ``i * chunk_size``;
* all randomness of chunk ``i`` comes from ``rng.stream(seed, "chunk", i, ...)`` (and the
  run-level identifier key stream), which depends only on ``(seed, i)``, never on which worker
  runs the chunk or what ran before it;
* identifiers are assigned from the global row offset, which the worker sets explicitly;
* the parent writes chunks strictly in chunk order with the same writer settings.

Output is still **not** invariant to ``chunk_size`` (see ``generation/generator.py``).

Mechanics: workers are started with the ``spawn`` method (safe with polars' thread pool, and the
only option on Windows). Each worker loads the ``.dfp`` from disk once (an in-memory
fingerprint is saved to a temporary file first), generates its assigned chunks, and writes each
one to a temporary Arrow IPC file. The parent streams those files into the output in chunk
order (``ParquetWriter`` / CSV append), deleting each as it goes, so memory stays bounded by a
few chunks and temporary disk by roughly ``workers`` chunks in flight plus out-of-order ones.

Generator API note: ``Generator`` has no public "generate chunk ``i``" method yet, so this
module calls the private ``Generator._chunk(i, m, seed, stats)`` with a ``_RunStats`` whose
``emitted`` is preset to the chunk's global row offset. The minimal public method the
generator should grow is::

    def generate_chunk(self, i: int, n: int, seed: int | None = None, *,
                       chunk_size: int | None = None) -> tuple[pl.DataFrame, ChunkStats]
        # rows [i*chunk, min(n, (i+1)*chunk)) of generate(n, seed, chunk_size=chunk)

plus a way to build a ``GenerationManifest`` from merged per-chunk stats.
"""

from __future__ import annotations

import io
import math
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import polars as pl

from ectype.fingerprint.core import Fingerprint
from ectype.generation.generator import FORMATS, Generator, _RunStats
from ectype.generation.manifest import GenerationManifest

__all__ = ["generate_parallel"]

_WORKER: dict[str, Any] = {}


# ---------------------------------------------------------------------------------------------
# worker side
# ---------------------------------------------------------------------------------------------


def _init_worker(fp_path: str, tmp_dir: str) -> None:
    _WORKER["gen"] = Generator(Fingerprint.load(fp_path))
    _WORKER["tmp"] = tmp_dir


def _run_chunk(gen: Generator, i: int, n: int, seed: int, chunk: int
               ) -> tuple[pl.DataFrame, _RunStats]:
    """Chunk ``i`` exactly as the sequential generator produces it."""
    # Public per-chunk API: same streams and identifier offsets as sequential generation.
    return gen.generate_chunk(i, n, seed, chunk_size=chunk)


def _stats_dict(stats: _RunStats) -> dict[str, Any]:
    return {"sampled": stats.sampled, "violations": dict(stats.violations),
            "repaired": dict(stats.repaired), "pooled_to_null": dict(stats.pooled_to_null)}


def _chunk_file(tmp_dir: str, i: int) -> str:
    return os.path.join(tmp_dir, f"chunk-{i:09d}.arrow")


def _worker_task(args: tuple[int, int, int, int]) -> tuple[int, dict[str, Any]]:
    i, n, seed, chunk = args
    df, stats = _run_chunk(_WORKER["gen"], i, n, seed, chunk)
    df.write_ipc(_chunk_file(_WORKER["tmp"], i), compression="uncompressed")
    return i, _stats_dict(stats)


# ---------------------------------------------------------------------------------------------
# parent side
# ---------------------------------------------------------------------------------------------


def _merge_stats(total: _RunStats, part: dict[str, Any]) -> None:
    total.sampled += int(part["sampled"])
    for attr in ("violations", "repaired", "pooled_to_null"):
        acc = getattr(total, attr)
        for k, v in part[attr].items():
            acc[k] = acc.get(k, 0) + int(v)


class _OrderedWriter:
    def __init__(self, path: Path, fmt: str) -> None:
        self.path, self.fmt = path, fmt
        self._pq: Any = None
        self._fh: Any = None
        self._first = True

    def write(self, df: pl.DataFrame) -> None:
        if self.fmt == "parquet":
            import pyarrow.parquet as pq

            table = df.to_arrow()
            if self._pq is None:  # same settings as Generator.generate_to
                self._pq = pq.ParquetWriter(str(self.path), table.schema, compression="snappy")
            self._pq.write_table(table)
        else:
            if self._fh is None:
                self._fh = self.path.open("wb")
            df.write_csv(self._fh, include_header=self._first)
            self._first = False

    def close(self) -> None:
        if self._pq is not None:
            self._pq.close()
        if self._fh is not None:
            self._fh.close()


def _resolve_format(path: Path, format: str | None) -> str:
    fmt = (format or path.suffix.lstrip(".")).lower()
    if fmt == "pq":
        fmt = "parquet"
    if fmt not in FORMATS:
        raise ValueError(f"unsupported output format {fmt!r}; use one of {FORMATS}")
    return fmt


def generate_parallel(fp_or_path: Fingerprint | str | Path, n: int, seed: int | None = None,
                      *, chunk_size: int | None = None, workers: int = 2,
                      path: str | Path, format: str | None = None,
                      tmp_dir: str | Path | None = None,
                      threads_per_worker: int | None = 1) -> GenerationManifest:
    """Generate ``n`` rows to ``path`` with ``workers`` processes; identical to
    ``Generator.generate_to(path, n, seed, chunk_size=chunk_size)`` for any ``workers``.

    ``workers=1`` runs in-process. ``tmp_dir`` holds per-chunk temporary files (default: a
    temporary directory next to ``path``). ``threads_per_worker`` caps each worker's polars
    thread pool (``POLARS_MAX_THREADS``) to avoid oversubscription; ``None`` leaves it alone.
    Returns the run's ``GenerationManifest`` (worker count and wall time are reflected in
    ``notes`` / ``wall_time_s``; the config hash matches the sequential run).
    """
    t0 = time.perf_counter()
    if isinstance(workers, bool) or int(workers) < 1:
        raise ValueError(f"workers must be a positive integer, got {workers!r}")
    workers = int(workers)
    path = Path(path)
    fmt = _resolve_format(path, format)

    fp = fp_or_path if isinstance(fp_or_path, Fingerprint) else Fingerprint.load(fp_or_path)
    gen = Generator(fp)
    n, seed, chunk = gen._resolve(n, seed, chunk_size)
    n_chunks = math.ceil(n / chunk)
    if n_chunks <= 1:
        return gen.generate_to(path, n, seed, chunk_size=chunk, format=fmt)

    path.parent.mkdir(parents=True, exist_ok=True)
    stats = _RunStats()
    writer = _OrderedWriter(path, fmt)
    try:
        if workers == 1:
            for i in range(n_chunks):
                df, st = _run_chunk(gen, i, n, seed, chunk)
                _merge_stats(stats, _stats_dict(st))
                writer.write(df)
        else:
            base = Path(tmp_dir) if tmp_dir is not None else path.parent
            base.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".ts-parallel-", dir=base) as tmp:
                if isinstance(fp_or_path, Fingerprint):
                    fp_file = os.path.join(tmp, "fingerprint.dfp")
                    fp.save(fp_file)
                else:
                    fp_file = str(fp_or_path)
                _run_pool(fp_file, tmp, n, seed, chunk, n_chunks, min(workers, n_chunks),
                          threads_per_worker, writer, stats)
    finally:
        writer.close()
    stats.emitted = n
    manifest = gen._manifest(n, seed, chunk, stats, time.perf_counter() - t0, str(path), fmt)
    manifest.notes.append(f"generated in parallel: {workers} worker process(es), "
                          f"{n_chunks} chunks; worker-count invariant")
    gen.last_manifest = manifest
    return manifest


def _run_pool(fp_file: str, tmp: str, n: int, seed: int, chunk: int, n_chunks: int,
              workers: int, threads: int | None, writer: _OrderedWriter,
              stats: _RunStats) -> None:
    ctx = mp.get_context("spawn")
    key = "POLARS_MAX_THREADS"
    old = os.environ.get(key)
    if threads is not None:
        os.environ[key] = str(int(threads))  # read by polars at import time in the child
    try:
        pool = ctx.Pool(workers, initializer=_init_worker, initargs=(fp_file, tmp))
    finally:
        if threads is not None:
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
    with pool:
        tasks = ((i, n, seed, chunk) for i in range(n_chunks))
        # imap preserves task order, so chunks are written strictly in chunk order.
        for i, part in pool.imap(_worker_task, tasks, chunksize=1):
            f = _chunk_file(tmp, i)
            df = pl.read_ipc(io.BytesIO(Path(f).read_bytes()))  # no mmap: file is removed next
            writer.write(df)
            del df
            os.remove(f)
            _merge_stats(stats, part)
        pool.close()
        pool.join()
