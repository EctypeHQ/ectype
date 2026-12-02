"""Fingerprints written by earlier engines generate the same rows as before (ADR-0031).

The stored-count rule of ADR-0031 changes what a fit stores, not how a stored fingerprint is
read or generated from: a file written earlier keeps the numbers it was written with. The
SHA-256 of 200 rows (seed 1, CSV) of every file in ``fingerprints/`` was recorded on one
machine with the engine before that change (``generation_hashes.json``), and the same 200 rows
were written as Parquet (``frames/``).

Exact equality of generated rows holds on the same machine and dependency versions: another
machine at the same versions (another processor's instruction set, another BLAS build) can
generate floats that differ in their last bits, and a timestamp computed from such a float can
move by a microsecond. Measured on three hosted machines (macOS arm64, Windows and Linux
x86-64) at the recorded dependency versions, released 0.3.1 and this engine alike: floats by at
most 1.79e-14 relative (4.55e-13 absolute), timestamps by 1 microsecond (one cell by 2, on
macOS), and on every machine the rows of every file were the same at 3 threads and at the
machine's default. So:

* the exact hash is compared on the machine of the record only: the record holds a machine
  key (``machine_key.py``: a short hash of the operating system, the processor architecture,
  the CPU features numpy finds and numpy's BLAS) and the hash test skips on any other machine;
* every machine at the recorded dependency versions compares the generated frame with the
  recorded one (:func:`frame_differences`): floats to a relative 1e-12, Datetime, Time and
  Duration columns to 10 microseconds with the empty cells in the same rows, Date columns and
  every other column exactly.

No exception (restated 2026-12-01, the release review's decision): a constant column with a
value and a stored share of empty cells is generated as every earlier engine generated it,
with the value in every row. The empty cells of such a column come from an indicator in the
joint model of a new fit; a file written earlier has none, so it keeps what it can do. The
files in ``earlier_engines/`` (written by the released engines 0.3.0 and 0.3.1,
``make_constant_files.py``) hold such columns; their record's hash was taken without them
(``left_out``), so the hash test drops them and the frame test compares them too, exactly.
"""

from __future__ import annotations

import datetime as dt
import functools
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.generation.manifest import dependency_versions

HERE = Path(__file__).resolve().parent
RECORD = json.loads((HERE / "generation_hashes.json").read_text(encoding="utf-8"))
#: files written by released engines that hold constants with empty cells
EARLIER = json.loads((HERE / "earlier_engines" / "record.json").read_text(encoding="utf-8"))
#: name -> (the file, its recorded frame, the record it belongs to, its hash, the columns the
#: record left out of the hash; the frame test compares them)
FILES = {name: (HERE / "fingerprints" / name,
                HERE / "frames" / (name.replace("/", "__") + ".parquet"), RECORD, h, [])
         for name, h in RECORD["hashes"].items()}
FILES.update({"earlier_engines/" + name: (
    HERE / "earlier_engines" / name,
    HERE / "earlier_engines" / "frames" / (name.replace("/", "__") + ".parquet"), EARLIER,
    e["sha256_without_them"], e["left_out"]) for name, e in EARLIER["files"].items()})

#: a float cell may differ from the recorded one by this share of it (measured: 1.79e-14)
FLOAT_RTOL = 1e-12
#: a Datetime, Time or Duration cell may differ by this many microseconds (measured: 2)
TIME_TOLERANCE_US = 10
_PER_US = {"ns": 1000.0, "us": 1.0, "ms": 1e-3}


@functools.cache
def _machine_key() -> str:
    """The key of this machine (``machine_key.py``, loaded by path under its own name),
    computed once, when a hash test first needs it."""
    spec = importlib.util.spec_from_file_location("compat_machine_key", HERE / "machine_key.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return str(module.machine_key())


def frame_differences(got: pl.DataFrame, want: pl.DataFrame) -> list[str]:
    """What differs between a generated frame and the recorded one beyond the criterion, one
    line per column (empty: the frames agree). Floats: the same NaN cells and the others to a
    relative ``FLOAT_RTOL``. Datetime, Time and Duration: the same empty cells and the stored
    integers within ``TIME_TOLERANCE_US`` microseconds in the column's own unit. Date and
    every other column: exactly."""
    if got.columns != want.columns or got.height != want.height:
        return [f"columns {got.columns} and {got.height} rows, recorded {want.columns} and "
                f"{want.height} rows"]
    out = []
    for c in want.columns:
        g, w = got[c], want[c]
        if g.dtype != w.dtype:
            out.append(f"{c}: dtype {g.dtype}, recorded {w.dtype}")
        elif w.dtype.is_float():
            a, b = g.to_numpy(), w.to_numpy()
            an, bn = np.isnan(a), np.isnan(b)
            both = ~an & ~bn
            diff = np.abs(a[both] - b[both])
            beyond = diff > FLOAT_RTOL * np.abs(b[both])
            n = int((an != bn).sum() + beyond.sum())
            if n:
                with np.errstate(divide="ignore", invalid="ignore"):
                    rel = diff / np.abs(b[both])
                largest = float(np.nanmax(rel)) if rel.size else 0.0
                out.append(f"{c}: {n} cells beyond a relative {FLOAT_RTOL:g} ("
                           f"{int((an != bn).sum())} NaN against a value; largest relative "
                           f"difference {largest:.3g})")
        elif isinstance(w.dtype, (pl.Datetime, pl.Time, pl.Duration)):
            per_us = _PER_US["ns" if isinstance(w.dtype, pl.Time) else w.dtype.time_unit]
            gn, wn = g.is_null().to_numpy(), w.is_null().to_numpy()
            gi = g.to_physical().fill_null(0).to_numpy()
            wi = w.to_physical().fill_null(0).to_numpy()
            both = ~gn & ~wn
            diff = np.abs(gi[both] - wi[both]) / per_us
            n = int((gn != wn).sum() + (diff > TIME_TOLERANCE_US).sum())
            if n:
                out.append(f"{c}: {n} cells beyond {TIME_TOLERANCE_US} microseconds ("
                           f"{int((gn != wn).sum())} empty against a value; largest difference "
                           f"{float(diff.max()) if diff.size else 0.0:g} microseconds)")
        elif not g.equals(w):
            n = int(g.ne_missing(w).sum())
            extra = ""
            if w.dtype == pl.Date:
                both = g.is_not_null() & w.is_not_null()
                days = (g.filter(both).to_physical() - w.filter(both).to_physical()).abs()
                extra = f"; largest difference {days.max()} days"
            out.append(f"{c}: {n} cells differ (compared exactly{extra})")
    return out


def _constants_with_empty_cells(fp: ectype.Fingerprint) -> list[str]:
    """The columns the record left out of its hash: a constant with a value and a stored
    share of empty cells above 0."""
    share = {c.name: float(c.null_fraction or 0.0) for c in fp.manifest.columns}
    return sorted(c for c, v in fp.manifest.model.constants.items()
                  if v is not None and share.get(c, 0.0) > 0.0)


@pytest.mark.parametrize("name", sorted(FILES))
def test_an_old_file_generates_the_rows_it_generated_before(name):
    """On the machine of the record and its dependency versions: the same CSV bytes."""
    path, _, record, sha, left_out = FILES[name]
    if record["dependencies"] != dependency_versions():
        pytest.skip("recorded with other dependency versions")
    try:
        here = _machine_key()
    except Exception as exc:  # the key reads numpy internals that another numpy may lack
        pytest.skip(f"the machine key cannot be computed here ({exc!r}), so this cannot be "
                    "the machine of the record (the frame test compares the rows)")
    if record.get("machine_key") != here:
        pytest.skip(f"another machine than the record's (machine key {here}, recorded "
                    f"{record.get('machine_key')}): floats may differ in their last bits "
                    "between machines (the frame test compares them)")
    fp = ectype.load(path)
    assert _constants_with_empty_cells(fp) == left_out, name
    df = ectype.Generator.from_fingerprint(fp).generate(record["rows"], seed=record["seed"])
    buf = io.BytesIO()
    df.drop(left_out).write_csv(buf)
    assert hashlib.sha256(buf.getvalue()).hexdigest() == sha, name


@pytest.mark.parametrize("name", sorted(FILES))
def test_an_old_file_generates_the_frame_it_generated_before(name):
    """On any machine at the recorded dependency versions: the same rows as recorded by
    :func:`frame_differences`, the constants with empty cells too (the value in every row)."""
    path, frame, record, _, left_out = FILES[name]
    if record["dependencies"] != dependency_versions():
        pytest.skip("recorded with other dependency versions")
    fp = ectype.load(path)
    assert _constants_with_empty_cells(fp) == left_out, name
    got = ectype.Generator.from_fingerprint(fp).generate(record["rows"], seed=record["seed"])
    problems = frame_differences(got, pl.read_parquet(frame))
    assert not problems, f"{name}: " + "; ".join(problems)


T0 = dt.datetime(2024, 3, 4, 10, 30, 15, 250_000)
D0 = dt.date(2024, 3, 4)


def _col(name: str, values: list, dtype: pl.DataType | None = None) -> pl.DataFrame:
    return pl.DataFrame({name: pl.Series(values, dtype=dtype)})


def _us(n: int) -> dt.timedelta:
    return dt.timedelta(microseconds=n)


@pytest.mark.parametrize(("want", "got", "agrees"), [
    (_col("t", [T0, T0]), _col("t", [T0 - _us(1), T0 + _us(2)]), True),
    (_col("t", [T0, T0]), _col("t", [T0, T0 + _us(11)]), False),
    (_col("t", [T0], pl.Datetime("ns")), _col("t", [T0 + _us(2)], pl.Datetime("ns")), True),
    (_col("t", [T0], pl.Datetime("ns")), _col("t", [T0 + _us(11)], pl.Datetime("ns")), False),
    (_col("t", [T0, None]), _col("t", [T0, T0]), False),
    (_col("t", [dt.time(9, 30)]), _col("t", [dt.time(9, 30, 0, 2)]), True),
    (_col("t", [_us(100)]), _col("t", [_us(111)]), False),
    (_col("d", [D0, D0]), _col("d", [D0, D0 + dt.timedelta(days=1)]), False),
    (_col("x", [1.0, 2.0]), _col("x", [1.0, 2.0 * (1 + 1.79e-14)]), True),
    (_col("x", [1.0, 2.0]), _col("x", [1.0, 2.0 * (1 + 1e-13)]), True),
    (_col("x", [1.0, 2.0]), _col("x", [1.0, 2.0 * (1 + 1e-11)]), False),
    (_col("x", [1.0, None]), _col("x", [1.0, 1.0]), False),
    (_col("s", ["a", "b"]), _col("s", ["a", "c"]), False),
], ids=["datetime-2us", "datetime-11us", "datetime-ns-2us", "datetime-ns-11us",
        "datetime-null", "time-2us", "duration-11us", "date-1day", "float-measured",
        "float-1e-13", "float-1e-11", "float-null", "string"])
def test_the_frame_criterion(want: pl.DataFrame, got: pl.DataFrame, agrees: bool) -> None:
    """A timestamp off by the microseconds measured between machines passes, one off by more
    than the tolerance, a day, a stray empty cell or a float beyond 1e-12 relative fails."""
    assert (frame_differences(got, want) == []) == agrees


def test_the_frame_criterion_names_the_cells_and_the_largest_difference() -> None:
    want = _col("received_at", [T0, T0, T0])
    got = _col("received_at", [T0 + _us(12), T0 + _us(30), T0 + _us(3)])
    assert frame_differences(got, want) == [
        "received_at: 2 cells beyond 10 microseconds (0 empty against a value; largest "
        "difference 30 microseconds)"]
