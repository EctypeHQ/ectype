"""Fingerprints written by earlier engines generate the same rows as before (ADR-0031).

The stored-count rule of ADR-0031 changes what a fit stores, not how a stored fingerprint is
read or generated from: a file written earlier keeps the numbers it was written with. The
SHA-256 of 200 rows (seed 1, CSV) of every file in ``fingerprints/`` was recorded with the
engine before that change (``generation_hashes.json``); like the golden test, the comparison
holds for the same dependency versions only and is skipped otherwise.

The hashes were recorded on Windows. On Linux, at the same dependency versions, the chain,
forest and gaussian-mixture copula files generate floats that differ in the last one or two
bits (at most 7.1e-14 in ``weight_kg``, 1.8e-15 in ``temperature``; the release review, item 9), so the
exact hash is compared on the platform it was recorded on only, and every platform compares
the generated frame with the recorded one (``frames/``, the same 200 rows written as Parquet
by the engine of the record): floats to a relative tolerance of 1e-12, every other column
exactly.

No exception (restated 2026-12-01, the release review's decision): a constant column with a
value and a stored share of empty cells is generated as every earlier engine generated it,
with the value in every row. The empty cells of such a column come from an indicator in the
joint model of a new fit; a file written earlier has none, so it keeps what it can do. The
files in ``earlier_engines/`` (written by the released engines 0.3.0 and 0.3.1,
``make_constant_files.py``) hold such columns; their record's hash was taken without them
(``left_out``), so the hash test drops them and the frame test compares them too, exactly.
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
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


def _constants_with_empty_cells(fp: ectype.Fingerprint) -> list[str]:
    """The columns the record left out of its hash: a constant with a value and a stored
    share of empty cells above 0."""
    share = {c.name: float(c.null_fraction or 0.0) for c in fp.manifest.columns}
    return sorted(c for c, v in fp.manifest.model.constants.items()
                  if v is not None and share.get(c, 0.0) > 0.0)


@pytest.mark.parametrize("name", sorted(FILES))
def test_an_old_file_generates_the_rows_it_generated_before(name):
    path, _, record, sha, left_out = FILES[name]
    if record["dependencies"] != dependency_versions():
        pytest.skip("recorded with other dependency versions")
    if platform.system() != record["platform"]:
        pytest.skip(f"the exact hashes were recorded on {record['platform']}; floats may differ "
                    "in their last bits on another platform (the frame test compares them)")
    fp = ectype.load(path)
    assert _constants_with_empty_cells(fp) == left_out, name
    df = ectype.Generator.from_fingerprint(fp).generate(record["rows"], seed=record["seed"])
    buf = io.BytesIO()
    df.drop(left_out).write_csv(buf)
    assert hashlib.sha256(buf.getvalue()).hexdigest() == sha, name


@pytest.mark.parametrize("name", sorted(FILES))
def test_an_old_file_generates_the_frame_it_generated_before(name):
    """Every platform: the same rows as recorded, floats to a relative 1e-12, every other
    column exactly, the constants with empty cells too (the value in every row)."""
    path, frame, record, _, left_out = FILES[name]
    if record["dependencies"] != dependency_versions():
        pytest.skip("recorded with other dependency versions")
    fp = ectype.load(path)
    assert _constants_with_empty_cells(fp) == left_out, name
    got = ectype.Generator.from_fingerprint(fp).generate(record["rows"], seed=record["seed"])
    want = pl.read_parquet(frame)
    assert got.columns == want.columns and got.height == want.height, name
    for c in want.columns:
        assert got[c].dtype == want[c].dtype, (name, c)
        if want[c].dtype.is_float():
            a, b = got[c].to_numpy(), want[c].to_numpy()
            assert np.array_equal(np.isnan(a), np.isnan(b)), (name, c)
            ok = ~np.isnan(b)
            assert np.allclose(a[ok], b[ok], rtol=1e-12, atol=0.0), (name, c)
        else:
            assert got[c].equals(want[c]), (name, c)
