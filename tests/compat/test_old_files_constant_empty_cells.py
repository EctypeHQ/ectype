"""A constant's empty cells, generated from files written by released engines (ADR-0031).

**As released** (the decision for 0.3.2): a constant's empty cells come from
an indicator in the joint model of a new fit (where its empty and its filled rows both number
at least the policy's minimum). A file written by 0.3.0 or 0.3.1 has no such indicator, so it
keeps what it can do: every constant column with a value is generated with that value in every
row, and a column without a value is generated empty, as the released engine generated it,
under every policy. The fix needs a new fit. (The floor test that stood here, with the
independent draw of ``cf56517d``, is turned into this one; the fixture files stay.)

The files (``earlier_engines/``, written once by the released engines 0.3.0 and 0.3.1 with
``make_constant_files.py``, never regenerated): a made-up table of 1,000 rows whose columns
hold the one value 7 in some rows and are empty in the others. The released engine's own 200
rows of each file are in ``earlier_engines/frames/`` (compared exactly, every column, by
``test_old_files_generate_as_before.py``).
"""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import polars as pl
import pytest

import ectype

HERE = Path(__file__).resolve().parent / "earlier_engines"
sys.path.insert(0, str(HERE))
from make_constant_files import FILLED, ROWS  # noqa: E402

RECORD = json.loads((HERE / "record.json").read_text(encoding="utf-8"))
GENERATED = 10_000
CASES = [(name, column) for name in sorted(RECORD["files"]) for column in FILLED]


@functools.cache
def _generated(name: str, rows: int | None = None) -> pl.DataFrame:
    fp = ectype.load(HERE / name)
    assert fp.manifest.provenance.engine_version == RECORD["files"][name]["engine"]
    assert fp.manifest.dataset.source_records == ROWS
    if rows is not None:
        fp.manifest.dataset.source_records = rows
    return ectype.Generator.from_fingerprint(fp).generate(GENERATED, seed=1)


@pytest.mark.parametrize("name,column", CASES)
def test_an_earlier_file_generates_its_constants_as_released(name, column):
    """A stored value in every row (no empty cell); no stored value: every cell empty."""
    value = ectype.load(HERE / name).manifest.model.constants.get(column)
    got = _generated(name)[column]
    if value is None:
        assert got.null_count() == GENERATED, (name, column)
    else:
        assert got.null_count() == 0, (name, column)
        assert got.unique().to_list() == [value], (name, column)


@pytest.mark.parametrize("name", sorted(RECORD["files"]))
def test_an_earlier_file_keeps_its_constants_without_a_row_count(name):
    """``source_records`` 0 (the file edited in memory) changes nothing: the row count is
    not read for a constant."""
    a, b = _generated(name), _generated(name, 0)
    assert a.select(list(FILLED)).equals(b.select(list(FILLED)), null_equal=True), name


@pytest.mark.parametrize("name", ["0.3.0/constant-standard.dfp", "0.3.0/constant-strict.dfp"])
def test_a_value_of_fewer_rows_than_the_minimum_in_a_0_3_0_file_is_written_as_released(name):
    """0.3.0 stored the value of such a column (5 filled rows) and wrote it in every row (the
    recorded frame); it is generated so still."""
    fp = ectype.load(HERE / name)
    assert fp.manifest.model.constants["few_filled"] == 7
    before = pl.read_parquet(HERE / "frames" / (name.replace("/", "__") + ".parquet"))
    assert before["few_filled"].null_count() == 0
    assert _generated(name)["few_filled"].unique().to_list() == [7]
