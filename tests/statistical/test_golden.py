"""Golden-file test of the reproducibility contract (§5.3).

A fixed small synthetic dataset is fitted with a fixed seed, 500 rows are generated with seed 7
and the SHA-256 of the Parquet and CSV bytes is compared with ``tests/golden/generation.json``.

The contract only covers the same engine version and pinned dependency versions. The test
fails when the stored engine version is not the installed one (a version bump re-records the
golden values) and is skipped when only the library versions differ. To (re)record the golden
values after an intentional change, run::

    ECTYPE_UPDATE_GOLDEN=1 .venv/Scripts/python -m pytest tests/statistical/test_golden.py
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ectype._version import __version__
from ectype.generation.generator import Generator
from ectype.generation.manifest import dependency_versions
from ectype.profiler import Profiler

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "generation.json"
N, SEED, CHUNK = 500, 7, 128


def _dataset() -> pl.DataFrame:
    rng = np.random.default_rng(20240601)
    n = 400
    qty = rng.poisson(4, size=n) + 1
    price = np.round(rng.lognormal(3, 0.5, size=n), 2)
    age = np.round(rng.normal(40, 12, size=n))
    income = np.where(rng.random(n) < 0.08, np.nan, np.round(1000 + 50 * age +
                                                             rng.normal(0, 300, n), 2))
    return pl.DataFrame({
        "order_id": np.arange(1, n + 1),
        "sku": [f"SK-{i:05d}" for i in rng.permutation(n)],
        "region": rng.choice(["north", "south", "east", "west"], n, p=[.4, .3, .2, .1]),
        "member": rng.random(n) < 0.35,
        "age": age,
        "income": pl.Series(income).fill_nan(None),
        "quantity": qty.astype(np.int64),
        "unit_price": price,
        "ordered": pl.date_range(pl.date(2023, 1, 1), pl.date(2024, 12, 31), eager=True)
        .sample(n, with_replacement=True, seed=3),
        "revenue": qty * price,
    })


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(tmp_path: Path) -> dict:
    fp = Profiler(seed=11, derived={"revenue": "quantity * unit_price"},
                  constraints=["unit_price > 0"], name="golden",
                  overrides={"quantity": {"logical_type": "discrete"}}).fit(_dataset())
    gen = Generator.from_fingerprint(fp)
    pq_path, csv_path = tmp_path / "golden.parquet", tmp_path / "golden.csv"
    gen.generate_to(pq_path, N, SEED, chunk_size=CHUNK)
    gen.generate_to(csv_path, N, SEED, chunk_size=CHUNK)
    return {
        "engine_version": __version__,
        "dependencies": dependency_versions(),
        "n": N, "seed": SEED, "chunk_size": CHUNK,
        "fingerprint_hash": fp.content_hash(),
        "parquet_sha256": _sha(pq_path),
        "csv_sha256": _sha(csv_path),
    }


def test_golden_generation(tmp_path):
    current = _record(tmp_path)
    if os.environ.get("ECTYPE_UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return
    if not GOLDEN.exists():
        pytest.fail(f"{GOLDEN} is missing; record it with ECTYPE_UPDATE_GOLDEN=1")
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    # A version bump re-records the golden values: a file recorded by another engine version
    # is a stale record, not another environment, and fails (it skipped silently from the
    # merge of 0.3.1 into the 0.3.2 work on, while the generated rows moved).
    assert golden["engine_version"] == current["engine_version"], (
        f"the golden values were recorded by engine {golden['engine_version']}, this is "
        f"{current['engine_version']}: re-record them with ECTYPE_UPDATE_GOLDEN=1")
    if golden["dependencies"] != current["dependencies"]:
        pytest.skip("golden values were recorded with other library versions "
                    f"({golden['dependencies']}, here {current['dependencies']}); outside "
                    "the bit-for-bit contract")
    assert current["fingerprint_hash"] == golden["fingerprint_hash"], (
        "the fitted fingerprint changed (profiler/model change); if intended, re-record with "
        "ECTYPE_UPDATE_GOLDEN=1")
    assert current["parquet_sha256"] == golden["parquet_sha256"]
    assert current["csv_sha256"] == golden["csv_sha256"]


def test_golden_run_is_repeatable(tmp_path):
    """Independent of the stored file: two runs in this process give identical bytes."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert _record(tmp_path / "a") == _record(tmp_path / "b")
