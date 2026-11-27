"""Chunk/worker-invariance contract of generation.parallel (M32)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.generation.generator import Generator
from ectype.generation.parallel import generate_parallel
from ectype.profiler import Profiler

N = 30_000
CHUNK = 5_000
SEED = 7


def _source(n: int = 600) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    a = rng.normal(10, 2, size=n)
    return pl.DataFrame({
        "id": np.arange(100, 100 + n),
        "code": [f"AB-{i:04d}" for i in range(n)],
        "a": pl.Series(np.where(rng.random(n) < 0.1, np.nan, a)).fill_nan(None),
        "b": rng.poisson(3, size=n).astype(np.int64),
        "c": rng.choice(["x", "y", "z"], n),
        "d": rng.random(n) > 0.5,
        "dt": pl.date_range(pl.date(2020, 1, 1), pl.date(2022, 1, 1), eager=True)[:n],
    })


@pytest.fixture(scope="module")
def fp_path(tmp_path_factory):
    fp = Profiler(seed=1, constraints=["b <= 8"]).fit(_source())
    p = tmp_path_factory.mktemp("fp") / "model.dfp"
    fp.save(p)
    return p


@pytest.fixture(scope="module")
def sequential(fp_path, tmp_path_factory):
    out = tmp_path_factory.mktemp("seq") / "seq.parquet"
    manifest = Generator.from_fingerprint(fp_path).generate_to(out, N, SEED, chunk_size=CHUNK)
    return out, manifest


@pytest.mark.parametrize("workers", [1, 2])
def test_parallel_equals_sequential(fp_path, sequential, tmp_path, workers):
    seq_path, seq_manifest = sequential
    out = tmp_path / f"par{workers}.parquet"
    manifest = generate_parallel(fp_path, N, SEED, chunk_size=CHUNK, workers=workers, path=out)
    a, b = pl.read_parquet(seq_path), pl.read_parquet(out)
    assert b.height == N
    assert a.equals(b)
    assert out.read_bytes() == seq_path.read_bytes()
    assert manifest.config_hash == seq_manifest.config_hash
    assert manifest.rows_sampled == seq_manifest.rows_sampled
    assert manifest.constraints == seq_manifest.constraints
    assert b.get_column("id").n_unique() == N
    assert not any(p.name.startswith(".ts-parallel-") for p in tmp_path.iterdir())


def test_in_memory_fingerprint_and_csv(fp_path, tmp_path):
    from ectype.fingerprint.core import Fingerprint

    fp = Fingerprint.load(fp_path)
    n = 2_500
    out = tmp_path / "par.csv"
    generate_parallel(fp, n, 3, chunk_size=1_000, workers=2, path=out)
    seq = tmp_path / "seq.csv"
    Generator(fp).generate_to(seq, n, 3, chunk_size=1_000)
    assert out.read_bytes() == seq.read_bytes()


def test_bad_arguments(fp_path, tmp_path):
    with pytest.raises(ValueError, match="workers"):
        generate_parallel(fp_path, 10, 0, chunk_size=5, workers=0, path=tmp_path / "x.parquet")
    with pytest.raises(ValueError, match="format"):
        generate_parallel(fp_path, 10, 0, chunk_size=5, path=tmp_path / "x.xlsx")
