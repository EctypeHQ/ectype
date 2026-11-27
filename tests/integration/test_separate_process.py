"""Generation needs only the .dfp: a fresh interpreter with no access to the source data."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import polars as pl

from ectype.profiler import Profiler

CODE = r"""
import json, sys
from ectype.generation.generator import Generator
g = Generator.from_fingerprint(sys.argv[1])
df = g.generate(1000, seed=3, chunk_size=256)
print(json.dumps({
    "height": df.height,
    "schema": {k: str(v) for k, v in df.schema.items()},
    "id_unique": df["id"].n_unique(),
    "fingerprint_hash": g.last_manifest.fingerprint_hash,
}))
"""


def _source(n: int = 300) -> pl.DataFrame:
    rng = np.random.default_rng(42)
    x = rng.normal(50, 10, size=n)
    return pl.DataFrame({
        "id": np.arange(n),
        "x": x,
        "y": x * 0.5 + rng.normal(0, 2, size=n),
        "grp": rng.choice(["a", "b", "c"], n),
        "flag": rng.random(n) > 0.3,
        "day": pl.date_range(pl.date(2022, 1, 1), pl.date(2022, 12, 31), eager=True)[:n],
        "z": x + 1,
    })


def test_generate_in_separate_process(tmp_path):
    src = _source()
    fp = Profiler(seed=0, derived={"z": "x + 1"}, constraints=["x > 0"]).fit(src)
    work = tmp_path / "isolated"
    work.mkdir()
    path = fp.save(work / "model.dfp")
    del src  # the child never sees the source frame; only the .dfp is on disk
    assert [p.name for p in work.iterdir()] == ["model.dfp"]

    proc = subprocess.run([sys.executable, "-c", CODE, str(path)], cwd=work,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["height"] == 1000
    assert out["id_unique"] == 1000
    assert out["schema"] == {"id": "Int64", "x": "Float64", "y": "Float64", "grp": "String",
                             "flag": "Boolean", "day": "Date", "z": "Float64"}
    assert out["fingerprint_hash"] == fp.content_hash()
