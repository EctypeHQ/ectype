"""The rows every old fingerprint of ``tests/compat/fingerprints`` generates (200 rows, seed 1,
as ``tests/compat/test_old_files_generate_as_before.py``), written as Parquet with the CSV
hash beside it, so that two platforms can be compared cell by cell (0.3.2,
item 9). The files are fabricated test fixtures.

    python benchmarks/tools/old_files_frames.py OUT_DIR
    python benchmarks/tools/old_files_frames.py compare DIR_A DIR_B
    python benchmarks/tools/old_files_frames.py files OUT_DIR   # generate_to, CSV and Parquet
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
COMPAT = ROOT / "tests" / "compat"


def write(out: str) -> None:
    import ectype
    from ectype.generation.manifest import dependency_versions

    rec = json.loads((COMPAT / "generation_hashes.json").read_text(encoding="utf-8"))
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    lines = {"platform": platform.platform(), "python": sys.version.split()[0],
             "ectype": ectype.__file__, "dependencies": dependency_versions(), "files": {}}
    for name in sorted(rec["hashes"]):
        fp = ectype.load(COMPAT / "fingerprints" / name)
        df = ectype.Generator.from_fingerprint(fp).generate(rec["rows"], seed=rec["seed"])
        buf = io.BytesIO()
        df.write_csv(buf)
        h = hashlib.sha256(buf.getvalue()).hexdigest()
        df.write_parquet(o / (name.replace("/", "__") + ".parquet"))
        lines["files"][name] = {"hash": h, "recorded": rec["hashes"][name],
                                "equal": h == rec["hashes"][name]}
    (o / "hashes.json").write_text(json.dumps(lines, indent=1), encoding="utf-8")
    print(sum(v["equal"] for v in lines["files"].values()), "of", len(lines["files"]),
          "equal to the record")


def compare(a: str, b: str) -> None:
    import numpy as np
    import polars as pl

    for pa in sorted(Path(a).glob("*.parquet")):
        pb = Path(b) / pa.name
        x, y = pl.read_parquet(pa), pl.read_parquet(pb)
        if x.equals(y):
            print(f"{pa.name}: equal")
            continue
        print(f"{pa.name}: DIFFER (shape {x.shape} / {y.shape})")
        for c in x.columns:
            if c not in y.columns or x[c].dtype != y[c].dtype:
                print(f"   {c}: column or dtype differs")
                continue
            ne = ~(x[c].eq_missing(y[c])).to_numpy()
            if not ne.any():
                continue
            i = np.flatnonzero(ne)
            msg = f"   {c}: {ne.sum()} of {len(ne)} cells differ; first rows {i[:5].tolist()}: "
            msg += ", ".join(f"{x[c][int(j)]!r} / {y[c][int(j)]!r}" for j in i[:3])
            if x[c].dtype.is_numeric():
                d = (x[c].cast(pl.Float64) - y[c].cast(pl.Float64)).abs().to_numpy()[ne]
                msg += f"; largest abs diff {np.nanmax(d):.3g}"
            print(msg)


def files(out: str) -> None:
    """Each copula file of format 0.5.0 written through the public ``generate_to`` (CSV and
    Parquet, 2,000 rows, seed 1, chunk size 500), for a byte comparison across platforms."""
    import ectype

    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    for name in ("features-chain_copula", "features-forest_copula",
                 "features-gaussian_mixture_copula", "features-gaussian_copula"):
        fp = ectype.load(COMPAT / "fingerprints" / "0.5.0" / f"{name}.dfp")
        gen = ectype.Generator.from_fingerprint(fp)
        for ext in ("csv", "parquet"):
            gen.generate_to(o / f"{name}.{ext}", 2000, seed=1, chunk_size=500)
    print(ectype.__file__)


if __name__ == "__main__":
    if sys.argv[1] == "files":
        files(sys.argv[2])
    elif sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        write(sys.argv[1])
