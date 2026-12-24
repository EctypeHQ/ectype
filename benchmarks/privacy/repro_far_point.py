"""Review check: does one far point set the stored box of a coordinate pair?

Fabricated: 4,999 points around (48.85, 2.35), and k points at (40.0, -3.7). Prints every
stored number of the manifest whose path mentions the coordinate model's bounds, and the
range of generated points.
"""
import json

import numpy as np
import polars as pl

import ectype

print(ectype.__file__, ectype.__version__)


def walk(prefix, obj, out):
    if isinstance(obj, dict):
        for key, val in obj.items():
            walk(f"{prefix}.{key}", val, out)
    elif isinstance(obj, list):
        if len(obj) <= 8 and all(isinstance(v, (int, float)) for v in obj):
            out[prefix] = obj
        else:
            for i, val in enumerate(obj[:50]):
                walk(f"{prefix}[{i}]", val, out)
    else:
        out[prefix] = obj


for k in (0, 1, 9, 10):
    rng = np.random.default_rng(0)
    n = 4999
    lat = 48.85 + rng.normal(0, 0.04, n)
    lon = 2.35 + rng.normal(0, 0.06, n)
    lat[:k], lon[:k] = 40.0, -3.7
    df = pl.DataFrame({"latitude": lat.round(5), "longitude": lon.round(5),
                       "visits": rng.integers(0, 20, n)})
    fp = ectype.Profiler(seed=0).fit(df)
    flat = {}
    walk("", json.loads(fp.manifest.model_dump_json()), flat)
    hits = {p: v for p, v in flat.items()
            if any(w in p.lower() for w in ("box", "bbox", "bounds", "extent"))}
    g = ectype.Generator(fp).generate(20_000, seed=0)
    print(f"k={k}", json.dumps(hits, default=str)[:600])
    print("     columns min/max: " + ", ".join(
        f"{c.name} [{c.min_value}, {c.max_value}]" for c in fp.manifest.columns[:2]))
    print(f"     generated latitude [{g['latitude'].min():.3f}, {g['latitude'].max():.3f}] "
          f"longitude [{g['longitude'].min():.3f}, {g['longitude'].max():.3f}]  "
          f"below 45 N: {int((g['latitude'] < 45).sum())}")
