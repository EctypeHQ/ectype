"""Does a fingerprint give back a count of empty cells below the minimum? Fabricated data."""
import json

import numpy as np
import polars as pl

import ectype

rng = np.random.default_rng(0)
n = 10_000
for k in (0, 1, 3, 9, 10, 25):
    x = rng.normal(50, 10, n).round(1).tolist()
    c = rng.choice(["a", "b", "c"], n).tolist()
    for i in range(k):
        x[i * 7] = None
        c[i * 11 + 1] = None
    df = pl.DataFrame({"x": x, "c": c, "y": rng.integers(0, 100, n)})
    for policy in ("strict", "standard"):
        fp = ectype.Profiler(policy=policy, seed=0).fit(df)
        man = json.loads(fp.manifest.model_dump_json())
        cols = {col["name"]: col.get("null_fraction") for col in man["columns"]}
        text = json.dumps(man)
        out = ectype.Generator(fp).generate(100_000, seed=0)
        print(k, policy, "rows", man.get("n_rows", man.get("rows")),
              "null_fraction", cols,
              "generated nulls per 100k", out["x"].null_count(), out["c"].null_count())
