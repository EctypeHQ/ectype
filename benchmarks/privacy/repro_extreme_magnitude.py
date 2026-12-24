"""Review check: does the magnitude of one extreme row reach stored numbers?

Fabricated. (a) 60 rows (below the small-table limit of `standard`, so a summary marginal),
one row at 1,000,000. (b) 4,999 rows, one row at 1,000,000. Prints the stored marginal and
column fields with and without the row, and the largest generated value.
"""
import json

import numpy as np
import polars as pl

import ectype

print(ectype.__file__, ectype.__version__)
for n in (60, 4999):
    for k in (0, 1):
        rng = np.random.default_rng(0)
        x = rng.normal(50.0, 10.0, n).round(2)
        x[:k] = 1_000_000.0
        fp = ectype.Profiler(seed=0).fit(pl.DataFrame({"amount": x, "other": rng.integers(0, 5, n)}))
        m = fp.manifest.model.marginals["amount"]
        col = next(c for c in fp.manifest.columns if c.name == "amount")
        g = ectype.Generator(fp).generate(20_000, seed=0)
        params = {key: val for key, val in m.params.items() if not isinstance(val, (list, dict))}
        print(f"n={n} k={k} kind={m.kind} params={json.dumps(params, default=str)[:260]}")
        print(f"      column min={col.min_value} max={col.max_value} mean={getattr(col, 'mean', None)} "
              f"std={getattr(col, 'std', None)}  generated max={float(g['amount'].max()):.6g} "
              f"mean={float(g['amount'].mean()):.6g}")
