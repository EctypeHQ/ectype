"""polars alone: the grouped mean of one frame, called N times in this process, and the plain
mean without a group_by (fabricated numbers; no ectype). Prints the polars version, the thread
count and, per form, the number of distinct results (by the bytes of the result) in N calls.

    POLARS_MAX_THREADS=1 python benchmarks/tools/polars_grouped_mean.py [N]
"""
import collections
import hashlib
import sys

import numpy as np
import polars as pl

n_calls = int(sys.argv[1]) if len(sys.argv) > 1 else 300
r = np.random.default_rng(3)
keys = np.repeat(np.arange(600), r.poisson(2.5, 600))          # 600 keys, about 1,500 rows
df = pl.DataFrame({"k": keys, "v": np.round(np.exp(r.normal(3.5, 0.4, keys.size)), 2)})
FORMS = {
    "group_by.agg(mean)": lambda: df.group_by("k").agg(pl.col("v").mean()).sort("k")["v"],
    "group_by(maintain_order).agg(mean)": lambda: df.group_by("k", maintain_order=True)
    .agg(pl.col("v").mean())["v"],
    "group_by.agg(sum / count)": lambda: df.group_by("k").agg(
        pl.col("v").sum() / pl.col("v").count()).sort("k")["v"],
    "group_by.agg(std)": lambda: df.group_by("k").agg(pl.col("v").std()).sort("k")["v"],
    "group_by.agg(median)": lambda: df.group_by("k").agg(pl.col("v").median()).sort("k")["v"],
    "group_by.agg(abs().mean())": lambda: df.group_by("k").agg(pl.col("v").abs().mean())
    .sort("k")["v"],
    "Series.mean()":lambda: pl.Series([df["v"].mean()]),
    "select(mean)": lambda: df.select(pl.col("v").mean())["v"],
    "select(mean().over(k))": lambda: df.select(pl.col("v").mean().over("k"))["v"],
}
print("polars", pl.__version__, "threads", pl.thread_pool_size(), "calls", n_calls)
for name, f in FORMS.items():
    c = collections.Counter(hashlib.sha256(f().to_numpy().tobytes()).hexdigest()[:12]
                            for _ in range(n_calls))
    print(f"{name}: {len(c)} distinct {dict(c)}")
