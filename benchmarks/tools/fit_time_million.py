"""Fit time of two fabricated tables of a million rows (one plain, one panel), for the cost of
keeping an unordered result's order (``maintain_order=True``) in the fit.

    python benchmarks/tools/fit_time_million.py OUT.json [repeats]

Each table is fitted ``repeats`` times (default 2) under ``standard`` with seed 0 in this one
process; the wall time of each fit, polars' thread count and the engine's path are written to
``OUT.json``. Run it once per commit on one machine with the same ``POLARS_MAX_THREADS``; the
tables are made up (random numbers, invented codes).
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import time

import numpy as np
import polars as pl

import ectype

N = 1_000_000


def plain(n: int = N) -> pl.DataFrame:
    r = np.random.default_rng(5)
    syl = np.array(["ka", "lo", "mi", "ne", "po", "ru", "sa", "ti", "vo", "ze"])
    k = 4000
    users = np.char.add(np.char.add(syl[r.integers(0, 10, k)], syl[r.integers(0, 10, k)]),
                        r.integers(1, 999, k).astype(str))
    domains = np.array([f"{a}{b}.com" for a in syl for b in syl])
    u = r.integers(0, k, n)
    email = np.char.add(np.char.add(users[u], "@"), domains[u % domains.size])
    seg = r.choice(["a", "b", "c", "d", "e"], n, p=[0.4, 0.25, 0.15, 0.12, 0.08])
    x = r.normal(0, 1, n) + (seg == "a")
    day = dt.date(2023, 1, 1)
    return pl.DataFrame({
        "email": email,
        "segment": seg,
        "city": r.choice(["Oslo", "oslo", "Lima", "Faro", "Nice", "Rome"], n),
        "code": [f"C-{i % 9000:04d}" for i in range(n)],
        "amount": np.round(np.exp(r.normal(3, 1, n)), 2),
        "x": np.round(x, 3),
        "count": r.poisson(3, n),
        "flag": r.random(n) < 0.2,
        "day": pl.Series(np.datetime64(day) + r.integers(0, 700, n).astype("timedelta64[D]")
                         ).cast(pl.Date),
    })


def panel(n_e: int = 2000, n_t: int = 500) -> pl.DataFrame:
    r = np.random.default_rng(6)
    level = np.exp(r.normal(5, 0.5, n_e))
    y = np.repeat(level, n_t) * np.exp(r.normal(0, 0.1, n_e * n_t))
    spikes = r.choice(y.size, min(500, y.size // 10), replace=False)
    y[spikes] *= 4
    start = dt.date(2015, 1, 5)
    weeks = pl.date_range(start, start + dt.timedelta(weeks=n_t - 1), interval="1w",
                          eager=True)
    return pl.DataFrame({"store": np.repeat([f"S{i:04d}" for i in range(n_e)], n_t),
                         "week": pl.concat([weeks] * n_e),
                         "sales": np.round(y, 2)})


def main() -> int:
    out = sys.argv[1]
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    res = {"ectype": ectype.__file__, "threads": pl.thread_pool_size(), "fits": {}}
    for name, make, kw in (("plain", plain, {}),
                           ("panel", panel, {"temporal": {"time_col": "week",
                                                          "entity_col": "store"}})):
        df = make()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            ectype.Profiler("standard", seed=0, **kw).fit(df)
            times.append(round(time.perf_counter() - t0, 2))
            print(name, df.shape, times[-1], flush=True)
        res["fits"][name] = {"rows": df.height, "columns": df.width, "seconds": times}
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
