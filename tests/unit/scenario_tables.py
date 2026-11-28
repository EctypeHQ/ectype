"""Fabricated tables shared by the scenario tests (every value made up)."""

from __future__ import annotations

import numpy as np
import polars as pl

N = 3000


def shop(seed: int, n: int = N, *, price_mu: float = 3.0, north: float = 0.4,
         cities: tuple[str, ...] = ("oslo", "rome", "lima", "kyiv", "faro", "nice")
         ) -> pl.DataFrame:
    """Orders with a bank and its city (an entity group), three counts and their total (a
    sum), and a ship date 1 to 7 days after the order date (an ordering)."""
    rng = np.random.default_rng(seed)
    banks = [f"bk{i:02d}" for i in range(40)]
    city = {b: cities[i % len(cities)] for i, b in enumerate(banks)}
    p = np.r_[np.full(20, 3.0), np.full(20, 1.0)]
    bank = rng.choice(banks, n, p=p / p.sum())
    a, b, c = rng.poisson(5 + 2 * seed % 3, n), rng.poisson(3, n), rng.poisson(2, n)
    order = rng.integers(19358, 19358 + 365, n)
    return pl.DataFrame({
        "bank": bank, "bank_city": [city[x] for x in bank],
        "region": rng.choice(["north", "south", "east"], n,
                             p=[north, 0.6 - north / 2, 0.4 - north / 2]),
        "a": a, "b": b, "c": c, "total": a + b + c,
        "price": np.round(np.exp(rng.normal(price_mu, 0.5, n)), 2),
        "order_date": pl.Series(order).cast(pl.Date),
        "ship_date": pl.Series(order + rng.integers(1, 8, n)).cast(pl.Date),
    })
