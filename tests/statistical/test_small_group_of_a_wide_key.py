"""A small group whose key is one label among hundreds: the trees of a column with more labels
than ``MAX_CLASSES`` saw its less frequent labels as one class, so the group's rows took the
values of the others."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype


def _stores(seed: int) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    shops, weeks, goods = 120, 20, 20
    kinds = [("A" if s % 12 == 0 else "B", "shop", float(r.normal(0, 0.4)))
             for s in range(shops)] + [("A", "direct", 2.2), ("B", "direct", 4.0)]
    effect = r.normal(0, 0.8, goods)[:, None]
    out = []
    for i, (region, channel, level) in enumerate(kinds):
        n = weeks - (region == "A" or channel == "direct")     # none of the most frequent
        y = np.exp(5 + level + effect + r.normal(0, 0.4, (goods, n)))
        k = goods * n
        out.append(pl.DataFrame({
            "region": [region] * k, "channel": [channel] * k, "store": [f"S{i:03d}"] * k,
            "week": np.tile(np.arange(n), goods), "sales": y.ravel().round(2)}))
    return pl.concat(out)


@pytest.mark.parametrize("policy", ["standard", "strict", "research"])
def test_the_small_group_keeps_its_own_values(policy):
    df = _stores(0)
    out = ectype.Generator(ectype.fit(df, temporal=None, policy=policy)).generate(df.height, seed=1)
    for region in ("A", "B"):
        pick = (pl.col("region") == region) & (pl.col("channel") == "direct")
        real, made = (d.filter(pick)["sales"].median() for d in (df, out))
        assert 0.6 < made / real < 1.6, (region, real, made)
