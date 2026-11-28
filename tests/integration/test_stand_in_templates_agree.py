"""A pooled entity's stand-in agrees with the row it is drawn for (ADR-0019 addendum).

Rows whose key (an address) is too rare to keep get a stand-in, and the stand-in's group
columns (its ZIP code) come from one template row per stand-in. The stand-in is chosen among
those whose template agrees with the row's own ZIP code, so that the columns the model
generated given the ZIP code (the city) stay with it.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ectype.generation.generator import Generator
from ectype.profiler import Profiler

STREETS = ["MAIN ST", "OAK AVE", "ELM ST", "PARK RD", "LAKE DR", "HILL RD", "PINE ST", "CEDAR LN"]


def _table(n: int = 16_000, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    zips = np.arange(20850, 20890)
    city_of = np.array([f"CITY {i // 4}" for i in range(zips.size)])
    n_addr = 4000
    addr_zip = rng.integers(0, zips.size, n_addr)
    addresses = np.array([f"{rng.integers(1, 9999)} {STREETS[i % len(STREETS)]} #{i}"
                          for i in range(n_addr)])
    pick = rng.zipf(1.6, n) % n_addr
    z = addr_zip[pick]
    city = city_of[z].copy()
    stray = rng.random(n) < 0.03                       # a few rows name a neighbouring city
    city[stray] = city_of[(z[stray] + 4) % zips.size]
    return pl.DataFrame({"address": addresses[pick], "zip": zips[z], "city": city,
                         "kind": rng.choice(["restaurant", "market", "school"], n)})


def _agree(src: pl.DataFrame, syn: pl.DataFrame) -> float:
    real = set(zip(src["city"].to_list(), src["zip"].to_list()))
    return float(np.mean([p in real for p in zip(syn["city"].to_list(), syn["zip"].to_list())]))


def test_a_stand_in_keeps_the_city_of_its_zip_code():
    src = _table()
    fp = Profiler(seed=0).fit(src)
    assert "address" in fp.manifest.model.stand_ins
    # the ZIP code is a column of the address's group (here its anchor)
    assert any(g.key == "address" and "zip" in [a.column for a in g.attributes]
               + ([g.anchor.column] if g.anchor is not None else [])
               for g in fp.manifest.model.entities)
    syn = Generator(fp).generate(16_000, seed=1)
    pooled = Generator(Profiler(seed=0, rare_stand_ins="pool").fit(src)).generate(16_000, seed=1)
    # the city and ZIP code of a generated row are a pair the source has, as often as with
    # pooled rows (where no template is used)
    assert _agree(src, syn) >= _agree(src, pooled) - 0.01
    # a stand-in address has one ZIP code on every row
    stand = syn.filter(~pl.col("address").is_in(src["address"].unique().implode()))
    assert stand.height > 0
    assert stand.group_by("address").agg(pl.col("zip").n_unique())["zip"].max() == 1
