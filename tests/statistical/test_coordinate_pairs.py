"""Recovery of a coordinate pair with a known outline (ADR-0017).

The fabricated table is a stretch of coast: land west of a wavy coastline, a round lake on the
land, two towns and the countryside between them, and a value that falls with the distance
from the sea. Every source point is on land. Fitted with the pair modelled as one place (the
default) and with ``coordinates="off"`` (each coordinate its own column, as before), the share
of generated points in the sea or the lake is the measure of whether the outline was kept.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.generation.generator import Generator
from ectype.profiler import Profiler

pytestmark = pytest.mark.slow

LAKE = (38.0, -122.25, 0.12)          # centre latitude, centre longitude, radius in degrees


def coast(lat: np.ndarray) -> np.ndarray:
    """Longitude of the coastline at ``lat``: land lies west of it."""
    return -121.6 + 0.25 * np.sin(3.0 * (lat - 37.0))


def on_land(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lake = (lat - LAKE[0]) ** 2 + ((lon - LAKE[1]) * np.cos(np.radians(38.0))) ** 2 \
        < LAKE[2] ** 2
    return (lon < coast(lat)) & (lon > -123.0) & (lat > 37.0) & (lat < 39.0) & ~lake


def fabricated(n: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    lat, lon, region = [], [], []
    while len(lat) < n:
        m = 4 * n
        kind = rng.choice(3, size=m, p=[0.35, 0.25, 0.40])
        la = np.where(kind == 0, rng.normal(37.5, 0.06, m),
                      np.where(kind == 1, rng.normal(38.6, 0.05, m), rng.uniform(37.0, 39.0, m)))
        lo = np.where(kind == 0, rng.normal(-121.85, 0.06, m),
                      np.where(kind == 1, rng.normal(-121.95, 0.05, m),
                               rng.uniform(-123.0, -121.3, m)))
        keep = on_land(la, lo)
        lat += la[keep].tolist()
        lon += lo[keep].tolist()
        region += np.array(["town_a", "town_b", "rural"])[kind[keep]].tolist()
    lat_a, lon_a = np.round(np.array(lat[:n]), 4), np.round(np.array(lon[:n]), 4)
    dist = coast(lat_a) - lon_a
    value = np.round(100 + 400 * np.exp(-dist / 0.15) + rng.normal(0, 20, n), 1)
    return pl.DataFrame({"lat": lat_a, "lon": lon_a, "region": region[:n], "value": value,
                         "noise": np.round(rng.normal(0, 1, n), 3)})


@pytest.fixture(scope="module")
def runs() -> dict[str, tuple[pl.DataFrame, object]]:
    src = fabricated(20_000, 0)
    out = {}
    for mode in ("auto", "off"):
        fp = Profiler(seed=0, coordinates=mode).fit(src)
        out[mode] = (Generator(fp).generate(20_000, seed=1), fp)
    out["source"] = (src, None)
    return out


def _off_land(df: pl.DataFrame) -> float:
    return float((~on_land(df["lat"].to_numpy(), df["lon"].to_numpy())).mean())


def test_the_pair_is_found_and_modelled_as_one_place(runs):
    _, fp = runs["auto"]
    pairs = fp.manifest.model.coordinates
    assert [(p.latitude, p.longitude, p.kind) for p in pairs] == [("lat", "lon", "geographic")]
    assert "lat" not in fp.manifest.model.marginals and "lon" not in fp.manifest.model.marginals
    assert fp.manifest.model.joint.params["first"] == ["__place__lat"]
    _, off = runs["off"]
    assert off.manifest.model.coordinates == []


def test_generated_points_keep_the_outline(runs):
    syn, _ = runs["auto"]
    syn_off, _ = runs["off"]
    assert _off_land(runs["source"][0]) < 0.001         # (rounding to four decimals)
    # with the pair a point leaves the land only inside a cell that touches the coast or the
    # lake (0.17% of the rows when this was written); each coordinate on its own puts more
    # than ten times as many in the sea and the lake (1.95%)
    assert _off_land(syn) < 0.004
    assert _off_land(syn_off) > 4 * _off_land(syn)


def test_the_other_columns_follow_the_place(runs):
    src, _ = runs["source"]
    syn, _ = runs["auto"]
    for region in ("town_a", "town_b", "rural"):
        s, g = src.filter(pl.col("region") == region), syn.filter(pl.col("region") == region)
        assert abs(g.height / syn.height - s.height / src.height) < 0.02
        # the towns are where they are: the mean position of a region's rows
        assert abs(g["lat"].mean() - s["lat"].mean()) < 0.03
        assert abs(g["lon"].mean() - s["lon"].mean()) < 0.03
    # the value falls with the distance from the sea
    for frame in (src, syn):
        d = coast(frame["lat"].to_numpy()) - frame["lon"].to_numpy()
        near, far = frame["value"].to_numpy()[d < 0.1], frame["value"].to_numpy()[d > 0.5]
        assert near.mean() > 250 and far.mean() < 150
    d_src = coast(src["lat"].to_numpy()) - src["lon"].to_numpy()
    d_syn = coast(syn["lat"].to_numpy()) - syn["lon"].to_numpy()
    r_src = np.corrcoef(d_src, src["value"].to_numpy())[0, 1]
    r_syn = np.corrcoef(d_syn, syn["value"].to_numpy())[0, 1]
    assert abs(r_src - r_syn) < 0.05


def test_the_spread_of_each_coordinate_is_kept(runs):
    src, _ = runs["source"]
    syn, _ = runs["auto"]
    for c in ("lat", "lon"):
        qs = np.quantile(src[c].to_numpy(), [0.05, 0.25, 0.5, 0.75, 0.95])
        qg = np.quantile(syn[c].to_numpy(), [0.05, 0.25, 0.5, 0.75, 0.95])
        assert np.max(np.abs(qs - qg)) < 0.03
    # four decimals, as in the source
    assert np.allclose(syn["lat"].to_numpy(), np.round(syn["lat"].to_numpy(), 4))
