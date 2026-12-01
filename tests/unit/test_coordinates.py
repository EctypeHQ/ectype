"""Coordinate pairs modelled as one place (ADR-0017): detection, cells, decoding, privacy."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import polars as pl
import pytest

from ectype.errors import ProfilingError, ScenarioError
from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.disclosure import resolve_policy
from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.profiling import coordinates as C

POLICIES = ("strict", "standard", "research")
ISOLATED = [(42.5, -1.0), (38.2, -6.3), (41.9, -5.8), (38.9, -0.7), (42.2, -6.9)]


def points(n: int, seed: int, decimals: int = 6) -> pl.DataFrame:
    """Two towns and the country around them, with a category and a number that depend on
    where a row is."""
    rng = np.random.default_rng(seed)
    k = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])
    lat = np.where(k == 0, rng.normal(40.0, 0.05, n),
                   np.where(k == 1, rng.normal(40.4, 0.1, n), rng.uniform(39.5, 41.0, n)))
    lon = np.where(k == 0, rng.normal(-3.7, 0.06, n),
                   np.where(k == 1, rng.normal(-3.2, 0.1, n), rng.uniform(-4.5, -2.5, n)))
    return pl.DataFrame({"latitude": np.round(lat, decimals), "longitude": np.round(lon, decimals),
                         "kind": np.array(["a", "b", "c"])[k],
                         "x": np.round(rng.normal(size=n) + k, 2)})


def with_isolated(df: pl.DataFrame) -> pl.DataFrame:
    iso = pl.DataFrame({"latitude": [p[0] for p in ISOLATED],
                        "longitude": [p[1] for p in ISOLATED], "kind": ["c"] * len(ISOLATED),
                        "x": [0.5] * len(ISOLATED)})
    return pl.concat([df, iso])


# ---------------------------------------------------------------------------------- names


@pytest.mark.parametrize(("names", "pair"), [
    (["latitude", "longitude"], ("latitude", "longitude", "geographic")),
    (["Longitude", "Latitude"], ("Latitude", "Longitude", "geographic")),
    (["lat", "lng"], ("lat", "lng", "geographic")),
    (["pickup_lat", "pickup_lon", "price"], ("pickup_lat", "pickup_lon", "geographic")),
    (["decimalLatitude", "decimalLongitude"],
     ("decimalLatitude", "decimalLongitude", "geographic")),
    (["LAT_DD", "LONG_DD"], ("LAT_DD", "LONG_DD", "geographic")),
    (["Easting", "Northing"], ("Northing", "Easting", "projected")),
])
def test_pairs_are_read_from_names(names, pair):
    pairs, _ = C.name_pairs(names)
    assert pairs == [pair]


def test_names_that_do_not_make_one_pair():
    pairs, lone = C.name_pairs(["start_lat", "start_lon", "end_lat", "end_lng", "lat",
                                "long_term_debt", "x", "y"])
    assert sorted(pairs) == [("end_lat", "end_lng", "geographic"),
                             ("start_lat", "start_lon", "geographic")]
    assert {tuple(r["columns"]) for r in lone} == {("lat",), ("long_term_debt",)}
    pairs, lone = C.name_pairs(["lat", "Lat", "lon"])
    assert pairs == [] and lone[0]["columns"] == ["Lat", "lat", "lon"]
    # x and y are never read as a pair: declare them
    assert C.name_pairs(["x", "y", "X_coord", "Y_coord"])[0] == []


# ------------------------------------------------------------------------- detection


def _fit_diag(df: pl.DataFrame, **kw) -> tuple[Fingerprint, dict]:
    fp = Profiler(seed=0, **kw).fit(df)
    return fp, fp.manifest.diagnostics.get("coordinates", {})


def test_a_pair_is_detected_and_recorded():
    fp, diag = _fit_diag(points(4000, 0))
    (spec,) = fp.manifest.model.coordinates
    assert (spec.latitude, spec.longitude, spec.kind, spec.source) == (
        "latitude", "longitude", "geographic", "detected")
    assert spec.latent == "__place__latitude" and spec.decimals == [6, 6]
    (rec,) = diag["applied"]
    assert rec["cells"] >= 4000 // 24 and rec["smallest_cell"] >= rec["min_rows"] == 12
    by = {c.name: c for c in fp.manifest.columns}
    assert any("one place" in n for n in by["latitude"].notes)
    assert any("one place" in n for n in by["longitude"].notes)
    model = fp.manifest.model
    assert "latitude" not in model.marginals and "longitude" not in model.encodings
    assert "__place__latitude" in model.marginals and "__place__latitude" in model.encodings
    assert model.joint.params["first"] == ["__place__latitude"]
    assert model.joint.params["order"][0] == "__place__latitude"
    # the later columns see the place through about one bin per cell (at least 128)
    assert model.joint.params["column_bins"] == {"__place__latitude": max(128, rec["cells"])}


@pytest.mark.parametrize(("change", "reason"), [
    (lambda d: d.with_columns(pl.when(pl.int_range(pl.len()) % 50 == 0).then(None)
                              .otherwise(pl.col("latitude")).alias("latitude")),
     "one half is missing without the other on 80 row(s)"),
    (lambda d: d.with_columns(pl.lit(40.0).alias("latitude")), "constant"),
    (lambda d: d.with_columns((pl.col("latitude") * 3).alias("latitude")), "beyond ±90"),
    (lambda d: d.rename({"latitude": "longitude", "longitude": "latitude"})
     .with_columns(pl.col("latitude") * 30), "look swapped"),
    (lambda d: d.with_columns(pl.col("latitude").round(0), pl.col("longitude").round(0)),
     "distinct location(s)"),
])
def test_a_pair_that_does_not_hold_on_every_row_is_not_used(change, reason):
    fp, diag = _fit_diag(change(points(4000, 0)))
    assert fp.manifest.model.coordinates == []
    (rec,) = [r for r in diag["not_selected"] if len(r["columns"]) == 2]
    assert reason in rec["reason"]


def test_turned_off_the_columns_are_modelled_as_before():
    df = points(3000, 0)
    fp = Profiler(seed=0, coordinates="off").fit(df)
    assert fp.manifest.model.coordinates == []
    assert "coordinates" not in fp.manifest.diagnostics
    assert fp.manifest.provenance.config["coordinates"] == "off"
    assert "latitude" in fp.manifest.model.marginals
    # and the manifest has no coordinates section at all
    assert "coordinates" not in json.loads(fp.manifest.model_dump_json())["model"]


def test_a_table_without_coordinates_has_an_unchanged_manifest():
    rng = np.random.default_rng(1)
    df = pl.DataFrame({"a": rng.normal(size=500), "b": rng.integers(0, 5, 500)})
    fp = Profiler(seed=0).fit(df)
    dumped = json.loads(fp.manifest.model_dump_json())
    assert "coordinates" not in dumped["model"]
    assert "coordinates" not in dumped["provenance"]["config"]
    assert "coordinates" not in fp.manifest.diagnostics


def test_a_declared_projected_pair():
    rng = np.random.default_rng(2)
    n = 3000
    df = pl.DataFrame({"x": np.round(rng.normal(530_000, 2_000, n), 1),
                       "y": np.round(rng.normal(180_000, 1_500, n), 1),
                       "v": rng.normal(size=n)})
    fp = Profiler(seed=0, coordinates=[("y", "x")]).fit(df)
    (spec,) = fp.manifest.model.coordinates
    assert (spec.kind, spec.source) == ("projected", "declared")
    syn = Generator(fp).generate(2000, seed=3)
    assert syn["x"].null_count() == 0 and abs(syn["x"].mean() - 530_000) < 300
    assert np.allclose(syn["y"].to_numpy(), np.round(syn["y"].to_numpy(), 1))
    # confirmed mode takes declared pairs too, and detects none
    fp = Profiler(seed=0, structure="confirmed").fit(points(3000, 0))
    assert fp.manifest.model.coordinates == []


def _pair_fitted(fp) -> list:
    """What a fit decides and stores of its pairs, but the values of the arrays: the spec, the
    arrays' shapes, and the diagnostics' decision and stored count of rows."""
    diag = fp.manifest.diagnostics.get("coordinates") or {}
    return [[(c.model_dump(exclude={"arrays"}),
              sorted((name, np.shape(fp.arrays.get(ref))) for name, ref in c.arrays.items()))
             for c in fp.manifest.model.coordinates],
            [{k: d.get(k) for k in ("columns", "kind", "source", "cells", "rows")}
             for d in diag.get("applied", [])]]


def test_declared_pairs_are_checked():
    df = points(3000, 0)
    pair = [("latitude", "longitude")]

    def bad(rows: int) -> pl.DataFrame:
        return df.with_columns(pl.when(pl.int_range(pl.len()) < rows).then(None)
                               .otherwise(pl.col("longitude")).alias("longitude"))

    # restated by the release review's decision 2 (T-A's 00af37a): m rows of
    # one half refuse the pair under the family, the reason quoting stored counts; the one-row
    # refusal as released under research; m - 1 such rows decide nothing under the family
    with pytest.raises(ProfilingError, match=r"one half is missing without the other on 10 row\(s\)"):
        Profiler(coordinates=pair).fit(bad(10))
    with pytest.raises(ProfilingError, match=r"one half is missing without the other on 1 row"):
        Profiler(policy="research", coordinates=pair).fit(bad(1))
    # m - 1 rows of one half: the pair is fitted as on the table whose m - 1 rows hold neither
    # half (against the control whose rows hold both, the number of cells follows the exact
    # number of points: a finding of the review, for the release review's decision)
    neither = bad(9).with_columns(pl.when(pl.int_range(pl.len()) < 9).then(None)
                                  .otherwise(pl.col("latitude")).alias("latitude"))
    fitted = _pair_fitted(Profiler(seed=0, coordinates=pair).fit(bad(9)))
    assert fitted[0] and fitted == _pair_fitted(Profiler(seed=0, coordinates=pair).fit(neither))
    with pytest.raises(ProfilingError, match="not a source column"):
        Profiler(coordinates=[("latitude", "nope")]).fit(df)
    with pytest.raises(ValueError, match="structure='off'"):
        Profiler(structure="off", coordinates=[("latitude", "longitude")])
    with pytest.raises(ValueError, match="coordinates must be"):
        Profiler(coordinates="yes")


# ----------------------------------------------------------------------------- cells


def _cells(df: pl.DataFrame, policy: str):
    """The cells, and the points they were fitted on: fewer than the policy minimum of points
    beyond the order statistics that keep that many at or beyond them take another point's
    place first (ADR-0031), so the five isolated points set no part of the box."""
    p = df.select(["latitude", "longitude"]).to_numpy().astype(float)
    pol = resolve_policy(policy)
    return C._without_far_points(p, pol), *C.fit_cells(p, "geographic", pol, (6, 6))


@pytest.mark.parametrize("policy", POLICIES)
def test_every_cell_describes_at_least_the_policy_minimum(policy):
    df = with_isolated(points(6000, 0))
    p, cells, diag = _cells(df, policy)
    pol = resolve_policy(policy)
    min_rows, cell_min = C.min_rows_for(pol), C.cell_min_for(pol)
    assert (min_rows, cell_min) == {"strict": (24, 20), "standard": (12, 10),
                                    "research": (6, 5)}[policy]
    where = cells.locate(p)
    counts = np.bincount(where, minlength=cells.share.size)
    assert counts.min() >= min_rows and diag["smallest_cell"] == counts.min()
    for j in range(cells.share.size):
        core = C._core(p[where == j], cell_min)
        assert core.sum() >= cell_min
    # every point lies in the box of its cell; the boxes tile the bounding box
    assert np.all((p >= cells.lower[where]) & (p <= cells.upper[where]))
    area = np.prod(cells.upper - cells.lower, axis=1).sum()
    assert area == pytest.approx(np.prod(np.diff(cells.bounds, axis=1)), rel=1e-9)
    assert cells.share.sum() == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("policy", POLICIES)
def test_no_point_or_extreme_is_stored(policy):
    df = with_isolated(points(6000, 0))
    p, cells, _ = _cells(df, policy)
    held = Counter(map(tuple, p))
    pol = resolve_policy(policy)
    q = np.array([C._quantum(*cells.bounds[a], pol) for a in (0, 1)])
    # means are multiples of the policy's resolution; none is a source point
    assert np.allclose(cells.mean / q, np.round(cells.mean / q))
    assert not any(held.get(tuple(m), 0) for m in cells.mean)
    # a cut lies strictly between the values of the rows it divides, never on one: no point
    # sits on the edge of its cell, other than the edges of the bounding box
    where = cells.locate(p)
    lo, hi = cells.lower[where], cells.upper[where]
    on_cut = ((p == lo) & (lo != cells.bounds[:, 0])) | ((p == hi) & (hi != cells.bounds[:, 1]))
    assert not on_cut.any()
    # the bounding box is the range of the points it describes rounded outward to one digit
    # of its extent; the isolated points do not reach it (they did before ADR-0031: the box
    # was [[38, 43], [-7, 0]])
    assert cells.bounds.tolist() == {"research": [[38.0, 43.0], [-7.0, -0.0]]}.get(
        policy, [[39.0, 41.0], [-5.0, -2.0]])
    # nothing at or beyond an extreme source value is stored
    assert set(cells.bounds.ravel()).isdisjoint(set(p.ravel().tolist()))


@pytest.mark.parametrize("policy", POLICIES)
def test_only_a_location_shared_by_the_policy_minimum_is_stored(policy):
    """A location that at least ``cell_min`` rows share (a dock, a station) is kept as a point
    mass; one that fewer share never is."""
    pol = resolve_policy(policy)
    k = C.cell_min_for(pol)
    base = points(6000, 0)
    dock = pl.DataFrame({"latitude": [40.123456] * (3 * k), "longitude": [-3.654321] * (3 * k),
                         "kind": ["a"] * (3 * k), "x": [0.0] * (3 * k)})
    few = pl.DataFrame({"latitude": [40.2] * (k - 1), "longitude": [-3.5] * (k - 1),
                        "kind": ["a"] * (k - 1), "x": [0.0] * (k - 1)})
    p, cells, diag = _cells(pl.concat([base, dock, few]), policy)
    held = Counter(map(tuple, p))
    kept = cells.atom[cells.atom_share > 0]
    assert (40.123456, -3.654321) in set(map(tuple, kept))
    assert all(held[tuple(a)] >= k for a in kept)
    assert (40.2, -3.5) not in set(map(tuple, kept))
    assert diag["point_masses"] == len(kept)


def test_cells_round_trip_through_the_store():
    p, cells, _ = _cells(points(3000, 0), "standard")
    store = ArrayStore()
    spec = C.CoordinateSpec(latitude="latitude", longitude="longitude",
                            latent="__place__latitude", decimals=[6, 6],
                            bounds=[float(x) for x in cells.bounds.ravel()],
                            arrays=cells.to_arrays(store, "c"))
    back = C.Cells.from_spec(spec, store)
    assert np.array_equal(back.locate(p), cells.locate(p))
    rng = np.random.default_rng(0)
    s = cells.places(p, rng)
    assert np.array_equal(cells.cell_of_place(s), cells.locate(p))
    drawn = cells.draw(s, np.random.default_rng(1))
    j = cells.cell_of_place(s)
    assert np.all((drawn >= cells.lower[j]) & (drawn <= cells.upper[j]))


def test_a_damaged_tree_is_refused():
    _, cells, _ = _cells(points(3000, 0), "standard")
    with pytest.raises(Exception, match="coordinate cells"):
        C.Cells(axis=cells.axis, cut=cells.cut, left=np.zeros_like(cells.left),
                cell=cells.cell, share=cells.share, mean=cells.mean, sd=cells.sd,
                corr=cells.corr, bounds=cells.bounds)
    with pytest.raises(Exception, match="coordinate cells"):
        C.Cells(axis=cells.axis, cut=cells.cut, left=cells.left, cell=cells.cell,
                share=-cells.share, mean=cells.mean, sd=cells.sd, corr=cells.corr,
                bounds=cells.bounds)


# --------------------------------------------------------------------------- generation


def test_generation_is_reproducible_and_survives_a_save(tmp_path):
    df = points(4000, 0)
    fp = Profiler(seed=0).fit(df)
    a = Generator(fp).generate(3000, seed=5)
    path = tmp_path / "pair.dfp"
    fp.save(str(path))
    b = Generator(Fingerprint.load(str(path))).generate(3000, seed=5)
    c = Generator(fp).generate(3000, seed=5, chunk_size=700)
    assert a.equals(b)
    assert a.columns == df.columns and a.schema == df.schema
    assert c.height == 3000 and c["latitude"].null_count() == 0
    assert a["latitude"].min() >= 38.0 and a["longitude"].max() <= 0.0


def test_missing_pairs_stay_missing_together():
    df = points(4000, 0)
    gone = pl.int_range(pl.len()) % 10 == 0
    df = df.with_columns(pl.when(gone).then(None).otherwise(pl.col(c)).alias(c)
                         for c in ("latitude", "longitude"))
    fp = Profiler(seed=0).fit(df)
    assert len(fp.manifest.model.coordinates) == 1
    syn = Generator(fp).generate(4000, seed=1)
    la, lo = syn["latitude"].is_null().to_numpy(), syn["longitude"].is_null().to_numpy()
    assert np.array_equal(la, lo)
    assert abs(la.mean() - 0.1) < 0.02


def test_the_other_columns_follow_the_place():
    df = points(8000, 0)
    syn = Generator(Profiler(seed=0).fit(df)).generate(8000, seed=1)
    for frame in (df, syn):
        town = frame.filter(pl.col("kind") == "a")
        assert abs(town["latitude"].mean() - 40.0) < 0.02
        assert abs(town["longitude"].mean() - (-3.7)) < 0.02


def test_scenarios_refuse_a_coordinate_column_and_merge_keeps_shared_cells():
    from ectype.scenarios.merge import merge
    from ectype.scenarios.mutate import mutate

    fp = Profiler(seed=0).fit(points(3000, 0))
    with pytest.raises(ScenarioError, match="coordinate pair"):
        mutate(fp, shift={"latitude": 0.1})
    # the same cells in every input (a fit and its scenarios): the pair is kept (ADR-0025)
    both = merge([fp, mutate(fp, shift={"x": 1.0}).fingerprint], n_sample=2000)
    assert [p.latitude for p in both.manifest.model.coordinates] == ["latitude"]
    out = Generator(both).generate(2000, seed=1)
    assert out["latitude"].null_count() == 0 and out["x"].mean() > 0.5
    # two fits tile the points differently: refused, with both ways out
    with pytest.raises(ScenarioError, match="different cells") as err:
        merge([fp, Profiler(seed=0).fit(points(3000, 1))])
    assert "--no-coordinates" in str(err.value) and "--structure confirmed" in str(err.value)


# ------------------------------------------------------------------------------ privacy


@pytest.mark.parametrize("policy", POLICIES)
def test_isolated_locations_are_not_reproduced(policy):
    """A location far from every other source row is left out of its cell's density: no
    generated point comes near it, under any policy."""
    src = with_isolated(points(10_000, 0))
    syn = Generator(Profiler(seed=0, policy=policy).fit(src)).generate(20_000, seed=1)
    la, lo = syn["latitude"].to_numpy(), syn["longitude"].to_numpy()
    for a, b in ISOLATED:
        assert int(np.sum((np.abs(la - a) < 0.05) & (np.abs(lo - b) < 0.05))) == 0
    # coordinates with six decimals: no generated pair equals a source pair
    pairs = set(zip(src["latitude"].to_list(), src["longitude"].to_list()))
    assert not any(p in pairs for p in zip(la.tolist(), lo.tolist()))


@pytest.mark.parametrize("policy", POLICIES)
def test_exact_matches_are_no_more_frequent_than_for_fresh_rows(policy):
    """Coordinates on a lattice (two decimals) repeat, so a generated point often equals a
    source location by chance. A location held by fewer source rows than the policy
    minimum is matched no more often by generated rows than by fresh rows of the same
    population (the holdout), within the sampling error of the two samples (two standard
    errors of the difference). Under ``strict`` and ``standard`` so is every location taken
    together; ``research`` keeps the locations that five rows share as point masses, which
    its policy allows, and matches those somewhat more often."""
    n = 20_000
    src, hold = points(n, 0, decimals=2), points(n, 1, decimals=2)
    syn = Generator(Profiler(seed=0, policy=policy).fit(src)).generate(n, seed=1)
    held = Counter(zip(src["latitude"].to_list(), src["longitude"].to_list()))
    k = C.cell_min_for(resolve_policy(policy))

    def share(df: pl.DataFrame, lo: int, hi: int) -> float:
        m = np.array([held.get(p, 0) for p in zip(df["latitude"].to_list(),
                                                   df["longitude"].to_list())])
        return float(np.mean((m >= lo) & (m <= hi)))
    def noise(x: float) -> float:
        return 2.0 * float(np.sqrt(2.0 * x * (1.0 - x) / n))
    checks = [(1, 1), (1, k - 1)] + ([(1, 10**9)] if policy != "research" else [])
    for lo, hi in checks:
        fresh = share(hold, lo, hi)
        assert share(syn, lo, hi) <= fresh + noise(fresh), (lo, hi)


@pytest.mark.parametrize("joint", ["chain_copula", "gaussian_copula", "independent"])
def test_how_the_joint_model_holds_the_place_is_recorded(joint):
    """Only the chain copula has an order to put the place first in; with any other joint
    model the columns of the pair say that it is modelled without conditioning."""
    fp = Profiler(seed=0, joint=joint).fit(points(3000, 0))
    (rec,) = fp.manifest.diagnostics["coordinates"]["applied"]
    by = {c.name: c for c in fp.manifest.columns}
    notes = [n for c in ("latitude", "longitude") for n in by[c].notes
             if "without conditioning" in n]
    assert rec["joint"] == joint
    if joint == "chain_copula":
        assert rec["conditioning"] == "first" and notes == []
        assert fp.manifest.model.joint.params["first"] == ["__place__latitude"]
    else:
        assert rec["conditioning"] == "none" and len(notes) == 2
        assert joint in notes[0]
    syn = Generator(fp).generate(1000, seed=1)
    assert syn["latitude"].null_count() == 0


def test_column_bins_of_the_chain_are_checked():
    from ectype.models.chain import MAX_BINS, ChainCopula

    rng = np.random.default_rng(0)
    z = rng.standard_normal((2000, 3))
    pol = resolve_policy("standard")
    fit = ChainCopula.fit(z, ["a", "b", "c"], policy=pol, column_bins={"a": 1024})
    assert fit.info["column_bins"] == {"a": 1024}
    assert fit._cols[0].n_bins > 128 and fit._cols[1].n_bins <= 129
    store = ArrayStore()
    back = ChainCopula.from_spec(fit.to_spec(store, "j."), store)
    assert np.allclose(back.sample(500, np.random.default_rng(1)),
                       fit.sample(500, np.random.default_rng(1)))
    with pytest.raises(ValueError, match="column_bins"):
        ChainCopula.fit(z, ["a", "b", "c"], policy=pol, column_bins={"a": MAX_BINS + 1})
