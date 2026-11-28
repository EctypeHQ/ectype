"""The steps that run after decoding, together (ADR-0012, ADR-0013, ADR-0014).

One fabricated table of shipments has all of them: a dispatch date on working days (a
calendar), three counts that add up to a total (a sum), a depot with its yard, dock count and
zone (an entity group) and a batch key shared by a few rows (a reference key). Each step must
hold on every generated row, and none may undo another. Every name and number is made up.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.calibration.calibrator import calibrate
from ectype.errors import ProfilingError, ScenarioError
from ectype.fingerprint.core import Fingerprint
from ectype.generation.generator import Generator
from ectype.generation.parallel import generate_parallel
from ectype.profiler import Profiler
from ectype.profiling.reference import group_sizes
from ectype.scenarios import merge, mutate
from ectype.types import Role
from ectype.validation.validator import validate

N = 8000
PARTS = ["pallets_frozen", "pallets_chilled", "pallets_dry"]
TOTAL = "pallets"
OVERRIDES = {"depot_yard": {"logical_type": "categorical"}}


def shipments(n: int = N, seed: int = 0, *, k: int = 150, depots: bool = True) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    pop = np.random.default_rng(42)
    yard = np.array([f"Yard {i} / {pop.integers(100, 999)}" for i in range(k)])
    zone = np.array(["north", "south", "east", "west", "centre"])[pop.integers(0, 5, k)]
    docks = 100 + 3 * np.arange(k)
    w = 1.0 / np.arange(1, k + 1) ** 0.7
    depot = rng.choice(k, n, p=w / w.sum())
    # working days only: a weekly pattern
    day = rng.integers(0, 700, n)
    date = np.datetime64("2024-01-01") + day.astype("timedelta64[D]")
    weekday = (day % 7)                               # 2024-01-01 is a Monday
    date = np.where(weekday >= 5, date - (weekday - 4).astype("timedelta64[D]"), date)
    frozen = rng.poisson(4 + 2 * (depot % 3), n)
    chilled = rng.poisson(6, n)
    dry = rng.poisson(20 + depot % 10, n)
    sizes = rng.choice([1, 2, 3, 5], n, p=[0.45, 0.3, 0.15, 0.1])
    sizes = sizes[: int(np.searchsorted(np.cumsum(sizes), n)) + 1]
    batch = np.repeat(rng.permutation(np.arange(40_000, 40_000 + sizes.size)), sizes)[:n]
    cols: dict[str, object] = {
        "dispatched": pl.Series(date).cast(pl.Date),
        TOTAL: frozen + chilled + dry,
        "pallets_frozen": frozen,
        "pallets_chilled": chilled,
        "pallets_dry": dry,
        "batch_id": rng.permutation(batch),
        "weight": np.round(rng.gamma(2.0, 40.0, n) + 5.0 * frozen, 1),
    }
    if depots:
        cols = {"depot": [f"{11 * d:05d}" for d in depot], "depot_yard": yard[depot],
                "depot_zone": zone[depot], "depot_docks": docks[depot], **cols}
    return pl.DataFrame(cols)


def _mixed(frame: pl.DataFrame, source: pl.DataFrame) -> float:
    cols = ["depot", "depot_yard", "depot_zone", "depot_docks"]
    real = source.select([pl.col(c).cast(pl.String) for c in cols]).unique()
    rows = frame.select([pl.col(c).cast(pl.String) for c in cols]).filter(
        (pl.col("depot") != "__other__") & (pl.col("depot_yard") != "__other__"))
    return rows.join(real, on=cols, how="anti").height / max(rows.height, 1)


def _sum_broken(frame: pl.DataFrame) -> int:
    return int((frame[TOTAL] != sum(frame[p] for p in PARTS)).sum())


def _weekend(frame: pl.DataFrame) -> float:
    return float((frame["dispatched"].dt.weekday() >= 6).mean())


def _all_hold(frame: pl.DataFrame, source: pl.DataFrame) -> None:
    assert _sum_broken(frame) == 0
    assert _mixed(frame, source) == 0.0
    assert not set(frame["batch_id"].to_list()) & set(source["batch_id"].to_list())
    assert _weekend(frame) < 0.03
    assert frame.schema == source.schema


@pytest.fixture(scope="module")
def source() -> pl.DataFrame:
    return shipments()


@pytest.fixture(scope="module", params=["gaussian_copula", "chain_copula"])
def fp(request, source) -> Fingerprint:
    return Profiler(seed=1, overrides=OVERRIDES, joint=request.param).fit(source)


def test_every_step_is_planned_and_keeps_to_its_own_columns(fp, source):
    model = fp.manifest.model
    group = model.entities[0]
    assert group.key == "depot" and group.anchor.column == "depot_zone"
    assert [a.column for a in group.attributes] == ["depot_yard", "depot_docks"]
    assert len(model.sums) == 1
    assert model.sums[0].total == TOTAL and sorted(model.sums[0].parts) == sorted(PARTS)
    assert list(model.references) == ["batch_id"]
    assert [c.column for c in model.calendars] == ["dispatched"]
    assert fp.manifest.column("batch_id").role == Role.REFERENCE
    grouped = {group.key, group.anchor.column, *(a.column for a in group.attributes)}
    summed = {TOTAL, *PARTS}
    assert not grouped & summed and "batch_id" not in grouped | summed
    # the source has the properties the generated rows must keep
    assert _sum_broken(source) == 0 and _weekend(source) == 0.0


def test_generated_rows_keep_every_step(fp, source):
    out = Generator(fp).generate(N, seed=3)
    _all_hold(out, source)
    # the reference key keeps its repeat structure next to the sum
    real = group_sizes(source["batch_id"]).value_counts(normalize=True).sort("batch_id")
    made = group_sizes(out["batch_id"]).value_counts(normalize=True).sort("batch_id")
    both = real.join(made, on="batch_id", how="full", coalesce=True).fill_null(0.0)
    assert 0.5 * (both["proportion"] - both["proportion_right"]).abs().sum() < 0.06
    # and the parts are still parts: not all of one kind
    assert all(out[p].mean() > 1.0 for p in PARTS)


def test_validation_with_a_holdout(fp, source):
    out = Generator(fp).generate(N, seed=3)
    report = validate(fp, out, holdout=shipments(seed=9))
    assert report.structural_passed, report.summary()
    names = [c.name for c in report.structural]
    assert "sums" in names
    assert report.header["reference_columns"] == ["batch_id"]
    assert report.holdout is not None and report.holdout.n > 0
    assert not [r for r in report.holdout.results if r.error]
    assert report.sealed.pass_rate > 0.8
    # a table whose sum is broken, or whose keys are those of the source, fails its check
    broken = out.with_columns((pl.col(TOTAL) + 1).alias(TOTAL))
    assert not validate(fp, broken).structural_passed


def test_save_load_determinism_and_parallel_generation(fp, source, tmp_path):
    path = fp.save(tmp_path / "shipments.dfp")
    loaded = Fingerprint.load(path)
    assert loaded.content_hash() == fp.content_hash()
    out = Generator(fp).generate(5000, seed=3, chunk_size=1300)
    assert Generator(loaded).generate(5000, seed=3, chunk_size=1300).equals(out)
    assert not Generator(fp).generate(5000, seed=4, chunk_size=1300).equals(out)
    _all_hold(out, source)
    target = tmp_path / "parallel.parquet"
    generate_parallel(path, 5000, 3, chunk_size=1300, workers=2, path=target)
    assert pl.read_parquet(target).equals(out)
    # a key never spans two chunks, also next to the other steps
    keyed = out.with_row_index("row")
    spans = keyed.group_by("batch_id").agg((pl.col("row") // 1300).n_unique().alias("chunks"))
    assert spans["chunks"].max() == 1


def test_scenario_operations(fp, source):
    moved = mutate(fp, shift={"weight": 25.0}).fingerprint
    assert len(moved.manifest.model.sums) == 1 and len(moved.manifest.model.entities) == 1
    assert list(moved.manifest.model.references) == ["batch_id"]
    _all_hold(Generator(moved).generate(3000, seed=2), source)
    # a request on the total goes through the sum; the group and the keys are untouched
    more = mutate(fp, mean_multiplier={TOTAL: 1.2}).fingerprint
    out = Generator(more).generate(3000, seed=2)
    _all_hold(out, source)
    assert out[TOTAL].mean() > 1.1 * source[TOTAL].mean()
    tuned = calibrate(fp, budget_iterations=1, n_samples=2000, seed=1).fingerprint
    _all_hold(Generator(tuned).generate(3000, seed=2), source)
    # a merge with a scenario of the same fit keeps the sum, the group and the keys
    # (ADR-0025): every component holds them in the same way
    both = merge([fp, moved], [0.5, 0.5], n_sample=2000)
    assert len(both.manifest.model.sums) == 1 and len(both.manifest.model.entities) == 1
    _all_hold(Generator(both).generate(3000, seed=2), source)


def test_a_reference_key_next_to_a_sum(source):
    """Without an entity group: the sum and the keys hold together, `merge` refuses the sum
    with its own message, and two fits without the sum merge with fresh keys."""
    plain = shipments(seed=0, depots=False)
    a = Profiler(seed=1).fit(plain)
    assert a.manifest.model.entities == [] and len(a.manifest.model.sums) == 1
    assert list(a.manifest.model.references) == ["batch_id"]
    out = Generator(a).generate(3000, seed=1)
    assert _sum_broken(out) == 0
    assert not set(out["batch_id"].to_list()) & set(plain["batch_id"].to_list())
    # every input computes the sum: the merge keeps it (ADR-0025) ...
    kept = merge([a, Profiler(seed=2).fit(shipments(seed=5, depots=False))], n_sample=2000)
    assert len(kept.manifest.model.sums) == 1
    assert _sum_broken(Generator(kept).generate(3000, seed=1)) == 0
    # ... and one input without it is refused, with both ways out
    with pytest.raises(ScenarioError, match="the sum") as err:
        merge([a, Profiler(seed=2, structure="off").fit(shipments(seed=5, depots=False))])
    assert "--constraint" in str(err.value) and "--structure confirmed" in str(err.value)
    off = [Profiler(seed=s, structure="off").fit(shipments(seed=d, depots=False))
           for s, d in ((1, 0), (2, 5))]
    both = merge(off)
    assert list(both.manifest.model.references) == ["batch_id"]
    mixed = Generator(both).generate(3000, seed=1)
    keys = set(plain["batch_id"].to_list()) | set(
        shipments(seed=5, depots=False)["batch_id"].to_list())
    assert not set(mixed["batch_id"].to_list()) & keys
    assert group_sizes(mixed["batch_id"]).max() <= 6


def test_a_part_of_a_sum_cannot_be_declared_an_attribute(source):
    with pytest.raises(ProfilingError, match="takes part in another structure"):
        Profiler(seed=1, overrides=OVERRIDES,
                 entities={"depot": ["depot_yard", "pallets_dry"]}).fit(source)
