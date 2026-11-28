"""``merge`` keeps the relationships every input holds (ADR-0025) and refuses the others.

Per structure kind: the relationship holds on every generated row of a merge, each input's
part of the mixture follows that input, and the shares follow the weights; or the merge is
refused with a message that names the relationship, the inputs and the ways out.
"""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import polars as pl
import pytest
from scenario_tables import shop

from ectype.errors import ScenarioError
from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.scenarios import merge, mutate
from ectype.scenarios.merge import MixtureOfFingerprints

N = 3000
W = [0.6, 0.4]


@pytest.fixture(scope="module")
def inputs():
    a = Profiler(seed=0).fit(shop(1))
    b = Profiler(seed=1).fit(shop(2, price_mu=3.4, north=0.2))
    for fp in (a, b):
        assert [s.total for s in fp.manifest.model.sums] == ["total"]
        assert [g.key for g in fp.manifest.model.entities] == ["bank"]
        assert [t.target for t in fp.manifest.model.transforms] == ["ship_date"]
    return a, b


@pytest.fixture(scope="module")
def merged(inputs):
    return merge(list(inputs), W, n_sample=4000)


def _holds(out: pl.DataFrame) -> dict[str, float]:
    k = out.group_by("bank").agg(pl.col("bank_city").n_unique().alias("k"))
    return {"sum": float((out["total"] == out["a"] + out["b"] + out["c"]).mean()),
            "order": float((out["order_date"] < out["ship_date"]).mean()),
            "group": float(out.join(k, on="bank")["k"].eq(1).mean())}


def test_relationships_every_input_holds_are_kept(merged):
    model = merged.manifest.model
    assert [s.total for s in model.sums] == ["total"]
    assert [g.key for g in model.entities] == ["bank"]
    assert [t.target for t in model.transforms] == ["ship_date"]
    assert model.joint is not None and model.joint.kind == "mixture_of_structured_fingerprints"
    out = Generator(merged).generate(10_000, seed=1)
    assert _holds(out) == {"sum": 1.0, "order": 1.0, "group": 1.0}
    # and after a change of the merged fingerprint, through the kept structure
    more = mutate(merged, mean_multiplier={"total": 1.2}, n_sample=4000).fingerprint
    out2 = Generator(more).generate(10_000, seed=1)
    assert _holds(out2) == {"sum": 1.0, "order": 1.0, "group": 1.0}
    assert out2["total"].mean() == pytest.approx(1.2 * out["total"].mean(), rel=0.03)


def test_each_input_and_the_shares_are_right(inputs, merged):
    gen = Generator(merged)
    assert isinstance(gen.joint, MixtureOfFingerprints)
    from ectype.rng import stream

    rows = gen.joint.sample_rows(20_000, stream(5, "test"))
    labels = rows["__component__"].to_numpy()
    shares = np.bincount(labels, minlength=2) / labels.size
    assert np.allclose(shares, W, atol=0.015)
    for k, fp in enumerate(inputs):
        own = Generator(fp).generate(20_000, seed=7)
        part = rows.filter(pl.col("__component__") == k)
        for col in ("a", "total", "price"):
            se = 4 * own[col].std() * np.sqrt(1 / own.height + 1 / part.height)
            assert abs(part[col].mean() - own[col].mean()) < se, (k, col)
        n_own = own["region"].value_counts(normalize=True).sort("region")["proportion"]
        n_part = part["region"].value_counts(normalize=True).sort("region")["proportion"]
        assert np.max(np.abs(n_own.to_numpy() - n_part.to_numpy())) < 0.03
        assert _holds(part.drop("__component__")) == {"sum": 1.0, "order": 1.0, "group": 1.0}


def test_a_sum_one_input_lacks_is_refused_with_both_ways_out(inputs):
    plain = Profiler(seed=1, structure="off").fit(shop(2))
    with pytest.raises(ScenarioError) as err:
        merge([inputs[0], plain])
    msg = str(err.value)
    assert "'total = a + b + c'" in msg and "fingerprint 0" in msg and "fingerprint 1" in msg
    assert "Profiler(constraints=['total == a + b + c'])" in msg
    assert "--constraint 'total == a + b + c'" in msg
    assert "structure='confirmed'" in msg and "--structure confirmed" in msg
    assert "structure='off'" not in msg


def test_a_group_whose_tables_disagree_is_refused(inputs):
    other = Profiler(seed=1).fit(shop(2, cities=("bonn", "graz", "linz", "pisa", "bern",
                                                 "riga")))
    with pytest.raises(ScenarioError, match="different values of 'bank_city'") as err:
        merge([inputs[0], other])
    msg = str(err.value)
    assert "--structure confirmed" in msg
    for label in ("oslo", "bonn", "bk0"):
        assert label not in msg


def test_a_group_one_input_lacks_is_refused(inputs):
    plain = Profiler(seed=1, structure="confirmed", constraints=["total == a + b + c"]).fit(
        shop(2))
    assert not plain.manifest.model.entities and plain.manifest.model.sums
    with pytest.raises(ScenarioError, match="entity group of key 'bank'") as err:
        merge([inputs[0], plain])
    assert "--entity bank=bank_city" in str(err.value)


def test_derived_columns_that_differ_are_refused():
    df = shop(1).with_columns(pl.col("order_date").dt.weekday().alias("wd"))
    a = Profiler(seed=0, structure="confirmed", derived={"wd": "weekday(order_date)"}).fit(df)
    b = Profiler(seed=0, structure="confirmed", derived={"wd": "week(order_date)"}).fit(df)
    with pytest.raises(ScenarioError, match=r"derived column\(s\) \['wd'\]") as err:
        merge([a, b])
    assert "--derived" in str(err.value)


# ------------------------------------------------------------------ the time of day, dates
# ------------------------------------------------------------------ as numbers and stand-ins


def stamps(seed: int, n: int = N, heap: float = 0.4) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    day = rng.integers(0, 300, n)
    minute = np.where(rng.random(n) < heap, rng.choice([0, 15, 30, 45], n),
                      rng.integers(0, 60, n))
    hour = np.clip(np.round(rng.normal(13, 3, n)), 6, 21).astype(int)
    when = [dt.datetime(2024, 1, 1) + dt.timedelta(days=int(d), hours=int(h), minutes=int(m))
            for d, h, m in zip(day, hour, minute)]
    days = pl.Series(np.datetime64("2023-01-01") + rng.integers(0, 500, n).astype(
        "timedelta64[D]")).cast(pl.Date)
    number = (days.dt.year().cast(pl.Int64) * 10_000 + days.dt.month().cast(pl.Int64) * 100
              + days.dt.day().cast(pl.Int64))
    names = np.array([f"Shop {i:04d}" for i in range(600)])
    w = 1 / np.arange(1, 601)
    return pl.DataFrame({"when": pl.Series(when, dtype=pl.Datetime("us")), "batch": number,
                         "shop": names[rng.choice(600, n, p=w / w.sum())],
                         "amount": np.round(rng.lognormal(3, 0.5, n), 2)})


@pytest.fixture(scope="module")
def stamped():
    ov = {"shop": {"role": "pseudonym"}}
    a = Profiler(seed=0, overrides=ov).fit(stamps(0))
    b = Profiler(seed=1, overrides=ov).fit(stamps(1, heap=0.1))
    assert a.manifest.model.intraday and a.manifest.model.date_numbers == ["batch"]
    assert "shop" in a.manifest.model.stand_ins
    return a, b


def _quarter(df: pl.DataFrame) -> float:
    return float((df["when"].dt.minute() % 15 == 0).mean())


def test_time_of_day_date_numbers_and_stand_ins(stamped):
    a, b = stamped
    m = merge([a, b], [0.5, 0.5], n_sample=3000)
    assert m.manifest.model.date_numbers == ["batch"]
    assert [d.column for d in m.manifest.model.intraday] == ["when"]
    out = Generator(m).generate(20_000, seed=1)
    # each input's heaping is kept in its rows; the step holds on every row
    want = 0.5 * _quarter(Generator(a).generate(20_000, seed=2)) \
        + 0.5 * _quarter(Generator(b).generate(20_000, seed=2))
    assert _quarter(out) == pytest.approx(want, abs=0.02)
    assert (out["when"].dt.second() == 0).all()
    # dates written as numbers stay numbers
    assert out["batch"].dtype == pl.Int64 and out["batch"].min() > 20_000_000
    # two fits number their stand-ins on their own: not merged
    assert not m.manifest.model.stand_ins
    # a fit and its scenario share one pool: kept
    same = merge([a, mutate(a, shift={"amount": 5.0}, n_sample=2000).fingerprint],
                 n_sample=2000)
    assert list(same.manifest.model.stand_ins) == ["shop"]
    shops = Generator(same).generate(5000, seed=3)["shop"]
    assert float((shops == "__other__").mean()) == 0.0


def test_parallel_generation_of_a_structured_merge_equals_sequential(merged, tmp_path):
    from ectype.generation.parallel import generate_parallel

    seq, par = tmp_path / "seq.parquet", tmp_path / "par.parquet"
    Generator(merged).generate_to(seq, 4000, 3, chunk_size=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        generate_parallel(merged, 4000, 3, chunk_size=1000, workers=2, path=par)
    assert pl.read_parquet(seq).equals(pl.read_parquet(par))
