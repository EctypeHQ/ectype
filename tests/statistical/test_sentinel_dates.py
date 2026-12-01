"""Sentinel dates (9999-12-31 for "no end date", 0001-01-01) never make generation return a
date no date can hold, or raise (ADR-0031, fourth form; a crash in every released version).

Fabricated table: ``n`` rows, ``day`` uniform over 2024, ``x`` normal, ``g`` two labels; ``k``
rows of ``day`` set to a sentinel. A date column's model keeps within its stored bounds and a
pad of stored size (the marginal's ``lower_bound``/``upper_bound``), and within what the type
holds; decode clips to that range as a last guard.
"""

from __future__ import annotations

import datetime as dt
import io

import numpy as np
import polars as pl
import pytest

import ectype

SENTINELS = {"high": dt.date(9999, 12, 31), "low": dt.date(1, 1, 1)}
MINIMUM = {"standard": 10, "strict": 20}


def _table(n: int, k: int, where: str, unit: str | None, value=None) -> pl.DataFrame:
    rng = np.random.default_rng(n)
    day0 = dt.date(2024, 1, 1)
    days = [day0 + dt.timedelta(days=int(d)) for d in rng.integers(0, 366, n)]
    minutes = rng.integers(0, 1440, n)
    df = pl.DataFrame({"day": days, "x": rng.normal(0, 1, n),
                       "g": rng.choice(["a", "b"], n).tolist()})
    if unit is not None:
        df = df.with_columns(pl.col("day").cast(pl.Datetime(unit))
                             + pl.duration(minutes=pl.Series(minutes)))
    planted = pl.Series([i < k for i in range(n)])
    lit = pl.lit(SENTINELS[where] if value is None else value).cast(df.schema["day"])
    return df.with_columns(pl.when(planted).then(lit).otherwise(pl.col("day")).alias("day"))


def _bounds(fp: ectype.Fingerprint) -> tuple[float, float]:
    p = fp.manifest.model.marginals["day"].params
    if fp.manifest.model.marginals["day"].kind == "mixed":
        p = p.get("slab", {}).get("params", {}) or p
    lo, hi = p.get("lower_bound"), p.get("upper_bound")
    return (-np.inf if lo is None else float(lo)), (np.inf if hi is None else float(hi))


def _numbers(s: pl.Series) -> np.ndarray:
    if s.dtype == pl.Date:
        return s.cast(pl.Int32).cast(pl.Float64).to_numpy()
    return s.dt.cast_time_unit("us").cast(pl.Int64).cast(pl.Float64).to_numpy()


CASES = [(n, k) for n in (59, 149, 797) for k in (1, 9, 20, 40) if k < n // 2] + [(797, 200)]


@pytest.mark.parametrize("unit", [None, "us", "ms"])
@pytest.mark.parametrize("where", ["high", "low"])
@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("n,k", CASES)
def test_generated_dates_are_readable_and_within_the_stated_bounds(n, k, policy, where, unit):
    fp = ectype.Profiler(policy=policy, seed=0).fit(_table(n, k, where, unit))
    out = ectype.Generator(fp).generate(20_000, seed=1)
    day = out["day"]
    assert day.min() is not None and day.max() is not None     # reads: no out-of-range value
    out.write_csv(io.StringIO())
    out.write_parquet(io.BytesIO())
    if "day" in fp.manifest.model.marginals:                   # (else a constant column)
        lo, hi = _bounds(fp)
        v = _numbers(day)
        # (a sentinel held by the minimum of rows or more is a point mass of a mixed model:
        # generated on its own, outside its slab's bounds)
        sentinel = _numbers(pl.Series([SENTINELS[where]]).cast(day.dtype))[0]
        v = v[v != sentinel] if v[v != sentinel].size else v
        assert v.min() >= lo - 1 and v.max() <= hi + 1, (v.min(), v.max(), lo, hi)


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("where", ["high", "low"])
def test_fewer_sentinel_rows_than_the_minimum_give_the_tail_controls_file(tmp_path, policy,
                                                                         where):
    """k = 1 and m - 1 rows on the sentinel give the file of the same rows one day beyond the
    none table's last (or first) day: in particular neither pad moves (the paths
    ``manifest.json:.model.marginals.day.params.lower_bound`` and ``.upper_bound``)."""
    from fingerprint_diff import VOLATILE, _same, flatten

    n = 797
    none = _table(n, 0, where, None)
    edge = (none["day"].max() + dt.timedelta(1) if where == "high"
            else none["day"].min() - dt.timedelta(1))
    for k in (1, MINIMUM[policy] - 1):
        files = []
        for name, df in (("far", _table(n, k, where, None)),
                         ("near", _table(n, k, where, None, value=edge))):
            path = tmp_path / f"{name}.dfp"
            ectype.Profiler(policy=policy, seed=0).fit(df).save(path)
            files.append(flatten(path))
        far, near = files
        diff = sorted(p for p in set(far) | set(near) if not VOLATILE.search(p)
                      and not p.startswith("diagnostics/quality.json")
                      and not _same(far.get(p), near.get(p)))
        assert not diff, (k, diff[:10])


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_many_rows_on_9999_reach_the_end_of_the_type_and_no_further(policy):
    fp = ectype.Profiler(policy=policy, seed=0).fit(_table(797, 200, "high", None))
    out = ectype.Generator(fp).generate(20_000, seed=1)["day"]
    assert out.max() <= dt.date(9999, 12, 31)
    assert int((out == dt.date(9999, 12, 31)).sum()) > 0     # the property is in the model
