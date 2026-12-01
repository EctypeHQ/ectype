"""Planted rows below the minimum are not generated, and do not change a family or a bound
(ADR-0031). Four cases a differential test found on generated rows:

1. a date one day (or ten years, or 31 December 9999) after the last day;
2. values off the step of a column of multiples of 5;
3. a share above 1;
4. empty cells, and a far value below the minimum, changing a continuous column's family.

Each plant replaces the value of ``k`` rows (1 and ``m - 1``) of a fabricated table of 797
rows; the table without it is ``none``. 20,000 rows are generated from each.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

import ectype

N = 797
GENERATED = 20_000
MINIMUM = {"standard": 10, "strict": 20}


def _none() -> pl.DataFrame:
    rng = np.random.default_rng(1)
    day0 = dt.date(2024, 1, 1)
    days = rng.integers(0, 366, N)
    minutes = rng.integers(8 * 60, 18 * 60, N)
    return pl.DataFrame({
        "x": np.round(rng.lognormal(3.0, 0.5, N), 2),
        "age": rng.integers(18, 90, N),
        "amount": 5 * rng.integers(1, 101, N),
        "ratio": np.round(rng.beta(2.0, 5.0, N), 3),
        "day": [day0 + dt.timedelta(days=int(d)) for d in days],
        # the same day with a time of day: ``day`` is then the date of ``ts``
        "ts": [dt.datetime(2024, 1, 1) + dt.timedelta(days=int(d), minutes=int(m))
               for d, m in zip(days, minutes, strict=True)],
    })


def _rows(k: int) -> np.ndarray:
    return np.sort(np.random.default_rng(7).permutation(N)[:k])


def _set(df: pl.DataFrame, col: str, k: int, value) -> pl.DataFrame:
    mask = np.zeros(N, dtype=bool)
    mask[_rows(k)] = True
    dtype = df.schema[col]
    lit = pl.lit(None, dtype=dtype) if value is None else pl.lit(value, dtype=dtype)
    return df.with_columns(pl.when(pl.Series(mask)).then(lit).otherwise(pl.col(col)).alias(col))


_NONE = _none()
_LAST = _NONE["day"].max()
_MONTH = dt.timedelta(90)

#: name -> (column, planted value, the planted property on generated rows)
PLANTS = {
    # (a date column without a heap at its last day has tails: the none table generates a few
    # days beyond its last day too, so the property is "a quarter beyond", and the shape check
    # covers the rest)
    "day_one_beyond": ("day", _LAST + dt.timedelta(1), pl.col("day") > _LAST + _MONTH),
    "day_far_beyond": ("day", _LAST + dt.timedelta(3650), pl.col("day") > _LAST + _MONTH),
    "day_9999": ("day", dt.date(9999, 12, 31), pl.col("day") > _LAST + _MONTH),
    "amount_off_step": ("amount", 7, pl.col("amount") % 5 != 0),
    "ratio_beyond": ("ratio", 1.5, pl.col("ratio") > 1),
    "ratio_far": ("ratio", 1e6, pl.col("ratio") > 1),
    "empty_x": ("x", None, pl.col("x").is_null()),
    # (the quantile grid of x has a lower tail down to 0 in the none table too)
    "x_far_below": ("x", -1e6, pl.col("x") < 0),
}

_FITS: dict = {}


def _fit(policy: str, df: pl.DataFrame, key) -> tuple[ectype.Fingerprint, pl.DataFrame]:
    if key not in _FITS:
        fp = ectype.Profiler(policy=policy, seed=0).fit(df)
        _FITS[key] = (fp, ectype.Generator(fp).generate(GENERATED, seed=3))
    return _FITS[key]


def _shape(fp: ectype.Fingerprint, col: str) -> tuple:
    """The family and which parameters and bounds it has (their values move with any row)."""
    spec = fp.manifest.model.marginals[col]
    return spec.kind, tuple(sorted(k for k, v in spec.params.items() if v is not None))


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_a_plant_below_the_minimum_is_not_generated(policy, plant):
    col, value, prop = PLANTS[plant]
    none_fp, none_out = _fit(policy, _NONE, (policy, "none"))
    assert int(none_out.select(prop.fill_null(False).sum()).item()) == 0
    for k in (1, MINIMUM[policy] - 1):
        fp, out = _fit(policy, _set(_NONE, col, k, value), (policy, plant, k))
        got = int(out.select(prop.fill_null(False).sum()).item())
        assert got == 0, (plant, k, got)
        if k == 1:
            assert _shape(fp, col) == _shape(none_fp, col), (plant, k)
    # At k = m - 1 the family may change, as it does for some controls (replacing m - 1 rows
    # by other values of the same law: 1 of 8 for x under strict), and m - 1 rows at a far
    # value uncover the none table's own most extreme values, which rank-only values clip:
    # with them a fit reaches below the none table's minimum (x_far_below) or chooses another
    # family (the ratio plants: beta to the quantile grid, no control does). That is the rank
    # residual of ADR-0031, stated there, not a property of the planted rows.


@pytest.mark.slow
@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("step", [3, 4, 7, 12, 15])
def test_one_body_row_off_a_step_decides_neither_the_step_nor_the_output(policy, step):
    """A skewed amount on a step only the exact divisor finds, 1,000 rows, the median row one
    unit off the step (plant) against the same row a whole step on (control): the same stored
    step, and as many generated values off the step (none). Before, the plant stored the step
    1, 2 or 5 and about half to four fifths of 20,000 generated values were off the step."""
    n = 1000
    r = np.random.default_rng([0, step, 11])
    k = np.round(r.lognormal(5, 1.0, n)).astype(np.int64) + 1
    noise = r.normal(0, 1, n)
    mid = int(np.argsort(k)[n // 2])
    got = []
    for delta in (1, step):
        amount = step * k
        amount[mid] += delta
        df = pl.DataFrame({"amount": amount.astype(np.float64), "noise": noise})
        fp = ectype.Profiler(seed=0, policy=policy).fit(df)
        spec = fp.manifest.model.marginals["amount"]
        out = ectype.Generator(fp).generate(GENERATED, seed=1)["amount"].to_numpy()
        got.append((spec.kind, spec.params.get("granularity"),
                    int(np.sum(np.round(out) % step != 0))))
    assert got[0] == got[1], got
    assert got[1][2] == 0, got
