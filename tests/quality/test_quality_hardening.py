"""The list for the hardening of the stored record (0.3.1): decisions of a check that still
turn on a single row, found by the fourth review (ADR-0027, section 4).

Under ``standard`` and ``strict`` the record is not written to a fingerprint in 0.3.0, so none
of these reaches a file. Each case fits two tables A and B that differ in fewer than m/2 rows
and compares the record the internal design would store (see ``conftest.py``); each is
expected to fail until the reduction to stored counts covers it."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import polars as pl
import pytest

import ectype

N = 4000
CITIES = [f"city{i:02d}" for i in range(12)]


def _record(df: pl.DataFrame, policy: str) -> str:
    rec = ectype.Profiler(policy=policy, seed=0).fit(df).quality.to_dict()
    return json.dumps(rec, sort_keys=True)


def _same(a: pl.DataFrame, b: pl.DataFrame) -> None:
    for policy in ("standard", "strict"):
        assert _record(a, policy) == _record(b, policy), policy


def _background(rng: np.random.Generator, n: int = N) -> dict:
    return {"ref": np.arange(n), "grp": rng.choice(["a", "b", "c", "d"], n),
            "x": np.round(rng.normal(50, 10, n), 2)}


def _swap(df: pl.DataFrame, col: str, values: np.ndarray) -> pl.DataFrame:
    return df.with_columns(pl.Series(col, values.tolist(), dtype=df.schema[col]))


@pytest.mark.xfail(strict=True, reason="the named missing-value word is the spelling most "
                                       "rows use: two rows can change it")
def test_token_spelling():
    rng = np.random.default_rng(1)
    s = rng.choice(["open", "closed", "late"], N).astype(object)
    s[:21], s[21:40] = "unknown", "UNKNOWN"
    a = pl.DataFrame({**_background(rng), "status": s.astype(str)})
    s2 = s.copy()
    s2[:2] = "UNKNOWN"
    _same(a, _swap(a, "status", s2.astype(str)))


@pytest.mark.xfail(strict=True, reason="a sentinel must exceed the column's maximum: one "
                                       "larger value removes it")
def test_sentinel_and_one_larger_value():
    rng = np.random.default_rng(2)
    x = np.minimum(np.round(rng.lognormal(5, 0.5, N), 0), 1900)
    x[:40] = 9999
    a = pl.DataFrame({**_background(rng), "amount": x})
    x2 = x.copy()
    x2[100] = 12000
    _same(a, _swap(a, "amount", x2))


@pytest.mark.xfail(strict=True, reason="-1 is a sentinel only where nothing else is "
                                       "negative: one negative removes it")
def test_minus_one_and_one_negative():
    rng = np.random.default_rng(3)
    n = 6000
    x = np.round(rng.lognormal(3, 0.5, n), 1)
    x[:60] = -1
    a = pl.DataFrame({**_background(rng, n), "score": x})
    x2 = x.copy()
    x2[100] = -3
    _same(a, _swap(a, "score", x2))


@pytest.mark.xfail(strict=True, reason="counts of distinct values decide checks: a 6th code "
                                       "makes a column of numbers text")
def test_a_sixth_code():
    rng = np.random.default_rng(4)
    v = np.array([str(int(t)) for t in rng.integers(100, 999, N)], dtype=object)
    for i, c in enumerate(["Exempt", "pending", "void", "n.r.", "waived"]):
        v[i * 240:(i + 1) * 240] = c
    a = pl.DataFrame({**_background(rng), "fee": v.astype(str)})
    v2 = v.copy()
    v2[2000] = "refunded"
    _same(a, _swap(a, "fee", v2.astype(str)))


@pytest.mark.xfail(strict=True, reason="counts of distinct values decide checks: a 50th code "
                                       "makes a column a code column")
def test_a_fiftieth_code():
    rng = np.random.default_rng(5)
    v = rng.choice([f"AB-{1000 + i}" for i in range(45)], N).astype(object)
    for i, c in enumerate(["X1", "X2", "X3", "X4"]):
        v[i * 10:(i + 1) * 10] = c
    a = pl.DataFrame({**_background(rng), "sku": v.astype(str)})
    v2 = v.copy()
    v2[2000] = "AB-9999"
    _same(a, _swap(a, "sku", v2.astype(str)))


@pytest.mark.xfail(strict=True, reason="counts of distinct values decide checks: a 50th "
                                       "number changes how the column is modelled")
def test_a_fiftieth_number():
    rng = np.random.default_rng(42)
    x = rng.integers(10, 55, N).astype(float)
    x[:40] = rng.choice([5000.0, 6000.0, 7000.0, 8000.0], 40)
    a = pl.DataFrame({**_background(rng), "qty": x})
    x2 = x.copy()
    x2[2000] = 60.0
    _same(a, _swap(a, "qty", x2))


@pytest.mark.xfail(strict=True, reason="day/month order of dates kept as text is decided by "
                                       "one row with a day above 12")
def test_day_month_order_of_text_dates():
    rng = np.random.default_rng(7)
    yr, mo, dy = rng.integers(2020, 2025, N), rng.integers(1, 4, N), rng.integers(1, 13, N)
    v = np.array([f"{d:02d}/{m:02d}/{y}" for d, m, y in zip(dy, mo, yr)], dtype=object)
    a = pl.DataFrame({**_background(rng), "when": v.astype(str)})
    v2 = v.copy()
    v2[2000] = "25/02/2022"
    _same(a, _swap(a, "when", v2.astype(str)))


@pytest.mark.xfail(strict=True, reason="one text row turns a column of numbers written as "
                                       "text into a text column")
def test_one_text_row_in_numbers_as_text():
    rng = np.random.default_rng(41)
    x = np.round(rng.lognormal(3, 0.3, N), 2)
    x[:40] = x[:40] * 1e4
    v = np.array([f"{t:.2f}" for t in x], dtype=object)
    a = pl.DataFrame({**_background(rng), "price": v.astype(str)})
    v2 = v.copy()
    v2[2000] = "call us"
    _same(a, _swap(a, "price", v2.astype(str)))


@pytest.mark.xfail(strict=True, reason="a relation measured on the rows where a sparse key is "
                                       "filled is scaled to all the fit's rows")
def test_sparse_key_scaled_to_all_rows():
    rng = np.random.default_rng(21)
    n, filled, stores, k = 12_000, 1_200, 40, 3
    store = np.full(n, None, dtype=object)
    area = np.full(n, np.nan)
    sid = np.repeat(np.arange(stores), filled // stores)
    rng.shuffle(sid)
    rows = rng.choice(n, filled, replace=False)
    for r, s in zip(rows, sid):
        store[r] = f"S{s:03d}"
        area[r] = 100.0 + 37 * (s % 12)
    a = pl.DataFrame({"x": np.round(rng.normal(50, 10, n), 2),
                      "grp": rng.choice(["a", "b", "c"], n),
                      "store": pl.Series(store.tolist(), dtype=pl.String),
                      "area": area}).with_columns(pl.col("area").fill_nan(None))
    a2 = area.copy()
    for r in rows[-k:]:
        a2[r] = a2[r] + 37.0
    _same(a, a.with_columns(pl.Series("area", a2).fill_nan(None)))


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="for dates kept as text the ordering screen's sampled "
                                       "rate is scaled to all the fit's rows")
def test_ordering_of_text_dates_from_a_sample():
    n = 100_000
    rng = np.random.default_rng(51)
    start = np.datetime64("2021-01-01") + rng.integers(0, 900, n).astype("timedelta64[D]")
    end = start + rng.integers(1, 31, n).astype("timedelta64[D]")
    a = pl.DataFrame({"x": np.round(rng.normal(50, 10, n), 2),
                      "grp": rng.choice(["a", "b", "c", "d"], n),
                      "start": pl.Series(start).cast(pl.Date).dt.strftime("%Y-%m-%d"),
                      "end": pl.Series(end).cast(pl.Date).dt.strftime("%Y-%m-%d")})
    sampled = a.with_row_index("i").sample(20_000, seed=27)["i"].to_numpy()[:4]
    e, s = a["end"].to_list(), a["start"].to_list()
    for r in sampled:
        e[int(r)] = (dt.date.fromisoformat(s[int(r)]) - dt.timedelta(days=100)).isoformat()
    _same(a, a.with_columns(pl.Series("end", e)))
