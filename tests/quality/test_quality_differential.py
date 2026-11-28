"""A few rows change nothing a fingerprint shows about data quality (ADR-0027, section 4).

The guard of the small-count rule, byte for byte: a base table whose true counts are exact
multiples of m, and plants of k rows (k from 1 to m/2 - 1) made by changing cells of existing
clean rows, the row count unchanged. For every plant, under ``standard`` and ``strict``, the
stored record (the bytes of ``diagnostics/quality.json``), the text of ``ectype quality FP``,
the data quality part of ``ectype inspect FP`` and the data quality section of the report page
are identical with and without the plant.

The plants: k values in an empty date, number and text column; k rows that form a relation
between two empty columns; k rows that break an ordering that holds; k rows moved into an
empty day; k duplicate rows; k missing-value words; one extreme value; and the attacks of the
three reviews: k other values in a column that is empty, a missing-value word or one value
(the three counts and the rows do not give k back), k rows empty in one column of a pair
empty together (sparse rows against empty cells), and k values off the multiple of a heaped
column (the heaping count and its expected share do not give k back).
"""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.cli import _quality_text  # type: ignore[attr-defined]
from ectype.cli import main as cli_main
from ectype.reporting import report

POLICIES = {"standard": 10, "strict": 20}
PER_DAY = 80
DAYS = 30
EMPTY_DAY = 12
DONOR_DAY = 20
POOL = 1200                      # plants change rows from here on: clean in every column


def base() -> pl.DataFrame:
    """2,320 rows: 29 days of 80 rows (day 12 empty). Every count a plant can change is a
    multiple of 20: 40 missing-value words; 100 empty, 40 words and 2,180 of one value in `v`;
    200 rows empty in both `s1` and `s2`; 1,800 heaped values in excess (2,250 filled prices,
    each on a multiple of 5, against a fifth for a smooth column); no duplicate row, no extreme
    value, no row out of order."""
    rng = np.random.default_rng(11)
    day = np.repeat([d for d in range(DAYS) if d != EMPTY_DAY], PER_DAY)
    n = day.size
    rng.shuffle(day)
    a = np.round(rng.lognormal(4, 0.4, n), 2)
    b = np.round(a + rng.uniform(5, 40, n), 2)                 # a <= b on every row
    tok = rng.choice(["red", "blue", "green"], n).astype(object)
    tok[:40] = "N/A"                                           # 40 missing-value words
    v = np.array(["x"] * n, dtype=object)
    v[40:140] = None                                           # 100 empty
    v[140:180] = "N/A"                                         # 40 words, the rest one value
    s1 = rng.normal(size=n)
    s2 = rng.normal(size=n)
    s1[180:380] = np.nan                                       # 200 rows empty in both
    s2[180:380] = np.nan
    price = (2 * rng.integers(1, 400, n) + 1).astype(float) * 5   # every value on a multiple
    price[380:450] = np.nan                                    # 2,250 filled
    return pl.DataFrame({
        "ref": np.arange(n), "day": pl.Series(np.datetime64("2024-03-01")
                                              + day.astype("timedelta64[D]")).cast(pl.Date),
        "a": a, "b": b, "tok": tok.astype(str),
        "v": pl.Series(v.tolist(), dtype=pl.String),
        "s1": s1, "s2": s2, "price": price,
        "amount": np.round(rng.lognormal(3, 0.5, n), 2),
        "e_date": pl.Series([None] * n, dtype=pl.Date),
        "e_num": pl.Series([None] * n, dtype=pl.Float64),
        "e_text": pl.Series([None] * n, dtype=pl.String),
    }).with_columns(pl.col("s1").fill_nan(None), pl.col("s2").fill_nan(None),
                    pl.col("price").fill_nan(None))


def _set(df: pl.DataFrame, col: str, rows: list[int], values) -> pl.DataFrame:
    s = df[col].to_list()
    vals = values if isinstance(values, list) else [values] * len(rows)
    for r, x in zip(rows, vals):
        s[r] = x
    return df.with_columns(pl.Series(col, s, dtype=df.schema[col]))


def plant(df: pl.DataFrame, kind: str, k: int) -> pl.DataFrame:
    rows = list(range(POOL, POOL + k))
    if kind == "empty_date":
        return _set(df, "e_date", rows, [dt.date(2024, 3, 5)] * k)
    if kind == "empty_number":
        return _set(df, "e_num", rows, [float(i + 1) for i in range(k)])
    if kind == "empty_text":
        return _set(df, "e_text", rows, [f"w{i}" for i in range(k)])
    if kind == "relation_forms":
        df = _set(df, "e_num", rows, [float(i + 1) for i in range(k)])
        return _set(df, "e_text", rows, [f"w{i}" for i in range(k)])
    if kind == "ordering_breaks":
        b = df["b"].to_list()
        return _set(df, "a", rows, [b[r] + 50.0 for r in rows])
    if kind == "empty_period":
        donors = np.flatnonzero((df["day"] == dt.date(2024, 3, 1 + DONOR_DAY)).to_numpy())
        donors = [int(r) for r in donors if r >= POOL][:k]
        return _set(df, "day", donors, [dt.date(2024, 3, 1 + EMPTY_DAY)] * k)
    if kind == "duplicates":
        src = df.row(POOL - 1)
        out = df.to_dicts()
        for r in rows:
            out[r] = dict(zip(df.columns, src))
        return pl.DataFrame(out, schema=df.schema)
    if kind == "tokens":
        return _set(df, "tok", rows, "N/A")
    if kind == "outlier":
        return _set(df, "amount", [POOL], 1e9)
    if kind == "few_others":
        return _set(df, "v", rows, [f"p{i}" for i in range(k)])
    if kind == "sparse":
        return _set(df, "s1", rows, None)
    if kind == "heaping":
        p = df["price"].to_list()
        return _set(df, "price", rows, [p[r] + 1.0 for r in rows])
    raise ValueError(kind)


PLANTS = ["empty_date", "empty_number", "empty_text", "relation_forms", "ordering_breaks",
          "empty_period", "duplicates", "tokens", "outlier", "few_others", "sparse", "heaping"]


def _views(df: pl.DataFrame, policy: str, path: Path) -> dict[str, str | bytes]:
    fp = ectype.Profiler(policy=policy, seed=0).fit(df)
    fp.save(path)
    with zipfile.ZipFile(path) as z:
        record = z.read("diagnostics/quality.json")
    back = ectype.load(path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cli_main(["inspect", str(path)])
    inspected = out.getvalue()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cli_main(["quality", str(path)])
    page = report(back).to_html_string()
    return {
        "record": record,
        "quality FP": out.getvalue(),
        "inspect": inspected[inspected.index("Data quality"):],
        "report": page[page.index('<section id="quality"'):page.index('<section id="columns"')],
        "summary": back.quality.summary(),
        "text": _quality_text(back.quality),
    }


@pytest.fixture(scope="module")
def table() -> pl.DataFrame:
    return base()


@pytest.mark.slow
@pytest.mark.parametrize("policy", sorted(POLICIES))
def test_plants_of_fewer_than_half_m_rows_change_nothing_shown(policy, table, tmp_path):
    m = POLICIES[policy]
    want = _views(table, policy, tmp_path / "base.dfp")
    assert b"coverage_gaps" in want["record"] and b"disguised_missing" in want["record"]
    differ = []
    for kind in PLANTS:
        for k in range(1, m // 2):
            if kind == "outlier" and k > 1:
                continue
            got = _views(plant(table, kind, k), policy, tmp_path / f"{kind}-{k}.dfp")
            differ += [(kind, k, view) for view in want if got[view] != want[view]]
    assert not differ, differ


def test_the_plants_change_the_table():
    df = base()
    for kind in PLANTS:
        assert not plant(df, kind, 3).equals(df), kind
        assert plant(df, kind, 3).height == df.height
