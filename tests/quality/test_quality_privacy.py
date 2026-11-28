"""The quality record and the page say nothing the policy does not allow (ADR-0027, section 4)."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.reporting import report

POLICIES = {"strict": 20, "standard": 10, "research": 1}


def _table(n: int, seed: int = 0) -> tuple[pl.DataFrame, dict[str, int]]:
    """Text columns with unique values, rare values (held by 1 to 5 rows) and common ones,
    a missing-value word held by 3 rows (one the
    checks' own descriptions do not use), a sentinel held by 4 rows, and a name and an e-mail
    address planted as invalid entries of a column of numbers kept as text. Returns the frame
    and how many rows hold each planted string."""
    rng = np.random.default_rng(seed)
    held: dict[str, int] = {}
    unique = [f"Zq{rng.integers(10**8, 10**9)}x{i}" for i in range(n)]
    for u in unique:
        held[u] = 1
    cat = rng.choice(["alpha", "beta", "gamma"], n).astype(object)
    pos = 0
    for k in range(5):
        lab = f"Rarelabel{k}"
        cat[pos:pos + k + 1] = lab
        held[lab] = k + 1
        pos += k + 1
    cat[pos:pos + 3] = "not reported"
    held["not reported"] = 3
    nums = rng.integers(1, 900, n).astype(str).astype(object)
    nums[-2] = "Wilhelmina Quarterfield"
    nums[-1] = "w.quarterfield@example.org"
    held["Wilhelmina Quarterfield"] = held["w.quarterfield@example.org"] = 1
    amount = np.round(rng.lognormal(3, 0.6, n), 2)
    amount[:4] = -999999.0
    held["-999999"] = 4
    days = pl.date_range(pl.date(2023, 1, 1), pl.date(2025, 12, 31), eager=True)
    df = pl.DataFrame({"ref": unique, "kind": cat.astype(str), "qty": nums.astype(str),
                       "amount": amount,
                       "day": days.sample(n, with_replacement=True, seed=seed)})
    return df, held


@pytest.fixture(scope="module", params=sorted(POLICIES))
def fitted(request):
    df, held = _table(3000)
    fp = ectype.Profiler(policy=request.param).fit(df)
    page = report(fp).to_html_string()
    return request.param, fp, held, page


def _quality_part(page: str) -> str:
    return page[page.index('<section id="quality"'):page.index('<section id="columns"')]


def test_no_string_of_the_table_surfaces_below_the_minimum(fitted):
    policy, fp, held, page = fitted
    m = POLICIES[policy]
    text = json.dumps(fp.quality.to_dict(), ensure_ascii=False)
    part = _quality_part(page)
    for value, rows in held.items():
        if rows >= m:
            continue
        assert value not in text, (policy, value)
        assert value not in part, (policy, value)


def test_personal_values_in_a_number_column_cannot_surface(fitted):
    _policy, fp, _held, page = fitted
    text = json.dumps(fp.quality.to_dict(), ensure_ascii=False)
    for value in ("Wilhelmina", "Quarterfield", "quarterfield@", "example.org"):
        assert value not in text
        assert value not in page


def test_no_count_below_the_minimum_is_stored(fitted):
    policy, fp, _held, _page = fitted
    m = POLICIES[policy]
    for f in fp.quality.to_dict()["findings"]:
        if f["basis"] in ("rows", "cells", "entities"):
            assert f["count"] is None or f["count"] == 0 or f["count"] >= m, f
            if f["count"] is None:
                assert f["share"] is None and f["below"] == m


def test_the_record_does_not_grow_with_rows():
    sizes = []
    for n in (2000, 20000):
        df, _ = _table(n)
        rec = ectype.Profiler().fit(df).quality.to_dict()
        sizes.append(len(json.dumps(rec)))
    # (counts take a few more digits; the number of entries does not change)
    assert sizes[1] <= sizes[0] * 1.10, sizes
