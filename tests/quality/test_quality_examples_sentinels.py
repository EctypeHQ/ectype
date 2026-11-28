"""The page of examples finds the rows its finding counted: a sentinel held by too few rows to
be called one is a negative value, not a sentinel (ADR-0027, sections 1 and 7)."""

from __future__ import annotations

import numpy as np
import polars as pl

from ectype.quality.examples import _finder


def _amounts() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    x = np.round(rng.lognormal(3, 0.5, 400), 2)
    x[:2] = -999999.0          # 2 rows: below the 3 rows a sentinel needs, so a negative value
    x[2:6] = 99999999.0        # 4 rows: a sentinel
    return pl.DataFrame({"amount": x})


def test_sign_exceptions_examples_include_a_rare_all_nines_negative():
    mask = _finder({"check": "sign_exceptions", "columns": ["amount"]})(_amounts())
    assert mask is not None and np.flatnonzero(mask).tolist() == [0, 1]


def test_sentinel_examples_are_the_sentinels_the_check_counted():
    f = {"check": "disguised_missing", "columns": ["amount"], "detail": {"kind": "sentinel"}}
    mask = _finder(f)(_amounts())
    assert mask is not None and np.flatnonzero(mask).tolist() == [2, 3, 4, 5]
