"""How ``category_codes_from_data`` codes null rows (a known inconsistency, not yet fixed)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import resolve_policy
from ectype.validation.metrics.univariate import category_codes_from_data


@pytest.mark.xfail(strict=True, reason="known inconsistency: a null row is coded as __other__ when the "
                                       "column has a pooled level, and as NaN when it has none; "
                                       "fixing it changes stored targets (not a patch change)")
def test_null_rows_are_nan_whether_or_not_a_level_is_pooled():
    pol = resolve_policy("standard")
    # a pool of at least the minimum (12 rows of rare labels): a smaller one is not stored
    # at all (ADR-0031), and its rows get no code either way
    with_rare = pl.Series(["a"] * 50 + ["b"] * 30 + [f"r{i}" for i in range(6)] * 2
                          + [None] * 20)
    without = pl.Series(["a"] * 50 + ["b"] * 42 + [None] * 20)
    for s in (with_rare, without):
        _, codes, _ = category_codes_from_data(s, pol)
        assert np.isnan(codes[-20:]).all()
