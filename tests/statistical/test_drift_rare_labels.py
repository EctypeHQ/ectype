"""Rare labels pooled in one half of a table and stored in the other are not drift (0.3.3)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.comparison import _near_pooling

P = 1.0 / np.arange(1, 61) ** 2.2
P /= P.sum()


def _table(seed: int, n: int = 12_000) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    return pl.DataFrame({"sub": r.choice([f"D{i:02d}" for i in range(60)], n, p=P),
                         "x": r.normal(size=n)})


def _fit(df: pl.DataFrame) -> ectype.Fingerprint:
    return ectype.fit(df, name="t", temporal=None, suggest_temporal=False)


def test_two_halves_of_one_table_have_the_same_schema() -> None:
    near = 0
    for seed in range(8):
        df = _table(seed)
        rep = ectype.compare(_fit(df[:6000]), _fit(df[6000:]))
        assert not rep.schema_changed, rep.schema["category_changes"]
        near += bool(rep.schema["category_near_limit"])
        if rep.schema["category_near_limit"]:
            assert "not counted as drift" in rep.summary()
            assert "not counted as drift" in rep.to_html_string()
    assert near >= 4                     # (0.3.2 calls each of these drift)


@pytest.mark.parametrize("rows", [60, 600])
def test_a_new_or_renamed_label_is_still_drift(rows: int) -> None:
    df = _table(0)
    b = df[6000:].with_columns(pl.when(pl.int_range(pl.len()) < rows).then(pl.lit("NEW"))
                               .otherwise(pl.col("sub")).alias("sub"))
    rep = ectype.compare(_fit(df[:6000]), _fit(b))
    assert rep.schema_changed and "NEW" in rep.schema["category_changes"]["sub"]["added"]
    renamed = df[6000:].with_columns(pl.col("sub").replace({"D00": "D-zero"}))
    ch = ectype.compare(_fit(df[:6000]), _fit(renamed)).schema["category_changes"]["sub"]
    assert "D-zero" in ch["added"] and "D00" in ch["removed"]


def test_the_limit_reads_both_sizes() -> None:
    assert _near_pooling(14, 5000, 5000, 10, 0.05)
    assert not _near_pooling(60, 5000, 5000, 10, 0.05)
    assert _near_pooling(60, 50_000, 5000, 10, 0.05)     # 6 rows expected in the small one
    assert not _near_pooling(14, None, 5000, 10, 0.05)   # unknown size: as before
