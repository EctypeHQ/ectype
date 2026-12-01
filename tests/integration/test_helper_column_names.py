"""A table whose column names are the names of polars' and the engine's helper columns
(item 12 of the release review): ``value_counts()`` names its result ``count`` (``proportion`` when
normalised), ``.len()`` on a group ``len``, ``with_row_index`` ``index``, a bare literal
``literal``, and the engine's own helpers have used ``__n`` and ``__q``. A helper under a fixed
name in a frame that also carries the user's column of that name crashed every fit of
detectors B's branch (``value_counts()`` beside a column ``count``) and overwrote a column on
the 0.3.1 candidate (``__q``). Every policy fits, generates and validates such a table, and
keeps each column's values its own."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype

NAMES = ("count", "counts", "proportion", "len", "index", "literal", "__n", "__q")


def _table(n: int = 2000, seed: int = 0) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    x = r.normal(50, 10, n)
    return pl.DataFrame({
        "count": r.poisson(4, n).astype(np.int64),                   # a count column
        "counts": r.choice(["a", "b", "c", "d"], n, p=[.4, .3, .2, .1]),   # labels
        "proportion": np.round(r.beta(2, 5, n), 3),                  # shares
        "len": np.round(x + r.normal(0, 5, n), 1),                   # depends on __n
        "index": r.choice(["north", "south", "east", "west"], n),
        "literal": pl.Series(np.where(r.random(n) < 0.2, np.nan, np.round(r.gamma(2, 3, n), 2))).fill_nan(None),
        "__n": np.round(x, 2),
        "__q": r.choice(["lo", "mid", "hi"], n),
    })


@pytest.mark.parametrize("policy", ["research", "standard", "strict"])
def test_helper_names_as_column_names(policy):
    df = _table()
    fp = ectype.Profiler(policy, seed=0).fit(df)
    assert [c.name for c in fp.manifest.columns] == list(NAMES)
    out = ectype.Generator(fp).generate(1000, seed=1)
    assert out.columns == list(NAMES)
    # each column keeps its own kind of values (no helper's result in its place)
    assert set(out["counts"].drop_nulls().unique().to_list()) <= {"a", "b", "c", "d"}
    assert set(out["index"].drop_nulls().unique().to_list()) <= {"north", "south", "east", "west"}
    assert set(out["__q"].drop_nulls().unique().to_list()) <= {"lo", "mid", "hi"}
    assert out["count"].drop_nulls().min() >= 0
    p = out["proportion"].drop_nulls()
    assert p.min() >= 0 and p.max() <= 1
    assert abs(float(out["__n"].mean()) - 50) < 3
    assert np.corrcoef(out["len"].to_numpy(), out["__n"].to_numpy())[0, 1] > 0.5
    rep = ectype.validate(fp, out)
    assert rep.calibration.n > 0


@pytest.mark.parametrize("policy", [
    pytest.param("research", marks=pytest.mark.xfail(
        strict=True, reason="released behaviour (0.3.0 too): fit_categorical's value_counts "
                            "helper is named __n__, a column of that name raises")),
    "standard", "strict"])
def test_a_column_named_like_the_engines_value_counts_helper(policy):
    """The family added three ``value_counts(name="__n__")`` beside a user's column (the
    stored distinct count, the constant's value, the constant by the rule in the structure):
    each raised DuplicateError on a column named ``__n__``. Here such a column is a constant
    by the rule (5 rows of another value, fewer than the minimum), so the released
    categorical fit, which has the same helper, is not reached under ``standard`` and
    ``strict``."""
    df = _table().with_columns(pl.Series("__n__", ["x"] * 1995 + ["y"] * 5))
    fp = ectype.Profiler(policy, seed=0).fit(df)
    out = ectype.Generator(fp).generate(500, seed=1)
    assert out.columns == [*NAMES, "__n__"]
    assert set(out["__n__"].drop_nulls().unique().to_list()) == {"x"}
