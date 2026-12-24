"""``StructuredEncoder.encode_columns`` (ADR-0030 step 4, ruling 5 of the review of steps 1 to
3): the latent scores of the conditioning columns of a fill whose fill component has
structure. A conditioning column is never the target of a structural step (step 2), so its
latent column is the column itself and its scores are the inner encoder's; a hidden latent of
a step is refused."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.profiling.structure import StructuredEncoder
from ectype.rng import stream


def _fit() -> Generator:
    rng = np.random.default_rng(0)
    n = 2000
    c = rng.integers(0, 4, n)
    a = np.round(rng.normal(10 + c, 1.0), 1)
    b = np.round(a + rng.exponential(2.0, n), 1)           # b >= a: a difference transform
    df = pl.DataFrame({"c": c, "a": a, "b": b})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = Profiler(seed=1, suggest_temporal=False, joint="chain_copula",
                      quality="off")._fit(df, conditioning=["c"])
    return Generator(fp)


def test_scores_of_a_given_column_are_the_inner_encoders() -> None:
    gen = _fit()
    enc = gen.encoder
    assert isinstance(enc, StructuredEncoder) and enc.hidden
    df = pl.DataFrame({"c": [0, 1, 2, 3, 1]})
    got = enc.encode_columns(df, ["c"], stream(3, "x"))
    want = enc.inner.encode_columns(df, ["c"], stream(3, "x"))
    assert np.array_equal(got, want)


def test_a_hidden_latent_is_refused() -> None:
    enc = _fit().encoder
    hidden = sorted(enc.hidden)[0]
    with pytest.raises(ValueError, match="structural step"):
        enc.encode_columns(pl.DataFrame({"a": [1.0], "b": [2.0]}), [hidden], stream(3, "x"))
