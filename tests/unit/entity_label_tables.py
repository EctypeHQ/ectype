"""Fabricated tables for the entity-label tests (``test_entity_labels.py``): a key column whose
entity group is anchored on a column of each type that can be an anchor, and keys of each type
that can be a key. Every value is invented; shared with the script that wrote the fixture
fingerprint of the engine before canonical labels (``fixtures/entity-labels-0.4.0.dfp``)."""

from __future__ import annotations

import numpy as np
import polars as pl

N = 4_000
KEYS = 120
RARE = 60


def anchor_table(kind: str, n: int = N, seed: int = 0) -> pl.DataFrame:
    """``code`` (a text key of ``KEYS`` values) determines ``flag``, of type ``kind``; a
    tenth of the keys have an empty flag. ``x`` is a number that depends on the flag."""
    r = np.random.default_rng(seed)
    # 92% of the rows on KEYS common keys, the rest on RARE keys of a few rows each (pooled
    # into the key's ``__other__`` level by the policy)
    key_of = np.where(r.random(n) < 0.92, r.integers(0, KEYS, n),
                      KEYS + r.integers(0, RARE, n))
    per_key = r.random(KEYS + RARE) < 0.3                # 30% of the keys are "on"
    empty = r.random(KEYS + RARE) < 0.1
    on = per_key[key_of]
    null = empty[key_of]
    code = pl.Series("code", [f"K{k:03d}" for k in key_of], dtype=pl.String)
    if kind == "boolean":
        flag = pl.Series("flag", on.tolist(), dtype=pl.Boolean)
    elif kind == "int01":
        flag = pl.Series("flag", on.astype(np.int64))
    elif kind == "float01":
        flag = pl.Series("flag", on.astype(np.float64))
    elif kind == "float_int":                            # integers stored as floats
        flag = pl.Series("flag", (1.0 + (key_of % 4)).astype(np.float64))
    elif kind == "numeric_text":
        flag = pl.Series("flag", [f"{1 + k % 4:>5}" for k in key_of], dtype=pl.String)
    else:
        raise ValueError(kind)
    flag = pl.select(pl.when(pl.Series(null)).then(None).otherwise(flag).alias("flag")
                     ).to_series()
    x = np.round(r.normal(10.0, 2.0, n) + 3.0 * on, 2)
    return pl.DataFrame([code, flag, pl.Series("x", x)])


#: the types an anchor can have: a group's attributes and anchor are categorical, boolean or
#: whole-number columns (dates and timestamps never take part)
ANCHOR_KINDS = ("boolean", "int01", "float01", "float_int", "numeric_text")


def key_table(kind: str, n: int = N, seed: int = 1) -> tuple[pl.DataFrame, dict]:
    """A key of type ``kind`` that determines ``region`` (text, 6 values) and ``rank`` (a
    whole number); a twentieth of the rows have no key. Returns the table and the overrides
    that make the key categorical (a key must be)."""
    r = np.random.default_rng(seed)
    key_of = r.integers(0, KEYS, n)
    region = np.array(["n", "s", "e", "w", "c", "x"])[key_of % 6]
    rank = (1 + key_of % 9).astype(np.int64)
    overrides: dict = {}
    if kind == "text":
        key = pl.Series("key", [f"B{k:03d}" for k in key_of], dtype=pl.String)
    elif kind == "padded_code":                          # zero-padded codes kept as text
        key = pl.Series("key", [f"{k:05d}" for k in key_of], dtype=pl.String)
    elif kind == "int_code":                             # integer codes declared categorical
        key = pl.Series("key", (1000 + key_of).astype(np.int64))
        overrides = {"key": {"logical_type": "categorical"}}
    elif kind == "float_code":                           # the same codes stored as floats
        key = pl.Series("key", (1000.0 + key_of).astype(np.float64))
        overrides = {"key": {"logical_type": "categorical"}}
    else:
        raise ValueError(kind)
    none = r.random(n) < 0.05
    key = pl.select(pl.when(pl.Series(none)).then(None).otherwise(key).alias("key")).to_series()
    df = pl.DataFrame([key, pl.Series("region", region), pl.Series("rank", rank),
                       pl.Series("y", np.round(r.normal(0, 1, n), 3))])
    return df, overrides


KEY_KINDS = ("text", "padded_code", "int_code", "float_code")
