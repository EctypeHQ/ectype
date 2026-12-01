"""The kind of a reference key's surrogates is decided by no fewer than ``m`` keys (ADR-0031,
R1; ``profiling.reference._spec``).

One key with a letter among digit-string keys made the surrogates tokens
(``cust_ref_jq6f_001056``) where the control's were digit strings (``101056``). Now digit
strings but for fewer than ``m`` keys (beside at least ``m`` digit keys) keep digit-string
surrogates above every digit key; the plant replaces keys held by one row each, so the group
sizes the model reads are the control's.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import POLICIES, assert_plant_is_control, fit, generated, ks, minimum

from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.profiling.reference import KIND_SEQUENCE, _spec
from ectype.types import LogicalType, Role

N = 1000


def _keys(k: int, planted: bool) -> pl.DataFrame:
    r = np.random.default_rng(131)
    pool = r.choice(np.arange(10_000, 100_000), 600, replace=False)
    keys = [str(x) for x in r.choice(pool, N)]
    if planted:
        vals, counts = np.unique(keys, return_counts=True)
        single = set(vals[counts == 1][:k].tolist())
        keys = [x + "A" if x in single else x for x in keys]
    return pl.DataFrame({"cust_ref": keys, "noise": np.random.default_rng(11).normal(0, 1, N)})


def _digit_share(fp) -> float:
    s = generated(fp)["cust_ref"].cast(pl.String).drop_nulls()
    return float(s.str.contains(r"^[0-9]+$").mean())


@pytest.mark.parametrize("policy", POLICIES)
def test_a_few_keys_with_a_letter_leave_digit_surrogates(policy):
    for k in ks(policy):
        fc = assert_plant_is_control(policy, _keys(k, True), _keys(k, False))
        assert fc.manifest.model.references["cust_ref"].kind == KIND_SEQUENCE
        assert _digit_share(fc) == 1.0


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_keys_with_a_letter_make_tokens(policy):
    fp = fit(policy, _keys(2 * minimum(policy), True))
    assert fp.manifest.model.references["cust_ref"].kind != KIND_SEQUENCE


def test_research_reads_every_key():
    assert fit("research", _keys(1, True), overrides={"cust_ref": {"role": "reference"}}
               ).manifest.model.references["cust_ref"].kind != KIND_SEQUENCE


@pytest.mark.parametrize("policy", POLICIES)
def test_the_support_side_of_digit_keys(policy):
    pol = resolve_policy(policy)
    m = minimum(policy)
    col = ColumnSchema(name="cust_ref", logical_type=LogicalType.DISCRETE,
                       role=Role.REFERENCE, physical_dtype="String")
    # fewer than m keys of either kind: tokens, as at c64073c
    s = pl.Series("cust_ref", [str(10_000 + i) for i in range(m - 1)] + ["1234A"])
    assert _spec(s, col, 0, pol).kind != KIND_SEQUENCE
    assert _spec(s, col, 0, None).kind != KIND_SEQUENCE
    # m digit keys beside m - 1 others: digit strings
    s = pl.Series("cust_ref", [str(10_000 + i) for i in range(m)]
                  + [f"{i}A" for i in range(m - 1)])
    assert _spec(s, col, 0, pol).kind == KIND_SEQUENCE
