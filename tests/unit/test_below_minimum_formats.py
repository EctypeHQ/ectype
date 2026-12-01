"""The stored limit of a random identifier format does not give the number of empty cells back
(ADR-0031, R6/R3; ``profiling.shapes._verified_key``, ``_random_format``, ``email_spec``).

The limit of the positions generation may use was 20 times the filled rows above 50,000 of
them, so with the table's row count it gave the exact number of empty cells back (one empty
cell: 1,199,980 against 1,200,000). The format's search floor and its room checks read the
same count. Under a minimum above 1 they now read the stored count of the filled rows.
All values are fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import POLICIES, assert_plant_is_control, fit, ks

N = 60_000
_ALPHA = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"))


def _keys(k: int, empty: bool) -> pl.DataFrame:
    """``N`` random 10-character keys; ``k`` of them empty (plant) or as they are (control)."""
    r = np.random.default_rng(9)
    keys: list[str | None] = ["".join(x) for x in _ALPHA[r.integers(0, 36, (N, 10))]]
    if empty:
        for i in np.random.default_rng(4).permutation(N)[:k]:
            keys[int(i)] = None
    return pl.DataFrame({"key": keys, "x": np.random.default_rng(3).normal(0, 1, N)})


def _limits(fp) -> list:
    return [f.get("limit") for f in fp.manifest.model.identifiers["key"].params["formats"]]


@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICIES for k in ks(p)])
def test_a_few_empty_cells_leave_the_format_limit(policy, k):
    """``k`` empty cells store what ``k`` more keys do: the same limit, the same file."""
    fc = assert_plant_is_control(policy, _keys(k, True), _keys(k, False))
    assert _limits(fc) == [1_200_000]


def _tight(k: int, empty: bool, n: int = 8_789) -> pl.DataFrame:
    """``n`` distinct 3-letter keys (room 17,576: a format whose room is just under twice the
    filled rows is too tight and is widened); ``k`` of them empty (plant) or not (control)."""
    r = np.random.default_rng(12)
    codes = r.permutation(26 ** 3)[:n]
    keys: list[str | None] = ["".join(chr(65 + (int(c) // 26 ** i) % 26) for i in (2, 1, 0))
                              for c in codes]
    if empty:
        for i in np.random.default_rng(4).permutation(n)[:k]:
            keys[int(i)] = None
    return pl.DataFrame({"key": keys, "x": np.random.default_rng(3).normal(0, 1, n)})


@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICIES for k in ks(p)])
def test_a_few_empty_cells_leave_a_tight_format_as_it_is(policy, k):
    """At the room's edge (17,576 positions for 8,789 filled rows: too tight, widened) ``k``
    empty cells store what the filled column stores: the room check, the search floor and
    the limit read the stored count of the filled rows (R3). The uniqueness suggestion is
    compared too: its chance probability reads the stored count of the filled rows since
    reading 34 was repaired (``constraints._unique``)."""
    assert_plant_is_control(policy, _tight(k, True), _tight(k, False))


def test_research_limit_follows_the_filled_rows():
    """Under ``research`` the limit is 20 times the filled rows, as released."""
    assert _limits(fit("research", _keys(1, True))) == [20 * (N - 1)]
