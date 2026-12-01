"""The local-part forms of e-mail identifiers are kept, dropped and weighted by what at least
``m`` rows decide (ADR-0031, R3 and R6; ``profiling.shapes.email_spec``).

A form was kept when its rows were at least 0.5% of the addresses, read on the exact count, and
weighted by its exact rows: one address more in a minor form of 20 rows among 4,000 kept the
form (its addresses generated) or dropped it, and the stored weights moved (0.011 against
0.009). Now, under a minimum above 1, the share and the form's distinct local parts must hold
with ``m - 1`` rows taken away, the forms are ordered by the multiple of the minimum below
their rows, and the weights follow the stored counts. All values are fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import assert_plant_is_control, fit, minimum

#: 3,999 addresses: with this total both forms' stored counts stay put when k rows move
#: between them at the sizes below (the stored counts' own edge is avoided, ADR-0031)
N = 3_999
_L = np.array(list("abcdefghijklmnopqrstuvwxyz"))


def _addresses(n2: int, k: int, planted: bool) -> pl.DataFrame:
    """Distinct addresses in the main form ``letters.letters`` and ``n2`` in the minor form
    ``letters + 2 digits``; ``k`` more rows in the minor form (plant) or the main (control)."""
    r = np.random.default_rng(21)
    out = []
    for i in range(N):
        a, b = "".join(_L[r.integers(0, 26, 6)]), "".join(_L[r.integers(0, 26, 6)])
        minor = i < n2 or (planted and n2 <= i < n2 + k)
        out.append(f"{a}{i % 100:02d}@mail{i % 3}.test" if minor else f"{a}.{b}@mail{i % 3}.test")
    return pl.DataFrame({"email": out, "x": np.random.default_rng(3).normal(0, 1, N)})


def _forms(fp) -> int:
    return len(fp.manifest.model.identifiers["email"].params["email"]["forms"])


#: (policy, k, rows of the minor form in the control, forms stored)
CASES = [("standard", 1, 19, 1), ("standard", 9, 11, 1), ("standard", 1, 30, 2),
         ("standard", 9, 35, 2), ("strict", 1, 19, 1), ("strict", 19, 1, 1),
         ("strict", 1, 50, 2), ("strict", 19, 50, 2)]


@pytest.mark.parametrize(("policy", "k", "n2", "n_forms"), CASES)
def test_k_addresses_in_a_minor_form_store_what_the_main_form_does(policy, k, n2, n_forms):
    """``k`` addresses written in a minor form store and generate what they do written in the
    main form: the form is kept or dropped alike, with the same weights."""
    fc = assert_plant_is_control(policy, _addresses(n2, k, True), _addresses(n2, k, False))
    assert _forms(fc) == n_forms


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_minor_form_of_many_rows_is_kept(policy):
    """A minor form of ``5 m`` rows is kept (counter-test)."""
    assert _forms(fit(policy, _addresses(5 * minimum(policy), 0, False))) == 2


def test_research_keeps_a_form_of_20_rows():
    """Under ``research`` the exact count decides, as released: 20 rows of 3,999 are kept."""
    assert _forms(fit("research", _addresses(20, 0, False))) == 2


# ----------------- the room of a form (reading 15, ``email_spec``: space < 2 x filled rows)

#: 5,001 addresses: 4,001 in the form ``letters.letters`` and 1,000 in the form of four
#: digits, whose room (10,000 local parts) is just under twice the filled rows (10,002)
ROOM_N, ROOM_DIGITS = 5_001, 1_000


def _room(k: int, empty: bool) -> pl.DataFrame:
    """The table at the digit form's room edge; ``k`` addresses of the main form empty
    (plant) or as they are (control)."""
    r = np.random.default_rng(23)
    digits = r.permutation(10_000)[:ROOM_DIGITS]
    out: list[str | None] = []
    for i in range(ROOM_N):
        if i < ROOM_DIGITS:
            out.append(f"{int(digits[i]):04d}@mail{i % 3}.test")
        else:
            a, b = "".join(_L[r.integers(0, 26, 6)]), "".join(_L[r.integers(0, 26, 6)])
            out.append(f"{a}.{b}@mail{i % 3}.test")
    if empty:
        for i in ROOM_DIGITS + np.random.default_rng(4).permutation(ROOM_N - ROOM_DIGITS)[:k]:
            out[int(i)] = None
    return pl.DataFrame({"email": out, "x": np.random.default_rng(3).normal(0, 1, ROOM_N)})


@pytest.mark.parametrize(("policy", "k"), [("standard", 1), ("standard", 9), ("strict", 1),
                                           ("strict", 19)])
def test_a_few_empty_cells_leave_the_room_of_a_form(policy, k):
    """At the digit form's room edge (10,000 local parts for 5,001 filled rows: too tight, the
    form is skipped) ``k`` empty cells store what the filled column stores.

    The room check (``space < 2 x filled rows``) is a shortcut of the key search's floor,
    which reads the same count: a form with room below twice the filled rows is refused at
    once, and one with room between two and four times them is refused by the search (its
    first limit is the whole room, which holds every source local part of the form; the next
    is below the floor). So the edge does not move the stored form by itself, also not on the
    released engine; this test pins it. The count both read is pinned by the next test."""
    fc = assert_plant_is_control(policy, _room(k, True), _room(k, False))
    assert _forms(fc) == 1


#: 60,000 addresses of one form: its limit is 20 times the filled rows (above 50,000 of them)
LIMIT_N = 60_000


def _limit_table(k: int, empty: bool) -> pl.DataFrame:
    """``LIMIT_N`` distinct ``letters.letters`` addresses; ``k`` of them empty (plant) or as
    they are (control)."""
    r = np.random.default_rng(29)
    out: list[str | None] = [
        f"{''.join(_L[r.integers(0, 26, 6)])}.{''.join(_L[r.integers(0, 26, 6)])}@mail{i % 3}.test"
        for i in range(LIMIT_N)]
    if empty:
        for i in np.random.default_rng(4).permutation(LIMIT_N)[:k]:
            out[int(i)] = None
    return pl.DataFrame({"email": out, "x": np.random.default_rng(3).normal(0, 1, LIMIT_N)})


def _email_limits(fp) -> list:
    return [f["limit"] for f in fp.manifest.model.identifiers["email"].params["email"]["forms"]]


@pytest.mark.parametrize(("policy", "k"), [("standard", 1), ("standard", 9), ("strict", 1),
                                           ("strict", 19)])
def test_a_few_empty_cells_leave_the_limit_of_a_form(policy, k):
    """``email_spec``'s room check, key floor and limit read the count ``identifier_spec``
    passes: the stored count of the filled rows (reading 15, with readings 10 to 12). ``k``
    empty cells store the limit of the filled column (1,200,000); before, the limit was 20
    times the exact filled rows (1,199,980 at one empty cell) and gave them back."""
    fc = assert_plant_is_control(policy, _limit_table(k, True), _limit_table(k, False))
    assert _email_limits(fc) == [1_200_000]


def test_research_email_limit_follows_the_filled_rows():
    """Under ``research`` the limit is 20 times the filled rows, as released."""
    assert _email_limits(fit("research", _limit_table(1, True))) == [20 * (LIMIT_N - 1)]
