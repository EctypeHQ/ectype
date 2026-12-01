"""A user's column may carry the name of a helper or result column (ADR-0031's readings added
counts of values beside the column: ``value_counts(name="__n__")``, a ``__q`` quotient).

Found on 2026-11-30 in two other branches (a column named ``count``; a column named ``__q``
overwritten) and searched for on this branch: a column named ``__n__`` crashed every fit at
``structural._profile_column``'s count of kept distinct values (a ``DuplicateError``; under
``research`` too, where the released 0.3.0 fits float, integer, date and text identifier
columns of that name), and a column named ``__q`` stored the multiple of the minimum of its
most common shape's rows as its ``pattern`` ('60' for 600 keys under ``standard``). Fits that
crash on the released 0.3.0 as well (a categorical named ``__n__``, a text column named
``__n`` under every policy) are released behaviour, listed in the changelog's known limits and not repaired
here. All values are fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import fit, generated

N = 600
POLICIES3 = ("research", "standard", "strict")


def _table(name: str, kind: str) -> pl.DataFrame:
    r = np.random.default_rng(1)
    cols = {
        "float": r.normal(10, 2, N),
        "id_int": np.arange(1, N + 1),
        "id_text": [f"K-{i:05d}" for i in r.permutation(90_000)[:N]],
        "date": pl.date_range(pl.date(2020, 1, 1), pl.date(2021, 12, 31),
                              eager=True).sample(N, with_replacement=True, seed=2),
        "with_nulls": [None if i % 7 == 0 else float(v)
                       for i, v in enumerate(r.normal(0, 1, N))],
        "numeric_text": [f"{v:.2f}" for v in r.normal(100, 10, N)],
        "bool_pair": r.choice(["yes", "no"], N),
    }
    return pl.DataFrame({"x_other": r.normal(0, 1, N), name: cols[kind]})


def _same_as_plain(policy: str, name: str, kind: str) -> None:
    """The column under ``name`` stores the type, role, pattern and counts it does under a
    plain name, and the fit generates."""
    a, b = fit(policy, _table(name, kind)), fit(policy, _table("plain", kind))
    ca = [c for c in a.manifest.columns if c.name == name][0].model_dump(mode="json")
    cb = [c for c in b.manifest.columns if c.name == "plain"][0].model_dump(mode="json")
    for c in (ca, cb):
        c.pop("name")
        c.pop("notes")
    assert ca == cb
    assert generated(a, 50).height == 50


@pytest.mark.parametrize("policy", POLICIES3)
@pytest.mark.parametrize("kind", ["float", "id_int", "id_text", "date", "with_nulls",
                                  "numeric_text"])
def test_a_column_named_like_the_count_of_values_fits(policy, kind):
    """A column named ``__n__`` fits as it does under a plain name (it crashed at this
    branch's count of kept distinct values, also under ``research``; the released 0.3.0 fits
    these kinds)."""
    _same_as_plain(policy, "__n__", kind)


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_column_named_like_the_shape_quotient_stores_its_shape(policy):
    """A text column named ``__q`` stores its most common shape as its pattern, not the
    multiple of the minimum of that shape's rows."""
    _same_as_plain(policy, "__q", "id_text")


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_key_column_of_two_shapes_named_q_stores_its_shape(policy):
    """A case of the assembly: 20 keys ``AB-1234`` and 980 UUID-like keys in a column
    named ``__q`` stored ``'2'`` / ``'1'`` (``20 // m``) as its pattern; a column of any
    other name, and the released 0.3.0, store ``'AA-9999'``."""
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.profiling.structural import _most_common_shape

    r = np.random.default_rng(8)
    hexd = np.array(list("0123456789abcdef"))
    keys = [f"AB-{1000 + i}" for i in range(20)] + [
        "-".join("".join(hexd[r.integers(0, 16, n)]) for n in (8, 4, 4, 4, 12))
        for _ in range(980)]
    s, pol = pl.Series("plain", keys), resolve_policy(policy)
    assert _most_common_shape(s.rename("__q"), pol) == _most_common_shape(s, pol)
    assert _most_common_shape(s.rename("__q"), pol)[0] == "AA-9999"


def test_a_column_named_like_the_shape_count_fails_under_research_as_released():
    """Under ``research`` a text column named ``__n`` raises as on 0.3.0 (released behaviour,
    pinned as on the 0.3.1 line: ``test_a_key_column_named_n_fails_as_in_0_3_0``)."""
    with pytest.raises(pl.exceptions.DuplicateError):
        fit("research", _table("__n", "id_text"))


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_column_named_like_the_shape_count_fits(policy):
    """A text column named ``__n`` fits under a minimum above 1 (the shape count of
    ``_most_common_shape``). Under ``research`` it crashes as on the released 0.3.0."""
    _same_as_plain(policy, "__n", "id_text")


def test_a_text_boolean_named_like_the_count_of_values_keeps_its_labels():
    """A two-valued text column named ``__n__`` (``_value_counts`` of the boolean labels):
    the fit crashes at a released place as well (the categorical marginal), so the branch's
    own reading is called directly."""
    from ectype.profiling.structural import _value_counts

    s = _table("__n__", "bool_pair")["__n__"]
    assert _value_counts(s) == _value_counts(s.rename("plain"))
    assert sum(_value_counts(s).values()) == N
