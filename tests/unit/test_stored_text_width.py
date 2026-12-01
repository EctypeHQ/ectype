"""A stored text array is as wide as its own longest element, nothing else (ADR-0031, R6;
the release review's decision for 0.3.2).

A text array is stored as a fixed-width unicode ``.npy`` (``fingerprint.container``), so its
dtype ``<U<width>`` is part of the file. An array built from every source label and then cut
to the kept ones kept the width of the longest source label: the length of a label that one
row holds (``test_below_minimum_label_width.py``). ``ArrayStore.put`` stores every unicode
array at the width of its own longest element (at least 1). Reading does not tighten: a file
written with wider arrays reads, and generates, as before.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.core import ArrayStore

POLICIES_ALL = ("research", "standard", "strict")


def _table(n: int = 1500) -> pl.DataFrame:
    r = np.random.default_rng(31)
    grade = r.choice(["A", "BB", "CCC", "DDDD"], n).tolist()
    grade[:3] = ["a label much longer than the others, held by few rows"] * 3
    flag = r.choice(["Yes", "No"], n).tolist()
    flag[5] = "maybe, but not quite, and rather long"
    first = ["Ana", "Bo", "Cy", "Dee", "Eli", "Fay", "Gus", "Hal", "Ivy", "Jo"]
    return pl.DataFrame({
        "account": [f"AC-{i:06d}" for i in r.permutation(n)],
        "grade": grade,
        "flag": flag,
        "first_name": [first[int(i)] for i in r.integers(0, len(first), n)],
        "city": r.choice([f"Town{i}" for i in range(40)], n).tolist(),
        "opened": [f"2024-{int(m):02d}-{int(d):02d}" for m, d in
                   zip(r.integers(1, 13, n), r.integers(1, 29, n))],
        "amount": np.round(r.lognormal(3, 0.7, n), 2),
        "count": r.poisson(4, n),
    })


def _width(a: np.ndarray) -> int:
    return a.dtype.itemsize // 4


def _longest(a: np.ndarray) -> int:
    return max(1, int(np.char.str_len(a).max())) if a.size else 1


@pytest.mark.parametrize("policy", POLICIES_ALL)
def test_no_stored_text_array_is_wider_than_its_longest_element(policy, tmp_path):
    fp = ectype.Profiler(policy, seed=0).fit(_table())
    back = ectype.Fingerprint.load(fp.save(tmp_path / "t.dfp"))
    wide = {ref: (_width(a), _longest(a)) for ref, a in back.arrays.as_dict().items()
            if a.dtype.kind == "U" and _width(a) != _longest(a)}
    assert not wide, wide


@pytest.mark.parametrize("arr", [np.array([], dtype=str), np.array([], dtype="<U7"),
                                 np.array(["", ""]), np.array(["", ""], dtype="<U5"),
                                 np.array(["x", ""], dtype="<U9")])
def test_an_empty_or_blank_text_array_round_trips(arr):
    store = ArrayStore()
    got = store.get(store.put("t", arr))
    assert got.shape == arr.shape and got.tolist() == arr.tolist()
    assert _width(got) == _longest(arr)


def test_a_tight_array_stays_as_it_is():
    a = np.array(["ab", "c"])
    store = ArrayStore()
    assert store.get(store.put("t", a)).dtype == a.dtype


def test_putting_the_same_content_again_returns_the_existing_ref():
    """An old file's wide array and the same content put again (a mutation, a calibration)
    share the ref: the store keeps the old array, and no suffixed copy is made."""
    store = ArrayStore({ArrayStore.ref("t"): np.array(["ab", "c"], dtype="<U40")})
    assert store.put("t", np.array(["ab", "c"])) == ArrayStore.ref("t")
    assert store.get(ArrayStore.ref("t")).dtype == np.dtype("<U40")


def test_a_file_with_wide_arrays_reads_and_generates_as_before(tmp_path):
    """Widen every text array of a fitted file: it loads with the wide arrays (reading does not
    tighten) and generates the same rows."""
    fp = ectype.Profiler("standard", seed=0).fit(_table())
    path = fp.save(tmp_path / "tight.dfp")
    tight = ectype.Fingerprint.load(path)
    wide = ectype.Fingerprint.load(path)
    for ref, a in list(wide.arrays.as_dict().items()):
        if a.dtype.kind == "U":
            wide.arrays._arrays[ref] = a.astype(f"<U{_width(a) + 30}")
    back = ectype.Fingerprint.load(wide.save(tmp_path / "wide.dfp"))
    before = tight.arrays.as_dict()
    widths = [_width(a) - _width(before[ref]) for ref, a in back.arrays.as_dict().items()
              if a.dtype.kind == "U"]
    assert widths and all(w == 30 for w in widths)
    g1 = ectype.Generator(tight).generate(500, seed=4)
    g2 = ectype.Generator(back).generate(500, seed=4)
    assert g1.equals(g2)
