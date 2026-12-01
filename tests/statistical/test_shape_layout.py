"""The stored shape of a text column: no layout of fewer than the minimum of rows.

A text column of keys stores its most common shape (letters as ``A``, digits as ``9``) as the
column's ``pattern``. Up to 0.3.0 that was the most common shape however few rows held it: in a
column of UUID keys every key has a shape of its own, so the stored pattern was the layout of
the one source key whose layout sorts first (which of its characters are digits, which
letters), and fewer than ``m`` keys of another shape replaced it. Under a policy with a count
minimum ``m`` (the larger of ``min_category_support`` and ``rare_cell_min``: 10 under
``standard``, 20 under ``strict``) a shape is stored only if at least ``m`` rows have it.

The guard is the exact pair, as in ``test_lone_value.py``: the same table with ``k`` keys
swapped (for other UUIDs, or for keys of another shape beyond the first 50 rows) gives the same
stored file member by member, no source key's layout anywhere in the file, and the same
generated keys, fresh UUIDs. From ``2m`` keys of one shape that shape is stored; under
``research`` (``m = 1``) nothing changes. Nothing at generation reads the pattern of a text
column (``io.values`` reads it for dates and numbers written as text; the report shows it).

Fabricated tables only.
"""

from __future__ import annotations

import json
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from ectype.generation.generator import Generator
from ectype.profiler import Profiler

N = 1000
GENERATED = 2_000
MINIMUM = {"standard": 10, "strict": 20}
#: what differs between two fits of one table (as in test_lone_value.py)
CREATION = {"manifest.json.provenance.created_at", "checksums.sha256"}


def uuids(n: int, seed: int) -> list[str]:
    r = np.random.default_rng(seed)
    return [str(uuid.UUID(bytes=bytes(r.integers(0, 256, 16, dtype=np.uint8)), version=4))
            for _ in range(n)]


def others(n: int, seed: int) -> list[str]:
    r = np.random.default_rng(seed)
    return [f"ACC-{int(x):08d}" for x in r.choice(10**8, n, replace=False)]


def layout(key: str) -> str:
    return "".join("A" if c.isalpha() else "9" if c.isdigit() else c for c in key)


def table(keys: list[str]) -> pl.DataFrame:
    """A key column ``token`` (an identifier by its name and its unique values) and two
    ordinary columns."""
    r = np.random.default_rng(3)
    return pl.DataFrame({"token": keys, "noise": r.normal(0, 1, len(keys)),
                         "count": r.integers(0, 50, len(keys))})


def plant(k: int, how: str) -> list[str]:
    """The control's keys with ``k`` of them swapped from row 500 on: for other UUIDs, or for
    keys of one other shape (beyond the first 50 rows, which decide the uuid4 form)."""
    keys = uuids(N, 1)
    keys[500:500 + k] = uuids(k, 6) if how == "uuid" else others(k, 9)
    return keys


def _flat(obj: Any, prefix: str) -> dict[str, Any]:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for key, v in obj.items():
            out.update(_flat(v, f"{prefix}.{key}"))
        return out or {prefix: {}}
    if isinstance(obj, list):
        out = {}
        for i, v in enumerate(obj):
            out.update(_flat(v, f"{prefix}[{i}]"))
        return out or {prefix: []}
    return {prefix: obj}


def stored(fp: Any, path: Path) -> dict[str, Any]:
    """Everything the saved file holds, member by member, and the in-memory quality findings."""
    fp.save(path)
    out: dict[str, Any] = {}
    with zipfile.ZipFile(path) as zf:
        for member in sorted(zf.namelist()):
            data = zf.read(member)
            try:
                out.update(_flat(json.loads(data), member))
            except (UnicodeDecodeError, json.JSONDecodeError):
                out[member] = data
    out.update(_flat(getattr(fp, "_quality_local", {}), "quality_local"))
    return out


def layouts_in(path: Path, keys: list[str]) -> list[str]:
    """The source keys' layouts found anywhere in the saved file (every member, as text)."""
    wanted = {layout(k) for k in keys}
    found = set()
    with zipfile.ZipFile(path) as zf:
        for member in zf.namelist():
            text = zf.read(member).decode("utf-8", errors="ignore")
            found |= {w for w in wanted if w in text}
    return sorted(found)


def _fit(policy: str, keys: list[str]) -> Any:
    return Profiler(policy, seed=0).fit(table(keys))


def _token(fp: Any) -> Any:
    return next(c for c in fp.manifest.columns if c.name == "token")


def _cases() -> list[Any]:
    return [pytest.param(p, k, how, id=f"{p}-k{k}-{how}")
            for p, m in MINIMUM.items() for k in (1, m - 1) for how in ("uuid", "other")]


@pytest.mark.parametrize(("policy", "k", "how"), _cases())
def test_below_the_minimum_no_layout_is_stored(policy, k, how, tmp_path):
    control_keys = uuids(N, 1)
    fc = _fit(policy, control_keys)
    want = stored(fc, tmp_path / "control.dfp")
    fp = _fit(policy, plant(k, how))
    have = stored(fp, tmp_path / "plant.dfp")
    differ = sorted(p for p in (want.keys() | have.keys()) - CREATION
                    if want.get(p, object()) != have.get(p, object()))
    assert not differ, f"{len(differ)} stored paths differ from the control: {differ[:12]}"
    assert _token(fc).pattern is None
    assert layouts_in(tmp_path / "control.dfp", control_keys) == []
    assert layouts_in(tmp_path / "plant.dfp", plant(k, how)) == []

    g, gc = Generator(fp).generate(GENERATED, seed=1), Generator(fc).generate(GENERATED, seed=1)
    assert g.equals(gc)
    t = g["token"]
    assert bool((t.str.len_chars().eq(36) & t.str.count_matches("-").eq(4)).all())
    assert t.n_unique() == GENERATED and not set(t.to_list()) & set(control_keys)


def stored_row(keys: list[str]) -> int:
    """The row whose layout 0.3.0 stores for keys that each have a layout of their own: shapes
    rank by their count (1 each), ties by the shape in ascending order (``-`` before ``9``
    before ``A``), so it is the key with the smallest layout."""
    shapes = [layout(k) for k in keys]
    assert len(set(shapes)) == len(shapes)
    return shapes.index(min(shapes))


def same_layout(n: int, template: str, seed: int) -> list[str]:
    """``n`` distinct UUID-like keys that all have the layout of ``template`` (a digit where it
    has a digit, a letter ``a``-``f`` where it has a letter)."""
    r = np.random.default_rng(seed)
    out: set[str] = set()
    while len(out) < n:
        out.add("".join(str(int(r.integers(0, 10))) if c.isdigit()
                        else "abcdef"[int(r.integers(0, 6))] if c.isalpha() else c
                        for c in template))
    return sorted(out)


def _pair(policy: str, plant_keys: list[str], control_keys: list[str], tmp_path: Path
          ) -> list[str]:
    """The stored paths in which the plant's file differs from the control's (two fits of one
    table differ only in ``CREATION``); the generated rows of the two are compared too."""
    fp, fc = _fit(policy, plant_keys), _fit(policy, control_keys)
    have, want = stored(fp, tmp_path / "plant.dfp"), stored(fc, tmp_path / "control.dfp")
    differ = sorted(p for p in (want.keys() | have.keys()) - CREATION
                    if want.get(p, object()) != have.get(p, object()))
    if not differ:
        assert Generator(fp).generate(GENERATED, seed=1).equals(
            Generator(fc).generate(GENERATED, seed=1))
    return differ


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_the_pair_one_row(policy, tmp_path):
    """The release's proof: the plant and the control differ only in the key of the one row
    whose layout 0.3.0 stores as the column's pattern; the stored files are the same."""
    plant_keys = uuids(N, 1)
    row = stored_row(plant_keys)
    control_keys = list(plant_keys)
    rest = min(layout(k) for i, k in enumerate(plant_keys) if i != row)
    taken = {layout(k) for k in plant_keys}
    control_keys[row] = next(k for k in uuids(50, 8) if layout(k) > rest
                             and layout(k) not in taken)
    assert sum(a != b for a, b in zip(plant_keys, control_keys)) == 1
    differ = _pair(policy, plant_keys, control_keys, tmp_path)
    assert not differ, f"{len(differ)} stored paths differ from the control: {differ[:12]}"
    assert layouts_in(tmp_path / "plant.dfp", [plant_keys[row]]) == []


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_the_pair_m_minus_1_rows_of_one_layout(policy, tmp_path):
    """``m - 1`` UUID-like keys of one layout (0.3.0 stores that layout): not stored."""
    control_keys = uuids(N, 1)
    template = uuids(1, 77)[0]
    plant_keys = list(control_keys)
    plant_keys[500:500 + MINIMUM[policy] - 1] = same_layout(MINIMUM[policy] - 1, template, 5)
    differ = _pair(policy, plant_keys, control_keys, tmp_path)
    assert not differ, f"{len(differ)} stored paths differ from the control: {differ[:12]}"
    assert layouts_in(tmp_path / "plant.dfp", [template]) == []


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_2m_rows_of_one_layout_store_it(policy):
    """The counter-test: ``2m`` UUID-like keys of one layout store it, as 0.3.0 does (the rule
    must not blind the detector)."""
    keys = uuids(N, 1)
    template = uuids(1, 77)[0]
    keys[500:500 + 2 * MINIMUM[policy]] = same_layout(2 * MINIMUM[policy], template, 5)
    assert _token(_fit(policy, keys)).pattern == layout(template)


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_2m_keys_of_one_shape_store_that_shape(policy):
    fp = _fit(policy, plant(2 * MINIMUM[policy], "other"))
    assert _token(fp).pattern == "AAA-99999999"


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_common_form_keeps_its_shape(policy):
    r = np.random.default_rng(12)
    keys = [f"{chr(65 + int(a))}{chr(65 + int(b))}-{int(c):04d}"
            for a, b, c in zip(r.integers(0, 26, N), r.integers(0, 26, N),
                               r.integers(0, 10**4, N))]
    assert _token(_fit(policy, keys)).pattern == "AA-9999"


def test_research_keeps_the_most_common_shape_as_before(tmp_path):
    keys = uuids(N, 1)
    fp = _fit("research", keys)
    pattern = _token(fp).pattern
    assert pattern == min(layout(k) for k in keys)
    fp.save(tmp_path / "research.dfp")
    assert layouts_in(tmp_path / "research.dfp", keys) == [pattern]


# --- where the repair ends: the generator of a key column -------------------------------------
def _odd_keys_cases() -> list[Any]:
    return [pytest.param(p, k, at, id=f"{p}-k{k}-row{at}")
            for p, m in MINIMUM.items() for k in (1, m - 1) for at in (17, 500)] + [
        pytest.param("research", 1, at, id=f"research-k1-row{at}") for at in (17, 500)]


@pytest.mark.parametrize(("policy", "k", "at"), _odd_keys_cases())
def test_keys_of_another_layout_among_the_first_50_change_the_generator_kind(
        policy, k, at, tmp_path):
    """The choice between fresh UUIDs and the learned formats reads the first 50 keys, as in
    0.3.0: ``k`` keys ``ACC-...`` from row 17 make the column a ``string_token`` in the UUID
    format, with a note that states their share; from row 500 they change nothing. Neither
    their layout nor their prefix is stored or generated (a stated end of 0.3.1). 0.3.1 ended
    here; 0.3.2 closes the note: under ``standard`` and ``strict`` the share of fewer than ``m``
    keys is none and the note does not state it; ``research`` keeps 0.3.1's note."""
    keys = uuids(N, 1)
    odd = [f"ACC-{12345678 + j:08d}" for j in range(k)]
    keys[at:at + k] = odd
    fp = _fit(policy, keys)
    spec = fp.manifest.model.identifiers["token"]
    notes = [n for n in _token(fp).notes if "had a format held by too few values" in n]
    if at < 50 and policy == "research":
        assert spec.kind == "string_token"
        assert len(notes) == 1 and f"; {k / N:.1%} of the values had a format" in notes[0]
    elif at < 50:
        # 0.3.2 closes this end (detectors A, 291d474): fewer than m odd keys choose no kind
        assert spec.kind == "uuid4" and notes == []
    else:
        assert spec.kind == "uuid4" and notes == []
    if policy == "research":
        return               # research stores the layouts as 0.3.0 did (m = 1): the note only
    assert _token(fp).pattern is None
    fp.save(tmp_path / "odd.dfp")
    assert layouts_in(tmp_path / "odd.dfp", odd) == []
    with zipfile.ZipFile(tmp_path / "odd.dfp") as zf:
        assert not any(b"ACC" in zf.read(n) for n in zf.namelist())
    t = Generator(fp).generate(20_000, seed=1)["token"]
    assert not t.str.starts_with("ACC").any()
    assert not (t.str.len_chars() == len(odd[0])).any()
    assert bool((t.str.len_chars().eq(36) & t.str.count_matches("-").eq(4)).all())


# --- a key column named like a helper column of the shape count -------------------------------
def _named_keys() -> pl.DataFrame:
    r = np.random.default_rng(21)
    keys = [f"{chr(65 + int(a))}{chr(65 + int(b))}-{int(c):04d}-{chr(65 + int(d))}{j:04d}"
            for j, (a, b, c, d) in enumerate(zip(r.integers(0, 26, 400), r.integers(0, 26, 400),
                                                 r.integers(0, 10**4, 400),
                                                 r.integers(0, 26, 400)))]
    return pl.DataFrame({"zz": keys, "noise": r.normal(0, 1, 400)})


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_key_column_named_q_stores_what_the_same_column_stores(policy):
    """The column's name does not enter its stored shape: ``__q`` (a name the shape count
    once used for a helper column) stores what ``zz`` (no name hint) stores, member for member."""
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.profiling.structural import _most_common_shape

    df = _named_keys()
    want = next(c for c in Profiler(policy, seed=0).fit(df).manifest.columns
                if c.name == "zz").model_dump()
    have = next(c for c in Profiler(policy, seed=0).fit(df.rename({"zz": "__q"}))
                .manifest.columns if c.name == "__q").model_dump()
    assert want["pattern"] == "AA-9999-A9999"
    assert {**have, "name": "zz"} == want
    s, pol = df["zz"], resolve_policy(policy)
    assert _most_common_shape(s.rename("__q"), pol) == _most_common_shape(s, pol)


def test_a_key_column_named_n_fails_as_in_0_3_0():
    with pytest.raises(pl.exceptions.DuplicateError):
        Profiler("research", seed=0).fit(_named_keys().rename({"zz": "__n"}))
