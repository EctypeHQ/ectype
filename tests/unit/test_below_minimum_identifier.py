"""The uuid4 form of a text identifier is decided by no fewer than ``m`` rows (ADR-0031, R1 with
its support side).

``profiler._identifier_spec`` gave a text identifier the uuid4 form when the first 50 non-null
values were all UUID-shaped (36 characters, four hyphens): one other key among the first 50
rows refused the form, and the rows beyond them were never read (found by a
static check, by reading). Under a minimum ``m`` the form is refused only by at least ``m``
rows of another shape, stands only if at least ``m`` rows have it, and reads every value (no
dependence on the order of the rows); ``research`` keeps the first-50 test.
"""

from __future__ import annotations

import uuid

import numpy as np
import polars as pl
import pytest
from below_minimum import POLICIES, assert_plant_is_control, fit, ks, minimum

N = 1000
ROLE = {"key": {"role": "identifier"}}


def _uuids(n: int, seed: int) -> list[str]:
    r = np.random.default_rng(seed)
    return [str(uuid.UUID(bytes=bytes(r.integers(0, 256, 16, dtype=np.uint8)), version=4))
            for _ in range(n)]


def _others(n: int, seed: int) -> list[str]:
    r = np.random.default_rng(seed)
    return [f"ACC-{int(x):08d}" for x in r.choice(10**8, n, replace=False)]


def _frame(keys: list[str]) -> pl.DataFrame:
    return pl.DataFrame({"key": keys, "noise": np.random.default_rng(3).normal(0, 1, len(keys))})


def _plant(k: int, where: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """UUID keys with ``k`` of them replaced: by keys of another shape in the plant, by other
    UUIDs in the control; among the first 50 rows or from row 500 on."""
    base = _uuids(N, 1)
    pos = (list(range(0, 50, max(1, 50 // k)))[:k] if where == "first50" and k <= 50
           else list(range(500, 500 + k)))
    plant, control = list(base), list(base)
    for i, a, b in zip(pos, _others(k, 9), _uuids(k, 4)):
        plant[i], control[i] = a, b
    return _frame(plant), _frame(control)


def _kind(fp) -> str:
    return fp.manifest.model.identifiers["key"].kind


def _cases():
    return [(p, k, w) for p in POLICIES for k in ks(p) for w in ("first50", "beyond")]


@pytest.mark.parametrize(("policy", "k", "where"), _cases())
def test_a_few_keys_of_another_shape_leave_the_uuid_form(policy, k, where):
    plant, control = _plant(k, where)
    fc = assert_plant_is_control(policy, plant, control, overrides=ROLE)
    assert _kind(fc) == "uuid4"


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("where", ["first50", "beyond"])
def test_2m_keys_of_another_shape_refuse_the_uuid_form(policy, where):
    plant, _ = _plant(2 * minimum(policy), where)
    assert _kind(fit(policy, plant, overrides=ROLE)) != "uuid4"


@pytest.mark.parametrize("policy", POLICIES)
def test_the_uuid_form_reads_every_row_not_the_first_50(policy):
    """50 UUIDs and 950 other keys: no uuid4 form, whichever come first."""
    for keys in (_uuids(50, 2) + _others(N - 50, 3), _others(N - 50, 3) + _uuids(50, 2)):
        assert _kind(fit(policy, _frame(keys), overrides=ROLE)) != "uuid4"


@pytest.mark.parametrize("policy", POLICIES)
def test_the_uuid_form_needs_m_uuid_shaped_rows(policy):
    """The support side: a table of fewer than ``m`` keys, all UUID-shaped, has no uuid4 form
    from them; ``m`` such keys have it."""
    m = minimum(policy)
    assert _kind(fit(policy, _frame(_uuids(m, 5)), overrides=ROLE)) == "uuid4"
    assert _kind(fit(policy, _frame(_uuids(m - 1, 5)), overrides=ROLE)) != "uuid4"


def test_research_reads_the_first_50_as_before():
    keys = _uuids(N, 1)
    keys[10] = "ACC-00000001"
    assert _kind(fit("research", _frame(keys), overrides=ROLE)) != "uuid4"
    keys = _uuids(50, 2) + _others(N - 50, 3)
    assert _kind(fit("research", _frame(keys), overrides=ROLE)) == "uuid4"


# ----------------- the stored shape of a string column (structural._most_common_shape)

@pytest.mark.parametrize("policy", POLICIES)
def test_no_shape_of_fewer_than_m_rows_is_stored(policy):
    """UUID keys have a shape each (letters and digits at their own positions): no row's shape
    is stored; ``k`` keys of one other shape store none either; ``m`` such keys store theirs."""
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.profiling.structural import profile_structure

    m = minimum(policy)
    pol = resolve_policy(policy)
    for k in (0, 1, m - 1):
        keys = _uuids(N, 1)
        keys[500:500 + k] = _others(k, 9)
        col = profile_structure(_frame(keys), policy=pol, overrides=ROLE)[0]
        assert col.pattern is None, (k, col.pattern)
    keys = _uuids(N, 1)
    keys[500:500 + 2 * m] = _others(2 * m, 9)
    col = profile_structure(_frame(keys), policy=pol, overrides=ROLE)[0]
    assert col.pattern == "AAA-99999999"


def test_research_stores_the_most_common_shape_as_before():
    from ectype.profiling.structural import profile_structure

    col = profile_structure(_frame(_uuids(N, 1)), policy="research", overrides=ROLE)[0]
    assert col.pattern is not None and len(col.pattern) == 36


def _tokens(keys: list[str]) -> pl.DataFrame:
    """UUID keys in a column named ``token``: an identifier by itself (no override)."""
    return pl.DataFrame({"token": keys, "noise": np.random.default_rng(3).normal(0, 1, len(keys))})


@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICIES for k in ks(p)])
def test_a_column_of_unique_shapes_stores_no_shape_of_its_keys(policy, k):
    """UUIDs (every shape unique): the file equals that of the same table with ``k`` keys
    swapped for other UUIDs, and stores no pattern; the generated keys are fresh, well-formed
    UUIDs (the identifier's uuid4 form; nothing at generation reads the pattern of a string
    column: ``io.values`` reads it for dates and numbers only, the report shows it)."""
    base = _uuids(N, 1)
    plant = list(base)
    plant[100:100 + k] = _uuids(k, 6)
    fc = assert_plant_is_control(policy, _tokens(plant), _tokens(base))
    col = fc.manifest.columns[0]
    assert col.role.value == "identifier" and col.pattern is None
    from below_minimum import generated

    g = generated(fc)["token"]
    assert bool((g.str.len_chars().eq(36) & g.str.count_matches("-").eq(4)).all())
    assert g.n_unique() == g.len() and not set(g.to_list()) & set(base)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_column_of_one_common_form_keeps_its_shape(policy):
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.profiling.structural import profile_structure

    r = np.random.default_rng(12)
    keys = [f"{chr(65 + int(a))}{chr(65 + int(b))}-{int(c):04d}"
            for a, b, c in zip(r.integers(0, 26, N), r.integers(0, 26, N), r.integers(0, 10**4, N))]
    col = profile_structure(_tokens(keys), policy=resolve_policy(policy))[0]
    assert col.pattern == "AA-9999"


def _mixed_codes() -> pl.DataFrame:
    """500 distinct short codes of letters and digits at random positions, each twice: a
    structured string of many labels, not an identifier, and no shape held by many rows."""
    r = np.random.default_rng(21)
    alphabet = "ABCDEFGHJK0123456789"
    codes = ["".join(alphabet[int(i)] for i in r.integers(0, len(alphabet), int(w)))
             for w in r.integers(10, 15, 500)]
    return pl.DataFrame({"label": codes + codes,
                         "noise": np.random.default_rng(3).normal(0, 1, 1000)})


@pytest.mark.parametrize("policy", POLICIES)
def test_the_note_says_no_shape_is_common_when_none_is_stored(policy):
    """With no shape stored, the excluded string's note says that no shape is common to the
    policy's minimum of rows (as the 0.3.1 port of the shape rule says), not "covers 0%"."""
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.profiling.structural import profile_structure

    col = profile_structure(_mixed_codes(), policy=resolve_policy(policy))[0]
    assert col.role.value == "excluded" and col.pattern is None
    assert "no shape is common to the policy's minimum of rows" in col.notes
    assert not any("covers" in n for n in col.notes), col.notes


def test_research_says_what_the_most_common_shape_covers_as_before():
    from ectype.profiling.structural import profile_structure

    col = profile_structure(_mixed_codes(), policy="research")[0]
    assert col.role.value == "excluded" and col.pattern is not None
    assert any(n.startswith("most common shape covers ") for n in col.notes), col.notes
