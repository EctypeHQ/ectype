"""The formats of a text identifier take no character class from fewer than ``m`` values
(ADR-0031, R2; ``profiling.shapes``).

One identifier with a letter at a digit position (``CUST-0A12`` among ``CUST-0001`` to
``CUST-1000``) made the position a letters-or-digits class, and about 1,900 of 5,000 generated
identifiers had a letter there (none without the row). Now a kind of character held by fewer
than ``m`` values at a position is none for the format, and a position on which all but fewer
than ``m`` values agree (and at least ``m`` do) is a literal; the few values outside the
format are never generated (they cannot collide with what it writes).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import POLICIES, assert_plant_is_control, fit, generated, ks, minimum
from below_minimum import rand_rows as _rows

from ectype.fingerprint.disclosure import resolve_policy, stored_count
from ectype.profiling.shapes import _runs_of

N = 1000


def _ids(k: int, planted: bool) -> pl.DataFrame:
    r = np.random.default_rng(141)
    ids = [f"CUST-{i:04d}" for i in r.permutation(np.arange(1, N + 1))]
    if planted:
        for i in _rows(N, k):
            ids[i] = ids[i][:7] + "A" + ids[i][8:]
    return pl.DataFrame({"customer_id": ids,
                         "noise": np.random.default_rng(11).normal(0, 1, N)})


def _letters(fp) -> int:
    s = generated(fp)["customer_id"].cast(pl.String)
    return int(s.str.slice(5).str.contains(r"[A-Za-z]").sum())


@pytest.mark.parametrize("policy", POLICIES)
def test_a_few_letters_at_a_digit_position_add_no_letters(policy):
    for k in ks(policy):
        fc = assert_plant_is_control(policy, _ids(k, True), _ids(k, False))
        assert _letters(fc) == 0


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_letters_at_a_digit_position_are_a_class(policy):
    fp = fit(policy, _ids(2 * minimum(policy), True))
    assert _letters(fp) > 0


def test_research_reads_every_value():
    assert _letters(fit("research", _ids(1, True))) > 0


@pytest.mark.parametrize("policy", POLICIES)
def test_the_support_side_of_a_literal(policy):
    pol = resolve_policy(policy)
    m = minimum(policy)
    # fewer than m values in all: every character that occurs, as at c64073c
    vals = [f"X{c}" for c in "AAAAB"]
    assert _runs_of(vals, pol) == _runs_of(vals)
    # m values with one digit, m - 1 with a letter: the letters are none, the digit a literal
    vals = [f"X{d}" for d in "1" * m] + [f"X{c}" for c in "B" * (m - 1)]
    assert _runs_of(vals, pol) == [{"literal": "X1"}]
    assert _runs_of(vals) != [{"literal": "X1"}]
    # m - 1 values agree beside one other: as at c64073c (no side holds m)
    vals = [f"X{d}" for d in "1" * (m - 1)] + ["X2"]
    assert _runs_of(vals, pol) == _runs_of(vals)


# ------------------------------------- the order of the e-mail domains (R6, part B's form)

def _emails(counts: dict[str, int]) -> list[str]:
    out, j = [], 0
    for dom, c in counts.items():
        for _ in range(c):
            out.append(f"user{j:05d}@{dom}")
            j += 1
    return out


def _domain_order(policy: str, counts: dict[str, int]) -> tuple[list[str], list[float]]:
    from ectype.profiling.shapes import email_spec

    spec, _ = email_spec(_emails(counts), resolve_policy(policy), 1000,
                         np.random.default_rng(0), domain_rule="providers")
    return ([d["name"] for d in spec["domains"]],
            [d["weight"] for d in spec["stand_in_domains"]])


@pytest.mark.parametrize("policy", POLICIES)
def test_domains_within_one_multiple_are_ordered_by_name(policy):
    """Two providers (and two other domains) whose counts lie in one multiple of ``m`` are
    ordered by the multiple, then by the domain: fewer than ``m`` rows never swap them."""
    m = minimum(policy)
    for w in range(m):
        counts = {"yahoo.com": 2 * m + w, "gmail.com": 2 * m + 1, "aol.com": 9 * m,
                  "zeta-corp.example": 2 * m + w, "alpha-corp.example": 2 * m + 1}
        kept, stand = _domain_order(policy, counts)
        assert kept == ["aol.com", "gmail.com", "yahoo.com"], (w, kept)
        # the stand-ins keep the order of their domains: alpha-corp first whatever w; its
        # weight is the share of its stored count (decision E, 2026-11-30)
        total = sum(counts.values())
        stored = stored_count(2 * m + 1, total, resolve_policy(policy))
        assert stand[0] == pytest.approx(stored / total, abs=1e-3), w


def test_research_orders_domains_by_exact_count_as_before():
    kept, _ = _domain_order("research", {"yahoo.com": 25, "gmail.com": 21, "aol.com": 90})
    assert kept == ["aol.com", "yahoo.com", "gmail.com"]


# ----------------- a letter beyond a-f at a hex position (reading shapes._position_class)

_HEX = "0123456789abcdef"


def _hex_keys(k: int, letters: str, n: int = 2000) -> pl.DataFrame:
    """``n`` random 12-character lower-case hex keys; ``k`` of them carry one of ``letters`` at
    position 5."""
    r = np.random.default_rng(11)
    keys = ["".join(_HEX[i] for i in r.integers(0, 16, 12)) for _ in range(n)]
    for j, i in enumerate(np.random.default_rng(7).permutation(n)[:k]):
        s = list(keys[int(i)])
        s[5] = letters[j % len(letters)]
        keys[int(i)] = "".join(s)
    return pl.DataFrame({"key": keys, "x": np.random.default_rng(3).normal(0, 1, n)})


def _formats(fp):
    return fp.manifest.model.identifiers["key"].params["formats"]


@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICIES for k in ks(p)])
def test_a_few_letters_beyond_f_leave_a_hex_key_hex(policy, k):
    """``k`` keys with "q" or "x" at one position store and generate what ``k`` keys with a
    hex letter there do. On the released 0.3.0 (and before this repair) one such key made
    every position ``alnum_lower`` and the generated keys took g to z everywhere (R2)."""
    fc = assert_plant_is_control(policy, _hex_keys(k, "qx"), _hex_keys(k, "ce"))
    assert {r["class"] for f in _formats(fc) for r in f["runs"] if "class" in r} == {"hex"}


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_letters_beyond_f_make_the_class_wider(policy):
    """At least ``m`` keys (here ``2 m``) with such a letter change the class (counter-test)."""
    fp = fit(policy, _hex_keys(2 * minimum(policy), "qx"))
    assert "hex" not in {r["class"] for f in _formats(fp) for r in f["runs"] if "class" in r}


def test_research_reads_every_character_of_a_hex_key():
    fp = fit("research", _hex_keys(1, "q"))
    assert "hex" not in {r["class"] for f in _formats(fp) for r in f["runs"] if "class" in r}
