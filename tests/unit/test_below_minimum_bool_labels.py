"""A boolean written as text stores a label's spelling only when at least ``m`` rows write it
(ADR-0031, R2: no single witness).

``structural._bool_labels`` stores both labels of a two-valued text column in their exact
source spelling. On the released 0.3.0, 999 rows of "Yes" and one row of "No " store the one
row's capitalisation and spaces (``bool_labels``) and write it into every generated row of
that level. On this branch a level of fewer than ``m`` rows beside one of at least ``m`` is
none (the column is the constant of the other level, ``structural._profile_column``), so the
plant equals its control; what is left is a table in which neither level holds ``m`` rows.
Under a minimum ``m`` each label is decided by its own ``m`` rows, in three tiers
(the release review's decision, 0.3.2): a spelling written by at least ``m`` rows is stored as written;
otherwise the token (stripped, lower case) when at least ``m`` rows write it in any spelling;
otherwise the engine's own labels ``("False", "True")`` (``structural.BOOL_FIXED_LABELS``).
The column's two spellings are rewritten to the stored labels where the profiler prepares the
values (``structural.whole_values``), so the marginal stores the same labels. ``research``
keeps the source spelling.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
from below_minimum import (
    POLICIES,
    assert_plant_is_control,
    content,
    differences,
    fit,
    generated,
    ks,
    minimum,
)

from ectype.fingerprint.disclosure import resolve_policy
from ectype.profiling.structural import BOOL_FIXED_LABELS, _bool_labels

N = 1000
SPELLINGS = ("No", "no ", " NO", "NO")


def _frame(true: str, false: str, k: int, n: int = N) -> pl.DataFrame:
    """``n - k`` rows of ``true`` and ``k`` rows of ``false``, spread over the table."""
    pos = set(np.random.default_rng(5).permutation(n)[:k].tolist())
    return pl.DataFrame({"flag": [false if i in pos else true for i in range(n)],
                         "x": np.random.default_rng(3).normal(0, 1, n)})


def _labels(fp) -> tuple[str, str] | None:
    return fp.manifest.columns[0].bool_labels


@pytest.mark.parametrize(("policy", "k", "false"),
                         [(p, k, f) for p in POLICIES for k in ks(p) for f in SPELLINGS])
def test_a_spelling_of_fewer_than_m_rows_is_not_stored(policy, k, false):
    """``k`` rows of a false label in a spelling of their own store and generate what ``k``
    rows of its canonical spelling do."""
    canonical = false.strip().lower()
    fc = assert_plant_is_control(policy, _frame("Yes", false, k), _frame("Yes", canonical, k))
    assert _labels(fc) in (None, (canonical, "Yes"))


def _three(k: int, stray: str) -> pl.DataFrame:
    """500 rows of "Yes", ``500 - k`` of "No" and ``k`` of ``stray``."""
    f = _frame("Yes", "No", N // 2)
    pos = [i for i, v in enumerate(f["flag"].to_list()) if v == "No"][:k]
    vals = f["flag"].to_list()
    for i in pos:
        vals[i] = stray
    return f.with_columns(pl.Series("flag", vals))


def _three_true(k: int, stray: str) -> pl.DataFrame:
    """As ``_three``, the ``k`` stray rows taken from "Yes"."""
    f = _frame("Yes", "No", N // 2)
    vals = f["flag"].to_list()
    for i in [i for i, v in enumerate(vals) if v == "Yes"][:k]:
        vals[i] = stray
    return f.with_columns(pl.Series("flag", vals))


@pytest.mark.parametrize(("policy", "k", "stray"),
                         [(p, k, s) for p in POLICIES for k in ks(p)
                          for s in ("NO", "no ", "n", " false", "0")])
def test_a_stray_spelling_with_a_meaning_is_read_as_its_level(policy, k, stray):
    """``k`` rows of a third spelling whose token means false in the engine's own boolean
    table, beside "Yes" and "No" (each of many rows), store and generate what ``k`` more rows
    of "No" do: the spelling is read by its meaning before any reader sees it, and nothing of
    it is stored (the release review's decision, 0.3.2: ``structural._bool_spellings``)."""
    fc = assert_plant_is_control(policy, _three(k, stray), _three(k, "No"))
    assert _labels(fc) == ("No", "Yes")


@pytest.mark.parametrize(("policy", "k", "stray"),
                         [(p, k, s) for p in POLICIES for k in ks(p) for s in ("YES", "y")])
def test_a_stray_spelling_meaning_true_is_read_as_its_level(policy, k, stray):
    fc = assert_plant_is_control(policy, _three_true(k, stray), _three_true(k, "Yes"))
    assert _labels(fc) == ("No", "Yes")


@pytest.mark.parametrize(("policy", "k", "stray"),
                         [(p, k, s) for p in POLICIES for k in ks(p)
                          for s in ("AAA", "zzz", "MAYBE", " ")])
def test_a_stray_without_a_meaning_stores_what_maybe_does(policy, k, stray):
    """``k`` rows of a third value without a boolean meaning are none for the boolean
    (ADR-0031), whatever their spelling and wherever it sorts: they store and generate what
    ``k`` rows of "maybe" do (``validation.metrics.univariate.numeric_values`` codes the two
    decided labels only; the release review's decision, 0.3.2)."""
    fc = assert_plant_is_control(policy, _three(k, stray), _three(k, "maybe"))
    assert _labels(fc) == ("No", "Yes")


def _int_flag(k: int, stray: int) -> pl.DataFrame:
    """A 0/1 coded flag of 1,000 rows, ``k`` of its zeros replaced by ``stray``."""
    v = (np.arange(N) % 2).astype(np.int64)
    v[np.where(v == 0)[0][:k]] = stray
    return pl.DataFrame({"flag": v, "x": np.random.default_rng(3).normal(0, 1, N)})


@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICIES for k in ks(p)])
def test_a_stray_code_beside_a_0_1_flag_is_none_wherever_it_sorts(policy, k):
    """The same for a 0/1 coded flag: ``k`` rows coded -1 store and generate what ``k`` rows
    coded 2 do (``numeric_values`` codes 0 and 1 only)."""
    fc = assert_plant_is_control(policy, _int_flag(k, -1), _int_flag(k, 2))
    assert fc.manifest.columns[0].logical_type.value == "boolean"


@pytest.mark.parametrize("stray", ("NO", "AAA"))
def test_research_reads_a_stray_as_released(stray):
    """Under ``research`` a third value is a level of its own (no boolean): unchanged."""
    fp = fit("research", _three(1, stray))
    assert fp.manifest.columns[0].logical_type.value != "boolean"


def _texts(obj, out: set[str]) -> set[str]:
    """Every text a stored part holds (strings, list elements, array elements, the sealed
    targets decoded)."""
    if isinstance(obj, (bytes, bytearray)):
        try:
            obj = json.loads(obj.decode("utf-8"))
        except ValueError:
            return out
    if isinstance(obj, str):
        out.add(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _texts(k, out)
            _texts(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _texts(v, out)
    return out


@pytest.mark.parametrize(("policy", "k", "stray"),
                         [(p, k, s) for p in POLICIES for k in ks(p)
                          for s in ("no ", "NO", "n", "AAA")])
def test_a_stray_beside_two_labels_of_m_rows_stores_no_spelling_and_keeps_the_decision(
        policy, k, stray):
    """What the rule needs of ``k`` stray rows beside "Yes" and "No" (each of many rows),
    whatever their spelling (the release review's decision, 0.3.2, item 2): the column is the same
    boolean with the same labels as beside ``k`` rows of "maybe" (every stored column field
    equal), no stored text is the stray's spelling, and only the two labels are generated.
    (The files as a whole: the tests above, against "No" or "maybe" by the stray's meaning.)"""
    fp, fc = fit(policy, _three(k, stray)), fit(policy, _three(k, "maybe"))
    c = fp.manifest.columns[0]
    assert c.logical_type.value == "boolean" and c.bool_labels == ("No", "Yes")
    cols = [d for d in differences(fp, fc, limit=1000) if d.startswith("manifest/columns")]
    assert not cols, cols
    # a text the control stores too ("n" is a key of the stored parts) is not the stray's
    assert stray not in _texts(content(fp), set()) - _texts(content(fc), set())
    assert set(generated(fp)["flag"].drop_nulls().unique().to_list()) <= {"No", "Yes"}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("false", SPELLINGS)
def test_a_table_where_neither_level_holds_m_rows_stores_no_spelling_of_its_rows(policy,
                                                                                 false):
    """``2 m - 2`` rows, ``m - 1`` of each level: the boolean stands as at ``c64073c``; no
    form of either label is written by ``m`` rows, so both are the engine's own labels (the
    plant equals the control of other spellings), stored and generated."""
    m = minimum(policy)
    canonical = false.strip().lower()
    fc = assert_plant_is_control(policy, _frame(" YES", false, m - 1, 2 * m - 2),
                                 _frame("yes", canonical, m - 1, 2 * m - 2))
    assert _labels(fc) == BOOL_FIXED_LABELS
    from below_minimum import generated

    assert set(generated(fc)["flag"].drop_nulls().unique().to_list()) <= set(BOOL_FIXED_LABELS)
    labels = [a for r, a in fc.arrays.as_dict().items() if "flaglabels" in r]
    assert labels and all(set(a.tolist()) <= set(BOOL_FIXED_LABELS) for a in labels)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("false", SPELLINGS)
def test_2m_rows_of_a_spelling_keep_it(policy, false):
    """At least ``m`` rows (here ``2 m``) that write a label keep their spelling."""
    fp = fit(policy, _frame("Yes", false, 2 * minimum(policy)))
    assert _labels(fp) == (false, "Yes")


@pytest.mark.parametrize("policy", POLICIES)
def test_both_sides_of_m_rows_keep_their_spelling(policy):
    fp = fit(policy, _frame(" TRUE", "False", N // 2))
    assert _labels(fp) == ("False", " TRUE")


@pytest.mark.parametrize("false", SPELLINGS)
def test_research_stores_the_source_spelling_as_before(false):
    assert _labels(fit("research", _frame("Yes", false, 1))) == (false, "Yes")
    assert _labels(fit("research", _frame(" YES", false, 9, 18))) == (false, " YES")


# ----------------- the three tiers on _bool_labels itself


@pytest.mark.parametrize("policy", POLICIES)
def test_the_three_tiers_of_a_label(policy):
    """Tier (ii), a token written by ``m`` rows in no single spelling of ``m`` rows, is not
    reachable end to end today: a column whose token is split over several spellings has more
    than two values, and ``structural._profile_column`` makes it a boolean only from two
    spellings of at least ``m`` rows each (tier i); a column of exactly two values has one
    spelling per token. Whoever makes a split token a boolean meets this test."""
    m, pol = minimum(policy), resolve_policy(policy)
    # (i) each spelling of m rows: as written
    assert _bool_labels(["No ", " YES"], pol, {"No ": m, " YES": m}) == ("No ", " YES")
    # (ii) no spelling of m rows, the token of m rows
    split = {" YES": m - 1, "yes": 1, "Yes ": 1, "NO": m - 1, "no": 1}
    assert _bool_labels(["NO", " YES"], pol, split) == ("no", "yes")
    # (iii) not even the token of m rows: the engine's own labels
    assert _bool_labels(["NO", " YES"], pol, {" YES": m - 1, "NO": m - 1}) == BOOL_FIXED_LABELS
    # one label of each tier
    mixed = {"Yes": m, "nO": m - 1, "no": 1}
    assert _bool_labels(["nO", "Yes"], pol, mixed) == ("no", "Yes")
    assert _bool_labels(["nO", "Yes"], pol, {"Yes": m, "nO": 1}) == ("False", "Yes")


@pytest.mark.parametrize("policy", ("research", *POLICIES))
@pytest.mark.parametrize("order", ["true_first", "false_first"])
@pytest.mark.parametrize("more", ["true", "false"])
def test_the_true_label_is_decided_by_its_token(policy, order, more):
    """Neither the order of appearance nor the counts decide which value is the true label."""
    m, pol = minimum(policy), resolve_policy(policy)
    big, small = 3 * m, 2 * m
    counts = {"Y": big if more == "true" else small, "N": small if more == "true" else big}
    vals = ["Y", "N"] if order == "true_first" else ["N", "Y"]
    assert _bool_labels(vals, pol, counts) == ("N", "Y")
    few = {"Y": max(1, m - 1), "N": max(1, m - 1)}
    want = ("N", "Y") if m == 1 else BOOL_FIXED_LABELS
    assert _bool_labels(vals, pol, few) == want


@pytest.mark.parametrize("order", ["true_first", "false_first"])
def test_a_tiny_table_in_either_order(order):
    """End to end, the first row true or false: the same labels."""
    m = minimum("standard")
    vals = [" YES", "No"] * (m - 1) if order == "true_first" else ["No", " YES"] * (m - 1)
    df = pl.DataFrame({"flag": vals, "x": np.random.default_rng(3).normal(0, 1, len(vals))})
    assert _labels(fit("standard", df)) == BOOL_FIXED_LABELS
