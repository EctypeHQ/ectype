"""Columns that move together almost exactly are stated once, as a group (adapter), and a
column that holds one value is stated as that value (adapter and renderer)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ectype.reporting import findings
from ectype.reporting.adapter import GROUP_FLOOR, MAX_PAIRS, NEAR_IDENTICAL, view_from_parts
from ectype.reporting.render import render


def _manifest(names: list[str]) -> dict[str, Any]:
    return {"fingerprint_version": "0.4.0",
            "dataset": {"name": "t", "source_records": 100, "source_columns": len(names)},
            "columns": [{"name": n, "logical_type": "continuous", "role": "feature",
                         "physical_dtype": "Float64"} for n in names],
            "model": {}}


def _view(names: list[str], pairs: list[tuple[str, str, str, float]]):
    assoc = {"columns": names,
             "pairs": [{"columns": [a, b], "measure": m, "strength": s}
                       for a, b, m, s in sorted(pairs, key=lambda p: -p[3])],
             "diagnostics": {"n_pairs": len(pairs)}}
    return view_from_parts(_manifest(names), {}, diagnostics={"associations": assoc})


def test_near_identical_columns_form_one_group_and_their_pairs_are_left_out():
    v = _view(list("abcdx"), [
        ("a", "b", "spearman", 0.995), ("b", "c", "spearman", 0.99), ("a", "c", "spearman", 0.97),
        ("a", "x", "spearman", 0.60), ("b", "x", "spearman", 0.55), ("c", "x", "spearman", 0.50),
        ("d", "x", "spearman", 0.30)])
    r = v.relationships
    assert [g.columns for g in r.groups] == [["a", "b", "c"]]
    assert r.groups[0].weakest == 0.97 and r.groups[0].measure == "spearman"
    # the three pairs inside the group are not stated; of the three pairs between the group
    # and x only the strongest is, and it says it stands for the group
    assert [(p.a, p.b) for p in r.pairs] == [("a", "x"), ("d", "x")]
    assert r.pairs[0].a_group == 0 and r.pairs[0].b_group is None and r.pairs[0].collapsed == 2
    page = render(v)
    assert "Columns that move as one" in page and "(like 2 other columns)" in page
    notes = [a for a in findings.alerts(v) if a.kind == "near_duplicate"]
    assert len(notes) == 1 and notes[0].columns == ["a", "b", "c"]
    assert "of at least 0.97 between any two" in notes[0].message


def test_a_chain_of_strong_pairs_does_not_tie_unrelated_columns():
    assert GROUP_FLOOR < NEAR_IDENTICAL
    v = _view(list("abc"), [("a", "b", "spearman", 0.99), ("b", "c", "spearman", 0.99),
                            ("a", "c", "spearman", 0.40)])
    groups = [g.columns for g in v.relationships.groups]
    assert groups == [["a", "b"]]            # c stays out: it is far from a
    assert ("b", "c") in {(p.a, p.b) for p in v.relationships.pairs}


def test_a_one_sided_measure_never_forms_a_group():
    v = _view(list("ab"), [("a", "b", "correlation_ratio", 1.0)])
    assert v.relationships.groups == []
    assert [(p.a, p.b) for p in v.relationships.pairs] == [("a", "b")]
    assert not [a for a in findings.alerts(v) if a.kind == "near_duplicate"]


def test_a_wide_block_of_identical_columns_cannot_crowd_out_the_other_pairs():
    block = [f"t{i}" for i in range(30)]
    pairs = [(a, b, "spearman", 0.999) for i, a in enumerate(block) for b in block[i + 1:]]
    pairs += [("u", "v", "spearman", 0.7), ("t0", "u", "spearman", 0.4)]
    v = _view([*block, "u", "v"], pairs)
    r = v.relationships
    assert len(r.groups) == 1 and len(r.groups[0].columns) == 30
    assert {(p.a, p.b) for p in r.pairs} == {("u", "v"), ("t0", "u")}
    assert len(r.pairs) <= MAX_PAIRS
    page = render(v)
    assert "All 30 columns" in page and page.count("<li>") < 200


def test_a_column_that_holds_one_value_is_stated_as_that_value():
    m = _manifest(["when"])
    m["columns"][0].update(logical_type="datetime", datetime_unit="us")
    m["model"] = {"marginals": {"when": {
        "kind": "empirical", "params": {"lower_bound": 1.7071e15, "upper_bound": 1.7071e15,
                                        "lower_scale": 0.0, "upper_scale": 0.0},
        "arrays": {"levels": "arrays/l.npy", "quantiles": "arrays/q.npy"}}}}
    arrays = {"arrays/l.npy": np.linspace(0.005, 0.995, 101),
              "arrays/q.npy": np.full(101, 1.7071e15)}
    v = view_from_parts(m, arrays)
    h = v.columns[0].histogram
    assert h is not None and h.edges == [] and h.shares == []
    assert [(a.value, a.share) for a in h.atoms] == [(1.7071e15, 1.0)]
    page = render(v)
    assert "Every stored value is <b>5 Feb 2024" in page
