"""The support audit (ADR-0029, section 10) finds the planted records under row counting and
nothing below the minimum under unit counting."""

from __future__ import annotations

import warnings
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from unit_tables import PLANT_CELL, PLANT_LABEL, PLANT_VALUE, planted_table

import ectype
from ectype.fingerprint.schema import ENTITY_LEVEL
from ectype.privacy import audit_support

SMALL = {"n_units": 25, "max_rows": 60}


@cache
def _audit(size: str, unit: str) -> Any:
    df = planted_table(0, plant_units=1, **({} if size == "large" else SMALL))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if unit == "rows":                       # (standard counts rows)
            fp = ectype.Profiler().fit(df)
            return audit_support(fp, df, "customer_id")
        fp = ectype.Profiler(policy=ENTITY_LEVEL, privacy_unit=unit).fit(df, keep_fit_state=True)
    # (the size rule: the rows the fit kept are the rows audited)
    return audit_support(fp, df, "customer_id", fit_state={"kept_rows": fp.fit_state.get(
        "kept_rows")})


def _exact_audit(size: str) -> Any:
    df = planted_table(0, plant_units=1, **({} if size == "large" else SMALL))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(policy=ENTITY_LEVEL, privacy_unit="customer_id").fit(
            df, keep_fit_state=True)
    return audit_support(fp, df, "customer_id", fit_state=fp.fit_state)


def _where(audit: Any, kind: str) -> list[str]:
    return [f["where"] for f in audit.findings if f["kind"] == kind]


def test_row_counting_plants_are_found() -> None:
    a = _audit("large", "rows")
    assert any(w.endswith(f"segment={PLANT_LABEL}") for w in _where(a, "labels"))
    assert any(w == f"qty={PLANT_VALUE}" for w in _where(a, "discrete_values"))
    assert any(f"({PLANT_CELL[0]}, {PLANT_CELL[1]})" in w or
               f"({PLANT_CELL[1]}, {PLANT_CELL[0]})" in w for w in _where(a, "target_cells"))
    for kind in ("tree_leaves", "leaf_cells", "leaf_rests", "quantile_intervals"):
        assert a.below.get(kind, 0) > 0, kind


def test_row_counting_extreme_run_is_found_on_the_small_table() -> None:
    a = _audit("small", "rows")
    assert any("amount" in w for w in _where(a, "clip_bounds"))


@pytest.mark.parametrize("size", ["large", "small"])
def test_unit_counting_leaves_nothing_below(size: str) -> None:
    a = _audit(size, "customer_id")
    # (the leaves of this audit are routed through the stored encoder, which draws a kept cell
    # for each row of a cell the fit withheld (ADR-0031), so a leaf at the minimum can count a
    # unit less; on the small table they are counted on the fit's own rows instead)
    exact = _exact_audit(size)
    leaf = {"tree_leaves", "leaf_cells", "leaf_rests"} if size == "small" else set()
    assert not [f for f in a.findings if f["kind"] not in leaf], a.findings[:10]
    assert exact.n_below == 0, exact.findings[:10]
    assert "chain leaves" not in a.not_audited, a.not_audited        # (they were routed)
    for kind in ("labels", "discrete_values", "quantile_intervals", "clip_bounds",
                 "tree_leaves", "leaf_cells"):
        assert a.checked.get(kind, 0) > 0, kind


def test_count_like_numbers_are_not_called_safe() -> None:
    a = _audit("large", "customer_id")
    assert all(k in a.summary() for k in a.checked)
    # (no null in these tables: the count-like entry appears only when there are rates)
    df = planted_table(0, plant_units=1, unit_kind="int_nulls")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(policy=ENTITY_LEVEL, privacy_unit="customer_id").fit(df)
    assert "count-like numbers" in audit_support(fp, df, "customer_id").not_audited


def test_the_audit_shares_no_code_with_the_layer() -> None:
    import ast

    src = Path(ectype.__file__).parent / "privacy" / "audit.py"
    for node in ast.walk(ast.parse(src.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "ectype.fingerprint.support"
            assert not (node.module == "ectype.fingerprint"
                        and any(a.name == "support" for a in node.names))
        if isinstance(node, ast.Import):
            assert all(a.name != "ectype.fingerprint.support" for a in node.names)


@pytest.mark.parametrize("size", ["large", "small"])
def test_the_exact_leaf_audit_finds_no_leaf_below_the_row_minimum_of_a_row_fit(size: str) -> None:
    """The check that the leaf audit is exact: a row-counted fit, audited by rows on the rows
    and cells its trees were fitted on, has no leaf and no stored leaf cell below the minimum
    (by construction). Its rests of 5 to 9 rows are the row rule's (ADR-0031)."""
    df = planted_table(0, plant_units=1, **({} if size == "large" else SMALL))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler().fit(df, keep_fit_state=True)
    a = audit_support(fp, df, "rows", fit_state=fp.fit_state)
    assert a.checked.get("tree_leaves", 0) > 0
    assert a.below.get("tree_leaves", 0) == 0 and a.below.get("leaf_cells", 0) == 0, a.findings[:5]


@pytest.mark.parametrize("size", ["large", "small"])
def test_the_exact_leaf_audit_of_a_unit_fit(size: str) -> None:
    df = planted_table(0, plant_units=1, **({} if size == "large" else SMALL))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(policy=ENTITY_LEVEL, privacy_unit="customer_id").fit(
            df, keep_fit_state=True)
        plain = ectype.Profiler(policy=ENTITY_LEVEL, privacy_unit="customer_id").fit(df)
    assert fp.content_hash() == plain.content_hash()          # nothing stored changes
    a = audit_support(fp, df, "customer_id", fit_state=fp.fit_state)
    assert a.checked.get("tree_leaves", 0) > 0
    for kind in ("tree_leaves", "leaf_cells", "leaf_rests"):
        assert a.below.get(kind, 0) == 0, (kind, a.findings[:5])
