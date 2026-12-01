"""Tests for profiling/constraints.py (M16: constraint inference as confirmable suggestions)."""

from __future__ import annotations

import json
import time

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.expressions import Literal, check, evaluate, parse
from ectype.fingerprint.schema import (
    DatasetInfo,
    Manifest,
    TargetSet,
    TargetsSection,
)
from ectype.profiling.constraints import (
    MAX_SUGGESTIONS,
    suggest_constraints,
)
from ectype.profiling.structural import profile_structure


def planted(n: int, seed: int) -> pl.DataFrame:
    """12 columns with planted rules: start <= end, total = qty * price, closed_date present
    only when status == 'closed', city -> region; plus independent noise columns."""
    r = np.random.default_rng(seed)
    start = np.datetime64("2020-01-01") + r.integers(0, 1500, n).astype("timedelta64[D]")
    end = start + r.integers(0, 60, n).astype("timedelta64[D]")
    qty = r.integers(1, 51, n)
    price = np.round(r.uniform(1.37, 99.61, n), 2)
    total = np.round(qty * price, 2)
    status = r.choice(["open", "closed", "pending"], n)
    closed = np.where(status == "closed", end, np.datetime64("NaT", "D"))
    city = r.integers(0, 30, n)
    return pl.DataFrame({
        "start": start, "end": end, "qty": qty, "price": price, "total": total,
        "status": status, "closed_date": pl.Series(closed).cast(pl.Date),
        "city": [f"city{c}" for c in city], "region": [f"r{c % 5}" for c in city],
        "n1": r.normal(0, 1, n), "n2": r.normal(3, 2, n), "n3": r.normal(-1, 5, n),
    })


def independent(n: int, seed: int) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    d: dict[str, object] = {
        f"x{i}": r.normal(r.uniform(-2, 2), r.uniform(0.5, 3), n) for i in range(5)
    }
    d["k1"] = r.integers(-20, 20, n)
    d["c1"] = r.choice(list("abcde"), n)
    d["c2"] = r.choice(list("pqrstuvw"), n)
    d["c3"] = r.choice([f"z{i}" for i in range(40)], n)
    d["m1"] = np.where(r.random(n) < 0.3, np.nan, r.normal(0, 1, n))
    d["m2"] = np.where(r.random(n) < 0.2, np.nan, r.normal(0, 1, n))
    return pl.DataFrame(d).with_columns(pl.col("m1").fill_nan(None), pl.col("m2").fill_nan(None))


@pytest.fixture(scope="module")
def planted_result():
    df = planted(20_000, 0)
    cols = profile_structure(df, policy="standard")
    t0 = time.perf_counter()
    sugg = suggest_constraints(df, cols, "standard", seed=0)
    elapsed = time.perf_counter() - t0
    return df, cols, sugg, elapsed


def _by_expr(sugg):
    return {s.expression: s for s in sugg}


def test_planted_rules_recovered_with_high_confidence(planted_result):
    _, _, sugg, _ = planted_result
    by = _by_expr(sugg)
    for expr in ("start <= end", "abs(total - qty * price) <= 0.01",
                 "is_not_null(closed_date) implies status == 'closed'",
                 "status == 'closed' implies is_not_null(closed_date)"):
        assert expr in by, (expr, sorted(by))
        s = by[expr]
        assert s.confidence_label == "high" and s.confidence >= 0.99
        assert s.violations == 0 and s.support > 0
    assert by["start <= end"].family == "ordering"
    assert by["abs(total - qty * price) <= 0.01"].family == "identity"
    fds = [s for s in sugg if s.family == "fd"]
    assert any(s.evidence["description"].startswith("city -> region")
               and s.confidence_label == "high" for s in fds)


def test_no_unplanted_relations_between_noise_columns(planted_result):
    df, _, sugg, _ = planted_result
    noise = {"n1", "n2", "n3"}
    for s in sugg:
        refs = {c for c in noise if c in s.expression}
        # a noise column (a standard normal) below a positive one (price from 1.38) on all but
        # a few of 20,000 rows: fewer than the minimum, so the ordering holds as the rule reads
        # it (ADR-0031), and its text says "all but fewer than 10"
        parts = s.expression.split(" ")
        if refs and s.family == "ordering" and len(parts) == 3 and parts[1] in ("<", "<="):
            a, b = df[parts[0]], df[parts[2]]
            broken = int(((a >= b) if parts[1] == "<" else (a > b)).sum())
            assert broken < 10, (s.expression, broken)
            assert "all but fewer than 10" in s.evidence["description"]
            continue
        assert not refs, s.expression


def test_multiplicity_recorded_and_sorted(planted_result):
    _, _, sugg, _ = planted_result
    assert 0 < len(sugg) <= MAX_SUGGESTIONS
    m = {s.candidates_screened for s in sugg}
    assert len(m) == 1 and m.pop() > 100
    confs = [s.confidence for s in sugg]
    assert confs == sorted(confs, reverse=True)
    assert len({s.id for s in sugg}) == len(sugg)
    for s in sugg:
        assert s.id.startswith("c_")
        assert s.evidence["correction"] == "bonferroni"
        assert "log10_p_adjusted" in s.evidence


def test_every_expression_type_checks_and_holds(planted_result):
    df, cols, sugg, _ = planted_result
    schema = {c.name: c for c in cols}
    for s in sugg:
        check(s.expression, schema)
        if s.violations == 0:
            # stored violations are a stored count (ADR-0031): none means fewer than the
            # policy minimum
            res = evaluate(s.expression, df)
            assert int((res == False).sum()) < 10, s.expression  # noqa: E712


def test_fd_and_unique_store_no_mapping(planted_result):
    _, _, sugg, _ = planted_result
    fd = next(s for s in sugg if s.family == "fd")
    assert fd.expression == "true" and fd.evidence["expressible"] is False
    assert fd.evidence["mapping_size"] == 30
    blob = json.dumps(fd.evidence)
    assert "city1" not in blob and "r1" not in blob


def test_no_exact_extremes_leaked(planted_result):
    df, _, sugg, _ = planted_result
    extremes = set()
    for name in ("qty", "price", "total", "n1", "n2", "n3"):
        s = df.get_column(name)
        extremes.update({float(s.min()), float(s.max())})
    allowed = {0.0, 1.0, 100.0}
    for s in sugg:
        lits = _numeric_literals(parse(s.expression))
        if s.family == "bound":
            assert lits and lits <= allowed, s.expression
        assert not ((lits - allowed) & extremes), s.expression
        blob = json.dumps(s.evidence)
        for x in extremes - allowed:
            assert repr(x) not in blob


def _numeric_literals(node) -> set[float]:
    out: set[float] = set()
    if isinstance(node, Literal):
        if node.kind in ("int", "float"):
            out.add(float(node.value))
        return out
    for attr in ("left", "right", "operand"):
        child = getattr(node, attr, None)
        if child is not None:
            out |= _numeric_literals(child)
    for child in getattr(node, "args", ()) or ():
        out |= _numeric_literals(child)
    return out


def test_deterministic(planted_result):
    df, cols, sugg, _ = planted_result
    again = suggest_constraints(df, cols, "standard", seed=0)
    assert [s.model_dump() for s in again] == [s.model_dump() for s in sugg]


def test_runtime_20k_by_12(planted_result):
    df, _, _, elapsed = planted_result
    assert df.shape == (20_000, 12)
    assert elapsed < 15.0


@pytest.mark.parametrize("seed", range(6))
def test_independent_columns_no_high_confidence(seed):
    df = independent(2000, seed)
    cols = profile_structure(df, policy="standard")
    sugg = suggest_constraints(df, cols, "standard", seed=seed)
    assert not [s for s in sugg if s.confidence_label == "high"]
    assert len([s for s in sugg if s.confidence_label == "medium"]) <= 1


def test_trivially_disjoint_ordering_is_not_confident():
    r = np.random.default_rng(3)
    n = 5000
    df = pl.DataFrame({"a": r.normal(-50, 1, n), "b": r.normal(50, 1, n)})
    cols = profile_structure(df, policy="standard")
    sugg = suggest_constraints(df, cols, "standard")
    assert not [s for s in sugg if s.family == "ordering"]


def test_soft_suggestion_records_violations():
    r = np.random.default_rng(5)
    n = 20_000
    a = r.normal(0, 10, n)
    b = a + r.exponential(1.0, n)
    b[:10] = a[:10] - 1.0               # 0.05 % violations
    df = pl.DataFrame({"a": a, "b": b})
    cols = profile_structure(df, policy="standard")
    sugg = suggest_constraints(df, cols, "standard")
    by = _by_expr(sugg)
    s = by.get("a <= b") or by["a < b"]     # continuous: no ties, so the strict form holds
    assert s.violations == 10 and s.evidence["soft"] is True
    assert s.confidence_label == "medium"


def test_max_candidates_limits_screening(planted_result):
    """Beyond the budget only orderings and identities are still looked at (all at once, on
    a row sample), and every candidate that look considered counts in the multiplicity."""
    df, cols, full, _ = planted_result
    sugg = suggest_constraints(df, cols, "standard", max_candidates=40)
    fams = {s.family for s in sugg}
    assert fams <= {"bound", "ordering", "identity"}       # nullability etc. not reached
    by = _by_expr(sugg)
    assert "start <= end" in by
    assert "abs(total - qty * price) <= 0.01" in by
    m = sugg[0].candidates_screened
    assert all(s.candidates_screened == m for s in sugg)
    assert 40 < m <= max(s.candidates_screened for s in full)


def test_beyond_budget_finds_what_a_wide_table_hides():
    """A wide table: the ordering and the sum sit in the last columns, after hundreds of
    pairs of unrelated ones. The budget alone never reaches them."""
    r = np.random.default_rng(3)
    n = 3000
    d: dict[str, object] = {f"u{i:02d}": r.normal(0, 1, n).round(3) for i in range(60)}
    a = r.integers(0, 500, n)
    b = r.integers(0, 500, n)
    d["part_a"], d["part_b"], d["whole"] = a, b, a + b
    lo = r.gamma(2.0, 10.0, n).round(1)
    d["low"], d["high"] = lo, (lo + r.gamma(1.0, 5.0, n)).round(1)
    df = pl.DataFrame(d)
    cols = profile_structure(df, policy="standard")
    sugg = suggest_constraints(df, cols, "standard", limit=None)
    exprs = {s.expression for s in sugg}
    assert "low <= high" in exprs or "low < high" in exprs
    assert any("whole" in e and "part_a" in e and "part_b" in e for e in exprs)
    # the budget was spent: without the look neither is found
    import ectype.profiling.constraints as C
    orig = C._beyond_budget
    try:
        C._beyond_budget = lambda *a, **k: ([], 0, 0)    # type: ignore[assignment]
        none = {s.expression for s in suggest_constraints(df, cols, "standard", limit=None)}
    finally:
        C._beyond_budget = orig
    assert not any("whole" in e for e in none)
    assert "low <= high" not in none and "low < high" not in none


def test_limit_keeps_the_strongest(planted_result):
    df, cols, full, _ = planted_result
    every = suggest_constraints(df, cols, "standard", seed=0, limit=None)
    assert [s.id for s in every[:len(full)]] == [s.id for s in full]
    assert len(every) >= len(full)


def test_confirm_constraint_on_output(planted_result):
    df, cols, sugg, _ = planted_result
    m = Manifest(
        dataset=DatasetInfo(name="t", source_records=df.height, source_columns=df.width),
        columns=cols,
        disclosure_policy=profile_policy(),
        targets=TargetsSection(seal_hash="0" * 64),
    )
    m.constraints.suggested = list(sugg)
    fp = Fingerprint.build(m, ArrayStore(), TargetSet(kind="calibration"),
                           TargetSet(kind="sealed"))
    target = _by_expr(sugg)["start <= end"]
    fp2 = fp.confirm_constraint(target.id)
    confirmed = fp2.manifest.constraints.confirmed
    assert [c.id for c in confirmed] == [target.id]
    assert confirmed[0].expression == "start <= end"
    assert confirmed[0].source == "confirmed_suggestion"
    assert target.id not in {s.id for s in fp2.manifest.constraints.suggested}
    assert target.id in {s.id for s in fp.manifest.constraints.suggested}   # original untouched
    Manifest.model_validate_json(fp2.manifest.model_dump_json())


def profile_policy():
    from ectype.fingerprint.disclosure import resolve_policy

    return resolve_policy("standard")


@pytest.mark.parametrize("policy,broken,kept", [
    ("standard", 9, True), ("strict", 19, True), ("standard", 12, False),
    ("research", 5, False), ("research", 4, True)])
def test_beyond_budget_look_lets_fewer_than_the_minimum_break_an_ordering(policy, broken, kept):
    """The vectorised look beyond the budget (ADR-0031, third form): fewer rows than the
    minimum that break an ordering are none, so they do not rule the pair out before the full
    check; from the minimum on, the look's soft allowance applies as before (research: as
    before at every count)."""
    import ectype.profiling.constraints as C
    from ectype.fingerprint.disclosure import resolve_policy

    r = np.random.default_rng(5)
    n = 2000                                      # the look's sample is every row
    lo = r.gamma(2.0, 10.0, n).round(1)
    hi = (lo + r.gamma(1.0, 5.0, n) + 0.1).round(1)
    hi[:broken] = lo[:broken] - 1.0
    df = pl.DataFrame({"low": lo, "high": hi})
    pol = resolve_policy(policy)
    ctx = C._prepare(df, profile_structure(df, policy=pol), pol, 0)
    assert (C._orderings_that_may_hold(ctx, [("low", "high")], 0) == [("low", "high")]) is kept
