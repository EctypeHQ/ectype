"""Totals and their parts (ADR-0014): the pieces of ``ectype.profiling.sums``."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.compiler.plan import compile_plan
from ectype.errors import FingerprintError, ScenarioError
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.schema import ColumnSchema, Manifest, SumSpec
from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.profiling.structural import profile_structure
from ectype.profiling.sums import (
    MAX_SOLVES,
    SHARE_PREFIX,
    allocate,
    apply_sums,
    check_sums,
    computed_columns,
    order_sums,
    plan_sums,
    scaled_columns,
    share_schemas,
    sum_dependence,
    sum_form,
    sum_hold,
    sum_text,
    sums_forward,
)
from ectype.types import LogicalType
from ectype.validation.validator import sum_checks, validate

N = 3000


def _plan(df: pl.DataFrame, **kwargs) -> tuple[list[SumSpec], dict]:
    return plan_sums(df, profile_structure(df, policy="standard"), "standard", **kwargs)


def _texts(specs: list[SumSpec]) -> dict[str, str]:
    return {sum_text(s): s.mode for s in specs}


def _counts(r: np.random.Generator, total: np.ndarray, probs: list[float]) -> np.ndarray:
    return np.array([r.multinomial(t, probs) for t in total])


def _schemas(df: pl.DataFrame) -> dict[str, ColumnSchema]:
    return {c.name: c for c in profile_structure(df, policy="standard")}


# ---------------------------------------------------------------------------------------------
# allocation
# ---------------------------------------------------------------------------------------------


def test_allocate_gives_whole_units_that_add_up():
    r = np.random.default_rng(0)
    total = r.integers(0, 500, 2000).astype(float)
    w = r.dirichlet([0.3, 2.0, 1.0, 0.1, 5.0], 2000)
    w[r.random(w.shape) < 0.3] = 0.0
    w[:, 4] = np.maximum(w[:, 4], 1e-9)
    w /= w.sum(axis=1, keepdims=True)
    parts = allocate(total, w, 0)
    assert np.array_equal(parts.sum(axis=1), total)
    assert np.array_equal(parts, np.rint(parts)) and parts.min() >= 0
    assert np.all(parts[w == 0] == 0)                       # a share of zero gets nothing
    assert np.abs(parts - total[:, None] * w).max() < 1.0   # within one unit of the exact share


def test_allocate_decimals_negative_totals_and_missing_totals():
    total = np.array([10.01, -7.5, np.nan, 0.0])
    w = np.array([[0.5, 0.5], [0.2, 0.8], [0.5, 0.5], [1.0, 0.0]])
    parts = allocate(total, w, 2)
    assert np.allclose(parts[0].sum(), 10.01) and np.allclose(parts[1].sum(), -7.5)
    assert np.all(parts[1] <= 0) and np.isnan(parts[2]).all() and np.all(parts[3] == 0)
    assert np.allclose(parts[:2] * 100, np.rint(parts[:2] * 100))   # whole cents
    assert sorted(parts[0]) == [5.0, 5.01]


def test_allocate_is_stable_on_parts_that_already_add_up():
    r = np.random.default_rng(1)
    parts = r.integers(0, 40, (500, 6)).astype(float)
    total = parts.sum(axis=1)
    w = parts / np.maximum(total, 1)[:, None]
    assert np.array_equal(allocate(total, w, 0), parts)


# ---------------------------------------------------------------------------------------------
# declared sums
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, expected", [
    ("total == a + b + c", ("total", None, [(1, "a"), (1, "b"), (1, "c")])),
    ("a + b + c == total", ("total", None, [(1, "a"), (1, "b"), (1, "c")])),
    ("net == gross - tax - fee", ("net", None, [(1, "gross"), (-1, "tax"), (-1, "fee")])),
    ("abs(total - (a + b + c)) <= 0.01", ("total", None, [(1, "a"), (1, "b"), (1, "c")])),
    ("a + b == 100", (None, 100.0, [(1, "a"), (1, "b")])),
    ("abs(a + b + c - 1.0) <= 0.002", (None, 1.0, [(1, "a"), (1, "b"), (1, "c")])),
    ("c == a + b", None),                    # three columns: the identity transform of ADR-0005
    ("total == a + b + a", None),
    ("total == a * b + c", None),
    ("a - b == 100", None),
    ("total >= a + b + c", None),
])
def test_sum_form(text, expected):
    assert sum_form(text) == expected


# ---------------------------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------------------------


def _facility(seed: int = 0, n: int = N) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    total = r.integers(5, 300, n)
    sex = _counts(r, total, [0.62, 0.37, 0.01])
    payer = _counts(r, total, [0.55, 0.25, 0.15, 0.04, 0.01])
    return pl.DataFrame({
        "residents": total, "female": sex[:, 0], "male": sex[:, 1], "unknown_sex": sex[:, 2],
        **{f"payer_{i}": payer[:, i] for i in range(5)},
        "noise": r.integers(0, 50, n), "rate": np.round(r.lognormal(5, 0.3, n), 2)})


def test_partitions_of_one_total_are_found_as_compositions():
    specs, diag = _plan(_facility())
    assert _texts(specs) == {
        "residents = female + male + unknown_sex": "split",
        "residents = payer_0 + payer_1 + payer_2 + payer_3 + payer_4": "split"}
    for s in specs:
        assert s.decimals == 0 and s.rounding == "exact" and s.tolerance == 0.0
        assert s.latents == [f"{SHARE_PREFIX}{p}" for p in s.parts]
        assert len(s.fallback) == len(s.parts) and abs(sum(s.fallback) - 1) < 1e-3
    assert diag["searched"]["least_squares_problems"] < MAX_SOLVES
    assert not diag["not_enforced"]


def test_a_few_dirty_rows_are_tolerated_and_many_are_not():
    df = _facility()
    dirty = df.with_columns(pl.when(pl.int_range(pl.len()) < 10).then(pl.col("male") + 3)
                            .otherwise(pl.col("male")).alias("male"))
    specs, diag = _plan(dirty)
    assert "residents = female + male + unknown_sex" in _texts(specs)
    rec = next(r for r in diag["applied"] if r["sum"].startswith("residents = female"))
    assert 0 < rec["violation_rate"] < 0.005 and rec["tolerance"] == "stray"
    # 1.5 % of the rows, scattered over the table: isolated dirt (ADR-0015)
    spread = df.with_columns(pl.when(pl.int_range(pl.len()) % 67 == 0).then(pl.col("male") + 3)
                             .otherwise(pl.col("male")).alias("male"))
    specs, diag = _plan(spread)
    assert "residents = female + male + unknown_sex" in _texts(specs)
    rec = next(r for r in diag["applied"] if r["sum"].startswith("residents = female"))
    assert 0.005 < rec["violation_rate"] <= 0.02 and rec["tolerance"] == "isolated"
    # the same share as one block of rows is a rule of its own, and 5 % is no dirt
    block = df.with_columns(pl.when(pl.int_range(pl.len()) < N // 67).then(pl.col("male") + 3)
                            .otherwise(pl.col("male")).alias("male"))
    specs, diag = _plan(block)
    assert "residents = female + male + unknown_sex" not in _texts(specs)
    assert any("rows break it" in r["reason"] and "not isolated" in r["reason"]
               for r in diag["not_selected"])
    broken = df.with_columns(pl.when(pl.int_range(pl.len()) % 20 == 0).then(pl.col("male") + 3)
                             .otherwise(pl.col("male")).alias("male"))
    assert "residents = female + male + unknown_sex" not in _texts(_plan(broken)[0])


def test_a_rare_part_the_sample_cannot_show_is_still_a_part():
    r = np.random.default_rng(3)
    n = 40_000
    total = r.integers(10, 200, n)
    rare = np.where(r.random(n) < 0.0004, r.integers(1, 5, n), 0)       # ~16 rows
    a = r.binomial(total - rare, 0.4)
    df = pl.DataFrame({"total": total, "a": a, "b": total - rare - a, "rare": rare})
    specs, _ = _plan(df)
    assert set(specs[0].parts) == {"a", "b", "rare"} and specs[0].total == "total"


def test_nested_totals_split_in_turn_and_a_copy_follows_its_original():
    r = np.random.default_rng(1)
    total = r.integers(50, 2000, N)
    top = _counts(r, total, [0.5, 0.3, 0.2])
    sub = _counts(r, top[:, 0], [0.6, 0.3, 0.1])
    df = pl.DataFrame({"total": total, "young": top[:, 0], "mid": top[:, 1], "old": top[:, 2],
                       "y1": sub[:, 0], "y2": sub[:, 1], "y3": sub[:, 2],
                       "total_again": total})
    specs, _ = _plan(df)
    got = _texts(specs)
    assert got["young = y1 + y2 + y3"] == "split"
    assert len(got) == 3 and set(got.values()) == {"split"}
    assert ("total = total_again" in got) != ("total_again = total" in got)
    order = [sum_text(s) for s in specs]
    top_level = next(t for t in order if "young + " in t or "+ young" in t)
    assert order.index(top_level) < order.index("young = y1 + y2 + y3")


def test_the_second_margin_of_a_two_way_table_is_summed_from_the_cells():
    r = np.random.default_rng(2)
    total = r.integers(100, 5000, N)
    bands = _counts(r, total, [0.2, 0.5, 0.3])
    male = r.binomial(bands, 0.49)
    data = {"pop": total, "pop_m": male.sum(axis=1), "pop_f": (bands - male).sum(axis=1)}
    for j, band in enumerate(("young", "mid", "old")):
        data |= {f"{band}_t": bands[:, j], f"{band}_m": male[:, j],
                 f"{band}_f": bands[:, j] - male[:, j]}
    specs, diag = _plan(pl.DataFrame(data))
    splits = {s.total: set(s.parts) for s in specs if s.mode in ("split", "scale")}
    assert splits == {"pop": {"young_t", "mid_t", "old_t"},
                      **{f"{b}_t": {f"{b}_m", f"{b}_f"} for b in ("young", "mid", "old")}}
    sums ={s.total: set(s.parts) for s in specs if s.mode == "sum"}
    assert sums == {"pop_m": {"young_m", "mid_m", "old_m"}, "pop_f": {"young_f", "mid_f", "old_f"}}
    # pop = pop_m + pop_f follows from the six sums above: nothing is left unenforced
    assert not diag["not_enforced"]


def _statement(seed: int = 10) -> pl.DataFrame:
    # The seed is one where both sums sit clear of the distortion limit (target_ks_limit). On a
    # table at the limit the plan depends on the platform's linear algebra: the dependence
    # simulation takes a matrix root from an eigendecomposition, which differs between LAPACK
    # builds, and the same identity is then enforced through another column.
    r = np.random.default_rng(seed)
    size = r.lognormal(12, 1, N)
    cash = np.round(size * r.uniform(-0.05, 0.3, N))                 # overdrawn now and then
    receivable = np.round(size * r.uniform(0.2, 0.6, N))
    allowance = -np.round(receivable * r.uniform(0.05, 0.4, N))      # stored as a negative line
    inventory = np.where(r.random(N) < 0.4, 0, np.round(size * r.uniform(0, 0.1, N)))
    revenue = np.round(size * r.uniform(1.5, 2.5, N))
    expenses = np.round(revenue * r.uniform(0.7, 1.3, N))
    df = pl.DataFrame({
        "cash": cash, "receivable": receivable, "allowance": allowance,
        # the convention of many statements: a zero is an empty cell
        "inventory": pl.Series(np.where(inventory == 0, np.nan, inventory)).fill_nan(None),
        "current_assets": cash + receivable + allowance + inventory,
        "revenue": revenue, "expenses": expenses, "net_income": revenue - expenses,
        "beds": r.integers(10, 900, N)})
    return df.with_columns(pl.all().cast(pl.Int64))


def test_a_subtotal_of_lines_that_can_be_negative_is_summed_and_an_empty_cell_is_a_zero():
    df = _statement()
    specs, _ = _plan(df)
    spec = next(s for s in specs if s.total == "current_assets")
    assert (spec.mode, spec.total, spec.latents) == ("sum", "current_assets", [])
    assert set(spec.parts) == {"cash", "receivable", "allowance", "inventory"}
    assert spec.signs == [] and spec.zero_as_null == ["inventory"]
    schemas = _schemas(df)
    assert sum_hold(df, spec, schemas) == (N, N)
    # computed: the empty cells count as zeros
    out = apply_sums(df.drop("current_assets"), specs, schemas)
    assert out["current_assets"].equals(df["current_assets"])


def test_a_margin_is_computed_from_the_side_that_keeps_its_distribution():
    """``net_income = revenue - expenses``: the large column is the one that is added up (from
    the other large one and the margin), and the margin keeps its own model."""
    specs, diag = _plan(_statement())
    spec = next(s for s in specs if s.total != "current_assets")
    assert (spec.mode, spec.total, set(spec.parts)) == ("sum", "revenue",
                                                        {"expenses", "net_income"})
    assert not diag["not_enforced"]
    rec = next(r for r in diag["applied"] if r["sum"].startswith("revenue"))
    assert 0 < rec["target_ks"] < 0.05


def test_a_total_its_parts_cannot_rebuild_is_reported_not_computed():
    """A sum that holds on every row is not computed when the total, added up from parts that
    keep only their rank correlation, would not have its distribution: here the second part
    cancels the first on half of the rows."""
    r = np.random.default_rng(11)
    gain = np.round(r.lognormal(8, 1, N))
    offset = np.where(r.random(N) < 0.5, -gain, np.round(gain * r.uniform(0.5, 1.5, N)))
    assert sum_dependence(np.column_stack([gain, offset]), [1, 1], gain + offset)[
        "target_ks"] > 0.2
    steady = np.round(gain * r.uniform(0.2, 0.4, N))
    dep = sum_dependence(np.column_stack([gain, steady]), [1, 1], gain + steady)
    assert dep["target_ks"] < 0.03 < dep["limit"] < 0.06
    df = pl.DataFrame({"gain": gain, "offset": offset, "result": gain + offset,
                       "other": r.integers(0, 99, N)}).with_columns(pl.all().cast(pl.Int64))
    specs, diag = _plan(df)
    assert specs == []
    (rec,) = diag["not_enforced"]
    assert "would be distorted" in rec["reason"] and rec["target_ks"] > 0.1


def test_shares_that_add_up_to_a_constant_with_published_rounding():
    r = np.random.default_rng(5)
    w = r.dirichlet([4, 2, 1, 0.5], N)
    pct = np.round(100 * w, 1)
    frac = np.round(r.dirichlet([3, 2, 1], N), 3)
    df = pl.DataFrame({**{f"pct_{i}": pct[:, i] for i in range(4)},
                       **{f"frac_{i}": frac[:, i] for i in range(3)},
                       "score": np.round(r.uniform(0, 100, N), 1)})
    assert (np.abs(pct.sum(axis=1) - 100) > 0.05).mean() > 0.2        # they rarely add up exactly
    specs, _ = _plan(df)
    by_constant = {s.constant: s for s in specs}
    assert set(by_constant) == {100.0, 1.0} and all(s.total is None for s in specs)
    hundred = by_constant[100.0]
    assert sorted(hundred.parts) == [f"pct_{i}" for i in range(4)]
    assert hundred.rounding == "independent" and hundred.tolerance == pytest.approx(0.2)
    assert sorted(by_constant[1.0].parts) == ["frac_0", "frac_1", "frac_2"]
    n, ok = sum_hold(df, hundred, _schemas(df))
    assert n == N and ok == N


def test_whole_number_percentages_are_a_sum_within_their_rounding():
    r = np.random.default_rng(6)
    pct = np.rint(100 * r.dirichlet([4, 2, 1], N)).astype(int)
    df = pl.DataFrame({"p_a": pct[:, 0], "p_b": pct[:, 1], "p_c": pct[:, 2],
                       "age": r.integers(18, 90, N)})
    specs, _ = _plan(df)
    assert len(specs) == 1 and specs[0].constant == 100.0
    assert specs[0].rounding == "independent" and specs[0].tolerance == pytest.approx(1.5)


@pytest.mark.parametrize("case", ["correlated", "noisy", "mostly_zero", "few_values"])
def test_columns_that_only_look_like_a_sum_are_left_alone(case):
    r = np.random.default_rng(7)
    a, b = r.integers(0, 500, N), r.integers(0, 300, N)
    if case == "correlated":       # scales with the same size, adds up to nothing
        size = r.lognormal(5, 1, N)
        df = pl.DataFrame({"x": np.rint(size * 1.0), "y": np.rint(size * r.uniform(0.3, 0.5, N)),
                           "z": np.rint(size * r.uniform(0.4, 0.8, N)), "w": np.rint(size * 2.1)})
    elif case == "noisy":          # an estimate of the sum, off by a few percent on most rows
        df = pl.DataFrame({"a": a, "b": b,
                           "total": np.rint((a + b) * r.normal(1, 0.03, N)).astype(int)})
    elif case == "mostly_zero":    # all zero on almost every row: nothing to add up
        z = [np.where(r.random(N) < 0.004, r.integers(1, 4, N), 0) for _ in range(3)]
        df = pl.DataFrame({"u": z[0], "v": z[1], "t": z[0] + z[1], "other": a})
    else:                          # a "total" with a handful of values
        f = r.integers(0, 2, N)
        g = r.integers(0, 2, N)
        df = pl.DataFrame({"f": f, "g": g, "h": f + g, "other": a})
    specs, _ = _plan(df)
    assert specs == []


def test_two_overlapping_groupings_leave_one_sum_unenforced_and_say_so():
    r = np.random.default_rng(8)
    cells = _counts(r, r.integers(200, 5000, N), [0.2, 0.2, 0.3, 0.3])
    df = pl.DataFrame({"total": cells.sum(axis=1), "c1": cells[:, 0], "c2": cells[:, 1],
                       "c3": cells[:, 2], "c4": cells[:, 3],
                       "c12": cells[:, 0] + cells[:, 1], "c23": cells[:, 1] + cells[:, 2]})
    specs, diag = _plan(df)
    schemas = _schemas(df)
    assert all(sum_hold(df, s, schemas)[0] == N for s in specs)
    # every sum that is recorded can be computed next to the others (no column twice)
    made = computed_columns(specs)
    assert len(made) == len(set(made)) and order_sums(specs) == specs
    assert len(specs) >= 2


def test_modes_declared_sums_and_exclusions():
    df = _facility()
    cols = profile_structure(df, policy="standard")
    assert plan_sums(df, cols, "standard", mode="off") == (
        [], {"mode": "off", "applied": [], "not_enforced": [], "not_selected": [], "skipped": []})
    assert plan_sums(df, cols, "standard", mode="confirmed")[0] == []
    from ectype.profiler import _as_constraints
    declared = _as_constraints(["residents == female + male + unknown_sex",
                                "residents == payer_0 + noise + rate"])
    specs, diag = plan_sums(df, cols, "standard", declared, mode="confirmed")
    # a declared sum is adopted whatever the data say; it is the user's statement
    assert [(s.source, s.constraint, s.mode) for s in specs] == [
        ("confirmed", "user_1", "split"), ("confirmed", "user_2", "split")]
    assert not diag["skipped"] and "thresholds" not in diag      # nothing was searched
    specs, _ = plan_sums(df, cols, "standard", exclude=["male"])
    assert "residents = female + male + unknown_sex" not in _texts(specs)


def test_detection_is_deterministic_and_bounded_on_a_wide_table():
    r = np.random.default_rng(9)
    n = 2000
    data = {}
    for g in range(6):                       # 6 totals x 19 parts, and unrelated columns
        total = r.integers(100, 100_000, n)
        parts = _counts(r, total, list(r.dirichlet(np.ones(19))))
        data[f"t{g}"] = total
        data |= {f"t{g}_p{j}": parts[:, j] for j in range(19)}
    df = pl.DataFrame(data)
    assert df.width == 120
    specs, diag = _plan(df, seed=3)
    again, _ = _plan(df, seed=3)
    assert specs == again
    assert sorted(s.total for s in specs) == [f"t{g}" for g in range(6)]
    assert all(len(s.parts) == 19 for s in specs)
    assert diag["searched"] == {"columns": 120, "budget_exhausted": False,
                                "least_squares_problems": diag["searched"][
                                    "least_squares_problems"]}
    assert diag["searched"]["least_squares_problems"] <= MAX_SOLVES


# ---------------------------------------------------------------------------------------------
# specs
# ---------------------------------------------------------------------------------------------


def _col(name: str, lt: LogicalType = LogicalType.DISCRETE) -> ColumnSchema:
    return ColumnSchema(name=name, logical_type=lt, physical_dtype="Int64", integer_valued=True)


SCHEMAS = {n: _col(n) for n in ("t", "a", "b", "c", "u")} | {
    "label": _col("label", LogicalType.CATEGORICAL)}


def _split(total="t", parts=("a", "b", "c"), **kw) -> SumSpec:
    k = len(parts)
    latents = [f"{SHARE_PREFIX}{p}" for p in parts[:0 if k == 1 else (1 if k == 2 else k)]]
    return SumSpec(**{"total": total, "parts": list(parts), "mode": "split", "latents": latents,
                      "decimals": 0, **kw})


@pytest.mark.parametrize("spec, problem", [
    (_split(mode="product"), "unknown mode"),
    (_split(rounding="banker"), "unknown rounding"),
    (_split(total=None), "exactly one of total and constant"),
    (_split(constant=100.0), "exactly one of total and constant"),
    (_split(parts=("a", "a", "b")), "distinct columns"),
    (_split(parts=("a", "t")), "distinct columns"),
    (_split(parts=("a", "zzz", "b")), "unknown column 'zzz'"),
    (_split(parts=("a", "label", "b")), "not numeric"),
    (_split(latents=["__share__a"]), "share column(s), got 1"),
    (_split(latents=["a", "b", "c"]), "must be unique, start with"),
    (_split(signs=[1, -1, 1]), "cannot be subtracted"),
    (_split(signs=[1, 2, 1]), "signs must be 1 or -1"),
    (_split(decimals=-1), "decimals"),
    (_split(tolerance=-0.5), "tolerance"),
    (_split(zero_as_null=["u"]), "zero_as_null"),
    (_split(fallback=[0.5, 0.5]), "fallback"),
    (SumSpec(total="t", parts=["a", "b"], mode="sum", latents=["__share__a"]),
     "only a split has share columns"),
    (SumSpec(constant=1.0, parts=["a", "b"], mode="sum"), "needs a total column"),
])
def test_check_sums_rejects_what_it_does_not_understand(spec, problem):
    assert any(problem in p for p in check_sums([spec], SCHEMAS)), check_sums([spec], SCHEMAS)


def test_check_sums_columns_computed_twice_and_cycles():
    ok = [_split(), SumSpec(total="u", parts=["a", "b"], mode="sum")]
    assert check_sums(ok, SCHEMAS) == []
    twice = [_split(), _split(total="u", parts=("a", "b"))]
    assert any("computed more than once" in p for p in check_sums(twice, SCHEMAS))
    assert any("computed more than once" in p for p in check_sums([_split()], SCHEMAS, ["b"]))
    cycle = [_split(total="t", parts=("a",)), _split(total="a", parts=("t",))]
    assert any("cycle" in p for p in check_sums(cycle, SCHEMAS))
    with pytest.raises(FingerprintError, match="cycle"):
        order_sums(cycle)
    nested = [_split(total="a", parts=("b", "c")), _split(total="t", parts=("a", "u"))]
    assert [s.total for s in order_sums(nested)] == ["t", "a"]


def test_forward_then_apply_gives_the_parts_back():
    df = _facility(n=500)
    schemas = _schemas(df)
    specs, _ = _plan(_facility())
    with_shares, unknown = sums_forward(df, specs, schemas)
    assert set(share_schemas(specs)) <= set(with_shares.columns)
    assert not any(m.any() for m in unknown.values())
    made = computed_columns(specs)
    back = apply_sums(with_shares.drop(made), specs, {**schemas, **share_schemas(specs)})
    assert back.select(df.columns).equals(df)
    # a frame that already has the parts is left alone
    assert apply_sums(with_shares, specs, schemas).equals(with_shares)


def test_apply_handles_missing_totals_zero_totals_and_empty_compositions():
    schemas = {n: _col(n) for n in ("t", "a", "b", "c")}
    spec = _split(fallback=[0.5, 0.25, 0.25])
    df = pl.DataFrame({"t": [10, None, 0, 7, 9],
                       "__share__a": [0.5, 0.5, 0.2, 0.0, None],
                       "__share__b": [0.5, 0.5, 0.3, 0.0, 1.0],
                       "__share__c": [0.0, 0.0, 0.5, 0.0, 2.0]})
    out = apply_sums(df, [spec], schemas)
    assert out["a"].to_list() == [5, None, 0, 3, None]       # no shares: the fallback weights
    # a missing part (a suppressed cell) takes its mean share along: the others add up to less
    assert out["b"].to_list() == [5, None, 0, 2, 1]
    assert out["c"].to_list() == [0, None, 0, 2, 3]
    pair = _split(parts=("a", "b"))
    out = apply_sums(pl.DataFrame({"t": [9, 9, 9], "__share__a": [0.34, None, 7.0]}), [pair],
                     schemas)
    assert out["a"].to_list() == [3, None, 9] and out["b"].to_list() == [6, 4, 0]
    copy = _split(parts=("a",))
    assert apply_sums(pl.DataFrame({"t": [4, None]}), [copy], schemas)["a"].to_list() == [4, None]


def test_scale_mode_scales_the_decoded_parts_in_place():
    schemas = {n: _col(n) for n in ("t", "a", "b", "c")}
    spec = SumSpec(total="t", parts=["a", "b", "c"], mode="scale", decimals=0,
                   fallback=[0.2, 0.3, 0.5])
    assert check_sums([spec], schemas) == [] and scaled_columns([spec]) == ["a", "b", "c"]
    assert computed_columns([spec]) == []
    df = pl.DataFrame({"t": [10, 10, 10, None], "a": [2, 0, 4, 1], "b": [2, 0, None, 1],
                       "c": [4, 0, 4, 1]})
    out = apply_sums(df, [spec], schemas)
    assert out["a"].to_list() == [3, 2, 4, None] and out["b"].to_list() == [2, 3, None, None]
    assert out["c"].to_list() == [5, 5, 3, None]
    assert apply_sums(out, [spec], schemas).equals(out)       # a no-op once they add up


# ---------------------------------------------------------------------------------------------
# the fingerprint
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fitted() -> tuple[pl.DataFrame, Fingerprint, pl.DataFrame]:
    df = _facility()
    # (small counts under the chain copula: the parts are modeled through their shares)
    fp = Profiler(seed=0, joint="chain_copula").fit(df)
    return df, fp, Generator(fp).generate(2000, seed=1)


def test_a_fitted_fingerprint_computes_its_sums(fitted, tmp_path):
    df, fp, syn = fitted
    model = fp.manifest.model
    assert len(model.sums) == 2 and fp.manifest.fingerprint_version.startswith("0.5")
    made = computed_columns(model.sums)
    assert not set(made) & set(model.marginals) and not set(made) & set(model.encodings)
    shares = set(share_schemas(model.sums))
    assert shares <= set(model.marginals) and shares <= set(model.encodings)
    assert not shares & set(syn.columns) and syn.columns == df.columns
    assert syn.schema == df.schema
    schemas = {c.name: c for c in fp.manifest.columns}
    for s in model.sums:
        n, ok = sum_hold(syn, s, schemas)
        assert n == ok == syn.height
    # the columns stay features with targets, and the diagnostics say what was done
    assert all(schemas[c].role.value == "feature" for c in made)
    assert len(fp.manifest.diagnostics["sums"]["applied"]) == 2
    plan = compile_plan(fp)
    assert [s.mode for s in plan.sums] == ["split", "split"] and shares <= set(plan.hidden_columns)
    assert set(made) <= set(plan.decoded_columns)
    loaded = Fingerprint.load(fp.save(tmp_path / "f.dfp"))
    assert loaded.manifest.model.sums == model.sums
    assert Generator(loaded).generate(2000, seed=1).equals(syn)


def test_the_sums_check_reports_synthetic_and_holdout_rows(fitted):
    df, fp, syn = fitted
    report = validate(fp, syn, holdout=df.head(500))
    check = next(c for c in report.structural if c.name == "sums")
    assert check.passed and check.details["rate"] == 1.0 and check.details["n_sums"] == 2
    assert check.details["holdout_rate"] == 1.0
    assert all(r["rows"] == syn.height and r["holdout_rows"] == 500
               for r in check.details["sums"])
    broken = syn.with_columns(pl.when(pl.int_range(pl.len()) < 50).then(pl.col("male") + 1)
                              .otherwise(pl.col("male")).alias("male"))
    bad = sum_checks(fp, broken)[0]
    assert not bad.passed and bad.details["n_broken"] == 1
    assert bad.details["sums"][0]["rate"] == pytest.approx(1 - 50 / syn.height) or \
        bad.details["sums"][1]["rate"] == pytest.approx(1 - 50 / syn.height)
    assert not validate(fp, broken).passed
    assert not sum_checks(fp, syn.drop("male"))[0].passed
    off = Profiler(seed=0, structure="off").fit(df)
    assert sum_checks(off, syn) == [] and off.manifest.model.sums == []
    assert "sums" not in off.manifest.diagnostics


def test_structure_modes(fitted):
    df, _, _ = fitted
    small = df.head(1500)
    confirmed = Profiler(seed=0, structure="confirmed").fit(small)
    assert confirmed.manifest.model.sums == []
    declared = Profiler(seed=0, structure="confirmed", constraints=[
        "residents == female + male + unknown_sex"]).fit(small)
    (spec,) = declared.manifest.model.sums
    # (shares, because the default joint model is the chain copula and the parts repeat)
    assert (spec.source, spec.constraint, spec.mode) == ("confirmed", "user_1", "split")
    syn = Generator(declared).generate(1000, seed=2)
    assert (syn["residents"] == syn["female"] + syn["male"] + syn["unknown_sex"]).all()
    assert any("holds by construction" in n and "user_1" in n
               for n in compile_plan(declared).notes)
    report = validate(declared, syn)
    assert report.constraints[0].violations == 0
    rejected = Generator(Profiler(seed=0, structure="off", constraints=[
        "residents == female + male + unknown_sex"]).fit(small))
    assert rejected.fingerprint.manifest.model.sums == []


def test_a_reader_rejects_a_sum_it_does_not_understand(fitted):
    _, fp, _ = fitted
    raw = fp.manifest.model_dump(mode="json")
    raw["model"]["sums"][0]["mode"] = "product"
    odd = Fingerprint(Manifest.model_validate(raw), fp.arrays, fp.calibration, fp._sealed_bytes) \
        if hasattr(fp, "_sealed_bytes") else None
    manifest = Manifest.model_validate(raw)
    assert check_sums(manifest.model.sums, {c.name: c for c in manifest.columns})
    if odd is not None:
        with pytest.raises(FingerprintError, match="unknown mode"):
            compile_plan(odd)
    older = fp.manifest.model_dump(mode="json")
    older["fingerprint_version"] = "0.3.0"
    with pytest.raises(ValueError, match="model.sums requires fingerprint_version >= 0.4"):
        Manifest.model_validate(older)
    older["model"].pop("sums")                    # a file written before sums existed
    older["model"]["orderings"] = []
    older["model"]["calendars"] = []
    assert Manifest.model_validate(older).model.sums == []


def test_scenarios_and_calibration_know_computed_columns(fitted):
    from ectype.scenarios.merge import merge
    from ectype.scenarios.mutate import mutate

    df, fp, _ = fitted
    with pytest.raises(ScenarioError, match="computed by a sum"):
        mutate(fp, shift={"male": 5.0})
    both = merge([fp, fp], [0.5, 0.5], n_sample=2000)        # the sum is kept (ADR-0025)
    mixed = Generator(both).generate(1500, seed=4)
    assert (mixed["residents"] == mixed["female"] + mixed["male"] + mixed["unknown_sex"]).all()
    moved = mutate(fp, shift={"noise": 5.0})
    out = Generator(moved.fingerprint if hasattr(moved, "fingerprint") else moved).generate(
        1500, seed=4)
    assert (out["residents"] == out["female"] + out["male"] + out["unknown_sex"]).all()
    assert out["noise"].mean() == pytest.approx(df["noise"].mean() + 5.0, abs=1.5)


def test_the_total_of_a_composition_is_never_negative():
    """The target of a difference transform can come out below zero; a composition has no
    negative total (its parts are counts), so such a total is raised to zero."""
    schemas = {n: _col(n) for n in ("t", "a", "b", "c")}
    df = pl.DataFrame({"t": [-3, 5], "__share__a": [0.5, 0.2], "__share__b": [0.25, 0.4],
                       "__share__c": [0.25, 0.4]})
    out = apply_sums(df, [_split()], schemas)
    assert out["t"].to_list() == [0, 5]
    assert out.select("a", "b", "c").rows() == [(0, 0, 0), (1, 2, 2)]
    scale = SumSpec(total="t", parts=["a", "b"], mode="scale", decimals=0)
    out = apply_sums(pl.DataFrame({"t": [-1, 4], "a": [3, 3], "b": [1, 1]}), [scale], schemas)
    assert out.rows() == [(0, 0, 0), (4, 3, 1)]


def test_a_confirmed_identity_or_ordering_keeps_its_columns():
    r = np.random.default_rng(12)
    days = r.integers(1, 60, N)
    extra = r.integers(0, 20, N)
    df = pl.DataFrame({"total": days + extra, "days": days, "extra": extra,
                       "other": r.integers(0, 99, N)})
    cols = profile_structure(df, policy="standard")
    from ectype.profiler import _as_constraints
    assert [s.total for s in plan_sums(df, cols, "standard")[0]] == ["total"]
    # c == a + b between three columns is the identity transform of ADR-0005
    assert plan_sums(df, cols, "standard", _as_constraints(["total == days + extra"]))[0] == []
    fp = Profiler(seed=0, constraints=["total == days + extra"]).fit(df)
    assert fp.manifest.model.sums == []
    assert [(t.kind, t.target) for t in fp.manifest.model.transforms] == [("identity", "total")]
    # an ordering between parts keeps them modeled (its transform needs them): the total is
    # then added up from them. An ordering on the total leaves the composition alone.
    specs, _ = plan_sums(df, cols, "standard", _as_constraints(["extra <= days"]))
    assert [(s.mode, s.total, set(s.parts)) for s in specs] == [
        ("sum", "total", {"days", "extra"})]
    specs, _ = plan_sums(df, cols, "standard", _as_constraints(["other <= total"]))
    assert [(s.total, set(s.parts)) for s in specs] == [("total", {"days", "extra"})]


def test_the_joint_model_decides_how_a_composition_is_modeled():
    """Scaled parts keep the model they would have without the sum, and are the rule; shares
    take their place only where that was measured to help: the chain copula, for parts whose
    values mostly repeat."""
    df = _facility()
    cols = profile_structure(df, policy="standard")
    modes = {joint: {s.mode for s in plan_sums(df, cols, "standard", joint=joint)[0]}
             for joint in (None, "chain_copula", "gaussian_copula", "vine_copula", "auto")}
    assert modes == {None: {"split"}, "chain_copula": {"split"}, "gaussian_copula": {"scale"},
                     "vine_copula": {"scale"}, "auto": {"scale"}}
    # parts whose values are mostly distinct are scaled whatever the joint model
    r = np.random.default_rng(13)
    total = np.rint(r.lognormal(11, 1.5, N)).astype(np.int64)
    parts = _counts(r, total, [0.5, 0.3, 0.2])
    big = pl.DataFrame({"total": total, "a": parts[:, 0], "b": parts[:, 1], "c": parts[:, 2]})
    specs, diag = plan_sums(big, profile_structure(big, policy="standard"), "standard",
                            joint="chain_copula")
    assert [s.mode for s in specs] == ["scale"] and diag["applied"][0]["repeated_values"] < 0.5
    fp = Profiler(seed=0, joint="gaussian_copula").fit(df.head(1500))
    model = fp.manifest.model
    assert {s.mode for s in model.sums} == {"scale"} and not share_schemas(model.sums)
    parts = set(scaled_columns(model.sums))
    assert parts <= set(model.marginals) and parts <= set(model.encodings)
    assert computed_columns(model.sums) == []
    syn = Generator(fp).generate(1500, seed=1)
    assert (syn["residents"] == syn["female"] + syn["male"] + syn["unknown_sex"]).all()
    assert (syn["residents"] == sum(syn[f"payer_{i}"] for i in range(5))).all()
    assert syn.select(pl.all().exclude("rate").min()).min_horizontal()[0] >= 0


def test_a_total_that_is_added_up_is_allocated_with_its_sign():
    """A total computed by a ``sum`` is what its parts add up to, negative or not: it is not
    raised to zero when it is divided in turn, or the sum that computes it would break."""
    schemas = {n: _col(n) for n in ("t", "a", "b", "u", "c")}
    specs = [SumSpec(total="t", parts=["u", "c"], signs=[1, -1], mode="sum", decimals=0),
             SumSpec(total="t", parts=["a", "b"], mode="scale", decimals=0)]
    assert check_sums(specs, schemas) == []
    out = apply_sums(pl.DataFrame({"u": [2, 9], "c": [6, 1], "a": [3, 3], "b": [1, 1]}),
                     order_sums(specs), schemas)
    assert out["t"].to_list() == [-4, 8]
    assert out.select("a", "b").rows() == [(-3, -1), (6, 2)]
    assert all(sum_hold(out, s, schemas) == (2, 2) for s in specs)
