"""A constant column keeps its share of empty cells in the generated rows (ADR-0031).

Two shapes, kept apart (fabricated rows only):

* **shape (a), the released engine's own:** a column of ONE value held by at least ``m`` rows
  plus empty cells has the role ``constant``, and the generator wrote the value in every
  row: no generated cell was empty where most of the table's were.
* **shape (b), the family's widening** (``90d33982``): a column with one value held by at
  least ``m`` rows and other values held by fewer than ``m`` rows together is a constant too
  (those rows count as none), and so lost every empty cell as well. Before the family such a
  column was a modelled feature with a missingness indicator and kept them.

The share of empty cells is a count over rows, stored and used only through the stored-count
rule: with at least ``m`` empty and at least ``m`` filled cells the share is the rule's
multiple of ``m`` over the row count; fewer than ``m`` empty cells are none (the value in
every row); fewer than ``m`` filled cells are none either (the column is fitted and
generated as an empty column, and its value is not stored).

Where both sides number at least ``m``, the constant's empty-cell indicator is a feature of
the joint model, as for any nullable column (the decision for 0.3.2): the
empty cells go with the other columns (a table whose constant is empty exactly in the rows
of one level of another column generates it so). The independent draw of the empty cells
(``69c2e9ed``, ``6a5cc705``) is removed. Below ``m`` on a side nothing is stored of the
cells: plant and control store the same file (full content, both directions).

Under ``research`` (``m = 1``) only shape (a) can arise, and it is fitted as released: no
indicator, the value in every generated row (the release review's standing order of
2026-12-01: the indicator under ``research``, built from one filled row, generated no filled
cell of 20,000 in five seeds for 1 or 2 filled rows of 1,000, where the releases keep the
value; reverted). Its two tests of the share stay as strict expected failures: a known
limit of ``research``.
"""

from __future__ import annotations

import datetime as dt
import math
import warnings

import numpy as np
import polars as pl
import pytest

import ectype

MINIMUM = {"standard": 10, "strict": 20}
ROWS = 1000
GENERATED = 4000
DAY = dt.date(2024, 3, 1)


def _column(n: int, parts: list[tuple[object, int]], dtype, seed: int) -> pl.Series:
    """``parts`` (value, rows) at seeded positions among ``n`` rows, the rest empty."""
    cells: list[object] = []
    for value, rows in parts:
        cells += [value] * rows
    cells += [None] * (n - len(cells))
    order = np.random.default_rng(seed).permutation(n)
    return pl.Series([cells[i] for i in order], dtype=dtype)


def _noise(n: int) -> dict[str, object]:
    r = np.random.default_rng(0)
    return {"x": np.round(r.normal(0, 1, n), 3), "y": r.integers(0, 5, n)}


#: shape (a): one value and empty cells, both held by far more rows than any minimum
SHAPE_A = {"a_int": ([(7, 160)], pl.Int64), "a_txt": ([("QZ-one", 700)], pl.String),
           "a_flt": ([(2.5, 667)], pl.Float64), "a_day": ([(DAY, 400)], pl.Date)}
#: shape (b): the same, and 6 rows of two other values (fewer than any minimum together)
SHAPE_B = {"b_int": ([(1, 154), (2, 3), (3, 3)], pl.Int64),
           "b_txt": ([("main", 694), ("alt-1", 3), ("alt-2", 3)], pl.String)}


def _table(shape: dict) -> pl.DataFrame:
    cols = _noise(ROWS)
    for j, (name, (parts, dtype)) in enumerate(shape.items()):
        cols[name] = _column(ROWS, parts, dtype, seed=10 + j)
    return pl.DataFrame(cols)


def _fit(df: pl.DataFrame, policy: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return ectype.Profiler(policy, seed=0).fit(df)


def _schema(fp, name: str):
    return next(c for c in fp.manifest.columns if c.name == name)


def _rule(count: int, total: int, m: int) -> int:
    """The stored-count rule, written out (none below m; the total when the rest is below m;
    else the nearest multiple of m, halves up, at least m from both ends)."""
    if count < m:
        return 0
    if total - count < m:
        return total
    q = m * int(math.floor(count / m + 0.5))
    return min(max(q, m), m * ((total - m) // m))


def _tolerance(share: float, m: int) -> float:
    """Half a step of the rule on the table, and 4.5 standard errors of the generated share."""
    return m / (2 * ROWS) + 4.5 * math.sqrt(share * (1 - share) / GENERATED)


def _shares_kept(df: pl.DataFrame, policy: str, names: list[str]) -> None:
    fp = _fit(df, policy)
    syn = ectype.Generator(fp).generate(GENERATED, seed=1)
    lost = {}
    for name in names:
        source = df[name].null_count() / df.height
        generated = syn[name].null_count() / syn.height
        if abs(generated - source) > _tolerance(source, MINIMUM[policy]):
            lost[name] = (round(source, 4), round(generated, 4))
    assert not lost, f"share of empty cells (table, generated): {lost}"


# -- the two shapes -------------------------------------------------------------------------


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_shape_a_one_value_and_empty_cells_keeps_its_share_of_empty_cells(policy):
    """Shape (a). Failed on ``released-0.3.0`` and before the repair."""
    df = _table(SHAPE_A)
    fp = _fit(df, policy)
    assert all(_schema(fp, c).role.value == "constant" for c in SHAPE_A)
    _shares_kept(df, policy, list(SHAPE_A))


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_shape_b_other_values_of_fewer_than_m_rows_keeps_its_share_of_empty_cells(policy):
    """Shape (b). Passed on ``released-0.3.0`` (a modelled feature with a missingness
    indicator); failed before the repair (a constant since ``90d33982``)."""
    _shares_kept(_table(SHAPE_B), policy, list(SHAPE_B))


@pytest.mark.parametrize("policy", list(MINIMUM))
@pytest.mark.parametrize("shape", [SHAPE_A, SHAPE_B], ids=["a", "b"])
def test_the_filled_cells_of_the_constant_hold_its_value(policy, shape):
    df = _table(shape)
    fp = _fit(df, policy)
    syn = ectype.Generator(fp).generate(GENERATED, seed=1)
    for name, (parts, _) in shape.items():
        assert _schema(fp, name).role.value == "constant", name
        assert syn[name].drop_nulls().unique().to_list() == [parts[0][0]], name
        assert syn[name].dtype == df[name].dtype, name


# -- the share is the stored-count rule's, at the fit and in the generated rows --------------


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_the_share_is_stored_and_generated_as_the_rule_stores_it(policy):
    m = MINIMUM[policy]
    df = _table(SHAPE_A)
    fp = _fit(df, policy)
    syn = ectype.Generator(fp).generate(GENERATED, seed=1)
    for name in SHAPE_A:
        stored = _rule(df[name].null_count(), ROWS, m) / ROWS
        c = _schema(fp, name)
        assert c.null_fraction == pytest.approx(stored, abs=1e-12), name
        assert c.nullable, name
        se = math.sqrt(stored * (1 - stored) / GENERATED)
        assert abs(syn[name].null_count() / GENERATED - stored) <= 4.5 * se, name
    # 333 empty cells of 1,000: 330 under standard, 340 under strict, never 333
    assert _schema(fp, "a_flt").null_fraction == pytest.approx({10: 0.33, 20: 0.34}[m])


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_the_empty_cells_are_the_same_on_every_run(policy):
    """The same seed gives the same cells, and chunks continue as one run does.
    (Restated by the decision for 0.3.2: the empty cells are a feature of
    the joint model, so the other columns are no longer generated as for the table whose
    constant has no empty cell; that assertion is gone with the independent draw.)"""
    df = _table(SHAPE_A)
    fp = _fit(df, policy)
    one = ectype.Generator(fp).generate(GENERATED, seed=1)
    two = ectype.Generator(fp).generate(GENERATED, seed=1)
    assert one.equals(two, null_equal=True)
    # chunks continue as one run does
    parts = pl.concat(list(ectype.Generator(fp).iter_chunks(GENERATED, seed=1, chunk_size=1500)))
    again = ectype.Generator(fp).generate(GENERATED, seed=1, chunk_size=1500)
    assert parts.equals(again, null_equal=True)


# -- a side below the minimum: what the rule says for a count below m ------------------------


def _side_table(m: int, shape: str, *, empty: int | None = None, filled: int | None = None
                ) -> pl.DataFrame:
    """One constant column ``c`` (and its text twin ``t``) with ``empty`` empty cells, or with
    ``filled`` filled cells; shape (b) gives 3 of the filled cells another value."""
    if empty is None:
        empty = ROWS - int(filled)
    held = ROWS - empty
    others = 3 if shape == "b" else 0
    num = [(5, held - others), (6, others)] if others else [(5, held)]
    txt = [("five", held - others), ("six", others)] if others else [("five", held)]
    cols = _noise(ROWS)
    cols["c"] = _column(ROWS, num, pl.Int64, seed=21)
    cols["t"] = _column(ROWS, txt, pl.String, seed=22)
    return pl.DataFrame(cols)


@pytest.mark.parametrize("policy", list(MINIMUM))
@pytest.mark.parametrize("shape", ["a", "b"])
def test_fewer_than_m_empty_cells_are_none(policy, shape):
    """``m - 1`` empty cells: stored as no empty cell and generated as none, and the column
    is stored as that of the table whose cells are all filled."""
    m = MINIMUM[policy]
    fp = _fit(_side_table(m, shape, empty=m - 1), policy)
    filled = _fit(_side_table(m, shape, empty=0), policy)
    syn = ectype.Generator(fp).generate(GENERATED, seed=1)
    for name, value in (("c", 5), ("t", "five")):
        c = _schema(fp, name)
        assert c.role.value == "constant" and c.null_fraction == 0.0 and not c.nullable, name
        assert c.model_dump() == _schema(filled, name).model_dump(), name
        assert fp.manifest.model.constants[name] == value
        assert syn[name].null_count() == 0 and syn[name].unique().to_list() == [value], name


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_fewer_than_m_filled_cells_are_none(policy):
    """``m - 1`` filled cells: the value is not stored and not generated; the column is
    stored and generated as that of the table whose cells are all empty."""
    m = MINIMUM[policy]
    df = _side_table(m, "a", filled=m - 1)
    fp = _fit(df, policy)
    empty = _fit(df.with_columns(pl.lit(None, dtype=pl.Int64).alias("c"),
                                 pl.lit(None, dtype=pl.String).alias("t")), policy)
    syn = ectype.Generator(fp).generate(GENERATED, seed=1)
    for name in ("c", "t"):
        c = _schema(fp, name)
        assert c.role.value == "constant" and c.null_fraction == 1.0, name
        assert c.model_dump() == _schema(empty, name).model_dump(), name
        assert fp.manifest.model.constants.get(name) is None, name
        assert syn[name].null_count() == GENERATED, name


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_m_empty_and_m_filled_cells_are_both_kept(policy):
    """Exactly ``m`` on a side is not below the minimum: the share is the rule's, and the
    indicator is a feature of the joint model with the rule's share.

    Restated by the decision for 0.3.2 (the indicator is a feature of the
    joint model, as for any nullable column): the generated share is the joint model's, and
    the default chain copula may generate a level held by exactly ``m`` of 1,000 rows rarely
    or not at all, as it does for any boolean feature (measured on this PC: an ordinary
    boolean column with 10 true cells of 1,000, ``standard``, 0 of 4,000 generated cells
    true, its twin 47). So the file is asserted here, and the generated cells hold the value
    or are empty. (Before, with the independent draw: the generated share within 4.5
    standard errors of the stored one.)"""
    m = MINIMUM[policy]
    for kwargs, stored in (({"empty": m}, m / ROWS), ({"filled": m}, 1 - m / ROWS)):
        fp = _fit(_side_table(m, "a", **kwargs), policy)
        syn = ectype.Generator(fp).generate(GENERATED, seed=1)
        assert FEATURE in _requires(fp), kwargs
        for name, value in (("c", 5), ("t", "five")):
            assert _schema(fp, name).null_fraction == pytest.approx(stored), (name, kwargs)
            assert fp.manifest.model.constants[name] == value
            spec = fp.manifest.model.marginals["__empty__" + name]
            labels = [str(x) for x in fp.arrays.get(spec.arrays["labels"]).tolist()]
            probs = dict(zip(labels, fp.arrays.get(spec.arrays["probs"]).tolist()))
            assert probs["True"] == pytest.approx(stored), (name, kwargs, probs)
            assert set(syn[name].drop_nulls().unique().to_list()) <= {value}, (name, kwargs)


# -- the empty cells are a feature of the joint model -----------------------------------------

#: the feature name a file with a constant's empty-cell indicator lists in ``requires``
FEATURE = "constant_empty_indicator"

#: the reason of the strict expected failures under ``research``, in one line
RESEARCH_AS_RELEASED = ("under research a column of one value plus empty cells is "
                        "generated as in 0.3.0 and 0.3.1: the value in every generated row")


def _requires(fp) -> list[str]:
    return list(fp.manifest.model_dump(mode="json").get("requires", []))


def _joint_table(shape: str) -> pl.DataFrame:
    """``k`` holds 7 where ``g`` is "A" and is empty where ``g`` is "B" (about 400 rows);
    ``x`` is higher in the "B" rows. Shape (b): 3 of the filled rows hold 8 instead."""
    r = np.random.default_rng(5)
    g = np.where(r.random(ROWS) < 0.4, "B", "A")
    x = np.round(np.where(g == "B", r.normal(3.0, 1.0, ROWS), r.normal(0.0, 1.0, ROWS)), 3)
    k = [None if v == "B" else 7 for v in g]
    if shape == "b":
        filled = [i for i, v in enumerate(k) if v is not None]
        for i in filled[:3]:
            k[i] = 8
    return pl.DataFrame({"g": g, "x": x, "k": pl.Series(k, dtype=pl.Int64)})


def _goes_with_the_others(syn: pl.DataFrame) -> dict[str, float]:
    empty = syn["k"].is_null()
    b = syn["g"] == "B"
    return {"empty | B": float((empty & b).sum() / max(int(b.sum()), 1)),
            "empty | A": float((empty & ~b).sum() / max(int((~b).sum()), 1)),
            "x | empty": float(syn.filter(empty)["x"].mean() or 0.0),
            "x | filled": float(syn.filter(~empty)["x"].mean() or 0.0)}


def _assert_joint(df: pl.DataFrame, policy: str) -> None:
    fp = _fit(df, policy)
    assert _schema(fp, "k").role.value == "constant"
    syn = ectype.Generator(fp).generate(GENERATED, seed=1)
    got = _goes_with_the_others(syn)
    # the table: 1.0, 0.0, about 3 and about 0; an independent draw gives about 0.4 and 0.4
    assert got["empty | B"] >= 0.85 and got["empty | A"] <= 0.15, got
    assert got["x | empty"] - got["x | filled"] >= 2.0, got
    assert syn["k"].drop_nulls().unique().to_list() == [7]
    assert FEATURE in _requires(fp)


@pytest.mark.parametrize("policy", list(MINIMUM))
@pytest.mark.parametrize("shape", ["a", "b"])
def test_the_empty_cells_go_with_the_other_columns(policy, shape):
    """Failed on the start tip ``b8639df7`` (the independent draw: about 0.4 in both levels)."""
    _assert_joint(_joint_table(shape), policy)


@pytest.mark.xfail(strict=True, reason=RESEARCH_AS_RELEASED)
def test_the_empty_cells_go_with_the_other_columns_under_research():
    """Shape (a) under ``research`` (no floor). Fails on ``released-0.3.0`` and here (the
    value in every row): ``research`` is as released, a known limit."""
    _assert_joint(_joint_table("a"), "research")


# -- below m on a side: plant and control store the same file (the sweep's reading) ----------


def _plant_and_control(policy: str, k: int, side: str, shape: str
                       ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``side`` "empty": the control's constant columns are filled in every row, the plant
    empties ``k`` of their rows that hold the value. ``side`` "filled": the control's
    constant columns are empty in every row, the plant fills ``k`` of their rows with the
    value. Every other cell is the same in both."""
    m = MINIMUM[policy]
    full = _side_table(m, shape, empty=0)
    rows = [i for i, v in enumerate(full["c"].to_list()) if v == 5][:k]
    hit = pl.Series(np.isin(np.arange(ROWS), rows))
    if side == "empty":
        plant = full.with_columns(pl.when(hit).then(None).otherwise(pl.col(c)).alias(c)
                                  for c in ("c", "t"))
        return plant, full
    control = full.with_columns(pl.lit(None, dtype=pl.Int64).alias("c"),
                                pl.lit(None, dtype=pl.String).alias("t"))
    five = pl.lit(5, dtype=pl.Int64)
    plant = control.with_columns(pl.when(hit).then(five).otherwise(None).alias("c"),
                                 pl.when(hit).then(pl.lit("five")).otherwise(None).alias("t"))
    return plant, control


def _same_file(plant: pl.DataFrame, control: pl.DataFrame, policy: str, label) -> None:
    a, b = _fit(plant, policy), _fit(control, policy)
    assert a.manifest.model_dump(mode="json", exclude={"provenance": {"created_at"}}) == \
        b.manifest.model_dump(mode="json", exclude={"provenance": {"created_at"}}), label
    assert a.content_hash() == b.content_hash(), label
    assert FEATURE not in _requires(a), label
    ga = ectype.Generator(a).generate(2000, seed=1)
    gb = ectype.Generator(b).generate(2000, seed=1)
    assert ga.equals(gb, null_equal=True), label


@pytest.mark.parametrize("policy", list(MINIMUM))
@pytest.mark.parametrize("shape", ["a", "b"])
def test_fewer_than_m_empty_cells_store_the_file_of_the_filled_table(policy, shape):
    """``k`` = 1 and ``m - 1`` empty cells against the table with those cells filled: the
    same file, by full content, and the same generated rows."""
    for k in (1, MINIMUM[policy] - 1):
        plant, control = _plant_and_control(policy, k, "empty", shape)
        _same_file(plant, control, policy, (shape, k))


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_fewer_than_m_filled_cells_store_the_file_of_the_empty_column(policy):
    """``k`` = 1 and ``m - 1`` filled cells against the table with the column empty: the
    same file, by full content, and the same generated rows."""
    for k in (1, MINIMUM[policy] - 1):
        plant, control = _plant_and_control(policy, k, "filled", "a")
        _same_file(plant, control, policy, k)


# -- research: the released engine's own shape, under a minimum of 1 --------------------------


def test_research_stores_the_released_file_for_a_constant_with_empty_cells():
    """``research`` as released: shape (a) is fitted with no empty-cell indicator in the joint
    model, the file names no required feature for it, and the value is written in every
    generated row (as ``released-0.3.0`` and ``released-0.3.1`` do)."""
    df = _table(SHAPE_A)
    fp = _fit(df, "research")
    syn = ectype.Generator(fp).generate(GENERATED, seed=1)
    assert FEATURE not in _requires(fp)
    for name, (parts, _) in SHAPE_A.items():
        assert _schema(fp, name).role.value == "constant", name
        assert "__empty__" + name not in fp.manifest.model.encodings, name
        assert syn[name].null_count() == 0, name
        assert syn[name].unique().to_list() == [parts[0][0]], name


@pytest.mark.xfail(strict=True, reason=RESEARCH_AS_RELEASED)
def test_shape_a_under_research_keeps_its_share_of_empty_cells():
    """Shape (a) under ``research`` (a minimum of 1: every count is stored as it is; shape (b)
    cannot arise). Fails on ``released-0.3.0`` and here: ``research`` is as released, a known
    limit."""
    df = _table(SHAPE_A)
    fp = _fit(df, "research")
    syn = ectype.Generator(fp).generate(GENERATED, seed=1)
    for name, (parts, _) in SHAPE_A.items():
        c = _schema(fp, name)
        share = df[name].null_count() / ROWS
        assert c.role.value == "constant", name
        assert c.null_fraction == pytest.approx(share, abs=1e-12), name
        se = math.sqrt(share * (1 - share) / GENERATED)
        assert abs(syn[name].null_count() / GENERATED - share) <= 4.5 * se, name
        assert syn[name].drop_nulls().unique().to_list() == [parts[0][0]], name
