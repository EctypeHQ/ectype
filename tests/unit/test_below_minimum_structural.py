"""The column types and roles of ``profiling.structural`` are decided by no fewer than ``m`` rows
(ADR-0031, readings R1 to R6).

Each place had one row decide what the schema stores (probes of the lattice
and of the category limit): a new label among 50 made the column a
string, excluded; one duplicated key made a column a reference key and one negative key took
the role away; one row in a second month made a date of a number; one row of five digits took
the identifier from six-digit keys; one six-digit or negative value took the zip-like note;
one row written wider, or with one decimal more, dropped a written form. Each plant is
compared with its control by everything the fingerprint stores and by generated rows (the
plants sit where the control's values enter by rank only, or change only what the detector
reads); each counter-test shows that ``2 m`` rows still decide.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import (
    POLICIES,
    QUALITY,
    assert_plant_is_control,
    differences,
    fit,
    generated,
    ks,
    minimum,
    rand_rows,
)

from ectype.profiling.structural import profile_structure

N = 1000


def _noise(n: int = N, seed: int = 11) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 1, n)


def _cases(fast: bool):
    out = []
    for policy in POLICIES:
        for k in ks(policy):
            if (policy == "standard" and k == 1) == fast:
                out.append((policy, k))
    return out


FAST, SLOW = _cases(True), _cases(False)


def _schema(df: pl.DataFrame, policy: str, name: str, **kw):
    return next(c for c in profile_structure(df, policy=policy, **kw) if c.name == name)


# ----------------------------------------------------------------- the category limit (R4)

def _labels(k: int, planted: bool) -> pl.DataFrame:
    """50 labels x 20 rows (the category limit of 1,000 rows) and ``k`` rows more: with new
    labels N00, N01, ... in the plant, with the labels L00, L01, ... in the control."""
    base = np.random.default_rng(5).permutation(np.repeat([f"L{i:02d}" for i in range(50)], 20))
    extra = [f"{'N' if planted else 'L'}{j:02d}" for j in range(k)]
    return pl.DataFrame({"label": [*base.tolist(), *extra], "noise": _noise(N + k)})


def _label_model(fp) -> tuple:
    mg = fp.manifest.model.marginals["label"]
    labels = fp.arrays.get(mg.arrays["labels"]).tolist()
    probs = fp.arrays.get(mg.arrays["probs"]).tolist()
    return mg.kind, dict(zip(labels, probs))


def _check_labels(policy: str, k: int) -> None:
    """The schema, the label set and its probabilities are the control's, and no new label
    is stored or generated. (The rows moved out of their labels reorder labels of the same
    stored count: the order follows exact counts, a place of part B; see the xfail below.)"""
    fp, fc = fit(policy, _labels(k, True)), fit(policy, _labels(k, False))
    assert fp.manifest.columns == fc.manifest.columns
    assert fc.manifest.columns[0].logical_type.value == "categorical"
    assert _label_model(fp) == _label_model(fc)
    for a in fp._live_arrays().values():
        if a.dtype.kind == "U":
            assert not any(str(x).startswith("N") for x in a.ravel().tolist())
    g = generated(fp)["label"].cast(pl.String)
    assert not bool(g.str.starts_with("N").any())


@pytest.mark.parametrize(("policy", "k"), FAST)
def test_a_few_new_labels_leave_a_category_fast(policy, k):
    _check_labels(policy, k)


@pytest.mark.slow
@pytest.mark.parametrize(("policy", "k"), SLOW)
def test_a_few_new_labels_leave_a_category(policy, k):
    _check_labels(policy, k)


@pytest.mark.xfail(strict=True, reason="the joint model's tree of another column (noise) splits "
                   "on the label's bins and moves with any row: 26 stored paths of the joint "
                   "model differ (3 leaves against 7), the label's own stored frequencies are "
                   "equal; and with no tree at all numbers over all rows still differ (a "
                   "calibration frequency, the association strength, leaf shares); open, see "
                   "ADR-0031, 'Open places'")
def test_a_few_new_labels_leave_a_category_by_full_content():
    assert_plant_is_control("standard", _labels(1, True), _labels(1, False))


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_new_labels_pass_the_category_limit(policy):
    # 2 m rows of new labels, one row each: m + 1 of them are left with m - 1 rows taken away
    col = _schema(_labels(2 * minimum(policy), True), policy, "label")
    assert col.logical_type.value != "categorical"


# ------------------------------------------------------------- the reference default (R1)

def _distinct_keys() -> pl.DataFrame:
    """1,000 distinct keys named ``order_ref`` (no identifier evidence)."""
    keys = np.random.default_rng(21).choice(np.arange(1, 1_000_001), N, replace=False)
    return pl.DataFrame({"order_ref": keys.astype(np.int64), "noise": _noise()})


def _top_to_mth(df: pl.DataFrame, col: str, k: int, m: int) -> pl.DataFrame:
    """``df`` with the ``k`` largest values of ``col`` set to its ``m``-th largest (they enter
    by rank only): ``k`` rows in excess."""
    v = df[col].to_numpy().copy()
    order = np.argsort(v, kind="stable")
    v[order[-k:]] = v[order[-m]]
    return df.with_columns(pl.Series(col, v))


def _check_dup(policy: str, k: int) -> None:
    m = minimum(policy)
    control = _distinct_keys()
    plant = _top_to_mth(control, "order_ref", k, m)
    assert plant["order_ref"].n_unique() == N - k
    # (the calendar's count of weeks is a stored count since commit 5db2799: compared)
    fc = assert_plant_is_control(policy, plant, control)
    assert fc.manifest.columns[0].role.value == "feature"


CALENDAR_WEEKS = "manifest/diagnostics/calendars/not_selected"


def test_a_few_repeated_keys_make_no_reference_by_full_content():
    control = _distinct_keys()
    assert_plant_is_control("standard", _top_to_mth(control, "order_ref", 1, 10), control)


@pytest.mark.parametrize(("policy", "k"), FAST)
def test_a_few_repeated_keys_make_no_reference_fast(policy, k):
    _check_dup(policy, k)


@pytest.mark.slow
@pytest.mark.parametrize(("policy", "k"), SLOW)
def test_a_few_repeated_keys_make_no_reference(policy, k):
    _check_dup(policy, k)


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_repeated_keys_make_a_reference(policy):
    m = minimum(policy)
    control = _distinct_keys()
    v = control["order_ref"].to_numpy().copy()
    rows = rand_rows(N, 2 * m)
    v[rows[m:]] = v[rows[:m]]
    assert _schema(control, policy, "order_ref").role.value == "feature"
    assert _schema(control.with_columns(pl.Series("order_ref", v)), policy,
                   "order_ref").role.value == "reference"


def _repeated_keys(k: int, planted: bool) -> pl.DataFrame:
    """``order_ref`` with repeats from 1..700; the plant negates the ``k`` smallest keys held
    by one row each (their group sizes stay)."""
    v = np.random.default_rng(22).integers(1, 701, N).astype(np.int64)
    if planted:
        vals, counts = np.unique(v, return_counts=True)
        single = vals[counts == 1][:k]
        v = np.where(np.isin(v, single), -v, v)
    return pl.DataFrame({"order_ref": v, "noise": _noise()})


def _check_negative(policy: str, k: int) -> None:
    plant, control = _repeated_keys(k, True), _repeated_keys(k, False)
    assert int((plant["order_ref"] < 0).sum()) == k
    fc = assert_plant_is_control(policy, plant, control)
    assert fc.manifest.columns[0].role.value == "reference"


@pytest.mark.parametrize(("policy", "k"), FAST)
def test_a_few_negative_keys_leave_a_reference_fast(policy, k):
    _check_negative(policy, k)


@pytest.mark.slow
@pytest.mark.parametrize(("policy", "k"), SLOW)
def test_a_few_negative_keys_leave_a_reference(policy, k):
    _check_negative(policy, k)


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_negative_keys_are_no_reference(policy):
    plant = _repeated_keys(2 * minimum(policy), True)
    assert _schema(plant, policy, "order_ref").role.value != "reference"


# ---------------------------------------------------------- a date written as a number (R3)

def _day_numbers(k: int, planted: bool) -> pl.DataFrame:
    """``day_num`` = 20240101..20240131 (one month); the plant moves ``k`` rows of the last
    day into February (they are the largest values: they enter by rank only)."""
    v = (20240101 + np.arange(N) % 31).astype(np.int64)
    if planted:
        last = np.flatnonzero(v == 20240131)[:k]
        v[last] = 20240215
    return pl.DataFrame({"day_num": v, "noise": _noise()})


def _check_day_numbers(policy: str, k: int) -> None:
    fc = assert_plant_is_control(policy, _day_numbers(k, True), _day_numbers(k, False))
    assert fc.manifest.columns[0].logical_type.value == "discrete"


@pytest.mark.parametrize(("policy", "k"), FAST)
def test_a_few_rows_in_a_second_month_make_no_date_fast(policy, k):
    _check_day_numbers(policy, k)


@pytest.mark.slow
@pytest.mark.parametrize(("policy", "k"), SLOW)
def test_a_few_rows_in_a_second_month_make_no_date(policy, k):
    _check_day_numbers(policy, k)


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_rows_in_a_second_month_make_a_date(policy):
    col = _schema(_day_numbers(2 * minimum(policy), True), policy, "day_num")
    assert col.logical_type.value == "datetime"


# The distinct-day guard (30 distinct valid dates) is a guard against chance with a wide
# margin, not a quantity of evidence that rows add: the margin absorbs the m - 1 rows taken
# away, and the kept distinct count needs 30 - (m - 1) (the release review's decision, 2026-11-28).

def _sparse_days(days: int, per_day: int, bulk: int = 0, months: int = 30) -> pl.DataFrame:
    """A whole-number column of ``days`` distinct valid dates (YYYYMMDD) spread over
    ``months`` months from 2019-01, each held by ``per_day`` rows, ``bulk`` more rows on the
    first day; the other rows empty (``N`` rows in all)."""
    month = np.arange(days) * months // days
    v = [int(20190000 + (2019 + m // 12 - 2019) * 10_000 + (m % 12 + 1) * 100 + 1 + d % 28)
         for d, m in enumerate(month)]
    vals = [x for x in v for _ in range(per_day)] + [v[0]] * bulk
    col = pl.Series("purch_dt", vals + [None] * (N - len(vals)), dtype=pl.Int64)
    return pl.DataFrame({"purch_dt": col, "noise": _noise()})


@pytest.mark.parametrize("policy", [*POLICIES, "research"])
def test_a_date_number_of_30_single_row_days_stays_a_date(policy):
    """30 distinct days of one row each (and a bulk day) were a date at c64073c under every
    policy; none is lost (the cost run's PURCH_DT: 31 distinct days, mostly single rows)."""
    for days, bulk in ((30, 0), (31, 262)):
        col = _schema(_sparse_days(days, 1, bulk), policy, "purch_dt")
        assert col.logical_type.value == "datetime", (days, bulk)


@pytest.mark.parametrize("policy", [*POLICIES, "research"])
def test_the_kept_distinct_days_need_30_less_m_minus_1(policy):
    """Days held by ``2 m`` rows each: a date from ``30 - (m - 1)`` distinct days (30, 21, 11
    under research, standard, strict), none with one day fewer."""
    need = 30 - (minimum(policy) - 1)
    per = 2 * minimum(policy)
    assert _schema(_sparse_days(need, per), policy, "purch_dt").logical_type.value == "datetime"
    assert _schema(_sparse_days(need - 1, per), policy, "purch_dt").logical_type.value \
        == "discrete"


def _new_days(policy: str, k: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``30 - m`` distinct days of ``2 m`` rows (one day short of the guard) and ``k`` rows
    more: on ``k`` new days in the plant, on the last held day in the control. (The new days
    follow the last held month: they are the largest values and enter by rank only.)"""
    m = minimum(policy)
    base = _sparse_days(30 - m, 2 * m)
    vals = base["purch_dt"].to_list()
    last = max(x for x in vals if x is not None)
    year, month = divmod(last // 100, 100)
    year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    new = [year * 10_000 + month * 100 + 1 + j for j in range(k)]
    empty = [i for i, x in enumerate(vals) if x is None][:k]
    plant, control = list(vals), list(vals)
    for i, a in zip(empty, new):
        plant[i], control[i] = a, last
    return (base.with_columns(pl.Series("purch_dt", plant, dtype=pl.Int64)),
            base.with_columns(pl.Series("purch_dt", control, dtype=pl.Int64)))


@pytest.mark.parametrize(("policy", "k"), FAST + SLOW)
def test_a_few_single_rows_on_new_days_make_no_date(policy, k):
    """The decision and what the schema stores of it (but the exact ``n_unique``, which the
    profiler stores as a stored count) are the control's: no date."""
    plant, control = _new_days(policy, k)
    a, b = _schema(plant, policy, "purch_dt"), _schema(control, policy, "purch_dt")
    assert a.model_copy(update={"n_unique": None}) == b.model_copy(update={"n_unique": None})
    assert b.logical_type.value == "discrete"


@pytest.mark.parametrize(("policy", "k"), [("standard", 9)])
def test_a_few_single_rows_on_new_days_by_full_content(policy, k):
    assert_plant_is_control(policy, *_new_days(policy, k))


# ------------------------------------------------- the evidence of an integer identifier (R1)

def _six_digit(k: int, how: str | None) -> pl.DataFrame:
    """Sorted distinct six-digit keys ``x_seq`` (identifier: monotone, fixed width). ``swap``:
    ``k`` adjacent pairs swapped; ``width``: the ``k`` smallest set to five digits (still
    monotone)."""
    v = np.sort(np.random.default_rng(41).choice(np.arange(100_000, 1_000_000), N,
                                                 replace=False)).astype(np.int64)
    if how == "swap":
        for j in range(k):
            i = 10 + 24 * j
            v[i], v[i + 1] = v[i + 1], v[i]
    elif how == "width":
        v[:k] = 10_000 + 100 * np.arange(k)
    return pl.DataFrame({"x_seq": v, "noise": _noise()})


@pytest.mark.parametrize(("policy", "k"), FAST + SLOW)
@pytest.mark.parametrize("how", ["swap", "width"])
def test_a_few_rows_take_no_evidence_from_an_identifier(policy, k, how):
    fc = assert_plant_is_control(policy, _six_digit(k, how), _six_digit(k, None))
    col = fc.manifest.columns[0]
    assert col.role.value == "identifier"
    assert col.notes == ["identifier (monotone sequence, fixed-width code)"]


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_rows_take_the_evidence(policy):
    m = minimum(policy)
    swap = _schema(_six_digit(2 * m, "swap"), policy, "x_seq")
    assert swap.notes == ["identifier (fixed-width code)"]
    width = _schema(_six_digit(2 * m, "width"), policy, "x_seq")
    assert width.role.value != "identifier"


# --------------------------------------------------------------- zip-like integers (R1, R5)

def _codes(k: int, how: str | None) -> pl.DataFrame:
    """200 sparse five-digit codes x 5 rows (``area``). ``six``: the ``k`` largest rows set
    to six digits; ``negative``: the ``k`` smallest negated (both enter by rank only)."""
    r = np.random.default_rng(51)
    codes = r.choice(np.arange(10_000, 100_000), 200, replace=False)
    v = r.permutation(np.repeat(codes, 5)).astype(np.int64)
    order = np.argsort(v, kind="stable")
    if how == "six":
        v[order[-k:]] = 123_456 + np.arange(k)
    elif how == "negative":
        v[order[:k]] *= -1
    return pl.DataFrame({"area": v, "noise": _noise()})


@pytest.mark.parametrize(("policy", "k"), FAST + SLOW)
@pytest.mark.parametrize("how", ["six", "negative"])
def test_a_few_rows_leave_zip_like_codes(policy, k, how):
    fc = assert_plant_is_control(policy, _codes(k, how), _codes(k, None),
                                 ignore=(*QUALITY, CALENDAR_WEEKS))
    assert any("zip codes" in x for x in fc.manifest.columns[0].notes)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("how", ["six", "negative"])
def test_2m_rows_are_no_zip_like_codes(policy, how):
    col = _schema(_codes(2 * minimum(policy), how), policy, "area")
    assert not any("zip codes" in x for x in col.notes)


# --------------------------------------------------------- the written form (R1 and R2)

def _widths(k: int, planted: bool) -> pl.DataFrame:
    """Numbers 1..400 kept as text, right-aligned to 6 characters; the plant writes ``k``
    rows right-aligned to 7."""
    x = np.random.default_rng(61).integers(1, 401, N)
    rows = set(rand_rows(N, k).tolist())
    v = [f"{x[i]:>7d}" if planted and i in rows else f"{x[i]:>6d}" for i in range(N)]
    return pl.DataFrame({"amount_txt": v, "noise": _noise()})


def _decimals(k: int, planted: bool) -> pl.DataFrame:
    """500 counts 100000..999999 with no decimals and 500 rates 1.0..9.9 with one; the plant
    writes ``k`` rates with two ("4.50")."""
    r = np.random.default_rng(62)
    big = r.integers(100_000, 1_000_000, 500)
    small = np.round(r.uniform(1.0, 9.9, 500), 1)
    rows = set(rand_rows(500, k).tolist())
    v = [str(int(b)) for b in big] + [
        f"{s:.2f}" if planted and i in rows else f"{s:.1f}" for i, s in enumerate(small)]
    return pl.DataFrame({"mixed_txt": v, "noise": _noise()})


@pytest.mark.parametrize(("policy", "k"), FAST + SLOW)
def test_a_few_wider_rows_keep_the_written_width(policy, k):
    fc = assert_plant_is_control(policy, _widths(k, True), _widths(k, False))
    assert fc.manifest.columns[0].pattern == "numeric_parse;w=6"


@pytest.mark.parametrize(("policy", "k"), FAST + SLOW)
def test_a_few_rows_with_a_decimal_more_keep_the_written_decimals(policy, k):
    fc = assert_plant_is_control(policy, _decimals(k, True), _decimals(k, False))
    assert fc.manifest.columns[0].pattern == "numeric_parse;d=0:1,5:0"


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_rows_decide_the_written_form(policy):
    m = minimum(policy)
    assert _schema(_widths(2 * m, True), policy, "amount_txt").pattern == "numeric_parse"
    assert _schema(_decimals(2 * m, True), policy, "mixed_txt").pattern == "numeric_parse"


# ------------------------------------------------------------------------------- research

@pytest.mark.parametrize("make", [_labels, _day_numbers, _widths, _decimals])
def test_research_reads_every_row(make):
    assert differences(fit("research", make(1, True)), fit("research", make(1, False)))


# ------------------------------------------- the support side of R1 (fewer than m rows for it)

def _width_rows(on: int, off: int) -> pl.DataFrame:
    """``on`` numbers right-aligned to 6 characters and ``off`` to 7."""
    return pl.DataFrame({"amount_txt": [f"{x:>6d}" for x in range(1, on + 1)]
                         + [f"{x:>7d}" for x in range(on + 1, on + off + 1)]})


@pytest.mark.parametrize("policy", POLICIES)
def test_a_width_needs_more_rows_than_m_anyway(policy):
    # numbers kept as text are read as numbers only above the category limit (50 labels):
    # a table of up to 2 m - 1 rows is a category, as at c64073c, and has no written form
    m = minimum(policy)
    for on, off in [(m - 1, 1), (5, 3), (m, m - 1)]:
        col = _schema(_width_rows(on, off), policy, "amount_txt")
        assert col.pattern is None and col.logical_type.value != "continuous"


@pytest.mark.parametrize("policy", POLICIES)
def test_fewer_than_m_negatives_beside_fewer_than_m_others_are_no_zip_codes(policy):
    m = minimum(policy)
    r = np.random.default_rng(1)
    for n_pos, n_neg in [(m - 1, 1), (5, 3)]:
        v = r.integers(10_000, 99_999, n_pos + n_neg)
        v[:n_neg] *= -1
        col = _schema(pl.DataFrame({"zip_code": v}), policy, "zip_code")
        assert not any("zip codes" in x for x in col.notes)        # as at c64073c
    # (a column of up to 2 m - 1 rows is a few-level integer before the zip-like test; with
    # 60 codes beside m - 1 negatives the m and more are for it)
    v = r.choice(np.arange(10_000, 99_999), 60 + m - 1, replace=False)
    v[: m - 1] *= -1
    col = _schema(pl.DataFrame({"zip_code": v}), policy, "zip_code")
    assert any("zip codes" in x for x in col.notes)


@pytest.mark.parametrize("policy", POLICIES)
def test_identifier_evidence_needs_more_rows_than_m_anyway(policy):
    # the evidence of an integer identifier is read from IDENTIFIER_MIN_ROWS (50) rows on:
    # a key column of fewer rows is no identifier, as at c64073c
    from ectype.profiling.structural import IDENTIFIER_MIN_ROWS
    assert IDENTIFIER_MIN_ROWS > 2 * minimum(policy) - 1
    v = np.sort(np.random.default_rng(3).choice(np.arange(100_000, 1_000_000), 2 * minimum(
        policy) - 1, replace=False))
    v[0] = 10_000
    assert _schema(pl.DataFrame({"x_seq": v}), policy, "x_seq").role.value == "feature"
