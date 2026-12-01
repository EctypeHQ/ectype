"""One rule for relationships that hold on all but a few rows (ADR-0015).

The rule itself (``ectype.profiling.tolerance``), and then every feature that uses it on
fabricated data with 0 %, 0.3 %, 0.7 %, 1.5 % and 5 % of dirty rows, once with the dirt isolated
and once with it systematic: computed columns, sums, orderings and entity groups must all adopt
and refuse at the same places.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import resolve_policy, stored_rate
from ectype.fingerprint.schema import SuggestedConstraint
from ectype.profiler import Profiler
from ectype.profiling import entity, functional, structure, sums, tolerance
from ectype.profiling.entity import plan_entities
from ectype.profiling.functional import detect_functions
from ectype.profiling.structural import profile_structure
from ectype.profiling.structure import plan_structure
from ectype.profiling.sums import plan_sums, sum_hold, sum_text
from ectype.profiling.tolerance import (
    DENSE_RATE,
    DIRTY,
    MIN_DENSE_ROWS,
    STRAY,
    Context,
    Isolation,
    Verdict,
    dirty_limit,
    judge,
    scattered,
    stray_limit,
)

STANDARD = resolve_policy("standard")
N = 6000
RATES = (0.0, 0.003, 0.007, 0.015, 0.05)
PATTERNS = ("isolated", "systematic")
CASES = [(rate, pattern) for rate in RATES for pattern in PATTERNS]


def expected(rate: float, pattern: str) -> bool:
    """What the rule says: stray rows anywhere, more only when they are isolated."""
    return rate <= STRAY or (rate <= DIRTY and pattern == "isolated")


# ---------------------------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------------------------


def test_every_feature_uses_the_same_numbers():
    assert (STRAY, DIRTY) == (0.005, 0.02)
    assert functional.MAX_EXCEPTIONS is tolerance.STRAY
    assert sums.MAX_VIOLATION is tolerance.STRAY
    assert structure.AUTO_MAX_VIOLATION is tolerance.STRAY
    assert (entity.MAX_EXCEPTIONS, entity.MAX_DIRTY, entity.MIN_CONSISTENT_KEYS) == (
        tolerance.STRAY, tolerance.DIRTY, tolerance.CONSISTENT_KEYS)


def test_limits():
    assert (stray_limit(199), stray_limit(200), stray_limit(10_000)) == (0, 1, 50)
    # below 200 rows no exception is tolerated, isolated or not
    assert (dirty_limit(199), dirty_limit(200), dirty_limit(10_000)) == (0, 4, 200)


def test_judge_tiers():
    yes, no = (lambda: Isolation(True)), (lambda: Isolation(False, "all in one office"))
    assert judge(0, 1000, no).tier == "exact"
    assert judge(5, 1000, no).tier == "stray"                 # wherever they are
    assert judge(6, 1000, yes).tier == "isolated"
    assert judge(20, 1000, yes).tier == "isolated"
    assert judge(6, 1000, no).tier == "systematic"
    assert judge(6, 1000).tier == "too_many"                  # no test: the stray limit only
    assert judge(21, 1000, yes).tier == "too_many"
    assert judge(1, 150, yes).tier == "too_many"              # a small table: none tolerated
    assert [judge(e, 1000, yes).holds for e in (0, 5, 20, 21)] == [True, True, True, False]


def test_the_isolation_test_runs_only_between_the_two_limits():
    calls = []

    def test() -> Isolation:
        calls.append(1)
        return Isolation(True)

    for exc in (0, 3, 50, 201, 5000):
        judge(exc, 10_000, test)
    assert calls == []
    judge(51, 10_000, test)
    assert calls == [1]


def test_verdict_reasons_and_records():
    v = judge(12, 1000, lambda: Isolation(False, "8 in one office", {"dense_share": 0.67}))
    assert not v.holds and v.near_miss
    assert v.reason("break it") == ("12 of 1000 rows break it (more than 0.5%), and they are "
                                    "not isolated: 8 in one office")
    assert v.record(STANDARD) == {"exception_rate": 0.012, "tolerance": "systematic",
                                  "isolation": {"dense_share": 0.67}}
    assert judge(30, 1000).reason() == "30 of 1000 rows break it (more than 2%)"
    assert "none is tolerated in fewer than 200 rows" in judge(1, 150).reason()
    assert judge(3, 1000).reason() == ""
    assert not judge(60, 1000).near_miss                      # above 5 %: not worth reporting
    assert judge(0, 1000).record(STANDARD) == {"exception_rate": 0.0, "tolerance": "exact"}


def test_notes_say_the_rate_the_tier_and_what_generation_does():
    # the share is a stored count over the rows (ADR-0031) and the rows are not quoted: 3 of
    # 1,000 is none, 12 is stored as 10 and 40 as 40
    assert tolerance.note(judge(3, 1000), STANDARD, breaks="break the sum") == ""
    isolated = tolerance.note(judge(12, 1000, lambda: Isolation(True)), STANDARD,
                              breaks="are out of order", reproduced=True)
    assert isolated == ("1.00% of the source rows are out of order (isolated dirty rows); "
                        "about that share is reproduced")
    assert tolerance.note(judge(0, 1000), STANDARD, breaks="break it") == ""
    declared = tolerance.note(Verdict("declared", 40, 1000), STANDARD, breaks="break it")
    assert declared == "4.00% of the source rows break it; they are not reproduced"


def _mask(n: int, rows: np.ndarray) -> np.ndarray:
    out = np.zeros(n, dtype=bool)
    out[rows] = True
    return out


def test_scattered_dirt_is_isolated_at_every_tolerated_rate():
    """Random rows at 2 % put next to none of the exceptions into a dense stretch."""
    n, worst = 20_000, 0.0
    for seed in range(20):
        r = np.random.default_rng(seed)
        exc = _mask(n, r.choice(n, int(DIRTY * n), replace=False))
        found = scattered(exc, ranges={"x": r.normal(size=n), "ties": r.integers(0, 5, n)},
                          levels={"c": r.integers(0, 40, n), "id": r.integers(0, 2000, n)},
                          flags=(["rare"], (r.random((n, 1)) < 0.03)))
        assert found.isolated
        worst = max(worst, found.evidence["dense_share"])
    assert worst < 0.05


def test_dirt_gathered_in_a_stretch_a_category_a_flag_or_the_empty_cells_is_systematic():
    r = np.random.default_rng(1)
    n, k = 20_000, 150                                        # 0.75 %
    x = r.normal(size=n)
    cat = r.integers(0, 30, n)
    # the largest values of a column
    top = _mask(n, np.argsort(x)[-k:])
    found = scattered(top, ranges={"x": x}, levels={"c": cat})
    assert not found.isolated and found.evidence == {"dense_share": 1.0,
                                                     "column": "the values of 'x'"}
    assert "100% of them lie where at least 25% of the rows break it" in found.detail
    # one placeholder value (a tie group in which most rows are exceptions)
    y = np.round(r.uniform(1, 100, n), 1)
    rows = r.choice(n, k, replace=False)
    y[rows] = 0.0
    assert not scattered(_mask(n, rows), ranges={"y": y}).isolated
    # one small category
    office = cat.copy()
    office[rows] = 99
    assert scattered(_mask(n, rows), levels={"office": office}).evidence["column"] == (
        "the categories of 'office'")
    # the empty cells of a column, numeric or not
    gone = x.copy()
    gone[rows] = np.nan
    assert not scattered(_mask(n, rows), ranges={"gone": gone}).isolated
    codes = cat.copy()
    codes[rows] = -1
    assert not scattered(_mask(n, rows), levels={"c": codes}).isolated
    # a condition some rows meet
    assert not scattered(_mask(n, rows), flags=(["has a fee"], _mask(n, rows)[:, None])).isolated
    # a block of consecutive rows of the table
    block = _mask(n, np.arange(5000, 5000 + k))
    assert scattered(block).evidence["column"] == "the order of the rows"
    # half of them in a pattern is enough, a third is not
    half = _mask(n, np.r_[np.argsort(x)[-k // 2:], r.choice(n // 2, k // 2, replace=False)])
    third = _mask(n, np.r_[np.argsort(x)[-k // 3:], r.choice(n // 2, 2 * k // 3, replace=False)])
    assert not scattered(half, ranges={"x": x}).isolated
    assert scattered(third, ranges={"x": x}).isolated


def test_a_dense_place_needs_enough_rows_and_a_high_enough_rate():
    n = 10_000
    cat = np.arange(n) % 50                                   # 200 rows per category
    few = _mask(n, np.flatnonzero(cat == 3)[:MIN_DENSE_ROWS - 1])
    assert scattered(few, levels={"c": cat}).isolated         # fewer than five rows: no pattern
    below = int(DENSE_RATE * 200) - 1
    rows = np.r_[np.flatnonzero(cat == 3)[:below], np.flatnonzero(cat == 4)[:below]]
    assert scattered(_mask(n, rows), levels={"c": cat}).isolated          # 24.5 % of a category
    rows = np.r_[np.flatnonzero(cat == 3)[:below + 1], np.flatnonzero(cat == 4)[:below + 1]]
    assert not scattered(_mask(n, rows), levels={"c": cat}).isolated      # 25 %


def test_scope_limits_the_rows_that_count():
    r = np.random.default_rng(2)
    n = 8000
    x = r.normal(size=n)
    scope = x > 0
    exc = _mask(n, r.choice(np.flatnonzero(scope), 60, replace=False))
    assert scattered(exc, scope=scope, ranges={"x": x}).isolated
    # the same rows are a stretch of x once the rows outside the scope are counted
    exc_out = _mask(n, np.argsort(x)[:60])
    assert scattered(exc_out, scope=scope, ranges={"x": x}).evidence["dense_share"] == 0.0


def test_context_reads_the_table():
    r = np.random.default_rng(3)
    n = 3000
    df = pl.DataFrame({
        "amount": np.round(r.gamma(2.0, 50.0, n), 2),
        "when": [dt.date(2022, 1, 1) + dt.timedelta(days=int(v)) for v in r.integers(0, 700, n)],
        "office": r.choice(["north", "south", "east"], n),
        "flag": r.random(n) < 0.3,
        "id": [f"k{i}" for i in range(n)],
    })
    ctx = Context(df, profile_structure(df, policy="standard"), STANDARD)
    assert ctx.range("amount") is not None and ctx.range("when") is not None
    assert ctx.range("office") is None and ctx.level("amount") is None
    assert set(ctx.level("office").tolist()) == {0, 1, 2}
    assert ctx.level("id") is None                            # an identifier is not a feature
    late = df["when"].to_numpy() >= np.sort(df["when"].to_numpy())[-40]
    found = ctx.scattered(late)                               # every feature column is looked at
    assert not found.isolated and found.evidence["column"] == "the values of 'when'"
    south = _mask(n, r.choice(np.flatnonzero(df["office"].to_numpy() == "south"), 400,
                              replace=False))
    assert ctx.scattered(south, ["amount"]).evidence["column"] == "the categories of 'office'"


# ---------------------------------------------------------------------------------------------
# fabricated tables: a share of dirty rows, isolated or systematic
# ---------------------------------------------------------------------------------------------


def _dirty_rows(r: np.random.Generator, n: int, rate: float) -> np.ndarray:
    return np.sort(r.choice(n, size=round(rate * n), replace=False))


def _office(r: np.random.Generator, n: int, rows: np.ndarray, pattern: str) -> np.ndarray:
    """A category column; with ``systematic`` dirt the dirty rows are one office of their own."""
    office = r.choice([f"office {i}" for i in range(12)], n)
    if pattern == "systematic":
        office[rows] = "annex"
    return office


def _calendar_table(rate: float, pattern: str, seed: int = 0) -> pl.DataFrame:
    """A date and its year. Dirty rows carry the next year: scattered, or (systematic) the
    latest dates of the table, as if the year were a fiscal one from some day on."""
    r = np.random.default_rng(seed)
    days = r.integers(0, 2000, N)
    k = round(rate * N)
    rows = np.argsort(days, kind="stable")[N - k:] if pattern == "systematic" else \
        _dirty_rows(r, N, rate)
    when = np.datetime64("2018-03-01") + days.astype("timedelta64[D]")
    year = when.astype("datetime64[Y]").astype(int) + 1970
    year[rows] += 1
    return pl.DataFrame({"when": when, "yr": year, "amount": np.round(r.gamma(2, 40, N), 2),
                         "office": r.choice([f"office {i}" for i in range(12)], N)})


def _band_table(rate: float, pattern: str, seed: int = 0) -> pl.DataFrame:
    """An amount and its band. Dirty rows carry another band: scattered, or (systematic) all
    in one office that bands its own way."""
    r = np.random.default_rng(seed)
    value = np.round(np.exp(r.normal(9, 1.5, N)), 2)
    band = np.select([value < 1000, value < 25000], ["A", "B"], "C")
    rows = _dirty_rows(r, N, rate)
    band[rows] = np.where(band[rows] == "A", "B", "A")
    return pl.DataFrame({"value": value, "band": band, "office": _office(r, N, rows, pattern),
                         "x": r.normal(size=N)})


def _sum_table(rate: float, pattern: str, seed: int = 0, where: str = "range") -> pl.DataFrame:
    """``total = a + b + c``. Dirty rows have a total that is off: scattered, or (systematic)
    the largest totals of the table (a fee above a threshold) or one office."""
    r = np.random.default_rng(seed)
    parts = r.poisson([40.0, 25.0, 8.0], (N, 3)) * r.integers(1, 6, (N, 1))
    total = parts.sum(axis=1)
    k = round(rate * N)
    rows = np.sort(np.argsort(total, kind="stable")[N - k:]) \
        if (pattern, where) == ("systematic", "range") else _dirty_rows(r, N, rate)
    total = total.copy()
    total[rows] += r.integers(1, 9, rows.size)
    return pl.DataFrame({"total": total, "a": parts[:, 0], "b": parts[:, 1], "c": parts[:, 2],
                         "office": _office(r, N, rows, pattern if where == "category"
                                           else "isolated"),
                         "x": np.round(r.normal(50, 10, N), 2)})


def _order_table(rate: float, pattern: str, seed: int = 0) -> pl.DataFrame:
    """``start <= end``. Dirty rows are out of order: scattered typing errors, or
    (systematic) a placeholder end of zero."""
    r = np.random.default_rng(seed)
    start = np.round(r.uniform(10, 100, N), 2)
    end = np.round(start + r.gamma(2.0, 3.0, N), 2)
    rows = _dirty_rows(r, N, rate)
    end[rows] = 0.0 if pattern == "systematic" else np.round(
        start[rows] - r.uniform(1, 30, rows.size), 2)
    return pl.DataFrame({"start": start, "end": end, "x": r.normal(size=N),
                         "office": r.choice([f"office {i}" for i in range(12)], N)})


def _entity_table(rate: float, pattern: str, seed: int = 0) -> pl.DataFrame:
    """Orders that repeat a shop and its street. Dirty rows carry another street: (isolated)
    a few shops have a second address on part of their rows, or (systematic) two rows of as
    many shops as the dirt reaches, the way a relationship that is only statistical leaks."""
    r = np.random.default_rng(seed)
    k = 150
    w = 1.0 / np.arange(1, k + 1) ** 0.8
    shop = r.choice(k, N, p=w / w.sum())
    street = np.array([f"{i} road" for i in range(k)])[shop]
    budget = round(rate * N)
    count = np.bincount(shop, minlength=k)
    kept = [s for s in np.argsort(-count, kind="stable") if 20 <= count[s] < 400]
    per_shop = (lambda c: 2) if pattern == "systematic" else (lambda c: int(0.4 * c))
    for s in (kept if pattern == "systematic" else kept[::-1]):
        take = min(per_shop(count[s]), budget)
        if take < 2:
            break
        rows = np.flatnonzero(shop == s)[:take]
        street[rows] = f"{s} annex" if pattern == "isolated" else \
            [f"{(s + 1 + i) % k} road" for i in range(take)]
        budget -= take
    return pl.DataFrame({"shop": [f"{7 * s:06d}" for s in shop], "shop_street": street,
                         "basket": np.round(r.gamma(2.0, 20.0, N), 2),
                         "channel": r.choice(["web", "store", "phone"], N)})


def _functions(df: pl.DataFrame) -> tuple[dict[str, functional.FunctionSpec], dict]:
    found, diag = detect_functions(df, profile_structure(df, policy="standard"), "standard")
    return {f.column: f for f in found}, diag


# ---------------------------------------------------------------------------------------------
# the four features, at the same places
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rate, pattern", CASES)
def test_computed_column_of_a_date(rate, pattern):
    found, diag = _functions(_calendar_table(rate, pattern))
    assert ("yr" in found) is expected(rate, pattern)
    if "yr" in found:
        [rec] = [r for r in diag["applied"] if r["column"] == "yr"]
        assert rec["exception_rate"] == pytest.approx(rate, abs=2e-4)
        assert rec["tolerance"] == ("exact" if rate == 0 else "stray" if rate <= STRAY
                                    else "isolated")
        shown = stored_rate(rate, N, STANDARD)              # a stored count (ADR-0031)
        assert (f"{shown:.2%}" in found["yr"].note(STANDARD)) is (rate > 0)
    elif rate <= tolerance.NEAR_MISS:
        [miss] = [r for r in diag["not_selected"] if r["column"] == "yr"]
        assert ("not isolated" in miss["reason"]) is (rate <= DIRTY)
        if rate <= DIRTY:
            assert "the values of 'when'" in miss["reason"]


@pytest.mark.parametrize("rate, pattern", CASES)
def test_computed_band_of_an_amount(rate, pattern):
    found, diag = _functions(_band_table(rate, pattern))
    assert ("band" in found) is expected(rate, pattern)
    if "band" not in found and rate <= DIRTY:
        [miss] = [r for r in diag["not_selected"] if r["column"] == "band"]
        assert "the categories of 'office'" in miss["reason"]


@pytest.mark.parametrize("where", ["range", "category"])
@pytest.mark.parametrize("rate, pattern", CASES)
def test_sum(rate, pattern, where):
    df = _sum_table(rate, pattern, where=where)
    specs, diag = plan_sums(df, profile_structure(df, policy="standard"), "standard")
    texts = [sum_text(s) for s in specs]
    assert ("total = a + b + c" in texts) is expected(rate, pattern)
    if texts:
        [rec] = diag["applied"]
        assert rec["violation_rate"] == pytest.approx(rate, abs=2e-4)
        assert rec["tolerance"] == ("exact" if rate == 0 else "stray" if rate <= STRAY
                                    else "isolated")
    elif rate <= DIRTY:           # (at 5 % the search itself no longer finds the sum)
        [miss] = [r for r in diag["not_selected"] if r["sum"] == "total = a + b + c"]
        assert miss["tolerance"] == "systematic"
        assert ("the values of 'total'" if where == "range"
                else "the categories of 'office'") in miss["reason"]


@pytest.mark.parametrize("rate, pattern", CASES)
def test_ordering(rate, pattern):
    df = _order_table(rate, pattern)
    suggestion = SuggestedConstraint(id="c_1", expression="start <= end", family="ordering",
                                     support=N, violations=0, confidence=1.0,
                                     confidence_label="high")
    plan = plan_structure(df, profile_structure(df, policy="standard"), "standard", [],
                          [suggestion] if rate == 0 else [])
    assert (len(plan.transforms) == 1) is expected(rate, pattern)
    if plan.transforms:
        [t] = plan.transforms
        [rec] = plan.diagnostics["applied"]
        assert (t.target, t.inputs) == ("end", ["start"])
        # the out-of-order rows are part of the model: the gap keeps its sign
        assert bool(t.params.get("signed")) is (rate > 0)
        if rate > 0:
            assert rec["violation_rate"] == pytest.approx(rate, abs=2e-4)
            assert rec["tolerance"] == ("stray" if rate <= STRAY else "isolated")
            assert f"{stored_rate(rate, N, STANDARD):.2%}" in plan.notes["end"]
            assert "about that share is reproduced" in plan.notes["end"]
    elif rate <= DIRTY:
        [miss] = [r for r in plan.diagnostics["not_selected"]
                  if r["expression"] == "start <= end"]
        assert miss["tolerance"] == "systematic" and "the values of 'end'" in miss["reason"]


@pytest.mark.parametrize("rate, pattern", CASES)
def test_entity_group(rate, pattern):
    df = _entity_table(rate, pattern)
    cols = profile_structure(df, policy="standard",
                             overrides={"shop_street": {"logical_type": "categorical"}})
    plan = plan_entities(df, cols, STANDARD)
    groups = {t.key: [a.column for a in t.attributes] for t in plan.tables}
    assert ("shop_street" in groups.get("shop", [])) is expected(rate, pattern)
    if "shop" in groups:
        [rec] = plan.diagnostics["applied"][0]["attributes"]
        assert rec["exception_rate"] == pytest.approx(rate, abs=1.5e-3)
        assert rec["tolerance"] == ("exact" if rate == 0 else "stray" if rate <= STRAY
                                    else "isolated")
        assert ("source rows hold another value" in plan.notes["shop_street"]) is (rate > 0)
    elif rate <= DIRTY:
        [miss] = [r for r in plan.diagnostics["not_selected"]
                  if (r["key"], r["attribute"]) == ("shop", "shop_street")]
        assert "not confined to a few keys" in miss["reason"]


# ---------------------------------------------------------------------------------------------
# the case that asked for the rule: a five-part sum that holds on 99.3 % of the rows
# ---------------------------------------------------------------------------------------------


def _valuation(seed: int = 0, n: int = 8000, dirty: float = 0.007) -> pl.DataFrame:
    """A valuation and the five amounts it is made of; ``dirty`` of the rows that have a
    valuation carry one that is not their sum (a digit keyed twice, a line left out)."""
    r = np.random.default_rng(seed)
    kind = r.choice(["new", "addition", "repair", "demolition"], n, p=[.3, .3, .3, .1])
    scale = np.select([kind == "new", kind == "addition", kind == "repair"],
                      [80_000, 25_000, 6_000], 2_000)
    parts = np.round(r.gamma(1.5, 1.0, (n, 5)) * scale[:, None]
                     * np.array([0.5, 0.2, 0.15, 0.1, 0.05]))
    parts[r.random((n, 5)) < np.array([0.02, 0.2, 0.3, 0.5, 0.7])] = 0.0
    total = parts.sum(axis=1)
    have = np.flatnonzero(total > 0)
    rows = r.choice(have, size=round(dirty * have.size), replace=False)
    wrong = total.copy()
    wrong[rows] = np.round(total[rows] * r.choice([0.1, 0.5, 1.1, 2.0, 10.0], rows.size)) + 1
    return pl.DataFrame({
        "kind": kind, "valuation": wrong.astype(np.int64),
        "building": parts[:, 0].astype(np.int64), "electrical": parts[:, 1].astype(np.int64),
        "mechanical": parts[:, 2].astype(np.int64), "plumbing": parts[:, 3].astype(np.int64),
        "other_work": parts[:, 4].astype(np.int64),
        "floor_area": np.round(r.gamma(2.0, 900.0, n)),
    })


VALUATION = "valuation = building + electrical + mechanical + plumbing + other_work"


def test_a_five_part_sum_that_holds_on_99_3_percent_of_the_rows_is_adopted():
    df = _valuation()
    specs, diag = plan_sums(df, profile_structure(df, policy="standard"), "standard")
    assert [sum_text(s) for s in specs] == [VALUATION]
    [rec] = diag["applied"]
    assert 0.006 < rec["violation_rate"] < 0.008 and rec["tolerance"] == "isolated"
    assert rec["isolation"]["dense_share"] < 0.1
    assert diag["thresholds"]["max_dirty_rate"] == DIRTY
    # ... and refused when the same rows are one kind of permit: there the rule is another
    kind = df["kind"].to_numpy().copy()
    total = df.select(pl.sum_horizontal("building", "electrical", "mechanical", "plumbing",
                                        "other_work")).to_series().to_numpy()
    kind[df["valuation"].to_numpy() != total] = "revision"
    specs, diag = plan_sums(df.with_columns(pl.Series("kind", kind)),
                            profile_structure(df, policy="standard"), "standard")
    assert specs == []
    [miss] = [r for r in diag["not_selected"] if r["sum"] == VALUATION]
    assert miss["tolerance"] == "systematic" and "the categories of 'kind'" in miss["reason"]


def test_a_part_the_sum_leaves_out_is_not_dirt():
    """Rows that break ``total = a + b + c`` because a fourth, rarely filled column belongs to
    the sum are a rule, however few they are."""
    r = np.random.default_rng(4)
    df = _sum_table(0.0, "isolated")
    fee = np.where(r.random(N) < 0.012, r.integers(1, 9, N), 0)
    # too rare to be a part of its own under a strict support, frequent enough to matter
    wide = df.with_columns((pl.col("total") + pl.Series(fee)).alias("total"),
                           pl.Series("fee", fee))
    specs, diag = plan_sums(wide, profile_structure(wide, policy="standard"), "standard")
    assert [sum_text(s) for s in specs] == ["total = a + b + c + fee"]
    cols = [c for c in profile_structure(wide, policy="standard")]
    strict = resolve_policy("strict").model_copy(update={"min_category_support": 200})
    specs, diag = plan_sums(wide, cols, strict)
    assert specs == []
    [miss] = [r for r in diag["not_selected"] if r["sum"] == "total = a + b + c"]
    assert miss["tolerance"] == "systematic" and "'fee'" in miss["reason"]


def test_the_fingerprint_says_what_was_found_and_generation_follows_the_rule():
    df = _valuation()
    fp = Profiler(seed=1, suggest_constraints=False).fit(df)
    [spec] = fp.manifest.model.sums
    assert sum_text(spec) == VALUATION
    notes = {c.name: " ".join(c.notes) for c in fp.manifest.columns}
    computed = [c for c in notes if "detected sum" in notes[c]]
    assert computed
    for name in computed:
        assert "source rows break the sum (isolated dirty rows); they are not reproduced" \
            in notes[name]
        assert "0.7" in notes[name]
    from ectype.generation.generator import Generator

    out = Generator.from_fingerprint(fp).generate(4000, seed=2)
    schemas = {c.name: c for c in fp.manifest.columns}
    rows, held = sum_hold(out, spec, schemas)
    assert held == rows > 0                                  # the exceptions are dropped
    rows, held = sum_hold(df, spec, schemas)
    assert 0.99 < held / rows < 0.995                        # ... which the source had
