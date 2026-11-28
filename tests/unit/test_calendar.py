"""The weekly pattern of date columns (format 0.4, ADR-0012): detection, the transport kernel,
moving rows with their anchors, compilation and the format path, and what the scenario
operations make of a calendar."""

from __future__ import annotations

import hashlib
import json
import warnings
import zipfile

import numpy as np
import polars as pl
import pytest

from ectype.cli import main as cli
from ectype.compiler.plan import compile_plan
from ectype.errors import FingerprintError
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import (
    CalendarSpec,
    ColumnSchema,
    Manifest,
    OrderingSpec,
    TransformSpec,
)
from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.profiling import calendar as cal
from ectype.profiling.calendar import (
    PERIOD,
    US_PER_DAY,
    apply_calendars,
    check_calendars,
    plan_calendars,
    slots,
    snap,
    transport,
    weekly_evidence,
)
from ectype.scenarios import merge, mutate
from ectype.types import LogicalType

N = 4000
#: day numbers mod 7 of Monday to Friday (1970-01-01 was a Thursday)
WORK = np.array([0, 1, 4, 5, 6])
DAY = int(US_PER_DAY)


def _working(n: int, seed: int = 0, lo: int = 15000, hi: int = 20000) -> np.ndarray:
    r = np.random.default_rng(seed)
    return 7 * r.integers(lo // 7, hi // 7, n) + r.choice(WORK, n)


def _shares(values, scale: float = 1.0) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return np.bincount(slots(v, scale), minlength=PERIOD) / v.size


def _dates(days: np.ndarray) -> pl.Series:
    return pl.Series(np.asarray(days, dtype=np.int64).astype(np.int32)).cast(pl.Date)


def _d(df: pl.DataFrame, col: str) -> np.ndarray:
    s = df[col]
    return (s.cast(pl.Int32) if s.dtype == pl.Date else s).cast(pl.Int64).to_numpy()


def _generate(fp: Fingerprint, n: int = N, seed: int = 1, *, calendars: bool = True,
              intraday: bool = True) -> pl.DataFrame:
    gen = Generator(fp)
    if not calendars:
        gen.encoder.calendars = []
    if not intraday:                    # the time-of-day step of ADR-0018, which runs next
        gen.encoder.intraday = []
    return gen.generate(n, seed=seed)


# ---------------------------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------------------------


def _traps() -> dict[str, tuple[np.ndarray, float, bool, str]]:
    r = np.random.default_rng(0)
    n = 20_000
    days = r.integers(10_000, 20_000, n)
    work = _working(n)
    return {
        "uniform days": (days, 1.0, False, "no slot is 2% off"),
        "working days": (work, 1.0, True, ""),
        "working days, 300 rows": (work[:300], 1.0, True, ""),
        "working days, 150 rows": (work[:150], 1.0, False, "needs 200 rows"),
        "timestamps on working days": (work * US_PER_DAY + r.integers(0, DAY, n), US_PER_DAY,
                                       True, ""),
        # a trend over the range is not a weekly pattern (each row is compared with its week)
        "exponential counts": (np.floor(r.exponential(60, n)), 1.0, False, "no slot is 2% off"),
        # a heap on one value is in one half of the weeks only
        "zero-inflated amounts": (np.where(r.random(n) < 0.3, 0, np.round(r.gamma(2, 300, n))),
                                  1.0, False, "not significant in both halves"),
        "heaps at 180 and 365": (np.where(r.random(n) < 0.5, 180, np.where(
            r.random(n) < 0.2, 365, np.round(r.gamma(2, 150, n)))), 1.0, False,
            "even and odd weeks disagree"),
        "multiples of 100": (100 * np.round(r.gamma(2, 30, n)), 1.0, False, "no slot is 2% off"),
        "products": (np.round(r.lognormal(3, 0.5, n)) * (r.poisson(4, n) + 1), 1.0, False,
                     "even and odd weeks disagree"),
        "ages": (np.round(r.normal(40, 12, n)), 1.0, False, "26 distinct weeks"),
        "identifiers": (r.integers(10**9, 10**10, n), 1.0, False, "no slot is 2% off"),
        # durations heaped at whole weeks do repeat every seven: the data says so
        "whole weeks": (np.where(r.random(n) < 0.4, 7 * r.integers(1, 60, n),
                                 r.integers(1, 420, n)), 1.0, True, ""),
    }


@pytest.mark.parametrize("name", list(_traps()))
def test_weekly_evidence(name):
    values, scale, expected, reason = _traps()[name]
    ev = weekly_evidence(np.asarray(values, dtype=np.float64), scale)
    assert ev["detected"] is expected, ev
    if expected:
        assert ev["deviation"] >= cal.MIN_DEVIATION and ev["agreement"] >= cal.MIN_AGREEMENT
        assert max(ev["pvalues"]) < cal.MAX_PVALUE
    else:
        assert reason in ev["reason"]


def test_weekly_evidence_ignores_nulls_and_needs_values():
    v = np.concatenate([_working(2000).astype(np.float64), np.full(500, np.nan)])
    assert weekly_evidence(v)["detected"] and weekly_evidence(v)["rows"] == 2000
    assert weekly_evidence(np.full(10, np.nan)) == {"detected": False, "rows": 0, "weeks": 0,
                                                    "reason": "no values"}


def test_the_thresholds_are_what_the_documentation_says():
    assert (cal.MIN_ROWS, cal.MIN_WEEKS, cal.MIN_DEVIATION, cal.MAX_PVALUE,
            cal.MIN_AGREEMENT) == (200, 26, 0.02, 1e-3, 0.8)
    assert (cal.PERIOD, cal.METHODS, cal.SIM_ROWS) == (7, ("transport",), 20_000)


def test_a_profile_never_stores_a_share_of_too_few_rows():
    work = _working(3000)
    for policy_name in ("strict", "standard", "research"):
        policy = resolve_policy(policy_name)
        k = policy.min_category_support
        rare = 15_003 + 7 * np.arange(max(k - 1, 1))          # Saturdays: one row too few
        enough = 15_004 + 7 * np.arange(k)                    # Sundays: just enough
        profile = cal._profile(np.concatenate([work, rare, enough]).astype(np.float64), 1.0,
                               policy)
        assert profile.sum() == pytest.approx(1.0)
        assert profile[3] > 0 and (profile[2] == 0.0 or k == 1), policy_name
        assert np.all(profile[WORK] > 0.15)


def test_only_columns_of_days_are_looked_at():
    r = np.random.default_rng(1)
    work = _working(N)
    df = pl.DataFrame({
        "d": _dates(work),
        "n": work,                                            # day numbers
        "f": work + 0.5 * (r.random(N) < 0.5),                # not whole numbers
        "s": [f"k{v % 7}" for v in work],                     # a categorical
        "u": r.integers(15_000, 20_000, N),
    })
    from ectype.profiling.structural import profile_structure
    cols = profile_structure(df, policy="standard")
    found, diag = cal.detect_calendars(df, cols, "standard")
    assert sorted(found) == ["d", "n"]
    assert [r_["column"] for r_ in diag["applied"]] == ["d", "n"] and diag["not_selected"] == []
    assert np.allclose(found["d"], found["n"]) and found["d"][2] == found["d"][3] == 0.0


# ---------------------------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------------------------


def test_transport_moves_as_few_rows_as_little_as_possible():
    uniform = np.full(7, 1 / 7)
    work = np.array([0.2, 0.2, 0.0, 0.0, 0.2, 0.2, 0.2])
    k = transport(uniform, work)
    assert np.allclose(k.sum(axis=1), 1.0) and np.allclose(uniform @ k, work)
    # the working days keep every row; Saturday and Sunday go to the days next to them
    assert all(k[j, j] == 1.0 for j in WORK)
    assert k[2, 2] == 0 and k[3, 3] == 0
    assert k[2, 1] > 0 and k[3, 4] > 0 and k[2, 1] == pytest.approx(0.4)
    # nothing to do: nothing moves (a slot that is neither produced nor used points at the
    # nearest used one, should a row ever turn up there)
    k = transport(work, work)
    assert np.allclose(k[np.ix_(WORK, WORK)], np.eye(5)) and k[2, 1] == 1.0 and k[3, 4] == 1.0
    assert np.allclose(transport(uniform, uniform), np.eye(7))
    # an uneven profile: slots with too many rows give up exactly their surplus
    uneven = np.array([0.122, 0.130, 0.002, 0.006, 0.236, 0.345, 0.159])
    k = transport(uniform, uneven)
    assert np.allclose(uniform @ k, uneven) and np.all(k >= 0)
    assert np.allclose(np.diag(k), np.minimum(1.0, uneven / uniform))
    # a slot the model never produces: its row keeps the rows it could get, or sends them on
    k = transport(np.array([0.5, 0.5, 0, 0, 0, 0, 0]), np.array([0.5, 0.25, 0, 0, 0, 0, 0.25]))
    assert k[6, 6] == 1.0 and k[3].sum() == 1.0 and k[3, 3] == 0.0
    assert np.allclose(np.array([0.5, 0.5, 0, 0, 0, 0, 0]) @ k, [0.5, 0.25, 0, 0, 0, 0, 0.25])


# ---------------------------------------------------------------------------------------------
# moving rows
# ---------------------------------------------------------------------------------------------

#: every weekend row goes to the nearest working day; nothing else moves
_TO_WORK = transport(np.full(7, 1 / 7), np.array([0.2, 0.2, 0.0, 0.0, 0.2, 0.2, 0.2]))
_WORK_PROFILE = np.array([0.2, 0.2, 0.0, 0.0, 0.2, 0.2, 0.2])


def test_snap_puts_rows_on_the_profile_by_the_shortest_move():
    r = np.random.default_rng(0)
    v = r.integers(15_000, 16_000, 5000).astype(np.float64)
    v[::50] = np.nan
    out = snap(v, [], _TO_WORK, _WORK_PROFILE, 1.0, r.random(v.size))
    ok = np.isfinite(v)
    assert np.array_equal(np.isnan(out), ~ok)
    assert np.all(np.isin(slots(out[ok]), WORK))
    assert np.max(np.abs(out[ok] - v[ok])) <= 3
    on = np.isin(slots(v[ok]), WORK)
    assert np.array_equal(out[ok][on], v[ok][on])                 # a working day stays
    assert np.allclose(_shares(out), _WORK_PROFILE, atol=0.02)


def test_snap_keeps_ties_and_sides_of_every_anchor():
    r = np.random.default_rng(1)
    n = 6000
    base = r.integers(15_000, 16_000, n).astype(np.float64)
    gap = np.where(r.random(n) < 0.4, 0, r.integers(-3, 9, n)).astype(np.float64)
    target = base + gap
    u = r.random((2, n))
    base_new = snap(base, [], _TO_WORK, _WORK_PROFILE, 1.0, u[0])
    for carry in (None, base_new - base):
        out = snap(target, [(base, base_new)], _TO_WORK, _WORK_PROFILE, 1.0, u[1], carry)
        assert np.array_equal(np.sign(out - base_new), np.sign(target - base))
        assert np.mean(out == base_new) == np.mean(gap == 0) > 0.3
        assert np.mean(np.isin(slots(out), WORK)) > 0.999
        if carry is not None:
            # with its base's move taken along a row moves three days at most on its own
            assert np.max(np.abs(out - (target + carry))[gap != 0]) <= 7
            assert np.mean(out - base_new == gap) > 0.6
    # a null anchor ties nothing, and a null value stays null
    hole = base.copy()
    hole[:100] = np.nan
    out = snap(target, [(hole, hole)], _TO_WORK, _WORK_PROFILE, 1.0, u[1])
    assert np.all(np.isin(slots(out[:100]), WORK))
    target[:10] = np.nan
    assert np.all(np.isnan(snap(target, [(base, base_new)], None, None, 1.0, u[1])[:10]))


def test_a_row_that_cannot_go_where_the_kernel_sends_it_takes_the_nearest_allowed_day():
    friday = 15_002.0                                          # day number 15002 is a Friday
    assert slots(np.array([friday]))[0] == 1
    # the day after a Friday is sent back to the Friday, which is its base: it takes Monday
    out = snap(np.array([friday + 1]), [(np.array([friday]), np.array([friday]))], _TO_WORK,
               _WORK_PROFILE, 1.0, np.array([0.0]))
    assert out[0] == friday + 3
    # the day before a Monday, with the Monday as its upper anchor: back to the Friday
    monday = friday + 3
    out = snap(np.array([monday - 1]), [(np.array([monday]), np.array([monday]))], _TO_WORK,
               _WORK_PROFILE, 1.0, np.array([0.999]))
    assert out[0] == friday
    # between two anchors that have closed up no day is left: the row gives way to the one
    # that moved, by the smallest shift
    lo, hi = np.array([friday]), np.array([friday + 2])
    out = snap(np.array([friday + 1]), [(lo, lo), (hi, lo + 1)], _TO_WORK, _WORK_PROFILE, 1.0,
               np.array([0.5]))
    assert out[0] == friday
    # without a kernel a row stays unless an anchor moved past it
    v, a = np.array([100.0, 100.0]), np.array([99.0, 99.0])
    out = snap(v, [(a, np.array([99.0, 101.0]))], None, None, 1.0, np.zeros(2))
    assert out.tolist() == [100.0, 102.0]


def test_snap_moves_timestamps_by_whole_days():
    r = np.random.default_rng(2)
    v = (r.integers(15_000, 16_000, 3000) * DAY + r.integers(0, DAY, 3000)).astype(np.float64)
    out = snap(v, [], _TO_WORK, _WORK_PROFILE, US_PER_DAY, r.random(v.size))
    assert np.all((out - v) % DAY == 0) and np.max(np.abs(out - v)) <= 3 * DAY
    assert np.all(np.isin(slots(out, US_PER_DAY), WORK))


def test_rows_are_moved_independently_of_their_chunk():
    r = np.random.default_rng(3)
    n = 2000
    base = r.integers(15_000, 16_000, n).astype(np.float64)
    target = base + r.integers(0, 5, n)
    u = r.random(n)
    whole = snap(target, [(base, base + 1)], _TO_WORK, _WORK_PROFILE, 1.0, u)
    for part in (slice(0, 700), slice(700, n)):
        assert np.array_equal(snap(target[part], [(base[part], base[part] + 1)], _TO_WORK,
                                   _WORK_PROFILE, 1.0, u[part]), whole[part])


def _schema(name: str, **kw) -> ColumnSchema:
    return ColumnSchema(**{"name": name, "logical_type": LogicalType.DATETIME,
                           "physical_dtype": "Date", "is_date": True, **kw})


def test_apply_calendars_draws_the_same_numbers_whatever_the_frame_holds():
    schemas = {c: _schema(c) for c in ("a", "b")}
    specs = [CalendarSpec(column="a", profile=list(_WORK_PROFILE), kernel=_TO_WORK.tolist()),
             CalendarSpec(column="b", anchors=["a"], base="a")]
    days = np.arange(15_000, 15_700)
    df = pl.DataFrame({"a": _dates(days), "b": _dates(days + 2)})
    one, two = np.random.default_rng(5), np.random.default_rng(5)
    full = apply_calendars(df, specs, schemas, one)
    part = apply_calendars(df.select("b"), specs, schemas, two)
    assert one.random() == two.random()
    assert part.equals(df.select("b"))                         # its anchor is not there
    assert np.all(np.isin(_d(full, "a") % 7, WORK))
    assert np.array_equal(_d(full, "b") - _d(full, "a"), np.full(days.size, 2))
    assert full.schema == df.schema
    # no calendar, no draw; and no generator given is a fixed stream, not an error
    three = np.random.default_rng(5)
    assert apply_calendars(df, [], schemas, three) is df and three.random() == \
        np.random.default_rng(5).random()
    assert apply_calendars(df, specs, schemas).equals(apply_calendars(df, specs, schemas))


# ---------------------------------------------------------------------------------------------
# planning and validation
# ---------------------------------------------------------------------------------------------


def _difference(target: str, base: str, sign: int = 1) -> TransformSpec:
    return TransformSpec(kind="difference", target=target, inputs=[base], params={
        "latent": f"__delta__{target}", "sign": sign, "unit": "d", "latent_type": "discrete"})


def test_plan_calendars_orders_anchors_first_and_closes_over_tied_columns():
    transforms = [_difference("issue", "applied"), _difference("done", "issue"),
                  _difference("other_end", "other"),
                  TransformSpec(kind="identity", target="total", inputs=["p", "q"],
                                params={"op": "+"})]
    orderings = [OrderingSpec(target="status", lower=["issue"], upper=["limit"])]
    columns = ["done", "status", "issue", "applied", "limit", "other", "other_end", "p", "q",
               "total", "lonely"]
    plan = plan_calendars(["applied", "status", "lonely", "p"], transforms, orderings, columns)
    assert plan == [
        ("applied", [], None), ("lonely", [], None),
        ("issue", ["applied"], "applied"),         # no profile of its own: follows its base
        ("done", ["issue"], "issue"),
        ("status", ["issue", "limit"], None),      # bounded by, not computed from
    ]
    # the other chain has no weekly column, and a column of an identity never moves
    assert plan_calendars(["total", "q"], transforms, orderings, columns) == []
    # a target with a profile whose base has none is not carried by it
    assert plan_calendars(["issue"], transforms, orderings, columns)[0] == (
        "issue", ["applied"], None)


def test_check_calendars_names_what_it_does_not_understand():
    schemas = {"a": _schema("a"), "b": _schema("b"),
               "t": _schema("t", physical_dtype="Datetime(time_unit='us', time_zone=None)",
                            is_date=False),
               "f": ColumnSchema(name="f", logical_type=LogicalType.CONTINUOUS,
                                 physical_dtype="Float64"),
               "c": ColumnSchema(name="c", logical_type=LogicalType.CATEGORICAL,
                                 physical_dtype="String")}
    made = ["a", "b", "t", "f", "c"]
    good = {"column": "a", "profile": list(_WORK_PROFILE), "kernel": _TO_WORK.tolist()}

    def problems(*specs: dict) -> list[str]:
        return check_calendars([CalendarSpec(**s) for s in specs], schemas, made)

    assert problems(good, {"column": "b", "anchors": ["a"], "base": "a"}) == []
    assert problems({"column": "t", "unit": "us"}) == []
    assert problems({"column": "f", "unit": "num", "anchors": []}) == []     # follows only
    assert "unknown method 'jitter'" in problems({**good, "method": "jitter"})[0]
    assert "period 24 is not understood" in problems({**good, "period": 24})[0]
    assert "more than one calendar" in problems(good, good)[0]
    assert "not a column the model generates" in problems({**good, "column": "nope"})[0]
    assert "not a column the model generates" in check_calendars(
        [CalendarSpec(**good)], schemas, ["b"])[0]
    assert "unit 'us' does not match" in problems({**good, "unit": "us"})[0]
    assert "does not match" in problems({"column": "c"})[0]
    assert "not whole days" in problems({**good, "column": "f", "unit": "num"})[0]
    assert "profile must be 7 shares" in problems({**good, "profile": [0.5, 0.5]})[0]
    assert "profile must be 7 shares" in problems({**good, "profile": [1.0] * 7})[0]
    bad = _TO_WORK.tolist()
    bad[0] = [0.5] * 7
    assert "kernel must be a 7 x 7 table" in problems({**good, "kernel": bad})[0]
    assert "kernel must be a 7 x 7 table" in problems({**good, "kernel": bad[:6]})[0]
    assert "needs its profile" in problems({"column": "a", "kernel": _TO_WORK.tolist()})[0]
    assert "anchors must be distinct" in problems({**good, "anchors": ["a"]})[0]
    assert "anchor 'nope' is not a column" in problems({**good, "anchors": ["nope"]})[0]
    assert "another value domain" in problems({**good, "anchors": ["t"]})[0]
    assert "must be one of the anchors" in problems({**good, "base": "b"})[0]
    assert "runs later" in problems({"column": "b", "anchors": ["a"]}, good)[0]


def test_a_chain_rooted_at_its_last_date_is_fitted_like_any_other():
    """The planner may write ``issue = expires - gap`` and ``applied = issue - gap`` (ADR-0009,
    addendum). A calendar only sees anchors, so the direction makes no difference: the root
    moves first, every other date takes its base's move along and keeps its side of it."""
    r = np.random.default_rng(4)
    n = 20_000
    transforms = [_difference("issue", "expires", -1), _difference("applied", "issue", -1)]
    plan = plan_calendars(["applied", "issue", "expires"], transforms, [],
                          ["applied", "issue", "expires"])
    assert plan == [("expires", [], None), ("issue", ["expires"], "expires"),
                    ("applied", ["issue"], "issue")]
    # what a model without calendars generates: smooth over the week, half the rows tied
    expires = r.integers(15_000, 19_000, n)
    issue = expires - np.where(r.random(n) < 0.9, 180, r.integers(1, 400, n))
    issue[:20] = expires[:20] + r.integers(1, 30, 20)             # a few rows out of order
    applied = issue - np.where(r.random(n) < 0.5, 0, r.integers(1, 60, n))
    sim = pl.DataFrame({"applied": _dates(applied), "issue": _dates(issue),
                        "expires": _dates(expires)})
    schemas = {c: _schema(c) for c in sim.columns}
    profiles = {"applied": np.array([0.2, 0.2, 0.0, 0.0, 0.2, 0.2, 0.2]),
                "issue": np.array([0.21, 0.19, 0.0, 0.0, 0.19, 0.2, 0.21]),
                "expires": np.array([0.16, 0.16, 0.04, 0.04, 0.16, 0.2, 0.24])}
    specs, diag = cal.fit_calendars(sim, plan, profiles, schemas, "standard",
                                    np.random.default_rng(0))
    assert [(c.column, c.anchors, c.base) for c in specs] == [
        ("expires", [], None), ("issue", ["expires"], "expires"),
        ("applied", ["issue"], "issue")]
    assert check_calendars(specs, schemas, sim.columns) == []
    out = apply_calendars(sim, specs, schemas, np.random.default_rng(1))
    for col, want in profiles.items():
        assert np.max(np.abs(_shares(_d(out, col)) - want)) < 0.02, col
        assert np.max(np.abs(np.asarray(diag[col]["achieved"]) - want)) < 0.01, col
        assert np.max(np.abs(_d(out, col) - _d(sim, col))) <= 13
    for lo, hi in (("issue", "expires"), ("applied", "issue")):
        assert np.array_equal(np.sign(_d(out, hi) - _d(out, lo)), np.sign(_d(sim, hi) - _d(sim, lo)))
    assert np.mean(_d(out, "applied") == _d(out, "issue")) == pytest.approx(0.5, abs=0.02)
    assert np.sum(_d(out, "issue") > _d(out, "expires")) == 20
    # the 180-day gap survives where neither end had to move: most rows
    assert np.mean(_d(out, "expires") - _d(out, "issue") == 180) > 0.55


# ---------------------------------------------------------------------------------------------
# end to end: a column that only follows, timestamps, the container
# ---------------------------------------------------------------------------------------------


def _visits(seed: int = 1, n: int = N) -> pl.DataFrame:
    """``start`` on working days; ``end`` 1 to 56 days later, any day of the week."""
    r = np.random.default_rng(seed)
    start = _working(n, seed=seed)
    return pl.DataFrame({"start": _dates(start), "end": _dates(start + r.integers(1, 57, n)),
                         "x": r.normal(size=n)})


@pytest.fixture(scope="module")
def fp() -> Fingerprint:
    return Profiler(seed=0).fit(_visits())


def test_a_column_tied_to_a_calendar_follows_it(fp):
    model = fp.manifest.model
    assert [(t.target, t.inputs) for t in model.transforms] == [("end", ["start"])]
    start, end = model.calendars
    assert (start.column, start.anchors, start.base, len(start.kernel)) == ("start", [], None, 7)
    # ``end`` has no weekly profile: no kernel, it takes the move of its base along
    assert (end.column, end.anchors, end.base, end.kernel, end.profile) == (
        "end", ["start"], "start", [], [])
    diag = fp.manifest.diagnostics["calendars"]
    assert [r["column"] for r in diag["applied"]] == ["start"]
    assert [r["column"] for r in diag["following"]] == ["end"]
    syn, plain = _generate(fp), _generate(fp, calendars=False)
    real = _visits()
    assert np.max(np.abs(_shares(_d(syn, "start")) - _shares(_d(real, "start")))) < 0.03
    assert _shares(_d(plain, "start"))[2:4].sum() > 0.2 > 0.01 > _shares(_d(syn, "start"))[2:4].sum()
    # every gap is exactly what the model generated, and ``end`` is still any day of the week
    assert np.array_equal(_d(syn, "end") - _d(syn, "start"), _d(plain, "end") - _d(plain, "start"))
    assert np.max(np.abs(_shares(_d(syn, "end")) - 1 / 7)) < 0.03
    assert syn["x"].equals(plain["x"])


def test_a_column_of_an_identity_never_moves():
    """``total = days + extra`` must stay true: a day-number column that takes part in an
    identity keeps the values the model drew, weekly profile or not."""
    r = np.random.default_rng(7)
    days = _working(N, seed=7)
    extra = r.integers(100, 5000, N) * 7                      # keeps the weekday of ``days``
    df = pl.DataFrame({"days": days, "extra": extra, "total": days + extra,
                       "x": r.normal(size=N)})
    f = Profiler(seed=0, constraints=["total == days + extra"]).fit(df)
    assert [(t.kind, t.target) for t in f.manifest.model.transforms] == [("identity", "total")]
    assert f.manifest.model.calendars == []
    diag = f.manifest.diagnostics["calendars"]
    assert diag["applied"] == []
    assert {r_["column"] for r_ in diag["not_selected"]} >= {"days"}
    assert all("identity" in r_["reason"] for r_ in diag["not_selected"]
               if r_["column"] in ("days", "total"))
    syn = Generator(f).generate(N, seed=1)
    assert (syn["total"] == syn["days"] + syn["extra"]).all()


def test_timestamps_get_a_calendar_of_whole_days():
    r = np.random.default_rng(0)
    opened = _working(N) * DAY + r.integers(8 * 3600, 18 * 3600, N) * 1_000_000
    closed = opened + (r.exponential(30 * 3600, N) * 1e6).astype(np.int64)
    slot = (closed // DAY) % 7                          # a weekend closing waits for Monday
    closed = np.where(slot == 2, closed + 2 * DAY, np.where(slot == 3, closed + DAY, closed))
    df = pl.DataFrame({"opened": pl.Series(opened).cast(pl.Datetime("us")),
                       "closed": pl.Series(closed).cast(pl.Datetime("us")),
                       "x": r.normal(size=N)})
    f = Profiler(seed=0).fit(df)
    assert [(c.column, c.unit, c.base) for c in f.manifest.model.calendars] == [
        ("opened", "us", None), ("closed", "us", "opened")]
    # (the calendar alone: the time-of-day step after it maps the time of day, and keeps the
    # day the calendar chose, which the shares below check with both steps)
    syn = _generate(f, intraday=False)
    plain = _generate(f, calendars=False, intraday=False)
    both = _generate(f)
    assert syn.schema == df.schema == both.schema
    for col in ("opened", "closed"):
        assert np.max(np.abs(_shares(_d(both, col), US_PER_DAY)
                             - _shares(_d(df, col), US_PER_DAY))) < 0.03
        new, old = _d(syn, col), _d(plain, col)
        assert np.all((new - old) % DAY == 0)            # the time of day is not touched
        assert np.max(np.abs(new - old)) <= 6 * DAY
        assert np.max(np.abs(_shares(new, US_PER_DAY) - _shares(_d(df, col), US_PER_DAY))) < 0.03
        assert _shares(old, US_PER_DAY)[2:4].sum() > 0.2
    assert np.array_equal(np.sign(_d(syn, "closed") - _d(syn, "opened")),
                          np.sign(_d(plain, "closed") - _d(plain, "opened")))


def test_generation_is_deterministic_and_complete_does_not_move_rows(fp):
    gen = Generator(fp)
    a = gen.generate(1000, seed=3, chunk_size=256)
    assert Generator(fp).generate(1000, seed=3, chunk_size=256).equals(a)
    assert not gen.generate(1000, seed=4, chunk_size=256).equals(a)
    # the hard-constraint check on decoded rows runs the transforms, never the calendars
    assert not gen.rejection_mask(a.select("start", "end", "x")).any()
    assert gen.encoder.complete(a.select("start", "end", "x")).equals(a.select("start", "end", "x"))


def _edit_manifest(src, dst, edit):
    with zipfile.ZipFile(src) as zf:
        files = {n: zf.read(n) for n in zf.namelist() if n != "checksums.sha256"}
    m = json.loads(files["manifest.json"])
    edit(m)
    files["manifest.json"] = json.dumps(m).encode()
    lines = [f"{hashlib.sha256(d).hexdigest()}  {n}" for n, d in sorted(files.items())]
    files["checksums.sha256"] = ("\n".join(lines) + "\n").encode()
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zf:
        for n in sorted(files):
            zf.writestr(n, files[n])
    return dst


def test_round_trip_and_older_files(tmp_path, fp):
    path = fp.save(tmp_path / "v.dfp")
    loaded = Fingerprint.load(path)
    assert loaded.manifest.fingerprint_version == "0.5.0"
    assert loaded.manifest.model.calendars == fp.manifest.model.calendars
    assert loaded.content_hash() == fp.content_hash()
    assert Generator(loaded).generate(500, seed=9).equals(Generator(fp).generate(500, seed=9))

    # a file written before calendars existed has no such field: it loads, and generates what
    # this fingerprint generates before its calendars run
    def without(m):
        del m["model"]["calendars"]

    old = _edit_manifest(path, tmp_path / "old.dfp", without)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain = Fingerprint.load(old)
    assert plain.manifest.model.calendars == []
    assert Generator(plain).generate(500, seed=9).equals(_generate(fp, 500, 9, calendars=False))

    # a manifest that declares a version before 0.4 cannot carry calendars
    bad = _edit_manifest(path, tmp_path / "bad.dfp",
                         lambda m: m.__setitem__("fingerprint_version", "0.3.0"))
    with pytest.raises(FingerprintError, match=r"model.calendars requires fingerprint_version "
                                               r">= 0\.4"):
        Fingerprint.load(bad)
    with pytest.raises(ValueError, match="model.calendars requires fingerprint_version >= 0.4"):
        Manifest.model_validate({**fp.manifest.model_dump(mode="json"),
                                 "fingerprint_version": "0.3.5"})


def test_compilation_rejects_a_calendar_it_does_not_understand(fp):
    def edited(i: int, **kw) -> Fingerprint:
        other = fp.copy()
        cals = list(other.manifest.model.calendars)
        cals[i] = cals[i].model_copy(update=kw)
        other.manifest.model.calendars = cals
        return other

    assert [c["column"] for c in compile_plan(fp).describe()["calendars"]] == ["start", "end"]
    with pytest.raises(FingerprintError, match="period 24 is not understood"):
        compile_plan(edited(0, period=24))
    with pytest.raises(FingerprintError, match="unknown method 'nearest'"):
        Generator(edited(0, method="nearest"))
    with pytest.raises(FingerprintError, match="not a column the model generates by decoding"):
        compile_plan(edited(1, column="x_missing"))
    with pytest.raises(FingerprintError, match="anchor 'x' has another value domain"):
        compile_plan(edited(1, anchors=["x"], base=None))


def test_inspect_lists_the_calendars(tmp_path, fp, capsys):
    assert cli(["inspect", str(fp.save(tmp_path / "v.dfp"))]) == 0
    out = capsys.readouterr().out
    assert "Calendars" in out and "shares by day number mod 7" in out
    assert "end:  follows its anchors only  tied to start" in out


# ---------------------------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------------------------


def test_mutate_keeps_the_calendars(fp):
    out = mutate(fp, shift={"start": 2.0}, n_sample=2000).fingerprint
    assert out.manifest.model.calendars == fp.manifest.model.calendars
    syn, base = Generator(out).generate(N, seed=2), Generator(fp).generate(N, seed=2)
    # shifted by two days, and still on working days
    assert _d(syn, "start").mean() - _d(base, "start").mean() == pytest.approx(2.0, abs=0.5)
    assert _shares(_d(syn, "start"))[2:4].sum() < 0.01
    assert (_d(syn, "end") > _d(syn, "start")).mean() > 0.99


def test_merge_keeps_a_calendar_every_component_has(fp):
    other = Profiler(seed=1).fit(_visits(seed=5))
    merged = merge([fp, other], [0.5, 0.5], n_sample=2000)
    start, end = merged.manifest.model.calendars
    assert (start.column, end.column, end.base, end.kernel) == ("start", "end", "start", [])
    mean = 0.5 * np.asarray(fp.manifest.model.calendars[0].kernel) \
        + 0.5 * np.asarray(other.manifest.model.calendars[0].kernel)
    assert np.allclose(start.kernel, mean)
    notes = merged.diagnostics["scenario"]["notes"]
    assert any("calendar(s) every component has are kept" in n for n in notes)
    syn = Generator(merged).generate(N, seed=3)
    assert _shares(_d(syn, "start"))[2:4].sum() < 0.01
    assert (_d(syn, "end") >= _d(syn, "start")).all()
    # a component without one: the mixture does not restore the pattern for all its rows;
    # the component that has one restores it in its own rows, and the notes say so
    plain = Profiler(seed=1, structure="off").fit(_visits(seed=5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mixed = merge([fp, plain], [0.5, 0.5], n_sample=2000)
    assert mixed.manifest.model.calendars == []
    assert any("restored in the rows of the components that have one" in n
               for n in mixed.diagnostics["scenario"]["notes"])
