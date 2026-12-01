"""The time of day of timestamp columns (ADR-0018): detection, the maps, ties and sides,
time zones, numbers written as HHMM, the recorded specs, and what is stored."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.compiler.plan import compile_plan
from ectype.errors import FingerprintError
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ColumnSchema, IntradaySpec
from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.profiling import intraday as day
from ectype.types import LogicalType

S = day.US_PER_SECOND
D = day.US_PER_DAY
T0 = np.datetime64("2024-03-04T00:00:00", "us")          # a Monday


def _stamp(name: str = "t", tz: str | None = None) -> ColumnSchema:
    dtype = f"Datetime(time_unit='us', time_zone={tz!r})" if tz else \
        "Datetime(time_unit='us', time_zone=None)"
    return ColumnSchema(name=name, physical_dtype=dtype, logical_type=LogicalType.DATETIME,
                        datetime_unit="us", timezone=tz)


def _hhmm(name: str = "clock") -> ColumnSchema:
    return ColumnSchema(name=name, physical_dtype="Int64", logical_type=LogicalType.DISCRETE,
                        integer_valued=True)


def _us(days: np.ndarray, seconds: np.ndarray) -> np.ndarray:
    return (days.astype(np.int64) * D + seconds.astype(np.int64) * S
            + int(T0.astype(np.int64))).astype(np.float64)


def _working_day(r: np.random.Generator, n: int, heap: float = 0.0) -> np.ndarray:
    """Seconds of the day: two peaks (8:30 and 17:30), ``heap`` of them rounded to 15 min."""
    h = np.where(r.random(n) < 0.5, r.normal(8.5, 1.0, n), r.normal(17.5, 1.2, n))
    sec = np.clip(h * 3600, 0, 86_399).astype(np.int64)
    rounded = r.random(n) < heap
    return np.where(rounded, (np.rint(sec / 900) * 900).astype(np.int64) % 86_400, sec)


STAN = resolve_policy("standard")


# -- detection ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("seconds", "step"), [
    (lambda r, n: r.integers(0, 86_400, n), S),
    (lambda r, n: r.integers(0, 1_440, n) * 60, 60 * S),
    (lambda r, n: r.integers(0, 96, n) * 900, 900 * S),
    (lambda r, n: np.zeros(n, dtype=np.int64), D),
])
def test_step_is_the_coarsest_that_holds_on_every_row(seconds, step):
    r = np.random.default_rng(0)
    n = 3_000
    v = _us(r.integers(0, 200, n), seconds(r, n))
    found = day.detect_column(v, _stamp(), "us", STAN)
    assert found is not None and found.step == step
    assert found.date_only == (step == D)


def test_rows_off_the_step_give_the_finer_step_from_the_minimum():
    """Fewer rows than the policy minimum off the step do not decide it (ADR-0031): the
    minute stays the step; from the minimum (10 under standard) the second is."""
    r = np.random.default_rng(1)
    sec = r.integers(0, 1_440, 2_000) * 60
    days = r.integers(0, 50, 2_000)
    one = sec.copy()
    one[17] += 7
    found = day.detect_column(_us(days, one), _stamp(), "us", STAN)
    assert found is not None and found.step == 60 * S
    ten = sec.copy()
    ten[:10] += 7
    found = day.detect_column(_us(days, ten), _stamp(), "us", STAN)
    assert found is not None and found.step == S


def test_microsecond_timestamps_without_structure_get_nothing():
    r = np.random.default_rng(2)
    n = 5_000
    v = (int(T0.astype(np.int64)) + r.integers(0, 200 * D, n)).astype(np.float64)
    assert day.detect_column(v, _stamp(), "us", STAN) is None


def test_heaping_weights_are_recovered():
    r = np.random.default_rng(3)
    for share in (0.1, 0.3, 0.6):
        sec = _working_day(r, 20_000, heap=share)
        levels = [S, *[lv for lv in day.US_LEVELS if lv > S]]
        w = day.heap_weights(sec.astype(np.float64) * S, levels, 10)
        assert abs(w[levels.index(900 * S)] - share) < 0.02
        # on-the-hour rows of the 15-minute level are not attributed to the hour level
        assert w[levels.index(3_600 * S)] < 0.01


def test_no_heaping_on_smooth_seconds():
    r = np.random.default_rng(4)
    sec = _working_day(r, 20_000, heap=0.0)
    found = day.detect_column(_us(r.integers(0, 100, sec.size), sec), _stamp(), "us", STAN)
    assert found is not None and found.levels == []


def test_midnight_spike_is_a_heaping_level():
    r = np.random.default_rng(5)
    n = 10_000
    sec = _working_day(r, n)
    sec[r.random(n) < 0.05] = 0
    found = day.detect_column(_us(r.integers(0, 100, n), sec), _stamp(), "us", STAN)
    assert found is not None
    weights = dict(found.levels)
    assert abs(weights[D] - 0.05) < 0.01


def test_weekday_dependence_gives_seven_profiles():
    r = np.random.default_rng(6)
    n = 20_000
    days = r.integers(0, 365, n)
    weekend = np.mod(days + 4, 7) >= 5                    # T0 + day: day 5, 6 of a week
    sec = np.where(weekend, np.clip(r.normal(13.5, 2.0, n) * 3600, 0, 86_399),
                   _working_day(r, n)).astype(np.int64)
    found = day.detect_column(_us(days, sec), _stamp(), "us", STAN)
    assert found is not None and found.slots == 7 and found.profile is not None
    same = day.detect_column(_us(days, _working_day(r, n)), _stamp(), "us", STAN)
    assert same is not None and same.slots == 1


def test_uniform_day_has_no_profile():
    r = np.random.default_rng(7)
    n = 20_000
    sec = r.integers(0, 86_400, n) // 60 * 60
    found = day.detect_column(_us(r.integers(0, 100, n), sec), _stamp(), "us", STAN)
    assert found is not None and found.profile is None and found.step == 60 * S


# -- the clock ---------------------------------------------------------------------------------


def test_wall_clock_round_trip_and_daylight_saving():
    col = _stamp(tz="Europe/Berlin")
    utc = np.array([np.datetime64("2024-01-15T12:00:00", "us"),
                    np.datetime64("2024-07-15T12:00:00", "us")]).astype(np.int64)
    wall = day.to_clock(utc.astype(np.float64), col, "us")
    _, tod = day.split_day(wall, "us")
    assert list(tod / (3600 * S)) == [13.0, 14.0]       # UTC+1 in winter, UTC+2 in summer
    assert np.array_equal(day.from_clock(wall, col, "us"), utc.astype(np.float64))
    # 2024-03-31 02:30 does not exist in Berlin: it moves forward by an hour (03:30 CEST)
    gap = np.datetime64("2024-03-31T02:30:00", "us").astype(np.int64)
    back = day.from_clock(np.array([float(gap)]), col, "us")
    assert back[0] == np.datetime64("2024-03-31T01:30:00", "us").astype(np.int64)


def test_hhmm_clock():
    col = _hhmm()
    m = day.to_clock(np.array([0.0, 59.0, 1435.0, 2359.0, 1299.0, np.nan]), col, "hhmm")
    assert list(m[:4]) == [0.0, 59.0, 875.0, 1439.0]
    assert 779.0 < m[4] < 780.0 and np.isnan(m[5])     # an invalid "12:99" sits before 13:00
    back = day.from_clock(np.array([0.0, 875.0, 1439.0]), col, "hhmm")
    assert list(back) == [0.0, 1435.0, 2359.0]


def test_hhmm_detection_needs_valid_times_and_variety():
    r = np.random.default_rng(8)
    m = np.clip(r.normal(780, 200, 5_000), 0, 1439).astype(int)
    clock = (m // 60) * 100 + m % 60
    assert day.detect_column(clock.astype(float), _hhmm(), "hhmm", STAN) is not None
    plain = r.integers(0, 2_400, 5_000).astype(float)
    assert day.detect_column(plain, _hhmm(), "hhmm", STAN) is None
    few = np.array([0, 100, 200] * 1_000, dtype=float)
    assert day.detect_column(few, _hhmm(), "hhmm", STAN) is None


# -- placing rows ------------------------------------------------------------------------------


def _spec(**kw) -> IntradaySpec:
    base = {"column": "t", "unit": "us", "step": S}
    return IntradaySpec(**{**base, **kw})


def test_the_day_is_kept_and_the_step_holds():
    r = np.random.default_rng(9)
    n = 5_000
    v = (int(T0.astype(np.int64)) + r.integers(0, 50 * D, n)).astype(np.float64)
    grid = [round(x, 3) for x in np.linspace(0, 86_400, 201)]
    profile = np.zeros(96)
    profile[32:40] = 1 / 8                                # 08:00 to 10:00
    spec = _spec(step=60 * S, slots=1, bins=96, profile=[list(profile)], model=[grid])
    new = day.place(v, [], spec, r.random(n), r.random(n))
    assert np.array_equal(np.floor(new / D), np.floor(v / D))
    _, tod = day.split_day(new, "us")
    assert np.all(np.mod(tod, 60 * S) == 0)
    assert np.all((tod >= 8 * 3600 * S) & (tod < 10 * 3600 * S))


def test_heaping_levels_round_and_never_leave_the_day():
    r = np.random.default_rng(10)
    n = 20_000
    v = (int(T0.astype(np.int64)) + r.integers(0, 50 * D, n)).astype(np.float64)
    spec = _spec(levels=[[3_600 * S, 0.4], [D, 0.1]])
    new = day.place(v, [], spec, r.random(n), r.random(n))
    _, tod = day.split_day(new, "us")
    assert np.array_equal(np.floor(new / D), np.floor(v / D))
    on_hour = np.mod(tod, 3_600 * S) == 0
    assert abs(on_hour.mean() - (0.4 + 0.1 + 0.5 / 3600)) < 0.015
    # midnight gets half an hour of the hour level: 23:30 and later round down, not over
    assert abs((tod == 0).mean() - (0.1 + 0.4 / 48)) < 0.01


def test_ties_sides_and_the_base_move():
    """``end`` was computed as ``start + gap``: it first takes ``start``'s move along, a tie
    stays a tie, and a row after ``start`` stays strictly after it."""
    r = np.random.default_rng(11)
    n = 10_000
    start = (int(T0.astype(np.int64)) + r.integers(0, 30 * D, n)).astype(np.float64)
    gap = np.where(r.random(n) < 0.2, 0.0, r.integers(1, 1_800 * S, n).astype(np.float64))
    end = start + gap
    grid = [round(x, 3) for x in np.linspace(0, 86_400, 201)]
    profile = np.zeros(96)
    profile[70:80] = 0.1
    root = _spec(slots=1, bins=96, profile=[list(profile)], model=[grid])
    start2 = day.place(start, [], root, r.random(n), r.random(n))
    follow = _spec(column="end", anchors=["t"], base="t")
    end2 = day.place(end, [(start, start2)], follow, r.random(n), r.random(n),
                     carry=start2 - start)
    tie = gap == 0
    assert np.array_equal(end2[tie], start2[tie])
    assert np.all(end2[~tie] > start2[~tie])
    # the gap is kept up to the step (both are floored to whole seconds)
    assert np.max(np.abs((end2 - start2) - gap)[~tie]) <= S
    # a column with a map of its own still stays after its anchor
    own = _spec(column="end", anchors=["t"], base="t", slots=1, bins=96,
                profile=[list(np.full(96, 1 / 96))], model=[grid])
    end3 = day.place(end, [(start, start2)], own, r.random(n), r.random(n),
                     carry=start2 - start)
    assert np.array_equal(end3[tie], start2[tie]) and np.all(end3[~tie] > start2[~tie])


def test_nulls_stay_null():
    v = np.array([np.nan, float(T0.astype(np.int64)) + 123.0])
    new = day.place(v, [], _spec(), np.zeros(2), np.zeros(2))
    assert np.isnan(new[0]) and new[1] == float(T0.astype(np.int64))


# -- recorded specs ----------------------------------------------------------------------------


@pytest.mark.parametrize(("change", "words"), [
    ({"method": "nearest"}, "unknown method"),
    ({"unit": "ns"}, "unknown unit"),
    ({"step": 7}, "step"),
    ({"levels": [[7 * S, 0.5]]}, "heaping level"),
    ({"levels": [[60 * S, 0.7], [3_600 * S, 0.6]]}, "sum to more than 1"),
    ({"profile": [[1.0]], "bins": 96, "model": [[0.0, 1.0]]}, "profile rows"),
    ({"profile": [[1 / 24] * 24]}, "model grid"),
    ({"column": "nope"}, "not a column"),
    ({"anchors": ["t"]}, "anchors must be distinct"),
    ({"base": "u"}, "base"),
])
def test_check_rejects_what_it_does_not_understand(change, words):
    schemas = {"t": _stamp("t"), "u": _stamp("u")}
    spec = _spec(**{"bins": 24, "slots": 1, **change})
    problems = day.check_intraday([spec], schemas, ["t", "u"])
    assert any(words in p for p in problems), problems


def test_check_accepts_a_fitted_spec():
    grid = [float(x) for x in np.linspace(0, 86_400, 201)]
    spec = _spec(levels=[[900 * S, 0.3]], slots=1, bins=96,
                 profile=[[1 / 96] * 96], model=[grid])
    assert day.check_intraday([spec], {"t": _stamp()}, ["t"]) == []


# -- end to end --------------------------------------------------------------------------------


def _table(n: int = 6_000, seed: int = 12) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    days = r.integers(0, 120, n)
    sec = _working_day(r, n, heap=0.3)
    start = T0 + days.astype("timedelta64[D]") + sec.astype("timedelta64[s]")
    gap = r.gamma(2.0, 300.0, n).astype(np.int64) + 20
    return pl.DataFrame({
        "start": start.astype("datetime64[us]"),
        "end": (start + gap.astype("timedelta64[s]")).astype("datetime64[us]"),
        "booked": (T0 + r.integers(0, 365, n).astype("timedelta64[D]")).astype(
            "datetime64[us]"),
        "amount": np.round(r.lognormal(3.0, 1.0, n), 2),
    })


@pytest.fixture(scope="module")
def fitted() -> Fingerprint:
    return Profiler(seed=0).fit(_table())


def test_fit_records_specs_notes_and_diagnostics(fitted):
    m = fitted.manifest
    specs = {s.column: s for s in m.model.intraday}
    assert set(specs) == {"start", "end", "booked"}
    assert specs["booked"].step == D and not specs["booked"].profile
    assert specs["start"].step == S and specs["start"].profile and specs["start"].model
    assert dict((int(a), b) for a, b in specs["start"].levels).keys() == {900 * S}
    assert specs["end"].base == "start"
    names = [s.column for s in m.model.intraday]
    assert names.index("start") < names.index("end")
    notes = {c.name: " ".join(c.notes) for c in m.columns}
    assert "ADR-0018" in notes["start"] and "midnight" in notes["booked"]
    assert "ADR-0018" not in notes["amount"]
    assert {r["column"] for r in m.diagnostics["intraday"]["applied"]} >= {"start", "booked"}


def test_generated_values_keep_step_order_and_midnight(fitted):
    syn = Generator(fitted).generate(6_000, seed=1)
    assert (syn["booked"].dt.hour() == 0).all() and (syn["booked"].dt.minute() == 0).all()
    assert (syn["start"].dt.microsecond() == 0).all()
    assert (syn["end"] >= syn["start"]).all()
    quarter = ((syn["start"].dt.minute() % 15 == 0) & (syn["start"].dt.second() == 0)).mean()
    assert 0.25 < quarter < 0.36


def test_save_load_and_determinism(fitted, tmp_path):
    path = tmp_path / "t.dfp"
    fitted.save(str(path))
    again = Fingerprint.load(str(path))
    a = Generator(again).generate(2_000, seed=5)
    b = Generator(fitted).generate(2_000, seed=5)
    assert a.equals(b)
    assert compile_plan(again).intraday


def test_a_spec_this_engine_does_not_know_is_refused(fitted):
    fp = fitted.copy()
    first = fp.manifest.model.intraday[0]
    fp.manifest.model.intraday[0] = first.model_copy(update={"method": "nearest"})
    with pytest.raises(FingerprintError, match="unknown method"):
        compile_plan(fp)


@pytest.mark.parametrize("mode", ["off", "confirmed"])
def test_other_modes_detect_nothing(mode):
    fp = Profiler(seed=0, structure=mode).fit(_table(2_000))
    assert fp.manifest.model.intraday == []
    assert "intraday" not in fp.manifest.diagnostics


# -- disclosure --------------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["strict", "standard", "research"])
def test_stored_values_follow_the_policy(policy):
    """Every stored share stands for at least ``min_category_support`` rows (or is 0), the
    parts of the day are fixed and no finer than the policy's quantile resolution, and a
    heaping weight is the share of at least that many rows."""
    df = _table(8_000, seed=13)
    pol = resolve_policy(policy)
    fp = Profiler(seed=0, policy=policy).fit(df)
    m = max(1, pol.min_category_support)
    for spec in fp.manifest.model.intraday:
        n = df[spec.column].drop_nulls().len()
        for _, w in spec.levels:
            assert w * n >= m - 1e-6
        if not spec.profile:
            continue
        assert spec.bins in day.BIN_CHOICES and spec.bins <= pol.quantile_resolution
        if policy == "strict":
            assert spec.bins <= 48
        assert spec.slots == 1 or spec.slots == 7
        # rows per part of the source, measured the way the profile was built
        clock = day.to_clock(df[spec.column].cast(pl.Int64).cast(pl.Float64).to_numpy(),
                             fp.manifest.columns[[c.name for c in fp.manifest.columns]
                                                 .index(spec.column)], spec.unit)
        dd, tod = day.split_day(clock, spec.unit)
        if any(lv >= day.US_PER_DAY for lv, _ in spec.levels):
            dd, tod = dd[tod != 0], tod[tod != 0]
        parts = np.floor(tod / (day.US_PER_DAY / spec.bins)).astype(int)
        slot = np.mod(dd, 7).astype(int) if spec.slots > 1 else np.zeros(tod.size, int)
        for j, shares in enumerate(spec.profile):
            sel = slot == j
            counts = np.bincount(parts[sel], minlength=spec.bins)
            if sel.sum() < day.MIN_SLOT_ROWS:
                continue                                  # a thin slot stores the pooled shares
            for k, share in enumerate(shares):
                assert share == 0 or counts[k] >= m
        # the stored model grid is not a set of source values
        src = set(np.round(tod / day.US_PER_SECOND, 3).tolist())
        grid = {x for g in spec.model for x in g[1:-1]}
        assert len(grid & src) <= 0.2 * len(grid)


def test_synthetic_timestamps_match_train_no_more_than_holdout():
    """No generated timestamp equals a training one beyond chance: the rate of exact matches
    with the training rows is the rate with fresh rows from the same source."""
    full = _table(16_000, seed=14)
    train, hold = full.head(8_000), full.tail(8_000)
    fp = Profiler(seed=0).fit(train)
    syn = Generator(fp).generate(8_000, seed=2)
    for c in ("start", "end"):
        s = set(syn[c].cast(pl.Int64).to_list())
        to_train = np.mean([x in s for x in train[c].cast(pl.Int64).to_list()])
        to_hold = np.mean([x in s for x in hold[c].cast(pl.Int64).to_list()])
        assert to_train <= to_hold + 4 * np.sqrt(max(to_hold, 1e-4) / 8_000)


def test_parallel_generation_is_byte_identical(fitted, tmp_path):
    """Two uniform numbers per row and spec from the chunk's decode stream, rows placed
    independently: generating with workers writes the same bytes as generating in order."""
    from ectype.generation.parallel import generate_parallel

    path = tmp_path / "t.dfp"
    fitted.save(str(path))
    seq = tmp_path / "seq.parquet"
    par = tmp_path / "par.parquet"
    manifest = Generator.from_fingerprint(path).generate_to(seq, 5_000, 4, chunk_size=1_300)
    other = generate_parallel(path, 5_000, 4, chunk_size=1_300, workers=2, path=par)
    assert par.read_bytes() == seq.read_bytes()
    assert other.config_hash == manifest.config_hash
    out = pl.read_parquet(par)
    assert (out["start"].dt.microsecond() == 0).all() and (out["booked"].dt.hour() == 0).all()


def test_time_zones_daylight_saving_is_declined_utc_is_kept():
    """The weekly calendar reads a timestamp's days in UTC (ADR-0012). A column in a zone
    with daylight saving would have its time of day read on the local clock, and the two
    steps would disagree about the day: such a column is declined, with a note; a column in
    UTC (or naive) has UTC days on both sides and keeps its time of day."""
    r = np.random.default_rng(21)
    n = 8_000
    days = r.integers(0, 365, n)                                  # spans both DST changes
    workday = np.mod(days, 7) < 5                                 # T0 is a Monday
    days = np.where(workday, days, days - np.mod(days, 7) + r.integers(0, 5, n))
    sec = _working_day(r, n, heap=0.3)
    stamp = (T0 + days.astype("timedelta64[D]") + sec.astype("timedelta64[s]")).astype(
        "datetime64[us]")
    df = pl.DataFrame({"local": stamp, "utc": stamp, "x": r.normal(size=n)}).with_columns(
        pl.col("local").dt.replace_time_zone("Europe/Berlin", ambiguous="earliest",
                                             non_existent="null"),
        pl.col("utc").dt.replace_time_zone("UTC"))
    df = df.drop_nulls()
    fp = Profiler(seed=0).fit(df)
    m = fp.manifest
    specs = {s.column: s for s in m.model.intraday}
    assert "local" not in specs and "utc" in specs
    assert specs["utc"].step == S and specs["utc"].profile
    notes = {c.name: " ".join(c.notes) for c in m.columns}
    assert "Europe/Berlin" in notes["local"] and "not restored" in notes["local"]
    declined = [x for x in m.diagnostics["intraday"]["not_selected"] if x["column"] == "local"]
    assert declined and declined[0]["time_zone"] == "Europe/Berlin"
    assert {c.column for c in m.model.calendars} >= {"local", "utc"}
    syn = Generator(fp).generate(n, seed=3)
    assert syn.schema == df.schema
    # the calendar still holds the working week in UTC days for both columns
    for c in ("local", "utc"):
        utc_day = np.floor(syn[c].dt.epoch("us").to_numpy() / D).astype(int)
        assert np.mean(np.isin(np.mod(utc_day, 7), [2, 3])) < 0.03   # Saturday, Sunday
    assert (syn["utc"].dt.microsecond() == 0).all()
    quarter = ((syn["utc"].dt.minute() % 15 == 0) & (syn["utc"].dt.second() == 0)).mean()
    assert 0.25 < quarter < 0.36
    # a spec for a zoned column (written by hand) is refused at compile time
    bad = fp.copy()
    bad.manifest.model.intraday.append(specs["utc"].model_copy(update={"column": "local"}))
    with pytest.raises(FingerprintError, match="time zone"):
        compile_plan(bad)


def test_profile_report_shows_the_time_of_day(fitted):
    """The column card of a timestamp says what its time of day keeps and draws the hours
    of its day (ADR-0018); a date stored as a timestamp says midnight."""
    from ectype.reporting import adapter
    from ectype.reporting.render import render

    view = adapter.build_view(fitted)
    start = view.column("start")
    assert start is not None and start.time_of_day is not None
    t = start.time_of_day
    assert t.step == 1.0 and not t.date_only and len(t.hour_shares) == 24
    assert abs(sum(t.hour_shares) - 1) < 1e-6 and max(t.hour_shares) > 2 / 24
    assert [lv for lv, _ in t.heaping] == [900.0]
    booked = view.column("booked")
    assert booked is not None and booked.time_of_day is not None and booked.time_of_day.date_only
    end = view.column("end")
    assert end is not None and end.time_of_day is not None and end.time_of_day.follows == "start"
    assert not view.all_unread()
    html = render(view)
    assert "Time of day: every value on whole seconds" in html
    assert "rounded to 15 minutes" in html and "rows per hour" in html
    assert "every value is at midnight" in html
