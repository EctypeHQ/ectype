"""Generated dates keep the weekly pattern of their column (ADR-0012).

A fabricated permit table reproduces what a real one showed. Five dates, all on working days
with a few exceptions, each with a weekly profile of its own (the share of rows per weekday):

* ``applied`` over 1980..2026;
* ``issue = applied + gap``: half of the gaps are zero, the others land on a working day;
* ``completed`` and ``expires`` relative to ``issue`` (``expires`` mostly 180 days later, moved
  to a working day, with more weekend rows than the others);
* ``status = max(issue, 2007-03-15) + small lag``, with a strongly uneven profile (one weekday
  holds a third of the rows);
* a weekday name and a calendar year computed from ``issue``;
* ``logged``, an unrelated date that is uniform over the week, and three unrelated columns.

In two forms: native ``Date`` columns, and whole days since 1970 (``Int64``).

Before this change the generated dates were uniform over the week: 28% of the synthetic issue
dates fell on a weekend (0.7% of the real ones), and as many were days that never occur in the
source. Now every date column with a clear weekly profile gets a *calendar*: after decoding,
the rows whose weekday the column has too many of are moved to the nearest weekdays it has too
few of, and the ties and the order between related dates are kept as generated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import stats

from ectype.compiler.plan import compile_plan
from ectype.errors import FingerprintError
from ectype.fingerprint.core import Fingerprint
from ectype.generation.generator import Generator
from ectype.generation.parallel import generate_parallel
from ectype.profiler import Profiler
from ectype.profiling import calendar as cal

N, N_HOLDOUT = 20_000, 5_000
FORMS = ("date", "int")
JOINTS = ("gaussian_copula", "chain_copula")
WEEKDAYS = ["MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"]
DATES = ("applied", "issue", "completed", "expires", "status")
#: share of rows by day number mod 7. 1970-01-01 was a Thursday, so slots 2 and 3 are the
#: weekend. (For ``issue`` this is the profile of the rows that are not tied to ``applied``.)
PROFILES = {
    "applied": [0.193, 0.192, 0.005, 0.003, 0.187, 0.200, 0.220],
    "issue": [0.200, 0.186, 0.004, 0.003, 0.189, 0.209, 0.209],
    "status": [0.122, 0.130, 0.002, 0.006, 0.236, 0.345, 0.158],
    "expires": [0.161, 0.158, 0.036, 0.039, 0.164, 0.195, 0.247],
    "completed": [0.196, 0.194, 0.015, 0.016, 0.169, 0.201, 0.208],
}
PAIRS = (("applied", "issue"), ("issue", "completed"), ("issue", "expires"),
         ("issue", "status"), ("applied", "completed"))


def _day(text: str) -> int:
    return int((np.datetime64(text) - np.datetime64("1970-01-01")).astype(int))


def _land(r: np.random.Generator, raw: np.ndarray, profile: list[float], *,
          floor: np.ndarray | None = None, ceiling: np.ndarray | None = None) -> np.ndarray:
    """``raw`` moved to the nearest day of a weekday drawn from ``profile``: not before
    ``floor`` and not after ``ceiling`` (whole weeks are added or taken off)."""
    slot = r.choice(7, size=raw.size, p=np.asarray(profile) / np.sum(profile))
    day = raw + (slot - raw % 7 + 3) % 7 - 3
    if floor is not None:
        day = day + 7 * np.ceil(np.maximum(floor - day, 0) / 7).astype(np.int64)
    if ceiling is not None:
        day = day - 7 * np.ceil(np.maximum(day - ceiling, 0) / 7).astype(np.int64)
    return day


def _early(r: np.random.Generator, day: np.ndarray, base: np.ndarray, share: float,
           furthest: int, profile: list[float]) -> np.ndarray:
    """``day`` with ``round(share * n)`` rows put before ``base`` (typing errors)."""
    rows = r.choice(day.size, size=round(share * day.size), replace=False)
    out = day.copy()
    out[rows] = _land(r, base[rows] - r.integers(4, furthest, rows.size), profile,
                      ceiling=base[rows] - 1)
    return out


def permits(seed: int = 0, n: int = N + N_HOLDOUT, form: str = "date") -> pl.DataFrame:
    r = np.random.default_rng(seed)
    lo, hi = _day("1980-01-01"), _day("2026-06-30")
    week = (lo + (hi - lo) * r.beta(1.6, 1.0, n)).astype(np.int64) // 7   # denser recently
    applied = 7 * week + r.choice(7, size=n, p=PROFILES["applied"])
    # old records were migrated with issue == applied; recent ones have a heavy-tailed gap
    zero = r.random(n) < np.where(applied < _day("2009-01-01"), 0.93, 0.12)
    gap = np.minimum(np.ceil(r.lognormal(3.0, 1.3, n)), 3000).astype(np.int64)
    issue = np.where(zero, applied, _land(r, applied + gap, PROFILES["issue"],
                                          floor=applied + 1))
    issue = _early(r, issue, applied, 0.0003, 400, PROFILES["issue"])
    gap = np.round(r.gamma(1.6, 110.0, n)).astype(np.int64)
    completed = _land(r, issue + gap, PROFILES["completed"], floor=issue)
    completed = _early(r, completed, issue, 0.002, 700, PROFILES["completed"])
    u = r.random(n)
    gap = np.where(u < 0.86, 180, np.where(u < 0.93, 365, np.round(r.gamma(2.0, 150.0, n))))
    expires = _land(r, issue + gap.astype(np.int64), PROFILES["expires"], floor=issue)
    expires = _early(r, expires, issue, 0.0008, 300, PROFILES["expires"])
    lag = np.where(r.random(n) < 0.3, r.exponential(400.0, n), r.exponential(12.0, n))
    floor = np.maximum(issue, _day("2007-03-15"))
    status = _land(r, floor + np.round(lag).astype(np.int64), PROFILES["status"], floor=floor)
    logged = r.integers(_day("2015-01-01"), _day("2026-06-30"), n)        # any day of the week
    cost = np.round(np.exp(r.normal(9, 1.2, n)) * (1 + np.clip(completed - issue, 0, None) / 400),
                    2)
    dates: dict[str, np.ndarray] = {"applied": applied, "issue": issue, "completed": completed,
                                    "expires": expires, "status": status, "logged": logged}
    cols: dict[str, object] = dict(dates)
    if form == "date":
        cols = {k: pl.Series(v.astype(np.int32)).cast(pl.Date) for k, v in dates.items()}
    df = pl.DataFrame({
        **cols,
        "day_issued": np.array(WEEKDAYS)[(issue + 3) % 7],
        "year_issued": issue.astype("datetime64[D]").astype("datetime64[Y]").astype(np.int64)
        + 1970,
        "cost": cost,
        "units": r.poisson(40.0, n) * r.integers(1, 30, n),              # any residue mod 7
        "kind": r.choice(["new", "alteration", "repair", "demolition"], n,
                         p=[0.3, 0.4, 0.25, 0.05]),
    })
    missing = pl.Series(r.random(n) < 0.18)
    return df.with_columns(pl.when(missing).then(None).otherwise(pl.col("completed"))
                           .alias("completed"))


def _days(df: pl.DataFrame, col: str) -> np.ndarray:
    s = df[col]
    if s.dtype == pl.Date:
        s = s.cast(pl.Int32)
    return s.cast(pl.Float64).fill_null(np.nan).to_numpy()


def slot_shares(df: pl.DataFrame, col: str) -> np.ndarray:
    d = _days(df, col)
    d = d[np.isfinite(d)].astype(np.int64)
    return np.bincount(d % 7, minlength=7) / d.size


def unseen(train: pl.DataFrame, other: pl.DataFrame, col: str) -> float:
    """Share of the values of ``other[col]`` that never occur in ``train[col]``."""
    seen = np.unique(_days(train, col))
    d = _days(other, col)
    d = d[np.isfinite(d)]
    return float(np.mean(~np.isin(d, seen)))


def _gap(df: pl.DataFrame, base: str, target: str) -> np.ndarray:
    g = _days(df, target) - _days(df, base)
    return g[np.isfinite(g)]


def _ks(real: pl.DataFrame, syn: pl.DataFrame, col: str) -> float:
    x, y = _days(real, col), _days(syn, col)
    return float(stats.ks_2samp(x[np.isfinite(x)], y[np.isfinite(y)]).statistic)


def measure(train: pl.DataFrame, syn: pl.DataFrame) -> dict[str, dict[str, float]]:
    """What the tests (and the ADR's tables) look at, per date column or pair."""
    out: dict[str, dict[str, float]] = {"slots": {}, "unseen": {}, "ks": {}, "tie": {},
                                        "out_of_order": {}}
    for col in (*DATES, "logged"):
        out["slots"][col] = float(np.max(np.abs(slot_shares(syn, col) - slot_shares(train, col))))
        out["unseen"][col] = unseen(train, syn, col)
        out["ks"][col] = _ks(train, syn, col)
    for base, target in PAIRS:
        out["tie"][f"{base}={target}"] = float(np.mean(_gap(syn, base, target) == 0))
        out["out_of_order"][f"{base}>{target}"] = float(np.mean(_gap(syn, base, target) < 0))
    return out


def _generate(fp: Fingerprint, n: int = N, seed: int = 1, *, calendars: bool = True
              ) -> pl.DataFrame:
    """``n`` rows; without ``calendars`` the same rows as they are before any calendar runs
    (the same latent scores, decoded without the last step)."""
    gen = Generator(fp)
    if not calendars:
        gen.encoder.calendars = []
    return gen.generate(n, seed=seed)


@pytest.fixture(scope="module", params=FORMS)
def table(request) -> tuple[str, pl.DataFrame, pl.DataFrame]:
    full = permits(form=request.param)
    return request.param, full.head(N), full.tail(N_HOLDOUT)


@pytest.fixture(scope="module", params=JOINTS)
def fitted(request, table) -> tuple[str, str, Fingerprint, pl.DataFrame, pl.DataFrame]:
    """Form, joint, fingerprint, the generated rows, and the same rows before the calendars."""
    form, train, _ = table
    fp = Profiler(seed=0, joint=request.param).fit(train)
    return form, request.param, fp, _generate(fp), _generate(fp, calendars=False)


# ---------------------------------------------------------------------------------------------
# the fabricated table
# ---------------------------------------------------------------------------------------------


def test_the_table_shows_the_phenomenon(table):
    _, train, holdout = table
    for col in DATES:
        shares = slot_shares(train, col)
        assert np.max(np.abs(shares - PROFILES[col])) < 0.02, col
        assert shares[2] + shares[3] < 0.09 and np.max(shares) > 0.19, col
    assert slot_shares(train, "status")[5] > 0.3                # one weekday holds a third
    assert np.max(np.abs(slot_shares(train, "logged") - 1 / 7)) < 0.01
    assert np.mean(_gap(train, "applied", "issue") == 0) == pytest.approx(0.5, abs=0.03)
    assert np.mean(_gap(train, "issue", "status") < 0) == 0.0
    for base, target in PAIRS[:3]:
        assert 0 < np.mean(_gap(train, base, target) < 0) < 0.005
    # most days of a holdout are days the training rows use
    assert unseen(train, holdout, "issue") < 0.25


# ---------------------------------------------------------------------------------------------
# what is detected and stored
# ---------------------------------------------------------------------------------------------


def test_dates_with_a_weekly_profile_get_a_calendar(fitted):
    form, _, fp, _, _ = fitted
    model = fp.manifest.model
    # every date is tied to the column it is computed from (or bounded by), anchors first
    # (a date computed as base + gap first takes its base's move along: ``base``)
    assert [(c.column, c.anchors, c.base) for c in model.calendars] == [
        ("applied", [], None), ("issue", ["applied"], "applied"),
        ("completed", ["issue"], "issue"), ("expires", ["issue"], "issue"),
        ("status", ["issue"], None)]
    assert {t.target: t.inputs for t in model.transforms} == {
        "issue": ["applied"], "completed": ["issue"], "expires": ["issue"]}
    assert [(o.target, o.lower) for o in model.orderings] == [("status", ["issue"])]
    for c in model.calendars:
        assert (c.period, c.method, c.unit) == (7, "transport", "d" if form == "date" else "num")
        kernel = np.asarray(c.kernel)
        assert kernel.shape == (7, 7) and np.all(kernel >= 0)
        assert np.allclose(kernel.sum(axis=1), 1.0, atol=1e-6)
        assert np.sum(c.profile) == pytest.approx(1.0) and len(c.profile) == 7
    # the model is otherwise what it was: marginals, gaps in days, the joint model
    assert set(model.marginals) == {"applied", "__delta__issue", "__delta__completed",
                                    "__delta__expires", "status", "logged", "cost", "units",
                                    "kind"}
    diag = fp.manifest.diagnostics["calendars"]
    assert [r["column"] for r in diag["applied"]] == list(DATES)
    for r in diag["applied"]:
        assert r["deviation"] > 0.1 and r["agreement"] > 0.95 and max(r["pvalues"]) < 1e-6
        # what the model generates before the calendar is smooth over the week
        assert np.max(np.abs(np.asarray(r["generated"]) - 1 / 7)) < 0.08
        assert np.max(np.abs(np.asarray(r["achieved"]) - np.asarray(
            next(c.profile for c in model.calendars if c.column == r["column"])))) < 0.01
    # the date that is uniform over the week is not even a near miss; the whole-number column
    # has more multiples of seven than a smooth week (it is a product), but not as a pattern
    # that repeats from week to week
    [near] = diag["not_selected"]
    assert near["column"] == "units" and "even and odd weeks disagree" in near["reason"]
    assert diag["following"] == []
    assert compile_plan(fp).describe()["calendars"][0] == {
        "column": "applied", "anchors": [], "moves": True}


def test_what_is_stored_stands_for_enough_rows(fitted, table):
    from ectype.fingerprint.disclosure import coarsen
    from ectype.models.marginals import lattice_voters

    _, _, fp, _, _ = fitted
    _, train, _ = table
    policy = fp.manifest.disclosure_policy
    for c in fp.manifest.model.calendars:
        d = _days(train, c.column)
        d = d[np.isfinite(d)].astype(np.int64)
        # the m - 1 most extreme values on each side enter by rank only and abstain from the
        # profile (ADR-0031): it is read on the voters
        d = lattice_voters(d.astype(np.float64), policy).astype(np.int64)
        counts = np.bincount(d % 7, minlength=7)
        assert np.all(counts >= policy.min_category_support)    # (on this table)
        shares = np.array([coarsen(float(k) / d.size, policy) for k in counts])
        assert np.allclose(c.profile, shares / shares.sum(), atol=1e-12)
        # the spec holds nothing else about the rows: seven shares and the kernel
        assert set(c.model_dump()) == {"column", "period", "unit", "method", "profile",
                                       "kernel", "anchors", "base"}


# ---------------------------------------------------------------------------------------------
# what the synthetic rows look like
# ---------------------------------------------------------------------------------------------


def _weekend(df: pl.DataFrame, col: str = "issue") -> float:
    return float(slot_shares(df, col)[2:4].sum())


def test_weekday_shares_follow_the_source(fitted, table):
    form, joint, _, syn, plain = fitted
    _, train, _ = table
    for col in DATES:
        real = slot_shares(train, col)
        assert np.max(np.abs(slot_shares(syn, col) - real)) < 0.02, (form, joint, col)
        # before: smooth over the week, far from the source
        assert np.max(np.abs(slot_shares(plain, col) - real)) > 0.10, (form, joint, col)
    assert _weekend(train) < 0.01 and _weekend(syn) < 0.015 and _weekend(plain) > 0.25
    # the uneven profile, not just the working days
    assert slot_shares(syn, "status")[5] == pytest.approx(slot_shares(train, "status")[5],
                                                          abs=0.02)
    assert abs(slot_shares(plain, "status")[5] - slot_shares(train, "status")[5]) > 0.1


def test_generated_dates_are_days_the_source_uses(fitted, table):
    form, joint, _, syn, plain = fitted
    _, train, holdout = table
    for col in DATES:
        want = unseen(train, holdout, col)
        assert abs(unseen(train, syn, col) - want) < 0.03, (form, joint, col)
        assert unseen(train, plain, col) > want + 0.10, (form, joint, col)


def test_ties_and_order_between_related_dates_are_kept_row_by_row(fitted, table):
    form, joint, fp, syn, plain = fitted
    _, train, _ = table
    for c in fp.manifest.model.calendars:
        new, old = _days(syn, c.column), _days(plain, c.column)
        assert np.array_equal(np.isnan(new), np.isnan(old))
        moved = np.abs(new - old)[np.isfinite(old)]
        # by whole days: at most three of its own and three with its base, but for the few
        # rows that had an anchor in the way
        assert np.all(moved == np.rint(moved)) and moved.max() <= 13
        assert np.mean(moved > (6 if c.base else 3)) < 0.005, (form, joint, c.column)
        for a in c.anchors:
            assert np.array_equal(np.sign(_gap(syn, a, c.column)),
                                  np.sign(_gap(plain, a, c.column))), (form, joint, c.column, a)
    # so same-day ties and out-of-order rows are exactly as many as before ...
    for base, target in PAIRS[:4]:
        assert np.mean(_gap(syn, base, target) == 0) == np.mean(_gap(plain, base, target) == 0)
        assert np.mean(_gap(syn, base, target) < 0) == np.mean(_gap(plain, base, target) < 0)
    # ... and close to the source
    assert abs(np.mean(_gap(syn, "applied", "issue") == 0)
               - np.mean(_gap(train, "applied", "issue") == 0)) < 0.03, (form, joint)
    for base, target in PAIRS:
        want = float(np.mean(_gap(train, base, target) < 0))
        got = float(np.mean(_gap(syn, base, target) < 0))
        assert abs(got - want) < 0.003, (form, joint, base, target, want, got)
    # a date is not thrown far from its base: the gaps are as close to the source's as before
    for base, target in PAIRS:
        real = _gap(train, base, target)
        assert stats.ks_2samp(real, _gap(syn, base, target)).statistic <= stats.ks_2samp(
            real, _gap(plain, base, target)).statistic + 0.01, (form, joint, base, target)


def test_marginals_are_not_worse(fitted, table):
    form, joint, _, syn, plain = fitted
    _, train, _ = table
    for col in DATES:
        assert _ks(train, syn, col) <= _ks(train, plain, col) + 0.002, (form, joint, col)
    # columns without a calendar are not touched at all
    for col in ("logged", "cost", "units", "kind"):
        assert syn[col].equals(plain[col]), col


def _year_mismatch(df: pl.DataFrame) -> float:
    issue = _days(df, "issue").astype(np.int64)
    year = issue.astype("datetime64[D]").astype("datetime64[Y]").astype(np.int64) + 1970
    return float(np.mean(year != df["year_issued"].to_numpy()))


def test_computed_columns_stay_consistent(fitted):
    form, joint, fp, syn, plain = fitted
    assert {d.column for d in fp.manifest.model.derived} == {"day_issued", "year_issued"}
    issue = _days(syn, "issue").astype(np.int64)
    assert np.all(np.array(WEEKDAYS)[(issue + 3) % 7] == syn["day_issued"].to_numpy())
    # (a year computed from a day number is a step function with learned cuts, ADR-0011: in
    # the sparse early years a cut is a day or two off 1 January, with or without calendars)
    wrong = _year_mismatch(syn)
    assert wrong == 0.0 if form == "date" else wrong <= _year_mismatch(plain) + 0.002,         (form, joint, wrong)
    # the weekday name alone now has the source's shares
    names = syn["day_issued"].value_counts(normalize=True)
    weekend = names.filter(pl.col("day_issued").is_in(["SATURDAY", "SUNDAY"]))["proportion"].sum()
    assert weekend < 0.015


def test_targets_do_not_suffer(fitted, table):
    from ectype.validation.validator import validate

    form, joint, fp, syn, plain = fitted
    _, _, holdout = table
    after = validate(fp, syn, holdout=holdout)
    before = validate(fp, plain, holdout=holdout)
    for section in ("calibration", "sealed", "holdout"):
        assert after.sections[section].n_failed <= before.sections[section].n_failed + 1, \
            (form, joint, section)


# ---------------------------------------------------------------------------------------------
# container, determinism, parallel generation
# ---------------------------------------------------------------------------------------------


def test_round_trip_determinism_and_parallel_generation(fitted, tmp_path):
    form, joint, fp, syn, _ = fitted
    path = fp.save(tmp_path / "permits.dfp")
    loaded = Fingerprint.load(path)
    assert loaded.content_hash() == fp.content_hash()
    assert loaded.manifest.model.calendars == fp.manifest.model.calendars
    gen = Generator(loaded)
    assert gen.generate(N, seed=1).equals(syn)
    assert Generator(fp).generate(N, seed=1).equals(syn)
    assert not gen.generate(N, seed=2).equals(syn)
    sequential = gen.generate_to(tmp_path / "seq.parquet", 6000, 5, chunk_size=1500)
    parallel = generate_parallel(path, 6000, 5, chunk_size=1500, workers=2,
                                 path=tmp_path / "par.parquet")
    a, b = pl.read_parquet(tmp_path / "seq.parquet"), pl.read_parquet(tmp_path / "par.parquet")
    assert a.equals(b) and sequential.config_hash == parallel.config_hash
    assert _weekend(b) < 0.02
    # chunks are generated on their own: any chunk of a run is what the whole run has there
    whole = gen.generate(6000, seed=5, chunk_size=1500)
    assert a.equals(whole)
    assert gen.generate_chunk(2, 6000, 5, chunk_size=1500)[0].equals(whole.slice(3000, 1500))


# ---------------------------------------------------------------------------------------------
# when there is no calendar
# ---------------------------------------------------------------------------------------------


def test_off_and_confirmed_modes_have_no_calendar(table):
    form, train, _ = table
    if form != "date":
        pytest.skip("one form is enough")
    small = train.head(6000)
    for mode in ("off", "confirmed"):
        fp = Profiler(seed=0, structure=mode).fit(small)
        assert fp.manifest.model.calendars == []
        assert "calendars" not in fp.manifest.diagnostics
        syn = Generator(fp).generate(6000, seed=1)
        assert _weekend(syn) > 0.2                                # smooth over the week


def test_a_column_that_is_uniform_over_the_week_is_left_alone():
    r = np.random.default_rng(3)
    n = 6000
    start = r.integers(_day("2010-01-01"), _day("2026-01-01"), n)
    end = start + np.round(r.gamma(2.0, 30.0, n)).astype(np.int64)
    x = r.normal(size=n)
    for form in FORMS:
        cols = {"start": start, "end": end}
        dates = cols if form == "int" else {
            k: pl.Series(v.astype(np.int32)).cast(pl.Date) for k, v in cols.items()}
        fp = Profiler(seed=0).fit(pl.DataFrame({**dates, "x": x}))
        assert fp.manifest.model.calendars == []
        assert "calendars" not in fp.manifest.diagnostics
        assert [t.target for t in fp.manifest.model.transforms] == ["end"]
        assert compile_plan(fp).calendars == [] and Generator(fp).encoder.calendars == []
        syn = Generator(fp).generate(n, seed=1)
        for col in ("start", "end"):
            assert np.max(np.abs(slot_shares(syn, col) - 1 / 7)) < 0.02, (form, col)


def test_a_fingerprint_with_an_unknown_calendar_is_rejected(fitted):
    _, _, fp, _, _ = fitted
    for change, message in (({"period": 24}, "period 24 is not understood"),
                            ({"method": "resample"}, "unknown method 'resample'")):
        other = fp.copy()
        cals = other.manifest.model.calendars
        other.manifest.model.calendars = [cals[0].model_copy(update=change), *cals[1:]]
        with pytest.raises(FingerprintError, match=message):
            Generator(other)
    assert cal.PERIOD == 7 and cal.METHODS == ("transport",)
