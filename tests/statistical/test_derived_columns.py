"""Columns that are a pure function of another column are computed, not modeled (ADR-0011).

A fabricated permit table has an application date, an issue date (``applied + gap``, modeled as
a difference transform, ADR-0009), and four columns computed from generated values:

* ``day_issued``: the weekday name of the issue date;
* ``calendar_year_issued`` and ``fiscal_year_issued`` (the fiscal year starts in October and is
  named by the year it ends in);
* ``cost_band``: a band of the cost.

In two forms, as in the table this was found on: with native ``Date`` columns, and with the
dates as whole days since 1970 (``Int64``). A few rows carry typing errors (a wrong weekday, a
year that is off by one).

Modeled as features these columns were drawn by a joint model that never sees the final issue
date: the weekday contradicted the date in 86% of the synthetic rows, the calendar year in 25%
(Gaussian copula) or 5% (chain copula). Computed from the generated date they contradict it in
none, or, for a year computed from a day number, in the 0.2% of rows whose year is too rare in
the source to be stored.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.compiler.plan import compile_plan
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.expressions import Call, Unary, parse
from ectype.generation.generator import Generator
from ectype.generation.parallel import generate_parallel
from ectype.profiler import Profiler
from ectype.validation.validator import validate

N, N_HOLDOUT = 20_000, 5_000
FORMS = ("date", "int")
JOINTS = ("gaussian_copula", "chain_copula")
WEEKDAYS = ["MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"]
COMPUTED = ("day_issued", "calendar_year_issued", "fiscal_year_issued", "cost_band")


def _day(text: str) -> int:
    return int((np.datetime64(text) - np.datetime64("1970-01-01")).astype(int))


def _calendar(days: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weekday (0 = Monday), calendar year and October-start fiscal year of day numbers."""
    d = days.astype("datetime64[D]")
    year = d.astype("datetime64[Y]").astype(np.int64) + 1970
    month = d.astype("datetime64[M]").astype(np.int64) % 12 + 1
    return (days + 3) % 7, year, year + (month >= 10)


def _band(cost: np.ndarray) -> np.ndarray:
    return np.select([cost < 2000, cost < 10000, cost < 50000], ["small", "medium", "large"],
                     "major")


def permits(seed: int = 0, n: int = N + N_HOLDOUT, form: str = "date", typos: bool = True
            ) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    lo, hi = _day("2012-01-01"), _day("2026-06-30")
    applied = (lo + (hi - lo) * r.beta(1.3, 1.0, n)).astype(np.int64)
    zero = r.random(n) < 0.45
    gap = np.where(zero, 0, np.minimum(np.ceil(r.lognormal(3.0, 1.2, n)), 1500)).astype(np.int64)
    late = r.choice(n, size=round(0.0003 * n), replace=False)
    gap[late] = -r.integers(1, 200, late.size)                 # a few rows out of order
    issue = applied + gap
    weekday, year, fiscal = _calendar(issue)
    cost = np.round(np.exp(r.normal(9, 1.2, n)), 2)
    # only statistically related to the issue date: the year of a later, unrecorded date
    review = _calendar(issue + r.integers(0, 120, n))[1]
    if typos:
        rows = r.choice(n, size=round(0.0005 * n), replace=False)
        weekday = weekday.copy()
        weekday[rows] = (weekday[rows] + r.integers(1, 7, rows.size)) % 7
        rows = r.choice(n, size=round(0.0003 * n), replace=False)
        year = year.copy()
        year[rows] -= 1
    dates: dict[str, object] = {"applied_date": applied, "issue_date": issue}
    if form == "date":
        dates = {k: pl.Series(v.astype(np.int32)).cast(pl.Date) for k, v in dates.items()}
    return pl.DataFrame({
        **dates,
        "day_issued": np.array(WEEKDAYS)[weekday],
        "calendar_year_issued": year,
        "fiscal_year_issued": fiscal,
        "cost": cost,
        "cost_band": _band(cost),
        "review_year": review,
        "kind": r.choice(["new", "alteration", "repair", "demolition"], n,
                         p=[0.3, 0.4, 0.25, 0.05]),
    })


def mismatch(df: pl.DataFrame) -> dict[str, float]:
    """Share of rows in which a computed column contradicts the value it is computed from."""
    weekday, year, fiscal = _calendar(df["issue_date"].cast(pl.Int64).to_numpy())
    return {
        "day_issued": float(np.mean(np.array(WEEKDAYS)[weekday] != df["day_issued"].to_numpy())),
        "calendar_year_issued": float(np.mean(year != df["calendar_year_issued"].to_numpy())),
        "fiscal_year_issued": float(np.mean(fiscal != df["fiscal_year_issued"].to_numpy())),
        "cost_band": float(np.mean(_band(df["cost"].to_numpy()) != df["cost_band"].to_numpy())),
    }


def unseen(train: pl.DataFrame, other: pl.DataFrame, cols: list[str]) -> float:
    """Share of the rows of ``other`` whose combination of ``cols`` never occurs in ``train``."""
    return 1.0 - other.join(train.select(cols).unique(), on=cols, how="semi").height / other.height


def _tv(a: pl.Series, b: pl.Series) -> float:
    """Total variation distance between the value shares of two columns."""
    x = a.value_counts(normalize=True).rename({a.name: "v", "proportion": "p"})
    y = b.value_counts(normalize=True).rename({b.name: "v", "proportion": "q"})
    both = x.join(y, on="v", how="full", coalesce=True).fill_null(0.0)
    return 0.5 * float((both["p"] - both["q"]).abs().sum())


@pytest.fixture(scope="module", params=FORMS)
def table(request) -> tuple[str, pl.DataFrame, pl.DataFrame]:
    full = permits(form=request.param)
    return request.param, full.head(N), full.tail(N_HOLDOUT)


@pytest.fixture(scope="module", params=JOINTS)
def fitted(request, table) -> tuple[str, str, Fingerprint, pl.DataFrame]:
    form, train, _ = table
    fp = Profiler(seed=0, joint=request.param).fit(train)
    return form, request.param, fp, Generator(fp).generate(N, seed=1)


# ---------------------------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------------------------


def test_the_functions_are_found(fitted):
    form, _, fp, _ = fitted
    model = fp.manifest.model
    derived = {d.column: d.expression for d in model.derived}
    assert set(derived) == set(COMPUTED)
    assert derived["cost_band"] == ("step(cost, 'small', 2000, 'medium', 10000, 'large', 50000, "
                                    "'major')")
    applied = {r["column"]: r for r in fp.manifest.diagnostics["functions"]["applied"]}
    if form == "date":
        assert derived["calendar_year_issued"] == "year(issue_date)"
        assert derived["fiscal_year_issued"] == "fiscal_year(issue_date, 10)"   # October
        assert derived["day_issued"] == "lookup(weekday(issue_date), " + ", ".join(
            f"{i + 1}, '{name}'" for i, name in enumerate(WEEKDAYS)) + ")"
        assert {applied[c]["family"] for c in COMPUTED[:3]} == {"calendar"}
        assert applied["fiscal_year_issued"]["start_month"] == 10
    else:
        # a weekday is a function of the day number modulo 7 (1970-01-01 was a Thursday) ...
        assert derived["day_issued"].startswith("lookup(issue_date % 7, 0, 'THURSDAY', 1, ")
        assert applied["day_issued"]["period"] == 7
        # ... and a year is a step function of it, with one cut near each 1 January (or 1
        # October). A plain day number is not a date: the cut is the round number nearest the
        # middle of the gap between the segments' m-th most extreme day numbers (ADR-0031,
        # fourth form), not the boundary (before the fix series the cuts were the boundaries:
        # 15706, 16071, 16436; fiscal 15614, 15979)
        year = parse(derived["calendar_year_issued"])
        assert isinstance(year, Call) and year.name == "step"
        cuts = [a.value for a in year.args[2::2]]
        assert cuts[:3] == [15700, 16070, 16440]
        assert all(abs(c - b) <= 10 for c, b in zip(
            cuts[:3], (_day("2013-01-01"), _day("2014-01-01"), _day("2015-01-01"))))
        fiscal = parse(derived["fiscal_year_issued"])
        assert [a.value for a in fiscal.args[2::2]][:2] == [15610, 15980]
        assert applied["calendar_year_issued"]["family"] == "step"
    assert applied["cost_band"]["family"] == "step" and applied["cost_band"]["segments"] == 4
    # the typing errors are counted and noted, not learned
    assert 0 < applied["day_issued"]["exception_rate"] < 0.002
    note = fp.manifest.column("day_issued").notes[-1]
    assert note.startswith("computed from 'issue_date'") and "are not reproduced" in note


def test_a_computed_column_is_not_modeled_but_stays_a_feature(fitted):
    _, _, fp, syn = fitted
    model = fp.manifest.model
    plan = compile_plan(fp)
    for col in COMPUTED:
        assert col not in model.marginals and col not in model.encodings
        assert col not in model.joint.params["columns"]
        assert fp.manifest.column(col).role.value == "feature"
        assert col not in plan.feature_columns and col in plan.output_columns
    # the base of three of them is itself computed after decoding: issue = applied + gap
    assert [(t.kind, t.target, t.inputs) for t in model.transforms] == [
        ("difference", "issue_date", ["applied_date"])]
    assert {d.column: d.depends_on for d in plan.derived} == {
        "day_issued": {"issue_date"}, "calendar_year_issued": {"issue_date"},
        "fiscal_year_issued": {"issue_date"}, "cost_band": {"cost"}}
    assert syn.columns == [c.name for c in fp.manifest.columns]


def test_a_statistically_related_column_is_not_a_function(fitted):
    _, _, fp, _ = fitted
    model = fp.manifest.model
    assert "review_year" in model.marginals and "review_year" in model.joint.params["columns"]
    assert "review_year" not in {d.column for d in model.derived}
    assert not any("computed from" in n for n in fp.manifest.column("review_year").notes)


# ---------------------------------------------------------------------------------------------
# what the synthetic rows look like
# ---------------------------------------------------------------------------------------------


def test_computed_columns_agree_with_their_base(fitted, table):
    form, joint, _, syn = fitted
    _, train, holdout = table
    got = mismatch(syn)
    real = mismatch(train)
    assert 0 < real["day_issued"] < 0.001 and 0 < real["calendar_year_issued"] < 0.001
    assert got["day_issued"] == 0.0 and got["cost_band"] == 0.0, (form, joint, got)
    if form == "date":
        assert got["calendar_year_issued"] == 0.0 and got["fiscal_year_issued"] == 0.0
    else:
        # a year held by fewer than min_category_support rows is not stored: the few synthetic
        # dates in such a year get the neighbouring one; and the cuts of a day number are round
        # numbers a few days from the boundary (ADR-0031): measured 0.0072 (Gaussian copula)
        # and 0.00615 (chain copula) for the calendar year, 0.00415 for the fiscal year (before
        # the fix series 0.00205 and 0.00225, 0.001 and 0.0007)
        assert got["calendar_year_issued"] < 0.008 and got["fiscal_year_issued"] < 0.005
    # a combination of date and weekday (or year) is new only when the date is
    new_dates = unseen(train, syn, ["issue_date"])
    for col in COMPUTED[:3]:
        assert unseen(train, syn, ["issue_date", col]) <= new_dates + 0.005, (form, joint, col)
    assert abs(new_dates - unseen(train, holdout, ["issue_date"])) < 0.02


def test_modeled_separately_they_contradict_it(table):
    form, train, _ = table
    if form != "date":
        pytest.skip("one form is enough for the comparison")
    off = Generator(Profiler(seed=0, structure="off").fit(train)).generate(N, seed=1)
    got = mismatch(off)
    # (the default chain copula: the weekday contradicts the date in 86% of the rows, the
    # year in 3%; with the Gaussian copula, the default before ADR-0015, the year did in 25%)
    assert got["day_issued"] > 0.8 and got["calendar_year_issued"] > 0.01
    assert unseen(train, off, ["issue_date", "day_issued"]) > 0.8


def test_computed_columns_keep_their_marginals(fitted, table):
    form, joint, _, syn = fitted
    _, train, _ = table
    for col in COMPUTED:
        assert _tv(train[col], syn[col]) < 0.03, (form, joint, col)
    assert _tv(train["review_year"], syn["review_year"]) < 0.04


def test_targets_on_computed_columns_are_validated(fitted, table):
    _, _, fp, syn = fitted
    _, _, holdout = table
    report = validate(fp, syn, holdout=holdout)
    for section in ("sealed", "holdout"):
        results = [r for r in report.sections[section].results
                   if set(r.id.split(":", 1)[1].split("|")) & set(COMPUTED)]
        assert len(results) >= 8, section
        univariate = [r for r in results if r.id.startswith("univariate.")]
        assert univariate and all(r.passed for r in univariate if "granularity" not in r.id), \
            [(r.id, r.distance, r.tolerance) for r in univariate if not r.passed]
        assert np.mean([r.passed for r in results]) > 0.9, section
    assert report.sections["calibration"].n_failed <= 2


# ---------------------------------------------------------------------------------------------
# container, determinism, parallel generation
# ---------------------------------------------------------------------------------------------


def test_round_trip_determinism_and_parallel_generation(fitted, tmp_path):
    form, joint, fp, syn = fitted
    path = fp.save(tmp_path / "permits.dfp")
    loaded = Fingerprint.load(path)
    assert loaded.content_hash() == fp.content_hash()
    assert loaded.manifest.model.derived == fp.manifest.model.derived
    gen = Generator(loaded)
    assert gen.generate(N, seed=1).equals(syn)
    assert not gen.generate(N, seed=2).equals(syn)
    sequential = gen.generate_to(tmp_path / "seq.parquet", 6000, 5, chunk_size=1500)
    parallel = generate_parallel(path, 6000, 5, chunk_size=1500, workers=2,
                                 path=tmp_path / "par.parquet")
    a, b = pl.read_parquet(tmp_path / "seq.parquet"), pl.read_parquet(tmp_path / "par.parquet")
    assert a.equals(b) and sequential.config_hash == parallel.config_hash
    assert mismatch(b)["day_issued"] == 0.0


# ---------------------------------------------------------------------------------------------
# disclosure
# ---------------------------------------------------------------------------------------------


def _number(node) -> float:
    return -float(node.operand.value) if isinstance(node, Unary) else float(node.value)


def test_every_stored_entry_stands_for_enough_rows(fitted, table):
    form, _, fp, _ = fitted
    _, train, _ = table
    k = fp.manifest.disclosure_policy.min_category_support
    for d in fp.manifest.model.derived:
        node = parse(d.expression)
        if not (isinstance(node, Call) and node.name in ("step", "lookup")):
            continue                                    # a closed formula stores nothing
        column = train[d.column]
        if node.name == "lookup":
            for value in node.args[2::2]:
                assert (column == value.value).sum() >= k, (d.column, value.value)
            continue
        base = train[node.args[0].name].cast(pl.Float64).to_numpy()
        values = [a.value for a in node.args[1::2]]
        cuts = [_number(a) for a in node.args[2::2]]
        edges = [-np.inf, *cuts, np.inf]
        for value, lo, hi in zip(values, edges, edges[1:]):
            inside = (base >= lo) & (base < hi)
            assert ((column.to_numpy() == value) & inside).sum() >= k, (d.column, value)
        # a cut is not the base value of a row: it lies above every row of the segment below
        # it, and is the roundest number there
        for cut, value in zip(cuts, values):
            below = base[(base < cut) & (column.to_numpy() == value)]
            assert below.size and below.max() < cut
    if form == "int":
        # years with fewer rows than that are not in the table at all
        year = parse({d.column: d.expression for d in fp.manifest.model.derived}[
            "calendar_year_issued"])
        counts = train["calendar_year_issued"].value_counts()
        rare = set(counts.filter(pl.col("count") < k)["calendar_year_issued"].to_list())
        assert rare and not rare & {a.value for a in year.args[1::2]}


# ---------------------------------------------------------------------------------------------
# the other modes
# ---------------------------------------------------------------------------------------------


def test_off_and_confirmed_modes_detect_nothing_and_a_user_can_declare_one(table):
    form, train, _ = table
    small = train.head(6000)
    for mode in ("off", "confirmed"):
        fp = Profiler(seed=0, structure=mode).fit(small)
        assert fp.manifest.model.derived == [] and "functions" not in fp.manifest.diagnostics
        assert set(COMPUTED) <= set(fp.manifest.model.marginals)
    # declared, a function is computed in every mode
    weekday = ("lookup(weekday(issue_date), " if form == "date" else
               "lookup((issue_date + 3) % 7 + 1, ")
    declared = weekday + ", ".join(f"{i + 1}, '{name}'" for i, name in enumerate(WEEKDAYS)) + ")"
    fp = Profiler(seed=0, structure="confirmed", derived={"day_issued": declared}).fit(small)
    assert [(d.column, d.expression) for d in fp.manifest.model.derived] == [
        ("day_issued", declared)]
    syn = Generator(fp).generate(6000, seed=1)
    assert mismatch(syn)["day_issued"] == 0.0
    # not declared: still modeled, a marginal of its own, not a derived column. (Restated: the
    # generated year contradicts the date on 0.0102 of the rows (day numbers) and 0.0093
    # (dates), against 0.0737 and 0.0677 on the base engine: since 15ef37d the chain copula
    # orders issue_date right after the two year columns, before applied_date, so the date is
    # drawn given its year; rank-only latent scores changed that order, which stores nothing
    # about a few rows.)
    assert "calendar_year_issued" in fp.manifest.model.marginals
    assert "calendar_year_issued" not in {d.column for d in fp.manifest.model.derived}
    assert mismatch(syn)["calendar_year_issued"] > 0


# ---------------------------------------------------------------------------------------------
# pseudonymised columns (ADR-0010)
# ---------------------------------------------------------------------------------------------

OFFICERS = ["Ada Okafor", "Bram Visser", "Chen Liu", "Dana Petrova", "Emil Hansen",
            "Farah Aziz", "Goran Babic"]


def test_a_pseudonym_column_computed_from_a_date_stores_tokens_only(tmp_path):
    """The duty officer is a person's name and a function of the weekday. The column is
    pseudonymised before anything is detected, so the table of the function holds stand-in
    tokens: no name is in the fingerprint, and the generated officer still follows the date."""
    from ectype.validation.validator import pseudonym_labels

    full = permits(n=10_000, typos=False)
    weekday = _calendar(full["issue_date"].cast(pl.Int64).to_numpy())[0]
    full = full.with_columns(pl.Series("duty_officer", np.array(OFFICERS)[weekday]))
    train, holdout = full.head(8000), full.tail(2000)
    fp = Profiler(seed=0, overrides={"duty_officer": {"role": "pseudonym"}}).fit(train)

    column = fp.manifest.column("duty_officer")
    assert column.role.value == "pseudonym" and "duty_officer" not in fp.manifest.model.marginals
    derived = {d.column: d.expression for d in fp.manifest.model.derived}
    node = parse(derived["duty_officer"])
    assert isinstance(node, Call) and node.name == "lookup"
    assert derived["duty_officer"].startswith("lookup(weekday(issue_date), 1, ")
    tokens = [a.value for a in node.args[2::2]]
    assert len(set(tokens)) == 7 and not set(tokens) & set(OFFICERS)
    assert pseudonym_labels(fp)["duty_officer"] == set(tokens)

    # no name anywhere in the saved file
    path = fp.save(tmp_path / "officers.dfp")
    import zipfile

    with zipfile.ZipFile(path) as zf:
        blob = b"".join(zf.read(name) for name in zf.namelist())
    for name in OFFICERS:
        assert name.encode() not in blob and name.split()[1].encode() not in blob

    # one token per weekday, and never a name, in the synthetic rows
    syn = Generator(Fingerprint.load(path)).generate(8000, seed=1)
    days = _calendar(syn["issue_date"].cast(pl.Int64).to_numpy())[0]
    officer = syn["duty_officer"].to_numpy()
    assert set(officer) == set(tokens)
    assert all(len(set(officer[days == d])) == 1 for d in range(7))
    assert [officer[days == d][0] for d in range(7)] == tokens       # Monday first
    assert mismatch(syn)["day_issued"] == 0.0

    # validation knows the column carries tokens, in the synthetic rows and not in real ones
    report = validate(fp, syn, holdout=holdout)
    assert any("duty_officer" in r.id for r in report.sections["sealed"].results)
    assert report.sections["sealed"].n_failed <= 2


# ---------------------------------------------------------------------------------------------
# labels of a date that change at calendar boundaries
# ---------------------------------------------------------------------------------------------


def _labelled_days(n_days: int = 1500, per_day: float = 2.7) -> pl.DataFrame:
    """About 2.7 rows a day: a fiscal-year label that changes on 1 April and a season label."""
    r = np.random.default_rng(0)
    n = int(n_days * per_day)
    d = np.sort(np.datetime64("2023-01-01") + r.integers(0, n_days, n).astype("timedelta64[D]"))
    month = d.astype("datetime64[M]").astype(np.int64) % 12 + 1
    year = d.astype("datetime64[Y]").astype(np.int64) + 1970
    season = np.select([np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5]),
                        np.isin(month, [6, 7, 8])], ["winter", "spring", "summer"], "autumn")
    return pl.DataFrame({"day": d, "fy": [f"FY{v}" for v in year + (month >= 4)],
                         "season": season, "x": r.normal(0, 1, n)})


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_labels_of_a_date_at_calendar_boundaries_are_exact(policy):
    """A label computed from a date at calendar boundaries is a calendar function of the date
    (the fiscal year starting in April, the month), found and exact before and after ADR-0031:
    no cut is learned, so the m - 1 rows nearest a boundary decide nothing and no generated
    row disagrees with its date. (A label that changes at other dates is found only through a
    plain day-number column, with a round cut: ADR-0031, costs.)"""
    df = _labelled_days()
    fp = Profiler(policy=policy, seed=0).fit(df)
    derived = {d.column: d.expression for d in fp.manifest.model.derived}
    assert derived["fy"].startswith("lookup(fiscal_year(day, 4), 2023, 'FY2023', ")
    assert derived["season"].startswith("lookup(month(day), 1, 'winter', 2, 'winter', 3, ")
    syn = Generator(fp).generate(20_000, seed=1)
    d = syn["day"].to_numpy().astype("datetime64[D]")
    month = d.astype("datetime64[M]").astype(np.int64) % 12 + 1
    year = d.astype("datetime64[Y]").astype(np.int64) + 1970
    assert (syn["fy"].to_numpy() == np.array([f"FY{v}" for v in year + (month >= 4)])).all()
    season = np.select([np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5]),
                        np.isin(month, [6, 7, 8])], ["winter", "spring", "summer"], "autumn")
    assert (syn["season"].to_numpy() == season).all()
