"""Single-column realism (ADR-0022): timestamps that take a few values are a set of exact
values, and dates written as whole numbers (``YYYYMMDD``) are modeled as dates."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from ectype.compiler.plan import compile_plan
from ectype.errors import FingerprintError
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.generation.generator import Generator
from ectype.io.values import (
    DATE_NUMBER_PATTERN,
    column_to_values,
    date_number_days,
    days_date_number,
    values_to_column,
)
from ectype.models.marginals import DiscreteEmpiricalMarginal
from ectype.profiler import Profiler
from ectype.profiling.structural import is_date_number, profile_structure
from ectype.profiling.univariate import few_valued_times, fit_marginal
from ectype.types import LogicalType

T0 = np.datetime64("2024-03-04T06:15:00.123456", "us")
POLICIES = ("strict", "standard", "research")


def _stamp() -> ColumnSchema:
    return ColumnSchema(name="t", physical_dtype="Datetime(time_unit='us', time_zone=None)",
                        logical_type=LogicalType.DATETIME, datetime_unit="us")


def _batches(counts: list[int], seed: int = 0) -> np.ndarray:
    """Epoch microseconds: ``counts[i]`` rows stamped with batch time ``i``, shuffled."""
    base = T0.astype(np.int64)
    gaps = np.array([0, 3, 7, 30, 31, 90, 200, 201, 400][:len(counts)]) * 86_400_000_000 \
        + np.arange(len(counts)) * 1_234_567
    x = np.repeat(base + gaps, counts).astype(np.float64)
    return np.random.default_rng(seed).permutation(x)


# ---------------------------------------------------------------------------------------------
# Few-valued timestamps
# ---------------------------------------------------------------------------------------------


def test_few_valued_times_rule():
    col = _stamp()
    assert few_valued_times(_batches([5_000, 300, 40]), col, "standard")
    # a smooth timestamp: every value distinct
    smooth = T0.astype(np.int64) + np.random.default_rng(1).integers(0, 10**12, 5_000)
    assert not few_valued_times(smooth.astype(np.float64), col, "standard")
    # well-supported values cover less than 98% of the rows
    mixed = np.concatenate([_batches([4_000, 500]), smooth[:200].astype(np.float64)])
    assert not few_valued_times(mixed, col, "standard")
    # one value only (a constant is a schema matter) or not a timestamp
    assert not few_valued_times(_batches([5_000]), col, "standard")
    num = col.model_copy(update={"logical_type": LogicalType.CONTINUOUS})
    assert not few_valued_times(_batches([5_000, 300]), num, "standard")


@pytest.mark.parametrize("policy", POLICIES)
def test_few_valued_times_store_values_by_the_category_rule(policy):
    """Exact values are stored only when held by ``max(min_category_support, 5)`` rows, as a
    category label is; a rarer value is never stored (its rows go to the nearest kept value),
    and the values are not coarsened."""
    pol = resolve_policy(policy)
    counts = [6_000, 900, 60, 15, 7, 3, 1]
    x = _batches(counts)
    rng = np.random.default_rng(0)
    model, diag = fit_marginal(x, _stamp(), pol, rng)
    assert isinstance(model, DiscreteEmpiricalMarginal)
    m = max(pol.min_category_support, 5)
    sources = np.unique(x)
    by_value = dict(zip(*np.unique(x, return_counts=True), strict=True))
    expected = sorted(v for v, c in by_value.items() if c >= m)
    assert model.values.tolist() == expected
    assert set(model.values.tolist()) <= set(sources.tolist())          # exact, not rounded
    assert diag["chosen"] == "discrete_empirical" and diag["n_values"] == len(expected)
    rare = [v for v, c in by_value.items() if c < m]
    assert not set(rare) & set(model.values.tolist())
    # every stored probability is coarsened to the policy's digits
    digits = pol.significant_digits
    for p in model.probs:
        assert float(f"{p:.{digits}g}") == pytest.approx(p, rel=1e-12)


def test_few_valued_times_recovered_and_left_alone_by_time_of_day():
    """A batch timestamp (a few export times, each on many rows) next to an event timestamp:
    generated batch values are the source's values with the source's shares; no calendar or
    time of day moves them, and the column's notes say why."""
    r = np.random.default_rng(3)
    n = 6_000
    batch = _batches([4_800, 900, 240, 60], seed=4).astype(np.int64)
    event = (T0.astype(np.int64) + r.integers(0, 200 * 86_400, n) * 1_000_000
             + (r.normal(13, 3, n).clip(0, 23.9) * 3_600e6).astype(np.int64) % 86_400_000_000)
    df = pl.DataFrame({"batch": pl.Series(batch).cast(pl.Datetime("us")),
                       "event": pl.Series(event).cast(pl.Datetime("us")),
                       "amount": np.round(r.lognormal(3, 1, n), 2)})
    fp = Profiler(seed=0).fit(df)
    assert fp.manifest.model.marginals["batch"].kind == "discrete_empirical"
    assert "batch" not in {c.column for c in fp.manifest.model.intraday}
    assert "batch" not in {c.column for c in fp.manifest.model.calendars}
    col = next(c for c in fp.manifest.columns if c.name == "batch")
    assert any("ADR-0022" in note for note in col.notes)
    syn = Generator(fp).generate(20_000, seed=1)
    real = df["batch"].value_counts(normalize=True, name="p").sort("batch")
    gen = syn["batch"].value_counts(normalize=True, name="p").sort("batch")
    assert set(gen["batch"].to_list()) <= set(real["batch"].to_list())
    joined = real.join(gen, on="batch", suffix="_g")
    assert np.max(np.abs(joined["p"].to_numpy() - joined["p_g"].to_numpy())) < 0.02


# ---------------------------------------------------------------------------------------------
# Dates written as whole numbers
# ---------------------------------------------------------------------------------------------


def _date_numbers(n: int, seed: int, start: str = "2023-01-01", span: int = 500) -> np.ndarray:
    r = np.random.default_rng(seed)
    days = (np.datetime64(start) + r.integers(0, span, n).astype("timedelta64[D]"))
    d = pl.Series(days).cast(pl.Date)
    return (d.dt.year().cast(pl.Int64) * 10_000 + d.dt.month().cast(pl.Int64) * 100
            + d.dt.day().cast(pl.Int64)).to_numpy()


def test_date_number_rule():
    assert is_date_number(_date_numbers(2_000, 0).astype(np.float64))
    bad = _date_numbers(2_000, 0).astype(np.float64)
    bad[5] = 20231301.0                                       # month 13
    assert not is_date_number(bad)
    bad[5] = 20230230.0                                       # 30 February
    assert not is_date_number(bad)
    # too little variety: a handful of dates, or one month only
    assert not is_date_number(np.array([20240101.0, 20240102.0] * 100))
    assert not is_date_number(np.arange(20240101, 20240131, dtype=np.float64))
    # a smooth integer column over the same range is not one
    smooth = np.random.default_rng(1).integers(20_000_000, 21_000_000, 500).astype(np.float64)
    assert not is_date_number(smooth)
    assert not is_date_number(np.arange(1, 2_000, dtype=np.float64))


def test_date_number_codec_round_trip():
    v = np.array([20240131.0, 20240229.0, np.nan, 19991231.0])
    days = date_number_days(v)
    assert np.isnan(days[2]) and np.isnan(date_number_days(np.array([20241200.0])))[0]
    np.testing.assert_array_equal(days_date_number(days)[[0, 1, 3]], v[[0, 1, 3]])
    col = ColumnSchema(name="d", physical_dtype="Int64", logical_type=LogicalType.DATETIME,
                       datetime_unit="d", is_date=True, pattern=DATE_NUMBER_PATTERN)
    s = values_to_column(days, col)
    assert s.dtype == pl.Int64 and s.to_list() == [20240131, 20240229, None, 19991231]
    np.testing.assert_array_equal(column_to_values(s, col), days)


def test_date_number_profiled_as_date():
    df = pl.DataFrame({"d": _date_numbers(3_000, 2)})
    (col,) = profile_structure(df, policy="standard")
    assert col.logical_type == LogicalType.DATETIME and col.is_date
    assert col.pattern == DATE_NUMBER_PATTERN and col.physical_dtype == "Int64"
    assert any("ADR-0022" in note for note in col.notes)


@pytest.fixture(scope="module")
def numbered():
    r = np.random.default_rng(5)
    n = 6_000
    opened = _date_numbers(n, 6)
    days = date_number_days(opened.astype(np.float64))
    closed = days_date_number(days + r.integers(0, 60, n)).astype(np.int64)
    df = pl.DataFrame({"opened": opened, "closed": closed,
                       "amount": np.round(r.lognormal(3, 1, n), 2),
                       "kind": r.choice(["a", "b", "c"], n)})
    return df, Profiler(seed=0).fit(df)


def test_date_numbers_recovered(numbered):
    """Every generated value is a valid date, in the source's range, and the distribution of
    the months is the source's (before this change about one value in five was not a date)."""
    df, fp = numbered
    assert sorted(fp.manifest.model.date_numbers) == ["closed", "opened"]
    syn = Generator(fp).generate(20_000, seed=1)
    for c in ("opened", "closed"):
        assert syn[c].dtype == pl.Int64
        v = syn[c].to_numpy().astype(np.float64)
        assert np.isfinite(date_number_days(v)).all()
        real_m = np.bincount((df[c].to_numpy() // 100) % 100, minlength=13)[1:]
        gen_m = np.bincount((syn[c].to_numpy() // 100) % 100, minlength=13)[1:]
        tv = 0.5 * np.abs(real_m / real_m.sum() - gen_m / gen_m.sum()).sum()
        assert tv < 0.05
    # closed is never before opened in the source; the engine keeps that order
    o = date_number_days(syn["opened"].to_numpy().astype(np.float64))
    c_ = date_number_days(syn["closed"].to_numpy().astype(np.float64))
    assert np.mean(c_ >= o) > 0.99


@pytest.mark.parametrize("policy", POLICIES)
def test_date_numbers_store_what_a_date_column_stores(policy):
    """Nothing new is stored: the marginal of a date written as a number is the marginal of
    the same dates given as a date column (a policy-limited quantile grid of day numbers)."""
    nums = _date_numbers(4_000, 7)
    as_date = pl.Series("d", date_number_days(nums.astype(np.float64))).cast(pl.Int32) \
        .cast(pl.Date)
    a = Profiler(policy=policy, seed=0).fit(pl.DataFrame({"d": nums}))
    b = Profiler(policy=policy, seed=0).fit(pl.DataFrame({"d": as_date}))
    sa, sb = a.manifest.model.marginals["d"], b.manifest.model.marginals["d"]
    assert sa.kind == sb.kind and sa.params == sb.params
    for k in sa.arrays:
        np.testing.assert_array_equal(a.arrays.get(sa.arrays[k]), b.arrays.get(sb.arrays[k]))


def test_date_numbers_section_is_binding(numbered, tmp_path):
    df, fp = numbered
    doc = json.loads(fp.manifest.model_dump_json())
    assert doc["model"]["date_numbers"]
    # the section is written only when used
    plain = Profiler(seed=0).fit(df.drop("opened", "closed"))
    assert "date_numbers" not in json.loads(plain.manifest.model_dump_json())["model"]
    # the schema and the section must agree
    broken = fp.manifest.model_copy(deep=True)
    broken.model.date_numbers = ["opened"]
    with pytest.raises(FingerprintError, match="date_numbers"):
        compile_plan(Fingerprint(broken, fp.arrays))
    broken.model.date_numbers = ["opened", "closed", "amount"]
    with pytest.raises(FingerprintError, match="date_numbers"):
        compile_plan(Fingerprint(broken, fp.arrays))


def test_date_numbers_in_expressions(numbered):
    """A date written as a number is a date in expressions (derived columns, constraints),
    in the profiler's frame and in the generated one."""
    df, fp = numbered
    from ectype.fingerprint import expressions
    by_name = {c.name: c for c in fp.manifest.columns}
    expr = expressions.to_polars("year(opened)", by_name)
    years = df.select(expr.alias("y"))["y"].to_numpy()
    np.testing.assert_array_equal(years, df["opened"].to_numpy() // 10_000)


def test_parallel_generation_is_byte_identical(numbered, tmp_path):
    from ectype.generation.parallel import generate_parallel

    r = np.random.default_rng(8)
    df, _ = numbered
    batch = _batches([4_500, 1_200, 300], seed=9)
    df = df.with_columns(pl.Series("batch", batch.astype(np.int64)).cast(pl.Datetime("us")),
                         _fixed_width_numbers(df.height, 10))
    fp = Profiler(seed=0).fit(df.sample(fraction=1.0, seed=int(r.integers(100))))
    path = tmp_path / "t.dfp"
    fp.save(str(path))
    seq, par = tmp_path / "seq.parquet", tmp_path / "par.parquet"
    Generator.from_fingerprint(path).generate_to(seq, 5_000, 4, chunk_size=1_300)
    generate_parallel(path, 5_000, 4, chunk_size=1_300, workers=2, path=par)
    assert par.read_bytes() == seq.read_bytes()


# ---------------------------------------------------------------------------------------------
# Numbers kept as text keep their written form
# ---------------------------------------------------------------------------------------------


def _fixed_width_numbers(n: int, seed: int, small_decade_rows: int = 0) -> pl.Series:
    """A fixed-width text column of a statistics file: rates written with one decimal
    (``4.0`` included) and counts written as whole numbers, right-aligned to 12 characters,
    a few missing values written as ``-``."""
    r = np.random.default_rng(seed)
    rate = np.round(r.gamma(4.0, 1.5, n // 2), 1).clip(1.0, 99.9)
    count = np.rint(r.lognormal(11, 1.2, n - n // 2)).clip(1_000, None)
    out = [f"{x:.1f}" for x in rate] + [f"{int(x)}" for x in count]
    out += ["0.123456"] * small_decade_rows        # a decade of its own (0.1 to 1), 6 decimals
    out = [s.rjust(12) for s in out]
    out[:5] = ["-".rjust(12)] * 5
    return pl.Series("value", r.permutation(np.array(out, dtype=object)).tolist(),
                     dtype=pl.String)


def test_written_form_detected():
    from ectype.io.values import numeric_style
    (col,) = profile_structure(pl.DataFrame({"value": _fixed_width_numbers(4_000, 0)}),
                               policy="standard")
    assert col.logical_type == LogicalType.CONTINUOUS
    width, decimals, na = numeric_style(col.pattern)
    # five cells written "-" are fewer than the minimum: no missing-value token is stored
    # (ADR-0031, third form; they are read as empty cells), from the minimum on it is
    assert width == 12 and na is None
    values = _fixed_width_numbers(4_000, 0).to_list()
    plain = [i for i, v in enumerate(values) if v.strip() != "-"][:5]
    for i in plain:
        values[i] = "-".rjust(12)
    (col10,) = profile_structure(pl.DataFrame({"value": pl.Series("value", values,
                                                                  dtype=pl.String)}),
                                 policy="standard")
    assert numeric_style(col10.pattern)[2] == "-"
    assert decimals[0] == 1 and decimals[3] == 0 and decimals[5] == 0
    assert any("written as in the source" in note for note in col.notes)
    # plain numbers as text (no padding, one form): the pattern is the bare parse rule
    plain = pl.Series("v", [f"{x:.2f}" for x in np.random.default_rng(1).normal(50, 5, 500)])
    (col2,) = profile_structure(pl.DataFrame({"v": plain}), policy="standard")
    assert col2.pattern == "numeric_parse"


@pytest.mark.parametrize("policy", POLICIES)
def test_written_form_decades_follow_the_policy(policy):
    """A decade gets a written form of its own only when ``max(min_category_support, 5)``
    rows lie in it: seven rows written with six decimals are kept under ``research`` only."""
    from ectype.io.values import numeric_style
    pol = resolve_policy(policy)
    (col,) = profile_structure(
        pl.DataFrame({"value": _fixed_width_numbers(4_000, 2, small_decade_rows=7)}),
        policy=policy)
    decimals = numeric_style(col.pattern)[1]
    assert (decimals.get(-1) == 6) == (7 >= max(pol.min_category_support, 5))
    assert all(isinstance(d, int) for d in decimals.values())


def test_written_form_recovered_and_readable_without_it():
    from ectype.io.values import numeric_rule
    df = pl.DataFrame({"value": _fixed_width_numbers(6_000, 3),
                       "group": np.random.default_rng(4).choice(["a", "b"], 6_000)})
    fp = Profiler(seed=0).fit(df)
    syn = Generator(fp).generate(10_000, seed=1)
    s = syn["value"]
    assert (s.str.len_chars() == 12).all()
    t = s.str.strip_chars()
    num = t.cast(pl.Float64, strict=False)
    small, big = t.filter(num < 100), t.filter(num >= 1_000)
    assert small.str.contains(r"^[0-9]+\.[0-9]$").all()
    assert not big.str.contains(r"\.").any()
    assert (t.filter(num.is_null()) == "-").all()
    # the parse rule alone (what a reader without the written form uses) still reads it
    col = next(c for c in fp.manifest.columns if c.name == "value")
    assert numeric_rule(col.pattern) == "numeric_parse"
    back = column_to_values(s, col)
    np.testing.assert_allclose(back[np.isfinite(back)], num.drop_nulls().to_numpy())


# ---------------------------------------------------------------------------------------------
# A model may not make a point mass the data do not have
# ---------------------------------------------------------------------------------------------


def _amount_column() -> ColumnSchema:
    return ColumnSchema(name="x", physical_dtype="Float64", logical_type=LogicalType.CONTINUOUS,
                        decimals=2)


@pytest.mark.parametrize("policy", POLICIES)
def test_clipped_family_refused_when_the_data_have_no_spike(policy):
    """A positive amount that is nearly normal but close to zero: the normal family puts about
    3% of its mass below zero, which its bound turns into rows of exactly 0. No source row is
    0, so the family is refused and generated values have no spike. Nothing new is stored:
    the decision only changes which existing model is kept."""
    r = np.random.default_rng(0)
    x = np.round(np.abs(r.normal(1.7e9, 1.0e9, 3_000)) + 3e7, 2)
    model, diag = fit_marginal(x, _amount_column(), policy, np.random.default_rng(1))
    assert diag["chosen"] != "normal"
    reasons = " ".join(diag["candidates"]["normal"]["reject_reasons"])
    assert "point mass the data do not have" in reasons
    from ectype.profiling.univariate import marginal_note
    assert "not used" in (marginal_note(diag, resolve_policy(policy)) or "")
    q = model.ppf((np.arange(4_000) + 0.5) / 4_000)
    assert np.mean(q == q.min()) < 0.005


def test_family_kept_when_its_mass_is_in_the_data():
    """A normal far from its bound makes no point mass and is kept; a zero-inflated amount
    whose zeros are in the data is not refused for its zeros."""
    r = np.random.default_rng(2)
    x = np.round(r.normal(500.0, 20.0, 3_000), 2)
    _, diag = fit_marginal(x, _amount_column(), "standard", np.random.default_rng(1))
    assert diag["chosen"] == "normal"
    z = np.where(r.random(3_000) < 0.3, 0.0, np.round(r.lognormal(5, 0.5, 3_000), 2))
    model, diag = fit_marginal(z, _amount_column(), "standard", np.random.default_rng(1))
    q = model.ppf((np.arange(4_000) + 0.5) / 4_000)
    assert abs(np.mean(q == 0.0) - 0.3) < 0.03


# ---------------------------------------------------------------------------------------------
# Dates with spikes
# ---------------------------------------------------------------------------------------------


def _spiky_dates(n: int, seed: int, rare_rows: int = 0) -> pl.Series:
    """End dates: 10% on one closing date, 5% on another, the rest spread over 20 years, and
    ``rare_rows`` rows on a third date."""
    r = np.random.default_rng(seed)
    base = np.datetime64("2000-01-01")
    days = base + r.integers(0, 7_300, n).astype("timedelta64[D]")
    u = r.random(n)
    days = np.where(u < 0.10, np.datetime64("2017-06-30"),
                    np.where(u < 0.15, np.datetime64("2021-12-31"), days))
    days[:rare_rows] = np.datetime64("2019-03-15")
    return pl.Series("ended", days.astype("datetime64[us]"))


@pytest.mark.parametrize("policy", POLICIES)
def test_date_spikes_kept_by_the_category_rule(policy):
    """A date column (every value at midnight) with spikes gets the spike-and-slab model; a
    date is stored exactly only when ``max(min_category_support, 5)`` rows hold it: the
    seven-row date is stored under ``research`` only, the two closing dates always."""
    pol = resolve_policy(policy)
    s = _spiky_dates(6_000, 0, rare_rows=7)
    col = ColumnSchema(name="ended", physical_dtype="Datetime(time_unit='us', time_zone=None)",
                       logical_type=LogicalType.DATETIME, datetime_unit="us")
    x = column_to_values(s, col)
    model, diag = fit_marginal(x, col, pol, np.random.default_rng(0))
    assert diag["chosen"] == "mixed"
    atoms = set(np.asarray(model.atoms).tolist())
    us = lambda d: float(np.datetime64(d, "us").astype(np.int64))  # noqa: E731
    assert {us("2017-06-30"), us("2021-12-31")} <= atoms
    counts = dict(zip(*np.unique(x, return_counts=True), strict=True))
    assert all(counts[a] >= max(pol.min_category_support, 5) for a in atoms)
    if 7 < max(pol.min_category_support, 5):
        assert us("2019-03-15") not in atoms


def test_date_spikes_recovered_timestamps_with_a_time_of_day_left_as_before():
    s = _spiky_dates(8_000, 1)
    r = np.random.default_rng(2)
    stamp = (_spiky_dates(8_000, 3).cast(pl.Int64)
             + r.integers(0, 86_400, s.len()) * 1_000_000).cast(pl.Datetime("us"))
    stamp = stamp.alias("stamped")
    df = pl.DataFrame([s, stamp, pl.Series("x", r.normal(size=s.len()))])
    fp = Profiler(seed=0).fit(df)
    assert fp.manifest.model.marginals["ended"].kind == "mixed"
    ended = next(c for c in fp.manifest.columns if c.name == "ended")
    assert any(note.startswith("dates with spikes") for note in ended.notes)
    assert fp.manifest.model.marginals["stamped"].kind == "empirical"
    syn = Generator(fp).generate(20_000, seed=1)
    gen = syn["ended"]
    for day, share in (("2017-06-30", 0.10), ("2021-12-31", 0.05)):
        at = int(np.datetime64(day, "us").astype(np.int64))
        got = float((gen.cast(pl.Int64) == at).mean())
        assert abs(got - share) < 0.015
    assert (gen.dt.hour() == 0).all()
