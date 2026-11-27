"""Acceptance tests for structural relationship modeling (ADR-0005).

Relationships such as ``end = start + duration`` used to be enforced by rejecting generated
rows, which distorts the columns involved. With ``Profiler(structure="auto")`` (the default) they
are modeled directly and hold by construction:

* ``start <= end`` dates with a variable duration: the synthetic durations match the real ones
  (KS), nothing is violated or rejected, and the sealed ``univariate.tail:end`` passes;
* the signup/last example (``last = signup + U(0, 50)``, 4000 rows, ``signup <= last``): the
  sealed ``univariate.tail:last`` target that rejection used to break passes, and so does the
  whole validation;
* ``total = qty * price`` is exact on every row, at the source precision;
* chains and nulls in the base column generate correctly;
* Adult and credit-default: no transform is detected, so the fitted model is the one
  ``structure="off"`` fits (fidelity unchanged).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import stats

from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.validation.validator import validate

REPO = Path(__file__).resolve().parents[2]
EPOCH = np.datetime64("2021-01-01")


def _days(x: np.ndarray) -> pl.Series:
    return pl.Series(EPOCH + np.asarray(x, dtype=np.int64).astype("timedelta64[D]"))


def _sealed(report, target_id: str):
    return next(r for r in report.sections["sealed"].results if r.id == target_id)


# ---------------------------------------------------------------------------------------------
# start <= end with a variable duration
# ---------------------------------------------------------------------------------------------


def _jobs(seed: int = 0, n: int = 4000) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    start = r.integers(0, 1500, n)
    duration = np.round(r.gamma(1.5, 12.0, n)).astype(np.int64)
    amount = np.round(20 + 3 * duration + r.normal(0, 15, n), 2)   # depends on the duration
    return pl.DataFrame({"start": _days(start), "end": _days(start + duration),
                         "amount": amount})


def _durations(df: pl.DataFrame) -> np.ndarray:
    return (df["end"] - df["start"]).dt.total_days().to_numpy()


def test_dates_start_end_variable_duration():
    df = _jobs()
    fp = Profiler(seed=0, constraints=["start <= end"]).fit(df)
    [t] = fp.manifest.model.transforms
    assert (t.kind, t.target, t.inputs, t.params["unit"]) == ("difference", "end", ["start"],
                                                              "d")
    gen = Generator(fp)
    syn = gen.generate(4000, seed=1)
    assert syn.schema == df.schema

    # durations match the real distribution
    real, synth = _durations(df), _durations(syn)
    ks = stats.ks_2samp(real, synth)
    assert ks.statistic < 0.04 and ks.pvalue > 0.01, ks
    # ... and keep their dependence on the other columns
    rho_real = stats.spearmanr(real, df["amount"]).statistic
    rho_syn = stats.spearmanr(synth, syn["amount"]).statistic
    assert abs(rho_real - rho_syn) < 0.05, (rho_real, rho_syn)
    # 0 violations, nothing rejected
    assert (synth >= 0).all()
    assert gen.last_manifest.constraints["user_1"].violations == 0
    assert gen.last_manifest.acceptance_rate == pytest.approx(1.0)
    # the sealed tail target of the modeled-through column passes
    report = validate(fp, syn)
    assert _sealed(report, "univariate.tail:end").passed
    assert report.constraints[0].passed

    # the same table with rejection only: durations are distorted and rows are rejected (with
    # the Gaussian copula; the default chain copula draws 96% of its rows in order here)
    off = Profiler(seed=0, constraints=["start <= end"], structure="off",
                   joint="gaussian_copula").fit(df)
    gen_off = Generator(off)
    syn_off = gen_off.generate(4000, seed=1)
    assert gen_off.last_manifest.acceptance_rate < 0.9
    assert stats.ks_2samp(real, _durations(syn_off)).statistic > 5 * ks.statistic


# ---------------------------------------------------------------------------------------------
# the signup/last example
# ---------------------------------------------------------------------------------------------


def _signups(seed: int = 2, n: int = 4000) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    signup = r.uniform(0, 50, n)
    return pl.DataFrame({"signup": signup, "last": signup + r.uniform(0, 50, n)})


def test_signup_last_tail_passes():
    df = _signups()
    fp = Profiler(seed=0, constraints=["signup <= last"]).fit(df)
    assert [(t.kind, t.target) for t in fp.manifest.model.transforms] == [("difference",
                                                                           "last")]
    gen = Generator(fp)
    syn = gen.generate(4000, seed=1)
    assert gen.last_manifest.acceptance_rate == pytest.approx(1.0)
    report = validate(fp, syn)
    tail = _sealed(report, "univariate.tail:last")
    assert tail.passed, (tail.distance, tail.tolerance)
    assert report.passed, report.summary()

    # with rejection the tail of `last` is what moves (the previous failure)
    off = Profiler(seed=0, constraints=["signup <= last"], structure="off").fit(df)
    gen_off = Generator(off)
    off_report = validate(off, gen_off.generate(4000, seed=1))
    assert gen_off.last_manifest.acceptance_rate < 0.99
    assert _sealed(off_report, "univariate.tail:last").distance > 2 * tail.distance


# ---------------------------------------------------------------------------------------------
# total = qty * price
# ---------------------------------------------------------------------------------------------


def _orders(seed: int = 3, n: int = 3000) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    qty = r.poisson(2.5, n) + 1
    price = np.round(r.gamma(3.0, 8.0, n), 2)
    return pl.DataFrame({"qty": qty, "price": price, "total": np.round(qty * price, 2),
                         "channel": r.choice(["web", "store"], n, p=[0.7, 0.3])})


def _decimals_ok(s: pl.Series, decimals: int) -> bool:
    scaled = s.to_numpy() * 10**decimals
    return bool(np.all(np.abs(scaled - np.round(scaled)) < 1e-6))


@pytest.mark.parametrize("how", ["suggested", "confirmed"])
def test_total_is_qty_times_price_on_every_row(how):
    df = _orders()
    if how == "suggested":            # detected without being declared
        fp = Profiler(seed=0).fit(df)
    else:                             # declared, in the form the suggestion takes
        fp = Profiler(seed=0, constraints=["abs(total - qty * price) <= 0.01"],
                      structure="confirmed", suggest_constraints=False).fit(df)
    [t] = fp.manifest.model.transforms
    assert (t.kind, t.target, sorted(t.inputs), t.params["op"], t.params["decimals"]) == (
        "identity", "total", ["price", "qty"], "*", 2)
    assert "total" not in fp.manifest.model.marginals
    gen = Generator(fp)
    syn = gen.generate(5000, seed=2)
    assert syn.schema == df.schema
    expected = (syn["qty"] * syn["price"]).round(2)
    assert (syn["total"] - expected).abs().max() == 0.0          # exact on every row
    assert _decimals_ok(syn["total"], 2) and _decimals_ok(syn["price"], 2)
    assert gen.last_manifest.acceptance_rate == pytest.approx(1.0)
    report = validate(fp, syn)
    assert all(c.passed for c in report.constraints)
    assert report.sections["sealed"].n_failed <= 1


# ---------------------------------------------------------------------------------------------
# chains and nulls
# ---------------------------------------------------------------------------------------------


def test_chain_generates_every_ordering_by_construction():
    r = np.random.default_rng(4)
    n = 3000
    created = r.integers(0, 1000, n)
    shipped = created + 1 + np.round(r.gamma(2.0, 2.0, n)).astype(np.int64)
    delivered = shipped + 1 + np.round(r.gamma(3.0, 1.5, n)).astype(np.int64)
    df = pl.DataFrame({"created": _days(created), "shipped": _days(shipped),
                       "delivered": _days(delivered)})
    fp = Profiler(seed=0).fit(df)                 # auto: from the suggestions alone
    assert [(t.target, t.inputs) for t in fp.manifest.model.transforms] == [
        ("shipped", ["created"]), ("delivered", ["shipped"])]
    implied = fp.manifest.diagnostics["structure"]["implied"]
    assert [d["expression"] for d in implied] == ["created < delivered"]
    assert "created <= shipped <= delivered" in implied[0]["reason"]
    syn = Generator(fp).generate(3000, seed=1)
    assert ((syn["created"] <= syn["shipped"]) & (syn["shipped"] <= syn["delivered"])).all()
    for a, b in (("created", "shipped"), ("shipped", "delivered")):
        real = (df[b] - df[a]).dt.total_days().to_numpy()
        synth = (syn[b] - syn[a]).dt.total_days().to_numpy()
        assert stats.ks_2samp(real, synth).statistic < 0.05


def test_nulls_in_the_base_column():
    r = np.random.default_rng(5)
    n = 4000
    start = r.normal(100, 20, n)
    end = start + r.gamma(2.0, 2.0, n)
    no_start = r.random(n) < 0.10                 # no start: no end either
    no_end = r.random(n) < 0.05                   # end not recorded yet
    df = pl.DataFrame({"start": np.where(no_start, np.nan, start),
                       "end": np.where(no_start | no_end, np.nan, end),
                       "x": r.normal(size=n)}).with_columns(pl.all().fill_nan(None))
    fp = Profiler(seed=0, constraints=["start <= end"]).fit(df)
    assert [t.target for t in fp.manifest.model.transforms] == ["end"]
    syn = Generator(fp).generate(n, seed=1)
    assert syn.filter(pl.col("start").is_null())["end"].null_count() == \
        syn["start"].null_count()                 # a missing start means a missing end
    for col in ("start", "end"):
        assert abs(syn[col].null_count() - df[col].null_count()) / n < 0.025
    both = syn.drop_nulls(["start", "end"])
    assert (both["start"] <= both["end"]).all()
    assert validate(fp, syn).sections["calibration"].n_failed == 0


# ---------------------------------------------------------------------------------------------
# Adult and credit default: unchanged
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("name", ["adult", "credit_default"])
def test_benchmark_fingerprints_are_unchanged(name):
    """Protocol: 80/20 split with seed 0, ``Profiler(seed=1)``. No structural relationship is
    detected on either table, so ``auto`` fits exactly the model ``off`` fits
    (``test_off_mode_matches_auto_when_nothing_is_detected``): fidelity is unchanged by
    construction. Measured sealed / holdout passes, off -> auto: adult 118/129 / 219/230 ->
    118/129 / 219/230; credit_default 298/421 / 610/731 -> 298/421 / 610/731."""
    sys.path.insert(0, str(REPO / "benchmarks"))
    try:
        from fetch import load_dataset

        df = load_dataset(name)
    except Exception as exc:  # noqa: BLE001 - offline and not cached: nothing to check
        pytest.skip(f"benchmark dataset {name!r} is not available: {exc}")
    finally:
        sys.path.remove(str(REPO / "benchmarks"))
    df = df.sample(fraction=1.0, shuffle=True, seed=0)
    train = df.head(int(round(0.8 * df.height)))
    fp = Profiler(seed=1).fit(train)
    assert fp.manifest.model.transforms == [] and fp.manifest.model.orderings == []
    structure = fp.manifest.diagnostics["structure"]
    assert structure["mode"] == "auto" and structure["applied"] == []
    assert structure["enforced"] == []
    assert not any(k.startswith("__delta__") for k in fp.manifest.model.marginals)
