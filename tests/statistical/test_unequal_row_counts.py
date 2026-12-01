"""Verdicts when the two sides have very different row counts.

The correlation ratio and Cramér's V cannot fall below zero. On two unrelated columns they sit
at about ``sqrt(levels / rows)``: 0.05 for eight groups in 3,000 rows, 0.003 in a million. A
fingerprint of a small table therefore records a visible "association" between unrelated
columns, and a large sample of a correct model shows almost none. ``null_level_step`` discounts
that expected difference before the noise test, in ``validate`` and in ``compare``; a real
association that is lost is still reported."""

from __future__ import annotations

import math
import warnings

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.comparison import null_level_step

GROUPS = ["north", "south", "east", "west", "centre", "coast", "hills", "plains"]
ASSOCIATION = ("bivariate.correlation_ratio", "bivariate.cramers_v")


def _table(n: int, seed: int, effect: float = 0.0) -> pl.DataFrame:
    """Eight groups, a score missing on a third of the rows, a second label and an amount.
    With ``effect`` 0 nothing depends on anything; otherwise the score depends on the group."""
    r = np.random.default_rng(seed)
    g = r.integers(0, len(GROUPS), n)
    score = r.normal(50.0, 10.0, n) + effect * (g - 3.5)
    score[r.random(n) < 0.35] = np.nan
    return pl.DataFrame({
        "region": [GROUPS[i] for i in g],
        "tier": r.choice(["a", "b", "c", "d", "e"], n, p=[0.4, 0.25, 0.2, 0.1, 0.05]),
        "score": score,
        "amount": r.gamma(2.0, 30.0, n).round(2),
    })


def _fit(df: pl.DataFrame, seed: int = 0) -> ectype.Fingerprint:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ectype.fit(df, seed=seed)


@pytest.mark.parametrize("seed", range(4))
def test_unrelated_columns_pass_at_any_number_of_generated_rows(seed):
    fp = _fit(_table(4000, seed))
    gen = ectype.Generator(fp)
    for rows in (4000, 400_000):
        rep = ectype.validate(fp, gen.generate(rows, seed=1))
        failed = [t for t in rep.sealed_decision["failed"] if t.startswith(ASSOCIATION)]
        assert not failed, (seed, rows, failed)


def test_a_lost_association_still_fails():
    """The discount is the difference of two expected values given the association seen on the
    larger side, so it is small when the association is real: rows that lose it are reported."""
    df = _table(4000, 0, effect=4.0)
    fp = _fit(df)
    syn = ectype.Generator(fp).generate(400_000, seed=1)
    assert not [t for t in ectype.validate(fp, syn).sealed_decision["failed"]
                if t.startswith(ASSOCIATION)]
    r = np.random.default_rng(0)
    shuffled = syn["score"].to_numpy()[r.permutation(syn.height)]
    broken = syn.with_columns(pl.Series("score", shuffled))
    rep = ectype.validate(fp, broken)
    assert not rep.passed
    sealed = {t.id for t in fp.open_seal().targets}
    lost = "bivariate.correlation_ratio:region|score"
    if lost in sealed:
        assert lost in rep.sealed_decision["failed"]


def test_step_values():
    fp = _fit(_table(4000, 0))
    target = next(t for t in [*fp.open_seal().targets, *fp.calibration.targets]
                  if t.metric == "bivariate.correlation_ratio"
                  and set(t.columns) == {"region", "score"})
    present = 4000 * (1 - fp.manifest.columns[2].null_fraction)
    assert fp.manifest.columns[2].name == "score"
    small, large = math.sqrt(7 / present), math.sqrt(7 / (present * 100))
    # unrelated columns, few rows against many: the whole expected gap
    step = null_level_step(fp, target, small, large, 4000, 400_000)
    assert step == pytest.approx(small - large, rel=0.02)
    # the same row counts: nothing to discount
    assert null_level_step(fp, target, small, small, 4000, 4000) == 0.0
    # a real association: next to nothing
    assert null_level_step(fp, target, 0.4, 0.4, 4000, 400_000) < 0.004
    # other metrics, unknown rows: zero
    other = next(t for t in fp.open_seal().targets if t.metric.startswith("univariate."))
    assert null_level_step(fp, other, 0.1, 0.0, 4000, 400_000) == 0.0
    assert null_level_step(fp, target, small, large, None, 400_000) == 0.0


def test_fingerprints_of_one_population_at_two_sizes_do_not_drift_on_unrelated_pairs():
    small, large = _fit(_table(3000, 1)), _fit(_table(300_000, 2))
    drift = ectype.compare(small, large)
    drifted = [r.id for r in drift.drifted_targets if r.id.startswith(ASSOCIATION)]
    assert not drifted, drifted


def _customers(n: int = 5000, seed: int = 7) -> pl.DataFrame:
    """A made-up customers table of the kind a first user brings: ids, names, e-mails, plans,
    dates, money, a count with two rates mixed, a rating missing on a third of the rows."""
    import datetime as dt

    r = np.random.default_rng(seed)
    first = ["Ana", "Ben", "Chloe", "Dev", "Elle", "Finn", "Gia", "Hugo", "Ivy", "Jon", "Kai",
             "Lena", "Mo", "Nia", "Omar", "Pia"]
    last = ["Adams", "Baker", "Chen", "Diaz", "Evans", "Fox", "Garcia", "Hill", "Iyer", "Jones",
            "Kim", "Lopez", "Moore", "Ng", "Owens", "Patel"]
    names = [f"{r.choice(first)} {r.choice(last)}" for _ in range(n)]
    plan = r.choice(["free", "starter", "team", "enterprise"], n, p=[0.55, 0.28, 0.14, 0.03])
    price = {"free": 0.0, "starter": 19.0, "team": 79.0, "enterprise": 499.0}
    signup = [dt.date(2023, 1, 1) + dt.timedelta(days=int(d)) for d in r.integers(0, 900, n)]
    last_seen = [s + dt.timedelta(days=int(d)) for s, d in zip(signup, r.gamma(2.0, 60.0, n))]
    seats = np.where(plan == "free", 1, r.poisson(4, n) + 1)
    country = r.choice(["US", "GB", "DE", "FR", "IN", "BR", "JP", "CA"], n,
                       p=[0.42, 0.12, 0.1, 0.08, 0.1, 0.07, 0.05, 0.06])
    tickets = r.poisson(np.where(plan == "enterprise", 6, 1.2))
    nps = r.integers(0, 11, n).astype(float)
    nps[r.random(n) < 0.35] = np.nan
    return pl.DataFrame({
        "customer_id": np.arange(100001, 100001 + n), "name": names,
        "email": [f"{a.lower().replace(' ', '.')}{i}@example.com" for i, a in enumerate(names)],
        "country": country, "plan": plan, "seats": seats,
        "monthly_revenue": np.array([price[p] for p in plan]) * seats,
        "signup_date": signup, "last_seen": last_seen, "support_tickets": tickets, "nps": nps})


def test_first_user_table_validates_at_any_size(monkeypatch):
    """The README's first run: fit a small table with the defaults, generate many more rows,
    validate. Country and rating are unrelated; in 3,250 rated rows their correlation ratio
    reads 0.068 by chance, and 300,000 generated rows read 0.006. Without the discount that
    difference fails the verdict; the support-ticket count (two rates mixed) is the case of
    ``test_count_family_must_fit_as_well_as_the_observed_shares``."""
    import ectype.fingerprint.comparison as comparison

    fp = _fit(_customers())
    selection = fp.diagnostics["marginal_selection"]
    chosen = {name: d.get("chosen") for name, d in selection.items() if isinstance(d, dict)}
    assert chosen["support_tickets"] == "discrete_empirical"
    gen = ectype.Generator(fp)
    for rows in (5000, 50_000):
        assert ectype.validate(fp, gen.generate(rows, seed=42)).passed, rows
    syn = gen.generate(300_000, seed=42)
    rep = ectype.validate(fp, syn)
    assert rep.passed and not rep.sealed_decision["failed"]
    monkeypatch.setattr(comparison, "null_level_step", lambda *a, **k: 0.0)
    without = ectype.validate(fp, syn)
    # (restated, ADR-0031: the targets are built on rank-only values and the pair target is
    # now drawn into the calibration set; it is still built, and the table validates without
    # the discount too)
    assert "bivariate.correlation_ratio:country|nps" in {
        r.id for name in ("calibration", "sealed") for r in without.sections[name].results}
    assert without.sealed_decision["failed"] == []


def test_sealed_decision_discounts_the_step():
    from ectype.fingerprint.schema import Target
    from ectype.validation.report import TargetResult
    from ectype.validation.validator import sealed_decision

    tid = "bivariate.correlation_ratio:country|nps"
    target = Target(id=tid, metric="bivariate.correlation_ratio", columns=["country", "nps"],
                    value=0.0676, tolerance=0.05,
                    params={"n": 5000, "sample_size": 5000, "noise_floor": 0.0326, "n_boot": 10})
    result = TargetResult(tid, "bivariate.correlation_ratio", "bivariate.correlation_ratio",
                          ["country", "nps"], 0.0649, 0.05, False, 0.0676, 0.0027)
    plain = sealed_decision([target], [result], source_rows=5000, synthetic_rows=1_000_000)
    assert plain["failed"] == [tid]
    step = math.sqrt(7 / 3250) - math.sqrt(7 / 650_000)
    eased = sealed_decision([target], [result], source_rows=5000, synthetic_rows=1_000_000,
                            extra_steps={tid: step})
    assert eased["failed"] == [] and eased["p_values"][tid] == 1.0
