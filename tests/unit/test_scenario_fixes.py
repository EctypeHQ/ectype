"""Scenario fixes of ADR-0025, sections 2 to 9 (fabricated specs only)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from ectype.authoring import build_from_spec
from ectype.generation.generator import Generator
from ectype.scenarios import merge, mutate


def spec(lam: float = 1.5, mu: float = 3.0, west: float = 0.25, *, dates: bool = False,
         name: str = "orders") -> dict:
    cols = [
        {"name": "order_id", "type": "identifier", "kind": "int_sequence"},
        {"name": "qty", "type": "numeric", "dist": "poisson", "lam": lam},
        {"name": "price", "type": "numeric", "dist": "lognormal", "mu": mu, "sigma": 0.5,
         "decimals": 2},
        {"name": "weight", "type": "numeric", "dist": "gamma", "a": 2.0, "scale": 1.5},
        {"name": "region", "type": "categorical",
         "probs": {"north": 0.4, "south": 0.6 - west, "west": west}},
    ]
    out = {"name": name, "columns": cols,
           "correlations": [{"columns": ["qty", "price"], "rho": -0.3}],
           "build": {"policy": "standard", "n_reference": 5000, "seed": 0}}
    if dates:
        cols += [{"name": "order_date", "type": "datetime", "start": "2024-01-01",
                  "end": "2024-12-31"},
                 {"name": "ship_date", "type": "datetime", "start": "2024-01-01",
                  "end": "2025-01-10"}]
        out["constraints"] = ["date_diff_days(ship_date, order_date) >= 1",
                              "date_diff_days(ship_date, order_date) <= 7"]
    return out


@pytest.fixture(scope="module")
def specs():
    a = build_from_spec(spec(lam=1.5))
    b = build_from_spec(spec(lam=2.5, mu=3.4, west=0.1))
    return a, b, merge([a, b], [0.7, 0.3], n_sample=5000)


# ----------------------------------------------------------- 2. a percent change is met


@pytest.mark.parametrize("col", ["qty", "price", "weight"])
@pytest.mark.parametrize("which", ["single", "merge"])
def test_a_percent_change_is_met_on_every_kind_of_number(specs, col, which):
    fp = specs[0] if which == "single" else specs[2]
    r = mutate(fp, mean_multiplier={col: 1.10}, n_sample=5000)
    assert r.checks[f"mean_multiplier[{col}]"]["within_tolerance"]
    before = Generator(fp).generate(40_000, seed=3)[col].to_numpy().astype(float)
    after = Generator(r.fingerprint).generate(40_000, seed=3)[col].to_numpy().astype(float)
    se = 4 * after.std() / np.sqrt(after.size) / before.mean()
    assert after.mean() / before.mean() == pytest.approx(1.10, abs=se + 0.003)
    if col == "qty":                      # still whole numbers, never below the parent's range
        assert np.all(after == np.round(after)) and after.min() >= before.min()


def test_a_scale_of_a_whole_number_column_keeps_its_mean(specs):
    r = mutate(specs[0], scale={"qty": 0.7}, n_sample=5000)
    before = Generator(specs[0]).generate(40_000, seed=4)["qty"].to_numpy().astype(float)
    after = Generator(r.fingerprint).generate(40_000, seed=4)["qty"].to_numpy().astype(float)
    assert after.mean() == pytest.approx(before.mean(), abs=0.03)
    assert np.all(after == np.round(after))


def test_a_shift_by_a_whole_number_is_exact(specs):
    r = mutate(specs[0], shift={"qty": 2}, n_sample=2000)
    assert "spread" not in r.fingerprint.manifest.model.marginals["qty"].params
    before = Generator(specs[0]).generate(5000, seed=5)["qty"].to_numpy()
    after = Generator(r.fingerprint).generate(5000, seed=5)["qty"].to_numpy()
    assert np.array_equal(after, before + 2)


def test_parallel_equals_sequential_for_a_spread_column(specs, tmp_path):
    import polars as pl

    from ectype.generation.parallel import generate_parallel

    fp = mutate(specs[0], mean_multiplier={"qty": 1.1}, n_sample=2000).fingerprint
    seq, par = tmp_path / "seq.parquet", tmp_path / "par.parquet"
    Generator(fp).generate_to(seq, 3000, 1, chunk_size=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        generate_parallel(fp, 3000, 1, chunk_size=1000, workers=2, path=par)
    assert pl.read_parquet(seq).equals(pl.read_parquet(par))


# ------------------------------------------- 3. a merge's whole-number tails pass validation


def test_a_merge_passes_its_sealed_tails_over_many_seeds():
    """The 99% point of a mixture of two counts sits at a step (P(qty <= 13) = 0.9899 here):
    a sample's quantile is interpolated (13.01), and one unit of a whole-number column is
    discounted for it as for a whole quantile."""
    from ectype.validation.validator import validate

    a = build_from_spec(spec(lam=4.0))
    b = build_from_spec(spec(lam=8.0, mu=3.4, west=0.1))
    m = merge([a, b], [0.7, 0.3], n_sample=20_000)
    failed = 0
    for seed in range(24):
        rows = Generator(m).generate(5000, seed=seed + 100)
        rep = validate(m, rows, seed=seed)
        failed += any(r.id == "univariate.tail:qty" for r in rep.sealed_failures)
    assert failed == 0


# ---------------------------------------------- 4. a rule that ties two columns is named


@pytest.fixture(scope="module")
def dated():
    return build_from_spec(spec(dates=True))


def test_a_rule_that_holds_a_change_back_is_named_before_generating(dated):
    from ectype.scenarios import check_rules

    dry = check_rules(dated, shift={"order_date": 30})
    assert [(x["key"], x["rule"], x["tied_to"]) for x in dry] == [
        ("shift[order_date]", "user_1", ["ship_date"])]
    assert dry[0]["expected"] < 25 and dry[0]["broken_share"] > 0.02
    r = mutate(dated, shift={"order_date": 30})
    assert not r.ok
    (lim,) = r.limits
    assert lim["achieved"] < 25 and abs(lim["expected"] - lim["achieved"]) < 5
    msg = next(m for m in r.infeasible if "user_1" in m)
    assert "'ship_date'" in msg and "shift={'order_date': 30, 'ship_date': 30}" in msg
    assert "--shift order_date=30 --shift ship_date=30" in msg


def test_moving_the_tied_columns_together_is_met(dated):
    r = mutate(dated, shift={"order_date": 30, "ship_date": 30})
    assert r.ok and not r.limits


# --------------------------------- 5. the share check of merge accounts for heavy rejection


def test_the_share_check_is_not_fooled_by_heavy_rejection(dated):
    """The rules keep about 2% of the rows: identical components were refused at a
    5,000-row sample, the shares then resting on about 50 accepted rows each."""
    for seed in range(3):
        m = merge([dated, dated], [0.5, 0.5], n_sample=5000, seed=seed)
        shares = m.manifest.diagnostics["merge_component_shares"]
        assert min(shares["rows"]) >= 50_000 and max(shares["standard_error"]) < 0.01
        assert abs(shares["achieved"][0] - 0.5) < 0.03


def test_the_share_check_still_refuses_a_real_shift():
    from ectype.errors import ScenarioError

    lo, hi = spec(mu=2.5), spec(mu=3.8)
    for s in (lo, hi):
        s["constraints"] = ["price < 40"]
    with pytest.raises(ScenarioError, match="changes the component shares"):
        merge([build_from_spec(lo), build_from_spec(hi)], [0.5, 0.5], n_sample=5000)


# ------------------------------------------------------- 6. provenance of scenario steps


def test_scenarios_record_what_their_inputs_were(specs):
    from ectype.profiler import Profiler
    from ectype.scenarios import origin

    a, b, m = specs
    assert origin(a) == {"source": "spec", "spec_current": True, "steps": []}
    moved = mutate(a, shift={"price": 1.0}, n_sample=2000).fingerprint
    assert moved.manifest.provenance.config["mode"] == "schema_driven"   # kept as it was
    step = moved.manifest.provenance.lineage[-1]
    assert step["origin"]["source"] == "spec" and step["origin"]["config"] == "parent"
    assert origin(moved) == {"source": "spec", "spec_current": False, "steps": ["mutate"]}
    comps = m.manifest.population.model_dump()["components"]
    assert [c["origin"]["source"] for c in comps] == ["spec", "spec"]
    assert origin(m)["source"] == "spec" and not origin(m)["spec_current"]
    fitted = Profiler(seed=0).fit(Generator(a).generate(2000, seed=1))
    mixed = merge([a, fitted], n_sample=2000)
    assert origin(mixed)["source"] == "mixed"
    assert [o["source"] for o in mixed.manifest.provenance.lineage[-1]["origins"]] == [
        "spec", "data"]


# ------------------------------ 8. validate reports relationships a fit did not model


def test_validate_reports_relationships_found_and_not_modeled():
    import polars as pl
    from scenario_tables import shop

    from ectype.profiler import Profiler
    from ectype.validation.validator import validate

    df = shop(1, 3000).with_columns(pl.col("order_date").dt.weekday().alias("wd"))
    auto = Profiler(seed=0).fit(df)
    assert "not_modelled" not in auto.manifest.diagnostics           # a default fit: as before
    fp = Profiler(seed=0, structure="confirmed").fit(df)
    found = {(r["kind"], r.get("expression") or r.get("key"))
             for r in fp.manifest.diagnostics["not_modelled"]}
    assert {("sum", "total == a + b + c"), ("ordering", "order_date <= ship_date"),
            ("function", "wd == weekday(order_date)"), ("entity", "bank")} <= found
    rep = validate(fp, Generator(fp).generate(5000, seed=1))
    (check,) = [c for c in rep.structural if c.name == "not_modelled"]
    assert check.passed
    rates = {(r["kind"], r.get("expression") or r.get("key")): r["rate"]
             for r in check.details["relationships"]}
    assert rates[("sum", "total == a + b + c")] < 0.9            # not kept by this fit
    assert rates[("ordering", "order_date <= ship_date")] < 1.0
    # the same check on the auto fit's rows would be 100%: the relationships hold there
    out = Generator(auto).generate(5000, seed=1)
    assert (out["total"] == out["a"] + out["b"] + out["c"]).all()


# ------------------------------------------------- 9. what a scenario changed, in numbers


def test_mutate_returns_what_moved(specs):
    a = specs[0]
    r = mutate(a, mean_multiplier={"price": 1.10}, category_probs={"region": {"west": 0.5}},
               n_sample=5000)
    e = r.effects
    assert e["price"]["change"]["mean_ratio"] == pytest.approx(1.10, abs=0.03)
    assert e["region"]["after"]["shares"]["west"] == pytest.approx(0.5, abs=0.03)
    assert e["region"]["change"]["shares"]["west"] == pytest.approx(0.25, abs=0.04)
    assert e["weight"]["change"]["mean_ratio"] == pytest.approx(1.0, abs=0.05)
    assert e["price"]["source"] == "sample" and e["price"]["n"] == 5000
    # not written into the fingerprint's diagnostics
    assert "effects" not in r.fingerprint.diagnostics["scenario"]
    assert "effects" in r.to_dict()


def test_effects_of_a_merge_from_the_model(specs):
    from ectype.scenarios import effects, summarize

    a, b, m = specs
    s = summarize(a)
    assert s["price"]["source"] == "model" and s["region"]["source"] == "model"
    assert s["region"]["shares"]["west"] == pytest.approx(0.25, abs=1e-6)
    out = effects([a, b], m)
    mix = out["mixture_of_inputs"]
    assert mix["region"]["shares"]["west"] == pytest.approx(0.7 * 0.25 + 0.3 * 0.1, abs=1e-6)
    assert out["after"]["region"]["shares"]["west"] == pytest.approx(0.205, abs=1e-6)
    assert abs(out["change"]["price"]["mean_ratio"] - 1.0) < 0.01
    rows = Generator(m).generate(40_000, seed=9)
    assert out["after"]["price"]["mean"] == pytest.approx(rows["price"].mean(), rel=0.02)


# ---------------- 3 (continued). the one-unit allowance applies only where a step explains it


def _small(lam: float, n: int, seed: int):
    import polars as pl

    r = np.random.default_rng(seed)
    return pl.DataFrame({"k": r.poisson(lam, n), "x": r.normal(size=n)})


@pytest.fixture(scope="module")
def small_counts():
    """A small count whose 99% point is 3, well inside its step: P(k <= 2) = 0.977 and
    P(k <= 3) = 0.997 for a mean of 0.6, so samples of it give 3."""
    return build_from_spec({
        "name": "small", "columns": [
            {"name": "k", "type": "numeric", "dist": "poisson", "lam": 0.6},
            {"name": "x", "type": "numeric", "dist": "normal", "mean": 0, "sd": 1}],
        "build": {"policy": "standard", "n_reference": 20_000, "seed": 0}})


def _tail_failed(fp, frame) -> bool:
    from ectype.validation.validator import validate

    return any(r.id == "univariate.tail:k" for r in validate(fp, frame).sealed_failures)


def test_a_tail_wrong_by_more_than_one_unit_fails(small_counts):
    assert _tail_failed(small_counts, _small(2.0, 5000, 1))          # 99% point 6, not 3


def test_a_small_count_moved_by_one_unit_fails_unless_it_is_a_step(small_counts):
    """One unit is a third of this column's scale. A 99% point of 3 generated as 4 because
    the rows really have more large values (mean 1.1: P(k <= 3) = 0.974) is tested in full and
    fails; the rule of 0.1.0, which discounted one unit whenever the quantiles were whole,
    let it pass. Samples of the population itself pass. (Where the population's own 99% point
    sits at a step, the target's noise floor already covers a one-unit move, and the merge
    test above covers an interpolated one.)"""
    import ectype.validation.validator as v

    wrong = _small(1.1, 5000, 2)
    assert _tail_failed(small_counts, wrong)
    old = v._TAIL_RULE
    try:
        v._TAIL_RULE = "whole"
        assert not _tail_failed(small_counts, wrong)
    finally:
        v._TAIL_RULE = old
    assert sum(_tail_failed(small_counts, _small(0.6, 5000, 10 + s)) for s in range(12)) == 0


# ------------------------- 2 (continued). stochastic rounding at the edges of a column


def test_rounding_never_writes_below_a_hard_lower_bound():
    s = spec(lam=1.5)
    s["constraints"] = ["qty >= 1"]
    fp = build_from_spec(s)
    r = mutate(fp, mean_multiplier={"qty": 0.9}, n_sample=5000)
    params = r.fingerprint.manifest.model.marginals["qty"].params
    assert params["spread"] is True and params["lower"] == 1.0
    assert r.effects["qty"]["rounding"] == "stochastic"
    assert any("stochastic rounding" in n for n in r.notes)
    gen = Generator(r.fingerprint)
    after = gen.generate(40_000, seed=6)["qty"].to_numpy().astype(float)
    parent = Generator(fp)
    before = parent.generate(40_000, seed=6)["qty"].to_numpy().astype(float)
    assert after.min() >= 1
    # rounding adds no rejection: the rules reject what they rejected in the parent (its
    # zeros), and a row at 1 is written at 1 rather than rounded down to 0
    assert gen.last_manifest.acceptance_rate == pytest.approx(
        parent.last_manifest.acceptance_rate, abs=0.02)
    # the mean falls as far as the bound lets it: 0.9 * E[qty] plus the rows held at 1
    # (0.922 for this count)
    assert after.mean() / before.mean() == pytest.approx(0.922, abs=0.01)


def test_a_multiplier_below_one_on_zeros_and_ones_keeps_the_mean():
    fp = build_from_spec(spec(lam=0.5))
    r = mutate(fp, mean_multiplier={"qty": 0.7}, n_sample=5000)
    before = Generator(fp).generate(40_000, seed=7)["qty"].to_numpy().astype(float)
    after = Generator(r.fingerprint).generate(40_000, seed=7)["qty"].to_numpy().astype(float)
    assert after.min() >= 0 and np.all(after == np.round(after))
    se = 4 * after.std() / np.sqrt(after.size) / before.mean()
    assert after.mean() / before.mean() == pytest.approx(0.7, abs=se + 0.003)
