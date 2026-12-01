"""Scenarios on fingerprints with structural transforms (format 0.3, ADR-0005): ``mutate`` on a
column computed by a transform or on its inputs, and ``merge`` of components that carry
transforms (the same ones or different ones)."""

from __future__ import annotations

import datetime as dt
from functools import partial

import numpy as np
import polars as pl
import pytest

from ectype.errors import ScenarioError
from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.schema import ColumnSchema, ConstraintSpec
from ectype.generation.generator import Generator
from ectype.models.base import marginal_from_spec
from ectype.models.copulas import GaussianCopula
from ectype.profiler import Profiler as _Profiler
from ectype.rng import stream
from ectype.scenarios import merge, mutate
from ectype.scenarios.feasibility import Structure, generated_columns
from ectype.scenarios.merge import (
    DiscreteMixtureMarginal,
    MixtureMarginal,
    measured_marginal,
    shared_transforms,
)
from ectype.scenarios.mutate import current_missing_rates, linked_groups
from ectype.types import LogicalType

#: These tests are about scenarios that change correlations and missing rates, which act on the
#: correlation matrix of a Gaussian copula: they fit that model by name (the default
#: joint model is the chain copula, ADR-0015).
Profiler = partial(_Profiler, joint="gaussian_copula")

N_SAMPLE = 4000
EPOCH = np.datetime64("2021-01-01")


def _jobs(seed: int = 0, n: int = 2500, *, shape: float = 2.0, offset: float = 0.0,
          spread: float | None = None, floor: float = 0.0) -> pl.DataFrame:
    """``end = start + duration``; ``x`` depends on the duration."""
    r = np.random.default_rng(seed)
    start = (r.uniform(0, 100, n) if spread is None else r.normal(50, spread, n)) + offset
    dur = floor + r.gamma(shape, 3.0, n)
    return pl.DataFrame({"start": start, "end": start + dur, "x": 0.5 * dur + r.normal(size=n)})


def _orders(seed: int = 3, n: int = 2500, scale: float = 8.0) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    qty = r.poisson(2.5, n) + 1
    price = np.round(r.gamma(3.0, scale, n), 2)
    return pl.DataFrame({"qty": qty, "price": price, "total": np.round(qty * price, 2)})


def _dates(seed: int = 0, n: int = 2500, offset: int = 0) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    days = r.integers(0, 1500, n) + offset
    dur = np.round(r.gamma(1.5, 12.0, n)).astype(np.int64)
    return pl.DataFrame({"start": pl.Series(EPOCH + days.astype("timedelta64[D]")),
                         "end": pl.Series(EPOCH + (days + dur).astype("timedelta64[D]"))})


def _pair(fp_a: Fingerprint, fp_b: Fingerprint, seed: int = 1, n: int = 3000
          ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The same latent draws through both fingerprints (same seed, unchanged joint)."""
    return Generator(fp_a).generate(n, seed=seed), Generator(fp_b).generate(n, seed=seed)


def _gap(df: pl.DataFrame) -> np.ndarray:
    return (df["end"] - df["start"]).to_numpy()


@pytest.fixture(scope="module")
def fp() -> Fingerprint:
    return Profiler(seed=0, constraints=["start <= end"]).fit(_jobs())


@pytest.fixture(scope="module")
def fp_orders() -> Fingerprint:
    return Profiler(seed=0).fit(_orders())            # total = qty * price, from a suggestion


# ---------------------------------------------------------------------------------------------
# the structure helper
# ---------------------------------------------------------------------------------------------


def test_structure_describes_the_transforms(fp, fp_orders):
    s = Structure(fp.manifest)
    assert [t.target for t in s.transforms] == ["end"] and s.transform("start") is None
    t = s.transform("end")
    assert (Structure.latent(t), Structure.sign(t)) == ("__delta__end", 1.0)
    assert Structure.formula(t) == "end = start + __delta__end"
    assert Structure.formula(t, hidden=False) == "end = start + delta"
    assert s.inputs("end") == {"start"} and s.dependents("start") == ["end"]
    assert s.related("end", "start") and not s.related("end", "x")
    assert s.slot("end") == ("__delta__end", 1.0) and s.slot("x") == ("x", 1.0)
    assert s.feeds("end") == {"start", "__delta__end"}
    assert s.ordered(["end", "x", "start"]) == ["x", "start", "end"]
    assert s.implies("start <= end") and s.implies("end - start >= 0")
    assert not s.implies("end <= start") and not s.implies("x <= end")
    assert generated_columns(fp.manifest) == {"start", "end", "x"}

    o = Structure(fp_orders.manifest)
    assert o.slot("total") is None and o.feeds("total") == {"qty", "price"}
    assert Structure.formula(o.transform("total")) in ("total = qty * price",
                                                       "total = price * qty")
    assert o.implies("abs(total - qty * price) <= 0.01") and o.implies("total == price * qty")
    assert not o.implies("total == qty + price")
    plain = Profiler(seed=0, structure="off").fit(_jobs())
    assert not Structure(plain.manifest)
    # requests on linked columns are handled together; without transforms each on its own
    assert linked_groups(fp, ["x", "end", "start"]) == [["x"], ["end", "start"]]
    assert linked_groups(plain, ["x", "end", "start"]) == [["x"], ["end"], ["start"]]
    # a computed column has no indicator of its own: drift starts from its schema's null rate
    assert current_missing_rates(fp) == {"end": 0.0} and current_missing_rates(plain) == {}


# ---------------------------------------------------------------------------------------------
# mutate: shift on a difference target
# ---------------------------------------------------------------------------------------------


def test_shift_on_a_target_moves_its_gap_and_leaves_the_base(fp):
    r = mutate(fp, shift={"end": 5.0}, n_sample=N_SAMPLE)
    c = r.checks["shift[end]"]
    assert c["within_tolerance"] and c["achieved"] == pytest.approx(5.0, abs=1e-6)
    assert r.requested == {"shift[end]": 5.0} and r.ok
    model = r.fingerprint.manifest.model
    assert "end" not in model.marginals                       # still computed, never modeled
    spec = model.marginals["__delta__end"]
    assert spec.kind == "affine" and (spec.params["a"], spec.params["b"]) == (5.0, 1.0)
    assert fp.manifest.model.marginals["__delta__end"].kind != "affine"     # parent untouched
    a, b = _pair(fp, r.fingerprint)
    assert b["start"].equals(a["start"])                      # the base does not move
    np.testing.assert_allclose(_gap(b) - _gap(a), 5.0, atol=1e-9)
    assert (b["start"] <= b["end"]).all()
    # an exact shift: nothing else is expected to move, and the support bounds follow
    assert r.expected_to_move == [] and r.collateral == []
    old, new = fp.manifest.column("end"), r.fingerprint.manifest.column("end")
    assert new.min_value == pytest.approx(old.min_value + 5.0)
    assert new.max_value == pytest.approx(old.max_value + 5.0)
    assert any("met by changing its gap" in n for n in r.notes)
    lineage = r.fingerprint.manifest.provenance.lineage[-1]
    assert lineage["op"] == "mutate" and lineage["changes"] == {"shift[end]": 5.0}


def test_shift_that_needs_a_negative_gap_raises(fp):
    with pytest.raises(ScenarioError) as exc:
        mutate(fp, shift={"end": -5.0}, n_sample=N_SAMPLE)
    msg = str(exc.value)
    assert "infeasible" in msg and "negative gap between 'end' and 'start'" in msg
    assert "end < start" in msg and "delta >= 0" in msg and "largest shift" in msg
    assert "Shift 'start' by the same amount" in msg
    # a gap that never goes below ~1 leaves room for a small shift towards the base
    roomy = Profiler(seed=0, constraints=["start <= end"]).fit(_jobs(floor=1.0))
    low = float(marginal_from_spec(roomy.manifest.model.marginals["__delta__end"],
                                   roomy.arrays).ppf(np.array([1e-9]))[0])
    assert low > 0.5
    r = mutate(roomy, shift={"end": -0.5}, n_sample=N_SAMPLE)
    assert r.checks["shift[end]"]["achieved"] == pytest.approx(-0.5, abs=1e-6)
    out = Generator(r.fingerprint).generate(3000, seed=2)
    assert (out["start"] <= out["end"]).all()
    with pytest.raises(ScenarioError, match="negative gap"):
        mutate(roomy, shift={"end": -(low + 0.5)}, n_sample=N_SAMPLE)


def test_a_target_request_is_checked_against_its_own_hard_constraints():
    """A computed column has no marginal to check a bound on, so the check runs on the rows it
    will take (the parent's sample, changed as requested)."""
    capped = Profiler(seed=0, constraints=["start <= end", "end <= 140"]).fit(_jobs())
    assert [t.target for t in capped.manifest.model.transforms] == ["end"]
    with pytest.raises(ScenarioError, match="violates hard constraint 'user_2'"):
        mutate(capped, shift={"end": 120.0}, n_sample=N_SAMPLE)        # most rows above 140
    r = mutate(capped, shift={"end": 40.0}, n_sample=N_SAMPLE)         # a few percent of them
    assert not r.ok
    assert any("end:" in m and "violates hard constraint 'user_2'" in m for m in r.infeasible)
    out = Generator(r.fingerprint).generate(3000, seed=2)
    assert (out["end"] <= 140).all() and (out["start"] <= out["end"]).all()


def test_a_target_request_is_met_net_of_its_base(fp):
    """A request describes the change of the column it names: with the base shifted by 10,
    ``shift[end] = 12`` moves ``end`` by 12 in total, so the gap grows by 2."""
    r = mutate(fp, shift={"start": 10.0, "end": 12.0}, n_sample=N_SAMPLE)
    assert r.checks["shift[start]"]["achieved"] == pytest.approx(10.0, abs=1e-6)
    assert r.checks["shift[end]"]["achieved"] == pytest.approx(12.0, abs=1e-6)
    assert r.fingerprint.manifest.model.marginals["__delta__end"].params["a"] == 2.0
    a, b = _pair(fp, r.fingerprint)
    np.testing.assert_allclose((b["end"] - a["end"]).to_numpy(), 12.0, atol=1e-9)
    # shifted together, the gap is untouched (alone, shift[end] = -5 is infeasible)
    both = mutate(fp, shift={"start": -5.0, "end": -5.0}, n_sample=N_SAMPLE)
    assert both.ok and both.fingerprint.manifest.model.marginals["__delta__end"].params["a"] == 0
    a, b = _pair(fp, both.fingerprint)
    np.testing.assert_allclose(_gap(b), _gap(a), atol=1e-9)


# ---------------------------------------------------------------------------------------------
# mutate: mean_multiplier and scale on a difference target
# ---------------------------------------------------------------------------------------------


def test_mean_multiplier_on_a_target_rescales_its_gap(fp):
    r = mutate(fp, mean_multiplier={"end": 1.1}, n_sample=N_SAMPLE)
    c = r.checks["mean_multiplier[end]"]
    assert c["within_tolerance"] and c["achieved"] == pytest.approx(1.1, rel=1e-3)
    spec = r.fingerprint.manifest.model.marginals["__delta__end"]
    k = spec.params["b"]
    assert spec.kind == "affine" and spec.params["a"] == 0.0 and k > 1.0
    a, b = _pair(fp, r.fingerprint)
    assert b["start"].equals(a["start"])
    np.testing.assert_allclose(_gap(b), k * _gap(a), rtol=1e-9)           # the gap is stretched
    assert float(b["end"].mean()) / float(a["end"].mean()) == pytest.approx(1.1, rel=0.01)
    assert (b["start"] <= b["end"]).all()
    # not an affine change of `end`, so its dependence on other columns is expected to move
    assert "bivariate.spearman:start|end" in r.expected_to_move
    assert r.fingerprint.manifest.column("end").max_value is None         # bounds unknown now


def test_mean_multiplier_on_the_wrong_side_of_the_base_raises(fp):
    with pytest.raises(ScenarioError) as exc:
        mutate(fp, mean_multiplier={"end": 0.5}, n_sample=N_SAMPLE)
    msg = str(exc.value)
    assert "cannot go below the mean of 'start'" in msg and "--mean-multiplier start=0.5" in msg
    assert exc.value.details["limit_multiplier"] < 1.0
    # close enough to the base, shrinking works and keeps the ordering
    r = mutate(fp, mean_multiplier={"end": 0.95}, n_sample=N_SAMPLE)
    assert r.checks["mean_multiplier[end]"]["within_tolerance"]
    out = Generator(r.fingerprint).generate(3000, seed=2)
    assert (out["start"] <= out["end"]).all()


def test_scale_on_a_target():
    # the base varies little, so the spread of `end` is mostly the gap's
    narrow = Profiler(seed=0, constraints=["start <= end"]).fit(_jobs(spread=1.0))
    r = mutate(narrow, scale={"end": 0.8}, n_sample=N_SAMPLE)
    c = r.checks["scale[end]"]
    assert c["within_tolerance"] and c["achieved"] == pytest.approx(0.8, rel=0.01)
    spec = r.fingerprint.manifest.model.marginals["__delta__end"]
    assert spec.kind == "affine" and 0 < spec.params["b"] < 0.8 and spec.params["a"] > 0
    a, b = _pair(narrow, r.fingerprint)
    assert float(b["end"].std()) / float(a["end"].std()) == pytest.approx(0.8, rel=0.02)
    assert float(b["end"].mean()) == pytest.approx(float(a["end"].mean()), abs=0.05)
    assert b["start"].equals(a["start"]) and (b["start"] <= b["end"]).all()
    # the base alone contributes a floor ...
    with pytest.raises(ScenarioError, match="standard deviation cannot go that low"):
        mutate(narrow, scale={"end": 0.1}, n_sample=N_SAMPLE)
    # ... and widening about the mean would need negative gaps
    with pytest.raises(ScenarioError, match="negative gap"):
        mutate(narrow, scale={"end": 1.3}, n_sample=N_SAMPLE)


def test_datetime_target_supports_shift_only():
    fpd = Profiler(seed=0, constraints=["start <= end"]).fit(_dates())
    assert fpd.manifest.model.transforms[0].params["unit"] == "d"
    r = mutate(fpd, shift={"end": dt.timedelta(days=5)}, n_sample=N_SAMPLE)
    assert r.checks["shift[end]"]["achieved"] == pytest.approx(5.0, abs=1e-6)
    a, b = _pair(fpd, r.fingerprint)
    assert b["start"].equals(a["start"])
    assert ((b["end"] - a["end"]).dt.total_days() == 5).all()
    assert b.schema == a.schema
    with pytest.raises(ScenarioError, match="supports shift only"):
        mutate(fpd, mean_multiplier={"end": 1.1}, n_sample=N_SAMPLE)
    with pytest.raises(ScenarioError, match=r"negative gap.*days"):
        mutate(fpd, shift={"end": -3}, n_sample=N_SAMPLE)


def test_target_on_the_smaller_side():
    """``start = end - delta`` (sign -1): the directions flip."""
    r = np.random.default_rng(7)
    n = 2500
    end = r.uniform(50, 150, n)
    start = end - r.gamma(2.0, 3.0, n)
    start[r.random(n) < 0.06] = np.nan            # start missing while end is present
    fpm = Profiler(seed=0, constraints=["start <= end"]).fit(
        pl.DataFrame({"start": start, "end": end, "x": r.normal(size=n)})
        .with_columns(pl.col("start").fill_nan(None)))
    [t] = fpm.manifest.model.transforms
    assert (t.target, t.inputs, t.params["sign"]) == ("start", ["end"], -1)
    res = mutate(fpm, shift={"start": -4.0}, n_sample=N_SAMPLE)       # away from the base
    assert res.checks["shift[start]"]["achieved"] == pytest.approx(-4.0, abs=1e-6)
    assert res.fingerprint.manifest.model.marginals["__delta__start"].params["a"] == 4.0
    with pytest.raises(ScenarioError, match="start > end"):
        mutate(fpm, shift={"start": 4.0}, n_sample=N_SAMPLE)
    with pytest.raises(ScenarioError, match="cannot go above the mean of 'end'"):
        mutate(fpm, mean_multiplier={"start": 1.2}, n_sample=N_SAMPLE)
    # a correlation with the target is set on its gap with the opposite sign
    res = mutate(fpm, correlation={("start", "x"): 0.3}, n_sample=N_SAMPLE)
    cop = GaussianCopula.from_spec(res.fingerprint.manifest.model.joint, res.fingerprint.arrays)
    i, j = cop.columns.index("__delta__start"), cop.columns.index("x")
    assert cop.corr[i, j] == pytest.approx(-0.3, abs=1e-9)
    assert res.checks["correlation[start,x]"]["sign"] == -1.0


# ---------------------------------------------------------------------------------------------
# mutate: the base, and what is computed from it
# ---------------------------------------------------------------------------------------------


def test_mutating_the_base_moves_the_target_and_reports_it(fp):
    r = mutate(fp, shift={"start": 10.0}, n_sample=N_SAMPLE)
    assert r.checks["shift[start]"]["within_tolerance"]
    a, b = _pair(fp, r.fingerprint)
    np.testing.assert_allclose((b["end"] - a["end"]).to_numpy(), 10.0, atol=1e-9)
    np.testing.assert_allclose(_gap(b), _gap(a), atol=1e-9)             # durations preserved
    # the computed column is not what was asked for: expected to move, and reported
    moved = {"univariate.ks:end", "univariate.mean_std:end", "univariate.wasserstein:end"}
    assert moved <= set(r.expected_to_move)
    assert "bivariate.spearman:start|end" not in r.expected_to_move      # an exact shift
    by_id = {c["id"]: c for c in r.collateral}
    assert "univariate.mean_std:end" in by_id and all(by_id[i]["expected"]
                                                      for i in moved & by_id.keys())
    assert any("end: computed as end = start + delta; it moves with 'start'" in n
               for n in r.notes)
    old, new = fp.manifest.column("end"), r.fingerprint.manifest.column("end")
    assert new.min_value == pytest.approx(old.min_value + 10.0)
    # a change of the base that is not a shift changes the target's distribution
    r2 = mutate(fp, scale={"start": 1.5}, n_sample=N_SAMPLE)
    assert "bivariate.spearman:start|end" in r2.expected_to_move
    assert r2.fingerprint.manifest.column("end").min_value is None
    assert any("its distribution changes" in n for n in r2.notes)


def test_chain_and_identity_dependents_move():
    r = np.random.default_rng(4)
    n = 2500
    created = r.uniform(0, 1000, n)
    shipped = created + 1 + r.gamma(2.0, 2.0, n)
    delivered = shipped + 1 + r.gamma(3.0, 1.5, n)
    chain = Profiler(seed=0, constraints=["created <= shipped", "shipped <= delivered"]).fit(
        pl.DataFrame({"created": created, "shipped": shipped, "delivered": delivered}))
    assert [(t.target, t.inputs) for t in chain.manifest.model.transforms] == [
        ("shipped", ["created"]), ("delivered", ["shipped"])]
    res = mutate(chain, shift={"shipped": 3.0}, n_sample=N_SAMPLE)
    a, b = _pair(chain, res.fingerprint)
    assert b["created"].equals(a["created"])
    np.testing.assert_allclose((b["shipped"] - a["shipped"]).to_numpy(), 3.0, atol=1e-9)
    np.testing.assert_allclose((b["delivered"] - a["delivered"]).to_numpy(), 3.0, atol=1e-9)
    assert "univariate.mean_std:delivered" in res.expected_to_move
    assert "univariate.mean_std:created" not in res.expected_to_move
    assert any("delivered: computed as delivered = shipped + delta; it moves with 'shipped'"
               in n for n in res.notes)
    # two columns of one chain cannot be given a correlation
    with pytest.raises(ScenarioError, match="structurally linked"):
        mutate(chain, correlation={("shipped", "delivered"): 0.2}, n_sample=N_SAMPLE)


# ---------------------------------------------------------------------------------------------
# mutate: correlation, missing rate, identity targets
# ---------------------------------------------------------------------------------------------


def test_correlation_with_a_target_is_set_on_its_gap(fp):
    r = mutate(fp, correlation={("end", "x"): 0.2}, n_sample=N_SAMPLE)
    c = r.checks["correlation[end,x]"]
    assert c["within_tolerance"] and c["achieved"] == pytest.approx(0.2, abs=1e-9)
    assert c["translated_to"] == ["__delta__end", "x"] and c["sign"] == 1.0
    assert c["measured_normal_scores"] is not None       # reported, not what is compared
    cop = GaussianCopula.from_spec(r.fingerprint.manifest.model.joint, r.fingerprint.arrays)
    i, j = cop.columns.index("__delta__end"), cop.columns.index("x")
    assert cop.corr[i, j] == pytest.approx(0.2, abs=1e-9)
    assert any("sets the latent correlation of its gap" in n for n in r.notes)
    out = Generator(r.fingerprint).generate(3000, seed=2)
    assert (out["start"] <= out["end"]).all()


def test_correlation_between_structurally_linked_columns_raises(fp):
    with pytest.raises(ScenarioError) as exc:
        mutate(fp, correlation={("end", "start"): 0.2}, n_sample=N_SAMPLE)
    msg = str(exc.value)
    assert "structurally linked (end = start + delta)" in msg
    assert "correlation={('__delta__end', 'start'): rho}" in msg
    # ... and the hidden latent can be addressed by name, as the message says
    r = mutate(fp, correlation={("__delta__end", "start"): 0.3}, n_sample=N_SAMPLE)
    assert r.checks["correlation[__delta__end,start]"]["within_tolerance"]
    # the target's own distribution depends on that entry: everything about it may move
    assert "univariate.mean_std:end" in r.expected_to_move


def test_missing_rate_on_a_target(fp):
    r = mutate(fp, missing_rate={"end": 0.1}, n_sample=N_SAMPLE)
    assert r.checks["missing_rate[end]"]["within_tolerance"]
    m = r.fingerprint.manifest
    assert "end" not in m.model.missingness
    assert m.model.missingness["__delta__end"].params["rate"] == pytest.approx(0.1)
    assert "__missing____delta__end" in m.model.joint.params["columns"]
    assert m.column("end").null_fraction == 0.1 and m.column("end").nullable
    out = Generator(r.fingerprint).generate(4000, seed=2)
    assert out["start"].null_count() == 0
    assert out["end"].null_count() / out.height == pytest.approx(0.1, abs=0.02)
    # on top of a missing base: the gap's own indicator only supplies the difference
    both = mutate(fp, missing_rate={"start": 0.1, "end": 0.25}, n_sample=N_SAMPLE)
    assert both.ok
    rate = both.fingerprint.manifest.model.missingness["__delta__end"].params["rate"]
    assert rate == pytest.approx((0.25 - 0.1) / 0.9)
    out = Generator(both.fingerprint).generate(4000, seed=2)
    assert out.filter(pl.col("start").is_null())["end"].null_count() == \
        out["start"].null_count()                  # a missing base means a missing target
    assert out["end"].null_count() / out.height == pytest.approx(0.25, abs=0.025)
    # the target cannot be missing less often than its base
    with pytest.raises(ScenarioError, match="below the null rate of 'start'"):
        mutate(fp, missing_rate={"start": 0.2, "end": 0.1}, n_sample=N_SAMPLE)


def test_missing_base_makes_the_target_missing_too(fp):
    r = mutate(fp, missing_rate={"start": 0.1}, n_sample=N_SAMPLE)
    assert r.fingerprint.manifest.column("end").null_fraction == pytest.approx(0.1)
    assert "univariate.missing_rate:end" in r.expected_to_move
    assert [c["expected"] for c in r.collateral if c["id"] == "univariate.missing_rate:end"] \
        == [True]
    assert any("it is missing whenever an input is" in n for n in r.notes)


@pytest.mark.parametrize("kwargs", [
    {"shift": {"total": 5.0}},
    {"scale": {"total": 1.2}},
    {"mean_multiplier": {"total": 1.1}},
    {"missing_rate": {"total": 0.1}},
    {"correlation": {("total", "qty"): 0.2}},
    {"drift": {"total": {"periods": 2, "mean_rate": 0.01}}},
])
def test_identity_target_cannot_be_mutated_directly(fp_orders, kwargs):
    with pytest.raises(ScenarioError) as exc:
        mutate(fp_orders, n_sample=N_SAMPLE, **kwargs)
    msg = str(exc.value)
    assert "'total' is derived" in msg and "identity transform" in msg
    assert "Mutate its input(s)" in msg and "'qty'" in msg and "'price'" in msg


def test_mutating_an_identity_input_recomputes_the_target(fp_orders):
    from ectype.fingerprint.targets import evaluate_target
    from ectype.profiling.reference import model_view
    from ectype.scenarios.mutate import sample_seed

    r = mutate(fp_orders, mean_multiplier={"price": 1.2}, n_sample=N_SAMPLE)
    assert r.checks["mean_multiplier[price]"]["within_tolerance"]
    # (restated as ruled, review item 13: the property is that an identity mutation moves
    # nothing that passed.) Under rank-only values (ADR-0031) the tolerance of a spread target
    # is tighter (0.0578 against 0.069 before), so a model error that passed before fails on
    # the parent's own sample: the total's standard deviation about 4% high, because the
    # source's qty and price correlate at -0.038 by chance and the model at -0.004. The base
    # is pinned: exactly that target fails on it, so a new base failure is noticed, and so is
    # its disappearance.
    cols = {c.name: c for c in fp_orders.manifest.columns}
    pol = fp_orders.manifest.disclosure_policy
    seed = sample_seed(0)
    base = model_view(Generator(fp_orders).generate(N_SAMPLE, seed=seed), fp_orders.manifest)
    new = model_view(Generator(r.fingerprint).generate(N_SAMPLE, seed=seed),
                     r.fingerprint.manifest)
    at_base = {t.id: evaluate_target(t, base, cols, pol) for t in fp_orders.calibration.targets}
    assert {i for i, (_, ok) in at_base.items() if not ok} == {"univariate.mean_std:total"}
    # no collateral among the targets that pass at base, other than the ones expected to move
    assert [c["id"] for c in r.collateral if not c["expected"]] == []
    # the computed column moves with its input, beyond its tolerance
    assert "univariate.mean_std:total" in r.expected_to_move
    t = {x.id: x for x in fp_orders.calibration.targets}["univariate.mean_std:total"]
    d_new, ok_new = evaluate_target(t, new, cols, pol)
    assert not ok_new and d_new > float(t.tolerance)
    assert any("total: computed as total = " in n and "it moves with 'price'" in n
               for n in r.notes)
    out = Generator(r.fingerprint).generate(3000, seed=2)
    assert (out["total"] - (out["qty"] * out["price"]).round(2)).abs().max() == 0.0
    a = Generator(fp_orders).generate(3000, seed=2)
    assert float(out["total"].mean()) / float(a["total"].mean()) == pytest.approx(1.2, rel=0.02)


def test_mutated_transformed_fingerprint_round_trips(fp, tmp_path):
    r = mutate(fp, shift={"end": 2.0}, missing_rate={"end": 0.05},
               correlation={("end", "x"): 0.3}, n_sample=N_SAMPLE)
    assert r.ok
    back = Fingerprint.load(r.fingerprint.save(tmp_path / "m.dfp"))
    assert back.content_hash() == r.fingerprint.content_hash()
    assert back.manifest.model.transforms == fp.manifest.model.transforms
    a, b = _pair(back, r.fingerprint, seed=5, n=500)
    assert a.equals(b) and a.columns == ["start", "end", "x"]
    # mutations chain: the gap's affine map composes
    r2 = mutate(back, shift={"end": 3.0}, n_sample=N_SAMPLE)
    assert r2.fingerprint.manifest.model.marginals["__delta__end"].params["a"] == 5.0
    assert len(r2.fingerprint.manifest.provenance.lineage) == 2
    # the targets describe the mutated population, the computed column included
    old = {t.id: t for t in fp.calibration.targets}["univariate.mean_std:end"]
    new = {t.id: t for t in r.fingerprint.calibration.targets}["univariate.mean_std:end"]
    assert new.value["mean"] - old.value["mean"] == pytest.approx(2.0, abs=0.6)


# ---------------------------------------------------------------------------------------------
# drafts (the dry run generates nothing)
# ---------------------------------------------------------------------------------------------


def test_drafts_on_computed_columns(fp, fp_orders, monkeypatch):
    from ectype.llm import RuleBasedProvider, ScenarioDraft, manifest_summary
    from ectype.llm.authoring import validate_mutate

    def no_generation(self, *args, **kwargs):
        raise AssertionError("a draft must not generate anything")

    monkeypatch.setattr(Generator, "generate", no_generation)
    flags = {c["name"]: c["modeled"] for c in manifest_summary(fp)["columns"]}
    assert flags == {"start": True, "end": True, "x": True}      # modeled through its gap
    assert {c["name"]: c["modeled"] for c in manifest_summary(fp_orders)["columns"]} == {
        "qty": True, "price": True, "total": False}
    draft = ScenarioDraft.from_text("shift end by 3", fp, provider=RuleBasedProvider())
    assert draft.valid and "end: shift by 3 (mean" in draft.diff_text()
    assert "None" not in draft.diff_text()                       # the mean of a computed column
    assert any("met by changing its gap" in n for n in draft.notes)
    bad = ScenarioDraft.from_text("shift end by -5", fp, provider=RuleBasedProvider())
    assert not bad.valid and "negative gap" in bad.errors[0]
    derived = ScenarioDraft.from_text("increase total by 10%", fp_orders,
                                      provider=RuleBasedProvider())
    assert not derived.valid and "is derived" in derived.errors[0]
    # linked columns are checked together: shifted with its base, the gap does not change
    assert validate_mutate(fp, {"shift": {"start": -5.0, "end": -5.0}})[0] == []
    assert validate_mutate(fp, {"missing_rate": {"start": 0.2, "end": 0.1}})[0] != []
    # what needs data (a rescaled spread) is deferred to apply, with a note
    errors, notes = validate_mutate(fp, {"scale": {"end": 0.9}})
    assert errors == [] and any("solved on a sample" in n for n in notes)


# ---------------------------------------------------------------------------------------------
# merge: components that share their transforms
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def shared() -> tuple[Fingerprint, Fingerprint, Fingerprint]:
    a = Profiler(seed=0, constraints=["start <= end"]).fit(_jobs(0))
    b = Profiler(seed=0, constraints=["start <= end"]).fit(_jobs(1, offset=200.0, shape=1.2))
    return a, b, merge([a, b], [0.3, 0.7], n_sample=N_SAMPLE)


def test_merge_keeps_a_transform_every_component_shares(shared, tmp_path):
    a, b, m = shared
    model = m.manifest.model
    assert [(t.kind, t.target, t.inputs) for t in model.transforms] == [
        ("difference", "end", ["start"])]
    assert model.transforms[0].params["constraint"] == "user_1"
    assert "end" not in model.marginals and model.marginals["__delta__end"].kind == "mixture"
    assert model.joint.params["columns"] == ["start", "__delta__end", "x"]
    assert m.manifest.diagnostics["merge_transforms"] == {
        "shared": ["end = start + __delta__end"], "measured": {}}
    comps = model.joint.params["components"]
    assert all([t["target"] for t in c["transforms"]] == ["end"] for c in comps)
    assert all("measured" not in c for c in comps)
    # output: the source columns and dtypes, never a hidden latent
    gen = Generator(m)
    out = gen.generate(8000, seed=1)
    assert out.schema == _jobs().schema and out.columns == ["start", "end", "x"]
    assert (out["start"] <= out["end"]).all()                 # by construction: no rejection
    assert gen.last_manifest.acceptance_rate == 1.0
    assert gen.last_manifest.constraints["user_1"].violations == 0
    # the shares check ran, and each component keeps its own gap distribution
    shares = m.manifest.diagnostics["merge_component_shares"]
    assert shares["achieved"] == pytest.approx([0.3, 0.7], abs=0.02)
    assert shares["acceptance"] == [1.0, 1.0]
    from_b = out["start"] > 150
    assert float(from_b.mean()) == pytest.approx(0.7, abs=0.03)
    gaps = pl.Series(_gap(out))
    for rows, source in ((~from_b, _jobs(0)), (from_b, _jobs(1, shape=1.2))):
        assert float(gaps.filter(rows).mean()) == pytest.approx(float(_gap(source).mean()),
                                                                rel=0.08)
    # survives the container
    back = Fingerprint.load(m.save(tmp_path / "merged.dfp"))
    assert back.content_hash() == m.content_hash()
    assert Generator(back).generate(300, seed=4).equals(Generator(m).generate(300, seed=4))


def test_merged_rows_survive_the_top_level_encoding_unchanged(shared):
    """The mixture re-encodes its components' rows with the merged encoder and the generator
    decodes them again: that round trip must give the rows back."""
    _, _, m = shared
    gen = Generator(m)
    rows = gen.joint.sample_rows(5000, stream(0, "test"))
    z = gen.joint._top.encode(rows.drop("__component__"), stream(0, "enc"))
    back = gen.encoder.decode(z if gen._perm is None else z[:, gen._perm])
    for col in ("start", "end", "x"):
        np.testing.assert_allclose(back[col].to_numpy(), rows[col].to_numpy(), rtol=1e-9)
    assert (back["start"] <= back["end"]).all()


def test_a_merged_fingerprint_with_a_shared_transform_can_be_mutated(shared):
    _, _, m = shared
    r = mutate(m, shift={"start": 2.0}, n_sample=N_SAMPLE)        # the target moves along
    assert r.ok and "univariate.mean_std:end" in r.expected_to_move
    out = Generator(r.fingerprint).generate(3000, seed=2)
    assert (out["start"] <= out["end"]).all()
    r = mutate(m, shift={"end": 2.0}, n_sample=N_SAMPLE)          # through the mixed gap
    assert r.checks["shift[end]"]["achieved"] == pytest.approx(2.0, abs=1e-6)
    assert r.fingerprint.manifest.model.marginals["__delta__end"].kind == "affine"


def test_merge_with_shared_date_transform_and_nulls():
    def nulls(seed: int, offset: float) -> pl.DataFrame:
        r = np.random.default_rng(seed)
        n = 2500
        start = r.normal(100 + offset, 20, n)
        end = start + r.gamma(2.0, 2.0, n)
        no_start, no_end = r.random(n) < 0.10, r.random(n) < 0.05
        return pl.DataFrame({"start": np.where(no_start, np.nan, start),
                             "end": np.where(no_start | no_end, np.nan, end)}
                            ).with_columns(pl.all().fill_nan(None))

    c = ["start <= end"]
    m = merge([Profiler(seed=0, constraints=c).fit(nulls(0, 0.0)),
               Profiler(seed=0, constraints=c).fit(nulls(1, 300.0))], n_sample=N_SAMPLE)
    assert [t.target for t in m.manifest.model.transforms] == ["end"]
    assert set(m.manifest.model.missingness) == {"start", "__delta__end"}
    assert m.manifest.column("end").null_fraction == pytest.approx(0.145, abs=0.02)
    out = Generator(m).generate(8000, seed=1)
    assert out.filter(pl.col("start").is_null())["end"].null_count() == \
        out["start"].null_count()
    assert out["start"].null_count() / out.height == pytest.approx(0.10, abs=0.02)
    assert out["end"].null_count() / out.height == pytest.approx(0.145, abs=0.02)
    both = out.drop_nulls()
    assert (both["start"] <= both["end"]).all()

    d = merge([Profiler(seed=0, constraints=c).fit(_dates(0)),
               Profiler(seed=0, constraints=c).fit(_dates(1, offset=3000))], n_sample=N_SAMPLE)
    assert d.manifest.model.marginals["__delta__end"].kind == "discrete_mixture"
    out = Generator(d).generate(5000, seed=1)
    assert out.schema == _dates().schema and (out["start"] <= out["end"]).all()


def test_merge_keeps_a_shared_identity(fp_orders):
    other = Profiler(seed=0).fit(_orders(seed=5, scale=20.0))
    m = merge([fp_orders, other], n_sample=N_SAMPLE)
    [t] = m.manifest.model.transforms
    assert (t.kind, t.target) == ("identity", "total") and "total" not in m.manifest.model.marginals
    out = Generator(m).generate(5000, seed=1)
    assert out.schema == _orders().schema
    assert (out["total"] - (out["qty"] * out["price"]).round(2)).abs().max() == 0.0


# ---------------------------------------------------------------------------------------------
# merge: components with different transforms
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mixed() -> tuple[Fingerprint, Fingerprint, Fingerprint]:
    """The same rule, modeled structurally in one component and by rejection in the other
    (tight gaps, so the rejection is substantial)."""
    a = Profiler(seed=0, constraints=["start <= end"]).fit(_jobs(0, shape=0.6))
    b = Profiler(seed=0, constraints=["start <= end"], structure="off").fit(
        _jobs(1, offset=200.0, shape=0.6))
    return a, b, merge([a, b], [0.5, 0.5], n_sample=N_SAMPLE)


def test_merge_components_with_different_transform_sets(mixed, tmp_path):
    a, b, m = mixed
    assert a.manifest.model.transforms and not b.manifest.model.transforms
    gb = Generator(b)
    gb.generate(3000, seed=0)
    assert gb.last_manifest.acceptance_rate < 0.8        # b really enforces it by rejection
    model = m.manifest.model
    # the mixture models `end` itself: no transform is shared, nothing hidden remains
    assert model.transforms == [] and set(model.marginals) == {"start", "end", "x"}
    assert model.marginals["end"].kind == "mixture"
    assert m.manifest.diagnostics["merge_transforms"] == {"shared": [], "measured": {"0": ["end"]}}
    comps = model.joint.params["components"]
    assert [t["target"] for t in comps[0]["transforms"]] == ["end"]
    assert set(comps[0]["measured"]) == {"end"} and "transforms" not in comps[1]
    assert comps[0]["measured"]["end"]["marginal"]["kind"] == "empirical"
    # the rule holds by construction in a and is enforced inside b's sampling, so the merged
    # generator rejects nothing and the weights are kept
    assert [c.expression for c in m.manifest.constraints.confirmed] == ["start <= end"]
    [scoped] = m.manifest.diagnostics["merge_scoped_constraints"]
    assert scoped["components"] == [1] and scoped["shared"] is True
    assert "holds by construction" in scoped["reason"]
    shares = m.manifest.diagnostics["merge_component_shares"]
    assert shares["achieved"] == pytest.approx([0.5, 0.5], abs=0.02)
    assert min(shares["acceptance"]) > 0.99
    gen = Generator(m)
    out = gen.generate(10000, seed=1)
    assert out.schema == _jobs().schema and out.columns == ["start", "end", "x"]
    assert (out["start"] <= out["end"]).all()
    assert gen.last_manifest.acceptance_rate > 0.99
    assert float((out["start"] > 150).mean()) == pytest.approx(0.5, abs=0.03)
    # each component's gaps are its own generator's
    for rows, component in ((out["start"] < 150, a), (out["start"] > 150, b)):
        own = _gap(Generator(component).generate(5000, seed=3))
        assert float(pl.Series(_gap(out)).filter(rows).mean()) == pytest.approx(
            float(own.mean()), rel=0.1)
    back = Fingerprint.load(m.save(tmp_path / "mixed.dfp"))
    assert back.content_hash() == m.content_hash()
    assert Generator(back).generate(300, seed=4).equals(gen.generate(300, seed=4))


def test_component_rows_with_a_measured_column_survive_the_encoding(mixed):
    _, _, m = mixed
    gen = Generator(m)
    rows = gen.joint.sample_rows(5000, stream(0, "test"))
    z = gen.joint._top.encode(rows.drop("__component__"), stream(0, "enc"))
    back = gen.encoder.decode(z if gen._perm is None else z[:, gen._perm])
    for col in ("start", "end", "x"):
        np.testing.assert_allclose(back[col].to_numpy(), rows[col].to_numpy(), rtol=1e-8)


def test_merge_scopes_a_structural_rule_another_component_breaks():
    """One component orders its columns (structurally), the other does not at all."""
    a = Profiler(seed=0, constraints=["start <= end"]).fit(_jobs(0))
    r = np.random.default_rng(5)
    n = 2500
    free = pl.DataFrame({"start": r.uniform(200, 300, n), "end": r.uniform(200, 300, n),
                         "x": r.normal(size=n)})
    b = Profiler(seed=0, structure="off").fit(free)
    m = merge([a, b], [0.5, 0.5], n_sample=N_SAMPLE)
    assert m.manifest.constraints.confirmed == []
    [scoped] = m.manifest.diagnostics["merge_scoped_constraints"]
    assert (scoped["id"], scoped["components"]) == ("user_1", [0])
    assert scoped["violated_by"][0]["component"] == 1 and "shared" not in scoped
    assert m.manifest.diagnostics["merge_component_shares"]["achieved"] == pytest.approx(
        [0.5, 0.5], abs=0.02)
    out = Generator(m).generate(10000, seed=1)
    ours, theirs = out.filter(pl.col("start") < 150), out.filter(pl.col("start") > 150)
    assert ours.height > 4500 and (ours["start"] <= ours["end"]).all()
    assert (theirs["start"] > theirs["end"]).any()           # b is not constrained


def test_merge_components_that_compute_opposite_sides():
    """``end = start + delta`` in one component, ``start = end - delta`` in the other (its
    start is sometimes missing): nothing is shared, each computed column is measured, and the
    nulls of a measured column survive."""
    r = np.random.default_rng(1)
    n = 2500
    end = r.uniform(250, 350, n)
    start = end - r.gamma(2.0, 3.0, n)
    start[r.random(n) < 0.06] = np.nan
    a = Profiler(seed=0, constraints=["start <= end"]).fit(_jobs(0).drop("x"))
    b = Profiler(seed=0, constraints=["start <= end"]).fit(
        pl.DataFrame({"start": start, "end": end}).with_columns(pl.col("start").fill_nan(None)))
    assert [(t.target, t.params["sign"]) for t in a.manifest.model.transforms] == [("end", 1)]
    assert [(t.target, t.params["sign"]) for t in b.manifest.model.transforms] == [("start",
                                                                                   -1)]
    m = merge([a, b], [0.5, 0.5], n_sample=N_SAMPLE)
    assert m.manifest.model.transforms == []
    assert m.manifest.diagnostics["merge_transforms"]["measured"] == {"0": ["end"],
                                                                      "1": ["start"]}
    # both hold the rule by construction: kept for the mixture, nothing to scope
    assert [c.expression for c in m.manifest.constraints.confirmed] == ["start <= end"]
    assert m.manifest.diagnostics["merge_scoped_constraints"] == []
    assert m.manifest.model.missingness["start"].params["rate"] == pytest.approx(0.03, abs=0.01)
    gen = Generator(m)
    out = gen.generate(10000, seed=1)
    assert out.schema == {"start": pl.Float64, "end": pl.Float64}
    assert gen.last_manifest.acceptance_rate > 0.99
    both = out.drop_nulls()
    assert (both["start"] <= both["end"]).all()
    ours, theirs = out.filter(pl.col("end") < 200), out.filter(pl.col("end") > 200)
    assert ours["start"].null_count() == 0 and out["end"].null_count() == 0
    assert theirs["start"].null_count() / theirs.height == pytest.approx(0.06, abs=0.015)
    assert float((theirs["end"] - theirs["start"]).mean()) == pytest.approx(6.0, rel=0.1)


def test_merge_identity_in_one_component_only(fp_orders):
    free = Profiler(seed=0, structure="off").fit(_orders(seed=5, scale=20.0))
    m = merge([fp_orders, free], n_sample=N_SAMPLE)
    assert m.manifest.model.transforms == [] and "total" in m.manifest.model.marginals
    out = Generator(m).generate(8000, seed=1)
    assert out.schema == _orders().schema
    exact = (out["total"] - (out["qty"] * out["price"]).round(2)).abs() == 0.0
    assert 0.3 < float(exact.mean()) < 0.75          # the structural component's rows, at least
    gen = Generator(m)
    rows = gen.joint.sample_rows(4000, stream(0, "test"))
    ours = rows.filter(pl.col("__component__") == 0)
    assert (ours["total"] - (ours["qty"] * ours["price"]).round(2)).abs().max() == 0.0


def test_shares_check_still_raises_with_transforms():
    """A hard constraint kept for the whole mixture that rejects one component's candidate
    rows far more often than the other's still fails the shares check."""
    def wide(seed: int, sd: float, offset: float) -> pl.DataFrame:
        r = np.random.default_rng(seed)
        df = _jobs(seed, offset=offset)
        return df.with_columns(pl.Series("x", r.normal(10, sd, df.height)))

    a = Profiler(seed=0, constraints=["start <= end"]).fit(wide(0, 4.0, 0.0)).copy()
    b = Profiler(seed=0, constraints=["start <= end"]).fit(wide(1, 0.5, 200.0))
    a.manifest.constraints.confirmed.append(ConstraintSpec(id="x_floor", expression="x > 8"))
    with pytest.raises(ScenarioError, match="component shares"):
        merge([a, b], [0.5, 0.5], n_sample=N_SAMPLE)


def test_merge_rejects_components_that_generate_different_columns(fp):
    other = Profiler(seed=0, constraints=["start <= end"],
                     overrides={"x": {"role": "excluded"}}).fit(_jobs(1))
    with pytest.raises(ScenarioError, match="schema"):
        merge([fp, other], n_sample=N_SAMPLE)


# ---------------------------------------------------------------------------------------------
# merge: building blocks
# ---------------------------------------------------------------------------------------------


def test_shared_transforms_and_precision(shared, mixed):
    a, b, m = shared
    comps = m.manifest.model.joint.params["components"]
    [t] = shared_transforms(comps)
    assert t.target == "end" and "constraint" not in t.params
    # the finest of the components' latent precisions (none if one does not round)
    decimals = [c["transforms"][0]["params"]["decimals"] for c in comps]
    assert t.params["decimals"] == (None if None in decimals else max(decimals))
    coarse = [dict(c, transforms=[dict(c["transforms"][0],
                                       params={**c["transforms"][0]["params"], "decimals": d})])
              for c, d in zip(comps, (2, 4))]
    assert shared_transforms(coarse)[0].params["decimals"] == 4
    # a different sign, or a transform one component lacks, is not shared
    flipped = [comps[0], dict(comps[1], transforms=[dict(
        comps[1]["transforms"][0], params={**comps[1]["transforms"][0]["params"], "sign": -1})])]
    assert shared_transforms(flipped) == []
    assert shared_transforms(mixed[2].manifest.model.joint.params["components"]) == []


def test_measured_marginal_covers_values_the_sample_missed():
    r = np.random.default_rng(0)
    col = ColumnSchema(name="v", logical_type=LogicalType.CONTINUOUS, physical_dtype="Float64")
    m = measured_marginal(r.gamma(2.0, 3.0, 4000), col)
    assert m.kind == "empirical"
    x = np.array([-50.0, -1.0, 0.001, 3.0, 10.0, 40.0, 150.0])     # well outside the sample too
    np.testing.assert_allclose(m.ppf(m.cdf(x)), x, rtol=1e-9, atol=1e-9)
    # ten times the largest value seen is still recovered (to what a CDF near 1 resolves)
    assert float(m.ppf(m.cdf(np.array([400.0])))[0]) == pytest.approx(400.0, rel=1e-6)
    mix = MixtureMarginal([m, measured_marginal(r.normal(100, 5, 4000), col)], [0.5, 0.5])
    np.testing.assert_allclose(mix.ppf(mix.cdf(x)), x, rtol=1e-8, atol=1e-8)

    disc = ColumnSchema(name="k", logical_type=LogicalType.DISCRETE, physical_dtype="Int64",
                        integer_valued=True)
    values = r.poisson(6, 3000).astype(float)
    values = values[values != 4]                                # a gap inside the range
    d = measured_marginal(values, disc)
    assert d.kind == "discrete_empirical" and 4.0 in d.values
    assert d.values[0] < values.min() and d.values[-1] > values.max()      # padded
    dm = DiscreteMixtureMarginal([d], [1.0])
    for v in (4.0, values.max() + 3, values.min() - 2):         # unseen, but not moved
        lo, hi = float(dm.cdf_left(np.array([v]))[0]), float(dm.cdf(np.array([v]))[0])
        assert hi > lo and float(dm.ppf(np.array([(lo + hi) / 2]))[0]) == v
    store = ArrayStore()
    back = marginal_from_spec(d.to_spec(store, "k."), store)
    np.testing.assert_array_equal(back.values, d.values)
    with pytest.raises(ScenarioError, match="fewer than two values"):
        measured_marginal(np.array([1.0, np.nan]), col)
