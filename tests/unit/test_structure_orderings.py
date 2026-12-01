"""Orderings represented by dependence (format 0.4, ADR-0009): the dependence statistic, signed
differences for orderings with a few out-of-order rows, the truncated redraw, compilation and
the 0.3 -> 0.4 format path, and what the scenario operations make of them."""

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
    ColumnSchema,
    ConstraintSpec,
    Manifest,
    OrderingSpec,
    SuggestedConstraint,
    TransformSpec,
)
from ectype.generation.generator import Generator
from ectype.models.marginals import DiscreteEmpiricalMarginal, NormalMarginal
from ectype.profiler import Profiler
from ectype.profiling.structural import profile_structure
from ectype.profiling.structure import (
    AUTO_MAX_VIOLATION,
    MAX_TARGET_KS,
    check_orderings,
    gap_dependence,
    order_steps,
    plan_structure,
    redraw,
    target_ks_limit,
)
from ectype.scenarios import merge, mutate
from ectype.scenarios.feasibility import Structure
from ectype.types import LogicalType

N = 4000


def _floored(seed: int = 0, n: int = N) -> pl.DataFrame:
    """``y = max(x, 50) + lag``: never below ``x``, but the gap is made of ``x`` below 50."""
    r = np.random.default_rng(seed)
    x = np.round(r.uniform(0, 100, n), 2)
    return pl.DataFrame({"x": x, "y": np.round(np.maximum(x, 50) + r.exponential(3, n), 2),
                         "z": r.normal(size=n)})


def _late(seed: int = 0, n: int = N, out_of_order: float = 0.003) -> pl.DataFrame:
    """``end = start + duration`` with a share of rows out of order."""
    r = np.random.default_rng(seed)
    start = np.round(r.uniform(0, 100, n), 2)
    gap = np.round(r.gamma(2.0, 3.0, n), 2)
    rows = r.choice(n, size=round(out_of_order * n), replace=False)
    gap[rows] = -np.round(r.uniform(1, 30, rows.size), 2)
    return pl.DataFrame({"start": start, "end": np.round(start + gap, 2),
                         "x": r.normal(size=n)})


def _plan(df: pl.DataFrame, confirmed=(), suggestions=(), mode="auto"):
    cols = profile_structure(df, policy="standard")
    specs = [ConstraintSpec(id=f"user_{i}", expression=c) for i, c in enumerate(confirmed)]
    return plan_structure(df, cols, "standard", specs,
                          None if suggestions is None else list(suggestions), mode=mode)


def _sugg(expr: str) -> SuggestedConstraint:
    return SuggestedConstraint(id="c_" + hashlib.sha256(expr.encode()).hexdigest()[:12],
                               expression=expr, family="ordering", support=N, violations=0,
                               confidence=1.0, confidence_label="high")


# ---------------------------------------------------------------------------------------------
# the dependence statistic
# ---------------------------------------------------------------------------------------------


def test_gap_dependence_is_small_for_an_independent_gap_and_large_for_a_floored_target():
    r = np.random.default_rng(11)
    x = r.uniform(0, 100, N)
    free = gap_dependence(x, x + r.gamma(2.0, 3.0, N))
    assert abs(free["gap_spearman"]) < 0.05 and free["target_ks"] < 0.02
    floored = gap_dependence(x, np.maximum(x, 50) + r.exponential(3, N))
    assert floored["gap_spearman"] < -0.7
    assert floored["target_ks"] > 0.15 > floored["limit"]
    # as wide as the base, but independent of it: still fine
    wide = gap_dependence(x, x + r.uniform(0, 100, N))
    assert wide["target_ks"] < wide["limit"]


def test_gap_dependence_tolerates_dependence_that_cannot_hurt_the_target():
    """A rank correlation threshold would refuse these; the target comes out right all the
    same, because a monotone dependence is what the joint model keeps."""
    r = np.random.default_rng(12)
    lo = r.lognormal(3, 1, N)
    proportional = gap_dependence(lo, lo * (1 + r.uniform(0, 1, N)))
    assert proportional["gap_spearman"] > 0.7
    assert proportional["target_ks"] < proportional["limit"]
    # ... and a threshold would accept this one: no rank correlation, strong dependence
    x = r.uniform(-1, 1, N)
    u_shaped = gap_dependence(10 * x, 10 * x + 40 * np.abs(x) + r.exponential(1, N))
    assert abs(u_shaped["gap_spearman"]) < 0.1
    assert u_shaped["target_ks"] > MAX_TARGET_KS


def test_gap_dependence_details():
    r = np.random.default_rng(13)
    x = r.uniform(0, 100, N)
    y = x + r.gamma(2.0, 3.0, N)
    y[:40] = x[:40] - 5.0                                     # 1% out of order
    assert gap_dependence(x, x + 7.0)["target_ks"] < 1e-3     # a constant gap: nothing to miss
    # the smaller side as the target: start = end - gap
    assert gap_dependence(y, x, -1)["target_ks"] < 0.03
    # with clamp the reference is the repaired target; NaN rows are ignored
    x2, y2 = x.copy(), y.copy()
    x2[100:200] = np.nan
    out = gap_dependence(x2, y2, clamp=True)
    assert out["rows"] == N - 100 and out["target_ks"] < 0.03
    # deterministic for a generator state
    a = gap_dependence(x, y, rng=np.random.default_rng(5))
    assert a == gap_dependence(x, y, rng=np.random.default_rng(5))
    # the limit allows for sampling noise on small tables, up to a cap
    assert target_ks_limit(10**8) == pytest.approx(MAX_TARGET_KS, abs=1e-3)
    assert MAX_TARGET_KS < target_ks_limit(4000) < target_ks_limit(300) < target_ks_limit(5)
    assert target_ks_limit(5) == 0.15


# ---------------------------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------------------------


def test_a_dependent_gap_is_not_modeled_and_the_ordering_is_enforced_by_redraw():
    df = _floored()
    plan = _plan(df, suggestions=[_sugg("x <= y")])
    assert plan.transforms == []
    [o] = plan.orderings
    assert (o.target, o.lower, o.upper, o.method, o.strict, o.source) == (
        "y", ["x"], [], "reflect", False, "suggested")
    [rec] = plan.diagnostics["enforced"]
    assert rec["kind"] == "ordering" and rec["no_transform"].count("would distort") == 2
    assert plan.diagnostics["thresholds"]["max_target_ks"] == MAX_TARGET_KS
    # a strict ordering stays strict
    assert _plan(df, suggestions=[_sugg("x < y")]).orderings[0].strict is True
    # confirmed: the same representation, whatever the mode
    for mode in ("auto", "confirmed"):
        plan = _plan(df, ["x <= y"], mode=mode)
        assert plan.transforms == []
        assert plan.orderings[0].source == "confirmed"
        assert plan.orderings[0].constraints == ["user_0"]
    # unconfirmed, the other modes do nothing
    assert _plan(df, suggestions=[_sugg("x <= y")], mode="confirmed").orderings == []
    assert _plan(df, ["x <= y"], mode="off").orderings == []


def test_orderings_and_transforms_are_planned_together():
    r = np.random.default_rng(3)
    a = r.uniform(0, 100, N)
    b = a + r.uniform(0, 5, N)
    y = np.maximum(b, 60) + r.exponential(3, N)          # floored: redrawn against b
    w = np.minimum(b, 30) - r.exponential(3, N)          # capped: redrawn under b
    df = pl.DataFrame({"a": a, "b": b, "y": y, "w": w})
    plan = _plan(df, ["a <= b", "a <= y", "b <= y", "w <= b"])
    assert [(t.target, t.inputs) for t in plan.transforms] == [("b", ["a"])]
    by = {o.target: o for o in plan.orderings}
    # a <= y follows from a <= b (the transform) and b <= y (the redraw)
    assert (by["y"].lower, by["y"].upper, by["y"].constraints) == (["b"], [], ["user_2"])
    assert [rec["expression"] for rec in plan.diagnostics["implied"]] == ["a <= y"]
    # b is computed, so the smaller side is the one that is redrawn
    assert (by["w"].lower, by["w"].upper) == ([], ["b"])
    assert plan.diagnostics["skipped"] == []
    # each ordering runs after what produces its bound
    names = [step.target for step in order_steps(plan.transforms, plan.orderings)]
    assert names.index("b") < names.index("y") and names.index("b") < names.index("w")


def _with_suggestions(df: pl.DataFrame):
    """The plan of ``df`` with the profiler's own suggestions (as a fit makes it)."""
    from ectype.profiling.constraints import suggest_constraints

    cols = profile_structure(df, policy="standard")
    return plan_structure(df, cols, "standard", [], list(suggest_constraints(df, cols, "standard")),
                          mode="auto")


@pytest.mark.parametrize("late_issue", [6, 10])
def test_a_chain_is_rooted_where_every_ordering_can_be_modeled(late_issue):
    """``applied <= issue <= expires`` where every licence expires at the end of a five-year
    cycle. ``expires = issue + gap`` would smear those dates, so the chain cannot be rooted
    at ``applied``. Left there, nothing ties ``issue`` to ``expires``, and the longer ordering
    makes ``applied`` a function of ``expires`` with a gap of its own. The difference planned
    first is turned around instead: ``issue = expires - gap``, ``applied = issue - gap``."""
    r = np.random.default_rng(0)
    n = 12_000
    applied = r.integers(4000, 20000, n)
    issue = applied + np.where(r.random(n) < 0.5, 0, np.ceil(r.lognormal(3.0, 1.2, n))
                               ).astype(np.int64)
    issue[:late_issue] = applied[:late_issue] - r.integers(1, 200, late_issue)   # out of order
    year = issue.astype("datetime64[D]").astype("datetime64[Y]").astype(np.int64) + 1970
    end = np.array([f"{(y // 5 + 1) * 5}-12-31" for y in year], dtype="datetime64[D]")
    expires = (end - np.datetime64("1970-01-01")).astype(np.int64)
    late = r.choice(n, size=10, replace=False)
    expires[late] = issue[late] - r.integers(1, 300, 10)          # a few rows out of order

    def dates(x):
        return pl.Series(x.astype(np.int32)).cast(pl.Date)

    df = pl.DataFrame({"applied": dates(applied), "issue": dates(issue),
                       "expires": dates(expires)})
    # 6 out-of-order rows are fewer than the minimum, none (ADR-0031): the scan alone does not
    # see the pair, the profiler's suggestion (an exact ordering) does; 10 the scan sees
    plan = _with_suggestions(df) if late_issue < 10 else _plan(df)
    assert [(t.target, t.inputs, t.params["sign"]) for t in plan.transforms] == [
        ("issue", ["expires"], -1), ("applied", ["issue"], -1)]
    by = {rec["target"]: rec for rec in plan.diagnostics["applied"]}
    assert "turned around, so that 'issue' can be computed from 'expires'" in         by["applied"]["reason"]
    if late_issue < 10:
        # the profiler also suggests the strict applied < expires, which the <= chain does not
        # imply: it is passed over as a cycle
        assert plan.diagnostics["implied"] == []
        assert [rec["expression"] for rec in plan.diagnostics["skipped"]] == ["applied < expires"]
    else:
        assert [rec["expression"] for rec in plan.diagnostics["implied"]] == [
            "applied <= expires"]
    assert plan.diagnostics["not_selected"] == [] and plan.orderings == []
    # where the natural direction fits, nothing is turned
    term = r.integers(30, 400, n)
    term[late] = -r.integers(1, 300, 10)
    plain = df.with_columns(dates(issue + term).alias("expires"))
    planned = _with_suggestions(plain) if late_issue < 10 else _plan(plain)
    assert [(t.target, t.inputs, t.params["sign"]) for t in planned.transforms] == [
        ("issue", ["applied"], 1), ("expires", ["issue"], 1)]


def test_a_few_out_of_order_rows_are_modeled_as_a_signed_difference():
    df = _late(out_of_order=0.003)
    plan = _plan(df)
    [t] = plan.transforms
    assert (t.target, t.inputs, t.params["sign"], t.params["signed"], t.params["source"]) == (
        "end", ["start"], 1, True, "detected")
    [rec] = plan.diagnostics["applied"]
    assert rec["violation_rate"] == pytest.approx(0.003) and "out of order" in rec["reason"]
    assert plan.orderings == []
    # nothing to act on without the screening, and nothing in the other modes
    assert _plan(df, suggestions=None).transforms == []
    assert _plan(df, mode="confirmed").transforms == []
    # confirmed, the ordering is guaranteed: the latent is not signed
    [t] = _plan(df, ["start <= end"]).transforms
    assert "signed" not in t.params and t.params["source"] == "confirmed"


def test_too_many_out_of_order_rows_are_not_an_ordering():
    """The shared rule of ADR-0015: 0.5 % anywhere, up to 2 % when the rows are isolated."""
    assert AUTO_MAX_VIOLATION == 0.005
    plan = _plan(_late(out_of_order=0.03))
    assert plan.transforms == [] and plan.orderings == []
    # ... and inside the tolerance they are: stray rows, and scattered ones up to 2 %
    [rec] = _plan(_late(out_of_order=0.0045)).diagnostics["applied"]
    assert rec["tolerance"] == "stray"
    plan = _plan(_late(out_of_order=0.01))
    [rec] = plan.diagnostics["applied"]
    assert rec["tolerance"] == "isolated" and plan.transforms[0].params["signed"] is True


def test_a_signed_ordering_with_a_dependent_gap_is_left_alone():
    """Out-of-order rows and a gap made of its base: neither a transform (it would distort the
    target) nor an enforcement (the data does not keep the ordering)."""
    df = _floored()
    y = df["y"].to_numpy().copy()
    y[:10] = df["x"].to_numpy()[:10] - 1.0        # the minimum of rows out of order (ADR-0031)
    plan = _plan(df.with_columns(pl.Series("y", y)))
    assert plan.transforms == [] and plan.orderings == []
    [rec] = plan.diagnostics["not_selected"]
    assert rec["expression"] == "x <= y" and "would distort" in rec["reason"]


def test_fewer_out_of_order_rows_than_the_minimum_make_an_exact_ordering():
    """The mirror (ADR-0031, third form): 8 rows out of order are none, so ``x <= y`` holds on
    all but fewer than the minimum and is enforced by redraw like an exact ordering."""
    df = _floored()
    y = df["y"].to_numpy().copy()
    y[:8] = df["x"].to_numpy()[:8] - 1.0
    plan = _with_suggestions(df.with_columns(pl.Series("y", y)))
    assert plan.transforms == [] and plan.diagnostics["not_selected"] == []
    assert [(o.target, o.lower) for o in plan.orderings] == [("y", ["x"])]


def test_unrelated_columns_that_overlap_a_little_are_not_reported():
    r = np.random.default_rng(4)
    df = pl.DataFrame({"a": r.normal(0, 1, N), "b": r.normal(5.5, 1, N)})   # a > b: ~0.005%
    df = df.with_columns(pl.when(pl.int_range(pl.len()) < 3).then(pl.col("a") - 1)
                         .otherwise(pl.col("b")).alias("b"))
    plan = _plan(df)
    assert plan.transforms == [] and plan.diagnostics["not_selected"] == []


@pytest.mark.parametrize("k", [1, 3, 9])
def test_the_scan_says_nothing_of_fewer_out_of_order_rows_than_the_minimum(k):
    """``b = a + 2.5 + noise``: independent draws break ``a <= b`` in about 4% of pairs (the
    columns barely overlap), no row does. ``k`` rows made out of order (fewer than the minimum)
    are none (ADR-0031, third form): the scan records what it records without them. Before,
    the pair appeared among those passed over, with ``violation_rate`` k / n exactly."""
    r = np.random.default_rng(6)
    a = r.normal(0, 1, N)
    b = a + 2.5 + np.abs(r.normal(0, 0.3, N))
    none = _plan(pl.DataFrame({"a": a, "b": b}))
    b = b.copy()
    b[:k] = a[:k] - 1.0
    got = _plan(pl.DataFrame({"a": a, "b": b}))
    assert got.transforms == none.transforms
    assert got.diagnostics["not_selected"] == none.diagnostics["not_selected"]


# ---------------------------------------------------------------------------------------------
# the redraw
# ---------------------------------------------------------------------------------------------


def _column(**kw) -> ColumnSchema:
    return ColumnSchema(name="t", logical_type=kw.pop("logical_type", LogicalType.CONTINUOUS),
                        physical_dtype="Float64", **kw)


def test_redraw_enforces_a_lower_bound_and_touches_nothing_else():
    r = np.random.default_rng(0)
    marginal = NormalMarginal(mu=0.0, sigma=1.0)
    v, low = r.normal(size=N), r.normal(size=N)
    v[:5], low[5:10] = np.nan, np.nan
    bad = v < low
    out, changed = redraw(v, low, None, marginal, _column())
    assert changed == bad.sum() > N / 3
    assert (out[bad] > low[bad]).all()                       # inside, not on the bound
    keep = ~bad
    assert np.array_equal(out[keep], v[keep], equal_nan=True)
    # reflected about the bound in probability: as far inside as it was outside (h <= 1/2),
    # squeezed into the room above the bound otherwise
    h, u, new = marginal.cdf(low[bad]), marginal.cdf(v[bad]), marginal.cdf(out[bad])
    scale = np.minimum(1.0, (1 - h) / h)
    assert np.allclose(new - h, scale * (h - u), atol=1e-9)
    # idempotent, and free of random numbers
    again, changed = redraw(out, low, None, marginal, _column())
    assert changed == 0 and np.array_equal(again, out, equal_nan=True)


def test_redraw_upper_bound_and_both_bounds():
    r = np.random.default_rng(1)
    marginal = NormalMarginal(mu=0.0, sigma=1.0)
    v = r.normal(size=N)
    high = r.normal(size=N)
    out, changed = redraw(v, None, high, marginal, _column())
    assert changed == (v > high).sum() and (out <= high).all()
    mirrored, _ = redraw(-v, -high, None, marginal, _column())
    assert np.allclose(out, -mirrored)                       # the mirror image of a lower bound
    low = high - r.uniform(0.1, 1.0, N)
    out, _ = redraw(v, low, high, marginal, _column())
    assert ((out >= low) & (out <= high)).all()
    # bounds that leave no value: the row is left alone
    out, changed = redraw(np.array([0.0]), np.array([2.0]), np.array([1.0]), marginal, _column())
    assert changed == 0 and out[0] == 0.0


def test_redraw_respects_the_lattice_the_target_is_written_on():
    marginal = DiscreteEmpiricalMarginal(np.arange(0.0, 21.0), np.full(21, 1 / 21))
    col = _column(logical_type=LogicalType.DISCRETE, integer_valued=True)
    v = np.array([3.0, 3.0, 10.0, 0.0, 19.0])
    low = np.array([5.0, 3.0, 4.0, 20.0, 19.5])
    out, changed = redraw(v, low, None, marginal, col)
    assert changed == 3 and np.array_equal(out[1:3], v[1:3])
    assert out[0] >= 5 and out[3] == 20 and out[4] == 20     # 19.5 is not a value: 20 is
    assert np.array_equal(out, np.rint(out))
    # strict: a tie is a violation, and the bound itself is not allowed
    out, changed = redraw(v, low, None, marginal, col, strict=True)
    assert changed == 4 and out[1] >= 4 and out[0] >= 6
    # two decimals: the bound is rounded into the allowed side
    normal = NormalMarginal(mu=0.0, sigma=1.0)
    out, _ = redraw(np.array([-3.0]), np.array([1.2301]), None, normal, _column(decimals=2))
    assert round(out[0], 2) >= 1.24


# ---------------------------------------------------------------------------------------------
# fit, compilation, generation
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fp() -> Fingerprint:
    return Profiler(seed=0).fit(_floored())


@pytest.fixture(scope="module")
def signed() -> Fingerprint:
    return Profiler(seed=0).fit(_late())


def test_an_enforced_ordering_holds_and_the_target_keeps_its_marginal(fp):
    from scipy import stats

    df = _floored()
    [o] = fp.manifest.model.orderings
    assert o.target == "y" and fp.manifest.model.transforms == []
    plan = compile_plan(fp)
    assert plan.describe()["orderings"] == [{"target": "y", "lower": ["x"], "upper": [],
                                             "method": "reflect"}]
    assert plan.steps == [o]
    gen = Generator(fp)
    syn = gen.generate(N, seed=1)
    assert (syn["y"] >= syn["x"]).all() and syn.schema == df.schema
    assert stats.ks_2samp(df["y"], syn["y"]).statistic < 0.12
    assert stats.ks_2samp(df["x"], syn["x"]).statistic < 0.03
    assert syn["y"].min() > 49.0                 # a difference transform would start near 0
    # the Gaussian copula without the ordering breaks it in a third of the rows (the default
    # chain copula, which learns most of the floor from the data, in a tenth)
    off = Generator(Profiler(seed=0, structure="off", joint="gaussian_copula").fit(df)
                    ).generate(N, seed=1)
    assert (off["y"] < off["x"]).mean() > 0.2
    off = Generator(Profiler(seed=0, structure="off").fit(df)).generate(N, seed=1)
    assert 0.02 < (off["y"] < off["x"]).mean() < 0.2
    # rejection_mask sees what the generator emits, from source columns or undecoded ones
    assert not gen.rejection_mask(syn).any()


def test_a_confirmed_ordering_is_redrawn_instead_of_rejected():
    df = _floored()
    fp = Profiler(seed=0, constraints=["x <= y"]).fit(df)
    gen = Generator(fp)
    syn = gen.generate(N, seed=1)
    assert (syn["y"] >= syn["x"]).all()
    assert gen.last_manifest.acceptance_rate == pytest.approx(1.0)
    assert gen.last_manifest.constraints["user_1"].violations == 0
    assert any("user_1" in note and "redrawing 'y'" in note for note in gen.plan.notes)
    # by rejection the same constraint throws candidates away: a third of them with the
    # Gaussian copula, a tenth with the default chain copula
    off = Generator(Profiler(seed=0, constraints=["x <= y"], structure="off",
                             joint="gaussian_copula").fit(df))
    off.generate(N, seed=1)
    assert off.last_manifest.acceptance_rate < 0.85
    off = Generator(Profiler(seed=0, constraints=["x <= y"], structure="off").fit(df))
    off.generate(N, seed=1)
    assert off.last_manifest.acceptance_rate < 0.95


def test_a_confirmed_ordering_fits_when_its_clamped_zeros_cross_the_minimum():
    """12 of 4,000 rows out of order under a confirmed ``start <= end``: the gap holds 12 exact
    zeros, 9 of them in the selection's training split, where rank-only values bring them to
    the 10th lowest gap, so a gamma family passes there; on all rows the zeros stay (12 >= 10)
    and no gamma location exists. The fit crashed ("gamma: no valid location"); the family is
    now refused on all data and the next candidate is taken."""
    fp = Profiler(seed=0, constraints=["start <= end"]).fit(_late(out_of_order=0.003))
    assert [t.target for t in fp.manifest.model.transforms] == ["end"]
    syn = Generator(fp).generate(2000, seed=1)
    assert (syn["end"] >= syn["start"]).all()


@pytest.mark.parametrize("out_of_order,stored", [(0.0, 0), (0.0005, 0), (0.003, 10),
                                                  (0.006, 20)])
def test_clamped_rows_are_a_stored_count_and_the_key_stays(out_of_order, stored):
    """A confirmed ordering's clamped rows (ADR-0031, review item 4): the key is there for every
    difference transform, 0 for none and for fewer rows than the minimum (2 of 4,000), else a
    multiple of the minimum (12 rows: 10; 24 rows: 20)."""
    fp = Profiler(seed=0, constraints=["start <= end"]).fit(_late(out_of_order=out_of_order))
    [rec] = [r for r in fp.manifest.diagnostics["structure"]["applied"] if r["target"] == "end"]
    assert rec["clamped_rows"] == stored


def test_signed_difference_generates_the_out_of_order_rows(signed):
    [t] = signed.manifest.model.transforms
    assert t.params["signed"] is True
    plan = compile_plan(signed)
    assert plan.latent_schemas["__delta__end"].min_value is None
    syn = Generator(signed).generate(20_000, seed=1)
    rate = (syn["end"] < syn["start"]).mean()
    assert 0 < rate < 0.006                                   # 0.3% in the source
    # a signed difference guarantees no ordering
    assert not Structure(signed.manifest).implies("start <= end")
    assert Structure(Profiler(seed=0, constraints=["start <= end"]).fit(_late()).manifest
                     ).implies("start <= end")


def test_compilation_rejects_orderings_it_does_not_understand(fp):
    schemas = {c.name: c for c in fp.manifest.columns}

    def problems(**kw):
        return check_orderings([OrderingSpec(**{"target": "y", "lower": ["x"], **kw})], [],
                               schemas)

    assert problems() == []
    assert "unknown method 'uniform'" in problems(method="uniform")[0]
    assert "at least one bound" in problems(lower=[])[0]
    assert "at least one bound" in problems(lower=["y"])[0]
    assert "unknown column" in problems(lower=["nope"])[0]
    twice = check_orderings([OrderingSpec(target="y", lower=["x"]),
                             OrderingSpec(target="y", upper=["z"])], [], schemas)
    assert "more than one ordering" in twice[0]
    computed = TransformSpec(kind="difference", target="y", inputs=["x"], params={
        "latent": "__delta__y", "sign": 1, "unit": "num", "latent_type": "continuous"})
    assert "computed by a transform" in check_orderings(
        [OrderingSpec(target="y", lower=["z"])], [computed], schemas)[0]
    cyc = check_orderings([OrderingSpec(target="y", lower=["x"]),
                           OrderingSpec(target="x", lower=["y"])], [], schemas)
    assert "cycle" in cyc[0]

    def edited(**kw) -> Fingerprint:
        other = fp.copy()
        other.manifest.model.orderings = [OrderingSpec(**{"target": "y", "lower": ["x"], **kw})]
        return other

    with pytest.raises(FingerprintError, match="unknown method 'uniform'"):
        Generator(edited(method="uniform"))
    with pytest.raises(FingerprintError, match="unknown column"):
        compile_plan(edited(lower=["nope"]))


# ---------------------------------------------------------------------------------------------
# the format
# ---------------------------------------------------------------------------------------------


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


def test_round_trip_through_the_container(tmp_path, fp, signed):
    for name, f in (("ordering", fp), ("signed", signed)):
        loaded = Fingerprint.load(f.save(tmp_path / f"{name}.dfp"))
        assert loaded.manifest.fingerprint_version == "0.5.0"
        assert loaded.manifest.model.orderings == f.manifest.model.orderings
        assert loaded.manifest.model.transforms == f.manifest.model.transforms
        assert loaded.content_hash() == f.content_hash()
        assert Generator(loaded).generate(500, seed=9).equals(Generator(f).generate(500, seed=9))


def test_a_0_3_file_loads_unchanged(tmp_path):
    df = _late(out_of_order=0.0)
    new = Profiler(seed=0, constraints=["start <= end"]).fit(df)
    assert new.manifest.model.orderings == [] and len(new.manifest.model.transforms) == 1

    def as_0_3(m):
        m["fingerprint_version"] = "0.3.0"
        del m["model"]["orderings"]                       # 0.3 had no such field

    old = _edit_manifest(new.save(tmp_path / "new.dfp"), tmp_path / "old.dfp", as_0_3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = Fingerprint.load(old)
    assert loaded.manifest.fingerprint_version == "0.3.0"
    assert loaded.manifest.model.orderings == []
    assert Generator(loaded).generate(800, seed=4).equals(Generator(new).generate(800, seed=4))


def test_a_0_3_manifest_cannot_carry_orderings_or_signed_differences(tmp_path, fp, signed):
    for f, what in ((fp, "model.orderings"), (signed, "signed difference")):
        src = f.save(tmp_path / "x.dfp")
        bad = _edit_manifest(src, tmp_path / "bad.dfp",
                             lambda m: m.__setitem__("fingerprint_version", "0.3.0"))
        with pytest.raises(FingerprintError, match=rf"{what}.* requires fingerprint_version "
                                                   rf">= 0\.4"):
            Fingerprint.load(bad)
        with pytest.raises(ValueError, match="requires fingerprint_version >= 0.4"):
            Manifest.model_validate({**f.manifest.model_dump(mode="json"),
                                     "fingerprint_version": "0.3.5"})


def test_inspect_lists_the_orderings(tmp_path, fp, signed, capsys):
    assert cli(["inspect", str(fp.save(tmp_path / "o.dfp"))]) == 0
    out = capsys.readouterr().out
    # (fewer ties than the policy minimum are none, ADR-0031: the ordering is strict)
    assert "Orderings" in out and "x < y" in out and "reflect" in out
    assert cli(["inspect", str(signed.save(tmp_path / "s.dfp"))]) == 0
    assert "signed delta" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------------------------


def test_mutate_keeps_an_enforced_ordering_and_uses_the_new_marginal(fp):
    r = mutate(fp, shift={"x": 20.0}, n_sample=2000)
    out = r.fingerprint
    assert out.manifest.model.orderings == fp.manifest.model.orderings
    syn = Generator(out).generate(N, seed=2)
    assert (syn["y"] >= syn["x"]).all()
    assert syn["x"].mean() == pytest.approx(_floored()["x"].mean() + 20.0, abs=1.5)


def test_mutate_may_move_a_signed_gap_below_zero(signed):
    """The gap of a signed difference guarantees no ordering, so a request that makes more of
    it negative is not infeasible (it is for an ordinary difference)."""
    from ectype.errors import ScenarioError

    r = mutate(signed, shift={"end": -3.0}, n_sample=2000)
    syn = Generator(r.fingerprint).generate(N, seed=2)
    assert (syn["end"] < syn["start"]).mean() > 0.05
    guaranteed = Profiler(seed=0, constraints=["start <= end"]).fit(_late())
    with pytest.raises(ScenarioError, match="negative gap"):
        mutate(guaranteed, shift={"end": -3.0}, n_sample=2000)


def test_calibration_may_shift_a_signed_gap(signed):
    """A lower mean with the same spread needs a negative shift of the gap. An ordinary
    difference refuses it (the gap is rescaled instead); a signed one guarantees no ordering."""
    from ectype.calibration.adjustments import State, adjust_delta_affine
    from ectype.fingerprint.core import ArrayStore

    def state(f: Fingerprint) -> State:
        view = f.calibration_view()
        return State(view.manifest, ArrayStore(view.arrays.as_dict()))

    moments = {"mean_base": 50.0, "mean_delta": 6.0, "var_base": 833.0, "var_delta": 18.0,
               "cov": 0.0}
    target = {"mean": 55.0, "std": float(np.sqrt(833.0 + 18.0))}
    policy = resolve_policy("standard")
    s = state(signed)
    adj = adjust_delta_affine(s, signed.manifest.model.transforms[0], target, moments, policy)
    assert adj is not None and adj.method == "affine_ppf"
    assert s.manifest.model.marginals["__delta__end"].params["shift"] == pytest.approx(-1.0)
    guaranteed = Profiler(seed=0, constraints=["start <= end"]).fit(_late())
    adj = adjust_delta_affine(state(guaranteed), guaranteed.manifest.model.transforms[0], target,
                              moments, policy)
    assert adj is not None and adj.method == "scale_ppf"


def test_merge_keeps_an_ordering_every_component_enforces(fp):
    other = Profiler(seed=1).fit(_floored(seed=5))
    merged = merge([fp, other], [0.5, 0.5], n_sample=2000)
    [o] = merged.manifest.model.orderings
    assert (o.target, o.lower) == ("y", ["x"])
    syn = Generator(merged).generate(N, seed=3)
    assert (syn["y"] >= syn["x"]).all()
    # a component without it: the mixture does not enforce it, and says so
    plain = Profiler(seed=1, structure="off").fit(_floored(seed=5))
    mixed = merge([fp, plain], [0.5, 0.5], n_sample=2000)
    assert mixed.manifest.model.orderings == []
    assert any("not enforced in the mixture" in n for n in mixed.diagnostics["scenario"]["notes"])
    assert any("are kept: ['y']" in n for n in merged.diagnostics["scenario"]["notes"])


def test_the_tolerance_is_the_standard_tail_clip_level():
    assert resolve_policy("standard").tail_clip[0] == AUTO_MAX_VIOLATION
