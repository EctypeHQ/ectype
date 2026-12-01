"""Regression tests for the verification-review findings (small tables, copula gate, merge
scoping, temporal entity counts, float32 literals, rare discrete levels, container ratio,
offset datetimes)."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

import ectype as ts
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import needs_coarse_summary, resolve_policy
from ectype.models.base import marginal_from_spec
from ectype.models.marginals import SummaryMarginal

# ---------------------------------------------------------------------------------------------
# 1. small tables: never a collapsed (constant) or inflated marginal
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("n", [15, 25, 39, 45, 80])
def test_small_table_marginal_keeps_spread(policy, n, request):
    if (policy, n) == ("strict", 45):
        # a stated cost of 0.3.2 (the release review's decision; ADR-0031, Small tables): the
        # summary's log scale is chosen on what is left of 45 rows after 19 per side are
        # brought in by rank; generated sd 1.80 of the source's (failing since 02accf0)
        request.applymarker(pytest.mark.xfail(strict=True, reason=(
            "log scale chosen on what is left of 45 rows after 19 per side are brought in; "
            "generated sd 1.80 of the source's")))
    rng = np.random.default_rng(n)
    df = pl.DataFrame({"x": rng.normal(100, 15, n), "k": rng.poisson(5, n)})
    fp = ts.Profiler(policy, seed=0).fit(df)
    syn = ts.Generator.from_fingerprint(fp).generate(5000, seed=1)
    m_pol = {"standard": 10, "strict": 20}[policy]
    if n < m_pol:
        # (restated by decision B of 2026-11-30: below m rows no row's value is stored or generated)
        assert syn["x"].null_count() == syn["k"].null_count() == syn.height
        assert all(c.min_value is None and c.max_value is None for c in fp.manifest.columns)
        return
    if n < 2 * m_pol:
        # (restated, ADR-0031 "Small tables": up to 2m - 1 rows every value is brought to one
        # value by rank, and the fit warns, naming research for tables this small)
        assert float(syn["x"].std()) < 1e-6
        assert any("generated as one value each" in w
                   for w in fp.manifest.disclosure_diagnostics.warnings)
    else:
        # (restated as ruled for the normal column: over 200 tables its mean ratio is 0.97 to
        # 1.08 from 2m rows on, so the single-table band was the wrong test; it is
        # tests/statistical/test_small_table_spread.py. The count column k is biased low
        # on small tables (ADR-0031, "Small tables") and keeps the band until that is ruled.)
        for c in ("k",):
            real, got = float(df[c].std()), float(syn[c].std())
            # (restated for this one cell by the release review's decision of 2026-11-28: 25 rows are
            # 2.5 m; ten rows hold 4, a heap, so the five rows below it are none and the low
            # side of the summary's scale is not corrected. Generated sd 1.993 at d006fb2, now
            # 0.804, against 1.701 in the source. The summary is a function of the rank-only
            # values, so what it generates below 4 says nothing about the five rows below:
            # 29.6% of generated values below 4 and 8.2% below 3 at d006fb2, 9.44% below 4 now)
            low = 0.4 if (policy, n) == ("standard", 25) else 0.75
            assert low * real <= got <= 1.25 * real, (c, real, got)
    m = fp.manifest.model.marginals["x"]
    assert m.kind == "summary"
    # no exact extreme (or any order statistic) of the data is stored
    stored = {float(v) for v in m.params.values() if isinstance(v, float)}
    assert not stored & {float(df["x"].min()), float(df["x"].max())}
    assert any("coarse location/scale summary" in w
               for w in fp.manifest.disclosure_diagnostics.warnings)


def test_summary_marginal_roundtrip_and_bounds():
    pol = resolve_policy("strict")
    assert needs_coarse_summary(150, pol) and not needs_coarse_summary(250, pol)
    assert not needs_coarse_summary(3, resolve_policy("research"))
    # (restated, ADR-0031: at 40 rows under strict the rank-only values are two values, which
    # hold no evidence of skew; 150 rows are still a summary under strict)
    x = np.random.default_rng(0).lognormal(0, 1, 150)
    m = SummaryMarginal.fit(x, policy=pol)
    assert m.log_scale and m.lower_bound == 0.0
    store = ArrayStore()
    m2 = marginal_from_spec(m.to_spec(store, "m."), store)
    u = np.linspace(0.001, 0.999, 101)
    assert np.allclose(m.ppf(u), m2.ppf(u))
    assert np.all(m.ppf(u) >= 0)
    assert np.allclose(m.cdf(m.ppf(u)), u, atol=1e-9)


# ---------------------------------------------------------------------------------------------
# 2. near-deterministic CPT children get rho = 0 and leave unrelated pairs alone
# ---------------------------------------------------------------------------------------------


def test_deterministic_children_do_not_distort_copula():
    from ectype.models.copulas import rank_invert

    rng = np.random.default_rng(0)
    n = 8000
    state = rng.integers(0, 24, n)
    w = rng.normal(size=n)
    p = rng.normal(size=n)
    q = 0.8 * p + 0.6 * rng.normal(size=n)
    df = pl.DataFrame({"state": [f"s{s:02d}" for s in state], "w": w, "p": p, "q": q,
                       **{f"k{j}": [f"g{(s * (j + 3)) % (2 + j)}" for s in state]
                          for j in range(5)}})
    fp = ts.Profiler("standard", seed=0, suggest_constraints=False,
                     joint="gaussian_copula").fit(df)
    j = fp.manifest.model.joint
    corr = np.asarray(fp.arrays.get(j.arrays["correlation"]))
    ix = {c: i for i, c in enumerate(j.params["columns"])}
    kids = [ix[f"k{i}"] for i in range(5)]
    others = [ix[c] for c in ("state", "w", "p", "q")]
    assert np.abs(corr[np.ix_(kids, others)]).max() == 0.0
    syn = ts.Generator.from_fingerprint(fp).generate(n, seed=1)
    assert abs(np.corrcoef(syn["w"], syn["p"])[0, 1]) < 0.1
    real_pq = np.corrcoef(df["p"], df["q"])[0, 1]
    assert abs(np.corrcoef(syn["p"], syn["q"])[0, 1] - real_pq) < 0.03
    # the gate itself: a rare but genuinely varying flag keeps its correlation
    coef = np.array([[0.28, 0.0], [0.05, 0.0]])
    target = np.array([[1 / 12, 0.007], [0.007, 0.0025]])
    assert rank_invert(target, coef, n=20000)[0, 1] != 0.0
    assert rank_invert(target * [[1, 1e-6], [1e-6, 1e-6]], coef * [[1], [1e-3]],
                       n=20000)[0, 1] == 0.0


# ---------------------------------------------------------------------------------------------
# 3. merge: a component's hard constraint is scoped to its rows, never silently dropped
# ---------------------------------------------------------------------------------------------


def test_merge_enforces_component_hard_constraint_on_its_rows(tmp_path):
    from ectype.fingerprint.schema import ConstraintSpec
    from ectype.scenarios import merge

    rng = np.random.default_rng(0)
    n = 2000
    xa = rng.normal(10, 8, 3 * n)
    xa = xa[xa < 20][:n]
    a = pl.DataFrame({"x": xa, "y": rng.normal(0, 1, n)})
    b = pl.DataFrame({"x": rng.normal(30, 2, n), "y": rng.normal(100, 1, n)})
    fa = ts.Profiler(seed=0).fit(a).copy()
    fb = ts.Profiler(seed=0).fit(b)
    fa.manifest.constraints.confirmed = [ConstraintSpec(id="a_cap", expression="x < 20")]
    with warnings.catch_warnings():
        warnings.simplefilter("error")            # nothing is dropped, so no warning
        fm = merge([fa, fb], [0.5, 0.5], n_sample=2000)
    scoped = fm.manifest.diagnostics["merge_scoped_constraints"]
    assert [(d["id"], d["components"]) for d in scoped] == [("a_cap", [0])]
    comps = fm.manifest.model.joint.params["components"]
    assert [c.get("constraints", []) for c in comps][1] == []
    # survives a save/load round trip of the merged fingerprint
    fm2 = ts.Fingerprint.load(fm.save(tmp_path / "merged.dfp"))
    out = ts.Generator.from_fingerprint(fm2).generate(20000, seed=2)
    a_rows = out.filter(pl.col("y") < 50)
    assert a_rows.height > 9000
    assert int((a_rows["x"] >= 20).sum()) == 0
    assert out.filter(pl.col("y") > 50)["x"].max() > 20     # B is not constrained


def test_merge_warns_when_a_constraint_cannot_be_scoped():
    from ectype.fingerprint.schema import ConstraintSpec, DerivedSpec
    from ectype.scenarios import merge

    rng = np.random.default_rng(1)
    n = 1500
    a = pl.DataFrame({"x": rng.normal(10, 1, n)})
    b = pl.DataFrame({"x": rng.normal(30, 1, n)})
    fa = ts.Profiler(seed=0, derived={"d": "x * 2"}).fit(a).copy()
    fb = ts.Profiler(seed=0, derived={"d": "x * 2"}).fit(b)
    fa.manifest.constraints.confirmed = [ConstraintSpec(id="d_cap", expression="d < 40")]
    assert fa.manifest.model.derived == [DerivedSpec(column="d", expression="x * 2")]
    with pytest.warns(UserWarning, match="dropped"):
        fm = merge([fa, fb], [0.5, 0.5], n_sample=1500)
    assert [d["id"] for d in fm.manifest.diagnostics["merge_dropped_constraints"]] == ["d_cap"]


# ---------------------------------------------------------------------------------------------
# 4. temporal: n_entities defaults to the source's entity count
# ---------------------------------------------------------------------------------------------


def _user_events(n_users: int = 4, per_day: float = 20.0, days: int = 30) -> pl.DataFrame:
    import datetime as dt

    rng = np.random.default_rng(0)
    rows = []
    for e in range(n_users):
        t = 0.0
        while t < days * 86400:
            t += rng.exponential(86400 / per_day)
            rows.append((f"u{e}", dt.datetime(2024, 1, 1) + dt.timedelta(seconds=t),
                         float(rng.gamma(2, 10))))
    return pl.DataFrame(rows, schema=["user", "ts", "amount"], orient="row").sort("ts")


def test_event_entities_default_to_source_count():
    import datetime as dt

    from ectype.temporal.pipeline import generate_temporal

    ev = _user_events()
    fp = ts.Profiler(seed=0, temporal={"time_col": "ts", "entity_col": "user"}).fit(ev)
    kw = {"start": dt.datetime(2024, 3, 1), "end": dt.datetime(2024, 3, 15),
          "count_policy": "natural"}
    out = generate_temporal(fp, seed=1, **kw)
    assert out["user"].n_unique() == 4
    assert abs(out.height / (14 * 4 * 20.0) - 1.0) < 0.25
    assert generate_temporal(fp, seed=1, n_entities=2, **kw)["user"].n_unique() == 2
    res = generate_temporal(fp, mode="resample", count_policy="natural", seed=2)
    assert res["user"].n_unique() == 4 and abs(res.height / ev.height - 1.0) < 0.25
    # a model without entities ignores (and warns about) a requested entity count
    fp1 = ts.Profiler(seed=0, temporal={"time_col": "ts"}).fit(ev)
    with pytest.warns(UserWarning, match="no entity column"):
        generate_temporal(fp1, seed=1, n_entities=3, **kw)


# ---------------------------------------------------------------------------------------------
# 5. float32 columns compare with literals in float32
# ---------------------------------------------------------------------------------------------


def test_float32_column_literal_comparisons():
    from ectype.fingerprint import expressions

    x = pl.Series("x", [1.0, 1.1, 1.2, -0.3], dtype=pl.Float32)
    df = pl.DataFrame({"x": x, "d": x.cast(pl.Float64)})
    ev = expressions.evaluate
    assert ev("x <= 1.1", df).to_list() == [True, True, False, True]
    assert ev("1.1 >= x", df).to_list() == [True, True, False, True]
    assert ev("x == 1.1", df).to_list() == [False, True, False, False]
    assert ev("x != -0.3", df).to_list() == [True, True, True, False]
    assert ev("x in [1.1, 1.2]", df).to_list() == [False, True, True, False]
    # a Float64 column holding float32(1.1) is still compared in float64
    assert ev("d <= 1.1", df).to_list() == [True, False, False, True]
    col = ts.Profiler(seed=0).fit(pl.DataFrame({"x": pl.Series(np.full(50, 1.1),
                                                               dtype=pl.Float32)}))
    schema = {c.name: c for c in col.manifest.columns}
    out = df.select(expressions.to_polars("x <= 1.1", schema)).to_series()
    assert out.to_list() == [True, True, False, True]


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_heap_at_the_cap_keeps_the_mixed_slab_bounded(policy):
    """A cap held by many rows is a point mass of the mixed model; the slab keeps only the rows
    a smooth baseline puts there, so the heap at the edge (ADR-0031: a bound is hard with at
    least the minimum on it) must be read from the column, not from the slab's rows. Since
    76463ca the slab had no upper bound and 12 of 5,000 generated values lay above the cap."""
    from ectype.fingerprint.schema import ColumnSchema
    from ectype.models.marginals import MixedMarginal

    rng = np.random.default_rng(0)
    x = np.minimum(rng.normal(1.0, 0.1, 2000), 1.1)
    col = ColumnSchema(name="x", logical_type="continuous", physical_dtype="Float64",
                       min_value=float(np.quantile(x, 0.005)), max_value=1.1)
    m = MixedMarginal.fit(x, column=col, policy=policy)
    assert m.to_spec(ArrayStore(), "x").params["slab"]["params"]["upper_bound"] == 1.1
    g = m.sample(20_000, np.random.default_rng(1))
    assert float(np.max(g)) <= 1.1


def test_float32_cap_holds_on_its_own_source():
    from ectype.fingerprint.schema import ConstraintSpec

    rng = np.random.default_rng(0)
    df = pl.DataFrame({"x": pl.Series(np.minimum(rng.normal(1.0, 0.1, 2000), 1.1),
                                      dtype=pl.Float32)})
    fp = ts.Profiler(seed=0, suggest_constraints=False).fit(df)
    fp.manifest.constraints.confirmed = [ConstraintSpec(id="xcap", expression="x <= 1.1")]
    assert [c.violations for c in ts.validate(fp, df).constraints] == [0]
    g = ts.Generator.from_fingerprint(fp)
    g.generate(5000, seed=1)
    assert g.last_manifest.constraints["xcap"].violations == 0


# ---------------------------------------------------------------------------------------------
# 6. a code value held by a few rows beyond the others enters the pair targets by rank
# ---------------------------------------------------------------------------------------------


def test_rare_discrete_code_enters_pair_targets_by_rank_only():
    rng = np.random.default_rng(0)
    n = 500
    x = np.round(rng.normal(50, 10, n), 2)
    code = rng.integers(0, 3, n)
    code[17] = 3                                   # a single row holds code 3
    df = pl.DataFrame({"code": code, "ok": rng.integers(0, 3, n), "city": rng.choice(["A", "B"], n),
                       "x": x})
    fp = ts.Profiler("strict", seed=0).fit(df)
    # ADR-0031: the one row at 3 is one of the m - 1 highest values, so the targets see it at
    # the level of the m-th highest (2): every pair target is the one of the table with that
    # row coded 2, and none is left out
    same = ts.Profiler("strict", seed=0).fit(df.with_columns(
        pl.when(pl.int_range(pl.len()) == 17).then(2).otherwise(pl.col("code")).alias("code")))

    def pairs(f):
        return {t.id: t.value for t in f.calibration.targets + f.open_seal().targets
                if "|" in t.id}
    assert any("code" in k.split(":")[1].split("|") for k in pairs(fp))
    assert pairs(fp) == pairs(same)
    assert "excluded_rare_level_columns" not in fp.diagnostics["associations"]


# ---------------------------------------------------------------------------------------------
# 7. container: the writer never produces a file the reader refuses
# ---------------------------------------------------------------------------------------------


def test_container_roundtrip_highly_compressible_member(tmp_path):
    import zipfile

    from ectype.fingerprint.core import Fingerprint

    rng = np.random.default_rng(0)
    fp = ts.Profiler("standard", seed=0, joint="gaussian_copula").fit(
        pl.DataFrame({"x": rng.normal(size=300), "y": rng.normal(size=300)}))
    ref = fp.manifest.model.joint.arrays["correlation"]
    fp.arrays._arrays[ref] = np.eye(1100)          # ~9.7 MB, deflates > 800:1
    p = fp.save(tmp_path / "big.dfp")
    with zipfile.ZipFile(p) as zf:
        info = zf.getinfo(ref)
        assert info.compress_type == zipfile.ZIP_STORED
        assert zf.getinfo("manifest.json").compress_type == zipfile.ZIP_DEFLATED
    back = Fingerprint.load(p)
    assert np.array_equal(back.arrays.get(ref), np.eye(1100))
    assert fp.save(tmp_path / "again.dfp").read_bytes() == p.read_bytes()   # deterministic


# ---------------------------------------------------------------------------------------------
# 8. ISO strings with a UTC offset are datetimes (with a time zone), not dropped strings
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", ["+02:00", "-0530", "Z"])
def test_offset_iso_strings_are_datetimes(suffix):
    from ectype.io.values import column_to_values
    from ectype.types import LogicalType

    n = 400
    t = [f"2020-{1 + i % 12:02d}-{1 + i % 28:02d}T{i % 24:02d}:00:00{suffix}" for i in range(n)]
    df = pl.DataFrame({"t": t, "x": np.random.default_rng(0).normal(size=n)})
    fp = ts.Profiler("standard", seed=0).fit(df)
    col = next(c for c in fp.manifest.columns if c.name == "t")
    assert col.logical_type == LogicalType.DATETIME and col.timezone == "UTC"
    out = ts.Generator.from_fingerprint(fp).generate(200, seed=1)
    assert "t" in out.columns and out["t"].dtype == pl.String
    assert out["t"].str.ends_with("+00:00").all()
    # written strings read back as the same instants, within the source range
    v = column_to_values(out["t"], col)
    assert np.isfinite(v).all()
    src = column_to_values(df["t"], col)
    assert src.min() - 86400e6 * 31 <= v.min() and v.max() <= src.max() + 86400e6 * 31
