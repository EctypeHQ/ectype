"""ADR-0023: relations a wide table hides from the detectors' budgets, and a difference that
its own rounding broke."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.schema import TransformSpec
from ectype.profiling.structural import profile_structure
from ectype.profiling.structure import (
    MAX_SCAN_PAIRS,
    _keep_side,
    _orderable,
    _Planner,
    apply_inverse,
)


def _schemas(df: pl.DataFrame) -> dict:
    return {c.name: c for c in profile_structure(df, policy="standard")}


def test_rounding_of_a_difference_keeps_its_ordering():
    """A target with one decimal over a base with six: rounding to the nearest tenth would put
    a fifth of the rows below their base."""
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 50, 5000).round(6)
    delta = rng.exponential(0.03, 5000)
    df = pl.DataFrame({"mean": base, "max": (base + delta).round(1), "__delta__max": delta})
    sch = _schemas(df.select("mean", "max"))
    assert sch["max"].decimals == 1
    spec = TransformSpec(kind="difference", target="max", inputs=["mean"],
                         params={"latent": "__delta__max", "sign": 1, "strict": False})
    out = apply_inverse(df.drop("max"), [spec], sch)
    got = out["max"].to_numpy()
    assert np.all(got >= base)
    naive = np.round(base + delta, 1)
    assert np.mean(naive < base) > 0.1                       # what happened before
    # values already on the allowed side are written as before
    fine = naive >= base
    assert np.allclose(got[fine], naive[fine])
    # and the other direction (target <= base)
    spec_lo = TransformSpec(kind="difference", target="max", inputs=["mean"],
                            params={"latent": "__delta__max", "sign": -1, "strict": True})
    out = apply_inverse(df.drop("max"), [spec_lo], sch)
    assert np.all(out["max"].to_numpy() < base)


def test_keep_side_leaves_signed_and_unrounded_alone():
    col = profile_structure(pl.DataFrame({"x": np.linspace(0, 1, 50)}), policy="standard")[0]
    vals = np.array([0.5, 0.25])
    base = np.array([0.6, 0.1])
    if col.decimals is None:
        assert np.array_equal(_keep_side(vals, base, 1.0, col, False), vals)


@pytest.mark.parametrize("p", [70])
def test_orderable_picks_pairs_that_hold_on_a_wide_table(p):
    rng = np.random.default_rng(1)
    n = 2000
    d = {f"x{i:02d}": rng.normal(0, 1, n) for i in range(p)}
    d["zz_low"] = rng.gamma(2.0, 1.0, n)
    d["zz_high"] = d["zz_low"] + rng.gamma(1.0, 1.0, n)
    df = pl.DataFrame(d)
    cols = profile_structure(df, policy="standard")
    planner = _Planner(df, cols, "standard", 0)
    names = list(df.columns)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    assert len(pairs) > MAX_SCAN_PAIRS
    assert ("zz_low", "zz_high") not in pairs[:MAX_SCAN_PAIRS]       # column order misses it
    kept = _orderable(planner, pairs)
    assert ("zz_low", "zz_high") in kept
    assert len(kept) < len(pairs) // 10


# --------------------------------------------------------------------------- entity groups


def _tracts(n: int = 12_000, seed: int = 0) -> pl.DataFrame:
    """Loans in census tracts: every tract has one population count and one population share
    (a measured number) on all its rows; a lender name that is personal data rides along."""
    rng = np.random.default_rng(seed)
    k = 500                     # more tracts than the chain copula models as atoms
    share = np.round(rng.uniform(1, 95, k), 2)
    pop = rng.integers(800, 9000, k)
    tract = rng.permutation(np.arange(n) % k)        # about 24 rows per tract
    return pl.DataFrame({
        "tract": [f"T{t:04d}" for t in tract],
        "tract_population": pop[tract],
        "tract_share": share[tract],
        "income": np.round(np.exp(rng.normal(4 + share[tract] / 100, 0.5)), 1),
    })


def test_measured_attribute_joins_the_group_of_a_feature_key():
    from ectype.profiling.entity import plan_entities

    df = _tracts()
    cols = profile_structure(df, policy="standard")
    plan = plan_entities(df, cols, "standard")
    groups = {t.key: {a.column for a in t.attributes} for t in plan.tables}
    assert "tract_share" in groups.get("tract", set())
    assert "tract_population" in groups.get("tract", set())
    # no value of fewer than min_category_support rows is stored
    t = next(t for t in plan.tables if t.key == "tract")
    a = next(a for a in t.attributes if a.column == "tract_share")
    counts = df.group_by("tract", "tract_share").len()
    stored = {(k, v) for k, v, s in zip(t.keys, a.values, a.state) if s == 1}
    for key, val in stored:
        row = counts.filter((pl.col("tract") == key)
                            & (pl.col("tract_share") == float(val)))
        assert row.height == 1 and row["len"][0] >= 10


def test_measured_attribute_needs_a_key_that_is_not_personal():
    from ectype.profiling.entity import _Detector
    from ectype.types import Role

    df = _tracts()
    cols = [c.model_copy(update={"role": Role.PSEUDONYM}) if c.name == "tract" else c
            for c in profile_structure(df, policy="standard")]
    from ectype.fingerprint.disclosure import resolve_policy
    det = _Detector(df, cols, resolve_policy("standard"), set(), 0)
    why = det.edge("tract", "tract_share")
    assert isinstance(why, str) and "personal" in why
    assert not isinstance(det.edge("tract", "tract_population"), str)   # a label still may


def test_a_coordinate_is_not_a_measured_attribute():
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.profiling.entity import _Detector

    df = _tracts().with_columns(pl.col("tract_share").alias("latitude"))
    cols = profile_structure(df, policy="standard")
    det = _Detector(df, cols, resolve_policy("standard"), set(), 0, {"latitude"})
    assert det.can_be_attribute("latitude") is not None
    assert det.can_be_attribute("tract_share") is None


def test_measured_attribute_is_consistent_in_generated_rows(tmp_path):
    """Recovery: every generated row of a tract carries that tract's share, so (tract, share)
    combinations are the source's; before ADR-0023 most were new."""
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler

    df = _tracts(12_000, 1)
    fp = Profiler(seed=0).fit(df)
    syn = Generator(fp).generate(4000, seed=1)
    real = set(zip(df["tract"].to_list(), df["tract_share"].to_list()))
    seen = [(t, s) in real for t, s in zip(syn["tract"].to_list(), syn["tract_share"].to_list())
            if t is not None and s is not None]
    assert np.mean(seen) > 0.97
    # workers give the same rows as one process
    from ectype.generation.parallel import generate_parallel
    seq, par = tmp_path / "seq.parquet", tmp_path / "par.parquet"
    Generator(fp).generate_to(seq, 4000, 1, chunk_size=1000)
    generate_parallel(fp, 4000, 1, chunk_size=1000, workers=2, path=par)
    assert pl.read_parquet(par).equals(pl.read_parquet(seq))


def test_anchor_may_have_up_to_the_chain_s_atom_count():
    """An anchor of 100 values (a ZIP code beside an address): the key follows it, so the
    other columns that depend on the ZIP stay consistent with it."""
    from ectype.models.chain import MAX_ATOMS
    from ectype.profiling.entity import CHAIN_ANCHOR_LEVELS, plan_entities

    assert CHAIN_ANCHOR_LEVELS == MAX_ATOMS
    rng = np.random.default_rng(4)
    n_addr, n = 1500, 20_000
    zip_of = rng.integers(0, 100, n_addr)
    addr = rng.integers(0, n_addr, n)
    df = pl.DataFrame({"address": [f"A{a:05d}" for a in addr],
                       "zip": [f"Z{z:03d}" for z in zip_of[addr]],
                       "score": rng.normal(0, 1, n)})
    cols = profile_structure(df, policy="standard")
    plan = plan_entities(df, cols, "standard", anchor_levels=CHAIN_ANCHOR_LEVELS)
    t = next(t for t in plan.tables if t.key == "address")
    assert t.anchor is not None and t.anchor.column == "zip"
    # the parametric models keep the earlier limit of 64: the ZIP is then looked up
    plan = plan_entities(df, cols, "standard")
    t = next(t for t in plan.tables if t.key == "address")
    assert t.anchor is None and "zip" in {a.column for a in t.attributes}


def test_zip_and_city_stay_consistent_when_the_key_follows_the_zip():
    """Recovery: an address determines its ZIP code, a ZIP code mostly its city, and the city
    is modelled. Before ADR-0023 the ZIP was read from the generated address after the city
    was drawn for another ZIP; now the address follows the generated ZIP."""
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler

    rng = np.random.default_rng(6)
    n_addr, n = 1500, 20_000
    zip_of = rng.integers(0, 90, n_addr)
    city_of_zip = rng.integers(0, 30, 90)
    alt_of_zip = rng.integers(0, 30, 90)
    addr = rng.integers(0, n_addr, n)
    z = zip_of[addr]
    # a ZIP code has a main city name and another one on a third of its rows: not a function
    # (no entity group zip -> city), but only two cities per ZIP
    city = np.where(rng.random(n) < 0.65, city_of_zip[z], alt_of_zip[z])
    df = pl.DataFrame({"address": [f"A{a:05d}" for a in addr],
                       "zip": [f"Z{v:03d}" for v in z],
                       "city": [f"C{c:02d}" for c in city],
                       "score": rng.normal(0, 1, n)})
    fp = Profiler(seed=0).fit(df)
    syn = Generator(fp).generate(10_000, seed=1)
    pairs = set(zip(df["zip"].to_list(), df["city"].to_list()))
    seen = np.mean([(a, b) in pairs for a, b in zip(syn["zip"].to_list(),
                                                     syn["city"].to_list())])
    assert seen > 0.9


# --------------------------------------------------------------------------- replicate weights


def _replicates(n: int = 6000, k: int = 16, seed: int = 0) -> pl.DataFrame:
    """A base weight and k replicate weights made by successive difference replication: each
    replicate is the base times one of three factors (1 - 2^-1/2, 1, 1 + 2^-1/2) set by the
    row's position in two rows of a Hadamard-like design, then perturbed by a raking factor
    of about 1%."""
    rng = np.random.default_rng(seed)
    base = np.round(np.exp(rng.normal(6.0, 0.8, n)))
    a = rng.integers(0, 2, (n, k)) * 2 - 1
    b = np.roll(a, 1, axis=1)
    f = 1.0 + (a - b) * 2 ** -1.5
    rake = rng.normal(1.0, 0.01, (n, k))
    cols = {"wt": base, "age": rng.integers(18, 90, n)}
    for j in range(k):
        cols[f"wt{j + 1}"] = np.round(base * f[:, j] * rake[:, j])
    return pl.DataFrame(cols)


def test_plan_ratios_finds_the_family():
    from ectype.profiling.ratios import plan_ratios

    df = _replicates()
    specs, diag = plan_ratios(df, profile_structure(df, policy="standard"), "standard")
    assert {s.total for s in specs} == {"wt"}
    assert sorted(s.parts[0] for s in specs) == sorted(f"wt{j + 1}" for j in range(16))
    assert all(s.mode == "ratio" and s.latents == [f"__ratio__{s.parts[0]}"] for s in specs)
    assert diag["applied"][0]["base"] == "wt"


def test_plan_ratios_leaves_unrelated_columns_alone():
    from ectype.profiling.ratios import plan_ratios

    rng = np.random.default_rng(2)
    n = 4000
    df = pl.DataFrame({f"x{i}": np.round(np.exp(rng.normal(3, 1, n)), 2) for i in range(8)})
    specs, _ = plan_ratios(df, profile_structure(df, policy="standard"), "standard")
    assert specs == []


def test_ratio_round_trip_and_check():
    from ectype.fingerprint.schema import SumSpec
    from ectype.profiling.sums import apply_sums, check_sums, share_schemas, sums_forward

    df = _replicates(500, 4)
    sch = _schemas(df)
    specs = [SumSpec(total="wt", parts=[f"wt{j}"], mode="ratio", latents=[f"__ratio__wt{j}"],
                     rounding="independent") for j in range(1, 5)]
    assert check_sums(specs, sch) == []
    fwd, unknown = sums_forward(df, specs, sch)
    back = apply_sums(fwd.drop([f"wt{j}" for j in range(1, 5)]), specs,
                      {**sch, **share_schemas(specs)})
    for j in range(1, 5):
        assert back[f"wt{j}"].to_list() == df[f"wt{j}"].to_list()
    bad = [SumSpec(total="wt", parts=["wt1", "wt2"], mode="ratio", latents=["__ratio__wt1"])]
    assert check_sums(bad, sch)


def test_ratio_stores_nothing_but_names():
    """The spec names two columns; the hidden ratio is a column like any other, fitted under
    the policy: its stored quantiles each have the policy's minimum of rows beyond them."""
    from ectype.profiler import Profiler

    df = _replicates(3000, 8, seed=3)
    for policy in ("strict", "standard", "research"):
        fp = Profiler(policy, seed=0).fit(df)
        specs = [s for s in fp.manifest.model.sums if s.mode == "ratio"]
        assert len(specs) == 8
        for s in specs:
            dumped = s.model_dump()
            assert set(dumped) >= {"total", "parts", "latents"}
            assert all(not isinstance(v, float) or v == 0.0
                       for k, v in dumped.items() if k not in ("constant",))
            assert s.latents[0] in fp.manifest.model.marginals


def test_replicate_rays_are_recovered():
    """Recovery: the share of generated replicate values within 3% of one of the three design
    factors times the base, as in the source (all of them); before ADR-0023 most fell between
    the rays. Workers give the same rows as one process."""
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler

    df = _replicates(6000, 8, seed=5)
    fp = Profiler(seed=0).fit(df)
    syn = Generator(fp).generate(6000, seed=1)
    factors = np.array([1 - 2 ** -0.5, 1.0, 1 + 2 ** -0.5])

    def on_ray(d: pl.DataFrame) -> float:
        b = d["wt"].to_numpy().astype(float)
        hits = []
        for j in range(1, 9):
            r = d[f"wt{j}"].to_numpy().astype(float) / b
            hits.append(np.min(np.abs(r[:, None] / factors[None, :] - 1), axis=1) < 0.03)
        return float(np.mean(hits))

    assert on_ray(df) > 0.97
    assert on_ray(syn) > 0.9


def test_ratio_generation_is_the_same_with_workers(tmp_path):
    from ectype.generation.generator import Generator
    from ectype.generation.parallel import generate_parallel
    from ectype.profiler import Profiler

    fp = Profiler(seed=0).fit(_replicates(3000, 8, seed=7))
    seq, par = tmp_path / "seq.parquet", tmp_path / "par.parquet"
    Generator(fp).generate_to(seq, 3000, 2, chunk_size=700)
    generate_parallel(fp, 3000, 2, chunk_size=700, workers=2, path=par)
    assert pl.read_parquet(par).equals(pl.read_parquet(seq))


def test_a_few_related_amounts_are_not_a_replicate_family():
    """Six monthly bills that each are close to the last are related amounts, not a
    replication design: fewer than MIN_FAMILY members, so they stay modelled as they are."""
    from ectype.profiling.ratios import MIN_FAMILY, plan_ratios

    rng = np.random.default_rng(9)
    n = 4000
    bill = np.round(np.exp(rng.normal(8, 1, n)))
    cols = {"bill1": bill}
    for m in range(2, 7):
        bill = np.round(bill * rng.normal(1.0, 0.05, n))
        cols[f"bill{m}"] = bill
    df = pl.DataFrame(cols)
    assert len(cols) - 1 < MIN_FAMILY
    specs, _ = plan_ratios(df, profile_structure(df, policy="standard"), "standard")
    assert specs == []


def test_the_base_is_the_column_the_others_vary_least_around():
    """Replicates are near-copies of each other, so any of them could look like a base; the
    base weight is the one whose ratios to the others spread least. Two families (household
    and person weights) and the base columns last in the table."""
    from ectype.profiling.ratios import plan_ratios

    hh = _replicates(5000, 12, seed=11)
    rng = np.random.default_rng(12)
    persons = rng.integers(1, 5, hh.height)
    df = pl.DataFrame({
        **{f"p{j}": (hh[f"wt{j}"] * persons).to_numpy() for j in range(1, 13)},
        **{f"h{j}": hh[f"wt{j}"].to_numpy() for j in range(1, 13)},
        "pwt": (hh["wt"] * persons).to_numpy(), "hwt": hh["wt"].to_numpy(),
    })
    specs, diag = plan_ratios(df, profile_structure(df, policy="standard"), "standard")
    base_of = {s.parts[0]: s.total for s in specs}
    assert all(base_of[f"p{j}"] == "pwt" for j in range(1, 13))
    assert all(base_of[f"h{j}"] == "hwt" for j in range(1, 13))


def test_the_planner_has_no_copy_guard_of_its_own():
    """ADR-0021's near-copies own copies: a near-copy may take a column an identity computes
    as its base (the cost reports: total assets stays equal to the computed total of
    liabilities and fund balances on 97% of the generated rows), so the structure planner
    no longer refuses a transform because another column copies its target."""
    import ectype.profiling.structure as S

    assert not hasattr(S, "COPY_SHARE")
    assert not hasattr(S._Planner, "copied_by")


def test_an_ordering_that_holds_by_size_is_not_a_difference():
    """Counts of a county: children aged 5 to 13 are fewer than people aged 16 and over in
    every county, because the second group is larger, not because one is the other plus a
    little. Modeling `adults = children + gap` would put the adults in the gap and lose their
    tie to the 18-and-over count; the ordering is enforced on the adults' own model."""
    from ectype.profiling.constraints import suggest_constraints
    from ectype.profiling.structure import plan_structure

    rng = np.random.default_rng(14)
    n = 3000
    pop = np.round(np.exp(rng.normal(9, 1.2, n)))
    kids = np.round(pop * rng.uniform(0.10, 0.14, n))
    adult16 = np.round(pop * rng.uniform(0.76, 0.80, n))
    adult18 = np.round(adult16 * rng.uniform(0.96, 0.98, n))
    df = pl.DataFrame({"kids_5_13": kids, "adults_16": adult16, "adults_18": adult18})
    cols = profile_structure(df, policy="standard")
    plan = plan_structure(df, cols, "standard", [],
                          suggest_constraints(df, cols, "standard", limit=None))
    pairs = {(t.inputs[0], t.target) for t in plan.transforms if t.kind == "difference"}
    assert ("kids_5_13", "adults_16") not in pairs
    assert ("adults_18", "adults_16") in pairs        # 16+ is 18+ plus a little: applied


def test_a_coarse_anchor_is_preferred_to_a_fine_one():
    """A monitoring site has a state (40 values) and a metropolitan area (150 values). The
    joint model holds the state better given where the row is, so the state stays the anchor,
    as before ADR-0023 (the finer area cost the EPA table 0.03 of classifier AUC); a column of
    more than 64 values anchors a group only when no coarser one can."""
    from ectype.profiling.entity import CHAIN_ANCHOR_LEVELS, plan_entities

    rng = np.random.default_rng(15)
    k, n = 400, 20_000
    state = rng.integers(0, 40, k)
    cbsa = rng.integers(0, 150, k)
    site = rng.integers(0, k, n)
    df = pl.DataFrame({
        "site": [f"S{s:04d}" for s in site],
        "state": [f"ST{v:02d}" for v in state[site]],
        "cbsa": [f"C{c:03d}" for c in cbsa[site]],
        "value": rng.normal(0, 1, n)})
    plan = plan_entities(df, profile_structure(df, policy="standard"), "standard",
                         anchor_levels=CHAIN_ANCHOR_LEVELS)
    t = next(t for t in plan.tables if t.key == "site")
    assert t.anchor is not None and t.anchor.column == "state"


def test_validate_does_not_count_a_ratio_as_a_broken_sum():
    import ectype
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler

    df = _replicates(3000, 8, seed=16)
    fp = Profiler(seed=0).fit(df)
    assert any(s.mode == "ratio" for s in fp.manifest.model.sums)
    rep = ectype.validate(fp, Generator(fp).generate(2000, seed=1))
    assert all(c.passed for c in rep.structural if c.name == "sums")


def test_scenarios_and_inspect_know_a_ratio_column():
    from ectype.errors import ScenarioError
    from ectype.profiler import Profiler
    from ectype.scenarios import mutate

    fp = Profiler(seed=0).fit(_replicates(3000, 8, seed=17))
    with pytest.raises(ScenarioError, match="ratio"):
        mutate(fp, column="wt3", shift=10)


# --------------------------------------------------------------------------- scenarios (ADR-0025)


def test_merge_keeps_a_replicate_family_every_input_has():
    """Two populations with the same replication design: the merged fingerprint keeps the
    ratio family, and its generated replicates stay on the design's rays."""
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler
    from ectype.scenarios import merge

    a = Profiler(seed=0).fit(_replicates(3000, 8, seed=21))
    b = Profiler(seed=0).fit(_replicates(3000, 8, seed=22).with_columns(
        pl.col("age") + 5))
    m = merge([a, b], [0.5, 0.5], seed=0)
    ratios = [s for s in m.manifest.model.sums if s.mode == "ratio"]
    assert len(ratios) == 8 and all(s.latents for s in ratios)
    syn = Generator(m).generate(3000, seed=3)
    factors = np.array([1 - 2 ** -0.5, 1.0, 1 + 2 ** -0.5])
    b0 = syn["wt"].to_numpy().astype(float)
    r = syn["wt3"].to_numpy().astype(float) / b0
    on = np.min(np.abs(r[:, None] / factors[None, :] - 1), axis=1) < 0.03
    assert on.mean() > 0.9


def test_merge_refuses_a_replicate_family_one_input_lacks():
    from ectype.errors import ScenarioError
    from ectype.profiler import Profiler
    from ectype.scenarios import merge

    df = _replicates(3000, 8, seed=23)
    a = Profiler(seed=0).fit(df)
    b = Profiler(seed=0, effort="fast").fit(df)          # no ratio families without the chain
    assert any(s.mode == "ratio" for s in a.manifest.model.sums)
    assert not any(s.mode == "ratio" for s in b.manifest.model.sums)
    with pytest.raises(ScenarioError, match="ratio"):
        merge([a, b], [0.5, 0.5], seed=0)


def test_merge_keeps_a_measured_attribute_and_refuses_a_clash():
    """A measured entity attribute merges like a label: the union of the tables, refused
    when two inputs give one key two values."""
    from ectype.errors import ScenarioError
    from ectype.profiler import Profiler
    from ectype.scenarios import merge

    df = _tracts(12_000, 1)
    a = Profiler(seed=0).fit(df)
    b = Profiler(seed=0).fit(df.with_columns((pl.col("income") * 1.1).round(1)))
    m = merge([a, b], [0.5, 0.5], seed=0)
    groups = {g.key: [x.column for x in g.attributes] for g in m.manifest.model.entities}
    assert "tract_share" in groups.get("tract", [])
    moved = df.with_columns(pl.col("tract_share") + 1.0)
    c = Profiler(seed=0).fit(moved)
    with pytest.raises(ScenarioError, match="tract_share"):
        merge([a, c], [0.5, 0.5], seed=0)


def test_a_declared_group_gets_no_wide_anchor():
    """A declared group keeps its attributes in the role declared: of a coarse (40 values)
    and a fine (150 values) declared attribute, the coarse one is the anchor, as in 0.1.0
    (at most 64 values); the fine one never is, also when it is declared alone with a
    finer one. Detected groups keep the wider anchor of ADR-0023."""
    from ectype.profiling.entity import CHAIN_ANCHOR_LEVELS, plan_entities

    rng = np.random.default_rng(31)
    k, n = 600, 20_000
    coarse = rng.integers(0, 40, k)
    fine = rng.integers(0, 150, k)
    finer = rng.integers(0, 400, k)
    key = rng.integers(0, k, n)
    df = pl.DataFrame({"depot": [f"D{x:04d}" for x in key],
                       "region": [f"R{v:02d}" for v in coarse[key]],
                       "yard": [f"Y{v:03d}" for v in fine[key]],
                       "dock": [f"K{v:03d}" for v in finer[key]],
                       "value": rng.normal(0, 1, n)})
    cols = profile_structure(df, policy="standard")

    def plan(declared):
        p = plan_entities(df, cols, "standard", mode="confirmed", declared=declared,
                          anchor_levels=CHAIN_ANCHOR_LEVELS)
        return next(t for t in p.tables if t.key == "depot")

    t = plan({"depot": ["region", "yard"]})
    assert t.anchor is not None and t.anchor.column == "region"
    assert [a.column for a in t.attributes] == ["yard"]
    t = plan({"depot": ["yard", "dock"]})
    assert t.anchor is None and [a.column for a in t.attributes] == ["yard", "dock"]
    auto = plan_entities(df.drop("region"), profile_structure(df.drop("region"),
                         policy="standard"), "standard", anchor_levels=CHAIN_ANCHOR_LEVELS)
    t = next(t for t in auto.tables if t.key == "depot")
    assert t.anchor is not None and t.anchor.column == "yard"
