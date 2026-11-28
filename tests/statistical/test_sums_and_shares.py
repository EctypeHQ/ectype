"""Totals and their parts hold by construction, with realistic parts (ADR-0014).

A fabricated table of care facilities: a size (``beds``), a resident count that scales with it,
and around the resident count

* three partitions with different numbers of parts, whose mix depends on the facility type:
  sex (2 parts), payer (5 parts, two of them zero in most facilities) and age (4 parts);
* a nested total: the residents under 65 are split into two younger bands;
* three percentages of room types that add up to 100 as published percentages do, each
  rounded to one decimal (99.9 and 100.1 are common);
* a few dirty rows in which a part is off;
* columns that are only related to the size (``staff``, ``rate``), and three staffing columns
  where one is an *estimate* of the sum of the other two: correlated, never a sum.

Modeled as separate columns the parts do not add up on most rows; with the sums detected, every
adopted sum holds on every synthetic row, the parts are whole numbers, and their marginals and
rank correlations stay as close to the source as before or closer.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import stats

from ectype.fingerprint.core import Fingerprint
from ectype.generation.generator import Generator
from ectype.generation.parallel import generate_parallel
from ectype.profiler import Profiler
from ectype.profiling.sums import computed_columns, scaled_columns, sum_hold, sum_text
from ectype.validation.validator import validate

N, N_HOLDOUT = 12_000, 3_000
JOINTS = ("gaussian_copula", "chain_copula")
KINDS = ("nursing", "rehab", "assisted")
SEX = ("female", "male")
PAYER = ("medicaid", "medicare", "private_pay", "veterans", "other_payer")
AGE = ("under_65", "age_65_74", "age_75_84", "age_85_plus")
YOUNG = ("under_45", "age_45_64")
ROOMS = ("pct_private", "pct_shared", "pct_ward")
COUNTS = ("residents", *SEX, *PAYER, *AGE, *YOUNG)
#: total (or constant) -> parts of every sum the table holds
SUMS = {"residents": [set(SEX), set(PAYER), set(AGE)], "under_65": [set(YOUNG)],
        100.0: [set(ROOMS)]}
PAYER_MIX = {"nursing": [0.62, 0.14, 0.20, 0.03, 0.01], "rehab": [0.20, 0.60, 0.15, 0.04, 0.01],
             "assisted": [0.10, 0.05, 0.80, 0.00, 0.05]}
FEMALE = {"nursing": 0.68, "rehab": 0.55, "assisted": 0.74}
AGE_MIX = {"nursing": [0.12, 0.18, 0.32, 0.38], "rehab": [0.30, 0.28, 0.27, 0.15],
           "assisted": [0.05, 0.15, 0.35, 0.45]}


def _multinomial(r: np.random.Generator, total: np.ndarray, probs: np.ndarray) -> np.ndarray:
    return np.array([r.multinomial(t, p) for t, p in zip(total, probs)])


def facilities(seed: int = 0, n: int = N + N_HOLDOUT, dirty: bool = True) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    kind = r.choice(KINDS, n, p=[0.6, 0.25, 0.15])
    beds = np.clip(np.rint(r.lognormal(4.5, 0.6, n)), 8, 900).astype(np.int64)
    residents = r.binomial(beds, r.beta(12, 2, n))
    female = r.binomial(residents, r.beta(*np.array([[40 * FEMALE[k], 40 * (1 - FEMALE[k])]
                                                     for k in kind]).T))
    male = residents - female
    # every facility has its own mix around the mix of its type
    payer_p = np.array([r.dirichlet(25 * np.array(PAYER_MIX[k]) + 1e-3) for k in kind])
    payer = _multinomial(r, residents, payer_p)
    age_p = np.array([r.dirichlet(30 * np.array(AGE_MIX[k])) for k in kind])
    age = _multinomial(r, residents, age_p)
    young = r.binomial(age[:, 0], r.beta(2, 5, n))
    rooms = np.round(100 * r.dirichlet([3.0, 5.0, 0.6], n), 1)
    staff_day = np.rint(beds * r.lognormal(-0.9, 0.25, n)).astype(np.int64)
    staff_night = np.rint(beds * r.lognormal(-1.8, 0.3, n)).astype(np.int64)
    data = {
        "kind": kind, "beds": beds, "residents": residents, "female": female, "male": male,
        **{name: payer[:, j] for j, name in enumerate(PAYER)},
        **{name: age[:, j] for j, name in enumerate(AGE)},
        "under_45": young, "age_45_64": age[:, 0] - young,
        **{name: rooms[:, j] for j, name in enumerate(ROOMS)},
        "staff_day": staff_day, "staff_night": staff_night,
        # an estimate of the two, never their sum: off by a few percent on almost every row
        "staff_estimate": np.rint((staff_day + staff_night) * r.normal(1.0, 0.04, n)
                                  ).astype(np.int64),
        "rate": np.round(r.lognormal(5.6, 0.25, n) * np.where(kind == "rehab", 1.4, 1.0), 2),
        "year": r.integers(2015, 2025, n),
    }
    if dirty:
        rows = r.choice(n, size=round(0.002 * n), replace=False)
        data["male"] = data["male"].copy()
        data["male"][rows] += r.integers(1, 4, rows.size)
        rows = r.choice(n, size=round(0.001 * n), replace=False)
        data["medicare"] = data["medicare"].copy()
        data["medicare"][rows] += 2
    return pl.DataFrame(data)


def _ks(a: pl.Series, b: pl.Series) -> float:
    return float(stats.ks_2samp(a.drop_nulls().to_numpy(), b.drop_nulls().to_numpy()).statistic)


def _spearman(df: pl.DataFrame, cols: tuple[str, ...]) -> np.ndarray:
    m = np.asarray(stats.spearmanr(df.select(cols).to_numpy()).statistic)
    return m[np.triu_indices(len(cols), 1)]


def _holding(df: pl.DataFrame) -> dict[str, float]:
    """Share of the rows on which each sum of the table holds, computed from first principles."""
    rooms = sum(df[c] for c in ROOMS)
    return {
        "sex": float((df["residents"] == df["female"] + df["male"]).mean()),
        "payer": float((df["residents"] == sum(df[c] for c in PAYER)).mean()),
        "age": float((df["residents"] == sum(df[c] for c in AGE)).mean()),
        "young": float((df["under_65"] == df["under_45"] + df["age_45_64"]).mean()),
        "rooms": float(((rooms - 100).abs() <= 0.15 + 1e-9).mean()),
    }


@pytest.fixture(scope="module")
def table() -> tuple[pl.DataFrame, pl.DataFrame]:
    full = facilities()
    return full.head(N), full.tail(N_HOLDOUT)


@pytest.fixture(scope="module", params=JOINTS)
def joint_kind(request) -> str:
    """The joint model of a run: every fixture below is fitted with the same one."""
    return str(request.param)


@pytest.fixture(scope="module")
def fitted(joint_kind, table) -> tuple[str, Fingerprint, pl.DataFrame]:
    fp = Profiler(seed=0, joint=joint_kind).fit(table[0])
    return joint_kind, fp, Generator(fp).generate(N, seed=1)


@pytest.fixture(scope="module")
def separate(joint_kind, table) -> tuple[str, pl.DataFrame]:
    """The same table with every column modeled separately (``structure="off"``)."""
    fp = Profiler(seed=0, joint=joint_kind, structure="off").fit(table[0])
    return joint_kind, Generator(fp).generate(N, seed=1)


@pytest.fixture(scope="module")
def before(joint_kind, table) -> tuple[str, Fingerprint, pl.DataFrame]:
    """What ``structure="auto"`` did before sums were detected: everything else it does (the
    orderings between the count columns become difference transforms), and no sum."""
    import ectype.profiling.constraints as constraints
    import ectype.profiling.sums as sums

    patch = pytest.MonkeyPatch()
    original = sums.plan_sums
    patch.setattr(sums, "plan_sums", lambda *a, **k: original(*a, **{**k, "mode": "off"}))
    # ... and the suggestions as they were then: the identities beyond the candidate budget,
    # which ADR-0023 looks at, were not reached (they would stand in for the sums here)
    patch.setattr(constraints, "_beyond_budget", lambda *a, **k: ([], 0, 0))
    import ectype.profiling.structure as structure
    patch.setattr(structure, "MAX_GAP_SHARE", float("inf"))     # ADR-0023's planner guard
    suggest = constraints.suggest_constraints
    patch.setattr(constraints, "suggest_constraints",
                  lambda *a, **k: suggest(*a, **{**k, "limit": constraints.MAX_SUGGESTIONS}))
    try:
        fp = Profiler(seed=0, joint=joint_kind).fit(table[0])
    finally:
        patch.undo()
    assert fp.manifest.model.sums == [] and fp.manifest.model.transforms
    return joint_kind, fp, Generator(fp).generate(N, seed=1)


#: per joint model: the largest error of a rank correlation between two parts
RANK_GAP = {"gaussian_copula": 0.15, "chain_copula": 0.08}
ZERO_GAP = 0.04       # the largest gap in the share of zeros of an often-zero part


# ---------------------------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------------------------


def test_the_sums_are_found_and_the_estimate_is_not(fitted):
    joint, fp, _ = fitted
    sums = fp.manifest.model.sums
    found: dict[object, list[set[str]]] = {}
    for s in sums:
        found.setdefault(s.total if s.total is not None else s.constant, []).append(set(s.parts))
    assert set(found) == set(SUMS), [sum_text(s) for s in sums]
    for key, groups in SUMS.items():
        assert sorted(map(sorted, found[key])) == sorted(map(sorted, groups)), key
    used = {c for s in sums for c in [s.total, *s.parts]}
    assert not used & {"staff_day", "staff_night", "staff_estimate", "beds", "rate", "year"}
    assert all(s.source == "detected" for s in sums)
    # the parts are small counts: with the chain copula their shares are modeled in their
    # place; the Gaussian copula keeps the parts and scales them. Percentages with one decimal
    # are mostly distinct values: scaled either way.
    counts = {s.mode for s in sums if s.total is not None}
    assert counts == ({"split"} if joint == "chain_copula" else {"scale"}), (joint, counts)
    rooms = next(s for s in sums if s.constant == 100.0)
    assert rooms.mode == "scale"
    assert rooms.rounding == "independent" and rooms.tolerance == pytest.approx(0.15)
    assert all(s.rounding == "exact" and s.decimals == 0 for s in sums if s.total is not None)
    diag = fp.manifest.diagnostics["sums"]
    assert len(diag["applied"]) == len(sums) == 5 and not diag["not_enforced"]
    # the dirty rows are counted, not reproduced
    sex = next(r for r in diag["applied"] if "female" in r["sum"])
    assert 0 < sex["violation_rate"] <= 0.005


def test_the_estimate_keeps_its_own_model(fitted):
    _, fp, syn = fitted
    model = fp.manifest.model
    staff = {"staff_day", "staff_night", "staff_estimate"}
    assert not staff & {*computed_columns(model.sums), *scaled_columns(model.sums)}
    assert not any(t.target in staff for t in model.transforms if t.kind == "identity")
    assert not any("staff" in r["sum"] for r in fp.manifest.diagnostics["sums"]["not_enforced"])
    off = float((syn["staff_estimate"] != syn["staff_day"] + syn["staff_night"]).mean())
    assert off > 0.5                              # as in the source, where it is ~0.9


# ---------------------------------------------------------------------------------------------
# the sums hold, and the parts are realistic
# ---------------------------------------------------------------------------------------------


def test_every_adopted_sum_holds_on_every_synthetic_row(fitted, table):
    joint, fp, syn = fitted
    train, holdout = table
    schemas = {c.name: c for c in fp.manifest.columns}
    for s in fp.manifest.model.sums:
        rows, ok = sum_hold(syn, s, schemas)
        # (a row in which the total and every part are zero is not counted)
        assert rows == ok and rows >= 0.9 * syn.height, (joint, sum_text(s), rows, ok)
    assert all(v == 1.0 for v in _holding(syn).values()), (joint, _holding(syn))
    # the source itself has the dirty rows
    source = _holding(train)
    assert 0.99 < source["sex"] < 1.0 and 0.99 < source["payer"] < 1.0
    report = validate(fp, syn, holdout=holdout)
    check = next(c for c in report.structural if c.name == "sums")
    assert check.passed and check.details["rate"] == 1.0 and check.details["n_sums"] == 5
    assert 0.995 < check.details["holdout_rate"] < 1.0


def test_modeled_separately_the_parts_do_not_add_up(separate, before):
    joint, off = separate
    got = _holding(off)
    assert max(got[k] for k in ("sex", "payer", "age")) < 0.2, (joint, got)
    assert got["rooms"] < 0.5, (joint, got)
    _, _, was = before
    got = _holding(was)
    assert max(got[k] for k in ("sex", "payer", "age", "rooms")) < 0.2, (joint, got)


def test_parts_are_non_negative_whole_numbers_like_the_source(fitted, table):
    joint, _, syn = fitted
    train, _ = table
    assert syn.schema == train.schema
    for col in COUNTS:
        assert syn[col].dtype == pl.Int64 and syn[col].min() >= 0, (joint, col)
        assert syn[col].null_count() == 0
    for col in ROOMS:
        values = syn[col].to_numpy()
        assert values.min() >= 0 and values.max() <= 100
        assert np.allclose(values * 10, np.rint(values * 10))        # one decimal, as published
    rooms = sum(syn[c] for c in ROOMS).to_numpy()
    assert 0.05 < np.mean(np.abs(rooms - 100) > 0.05) < 0.6, joint   # 99.9 and 100.1 are there


def test_marginals_of_parts_and_totals(fitted, before, table):
    joint, _, syn = fitted
    _, _, was = before
    train, _ = table
    cols = (*COUNTS, *ROOMS)
    ks = {c: _ks(train[c], syn[c]) for c in cols}
    ks_before = {c: _ks(train[c], was[c]) for c in cols}
    assert max(ks.values()) < 0.09, (joint, {c: round(v, 3) for c, v in ks.items() if v > 0.05})
    assert np.mean(list(ks.values())) < 0.03, (joint, np.mean(list(ks.values())))
    # against what auto mode did before: the worst column is better, the average about as good
    assert max(ks.values()) < max(ks_before.values()), (joint, max(ks_before.values()))
    assert np.mean(list(ks.values())) < np.mean(list(ks_before.values())) + 0.01
    for col in ("veterans", "other_payer", "under_45"):              # often zero
        zero = float((train[col] == 0).mean())
        assert zero > 0.2
        assert abs(float((syn[col] == 0).mean()) - zero) < ZERO_GAP, (joint, col)
    size = float(train["residents"].mean())
    for col in COUNTS:
        ratio = float(syn[col].mean()) / float(train[col].mean())
        wide = float(train[col].mean()) < 0.05 * size                # a rare part
        assert (0.7 if wide else 0.9) < ratio < (1.3 if wide else 1.1), (joint, col, ratio)


def test_rank_correlations_between_parts(fitted, before, table):
    joint, _, syn = fitted
    _, _, was = before
    train, _ = table
    for group in (PAYER, AGE, (*SEX, *YOUNG), ROOMS):
        err = np.abs(_spearman(syn, group) - _spearman(train, group))
        assert err.max() < RANK_GAP[joint], (joint, group, err.round(3))
    counts = (*PAYER, *AGE, *SEX, *YOUNG)
    real = _spearman(train, counts)
    err = np.abs(_spearman(syn, counts) - real)
    err_before = np.abs(_spearman(was, counts) - real)
    assert err.mean() < err_before.mean() and err.max() < err_before.max(), \
        (joint, err.mean(), err_before.mean(), err.max(), err_before.max())
    assert err.mean() < 0.04, (joint, err.mean())


def test_the_composition_depends_on_the_facility_type(fitted, separate, table):
    joint, _, syn = fitted
    _, off = separate
    train, _ = table

    def mix(df: pl.DataFrame) -> pl.DataFrame:
        return df.group_by("kind").agg(
            (pl.col("medicare").sum() / pl.col("residents").sum()).alias("medicare"),
            (pl.col("private_pay").sum() / pl.col("residents").sum()).alias("private_pay"),
            (pl.col("female").sum() / pl.col("residents").sum()).alias("female"),
            (pl.col("age_85_plus").sum() / pl.col("residents").sum()).alias("age_85_plus"),
        ).sort("kind")

    real, got, apart = mix(train), mix(syn), mix(off)
    assert real["kind"].to_list() == got["kind"].to_list() == sorted(KINDS)
    for col in ("medicare", "private_pay", "female", "age_85_plus"):
        gap = np.abs(real[col].to_numpy() - got[col].to_numpy()).max()
        # about what the joint model keeps of it between separately modeled columns
        gap_apart = np.abs(real[col].to_numpy() - apart[col].to_numpy()).max()
        assert gap < gap_apart + 0.1, (joint, col, gap, gap_apart)
        if joint == "chain_copula":
            assert gap < 0.06, (joint, col, real[col].to_list(), got[col].to_list())
    # rehab is the Medicare type, as in the source (0.60 of its residents, 0.14 elsewhere)
    medicare = dict(zip(got["kind"].to_list(), got["medicare"].to_list()))
    assert medicare["rehab"] > 0.4 > 0.25 > medicare["nursing"] > medicare["assisted"], medicare
    if joint == "chain_copula":
        # ... and assisted living the private one. (A Gaussian copula has one score per type:
        # it holds the mix along one ordering of the types, with sums or without.)
        assert got.filter(pl.col("kind") == "assisted")["private_pay"][0] > 0.6


def test_sealed_and_holdout_targets_on_parts_and_totals(fitted, before, table):
    joint, fp, syn = fitted
    _, fp_before, was = before
    _, holdout = table
    report = validate(fp, syn, holdout=holdout)
    cols = {*COUNTS, *ROOMS}
    for section in ("sealed", "holdout"):
        results = [r for r in report.sections[section].results if set(r.columns) & cols]
        assert len(results) >= 60, (section, len(results))
        rate = np.mean([r.passed for r in results])
        assert rate > 0.8, (joint, section, rate,
                            sorted((r.id, round(r.distance, 3), round(r.tolerance, 3))
                                   for r in results if not r.passed)[:12])
    # the same sealed and holdout targets (same seed, same table), before the change
    old = validate(fp_before, was, holdout=holdout)
    for section in ("sealed", "holdout"):
        after = np.mean([r.passed for r in report.sections[section].results])
        rate = np.mean([r.passed for r in old.sections[section].results])
        assert len(old.sections[section].results) == len(report.sections[section].results)
        assert after > rate + 0.05, (joint, section, after, rate)


# ---------------------------------------------------------------------------------------------
# container, determinism, parallel generation
# ---------------------------------------------------------------------------------------------


def test_round_trip_determinism_and_parallel_generation(fitted, tmp_path):
    joint, fp, syn = fitted
    path = fp.save(tmp_path / "facilities.dfp")
    loaded = Fingerprint.load(path)
    assert loaded.content_hash() == fp.content_hash()
    assert loaded.manifest.model.sums == fp.manifest.model.sums
    gen = Generator(loaded)
    assert gen.generate(N, seed=1).equals(syn)
    assert not gen.generate(N, seed=2).equals(syn)
    sequential = gen.generate_to(tmp_path / "seq.parquet", 6000, 5, chunk_size=1500)
    parallel = generate_parallel(path, 6000, 5, chunk_size=1500, workers=2,
                                 path=tmp_path / "par.parquet")
    a, b = pl.read_parquet(tmp_path / "seq.parquet"), pl.read_parquet(tmp_path / "par.parquet")
    assert a.equals(b) and sequential.config_hash == parallel.config_hash
    assert all(v == 1.0 for v in _holding(b).values())


# ---------------------------------------------------------------------------------------------
# disclosure
# ---------------------------------------------------------------------------------------------


def test_what_is_stored(fitted, table):
    joint, fp, _ = fitted
    train, _ = table
    policy = fp.manifest.disclosure_policy
    names = set(train.columns)
    for s in fp.manifest.model.sums:
        # column names, a mode, a rounding rule and one coarse mean share per part
        assert {s.total, *s.parts} - {None} <= names
        assert all(len(f"{x:.12g}".replace(".", "").lstrip("0")) <= policy.significant_digits
                   for x in s.fallback)
        assert s.zero_as_null == []
    model = fp.manifest.model
    made = set(computed_columns(model.sums))
    assert not made & set(model.marginals)        # a computed part has no marginal of its own
    assert set(scaled_columns(model.sums)) <= set(model.marginals)
    # a share is modeled by the marginal models every column gets: nothing new is stored. A
    # value it keeps as a point mass is held by at least min_category_support rows.
    for s in model.sums:
        for latent, part in zip(s.latents, s.parts):
            spec = model.marginals[latent]
            total = train[s.total].to_numpy() if s.total is not None else np.full(N, s.constant)
            share = train[part].to_numpy()[total > 0] / total[total > 0]
            ref = spec.arrays.get("atoms")
            for atom in (fp.arrays.get(ref).tolist() if ref is not None else []):
                held = int(np.sum(np.abs(share - atom) < 1e-9))
                assert held >= policy.min_category_support, (latent, atom, held)
    diag = fp.manifest.diagnostics["sums"]
    assert all(set(r) <= {"sum", "source", "parts", "support", "violation_rate", "tolerance",
                          "shuffled_hold_rate", "repeated_values", "target_ks", "mode",
                          "rounding", "shares"}
               for r in diag["applied"])


# ---------------------------------------------------------------------------------------------
# the other modes
# ---------------------------------------------------------------------------------------------


def test_off_detects_nothing_and_a_declared_sum_is_computed(table):
    train, _ = table
    small = train.head(4000)
    off = Profiler(seed=0, structure="off").fit(small)
    assert off.manifest.model.sums == [] and "sums" not in off.manifest.diagnostics
    declared = Profiler(seed=0, structure="confirmed", constraints=[
        "residents == medicaid + medicare + private_pay + veterans + other_payer",
        "abs(pct_private + pct_shared + pct_ward - 100) <= 0.15"]).fit(small)
    sums = declared.manifest.model.sums
    assert [(s.source, s.constraint) for s in sums] == [("confirmed", "user_1"),
                                                        ("confirmed", "user_2")]
    syn = Generator(declared).generate(3000, seed=3)
    assert (syn["residents"] == sum(syn[c] for c in PAYER)).all()
    assert ((sum(syn[c] for c in ROOMS) - 100).abs() <= 0.15 + 1e-9).all()
    # nothing else was looked for: the sex partition is not a sum here
    assert float((syn["residents"] == syn["female"] + syn["male"]).mean()) < 0.9
    report = validate(declared, syn)
    assert all(c.violations == 0 for c in report.constraints)
