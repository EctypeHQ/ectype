"""Copies and near-copies of a column (ADR-0021): detection (``profiling.copies``), the ``copy``
transform (``profiling.structure``), what a fitted fingerprint records, and what it may store
under each disclosure policy."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import TransformSpec
from ectype.profiling import tolerance
from ectype.profiling.copies import (
    DIFFERING_SUPPORT,
    MIN_DISTINCT,
    detect_copies,
    differing_floor,
)
from ectype.profiling.structural import profile_structure
from ectype.profiling.structure import (
    apply_inverse,
    check_transforms,
    copy_differs,
    forward,
    latent_schema,
)

N = 6000
#: the near-copy pairs of ``_frame``, by a name for each
PAIRS = {"current": ("amount", "current"), "grams": ("kg", "grams"), "ts2": ("ts1", "ts2"),
         "mail_state": ("state", "mail_state")}


def _frame(n: int = N, seed: int = 0, *, differ: float = 0.04) -> pl.DataFrame:
    """An amount and a current amount that differ on ``differ`` of the rows (more often in
    segment ``d``), the weight in grams of a weight in kilograms, a timestamp exported twice
    (the second copy off by a few minutes either way), a state and a mailing state, and an
    independent amount."""
    r = np.random.default_rng(seed)
    seg = r.choice(["a", "b", "c", "d"], size=n, p=[0.4, 0.3, 0.2, 0.1])
    amount = np.round(np.exp(r.normal(5, 0.8, size=n)), 2)
    p = np.where(seg == "d", 3 * differ, differ * 0.7 / 0.9)
    d1 = r.random(n) < p
    current = np.where(d1, np.round(amount * r.uniform(0.6, 1.4, size=n), 2), amount)
    kg = np.round(np.exp(r.normal(1.0, 0.6, size=n)), 3)
    d2 = r.random(n) < differ
    grams = np.where(d2, np.round(kg * 1000 * r.uniform(0.8, 1.2, size=n)),
                     np.round(kg * 1000))
    t0 = dt.datetime(2023, 1, 1)
    secs = r.integers(0, 365 * 86400, size=n)
    # (either way, and on more rows than an ordering with dirty rows may break: ADR-0015)
    shift = np.where(r.random(n) < 2 * differ, r.integers(60, 7200, size=n), 0)
    shift = shift * r.choice([-1, 1], size=n)
    states = np.array([f"S{i:02d}" for i in range(50)])
    ps = r.dirichlet(np.ones(50) * 3)
    st = r.choice(states, size=n, p=ps)
    mail = np.where(r.random(n) < differ, r.choice(states, size=n, p=ps), st)
    return pl.DataFrame({
        "segment": seg, "amount": amount, "current": current, "kg": kg, "grams": grams,
        "ts1": pl.Series([t0 + dt.timedelta(seconds=int(s)) for s in secs],
                         dtype=pl.Datetime("us")),
        "ts2": pl.Series([t0 + dt.timedelta(seconds=int(s + h)) for s, h in zip(secs, shift)],
                         dtype=pl.Datetime("us")),
        "state": st, "mail_state": mail,
        "other": np.round(np.exp(r.normal(5, 0.8, size=n)), 2),
    })


def _schemas(df: pl.DataFrame, policy: str = "standard"):
    return profile_structure(df, policy=resolve_policy(policy))


def _detect(df: pl.DataFrame, policy: str = "standard", **kw):
    return detect_copies(df, _schemas(df, policy), policy, **kw)


def _by_pair(found):
    """Copies by the pair of columns, whichever of the two is the base."""
    return {frozenset((c.column, c.base)): c for c in found}


def _pair(found, name):
    return _by_pair(found).get(frozenset(PAIRS[name]))


# ---------------------------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------------------------


def test_finds_each_kind_of_near_copy():
    found, diag = _detect(_frame())
    assert set(_by_pair(found)) == {frozenset(p) for p in PAIRS.values()}
    got = {name: _pair(found, name) for name in PAIRS}
    assert got["current"].scale == 1.0 and got["current"].family == "num"
    grams = got["grams"]                               # either way round: one is the other
    assert (grams.base, grams.scale, grams.decimals) in (("kg", 1000.0, 0), ("grams", 0.001, 3))
    assert grams.rounds
    assert got["ts2"].family == "us"
    assert got["mail_state"].family == "label"
    for c in found:
        assert not c.computed                          # 4% of the rows differ: modeled
        assert 0.9 < c.agreement < 0.99
        assert c.kappa > 0.9
    applied = {r["column"]: r for r in diag["applied"]}
    assert applied[grams.column]["function"] in ("round(kg * 1000, 0)",
                                                 "round(grams * 0.001, 3)")
    cur = got["current"]
    assert applied[cur.column]["form"] == "near_copy"
    assert applied[cur.column]["latent"] == "__copy__" + cur.column
    assert not any("other" in (c.column, c.base) for c in found)


def test_exact_and_nearly_exact_copies_are_computed():
    df = _frame(differ=0.0)
    found, _ = _detect(df)
    assert all(c.computed for c in found)
    cur = _pair(found, "current")
    assert cur.expression == cur.base and cur.verdict.tier == "exact"
    assert _pair(found, "grams").expression in ("round(kg * 1000, 0)",
                                                "round(grams * 0.001, 3)")
    assert _pair(found, "mail_state").expression in ("state", "mail_state")
    # a handful of stray rows: still a computed copy (the tolerance rule of ADR-0015)
    stray = tolerance.stray_limit(N)
    cur_v = df["current"].to_numpy().copy()
    cur_v[:stray] = cur_v[:stray] + 1.0
    found, _ = _detect(df.with_columns(pl.Series("current", cur_v)))
    c = _pair(found, "current")
    assert c.computed and c.verdict.tier == "stray" and c.exceptions == stray
    assert "are not a copy (stray rows); they are not reproduced" in c.note()


def test_low_cardinality_and_chance_agreement_are_not_copies():
    r = np.random.default_rng(1)
    n = 5000
    a = r.integers(0, 10, size=n)                      # ten values only
    b = np.where(r.random(n) < 0.9, a, r.integers(0, 10, size=n))
    z1 = np.where(r.random(n) < 0.9, 0.0, np.round(r.exponential(50, size=n), 2))
    z2 = np.where(r.random(n) < 0.9, 0.0, np.round(r.exponential(50, size=n), 2))
    df = pl.DataFrame({"a": a, "b": b, "z1": z1, "z2": z2})
    found, diag = _detect(df)
    assert found == []
    reasons = " ".join(r["reason"] for r in diag["not_selected"])
    assert "distinct values" in reasons                # the zeros agree, nothing else does


def test_the_finer_column_is_the_base():
    r = np.random.default_rng(2)
    n = 4000
    fine = np.round(r.normal(100, 20, size=n), 2)
    coarse = np.round(fine)                            # fine rounded, on every row
    df = pl.DataFrame({"coarse": coarse, "fine": fine})
    found, _ = _detect(df)
    (c,) = found
    assert (c.base, c.column) == ("fine", "coarse")
    assert c.computed and c.expression == "round(fine, 0)"


def test_a_target_that_is_often_empty_where_its_base_is_not_is_refused():
    df = _frame()
    cur = df["current"].to_list()
    for i in range(0, N, 20):                          # 5% of the rows
        cur[i] = None
    df = df.with_columns(pl.Series("current", cur))
    found, _ = _detect(df)
    # "current" cannot be the near-copy of "amount" (its own empty cells would be lost); the
    # other way round "amount" is a copy of "current" where that is filled, its own elsewhere
    c = _pair(found, "current")
    assert (c.column, c.base) == ("amount", "current") and c.target_only_nulls == 0
    # empty cells on both sides: neither way round
    amt = df["amount"].to_list()
    for i in range(10, N, 20):
        amt[i] = None
    found, diag = _detect(df.with_columns(pl.Series("amount", amt)))
    assert _pair(found, "current") is None
    reasons = [r["reason"] for r in diag["not_selected"]
               if {r["column"], r["base"]} == {"amount", "current"}]
    assert len(reasons) == 2 and all("empty" in x for x in reasons)


def test_claimed_columns_are_left_alone():
    df = _frame()
    found, diag = _detect(df, not_targets=["current", "amount"], exclude=["ts1"])
    assert _pair(found, "current") is None and _pair(found, "ts2") is None
    assert any(r["column"] == "current" and "already computed" in r["reason"]
               for r in diag["not_selected"])
    # a copy whose base is computed from its target would close a cycle
    found, diag = _detect(df, edges={"amount": ["current"]}, not_targets=["amount"])
    assert _pair(found, "current") is None
    assert any("close a cycle" in r["reason"] for r in diag["not_selected"])


def test_an_ordering_that_holds_keeps_its_columns():
    """A second timestamp that is never earlier than the first is an ordering that holds on
    every row: it is modeled as a difference whose gap is zero on most rows (ADR-0009), and
    the copy detector leaves the pair alone."""
    r = np.random.default_rng(5)
    n = 5000
    t0 = dt.datetime(2023, 1, 1)
    secs = r.integers(0, 365 * 86400, size=n)
    late = np.where(r.random(n) < 0.05, r.integers(60, 7200, size=n), 0)
    df = pl.DataFrame({
        "opened": pl.Series([t0 + dt.timedelta(seconds=int(s)) for s in secs],
                            dtype=pl.Datetime("us")),
        "closed": pl.Series([t0 + dt.timedelta(seconds=int(s + g)) for s, g in zip(secs, late)],
                            dtype=pl.Datetime("us")),
        "x": r.normal(size=n)})
    fp = ectype.Profiler(seed=0).fit(df)
    kinds = {t.target: t.kind for t in fp.manifest.model.transforms}
    assert kinds == {"closed": "difference"}
    applied = fp.manifest.diagnostics.get("copies", {}).get("applied", [])
    assert applied == []


def test_a_copy_takes_the_place_of_a_signed_difference():
    """Two timestamps that are each a few hours after a request, with a few rows out of order
    (signed differences, ADR-0015), and equal to each other on most rows: the signed
    difference of the copy's target guarantees nothing and gives way to the copy."""
    r = np.random.default_rng(6)
    n = 6000
    t0 = dt.datetime(2023, 1, 1)
    secs = r.integers(0, 365 * 86400, size=n)
    gap = np.round(r.gamma(2.0, 3600.0, size=n))
    gap = np.where(r.random(n) < 0.01, -gap, gap)              # 1% out of order, scattered
    closed = secs + gap
    updated = np.where(r.random(n) < 0.05, closed + r.integers(-7200, 7200, size=n), closed)
    ts = [t0 + dt.timedelta(seconds=int(s)) for s in secs]
    df = pl.DataFrame({
        "requested": pl.Series(ts, dtype=pl.Datetime("us")),
        "closed": pl.Series([t0 + dt.timedelta(seconds=int(s)) for s in closed],
                            dtype=pl.Datetime("us")),
        "updated": pl.Series([t0 + dt.timedelta(seconds=int(s)) for s in updated],
                             dtype=pl.Datetime("us")),
        "x": r.normal(size=n)})
    fp = ectype.Profiler(seed=0).fit(df)
    m = fp.manifest
    copies = [t for t in m.model.transforms if t.kind == "copy"]
    assert len(copies) == 1 and {copies[0].target, *copies[0].inputs} == {"closed", "updated"}
    target = copies[0].target
    assert not [t for t in m.model.transforms if t.kind == "difference" and t.target == target]
    rec = m.diagnostics["copies"]["applied"][0]
    assert rec["replaces"] == "signed difference from 'requested'"
    syn = ectype.Generator(fp).generate(n, seed=1)
    real = df.select((pl.col("closed") == pl.col("updated")).mean()).item()
    gen = syn.select((pl.col("closed") == pl.col("updated")).mean()).item()
    assert abs(real - gen) < 0.02


def test_detection_is_deterministic():
    df = _frame()
    a, _ = _detect(df)
    b, _ = _detect(df)
    assert [(c.column, c.base, c.exceptions) for c in a] == \
        [(c.column, c.base, c.exceptions) for c in b]


# ---------------------------------------------------------------------------------------------
# the copy transform
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(PAIRS))
def test_forward_and_inverse_give_back_the_source(name):
    df = _frame()
    found, _ = _detect(df)
    c = _pair(found, name)
    target = c.column
    t = c.transform()
    schemas = {s.name: s for s in _schemas(df)}
    work, _ = forward(df, [t], schemas)
    latent = work[t.params["latent"]]
    assert latent.null_count() == N - c.exceptions     # empty exactly where it is a copy
    assert int(copy_differs(t, df, schemas).sum()) == c.exceptions
    back = apply_inverse(work.drop(target), [t], schemas)
    assert back[target].cast(pl.String).to_list() == df[target].cast(pl.String).to_list()
    lat = latent_schema(t, schemas)
    assert lat.name == "__copy__" + target
    assert lat.logical_type == schemas[target].logical_type


def test_check_transforms_reads_a_copy_strictly():
    schemas = {s.name: s for s in _schemas(_frame())}
    ok = TransformSpec(kind="copy", target="grams", inputs=["kg"],
                       params={"latent": "__copy__grams", "scale": 1000, "decimals": 0})
    assert check_transforms([ok], schemas) == []
    bad = [
        TransformSpec(kind="copy", target="mail_state", inputs=["amount"],
                      params={"latent": "__copy__mail_state"}),
        TransformSpec(kind="copy", target="grams", inputs=["kg"],
                      params={"latent": "__copy__grams", "scale": -1}),
        TransformSpec(kind="copy", target="mail_state", inputs=["state"],
                      params={"latent": "__copy__mail_state", "scale": 10}),
        TransformSpec(kind="copy", target="grams", inputs=["kg"], params={"latent": "x"}),
        TransformSpec(kind="copy", target="grams", inputs=["kg"],
                      params={"latent": "__copy__grams", "unit": "num"}),
        TransformSpec(kind="copy", target="grams", inputs=["kg", "amount"],
                      params={"latent": "__copy__grams"}),
    ]
    for t in bad:
        assert check_transforms([t], schemas), t


# ---------------------------------------------------------------------------------------------
# the fitted fingerprint
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fitted():
    df = _frame()
    fp = ectype.Profiler(seed=0).fit(df)
    return df, fp


def test_fingerprint_records_and_notes_the_near_copies(fitted):
    _, fp = fitted
    m = fp.manifest
    copies = {t.target: t for t in m.model.transforms if t.kind == "copy"}
    assert {frozenset((t.target, *t.inputs)) for t in copies.values()} == \
        {frozenset(p) for p in PAIRS.values()}
    grams = next(t for t in copies.values() if "kg" in (t.target, *t.inputs))
    assert grams.params in (
        {"latent": "__copy__grams", "source": "near_copy", "scale": 1000, "decimals": 0},
        {"latent": "__copy__kg", "source": "near_copy", "scale": 0.001, "decimals": 3})
    for target, t in copies.items():
        latent = t.params["latent"]
        assert latent in m.model.marginals and latent in m.model.encodings
        assert target not in m.model.marginals
        notes = " ".join(next(c for c in m.columns if c.name == target).notes)
        assert f"a near-copy of {t.inputs[0]!r}" in notes and latent in notes
    diag = m.diagnostics["copies"]
    assert {r["column"] for r in diag["applied"]} == set(copies)
    assert diag["thresholds"]["min_distinct"] == MIN_DISTINCT


def test_generated_pairs_agree_about_as_often_as_the_source(fitted, tmp_path):
    df, fp = fitted
    path = tmp_path / "fp.dfp"
    fp.save(str(path))
    syn = ectype.Generator(ectype.load(str(path))).generate(N, seed=1)
    assert syn.columns == df.columns
    for a, b in (("amount", "current"), ("ts1", "ts2"), ("state", "mail_state")):
        real = df.select((pl.col(a) == pl.col(b)).mean()).item()
        gen = syn.select((pl.col(a) == pl.col(b)).mean()).item()
        assert abs(real - gen) < 0.02, (a, b, real, gen)
    real = df.select(((pl.col("kg") * 1000).round(0) == pl.col("grams")).mean()).item()
    gen = syn.select(((pl.col("kg") * 1000).round(0) == pl.col("grams")).mean()).item()
    assert abs(real - gen) < 0.02
    for col in ("grams", "ts2", "mail_state", "current"):
        assert syn[col].dtype == df[col].dtype


def test_structure_off_and_confirmed_find_no_copies():
    df = _frame(n=3000)
    for mode in ("off", "confirmed"):
        fp = ectype.Profiler(seed=0, structure=mode).fit(df)
        assert not [t for t in fp.manifest.model.transforms if t.kind == "copy"]
        assert "copies" not in fp.manifest.diagnostics


def test_inspect_describes_a_near_copy(fitted, tmp_path, capsys):
    from ectype.cli import main

    _, fp = fitted
    path = tmp_path / "fp.dfp"
    fp.save(str(path))
    main(["inspect", str(path)])
    out = capsys.readouterr().out
    assert "near-copy" in out or "copy of" in out


def test_mutate_points_at_the_base_and_merge_keeps_shared_copies(fitted):
    from ectype.errors import ScenarioError
    from ectype.scenarios import merge, mutate

    _, fp = fitted
    t = next(t for t in fp.manifest.model.transforms
             if t.kind == "copy" and t.target in ("current", "amount"))
    with pytest.raises(ScenarioError, match="near-copy"):
        mutate(fp, shift={t.target: 1.0})
    # every input has the near-copy: the merge keeps it (ADR-0025), and the merged rows are
    # copies of their base as often as the inputs' rows are
    both = merge([fp, fp], weights=[0.5, 0.5], n_sample=2000)
    kept = [x for x in both.manifest.model.transforms if x.target == t.target]
    assert kept and kept[0].kind == "copy"


def test_copies_off_models_the_pairs_as_two_columns_and_merges(tmp_path):
    from ectype.scenarios import interpolate, merge

    df = _frame(n=3000)
    a = ectype.Profiler(seed=0, copies="off").fit(df)
    assert not [t for t in a.manifest.model.transforms if t.kind == "copy"]
    assert "copies" not in a.manifest.diagnostics
    assert a.manifest.provenance.config["copies"] == "off"
    assert "copies" not in ectype.Profiler(seed=0).config()      # the default adds nothing
    b = ectype.Profiler(seed=1, copies="off").fit(_frame(n=3000, seed=1))
    mixed = merge([a, b], weights=[0.5, 0.5])
    assert ectype.Generator(mixed).generate(500, seed=1).height == 500
    assert interpolate(a, b, 0.3) is not None
    with pytest.raises(ValueError, match="copies must be"):
        ectype.Profiler(copies="no")


def test_cli_no_copies(tmp_path):
    from ectype.cli import main

    src = tmp_path / "t.csv"
    _frame(n=3000).write_csv(src)
    for flag, expect in (([], True), (["--no-copies"], False)):
        out = tmp_path / f"t{len(flag)}.dfp"
        assert main(["profile", str(src), "-o", str(out), *flag]) == 0
        m = ectype.load(str(out)).manifest
        assert any(t.kind == "copy" for t in m.model.transforms) is expect


# ---------------------------------------------------------------------------------------------
# disclosure (ADR-0021, section 5)
# ---------------------------------------------------------------------------------------------


def test_differing_rows_are_tied_to_the_policy():
    """A near-copy keeps the differing rows only when the policy lets a distribution of that
    many rows be stored: 10 x min_category_support."""
    assert differing_floor(resolve_policy("strict")) == 200
    assert differing_floor(resolve_policy("standard")) == 100
    assert differing_floor(resolve_policy("research")) == DIFFERING_SUPPORT
    df = _frame(n=4000, differ=0.04)                   # about 160 differing rows per pair
    std = _pair(_detect(df, "standard")[0], "current")
    strict_found, strict_diag = _detect(df, "strict")
    assert std is not None and not std.computed
    assert _pair(_detect(df, "research")[0], "current") is not None
    assert _pair(strict_found, "current") is None
    reasons = [r["reason"] for r in strict_diag["not_selected"]
               if {r["column"], r["base"]} == {"amount", "current"}]
    assert any("fewer than the 200 a near-copy needs under the strict policy" in x
               for x in reasons)


def _label_frame(n: int = 8000, seed: int = 3) -> pl.DataFrame:
    """A state and a mailing state that differ on 6% of the rows; the differing mailing
    states are spread over many labels, a few of them rare."""
    r = np.random.default_rng(seed)
    states = np.array([f"S{i:02d}" for i in range(60)])
    ps = r.dirichlet(np.ones(60) * 0.7)
    st = r.choice(states, size=n, p=ps)
    mail = np.where(r.random(n) < 0.06, r.choice(states, size=n, p=ps), st)
    return pl.DataFrame({"state": st, "mail_state": mail,
                         "amount": np.round(np.exp(r.normal(4, 1, size=n)), 2)})


@pytest.mark.parametrize("policy", ["strict", "standard", "research"])
def test_a_near_copy_stores_no_label_fewer_differing_rows_hold(policy):
    from ectype.models.base import marginal_from_spec

    df = _label_frame()
    fp = ectype.Profiler(policy=policy, seed=0).fit(df)
    m = fp.manifest
    pol = m.disclosure_policy
    t = next(t for t in m.model.transforms if t.kind == "copy")
    assert {t.target, *t.inputs} == {"mail_state", "state"}
    latent = marginal_from_spec(m.model.marginals[t.params["latent"]], fp.arrays)
    differing = df.filter(pl.col("state") != pl.col("mail_state"))[t.target]
    counts = dict(differing.value_counts().iter_rows())
    kept = [str(x) for x in latent.labels if str(x) != "__other__"]
    assert kept, "the differing labels are modeled"
    for label in kept:
        # every stored label stands for min_category_support differing rows, hence for at
        # least as many rows of the column: a label the column's own marginal keeps too
        assert counts.get(label, 0) >= pol.min_category_support, label
    if policy != "research":
        rare = [k for k, v in counts.items() if v < pol.min_category_support]
        assert rare and not set(rare) & set(kept)


def test_rare_disagreements_are_not_modeled_under_any_policy():
    """Fewer differing rows than 10 x min_category_support: no near-copy. Within the dirty-row
    rule the copy is computed and the few exceptions are dropped; beyond it both columns stay
    modeled as before."""
    r = np.random.default_rng(4)
    n = 5000
    a = np.round(np.exp(r.normal(5, 1, size=n)), 2)
    seg = np.where(np.arange(n) < 300, "x", r.choice(["y", "z"], size=n))
    for k, policy, form in ((20, "research", "computed"),       # 0.4% of the rows: stray
                            (60, "research", "near_copy"),      # 1.2%, all in segment x
                            (60, "standard", None)):            # fewer than 100 rows
        b = a.copy()
        b[:k] = np.round(b[:k] * 1.1, 2)                        # the first k rows differ
        df = pl.DataFrame({"a": a, "b": b, "seg": seg})
        found, diag = _detect(df, policy)
        got = _by_pair(found).get(frozenset(("a", "b")))
        if form is None:
            assert got is None
            assert any("fewer than the 100" in x["reason"] for x in diag["not_selected"])
        else:
            assert got is not None, (k, policy, diag["not_selected"])
            assert ("computed" if got.computed else "near_copy") == form


def test_the_diagnostics_hold_coarsened_rates_only():
    df = _frame()
    for policy in ("strict", "standard"):
        _, diag = _detect(df, policy)
        pol = resolve_policy(policy)
        assert diag["applied"]
        for rec in diag["applied"]:
            for key in ("agreement", "chance_agreement", "kappa", "exception_rate"):
                v = float(rec[key])
                assert v == float(f"{v:.{pol.significant_digits}g}")
            assert set(rec) <= {"column", "base", "form", "function", "agreement",
                                "chance_agreement", "kappa", "rows", "exception_rate",
                                "tolerance", "isolation", "latent", "target_only_nulls"}


def test_parallel_generation_is_identical_to_sequential(fitted, tmp_path):
    """Chunks smaller than the table, two worker processes: the same bytes as one process."""
    from ectype.generation.parallel import generate_parallel

    _, fp = fitted
    path = fp.save(tmp_path / "copies.dfp")
    gen = ectype.Generator(ectype.load(str(path)))
    seq = gen.generate_to(tmp_path / "seq.parquet", 5000, 7, chunk_size=1200)
    par = generate_parallel(path, 5000, 7, chunk_size=1200, workers=2,
                            path=tmp_path / "par.parquet")
    a = pl.read_parquet(tmp_path / "seq.parquet")
    b = pl.read_parquet(tmp_path / "par.parquet")
    assert a.height == 5000 and a.equals(b)
    assert (tmp_path / "seq.parquet").read_bytes() == (tmp_path / "par.parquet").read_bytes()
    assert seq.config_hash == par.config_hash
    # the copies hold across chunk boundaries as in one run
    real = a.select((pl.col("amount") == pl.col("current")).mean()).item()
    assert 0.9 < real < 0.99


# ---------------------------------------------------------------------------------------------
# validation, inspect and the profile report
# ---------------------------------------------------------------------------------------------


def test_validate_scores_a_near_copy_like_any_feature(fitted):
    df, fp = fitted
    copies = [t for t in fp.manifest.model.transforms if t.kind == "copy"]
    sealed = fp.open_seal().targets
    syn = ectype.Generator(fp).generate(N, seed=1)
    rep = ectype.validate(fp, syn, holdout=_frame(n=2000, seed=9))
    for t in copies:
        # the target is a feature of the table: it has calibration and sealed targets of its
        # own and in pairs, built on the source column (not on the hidden latent) ...
        own = [x for x in sealed if t.target in x.columns]
        assert own, t.target
        assert not [x for x in [*sealed, *fp.calibration.targets]
                    if t.params["latent"] in x.columns]
        # ... and the validator compares each of them on the generated column
        for name in ("calibration", "sealed", "holdout"):
            results = [r for r in rep.sections[name].results if t.target in r.columns]
            assert results and all(r.error is None for r in results), (name, t.target)
        assert {r.id for r in rep.sections["sealed"].results} >= {x.id for x in own}


def test_inspect_and_the_profile_report_show_the_relationship(fitted, tmp_path, capsys):
    from ectype.cli import main
    from ectype.reporting.adapter import build_view

    _, fp = fitted
    path = tmp_path / "fp.dfp"
    fp.save(str(path))
    main(["inspect", str(path)])
    out = capsys.readouterr().out
    t = next(t for t in fp.manifest.model.transforms
             if t.kind == "copy" and t.target in ("current", "amount"))
    rec = next(r for r in fp.manifest.diagnostics["copies"]["applied"]
               if r["column"] == t.target)
    share = f"{float(rec['agreement']):.1%}"
    assert f"{t.target} equals {t.inputs[0]} on {share} of rows (a near-copy)" in out

    view = build_view(fp)
    assert not [u for u in view.unread if "copy" in (u.what or "")]
    cv = view.column(t.target)
    assert cv.handling == "computed" and cv.inputs == [t.inputs[0]]
    assert f"equals {t.inputs[0]} on {share} of rows" in cv.formula
    comp = next(c for c in view.structure.computed if c.column == t.target)
    assert comp.family == "near_copy"
    assert comp.exceptions == pytest.approx(1 - float(rec["agreement"]))
    # the hidden column is not reported as a column the manifest does not list
    assert not [u for u in view.unread if t.params["latent"] in (u.where or "")]


def _copied(n: int, k: int) -> pl.DataFrame:
    """``current`` is ``amount`` on every row but ``k``, where it is 10% higher."""
    r = np.random.default_rng(2)
    amount = np.round(np.exp(r.normal(5, 0.8, size=n)), 2)
    current = amount.copy()
    current[:k] = np.round(amount[:k] * 1.1, 2)
    return pl.DataFrame({"amount": amount, "current": current,
                         "other": np.round(r.normal(0, 1, n), 3)})


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("n", [200, 4000])
def test_fewer_differing_rows_than_the_minimum_leave_the_copy_as_without_them(n, policy):
    """A copy with 1 or m - 1 differing rows (ADR-0031, third form): they are none, so every
    stored number of the copy (agreement, chance agreement, kappa, rows) and its note are those
    of the copy without them. Before, kappa and the chance agreement came from the exact
    agreement (200 rows, one row: kappa 0.995)."""
    pol = resolve_policy(policy)
    m = {"standard": 10, "strict": 20}[policy]

    def seen(k):
        token = tolerance.MINIMUM.set(m)                 # as Profiler.fit sets it
        try:
            found, _ = _detect(_copied(n, k), policy)
        finally:
            tolerance.MINIMUM.reset(token)
        [c] = [c for c in found if {c.column, c.base} == {"amount", "current"}]
        return c.record(pol), c.note(pol), c.expression

    none = seen(0)
    for k in (1, m - 1):
        assert seen(k) == none, k
