"""Orderings between date columns are represented by dependence (ADR-0009).

A fabricated permit table reproduces what a real one showed. Five dates:

* ``applied`` spread over 1980..2026;
* ``issue = applied + gap``: half of the gaps are zero (old records were migrated with the two
  dates equal), the rest heavy-tailed, and 0.03% of the rows are out of order (typing errors);
* ``completed = issue + gamma-ish gap`` with 0.2% of the rows out of order, and nulls;
* ``expires = issue + mostly 180 days`` with 0.08% out of order;
* ``status = max(issue, 2007-03-15) + small lag``: never before ``issue``, but its gap to
  ``issue`` is *made of* ``issue`` for every record older than the migration date.

Up to format 0.3 ``structure="auto"`` adopted the one ordering no row breaks,
``status = issue + delta``, whose gap depends on its base (Spearman -0.79): synthetic ``status``
dates started in 1981 instead of 2007 (KS 0.25 with the Gaussian copula, 0.10 with the chain
copula). The orderings whose gaps are independent of their base were passed over because a few
rows break them, so 43% of the synthetic rows had ``issue < applied`` (Gaussian; 2.5% chain)
against 0.03% of the real ones.

Now the gap's dependence on the base decides: the three independent gaps are modeled as
*signed* differences (the out-of-order rows are part of the model), ``status`` keeps its own
marginal, and ``status >= issue`` is enforced by redrawing the rows that break it from that
marginal truncated at ``issue``.
"""

from __future__ import annotations

import datetime

import numpy as np
import polars as pl
import pytest
from scipy import stats

from ectype.fingerprint.core import Fingerprint
from ectype.generation.generator import Generator
from ectype.models.base import marginal_from_spec
from ectype.profiler import Profiler
from ectype.profiling.structure import AUTO_MAX_VIOLATION, redraw

N = 20_000
JOINTS = ("gaussian_copula", "chain_copula")
PAIRS = (("applied", "issue"), ("issue", "expires"), ("issue", "completed"),
         ("applied", "completed"))
#: largest KS distance of synthetic ``status`` to the real one, per joint model. The Gaussian
#: copula cannot hold "equal to issue after 2007, unrelated to it before", so it draws ``status``
#: before ``issue`` in 28% of the rows, and moving that many rows costs at least 0.055 whatever
#: the method (0.094 measured, against 0.25 for the difference transform of format 0.3). The
#: chain copula breaks the ordering in 9% of the rows (0.011 measured, against 0.10).
STATUS_KS = {"gaussian_copula": 0.12, "chain_copula": 0.03}


def _day(text: str) -> int:
    return int((np.datetime64(text) - np.datetime64("1970-01-01")).astype(int))


def _dates(days: np.ndarray, null: np.ndarray | None = None) -> pl.Series:
    s = pl.Series("d", np.asarray(days, dtype=np.int64).astype(np.int32)).cast(pl.Date)
    if null is not None:
        s = pl.DataFrame({"d": s, "m": null}).select(
            pl.when(pl.col("m")).then(None).otherwise(pl.col("d")).alias("d")).to_series()
    return s


def _out_of_order(r: np.random.Generator, gap: np.ndarray, share: float, furthest: int
                  ) -> np.ndarray:
    """``gap`` with exactly ``round(share * n)`` rows made negative (1..``furthest`` days)."""
    rows = r.choice(gap.size, size=round(share * gap.size), replace=False)
    out = gap.copy()
    out[rows] = -r.integers(1, furthest, rows.size)
    return out


def permits(seed: int = 0, n: int = N) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    lo, hi = _day("1980-01-01"), _day("2026-06-30")
    applied = (lo + (hi - lo) * r.beta(1.6, 1.0, n)).astype(np.int64)   # denser in recent years
    # old records were migrated with issue == applied; recent ones have a heavy-tailed gap
    zero = r.random(n) < np.where(applied < _day("2009-01-01"), 0.93, 0.12)
    gap = np.where(zero, 0, np.minimum(np.ceil(r.lognormal(3.0, 1.3, n)), 3000)).astype(np.int64)
    issue = applied + _out_of_order(r, gap, 0.0003, 400)
    gap = np.round(r.gamma(1.6, 110.0, n)).astype(np.int64)
    completed = issue + _out_of_order(r, gap, 0.002, 700)
    u = r.random(n)
    gap = np.where(u < 0.86, 180, np.where(u < 0.93, 365, np.round(r.gamma(2.0, 150.0, n))))
    expires = issue + _out_of_order(r, gap.astype(np.int64), 0.0008, 300)
    lag = np.where(r.random(n) < 0.3, r.exponential(400.0, n), r.exponential(12.0, n))
    status = np.maximum(issue, _day("2007-03-15")) + np.round(lag).astype(np.int64)
    cost = np.round(np.exp(r.normal(9, 1.2, n)) * (1 + np.clip(completed - issue, 0, None) / 400),
                    2)
    kind = r.choice(["new", "alteration", "repair", "demolition"], n, p=[0.3, 0.4, 0.25, 0.05])
    return pl.DataFrame({"applied": _dates(applied), "issue": _dates(issue),
                         "completed": _dates(completed, r.random(n) < 0.18),
                         "expires": _dates(expires), "status": _dates(status), "cost": cost,
                         "kind": kind})


def _days(df: pl.DataFrame, col: str) -> np.ndarray:
    return df[col].cast(pl.Int32).cast(pl.Float64).fill_null(np.nan).to_numpy()


def _gap(df: pl.DataFrame, base: str, target: str) -> np.ndarray:
    g = _days(df, target) - _days(df, base)
    return g[np.isfinite(g)]


def _out_of_order_rate(df: pl.DataFrame, base: str, target: str) -> float:
    return float(np.mean(_gap(df, base, target) < 0))


def _ks(real: pl.DataFrame, syn: pl.DataFrame, col: str) -> float:
    x, y = _days(real, col), _days(syn, col)
    return float(stats.ks_2samp(x[np.isfinite(x)], y[np.isfinite(y)]).statistic)


@pytest.fixture(scope="module")
def real() -> pl.DataFrame:
    return permits()


@pytest.fixture(scope="module", params=JOINTS)
def fitted(request, real) -> tuple[str, Fingerprint, pl.DataFrame]:
    fp = Profiler(seed=0, joint=request.param).fit(real)
    return request.param, fp, Generator(fp).generate(N, seed=1)


@pytest.fixture(scope="module", params=JOINTS)
def separate(request, real) -> tuple[str, Fingerprint, pl.DataFrame]:
    """Every column modeled separately (``structure="off"``), for comparison."""
    fp = Profiler(seed=0, joint=request.param, structure="off").fit(real)
    return request.param, fp, Generator(fp).generate(N, seed=1)


# ---------------------------------------------------------------------------------------------
# the fabricated table
# ---------------------------------------------------------------------------------------------


def test_the_table_shows_the_phenomenon(real):
    def rho(base, target):
        ok = np.isfinite(_days(real, base)) & np.isfinite(_days(real, target))
        b, t = _days(real, base)[ok], _days(real, target)[ok]
        return stats.spearmanr(b, t - b).statistic

    # a few rows out of order in the orderings whose gap has little to do with the base ...
    assert _out_of_order_rate(real, "applied", "issue") == pytest.approx(0.0003, abs=0.0002)
    assert _out_of_order_rate(real, "issue", "completed") == pytest.approx(0.002, abs=0.0005)
    assert _out_of_order_rate(real, "issue", "expires") == pytest.approx(0.0008, abs=0.0002)
    assert np.mean(_gap(real, "applied", "issue") == 0) == pytest.approx(0.5, abs=0.05)
    assert abs(rho("issue", "completed")) < 0.05 and abs(rho("issue", "expires")) < 0.05
    # (a monotone dependence does no harm while the gap is small against the target's spread)
    assert rho("applied", "issue") > 0.5
    # ... and none in the one whose gap is a function of its base
    assert _out_of_order_rate(real, "issue", "status") == 0.0
    assert rho("issue", "status") < -0.7
    assert str(real["status"].min()) == "2007-03-15"


# ---------------------------------------------------------------------------------------------
# what is modeled how
# ---------------------------------------------------------------------------------------------


def test_the_representation_is_chosen_by_dependence(fitted):
    _, fp, _ = fitted
    model = fp.manifest.model
    # signed only from the minimum of out-of-order rows (ADR-0031): issue has 6 of 20,000, fewer
    # than the minimum, so they are none and its gap is clamped like a confirmed ordering's
    assert {t.target: (t.kind, t.inputs, t.params["sign"], t.params.get("signed"))
            for t in model.transforms} == {
        "issue": ("difference", ["applied"], 1, None),
        "completed": ("difference", ["issue"], 1, True),
        "expires": ("difference", ["issue"], 1, True)}
    # status keeps its marginal; its ordering is enforced by a truncated redraw
    assert "status" in model.marginals and "__delta__status" not in model.marginals
    [o] = model.orderings
    assert (o.target, o.lower, o.upper, o.method, o.source) == ("status", ["issue"], [],
                                                                "reflect", "suggested")

    diag = fp.manifest.diagnostics["structure"]
    applied = {r["target"]: r for r in diag["applied"]}
    # the dependence statistic: small for the three, although one gap is rank-correlated
    # with its base at +0.65 ...
    assert all(r["target_ks"] < 0.02 for r in applied.values())
    assert applied["issue"]["gap_spearman"] > 0.5
    assert "violation_rate" not in applied["issue"]      # as for an ordering no row breaks
    assert all(0 < r["violation_rate"] <= AUTO_MAX_VIOLATION for t, r in applied.items()
               if t != "issue")
    # ... and large for status (one direction measured, the other blocked by a transform)
    [enforced] = diag["enforced"]
    assert enforced["target"] == "status" and enforced["lower"] == ["issue"]
    # (issue's ordering, with fewer out-of-order rows than the minimum, is now an exact
    # suggestion and is planned first, so the other direction meets a transform target)
    assert enforced["no_transform"].count("would distort") == 1
    assert "'issue' is already the target of a transform" in enforced["no_transform"]
    # the longer orderings follow from the adjacent ones
    # (with applied <= issue exact, applied <= status follows from the enforced status >= issue)
    assert {r["expression"] for r in diag["implied"]} == {"applied <= completed",
                                                          "applied <= expires",
                                                          "applied <= status"}
    assert diag["skipped"] == []


def test_out_of_order_rates_follow_the_source(fitted, separate, real):
    joint, _, syn = fitted
    for base, target in PAIRS:
        want, got = _out_of_order_rate(real, base, target), _out_of_order_rate(syn, base, target)
        assert 0 < want <= AUTO_MAX_VIOLATION
        assert abs(got - want) < 0.003, (joint, base, target, want, got)
    # modeled separately, the same orderings break in far more rows
    joint_off, _, off = separate
    floor = 0.15 if joint_off == "gaussian_copula" else 0.02
    assert _out_of_order_rate(off, "applied", "issue") > floor
    assert _out_of_order_rate(off, "issue", "completed") > floor
    assert _out_of_order_rate(off, "issue", "status") > 0.05


def test_status_keeps_its_marginal_and_its_ordering(fitted, real):
    joint, _, syn = fitted
    assert _ks(real, syn, "status") < STATUS_KS[joint], joint
    assert np.mean(_gap(syn, "issue", "status") >= 0) >= 0.999
    # nothing long before the migration date (the difference transform started in 1981)
    assert syn["status"].min() >= datetime.date(2006, 9, 1)
    assert syn.schema == real.schema


def test_the_other_dates_keep_their_marginals(fitted, real):
    joint, _, syn = fitted
    for col in ("applied", "issue", "completed", "expires"):
        assert _ks(real, syn, col) < 0.02, (joint, col)
    assert syn["completed"].null_count() / N == pytest.approx(
        real["completed"].null_count() / N, abs=0.01)
    # the zero gaps and the 180-day terms are point masses of the gap, not of the dates
    assert np.mean(_gap(syn, "applied", "issue") == 0) == pytest.approx(
        np.mean(_gap(real, "applied", "issue") == 0), abs=0.02)
    assert np.mean(_gap(syn, "issue", "expires") == 180) == pytest.approx(
        np.mean(_gap(real, "issue", "expires") == 180), abs=0.02)


# ---------------------------------------------------------------------------------------------
# container, determinism, disclosure
# ---------------------------------------------------------------------------------------------


def test_round_trip_and_determinism(fitted, tmp_path):
    joint, fp, syn = fitted
    loaded = Fingerprint.load(fp.save(tmp_path / f"{joint}.dfp"))
    assert loaded.content_hash() == fp.content_hash()
    assert loaded.manifest.model.transforms == fp.manifest.model.transforms
    assert loaded.manifest.model.orderings == fp.manifest.model.orderings
    gen = Generator(loaded)
    assert gen.generate(N, seed=1).equals(syn)                       # same seed, same rows
    assert not gen.generate(N, seed=2).equals(syn)
    # chunks are generated independently and in any order
    parts = [gen.generate_chunk(i, 5000, seed=3, chunk_size=2000)[0] for i in (2, 0, 1)]
    whole = gen.generate(5000, seed=3, chunk_size=2000)
    assert pl.concat([parts[1], parts[2], parts[0]]).equals(whole)
    assert "__delta__issue" not in syn.columns


def test_no_rare_gap_is_stored(fitted, real):
    """The out-of-order gaps are values of a handful of rows. The gap is fitted like any other
    column, so the policy's rules hold for it: a stored quantile has ``min_category_support``
    rows beyond it and a stored point mass that many rows on it."""
    _, fp, _ = fitted
    k = fp.manifest.disclosure_policy.min_category_support
    for t in fp.manifest.model.transforms:
        gaps = _gap(real, t.inputs[0], t.target)
        spec = fp.manifest.model.marginals[t.params["latent"]]
        assert spec.kind in ("mixed", "empirical")
        stored = {name: np.asarray(fp.arrays.get(ref), dtype=float)
                  for name, ref in spec.arrays.items()}
        quantiles = next(v for name, v in stored.items() if name.endswith("quantiles"))
        for atom in stored.get("atoms", ()):
            assert atom >= 0 and np.sum(gaps == atom) >= k
        for q in quantiles[quantiles < 0]:
            assert np.sum(gaps < q) >= k - 1 and q not in gaps, (t.target, q)
        tails = spec.params["slab"]["params"] if spec.kind == "mixed" else spec.params
        if t.params.get("signed"):
            # no stored minimum either: a power tail has an end, computed from its fit
            # (ADR-0032), which is no gap of the table
            end = tails["lower_bound"]
            assert end is None or (tails["lower_shape"] > 0 and end not in gaps)
        else:
            # issue's gap is clamped (fewer out-of-order rows than the minimum, ADR-0031): its
            # bound is 0, less the half-day rounding pad of the slab
            assert tails["lower_bound"] == pytest.approx(-0.5), t.target
    # the gap with eight out-of-order rows stores no negative value at all
    issue = fp.manifest.model.marginals["__delta__issue"]
    assert all((np.asarray(fp.arrays.get(ref), dtype=float) >= 0).all()
               for ref in issue.arrays.values())


# ---------------------------------------------------------------------------------------------
# confirmed orderings, and the other modes
# ---------------------------------------------------------------------------------------------


def test_a_confirmed_ordering_is_guaranteed_not_reproduced():
    real = permits(n=6000)
    fp = Profiler(seed=0, constraints=["applied <= issue", "issue <= status"]).fit(real)
    by = {t.target: t for t in fp.manifest.model.transforms}
    # the user said so: the out-of-order rows are clamped at the fit, not modeled
    assert by["issue"].params["source"] == "confirmed" and "signed" not in by["issue"].params
    rec = next(r for r in fp.manifest.diagnostics["structure"]["applied"]
               if r["target"] == "issue")
    # the clamped rows as a stored count (ADR-0031): 2 of 6,000 here, fewer than the minimum,
    # so none; the key stays, with 0 (review item 4)
    out_of_order = int(np.sum(_gap(real, "applied", "issue") < 0))
    assert 0 < out_of_order < 10
    assert rec["clamped_rows"] == 0
    # the dependent gap is not modeled, confirmed or not: status is redrawn, not rejected
    assert "status" not in by
    [o] = fp.manifest.model.orderings
    assert (o.target, o.lower, o.source, o.constraints) == ("status", ["issue"], "confirmed",
                                                            ["user_2"])
    gen = Generator(fp)
    syn = gen.generate(6000, seed=1)
    assert (_gap(syn, "applied", "issue") >= 0).all()
    assert (_gap(syn, "issue", "status") >= 0).all()
    manifest = gen.last_manifest
    assert manifest.acceptance_rate == pytest.approx(1.0)
    assert manifest.constraints["user_1"].violations == 0
    assert manifest.constraints["user_2"].violations == 0
    assert any("redrawing 'status'" in note for note in manifest.notes)
    assert _ks(real, syn, "status") < STATUS_KS["gaussian_copula"]


def test_confirmed_mode_and_off_mode_leave_unconfirmed_orderings_alone():
    real = permits(n=6000)
    for mode in ("confirmed", "off"):
        fp = Profiler(seed=0, structure=mode).fit(real)
        assert fp.manifest.model.transforms == [] and fp.manifest.model.orderings == []
    # without the suggestion screening auto mode has nothing to act on either
    fp = Profiler(seed=0, suggest_constraints=False).fit(real)
    assert fp.manifest.model.transforms == [] and fp.manifest.model.orderings == []


def test_the_redraw_moves_less_mass_than_the_alternatives(separate, real):
    """Why rows are reflected about the bound: against a fresh draw from the truncated
    marginal the target's distribution moves less, and against pushing rows onto the bound
    there is no pile of ties."""
    joint, fp, off = separate
    marginal = marginal_from_spec(fp.manifest.model.marginals["status"], fp.arrays)
    column = fp.manifest.column("status")
    issue, status = _days(off, "issue"), _days(off, "status")
    bad = status < issue
    reflected, changed = redraw(status, issue, None, marginal, column)
    reflected = np.rint(reflected)                       # dates are written in whole days
    assert changed == bad.sum() and (reflected >= issue).all()
    assert np.array_equal(reflected[~bad], status[~bad])
    # a fresh uniform draw from the marginal truncated to [issue, max]
    h = marginal.cdf(issue[bad])
    fresh = status.copy()
    fresh[bad] = np.maximum(np.rint(marginal.ppf(
        h + (1 - h) * np.random.default_rng(0).random(int(bad.sum())))), issue[bad])
    truth = _days(real, "status")

    def ks(x):
        return stats.ks_2samp(truth, x).statistic

    assert ks(reflected) < 0.75 * ks(fresh), (joint, ks(reflected), ks(fresh))
    # pushed onto the bound every repaired row becomes a tie; reflected, hardly any does
    ties = np.mean(status == issue)
    assert np.mean(reflected == issue) - ties < 0.01
    assert np.mean(np.maximum(status, issue) == issue) - ties > 0.05


def _in_order(k: int, n: int = 6000) -> pl.DataFrame:
    """``issue = applied + gap``, gap >= 0 (half of them 0); ``k`` of the first 20 rows, which
    have a gap of 0, are made out of order by 1 to 400 days."""
    r = np.random.default_rng(0)
    applied = 14000 + r.integers(0, 6000, n)
    zero = r.random(n) < 0.5
    gap = np.where(zero, 0, np.minimum(np.ceil(r.lognormal(3.0, 1.3, n)), 3000)).astype(np.int64)
    gap[:20] = 0
    gap[:k] = -r.integers(1, 400, 20)[:k]
    return pl.DataFrame({"applied": _dates(applied), "issue": _dates(applied + gap),
                         "x": r.normal(0, 1, n)})


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_fewer_out_of_order_rows_than_the_minimum_give_the_in_order_model(policy, tmp_path):
    """1 and m - 1 out-of-order rows (ADR-0031, review items 2/3): the ordering is not signed,
    no generated gap is below 0 days (nor with none), and the stored model and the generated
    rows are those of the table with the same rows in order. What differs are statistics over
    all rows of ``issue`` (targets, association diagnostics, the gap's Spearman), which move a
    little with any row."""
    from fingerprint_diff import VOLATILE, _same, flatten

    m = {"standard": 10, "strict": 20}[policy]
    fps = {}
    for k in (0, 1, m - 1):
        fp = Profiler(policy=policy, seed=0).fit(_in_order(k))
        assert [(t.target, t.params.get("signed")) for t in fp.manifest.model.transforms] == [
            ("issue", None)], k
        syn = Generator(fp).generate(20_000, seed=1)
        assert (_gap(syn, "applied", "issue") >= 0).all(), k
        fps[k] = flatten(fp.save(tmp_path / f"k{k}.dfp")), Generator(fp).generate(5000, seed=3)
    none, rows = fps[0]
    for k in (1, m - 1):
        got, got_rows = fps[k]
        diff = [p for p in set(none) | set(got) if not VOLATILE.search(p)
                and not _same(none.get(p), got.get(p))]
        model = [p for p in diff if p.endswith(".npy") or p.startswith("manifest.json:.model")]
        assert not model, (k, sorted(model)[:10])
        assert got_rows.equals(rows), k
