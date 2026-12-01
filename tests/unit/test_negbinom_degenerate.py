"""A negative binomial candidate on values piled at two ends either returns with finite
parameters inside a stated range or is rejected with its reason before any quantile is asked
(ADR-0031; found by the cost run: three of 60 development-table fits never returned, a Boost
quantile at degenerate parameters, ``nbinom.ppf(1 - 1e-12, 0.003876, 5.55e-17)``).

Under a minimum above 1 the candidate is fitted on rank-only values by the likelihood censored
at their range. On a column whose rows sit on two values far apart (a zero-heavy amount with
one recurring amount), that likelihood keeps rising as ``r`` reaches its floor and the mean
grows without bound (here r 0.0136, mu 2.46e14, p 5.6e-17 before the repair). The repair
(the release review's decisions 1, 3 and 6): ``log mu`` is bounded as the Poisson's ``log lam`` is,
a refit that ends at a bound is no fit ("the censored fit did not settle inside its range"),
and ``_evaluate`` rejects any candidate whose parameters are not finite or outside their
range before any quantile. Every fit runs in a child process killed after ``TIME_LIMIT``
seconds, because the C call holds the interpreter's lock and no timer inside it stops it."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from ectype.models.marginals import (
    BetaMarginal,
    GammaMarginal,
    LognormalMarginal,
    NegBinomMarginal,
    NormalMarginal,
    PoissonMarginal,
    UniformMarginal,
)
from ectype.profiling import univariate

TIME_LIMIT = 90.0
REASON = "the censored fit did not settle inside its range"

CHILD = textwrap.dedent("""
    import json, sys, time, warnings
    import numpy as np, polars as pl
    import ectype
    from ectype.fingerprint.disclosure import rank_only, resolve_policy
    from ectype.fingerprint.schema import ColumnSchema
    from ectype.models.marginals import NegBinomMarginal
    from ectype.profiling.univariate import fit_marginal
    from ectype.rng import stream
    from ectype.types import LogicalType
    case, policy, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    r = np.random.default_rng(5)
    n = 2000
    if case == "two_piles":
        k = np.where(r.random(n) < 0.6, 0, 5000)
    elif case == "zero_and_amounts":
        k = np.where(r.random(n) < 0.7, 0, r.choice([1000, 2000, 5000, 10000], n))
    elif case == "overdispersed":
        k = r.negative_binomial(3, 0.3, n)
    else:
        k = np.where(r.random(n) < 0.5, 0, 40 + r.poisson(3, n))
    k = k.astype(np.int64)
    if mode == "errors":
        warnings.simplefilter("error")
    else:
        warnings.simplefilter("ignore")
    col = ColumnSchema(name="k", logical_type=LogicalType.DISCRETE, physical_dtype="Int64",
                       integer_valued=True)
    pol = resolve_policy(policy)
    t0 = time.perf_counter()
    if mode == "candidate":
        try:
            nb = NegBinomMarginal.fit(rank_only(k.astype(float), pol), column=col, policy=pol)
            print("params", nb.shift, nb.r, nb.mu, nb.p)
        except ValueError as exc:
            print("rejected", exc)
    elif mode == "plain":
        nb = NegBinomMarginal.fit(k.astype(float), column=col, policy=resolve_policy("research"))
        print("params", nb.shift, nb.r, nb.mu, nb.p)
    elif mode == "select":
        model, diag = fit_marginal(k.astype(float), col, pol, stream(0, "select"))
        c = diag["candidates"].get("negbinom", {})
        print("json", json.dumps({"chosen": model.kind,
                                  "negbinom": c.get("reject_reasons"),
                                  "params": getattr(model, "params", lambda: {})()}))
    elif mode == "forced":
        out = {}
        for fam in ("poisson", "negbinom", "normal", "lognormal", "gamma", "uniform", "beta"):
            model, diag = fit_marginal(k.astype(float), col, pol, stream(0, "forced"),
                                       candidates=[fam, "discrete_empirical"])
            c = diag["candidates"].get(fam, {})
            out[fam] = {"chosen": model.kind, "passed": c.get("passed"),
                        "reasons": c.get("reject_reasons")}
        print("json", json.dumps(out))
    else:
        df = pl.DataFrame({"x": r.normal(100, 15, n), "k": k})
        fp = ectype.Profiler(policy, seed=0).fit(df)
        ectype.Generator(fp).generate(200, seed=1)
        print("kind", fp.manifest.model.marginals["k"].kind)
    print("seconds", round(time.perf_counter() - t0, 2))
""")

CASES = ["two_piles", "zero_and_amounts", "zero_and_far_counts"]
POLICIES = ["standard", "strict"]


def _run(case: str, policy: str, mode: str) -> str:
    try:
        done = subprocess.run([sys.executable, "-c", CHILD, case, policy, mode],
                              capture_output=True, text=True, timeout=TIME_LIMIT)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{case} {policy} {mode}: no return within {TIME_LIMIT} s")
    assert done.returncode == 0, (case, policy, mode, done.stderr[-3000:])
    return done.stdout


def _json(out: str) -> dict:
    return json.loads(next(s for s in out.splitlines() if s.startswith("json "))[5:])


def _params(out: str) -> tuple[float, float, float, float] | None:
    line = next(s for s in out.splitlines() if s.startswith(("params", "rejected")))
    if line.startswith("rejected"):
        assert REASON in line, line
        return None
    shift, r, mu, p = (float(v) for v in line.split()[1:])
    return shift, r, mu, p


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("case", CASES)
def test_the_candidate_has_finite_parameters_in_range_or_is_rejected(case, policy):
    got = _params(_run(case, policy, "candidate"))
    if case == "two_piles":
        assert got is None                    # the censored fit ends at the bound of log mu
        return
    if got is not None:
        _, r, mu, p = got
        assert 0.0024 < r < 1.3e6 and 0.0 < mu < 1e12 and 1e-12 <= p <= 1.0 - 1e-12, got


@pytest.mark.parametrize("policy", POLICIES)
def test_the_degenerate_candidate_is_rejected_with_its_reason_and_selection_goes_on(policy):
    res = _json(_run("two_piles", policy, "select"))
    assert res["chosen"] != "negbinom", res
    assert any(REASON in s for s in res["negbinom"] or []), res


@pytest.mark.parametrize("policy", POLICIES)
def test_every_family_forced_in_turn_returns(policy):
    res = _json(_run("two_piles", policy, "forced"))
    assert set(res) == {"poisson", "negbinom", "normal", "lognormal", "gamma", "uniform",
                        "beta"}
    assert any(REASON in s for s in res["negbinom"]["reasons"] or []), res["negbinom"]


@pytest.mark.parametrize("policy", POLICIES)
def test_a_well_behaved_overdispersed_count_keeps_the_negative_binomial(policy):
    """NB(3, 0.3) on 2,000 rows: the censored refit on rank-only values stays within 15 % of
    the plain fit's r and 2 % of its mean, and the selection keeps the negative binomial."""
    plain = _params(_run("overdispersed", policy, "plain"))
    cens = _params(_run("overdispersed", policy, "candidate"))
    assert plain is not None and cens is not None
    assert cens[1] == pytest.approx(plain[1], rel=0.15), (plain, cens)
    assert cens[2] == pytest.approx(plain[2], rel=0.02), (plain, cens)
    res = _json(_run("overdispersed", policy, "select"))
    assert res["chosen"] == "negbinom", res


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("case", CASES)
def test_a_fit_of_the_column_returns_without_warnings(case, policy):
    out = _run(case, policy, "errors")
    assert "kind" in out, out


# -- the guard of ``_evaluate`` (decision 3): no quantile is asked of a candidate whose
# parameters are not finite or outside their range ----------------------------------------

BAD = [
    NegBinomMarginal(shift=0.0, r=float("nan"), mu=5.0),
    NegBinomMarginal(shift=0.0, r=2.0, mu=float("inf")),
    NegBinomMarginal(shift=0.0, r=1e-9, mu=5.0),               # below the fit's floor e^-6
    NegBinomMarginal(shift=0.0, r=2.0, mu=0.0),
    PoissonMarginal(lam=float("nan")),
    PoissonMarginal(lam=-1.0),
    NormalMarginal(mu=0.0, sigma=float("nan")),
    NormalMarginal(mu=0.0, sigma=-1.0),
    LognormalMarginal(shift=0.0, mu=float("inf"), sigma=1.0),
    GammaMarginal(loc=0.0, a=0.0, scale=1.0),
    BetaMarginal(lo=0.0, hi=1.0, a=float("nan"), b=1.0),
    UniformMarginal(lo=2.0, hi=float("nan")),
]


@pytest.mark.parametrize("model", BAD, ids=repr)
def test_evaluate_rejects_bad_parameters_before_any_quantile(model, monkeypatch):
    def no_quantile(self, u):
        raise AssertionError("a quantile was asked of a candidate with bad parameters")

    monkeypatch.setattr(type(model), "ppf", no_quantile)
    hold = np.arange(50, dtype=np.float64) % 7
    res = univariate._evaluate(model, model.kind, 200, hold)
    assert res["passed"] is False
    assert not math.isfinite(res["score"])
    assert any("parameter" in s for s in res["reject_reasons"]), res["reject_reasons"]
