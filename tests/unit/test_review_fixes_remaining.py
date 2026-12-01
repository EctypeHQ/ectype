"""Regressions for the last round of review findings: rare-level re-identification through
pair targets, numeric-string round trips, natural event counts, non-finite LLM drafts and
permutation-gated DCR privacy indicators."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.targets import build_targets
from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.profiling.structural import profile_structure

PAIR_FAMILIES = ("bivariate.", )


def _singleton_table(n: int = 500) -> tuple[pl.DataFrame, float]:
    rng = np.random.default_rng(0)
    flag = np.zeros(n, bool)
    flag[17] = True
    x = np.round(rng.normal(50, 10, n), 2)
    x[17] = 81.37
    return pl.DataFrame({"flag": flag, "city": rng.choice(["A", "B"], n), "x": x}), 81.37


# ---- 1. rare-level re-identification ----------------------------------------------------------

def test_singleton_flag_cannot_be_reidentified_from_pair_targets() -> None:
    df, secret = _singleton_table()
    fp = Profiler("strict", seed=0).fit(df)
    targets = fp.calibration.targets + fp.open_seal().targets
    pair = [t for t in targets if t.metric.startswith(PAIR_FAMILIES) and "flag" in t.columns]
    assert pair == []                     # no pearson/spearman/MI/... touching the singleton
    by_id = {t.id: t for t in targets}
    assert "bivariate.pearson:flag|x" not in by_id
    # the attack of the review repro: x1 = mean + r * sd * sqrt(n - 1), with r unavailable
    ms = by_id["univariate.mean_std:x"].value
    r = by_id.get("bivariate.pearson:flag|x")
    recovered = ms["mean"] + (r.value if r else 0.0) * ms["std"] * math.sqrt(df.height - 1)
    assert abs(recovered - secret) > 10.0
    # one True is fewer than the minimum: none, so the flag is stored as the constant it then
    # is and has no target at all (ADR-0031)
    assert fp.manifest.column("flag").role == "constant"
    assert not [t for t in targets if "flag" in t.columns]


def test_rare_level_rule_keeps_safe_columns_and_research_policy() -> None:
    rng = np.random.default_rng(1)
    n = 400
    cat = rng.choice(["a", "b", "c"], n).astype(object)
    cat[:3] = ["r1", "r2", "r3"]          # pooled mass 3 < 10: rare
    big_pool = rng.choice(["a", "b"], n).astype(object)
    big_pool[:30] = [f"z{i}" for i in range(30)]   # 30 singletons, pooled mass 30 >= 10: safe
    df = pl.DataFrame({"rare": cat.astype(str), "pooled": big_pool.astype(str),
                       "flag": rng.random(n) < 0.5, "x": rng.normal(size=n)})
    cols = profile_structure(df, policy="standard")
    calib, sealed = build_targets(df, cols, "standard", seed=0)
    ts = calib.targets + sealed.targets
    # ADR-0031: the three rare labels are none for the pair metrics (their pool is below the
    # minimum, so they have no code): "rare" takes part in pair targets like any column, and
    # its pair statistics are those of the table without the three rows' labels
    assert any(set(t.columns) == {"rare", "x"} for t in ts)
    assert any(set(t.columns) == {"pooled", "x"} for t in ts)
    assert any(set(t.columns) == {"flag", "x"} for t in ts)
    from ectype.validation.metrics.base import METRICS
    blanked = df.with_columns(pl.when(pl.int_range(pl.len()) < 3).then(None)
                              .otherwise(pl.col("rare")).alias("rare"))
    by = {c.name: c for c in cols}
    ratio = METRICS.get("bivariate.correlation_ratio")()
    pol = Profiler("standard").policy
    pair = [by["rare"], by["x"]]
    assert ratio.measure(df, pair, pol) == ratio.measure(blanked, pair, pol)
    assert not any(lab in str(t.value) for t in ts for lab in ("r1", "r2", "r3"))
    # research policy (support 1) stores everything, as before
    df2, _ = _singleton_table()
    c2, s2 = build_targets(df2, profile_structure(df2, policy="research"), "research", seed=0)
    assert any(t.id == "bivariate.pearson:flag|x" for t in c2.targets + s2.targets)


def test_missing_rate_not_stored_for_a_handful_of_nulls() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=300).tolist()
    x[5] = None
    y = rng.normal(size=300).tolist()
    for i in range(0, 300, 10):
        y[i] = None                       # 30 nulls: stored
    df = pl.DataFrame({"x": x, "y": y})
    cols = profile_structure(df, policy="standard")
    calib, _ = build_targets(df, cols, "standard", seed=0)
    # one empty cell is fewer than the minimum: none, so the rate is built for every column
    # and is 0 for x (ADR-0031: a target that exists only for some columns would tell)
    by = {t.id: t for t in calib.targets}
    assert by["univariate.missing_rate:x"].value == 0.0
    assert by["univariate.missing_rate:y"].value == pytest.approx(0.1)


# ---- 2. numeric strings ------------------------------------------------------------------------

def test_numeric_strings_round_trip_through_generator() -> None:
    rng = np.random.default_rng(0)
    n = 400
    a = rng.integers(0, 100, n)
    b = np.round(rng.normal(50, 10, n), 1)
    c = np.round(rng.uniform(1, 99, n), 1)
    df = pl.DataFrame({
        "a": [None if i % 37 == 0 else str(v) for i, v in enumerate(a)],
        "b": [str(v) for v in b],
        # 16 "N/A" (at least the minimum: fewer would be none, ADR-0031)
        "c": ["N/A" if i % 25 == 0 else f"{v}%" for i, v in enumerate(c)],
    })
    fp = Profiler(seed=0).fit(df)
    pat = {col.name: col.pattern for col in fp.manifest.columns}
    assert pat == {"a": "numeric_parse", "b": "numeric_parse", "c": "numeric_parse:%"}
    out = Generator(fp).generate(500, seed=1)
    assert out.schema == {"a": pl.String, "b": pl.String, "c": pl.String}
    av = out["a"].drop_nulls().to_list()
    assert av and all(s.lstrip("-").isdigit() for s in av)       # no "12.0"
    assert out["a"].null_count() > 0                              # nulls stay null
    assert all(s.endswith("%") and float(s[:-1]) == float(s[:-1]) for s in
               out["c"].drop_nulls().to_list())
    assert out["c"].null_count() > 0
    assert all(len(s.split(".")[-1]) == 1 for s in out["b"].to_list())   # source decimals
    # the generated strings parse back to the fitted distribution
    from ectype.io.values import column_to_values
    cb = {col.name: col for col in fp.manifest.columns}
    vb = column_to_values(out["b"], cb["b"])
    vc = column_to_values(out["c"], cb["c"])
    assert abs(np.nanmean(vb) - 50) < 2 and abs(np.nanmean(vc) - 50) < 6
    from ectype.validation.validator import validate
    rep = validate(fp, out)
    assert rep.calibration.n_passed >= rep.calibration.n - 1


# ---- 3. natural event counts -------------------------------------------------------------------

def _events(n_ent: int, per_day: float, days: int, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_ent):
        t = 0.0
        while True:
            t += rng.exponential(86400 / per_day)
            if t >= days * 86400:
                break
            rows.append((f"u{e}", dt.datetime(2024, 1, 1) + dt.timedelta(seconds=t),
                         float(rng.gamma(2, 10))))
    return pl.DataFrame(rows, schema=["user", "ts", "amount"], orient="row").sort("ts")


@pytest.mark.parametrize("entity_col", [None, "user"])
def test_natural_event_count_with_several_entities(entity_col: str | None) -> None:
    from ectype.temporal.pipeline import generate_temporal

    ev = _events(4, 20.0, 40)
    tcfg = {"time_col": "ts"} if entity_col is None else {"time_col": "ts",
                                                          "entity_col": entity_col}
    fp = Profiler(seed=0, temporal=tcfg).fit(ev)
    # the source rate is 4 x 20 = 80 events/day in total; several entities must not multiply
    # it (they used to: about n_entities times too many rows). Averaged over seeds because a
    # fitted self-exciting process makes single windows overdispersed.
    heights = [generate_temporal(fp, start=dt.datetime(2024, 3, 1), periods=20, freq="1d",
                                 n_entities=4, count_policy="natural", seed=s).height
               for s in range(3)]
    expected = 4 * 20.0 * 20
    assert abs(np.mean(heights) - expected) <= 0.10 * expected, heights


# ---- 5. non-finite LLM drafts ------------------------------------------------------------------

def test_llm_drafts_reject_non_finite_numbers() -> None:
    from ectype.llm.authoring import ScenarioDraft

    rng = np.random.default_rng(0)
    fp = Profiler(seed=0).fit(pl.DataFrame({"x": rng.normal(10, 2, 300),
                                            "y": rng.normal(size=300),
                                            "g": rng.choice(["a", "b", "c"], 300)}))

    class Fixed:
        name = "fixed"

        def __init__(self, reply: str) -> None:
            self.reply = reply

        def complete(self, req: object) -> str:
            return self.reply

    for reply in ['{"target":"mutate","mutate":{"mean_multiplier":{"x": NaN}}}',
                  '{"target":"mutate","mutate":{"shift":{"x": Infinity}}}',
                  '{"target":"mutate","mutate":{"scale":{"x": -Infinity}}}',
                  '{"target":"mutate","mutate":{"missing_rate":{"x": NaN}}}',
                  '{"target":"mutate","mutate":{"category_probs":{"g": {"a": NaN}}}}',
                  '{"target":"mutate","mutate":{"correlation":[["x","y",NaN]]}}',
                  '{"target":"mutate","mutate":{"drift":{"x": {"shift": Infinity}}}}']:
        d = ScenarioDraft.from_text("x", fp, provider=Fixed(reply))
        assert not d.valid
        assert any("not a finite number" in e for e in d.errors), d.errors
    spec = ('{"target":"spec","spec":{"columns":[{"name":"x","type":"continuous",'
            '"distribution":"normal","params":{"mean":NaN,"std":1}}]}}')
    d = ScenarioDraft.from_text("x", None, provider=Fixed(spec), target="spec")
    assert not d.valid and any("not a finite number" in e for e in d.errors)


# ---- 6. DCR indicators gated by a permutation null ---------------------------------------------

def test_dcr_indicators_gated_on_permutation_null() -> None:
    from ectype.privacy.attacks import run_privacy_suite

    def pop(n: int, seed: int) -> pl.DataFrame:
        r = np.random.default_rng(seed)
        return pl.DataFrame({"a": r.normal(size=n), "b": r.normal(size=n),
                             "c": r.normal(size=n)})

    flagged = 0
    runs = 60
    for s in range(runs):
        rep = run_privacy_suite(pop(60, 100 + s), pop(60, 5000 + s), pop(60, 2 + 7 * s),
                                seed=s, n_bootstrap=100)
        assert rep.dcr.closer_share_null is not None and rep.dcr.median_ratio_null is not None
        flagged += rep.risk_level != "low"
    assert flagged <= 6                   # about 5% expected (Bonferroni over 4 indicators)
    # a real leak is still flagged by both DCR indicators
    train = pop(300, 1)
    noisy = train.with_columns(pl.col("a") + 0.01)
    leak = run_privacy_suite(noisy, train, pop(300, 3), seed=0, n_bootstrap=100)
    ind = leak.indicators()
    assert ind["closer_to_train_share"] is not None and ind["dcr_median_ratio"] is not None
    assert leak.risk_level == "high"
    assert {"closer_share_null", "median_ratio_null"} <= set(leak.dcr.to_dict())


# ---- 4. joint="auto" selects by generated-data fidelity ----------------------------------------

def _mixture_frame(n: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    means = np.array([[0.0, 0.0], [5.0, 5.0], [-4.0, 6.0]])
    lab = rng.choice(3, n, p=[0.5, 0.3, 0.2])
    xy = means[lab] + rng.standard_normal((n, 2)) * 0.8
    ch = np.where(rng.random(n) < 0.7, lab, rng.choice(3, n))
    return pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1],
                         "channel": np.array(["web", "store", "phone"])[ch]})


def test_joint_auto_scores_candidates_on_calibration_targets_and_energy() -> None:
    fp = Profiler(seed=1, joint="auto").fit(_mixture_frame(3000, 0))
    sel = fp.diagnostics["marginal_selection"]["__joint_selection__"]
    assert sel["method"] == "calibration_targets+energy"
    assert set(sel["models"]) == {"chain_copula", "gaussian_copula", "gaussian_mixture_copula",
                                  "vine_copula", "forest_copula"}
    assert all("calibration_passed" in v for v in sel["models"].values())
    # the selection starts from the default model (the chain copula, ADR-0015) and keeps it on
    # mixture data: the Gaussian and vine copulas miss the clusters, and no model beats it
    assert sel["baseline"] == "chain_copula"
    assert sel["chosen"] == fp.manifest.model.joint.kind == "chain_copula"
    assert sel["models"]["chain_copula"]["energy"] < 0.2 * sel["models"]["gaussian_copula"][
        "energy"]
    assert not any(v.get("eligible") for v in sel["models"].values())
    # Gaussian-copula data: a parametric copula passes clearly more calibration targets than
    # the trees and replaces them, and it is the exact model an explicit joint= fit produces
    # (drawn through a Cholesky factor: multivariate_normal goes through an SVD whose result,
    # and so the sample, differs between LAPACK builds)
    rng = np.random.default_rng(3)
    chol = np.linalg.cholesky(np.array([[1, .6, .3], [.6, 1, .2], [.3, .2, 1]]))
    e = rng.standard_normal((3000, 3))
    z = np.stack([e @ chol[i] for i in range(3)], axis=1)
    df = pl.DataFrame({"a": z[:, 0], "b": np.exp(z[:, 1]), "c": z[:, 2] ** 3})
    auto = Profiler(seed=1, joint="auto").fit(df)
    chosen = auto.manifest.model.joint.kind
    assert chosen in {"gaussian_copula", "gaussian_mixture_copula", "vine_copula"}
    scores = auto.diagnostics["marginal_selection"]["__joint_selection__"]["models"]
    assert scores[chosen]["eligible"] and scores[chosen]["gain"] > 0
    explicit = Profiler(seed=1, joint=chosen).fit(df)
    a = Generator(auto).generate(200, seed=2)
    b = Generator(explicit).generate(200, seed=2)
    assert a.equals(b)


def test_association_diagnostics_have_no_pair_of_a_singleton_flag():
    import json as _json

    import numpy as _np
    import polars as _pl

    from ectype.profiler import Profiler

    r = _np.random.default_rng(0)
    n = 500
    flag = _np.zeros(n, dtype=bool)
    flag[0] = True
    df = _pl.DataFrame({"flag": flag, "x": r.normal(50, 10, n), "y": r.normal(0, 1, n)})
    fp = Profiler(policy="strict").fit(df)
    # one True of 500 is fewer than the minimum: none, so the flag is the constant it is
    # stored as and takes part in no pair (ADR-0031); nothing names it as left out either
    assert fp.manifest.column("flag").role == "constant"
    blob = _json.dumps(fp.diagnostics.get("associations", {}))
    assert '"flag"' not in blob and "excluded_rare_level_columns" not in blob
