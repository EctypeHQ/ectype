"""LLM spec authoring (M35): drafts are parsed, validated through the scenario/authoring
paths, never see rows and never execute until ``apply``. No network calls."""

from __future__ import annotations

import json
import sys
from functools import partial

import numpy as np
import polars as pl
import pytest

from ectype.errors import ScenarioError
from ectype.llm import (
    AnthropicProvider,
    PromptRequest,
    ProviderError,
    RuleBasedProvider,
    ScenarioDraft,
    extract_json,
    manifest_summary,
    provider_from_env,
    validate_spec,
)
from ectype.profiler import Profiler as _Profiler

#: These tests are about scenario drafts that change correlations and missing rates, which act on the
#: correlation matrix of a Gaussian copula: they fit that model by name (the default
#: joint model is the chain copula, ADR-0015).
Profiler = partial(_Profiler, joint="gaussian_copula")

def _df(n: int = 1200, seed: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    income = np.exp(rng.normal(10.3, 0.4, n))
    return pl.DataFrame({
        "income": income,
        "age": rng.integers(18, 80, n),
        "spend": income * 0.1 + rng.normal(0, 150, n),
        "segment": rng.choice(["alpha", "beta", "gamma"], n, p=[0.5, 0.3, 0.2]),
    })


@pytest.fixture(scope="module")
def data() -> pl.DataFrame:
    return _df()


@pytest.fixture(scope="module")
def fp(data):
    return Profiler(seed=0).fit(data)


class FakeProvider:
    """Records exactly what a provider would receive and returns a canned reply."""

    name = "fake"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.requests: list[PromptRequest] = []

    def complete(self, request: PromptRequest) -> str:
        self.requests.append(request)
        return self.reply


# ---------------------------------------------------------------------------------------------
# rule-based parsing
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "expected"), [
    ("increase income by 10%", {"mean_multiplier": {"income": 1.1}}),
    ("Decrease spend by 25%.", {"mean_multiplier": {"spend": 0.75}}),
    ("set missing rate of age to 5%", {"missing_rate": {"age": 0.05}}),
    ("set the missing rate of age to 0.05", {"missing_rate": {"age": 0.05}}),
    ("correlation between income and age to 0.5", {"correlation": [["income", "age", 0.5]]}),
    ("shift age by 2", {"shift": {"age": 2.0}}),
    ("increase age by 3", {"shift": {"age": 3.0}}),
    ("scale spend by 1.5", {"scale": {"spend": 1.5}}),
    ("set share of beta in segment to 40%", {"category_probs": {"segment": {"beta": 0.4}}}),
    ("increase income by 10% and set missing rate of age to 5%",
     {"mean_multiplier": {"income": 1.1}, "missing_rate": {"age": 0.05}}),
])
def test_rule_based_drafts_parse(fp, text, expected):
    d = ScenarioDraft.from_text(text, fp, provider=RuleBasedProvider())
    assert d.target == "mutate"
    assert d.errors == [], d.errors
    assert d.valid
    assert d.payload == expected
    assert d.diff, "a valid draft carries a human-readable diff"
    assert not d.applied


def test_draft_diff_and_snippet(fp):
    d = ScenarioDraft.from_text("increase income by 10% and correlation between income and "
                                "spend to 0.3", fp)
    text = d.diff_text()
    assert "income: mean" in text and "corr(income, spend)" in text
    assert "nothing has been executed" in text
    snip = d.python_snippet()
    assert "mutate(fp" in snip and "('income', 'spend'): 0.3" in snip
    kw = d.mutate_kwargs()
    assert kw["correlation"] == {("income", "spend"): 0.3}
    payload = d.to_dict()
    json.dumps(payload)                     # JSON-safe for the API
    assert payload["valid"] and payload["applied"] is False


# ---------------------------------------------------------------------------------------------
# rejection with reasons
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "needle"), [
    ("increase foo by 10%", "unknown column 'foo'"),
    ("set missing rate of age to 150%", "must be in [0, 1)"),
    ("correlation between income and age to 1.5", "strictly inside (-1, 1)"),
    ("set share of delta in segment to 10%", "label 'delta' does not exist"),
    ("decrease income by 150%", "must be > 0"),
    ("scale segment by 2", "cannot shift or scale"),
    ("make everything better", "could not interpret"),
])
def test_invalid_drafts_rejected_with_reasons(fp, text, needle):
    d = ScenarioDraft.from_text(text, fp)
    assert not d.valid
    assert any(needle in e for e in d.errors), d.errors
    assert "REJECTED" in d.diff_text()
    with pytest.raises(ScenarioError, match="invalid draft"):
        d.apply(fp)


def test_impossible_correlations_rejected(fp):
    reply = json.dumps({"target": "mutate", "mutate": {"correlation": [
        ["income", "spend", 0.95], ["spend", "age", 0.95], ["income", "age", -0.95]]}})
    d = ScenarioDraft.from_text("contradictory", fp, provider=FakeProvider(reply))
    assert not d.valid
    assert any("correlation" in e and ("infeasible" in e or "cannot be reached" in e)
               for e in d.errors), d.errors


def test_llm_output_structure_is_validated(fp):
    bad = {"target": "mutate", "mutate": {"shift": {"income": 1}, "seed": 3},
           "rows": [[1, 2, 3]], "extra": 1}
    d = ScenarioDraft.from_text("x", fp, provider=FakeProvider(json.dumps(bad)))
    joined = " | ".join(d.errors)
    assert "record-like keys ['rows']" in joined
    assert "unknown mutate parameter(s) ['seed']" in joined
    assert "unknown output keys ['extra']" in joined
    assert not d.valid

    d = ScenarioDraft.from_text("x", fp, provider=FakeProvider("I cannot help with that."))
    assert not d.valid and "no JSON object" in d.errors[0]


def test_spec_drafts_validated():
    good = {"name": "people", "columns": [
        {"name": "income", "type": "numeric", "dist": "lognormal", "mu": 10, "sigma": 0.5},
        {"name": "age", "type": "numeric", "dist": "normal", "mean": 40, "sd": 10},
        {"name": "tier", "type": "categorical", "probs": {"a": 0.7, "b": 0.3}}],
        "correlations": [{"columns": ["income", "age"], "rho": 0.4}],
        "constraints": ["age >= 18"]}
    reply = json.dumps({"target": "spec", "spec": good, "explanation": "new table"})
    d = ScenarioDraft.from_text("a people table", None, provider=FakeProvider(reply))
    assert d.target == "spec" and d.valid, d.errors
    assert any("column income" in x["text"] for x in d.diff)
    assert "build_from_spec" in d.python_snippet()

    norm, errs = validate_spec({**good, "constraints": ["nope > 1"]})
    assert errs and "nope" in errs[0]
    _, errs = validate_spec({**good, "correlations": [["income", "age", 0.99],
                                                      ["age", "tier", 0.99],
                                                      ["income", "tier", -0.99]]})
    assert errs and "contradictory" in errs[0]
    _, errs = validate_spec({**good, "rows": [{"income": 1}]})
    assert errs and "never rows" in errs[0]
    _, errs = validate_spec({"columns": [{"name": "x", "type": "numeric", "dist": "normal",
                                          "mu": 0, "sigma": -1}]})
    assert errs


# ---------------------------------------------------------------------------------------------
# privacy: what the provider receives
# ---------------------------------------------------------------------------------------------


def test_prompt_payload_contains_no_rows(fp, data):
    fake = FakeProvider(json.dumps({"target": "mutate", "mutate": {"shift": {"age": 1}}}))
    ScenarioDraft.from_text("shift age by one year", fp, provider=fake)
    assert len(fake.requests) == 1
    req = fake.requests[0]
    blob = json.dumps({"system": req.system, "user": req.user_message(),
                       "context": req.context}, default=str)
    # only schema-level keys
    assert set(req.context) == {"dataset", "columns", "constraints", "suggested_constraints",
                                "derived", "joint_model", "temporal"}
    for c in req.context["columns"]:
        assert set(c) <= {"name", "type", "role", "modeled", "labels"}
    seg = next(c for c in req.context["columns"] if c["name"] == "segment")
    assert sorted(seg["labels"]) == ["alpha", "beta", "gamma"]
    # no source values, no targets
    for v in data["income"].head(200).to_list() + data["spend"].head(200).to_list():
        assert repr(float(v)) not in blob
        assert f"{v:.6g}" not in blob
    ctx = json.dumps(req.context)
    assert "calibration" not in ctx and "sealed" not in ctx and "target" not in ctx
    assert req.target == "auto"


def test_apply_is_never_automatic(fp, monkeypatch):
    import ectype.authoring as authoring
    import ectype.scenarios as scenarios

    calls: list[str] = []
    monkeypatch.setattr(scenarios, "mutate", lambda *a, **k: calls.append("mutate"))
    monkeypatch.setattr(authoring, "build_from_spec", lambda *a, **k: calls.append("build"))
    d = ScenarioDraft.from_text("increase income by 10%", fp)
    assert d.valid and not d.applied and calls == []
    d.to_dict()
    d.diff_text()
    assert calls == []
    d.apply(fp)
    assert calls == ["mutate"] and d.applied


@pytest.mark.slow
def test_apply_runs_mutate(fp):
    d = ScenarioDraft.from_text("increase income by 10%", fp)
    res = d.apply(fp, n_sample=1000)
    assert res.ok
    assert res.fingerprint.manifest.provenance.lineage[-1]["op"] == "mutate"


def test_apply_refuses_other_fingerprint(fp):
    other = Profiler(seed=1).fit(_df(600, seed=9))
    d = ScenarioDraft.from_text("increase income by 10%", fp)
    with pytest.raises(ScenarioError, match="not the fingerprint"):
        d.apply(other)


# ---------------------------------------------------------------------------------------------
# providers
# ---------------------------------------------------------------------------------------------


def test_extract_json_is_robust():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": {"b": "}"}}\n```\nDone.') == {"a": {"b": "}"}}
    assert extract_json('prefix {"target": "mutate"} suffix') == {"target": "mutate"}
    with pytest.raises(ProviderError):
        extract_json("no json here")
    with pytest.raises(ProviderError):
        extract_json("[1, 2]")


def test_provider_from_env():
    assert isinstance(provider_from_env({}), RuleBasedProvider)
    p = provider_from_env({"ECTYPE_LLM_PROVIDER": "anthropic", "ECTYPE_LLM_MODEL": "m-x"})
    assert isinstance(p, AnthropicProvider) and p.model == "m-x"


def test_anthropic_provider_lazy_import_and_key(monkeypatch, fp):
    monkeypatch.delenv("ECTYPE_LLM_MODEL", raising=False)
    assert AnthropicProvider().model == "claude-opus-5-5"
    monkeypatch.setitem(sys.modules, "anthropic", None)          # SDK not installed
    with pytest.raises(ImportError, match=r"ectype-data\[llm\]"):
        AnthropicProvider().complete(PromptRequest("t", "auto", {}, "sys"))


def test_anthropic_provider_with_fake_client(fp, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")

    class Block:
        type = "text"
        text = '```json\n{"target": "mutate", "mutate": {"missing_rate": {"age": 0.1}}}\n```'

    class Resp:
        stop_reason = "end_turn"
        content = [Block()]

    seen: dict = {}

    class Messages:
        def create(self, **kw):
            seen.update(kw)
            return Resp()

    class Client:
        messages = Messages()

    prov = AnthropicProvider(client=Client())
    d = ScenarioDraft.from_text("set the null rate of age to 10%", fp, provider=prov)
    assert d.valid and d.payload == {"missing_rate": {"age": 0.1}}
    assert seen["model"] == "claude-opus-5-5"
    assert "sk-test-not-real" not in repr(prov) and "sk-test" not in json.dumps(seen,
                                                                                 default=str)
    assert "JSON Schema" in seen["system"]


def test_manifest_summary_without_fingerprint():
    assert manifest_summary(None) == {"fingerprint": None}
