"""Scenario error messages name columns and rules, never the data (ADR-0025, section 7).

A table with distinctive labels and values is fitted; every error path of ``mutate`` and
``merge`` that a fitted fingerprint can reach is triggered, and no message may contain a
planted label or a statistic the error carries in ``details``. Advice on how to fit is given
in its Python and its command-line form.
"""

from __future__ import annotations

import re

import numpy as np
import polars as pl
import pytest

from ectype.errors import ScenarioError
from ectype.profiler import Profiler
from ectype.scenarios import merge, mutate

REGIONS = ["Zorbatown", "Quexlinham", "Vamberlyx"]
CITIES = ["Plinkovar", "Drabbleton", "Yustermoor", "Kelvenwick"]
OTHER_CITIES = ["Snorvikka", "Bramblequay", "Trestlevan", "Ostwinmere"]
PLANTED = [*REGIONS, *CITIES, *OTHER_CITIES, "bank-07", "bank-11"]


def table(seed: int, n: int = 2500, cities: list[str] = CITIES) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    banks = [f"bank-{i:02d}" for i in range(30)]
    bank = rng.choice(banks, n)
    start = np.round(rng.uniform(0, 100, n), 2)
    a, b = rng.poisson(6, n), rng.poisson(4, n)
    base = np.round(rng.normal(50, 10, n), 2)
    return pl.DataFrame({
        "bank": bank, "bank_city": [cities[int(x[-2:]) % len(cities)] for x in bank],
        "region": rng.choice(REGIONS, n, p=[0.5, 0.3, 0.2]),
        "start": start, "end": np.round(start + 3.71 + rng.gamma(2.0, 2.0, n), 2),
        "a": a, "b": b, "total": a + b,
        "base": pl.Series(np.where(rng.random(n) < 0.2, np.nan, base)).fill_nan(None),
        "price": np.round(rng.lognormal(4.0, 0.3, n), 2),
    })


@pytest.fixture(scope="module")
def fitted():
    df = table(0)
    fp = Profiler(seed=0, constraints=["start <= end", "price < 400"]).fit(df)
    assert fp.manifest.model.sums and fp.manifest.model.entities
    fast = Profiler(seed=0, effort="fast").fit(df.select("region", "price", "a", "start"))
    return df, fp, fast


def _calls(fitted):
    _, fp, fast = fitted
    other = Profiler(seed=1).fit(table(1, cities=OTHER_CITIES))
    plain = Profiler(seed=1, structure="off").fit(table(1))
    yield "unknown label", lambda: mutate(fp, category_probs={"region": {"Nowhere": 0.2}})
    yield "negative gap", lambda: mutate(fp, shift={"end": -6.0}, n_sample=2000)
    yield "wrong side", lambda: mutate(fp, mean_multiplier={"end": 0.4}, n_sample=2000)
    yield "spread floor", lambda: mutate(fp, scale={"end": 0.05}, n_sample=2000)
    yield "one-column rule", lambda: mutate(fp, shift={"price": 600.0}, n_sample=2000)
    yield "correlation, wrong joint", lambda: mutate(fp, correlation={("a", "price"): 0.5})
    yield "correlation, no valid matrix", lambda: mutate(
        fast, correlation={("a", "price"): 0.99, ("a", "start"): 0.99,
                           ("price", "start"): -0.99})
    yield "computed by a sum", lambda: mutate(fp, shift={_computed(fp): 1.0})
    yield "unknown column", lambda: mutate(fp, shift={"nothere": 1.0})
    yield "merge: group tables disagree", lambda: merge([fp, other])
    yield "merge: relationship one input lacks", lambda: merge([fp, plain])
    yield "merge: schema", lambda: merge([fp, Profiler(seed=1).fit(table(1).drop("price"))])
    yield "merge: policy", lambda: merge([fp, Profiler("strict", seed=1).fit(table(1))])


def _computed(fp) -> str:
    from ectype.profiling.sums import computed_columns

    return computed_columns(fp.manifest.model.sums)[0]


def test_no_message_quotes_the_data(fitted):
    seen = []
    for what, call in _calls(fitted):
        with pytest.raises(ScenarioError) as err:
            call()
        msg = str(err.value)
        seen.append(what)
        for label in PLANTED:
            assert label not in msg, (what, label, msg)
        for key, value in err.value.details.items():
            if isinstance(value, float) and key not in ("requested",):
                for form in (f"{value:g}", f"{value:.4g}", f"{value:.1%}", f"{value:.0%}"):
                    assert not re.search(rf"(?<![\w.]){re.escape(form)}(?![\w])", msg), (
                        what, key, form, msg)
        if "Profiler(" in msg:
            assert "ectype profile" in msg, (what, msg)
    assert len(seen) == 13


def test_details_carry_what_the_message_leaves_out(fitted):
    _, fp, _ = fitted
    with pytest.raises(ScenarioError) as err:
        mutate(fp, shift={"end": -6.0}, n_sample=2000)
    d = err.value.details
    assert d["smallest_gap"] > 3.0 and 0 < d["broken_share"] < 1
    with pytest.raises(ScenarioError) as err:
        mutate(fp, category_probs={"region": {"Nowhere": 0.2}})
    assert err.value.details == {"column": "region", "label": "Nowhere"}


def test_true_and_false_are_labels_of_a_flag():
    rng = np.random.default_rng(0)
    df = pl.DataFrame({"flag": rng.random(2000) < 0.3, "x": rng.normal(size=2000)})
    fp = Profiler(seed=0).fit(df)
    r = mutate(fp, category_probs={"flag": {"true": 0.5}}, n_sample=2000)
    assert r.checks["category_probs[flag][True]"]["within_tolerance"]
