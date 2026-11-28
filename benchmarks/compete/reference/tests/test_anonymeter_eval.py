"""Plumbing of anonymeter_eval.py on a tiny fabricated table.

Runs in the anonymeter environment only (it needs the ``anonymeter`` package)::

    .venv-anonymeter/Scripts/python -m pytest benchmarks/compete/reference/tests \\
        -p no:cacheprovider -o addopts="" -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("anonymeter")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anonymeter_eval as ae  # noqa: E402


def _table(n: int, seed: int) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    age = r.integers(18, 90, n)
    income = np.round(r.lognormal(10, 0.5, n), 2)
    return pd.DataFrame({
        "age": age,
        "city": r.choice(["a", "b", "c", "d", None], n),
        "income": income,
        "owner": r.random(n) < 0.4,
        "label": np.where(income > 25000, ">25K", "<=25K"),
        "hours": np.round(r.normal(40, 8, n), 1),
        "tenure": np.round(r.exponential(5, n), 2),
    })


def test_harmonise_kinds_and_nulls() -> None:
    a, b = _table(20, 1), _table(10, 2).astype({"age": "float64"})
    a.loc[0, "city"] = None
    out = ae.harmonise({"a": a, "b": b})
    assert list(out["b"].columns) == list(a.columns)
    assert out["a"]["age"].dtype == "float64" and out["b"]["age"].dtype == "float64"
    assert out["a"]["city"].dtype == object and out["a"]["city"][0] == ae.NA_LABEL
    assert set(out["a"]["owner"]) <= {"True", "False"}
    with pytest.raises(ValueError, match="lacks columns"):
        ae.harmonise({"a": a, "b": b.drop(columns=["city"])})


def test_helpers() -> None:
    t = ae.harmonise({"t": _table(200, 3)})["t"]
    assert ae.link_columns(list(t.columns))[1] == ["label", "hours", "tenure"]
    assert ae.is_regression(t, "income") and not ae.is_regression(t, "label")
    assert ae.link_columns(["a", "b", "c", "d", "e"]) == (["a", "b", "c"], ["d", "e"])


def test_evaluate_is_deterministic_and_orders_references() -> None:
    train, control = _table(600, 4), _table(300, 5)
    fresh = _table(600, 6)
    kw = {"secret": "label", "n_attacks": 100, "n_targets": 150, "seed": 0, "n_jobs": 1}
    copy = ae.evaluate(train, control, train, **kw)
    again = ae.evaluate(train, control, train, **kw)
    clean = ae.evaluate(train, control, fresh, **kw)
    for key in ("singling_out", "linkability", "inference"):
        for rec in (copy, clean):
            r = rec[key]
            assert 0.0 <= r["ci"][0] <= r["risk"] <= r["ci"][1] <= 1.0
        assert copy[key]["risk"] == again[key]["risk"]
    # the training rows themselves leak; fresh draws from the same population do not
    assert copy["linkability"]["risk"] > clean["linkability"]["risk"]
    assert copy["inference"]["risk"] > clean["inference"]["risk"]
    assert copy["singling_out"]["risk"] > clean["singling_out"]["risk"]
    assert clean["inference"]["secret"] == "label" and not clean["inference"]["regression"]
    assert clean["n_train"] == 600 and clean["n_control"] == 300
