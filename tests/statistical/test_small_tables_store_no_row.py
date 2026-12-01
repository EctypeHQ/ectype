"""A table of fewer rows than the policy's minimum stores and generates no value of any row
(ADR-0031, owner's decision 1, "Small tables"; the release review's decision B of 2026-11-30).

Under a minimum ``m`` above 1 (10 under ``standard``, 20 under ``strict``) every column of a
table of fewer than ``m`` rows, full and varied as it may be, is fitted as empty (the door
release 0.3.1 made for a nearly empty column): no value is stored and each column is generated
empty. So a plant (row 0's values changed to other ordinary values) and its control store the
same file, path by path, and no generated cell holds a source value. Tables of ``m`` rows and
more are fitted as before. Under ``research`` (a minimum of 1) the values are kept, as released.

The stored probabilities of a label column whose every stored count is none were NaN (the
fallback of ``CategoricalMarginal.from_counts`` for a zero total was never reached): they are a
uniform share.
"""

from __future__ import annotations

import datetime as dt
import math
import warnings
from functools import cache

import numpy as np
import polars as pl
import pytest

import ectype

# (policy, rows): rows below the policy's minimum, the smallest table a fit takes and m - 1
SMALL = [("standard", 2), ("standard", 5), ("standard", 9), ("strict", 19)]


def _table(n: int, plant: bool) -> pl.DataFrame:
    """Five full columns of varied values: a decimal, a whole number, a label, a date and a
    boolean. The plant changes row 0's value in each column to another ordinary value."""
    r = np.random.default_rng(5)
    x = np.round(r.normal(50, 10, n), 2)
    k = r.integers(0, 40, n)
    c = r.choice(["red", "green", "blue", "amber", "violet", "teal"], n).astype(str)
    d = [dt.date(2024, 1, 1) + dt.timedelta(days=int(v)) for v in r.integers(0, 300, n)]
    b = r.random(n) < 0.5
    b[: n // 2], b[n // 2:] = True, False          # both levels present in every table
    if plant:
        x[0] = 97.13
        k[0] = 39 if k[0] != 39 else 1
        c[0] = "teal" if c[0] != "teal" else "red"
        d[0] = dt.date(2024, 12, 30)
        b[0] = not b[0]
    # (no column is named "k" or "t": the panel suggestion's own aliases, a released defect
    # under every policy that this test does not take up)
    return pl.DataFrame({"x": x, "items": k, "c": c, "d": d, "b": b})


@cache
def _fit(policy: str, n: int, plant: bool) -> ectype.Fingerprint:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ectype.Profiler(policy=policy, seed=0).fit(_table(n, plant))


def _floats(obj, out: list[float]) -> list[float]:
    if isinstance(obj, dict):
        for v in obj.values():
            _floats(v, out)
    elif isinstance(obj, (list, tuple, np.ndarray)):
        for v in obj:
            _floats(v, out)
    elif isinstance(obj, (float, np.floating)):
        out.append(float(obj))
    return out


@pytest.mark.parametrize("policy,n", SMALL)
def test_a_plant_and_its_control_store_the_same_file(tmp_path, policy, n):
    """Row 0's values changed in every column: no stored path differs."""
    from fingerprint_diff import VOLATILE, _same, flatten

    files = {}
    for plant in (True, False):
        path = tmp_path / f"{plant}.dfp"
        _fit(policy, n, plant).save(path)
        files[plant] = flatten(path)
    a, b = files[True], files[False]
    diff = sorted(key for key in set(a) | set(b)
                  if not VOLATILE.search(key) and not _same(a.get(key), b.get(key)))
    assert not diff, diff[:20]


@pytest.mark.parametrize("policy,n", SMALL)
def test_no_generated_cell_holds_a_source_value(policy, n):
    fp = _fit(policy, n, False)
    gen = ectype.Generator.from_fingerprint(fp).generate(300, seed=1)
    src = _table(n, False)
    held = {col: sorted(set(map(str, gen[col].drop_nulls().unique().to_list()))
                        & set(map(str, src[col].to_list())))
            for col in src.columns}
    assert not any(held.values()), held


@pytest.mark.parametrize("policy,n", SMALL)
def test_no_stored_parameter_is_nan(tmp_path, policy, n):
    """The label column's stored probabilities were ``[nan]`` (every stored count none)."""
    from fingerprint_diff import flatten

    fp = _fit(policy, n, False)
    for name, spec in fp.manifest.model.marginals.items():
        vals = _floats(spec.params, [])
        assert not any(math.isnan(v) for v in vals), (name, spec.kind, spec.params)
    path = tmp_path / "f.dfp"
    fp.save(path)
    nan = sorted(key for key, v in flatten(path).items()
                 if key.startswith("arrays/marginal") and isinstance(v, np.ndarray)
                 and v.dtype.kind == "f" and np.isnan(v).any())
    assert not nan, nan


@pytest.mark.parametrize("policy,n", [("standard", 5), ("strict", 19)])
def test_the_fit_warns_and_names_research(policy, n):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ectype.Profiler(policy=policy, seed=0).fit(_table(n, False))
    texts = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert any("research" in t for t in texts), texts
    # the columns are generated empty, not as one value each (that is from m to 2 m - 1 rows)
    assert any("generated empty" in t for t in texts), texts
    assert not any("as one value" in t for t in texts), texts


@pytest.mark.parametrize("policy,n", [("standard", 10), ("strict", 20)])
def test_a_table_of_m_rows_is_fitted_as_before(policy, n):
    """From ``m`` rows on nothing is emptied by this rule: the decimal column is generated
    with a value in every row (one value, by rank, below ``2 m`` rows)."""
    gen = ectype.Generator.from_fingerprint(_fit(policy, n, False)).generate(100, seed=1)
    assert gen["x"].null_count() == 0
    assert gen["items"].null_count() == 0


@pytest.mark.parametrize("n", [2, 5, 9, 19])
def test_research_keeps_the_values(n):
    """Under ``research`` the table's values are stored as released: the bounds of the decimal
    column are the source's."""
    fp = _fit("research", n, False)
    src = _table(n, False)
    col = {c.name: c for c in fp.manifest.columns}["x"]
    assert col.min_value == pytest.approx(float(src["x"].min()))
    assert col.max_value == pytest.approx(float(src["x"].max()))


def test_a_label_partition_of_no_stored_count_has_finite_probabilities():
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.models.marginals import CategoricalMarginal

    m = CategoricalMarginal.from_counts(np.array(["a", "b", "c"]), np.zeros(3),
                                        resolve_policy("standard"))
    assert np.isfinite(m.probs).all() and m.probs.sum() == pytest.approx(1.0)
