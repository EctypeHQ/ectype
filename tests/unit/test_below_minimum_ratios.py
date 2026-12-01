"""Ratio families (``profiling/ratios.py``) under ADR-0031's detectors' readings.

R1: fewer than ``m`` negative values of a column, beside at least ``m`` that are not, no longer
remove it from the candidates (``p10``: one negative replicate removed the family of eight). A
negative member's rows are none for its ratio (no ratio is fitted on them) and are generated as
the family generates. The allowance of a member present without its base is the larger of its
stray share and ``m - 1`` rows. R3: the rows and distinct values of a candidate, and the rows a
member shares with its base, hold with ``m - 1`` rows taken away. R6: the reasons quote stored
counts, and one text for none and for fewer than ``m`` rows.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum_b import POLICIES, fit, generated, ks, minimum, rand_rows

N = 2000
_FACTORS = [0.7, 1.0, 1.3]


def _table(k: int, how: str, n: int = N) -> pl.DataFrame:
    """A base weight ``w`` and eight replicates ``r1``..``r8`` = ``w`` times a factor of
    0.7, 1 or 1.3. ``how``: ``negative`` (k values of ``r1`` negated, the plant), ``empty``
    (those cells of ``r1`` empty), ``none`` (the control, unchanged)."""
    r = np.random.default_rng(101)
    w = np.round(np.exp(r.normal(3, 0.6, n)), 2)
    cols: dict[str, np.ndarray] = {"w": w}
    for j in range(1, 9):
        cols[f"r{j}"] = np.round(w * r.choice(_FACTORS, n), 2)
    rows = rand_rows(n, k)
    if how == "negative":
        cols["r1"][rows] *= -1
    elif how == "empty":
        cols["r1"][rows] = np.nan
    return pl.DataFrame({**cols, "noise": np.random.default_rng(3).normal(0, 1, n)})


def _family(fp) -> tuple:
    m = fp.manifest.model_dump(mode="json")
    ratios = [s for s in m["model"].get("sums", []) if s.get("mode") == "ratio"]
    diag = (m.get("diagnostics") or {}).get("ratios")
    return ratios, diag


def _on_grid(g: pl.DataFrame) -> tuple[int, float]:
    w = g["w"].cast(pl.Float64).to_numpy()
    r1 = g["r1"].cast(pl.Float64).to_numpy()
    ok = np.isfinite(w) & np.isfinite(r1) & (w > 0)
    q = np.round(r1[ok] / w[ok], 2)
    return int((r1[np.isfinite(r1)] < 0).sum()), float(np.mean(np.isin(q, _FACTORS)))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_a_few_negative_values_leave_the_family(policy, which):
    k = ks(policy)[0 if which == "one" else 1]
    fp, fc = fit(policy, _table(k, "negative")), fit(policy, _table(k, "none"))
    family, _ = _family(fc)
    assert len(family) == 8 and {s["parts"][0] for s in family} == {f"r{j}" for j in range(1, 9)}
    assert _family(fp) == _family(fc)
    negatives, share = _on_grid(generated(fp))
    assert negatives == 0
    assert share > 0.9 and abs(share - _on_grid(generated(fc))[1]) < 0.05


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_the_negative_rows_are_none_for_the_ratio(policy, which):
    """The plant against the rows with ``r1`` empty (what the ratio reads the negative rows
    as): the ratio's hidden column, its model and the joint model are equal."""
    k = ks(policy)[0 if which == "one" else 1]
    fp, fe = fit(policy, _table(k, "negative")), fit(policy, _table(k, "empty"))
    pm, em = fp.manifest.model, fe.manifest.model
    latent = "__ratio__r1"
    assert pm.marginals[latent].model_dump() == em.marginals[latent].model_dump()
    pa = fp.arrays.get(pm.marginals[latent].arrays[next(iter(pm.marginals[latent].arrays))])
    ea = fe.arrays.get(em.marginals[latent].arrays[next(iter(em.marginals[latent].arrays))])
    assert np.array_equal(pa, ea)
    assert pm.encodings.get(latent) == em.encodings.get(latent)


@pytest.mark.parametrize("policy", POLICIES)
def test_two_m_negative_values_remove_the_member(policy):
    family, _ = _family(fit(policy, _table(2 * minimum(policy), "negative")))
    assert "r1" not in {s["parts"][0] for s in family}


def _pair(missing_base: int, n: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """A base and a member of ``n`` rows, the base empty on ``missing_base`` rows where the
    member is present."""
    r = np.random.default_rng(7)
    w = np.round(np.exp(r.normal(3, 0.6, n)), 2)
    t = np.round(w * r.choice(_FACTORS, n), 2)
    w[rand_rows(n, missing_base)] = np.nan
    return w, t


def _why(policy: str, base: np.ndarray, part: np.ndarray) -> str | None:
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.profiling.ratios import _member
    from ectype.profiling.structure import gap_dependence

    return _member(base, part, 0, "t", gap_dependence, resolve_policy(policy))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_a_member_present_without_its_base_on_fewer_than_m_rows_is_kept(policy, which):
    """R1: the allowance is the larger of the stray share (5 of 1,000 rows) and m - 1."""
    k = ks(policy)[0 if which == "one" else 1]
    assert _why(policy, *_pair(k)) is None
    assert _why(policy, *_pair(0)) is None


@pytest.mark.parametrize("policy", POLICIES)
def test_the_reason_quotes_a_stored_count(policy):
    """R6: 3m + 1 rows without their base are quoted as the stored 3m."""
    m = minimum(policy)
    why = _why(policy, *_pair(3 * m + 1))
    assert why == f"present without its base on {3 * m} row(s)"


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("n", ["below m", "m to 2m - 1"])
def test_the_support_side_small_tables_decide_as_before(policy, n):
    """Fewer than m rows, or m to 2m - 1: no family, as at c64073c (a family needs 50 rows)."""
    m = minimum(policy)
    size = m - 1 if n == "below m" else 2 * m - 1
    for how in ("negative", "none"):
        assert _family(fit(policy, _table(1, how)[:size]))[0] == []
