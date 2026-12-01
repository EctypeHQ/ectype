"""When a parametric family replaces the observed values (ADR-0031; the NOAA loss).

Under a minimum above 1 every marginal candidate is scored on held-out values brought in by
rank (the ``m - 1`` most extreme values on each side decide nothing). That rule stays. What it
took away with it was the refusal of a family whose support misses held-out values: on a
trending monthly series (NOAA's shape) a uniform that the KS floor lets through, and that
``research`` refuses because a held-out value lies outside it, replaced the observed values
under ``standard`` and ``strict``.

* (i) A fabricated column of that shape keeps the observed values' family under ``standard``
  and ``strict`` as it does under ``research``: a strict expected failure from K0 on (the KS
  floor taken back; the price of K0, an item of 0.4).
* (ii) The acceptance rule reads rank-only values: a twin of the column in which fewer rows
  than the minimum sit at an extreme magnitude gives the stored file of its tail control (the
  same rows just beyond the other rows' extreme), path by path.

Fabricated rows only. The count family's side of the same rule is
``test_marginal_selection.py::test_count_family_must_fit_as_well_as_the_observed_shares``.
"""

from __future__ import annotations

import functools

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.profiling.univariate import KS_PVALUE_MIN

MINIMUM = {"standard": 10, "strict": 20}
ROWS = 660                       # 55 years of months
FIT_SEED = 5                     # a split whose held-out rows hold the series' extreme
SUPPORT = "zero likelihood on held-out values (support mismatch)"


def _trend(seed: int) -> np.ndarray:
    """A monthly series with an accelerating trend and a yearly cycle, two decimals."""
    r = np.random.default_rng([seed, 18])
    t = np.arange(ROWS)
    trend = 315.0 + 0.085 * t + 0.0000595 * t * t
    cycle = 3.0 * np.sin(2 * np.pi * (t % 12) / 12.0) + 0.8 * np.sin(4 * np.pi * (t % 12) / 12.0)
    return np.round(trend + cycle + r.normal(0.0, 0.25, ROWS), 2)


@functools.cache
def _fit(policy: str, seed: int) -> ectype.Fingerprint:
    return ectype.Profiler(policy=policy, seed=FIT_SEED).fit(
        pl.DataFrame({"average": _trend(seed)}))


def _selection(fp: ectype.Fingerprint) -> tuple[str, dict]:
    diag = fp.diagnostics["marginal_selection"]["average"]
    assert diag["chosen"] == fp.manifest.model.marginals["average"].kind
    return diag["chosen"], diag["candidates"]


# -- (i) the family is the one research keeps ---------------------------------------------------

@pytest.mark.parametrize("seed", [0, 4])
def test_under_research_the_uniform_passes_the_ks_floor_and_misses_a_held_out_value(seed):
    """The shape: under ``research`` the uniform passes the KS floor and is refused for one
    reason, a held-out value outside its support; the observed values are kept."""
    kind, cands = _selection(_fit("research", seed))
    assert kind == "empirical"
    assert cands["uniform"]["ks_pvalue"] >= KS_PVALUE_MIN
    assert cands["uniform"]["reject_reasons"] == [SUPPORT]
    assert not any(c["parametric"] and c["passed"] for c in cands.values())


@pytest.mark.xfail(strict=True, reason="a family brought in by rank is accepted at KS p 0.01, as "
                   "in 0.3.1, so the uniform (p 0.03 to 0.04 here) replaces the observed "
                   "values; open in 0.3.2, see ADR-0031, 'Open places'")
@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("seed", [0, 4])
def test_a_trending_column_keeps_the_observed_values_as_under_research(policy, seed):
    """Brought in by rank, no held-out value is outside the uniform and it passes the KS floor
    (p 0.03 to 0.04 on these tables): the observed values are kept all the same, as under
    ``research``.

    A strict expected failure from 0.3.2 on (the decision for 0.3.2: the
    KS floor of 0.05 is out). Measured on the box at ``febbeb2f`` (job
    k0-suite-febbeb2, and k0-files-t3t8-febbeb2 at 3 and 8 threads): the uniform is accepted
    at KS p 0.0356 / 0.0354 (seed 0, ``standard`` / ``strict``) and 0.0325 / 0.0408 (seed 4)
    where ``research`` keeps ``empirical``: the NOAA loss, the price of K0."""
    kind, cands = _selection(_fit(policy, seed))
    uniform = cands["uniform"]
    assert uniform["ks_pvalue"] >= KS_PVALUE_MIN                 # the shape, not the rule
    assert kind == _selection(_fit("research", seed))[0] == "empirical", (
        kind, uniform.get("ks_pvalue"), uniform.get("mean_loglik"),
        uniform.get("reject_reasons"))


# -- (ii) the rule reads rank-only values: the tail control -------------------------------------

def _twin(k: int, far: float, control: bool) -> pl.DataFrame:
    """The column with ``k`` rows at ``far``, or (``control``) the same rows just beyond the
    other rows' extreme on that side: the tail control."""
    v = _trend(0)
    rows = np.sort(np.random.default_rng(7).permutation(ROWS)[:k])
    rest = np.delete(v, rows)
    if control:
        v[rows] = float(rest.max()) + 0.01 if far > 0 else float(rest.min()) - 0.01
    else:
        v[rows] = far
    return pl.DataFrame({"average": v})


def _file(tmp_path, name: str, df: pl.DataFrame, policy: str):
    from fingerprint_diff import flatten

    path = tmp_path / f"{name}.dfp"
    ectype.Profiler(policy=policy, seed=FIT_SEED).fit(df).save(path)
    return flatten(path)


def _diff(a: dict, b: dict) -> list[str]:
    from fingerprint_diff import VOLATILE, _same

    return sorted(k for k in set(a) | set(b) if not VOLATILE.search(k)
                  and not k.startswith("diagnostics/quality.json") and not _same(a.get(k), b.get(k)))


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("far", [1e6, -1e6])
def test_rows_at_an_extreme_magnitude_give_the_file_of_their_tail_control(tmp_path, policy, far):
    """Fewer rows than the minimum at a far value: the family, its acceptance and every stored
    number are those of the same rows just beyond the other rows' extreme."""
    m = MINIMUM[policy]
    for k in (1, m - 1):
        plant = _file(tmp_path, "far", _twin(k, far, False), policy)
        control = _file(tmp_path, "near", _twin(k, far, True), policy)
        assert not _diff(plant, control), (k, _diff(plant, control)[:10])
