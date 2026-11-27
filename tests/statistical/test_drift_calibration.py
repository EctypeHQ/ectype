"""Calibration of the fingerprint drift decision (``ectype.compare``).

Claims checked with fingerprints fitted by ``Profiler`` on independent samples:

* **false positives** - two fingerprints of independent samples of the *same* mixed-type
  population (numeric, integer, skewed, categorical, boolean and partly-missing columns; about
  100 matched targets) are flagged as drifted in at most 1 in 20 comparisons at the standard
  sensitivity, at 2000 and 10000 rows, with the profiler seed varying. ``K`` fingerprints of
  independent samples per size give ``K (K - 1) / 2`` comparisons (pairs share fingerprints,
  so they are not independent of each other, but every pair compares two independent
  samples);
* **power and localisation** - a mean shift of 0.3 sd on one column, a correlation change of
  0.3 on one pair and a new category holding 10% of rows are each detected in at least 90% of
  comparisons, and the drift is attributed to the right columns.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.comparison import compare
from ectype.profiler import Profiler

pytestmark = pytest.mark.slow

SIZES = (2000, 10_000)
K_PER_SIZE = 5              # 10 same-population comparisons per size, 20 in all
N_POWER = 10                # per scenario
RHO = 0.5


def population(n: int, seed: int, *, shift: float = 0.0, rho: float = RHO,
               new_category: float = 0.0) -> pl.DataFrame:
    """A mixed-type population; the keywords inject drift into specific columns."""
    r = np.random.default_rng(seed)
    z = r.standard_normal((n, 5))
    x0 = z[:, 0]
    x1 = rho * x0 + np.sqrt(1 - rho ** 2) * z[:, 1]
    lat = 0.4 * x0 + np.sqrt(1 - 0.16) * z[:, 2]
    income = np.round(np.exp(10 + 0.5 * lat), 2)
    visits = np.round(5 * z[:, 3] + 50 + 5 * shift)                 # sd 5; shift in sd units
    seg = np.array(["a", "b", "c", "d"])[np.digitize(0.6 * lat + 0.8 * z[:, 4],
                                                      [-0.8, 0.0, 0.9])]
    if new_category > 0:
        seg = np.where(r.random(n) < new_category, "e", seg)
    member = r.random(n) < 1 / (1 + np.exp(-(x1 - 0.3)))
    wait = r.gamma(2.0, 1.5, n)
    df = pl.DataFrame({"x0": x0, "x1": x1, "income": income, "visits": visits, "seg": seg,
                       "member": member, "wait": wait})
    miss = pl.Series(r.random(n) < 0.1)
    return df.with_columns(pl.when(miss).then(None).otherwise(pl.col("wait")).alias("wait"))


def fit(df: pl.DataFrame, seed: int):
    return Profiler(seed=seed, name="population").fit(df)


@pytest.fixture(scope="module")
def references():
    """``{size: [fp, ...]}``: fingerprints of independent samples, profiler seed varying."""
    return {n: [fit(population(n, 10_000 + 100 * j + i), seed=i + 7 * j)
                for i in range(K_PER_SIZE)] for j, n in enumerate(SIZES)}


def test_false_positive_rate_same_population(references):
    flagged, worst = [], []
    for n in SIZES:
        for ref, cand in combinations(references[n], 2):
            rep = compare(ref, cand)
            assert not rep.schema_changed and not rep.inconclusive
            assert len(rep.targets) > 100
            flagged.append(rep.drifted)
            worst.append(max(r.ratio for r in rep.targets))
    rate = float(np.mean(flagged))
    print(f"\nsame-population drift rate {sum(flagged)}/{len(flagged)}; "
          f"max distance/tolerance per comparison {np.round(worst, 2).tolist()}")
    assert rate <= 1 / 20 + 1e-9, (flagged, worst)


SCENARIOS = {
    "mean_shift": (dict(shift=0.3), {"visits"}),
    "correlation": (dict(rho=RHO + 0.3), {"x0", "x1"}),
    "new_category": (dict(new_category=0.10), {"seg"}),
}


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_power_and_localisation(references, scenario):
    kwargs, culprits = SCENARIOS[scenario]
    detected = localised = 0
    for i in range(N_POWER):
        n = SIZES[i % 2]
        ref = references[n][(i // 2) % K_PER_SIZE]
        cand = fit(population(n, 20_001 + 2 * i, **kwargs), seed=200 + i)
        rep = compare(ref, cand)
        detected += rep.drifted
        if scenario == "correlation":
            top = set(rep.drifted_pairs[0]) if rep.drifted_pairs else set()
            ok = top == culprits and set(rep.drifted_columns) <= culprits
        else:
            ok = bool(rep.drifted_columns) and rep.drifted_columns[0] in culprits
            if scenario == "new_category":       # not only the schema: the frequencies moved
                ok = ok and "univariate.frequencies:seg" in {r.id for r in rep.drifted_targets}
        localised += ok
    print(f"\n{scenario}: detected {detected}/{N_POWER}, localised {localised}/{N_POWER}")
    assert detected >= 0.9 * N_POWER
    assert localised >= 0.9 * N_POWER
