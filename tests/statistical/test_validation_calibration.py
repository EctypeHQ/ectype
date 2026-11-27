"""Calibration of the validator's sealed verdict (multiplicity control).

Oracle check: validating a *fresh real sample* of the source population (what a perfect
generator would produce) against the fingerprint must fail in at most about 1 run in 20 at the
standard sensitivity, although each of its ~25 sealed targets is checked against a ~95%
tolerance. A clearly distorted sample must still fail.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.profiler import Profiler
from ectype.validation.validator import validate

pytestmark = pytest.mark.slow

N_RUNS = 20


def source(n: int, seed: int, *, distort: bool = False) -> pl.DataFrame:
    """Identifier, numeric with 10% nulls, Poisson count, categorical, boolean, gamma."""
    rng = np.random.default_rng(seed)
    a = rng.normal(10, 2, size=n)
    a = np.where(rng.random(n) < 0.1, np.nan, a)
    x = rng.gamma(2, 3, size=n)
    probs = [0.6, 0.2, 0.2] if distort else [1 / 3, 1 / 3, 1 / 3]
    if distort:
        x = x * 1.4
    return pl.DataFrame({
        "id": np.arange(100, 100 + n),
        "a": pl.Series(a).fill_nan(None),
        "b": rng.poisson(3, size=n).astype(np.int64),
        "c": rng.choice(["x", "y", "z"], n, p=probs),
        "d": rng.random(n) > 0.5,
        "x": x,
    })


@pytest.fixture(scope="module")
def fingerprints():
    return [Profiler(seed=s).fit(source(2000, 100 + s)) for s in range(N_RUNS)]


def test_oracle_sample_passes(fingerprints):
    failed = []
    for s, fp in enumerate(fingerprints):
        rows = 2000 if s % 2 else 20_000
        rep = validate(fp, source(rows, 500 + s), include_multivariate=False)
        assert rep.structural_passed and not rep.hard_violations
        if not rep.passed:
            failed.append((s, [r.id for r in rep.sealed_failures]))
    print(f"\noracle failed {len(failed)}/{N_RUNS}: {failed}")
    assert len(failed) <= N_RUNS / 20, failed


def test_distorted_sample_fails(fingerprints):
    caught = sum(not validate(fp, source(2000, 900 + s, distort=True),
                              include_multivariate=False).passed
                 for s, fp in enumerate(fingerprints))
    print(f"\ndistorted sample failed {caught}/{N_RUNS}")
    assert caught >= 0.9 * N_RUNS
