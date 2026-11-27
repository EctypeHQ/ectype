"""Calibration effect on a rejection-distorted dataset (M25 "done when").

The source has a hard constraint ``start <= end`` (``end = start + Gamma(0.3, 3)``) enforced by
rejection (``structure="off"``; by default the profiler would model ``end = start + delta``
instead): the Gaussian copula produces many ``start > end`` rows, and rejecting them thins the
lower tail of ``end`` (its mean/Wasserstein calibration targets fail). ``y`` has ~20% MAR
missingness driven by ``x``.

Claims checked on fresh generations (seeds never used by the calibrator), with the validator
(which may open the seal; the calibrator may not):

* calibration-target failures drop;
* the sealed-target pass rate does not get worse.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.calibration import calibrate
from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.validation.validator import validate

N = 10_000
FRESH_SEEDS = range(100, 108)


def source(seed: int, n: int = N) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    start = r.normal(50, 10, n)
    end = start + r.gamma(0.3, 3.0, n)
    x = r.normal(0, 1, n) + 0.03 * (start - 50)
    y = 0.6 * x + 0.8 * r.normal(size=n)
    p_missing = 1 / (1 + np.exp(-(1.5 * x - 1.9)))          # MAR on x, ~20%
    y = np.where(r.random(n) < p_missing, np.nan, y)
    return pl.DataFrame({"start": start, "end": end, "x": x, "y": y}).with_columns(
        pl.col("y").fill_nan(None))


def score(fp) -> tuple[float, float]:
    """(mean calibration-target failures, pooled sealed pass rate) over fresh generations."""
    gen = Generator.from_fingerprint(fp)
    cal_fail, sealed_pass, sealed_n = [], 0, 0
    for s in FRESH_SEEDS:
        rep = validate(fp, gen.generate(N, seed=s), include_multivariate=False)
        cal_fail.append(rep.sections["calibration"].n_failed)
        sealed_pass += rep.sections["sealed"].n_passed
        sealed_n += rep.sections["sealed"].n
    return float(np.mean(cal_fail)), sealed_pass / sealed_n


@pytest.mark.parametrize("data_seed", [1, 4])
def test_calibration_reduces_failures_without_hurting_sealed(data_seed):
    df = source(data_seed)
    assert 0.15 < df["y"].null_count() / df.height < 0.25
    # structure="off": the ordering is enforced by rejection, the distortion under test (by
    # default the profiler models it structurally and nothing is rejected)
    fp = Profiler(constraints=["start <= end"], seed=0, structure="off").fit(df)

    res = calibrate(fp, seed=0, time_budget_s=60)
    cal_before, sealed_before = score(fp)
    cal_after, sealed_after = score(res.fingerprint)

    print(f"\n[data_seed={data_seed}] {res.summary()}")
    print(f"[data_seed={data_seed}] fresh generations (n={N}, {len(FRESH_SEEDS)} seeds): "
          f"calibration failures {cal_before:.3f} -> {cal_after:.3f}; "
          f"sealed pass rate {sealed_before:.4f} -> {sealed_after:.4f}")

    assert res.adjustments, "the rejection distortion should trigger an adjustment"
    assert any(a.kind == "marginal_affine" and a.columns == ["end"] for a in res.adjustments)
    assert res.objective_after < res.objective_before
    assert cal_after < cal_before
    assert sealed_after >= sealed_before
    for o in (fp, res.fingerprint):
        out = Generator.from_fingerprint(o).generate(2000, seed=7)
        assert (out["start"] <= out["end"]).all()
