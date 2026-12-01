"""Calibration effect on a rejection-distorted dataset (M25 "done when").

The source has a hard constraint ``start <= end`` (``end = start + Gamma(0.3, 3)``) enforced by
rejection (``structure="off"``; by default the profiler would model ``end = start + delta``
instead): the Gaussian copula produces many ``start > end`` rows, and rejecting them thins the
lower tail of ``end`` (its mean/Wasserstein calibration targets fail). ``y`` has ~20% MAR
missingness driven by ``x``.

Claims checked on fresh generations (seeds never used by the calibrator), with the validator
(which may open the seal; the calibrator may not):

* calibration-target failures drop, for every fit seed;
* the sealed-target pass rate does not get worse in the mean over ten fit seeds.

The sealed claim is stated over fit seeds 0 to 9 because one seed's reading lies inside the
seed spread (decision 2 of the release review, 2026-11-30). Measured on the rented machine (job
``fixres-calib-fae0ad1``, a development record, not published), sealed pass rate after
minus before calibration, mean and sd over the ten fit seeds: data seed 1, 0.3.0 +0.0495 sd
0.0243, 0.3.2 +0.0214 sd 0.0374; data seed 4, 0.3.0 +0.0318 sd 0.0093, 0.3.2 +0.0125 sd 0.0383.
Calibration failures drop on every seed of both engines. The family lowers the effect in the
mean (a cost written in the release's cost table); the claim holds on both engines.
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
FIT_SEEDS = range(10)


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


@pytest.mark.slow
@pytest.mark.parametrize("data_seed", [1, 4])
def test_calibration_reduces_failures_without_hurting_sealed(data_seed):
    df = source(data_seed)
    assert 0.15 < df["y"].null_count() / df.height < 0.25
    diffs = []
    for fit_seed in FIT_SEEDS:
        # structure="off": the ordering is enforced by rejection, the distortion under test
        # (by default the profiler models it structurally and nothing is rejected)
        fp = Profiler(constraints=["start <= end"], seed=fit_seed, structure="off").fit(df)
        res = calibrate(fp, seed=fit_seed, time_budget_s=60)
        cal_before, sealed_before = score(fp)
        cal_after, sealed_after = score(res.fingerprint)
        print(f"\n[data_seed={data_seed} fit_seed={fit_seed}] calibration failures "
              f"{cal_before:.3f} -> {cal_after:.3f}; sealed pass rate "
              f"{sealed_before:.4f} -> {sealed_after:.4f}")

        assert res.adjustments, "the rejection distortion should trigger an adjustment"
        assert any(a.kind == "marginal_affine" and a.columns == ["end"]
                   for a in res.adjustments)
        assert res.objective_after < res.objective_before
        assert cal_after < cal_before, fit_seed
        if fit_seed == FIT_SEEDS[0]:
            for o in (fp, res.fingerprint):
                out = Generator.from_fingerprint(o).generate(2000, seed=7)
                assert (out["start"] <= out["end"]).all()
        diffs.append(sealed_after - sealed_before)
    d = np.asarray(diffs)
    print(f"[data_seed={data_seed}] sealed after - before over {d.size} fit seeds: "
          f"mean {d.mean():+.4f} sd {d.std(ddof=1):.4f}")
    assert d.mean() >= 0.0, (d.mean(), d.std(ddof=1), diffs)
