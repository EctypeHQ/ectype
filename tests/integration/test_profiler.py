from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))

from synthetic_suite import SUITE  # noqa: E402

from ectype import Fingerprint  # noqa: E402
from ectype.errors import ExpressionError, ProfilingError  # noqa: E402
from ectype.profiler import Profiler  # noqa: E402


@pytest.fixture(scope="module")
def mixed():
    df, _ = SUITE["mixed_types"](3000, 11)
    return df


def test_fit_save_load(mixed, tmp_path):
    fp = Profiler(name="mixed", seed=3).fit(mixed)
    assert fp.manifest.targets.n_calibration > 0 and fp.manifest.targets.n_sealed > 0
    assert fp.manifest.model.joint is not None
    p = fp.save(tmp_path / "m.dfp")
    assert Fingerprint.load(p).content_hash() == fp.content_hash()


def test_fit_deterministic(mixed):
    a = Profiler(seed=5).fit(mixed)
    b = Profiler(seed=5).fit(mixed)
    assert a.content_hash() == b.content_hash()


def test_policy_recorded(mixed):
    fp = Profiler(policy="strict").fit(mixed)
    assert fp.manifest.disclosure_policy.profile == "strict"


def test_bad_constraint_rejected(mixed):
    with pytest.raises(ExpressionError):
        Profiler(constraints=["nonexistent_col > 0"]).fit(mixed)


def test_empty_rejected():
    import polars as pl

    with pytest.raises(ProfilingError):
        Profiler().fit(pl.DataFrame())


@pytest.mark.parametrize("kind", ["discrete", "category", "flag"])
def test_a_column_named_count_fits(kind):
    """polars names the counts of ``value_counts`` "count": a source column of that name must
    not collide with it (it failed with a DuplicateError)."""
    import numpy as np
    import polars as pl

    from ectype import Generator, validate

    r = np.random.default_rng(0)
    n = 800
    values = {"discrete": r.poisson(3, n), "category": r.choice(["a", "b", "c"], n),
              "flag": r.random(n) < 0.3}[kind]
    df = pl.DataFrame({"x": r.normal(size=n), "count": values})
    fp = Profiler(suggest_constraints=False).fit(df)
    out = Generator(fp).generate(200, seed=1)
    assert out.columns == ["x", "count"] and out.height == 200
    assert validate(fp, out).summary()
