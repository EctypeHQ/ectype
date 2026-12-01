"""The count minimum the shared tolerance rule reads during a fit (ADR-0031).

``tolerance.MINIMUM`` is set by ``Profiler.fit`` to the policy's count minimum and reset
afterwards: a fit that raises leaves nothing set, a fit inside another sees its own policy and
gives the outer one back, and outside a fit ``judge`` behaves as before. No detector of a fit
runs in a thread or process pool (only generation does, ``generation/parallel.py``), so the
value needs no copying into one.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.errors import ProfilingError
from ectype.profiling import tolerance


def _table(n: int = 2000, broken: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    start = rng.integers(0, 1000, n)
    end = start + rng.integers(1, 50, n)
    end[:broken] = start[:broken] - 5
    x = rng.normal(0, 1, n).tolist()
    for i in range(broken):
        x[i * 7] = None
    return pl.DataFrame({"start": start, "end": end, "x": x})


def test_outside_a_fit_judge_is_unchanged():
    assert tolerance.MINIMUM.get() == 1
    assert tolerance.judge(3, 1000).tier == "stray"
    assert tolerance.judge(3, 1000).exceptions == 3
    assert tolerance.judge(0, 1000).tier == "exact"


def test_a_fit_sets_the_minimum_and_resets_it(monkeypatch):
    from ectype.profiling import structural

    seen: list[int] = []
    real = structural.profile_structure

    def spy(*args, **kwargs):              # the first step of a fit that reads the table
        seen.append(tolerance.MINIMUM.get())
        return real(*args, **kwargs)

    monkeypatch.setattr(structural, "profile_structure", spy)
    ectype.Profiler(policy="standard", seed=0).fit(_table())
    assert seen and set(seen) == {10}
    seen.clear()
    ectype.Profiler(policy="strict", seed=0).fit(_table())
    assert set(seen) == {20}
    seen.clear()
    ectype.Profiler(policy="research", seed=0).fit(_table())
    assert set(seen) == {1}
    assert tolerance.MINIMUM.get() == 1


def test_a_fit_that_raises_leaves_no_minimum():
    with pytest.raises(ProfilingError):
        ectype.Profiler(policy="strict", seed=0).fit(pl.DataFrame({"a": [1]}))
    assert tolerance.MINIMUM.get() == 1


def test_a_fit_inside_a_fit_sees_its_own_policy():
    token = tolerance.MINIMUM.set(20)            # as an outer strict fit would
    try:
        fp = ectype.Profiler(policy="research", seed=0).fit(_table())
        assert tolerance.MINIMUM.get() == 20     # the outer value is given back
    finally:
        tolerance.MINIMUM.reset(token)
    # the inner research fit saw a minimum of 1: its three empty cells are stored as they are
    x = next(c for c in fp.manifest.columns if c.name == "x")
    assert x.null_fraction == pytest.approx(3 / 2000)
    assert tolerance.MINIMUM.get() == 1
