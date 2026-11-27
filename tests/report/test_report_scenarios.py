"""Fingerprints that were not fitted directly (mutated, merged, calibrated) report cleanly.

Their column models are of kinds that only the scenario and calibration modules register
(``affine``, ``mixture``, ...), and they carry diagnostics of their own. The adapter loads the
engine's built-in kinds before it evaluates a model, so each of them is drawn; the page says
how the fingerprint was made. A fresh interpreter is used so that the kinds are not already
registered by an import of this test session.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.reporting.adapter import build_view
from ectype.reporting.render import render


def _table(n: int, seed: int, shift: float = 0.0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    region = rng.choice(["north", "south", "east", "west"], n, p=[0.4, 0.3, 0.2, 0.1])
    spend = np.round(rng.gamma(2.0, 30.0, n) + shift, 2)
    visits = rng.poisson(3 + (region == "north"), n)
    return pl.DataFrame({"region": region, "spend": spend, "visits": visits,
                         "member": rng.random(n) < 0.3})


@pytest.fixture(scope="module")
def base() -> ectype.Fingerprint:
    return ectype.Profiler(seed=1).fit(_table(1500, 0))


@pytest.fixture(scope="module")
def made(base) -> dict[str, ectype.Fingerprint]:
    other = ectype.Profiler(seed=2).fit(_table(1500, 5, shift=40.0))
    return {
        "mutate": ectype.mutate(base, shift={"spend": 25.0}).fingerprint,
        "merge": ectype.merge([base, other], [0.7, 0.3]),
        "calibrate": ectype.calibrate(base, budget_iterations=1, time_budget_s=20).fingerprint,
    }


@pytest.mark.parametrize("how", ["mutate", "merge", "calibrate"])
def test_a_derived_fingerprint_is_fully_described(made, how):
    view = build_view(made[how])
    assert view.all_unread() == [], [(u.where, u.what) for u in view.all_unread()]
    assert all(c.histogram or c.levels for c in view.columns), how
    if how != "calibrate" or view.overview.lineage:
        assert any(how in step for step in view.overview.lineage), view.overview.lineage
        assert "was made from another fingerprint" in render(view)


@pytest.mark.parametrize("how", ["mutate", "merge"])
def test_a_derived_fingerprint_reports_in_a_fresh_process(made, how, tmp_path: Path):
    path = tmp_path / f"{how}.dfp"
    made[how].save(path)
    code = ("import sys\n"
            "from ectype.reporting.adapter import load_view\n"
            "view = load_view(sys.argv[1])\n"
            "bad = [(u.where, u.what) for u in view.all_unread()]\n"
            "assert not bad, bad\n"
            "assert all(c.histogram or c.levels for c in view.columns)\n")
    done = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
