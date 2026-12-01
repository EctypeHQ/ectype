"""Inward rounding at a hard bound (``a0e17dc``) is a rule for files the new engine writes
under a minimum above 1 (ADR-0031: a file written earlier keeps the numbers it was written
with; ``research`` stays bit for bit with the released 0.3.0).

The fit marks the encoding of a column whose marginal stores a hard bound with
``params["inward"] = True``, under a minimum above 1 only. A file without the mark (written by
an earlier engine, or under ``research``) is decoded as before: the old file
``tests/compat/fingerprints/0.5.0/time-of-day.dfp`` generated, from ``a0e17dc`` on, one of its
200 rows (seed 1) with a start pulled back onto the stored upper bound of its marginal
(``test_old_files_generate_as_before[0.5.0/time-of-day.dfp]``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.models.base import marginal_from_spec
from ectype.models.encoding import MixedEncoder
from ectype.models.marginals import hard_bounds

OLD = Path(__file__).resolve().parents[1] / "compat" / "fingerprints" / "0.5.0" / "time-of-day.dfp"


def _marginals(fp) -> dict:
    return {c: marginal_from_spec(s, fp.arrays) for c, s in fp.manifest.model.marginals.items()}


def _columns(fp) -> list:
    plan = ectype.Generator(fp).plan
    return [plan.schema_of(c) for c in plan.feature_columns]


def _table() -> pl.DataFrame:
    r = np.random.default_rng(3)
    n = 600
    return pl.DataFrame({"x": r.normal(100, 15, n),
                         "k": np.where(r.random(n) < 0.1, 0, r.poisson(8, n)).astype(np.int64)})


@pytest.mark.parametrize("policy, marked", [("research", False), ("standard", True),
                                            ("strict", True)])
def test_the_fit_marks_inward_rounding_under_a_minimum_above_one_only(policy, marked):
    fp = ectype.Profiler(policy, seed=0).fit(_table())
    model = fp.manifest.model
    marg = _marginals(fp)
    bounded = [c for c, s in model.encodings.items()
               if c in marg and s.kind in ("pit", "randomized_pit")
               and hard_bounds(marg[c]) is not None]
    assert bounded, "the table must have a column with a hard bound"
    for c, s in model.encodings.items():
        if c in bounded:
            assert s.params.get("inward", False) is marked, (c, s.params)
        else:
            assert "inward" not in s.params, (c, s.params)


def test_an_encoding_without_the_mark_decodes_as_before():
    fp = ectype.Profiler("standard", seed=0).fit(_table())
    model = fp.manifest.model
    marg, cols = _marginals(fp), _columns(fp)
    specs = {c: s.model_copy(deep=True) for c, s in model.encodings.items()}
    enc = MixedEncoder.from_specs(specs, marg, cols, fp.arrays)
    assert any(getattr(c, "inward", False) for c in enc._codecs)
    for s in specs.values():
        s.params.pop("inward", None)
    old = MixedEncoder.from_specs(specs, marg, cols, fp.arrays)
    assert not any(getattr(c, "inward", False) for c in old._codecs)


def test_the_old_time_of_day_file_keeps_a_start_beyond_its_stored_bound():
    """What the released engine generates from that file: 1 of 200 rows (seed 1) has a start
    beyond the stored upper bound of the start's marginal (the time-of-day step placed it
    there; the old engine did not round it back)."""
    fp = ectype.load(OLD)
    model = fp.manifest.model
    assert not any("inward" in s.params for s in model.encodings.values())
    marg = _marginals(fp)
    df = ectype.Generator.from_fingerprint(fp).generate(200, seed=1)
    beyond = 0
    for c, s in model.encodings.items():
        if c not in df.columns or s.kind not in ("pit", "randomized_pit"):
            continue
        hb = hard_bounds(marg[c])
        if hb is None or df[c].dtype not in (pl.Datetime("us"), pl.Datetime("ms"),
                                             pl.Datetime("ns")):
            continue
        us = df[c].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy().astype(float)
        beyond += int(np.count_nonzero((us > hb[1]) | (us < hb[0])))
    assert beyond == 1
