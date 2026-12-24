"""Conditioning columns at fit (ADR-0030 section 7.1, plan step 2): the internal
``Profiler._fit(df, conditioning=...)``.

A column that is given at generation (a season position, an entity's level, a lag) is an input
of the fit: it leads the chain order, its trees are stumps, and no structural step computes,
redraws or moves it. Two fabricated row frames show why: on a frame of entity levels the
functional detector makes one level a step function of another (breakpoints at entity
levels), and on a daily panel that starts on 1 January the day of the year becomes a
difference transform of the position in the window.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.errors import ProfilingError
from ectype.generation.generator import Generator
from ectype.models.encoding import MISSING_PREFIX
from ectype.profiler import Profiler

#: keys of the diagnostics records that name a column a structural step computes, redraws,
#: moves or reads from a key
_COMPUTED = ("column", "target", "attribute", "attributes", "members", "parts")
_DETECTORS = ("functions", "structure", "copies", "sums", "ratios", "entities", "calendars",
              "intraday", "coordinates")


def _levels_frame(n_ent: int = 60, n_periods: int = 50, seed: int = 0) -> pl.DataFrame:
    """A row frame of a weekly panel: the week of the year, two entity levels (a mean and a
    size band of it, one value per entity), the lag of ``a``, and the row's own ``a``, ``b``."""
    rng = np.random.default_rng(seed)
    lvl = np.exp(rng.normal(5, 0.8, n_ent))
    band = np.searchsorted(np.quantile(lvl, [0.2, 0.4, 0.6, 0.8]), lvl) + 1.0
    e = np.repeat(np.arange(n_ent), n_periods)
    t = np.tile(np.arange(n_periods), n_ent)
    woy = (t % 52) + 1
    a = np.round(lvl[e] * np.exp(rng.normal(0, 0.2, e.size)
                                 + 0.1 * np.sin(2 * np.pi * woy / 52)))
    lag = np.where(t > 0, np.roll(a, 1), np.nan)
    b = rng.poisson(3 + band[e])
    return pl.DataFrame({"cal_woy": woy, "lvl_a": lvl[e], "lvl_band": band[e], "lag_a": lag,
                         "a": a, "b": b}).with_columns(pl.col("lag_a").fill_nan(None))


def _days_frame(n_ent: int = 20, n_periods: int = 300, seed: int = 0) -> pl.DataFrame:
    """A row frame of a daily panel from 1 January: the position in the window, the weekday
    and the day of the year (the position plus one), the lag of ``y``, the row's ``y`` and a
    weekend flag (a function of the weekday, which a conditioning column may be the base of)."""
    rng = np.random.default_rng(seed)
    e = np.repeat(np.arange(n_ent), n_periods)
    t = np.tile(np.arange(n_periods), n_ent)
    day = pl.date_range(pl.date(2023, 1, 1), pl.date(2023, 10, 27), eager=True)
    assert day.len() == n_periods
    doy = day.dt.ordinal_day().to_numpy()[t]
    dow = day.dt.weekday().to_numpy()[t]
    weekend = (dow >= 6).astype(np.int64)
    y = rng.poisson(np.exp(rng.normal(1, 0.5, n_ent))[e] * (1 + 0.3 * weekend))
    lag = np.where(t > 0, np.roll(y, 1), np.nan)
    return pl.DataFrame({"cal_t": t, "cal_dow": dow, "cal_doy": doy, "lag_y": lag, "y": y,
                         "weekend": weekend}).with_columns(pl.col("lag_y").fill_nan(None))


LEVELS = ["cal_woy", "lvl_a", "lvl_band", "lag_a"]
DAYS = ["cal_t", "cal_dow", "cal_doy", "lag_y"]


def _fit(df: pl.DataFrame, conditioning: list[str] | None = None, **kw):
    p = Profiler(seed=1, joint="chain_copula", suggest_temporal=False, **kw)
    return p._fit(df, conditioning=conditioning or ())


@pytest.fixture(scope="module")
def levels() -> tuple[pl.DataFrame, object, object]:
    df = _levels_frame()
    return df, _fit(df), _fit(df, LEVELS)


@pytest.fixture(scope="module")
def days() -> tuple[pl.DataFrame, object, object]:
    df = _days_frame()
    return df, _fit(df), _fit(df, DAYS)


def _structured(fp) -> dict[str, set[str]]:
    """Per detector, the columns its applied or enforced records compute, redraw, move or
    read from a key."""
    out: dict[str, set[str]] = {}
    for name in _DETECTORS:
        diag = fp.manifest.diagnostics.get(name) or {}
        for key in ("applied", "enforced"):
            for rec in diag.get(key) or []:
                for k in _COMPUTED:
                    v = rec.get(k)
                    for c in ([v] if isinstance(v, str) else v or []):
                        out.setdefault(name, set()).add(str(c))
    return out


def _given(fp, names: list[str]) -> list[str]:
    cols = fp.manifest.model.joint.params["columns"]
    return [c for c in cols if c in names
            or (c.startswith(MISSING_PREFIX) and c[len(MISSING_PREFIX):] in names)]


def test_an_entity_level_is_never_the_target_of_a_function(levels):
    _, plain, fill = levels
    # the fixture: without conditioning the size band is a step function of the level, with
    # breakpoints at entity levels (section 7.1)
    found = plain.manifest.diagnostics["functions"]["applied"]
    assert any(r["column"] == "lvl_band" and r["base"] == "lvl_a" for r in found)
    for name, cols in _structured(fill).items():
        assert not cols & set(LEVELS), (name, cols)


def test_a_day_of_the_year_is_never_the_target_of_a_transform(days):
    _, plain, fill = days
    # the fixture: without conditioning the day of the year is the position plus a modelled
    # gap, and the weekday a periodic function of the position
    applied = plain.manifest.diagnostics["structure"]["applied"]
    assert any(r["target"] in ("cal_doy", "cal_t") and r["kind"] == "difference"
               for r in applied)
    assert any(r["column"] == "cal_dow"
               for r in plain.manifest.diagnostics["functions"]["applied"])
    for name, cols in _structured(fill).items():
        assert not cols & set(DAYS), (name, cols)
    # a conditioning column stays a possible base: the weekend flag is computed from one
    fns = fill.manifest.diagnostics["functions"]["applied"]
    assert any(r["column"] == "weekend" and r["base"] in DAYS for r in fns)


@pytest.mark.parametrize("which", ["levels", "days"])
def test_the_conditioning_columns_are_the_prefix_of_the_order(request, which):
    df, _, fp = request.getfixturevalue(which)
    names = LEVELS if which == "levels" else DAYS
    joint = fp.manifest.model.joint
    given = _given(fp, names)
    assert set(names) <= set(given)                    # each a latent column of the chain
    assert any(c.startswith(MISSING_PREFIX) for c in given)         # the lag's indicator
    order = joint.params["order"]
    assert set(order[:len(given)]) == set(given)
    assert sorted(joint.params["conditioning"]) == sorted(given)
    chain = Generator(fp).joint
    assert chain.prefix_of(given) == len(given)
    for c in given:                                    # stumps: one leaf each
        j = chain.columns.index(c)
        t0, t1 = int(chain.col_trees[j]), int(chain.col_trees[j + 1])
        assert int(chain.tree_offsets[t1] - chain.tree_offsets[t0]) == 1


def test_conditioning_is_refused_where_it_cannot_hold():
    df = _levels_frame(n_ent=20, n_periods=20)
    with pytest.raises(ProfilingError, match="chain_copula"):
        Profiler(seed=1, joint="gaussian_copula", suggest_temporal=False)._fit(
            df, conditioning=["lvl_a"])
    with pytest.raises(ProfilingError, match="chain_copula"):
        Profiler(seed=1, effort="fast", suggest_temporal=False)._fit(df, conditioning=["lvl_a"])
    with pytest.raises(ProfilingError, match="not a column"):
        _fit(df, ["nope"])
    with pytest.raises(ProfilingError, match="more than once"):
        _fit(df, ["lvl_a", "lvl_a"])
    with pytest.raises(ProfilingError, match="not modelled as a feature"):
        _fit(df, ["a"], derived={"a": "lvl_a * 1"})


def test_without_conditioning_the_fit_is_the_public_fit(levels):
    df, plain, _ = levels
    again = Profiler(seed=1, joint="chain_copula", suggest_temporal=False).fit(df)
    assert again.content_hash() == plain.content_hash()
    assert "conditioning" not in plain.manifest.model.joint.params
