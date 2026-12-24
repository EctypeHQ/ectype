"""The finer rules of ADR-0029 (item 3 of the second stage), planted on fabricated tables."""

from __future__ import annotations

import numpy as np

from ectype.fingerprint import disclosure as D
from ectype.fingerprint.support import Support


def _shifted_units(n_units: int = 20, rows: int = 60, seed: int = 0, spread: float = 2.5
                   ) -> tuple[np.ndarray, np.ndarray]:
    """``n_units`` units whose values overlap with a few neighbours (unit ``i`` around ``i``),
    so the tails need many rows to hold 10 units; one unit owns a quarter of the rows."""
    rng = np.random.default_rng(seed)
    sizes = np.full(n_units, rows)
    sizes[n_units // 2] = rows * n_units // 3
    units = np.repeat(np.arange(n_units), sizes)
    values = units + rng.normal(0, spread, units.size)
    return np.round(values, 3), units


def test_a_thinned_grid_of_two_or_more_intervals_is_kept() -> None:
    """Twenty units: the thinned grid has several intervals of at least 10 units each, its
    outer levels lie beyond the row rule's summary level of 10%. The coarse summary is used
    only when fewer than two intervals are left."""
    values, units = _shifted_units()
    pol = D.resolve_policy("standard")
    sup = Support(pol, units=units)
    kept = sup.quantile_levels(values)
    assert kept.size >= 3
    assert kept[0] > D.SUMMARY_CLIP_LEVEL or kept[-1] < 1 - D.SUMMARY_CLIP_LEVEL
    assert not D.needs_coarse_summary(values.size, pol)
    assert not sup.needs_coarse_summary(values)
    # (the levels are a subset of the row grid's: section 9)
    assert set(kept.tolist()) <= set(D.quantile_levels(values.size, pol).tolist())


def test_fewer_than_two_intervals_is_a_coarse_summary() -> None:
    values, units = _shifted_units(spread=0.8)
    pol = D.resolve_policy("standard")
    sup = Support(pol, units=units)
    assert sup.quantile_levels(values).size < 3
    assert sup.needs_coarse_summary(values)


def test_the_fit_stores_the_thinned_grid_not_a_summary() -> None:
    import warnings

    import polars as pl

    import ectype
    from ectype.fingerprint.schema import ENTITY_LEVEL

    values, units = _shifted_units()
    df = pl.DataFrame({"store": [f"S{u:02d}" for u in units], "x": values})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(seed=0, policy=ENTITY_LEVEL, privacy_unit="store").fit(df)
    assert fp.manifest.model.marginals["x"].kind != "summary"
