"""Places where the family reached ``research`` through the marginal selection, a stored
diagnostic or a coordinate cell (ADR-0031: ``research`` stays bit for bit with the released
0.3.0, tag ``released-0.3.0``). Found by detectors B's ``research`` tables (sums, functional
constant, coordinates locations, small counts) and the static search's places 1 to 4 and 9,
10, 12: each test asserts what the tag decides under ``research``, by the decision and the
stored values, and that the family's rule still holds under ``standard``.

- ``d93c583``: the hold-out clipped to the training split's range, the beta's closed support,
  and the column's bound verdict for the split fits, for every policy;
- ``6d4d599``: the hold-out a split of the rows (not of the values) for a column with empty
  cells, for every policy;
- ``90d3398``: ``least_squares_problems`` dropped from the sums diagnostics, for every policy;
- ``696cf28``: ``clamped_rows: 0`` written for a difference that clamped no row, for every
  policy;
- ``15ef37d`` / ``88e9441``: a coordinate cell whose rows share one place gets an exact zero
  covariance, and a point mass keeps only its own rows, for every policy.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype

N = 1000


def _rows(n: int, k: int, seed: int = 7) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).permutation(n)[:k])


def _fit(policy: str, df: pl.DataFrame):
    return ectype.Profiler(policy, seed=0).fit(df)


def _selection(fp, column: str) -> dict:
    return fp.diagnostics["marginal_selection"][column]


def _decimals() -> pl.DataFrame:
    """``total = a + b`` with two decimals (detectors B's sums decimals control)."""
    r = np.random.default_rng(113)
    a = np.round(r.uniform(1, 100, N), 2)
    b = np.round(r.uniform(1, 50, N), 2)
    return pl.DataFrame({"a": a, "b": b, "total": np.round(a + b, 2),
                         "noise": np.random.default_rng(3).normal(0, 1, N)})


def _constant() -> pl.DataFrame:
    """A date, its year on every row, and a normal column (detectors B's functional constant)."""
    r = np.random.default_rng(61)
    d = np.datetime64("2024-01-01") + r.integers(0, 366, N).astype("timedelta64[D]")
    return pl.DataFrame({"d": d, "yr": np.full(N, 2024, dtype=np.int64),
                         "noise": r.normal(0, 1, N)})


def _negative() -> pl.DataFrame:
    """``total = a + b + c``, all positive (detectors B's sums negative control): the sum's
    shares are columns within [0, 1]."""
    r = np.random.default_rng(112)
    a, b, c = (r.integers(1, 100, N) for _ in range(3))
    return pl.DataFrame({"a": a, "b": b, "c": c, "total": a + b + c,
                         "noise": np.random.default_rng(3).normal(0, 1, N)})


def _ordered(n: int = 5000) -> pl.DataFrame:
    """``start < end`` on every row (detectors B's small-counts control)."""
    rng = np.random.default_rng(1)
    c = rng.choice(["a", "b", "c"], n)
    grade = rng.integers(1, 6, n)
    start = rng.integers(0, 1_000, n)
    end = start + rng.integers(1, 50, n)
    return pl.DataFrame({"c": c, "flag": np.zeros(n, dtype=bool), "grade": grade,
                         "start": start, "end": end, "x": rng.normal(0, 1, n)})


def test_the_beta_is_scored_on_its_open_support_under_research():
    """Released: a held-out value on the beta's bound has no density, so the beta is rejected
    and ``b`` is uniform; the closed support (d93c583) made it a beta under every policy."""
    fp = _fit("research", _decimals())
    assert fp.manifest.model.marginals["b"].kind == "uniform"
    beta = _selection(fp, "b")["candidates"]["beta"]
    assert beta["passed"] is False
    assert beta["reject_reasons"] == ["zero likelihood on held-out values (support mismatch)"]


def test_the_holdout_is_not_clipped_under_research():
    """Released: the held-out values are scored where they are; the empirical candidate fitted
    on the training split gives zero likelihood to a held-out value beyond its range, and
    ``noise`` is a shifted lognormal. Clipped to the split's range (d93c583) it was normal."""
    fp = _fit("research", _constant())
    assert fp.manifest.model.marginals["noise"].kind == "lognormal"
    emp = _selection(fp, "noise")["candidates"]["empirical"]
    assert float(emp["score"]) == -np.inf


def test_the_holdout_is_a_split_of_the_values_under_research():
    """Released: the hold-out is a fifth of the filled values (``round(0.2 * filled)``); the
    split of the rows (6d4d599) gave a hold-out of the filled rows among a fifth of all rows."""
    r = np.random.default_rng(9)
    y = r.normal(10, 2, N)
    y[_rows(N, 137, seed=4)] = np.nan
    df = pl.DataFrame({"x": r.normal(size=N), "y": y}).with_columns(pl.col("y").fill_nan(None))
    sel = _selection(_fit("research", df), "y")
    assert sel["n_holdout"] == round(0.2 * (N - 137)) and sel["n_train"] == N - 137 - 173


@pytest.mark.parametrize("policy, stored", [("research", True), ("standard", False)])
def test_the_sums_search_count_is_stored_under_research(policy, stored):
    """Released: ``diagnostics.sums.searched.least_squares_problems`` is stored; 90d3398 dropped
    it for every policy. Under ``standard`` it stays dropped (a few empty cells move it)."""
    searched = _fit(policy, _negative()).manifest.diagnostics["sums"]["searched"]
    assert ("least_squares_problems" in searched) is stored


@pytest.mark.parametrize("policy, present", [("research", False), ("standard", True)])
def test_a_difference_that_clamped_no_row_says_nothing_under_research(policy, present):
    """Released: ``clamped_rows`` is written only for a difference that clamped rows; 696cf28
    wrote 0 for every policy. Under ``standard`` the key is written (a stored count)."""
    applied = _fit(policy, _ordered()).manifest.diagnostics["structure"]["applied"]
    rec = [a for a in applied if a.get("kind") == "difference"]
    assert rec and all(("clamped_rows" in a) is present for a in rec)


def _locations(k: int = 40) -> pl.DataFrame:
    """29 places of about 34 rows each and a 30th of ``k`` rows (detectors B's locations)."""
    r = np.random.default_rng(162)
    locs = np.column_stack([np.round(40 + r.uniform(-1, 1, 30), 4),
                            np.round(-75 + r.uniform(-1, 1, 30), 4)])
    which = np.arange(N) % 29
    which[_rows(N, k)] = 29
    return pl.DataFrame({"latitude": locs[which, 0], "longitude": locs[which, 1],
                         "noise": np.random.default_rng(5).normal(0, 1, N)})


@pytest.mark.parametrize("policy, signed", [("research", True), ("standard", False)])
def test_a_point_mass_cell_as_released_under_research(policy, signed):
    """Released: a cell's covariance is ``np.cov`` of its rows, so a cell of one place stores
    signed zeros in its correlation; 15ef37d stored exactly 0 for every policy (the stored
    ``coordinates.latitude.corr``)."""
    fp = _fit(policy, _locations())
    live = fp._live_arrays()
    name = [k for k in live if "coordinates.latitude.corr" in k]
    assert len(name) == 1
    corr = np.asarray(live[name[0]], dtype=np.float64)
    assert bool(np.signbit(corr[corr == 0]).any()) is signed


@pytest.mark.parametrize("policy, decimals", [("research", 1), ("standard", 1)])
def test_decimals_of_a_large_table_are_read_on_the_sample_under_research(policy, decimals):
    """Released: on a table of more than ``SAMPLE_ROWS`` rows the decimals are detected on
    the systematic row sample; 15ef37d read them on the whole column for every policy, so
    under ``research`` one value with two decimals outside the sample made the column two
    decimals. Under ``standard`` one such row is fewer than the minimum (decimals 1)."""
    from ectype.profiling.structural import SAMPLE_ROWS, profile_structure

    n = SAMPLE_ROWS + 50_000
    r = np.random.default_rng(17)
    v = np.round(r.normal(100, 20, n), 1)
    in_sample = np.zeros(n, dtype=bool)
    in_sample[np.linspace(0, n - 1, SAMPLE_ROWS).round().astype(np.int64)] = True
    v[int(np.flatnonzero(~in_sample)[7])] = 123.45
    [col, _] = profile_structure(pl.DataFrame({"v": v, "w": r.normal(size=n)}), policy=policy)
    assert col.decimals == decimals


def test_a_float32_bound_is_read_as_released_under_research():
    """Released: under a minimum of 1 a stored bound is hard when no value lies beyond it as
    float64; 8ef44b3 read the bound of a ``Float32`` column in float32 for every policy, so
    the share column's stored maximum (0.83, coarsened below the float32 value 0.8299999833)
    became the slab's hard upper bound instead of the natural bound 1."""
    r = np.random.default_rng(4)
    n = 3000
    df = pl.DataFrame({"x": pl.Series(np.round(r.beta(2, 5, n), 2), dtype=pl.Float32),
                       "y": r.normal(size=n)})
    spec = _fit("research", df).manifest.model.marginals["x"]
    assert spec.kind == "mixed"
    assert spec.params["slab"]["params"]["upper_bound"] == 1.0
