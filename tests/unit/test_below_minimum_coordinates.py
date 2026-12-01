"""Coordinate pairs (``profiling/coordinates.py``) under ADR-0031's detectors' readings.

R1: fewer than ``m`` rows with one half missing, or (geographic) a half beyond ±90 / ±180, no
longer refuse a pair or turn a declared pair from geographic to projected. Those rows are none
for the pair: they are left out of its cells and have no place, so the pair never generates
them (a row with one half, a latitude of 95). R3: the minimums of rows with both halves and of
distinct locations hold with ``m - 1`` rows taken away (``count_without``, ``distinct_kept``).
R6: a reason quotes stored counts only.

Two controls. Against the *empty* control (the same rows with both halves missing: what the
pair now reads the plant as) the model and the generated rows are equal; what differs is what
any ``k`` present or absent values of a column change in the column's own description (its
clipped bounds, an order statistic with ``m`` rows beyond it; its coarse distinct count; the
targets and association statistics over all its rows). Against the *ordinary* control (the
rows keep their point) the decisions are equal: the pair, its kind and source.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum_b import POLICIES, differences, fit, generated, ks, minimum, rand_rows

N = 1000
_R = np.random.default_rng(71)
LAT, LON = np.round(40 + _R.normal(0, 0.5, N), 4), np.round(-75 + _R.normal(0, 0.5, N), 4)
NOISE = np.random.default_rng(11).normal(0, 1, N)
DECLARED = {"coordinates": [("latitude", "longitude")]}

#: what the plant's own values change in the halves' description against the empty control
_OWN = ("manifest/columns[latitude]/min_value", "manifest/columns[latitude]/max_value",
        "manifest/columns[latitude]/n_unique", "manifest/columns[longitude]/min_value",
        "manifest/columns[longitude]/max_value", "manifest/columns[longitude]/n_unique",
        "calibration/targets", "sealed", "manifest/targets/seal_hash",
        "container_diagnostics/associations", "container_diagnostics/quality")


def _table(k: int, how: str, rows: np.ndarray | None = None) -> pl.DataFrame:
    la, lo = LAT.copy(), LON.copy()
    rows = rand_rows(N, k) if rows is None else rows
    if how == "half":
        lo[rows] = np.nan
    elif how == "lat95":
        la[rows] = 95.0
    elif how == "empty":
        la[rows] = np.nan
        lo[rows] = np.nan
    return pl.DataFrame({"latitude": la, "longitude": lo, "noise": NOISE}).with_columns(
        pl.col("latitude").fill_nan(None), pl.col("longitude").fill_nan(None))


def _pairs(fp) -> list[tuple[str, str, str, str]]:
    return [(s.latitude, s.longitude, s.kind, s.source) for s in fp.manifest.model.coordinates]


def _num(g: pl.DataFrame, c: str) -> np.ndarray:
    return g[c].cast(pl.Float64).fill_null(np.nan).to_numpy()


def _half_rows(g: pl.DataFrame) -> int:
    return int((np.isnan(_num(g, "latitude")) != np.isnan(_num(g, "longitude"))).sum())


def _beyond(g: pl.DataFrame) -> int:
    return int((np.abs(np.nan_to_num(_num(g, "latitude"))) > 90).sum())


def _assert_only_own(fp, fc) -> None:
    diff = [d for d in differences(fp, fc, limit=200, ignore=())
            if not d.split(":")[0].startswith(_OWN)]
    assert not diff, "\n".join(diff)
    assert generated(fp).equals(generated(fc))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
@pytest.mark.parametrize("how,kw", [("half", {}), ("lat95", {}), ("lat95", DECLARED)],
                         ids=["half-missing", "latitude-95", "declared-latitude-95"])
def test_a_few_broken_rows_are_none_for_the_pair(policy, which, how, kw):
    k = ks(policy)[0 if which == "one" else 1]
    fp = fit(policy, _table(k, how), **kw)
    fe = fit(policy, _table(k, "empty"), **kw)
    fo = fit(policy, _table(k, "none"), **kw)
    source = "declared" if kw else "detected"
    assert _pairs(fp) == _pairs(fo) == [("latitude", "longitude", "geographic", source)]
    _assert_only_own(fp, fe)
    g = generated(fp)
    assert _half_rows(g) == 0 and _beyond(g) == 0


@pytest.mark.parametrize("policy", POLICIES)
def test_two_m_broken_rows_still_refuse_the_pair(policy):
    """The counter-test: 2m rows with one half missing refuse the pair (the reason quotes
    the stored count); 2m rows at latitude 95 refuse a detected pair and make a declared one
    projected."""
    m = minimum(policy)
    fp = fit(policy, _table(2 * m, "half"))
    assert _pairs(fp) == []
    reasons = _reasons(fp)
    assert any(f"missing without the other on {2 * m} row(s)" in r for r in reasons), reasons
    assert _pairs(fit(policy, _table(2 * m, "lat95"))) == []
    assert _pairs(fit(policy, _table(2 * m, "lat95"), **DECLARED)) == \
        [("latitude", "longitude", "projected", "declared")]


def _reasons(fp) -> list[str]:
    """Every text of the fingerprint's diagnostics that is a reason of a coordinate pair."""
    out: list[str] = []

    def walk(o):
        if isinstance(o, dict):
            if "reason" in o and isinstance(o.get("columns"), list) \
                    and set(o["columns"]) == {"latitude", "longitude"}:
                out.append(str(o["reason"]))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(fp.manifest.model_dump(mode="json"))
    walk(fp.diagnostics)
    return out


def _locations(k: int, extra: bool) -> pl.DataFrame:
    """29 distinct locations of about 34 rows; ``k`` rows moved to a 30th (or not)."""
    r = np.random.default_rng(162)
    locs = np.column_stack([np.round(40 + r.uniform(-1, 1, 30), 4),
                            np.round(-75 + r.uniform(-1, 1, 30), 4)])
    which = np.arange(N) % 29
    if extra:
        which[rand_rows(N, k)] = 29
    return pl.DataFrame({"latitude": locs[which, 0], "longitude": locs[which, 1],
                         "noise": NOISE})


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_a_thirtieth_location_of_fewer_than_m_rows_adds_no_pair(policy, which):
    k = ks(policy)[0 if which == "one" else 1]
    fp, fc = fit(policy, _locations(k, True)), fit(policy, _locations(k, False))
    assert _pairs(fp) == _pairs(fc) == []
    assert _reasons(fp) == _reasons(fc)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_thirtieth_location_of_two_m_rows_adds_the_pair(policy):
    m = minimum(policy)
    assert _pairs(fit(policy, _locations(2 * m, True))) == \
        [("latitude", "longitude", "geographic", "detected")]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("n", ["below m", "m to 2m - 1"])
def test_the_support_side_a_small_table_decides_as_before(policy, n):
    """Where fewer than m rows hold a pair (a table of fewer than m rows, or of m to 2m - 1)
    nothing is added: the pair is refused, as at c64073c (a pair needs four cells of rows),
    and no reason quotes a count of fewer than m rows."""
    m = minimum(policy)
    size = m - 1 if n == "below m" else 2 * m - 1
    df = _table(1, "half", rows=np.array([0]))[:size]
    fp = fit(policy, df)
    assert _pairs(fp) == []
    for r in _reasons(fp):
        assert " 1 row" not in r and "(1 without" not in r, r


# -- R5: the axis a node is cut across ------------------------------------------------------------

def _axis_points(k: int, planted: bool) -> np.ndarray:
    """The lower half of the points (latitude below 40.5) spans 0.4 degrees of longitude, the
    upper half 0.9: the lower half is cut across its latitude. ``k`` of its points moved to
    longitude -74.15 (inside the upper half's range: no far point) would make it wider in
    longitude."""
    r = np.random.default_rng(5)
    lat = np.round(40 + r.uniform(0, 1, 4000), 4)
    lon = np.round(np.where(lat < 40.5, -75 + r.uniform(0, 0.4, 4000),
                            -75 + r.uniform(0, 0.9, 4000)), 4)
    if planted:
        lon[np.flatnonzero(lat < 40.5)[:k]] = -74.15
    return np.stack([lat, lon], axis=1)


def _axes(policy: str, p: np.ndarray) -> list[int]:
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.profiling.coordinates import fit_cells

    cells, _ = fit_cells(p, "geographic", resolve_policy(policy), (4, 4))
    return cells.axis.tolist()


@pytest.mark.parametrize("policy", POLICIES)
def test_fewer_than_m_points_do_not_choose_the_axis_of_a_cut(policy):
    """The node's extent is read with its m - 1 most extreme points per side by rank only:
    one point leaves the whole tree as it is; m - 1 points leave the axes of the first
    levels as they are (deeper cuts move with the medians, a statistic of the points)."""
    m = minimum(policy)
    assert _axes(policy, _axis_points(1, True)) == _axes(policy, _axis_points(1, False))
    assert _axes(policy, _axis_points(m - 1, True))[:7] == \
        _axes(policy, _axis_points(m - 1, False))[:7]


@pytest.mark.parametrize("policy", POLICIES)
def test_two_m_points_widen_the_node(policy):
    m = minimum(policy)
    assert _axes(policy, _axis_points(2 * m, True))[:7] != \
        _axes(policy, _axis_points(2 * m, False))[:7]


# -- R1: a half that is constant but for a few rows ------------------------------------------------

def _problem(policy: str, k: int) -> str | None:
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.fingerprint.schema import ColumnSchema
    from ectype.profiling.coordinates import pair_problem
    from ectype.types import LogicalType

    lat = np.full(N, 40.0)
    lat[rand_rows(N, k)] = 41.0
    df = pl.DataFrame({"latitude": lat, "longitude": LON})
    cols = [ColumnSchema(name=c, logical_type=LogicalType.CONTINUOUS, physical_dtype="Float64")
            for c in ("latitude", "longitude")]
    return pair_problem(df, *cols, "geographic", resolve_policy(policy))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_half_constant_but_for_fewer_than_m_rows_is_constant(policy):
    m = minimum(policy)
    for k in ks(policy):
        assert _problem(policy, k) == "'latitude' is constant"
    assert _problem(policy, 2 * m) != "'latitude' is constant"
    assert _problem("research", 1) != "'latitude' is constant"


@pytest.mark.parametrize("policy", POLICIES)
def test_the_stored_diagnostics_of_a_pair_are_stored_counts(policy):
    m = minimum(policy)
    fp = fit(policy, _table(ks(policy)[1], "half"))
    (rec,) = fp.manifest.model_dump(mode="json")["diagnostics"]["coordinates"]["applied"]
    for key in ("rows", "smallest_cell", "median_cell", "trimmed_rows"):
        assert rec[key] in (0, N) or rec[key] % m == 0, (key, rec[key])


# -- R6: one wording for no row and for fewer than m rows ----------------------------------------

def _reason(policy: str, lat_missing: int, lon_missing: int, both: int | None = None) -> str:
    """The stored reason of a refused pair: ``lon_missing`` rows without longitude and
    ``lat_missing`` other rows without latitude; with ``both``, only that many rows hold both
    halves (the others hold one)."""
    la, lo = LAT.copy(), LON.copy()
    if both is None:
        lo[:lon_missing] = np.nan
        la[lon_missing:lon_missing + lat_missing] = np.nan
    else:
        half = (N - both) // 2
        lo[both:both + half] = np.nan
        la[both + half:] = np.nan
    df = pl.DataFrame({"latitude": la, "longitude": lo, "noise": NOISE}).with_columns(
        pl.col("latitude").fill_nan(None), pl.col("longitude").fill_nan(None))
    (reason,) = _reasons(fit(policy, df))
    return reason


@pytest.mark.parametrize("policy", POLICIES)
def test_a_part_of_none_or_of_fewer_than_m_rows_reads_the_same(policy):
    """Rows without longitude in one rounding of the stored count (1.5 m), rows without
    latitude 0, 1 or m - 1: one reason; m rows without latitude: another."""
    m = minimum(policy)
    lon = 3 * m // 2
    texts = {_reason(policy, j, lon) for j in (0, 1, m - 1)}
    assert len(texts) == 1, texts
    assert _reason(policy, m, lon) not in texts


@pytest.mark.parametrize("policy", POLICIES)
def test_no_row_or_fewer_than_m_rows_with_both_halves_read_the_same(policy):
    m = minimum(policy)
    texts = {_reason(policy, 0, 0, both=j) for j in (0, 1, m - 1)}
    assert len(texts) == 1, texts
    assert _reason(policy, 0, 0, both=m) not in texts


# -- R5: the trim scale of a cell ------------------------------------------------------------------

@pytest.mark.parametrize("policy", POLICIES)
def test_far_rows_in_a_cell_do_not_widen_the_trim_scale(policy):
    """A cell of 60 heavy-tailed points: ``k`` of them moved far out on one axis leave the
    other points trimmed as in the control (the scale's standard deviation is read with the
    m - 1 most extreme values per side by rank only)."""
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.profiling.coordinates import _core, cell_min_for

    pol = resolve_policy(policy)
    r = np.random.default_rng(4)
    x = np.column_stack([r.standard_t(3, 60), r.standard_t(3, 60)])
    for k in ks(policy):
        xp = x.copy()
        xp[:k, 0] = 400.0
        kp, kc = _core(xp, cell_min_for(pol), pol), _core(x, cell_min_for(pol), pol)
        assert np.array_equal(kp[k:], kc[k:])
    xp = x.copy()
    xp[:1, 0] = 400.0
    research = resolve_policy("research")
    assert not np.array_equal(_core(xp, 5, research)[1:], _core(x, 5, research)[1:])
