"""Protocol 0.4-F3: fewer rows than the minimum decide nothing that is stored or generated.

Fast regression tests on fabricated tables (the differential test of the protocol, with its
controls, is run separately). Each plant replaces ``k`` rows of one column; for ``k`` = 1 and
``m - 1`` the decisions a fit makes about that column (its type and shape facts, the family
of its marginal and which bounds and tails it stores, its encoding, its time of day) are those
of the fit without the plant, and no generated row has the planted property; at ``k = m`` the
plant may be stored (the rule's own step).
"""

from __future__ import annotations

import functools
import json

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.disclosure import POLICIES, extreme_level, few, holds_on_all_but_few

pytestmark = pytest.mark.slow

M = {"standard": 10, "strict": 20}
N = 4999                         # a prime number of rows


def _base(rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {
        "amount": np.round(rng.lognormal(3, 0.6, N), 1),
        "count": rng.integers(0, 40, N),
        "share": np.round(rng.beta(2, 5, N), 3),
        "day": (np.datetime64("2024-01-01") + rng.integers(0, 365, N)
                .astype("timedelta64[D]")).astype("datetime64[us]"),
        "level": rng.integers(1, 6, N),
        "heaped": rng.integers(1, 40, N) * 5,
    }


def _set(v: np.ndarray, k: int, value) -> np.ndarray:
    v = v.copy()
    v[:k] = value
    return v


#: plant: (column, change of the column, the planted property of a generated value)
PLANTS = {
    "negative": ("amount", lambda v, k: _set(v, k, -5.0), lambda g: g < 0),
    "two decimals": ("amount", lambda v, k: _set(v, k, 12.34),
                     lambda g: np.abs(g * 10 - np.round(g * 10)) > 1e-6),
    "not whole": ("count", lambda v, k: _set(v.astype(float), k, 7.5),
                  lambda g: np.abs(g - np.round(g)) > 1e-9),
    "one above": ("count", lambda v, k: _set(v, k, 40), lambda g: g > 39),
    "one below": ("count", lambda v, k: _set(v, k, -1), lambda g: g < 0),
    "above one": ("share", lambda v, k: _set(v, k, 1.5), lambda g: g > 1),
    "a time of day": ("day", lambda v, k: _set(v, k, np.datetime64("2024-05-05T13:37")),
                      None),
    "rare value": ("level", lambda v, k: _set(v, k, 99), lambda g: g == 99),
    "off the step": ("heaped", lambda v, k: _set(v, k, 33), lambda g: g % 5 != 0),
}


def _table(plant: str | None, k: int) -> pl.DataFrame:
    cols = _base(np.random.default_rng(3))
    if plant is not None and k:
        col, change, _ = PLANTS[plant]
        cols[col] = change(cols[col], k)
    return pl.DataFrame(cols)


@functools.cache
def _fit(plant: str | None, k: int, policy: str) -> ectype.Fingerprint:
    return ectype.Profiler(policy=policy, seed=0).fit(_table(plant, k))


def _decisions(fp: ectype.Fingerprint, column: str) -> dict:
    """What a fit decided about ``column``: not its statistics (quantiles, clipped extremes,
    shares, the number of distinct values), which move a little with any row (a plant beyond
    the range moves the rows it displaces inwards by rank, as ordinary rows there would)."""
    man = json.loads(fp.manifest.model_dump_json())
    col = next(c for c in man["columns"] if c["name"] == column)
    spec = man["model"]["marginals"].get(column) or {}
    params = spec.get("params") or {}
    out = {k: col.get(k) for k in ("logical_type", "role", "decimals", "integer_valued",
                                   "is_date", "pattern", "datetime_unit", "notes")}
    out["marginal"] = (spec.get("kind"), sorted(params))
    out["bounds"] = {k: params.get(k) for k in ("lower_bound", "upper_bound", "lo", "hi")
                     if k in params}
    out["tails"] = {k: params.get(k) == 0 for k in ("lower_scale", "upper_scale")
                    if k in params}
    enc = man["model"]["encodings"].get(column) or {}
    out["encoding"] = enc.get("kind")
    out["intraday"] = [(s.get("step"), s.get("levels")) for s in man["model"].get("intraday", [])
                       if s.get("column") == column]
    return out


def _generated(fp: ectype.Fingerprint, column: str, prop) -> int:
    g = ectype.Generator(fp).generate(20_000, seed=0)
    return int(np.sum(prop(g[column].to_numpy())))


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_a_plant_below_the_minimum_decides_nothing(plant, policy):
    m = M[policy]
    column, _, prop = PLANTS[plant]
    none = _fit(None, 0, policy)
    for k in (1, m - 1):
        got = _fit(plant, k, policy)
        a, b = _decisions(none, column), _decisions(got, column)
        changed = {key: (a[key], b[key]) for key in a if a[key] != b[key]}
        assert not changed, (plant, k, changed)
        if prop is not None:
            assert _generated(got, column, prop) <= _generated(none, column, prop), (plant, k)


# -- the reproduction of the third finding ----------------------------------------------------

def _ages(k: int, value: int, n: int = 800, lo: int = 18, hi: int = 90) -> pl.DataFrame:
    age = np.random.default_rng(0).integers(lo, hi, n)
    age[:k] = value
    return pl.DataFrame({"age": age})


def _bound(params: dict, side: str) -> float | None:
    """A marginal's stated bound on ``side``: the grid's ``upper_bound``/``lower_bound``, a beta's
    ``hi``/``lo``."""
    v = params.get(f"{side}_bound")
    return v if v is not None else params.get("hi" if side == "upper" else "lo")


def _tail_target(fp: ectype.Fingerprint) -> dict:
    for blob in (fp._sealed_bytes, json.dumps(fp.calibration.model_dump(mode="json"))):
        for t in json.loads(blob)["targets"]:
            if t["metric"] == "univariate.tail":
                return t["value"]
    raise AssertionError("no tail target")


@pytest.mark.parametrize("k", [1, 2, 5, 9])
def test_rows_one_above_the_maximum_leave_no_trace(k):
    none = ectype.Profiler(seed=0).fit(_ages(0, 90))
    got = ectype.Profiler(seed=0).fit(_ages(k, 90))
    m0, m = none.manifest.model.marginals["age"], got.manifest.model.marginals["age"]
    p0, p = m0.params, m.params
    assert m.kind == m0.kind
    assert _bound(p, "upper") == _bound(p0, "upper") == 89.0
    assert p.get("upper_scale", 0.0) == p0.get("upper_scale", 0.0) == 0.0
    assert _tail_target(got)["q_hi"] == _tail_target(none)["q_hi"] == 89.0
    g = ectype.Generator(got).generate(20_000, seed=0)
    assert int((g["age"] > 89).sum()) == 0


@pytest.mark.parametrize("k", [1, 9])
def test_rows_one_below_zero_leave_no_trace(k):
    none = ectype.Profiler(seed=0).fit(_ages(0, -1, lo=0, hi=72))
    got = ectype.Profiler(seed=0).fit(_ages(k, -1, lo=0, hi=72))
    m0, m = none.manifest.model.marginals["age"], got.manifest.model.marginals["age"]
    # rows at -1 are their own tail control (just beyond the minimum, by rank): at k = m - 1
    # the rank residual may change the family (ADR-0031), at k = 1 it does not
    if k == 1:
        assert m.kind == m0.kind
    assert _bound(m.params, "lower") == _bound(m0.params, "lower") == 0.0
    g = ectype.Generator(got).generate(20_000, seed=0)
    assert int((g["age"] < 0).sum()) == 0


def test_the_helpers_follow_the_rule():
    std, res = POLICIES["standard"], POLICIES["research"]
    assert few(9, std) and not few(10, std)
    assert few(0, res) and not few(1, res) and few(0, None) and not few(1, None)
    assert holds_on_all_but_few(np.arange(100) < 3, std)
    assert not holds_on_all_but_few(np.arange(100) < 3, res)
    # at least m rows at or beyond the quantile; research unchanged
    assert extreme_level(0.99, 800, std) == pytest.approx(1 - 10 / 800)
    assert extreme_level(0.01, 800, std) == pytest.approx(10 / 800)
    assert extreme_level(0.99, 100_000, std) == 0.99
    assert extreme_level(0.99, 800, res) == 0.99
    assert extreme_level(0.99, 15, std) == 0.5


# -- the fourth form: the m - 1 most extreme values count by rank only ---------------------------

def _extremes(n: int, k: int, value: float | None, side: str,
              control: str = "tied") -> pl.DataFrame:
    """``amount`` ~ N(50, 10) (two decimals) and a small integer column; ``k`` rows of
    ``amount`` set to ``value``, or (``value`` None) to a tail control (protocol 0.4-F3b):
    ``control`` "tied", the most extreme value the other rows hold on ``side``; "beyond", one
    step (0.01) beyond it; "valid tied", as many rows tied as leave fewer than ``m = 10``
    (``standard``) on that value, the others one step beyond."""
    rng = np.random.default_rng(0)
    x = rng.normal(50.0, 10.0, n).round(2)
    other = rng.integers(0, 5, n)
    if value is not None:
        x[:k] = value
    else:
        rest = x[k:]
        edge = rest.max() if side == "high" else rest.min()
        step = 0.01 if side == "high" else -0.01
        if control == "tied":
            x[:k] = edge
        else:
            x[:k] = edge + step
            if control == "valid tied":
                x[:max(0, min(k, 10 - 1 - int(np.count_nonzero(rest == edge))))] = edge
    return pl.DataFrame({"amount": x, "other": other})


def _saved_file(tmp_path, name: str, df: pl.DataFrame):
    from fingerprint_diff import flatten

    path = tmp_path / f"{name}.dfp"
    ectype.Profiler(seed=0).fit(df).save(path)
    return flatten(path)


@pytest.mark.parametrize("n", [60, 4999])
@pytest.mark.parametrize("k", [1, 9])
@pytest.mark.parametrize("value,side", [(1e6, "high"), (-1e6, "low"), (1e12, "high"),
                                        (101.0, "high")])
def test_the_most_extreme_values_count_by_rank_only(tmp_path, n, k, value, side):
    """Rows at 1e6, -1e6, 1e12 or one step beyond the range give the same file, path by path,
    as the same rows one step beyond the most extreme value the other rows hold on that side,
    and as the same rows tied at that value where that is a tail control (``standard``), apart
    from the quality record (fixed separately).

    (restated by the release review's decision of 2026-11-28: the control was the k rows tied at the
    others' extreme. At k = 9, 9 tied rows and the row already there are m = 10 rows on one
    value, which the third form lets the model store: a heap, and the summary's scale is not
    corrected on that side (amount, 60 rows: 0.247 far, 0.207 tied on the log scale at the
    high side; 15.2 and 12.7 at the low side). The tied control is now valid only with fewer
    than m rows on that value.)"""
    from fingerprint_diff import VOLATILE, _same

    far = _saved_file(tmp_path, "far", _extremes(n, k, value, side))
    for control in ("beyond", "valid tied"):
        near = _saved_file(tmp_path, control.replace(" ", "_"),
                           _extremes(n, k, None, side, control))
        diff = sorted(key for key in set(far) | set(near)
                      if not VOLATILE.search(key)
                      and not key.startswith("diagnostics/quality.json")
                      and not _same(far.get(key), near.get(key)))
        assert not diff, (control, diff[:15])


# -- suggested rules: the chance probability reads the values by rank only -----------------------

def _suggestions(df: pl.DataFrame, policy: str) -> list[tuple]:
    fp = ectype.Profiler(policy=policy, seed=0).fit(df)
    return sorted((s.expression, s.family, s.support, s.violations, s.confidence,
                   s.confidence_label, json.dumps(s.evidence, sort_keys=True))
                  for s in fp.manifest.constraints.suggested)


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("n", [60, 797])
def test_far_rows_below_a_second_column_suggest_what_their_tail_control_does(n, policy):
    """``k`` rows of ``amount`` far below ``other`` break ``other < amount`` on exactly those
    rows; fewer than the minimum of them are none, and the rule's chance probability is
    computed on rank-only values, so the plant suggests what its tail control does (before:
    the far rows gave a chance rate of k / n and a suggestion the control has not)."""
    m = M[policy]
    for k in sorted({1, 9, m - 1}):
        far = _suggestions(_extremes(n, k, -1e6, "low"), policy)
        near = _suggestions(_extremes(n, k, None, "low"), policy)
        assert far == near, (k, far, near)


def _date_pair(n: int, k: int, far: bool, datetime: bool) -> pl.DataFrame:
    """``opened`` in 2010-2011 and ``closed`` in 2020-2021: the columns do not overlap, so
    ``opened < closed`` holds by the marginals alone. ``k`` rows of ``closed`` are set to
    1900-01-01 (``far``) or to the earliest ``closed`` the other rows hold (tail control)."""
    rng = np.random.default_rng(1)
    unit = "s" if datetime else "D"
    step = 86_400 if datetime else 1
    opened = np.datetime64("2010-01-01", unit) + (rng.integers(0, 730, n) * step).astype(
        f"timedelta64[{unit}]")
    closed = np.datetime64("2020-01-01", unit) + (rng.integers(0, 730, n) * step).astype(
        f"timedelta64[{unit}]")
    closed[:k] = np.datetime64("1900-01-01", unit) if far else closed[k:].min()
    if datetime:
        return pl.DataFrame({"opened": opened.astype("datetime64[us]"),
                             "closed": closed.astype("datetime64[us]"),
                             "x": rng.normal(0, 1, n)})
    return pl.DataFrame({"opened": opened, "closed": closed, "x": rng.normal(0, 1, n)})


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("datetime", [False, True])
def test_a_far_date_in_an_ordering_suggests_what_its_tail_control_does(datetime, policy):
    m = M[policy]
    for k in (1, m - 1):
        far = _suggestions(_date_pair(797, k, True, datetime), policy)
        near = _suggestions(_date_pair(797, k, False, datetime), policy)
        assert far == near, (k, far, near)


# -- coordinates: far points set no part of the box ---------------------------------------------

def _places(k: int, n: int, where: tuple[float | None, float | None]) -> pl.DataFrame:
    rng = np.random.default_rng(5)
    lat = np.round(rng.normal(48.85, 0.05, n), 5)
    lon = np.round(rng.normal(2.35, 0.08, n), 5)
    if where[0] is not None:
        lat[:k] = where[0]
    if where[1] is not None:
        lon[:k] = where[1]
    return pl.DataFrame({"latitude": lat, "longitude": lon, "x": rng.normal(0, 1, n)})


def _box(fp: ectype.Fingerprint) -> list[float] | None:
    specs = fp.manifest.model.coordinates or []
    return list(specs[0].bounds) if specs else None


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("n", [4999, 150])
@pytest.mark.parametrize("where", [(40.0, -3.7), (40.0, None), (None, -3.7)])
def test_far_points_set_no_part_of_the_box(policy, n, where):
    """One far point, a far point in one coordinate only, and ``m - 1`` far points at one place
    (a small cluster): the box is the box without them, up to the stated residual of a
    rank shift (one rounding step of the box), and nothing is generated near them."""
    m = M[policy]
    none = ectype.Profiler(policy=policy, seed=0).fit(_places(0, n, where))
    b0 = _box(none)
    for k in (1, m - 1):
        fp = ectype.Profiler(policy=policy, seed=0).fit(_places(k, n, where))
        b = _box(fp)
        assert (b is None) == (b0 is None), (k, b, b0)
        if b is not None:
            assert max(abs(x - y) for x, y in zip(b, b0)) <= 0.1 + 1e-9, (k, b, b0)
            if where[0] is not None:
                assert b[0] > where[0] + 1.0
            if where[1] is not None:
                assert b[2] > where[1] + 1.0
        g = ectype.Generator(fp).generate(20_000, seed=0)
        near = np.zeros(g.height, dtype=bool)
        if where[0] is not None:
            near |= g["latitude"].to_numpy() < 45.0
        if where[1] is not None:
            near |= g["longitude"].to_numpy() < 0.0
        assert int(near.sum()) == 0, (k, int(near.sum()))


# -- step functions and fresh key sequences --------------------------------------------------

def _steps(k: int, n: int = 4000) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    x = np.where(rng.random(n) < 0.5, rng.integers(0, 40, n), rng.integers(60, 100, n))
    x[:k] = 58                                   # rows of the lower segment deep in the gap
    y = np.where(x < 50, "low", "high")
    y[:k] = "low"
    return pl.DataFrame({"x": x, "band": y, "z": rng.normal(0, 1, n)})


def _step_of(fp: ectype.Fingerprint) -> list[str]:
    return [d.expression for d in (fp.manifest.model.derived or [])
            if d.expression.startswith("step(")]


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_step_breakpoint_is_not_moved_by_rows_deep_in_the_gap(policy):
    """Before ADR-0031 one row at 58 moved the breakpoint from 40 to 60; the gap now runs
    between the segments' m-th most extreme values and the cut is its centred round number."""
    m = M[policy]
    none = _step_of(ectype.Profiler(policy=policy, seed=0).fit(_steps(0)))
    assert none == ["step(x, 'low', 50, 'high')"]
    for k in (1, m - 1):
        assert _step_of(ectype.Profiler(policy=policy, seed=0).fit(_steps(k))) == none, k


def _keys(huge: bool) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    n = 5000
    ref = rng.integers(1, 1200, n)
    cust = np.array([f"CUST-{int(v):06d}" for v in rng.permutation(n) + 1])
    if huge:
        ref[0] = 987_654_321
    return pl.DataFrame({"customer_id": ref, "order_ref": cust, "x": rng.normal(0, 1, n)})


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_fresh_keys_start_at_the_next_power_of_ten(policy):
    """One key decides only how many digits fresh keys have: the start is the smallest power
    of ten above the largest source key (before ADR-0031, that key rounded up to two
    significant digits: 1,200 and 990,000,000)."""
    fp = ectype.Profiler(policy=policy, seed=0).fit(_keys(False))
    assert fp.manifest.model.references["customer_id"].params["start"] == 10_000
    out = ectype.Generator(fp).generate(5, seed=0)
    assert out["order_ref"].to_list()[0] == "CUST-010000"     # the source's written form
    huge = ectype.Profiler(policy=policy, seed=0).fit(_keys(True))
    assert huge.manifest.model.references["customer_id"].params["start"] == 1_000_000_000
    research = ectype.Profiler(policy="research", seed=0, overrides={
        "customer_id": {"role": "reference"}}).fit(_keys(False))
    assert research.manifest.model.references["customer_id"].params["start"] == 1_200


# -- temporal suggestions of a default fit ------------------------------------------------------

def _panel(kind: str, k: int, n_ent: int = 200, T: int = 60) -> pl.DataFrame:
    """200 stores over 60 days with a persistent level: a default fit suggests a panel. The
    plants replace rows (the row count does not change): ``k`` rows of the last store carry new
    keys (short-lived entities of one row; that store keeps at least 40 rows), ``k`` stores
    have one day 12 hours off the grid,
    ``k`` stores repeat a day, one store has a level a thousand times the others'."""
    rng = np.random.default_rng(0)
    ent = np.repeat(np.arange(n_ent), T)
    t = np.tile(np.arange(T), n_ent)
    level = rng.normal(100, 20, n_ent)[ent]
    noise = np.zeros(n_ent * T)
    for i in range(1, T):
        noise[i::T] = 0.8 * noise[i - 1::T] + rng.normal(0, 5, n_ent)
    value = np.round(level + noise, 1)
    day = np.datetime64("2024-01-01T00:00") + t.astype("timedelta64[D]")
    key = np.array([f"E{e:04d}" for e in ent], dtype=object)
    rows = np.arange(k) * T + 5
    if kind == "short-lived":
        key[len(key) - k:] = [f"Z{j:04d}" for j in range(k)]
    elif kind == "off grid":
        day[rows] = day[rows] + np.timedelta64(12, "h")
    elif kind == "duplicate":
        day[rows] = day[rows - 1]
    elif kind == "far level":
        value[:T] = value[:T] * 1000.0
    return pl.DataFrame({"store": key.astype(str), "day": day.astype("datetime64[us]"),
                         "sales": value})


def _suggested(fp: ectype.Fingerprint) -> list[dict]:
    temporal = (fp.manifest.diagnostics or {}).get("temporal") or {}
    keys = ("shape", "time_col", "entity_col", "spacing", "cadence", "regularity", "n_rows",
            "n_entities", "rows_per_entity", "duplicate_share", "reasons")
    return [{k: s.get(k) for k in keys} for s in temporal.get("suggested", [])]


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("kind", ["short-lived", "off grid", "duplicate", "far level"])
def test_a_temporal_suggestion_says_nothing_of_a_few_rows(kind, policy):
    m = M[policy]
    none = _suggested(ectype.Profiler(policy=policy, seed=0).fit(_panel("", 0)))
    assert none and none[0]["shape"] == "panel"
    for k in ((1, m - 1) if kind != "far level" else (1,)):
        got = _suggested(ectype.Profiler(policy=policy, seed=0).fit(_panel(kind, k)))
        assert got == none, (kind, k, got, none)
