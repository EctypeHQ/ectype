"""ADR-0031 (0.3.2), the panel path's guard for a nearly empty column and for the values of
one entity: plant against control, under ``standard`` and ``strict``, ``k = 1`` and
``m - 1``, by stored content and by generated rows. Fabricated panels only.

(a) A value column empty but for ``k`` rows (one value; several values) is fitted as empty:
    the stored file is that of the panel with the column empty, and no generated row holds
    the value (the panel and the event-style panel; value columns chosen by the fit).
(b) One shop's ``sales`` empty but for one row, and one short shop (fewer than ``m`` rows)
    whose every row holds a value no other shop holds: no stored path carries the value and
    no generated row holds it.
(c) A panel of fewer than ``m`` entities: one entity decides what the panel stage stores
    over entities (strict xfail, ADR-0029: counting entities is a later level).
"""

from __future__ import annotations

import functools
import re

import numpy as np
import polars as pl
import pytest
from floor_events import EV_ENTITY, EV_TIME, event_table
from floor_tables import ENTITY, TIME, floor_panel, option
from section_view import rows_policy

import ectype

pytestmark = pytest.mark.slow

M = {"standard": 10, "strict": 20}
POLICY_NAMES = ("standard", "strict")
_HASH = re.compile(r"-[0-9a-f]{12}\.npy")
LONE = 777.25


def _fit(df: pl.DataFrame, policy: str, temporal: dict) -> ectype.Fingerprint:
    return ectype.Profiler(policy=rows_policy(policy), seed=0, effort="fast", suggest_temporal=False,
                           quality="off", temporal=temporal).fit(df)


def _stored(fp: ectype.Fingerprint) -> tuple[dict, dict[str, bytes]]:
    m = fp.manifest.model_dump(mode="json")
    m.pop("provenance", None)
    arrays = {_HASH.sub(".npy", n): np.asarray(fp.arrays.get(n)).tobytes()
              for n in fp.arrays.as_dict()}
    return m, arrays


def _norm(x):
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_norm(v) for v in x]
    return _HASH.sub(".npy", x) if isinstance(x, str) else x


def _carriers(fp: ectype.Fingerprint, values: list[float], tol: float = 1e-9) -> list[str]:
    """Paths of the stored file (manifest numbers and arrays) that hold one of ``values``."""
    vals = np.asarray(values, dtype=np.float64)
    out: list[str] = []

    def hit(x: float) -> bool:
        return bool(np.any(np.abs(vals - x) <= tol * np.maximum(1.0, np.abs(vals))))

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{path}.{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]")
        elif isinstance(x, (int, float)) and not isinstance(x, bool) and hit(float(x)):
            out.append(path)

    m, _ = _stored(fp)
    walk(m, "")
    for n in fp.arrays.as_dict():
        a = np.asarray(fp.arrays.get(n))
        if a.dtype.kind in "fiu" and a.size:
            f = a.astype(np.float64).ravel()
            if np.any(np.abs(f[:, None] - vals[None, :])
                      <= tol * np.maximum(1.0, np.abs(vals))[None, :]):
                out.append(n)
    return out


def _generated_with(frames: list[pl.DataFrame], col: str, values: list[float]) -> int:
    vals = np.asarray(values, dtype=np.float64)
    n = 0
    for g in frames:
        if col in g.columns:
            x = g[col].cast(pl.Float64).drop_nulls().to_numpy()
            n += int(np.sum(np.any(np.abs(x[:, None] - vals[None, :]) <= 1e-9 * np.maximum(
                1.0, np.abs(vals))[None, :], axis=1)))
    return n


def _ks(policy: str) -> list[int]:
    return [1, M[policy] - 1]


# ---- (a) a nearly empty value column -------------------------------------------------------------


def _near_empty_panel(k: int, several: bool) -> tuple[pl.DataFrame, list[float]]:
    df = floor_panel().with_row_index("__i")
    vals = [LONE + (13.5 * i if several else 0.0) for i in range(k)]
    x = np.full(df.height, np.nan)
    x[df["__i"].to_numpy()[::97][:k]] = vals
    return (df.with_columns(pl.Series("extra", x).fill_nan(None)).drop("__i")
            .sort(ENTITY, TIME), vals)


@functools.cache
def _panel_a(k: int, several: bool, policy: str) -> ectype.Fingerprint:
    return _fit(_near_empty_panel(k, several)[0], policy, {"time_col": TIME, "entity_col": ENTITY})


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("k_kind", ["one", "m-1"])
@pytest.mark.parametrize("several", [False, True], ids=["one_value", "several_values"])
def test_a_nearly_empty_panel_column_is_fitted_as_empty(policy, k_kind, several):
    k = {"one": 1, "m-1": M[policy] - 1}[k_kind]
    plant, ctl = _panel_a(k, several, policy), _panel_a(0, several, policy)
    vals = _near_empty_panel(k, several)[1]
    assert _norm(_stored(plant)[0]) == _norm(_stored(ctl)[0])
    assert {_HASH.sub(".npy", a): b for a, b in _stored(plant)[1].items()} == {
        _HASH.sub(".npy", a): b for a, b in _stored(ctl)[1].items()}
    assert _carriers(plant, vals) == []
    gen = [ectype.generate_temporal(plant, seed=s) for s in range(3)]
    assert _generated_with(gen, "extra", vals) == 0


def _near_empty_events(k: int, several: bool) -> tuple[pl.DataFrame, list[float]]:
    df = event_table().with_row_index("__i")
    pick = (df.group_by(EV_ENTITY).agg(pl.col("__i").sort().get(1)).sort(EV_ENTITY)
            .head(k)["__i"].to_numpy())
    vals = [LONE + (13.5 * i if several else 0.0) for i in range(k)]
    x = np.full(df.height, np.nan)
    x[pick] = vals
    return df.with_columns(pl.Series("amount", x).fill_nan(None)).drop("__i"), vals


@functools.cache
def _events_a(k: int, several: bool, policy: str) -> ectype.Fingerprint:
    return _fit(_near_empty_events(k, several)[0], policy,
                {"time_col": EV_TIME, "entity_col": EV_ENTITY})


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("k_kind", ["one", "m-1"])
@pytest.mark.parametrize("several", [False, True], ids=["one_value", "several_values"])
def test_a_nearly_empty_event_mark_is_fitted_as_empty(policy, k_kind, several):
    k = {"one": 1, "m-1": M[policy] - 1}[k_kind]
    plant, ctl = _events_a(k, several, policy), _events_a(0, several, policy)
    vals = _near_empty_events(k, several)[1]
    assert _norm(_stored(plant)[0]) == _norm(_stored(ctl)[0])
    assert _carriers(plant, vals) == []
    gen = [ectype.generate_temporal(plant, seed=s, mode="resample", count_policy="natural")
           for s in range(3)]
    assert _generated_with(gen, "amount", vals) == 0


# ---- (b) the values of one entity ------------------------------------------------------------------


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_one_row_of_a_shop_carries_its_value_nowhere(policy):
    """One shop's ``sales`` empty but for its 30th week, against the shop with ``sales``
    empty throughout. The files differ only in statistics that any ordinary row moves (the
    skew and elasticity of the scale choice, the pooled entity-effect means, the innovation
    correlation, lag-1): the value itself is in no stored path and in no generated row."""
    base = floor_panel()
    e0 = base[ENTITY].unique().sort().to_list()[0]
    r = pl.col(TIME).rank("dense").over(ENTITY)
    sel = pl.col(ENTITY) == e0
    lone = base.filter(sel & (r == 30))["sales"].to_list()
    plant = base.with_columns(pl.when(sel & (r != 30)).then(None).otherwise(pl.col("sales"))
                              .alias("sales"))
    fp = _fit(plant, policy, option())
    assert _carriers(fp, lone) == []
    assert _generated_with([ectype.generate_temporal(fp, seed=s) for s in range(3)], "sales",
                           lone) == 0


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("k_kind", ["one", "m-1"])
def test_a_short_shop_of_its_own_value_carries_it_nowhere(policy, k_kind):
    """A shop of ``k`` < ``m`` rows whose every row holds 987654.32 (no other shop holds it),
    against the same rows with their ordinary values: the value is in no stored path and in
    no generated row (the pooled statistics move as with any rows)."""
    k = {"one": 1, "m-1": M[policy] - 1}[k_kind]
    base = floor_panel()
    e0 = base[ENTITY].unique().sort().to_list()[0]
    shop = base.filter(pl.col(ENTITY) == e0).sort(TIME).slice(20, k)
    uniq = 987654.32
    plant = pl.concat([base, shop.with_columns(pl.lit("Z999").alias(ENTITY),
                                               pl.lit(uniq).alias("sales"))]).sort(ENTITY, TIME)
    fp = _fit(plant, policy, option())
    assert _carriers(fp, [uniq]) == []
    assert _generated_with([ectype.generate_temporal(fp, seed=s) for s in range(3)], "sales",
                           [uniq]) == 0


# ---- (c) fewer entities than the minimum ---------------------------------------------------------------


def _temporal_paths(a, b, path=".temporal") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [p for k in sorted(set(a) | set(b))
                for p in _temporal_paths(a.get(k), b.get(k), f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [p for i, (x, y) in enumerate(zip(a, b, strict=True))
                for p in _temporal_paths(x, y, f"{path}[{i}]")]
    return [] if a == b else [path]


@pytest.mark.xfail(strict=True, reason="ADR-0029: on a panel of fewer than m entities each "
                   "entity has m rows or more and decides what m rows may decide (the scale, "
                   "regimes, slopes, ranges); counting entities is a later level: open in "
                   "0.3.2, see ADR-0031, 'Open places'")
@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("n_ent", ["3", "m-1"])
def test_one_entity_of_fewer_than_the_minimum_decides_nothing_stored(policy, n_ent):
    """On panels of 3 and of ``m - 1`` shops, one shop's ``sales`` at 1.5 times: nothing in
    the temporal section but ``n_entities`` and ``n_steps`` would be decided by it. Measured
    on 45ebe41: 51 to 65 paths differ."""
    n = {"3": 3, "m-1": M[policy] - 1}[n_ent]
    base = floor_panel(n_ent=n)
    e0 = base[ENTITY].unique().sort().to_list()[0]
    plant = base.with_columns(pl.when(pl.col(ENTITY) == e0).then(pl.col("sales") * 1.5)
                              .otherwise(pl.col("sales")).alias("sales"))
    a = _norm(_fit(plant, policy, option()).manifest.temporal.model_dump(mode="json"))
    b = _norm(_fit(base, policy, option()).manifest.temporal.model_dump(mode="json"))
    assert _temporal_paths(a, b) == []
