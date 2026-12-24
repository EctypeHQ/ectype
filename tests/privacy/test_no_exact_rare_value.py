"""No saved number is the exact value of fewer rows than the policy's minimum.

0.3.2 and 0.3.3 stored the ``m``-th smallest and largest value of a continuous column as point
masses of the granularity target: the values beyond them, brought in by rank, piled up there.
This test reads every number of the saved file, whatever part of the engine wrote it."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

import ectype

N = 4000


def _table() -> pl.DataFrame:
    r = np.random.default_rng(0)
    a = r.integers(0, 30, N)
    heap = np.where(np.arange(N) < 60, 97.123456789, r.gamma(2.0, 9.0, N))   # 60 rows hold one
    return pl.DataFrame({
        "id": [f"u{i}" for i in range(N)], "a": a, "normal": r.normal(a, 1),
        "skewed": r.exponential(5, N), "heavy": r.lognormal(3, 2, N), "heap": heap,
        "code": r.permutation(N) * 7919 + 1_234_567,
        "at": [datetime(2020, 1, 1) + timedelta(seconds=int(s))
               for s in r.integers(0, 10**8, N)]})


def _numbers(o: Any, path: str = "") -> Any:
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _numbers(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _numbers(v, f"{path}/{i}")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield path, float(o)


def _stored(path: Any) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.endswith(".json"):
                out += _numbers(json.loads(z.read(name)), name)
            elif name.endswith(".npy"):
                x = np.load(z.open(name), allow_pickle=False)
                if x.dtype.kind in "fiu":
                    out += [(name, float(v)) for v in x.ravel()]
    return out


@pytest.mark.parametrize("policy", ["standard", "entity", "strict"])
def test_no_stored_number_is_a_rare_exact_value(policy, tmp_path):
    df = _table()
    unit = {"privacy_unit": "id"} if policy == "entity" else {}
    fp = ectype.Profiler(policy, seed=0, **unit).fit(df)
    fp.save(tmp_path / "x.dfp")
    minimum = fp.manifest.disclosure_policy.min_category_support
    rare: dict[float, str] = {}
    for c in ("normal", "skewed", "heavy", "heap", "code"):
        v, k = np.unique(df[c].to_numpy().astype(float), return_counts=True)
        rare.update(dict.fromkeys(v[k < minimum].tolist(), c))
    for unit_of_time in (1, 10**3, 10**6):
        s = df["at"].dt.epoch("us").to_numpy() / unit_of_time
        v, k = np.unique(s, return_counts=True)
        rare.update(dict.fromkeys(v[k < minimum].tolist(), "at"))
    stored = _stored(tmp_path / "x.dfp")
    assert len(stored) > 1000
    found = [(p, v, rare[v]) for p, v in stored if v in rare]
    assert not found, found[:10]


@pytest.mark.parametrize("policy", ["standard", "entity"])
def test_a_value_enough_rows_hold_stays_a_point_mass(policy, tmp_path):
    unit = {"privacy_unit": "id"} if policy == "entity" else {}
    ectype.Profiler(policy, seed=0, **unit).fit(_table()).save(tmp_path / "x.dfp")
    with zipfile.ZipFile(tmp_path / "x.dfp") as z:
        targets = json.loads(z.read("targets/sealed.json"))["targets"]
    target = next(t for t in targets if t["id"] == "univariate.granularity:heap")
    assert target["value"]["atoms"] == [97.123456789]


def _shapes() -> dict[str, tuple[pl.DataFrame, dict[str, Any]]]:
    """An event table and a weekly panel, each with an amount no two rows share."""
    r = np.random.default_rng(1)
    who = r.integers(0, 200, N)
    seconds = np.cumsum(r.exponential(9000, N)).astype(int)
    events = pl.DataFrame({
        "customer": [f"c{i}" for i in who], "amount": r.lognormal(3, 1.5, N) * (1 + who / 100),
        "kind": r.choice(["buy", "return", "view"], N, p=[0.5, 0.1, 0.4]),
        "at": [datetime(2022, 1, 3) + timedelta(seconds=int(s)) for s in seconds]})
    stores, weeks = 60, 80
    level = np.repeat(r.normal(4, 0.7, stores), weeks)
    panel = pl.DataFrame({
        "store": np.repeat([f"s{i}" for i in range(stores)], weeks),
        "at": [datetime(2022, 1, 3) + timedelta(weeks=int(w))
               for w in np.tile(np.arange(weeks), stores)],
        "amount": np.exp(level + r.normal(0, 0.4, stores * weeks))})
    call = {"time_col": "at"}
    return {"events": (events, call | {"entity_col": "customer"}),
            "panel": (panel, call | {"entity_col": "store"}),
            "fill": (panel, call | {"entity_col": "store", "model": "fill"})}


@pytest.mark.parametrize("policy", ["standard", "entity", "strict"])
@pytest.mark.parametrize("shape", ["events", "panel", "fill"])
def test_nor_in_the_file_of_a_table_in_time(shape, policy, tmp_path):
    df, temporal = _shapes()[shape]
    fp = ectype.fit(df, name="t", policy=policy, temporal=temporal, seed=0)
    assert fp.manifest.temporal is not None
    fp.save(tmp_path / "x.dfp")
    amounts = df["amount"].to_numpy()
    rare = set(amounts.tolist()) | set(np.log(amounts).tolist()) | set(np.log1p(amounts).tolist())
    stored = _stored(tmp_path / "x.dfp")
    assert len(stored) > 300
    found = [(p, v) for p, v in stored if v in rare]
    assert not found, found[:10]
