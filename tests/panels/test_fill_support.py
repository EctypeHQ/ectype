"""What a fill section stores (ADR-0030, section 5 and review points 4 to 6): the stored-objects
test of ADR-0026 extended to both components of a fill, at 3, 10 and 111 stores, and the
independent support audit of ADR-0029 on both components with the panel's entity as the unit:
no stored object below the minimum of entities."""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
import polars as pl
import pytest
from panel_tables import retail_panel

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import resolve_policy
from ectype.privacy import audit_support
from ectype.temporal.fill import FillModel

POL = resolve_policy("standard")


@cache
def fitted(n_stores: int) -> tuple[FillModel, dict, ArrayStore, pl.DataFrame]:
    df = retail_panel(0, n_stores=n_stores, n_late=min(7, max(0, n_stores - 3)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = FillModel().fit(df, "week", "store", ["traffic", "traffic_days"], POL, seed=1,
                                effort="fast", keep_fit_state=True)
    store = ArrayStore()
    sec = model.to_section(store)
    return model, sec, store, df


def _numbers(obj, out: list[float]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _numbers(v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.append(float(obj))


@pytest.mark.parametrize("n_stores", [3, 10, 111])
def test_no_key_and_no_entity_date_is_stored(n_stores: int) -> None:
    _, sec, _, df = fitted(n_stores)
    text = repr(sec)
    assert "S0" not in text
    firsts = df.group_by("store").agg(pl.col("week").min())["week"].to_list()
    lasts = df.group_by("store").agg(pl.col("week").max())["week"].to_list()
    assert not [d for d in {*firsts, *lasts} if d.isoformat() in text
                and d.isoformat() not in (sec["start"], sec["end"])]


@pytest.mark.parametrize("n_stores", [3, 10, 111])
def test_no_single_rows_maximum_is_stored(n_stores: int) -> None:
    _, sec, store, df = fitted(n_stores)
    nums: list[float] = []
    _numbers(sec, nums)
    for name, a in store.as_dict().items():
        if a.dtype.kind in "fiu":
            nums += np.asarray(a, dtype=np.float64).ravel().tolist()
    assert float(df["traffic"].max()) not in set(nums)


@pytest.mark.parametrize("n_stores", [3, 10, 111])
@pytest.mark.parametrize("component", ["entities", "fill"])
def test_support_audit_finds_nothing_below_the_minimum_of_entities(n_stores: int,
                                                                    component: str) -> None:
    model, _, _, _ = fitted(n_stores)
    if component not in model.fit_frames:
        assert component == "entities"
        return
    fp, frame, units = model.fit_frames[component]
    if units is None:                       # (the entity table: one row per entity)
        units = np.arange(frame.height)
    rows = frame.with_columns(pl.Series("__store", units))
    audit = audit_support(fp, rows, "__store", fit_state=getattr(fp, "fit_state", None))
    assert audit.minimum == POL.min_category_support
    if n_stores >= POL.min_category_support:
        assert sum(audit.checked.values()) > 0
    # (a component's calibration and sealed targets are not stored in the section)
    stored = [f for f in audit.findings if not f["where"].startswith("target ")]
    assert not stored, stored[:10]


@pytest.mark.parametrize("n_stores", [3])
def test_below_the_minimum_no_spread_between_entities_is_stored(n_stores: int) -> None:
    model, sec, _, df = fitted(n_stores)
    # every entity gets the pooled level: the entity table's level column is one value
    if "entities" in model.fit_frames:
        _, etab, _ = model.fit_frames["entities"]
        assert etab["lvl_traffic"].n_unique() == 1
    assert all(v == 0 for v in sec["lifetimes"]["shares"].values())


@pytest.mark.parametrize("n_stores", [3, 10, 111])
def test_no_stored_number_is_one_entitys_level(n_stores: int) -> None:
    """ADR-0026's check, unchanged, on a fill section (section 5: no stored number equals
    one entity's level): neither an entity's mean nor its log mean, coarsened as the policy
    stores numbers, is a number of the section or of its arrays."""
    from ectype.fingerprint.disclosure import coarsen

    _, sec, store, df = fitted(n_stores)
    nums: list[float] = []
    _numbers(sec, nums)
    for a in store.as_dict().values():
        if a.dtype.kind in "fiu":
            nums += np.asarray(a, dtype=np.float64).ravel().tolist()
    means = df.filter(pl.col("traffic") > 0).group_by("store").agg(
        pl.col("traffic").mean(), pl.col("traffic").log().mean().alias("lm"))
    every = df.group_by("store").agg(pl.col("traffic").cast(pl.Float64).mean())
    secret = {coarsen(float(v), POL) for v in [*means["traffic"], *means["lm"],
                                               *every["traffic"]]}
    model = fitted(n_stores)[0]
    if "entities" in model.fit_frames:      # (the shrunk levels the entity table holds)
        secret |= {coarsen(float(v), POL) for v in model.fit_frames["entities"][1]["lvl_traffic"]}
    assert not [v for v in nums if v != 0 and v in secret]


@pytest.mark.parametrize("n_stores", [3, 10, 111])
def test_no_stored_bound_has_fewer_than_the_minimum_of_entities_beyond_it(n_stores: int
                                                                          ) -> None:
    """The entity component's column bounds (a stopgap for the remainder rule of ADR-0031,
    which the shared rule on ``below-minimum-remainders`` replaces when it merges)."""
    model, sec, _, _ = fitted(n_stores)
    if "entities" not in model.fit_frames:
        return
    _, etab, _ = model.fit_frames["entities"]
    m = POL.min_category_support
    for c in sec["entity_component"]["columns"]:
        if c["name"] not in etab.columns:
            continue
        v = etab[c["name"]].cast(pl.Float64).drop_nulls().to_numpy()
        if c.get("min_value") is not None:
            assert int(np.sum(v <= c["min_value"] * (1 + 1e-5))) >= m, c
        if c.get("max_value") is not None:
            assert int(np.sum(v >= c["max_value"] * (1 - 1e-5))) >= m, c
