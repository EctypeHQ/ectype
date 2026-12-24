"""An attribute with many labels on few entities (a county per facility: 60 labels on 240
entities) is modelled by the fill's entity component with the fingerprint's own column type
(found on the tuning run, ny-nursing: the entity component's own fit typed such a column
as an excluded string, the fill conditioned on it, and generation raised
``ColumnNotFoundError``). The output has every attribute, one value per entity, every value
one of the source's labels or the pooled label of rare ones (``disclosure.OTHER``),
as the table model's own output has it."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.disclosure import OTHER
from ectype.temporal.pipeline import generate_temporal


def county_panel(n: int = 240, weeks: int = 30, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    counties = [f"C{i:02d}" for i in range(60)]
    p = np.r_[np.full(10, 0.06), np.full(50, 0.4 / 50)]
    rows = []
    for e in range(n):
        county = counties[rng.choice(60, p=p / p.sum())]
        office = ["north", "south", "east", "west"][e % 4]
        lvl = rng.normal(120, 30)
        for w in range(weeks):
            beds = float(round(lvl + rng.normal(0, 3)))
            rows.append((f"F{e:03d}", dt.date(2023, 1, 2) + dt.timedelta(weeks=w), county,
                         office, beds, float(max(0, round(beds * 0.1 + rng.normal(0, 2))))))
    return pl.DataFrame(rows, schema=["entity", "period", "county", "area_office", "beds",
                                      "avail"], orient="row")


@pytest.fixture(scope="module")
def out() -> tuple[pl.DataFrame, pl.DataFrame]:
    df = county_panel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(seed=0, effort="fast", temporal={
            "time_col": "period", "entity_col": "entity", "value_cols": ["beds", "avail"],
            "attributes": ["county", "area_office"], "model": "fill"}).fit(df)
        return df, generate_temporal(fp, mode="resample", count_policy="natural", seed=0)


def test_every_attribute_is_in_the_output(out) -> None:
    df, syn = out
    assert {"county", "area_office"} <= set(syn.columns)
    for a in ("county", "area_office"):
        per = syn.group_by("entity").agg(pl.col(a).n_unique())[a]
        assert int(per.max()) == 1, a
        labels = set(syn[a].drop_nulls().unique().to_list())
        assert labels and labels <= {*df[a].unique().to_list(), OTHER}, a


def test_a_label_of_fewer_than_m_entities_never_appears(out) -> None:
    """The entity component fits one row per entity, so an attribute's labels are counted
    in entities: a county held by fewer than ``m`` (10 under ``standard``) entities becomes
    the pooled label and appears neither in the output nor in the section."""
    df, syn = out
    per = df.group_by("county").agg(pl.col("entity").n_unique().alias("n"))
    rare = set(per.filter(pl.col("n") < 10)["county"].to_list())
    kept = set(per.filter(pl.col("n") >= 10)["county"].to_list())
    assert rare and kept
    assert not rare & set(syn["county"].drop_nulls().to_list())
    assert OTHER in set(syn["county"].to_list())


def test_the_section_holds_no_label_of_fewer_than_m_entities() -> None:
    df = county_panel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(seed=0, effort="fast", temporal={
            "time_col": "period", "entity_col": "entity", "value_cols": ["beds", "avail"],
            "attributes": ["county", "area_office"], "model": "fill"}).fit(df)
    import json
    text = json.dumps(fp.manifest.temporal.model_dump(mode="json"))
    per = df.group_by("county").agg(pl.col("entity").n_unique().alias("n"))
    rare = per.filter(pl.col("n") < 10)["county"].to_list()
    assert not [c for c in rare if f'"{c}"' in text]


def test_an_attribute_the_entity_component_does_not_draw_is_named_and_left_out() -> None:
    """The guard is not silent (integrator's condition): a declared attribute the entity
    component does not draw is not given to the fill, is named in the section's assumptions
    and diagnostics, and is absent from the output (not a column of nulls)."""
    from ectype.fingerprint.schema import ColumnSchema
    from ectype.temporal.fill import FillModel
    from ectype.types import LogicalType, Role

    df = county_panel()
    # a feature in the fingerprint, typed as free text: the entity component leaves it out
    schemas = {"county": ColumnSchema(name="county", logical_type=LogicalType.TEXT,
                                      role=Role.FEATURE, physical_dtype="String")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = FillModel().fit(df, "period", "entity", ["beds", "avail"], "standard", seed=0,
                            attributes=["county", "area_office"], schemas=schemas,
                            effort="fast")
    assert m.not_drawn == ["county"]
    assert "county" not in m.conditioning
    assert m.diagnostics["attributes_not_drawn"] == ["county"]
    assert any("county" in a and "left out" in a for a in m.assumptions)
    from ectype.fingerprint.core import ArrayStore
    from ectype.temporal.contract import TemporalRequest
    store = ArrayStore()
    sec = m.to_section(store)
    assert any("county" in a for a in sec["assumptions"])
    syn = FillModel.from_section(sec, store).generate(
        TemporalRequest(mode="resample", count_policy="natural"), seed=0)
    assert "county" not in syn.columns and "area_office" in syn.columns
