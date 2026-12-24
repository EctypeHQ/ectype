"""Temporal fingerprinting: shape detection, the generation contract and temporal models."""

from __future__ import annotations

from typing import Any

import polars as pl

from ectype.errors import GenerationError, ProfilingError
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.schema import DisclosurePolicySpec
from ectype.temporal.contract import TemporalModel, TemporalRequest, time_index
from ectype.temporal.detect import TemporalShape, detect_periods, detect_temporal_shape
from ectype.temporal.events import EventModel
from ectype.temporal.panel import PanelModel
from ectype.temporal.regular import RegularSeriesModel

#: section kind -> model class (each has ``from_section(section, store)``)
SECTION_KINDS: dict[str, Any] = {
    RegularSeriesModel.kind: RegularSeriesModel,
    PanelModel.kind: PanelModel,
    EventModel.kind: EventModel,
}


def fit_temporal(df: pl.DataFrame, shape: TemporalShape, value_cols: list[str] | str | None,
                 policy: DisclosurePolicySpec | str | None = None, seed: int = 0,
                 **kwargs: Any) -> TemporalModel:
    """Fit the temporal model matching ``shape.shape``.

    * ``"series"`` -> :class:`RegularSeriesModel` (``value_cols`` are numeric series),
    * ``"panel"`` -> :class:`PanelModel` (needs ``shape.entity_col``),
    * ``"events"`` -> :class:`EventModel` (``value_cols`` are the marks; ``shape.entity_col``,
      if any, splits the events into per-entity sequences).

    Extra keyword arguments go to the model's ``fit``. ``"cross_sectional"`` raises
    :class:`~ectype.errors.ProfilingError`.
    """
    if shape.time_col is None:
        raise ProfilingError("the temporal shape has no time column")
    cols = [] if value_cols is None else ([value_cols] if isinstance(value_cols, str)
                                          else list(value_cols))
    if shape.shape == "series":
        return RegularSeriesModel().fit(df, shape.time_col, cols, policy, seed, **kwargs)
    if shape.shape == "panel":
        if shape.entity_col is None:
            raise ProfilingError("a panel shape needs an entity column")
        return PanelModel().fit(df, shape.time_col, shape.entity_col, cols, policy, seed,
                                **kwargs)
    if shape.shape == "events":
        return EventModel().fit(df, shape.time_col, shape.entity_col, cols, policy, seed,
                                **kwargs)
    raise ProfilingError(f"no temporal model for shape {shape.shape!r}: dates in "
                         f"cross-sectional data are modeled as ordinary columns")


def temporal_model_from_section(section: dict[str, Any], store: ArrayStore) -> TemporalModel:
    """Rebuild a fitted temporal model from its section, dispatching on ``section["kind"]``."""
    kind = section.get("kind")
    if kind == PanelModel.kind and section.get("model") == "fill":
        from ectype.temporal.fill import FillModel  # (format 3, ADR-0030)
        return FillModel.from_section(section, store)  # type: ignore[return-value]
    cls = SECTION_KINDS.get(str(kind))
    if cls is None:
        raise GenerationError(f"unknown temporal section kind {kind!r}; expected one of "
                              f"{sorted(SECTION_KINDS)}")
    return cls.from_section(section, store)  # type: ignore[no-any-return]


__all__ = [
    "SECTION_KINDS",
    "EventModel",
    "PanelModel",
    "RegularSeriesModel",
    "TemporalModel",
    "TemporalRequest",
    "TemporalShape",
    "detect_periods",
    "detect_temporal_shape",
    "fit_temporal",
    "temporal_model_from_section",
    "time_index",
]
