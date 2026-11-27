"""The temporal generation contract (M18, design doc section 3.5).

Generating N rows does not define a temporal simulation. A :class:`TemporalRequest` states:

* ``mode``: ``"new_period"`` simulates a period of time (by default the one right after the
  fitted history: trend extrapolation is then an explicit modeling assumption), and
  ``"resample"`` re-simulates the historical window.
* the window: ``start`` plus ``end`` or ``periods`` (or, with a fixed count, ``n_rows``).
* ``freq``: a polars duration string; ``None`` means the fitted cadence.
* ``count_policy``: ``"fixed"`` (exactly ``periods x n_entities`` rows, or ``n_rows``) or
  ``"natural"`` (event models sample the count; regular series still produce one row per
  period and entity).
* ``n_entities`` and ``warmup_periods`` (extra burn-in steps simulated and discarded before the
  first output step, on top of the model's own minimum). ``n_entities=None`` (the default)
  means "as in the source": panel and event models with an entity column generate as many
  entities as the fitted data had (:meth:`TemporalRequest.with_entities`); models without
  entities generate one stream and warn if another count is requested.

Inconsistent requests raise :class:`~ectype.errors.ScenarioError`.
"""

from __future__ import annotations

import datetime as dt
import warnings
from typing import Any, ClassVar, Literal, Protocol, runtime_checkable

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ectype.errors import ScenarioError
from ectype.fingerprint.core import ArrayStore
from ectype.temporal.detect import is_calendar, parse_duration

TimePoint = dt.datetime | dt.date
#: polars datetime resolutions accepted by ``pl.Datetime`` / ``cast_time_unit``
TimeUnit = Literal["ns", "us", "ms"]


class TemporalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["new_period", "resample"] = "new_period"
    start: TimePoint | None = None
    end: TimePoint | None = None           # inclusive
    periods: int | None = Field(default=None, ge=1)
    freq: str | None = None
    count_policy: Literal["fixed", "natural"] = "fixed"
    n_rows: int | None = Field(default=None, ge=1)
    #: ``None``: as many entities as the source (see :meth:`with_entities`)
    n_entities: int | None = Field(default=None, ge=1)
    warmup_periods: int = Field(default=0, ge=0)

    def __init__(self, **data: Any) -> None:
        try:
            super().__init__(**data)
        except ValidationError as e:
            msgs = "; ".join(f"{'.'.join(str(p) for p in err['loc']) or 'request'}: {err['msg']}"
                             for err in e.errors())
            raise ScenarioError(f"invalid temporal request: {msgs}") from None

    @model_validator(mode="after")
    def _check(self) -> TemporalRequest:
        if self.freq is not None:
            try:
                parse_duration(self.freq)
            except ValueError as e:
                raise ScenarioError(f"invalid temporal request: {e}") from None
        if self.start is not None and self.end is not None and _key(self.end) < _key(self.start):
            raise ScenarioError(f"invalid temporal request: end {self.end} is before start "
                                f"{self.start}")
        if self.end is not None and self.start is None and self.mode == "new_period":
            raise ScenarioError("invalid temporal request: 'end' requires 'start' for "
                                "new_period generation")
        if self.n_rows is not None and self.count_policy == "natural":
            raise ScenarioError("invalid temporal request: n_rows fixes the row count, which "
                                "contradicts count_policy='natural'; drop n_rows or use "
                                "count_policy='fixed'")
        # checks that involve the entity count run once it is known: here when it was given,
        # else when a model resolves it from the source (``with_entities``)
        ne = self.n_entities
        if ne is not None and self.n_rows is not None and self.n_rows % ne:
            raise ScenarioError(f"invalid temporal request: n_rows={self.n_rows} is not a "
                                f"multiple of n_entities={self.n_entities}")
        if ne is not None and self.n_rows is not None and self.periods is not None \
                and self.n_rows != self.periods * ne:
            raise ScenarioError(f"invalid temporal request: fixed n_rows={self.n_rows} "
                                f"conflicts with periods x n_entities = {self.periods} x "
                                f"{ne} = {self.periods * ne}")
        if self.start is not None and self.end is not None and self.freq is not None:
            k = len(self.index(self.start, self.freq))
            if self.periods is not None and k != self.periods:
                raise ScenarioError(f"invalid temporal request: start..end at freq "
                                    f"{self.freq!r} spans {k} periods but periods="
                                    f"{self.periods}")
            if ne is not None and self.n_rows is not None and self.n_rows != k * ne:
                raise ScenarioError(f"invalid temporal request: fixed n_rows={self.n_rows} "
                                    f"conflicts with {k} periods ({self.start}..{self.end} at "
                                    f"{self.freq!r}) x {self.n_entities} entities")
        if self.mode == "new_period" and self.periods is None and self.end is None \
                and self.n_rows is None:
            raise ScenarioError("invalid temporal request: new_period generation needs a "
                                "length: give 'periods', 'end' or a fixed 'n_rows'")
        return self

    # -- resolution --------------------------------------------------------------------------
    def n_periods(self, default: int | None = None) -> int | None:
        """Number of time steps implied by the request (``default`` if unspecified)."""
        if self.periods is not None:
            return self.periods
        if self.n_rows is not None:
            return self.n_rows // (self.n_entities or 1)
        return default

    def with_entities(self, source_entities: int | None, *, model: str = "this model"
                      ) -> TemporalRequest:
        """The request with ``n_entities`` resolved.

        ``source_entities`` is the fitted model's entity count, or ``None`` for a model without
        entities (a single series or an aggregate event stream): it then resolves to 1, with a
        warning if another count was requested. ``n_entities=None`` resolves to the source
        count. The resolved request is re-validated (e.g. ``n_rows`` must be a multiple of it).
        """
        if source_entities is None:
            if self.n_entities not in (None, 1):
                warnings.warn(f"n_entities={self.n_entities} is ignored: {model} has no entity "
                              f"column and generates a single stream", UserWarning,
                              stacklevel=3)
            n = 1
        else:
            n = int(self.n_entities) if self.n_entities is not None else max(
                1, int(source_entities))
        if n == self.n_entities:
            return self
        data = self.model_dump()
        data["n_entities"] = n
        try:
            return TemporalRequest(**data)
        except ScenarioError as e:
            if self.n_entities is None:
                raise ScenarioError(f"{e} (n_entities was not given and defaults to the "
                                    f"source's {n} entities; pass n_entities explicitly)"
                                    ) from None
            raise

    def index(self, start: TimePoint, freq: str, periods: int | None = None) -> pl.Series:
        """Timestamps from ``start`` at ``freq``: ``periods`` of them, or up to ``self.end``."""
        return time_index(start, freq, periods=periods if periods is not None else
                          (None if self.end is not None else self.n_periods()),
                          end=self.end)


@runtime_checkable
class TemporalModel(Protocol):
    """What every fitted temporal model provides (regular series, panel, events).

    ``to_section`` returns a JSON-safe dict ``{"kind": ..., "format": ..., ...}`` whose arrays
    live in ``store``; the class method ``from_section(section, store)`` inverts it.
    """

    kind: ClassVar[str]

    def generate(self, request: TemporalRequest, seed: int) -> pl.DataFrame: ...

    def to_section(self, store: ArrayStore, prefix: str = "temporal.") -> dict[str, Any]: ...


def _key(x: TimePoint) -> dt.datetime:
    if isinstance(x, dt.datetime):
        return x.replace(tzinfo=None)
    return dt.datetime(x.year, x.month, x.day)


def time_index(start: TimePoint, freq: str, *, periods: int | None = None,
               end: TimePoint | None = None, time_unit: TimeUnit = "us",
               time_zone: str | None = None) -> pl.Series:
    """``periods`` timestamps (or all up to ``end`` inclusive) from ``start`` at ``freq``.

    A ``date`` start with a day-or-coarser frequency yields ``pl.Date``; otherwise
    ``pl.Datetime``.
    """
    parts = parse_duration(freq)
    sub_day = any(u in ("h", "m", "s", "ms", "us", "ns") for _, u in parts)
    as_date = isinstance(start, dt.date) and not isinstance(start, dt.datetime) and not sub_day
    if periods is None and end is None:
        raise ValueError("time_index needs periods or end")
    if periods is not None:
        mult = max(periods - 1, 0)
        last = "".join(f"{n * mult}{u}" for n, u in parts) if mult else None
        s0 = pl.Series("t", [start])
        if not as_date:
            s0 = s0.cast(pl.Datetime(time_unit)) if s0.dtype == pl.Date \
                else s0.dt.cast_time_unit(time_unit)
            # Offset in the output time zone: across a DST transition a naive offset is off
            # by the transition (spring forward would lose a period).
            if time_zone is not None and getattr(s0.dtype, "time_zone", None) is None:
                s0 = s0.dt.replace_time_zone(time_zone, non_existent="raise",
                                             ambiguous="earliest")
        stop = s0.dt.offset_by(last).item() if last else s0.item()
    else:
        stop = end
    if as_date:
        stop_d = stop.date() if isinstance(stop, dt.datetime) else stop
        out = pl.date_range(start, stop_d, interval=freq, eager=True)
    else:
        st = start if isinstance(start, dt.datetime) else dt.datetime(start.year, start.month,
                                                                      start.day)
        sp = stop if isinstance(stop, dt.datetime) else dt.datetime(stop.year, stop.month,
                                                                     stop.day)
        if (time_zone is not None and st.tzinfo is None and sp.tzinfo is not None):
            # stop was computed in ``time_zone``: express start in the same zone
            st = pl.Series([st]).dt.cast_time_unit(time_unit).dt.replace_time_zone(
                time_zone, non_existent="raise", ambiguous="earliest").item()
        out = pl.datetime_range(st, sp, interval=freq, eager=True, time_unit=time_unit,
                                time_zone=time_zone if st.tzinfo is None else None)
    if periods is not None:
        out = out.head(periods)
    return out.alias("t")


__all__ = ["TemporalModel", "TemporalRequest", "time_index", "is_calendar"]
