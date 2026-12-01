"""What the panel, series and event fits count over entities (ADR-0031, panel stage).

Internal; not an option of the public API, the CLI, the docs or the file format.

The policy's minimum ``m`` (``disclosure.count_minimum``) counts rows at ``standard`` and
``strict``: fewer than ``m`` rows, cells or events never decide anything stored or generated,
and an entity with ``m`` or more rows contributes its own level, slope and spread to the
statistics over entities. That is :data:`ROWS`, the default and the only value a fit reached
from the public API uses in this release.

:data:`ENTITIES` counts entities as well, for everything the temporal models store over
entities (the window where ``m`` entities are alive; entity levels, slopes, spreads and
per-period effects by rank over entities; ``m`` entities beyond a stored range; properties
held by rows of fewer than ``m`` entities treated as none). It is a stricter level of
protection, kept whole and tested for the level a later release lets the user choose.

:func:`entities_counted` is the one place every fit asks. It reads a setting rather than a
parameter threaded from ``pipeline.py`` because the models are fitted from several entry
points (the pipeline, the validation targets, direct ``PanelModel().fit`` calls in tests and
benchmarks); one setting reaches all of them without changing a signature that the public API
passes through. The setting is a context variable (as the fix's fit-wide settings are, such as
``profiling.tolerance.MINIMUM``): fits running in other threads or tasks see their own value,
and a new thread starts at the default. :func:`counting` changes it for a block (tests; the
later release's level).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

ROWS = "rows"
ENTITIES = "entities"

#: what the fits of this context count over entities (:data:`ROWS` unless a block of
#: :func:`counting` says otherwise)
_COUNTED: ContextVar[str] = ContextVar("ectype_temporal_counted", default=ROWS)


def counted_over_entities() -> str:
    """What the temporal fits count over entities: :data:`ROWS` or :data:`ENTITIES`."""
    return _COUNTED.get()


def entities_counted() -> bool:
    """Whether entities are counted (:data:`ENTITIES`), not only rows."""
    return _COUNTED.get() == ENTITIES


@contextmanager
def counting(what: str) -> Iterator[None]:
    """Count ``what`` (:data:`ROWS` or :data:`ENTITIES`) over entities inside the block (in
    this context only)."""
    if what not in (ROWS, ENTITIES):
        raise ValueError(f"unknown unit {what!r}")
    token = _COUNTED.set(what)
    try:
        yield
    finally:
        _COUNTED.reset(token)


__all__ = ["ENTITIES", "ROWS", "counted_over_entities", "counting", "entities_counted"]
