"""Fixtures of the panel tests."""

from __future__ import annotations

import pytest

from ectype.temporal._counting import ENTITIES, counting


@pytest.fixture
def entities_counted():
    """The fits of the test count entities over entities (ADR-0031, panel stage: the internal
    switch at ``entities``, the first round's behaviour, kept for a later release's level)."""
    with counting(ENTITIES):
        yield
