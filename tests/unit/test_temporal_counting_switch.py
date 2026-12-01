"""The internal switch of ADR-0031's panel stage (``ectype.temporal._counting``) is a context
variable: fits running in two threads each see their own setting, and a new thread starts at
the default (rows counted)."""

from __future__ import annotations

import threading

from ectype.temporal._counting import (
    ENTITIES,
    ROWS,
    counted_over_entities,
    counting,
    entities_counted,
)


def test_two_threads_see_their_own_setting():
    inside = threading.Barrier(2, timeout=10)
    seen: dict[str, list[str]] = {"a": [], "b": []}

    def a() -> None:
        with counting(ENTITIES):
            seen["a"].append(counted_over_entities())
            inside.wait()              # b reads while a is inside its block
            inside.wait()
            seen["a"].append(counted_over_entities())
        seen["a"].append(counted_over_entities())

    def b() -> None:
        inside.wait()
        seen["b"].append(counted_over_entities())
        with counting(ROWS):
            seen["b"].append(counted_over_entities())
        inside.wait()

    ta, tb = threading.Thread(target=a), threading.Thread(target=b)
    ta.start()
    tb.start()
    ta.join(timeout=20)
    tb.join(timeout=20)
    assert seen["a"] == [ENTITIES, ENTITIES, ROWS]
    assert seen["b"] == [ROWS, ROWS]


def test_the_default_and_a_block_in_this_thread():
    assert counted_over_entities() == ROWS and not entities_counted()
    with counting(ENTITIES):
        assert entities_counted()
        with counting(ROWS):
            assert not entities_counted()
        assert entities_counted()
    assert counted_over_entities() == ROWS
