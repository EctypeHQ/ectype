"""The merged-values note of a whole-number column counts no value held by fewer than m rows
(ADR-0031; `test_a_few_single_rows_on_new_days_by_full_content[standard-9]`).

The note named the number of distinct merged values as a stored count. Rows that hold a value
of their own each add one to that number, so ``k`` single rows on ``k`` new values against the
same rows on one merged value moved it across a step (20 against 30): fewer than the minimum
decided a stored text. Now the number counts the merged values held by at least ``m`` rows,
and says "fewer than <m>" where it would name a smaller number.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import count_minimum, resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.profiler import merged_values_note
from ectype.types import LogicalType, Role

_COL = ColumnSchema(name="k", logical_type=LogicalType.DISCRETE, role=Role.FEATURE,
                    physical_dtype="Int64", integer_valued=True)
_SUPPORT = np.arange(1, 21, dtype=np.float64)          # 20 kept values
_MODEL = SimpleNamespace(kind="discrete_empirical", values=_SUPPORT)


def _pair(m: int, k: int, big: int = 1) -> tuple[list[int], list[int]]:
    """20 kept values of 30 rows; ``big`` merged values of ``2 m`` rows each (beyond the
    support); merged values of one row each up to ``1.5 m - 1`` merged values in all (so
    that one value more crosses a step of the old count); then ``k`` rows: on ``k`` new values in the plant, on the first
    big merged value in the control."""
    base = [v for v in range(1, 21) for _ in range(30)]
    base += [100 + j for j in range(big) for _ in range(2 * m)]
    base += [1_000 + j for j in range(3 * m // 2 - 1 - big)]
    return base + [5_000 + j for j in range(k)], base + [100] * k


def _note(values: list[int], policy: str) -> str | None:
    return merged_values_note(pl.Series("k", values, dtype=pl.Int64), _COL, _MODEL,
                              resolve_policy(policy))


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_a_few_single_rows_on_new_values_leave_the_note_as_it_is(policy, which):
    m = count_minimum(resolve_policy(policy))
    plant, control = _pair(m, 1 if which == "one" else m - 1)
    assert _note(control, policy) is not None
    assert _note(plant, policy) == _note(control, policy)


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_the_number_counts_merged_values_held_by_at_least_m_rows(policy):
    m = count_minimum(resolve_policy(policy))
    one = _note(_pair(m, 0, big=1)[0], policy)
    many = _note(_pair(m, 0, big=2 * m)[0], policy)
    assert one is not None and f"fewer than {m} distinct value" in one
    assert many is not None and f"{2 * m} distinct value(s)" in many
    assert "1000" not in many and "100," not in many          # the values are not named


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_2m_single_rows_may_move_only_the_row_count(policy):
    """``2 m`` rows on new values: allowed to change the note, and only through the stored
    count of the merged rows (each new value is still below the minimum)."""
    m = count_minimum(resolve_policy(policy))
    plant, control = _pair(m, 2 * m)
    a, b = _note(plant, policy), _note(control, policy)
    assert a is not None and b is not None
    cut = a.index(" rows in all")
    assert a.split("(")[0] == b.split("(")[0] and a[cut:] == b[b.index(" rows in all"):]


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_values_all_below_the_minimum_get_no_number(policy):
    """Decision (a) of 2026-11-30: where every merged value is held by fewer than m rows the
    note names no number of values and no count of rows."""
    m = count_minimum(resolve_policy(policy))
    base = [v for v in range(1, 21) for _ in range(30)]
    for n_rare in (m, 3 * m):                         # m values and more (m rows at least)
        note = _note(base + [1_000 + j for j in range(n_rare)], policy)
        assert note is not None and note.startswith(f"values held by fewer than {m} rows each ")
        assert "distinct" not in note and "rows in all" not in note


def test_research_counts_every_value_as_released():
    plant, control = _pair(1, 9)
    a = _note(plant, "research")
    assert a is not None
    # released 0.3.0: the exact number of distinct merged values and rows
    n_vals = len(set(plant) - set(range(1, 21)))
    n_rows = sum(1 for v in plant if v > 20)
    assert a.startswith(f"{n_vals} distinct value(s) ")
    assert f"({n_rows} rows in all)" in a
    assert _note(control, "research") != a
