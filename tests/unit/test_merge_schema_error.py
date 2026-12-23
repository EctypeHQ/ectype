"""The merge error names the column and what about it differs (0.3.3)."""

from __future__ import annotations

from ectype.scenarios.merge import _schema_difference

A = [("id", "integer", "identifier"), ("x", "float", "measure"), ("y", "float", "measure")]


def test_type_role_missing_and_order() -> None:
    b = [("id", "integer", "measure"), ("x", "integer", "measure"), ("z", "float", "measure")]
    text = _schema_difference(A, b, 2)
    assert "the role of 'id' is identifier in fingerprint 0 and measure in fingerprint 2" in text
    assert "the logical type of 'x' is float in fingerprint 0 and integer in fingerprint 2" in text
    assert "'y' is only in fingerprint 0" in text and "'z' is only in fingerprint 2" in text
    assert _schema_difference(A, A[::-1], 1) == "the columns are in a different order"


def test_a_long_list_is_cut() -> None:
    b = [(f"c{i}", "float", "measure") for i in range(9)]
    assert _schema_difference(b, [], 1).endswith("; and 3 more")
