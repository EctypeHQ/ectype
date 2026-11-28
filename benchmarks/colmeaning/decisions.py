"""The engine's decisions about each column of a fitted table, without any cell value.

``decisions(fp)`` reads a fingerprint and returns, per column: the role, the logical type,
whether a personal-data note was written and the kind it named (``phone number``,
``person or organisation name``, ...), and the entity groups (key column and attribute
columns). Notes are not copied: only the fixed phrase naming the kind is kept.
"""

from __future__ import annotations

import re
from typing import Any

_PERSONAL = re.compile(r"looks like personal data \(([^:()]+):")


def personal_kind(notes: list[str]) -> str | None:
    """The kind named by a personal-data note of the structural profiler, or None."""
    for n in notes:
        m = _PERSONAL.search(n)
        if m:
            return m.group(1).strip()
    return None


def decisions(fp: Any) -> dict[str, Any]:
    """``{"columns": [...], "entities": [...]}`` for a fitted :class:`ectype.Fingerprint`."""
    man = fp.manifest
    cols = []
    for c in man.columns:
        cols.append({
            "column": c.name,
            "role": str(c.role.value),
            "logical_type": str(c.logical_type.value),
            "personal_note": personal_kind(list(c.notes)),
            "n_unique": c.n_unique,
        })
    ents = [{"key": e.key, "attributes": [a.column for a in e.attributes],
             "anchor": e.anchor.column if e.anchor is not None else None}
            for e in man.model.entities]
    return {"columns": cols, "entities": ents}
