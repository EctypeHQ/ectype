"""The disclosure levels and what each one protects (ADR-0029, the dial).

One dial, four ordered levels; each existing name keeps its meaning:

``research``   minimum 1, rows are counted (with a minimum of 1 a unit count changes nothing);
``standard``   minimum 10, rows are counted (as before ADR-0029, bit for bit);
``entity``     minimum 10, the *known* entity is counted: a declared ``privacy_unit=``, the
               reference keys (ADR-0013) and the entity of a confirmed ``temporal=``; rows
               where no entity is known;
``strict``     minimum 20, also the entity of a *suggested* panel or event sequence
               (ADR-0020); rows where none is known or suggested.

``entity`` is a working name: it lives in one constant, :data:`ENTITY_LEVEL`
(``fingerprint.schema``), and everything else reads it from there.

Who is protected is a statement about the table (``privacy_unit=`` names the column when the
engine cannot know it); how much is withheld is the level. The floor is the same at every
level: fewer than the level's minimum (of rows or of units) never decides anything stored or
generated, no source row is stored, loading never runs code.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from ectype.fingerprint.schema import ENTITY_LEVEL

__all__ = ["ENTITY_LEVEL", "LEVELS", "UNIT_SOURCES", "counts_units", "level_lines",
           "protects", "unit_level", "units_counted_by"]

#: the levels, from the least to the most withheld
LEVELS: Final = ("research", "standard", ENTITY_LEVEL, "strict")

#: what a level counts as units: ``declared`` (``privacy_unit=``), ``reference`` (columns with
#: the role ``reference``), ``temporal`` (the entity of a confirmed ``temporal=``) and
#: ``suggested`` (the entity of the first suggested panel or event sequence). A level absent
#: here (``research``, ``standard``, ``custom``) counts rows.
UNIT_SOURCES: Final[Mapping[str, tuple[str, ...]]] = {
    ENTITY_LEVEL: ("declared", "reference", "temporal"),
    "strict": ("declared", "reference", "temporal", "suggested"),
}


def units_counted_by(profile: str) -> tuple[str, ...]:
    """The unit sources a level counts (empty: it counts rows)."""
    return tuple(UNIT_SOURCES.get(str(profile), ()))


def counts_units(profile: str) -> bool:
    """Whether a level counts units where it knows them."""
    return bool(units_counted_by(profile))


def unit_level() -> str:
    """The lowest level that counts a known entity."""
    return next(lv for lv in LEVELS if counts_units(lv))


def protects(profile: str, minimum: int) -> str:
    """What a level protects, in one plain sentence."""
    m = int(minimum)
    if profile == "research":
        return (f"Level 'research': every stored statistic stands for at least {m} row; "
                f"nothing is withheld for privacy and the file is sensitive.")
    if profile == ENTITY_LEVEL:
        return (f"Level '{ENTITY_LEVEL}': every stored statistic stands for at least {m} "
                f"distinct entities when the entity is known (a declared privacy unit, a "
                f"reference key, a confirmed panel), and for at least {m} rows otherwise.")
    if profile == "strict":
        return (f"Level 'strict': every stored statistic stands for at least {m} distinct "
                f"entities when the entity is known or suggested (a panel or event sequence "
                f"the engine found), and for at least {m} rows otherwise.")
    if profile == "standard":
        return (f"Level 'standard': every stored statistic stands for at least {m} rows; "
                f"rows are counted, so an entity that owns many rows is not counted as one.")
    return (f"A custom policy: every stored statistic stands for at least {m} rows; rows "
            f"are counted.")


def _round_sig(x: float) -> int:
    """``x`` rounded to two significant digits (as the record rounds its counts)."""
    import math

    if not x or x <= 0:
        return 0
    step = 10 ** max(int(math.floor(math.log10(x))) - 1, 0)
    return int(round(x / step) * step)


def _as_dict(manifest: Any) -> dict[str, Any]:
    """A manifest (the model or its JSON form) as a plain dict."""
    if hasattr(manifest, "model_dump"):
        return manifest.model_dump(mode="json")
    return dict(manifest) if isinstance(manifest, Mapping) else {}


def _typical_group(fingerprint: Any, column: str) -> float:
    """The median number of rows per key of a reference column, from its stored group-size
    model (a share per size, by rows: per key it is the share over the size); NaN when the
    model is not a list of sizes."""
    import numpy as np

    try:
        spec = fingerprint.manifest.model.marginals[column]
        arr = fingerprint.spec_arrays(spec)
        values = np.asarray(arr["values"], dtype=float)
        probs = np.asarray(arr["probs"], dtype=float)
    except Exception:  # no such model, or not a finite support
        return float("nan")
    ok = values >= 1
    if not ok.any():
        return float("nan")
    w = probs[ok] / values[ok]
    order = np.argsort(values[ok])
    cum = np.cumsum(w[order]) / w.sum()
    return float(values[ok][order][int(np.searchsorted(cum, 0.5))])


def _entities_not_counted(man: Mapping[str, Any]) -> list[tuple[str, str, float]]:
    """``(column, what, typical rows)`` of the entities the file knows or was told about and
    its level does not count: reference keys (counted from the entity level) and a suggested
    panel's or event sequence's entity (counted at ``strict``)."""
    pol = man.get("disclosure_policy") or {}
    counted = set(units_counted_by(str(pol.get("profile", ""))))
    diag = man.get("diagnostics") or {}
    rec = diag.get("privacy_unit") if isinstance(diag, Mapping) else None
    in_force = set(rec.get("columns") or []) if isinstance(rec, Mapping) else set()
    out: list[tuple[str, str, float]] = []
    if "reference" not in counted:
        for c in man.get("columns") or []:
            if isinstance(c, Mapping) and c.get("role") == "reference"                     and c.get("name") not in in_force:
                out.append((str(c.get("name")), "reference key", float("nan")))
    temporal = diag.get("temporal") if isinstance(diag, Mapping) else None
    if "suggested" not in counted and isinstance(temporal, Mapping):
        for sug in temporal.get("suggested") or []:
            if not isinstance(sug, Mapping):
                continue
            entity = sug.get("entity_col")
            per = sug.get("rows_per_entity") or []
            median = float(per[1]) if isinstance(per, list) and len(per) > 1 else 0.0
            if entity and median >= 2 and entity not in in_force:
                shape = ("suggested panel" if sug.get("shape") == "panel"
                         else "suggested event sequence")
                out.append((str(entity), shape, median))
            break
    return out


def level_lines(manifest: Any, fingerprint: Any = None) -> list[str]:
    """What the profile output, ``inspect`` and the report say about the level of a
    fingerprint: what it protects; for an entity the level does not count, that one such
    entity can reach the minimum alone, how many rows a typical one owns (a stored count) and
    which level counts it; with units counted, what was withheld and the cost figures.
    Derived from what the file stores (nothing here is written to the file). ``manifest``:
    the model or its JSON form; ``fingerprint`` (optional) gives the stored models, for the
    typical number of rows per key of a reference key."""
    man = _as_dict(manifest)
    pol = man.get("disclosure_policy") or {}
    profile = str(pol.get("profile", "standard"))
    m = int(pol.get("min_category_support", 10) or 1)
    lines = [protects(profile, m)]
    if m <= 1:
        return lines
    for col, what, median in _entities_not_counted(man):
        if what == "reference key" and fingerprint is not None:
            median = _typical_group(fingerprint, col)
        level = "strict" if what.startswith("suggested") else unit_level()
        typical = (f" (a median of {_round_sig(median)} rows each)" if median == median
                   and median >= 2 else "")
        lines.append(f"'{col}' is a {what}{typical} that this level does not count: one "
                     f"entity can reach the minimum of {m} rows alone. Level '{level}' "
                     f"counts it (policy='{level}', CLI --policy {level}).")
    diag = man.get("diagnostics") or {}
    rec = diag.get("privacy_unit") if isinstance(diag, Mapping) else None
    if counts_units(profile):
        if isinstance(rec, Mapping) and rec.get("withheld"):
            kinds = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in rec["withheld"].items())
            lines.append(f"Withheld at this level beyond the row rule: {kinds}.")
        if isinstance(rec, Mapping) and rec.get("cost"):
            cost = rec["cost"]
            parts = []
            if cost.get("pooled_label_share") is not None:
                parts.append(f"{cost['pooled_label_share']:.0%} of category cells carry a "
                             f"label pooled for privacy units")
            if cost.get("grid_intervals"):
                stored, full = cost["grid_intervals"]
                parts.append(f"{stored} of {full} quantile intervals the level's grid "
                             f"allows are stored")
            if parts:
                lines.append("Cost at fit time: " + "; ".join(parts) + ".")
        lines.append("What this costs in realism is not estimated at fit time; measure it "
                     "on generated rows: ectype validate (with --holdout), or a detector that "
                     "tells generated rows from the table's.")
    return lines
