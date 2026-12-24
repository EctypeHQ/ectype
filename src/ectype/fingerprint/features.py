"""The features a reader must know to generate from a fingerprint (ADR-0028).

``required_features(manifest)`` lists, for the manifest's content, the names of the features a
reader without them would get wrong: wrong values, or a failure that does not say why. The
writer stores them in ``manifest.requires``; a reader refuses a file that names one it does not
know (:class:`ectype.errors.UnsupportedFeatureError`) before it reads anything else. Features
whose absence only takes something away are never listed.

Rule for every later format: a feature that an older reader would get wrong gets a new name
here, in the release that adds it (``tests/unit/test_required_features.py`` enforces that
every version gate is either named here or declared harmless).
"""

from __future__ import annotations

from typing import Any, Final

from ectype.fingerprint.schema import ENTITY_LEVEL

#: the feature of a file written at the level that counts a known entity (ADR-0029): an older
#: reader does not know the level's name and would fail on it without saying why
LEVEL_FEATURE: Final = f"{ENTITY_LEVEL}_level"

#: every feature name this engine knows, with the design record that added it
KNOWN_FEATURES: Final[dict[str, str]] = {
    "coordinates": "ADR-0017",
    "stand_in_tokens": "ADR-0019",
    "copy_transform": "ADR-0021",
    "date_numbers": "ADR-0022",
    "ratio_sum": "ADR-0023",
    "structured_mixture": "ADR-0025",
    "panel_format_2": "ADR-0026",
    "constant_empty_indicator": "ADR-0031",
    "power_tail": "ADR-0032",
    "panel_format_3": "ADR-0030",
    LEVEL_FEATURE: "ADR-0029",
}


def _has_shape(node: Any) -> bool:
    """Whether any stored value distribution under ``node`` has a power tail."""
    if isinstance(node, dict):
        p = node.get("params")
        if node.get("kind") == "empirical" and isinstance(p, dict) and (
                p.get("lower_shape") or p.get("upper_shape")):
            return True
        return any(_has_shape(v) for v in node.values())
    return isinstance(node, (list, tuple)) and any(_has_shape(v) for v in node)


def required_features(manifest: Any) -> list[str]:
    """The sorted feature names ``manifest`` uses that a reader must know."""
    m = manifest.model
    out: set[str] = set()
    if str(manifest.disclosure_policy.profile) == ENTITY_LEVEL:
        out.add(LEVEL_FEATURE)
    if m.coordinates:
        out.add("coordinates")
    if any(spec.arrays for spec in m.stand_ins.values()):
        out.add("stand_in_tokens")
    if m.date_numbers:
        out.add("date_numbers")
    if any(t.kind == "copy" for t in m.transforms):
        out.add("copy_transform")
    if any(x.mode == "ratio" for x in m.sums):
        out.add("ratio_sum")
    if m.joint is not None and m.joint.kind == "mixture_of_structured_fingerprints":
        out.add("structured_mixture")
    # a constant's empty-cell indicator, a hidden column of the joint model (ADR-0031): a
    # reader without it cannot match the joint model's columns to its own
    from ectype.profiling.structural import empty_name
    if any(empty_name(c) in m.encodings for c in m.constants):
        out.add("constant_empty_indicator")
    # a tail that falls off as a power: a reader without the shape draws an exponential one
    if _has_shape(m.model_dump(mode="python")):
        out.add("power_tail")
    temporal = manifest.temporal
    extra = (temporal.model_extra or {}) if temporal is not None else {}
    fmt = extra.get("format")
    if extra.get("kind") == "panel" and isinstance(fmt, int) and fmt >= 2:
        out.add("panel_format_2")
    if extra.get("kind") == "panel" and isinstance(fmt, int) and fmt >= 3:
        out.add("panel_format_3")
    return sorted(out)


def unknown_features(requires: Any) -> list[str] | None:
    """The names in ``requires`` (as read from a manifest) this engine does not know, or
    ``None`` when ``requires`` is not a list of strings."""
    if requires is None:
        return []
    if not isinstance(requires, list) or not all(isinstance(x, str) for x in requires):
        return None
    return sorted({x for x in requires if x not in KNOWN_FEATURES})


__all__ = ["KNOWN_FEATURES", "LEVEL_FEATURE", "required_features", "unknown_features"]
