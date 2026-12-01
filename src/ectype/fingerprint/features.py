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
}


def required_features(manifest: Any) -> list[str]:
    """The sorted feature names ``manifest`` uses that a reader must know."""
    m = manifest.model
    out: set[str] = set()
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
    temporal = manifest.temporal
    extra = (temporal.model_extra or {}) if temporal is not None else {}
    fmt = extra.get("format")
    if extra.get("kind") == "panel" and isinstance(fmt, int) and fmt >= 2:
        out.add("panel_format_2")
    return sorted(out)


def unknown_features(requires: Any) -> list[str] | None:
    """The names in ``requires`` (as read from a manifest) this engine does not know, or
    ``None`` when ``requires`` is not a list of strings."""
    if requires is None:
        return []
    if not isinstance(requires, list) or not all(isinstance(x, str) for x in requires):
        return None
    return sorted({x for x in requires if x not in KNOWN_FEATURES})


__all__ = ["KNOWN_FEATURES", "required_features", "unknown_features"]
