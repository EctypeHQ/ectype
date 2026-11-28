"""Where a scenario fingerprint came from (ADR-0025, section 6).

``provenance.config`` is the configuration of the *first* fingerprint of a chain: the fit, the
spec of an authored fingerprint, or the merge. ``mutate`` and ``calibrate`` keep it and add an
entry to ``provenance.lineage``; ``merge`` writes its own. A tool that compares rows with a
stored spec therefore has to know whether the spec still describes the fingerprint, and a merge
has to say what its inputs were. :func:`origin` answers both from the manifest, and the
scenario operations record its answer:

* every ``mutate`` lineage entry carries ``"origin"``, the origin of its parent, and
  ``"config": "parent"`` inside it (the stored configuration describes an ancestor);
* a merge records the origin of each input in ``population.components[k]["origin"]`` and in
  its lineage entry (``"origins"``).

Both are plain JSON inside fields every reader already keeps as they are (``lineage`` entries
are free-form; ``population`` is an open section), so older readers carry them along and ignore
them. No format change is needed.
"""

from __future__ import annotations

from typing import Any

from ectype.fingerprint.core import Fingerprint

#: lineage operations that change the model (after which a stored spec no longer describes it)
CHANGING_OPS = ("mutate", "calibrate", "merge", "interpolate", "confirm_constraint")


def _root(fp: Fingerprint) -> str:
    cfg = fp.manifest.provenance.config
    mode = str(cfg.get("mode", "")) if isinstance(cfg, dict) else ""
    if mode == "schema_driven":
        return "spec"
    if mode in ("merge", "interpolate"):
        comps = fp.manifest.population.model_dump().get("components") \
            if fp.manifest.population is not None else None
        kinds = {str((c.get("origin") or {}).get("source", "unknown"))
                 for c in (comps or []) if isinstance(c, dict)}
        if not kinds:
            return "unknown"
        return kinds.pop() if len(kinds) == 1 else "mixed"
    return "data"


def origin(fp: Fingerprint) -> dict[str, Any]:
    """What a fingerprint was made from and whether its stored spec describes it.

    ``source``: ``"spec"`` (built from a spec), ``"data"`` (fitted to a table), or for a merge
    the common source of its inputs (``"mixed"`` when they differ, ``"unknown"`` for a merge
    written before this was recorded). ``spec_current``: whether ``provenance.config["spec"]``
    describes this fingerprint (built from a spec, and no step since changed the model).
    ``steps``: the operations of ``provenance.lineage``, in order."""
    steps = [str(e.get("op", "")) for e in fp.manifest.provenance.lineage
             if isinstance(e, dict)]
    source = _root(fp)
    return {"source": source,
            "spec_current": source == "spec" and not any(s in CHANGING_OPS for s in steps),
            "steps": steps}


__all__ = ["CHANGING_OPS", "origin"]
