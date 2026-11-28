"""Fuzzed manifests never break the report's adapter (ADR-0016 section 3 and 4).

The manifest of the feature table (``report_table.py``, Gaussian copula) is mutated in every
way a format change or a damaged file could: for every key at every depth up to four (dicts
are walked, lists through their first two items) the key is deleted, renamed and given a value
of another type, and every dict gets an unknown sibling key. Every model kind, column role and
logical type is also set to an unknown string, the arrays and the diagnostics are dropped and
the format version is bumped.

For every mutant :func:`check_view` must hold: the adapter returns a view, without raising,
that converts to strict JSON, and the view renders to a complete page (all eight sections, no
part replaced by an error sentence) that names every record the adapter could not interpret.
A mutant that adds an unknown key at a level the adapter tracks, or sets an unknown kind or
role, must be named in the view (by an unread record or as the raw string the view carries).
"""

from __future__ import annotations

import html
import json
import time
from collections.abc import Iterator
from typing import Any

import pytest
from report_table import fit_feature_table

from ectype.reporting import view as v
from ectype.reporting.adapter import view_from_parts
from ectype.reporting.render import render

MAX_DEPTH = 4
UNKNOWN_KEY = "zz_unknown"
UNKNOWN_VALUE = {"a": 1}
UNKNOWN_WORD = "zz_never_heard_of"

#: parent paths (as tuples, list indices as ``int``) whose keys the adapter tracks
_TRACKED = {(), ("dataset",), ("disclosure_policy",), ("disclosure_diagnostics",), ("model",),
            ("constraints",), ("provenance",), ("diagnostics",)}


def _tracked(parent: tuple[Any, ...]) -> bool:
    return parent in _TRACKED or (len(parent) == 2 and parent[0] == "columns"
                                  and isinstance(parent[1], int))


def _dotted(path: tuple[Any, ...]) -> str:
    out = ""
    for p in path:
        out += f"[{p}]" if isinstance(p, int) else (f".{p}" if out else str(p))
    return out or "(top)"


def _copy(obj: Any) -> Any:
    return json.loads(json.dumps(obj))


def _node(root: Any, path: tuple[Any, ...]) -> Any:
    for p in path:
        root = root[p]
    return root


def _other_type(x: Any) -> Any:
    """dict -> list, list -> string, string -> number, number -> None, None -> dict."""
    if isinstance(x, dict):
        return ["zz"]
    if isinstance(x, list):
        return "zz"
    if isinstance(x, str):
        return 7
    if isinstance(x, (int, float)):           # bool included
        return None
    return {"zz": 1}


def _walk(node: Any, path: tuple[Any, ...], depth: int
          ) -> Iterator[tuple[str, tuple[Any, ...]]]:
    """``("key", path)`` for every key at depth ``<= MAX_DEPTH`` and ``("dict", path)`` for
    every dict whose keys are at such a depth, in document order."""
    if isinstance(node, dict):
        if depth <= MAX_DEPTH:
            yield "dict", path
        for key in list(node):
            if depth <= MAX_DEPTH:
                yield "key", (*path, key)
            if depth < MAX_DEPTH:
                yield from _walk(node[key], (*path, key), depth + 1)
    elif isinstance(node, list):
        for i, item in enumerate(node[:2]):
            yield from _walk(item, (*path, i), depth)


def _set_all(node: Any, key: str, value: str, where: tuple[str, ...] = ()) -> None:
    """Set ``key`` to ``value`` in every dict below ``node`` that has it."""
    if isinstance(node, dict):
        if key in node and isinstance(node[key], str):
            node[key] = value
        for k, x in node.items():
            _set_all(x, key, value, (*where, str(k)))
    elif isinstance(node, list):
        for x in node:
            _set_all(x, key, value, where)


def _mutants(manifest: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any], str | None]]:
    """``(label, mutant, name the view must carry or None)``."""
    for what, path in _walk(manifest, (), 1):
        if what == "dict":
            m = _copy(manifest)
            _node(m, path)[UNKNOWN_KEY] = dict(UNKNOWN_VALUE)
            yield (f"add {_dotted((*path, UNKNOWN_KEY))}", m,
                   UNKNOWN_KEY if _tracked(path) else None)
            continue
        parent, key = path[:-1], path[-1]
        m = _copy(manifest)
        del _node(m, parent)[key]
        yield f"delete {_dotted(path)}", m, None
        m = _copy(manifest)
        node = _node(m, parent)
        node[f"{key}_renamed"] = node.pop(key)
        yield f"rename {_dotted(path)}", m, f"{key}_renamed" if _tracked(parent) else None
        m = _copy(manifest)
        node = _node(m, parent)
        node[key] = _other_type(node[key])
        yield f"retype {_dotted(path)}", m, None
    m = _copy(manifest)
    _set_all(m.get("model"), "kind", UNKNOWN_WORD)
    yield "every model kind unknown", m, UNKNOWN_WORD
    m = _copy(manifest)
    for c in m.get("columns", []):
        c["role"] = UNKNOWN_WORD
    yield "every role unknown", m, UNKNOWN_WORD
    m = _copy(manifest)
    for c in m.get("columns", []):
        c["logical_type"] = UNKNOWN_WORD
    yield "every logical type unknown", m, UNKNOWN_WORD
    for version in ("0.9.0", "7.0.0"):
        m = _copy(manifest)
        m["fingerprint_version"] = version
        yield f"fingerprint_version {version}", m, version


def mutants(manifest: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Deterministic mutants of a manifest: ``(label, mutated deep copy)``."""
    for label, m, _expect in _mutants(manifest):
        yield label, m


SECTIONS = ("overview", "quality", "columns", "relationships", "structure", "privacy", "alerts",
            "reading")


def check_view(view: v.ReportView, label: str) -> str:
    """What must hold for the view of every mutant; returns the view as JSON.

    The view converts to strict JSON, and it renders to a complete page: all eight sections
    are there, and everything the adapter could not interpret is named on the page."""
    assert isinstance(view, v.ReportView), label
    blob = json.dumps(view.to_dict(), allow_nan=False)
    page = render(view, detail="compact")
    for sid in SECTIONS:
        assert page.count(f'<section id="{sid}"') == 1, f"{label}: section {sid}"
    # no part of the page fell back to the renderer's guard (the adapter's own "No chart: ..."
    # notes are a labelled degradation, not a failure)
    assert "could not be drawn: " not in page, label
    assert "This column could not be drawn." not in page, label
    for u in view.all_unread():
        assert html.escape(u.where or "unknown place") in page, f"{label}: {u.where} not named"
    return blob


@pytest.fixture(scope="module")
def parts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    fp = fit_feature_table("gaussian_copula")
    return (fp.manifest.model_dump(mode="json"), fp.arrays.as_dict(), dict(fp.diagnostics),
            [t.model_dump(mode="json") for t in fp.calibration.targets])


def _run(label: str, manifest: Any, arrays: Any, diagnostics: Any, calibration: Any,
         expect: str | None, stats: dict[str, Any]) -> None:
    stats["mutants"] += 1
    try:
        view = view_from_parts(manifest, arrays, diagnostics=diagnostics,
                               calibration=calibration)
    except Exception as e:  # noqa: BLE001 - counted and reported
        stats["raised"].append(f"{label}: {type(e).__name__}: {e}")
        return
    blob = check_view(view, label)
    if view.all_unread():
        stats["with_unread"] += 1
    if expect is not None and expect not in blob:
        stats["unnamed"].append(label)


def test_no_mutant_breaks_the_adapter(parts, capsys):
    manifest, arrays, diagnostics, calibration = parts
    stats: dict[str, Any] = {"mutants": 0, "raised": [], "with_unread": 0, "unnamed": []}
    start = time.perf_counter()
    for label, m, expect in _mutants(manifest):
        _run(label, m, arrays, diagnostics, calibration, expect, stats)
    # the container's diagnostics, the arrays and the targets
    for key in list(diagnostics):
        d = dict(diagnostics)
        del d[key]
        _run(f"diagnostics: delete {key}", manifest, arrays, d, calibration, None, stats)
        d = dict(diagnostics)
        d[f"{key}_renamed"] = d.pop(key)
        _run(f"diagnostics: rename {key}", manifest, arrays, d, calibration,
             f"{key}_renamed", stats)
        d = dict(diagnostics)
        d[key] = _other_type(d[key])
        _run(f"diagnostics: retype {key}", manifest, arrays, d, calibration, None, stats)
    assoc = diagnostics.get("associations", {})
    for key in list(assoc):
        d = {**diagnostics, "associations": {**assoc, key: _other_type(assoc[key])}}
        _run(f"diagnostics: retype associations.{key}", manifest, arrays, d, calibration,
             None, stats)
    _run("diagnostics: unknown key", manifest, arrays,
         {**diagnostics, UNKNOWN_KEY: dict(UNKNOWN_VALUE)}, calibration, UNKNOWN_KEY, stats)
    _run("no arrays", manifest, {}, diagnostics, calibration, None, stats)
    _run("arrays of the wrong type", manifest, {k: "zz" for k in arrays}, diagnostics,
         calibration, None, stats)
    _run("no diagnostics", manifest, arrays, None, calibration, None, stats)
    _run("no calibration", manifest, arrays, diagnostics, None, None, stats)
    _run("calibration of the wrong type", manifest, arrays, diagnostics,
         [None, 3, {"metric": 5}], None, stats)
    _run("nothing but the manifest", manifest, None, None, None, None, stats)
    elapsed = time.perf_counter() - start
    with capsys.disabled():
        print(f"\nfuzz: {stats['mutants']} mutants in {elapsed:.1f} s, "
              f"{len(stats['raised'])} raised, {stats['with_unread']} with unread records, "
              f"{len(stats['unnamed'])} not named")
    assert stats["raised"] == [], stats["raised"][:10]
    assert stats["unnamed"] == [], stats["unnamed"][:10]
    assert 300 <= stats["mutants"] <= 3000
    assert stats["with_unread"] > 0


def test_the_mutants_are_deterministic(parts):
    manifest = parts[0]
    a = [label for label, _ in mutants(manifest)]
    b = [label for label, _ in mutants(manifest)]
    assert a == b and len(set(a)) == len(a)


def test_the_manifest_is_not_changed_by_the_adapter(parts):
    manifest, arrays, diagnostics, calibration = parts
    before = json.dumps(manifest, sort_keys=True)
    view_from_parts(manifest, arrays, diagnostics=diagnostics, calibration=calibration)
    assert json.dumps(manifest, sort_keys=True) == before
