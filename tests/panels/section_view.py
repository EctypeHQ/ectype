"""What a temporal section decides, apart from its statistics (panel stage of ADR-0031).

:func:`decisions` reads a temporal section (``fp.manifest.temporal.model_dump(mode="json")``)
into the things a fit decides from the presence or the count of rows, periods or entities
with a property, which fewer than the policy's minimum must not decide: the window, flags,
the scale and offset, bounds, states and their pooled values, outages, lifetimes, gaps, every
count, every text (with its numbers), which arrays and parameters exist.

:func:`selections` reads the choices made by comparing a statistic over all rows or entities
with a threshold (a level shift by its BIC gain, a seasonal period by its spectral peak, the
AR order by AIC, the family of the innovations, GARCH, partial periods by a median ratio).
They move with any row near their thresholds, like any statistic over at least the minimum;
the fourth form of the rule (extremes by rank only) is what applies to them, and it is tested
exactly, not here. Left out of both: coefficients, moments, quantiles, correlations, bounds
with ``m`` beyond them, the stored shares of kept values (stored counts, tested on their
own), and the number of entities (a named exception, see the design record).
"""

from __future__ import annotations

from typing import Any

from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import DisclosurePolicySpec
from ectype.temporal._counting import entities_counted


def rows_policy(name: str) -> DisclosurePolicySpec:
    """The minima of the level ``name`` with rows counted, whatever a confirmed entity is: the
    level ``strict`` counts a confirmed ``temporal=`` entity since ADR-0029, so the tests of the
    guards over rows at a minimum of 20 ask for them as a custom policy (which counts rows)."""
    pol = resolve_policy(name)
    return pol.model_copy(update={"profile": "custom"}) if name == "strict" else pol


def _plan(p: dict[str, Any]) -> dict[str, Any]:
    ev = p.get("evidence") or {}
    return {"kind": p.get("kind"), "dtype": p.get("dtype"), "whole": p.get("whole"),
            "scale": p.get("scale"), "offset": p.get("offset"), "lower": p.get("lower"),
            "state": None if p.get("state") is None else {
                k: v for k, v in p["state"].items() if k != "shares"},
            "bounds": p.get("bounds"), "reason": ev.get("reason"),
            "has_negative_share": "negative_share" in ev}


def _panel(sec: dict[str, Any], rows: int | None) -> dict[str, Any]:
    d = sec.get("diagnostics") or {}
    n_ent = sec.get("n_entities")

    def rel(v: Any) -> Any:
        # a count equal to the number of entities (a named exception) or to the table's rows
        # (treated as known) is read as "all"
        return "all entities" if v == n_ent else "all rows" if rows is not None and v == rows             else v

    def rel_ent(v: Any) -> Any:
        # a count of entities (n_entities_with_effects, an entity target's n): with entities
        # counted a stored count against the number of entities, read as rel(); with rows
        # counted (third round, accepted in the release review) read as it is stored: it counts
        # the entities with the minimum of rows one by one over the counted entities and does
        # not move with entities of fewer rows, while the number of entities does
        return rel(v) if entities_counted() else v

    out: dict[str, Any] = {
        "window": [sec.get("start"), sec.get("end"), sec.get("n_steps"), sec.get("cadence")],
        "columns": {c: _plan(p) for c, p in (sec.get("columns") or {}).items()},
        "params": (sec.get("entity_effects") or {}).get("params"),
        "drift_bound_keys": sorted(((sec.get("entity_effects") or {}).get("drift_bound")
                                    or {}).keys()),
        "entity_trend": sec.get("entity_trend"),
        "gap_rate": sec.get("gap_rate"),
        "lifetimes": {k: (v if k == "shares" else "array")
                      for k, v in (sec.get("lifetimes") or {}).items()},
        "copula": sec.get("innovation_copula") is not None,
        "xcorr_keys": sorted((sec.get("lagged_cross_correlation") or {}).keys()),
        "assumptions": sec.get("assumptions"),
        "description": [x for x in (sec.get("description") or [])
                        if "partial periods" not in x and not x.startswith("Seasonality")],
        "diagnostics": {k: (rel_ent(d.get(k)) if k == "n_entities_with_effects" else d.get(k))
                        for k in (
            "n_steps", "n_entities_with_effects", "periods_source", "balanced",
            "short_history", "entity_trend", "entity_spread_stored", "outages")},
        "states": {c: {k: v for k, v in st.items() if k != "shares"}
                   for c, st in (d.get("states") or {}).items()},
        "scales": {c: {"scale": s.get("scale"), "offset": s.get("offset"),
                       "reason": s.get("reason")}
                   for c, s in (d.get("scales") or {}).items()},
    }
    pt = sec.get("panel_targets") or {}
    out["panel_targets"] = {
        "n_rows": rel(pt.get("n_rows")),
        "targets": [(t["id"], rel(t.get("n")) if t["id"].startswith("panel.state")
                     else rel_ent(t.get("n"))) for t in pt.get("targets", [])]}
    return out


def _panel_selections(sec: dict[str, Any]) -> dict[str, Any]:
    d = sec.get("diagnostics") or {}
    return {
        "periods": sec.get("periods"),
        "regimes": {c: [r["start_step"] for r in g.get("regimes", [])]
                    for c, g in (sec.get("global") or {}).items()},
        "seasonal": {c: [(s["period"], s["harmonics"]) for s in g.get("seasonal", [])]
                     for c, g in (sec.get("global") or {}).items()},
        "residual": {c: {"ar_order": r["ar"]["order"], "garch": r.get("garch") is not None,
                         "innovation": (r.get("innovation") or {}).get("kind")}
                     for c, r in (sec.get("residual") or {}).items()},
        "exposure": {c: p.get("exposure") for c, p in (sec.get("columns") or {}).items()},
        "partial_periods": d.get("partial_periods"),
        "seasonality": d.get("seasonality"),
    }


def _events(sec: dict[str, Any]) -> dict[str, Any]:
    mk = sec.get("marks") or {}
    # (the window's ends are order statistics of entities' first and last events, with the
    # minimum of entities beyond each: they move by rank, tested exactly)
    return {
        "n_events": sec.get("n_events"),
        "lifetimes": ((sec.get("entities") or {}).get("lifetimes") is not None),
        "categorical": sorted((mk.get("categorical") or {}).keys()),
        "numeric": {c: {"by": v.get("by"),
                        "per_state": sorted((v.get("per_state") or {}).keys())}
                    for c, v in (mk.get("numeric") or {}).items()},
    }


def _series(sec: dict[str, Any]) -> dict[str, Any]:
    d = sec.get("diagnostics") or {}
    return {
        "window": [sec.get("start"), sec.get("end"), sec.get("n_steps"), sec.get("cadence")],
        "columns": {c: {"n_filled": (v.get("diagnostics") or {}).get("n_filled")}
                    for c, v in (sec.get("columns") or {}).items()},
        "diagnostics": {k: d.get(k) for k in ("n_steps", "n_duplicate_timestamps",
                                              "regularity", "n_gaps", "periods_source")},
    }


def selections(sec: dict[str, Any]) -> dict[str, Any]:
    """The choices of a section made by a statistic over all rows or entities (see above)."""
    kind = sec.get("kind")
    if kind == "panel":
        return _panel_selections(sec)
    if kind == "events":
        return {"process": (sec.get("process") or {}).get("kind"),
                "calendar": (sec.get("diagnostics") or {}).get("calendar")}
    return {c: {"trend": v["trend"]["kind"], "ar_order": v["ar"]["order"],
                "changepoints": v["trend"].get("changepoints"),
                "seasonal": [(s["period"], s["harmonics"]) for s in v["seasonal"]],
                "innovation": (v.get("innovation") or {}).get("kind")}
            for c, v in (sec.get("columns") or {}).items()}


def decisions(sec: dict[str, Any], rows: int | None = None) -> dict[str, Any]:
    """``rows``: the table's row count (treated as known), read as "all rows"."""
    kind = sec.get("kind")
    body = (_panel(sec, rows) if kind == "panel" else _events(sec) if kind == "events"
            else _series(sec))
    body["kind"] = kind
    body["shape"] = dict(sec.get("shape") or {})
    if kind == "events":
        # an event table's confidence is the detector's irregularity statistic over all events
        body["shape"].pop("confidence", None)
    body["targets"] = [(t.get("id"), "skipped" in t) for t in sec.get("targets", [])]
    return body


def differing(a: Any, b: Any, path: str = "") -> list[str]:
    """Paths at which two nested values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        for k in sorted(set(a) | set(b), key=str):
            out += differing(a.get(k, "<absent>"), b.get(k, "<absent>"), f"{path}.{k}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            out += differing(x, y, f"{path}[{i}]")
        return out
    return [] if a == b else [f"{path}: {a!r} -> {b!r}"]


__all__ = ["decisions", "differing"]
