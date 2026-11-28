"""Temporal integration: fit a temporal section into a fingerprint, generate from it, and
validate temporal behaviour.

Temporal targets (ACF, seasonal profile, spectrum, trend, interarrival, burstiness,
transitions) are stored inside the temporal section rather than in the cross-sectional
calibration/sealed target sets: they only make sense for time-ordered output produced by
``generate_temporal``. The calibrator never adjusts temporal models, so these targets are
evaluation-only evidence.
"""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import polars as pl

from ectype.errors import FingerprintError, ProfilingError
from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.rng import stream
from ectype.temporal.contract import TemporalRequest
from ectype.types import LogicalType, Role

_NUMERIC = (LogicalType.CONTINUOUS, LogicalType.DISCRETE)

#: metric kinds evaluated per value column, by temporal shape
_SHAPE_METRICS = {
    "series": ("temporal.acf", "temporal.seasonal_profile", "temporal.spectrum",
               "temporal.trend"),
    "panel": ("temporal.acf", "temporal.trend"),
    "events": ("temporal.interarrival", "temporal.burstiness"),
}


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, float) and not np.isfinite(obj):
        return str(obj)
    return obj


def _temporal_targets(df: pl.DataFrame, shape: Any, value_cols: list[str],
                      columns: dict[str, ColumnSchema], policy: DisclosurePolicySpec,
                      seed: int) -> list[dict[str, Any]]:
    from ectype.validation.metrics.base import METRICS

    targets: list[dict[str, Any]] = []
    # Event metrics (interarrival, burstiness) measure the time column itself: it is always
    # a target column for events, whatever the mark (value) columns are.
    metric_cols = list(value_cols)
    if shape.shape == "events" and shape.time_col not in metric_cols:
        metric_cols = [shape.time_col, *metric_cols]
    for kind in _SHAPE_METRICS.get(shape.shape, ()):
        if kind not in METRICS:
            continue
        for col in metric_cols:
            if col not in columns:
                continue
            m = METRICS.get(kind)(time_col=shape.time_col)  # type: ignore[call-arg]
            cs = [columns[col]]
            if not m.applies_to(tuple(cs)):
                continue
            try:
                value = m.measure(df, cs, policy)
                floor = m.noise_floor(df, cs, policy, stream(seed, "temporal", kind, col),
                                      n_boot=8)
            except Exception as e:   # a metric that cannot measure this column is skipped
                targets.append({"id": f"{kind}:{col}", "skipped": str(e)})
                continue
            targets.append({
                "id": f"{kind}:{col}", "metric": kind, "columns": [col],
                "time_col": shape.time_col, "value": _json_safe(value),
                "tolerance": float(max(m.default_tolerance, floor * 1.5)),
            })
    return targets


def _constant_within(df: pl.DataFrame, entity_col: str, cols: list[str]) -> set[str]:
    """Columns with at most one value (nulls aside) on every entity's rows."""
    if not cols:
        return set()
    g = df.group_by(entity_col).agg([pl.col(c).drop_nulls().n_unique().alias(c)
                                     for c in cols])
    return {c for c in cols if g.height and int(cast(int, g[c].max()) or 0) <= 1}


def fit_temporal_section(df: pl.DataFrame, columns: list[ColumnSchema],
                         policy: DisclosurePolicySpec, seed: int, store: ArrayStore, *,
                         time_col: str | None = None, entity_col: str | None = None,
                         value_cols: list[str] | None = None,
                         **model_kwargs: Any) -> dict[str, Any] | None:
    """Detect the temporal shape and fit the matching model.

    Returns the manifest ``temporal`` section (JSON-safe, arrays in ``store``) or ``None`` for
    cross-sectional data.
    """
    from ectype.temporal import detect_temporal_shape, fit_temporal

    shape = detect_temporal_shape(df, time_col=time_col, entity_col=entity_col)
    if shape.shape == "cross_sectional" or shape.time_col is None:
        return None
    by_name = {c.name: c for c in columns}
    if value_cols is None:
        if shape.shape == "events":
            value_cols = [c.name for c in columns
                          if c.role == Role.FEATURE and c.name not in
                          (shape.time_col, shape.entity_col)
                          and c.logical_type in (*_NUMERIC, LogicalType.CATEGORICAL,
                                                 LogicalType.BOOLEAN)]
        else:
            value_cols = [c.name for c in columns
                          if c.role == Role.FEATURE and c.logical_type in _NUMERIC
                          and c.name not in (shape.time_col, shape.entity_col)]
            if shape.shape == "panel" and shape.entity_col is not None:
                # A column with one value on every row of each entity (a station's latitude)
                # has no course over time to model; with a seasonal scale per entity its
                # regressors are degenerate and no entity could be fitted (ADR-0020).
                constant = _constant_within(df, shape.entity_col, value_cols)
                value_cols = [c for c in value_cols if c not in constant]
    if shape.shape in ("series", "panel") and not value_cols:
        raise ProfilingError(f"temporal shape {shape.shape!r} detected but no numeric value "
                             f"columns to model; pass value_cols=")
    if shape.shape == "panel":
        # whole-number-ness and stored ranges come from the fingerprint's schema (ADR-0026)
        model_kwargs.setdefault("schemas", {c: by_name[c] for c in value_cols if c in by_name})
    model = fit_temporal(df, shape, value_cols, policy, seed, **model_kwargs)
    section = dict(model.to_section(store))
    section["enabled"] = True
    section["shape"] = {
        "shape": shape.shape, "time_col": shape.time_col, "entity_col": shape.entity_col,
        "cadence": getattr(shape, "cadence", None),
        "confidence": float(getattr(shape, "confidence", 1.0)),
    }
    section["value_cols"] = list(value_cols)
    section["targets"] = _temporal_targets(df, shape, list(value_cols), by_name, policy, seed)
    from ectype.temporal.panel import PanelModel

    if isinstance(model, PanelModel) and model.fit_frame is not None:
        from ectype.validation.panel import panel_targets

        section["panel_targets"] = panel_targets(model, by_name, policy, seed)
        from ectype.temporal.panel import describe_panel

        # what the fit found, in words, for the profile output and the report
        section["description"] = describe_panel(section, policy.profile)
    return _json_safe(section)


def _model_from_fp(fp: Fingerprint) -> Any:
    from ectype.temporal import temporal_model_from_section
    from ectype.temporal.panel import PanelModel

    sec = fp.manifest.temporal
    if sec is None or not sec.enabled:
        raise FingerprintError("this fingerprint has no temporal model; fit with "
                               "Profiler(temporal='auto') on time-ordered data")
    model = temporal_model_from_section(sec.model_dump(mode="json"), fp.arrays)
    if isinstance(model, PanelModel):
        model.apply_schemas({c.name: c for c in fp.manifest.columns})
    return model


#: request fields that set the window or the size of a temporal simulation
_SHAPE_FIELDS = ("mode", "start", "end", "periods", "n_rows")


def default_request(model: Any, request_kwargs: dict[str, Any]) -> TemporalRequest:
    """The request for ``request_kwargs``. For a panel, a request that names no window and
    no size (none of ``mode``, ``start``, ``end``, ``periods``, ``n_rows``) reproduces the
    source's shape (ADR-0026): ``mode="resample"`` over the fitted window, as many entities as
    the source (unless ``n_entities`` is given) and, unless ``count_policy`` is given,
    lifetimes drawn like the source's (``"natural"``). Anything else is taken as stated."""
    from ectype.temporal.panel import PanelModel

    kw = dict(request_kwargs)
    if isinstance(model, PanelModel) and not any(kw.get(k) is not None
                                                 for k in _SHAPE_FIELDS):
        kw["mode"] = "resample"
        if kw.get("count_policy") is None:
            kw["count_policy"] = "natural"
    kw = {k: v for k, v in kw.items() if v is not None}
    return TemporalRequest(**kw)


def enforce_rules(fp: Fingerprint, df: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """Apply to time-ordered output the bound rules that ordinary generation keeps: every
    confirmed constraint and every suggested ``bound`` (``col >= k``, ``col <= k``, ``col > k``,
    ``col < k``) whose columns are all in ``df`` and that held on every source row. A bound is
    applied by clipping (a value outside is set to the bound; for ``>`` and ``<`` on a
    whole-number column to the next whole number inside). Any other confirmed constraint is
    evaluated and its violations counted, not changed. Returns the frame and, per rule, the
    rows changed or violating."""
    import re

    from ectype.fingerprint import expressions

    rules: list[tuple[str, str]] = [(c.id, c.expression)
                                    for c in fp.manifest.constraints.confirmed]
    rules += [(s.id, s.expression) for s in fp.manifest.constraints.suggested
              if s.family == "bound" and s.violations == 0]
    by_name = {c.name: c for c in fp.manifest.columns}
    counts: dict[str, int] = {}
    pat = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(>=|<=|>|<)\s*(-?[0-9.]+(?:e-?[0-9]+)?)\s*$")
    for rid, expr in rules:
        m = pat.match(expr)
        if m and m.group(1) in df.columns and df.schema[m.group(1)].is_numeric():
            col, op, k = m.group(1), m.group(2), float(m.group(3))
            whole = df.schema[col].is_integer() or bool(
                by_name.get(col) is not None and by_name[col].integer_valued)
            x = pl.col(col)
            if op in (">=", ">"):
                bound = k if op == ">=" else (math.floor(k) + 1 if whole else k)
                bad = x < bound if op == ">=" else x <= k
            else:
                bound = k if op == "<=" else (math.ceil(k) - 1 if whole else k)
                bad = x > bound if op == "<=" else x >= k
            n = int(df.select(bad.sum()).item() or 0)
            if n:
                df = df.with_columns(pl.when(bad).then(pl.lit(bound)).otherwise(x)
                                     .cast(df.schema[col]).alias(col))
            counts[rid] = n
            continue
        try:
            res = expressions.evaluate(expr, df)
            if res.dtype != pl.Boolean:
                res = res.cast(pl.Boolean)
            counts[rid] = int((~res.fill_null(True)).sum())
        except Exception:  # noqa: BLE001 - a rule on columns the output does not have
            continue
    return df, counts


def generate_temporal(fp: Fingerprint, request: TemporalRequest | dict[str, Any] | None = None,
                      seed: int | None = None, **request_kwargs: Any) -> pl.DataFrame:
    """Generate time-ordered output from a fingerprint's temporal section.

    The output contains the time column, the entity column (panels/events with entities,
    regenerated identifiers) and the modeled value/mark columns. Trend extrapolation into a new
    period is a modeling assumption, recorded in the section's ``assumptions``.

    For a panel: one row per (entity, period), never a duplicate pair; a request with no
    window or size reproduces the source's shape (``default_request``); bound rules are
    applied as in ordinary generation (``enforce_rules``).
    """
    model = _model_from_fp(fp)
    if request is None:
        request = default_request(model, request_kwargs)
    elif isinstance(request, dict):
        request = TemporalRequest(**request)
    s = fp.manifest.generation.default_seed if seed is None else int(seed)
    out = model.generate(request, s)
    from ectype.temporal.panel import PanelModel

    if isinstance(model, PanelModel):
        out, counts = enforce_rules(fp, out)
        model.last_generation["rules"] = counts
    return cast(pl.DataFrame, out)


def validate_temporal(fp: Fingerprint, synthetic: pl.DataFrame) -> dict[str, Any]:
    """Evaluate the stored temporal targets on time-ordered synthetic output."""
    from ectype.validation.metrics.base import METRICS

    sec = fp.manifest.temporal
    if sec is None or not sec.enabled:
        raise FingerprintError("this fingerprint has no temporal section")
    data = sec.model_dump(mode="json")
    by_name = {c.name: c for c in fp.manifest.columns}
    policy = fp.manifest.disclosure_policy
    results = []
    for t in data.get("targets", []):
        if "metric" not in t:
            continue
        col = t["columns"][0]
        if col not in synthetic.columns or t["time_col"] not in synthetic.columns:
            results.append({**t, "distance": None, "passed": False,
                            "reason": "column missing from synthetic output"})
            continue
        m = METRICS.get(t["metric"])(time_col=t["time_col"])  # type: ignore[call-arg]
        try:
            cand = m.measure(synthetic, [by_name[col]], policy)
            d = float(m.distance(t["value"], cand))
        except Exception as e:
            results.append({**t, "distance": None, "passed": False, "reason": str(e)})
            continue
        results.append({"id": t["id"], "metric": t["metric"], "columns": t["columns"],
                        "distance": d, "tolerance": t["tolerance"],
                        "passed": d <= t["tolerance"]})
    n_pass = sum(1 for r in results if r["passed"])
    out = {"section": "temporal", "n_targets": len(results), "n_passed": n_pass,
           "passed": bool(results) and n_pass == len(results), "results": results,
           "assumptions": data.get("assumptions", [])}
    if not results:
        # zero checks is not evidence of temporal fidelity
        out["reason"] = "no temporal targets"
    return out
