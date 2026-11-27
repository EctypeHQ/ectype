"""LLM-assisted spec authoring (M35, design doc 8.2).

An LLM may *author specifications*, never records. :class:`ScenarioDraft` turns a
natural-language request into either

* ``target="mutate"``: keyword arguments for :func:`ectype.scenarios.mutate`, or
* ``target="spec"``: a dict for :func:`ectype.authoring.build_from_spec`.

Guarantees
----------
* **No rows reach the model.** The provider receives only :func:`manifest_summary`: column
  names, logical types, roles, category labels already stored in the fingerprint, and
  constraint expressions. No values, quantiles, moments, targets or sealed data.
* **Same validation path.** A mutate draft is dry-run through the scenario engine's own
  request handlers (unknown columns, out-of-range values, label checks, positive-definite
  projection of correlations, hard-constraint feasibility); a spec draft goes through
  :func:`~ectype.authoring.normalize_spec`, per-column marginal construction,
  expression type-checking and the latent positive-definiteness check. Problems are
  reported as human-readable reasons in ``draft.errors``.
* **Nothing executes implicitly.** Creating a draft never mutates, builds, generates or
  saves. Only an explicit ``draft.apply(fp)`` runs ``mutate`` / ``build_from_spec``.

Example::

    from ectype.llm import ScenarioDraft, RuleBasedProvider

    draft = ScenarioDraft.from_text("increase income by 10%", fp, provider=RuleBasedProvider())
    print(draft.diff_text())          # review
    if draft.valid:
        result = draft.apply(fp)      # explicit; returns a ScenarioResult
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ectype.errors import EctypeError, ScenarioError
from ectype.fingerprint.core import Fingerprint
from ectype.llm.providers import (
    PromptRequest,
    Provider,
    ProviderError,
    RuleBasedProvider,
    extract_json,
)
from ectype.types import LogicalType

if TYPE_CHECKING:
    from ectype.scenarios.mutate import ScenarioResult

#: mutate() keywords an authored draft may set (seed / n_sample stay under user control)
MUTATE_KEYS = ("shift", "scale", "mean_multiplier", "correlation", "category_probs",
               "missing_rate", "drift", "seasonality_strength", "preserve_dependencies")
TARGETS = ("mutate", "spec")
#: upper bound on ``build.n_reference`` for authored specs (the reference sample is held in
#: memory; matches the designer's scenario ``n_sample`` cap)
MAX_N_REFERENCE = 200_000
_ROW_KEYS = {"rows", "data", "records", "values", "sample", "samples", "examples"}
_MAX_LABELS = 50

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["target"],
    "additionalProperties": False,
    "properties": {
        "target": {"enum": ["mutate", "spec"]},
        "explanation": {"type": "string"},
        "mutate": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "shift": {"type": "object", "additionalProperties": {"type": "number"},
                          "description": "column -> additive delta"},
                "scale": {"type": "object", "additionalProperties": {"type": "number",
                                                                     "exclusiveMinimum": 0},
                          "description": "column -> spread factor about the mean"},
                "mean_multiplier": {"type": "object",
                                    "additionalProperties": {"type": "number",
                                                             "exclusiveMinimum": 0},
                                    "description": "column -> multiply every value (1.1 = +10%)"},
                "correlation": {"type": "array", "items": {
                    "type": "array", "prefixItems": [{"type": "string"}, {"type": "string"},
                                                     {"type": "number", "exclusiveMinimum": -1,
                                                      "exclusiveMaximum": 1}]},
                    "description": "[[a, b, latent_rho], ...]"},
                "category_probs": {"type": "object", "additionalProperties": {
                    "type": "object", "additionalProperties": {"type": "number", "minimum": 0,
                                                               "maximum": 1}},
                    "description": "column -> {existing label -> probability}"},
                "missing_rate": {"type": "object", "additionalProperties": {
                    "type": "number", "minimum": 0, "exclusiveMaximum": 1}},
                "drift": {"type": "object", "additionalProperties": {
                    "type": "object", "properties": {
                        "periods": {"type": "number"}, "mean_rate": {"type": "number"},
                        "shift_per_period": {"type": "number"},
                        "scale_rate": {"type": "number"},
                        "missing_rate_per_period": {"type": "number"}}}},
                "seasonality_strength": {"type": "object",
                                         "additionalProperties": {"type": "number",
                                                                  "minimum": 0}},
                "preserve_dependencies": {"type": "boolean"},
            },
        },
        "spec": {
            "type": "object",
            "description": "a build_from_spec dict: name, columns [{name, type: numeric|"
                           "categorical|boolean|datetime|identifier, dist: normal|lognormal|"
                           "gamma|beta|uniform|poisson|negbinom + params, probs, p, start, end, "
                           "missing}], correlations [{columns: [a, b], rho}], constraints "
                           "[expr], derived {col: expr}",
        },
    },
}

SYSTEM_PROMPT = """\
You translate a user's natural-language scenario into a declarative specification for the \
ectype engine. You author specifications only: never produce data rows, example \
records or sample values. You are shown only the fingerprint's schema (column names, types, \
roles, stored category labels and constraint expressions), never any data.

Reply with exactly one JSON object and nothing else, matching this JSON Schema:
{schema}

Rules:
- target "mutate" changes an existing fingerprint: use only column names from the schema; \
category labels must be existing labels; probabilities are in [0, 1]; missing rates in \
[0, 1); correlations strictly inside (-1, 1) and only between modeled columns; mean_multiplier \
and scale are positive factors (+10% -> 1.1).
- target "spec" builds a new fingerprint from scratch (use it when there is no fingerprint \
or the user asks for a new dataset).
- Put a one-sentence summary of what you changed in "explanation".
- If the request cannot be expressed, return target "mutate" with an empty "mutate" object \
and say why in "explanation".
"""


# ---------------------------------------------------------------------------------------------
# what the model may see
# ---------------------------------------------------------------------------------------------


def _stored_labels(fp: Fingerprint, col: str) -> list[str] | None:
    spec = fp.manifest.model.marginals.get(col)
    if spec is None or "labels" not in spec.arrays:
        return None
    try:
        labels = fp.arrays.get(spec.arrays["labels"])
    except KeyError:
        return None
    return [str(x) for x in np.asarray(labels).tolist()[:_MAX_LABELS]]


def manifest_summary(fp: Fingerprint | None) -> dict[str, Any]:
    """The only fingerprint information a provider receives (no rows, stats or targets)."""
    if fp is None:
        return {"fingerprint": None}
    m = fp.manifest
    model = m.model
    # a column computed as base +/- gap (a "difference" transform) is modeled through its
    # hidden gap; one computed by an identity (a op b) has no model and is not "modeled"
    gaps = {t.target: str(t.params.get("latent")) for t in model.transforms
            if t.kind == "difference"}
    cols = []
    for c in m.columns:
        slot = gaps.get(c.name, c.name)
        entry: dict[str, Any] = {"name": c.name, "type": c.logical_type.value,
                                 "role": c.role.value,
                                 "modeled": slot in model.marginals
                                 and slot in model.encodings}
        if c.logical_type in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
            labels = _stored_labels(fp, c.name)
            if labels is not None:
                entry["labels"] = labels
        cols.append(entry)
    return {
        "dataset": m.dataset.name,
        "columns": cols,
        "constraints": [c.expression for c in m.constraints.confirmed],
        "suggested_constraints": [s.expression for s in m.constraints.suggested],
        "derived": [d.column for d in model.derived],
        "joint_model": model.joint.kind if model.joint is not None else None,
        "temporal": bool(m.temporal is not None and m.temporal.enabled),
    }


def build_request(text: str, fp: Fingerprint | None, target: str = "auto") -> PromptRequest:
    schema_txt = json.dumps(OUTPUT_SCHEMA, indent=1, sort_keys=True)
    return PromptRequest(text=str(text), target=target, context=manifest_summary(fp),
                         system=SYSTEM_PROMPT.format(schema=schema_txt), schema=OUTPUT_SCHEMA)


# ---------------------------------------------------------------------------------------------
# normalisation and validation
# ---------------------------------------------------------------------------------------------


def _norm_correlation(raw: Any, errors: list[str]) -> list[list[Any]]:
    out: list[list[Any]] = []
    items: list[Any]
    if isinstance(raw, Mapping):
        items = []
        for k, v in raw.items():
            parts = [p.strip() for p in (k.split(",") if isinstance(k, str) else list(k))]
            items.append([*parts, v])
    elif isinstance(raw, list):
        items = raw
    else:
        errors.append(f"correlation must be a list of [a, b, rho], got {type(raw).__name__}")
        return out
    for it in items:
        if isinstance(it, Mapping) and "columns" in it:
            it = [*list(it["columns"]), it.get("rho")]
        if not isinstance(it, (list, tuple)) or len(it) != 3:
            errors.append(f"correlation entry {it!r} must be [a, b, rho]")
            continue
        out.append([str(it[0]), str(it[1]), it[2]])
    return out


def non_finite_numbers(obj: Any, path: str) -> list[str]:
    """Reasons for every NaN or infinite number inside ``obj`` (nested dicts/lists), e.g.
    ``"mutate.shift['x']: NaN is not a finite number"``. JSON-ish provider output may carry
    ``NaN``/``Infinity`` literals; no draft parameter accepts them."""
    out: list[str] = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        try:
            finite = math.isfinite(obj)
        except OverflowError:       # an int too large for a float
            finite = False
        if not finite:
            shown = "NaN" if isinstance(obj, float) and math.isnan(obj) else repr(obj)
            out.append(f"{path}: {shown} is not a finite number; every number in a draft "
                       f"must be finite")
        return out
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            out.extend(non_finite_numbers(v, f"{path}[{k!r}]"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.extend(non_finite_numbers(v, f"{path}[{i}]"))
    return out


def normalize_mutate(payload: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """JSON-safe mutate kwargs (correlation as ``[[a, b, rho], ...]``) and structural errors."""
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        return {}, [f"'mutate' must be an object, got {type(payload).__name__}"]
    unknown = sorted(set(payload) - set(MUTATE_KEYS))
    if unknown:
        errors.append(f"unknown mutate parameter(s) {unknown}; allowed: {list(MUTATE_KEYS)}")
    out: dict[str, Any] = {}
    errors.extend(non_finite_numbers({k: v for k, v in payload.items() if k in MUTATE_KEYS},
                                     "mutate"))
    for k in MUTATE_KEYS:
        if k not in payload or payload[k] is None:
            continue
        v = payload[k]
        if k == "correlation":
            v = _norm_correlation(v, errors)
            if not v:
                continue
        elif k == "preserve_dependencies":
            if not isinstance(v, bool):
                errors.append("preserve_dependencies must be true or false")
                continue
        elif not isinstance(v, Mapping):
            errors.append(f"{k} must be an object {{column: value}}, got {type(v).__name__}")
            continue
        elif not v:
            continue
        else:
            v = {str(c): (dict(x) if isinstance(x, Mapping) else x) for c, x in v.items()}
        out[k] = v
    if not any(k in out for k in MUTATE_KEYS if k != "preserve_dependencies") and not errors:
        errors.append("the draft requests no change")
    return out, errors


def to_mutate_kwargs(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Python ``mutate()`` keyword arguments from the JSON-safe form."""
    kw = {k: v for k, v in payload.items() if k in MUTATE_KEYS}
    if "correlation" in kw:
        kw["correlation"] = {(a, b): float(r) for a, b, r in kw["correlation"]}
    return kw


def validate_mutate(fp: Fingerprint, payload: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Dry-run ``payload`` through mutate's own request handlers. Returns (errors, notes).

    Each parameter is checked on a fresh working copy so that every problem is reported;
    nothing is generated and the fingerprint is not modified.
    """
    import importlib

    # the module, not the ``mutate`` function the package re-exports under the same name
    mm = importlib.import_module("ectype.scenarios.mutate")

    errors: list[str] = []
    notes: list[str] = []
    preserve = bool(payload.get("preserve_dependencies", True))

    def run(label: str, fn: Any) -> Any:
        st = mm._State(fp)
        try:
            fn(st)
        except (ScenarioError, EctypeError, ValueError, TypeError, KeyError) as exc:
            msg = str(exc).strip("'\"")
            errors.append(msg if label in msg else f"{label}: {msg}")
            return None
        notes.extend(st.notes)
        for m in st.infeasible:
            notes.append(f"approximate: {m}")
        return st

    sh = dict(payload.get("shift") or {})
    sc = dict(payload.get("scale") or {})
    mul = dict(payload.get("mean_multiplier") or {})
    mr = dict(payload.get("missing_rate") or {})
    if payload.get("drift"):
        current = mm.current_missing_rates(fp)
        tmp: list[str] = []
        try:
            for col in payload["drift"]:
                if col not in fp.manifest.column_names:
                    raise ScenarioError(f"drift: unknown column {col!r}")
            mm._expand_drift(dict(payload["drift"]), mul, sc, sh, mr, current, tmp)
            notes.extend(tmp)
        except (ScenarioError, TypeError, ValueError) as exc:
            errors.append(f"drift: {exc}")
    # one column at a time, so every problem is reported; columns linked by a structural
    # transform (end = start + gap) go together, because a request on the computed column is
    # met net of what its inputs do in the same request
    for group in mm.linked_groups(fp, [*mul, *sc, *sh]):
        label = (f"column {group[0]!r}" if len(group) == 1
                 else "columns " + ", ".join(repr(c) for c in group))
        run(label, lambda st, g=group: mm._apply_affine(
            st, {c: sh[c] for c in g if c in sh}, {c: sc[c] for c in g if c in sc},
            {c: mul[c] for c in g if c in mul}))
    for col, probs in dict(payload.get("category_probs") or {}).items():
        run("category_probs", lambda st, c=col, p=probs: mm._apply_category_probs(
            st, {c: p}, preserve))
    for group in mm.linked_groups(fp, list(mr)):
        run("missing_rate", lambda st, g=group: mm._apply_missing(st, {c: mr[c] for c in g}))
    corr = payload.get("correlation")
    if corr:
        for a, b, rho in corr:   # individually, so each bad pair is named ...
            run("correlation", lambda st, x=a, y=b, v=rho: mm._apply_correlation(
                st, [(x, y, v)], preserve))
        if len(corr) > 1 and not any(e.startswith("correlation") or "correlation" in e
                                     for e in errors):
            run("correlation", lambda st: mm._apply_correlation(   # ... then jointly
                st, [tuple(x) for x in corr], preserve))
    if payload.get("seasonality_strength"):
        run("seasonality_strength", lambda st: mm._apply_seasonality(
            st, dict(payload["seasonality_strength"])))
    return list(dict.fromkeys(errors)), list(dict.fromkeys(notes))


def validate_spec(spec: Mapping[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate a ``build_from_spec`` dict without building it. Returns (normalised, errors)."""
    from ectype.authoring import spec as sp
    from ectype.fingerprint import expressions
    from ectype.scenarios.feasibility import explain_not_pd, min_eigenvalue

    if not isinstance(spec, Mapping):
        return None, [f"'spec' must be an object, got {type(spec).__name__}"]
    non_finite = non_finite_numbers(spec, "spec")
    if non_finite:
        return None, non_finite
    rows = sorted(_ROW_KEYS & set(spec))
    if rows:
        return None, [f"spec contains record-like keys {rows}: an authored spec may describe "
                      f"distributions only, never rows"]
    try:
        norm = sp.normalize_spec({k: v for k, v in spec.items() if k != "build"})
    except (ScenarioError, EctypeError, ValueError, TypeError, KeyError) as exc:
        return None, [f"spec: {exc}"]
    errors: list[str] = []
    schemas = {}
    for c in norm["columns"]:
        try:
            cs, _model, _ident = sp._schema_and_marginal(c)
            schemas[cs.name] = cs
        except Exception as exc:  # noqa: BLE001 - surface the reason
            errors.append(f"column {c['name']!r}: {exc}")
    if not errors:
        from ectype.fingerprint.schema import ColumnSchema
        from ectype.types import Role

        for d in norm["derived"]:
            try:
                schemas[d["column"]] = ColumnSchema(
                    name=d["column"], logical_type=LogicalType(d["logical_type"]),
                    role=Role.DERIVED, physical_dtype=d["dtype"])
            except ValueError as exc:
                errors.append(f"derived column {d['column']!r}: {exc}")
        for d in norm["derived"]:
            try:
                expressions.check(d["expression"], schemas)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"derived column {d['column']!r}: {exc}")
        for c in norm["constraints"]:
            try:
                expressions.check(c["expression"], schemas)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"constraint {c['id']!r}: {exc}")
    features = [c["name"] for c in norm["columns"] if c["type"] != "identifier"]
    if norm["correlations"] and features:
        r = sp._latent_matrix(features, norm["correlations"])
        if min_eigenvalue(r) < 1e-8:
            stated = {(c["columns"][0], c["columns"][1]): c["rho"] for c in norm["correlations"]}
            errors.append("contradictory correlation spec: "
                          + explain_not_pd(r, features, stated))
    if "build" in spec:
        build = dict(spec["build"] or {})
        bad = set(build) - {"policy", "n_reference", "seed", "sealed_fraction"}
        if bad:
            errors.append(f"unknown build options {sorted(bad)}")
        n_ref = build.get("n_reference")
        if n_ref is not None and (isinstance(n_ref, bool) or not isinstance(n_ref, int)
                                  or not 1 <= n_ref <= MAX_N_REFERENCE):
            errors.append(f"build.n_reference must be an integer in [1, {MAX_N_REFERENCE}], "
                          f"got {n_ref!r}")
    return norm, errors


# ---------------------------------------------------------------------------------------------
# human-readable diff
# ---------------------------------------------------------------------------------------------


def _fmt(x: Any) -> str:
    if isinstance(x, float):
        if not math.isfinite(x):
            return str(x)
        if abs(x) >= 1e9 or (x != 0 and abs(x) < 1e-3):
            return f"{x:.3e}"
        return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4g}"
    return str(x)


def mutate_diff(fp: Fingerprint, payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Requested changes against the fingerprint's *model* (no data is read)."""
    import importlib

    from ectype.models.copulas import GaussianCopula

    m = fp.manifest
    out: list[dict[str, Any]] = []
    # the model's own mean: of the marginal, or base +/- gap for a column a transform computes
    state = importlib.import_module("ectype.scenarios.mutate")._State(fp)

    def mean_of(col: str) -> float | None:
        try:
            mu = state.model_mean(col, new=False)
        except Exception:  # noqa: BLE001
            return None
        return None if mu is None else float(mu)

    def add(kind: str, cols: list[str], before: Any, after: Any, text: str) -> None:
        out.append({"kind": kind, "columns": cols, "from": before, "to": after, "text": text})

    for col, k in dict(payload.get("mean_multiplier") or {}).items():
        mu = mean_of(col)
        try:
            after = None if mu is None else mu * float(k)
        except (TypeError, ValueError):
            after = None
        add("mean_multiplier", [col], mu, after,
            f"{col}: mean {_fmt(mu)} -> {_fmt(after)} (x{_fmt(k)})")
    for col, f in dict(payload.get("scale") or {}).items():
        add("scale", [col], 1.0, f, f"{col}: spread x{_fmt(f)} about the mean (mean kept)")
    for col, d in dict(payload.get("shift") or {}).items():
        mu = mean_of(col)
        try:
            after = None if mu is None else mu + float(d)
        except (TypeError, ValueError):
            after = None
        add("shift", [col], mu, after, f"{col}: shift by {_fmt(d)} (mean {_fmt(mu)} -> "
                                       f"{_fmt(after)})")
    for col, r in dict(payload.get("missing_rate") or {}).items():
        before = None
        try:
            before = m.column(col).null_fraction
        except KeyError:
            pass
        add("missing_rate", [col], before, r, f"{col}: missing rate {_fmt(before)} -> {_fmt(r)}")
    for col, probs in dict(payload.get("category_probs") or {}).items():
        cur: dict[str, float] = {}
        spec = m.model.marginals.get(col)
        if spec is not None and "labels" in spec.arrays and "probs" in spec.arrays:
            labs = [str(x) for x in np.asarray(fp.arrays.get(spec.arrays["labels"])).tolist()]
            ps = np.asarray(fp.arrays.get(spec.arrays["probs"]), dtype=float)
            cur = {lab: float(p) for lab, p in zip(labs, ps / max(ps.sum(), 1e-300),
                                                    strict=False)}
        for lab, p in dict(probs).items():
            add("category_probs", [col], cur.get(str(lab)), p,
                f"{col}: P({lab}) {_fmt(cur.get(str(lab)))} -> {_fmt(p)} (other labels "
                f"rescale proportionally)")
    corr = payload.get("correlation") or []
    if corr:
        cop = None
        j = m.model.joint
        if j is not None and j.kind == GaussianCopula.kind:
            try:
                cop = GaussianCopula.from_spec(j, fp.arrays)
            except Exception:  # noqa: BLE001
                cop = None
        for a, b, rho in corr:
            before = None
            if cop is not None and a in cop.columns and b in cop.columns:
                before = float(cop.corr[cop.columns.index(a), cop.columns.index(b)])
            add("correlation", [a, b], before, rho,
                f"corr({a}, {b}) latent {_fmt(before)} -> {_fmt(rho)}")
    for col, d in dict(payload.get("drift") or {}).items():
        add("drift", [col], None, d, f"{col}: drift {json.dumps(d, sort_keys=True)}")
    for col, f in dict(payload.get("seasonality_strength") or {}).items():
        add("seasonality_strength", [col], 1.0, f, f"{col}: seasonal amplitude x{_fmt(f)}")
    if payload.get("preserve_dependencies") is False:
        add("preserve_dependencies", [], True, False,
            "dependencies: plain nearest correlation (requested entries not held fixed)")
    return out


def spec_diff(norm: Mapping[str, Any] | None, fp: Fingerprint | None = None
              ) -> list[dict[str, Any]]:
    if not norm:
        return []
    out: list[dict[str, Any]] = []
    existing = set(fp.manifest.column_names) if fp is not None else set()
    for c in norm.get("columns", []):
        desc = c["type"] + (f" {c['dist']}" if c.get("dist") else "")
        if c.get("params"):
            desc += " " + ", ".join(f"{k}={_fmt(v)}" for k, v in c["params"].items())
        if c.get("probs"):
            desc += " " + ", ".join(f"{k}:{_fmt(v)}" for k, v in c["probs"].items())
        mark = "~" if c["name"] in existing else "+"
        out.append({"kind": "column", "columns": [c["name"]], "from": None, "to": desc,
                    "text": f"{mark} column {c['name']}: {desc}"})
    for c in norm.get("correlations", []):
        a, b = c["columns"]
        out.append({"kind": "correlation", "columns": [a, b], "from": None, "to": c["rho"],
                    "text": f"+ corr({a}, {b}) = {_fmt(c['rho'])} ({c['method']})"})
    for c in norm.get("constraints", []):
        out.append({"kind": "constraint", "columns": [], "from": None, "to": c["expression"],
                    "text": f"+ constraint {c['id']}: {c['expression']}"})
    for d in norm.get("derived", []):
        out.append({"kind": "derived", "columns": [d["column"]], "from": None,
                    "to": d["expression"], "text": f"+ derived {d['column']} = "
                                                   f"{d['expression']}"})
    for col in sorted(existing - {c["name"] for c in norm.get("columns", [])}):
        out.append({"kind": "column", "columns": [col], "from": col, "to": None,
                    "text": f"- column {col} (not in the authored spec)"})
    return out


def python_literal(obj: Any) -> str:
    """A readable Python literal for JSON-safe values (and tuple-keyed dicts)."""
    if isinstance(obj, Mapping):
        return "{" + ", ".join(f"{python_literal(k)}: {python_literal(v)}"
                               for k, v in obj.items()) + "}"
    if isinstance(obj, tuple):
        return "(" + ", ".join(python_literal(x) for x in obj) + ("," if len(obj) == 1 else "") \
            + ")"
    if isinstance(obj, list):
        return "[" + ", ".join(python_literal(x) for x in obj) + "]"
    if obj is None or isinstance(obj, bool):
        return repr(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return f"float({repr(obj)!r})"
    if isinstance(obj, (int, float, str)):
        return repr(obj)
    return repr(str(obj))


def mutate_snippet(payload: Mapping[str, Any], *, source: str = "fp", seed: int = 0) -> str:
    kw = to_mutate_kwargs(payload)
    args = "".join(f",\n    {k}={python_literal(v)}" for k, v in kw.items())
    return (f"from ectype.scenarios import mutate\n\n"
            f"result = mutate({source}{args},\n    seed={seed})\n"
            f"print(result.summary())")


# ---------------------------------------------------------------------------------------------
# the draft
# ---------------------------------------------------------------------------------------------


@dataclass
class ScenarioDraft:
    """A validated, *unexecuted* specification authored from natural language."""

    text: str
    target: str                                     # "mutate" or "spec"
    payload: dict[str, Any]                         # JSON-safe mutate kwargs or spec dict
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    diff: list[dict[str, Any]] = field(default_factory=list)
    explanation: str | None = None
    provider: str = ""
    fingerprint_hash: str | None = None
    raw: dict[str, Any] | None = None
    applied: bool = False

    # -- construction -------------------------------------------------------------------------
    @classmethod
    def from_text(cls, text: str, fp: Fingerprint | None = None, *,
                  provider: Provider | None = None, target: str = "auto") -> ScenarioDraft:
        """Ask ``provider`` (default :class:`RuleBasedProvider`) to draft a spec for ``text``.

        ``target``: ``"mutate"`` (needs ``fp``), ``"spec"`` or ``"auto"`` (mutate when a
        fingerprint is given). Never executes anything.
        """
        if target not in ("auto", *TARGETS):
            raise ValueError(f"target must be 'auto', 'mutate' or 'spec', got {target!r}")
        if not str(text).strip():
            raise ValueError("the request text is empty")
        provider = provider or RuleBasedProvider()
        request = build_request(text, fp, target)
        fp_hash = fp.content_hash() if fp is not None else None
        pname = str(getattr(provider, "name", type(provider).__name__))
        try:
            obj = extract_json(provider.complete(request))
        except ProviderError as exc:
            return cls(text=str(text), target="mutate" if fp is not None else "spec",
                       payload={}, errors=[str(exc)], provider=pname,
                       fingerprint_hash=fp_hash)
        return cls.from_output(obj, text=str(text), fp=fp, target=target, provider=pname,
                               fingerprint_hash=fp_hash)

    @classmethod
    def from_output(cls, obj: Mapping[str, Any], *, text: str, fp: Fingerprint | None,
                    target: str = "auto", provider: str = "",
                    fingerprint_hash: str | None = None) -> ScenarioDraft:
        """Validate a provider's parsed JSON output into a draft."""
        errors: list[str] = []
        raw = json.loads(json.dumps(obj, default=str))
        chosen = str(obj.get("target") or ("mutate" if fp is not None else "spec"))
        if target != "auto" and chosen != target:
            errors.append(f"the provider returned target {chosen!r} but {target!r} was "
                          f"requested")
        if chosen not in TARGETS:
            errors.append(f"unknown target {chosen!r}; expected 'mutate' or 'spec'")
            chosen = "mutate" if fp is not None else "spec"
        rows = sorted(_ROW_KEYS & set(obj))
        if rows:
            errors.append(f"the output contains record-like keys {rows}; an LLM may author "
                          f"specifications only, never rows")
        unknown = sorted(set(obj) - {"target", "explanation", "mutate", "spec", "unparsed",
                                     *_ROW_KEYS})
        if unknown:
            errors.append(f"unknown output keys {unknown}")
        for u in obj.get("unparsed") or []:
            errors.append(f"could not interpret {str(u)!r}")
        notes: list[str] = []
        diff: list[dict[str, Any]] = []
        payload: dict[str, Any] = {}
        if chosen == "mutate":
            if fp is None:
                errors.append("a mutate draft needs a fingerprint to change")
            payload, errs = normalize_mutate(obj.get("mutate") or {})
            errors.extend(errs)
            if fp is not None and payload and not errs:
                e2, notes = validate_mutate(fp, payload)
                errors.extend(e2)
            if fp is not None and payload:
                diff = mutate_diff(fp, payload)
        else:
            spec = obj.get("spec")
            norm, errs = validate_spec(spec if spec is not None else {})
            errors.extend(errs)
            payload = json.loads(json.dumps(spec, default=str)) if isinstance(spec, Mapping) \
                else {}
            diff = spec_diff(norm, fp)
        expl = obj.get("explanation")
        return cls(text=text, target=chosen, payload=payload,
                   errors=list(dict.fromkeys(errors)), notes=notes, diff=diff,
                   explanation=str(expl) if expl else None, provider=provider,
                   fingerprint_hash=fingerprint_hash, raw=raw)

    # -- inspection ---------------------------------------------------------------------------
    @property
    def valid(self) -> bool:
        return not self.errors and bool(self.payload)

    def mutate_kwargs(self) -> dict[str, Any]:
        if self.target != "mutate":
            raise ScenarioError("this draft is a build_from_spec spec, not a mutate request")
        return to_mutate_kwargs(self.payload)

    def diff_text(self) -> str:
        head = f"draft ({self.target}) for: {self.text}"
        lines = [head, *("  " + d["text"] for d in self.diff)]
        lines += [f"  note: {n}" for n in self.notes]
        lines += [f"  REJECTED: {e}" for e in self.errors]
        lines.append("  status: " + ("valid; nothing has been executed (call apply)"
                                     if self.valid else "invalid; cannot be applied"))
        return "\n".join(lines)

    def python_snippet(self, source: str = "fp", seed: int = 0) -> str:
        if self.target == "mutate":
            return mutate_snippet(self.payload, source=source, seed=seed)
        # same seed precedence as apply(): a seed in spec["build"] wins
        used = dict(self.payload.get("build") or {}).get("seed", seed)
        return ("from ectype.authoring import build_from_spec\n\n"
                f"spec = {python_literal(self.payload)}\n"
                f"fp = build_from_spec(spec, seed={python_literal(used)})")

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "target": self.target, "payload": self.payload,
                "valid": self.valid, "errors": list(self.errors), "notes": list(self.notes),
                "diff": list(self.diff), "diff_text": self.diff_text(),
                "explanation": self.explanation, "provider": self.provider,
                "fingerprint_hash": self.fingerprint_hash, "applied": self.applied,
                "python": self.python_snippet()}

    # -- execution (explicit only) ------------------------------------------------------------
    def apply(self, fp: Fingerprint | None = None, *, seed: int = 0,
              n_sample: int | None = None, **build: Any) -> Any:
        """Execute the draft. ``mutate`` drafts return a ``ScenarioResult`` (needs the same
        fingerprint the draft was validated against); ``spec`` drafts return a new
        ``Fingerprint`` from ``build_from_spec`` (``build`` keywords are passed through)."""
        if not self.valid:
            raise ScenarioError("cannot apply an invalid draft: " + "; ".join(self.errors
                                                                             or ["empty"]))
        result: ScenarioResult | Fingerprint
        if self.target == "mutate":
            from ectype.scenarios import mutate

            if fp is None:
                raise ScenarioError("apply(fp): a mutate draft needs the fingerprint")
            if self.fingerprint_hash is not None and fp.content_hash() != self.fingerprint_hash:
                raise ScenarioError("apply(fp): this is not the fingerprint the draft was "
                                    "validated against; draft it again")
            kw: dict[str, Any] = {"seed": seed}
            if n_sample is not None:
                kw["n_sample"] = int(n_sample)
            result = mutate(fp, **self.mutate_kwargs(), **kw)
        else:
            from ectype.authoring import build_from_spec

            if "seed" not in build and "seed" not in dict(self.payload.get("build") or {}):
                build["seed"] = seed
            result = build_from_spec(self.payload, **build)
        self.applied = True
        return result


def draft_scenario(text: str, fp: Fingerprint | None = None, *,
                   provider: Provider | None = None, target: str = "auto") -> ScenarioDraft:
    """Shorthand for :meth:`ScenarioDraft.from_text`."""
    return ScenarioDraft.from_text(text, fp, provider=provider, target=target)


__all__ = ["MAX_N_REFERENCE", "MUTATE_KEYS", "OUTPUT_SCHEMA", "SYSTEM_PROMPT", "ScenarioDraft", "build_request",
           "draft_scenario", "manifest_summary", "mutate_diff", "mutate_snippet",
           "normalize_mutate", "python_literal", "spec_diff", "to_mutate_kwargs",
           "validate_mutate", "validate_spec"]
