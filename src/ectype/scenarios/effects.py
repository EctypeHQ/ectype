"""What a scenario changed, column by column (ADR-0025, section 9).

A caller that wants to say "prices +10%, the share of west from 0.10 to 0.25" had to generate
rows from both fingerprints. :func:`summarize` gives the per-column statistics of one
fingerprint, from the model where it has them in closed form and otherwise from a stated
number of generated rows; :func:`effects` puts them side by side for a scenario and its
input(s). ``mutate`` returns the same summary in ``ScenarioResult.effects``, measured on the
two samples it generates anyway.

Per column (``stats``):

* numbers and dates: ``mean`` and ``std`` (dates and timestamps in days);
* categories and flags: ``shares`` of the most frequent labels (at most ``MAX_LABELS``);
* every column: ``missing``, the share of empty cells;

and ``source``: ``"model"`` (closed form from the column's marginal and its missingness
indicator) or ``"sample"`` with ``n``, the rows it was measured on. A column comes from the
model only when nothing after decoding changes it: no hard constraint that names it (rejection
reshapes it), no transform, ordering, calendar, time of day, sum or entity group that computes,
moves or replaces it, no stand-ins.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.schema import ColumnSchema
from ectype.types import LogicalType, Role

#: labels per categorical column in a summary, at most (the most frequent ones)
MAX_LABELS = 20
DEFAULT_ROWS = 10_000
_CATEGORY = (LogicalType.CATEGORICAL, LogicalType.BOOLEAN)
_SUMMARIZED = (Role.FEATURE, Role.PSEUDONYM, Role.DERIVED)


def _days(col: ColumnSchema) -> float:
    """Value units per day of a date or timestamp column."""
    return 1.0 if col.is_date or col.datetime_unit == "d" else 86_400e6


def sample_stats(values: pl.Series, col: ColumnSchema) -> dict[str, Any]:
    """The statistics of one column measured on generated rows."""
    from ectype.io.values import category_labels, column_to_values

    n = max(values.len(), 1)
    if col.logical_type in _CATEGORY:
        labels = category_labels(values.drop_nulls())
        vc = labels.value_counts(name="n", sort=True).head(MAX_LABELS)
        shares = {str(k): float(v) / n for k, v in zip(vc[:, 0].to_list(), vc["n"].to_list())}
        return {"shares": shares, "missing": float(values.null_count()) / n}
    x = np.asarray(column_to_values(values, col), dtype=np.float64)
    ok = np.isfinite(x)
    out: dict[str, Any] = {"missing": float((~ok).sum()) / n}
    if ok.any():
        scale = _days(col) if col.logical_type == LogicalType.DATETIME else 1.0
        out.update(mean=float(x[ok].mean()) / scale, std=float(x[ok].std()) / scale)
    return out


def _closed_form(fp: Fingerprint) -> set[str]:
    """Columns whose statistics the model gives in closed form (module docstring)."""
    from ectype.fingerprint import expressions as ex
    from ectype.profiling.sums import sum_columns
    from ectype.types import Severity

    m = fp.manifest.model
    out = set(m.marginals) & set(m.encodings)
    out -= {c for t in m.transforms for c in (t.target, str(t.params.get("latent", "")))}
    out -= {o.target for o in m.orderings}
    out -= {c.column for c in m.calendars} | {d.column for d in m.intraday}
    out -= set(sum_columns(m.sums))
    out -= {c for g in m.entities for c in (g.key, *(a.column for a in g.attributes),
                                             *([g.anchor.column] if g.anchor else []))}
    out -= set(m.stand_ins)
    for c in fp.manifest.constraints.confirmed:
        if c.severity == Severity.HARD:
            try:
                out -= ex.referenced_columns(c.expression)
            except Exception:  # noqa: BLE001 - an expression we cannot read: keep the sample
                return set()
    return out


def _model_stats(fp: Fingerprint, col: ColumnSchema) -> dict[str, Any]:
    from ectype.models.base import marginal_from_spec
    from ectype.scenarios.feasibility import marginal_mean, marginal_std

    m = fp.manifest.model
    spec = m.missingness.get(col.name)
    missing = 0.0 if spec is None else float(spec.params.get("rate", 0.0))  # type: ignore[arg-type]
    marg = marginal_from_spec(m.marginals[col.name], fp.arrays)
    if col.logical_type in _CATEGORY:
        labels = [str(x) for x in marg.labels]  # type: ignore[attr-defined]
        p = np.clip(np.asarray(marg.probs, dtype=np.float64), 0, None)  # type: ignore[attr-defined]
        p = p / p.sum() * (1.0 - missing)
        order = np.argsort(-p, kind="stable")[:MAX_LABELS]
        return {"shares": {labels[i]: float(p[i]) for i in order}, "missing": missing}
    scale = _days(col) if col.logical_type == LogicalType.DATETIME else 1.0
    return {"mean": marginal_mean(marg) / scale, "std": marginal_std(marg) / scale,
            "missing": missing}


def summarize(fp: Fingerprint, *, n: int = DEFAULT_ROWS, seed: int = 0,
              sample: pl.DataFrame | None = None) -> dict[str, dict[str, Any]]:
    """Per-column statistics of ``fp`` (module docstring): from the model where it gives them
    in closed form, else from ``sample`` or ``n`` rows generated with ``seed`` (only when a
    column needs them)."""
    cols = [c for c in fp.manifest.columns if c.role in _SUMMARIZED]
    model = _closed_form(fp)
    out: dict[str, dict[str, Any]] = {}
    rows = sample
    for c in cols:
        if c.name in model and c.logical_type != LogicalType.TEXT:
            try:
                out[c.name] = {**_model_stats(fp, c), "source": "model"}
                continue
            except Exception:  # noqa: BLE001 - no closed form for this marginal: sample it
                pass
        if rows is None:
            from ectype.generation.generator import Generator

            rows = Generator(fp).generate(int(n), seed=int(seed))
        if c.name in rows.columns:
            out[c.name] = {**sample_stats(rows.get_column(c.name), c), "source": "sample",
                           "n": rows.height}
    return out


def change(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """How one column's statistics moved: mean difference and ratio, spread ratio, share
    differences, missing-share difference."""
    out: dict[str, Any] = {"missing": after.get("missing", 0.0) - before.get("missing", 0.0)}
    if "mean" in before and "mean" in after:
        out["mean"] = after["mean"] - before["mean"]
        if before["mean"]:
            out["mean_ratio"] = after["mean"] / before["mean"]
        if before.get("std"):
            out["std_ratio"] = after["std"] / before["std"]
    if "shares" in before or "shares" in after:
        a, b = before.get("shares", {}), after.get("shares", {})
        out["shares"] = {k: b.get(k, 0.0) - a.get(k, 0.0) for k in dict.fromkeys([*a, *b])}
    return out


def effects(before: Fingerprint | Sequence[Fingerprint], after: Fingerprint, *,
            n: int = DEFAULT_ROWS, seed: int = 0) -> dict[str, Any]:
    """Statistics of a scenario and its input(s), side by side: ``{"before": ..., "after":
    ..., "change": ...}``. ``before`` is one fingerprint (a ``mutate``) or the inputs of a
    ``merge`` (``before`` is then a list, one summary per input, and ``change`` is measured
    against their weighted mixture when the merged fingerprint records the weights)."""
    after_s = summarize(after, n=n, seed=seed)
    if isinstance(before, Fingerprint):
        b = summarize(before, n=n, seed=seed)
        return {"before": b, "after": after_s,
                "change": {c: change(b[c], after_s[c]) for c in after_s if c in b}}
    inputs = [summarize(fp, n=n, seed=seed) for fp in before]
    pop = after.manifest.population
    weights = (pop.model_dump().get("weights") if pop is not None else None) or []
    out: dict[str, Any] = {"before": inputs, "after": after_s}
    if len(weights) == len(inputs):
        mixed: dict[str, dict[str, Any]] = {}
        for c in after_s:
            if any(c not in s for s in inputs):
                continue
            parts = [s[c] for s in inputs]
            mix: dict[str, Any] = {"missing": sum(w * p["missing"]
                                                  for w, p in zip(weights, parts))}
            if all("mean" in p for p in parts):
                mean = sum(w * p["mean"] for w, p in zip(weights, parts))
                second = sum(w * (p["std"] ** 2 + p["mean"] ** 2) for w, p in zip(weights, parts))
                mix.update(mean=mean, std=float(np.sqrt(max(second - mean ** 2, 0.0))))
            if all("shares" in p for p in parts):
                shares: dict[str, float] = {}
                for w, p in zip(weights, parts):
                    for k, v in p["shares"].items():
                        shares[k] = shares.get(k, 0.0) + w * v
                mix["shares"] = shares
            mixed[c] = mix
        out["mixture_of_inputs"] = mixed
        out["change"] = {c: change(mixed[c], after_s[c]) for c in mixed}
    return out


__all__ = ["DEFAULT_ROWS", "MAX_LABELS", "change", "effects", "sample_stats", "summarize"]
