"""The support audit (ADR-0029, section 10): how many distinct privacy units stand behind
every stored statistic of a fingerprint, recomputed from the training rows.

``audit_support(fingerprint, rows, unit)`` reads the stored fingerprint and the rows it was
fitted on, and counts, for every stored category label, discrete value and atom, quantile
interval, clip bound, cell of a stored contingency target, cell of a conditional table and
leaf, leaf cell, leaf rest and local line of a chain copula, the distinct values of
``unit`` among the rows that the statistic summarises (a row without a unit counts as a unit of its own;
several unit columns: the smallest count). It reports how many of each kind were checked and
how many are below the policy's minimum. A local line of a fit that counted units is
checked on the rows its trimmed fit kept (the chain's fit state): at least the minimum of
units, and the ``minimum - 1`` units holding the most of those rows hold at most half of them
(ADR-0029 section 4); each line's two numbers are listed (``lines``).

It is an independent check: it counts units itself and shares no code with the support layer
that the fit used (``ectype.fingerprint.support``). It reads the model through the same
classes the generator uses. Count-like numbers (null fractions, missing rates, counts of
distinct or pooled values) are listed as not audited here, not as safe: their rule is the
policy's rule for stored counts (ADR-0031).

Limits: labels of pseudonymised columns are stand-in tokens, not mapped back to source
labels, so those columns are not audited (and their rows enter the chain's leaves as
pooled); the audit measures, it does not prove. Not differential privacy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

__all__ = ["SupportAudit", "audit_support", "KINDS"]

#: the kinds of stored object the audit counts units for
KINDS = ("labels", "discrete_values", "quantile_intervals", "clip_bounds", "target_cells",
         "conditional_cells", "conditional_rests", "tree_leaves", "leaf_cells", "leaf_rests",
         "local_lines", "line_shares")
#: a local line's ``minimum - 1`` largest units hold at most this share of its kept rows
LINE_SHARE = 0.5


@dataclass
class SupportAudit:
    """What :func:`audit_support` found."""

    unit: list[str]
    units: int
    minimum: int
    cell_minimum: int
    checked: dict[str, int] = field(default_factory=dict)
    below: dict[str, int] = field(default_factory=dict)
    findings: list[dict[str, Any]] = field(default_factory=list)
    not_audited: dict[str, str] = field(default_factory=dict)
    #: every stored local line checked: where, its kept rows' units and the share of the
    #: ``minimum - 1`` largest of them
    lines: list[dict[str, Any]] = field(default_factory=list)

    @property
    def n_below(self) -> int:
        return int(sum(self.below.values()))

    def to_dict(self) -> dict[str, Any]:
        return {"unit": self.unit, "units": self.units, "minimum": self.minimum,
                "cell_minimum": self.cell_minimum, "checked": dict(self.checked),
                "below": dict(self.below), "n_below": self.n_below,
                "findings": self.findings[:200], "not_audited": dict(self.not_audited),
                "lines": self.lines[:200]}

    def summary(self) -> str:
        who = ", ".join(self.unit) or "rows"
        lines = [f"support audit: {self.units} units ({who}); minimum {self.minimum} "
                 f"({self.cell_minimum} for cells)"]
        for k in KINDS:
            if self.checked.get(k):
                lines.append(f"  {k}: {self.checked[k]} checked, {self.below.get(k, 0)} "
                             f"below the minimum")
        for k, why in self.not_audited.items():
            lines.append(f"  not audited: {k} ({why})")
        return "\n".join(lines)

    def _check(self, kind: str, units: int, where: str, minimum: int) -> None:
        self.checked[kind] = self.checked.get(kind, 0) + 1
        if units < minimum:
            self.below[kind] = self.below.get(kind, 0) + 1
            if len(self.findings) < 1000:
                self.findings.append({"kind": kind, "where": where, "units": int(units)})


# -- units -------------------------------------------------------------------------------------

def _unit_matrix(rows: pl.DataFrame, unit: str | list[str] | None) -> tuple[list[str],
                                                                             np.ndarray]:
    """One column of integer codes per unit column: equal values share a code, a null is a
    code of its own; ``None`` or ``"rows"``: every row its own unit."""
    if unit is None or unit == "rows":
        return [], np.arange(rows.height, dtype=np.int64)[:, None]
    names = [unit] if isinstance(unit, str) else list(unit)
    cols = []
    for name in names:
        col = rows.get_column(name)
        if col.dtype.is_float():
            col = col.fill_nan(None)          # as the fit reads it: NaN is a missing value
        values = col.cast(pl.String).to_list()
        seen: dict[str, int] = {}
        out = np.empty(len(values), dtype=np.int64)
        fresh = 0
        for i, v in enumerate(values):
            if v is None:
                out[i] = -1 - i                     # a unit of its own
            else:
                if v not in seen:
                    seen[v] = fresh
                    fresh += 1
                out[i] = seen[v]
        cols.append(out)
    return names, np.column_stack(cols)


def _count(codes: np.ndarray, mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    return int(min(len(set(codes[mask, j].tolist())) for j in range(codes.shape[1])))


# -- the rows on the model's scale ---------------------------------------------------------------

def _model_frame(rows: pl.DataFrame, manifest: Any) -> pl.DataFrame:
    """The rows as the model saw them: reference keys as group sizes, numbers kept as text
    parsed, dates written as numbers as dates."""
    from ectype.io.values import date_number_days, is_date_number_column, numeric_rule
    from ectype.profiling.structural import NUMERIC_PATTERNS, parse_numeric_strings
    from ectype.types import Role

    out = rows
    for c in manifest.columns:
        if c.name not in out.columns:
            continue
        s = out.get_column(c.name)
        if c.role == Role.REFERENCE:
            sizes = (pl.DataFrame({"k": s}).with_columns(n=pl.len().over("k"))["n"]
                     .cast(pl.Int64))
            out = out.with_columns(pl.when(s.is_null()).then(None).otherwise(sizes)
                                   .alias(c.name))
        elif numeric_rule(c.pattern) in NUMERIC_PATTERNS and s.dtype == pl.String:
            out = out.with_columns(parse_numeric_strings(s, c.pattern))
        elif is_date_number_column(c) and s.dtype != pl.Date:
            days = date_number_days(s.cast(pl.Float64, strict=False).fill_null(np.nan)
                                    .to_numpy())
            out = out.with_columns(pl.Series(c.name, days).fill_nan(None).cast(pl.Int32)
                                   .cast(pl.Date))
    return out


def _values(frame: pl.DataFrame, col: Any) -> np.ndarray:
    from ectype.io.values import column_to_values

    return np.asarray(column_to_values(frame.get_column(col.name), col), dtype=np.float64)


def _step(x: float, digits: int) -> float:
    """The rounding step of a number stored with ``digits`` significant digits."""
    x = abs(float(x))
    if x == 0 or not np.isfinite(x):
        return 0.0
    return float(10.0 ** (np.floor(np.log10(x)) - digits + 1))


def _pooled(lab: np.ndarray, kept: set[str] | None) -> np.ndarray:
    """Row labels as a stored statistic sees them: a label outside ``kept`` is ``__other__``."""
    if kept is None:
        return lab
    out = lab.copy()
    known = np.array([v is None or v in kept for v in lab.tolist()], dtype=bool)
    out[~known] = "__other__"
    return out


def _labels(frame: pl.DataFrame, name: str) -> np.ndarray:
    from ectype.io.values import category_labels

    s = frame.get_column(name)
    lab = category_labels(s.drop_nulls())
    out = np.full(s.len(), None, dtype=object)
    out[s.is_not_null().to_numpy()] = np.asarray(lab.cast(pl.String).to_list(), dtype=object)
    return out


# -- the audit ---------------------------------------------------------------------------------

def audit_support(fingerprint: Any, rows: pl.DataFrame, unit: str | list[str] | None,
                  *, fit_state: Any = None) -> SupportAudit:
    """Count the distinct units behind every stored statistic (see the module doc).

    ``rows``: the training rows the fingerprint was fitted on (all of them: on a fit with a
    row limit the model saw a sample, and the audit then counts more units than the fit
    could, which errs towards finding nothing). ``unit``: the unit column(s), or ``"rows"``.
    ``fit_state``: ``fp.fit_state`` of a fit made with ``keep_fit_state=True``; the chain's
    leaves are then audited exactly, on the rows and cells they were fitted on, by walking the
    stored tree arrays here. Without it the rows are routed through the stored encoder, which
    is approximate (the leaf counts are then listed as such). A fit that left rows of the
    largest units out (the size rule of ADR-0029) states which in ``fit_state["kept_rows"]``;
    those rows are audited. Without ``fit_state`` pass the rows the fit kept.
    """
    from ectype.types import Role

    kept = fit_state.get("kept_rows") if isinstance(fit_state, dict) else None
    if kept is not None and len(kept) == rows.height:
        rows = rows.filter(pl.Series(np.asarray(kept, dtype=bool)))

    fp = fingerprint
    man = fp.manifest
    pol = man.disclosure_policy
    m, cell = int(pol.min_category_support), int(pol.rare_cell_min)
    names, codes = _unit_matrix(rows, unit)
    n_units = _count(codes, np.ones(rows.height, dtype=bool))
    audit = SupportAudit(unit=names, units=n_units, minimum=m, cell_minimum=cell)
    frame = _model_frame(rows, man)
    by_name = {c.name: c for c in man.columns}
    pseudo = {c.name for c in man.columns if c.role == Role.PSEUDONYM}
    if pseudo:
        audit.not_audited["pseudonym labels"] = (
            f"{len(pseudo)} column(s) of stand-in tokens, not mapped back to source labels")
    arrays = fp.arrays
    digits = int(pol.significant_digits)

    def arr(ref: str) -> np.ndarray:
        return np.asarray(arrays.get(ref))

    kept_labels: dict[str, set[str]] = {}
    for name, spec in man.model.marginals.items():
        if spec.kind == "categorical" and "labels" in spec.arrays:
            kept_labels[name] = set(arr(spec.arrays["labels"]).astype(str).tolist())

    # marginals: labels, discrete values, atoms, quantile grids and their ends
    for name, spec in man.model.marginals.items():
        col = by_name.get(name)
        if col is None or name not in frame.columns or name in pseudo:
            continue
        kind = spec.kind
        if kind == "categorical":
            if col.logical_type.value == "boolean":
                continue        # a boolean's two labels are its type's domain, never pooled
            lab = _labels(frame, name)
            for label in arr(spec.arrays["labels"]).astype(str):
                if label == "__other__":
                    continue
                audit._check("labels", _count(codes, lab == label), f"{name}={label}", m)
            continue
        try:
            x = _values(frame, col)
        except Exception:  # noqa: BLE001 - a column without a numeric view
            continue
        ok = np.isfinite(x)
        if kind == "discrete_empirical":
            _discrete(audit, codes, x, ok, arr(spec.arrays["values"]), name, m)
        elif kind == "empirical":
            _grid(audit, codes, x, ok, arr(spec.arrays["quantiles"]), name, m, digits)
        elif kind == "summary":
            # a location and a spread stand for every unit with a value
            if _count(codes, np.ones(len(codes), dtype=bool)) >= m:
                audit._check("summaries", _count(codes, ok), name, m)
            else:
                audit.not_audited["summaries"] = (
                    "a table of fewer units than the minimum keeps a location and a spread "
                    "per column (ADR-0029, section 8)")
        elif kind == "mixed":
            if "atoms" in spec.arrays:
                for a in arr(spec.arrays["atoms"]).astype(float):
                    hit = ok & np.isclose(x, a, rtol=1e-9, atol=1e-12)
                    audit._check("discrete_values", _count(codes, hit), f"{name} atom {a:g}",
                                 m)
            if "slab.quantiles" in spec.arrays:
                # the slab is fitted to rows spread over their rounding cells: a row stands
                # for the half step around its value
                g = float((spec.params or {}).get("granularity") or 0.0)
                _grid(audit, codes, x, ok, arr(spec.arrays["slab.quantiles"]), name, m, digits,
                      widen=0.5 * g)
        # the schema's stored bounds
    for col in man.columns:
        if col.name not in frame.columns or col.name in pseudo:
            continue
        if col.min_value is None and col.max_value is None:
            continue
        try:
            x = _values(frame, col)
        except Exception:  # noqa: BLE001
            continue
        ok = np.isfinite(x)
        if col.min_value is not None:
            b = float(col.min_value)
            audit._check("clip_bounds", _count(codes, ok & (x <= b + _step(b, digits))),
                         f"{col.name} min_value", m)
        if col.max_value is not None:
            b = float(col.max_value)
            audit._check("clip_bounds", _count(codes, ok & (x >= b - _step(b, digits))),
                         f"{col.name} max_value", m)

    # the stored targets: labels, grids, point masses, cells
    targets = list(fp.calibration.targets) if fp.calibration is not None else []
    try:
        import json
        sealed = json.loads(fp._sealed_bytes.decode("utf-8") or "{}").get("targets", [])
    except Exception:  # noqa: BLE001
        sealed = []
    all_targets = [*(x.model_dump(mode="json") for x in targets), *sealed]
    # the labels the targets keep, per column: those of its frequencies target (measured
    # on the same rows under the same rule as the pair targets)
    for t in all_targets:
        if t.get("metric") == "univariate.frequencies" and isinstance(t.get("value"), dict):
            kept_labels[f"target:{t['columns'][0]}"] = {
                str(v) for v in t["value"].get("labels", []) if str(v) != "__other__"}
    # a target of the fourth form states the range its values were brought in to (the most
    # extreme units count by rank only): each end needs the minimum of units at or beyond it,
    # and a number at an end stands for every row at or beyond it
    ranges: dict[str, tuple[float, float]] = {}
    for t in all_targets:
        for c, (lo, hi) in ((t.get("params") or {}).get("unit_range") or {}).items():
            ranges[c] = (float(lo), float(hi))
    for c, (lo, hi) in ranges.items():
        if c not in frame.columns or c not in by_name:
            continue
        x = _values(frame, by_name[c])
        ok = np.isfinite(x)
        audit._check("clip_bounds", _count(codes, ok & (x <= lo)), f"targets' range of {c}, low",
                     m)
        audit._check("clip_bounds", _count(codes, ok & (x >= hi)), f"targets' range of {c}, high",
                     m)
    for t in all_targets:
        _target(audit, codes, frame, by_name, pseudo, t, m, cell, kept_labels, digits, ranges)

    # the encoder's conditional tables
    for child, spec in man.model.encodings.items():
        cond = (spec.params or {}).get("conditional") or {}
        if "cpt" not in spec.arrays or not cond.get("parent"):
            continue
        parent = str(cond["parent"])
        if child in pseudo or parent in pseudo or parent not in frame.columns:
            continue
        cpt = arr(spec.arrays["cpt"]).astype(float)
        plabs = arr(spec.arrays["cpt_parent_labels"]).astype(str)
        clabs = arr(spec.arrays["cpt_child_labels"]).astype(str)
        pl_rows = _pooled(_labels(frame, parent), kept_labels.get(parent))
        cl_rows = _pooled(_labels(frame, child), kept_labels.get(child))
        mspec = man.model.marginals.get(child)
        marg = (arr(mspec.arrays["probs"]).astype(float) if mspec is not None
                and "probs" in mspec.arrays else cpt.mean(axis=0))
        marg = marg / marg.sum() if marg.size == cpt.shape[1] and marg.sum() > 0             else cpt.mean(axis=0)
        for i, p in enumerate(plabs):
            in_p = pl_rows == p
            n_p = int(in_p.sum())
            if n_p == 0 or np.allclose(cpt[i], marg, atol=1e-4):
                continue                      # backed off to the marginal: nothing stored
            # cells of a spread remainder share one ratio to the marginal: two or more such
            # cells are a remainder (its rows checked together); a single cell is a cell
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(marg > 0, cpt[i] / marg, np.nan)
            key = np.array([f"{r:.4g}" for r in ratio])
            for g in sorted(set(key.tolist())):
                members = np.flatnonzero(key == g)
                big = [k for k in members
                       if cpt[i, k] >= 0.5 * cell / n_p and cpt[i, k] > 2 * marg[k] / n_p]
                if not big:
                    continue
                if members.size >= 2:
                    mask = in_p & np.isin(cl_rows, clabs[members])
                    audit._check("conditional_rests", _count(codes, mask),
                                 f"{child} | {parent}={p}: rest over {members.size} cells",
                                 cell)
                    continue
                c = clabs[members[0]]
                audit._check("conditional_cells", _count(codes, in_p & (cl_rows == c)),
                             f"{child} | {parent}={p}: {c}", cell)

    # the chain copula's leaves
    if man.model.joint is not None and man.model.joint.kind == "chain_copula":
        state = (fit_state or {}).get("chain") if isinstance(fit_state, dict) else None
        if state is not None:
            sample = fit_state.get("sample")
            c = codes if sample is None else codes[np.asarray(sample)]
            if state.get("rows") is not None:
                c = c[np.asarray(state["rows"])]
            _chain_exact(audit, fp, state, c, max(m, cell))
            spec = man.model.joint
            if state.get("lines") is None:
                audit.not_audited["chain local lines"] = (
                    "the fit counted rows: its lines follow the row rule")
            else:
                _chain_lines(audit, state, np.asarray(fp.arrays.get(spec.arrays["line_col"])),
                             np.asarray(fp.arrays.get(spec.arrays["col_dists"])),
                             [str(x) for x in spec.params.get("columns", [])], c, max(m, cell))
        else:
            try:
                _chain(audit, fp, frame, pseudo, codes, max(m, cell), ranges)
                audit.not_audited["chain leaves (exact)"] = (
                    "rows re-routed through the stored encoder: approximate; fit with "
                    "keep_fit_state=True and pass fit_state for the exact count")
                audit.not_audited["chain local lines"] = (
                    "the rows a line's trimmed fit kept are known from the fit state only")
            except Exception as exc:  # noqa: BLE001 - the rest of the audit stands
                audit.not_audited["chain leaves"] = f"rows could not be routed: {exc}"[:200]

    # count-like numbers (not audited here)
    n_rates = sum(1 for c in man.columns if (c.null_fraction or 0) > 0)
    if n_rates:
        audit.not_audited["count-like numbers"] = (
            f"{n_rates} null fractions and missing rates, counts of distinct and pooled values: "
            f"the rule for stored counts (ADR-0031), not checked here")
    return audit


def _discrete(audit: SupportAudit, codes: np.ndarray, x: np.ndarray, ok: np.ndarray,
              values: np.ndarray, name: str, m: int) -> None:
    """A stored value stands for the rows merged into it: the rows nearest to it."""
    v = np.sort(np.asarray(values, dtype=float))
    if not v.size:
        return
    j = np.clip(np.searchsorted(v, x[ok]), 0, v.size - 1)
    jl = np.maximum(j - 1, 0)
    near = np.where(np.abs(x[ok] - v[jl]) <= np.abs(v[j] - x[ok]), jl, j)
    idx = np.flatnonzero(ok)
    for i, val in enumerate(v):
        mask = np.zeros(x.size, dtype=bool)
        mask[idx[near == i]] = True
        audit._check("discrete_values", _count(codes, mask), f"{name}={val:g}", m)


def _grid(audit: SupportAudit, codes: np.ndarray, x: np.ndarray, ok: np.ndarray,
          q: np.ndarray, name: str, m: int, digits: int = 15, widen: float = 0.0) -> None:
    """Units at or beyond each end of a stored grid and between adjacent stored quantiles, at
    the precision the quantiles are stored with (and ``widen`` for a slab of spread rows)."""
    q = np.asarray(q, dtype=float)
    if q.size < 2:
        return
    pad = np.array([_step(v, digits) for v in q]) + float(widen)
    audit._check("clip_bounds", _count(codes, ok & (x <= q[0] + pad[0])),
                 f"{name} lowest quantile", m)
    audit._check("clip_bounds", _count(codes, ok & (x >= q[-1] - pad[-1])),
                 f"{name} highest quantile", m)
    for i in range(q.size - 1):
        mask = ok & (x >= q[i] - pad[i]) & (x <= q[i + 1] + pad[i + 1])
        audit._check("quantile_intervals", _count(codes, mask),
                     f"{name} [{q[i]:g}, {q[i + 1]:g}]", m)


def _target(audit: SupportAudit, codes: np.ndarray, frame: pl.DataFrame,
            by_name: dict[str, Any], pseudo: set[str], t: dict[str, Any], m: int,
            cell: int, kept_labels: dict[str, set[str]], digits: int,
            ranges: dict[str, tuple[float, float]] | None = None) -> None:
    metric, cols, value = t.get("metric"), list(t.get("columns") or []), t.get("value")
    if any(c in pseudo or c not in frame.columns for c in cols) or not isinstance(value, dict):
        return
    where = f"target {t.get('id')}"

    def values(c: str) -> np.ndarray:
        x = _values(frame, by_name[c])
        within = (ranges or {}).get(c)
        return x if within is None else np.clip(x, *within)

    if metric == "univariate.frequencies":
        lab = _labels(frame, cols[0])
        for label in value.get("labels", []):
            if label != "__other__":
                audit._check("labels", _count(codes, lab == str(label)), f"{where} {label}", m)
    elif metric in ("univariate.wasserstein", "univariate.ks"):
        x = values(cols[0])
        _grid(audit, codes, x, np.isfinite(x), np.asarray(value.get("quantiles", [])),
              where, m, digits)
    elif metric == "univariate.granularity":
        x = values(cols[0])
        for a in value.get("atoms", []):
            audit._check("discrete_values", _count(codes, np.isfinite(x) & (x == float(a))),
                         f"{where} atom {a}", m)
    elif metric == "univariate.tail":
        x = values(cols[0])
        ok = np.isfinite(x)
        lo, hi = float(value["q_lo"]), float(value["q_hi"])
        audit._check("clip_bounds", _count(codes, ok & (x <= lo + _step(lo, digits))),
                     f"{where} q_lo", m)
        audit._check("clip_bounds", _count(codes, ok & (x >= hi - _step(hi, digits))),
                     f"{where} q_hi", m)
    elif metric == "bivariate.contingency":
        # labels the target pooled are its "__other__": the labels neither its cells nor the
        # column's marginal name
        named = [{str(c[i]) for c in value.get("cells", []) if str(c[i]) != "__other__"}
                 for i in (0, 1)]
        ka = kept_labels.get(f"target:{cols[0]}", named[0] | kept_labels.get(cols[0], set()))
        kb = kept_labels.get(f"target:{cols[1]}", named[1] | kept_labels.get(cols[1], set()))
        la = _pooled(_labels(frame, cols[0]), ka)
        lb = _pooled(_labels(frame, cols[1]), kb)
        # the pair metric codes an empty cell as "__other__" too (its category codes send a
        # null to the pooled code), so the rows it counts there include the empty ones
        empty: Any = None               # (NumPy's older type hints take no None here)
        la = np.where(np.equal(la, empty), "__other__", la)
        lb = np.where(np.equal(lb, empty), "__other__", lb)
        for a, b, _p in value.get("cells", []):
            audit._check("target_cells", _count(codes, (la == str(a)) & (lb == str(b))),
                         f"{where} ({a}, {b})", cell)


def _split_support(feature: np.ndarray, left: np.ndarray, right: np.ndarray, at: np.ndarray,
                   cell: np.ndarray, codes: np.ndarray, offsets: np.ndarray, atoms: np.ndarray,
                   probs: np.ndarray, u_min: int) -> dict[tuple[int, int], int]:
    """Units behind the cells a leaf stores without ``u_min`` units of its own (ADR-0031, a
    label the tree splits): ``{(distribution row, cell): units}``.

    Such a cell stands for the units of the lowest node above the leaf that holds ``u_min`` of
    them, when every such leaf below that node stores the cell at one share: which of them
    holds the rows is then not stored. A cell that breaks this is left out, and counts by the
    leaf's own rows. ``at``: each row's distribution row (``left`` of its leaf)."""
    parent = np.full(feature.size, -1, dtype=np.int64)
    for v in np.flatnonzero(feature >= 0).tolist():
        parent[int(left[v])] = parent[int(right[v])] = v
    leaves = np.flatnonzero(feature < 0).tolist()
    paths: dict[int, list[int]] = {}
    below: dict[int, list[int]] = {}
    for v in leaves:
        w, path = v, []
        while w >= 0:
            path.append(w)
            below.setdefault(w, []).append(int(left[v]))
            w = int(parent[w])
        paths[v] = path
    groups: dict[tuple[int, int], list[tuple[int, float]]] = {}
    seen: dict[tuple[int, int], int] = {}

    def units(node: int, atom: int) -> int:
        if (node, atom) not in seen:
            seen[node, atom] = _count(codes, np.isin(at, below[node]) & (cell == atom))
        return seen[node, atom]

    for v in leaves:
        r = int(left[v])
        for i in range(int(offsets[r]), int(offsets[r + 1])):
            atom = int(atoms[i])
            node = next((w for w in paths[v] if units(w, atom) >= u_min), -1)
            if node >= 0 and node != v:
                groups.setdefault((node, atom), []).append((r, float(probs[i])))
    out: dict[tuple[int, int], int] = {}
    for (node, atom), held in groups.items():
        share = [q for _, q in held]
        if max(share) - min(share) <= 1e-6 * max(share):
            out.update({(r, atom): units(node, atom) for r, _ in held})
    return out


def _chain_exact(audit: SupportAudit, fp: Any, state: dict[str, Any], codes: np.ndarray,
                 u_min: int) -> None:
    """Walk the stored trees (``model.joint`` arrays ``nodes``: column, bin threshold, left,
    right, a leaf holding its distribution row in ``left``; ``tree_offsets``, ``col_trees``)
    over the binned predictors the fit used, and count units per leaf, per stored cell of a
    leaf (``cell_offsets``, ``cell_atom``) and per stored rest (``rest``)."""
    spec = fp.manifest.model.joint
    a = {k: np.asarray(fp.arrays.get(v)) for k, v in spec.arrays.items()}
    nodes, toff, ctrees = a["nodes"].astype(np.int64), a["tree_offsets"], a["col_trees"]
    coff, catom, rest = a["cell_offsets"], a["cell_atom"], a["rest"].astype(float)
    bins, missing = state["bins"], state["missing"]
    columns = list(spec.params.get("columns", []))
    for j, name in enumerate(columns):
        rows = np.flatnonzero(~missing[:, j])
        cell = np.asarray(state["cells"].get(j, np.full(bins.shape[0], -1)))[rows]
        for t in range(int(ctrees[j]), int(ctrees[j + 1])):
            tn = nodes[int(toff[t]):int(toff[t + 1])]
            node = np.zeros(rows.size, dtype=np.int64)
            inner = tn[node, 0] >= 0
            while inner.any():
                idx = np.flatnonzero(inner)
                f, thr = tn[node[idx], 0], tn[node[idx], 1]
                go_left = bins[rows[idx], f] <= thr
                node[idx] = np.where(go_left, tn[node[idx], 2], tn[node[idx], 3])
                inner = tn[node, 0] >= 0
            dist = tn[node, 2]
            if tn.shape[0] == 1 and float(rest[tn[0, 2]]) == 1.0 and \
                    coff[tn[0, 2] + 1] == coff[tn[0, 2]]:
                continue                 # a stump's data-free root row: nothing stored
            split = _split_support(tn[:, 0], tn[:, 2], tn[:, 3], dist, cell, codes[rows], coff,
                                   catom, a["cell_prob"], u_min)
            for r in np.unique(dist):
                in_leaf = dist == r
                audit._check("tree_leaves", _count(codes[rows], in_leaf),
                             f"{name} tree {t} leaf {r}", u_min)
                stored = catom[int(coff[r]):int(coff[r + 1])]
                for atom in stored:
                    own = _count(codes[rows], in_leaf & (cell == atom))
                    audit._check("leaf_cells", split.get((int(r), int(atom)), own),
                                 f"{name} leaf {r} cell {atom}", u_min)
                if rest[r] > 0:
                    # (the rest was measured with the rows of the leaf's split labels in it)
                    kept = [c for c in stored if (int(r), int(c)) not in split]
                    audit._check("leaf_rests",
                                 _count(codes[rows], in_leaf & ~np.isin(cell, kept)),
                                 f"{name} leaf {r} rest", u_min)


def _chain_lines(audit: SupportAudit, state: dict[str, Any], line_col: np.ndarray,
                 col_dists: np.ndarray, columns: list[str], codes: np.ndarray,
                 u_min: int) -> None:
    """Every stored local line (``line_col >= 0``): the distinct units among the rows its
    trimmed fit kept (``state["lines"]``: the chain's record, rows as positions in the fit
    frame, aligned with ``codes``), at least ``u_min``, and the share of those rows that the
    ``u_min - 1`` units holding the most of them hold, at most ``LINE_SHARE``. A stored line
    without a record counts as no unit."""
    codes = np.asarray(codes)
    if codes.ndim == 1:
        codes = codes[:, None]
    rec = {int(r["row"]): r for r in state.get("lines") or [] if r.get("stored", True)}
    for j, name in enumerate(columns):
        a, b = int(col_dists[j]), int(col_dists[j + 1])
        for r in (np.flatnonzero(line_col[a:b] >= 0) + a).tolist():
            where = f"{name} line {r}"
            got = rec.get(int(r))
            rows = np.asarray(got["rows"], dtype=np.int64) if got is not None else np.zeros(
                0, dtype=np.int64)
            mask = np.zeros(codes.shape[0], dtype=bool)
            mask[rows] = True
            units = _count(codes, mask)
            share = 1.0
            if rows.size:
                share = 0.0
                for jj in range(codes.shape[1]):
                    _, cnt = np.unique(codes[rows, jj], return_counts=True)
                    top = np.sort(cnt)[::-1][:max(u_min - 1, 0)]
                    share = max(share, float(top.sum()) / rows.size)
            audit._check("local_lines", units, where if got is not None
                         else where + " (no record of its rows)", u_min)
            audit.checked["line_shares"] = audit.checked.get("line_shares", 0) + 1
            if share > LINE_SHARE:
                audit.below["line_shares"] = audit.below.get("line_shares", 0) + 1
                if len(audit.findings) < 1000:
                    audit.findings.append({"kind": "line_shares", "where": where,
                                           "units": int(units), "share": round(share, 4)})
            audit.lines.append({"where": where, "units": int(units),
                                "top_share": round(share, 4)})


def _chain(audit: SupportAudit, fp: Any, frame: pl.DataFrame, pseudo: set[str],
           codes: np.ndarray, u_min: int,
           ranges: dict[str, tuple[float, float]] | None = None) -> None:
    """Route the rows through the stored encoder and trees; count units per leaf, per stored
    cell of a leaf, and per stored rest of a leaf."""
    from ectype.generation.generator import Generator
    from ectype.rng import stream

    gen = Generator(fp)
    if gen.encoder is None or gen.joint is None:
        return
    view = frame.with_columns([pl.lit("__other__").alias(c) for c in pseudo
                               if c in frame.columns])
    # (the fit's scores see the most extreme values by rank only: the same rows here)
    for c, (lo, hi) in (ranges or {}).items():
        if c in view.columns and view[c].dtype.is_numeric():
            s = view[c].cast(pl.Float64).clip(lo, hi)
            view = view.with_columns(s if view[c].dtype.is_float()
                                     else s.round(0).cast(view[c].dtype))
    z = np.asarray(gen.encoder.encode(view, stream(0, "audit"),
                                      policy=fp.manifest.disclosure_policy), dtype=np.float64)
    joint: Any = gen.joint                      # (a ChainCopula: leaf_rows, _runtime)
    for j, (leaves, cell) in enumerate(joint.leaf_rows(z)):
        rt = joint._runtime[j]
        ds = rt.ds
        name = str(joint.columns[j])
        for t, tree in enumerate(rt.trees):
            leaf_ids = tree[2][tree[0] < 0]
            here = leaves[t]
            split = _split_support(tree[0], tree[2], tree[3], here, cell, codes,
                                   ds.cell_offsets, ds.cell_atom, ds.cell_prob, u_min)
            for r in leaf_ids:
                if (tree[0].size == 1 and float(ds.rest[r]) == 1.0
                        and ds.cell_offsets[r + 1] == ds.cell_offsets[r]
                        and np.all(ds.means[ds.mean_offsets[r]:ds.mean_offsets[r + 1]] == 0)):
                    continue             # a stump's data-free root row: nothing stored
                in_leaf = here == r
                audit._check("tree_leaves", _count(codes, in_leaf), f"{name} tree {t} leaf {r}",
                             u_min)
                stored = ds.cell_atom[ds.cell_offsets[r]:ds.cell_offsets[r + 1]]
                for a in stored:
                    own = _count(codes, in_leaf & (cell == a))
                    audit._check("leaf_cells", split.get((int(r), int(a)), own),
                                 f"{name} leaf {r} cell {a}", u_min)
                if float(ds.rest[r]) > 0:
                    kept = [c for c in stored if (int(r), int(c)) not in split]
                    rest = in_leaf & ~np.isin(cell, kept)
                    audit._check("leaf_rests", _count(codes, rest), f"{name} leaf {r} rest",
                                 u_min)
