"""Validate a synthetic table against a fingerprint (M12).

Three independent sections (design doc sections 4.2, 6.1):

1. **calibration** - ``fp.calibration`` targets. Optimizer evidence only; failures are reported
   but never fail the report.
2. **sealed** - ``fp.open_seal()`` targets. The primary evidence of fidelity. Each target
   still passes or fails against its own tolerance (a ~95% sampling bound), but with dozens or
   hundreds of sealed targets a perfect generator would fail a few of them by chance, so the
   verdict is multiplicity-controlled (``sealed_decision``): a failed target gets an
   approximate p-value from its exceedance, and the sealed section fails when
   Benjamini-Hochberg at level ``q`` (``sensitivity``: strict 0.20, standard 0.05, lenient
   0.01, or a number) rejects any of them. The p-value uses the same machinery as drift
   comparison (``fingerprint.comparison``): the stored noise floor is rescaled to the two
   row counts involved (``noise95 = u * sqrt(1/n_source + 1/n_synthetic)``), then
   ``p = 2 (1 - Phi(1.96 (d - step) / (KAPPA * noise95)))`` (``step`` discounts one unit of
   a lumpy statistic, see ``comparison.resolution_step``); a target within its tolerance has
   ``p = 1``, and an error (missing column, failed metric, infinite distance) has ``p = 0`` so
   it always fails the verdict.
Pseudonymised columns (role ``pseudonym``, ADR-0010)
    Their targets were measured on tokens, and synthetic rows carry the same tokens, so the
    calibration and sealed sections compare them like any categorical. A frame of *real* rows
    (the holdout, or a real sample passed as ``synthetic``) carries source labels, and no
    real-to-token map exists. Whenever one side of a comparison lacks the tokens
    (``carries_tokens``), only what can be compared without matching labels is compared:
    ``univariate.frequencies`` as sorted level-frequency profiles
    (``metrics.univariate.rank_profiles``), and missingness and association strengths (Cramer's
    V, correlation ratio, mutual information) as usual, since they never use labels.
    ``bivariate.contingency`` targets are skipped, and the columns are left out of the
    multivariate holdout metrics. Each section says so in its notes.

Reference keys (role ``reference``, ADR-0013)
    Their targets were measured on group sizes: each key replaced by the number of rows that
    share it. Every frame given here (synthetic or real) is read the same way before a
    target is measured (``profiling.reference.size_view``), so no comparison needs a key to
    match. Group sizes are counts: a frame much smaller than the source (a holdout sample)
    has smaller groups, and the holdout section then says so rather than compare them.
    The structural checks see the keys themselves (their dtype).

3. **holdout** - only when a ``holdout`` frame of real rows is given (trusted environment).
   Every stored target is re-measured on the holdout with the same metric definition and the
   synthetic data is compared against that value; the tolerance is rescaled for the holdout's
   own sampling noise (see ``_holdout_tolerance``). The data-requiring multivariate metrics
   (``requires_data = True``: energy, c2st) are run between holdout and synthetic on the feature
   columns. Informational: it does not affect ``report.passed``.

Plus structural checks (column names / order against the compiled plan's output columns,
dtypes against the manifest, identifier columns unique and non-null, row count) and
hard-constraint checks (every confirmed constraint via ``expressions.evaluate`` of the same
predicate the generator enforces, so ``a == b`` with a tolerance is ``abs(a - b) <= tol``; a
null result counts as satisfied; any violation of a hard constraint fails). Structural,
identifier and hard-constraint failures are absolute: no multiplicity control applies.

Sums (``model.sums``, ADR-0014)
    When the fingerprint computes totals or parts, the structural check ``sums`` counts, for
    every recorded sum, the rows in which its columns are present and not all zero and how
    many of them satisfy it (``profiling.sums.sum_hold``, with the sum's own tolerance). The
    generator computes these columns, so the check fails when a sum holds on fewer than all
    of those rows. With a holdout, the same count on the real rows is reported next to it
    (the source is allowed a few rows that break a sum; the output has none).
"""

from __future__ import annotations

import math
from typing import Any

import polars as pl

from ectype._version import __version__
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.disclosure import OTHER, resolve_policy
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, Target
from ectype.io import read_table
from ectype.io.values import category_labels
from ectype.rng import stream
from ectype.types import Role, Severity
from ectype.validation.metrics import (  # noqa: F401  (registration side effects)
    bivariate,
    missingness,
    multivariate,
    univariate,
)
from ectype.validation.metrics.base import METRICS, Metric
from ectype.validation.metrics.univariate import is_category, is_numeric_like, rank_profiles
from ectype.validation.report import (
    CALIBRATION_EVIDENCE,
    HOLDOUT_EVIDENCE,
    SEALED_EVIDENCE,
    Check,
    ConstraintResult,
    Section,
    TargetResult,
    ValidationReport,
)

_EPS = 1e-12
#: metrics whose summaries are keyed by category labels
_FREQUENCIES = "univariate.frequencies"
_LABEL_KEYED_PAIRS = frozenset({"bivariate.contingency"})
#: a frame carries a pseudonym column's tokens when at least this share of its values are
#: labels stored in the fingerprint
TOKEN_SHARE_MIN = 0.5


def _requires_data(metric: Metric | type[Metric]) -> bool:
    return bool(getattr(metric, "requires_data", False))


def _metric(kind: str) -> Metric:
    return METRICS.get(kind)()


def _tolerance(target: Target, metric: Metric) -> float:
    return float(target.tolerance if target.tolerance is not None else metric.default_tolerance)


def pseudonym_labels(fp: Fingerprint) -> dict[str, set[str]]:
    """The stored labels (tokens) of every pseudonymised column of ``fp``: those of its
    marginal, or, for a column computed from another one (ADR-0011), the string values of the
    table in its expression."""
    out: dict[str, set[str]] = {}
    derived = {d.column: d.expression for d in fp.manifest.model.derived}
    for c in fp.manifest.columns:
        if c.role != Role.PSEUDONYM:
            continue
        spec = fp.manifest.model.marginals.get(c.name)
        ref = spec.arrays.get("labels") if spec is not None else None
        labels = fp.arrays.get(ref).tolist() if ref is not None and ref in fp.arrays else []
        if spec is None and c.name in derived:
            labels = _string_literals(derived[c.name])
        out[c.name] = {str(x) for x in labels}
    return out


def _string_literals(expression: str) -> list[str]:
    """Every string literal of an expression (the values of a ``lookup`` or ``step`` table)."""
    from ectype.fingerprint import expressions as ex

    found: list[str] = []
    stack: list[ex.Node] = [ex.parse(expression)]
    while stack:
        node = stack.pop()
        if isinstance(node, ex.Literal) and node.kind == "str":
            found.append(str(node.value))
        elif isinstance(node, ex.Call):
            stack.extend(node.args)
        elif isinstance(node, ex.Binary):
            stack.extend((node.left, node.right))
        elif isinstance(node, ex.Unary):
            stack.append(node.operand)
        elif isinstance(node, ex.InList):
            stack.extend((node.operand, *node.items))
    return found


def carries_tokens(df: pl.DataFrame, column: str, labels: set[str]) -> bool:
    """Whether ``df[column]`` holds a pseudonymised column's tokens (synthetic rows do) rather
    than source labels (real rows do): at least ``TOKEN_SHARE_MIN`` of its values are labels
    stored in the fingerprint. Blank values and the pooled ``__other__`` bucket are the same on
    both sides and do not count; a column with no other value counts as carrying the tokens."""
    if column not in df.columns:
        return True
    values = category_labels(df.get_column(column)).drop_nulls()
    values = values.filter((values.str.strip_chars() != "") & (values != OTHER))
    if values.len() == 0:
        return True
    share = values.is_in(sorted(labels)).mean()
    return float(share or 0.0) >= TOKEN_SHARE_MIN  # type: ignore[arg-type]


def _label_free_note(cols: list[str], frame: str, n_skipped: int) -> str:
    return (f"Pseudonymised column(s) {', '.join(cols)}: {frame} carry source labels where the "
            f"fingerprint and synthetic rows carry tokens, and no real-to-token map exists. "
            f"Their label frequencies are compared as sorted level-frequency profiles; "
            f"missingness and association strengths do not use labels and are compared as "
            f"usual; {n_skipped} label-level target(s) (bivariate.contingency) were skipped.")


def _comparable(targets: list[Target], label_free: set[str]) -> tuple[list[Target], int]:
    """Targets that can be compared when the columns in ``label_free`` cannot be matched by
    label, and the number of targets skipped."""
    if not label_free:
        return list(targets), 0
    kept = [t for t in targets
            if not (t.metric in _LABEL_KEYED_PAIRS and label_free & set(t.columns))]
    return kept, len(targets) - len(kept)


def evaluate_one(target: Target, df: pl.DataFrame, columns: dict[str, ColumnSchema],
                 policy: DisclosurePolicySpec, *, tolerance: float | None = None,
                 label_free: set[str] | frozenset[str] = frozenset()) -> TargetResult:
    """Measure ``df`` like ``target`` (same semantics as ``targets.evaluate_target``) and keep
    the candidate summary for verbose reports. For a ``univariate.frequencies`` target on a
    column in ``label_free`` the two summaries are compared as sorted level-frequency profiles
    (the result's ``reference`` and ``candidate`` hold those profiles)."""
    family = target.family or target.metric
    try:
        metric = _metric(target.metric)
    except Exception as exc:  # unknown metric kind
        return TargetResult(target.id, target.metric, family, list(target.columns), math.inf,
                            float(target.tolerance or 0.0), False, target.value, None,
                            f"unknown metric: {exc}")
    tol = _tolerance(target, metric) if tolerance is None else float(tolerance)
    missing = [c for c in target.columns if c not in df.columns or c not in columns]
    if missing:
        return TargetResult(target.id, target.metric, family, list(target.columns), math.inf,
                            tol, False, target.value, None,
                            f"missing column(s): {', '.join(missing)}")
    if _requires_data(metric):
        return TargetResult(target.id, target.metric, family, list(target.columns), math.inf,
                            tol, False, target.value, None, "metric requires row-level data")
    try:
        cand = metric.measure(df, [columns[c] for c in target.columns], policy)
        reference = target.value
        if target.metric == _FREQUENCIES and label_free & set(target.columns):
            reference, cand = rank_profiles(reference, cand)
        d = float(metric.distance(reference, cand))
    except Exception as exc:  # a metric failure is a failed target, not a crash
        return TargetResult(target.id, target.metric, family, list(target.columns), math.inf,
                            tol, False, target.value, None, f"{type(exc).__name__}: {exc}")
    if math.isnan(d):
        return TargetResult(target.id, target.metric, family, list(target.columns), math.inf,
                            tol, False, reference, cand, "distance is NaN")
    return TargetResult(target.id, target.metric, family, list(target.columns), d, tol,
                        bool(d <= tol + _EPS), reference, cand)


# ---------------------------------------------------------------------------------------------
# Structural checks
# ---------------------------------------------------------------------------------------------


def expected_columns(fp: Fingerprint) -> list[str]:
    """Output column order promised by the fingerprint: the compiled plan's
    ``output_columns`` (so derived columns that are new to the source are expected too).
    Falls back to the manifest's column order when the fingerprint cannot be compiled."""
    from ectype.compiler.plan import compile_plan

    try:
        return list(compile_plan(fp).output_columns)
    except Exception:  # noqa: BLE001  (an uncompilable fingerprint still gets checked)
        pass
    order = list(fp.manifest.model.column_order)
    if order:
        return order
    return [c.name for c in fp.manifest.columns if c.role != Role.EXCLUDED]


def _enum_downgrades(fp: Fingerprint) -> dict[str, list[str]]:
    from ectype.compiler.plan import enum_downgrades

    try:
        return enum_downgrades(fp)
    except Exception:  # noqa: BLE001
        return {}


def _identifier_check(fp: Fingerprint, df: pl.DataFrame) -> Check:
    """Identifier columns are regenerated and must be unique.

    They must also be non-null, unless the source column had empty cells: then the share of
    empty cells has to match the source's (within 2 points or four standard errors).
    """
    problems: dict[str, dict[str, int]] = {}
    schemas = {c.name: c for c in fp.manifest.columns}
    for col in fp.manifest.model.identifiers:
        if col not in df.columns:
            continue
        s = df.get_column(col)
        nulls = int(s.null_count())
        dups = int(s.drop_nulls().len() - s.drop_nulls().n_unique())
        expected = float(getattr(schemas.get(col), "null_fraction", 0.0) or 0.0)
        null_problem = bool(nulls)
        if expected > 0.0 and s.len():
            tolerance = max(0.02, 4.0 * (expected * (1.0 - expected) / s.len()) ** 0.5)
            null_problem = abs(nulls / s.len() - expected) > tolerance
        if null_problem or dups:
            problems[col] = {"nulls": nulls, "duplicates": dups}
    if problems:
        return Check("identifiers", False,
                     "; ".join(f"{k}: {v['nulls']} null(s), {v['duplicates']} duplicate(s)"
                               for k, v in problems.items()), problems)
    return Check("identifiers", True,
                 "identifier columns are unique, with empty cells only where the source had them")


def structural_checks(fp: Fingerprint, df: pl.DataFrame,
                      expected_rows: int | None = None) -> list[Check]:
    m = fp.manifest
    expected = expected_columns(fp)
    by_name = {c.name: c for c in m.columns}
    excluded = {c.name for c in m.columns if c.role == Role.EXCLUDED}
    actual = list(df.columns)
    checks: list[Check] = []

    missing = [c for c in expected if c not in actual]
    extra = [c for c in actual if c not in expected]
    unexpected_excluded = [c for c in extra if c in excluded]
    if missing or extra:
        msg = []
        if missing:
            msg.append(f"missing {missing}")
        if extra:
            msg.append(f"unexpected {extra}")
        if unexpected_excluded:
            msg.append(f"(excluded in the manifest: {unexpected_excluded})")
        checks.append(Check("column_names", False, "; ".join(msg),
                            {"missing": missing, "unexpected": extra,
                             "excluded_present": unexpected_excluded}))
    else:
        checks.append(Check("column_names", True,
                            f"all {len(expected)} expected columns present"))

    common_actual = [c for c in actual if c in expected]
    common_expected = [c for c in expected if c in actual]
    if common_actual == common_expected:
        checks.append(Check("column_order", True, "column order matches the manifest"))
    else:
        checks.append(Check("column_order", False, "column order differs from the manifest",
                            {"expected": common_expected, "actual": common_actual}))

    mismatches = {}
    downgrades = _enum_downgrades(fp)
    downgraded = []
    for name in common_expected:
        col = by_name.get(name)
        if col is None:
            continue
        got = str(df.schema[name])
        if got == "String" and name in downgrades and col.physical_dtype.startswith("Enum"):
            downgraded.append(name)   # documented Enum -> String downgrade (plan notes)
            continue
        if got != col.physical_dtype and not (df[name].null_count() == df.height
                                              and got == "Null"):
            mismatches[name] = {"expected": col.physical_dtype, "actual": got}
    if mismatches:
        checks.append(Check("dtypes", False,
                            "; ".join(f"{k}: expected {v['expected']}, got {v['actual']}"
                                      for k, v in mismatches.items()), mismatches))
    else:
        dmsg = "dtypes match the manifest"
        if downgraded:
            dmsg += (f" (documented Enum -> String downgrade for {downgraded}: the model emits "
                     f"labels outside the Enum categories)")
        checks.append(Check("dtypes", True, dmsg,
                            {"enum_downgrades": downgraded} if downgraded else {}))
    checks.append(_identifier_check(fp, df))

    if df.height == 0:
        checks.append(Check("row_count", False, "synthetic table is empty",
                            {"n_rows": 0, "expected": expected_rows}))
    elif expected_rows is not None and df.height != int(expected_rows):
        checks.append(Check("row_count", False,
                            f"{df.height} rows, expected {int(expected_rows)}",
                            {"n_rows": df.height, "expected": int(expected_rows)}))
    else:
        checks.append(Check("row_count", True, f"{df.height} rows "
                            f"(source had {m.dataset.source_records})",
                            {"n_rows": df.height, "expected": expected_rows,
                             "source_records": m.dataset.source_records}))
    return checks


def sum_checks(fp: Fingerprint, df: pl.DataFrame,
               holdout: pl.DataFrame | None = None) -> list[Check]:
    """The ``sums`` check: how often each recorded sum (``model.sums``) holds on ``df``, and
    on ``holdout`` when given. Empty when the fingerprint records no sum. The check passes
    when every sum holds on every row of ``df`` that has its columns (a sum whose columns are
    missing from ``df`` fails it)."""
    from ectype.profiling.sums import sum_hold, sum_text

    sums = list(fp.manifest.model.sums)
    if not sums:
        return []
    schemas = {c.name: c for c in fp.manifest.columns}
    rows: list[dict[str, Any]] = []
    broken: list[str] = []
    for spec in sums:
        n, ok = sum_hold(df, spec, schemas)
        names = ([spec.total] if spec.total is not None else []) + list(spec.parts)
        absent = [c for c in names if c not in df.columns]
        rec: dict[str, Any] = {"sum": sum_text(spec), "mode": spec.mode, "rows": n,
                               "holding": ok, "rate": (ok / n) if n else None}
        if absent:
            rec["missing_columns"] = absent
        if holdout is not None:
            hn, hok = sum_hold(holdout, spec, schemas)
            rec.update(holdout_rows=hn, holdout_holding=hok,
                       holdout_rate=(hok / hn) if hn else None)
        if absent or ok < n:
            broken.append(rec["sum"])
        rows.append(rec)
    total = sum(r["rows"] for r in rows)
    holding = sum(r["holding"] for r in rows)
    details: dict[str, Any] = {"sums": rows, "n_sums": len(rows), "n_broken": len(broken),
                               "rate": (holding / total) if total else None}
    if holdout is not None:
        hn = sum(r["holdout_rows"] for r in rows)
        details["holdout_rate"] = (sum(r["holdout_holding"] for r in rows) / hn) if hn else None
    if broken:
        worst = min((r for r in rows if r["sum"] in broken),
                    key=lambda r: r["rate"] if r["rate"] is not None else -1.0)
        rate = "no row" if worst["rate"] is None else f"{worst['rate']:.2%} of {worst['rows']} rows"
        return [Check("sums", False,
                      f"{len(broken)} of {len(rows)} sum(s) do not hold on every row; the worst "
                      f"({worst['sum'][:80]}) holds on {rate}", details)]
    msg = f"{len(rows)} sum(s) hold on every row that has their columns"
    if details.get("holdout_rate") is not None:
        msg += f" (holdout: {details['holdout_rate']:.2%} of the row-sum pairs)"
    return [Check("sums", True, msg, details)]


def constraint_checks(fp: Fingerprint, df: pl.DataFrame) -> list[ConstraintResult]:
    from ectype.compiler.plan import enforced_node
    from ectype.fingerprint import expressions

    out = []
    for c in fp.manifest.constraints.confirmed:
        sev = c.severity.value if isinstance(c.severity, Severity) else str(c.severity)
        try:
            # the same predicate the generator enforces (tolerance on ``==`` included)
            res = expressions.evaluate(enforced_node(c), df)
            if res.dtype != pl.Boolean:
                res = res.cast(pl.Boolean)
            violations = int((~res.fill_null(True)).sum())
            error = None
        except Exception as exc:  # unknown column, type error, ...
            violations, error = df.height, f"{type(exc).__name__}: {exc}"
        if sev == Severity.HARD.value:
            passed = violations == 0 and error is None
        else:
            rate = violations / df.height if df.height else 0.0
            passed = error is None and rate <= float(c.tolerance) + _EPS
        out.append(ConstraintResult(c.id, c.expression, sev, df.height, violations, passed,
                                    error))
    return out


# ---------------------------------------------------------------------------------------------
# Holdout
# ---------------------------------------------------------------------------------------------


def _holdout_tolerance(target: Target, metric: Metric, n_holdout: int) -> float:
    """Rescale a stored tolerance from reference size ``n`` to holdout size ``h``.

    Stored tolerances inflate the bootstrap noise floor by ``sqrt(1 + m/n)`` (sample of size m
    vs reference of size n). Against a holdout of size h the reference is itself noisier, so the
    factor becomes ``sqrt(1 + m/h)``. Never below the stored tolerance.
    """
    tol = _tolerance(target, metric)
    n = target.params.get("n") if target.params else None
    m = target.params.get("sample_size") if target.params else None
    if not n or not m or n_holdout <= 0:
        return tol
    factor = math.sqrt((1.0 + float(m) / n_holdout) / (1.0 + float(m) / float(n)))
    return tol * max(1.0, factor)


def _holdout_section(fp: Fingerprint, syn: pl.DataFrame, holdout: pl.DataFrame,
                     targets: list[Target], columns: dict[str, ColumnSchema],
                     policy: DisclosurePolicySpec, seed: int,
                     include_multivariate: bool,
                     tokens: dict[str, set[str]] | None = None) -> Section:
    sec = Section("holdout", "Row-level holdout", HOLDOUT_EVIDENCE)
    sec.notes.append(f"Reference values re-measured on {holdout.height} holdout rows; "
                     "tolerances rescaled for holdout sampling noise. Informational: does not "
                     "change the pass/fail verdict.")
    # pseudonymised columns whose labels cannot be matched between holdout and synthetic rows
    label_free = {c for c, labels in (tokens or {}).items()
                  if not (carries_tokens(holdout, c, labels) and carries_tokens(syn, c, labels))}
    targets, n_skipped = _comparable(targets, label_free)
    if label_free:
        sec.notes.append(_label_free_note(sorted(label_free), "the holdout rows", n_skipped))
    for t in targets:
        try:
            metric = _metric(t.metric)
        except Exception:
            continue
        if _requires_data(metric):
            continue
        if any(c not in holdout.columns or c not in columns for c in t.columns):
            sec.results.append(TargetResult(t.id, t.metric, t.family or t.metric,
                                            list(t.columns), math.inf, _tolerance(t, metric),
                                            False, None, None, "column missing from holdout"))
            continue
        try:
            ref = metric.measure(holdout, [columns[c] for c in t.columns], policy)
        except Exception as exc:
            sec.results.append(TargetResult(t.id, t.metric, t.family or t.metric,
                                            list(t.columns), math.inf, _tolerance(t, metric),
                                            False, None, None,
                                            f"holdout measure failed: {exc}"))
            continue
        ht = t.model_copy(update={"value": ref})
        sec.results.append(evaluate_one(ht, syn, columns, policy,
                                        tolerance=_holdout_tolerance(t, metric, holdout.height),
                                        label_free=label_free))

    if include_multivariate:
        feats = [c for c in fp.manifest.columns
                 if c.role == Role.FEATURE and (is_numeric_like(c) or is_category(c))
                 and c.name in holdout.columns and c.name in syn.columns]
        names = [c.name for c in feats]
        if tokens:
            sec.notes.append(f"Pseudonymised column(s) {', '.join(sorted(tokens))} are left out "
                             "of the multivariate metrics (they compare rows label by label).")
        for kind in sorted(METRICS):
            cls = METRICS.get(kind)
            if not _requires_data(cls) or not feats:
                continue
            metric = cls()
            tid = f"{kind}:*"
            if not metric.applies_to(tuple(feats)):
                continue
            try:
                rng = stream(seed, "validate", "holdout", kind)
                d = float(metric.compare_samples(holdout.select(names), syn.select(names),  # type: ignore[attr-defined]
                                                 feats, rng, policy))
                nf = float(metric.noise_floor(holdout.select(names), feats, policy,
                                              stream(seed, "validate", "noise", kind),
                                              n_boot=3))
                tol = max(float(metric.default_tolerance), nf)
                sec.results.append(TargetResult(tid, kind, metric.family, names, d, tol,
                                                bool(d <= tol + _EPS),
                                                {"noise_floor": nf}, {"distance": d}))
            except Exception as exc:
                sec.results.append(TargetResult(tid, kind, metric.family, names, math.inf,
                                                float(metric.default_tolerance), False,
                                                None, None, f"{type(exc).__name__}: {exc}"))
    return sec


# ---------------------------------------------------------------------------------------------
# Sealed verdict (multiplicity control)
# ---------------------------------------------------------------------------------------------


def sealed_decision(targets: list[Target], results: list[TargetResult], *,
                    source_rows: int | None, synthetic_rows: int,
                    sensitivity: str | float = "standard",
                    extra_steps: dict[str, float] | None = None) -> dict[str, Any]:
    """Benjamini-Hochberg verdict over the sealed targets (see the module docstring).

    ``extra_steps`` holds, per target id, a distance discounted before testing (the level an
    association statistic takes on unrelated columns at the two row counts; see
    ``fingerprint.comparison.null_level_step``)."""
    from ectype.fingerprint.comparison import (
        bh_cutoff,
        noise_threshold,
        p_value,
        resolution_step,
        resolve_sensitivity,
        sensitivity_label,
    )

    q = resolve_sensitivity(sensitivity)
    n_src = float(source_rows) if source_rows else None
    n_syn = float(synthetic_rows) if synthetic_rows > 0 else None
    p_values: dict[str, float] = {}
    for t, r in zip(targets, results):
        if r.error is not None or not math.isfinite(r.distance):
            p = 0.0
        elif r.passed:
            p = 1.0
        else:
            try:
                floor = float(_metric(t.metric).default_tolerance)
            except Exception:
                floor = 0.0
            step = (resolution_step(t.metric, r.reference, r.candidate)
                    + (extra_steps or {}).get(r.id, 0.0))
            p = p_value(max(0.0, r.distance - step), noise_threshold(t, t, n_src, n_syn), floor)
        p_values[r.id] = p
    _, cut = bh_cutoff(list(p_values.values()), q)
    failed = [r.id for r in results if p_values[r.id] <= cut and not r.passed]
    return {"rule": "benjamini-hochberg", "sensitivity": sensitivity_label(sensitivity),
            "q": q, "n_tests": len(results), "n_rejected": len(failed),
            "p_cut": cut if results else None, "failed": failed, "p_values": p_values}


# ---------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------


def validate(fp: Fingerprint, synthetic: Any, *, holdout: Any = None, seed: int = 0,
             include_multivariate: bool = True,
             expected_rows: int | None = None,
             sensitivity: str | float = "standard") -> ValidationReport:
    """Validate ``synthetic`` against ``fp``; see the module docstring for the semantics.

    ``synthetic`` and ``holdout`` accept anything ``io.read_table`` accepts. ``expected_rows``
    optionally asserts the synthetic row count. ``sensitivity`` sets the false-discovery rate
    of the sealed verdict: ``"strict"`` (q=0.20, fails most readily), ``"standard"`` (q=0.05)
    or ``"lenient"`` (q=0.01), or a number ``0 < q < 1``.
    """
    from ectype.fingerprint.comparison import resolve_sensitivity

    resolve_sensitivity(sensitivity)          # reject a bad setting before any work
    from ectype.profiling.reference import size_view

    syn = read_table(synthetic)
    hold = read_table(holdout) if holdout is not None else None
    policy = resolve_policy(fp.manifest.disclosure_policy)
    columns = {c.name: c for c in fp.manifest.columns}
    # Reference keys are measured as group sizes, in every frame (module docstring). The
    # structural and constraint checks below see the rows as given.
    references = sorted(c.name for c in fp.manifest.columns if c.role == Role.REFERENCE)
    given = syn
    syn = size_view(syn, references)
    if hold is not None:
        hold = size_view(hold, references)

    # Pseudonymised columns: synthetic rows carry the fingerprint's tokens. A frame of real
    # rows does not, and is then compared without matching labels (module docstring).
    tokens = pseudonym_labels(fp)
    label_free = {c for c, labels in tokens.items() if not carries_tokens(syn, c, labels)}

    sealed_set = fp.open_seal()
    calib_targets, calib_skipped = _comparable(list(fp.calibration.targets), label_free)
    sealed_targets, sealed_skipped = _comparable(list(sealed_set.targets), label_free)
    calib = Section("calibration", "Calibration targets", CALIBRATION_EVIDENCE,
                    [evaluate_one(t, syn, columns, policy, label_free=label_free)
                     for t in calib_targets])
    calib.notes.append("Optimizer evidence only: these targets were visible to calibration "
                       "and are not evidence of fidelity. Failures do not fail the report.")
    sealed = Section("sealed", "Sealed targets", SEALED_EVIDENCE,
                     [evaluate_one(t, syn, columns, policy, label_free=label_free)
                      for t in sealed_targets])
    if references:
        for sec in (calib, sealed):
            sec.notes.append(f"Reference key column(s) {', '.join(references)}: compared by "
                             "group size (the number of rows that share a key), never by key "
                             "value.")
    if tokens:
        which = ", ".join(sorted(tokens))
        for sec, skipped in ((calib, calib_skipped), (sealed, sealed_skipped)):
            if label_free:
                sec.notes.append(_label_free_note(sorted(label_free), "the validated rows",
                                                  skipped))
            else:
                sec.notes.append(f"Pseudonymised column(s) {which}: targets and synthetic "
                                 "rows carry the fingerprint's stand-in tokens, not source "
                                 "labels.")
    from ectype.fingerprint.comparison import NULL_LEVEL_METRICS, null_level_step

    n_source = fp.manifest.dataset.source_records
    steps = {r.id: null_level_step(fp, t, r.reference, r.candidate, n_source, syn.height)
             for t, r in zip(sealed_targets, sealed.results)
             if t.metric in NULL_LEVEL_METRICS and r.error is None}
    decision = sealed_decision(sealed_targets, sealed.results, source_rows=n_source,
                               synthetic_rows=syn.height, sensitivity=sensitivity,
                               extra_steps=steps)
    sealed.notes.append(
        "Withheld from calibration (seal hash verified). Each target is checked against its own "
        "~95% tolerance; the verdict fails when a failure is beyond sampling noise after "
        f"Benjamini-Hochberg control over all {sealed.n} sealed targets "
        f"(sensitivity {decision['sensitivity']}, q={decision['q']:g}).")

    hold_sec = None
    if hold is not None:
        hold_targets = list(fp.calibration.targets) + list(sealed_set.targets)
        # group sizes are counts: they compare only between frames of about the same size
        sized = bool(references) and not 0.5 <= hold.height / max(syn.height, 1) <= 2.0
        if sized:
            hold_targets = [t for t in hold_targets
                            if t.metric == "univariate.missing_rate"
                            or not set(t.columns) & set(references)]
        hold_sec = _holdout_section(fp, syn, hold, hold_targets,
                                    columns, policy, seed, include_multivariate, tokens)
        if sized:
            hold_sec.notes.append(
                f"Reference key column(s) {', '.join(references)}: the holdout has "
                f"{hold.height} rows and the validated table {syn.height}; group sizes "
                f"depend on the size of a table, so only their empty-cell share is compared.")

    m = fp.manifest
    header = {
        "fingerprint_hash": fp.content_hash(),
        "seal_hash": m.targets.seal_hash,
        "dataset": m.dataset.name,
        "policy": m.disclosure_policy.profile,
        "engine_version": __version__,
        "fingerprint_engine_version": getattr(m.provenance, "engine_version", None),
        "fingerprint_version": m.fingerprint_version,
        "n_rows": syn.height,
        "n_columns": syn.width,
        "holdout_rows": None if hold is None else hold.height,
        "seed": seed,
        "pseudonymised_columns": sorted(tokens),
        "reference_columns": references,
    }
    return ValidationReport(
        header=header,
        structural=structural_checks(fp, given, expected_rows) + sum_checks(fp, given, hold),
        constraints=constraint_checks(fp, given),
        calibration=calib,
        sealed=sealed,
        holdout=hold_sec,
        sealed_decision=decision,
        constraint_aliases=fp.constraint_aliases(),
    )


__all__ = ["ValidationReport", "carries_tokens", "evaluate_one", "expected_columns",
           "pseudonym_labels", "sealed_decision", "sum_checks", "validate"]
