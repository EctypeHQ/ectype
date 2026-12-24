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

import numpy as np
import polars as pl

from ectype._version import __version__
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.disclosure import OTHER, RANK_ONLY_PARAM, resolve_policy
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, SumSpec, Target
from ectype.fingerprint.targets import (
    UNIT_RANGE_PARAM,
    CandidateFrames,
    measured_as_reference,
)
from ectype.io import read_table
from ectype.io.values import category_labels
from ectype.rng import stream
from ectype.types import LogicalType, Role, Severity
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
        pool = fp.manifest.model.stand_ins.get(c.name)
        if pool is not None:
            # the stand-ins of pooled rows (ADR-0019) are tokens of this fingerprint too
            from ectype.generation.stand_ins import pool_tokens
            labels = [*labels, *pool_tokens(pool, fp.arrays)]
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


_RANK_ONLY_NAMES = {"univariate.mean_std": "mean and standard deviation",
                    "univariate.wasserstein": "quantile distance",
                    "bivariate.pearson": "Pearson correlation",
                    "bivariate.correlation_ratio": "correlation ratio"}


def _rank_only_note(targets: list[Target], frames: CandidateFrames) -> str | None:
    """One sentence for a section whose targets measured the candidate with values brought in
    by rank (ADR-0031): which kinds, and how many values on each side, for the validated rows
    and for the source."""
    marked = [t for t in targets if frames.per_side(t) > 0]
    if not marked:
        return None
    ranged = sum(1 for t in marked if t.params.get(UNIT_RANGE_PARAM))
    kinds = sorted({t.metric for t in marked})
    names = ", ".join(_RANK_ONLY_NAMES.get(k, k) for k in kinds)
    levels = sorted({(frames.per_side(t), int(t.params[RANK_ONLY_PARAM]), int(t.params["n"]))
                     for t in marked})
    how = "; ".join(f"the {k} most extreme of the {frames.df.height} validated rows' values on "
                    f"each side count as the next one, as the fit brought in {r} of its {n} "
                    f"rows" for k, r, n in levels)
    return (f"{len(marked)} target{'s' if len(marked) != 1 else ''} ({names}) "
            f"{'were' if len(marked) != 1 else 'was'} measured with values brought in by rank, "
            f"as {'their references were' if len(marked) != 1 else 'its reference was'}: "
            f"{how} (ADR-0031). "
            + (f"For {ranged} of them the values are brought in to a range that the fit's "
               f"minimum of privacy units reach on each side (ADR-0029). " if ranged else "")
            + "How far beyond those values the most extreme lie is not "
            "measured, because the file does not know it for the source either.")


def evaluate_one(target: Target, df: pl.DataFrame, columns: dict[str, ColumnSchema],
                 policy: DisclosurePolicySpec, *, tolerance: float | None = None,
                 label_free: set[str] | frozenset[str] = frozenset(),
                 frames: CandidateFrames | None = None) -> TargetResult:
    """Measure ``df`` like ``target`` (same semantics as ``targets.evaluate_target``) and keep
    the candidate summary for verbose reports. For a ``univariate.frequencies`` target on a
    column in ``label_free`` the two summaries are compared as sorted level-frequency profiles
    (the result's ``reference`` and ``candidate`` hold those profiles). A target of the fourth
    form measures ``df`` as its reference was measured (``targets.measured_as_reference``;
    ``frames`` shares the frames brought in by rank among the targets of one candidate)."""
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
        from ectype.validation.metrics.base import measure_target

        frame = (frames.get(target) if frames is not None
                 else measured_as_reference(target, df, columns))
        cand = measure_target(metric, target, frame, [columns[c] for c in target.columns],
                              policy)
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

    # a ``ratio`` (ADR-0023) is how a column is modeled, not a rule a row can break
    sums = [s for s in fp.manifest.model.sums if s.mode != "ratio"]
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


def _hold_rate(rec: dict[str, Any], df: pl.DataFrame,
               schemas: dict[str, ColumnSchema]) -> tuple[int, int]:
    """``(rows, holding)`` of one relationship found and not modeled, on ``df``: the rows
    where its columns are filled, and how many of them satisfy it."""
    from ectype.fingerprint import expressions as ex
    from ectype.io.values import column_to_values

    cols = [c for c in rec.get("columns", []) if isinstance(c, str)]
    if not cols or any(c not in df.columns for c in cols):
        return 0, 0
    kind = rec.get("kind")
    if kind == "sum":
        from ectype.profiling.sums import sum_form, sum_hold

        form = sum_form(str(rec["expression"]))
        if form is not None:
            total, constant, terms = form
            spec = SumSpec(total=total, constant=constant, parts=[c for _, c in terms],
                           signs=[int(s) for s, _ in terms])
            return sum_hold(df, spec, schemas)
    if kind == "entity":
        key = str(rec["key"])
        sub = df.select([pl.col(c).cast(pl.String) for c in cols]).drop_nulls(key)
        rows = holding = 0
        for attr in rec.get("attributes", []):
            if attr not in sub.columns:
                continue
            part = sub.select(key, attr).drop_nulls()
            if part.height == 0:
                continue
            top = part.group_by(key, attr).len().sort("len", descending=True).unique(
                key, keep="first")
            rows += part.height
            holding += int(top["len"].sum())
        return rows, holding
    if kind == "copy":
        target, base = cols[0], cols[1]
        sub = df.select(target, base).drop_nulls()
        if sub.height == 0:
            return 0, 0
        if schemas[target].logical_type in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
            same = sub[target].cast(pl.String) == sub[base].cast(pl.String)
            return sub.height, int(same.sum())
        a = np.asarray(column_to_values(sub[base], schemas[base]), dtype=np.float64)
        b = np.asarray(column_to_values(sub[target], schemas[target]), dtype=np.float64)
        fa = a * float(rec.get("scale") or 1.0)
        if rec.get("decimals") is not None:
            fa = np.round(fa, int(rec["decimals"]))
        return sub.height, int(np.sum(np.isclose(fa, b, rtol=1e-12, atol=1e-9)))
    try:
        res = ex.evaluate(str(rec["expression"]), df.select(cols))
    except Exception:  # noqa: BLE001 - an expression this frame cannot evaluate is skipped
        return 0, 0
    if res.dtype != pl.Boolean:
        res = res.cast(pl.Boolean, strict=False)
    known = res.drop_nulls()
    return known.len(), int(known.sum())


#: how the tail of a whole-number column is discounted: ``"step"`` (``tail_step``) or
#: ``"whole"`` (the rule of 0.1.0: one unit when all four quantiles are whole numbers)
_TAIL_RULE = "step"
#: standard errors within which a tail level counts as sitting at a step
TAIL_STEP_Z = 3.0


def tail_step(target: Target, reference: Any, candidate: Any, values: pl.Series,
              col: ColumnSchema) -> float:
    """The distance discounted for the ``univariate.tail`` target of a whole-number column
    (ADR-0025, section 3): one unit (``1 / scale``) when every quantile that moved could have
    moved by sampling alone, because the column's distribution has a step at the quantile's
    level. For a level ``p`` (0.01 or 0.99) and a move between the reference ``q`` and the
    candidate ``q'``, the step is at ``a = floor(min(q, q'))``: the move is a step when the
    candidate rows' ``P(X <= a)`` is within ``TAIL_STEP_Z`` standard errors of ``p`` (the
    errors of both samples' quantile levels, ``sqrt(p (1 - p) (1/n + 1/n'))``). The case
    diagnosed: a mixture whose ``P(X <= 13)`` is 0.9899 gives 14 in one sample and 13.01 in
    the next. A 99% point of 3 generated as 4 because the candidate really has more large
    values is not a step (its ``P(X <= 3)`` is far below 0.99) and is tested in full, though
    one unit is a third of the scale there. Otherwise 0."""
    from ectype.io.values import column_to_values

    try:
        levels = [float(x) for x in reference["levels"]]
        ref = [float(reference["q_lo"]), float(reference["q_hi"])]
        cand = [float(candidate["q_lo"]), float(candidate["q_hi"])]
        scale = float(reference.get("scale") or 0.0)
    except (TypeError, ValueError, KeyError, AttributeError):
        return 0.0
    if scale <= 0 or not all(math.isfinite(v) for v in [*ref, *cand]):
        return 0.0
    x = np.asarray(column_to_values(values, col), dtype=np.float64)
    x = x[np.isfinite(x)]
    n_ref = float((target.params or {}).get("n") or 0.0)
    if x.size == 0 or n_ref <= 0:
        return 0.0
    moved = False
    for p, q0, q1 in zip(levels, ref, cand):
        if abs(q1 - q0) < 1e-9:
            continue
        moved = True
        a = math.floor(min(q0, q1) + 1e-9)
        f = float(np.mean(x <= a))
        se = math.sqrt(p * (1.0 - p) * (1.0 / x.size + 1.0 / n_ref))
        if abs(f - p) > TAIL_STEP_Z * se:
            return 0.0
    return 1.0 / scale if moved else 0.0


def not_modelled_checks(fp: Fingerprint, df: pl.DataFrame) -> list[Check]:
    """The ``not_modelled`` check (ADR-0025, section 8): for every relationship the profiler
    found in the source but the fit did not model (``structure="confirmed"`` or ``"off"``,
    ``manifest.diagnostics["not_modelled"]``), how often the validated rows satisfy it. It is
    information: it always passes. Empty when nothing was recorded."""
    found = fp.manifest.diagnostics.get("not_modelled")
    if not isinstance(found, list) or not found:
        return []
    schemas = {c.name: c for c in fp.manifest.columns}
    rows: list[dict[str, Any]] = []
    for rec in found:
        if not isinstance(rec, dict):
            continue
        n, ok = _hold_rate(rec, df, schemas)
        rows.append({**{k: v for k, v in rec.items() if k in ("kind", "columns", "expression",
                                                            "key", "attributes")},
                     "rows": n, "holding": ok, "rate": (ok / n) if n else None})
    rated = [r for r in rows if r["rate"] is not None]
    lowest = min(rated, key=lambda r: r["rate"]) if rated else None
    msg = (f"{len(rows)} relationship(s) found in the source were not modeled by this fit "
           f"(information, not a failure)")
    if lowest is not None:
        what = lowest.get("expression") or f"{lowest['kind']} of {lowest['columns']}"
        msg += f"; the least kept ({str(what)[:80]}) holds on {lowest['rate']:.1%} of the rows"
    return [Check("not_modelled", True, msg, {"relationships": rows, "n": len(rows)})]


def grid_checks(fp: Fingerprint, df: pl.DataFrame) -> list[Check]:
    """The ``grid`` check of row-level output (ADR-0026, D): for a suggested panel whose
    source has one row per (entity, period), how many validated rows repeat a pair and how
    many pairs inside the entities' spans are missing, with the option that keeps the grid.
    Information: it always passes. Empty when no such panel was found."""
    out: list[Check] = []
    for s in fp.temporal_suggestions:
        note = s.grid_note()
        if note is None or s.entity_col is None:
            continue
        e, t = s.entity_col, s.time_col
        if e not in df.columns or t not in df.columns or df.height == 0:
            continue
        pairs = df.select(e, t).drop_nulls()
        dups = pairs.height - pairs.unique().height
        msg = (f"{dups} of {df.height} rows repeat a ({e}, {t}) pair that is unique in the "
               f"source (information, not a failure)" if dups else
               f"no ({e}, {t}) pair repeats (information)")
        out.append(Check("grid", True, f"{msg}. {note}",
                         {"entity_col": e, "time_col": t, "duplicate_rows": dups,
                          "suggestion": s.id}))
    return out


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
        # re-measured raw on the holdout rows, so the candidate is measured raw too
        ht = t.model_copy(update={"value": ref, "params": {
            k: v for k, v in t.params.items() if k not in (RANK_ONLY_PARAM,
                                                           UNIT_RANGE_PARAM)}})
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
                    extra_steps: dict[str, float] | None = None,
                    integer: dict[str, bool | None] | None = None) -> dict[str, Any]:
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
            step = (resolution_step(t.metric, r.reference, r.candidate,
                                    integer=(integer or {}).get(r.id))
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
             sensitivity: str | float = "standard",
             output: str = "auto") -> ValidationReport:
    """Validate ``synthetic`` against ``fp``; see the module docstring for the semantics.

    ``output``: ``"table"`` validates rows of the table model, ``"panel"`` time-ordered
    panel output (``validate_panel``), ``"auto"`` (default) decides by ``is_panel_output``.

    ``synthetic`` and ``holdout`` accept anything ``io.read_table`` accepts. ``expected_rows``
    optionally asserts the synthetic row count. ``sensitivity`` sets the false-discovery rate
    of the sealed verdict: ``"strict"`` (q=0.20, fails most readily), ``"standard"`` (q=0.05)
    or ``"lenient"`` (q=0.01), or a number ``0 < q < 1``.
    """
    from ectype.fingerprint.comparison import resolve_sensitivity

    resolve_sensitivity(sensitivity)          # reject a bad setting before any work
    from ectype.profiling.reference import size_view

    if output not in ("auto", "table", "panel"):
        raise ValueError(f"output must be 'auto', 'table' or 'panel', not {output!r}")
    syn = read_table(synthetic)
    if output == "panel" or (output == "auto" and is_panel_output(fp, syn)):
        return validate_panel(fp, syn, sensitivity=sensitivity, expected_rows=expected_rows)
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
    frames = CandidateFrames(syn, columns)
    calib = Section("calibration", "Calibration targets", CALIBRATION_EVIDENCE,
                    [evaluate_one(t, syn, columns, policy, label_free=label_free,
                                  frames=frames)
                     for t in calib_targets])
    calib.notes.append("Optimizer evidence only: these targets were visible to calibration "
                       "and are not evidence of fidelity. Failures do not fail the report.")
    sealed = Section("sealed", "Sealed targets", SEALED_EVIDENCE,
                     [evaluate_one(t, syn, columns, policy, label_free=label_free,
                                   frames=frames)
                      for t in sealed_targets])
    for sec, ts in ((calib, calib_targets), (sealed, sealed_targets)):
        note = _rank_only_note(ts, frames)
        if note:
            sec.notes.append(note)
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
    from ectype.fingerprint.comparison import NULL_LEVEL_METRICS, null_level_step, whole_numbers

    n_source = fp.manifest.dataset.source_records
    steps = {r.id: null_level_step(fp, t, r.reference, r.candidate, n_source, syn.height)
             for t, r in zip(sealed_targets, sealed.results)
             if t.metric in NULL_LEVEL_METRICS and r.error is None}
    # tails of whole-number columns: one unit is discounted where it is a step (tail_step)
    integer: dict[str, bool | None] = {}
    if _TAIL_RULE == "step":
        for t, r in zip(sealed_targets, sealed.results):
            if t.metric != "univariate.tail" or not t.columns or r.error is not None:
                continue
            if not whole_numbers(fp, t.columns[0]) or t.columns[0] not in syn.columns:
                continue
            integer[t.id] = False
            steps[t.id] = steps.get(t.id, 0.0) + tail_step(
                t, r.reference, r.candidate, syn.get_column(t.columns[0]),
                columns[t.columns[0]])
    decision = sealed_decision(sealed_targets, sealed.results, source_rows=n_source,
                               synthetic_rows=syn.height, sensitivity=sensitivity,
                               extra_steps=steps, integer=integer)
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
        structural=(structural_checks(fp, given, expected_rows) + sum_checks(fp, given, hold)
                    + not_modelled_checks(fp, given) + grid_checks(fp, given)),
        constraints=constraint_checks(fp, given),
        calibration=calib,
        sealed=sealed,
        holdout=hold_sec,
        sealed_decision=decision,
        constraint_aliases=fp.constraint_aliases(),
    )


# ---------------------------------------------------------------------------------------------
# Panel output (ADR-0026, section 6; ``validation.panel``)
# ---------------------------------------------------------------------------------------------


def _panel_section(fp: Fingerprint) -> dict[str, Any] | None:
    sec = fp.manifest.temporal
    if sec is None or not sec.enabled:
        return None
    data = sec.model_dump(mode="json")
    return data if data.get("kind") == "panel" else None


def _panel_values(sec: dict[str, Any]) -> list[str]:
    """The value columns panel output has: a fill (format 3) leaves out a declared attribute
    its entity component does not draw (``attributes_not_drawn``)."""
    gone = set((sec.get("diagnostics") or {}).get("attributes_not_drawn") or [])
    return [c for c in sec["value_cols"] if c not in gone]


def is_panel_output(fp: Fingerprint, df: pl.DataFrame) -> bool:
    """Whether ``df`` is time-ordered panel output of ``fp``: the fingerprint has a panel
    section, ``df`` has exactly its entity, time and value columns, and either those are not
    the table model's columns or ``df`` has one row per (entity, period) (row-level output
    of a panel table repeats and misses pairs)."""
    sec = _panel_section(fp)
    if sec is None:
        return False
    cols = {sec["entity_col"], sec["time_col"], *_panel_values(sec)}
    if set(df.columns) != cols:
        return False
    if set(df.columns) != set(expected_columns(fp)):
        return True
    e, t = sec["entity_col"], sec["time_col"]
    return df.height > 0 and df.select(e, t).unique().height == df.height


def _panel_structural(fp: Fingerprint, df: pl.DataFrame, sec: dict[str, Any],
                      expected_rows: int | None) -> list[Check]:
    e, t, values = sec["entity_col"], sec["time_col"], _panel_values(sec)
    expected = [e, t, *values]
    by_name = {c.name: c for c in fp.manifest.columns}
    plans = sec.get("columns") or {}
    checks: list[Check] = []
    if list(df.columns) == expected:
        checks.append(Check("column_names", True,
                            f"the panel's {len(expected)} columns present, in order"))
    else:
        checks.append(Check("column_names", False, f"expected {expected}, got {df.columns}",
                            {"expected": expected, "actual": list(df.columns)}))
    mism = {}
    for c in values:
        want = (plans.get(c) or {}).get("dtype") or (by_name[c].physical_dtype
                                                     if c in by_name else None)
        if want is not None and c in df.columns and str(df.schema[c]) != want:
            mism[c] = {"expected": want, "actual": str(df.schema[c])}
    checks.append(Check("dtypes", not mism, "dtypes match the source" if not mism else
                        "; ".join(f"{k}: expected {v['expected']}, got {v['actual']}"
                                  for k, v in mism.items()), mism))
    dups = df.height - df.select(e, t).unique().height
    checks.append(Check("grid", dups == 0,
                        "one row per entity and period" if dups == 0 else
                        f"{dups} duplicate (entity, period) row(s)", {"duplicates": dups}))
    nonwhole: dict[str, int] = {}
    negative: dict[str, int] = {}
    for c in values:
        if c in df.columns and not df.schema[c].is_numeric():
            continue                  # (a fill's labels and attributes: no number to check)
        sch = by_name.get(c)
        plan = plans.get(c) or {}
        whole = bool(plan.get("whole")) or bool(sch is not None and (
            sch.integer_valued or sch.logical_type == LogicalType.DISCRETE))
        y = df[c].cast(pl.Float64).to_numpy()
        y = y[np.isfinite(y)]
        if whole:
            k = int(np.sum(np.abs(y - np.round(y)) > 1e-9))
            if k:
                nonwhole[c] = k
        lower = plan.get("lower")
        if not plans and sch is not None and sch.min_value is not None and \
                sch.min_value >= 0:
            # a section before ADR-0026 records no column plans: the schema's bound
            lower = 0.0
        if lower is not None:
            k = int(np.sum(y < float(lower) - 1e-12))
            if k:
                negative[c] = k
    checks.append(Check("whole_numbers", not nonwhole,
                        "whole-number columns hold whole numbers" if not nonwhole else
                        "; ".join(f"{k}: {v} row(s) not whole" for k, v in nonwhole.items()),
                        nonwhole))
    checks.append(Check("sign", not negative,
                        "no value below zero in a column whose source has none"
                        if not negative else
                        "; ".join(f"{k}: {v} row(s) below zero" for k, v in negative.items()),
                        negative))
    if sec.get("format") == 3 and sec.get("attributes"):
        # (ADR-0030 section 6: an attribute holds one value per entity; nothing stored)
        varying: dict[str, int] = {}
        for c in sec["attributes"]:
            if c in df.columns and e in df.columns and df.height:
                k = int((df.group_by(e).agg(pl.col(c).drop_nulls().n_unique().alias("n"))
                         ["n"] > 1).sum())
                if k:
                    varying[c] = k
        checks.append(Check("constant", not varying,
                            "every attribute holds one value per entity" if not varying else
                            "; ".join(f"{k}: {v} entit{'y' if v == 1 else 'ies'} with more "
                                      f"than one value" for k, v in varying.items()),
                            varying))
    if df.height == 0:
        checks.append(Check("row_count", False, "panel output is empty", {"n_rows": 0}))
    elif expected_rows is not None and df.height != int(expected_rows):
        checks.append(Check("row_count", False, f"{df.height} rows, expected {expected_rows}",
                            {"n_rows": df.height, "expected": int(expected_rows)}))
    else:
        checks.append(Check("row_count", True,
                            f"{df.height} rows, {df[e].n_unique()} entities", {}))
    return checks


def validate_panel(fp: Fingerprint, df: pl.DataFrame, *,
                   sensitivity: str | float = "standard",
                   expected_rows: int | None = None) -> ValidationReport:
    """Validate time-ordered panel output against the panel targets recorded at fit time
    (``validation.panel``). ``validate`` calls this when the validated frame has exactly the
    panel's columns. The report's sealed section holds the panel targets (never tuned); the
    calibration section is empty, as nothing is calibrated in a panel model."""
    from ectype.fingerprint.comparison import bh_cutoff, resolve_sensitivity, sensitivity_label
    from ectype.validation import panel as pv

    q = resolve_sensitivity(sensitivity)
    sec = _panel_section(fp)
    if sec is None:
        raise ValueError("this fingerprint has no panel section")
    policy = resolve_policy(fp.manifest.disclosure_policy)
    e, t = sec["entity_col"], sec["time_col"]
    plans = sec.get("columns") or {}
    pt = sec.get("panel_targets") or {}
    st = sec.get("season_targets") or {}
    too_short = set(st.get("not_assessed", []))
    fill = sec.get("format") == 3
    if fill:
        from ectype.temporal.pipeline import _model_from_fp

        model = _model_from_fp(fp)
    results: list[TargetResult] = []
    for tg in [*pt.get("targets", []), *st.get("targets", [])]:
        dom = ((plans.get(tg["column"]) or {}).get("state") or {}).get("dominant")
        try:
            if fill and tg["metric"] != "panel.season":
                cand, n_c = pv.measure_fill_target(tg, df, model, policy)
            else:
                cand, n_c = pv.measure_target(tg, df, e, t, policy, dom)
            if tg["metric"] == "panel.season" and n_c == 0:
                too_short.add(tg["lag"])      # shorter than the cycle: nothing to compare
                continue
            dist = pv.distance(tg["metric"], float(tg["value"]), float(cand))
            tol = pv.tolerance(tg, n_c)
            results.append(TargetResult(tg["id"], tg["metric"], tg["metric"], [tg["column"]],
                                        dist, tol, bool(dist <= tol + _EPS), tg["value"],
                                        cand))
        except Exception as exc:  # a metric failure is a failed target, not a crash
            results.append(TargetResult(tg["id"], tg["metric"], tg["metric"], [tg["column"]],
                                        math.inf, 0.0, False, tg.get("value"), None,
                                        f"{type(exc).__name__}: {exc}"))
    p_values = {r.id: (0.0 if r.error is not None else pv.p_value(r.distance, r.tolerance))
                for r in results}
    table = None
    if fill:
        # (ADR-0030 section 6, ruling Q1 of 2026-11-28: the fingerprint's own table-model
        # targets on the output's rows, as for Generator output; nothing new is stored)
        table = validate(fp, df, output="table", sensitivity=sensitivity,
                         include_multivariate=False)
        p_values = {**(table.sealed_decision or {}).get("p_values", {}), **p_values}
        results = [*table.sealed.results, *results]
    # the season targets are a family of their own: judged with the others they would widen the
    # cut, and a panel target that failed before 0.3.3 could pass because of them
    seasonal = {r.id for r in results if r.metric == "panel.season"}
    _, cut = bh_cutoff([p for k, p in p_values.items() if k not in seasonal], q)
    _, season_cut = bh_cutoff([p for k, p in p_values.items() if k in seasonal], q)
    failed = [r.id for r in results if not r.passed
              and p_values[r.id] <= (season_cut if r.id in seasonal else cut)]
    decision = {"rule": "benjamini-hochberg", "sensitivity": sensitivity_label(sensitivity),
                "q": q, "n_tests": len(results), "n_rejected": len(failed),
                "p_cut": cut if results else None, "failed": failed, "p_values": p_values}
    if seasonal:
        decision["season"] = {"n_tests": len(seasonal), "p_cut": season_cut}
    sealed = Section("sealed", "Panel targets", SEALED_EVIDENCE, results)
    if fill and table is not None:
        sealed.notes.append(
            f"Fill output (format 3): the fingerprint's {table.sealed.n} sealed table-model "
            f"targets on the output's rows, as for Generator output (the same targets every "
            f"fingerprint of this table carries, counted as its level counts them: rows "
            f"under 'standard' unless a privacy unit is set), and "
            f"{len(results) - table.sealed.n} panel targets recorded at fit time on the "
            f"source rows, outage periods included, counted in the panel's entities "
            f"({pt.get('counted', 'entities')}): the entity statistics of format 2, shares "
            f"(outside the stored range, a state's dominant value, label changes, zero runs, "
            f"empty cells inside and outside a column window) and the period total of the "
            f"first numeric column. A share whose rows come from fewer than the minimum of "
            f"entities is stored as 0 (or 1), never as itself. Benjamini-Hochberg over all "
            f"{len(results)} (sensitivity {decision['sensitivity']}, q={q:g}).")
    elif results:
        sealed.notes.append(
            "Panel output: the panel targets recorded at fit time (between-entity spread, "
            "within-entity variation, lag-1 correlation, change from one period to the next, "
            "largest values against the entity's level, share outside the stored range, "
            "likeness to the same time one season earlier, "
            "state shares), measured on the rows the model was fitted on (outage and partial "
            "periods left out). Nothing is tuned against them. Each tolerance is 1.96 "
            "bootstrap (or binomial) standard deviations at the two sizes, or the metric's "
            f"floor; Benjamini-Hochberg over {len(results) - len(seasonal)} targets"
            + (f", and separately over {len(seasonal)} season target(s) " if seasonal else " ")
            + f"(sensitivity {decision['sensitivity']}, q={q:g}).")
    else:
        sealed.notes.append("This panel fingerprint records no panel targets (written before "
                            "ADR-0026): only the structural checks apply.")
    if too_short:
        sealed.notes.append("Season not assessed at " + ", ".join(
            str(x) for x in sorted(too_short)) + " steps: the history or the validated output "
            "is too short for the cycle.")
    if table is not None:
        calib = table.calibration
        calib.notes.append("Fill output (format 3): the fingerprint's table-model calibration "
                           "targets on the output's rows (the fill is not calibrated).")
    else:
        calib = Section("calibration", "Calibration targets", CALIBRATION_EVIDENCE, [])
        calib.notes.append("Panel output: a panel model has no calibration targets.")
    constraints = [c for c in constraint_checks(fp, df) if c.error is None]
    m = fp.manifest
    header: dict[str, Any] = {
        "fingerprint_hash": fp.content_hash(), "seal_hash": m.targets.seal_hash,
        "dataset": m.dataset.name, "policy": m.disclosure_policy.profile,
        "engine_version": __version__,
        "fingerprint_engine_version": getattr(m.provenance, "engine_version", None),
        "fingerprint_version": m.fingerprint_version, "n_rows": df.height,
        "n_columns": df.width, "holdout_rows": None, "seed": 0,
        "pseudonymised_columns": [], "reference_columns": [], "panel": True,
        "panel_entities": int(df[e].n_unique()) if e in df.columns else None,
    }
    return ValidationReport(header=header,
                            structural=_panel_structural(fp, df, sec, expected_rows),
                            constraints=constraints, calibration=calib, sealed=sealed,
                            holdout=None, sealed_decision=decision,
                            constraint_aliases=fp.constraint_aliases())


__all__ = ["ValidationReport", "carries_tokens", "is_panel_output", "validate_panel", "evaluate_one", "expected_columns",
           "pseudonym_labels", "sealed_decision", "sum_checks", "validate"]
