"""Fingerprint-vs-fingerprint drift comparison (M13). No data is needed.

``compare(a, b)`` reports

* **schema drift** - added / removed columns, logical-type and role changes, and category-set
  changes (labels read from the categorical marginal arrays; columns without a readable
  categorical spec are skipped with a note);
* **policy compatibility** - a warning when the disclosure policies differ (stored summaries are
  coarsened differently, so small distances may be policy artefacts);
* **target drift** - targets matched by id across calibration *and* sealed sets of both
  fingerprints (drift detection is not optimisation, so both seals are opened), with
  ``distance = compare_values(ta, tb)`` (``a`` = reference), tested together under a
  false-discovery-rate control (below);
* **localisation** - drift ranked by column (sum of normalised exceedance
  ``distance / tolerance - 1`` over drifted single-column targets) and by column pair (same sum
  over drifted pair targets). Each column also reports ``pair_share`` (half of the exceedance of
  drifted pairs it belongs to) for context; it does not enter the column ranking, so a column
  that merely partners a drifted column is not blamed for it.

Pseudonymised columns (role ``pseudonym`` in either fingerprint, ADR-0010)
    Their stored labels are stand-in tokens, assigned independently in every fingerprint, so
    equal tokens mean nothing and label sets cannot be compared. For such a column the category
    sets are not compared; its ``univariate.frequencies`` target is compared as a sorted
    level-frequency profile (``validation.metrics.univariate.rank_profiles``: how concentrated
    the column is and how much of it is pooled, not which level is which); and
    ``bivariate.contingency`` targets involving it are left out. Scalar targets (missing rate,
    Cramer's V, correlation ratio, mutual information) do not use labels and are compared as
    usual. The schema notes say what was done.

Per-target noise threshold
    A target's stored tolerance reflects the noise of *one* sample, but two fingerprints carry
    the noise of two. Each stored target has ``params.noise_floor`` ``nf``: the 95% quantile of
    the distance between the summary of a size-``m`` resample and the summary of all ``n``
    rows, inflated to cover both, so ``nf ~= u * sqrt(1/m + 1/n)`` with ``u`` a per-target
    noise constant of the population (``m = params.sample_size``, ``n = params.n``). Each
    fingerprint gives an estimate ``u = nf / sqrt(1/m + 1/n)``; their mean is rescaled to the
    two row counts being compared (``N_a``, ``N_b`` = ``manifest.dataset.source_records``)::

        noise95 = mean(u_a, u_b) * sqrt(1/N_a + 1/N_b)

    Row counts are capped where a metric subsamples (Kendall's tau uses at most
    ``KENDALL_MAX_ROWS`` rows). A target without a stored noise floor (for example a
    hand-built one) uses its stored ``tolerance`` as the 95% quantile of an ``n_t``-vs-``n_t``
    comparison, rescaled the same way: ``noise95 = tol * sqrt((1/N_a + 1/N_b) / (2/n_t))``
    with ``n_t = params.n`` or the fingerprint's row count. ``metric.default_tolerance`` stays a
    minimum effect size: a distance at or below it is never drift.

Decision rule (multiplicity control)
    The distance is modelled as half-normal noise whose 95% quantile is
    ``KAPPA * noise95``. ``KAPPA`` calibrates the approximation: the noise floor is a
    95% quantile estimated from 10 resamples, and some distances (maxima over several
    components) have heavier tails than a half-normal. It was set from repeated comparisons of
    independent samples of one population and from validating fresh real samples against
    fingerprints (where only one noise estimate is available; see
    ``tests/statistical/test_drift_calibration.py`` and ``test_validation_calibration.py``)::

        z = 1.96 * (distance - step) / (KAPPA * noise95),    p = 2 * (1 - Phi(z))

    and ``p = 1`` when ``distance - step <= metric.default_tolerance``. ``step`` discounts one
    unit of a lumpy statistic (``resolution_step``: the 1%/99% quantiles of an integer column
    move in whole units) and, for the correlation ratio and Cramér's V, the difference those
    statistics show between the two row counts on one population (``null_level_step``: on
    unrelated columns they sit at about ``sqrt(levels / rows)``, not at zero). It is 0 for
    every other metric.

    Benjamini-Hochberg at level ``q`` is applied to the p-values of all compared targets
    (``q`` from ``sensitivity``: ``"strict"`` 0.20, ``"standard"`` 0.05, ``"lenient"`` 0.01,
    or a number in (0, 1)). With ``k`` rejections out of ``M`` tests a target is drifted iff
    ``p <= q * max(k, 1) / M``; equivalently ``distance > tolerance`` with the decision
    distance ``tolerance = step + max(metric.default_tolerance, KAPPA * noise95 * z_cut / 1.96)``
    and
    ``z_cut = Phi^-1(1 - q * max(k, 1) / (2 M))``. That decision distance is what each
    ``TargetResult.tolerance`` holds. When no target has drifted, BH controls the chance of
    flagging any target at about ``q``, so two fingerprints of independent samples of the same
    population pass ``--fail-on-drift`` in about ``1 - q`` of comparisons.

Fail closed: a matched target whose distance cannot be computed is recorded in ``errors`` and
makes the comparison **inconclusive**: ``passed`` is False (although ``drifted`` only reflects
measured drift) and the summary says so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

from scipy import stats

from ectype._version import __version__
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.disclosure import OTHER
from ectype.fingerprint.schema import Target
from ectype.types import LogicalType, Role
from ectype.validation.report import (
    ReportShell,
    TargetResult,
    _fmt,
    esc,
    html_table,
    json_safe,
    meta_list,
    pill,
    stats_row,
    target_rows,
    worst_first,
)

#: Benjamini-Hochberg level for each named sensitivity (higher q flags drift more readily).
SENSITIVITY: dict[str, float] = {"strict": 0.20, "standard": 0.05, "lenient": 0.01}
#: Calibration of the half-normal approximation (see the module docstring).
KAPPA = 1.5
Z95 = NormalDist().inv_cdf(0.975)


def _subsample_caps() -> dict[str, int]:
    from ectype.validation.metrics.bivariate import KENDALL_MAX_ROWS

    return {"bivariate.kendall": int(KENDALL_MAX_ROWS)}


def resolve_sensitivity(sensitivity: str | float) -> float:
    """The BH level ``q`` for a sensitivity name or number (0 < q < 1)."""
    if isinstance(sensitivity, str):
        key = sensitivity.strip().lower()
        if key in SENSITIVITY:
            return SENSITIVITY[key]
        try:
            q = float(key)
        except ValueError:
            raise ValueError(f"unknown sensitivity {sensitivity!r}; use one of "
                             f"{', '.join(SENSITIVITY)} or a number in (0, 1)") from None
    else:
        q = float(sensitivity)
    if not 0.0 < q < 1.0:
        raise ValueError(f"sensitivity must be in (0, 1), got {q}")
    return q


def sensitivity_label(sensitivity: str | float) -> str:
    """The sensitivity name (``"standard"``, ...) or ``"q=<value>"`` for a number."""
    q = resolve_sensitivity(sensitivity)
    if isinstance(sensitivity, str) and sensitivity.strip().lower() in SENSITIVITY:
        return sensitivity.strip().lower()
    return f"q={q:g}"


def rate_words(sensitivity: str | None, q: float | None) -> str:
    """How a printed summary names the decision rule: ``sensitivity standard: false-discovery
    rate 0.05``, or only the rate when it was given as a number. The one name the summaries
    use for ``q``."""
    rate = f"false-discovery rate {q:g}" if isinstance(q, (int, float)) else ""
    if sensitivity and sensitivity in SENSITIVITY:
        return f"sensitivity {sensitivity}: {rate}" if rate else f"sensitivity {sensitivity}"
    return rate or f"sensitivity {sensitivity}"


def _categories(fp: Fingerprint, column: str) -> list[str] | None:
    """Stored category labels of ``column`` (from its categorical marginal), or None."""
    spec = fp.manifest.model.marginals.get(column)
    if spec is None or "labels" not in spec.arrays:
        return None
    ref = spec.arrays["labels"]
    if ref not in fp.arrays:
        return None
    try:
        return [str(x) for x in fp.arrays.get(ref).tolist()]
    except Exception:
        return None


def _label_rows(fp: Fingerprint, column: str) -> dict[str, float]:
    """Rows of each stored label of ``column``: its stored share of the source's rows."""
    spec = fp.manifest.model.marginals.get(column)
    labels, n = _categories(fp, column), _positive(fp.manifest.dataset.source_records)
    if spec is None or labels is None or n is None or "probs" not in spec.arrays:
        return {}
    try:
        probs = [float(x) for x in fp.arrays.get(spec.arrays["probs"]).tolist()]
    except Exception:
        return {}
    return {x: p * n for x, p in zip(labels, probs)} if len(labels) == len(probs) else {}


def _near_pooling(rows: float | None, n_here: float | None, n_there: float | None,
                  support: int, level: float) -> bool:
    """Whether a label stored in one fingerprint on ``rows`` rows may be missing in the other
    by chance: the other pools a label seen on fewer than ``support`` rows, so it may have
    seen it on up to ``support - 1``. True when ``rows`` against that many, at the two sizes,
    is no significant difference (one-sided binomial, at ``level``). Unknown sizes: False."""
    if rows is None or n_here is None or n_there is None:
        return False
    here, there = int(round(rows)), max(int(support), 1) - 1
    p = float(stats.binom.sf(here - 1, here + there, n_here / (n_here + n_there)))
    return p > level


def fingerprint_categories(fp: Fingerprint, column: str) -> list[str] | None:
    """Category labels stored for ``column`` in ``fp`` (None when not categorical)."""
    return _categories(fp, column)


def all_targets(fp: Fingerprint) -> dict[str, Target]:
    """Every target (calibration and sealed) of ``fp`` keyed by id. Opens the seal: use only
    for comparison and drift work, never for calibration."""
    return {tid: t for tid, (t, _section) in _all_targets(fp).items()}


def _all_targets(fp: Fingerprint) -> dict[str, tuple[Target, str]]:
    out: dict[str, tuple[Target, str]] = {}
    for t in fp.calibration.targets:
        out[t.id] = (t, "calibration")
    for t in fp.open_seal().targets:
        out[t.id] = (t, "sealed")
    return out


def _default_tolerance(metric: str) -> float:
    try:
        from ectype.validation.metrics.base import METRICS

        return float(METRICS.get(metric).default_tolerance)
    except Exception:
        return 0.05


def _positive(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x > 0 else None


def _unit_noise(t: Target, rows: float | None, cap: float) -> float | None:
    """Per-target noise constant ``u`` (95% distance quantile at ``sqrt(1/n1 + 1/n2) = 1``)."""
    p = t.params or {}
    nf = p.get("noise_floor")
    m, n = _positive(p.get("sample_size")), _positive(p.get("n"))
    if nf is not None and m and n:
        try:
            nfv = float(nf)
        except (TypeError, ValueError):
            nfv = math.nan
        if math.isfinite(nfv) and nfv >= 0:
            return nfv / math.sqrt(1.0 / min(m, cap) + 1.0 / min(n, cap))
    tol = _positive(t.tolerance)
    nt = n or rows
    if tol is not None and nt:
        return tol / math.sqrt(2.0 / min(nt, cap))
    return None


def noise_threshold(ta: Target, tb: Target, rows_a: float | None,
                    rows_b: float | None) -> float:
    """``noise95``: 95% distance quantile of a two-sample comparison (see module docstring).

    Falls back to the larger stored tolerance (at least the metric's default tolerance) when
    neither target carries a usable noise floor or tolerance, or a row count is unknown.
    """
    cap = float(_subsample_caps().get(ta.metric, math.inf))
    us = [u for u in (_unit_noise(ta, rows_a, cap), _unit_noise(tb, rows_b, cap))
          if u is not None]
    if us and rows_a and rows_b:
        return sum(us) / len(us) * math.sqrt(1.0 / min(rows_a, cap) + 1.0 / min(rows_b, cap))
    tols = [x for x in (_positive(ta.tolerance), _positive(tb.tolerance)) if x is not None]
    return max([_default_tolerance(ta.metric), *tols])


def resolution_step(metric: str, reference: Any, candidate: Any, *,
                    integer: bool | None = None) -> float:
    """Distance of one step of a lumpy statistic, discounted before testing.

    ``univariate.tail`` stores the 1% / 99% quantiles; on an integer-valued column they move
    in whole units, so a one-unit jump (``1 / scale``) happens between samples of one
    population far more often than a half-normal model allows, and the 10-resample noise
    floor is often exactly 0. With ``integer=None`` one unit is discounted when all four
    stored quantiles are whole numbers; ``integer=True`` discounts it in any case and
    ``integer=False`` never (a caller that decides the step itself, as ``validate`` does for
    whole-number columns: ``validation.validator.tail_step``, ADR-0025 section 3). Every other
    metric: 0.
    """
    if metric != "univariate.tail" or integer is False:
        return 0.0
    try:
        sides = [[float(v[k]) for k in ("q_lo", "q_hi")] for v in (reference, candidate)]
        scale = float(reference.get("scale") or 0.0) or 1.0
    except (TypeError, ValueError, KeyError, AttributeError):
        return 0.0
    if not all(math.isfinite(v) for side in sides for v in side) or scale <= 0:
        return 0.0
    whole = integer or all(v.is_integer() for side in sides for v in side)
    return 1.0 / scale if whole else 0.0


def whole_numbers(fp: Fingerprint, column: str) -> bool | None:
    """Whether a column holds whole numbers only (counts, whole-number amounts, dates), from
    its schema; ``None`` for a column the fingerprint does not have."""
    col = next((c for c in fp.manifest.columns if c.name == column), None)
    if col is None:
        return None
    return bool(col.integer_valued or col.logical_type == LogicalType.DISCRETE
                or (col.logical_type == LogicalType.DATETIME and col.is_date))


#: Association statistics that cannot fall below zero. On two unrelated columns they do not sit
#: at zero but at a level set by the row count, about ``sqrt(levels / rows)``: 0.05 for eight
#: groups in 3,000 rows, 0.003 in a million. Two samples of one population with very different
#: row counts therefore differ by about that much, and the two-sample noise model (which
#: scales a spread measured at equal sizes) does not see it.
NULL_LEVEL_METRICS = ("bivariate.correlation_ratio", "bivariate.cramers_v")


def null_level_step(fp: Fingerprint, target: Target, reference: Any, candidate: Any,
                    rows_ref: float | None, rows_cand: float | None) -> float:
    """Distance expected between two sizes of one population, discounted before testing.

    For the statistics in ``NULL_LEVEL_METRICS``: the expected value at ``rows`` rows is
    ``sqrt(assoc^2 + levels / rows)``, with ``levels`` the groups minus one (the larger of the
    two for Cramér's V) and ``rows`` the rows where both columns are present. ``assoc`` is
    estimated from the side with more rows. The step is the difference of the two expected
    values: close to the whole distance for unrelated columns measured on few rows against
    many, and close to zero when the association is real or the row counts are alike. Every
    other metric, and a pair whose levels the fingerprint does not hold: 0.
    """
    if target.metric not in NULL_LEVEL_METRICS or not rows_ref or not rows_cand:
        return 0.0
    try:
        a, b = float(reference), float(candidate)
    except (TypeError, ValueError):
        return 0.0
    if not (math.isfinite(a) and math.isfinite(b)) or len(target.columns) != 2:
        return 0.0
    cols = {c.name: c for c in fp.manifest.columns}
    if any(c not in cols for c in target.columns):
        return 0.0
    counts = [len(labels) if (labels := _categories(fp, c)) else 0 for c in target.columns]
    if target.metric == "bivariate.cramers_v":
        if min(counts) < 2:
            return 0.0
        levels = float(max(counts) - 1)
    else:
        grouped = [n for n, c in zip(counts, target.columns)
                   if cols[c].logical_type == LogicalType.CATEGORICAL]
        if len(grouped) != 1 or grouped[0] < 2:
            return 0.0
        levels = float(grouped[0] - 1)
    present = 1.0
    for c in target.columns:
        present *= 1.0 - min(max(float(cols[c].null_fraction or 0.0), 0.0), 1.0)
    if present <= 0.0:
        return 0.0
    lvl_ref = min(1.0, levels / (rows_ref * present))
    lvl_cand = min(1.0, levels / (rows_cand * present))
    larger, lvl_larger = (a, lvl_ref) if rows_ref >= rows_cand else (b, lvl_cand)
    assoc2 = max(0.0, larger * larger - lvl_larger)
    return abs(math.sqrt(assoc2 + lvl_ref) - math.sqrt(assoc2 + lvl_cand))


def p_value(distance: float, noise95: float, floor: float) -> float:
    """Approximate p-value of ``distance`` under no drift; 1 at or below the minimum effect."""
    if distance <= floor + 1e-12:
        return 1.0
    if not math.isfinite(distance) or noise95 <= 0:
        return 0.0
    z = Z95 * distance / (KAPPA * noise95)
    return math.erfc(z / math.sqrt(2.0))


def bh_cutoff(p_values: list[float], q: float) -> tuple[int, float]:
    """Benjamini-Hochberg: ``(k, cut)`` with ``k`` rejections and ``p <= cut`` rejected."""
    m = len(p_values)
    if m == 0:
        return 0, q
    k = 0
    for i, p in enumerate(sorted(p_values), start=1):
        if p <= q * i / m:
            k = i
    return k, q * max(k, 1) / m


def decide_targets(pairs: list[tuple[Target, Target]], rows_a: float | None,
                   rows_b: float | None, sensitivity: str | float = "standard", *,
                   tolerance_scale: float = 1.0,
                   extra_steps: dict[str, float] | None = None,
                   integer: dict[str, bool | None] | None = None,
                   ) -> tuple[list[TargetResult], list[dict[str, str]], dict[str, dict[str, float]]]:
    """The drift decision for matched ``(reference, candidate)`` target pairs.

    This is the rule ``compare`` uses: per-target two-sample noise thresholds, approximate
    p-values and a Benjamini-Hochberg cut at the ``sensitivity`` level. Each result's
    ``passed`` is False for a target rejected by the cut. ``tolerance_scale`` widens (> 1) or
    narrows (< 1) the noise model. ``extra_steps`` holds, per target id, a distance discounted
    before testing in addition to ``resolution_step`` (see ``null_level_step``). Targets whose
    distance cannot be computed are returned in
    ``errors``; callers must treat errors as inconclusive, never as "no drift". The third
    value holds per-target ``p_values`` and ``noise_thresholds`` keyed by target id.
    """
    from ectype.fingerprint.targets import compare_values

    q = resolve_sensitivity(sensitivity)
    scale = float(tolerance_scale)
    measured: list[tuple[Target, Target, float, float, float, float]] = []
    errors: list[dict[str, str]] = []
    for ta, tb in pairs:
        try:
            d = float(compare_values(ta, tb))
            if math.isnan(d):
                raise ValueError("distance is NaN")
        except Exception as exc:  # noqa: BLE001 - reported per target
            errors.append({"id": ta.id, "error": f"{type(exc).__name__}: {exc}"})
            continue
        noise = noise_threshold(ta, tb, rows_a, rows_b) * scale
        step = (resolution_step(ta.metric, ta.value, tb.value, integer=(integer or {}).get(ta.id))
                + (extra_steps or {}).get(ta.id, 0.0))
        measured.append((ta, tb, d, noise, step,
                         p_value(max(0.0, d - step), noise, _default_tolerance(ta.metric))))
    _, p_cut = bh_cutoff([m[5] for m in measured], q)
    z_cut = NormalDist().inv_cdf(1.0 - p_cut / 2.0)
    results: list[TargetResult] = []
    for ta, tb, d, noise, step, p in measured:
        decision_tol = step + max(_default_tolerance(ta.metric), KAPPA * noise * z_cut / Z95)
        results.append(TargetResult(ta.id, ta.metric, ta.family or ta.metric, list(ta.columns),
                                    d, decision_tol, bool(p > p_cut), ta.value, tb.value))
    info = {"p_values": {m[0].id: m[5] for m in measured},
            "noise_thresholds": {m[0].id: m[3] for m in measured}}
    return results, errors, info


def _exceedance(r: TargetResult) -> float:
    if r.passed:
        return 0.0
    ratio = r.ratio
    if not math.isfinite(ratio):
        return 10.0   # cap for errors / infinite distances so rankings stay meaningful
    return max(1e-9, ratio - 1.0)


@dataclass
class DriftReport(ReportShell):
    header: dict[str, Any]
    schema: dict[str, Any]
    policy_warnings: list[str]
    targets: list[TargetResult]
    sections: dict[str, str]                       # target id -> section in a/b
    unmatched: dict[str, list[str]]
    errors: list[dict[str, str]] = field(default_factory=list)
    title: str = "Drift report"
    #: per-target p-value and two-sample 95% noise threshold (before the BH cut)
    p_values: dict[str, float] = field(default_factory=dict)
    noise_thresholds: dict[str, float] = field(default_factory=dict)   # noise95
    sensitivity: str = "standard"
    q: float = SENSITIVITY["standard"]

    # -- derived views ---------------------------------------------------------------------
    @property
    def drifted_targets(self) -> list[TargetResult]:
        return [r for r in worst_first(self.targets) if not r.passed]

    @property
    def schema_changed(self) -> bool:
        s = self.schema
        return bool(s["added"] or s["removed"] or s["type_changes"] or s["role_changes"]
                    or s["category_changes"])

    @property
    def drifted(self) -> bool:
        """Schema changed, or some target is drifted under the BH decision at level ``q``."""
        return self.schema_changed or bool(self.drifted_targets)

    @property
    def inconclusive(self) -> bool:
        """True when some matched targets could not be compared (see ``errors``)."""
        return bool(self.errors)

    @property
    def passed(self) -> bool:
        """True only when no drift was found *and* every matched target could be compared
        (mirrors the validation report surface; errors fail closed)."""
        return not self.drifted and not self.inconclusive

    @property
    def decision(self) -> dict[str, Any]:
        n, nd = len(self.targets), len(self.drifted_targets)
        return {"rule": "benjamini-hochberg", "sensitivity": self.sensitivity, "q": self.q,
                "n_tests": n, "n_rejected": nd,
                "p_cut": self.q * max(nd, 1) / n if n else None}

    def column_ranking(self) -> list[dict[str, Any]]:
        cols: dict[str, dict[str, Any]] = {}

        def entry(c: str) -> dict[str, Any]:
            return cols.setdefault(c, {"column": c, "score": 0.0, "n_drifted": 0,
                                       "pair_share": 0.0, "targets": [], "schema": []})

        for r in self.targets:
            if r.passed:
                continue
            ex = _exceedance(r)
            if len(r.columns) == 1:
                e = entry(r.columns[0])
                e["score"] += ex
                e["n_drifted"] += 1
                e["targets"].append(r.id)
            else:
                for c in r.columns:
                    entry(c)["pair_share"] += ex / len(r.columns)
        s = self.schema
        for c in s["added"]:
            entry(c)["schema"].append("added")
        for c in s["removed"]:
            entry(c)["schema"].append("removed")
        for c in s["type_changes"]:
            entry(c)["schema"].append("type")
        for c in s["role_changes"]:
            entry(c)["schema"].append("role")
        for c in s["category_changes"]:
            entry(c)["schema"].append("categories")
        out = [e for e in cols.values() if e["score"] > 0 or e["schema"]]
        return sorted(out, key=lambda e: (-(e["score"] + 10.0 * bool(e["schema"])),
                                          -e["pair_share"], e["column"]))

    def pair_ranking(self) -> list[dict[str, Any]]:
        pairs: dict[tuple[str, ...], dict[str, Any]] = {}
        for r in self.targets:
            if len(r.columns) < 2 or r.passed:
                continue
            key = tuple(r.columns)
            e = pairs.setdefault(key, {"columns": list(key), "score": 0.0, "n_drifted": 0,
                                       "targets": []})
            e["score"] += _exceedance(r)
            e["n_drifted"] += 1
            e["targets"].append(r.id)
        return sorted(pairs.values(), key=lambda e: (-e["score"], e["columns"]))

    @property
    def drifted_columns(self) -> list[str]:
        return [e["column"] for e in self.column_ranking()]

    @property
    def drifted_pairs(self) -> list[tuple[str, ...]]:
        return [tuple(e["columns"]) for e in self.pair_ranking()]

    # -- serialisation -------------------------------------------------------------------
    def to_dict(self, verbose: bool = False) -> dict[str, Any]:
        n = len(self.targets)
        nd = len(self.drifted_targets)
        return json_safe({
            "report": "drift",
            "drifted": self.drifted,
            "passed": self.passed,
            "inconclusive": self.inconclusive,
            "decision": self.decision,
            "header": self.header,
            "schema": self.schema,
            "policy_warnings": list(self.policy_warnings),
            "targets": {"n_matched": n, "n_drifted": nd,
                        "drift_rate": nd / n if n else None,
                        "unmatched": self.unmatched, "errors": self.errors,
                        "results": [dict(r.to_dict(verbose), section=self.sections.get(r.id),
                                         p_value=self.p_values.get(r.id),
                                         noise_threshold=self.noise_thresholds.get(r.id))
                                    for r in worst_first(self.targets)]},
            "localisation": {"columns": self.column_ranking(), "pairs": self.pair_ranking()},
        })

    def summary(self) -> str:
        """A plain-language summary for a reader who has not read the guide. The text is for
        people; scripts should read :meth:`to_dict` (or ``ectype compare --json``)."""
        h = self.header
        n, nd = len(self.targets), len(self.drifted_targets)
        verdict = ("Drift DETECTED" if self.drifted else
                   "Drift INCONCLUSIVE" if self.inconclusive else "No drift found")
        lines = [f"{verdict}  {str(h.get('a_hash', ''))[:12]} -> "
                 f"{str(h.get('b_hash', ''))[:12]}",
                 f"  {nd} of {n} statistics moved beyond sampling noise "
                 f"({rate_words(self.sensitivity, self.q)})"]
        if self.errors:
            lines.append(f"  ! {len(self.errors)} statistic(s) could not be compared, so the "
                         "comparison is inconclusive:")
            for e in self.errors[:5]:
                lines.append(f"    {e['id']}: {e['error']}")
            if len(self.errors) > 5:
                lines.append(f"    ... and {len(self.errors) - 5} more")
        s = self.schema
        for key, label in (("added", "added"), ("removed", "removed")):
            if s[key]:
                lines.append(f"  columns {label}: {', '.join(s[key])}")
        for c, v in s["type_changes"].items():
            lines.append(f"  type of {c} changed: {v['a']} -> {v['b']}")
        for c, v in s["role_changes"].items():
            lines.append(f"  role of {c} changed: {v['a']} -> {v['b']}")
        for c, v in s["category_changes"].items():
            lines.append(f"  categories of {c}: {v['added']} added, {v['removed']} removed")
        for c, v in (s.get("category_near_limit") or {}).items():
            lines.append(f"  rare categories of {c} stored in one fingerprint only, as chance "
                         f"allows (not counted as drift): {sorted(v['added'] + v['removed'])}")
        if s.get("pseudonymised"):
            lines.append("  pseudonymised columns (tokens differ between fingerprints; compared "
                         "by level-frequency profile): " + ", ".join(s["pseudonymised"]))
        for w in self.policy_warnings:
            lines.append(f"  ! {w}")
        cols = self.column_ranking()[:5]
        if cols:
            lines.append("  columns that moved most (score: how far beyond sampling noise, "
                         "summed):")
            for e in cols:
                k = e["n_drifted"]
                schema = f", schema: {', '.join(e['schema'])}" if e["schema"] else ""
                lines.append(f"    {e['column']:<20} score {e['score']:.3g}, {k} "
                             f"statistic{'' if k == 1 else 's'} moved{schema}")
        pairs = self.pair_ranking()[:5]
        if pairs:
            lines.append("  pairs that moved most:")
            for e in pairs:
                k = e["n_drifted"]
                lines.append(f"    {' x '.join(e['columns']):<30} score {e['score']:.3g}, {k} "
                             f"statistic{'' if k == 1 else 's'} moved")
        return "\n".join(lines)

    def _html_body(self) -> tuple[str, str]:
        h = self.header
        parts = ['<section class="card">' + meta_list({
            "reference (a)": f"{h.get('a_dataset')} - {h.get('a_hash')}",
            "candidate (b)": f"{h.get('b_dataset')} - {h.get('b_hash')}",
            "policy (a / b)": f"{h.get('a_policy')} / {h.get('b_policy')}",
            "engine version": h.get("engine_version"),
            "rows (a / b)": f"{h.get('a_rows')} / {h.get('b_rows')}",
            "sensitivity": f"{self.sensitivity} (Benjamini-Hochberg q={self.q:g})",
        }) + "</section>"]
        n, nd = len(self.targets), len(self.drifted_targets)
        if self.drifted:
            parts.append(f'<div class="verdict bad">DRIFT DETECTED: {nd} of {n} matched targets '
                         "drifted beyond sampling noise"
                         + (" and the schema changed" if self.schema_changed else "")
                         + ".</div>")
        elif self.inconclusive:
            parts.append(f'<div class="verdict bad">INCONCLUSIVE: {len(self.errors)} matched '
                         "target(s) could not be compared.</div>")
        else:
            parts.append('<div class="verdict ok">No drift: schema unchanged and every matched '
                         "target within sampling noise.</div>")
        if self.errors:
            parts.append('<section class="card"><h2>Comparison errors</h2>'
                         + html_table(["target", "error"],
                                      [[esc(e["id"]), esc(e["error"])] for e in self.errors])
                         + "</section>")
        for w in self.policy_warnings:
            parts.append(f'<div class="note">{esc(w)}</div>')

        s = self.schema
        srows = ([[pill(False, text_bad="added"), esc(c), ""] for c in s["added"]]
                 + [[pill(False, text_bad="removed"), esc(c), ""] for c in s["removed"]]
                 + [[pill(False, text_bad="type"), esc(c), esc(f"{v['a']} -> {v['b']}")]
                    for c, v in s["type_changes"].items()]
                 + [[pill(False, text_bad="role"), esc(c), esc(f"{v['a']} -> {v['b']}")]
                    for c, v in s["role_changes"].items()]
                 + [[pill(False, text_bad="categories"), esc(c),
                     esc(f"added {v['added']}; removed {v['removed']}")]
                    for c, v in s["category_changes"].items()])
        notes = "".join(f'<div class="note">{esc(x)}</div>' for x in s.get("notes", []))
        for c, v in (s.get("category_near_limit") or {}).items():
            notes += ('<div class="note">' + esc(
                f"{c}: rare categories stored in one fingerprint only, as chance allows (not "
                f"counted as drift): {sorted(v['added'] + v['removed'])}") + "</div>")
        parts.append('<section class="card"><h2>Schema drift</h2>' + notes
                     + html_table(["", "column", "change"], srows,
                                  empty="No schema changes.") + "</section>")

        crow = [[esc(e["column"]), _fmt(e["score"], 3), str(e["n_drifted"]),
                 _fmt(e["pair_share"], 3), esc("/".join(e["schema"]))]
                for e in self.column_ranking()]
        prow = [[esc(" x ".join(e["columns"])), _fmt(e["score"], 3), str(e["n_drifted"])]
                for e in self.pair_ranking()]
        parts.append('<section class="card"><h2>Where the drift is</h2>'
                     '<p class="sub">Score = sum of normalised exceedance (distance / tolerance '
                     "- 1) over drifted targets.</p>"
                     + html_table(["column", "score", "drifted targets", "pair share",
                                   "schema"], crow, numeric={1, 2, 3},
                                  empty="No column-level drift.")
                     + '<h2 style="margin-top:14px">Pairs</h2>'
                     + html_table(["pair", "score", "drifted targets"], prow,
                                  numeric={1, 2}, empty="No pair-level drift.")
                     + "</section>")

        rate = (nd / n) if n else None
        unmatched = (f"{len(self.unmatched['only_a'])} only in a, "
                     f"{len(self.unmatched['only_b'])} only in b")
        parts.append('<section class="card"><h2>Matched targets</h2>'
                     '<p class="sub">Calibration and sealed targets of both fingerprints, '
                     "matched by id. Tolerance is the decision distance: the two-sample noise "
                     "threshold widened for the number of targets tested (Benjamini-Hochberg "
                     f"at q={self.q:g}).</p>"
                     + stats_row({"drifted": f"{nd}/{n}",
                                  "drift rate": "n/a" if rate is None else f"{100 * rate:.1f}%",
                                  "unmatched": unmatched})
                     + html_table(["", "metric", "columns", "distance", "tolerance",
                                   "distance / tol", "note"],
                                  [[pill(r.passed, "stable", "drift"), *row[1:]]
                                   for r, row in zip(worst_first(self.targets),
                                                     target_rows(worst_first(self.targets)))],
                                  numeric={3, 4, 5}, empty="No matched targets.")
                     + "</section>")
        return ("Fingerprint-to-fingerprint comparison; no data involved.", "".join(parts))


def compare(a: Fingerprint, b: Fingerprint, *, seed: int = 0,
            sensitivity: str | float = "standard") -> DriftReport:
    """Compare two fingerprints (``a`` = reference, ``b`` = candidate). See module docstring.

    ``sensitivity`` sets the false-discovery rate of the target-drift decision:
    ``"strict"`` (q=0.20, flags drift most readily), ``"standard"`` (q=0.05) or ``"lenient"``
    (q=0.01), or a number ``0 < q < 1``. ``seed`` is accepted for API symmetry; the
    comparison is deterministic and data-free.
    """
    q = resolve_sensitivity(sensitivity)
    sens_name = sensitivity_label(sensitivity)
    ma, mb = a.manifest, b.manifest
    ca = {c.name: c for c in ma.columns}
    cb = {c.name: c for c in mb.columns}

    # ---- schema ---------------------------------------------------------------------------
    added = [c for c in cb if c not in ca]
    removed = [c for c in ca if c not in cb]
    type_changes: dict[str, dict[str, str]] = {}
    role_changes: dict[str, dict[str, str]] = {}
    category_changes: dict[str, dict[str, list[str]]] = {}
    label_changes: dict[str, tuple[list[str], list[str]]] = {}
    n_labels = 0
    notes: list[str] = []
    # columns whose labels are stand-in tokens in either fingerprint (never comparable)
    pseudonyms = {name for name in ca if name in cb
                  and Role.PSEUDONYM in (ca[name].role, cb[name].role)}
    for name in (c for c in ca if c in cb):
        x, y = ca[name], cb[name]
        if x.logical_type != y.logical_type:
            type_changes[name] = {"a": str(x.logical_type), "b": str(y.logical_type)}
        if x.role != y.role:
            role_changes[name] = {"a": str(x.role), "b": str(y.role)}
        if name in pseudonyms:
            notes.append(f"{name}: pseudonymised (stand-in tokens are assigned independently "
                         "in every fingerprint): category sets not compared; label "
                         "frequencies compared as a sorted level-frequency profile")
            continue
        sa, sb = _categories(a, name), _categories(b, name)
        if sa is None and sb is None:
            continue
        if sa is None or sb is None:
            notes.append(f"{name}: category set available in only one fingerprint")
            continue
        n_labels += len(set(sa) | set(sb))
        plus = sorted(set(sb) - set(sa))
        minus = sorted(set(sa) - set(sb))
        if plus or minus:
            label_changes[name] = (plus, minus)
    # a rare label is stored in one fingerprint and pooled in the other by chance: only a
    # change that sampling around the pooling limit does not explain is a change of the schema
    # (at level q over all the labels compared: each could have been the one that differs)
    category_near_limit: dict[str, dict[str, list[str]]] = {}
    n_a, n_b = _positive(ma.dataset.source_records), _positive(mb.dataset.source_records)
    level = q / max(n_labels, 1)
    for name, (plus, minus) in label_changes.items():
        in_a, in_b = _label_rows(a, name), _label_rows(b, name)
        near_plus = [x for x in plus if x == OTHER or _near_pooling(
            in_b.get(x), n_b, n_a, ma.disclosure_policy.min_category_support, level)]
        near_minus = [x for x in minus if x == OTHER or _near_pooling(
            in_a.get(x), n_a, n_b, mb.disclosure_policy.min_category_support, level)]
        if near_plus or near_minus:
            category_near_limit[name] = {"added": near_plus, "removed": near_minus}
        clear = {"added": [x for x in plus if x not in near_plus],
                 "removed": [x for x in minus if x not in near_minus]}
        if clear["added"] or clear["removed"]:
            category_changes[name] = clear

    # ---- policy -----------------------------------------------------------------------------
    pa = ma.disclosure_policy.model_dump(mode="json")
    pb = mb.disclosure_policy.model_dump(mode="json")
    policy_warnings = []
    diff = sorted(k for k in set(pa) | set(pb) if pa.get(k) != pb.get(k))
    if diff:
        policy_warnings.append(
            f"disclosure policies differ ({pa.get('profile')} vs {pb.get('profile')}; fields: "
            f"{', '.join(diff)}): stored summaries are coarsened differently, so small "
            "distances may reflect policy rather than data")

    # ---- targets ----------------------------------------------------------------------------
    rows_a = _positive(ma.dataset.source_records)
    rows_b = _positive(mb.dataset.source_records)
    ta_all, tb_all = _all_targets(a), _all_targets(b)
    sections: dict[str, str] = {}
    pairs: list[tuple[Target, Target]] = []
    label_level: list[str] = []
    for tid in sorted(set(ta_all) & set(tb_all)):
        (ta, sa_), (tb, sb_) = ta_all[tid], tb_all[tid]
        if pseudonyms & set(ta.columns) and ta.metric == tb.metric:
            if ta.metric == "bivariate.contingency":
                label_level.append(tid)        # cells are keyed by labels: not comparable
                continue
            if ta.metric == "univariate.frequencies":
                from ectype.validation.metrics.univariate import rank_profiles

                try:
                    va, vb = rank_profiles(ta.value, tb.value)
                    ta = ta.model_copy(update={"value": va})
                    tb = tb.model_copy(update={"value": vb})
                except Exception:  # noqa: BLE001 - malformed values fail in decide_targets
                    pass
        sections[tid] = sa_ if sa_ == sb_ else f"{sa_}/{sb_}"
        pairs.append((ta, tb))
    if label_level:
        notes.append(f"{len(label_level)} label-level target(s) on pseudonymised columns not "
                     f"compared (bivariate.contingency): {', '.join(label_level[:5])}"
                     + (" ..." if len(label_level) > 5 else ""))
    steps = {ta.id: null_level_step(a, ta, ta.value, tb.value, rows_a, rows_b)
             for ta, tb in pairs if ta.metric in NULL_LEVEL_METRICS}
    results, errors, info = decide_targets(pairs, rows_a, rows_b, q, extra_steps=steps)
    unmatched = {"only_a": sorted(set(ta_all) - set(tb_all)),
                 "only_b": sorted(set(tb_all) - set(ta_all))}

    header = {
        "a_hash": a.content_hash(), "b_hash": b.content_hash(),
        "a_dataset": ma.dataset.name, "b_dataset": mb.dataset.name,
        "a_rows": ma.dataset.source_records, "b_rows": mb.dataset.source_records,
        "a_policy": ma.disclosure_policy.profile, "b_policy": mb.disclosure_policy.profile,
        "engine_version": __version__, "seed": seed,
    }
    schema = {"added": added, "removed": removed, "type_changes": type_changes,
              "role_changes": role_changes, "category_changes": category_changes,
              "category_near_limit": category_near_limit,
              "notes": notes, "pseudonymised": sorted(pseudonyms)}
    return DriftReport(header=header, schema=schema, policy_warnings=policy_warnings,
                       targets=results, sections=sections, unmatched=unmatched, errors=errors,
                       p_values=info["p_values"],
                       noise_thresholds=info["noise_thresholds"],
                       sensitivity=sens_name, q=q)


__all__ = ["SENSITIVITY", "DriftReport", "all_targets", "bh_cutoff", "compare",
           "decide_targets", "fingerprint_categories",
           "noise_threshold", "p_value",
           "resolution_step", "resolve_sensitivity", "sensitivity_label"]
