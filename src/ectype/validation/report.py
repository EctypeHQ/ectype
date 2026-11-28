"""Report objects shared by validation (``ValidationReport``) and drift (``DriftReport``).

The *report shell* (``ReportShell``) gives every report the same surface: ``to_dict()``,
``to_json(path)``, ``to_html(path)`` (one static, self-contained HTML file with inline CSS, light
and dark via ``prefers-color-scheme``, no external assets) and ``summary()`` (compact console
text).

Validation reports keep three sections strictly separate (calibration, sealed, holdout) and never
compute a merged score: calibration results are optimizer evidence only, sealed results are the
primary evidence of fidelity (design doc section 4.2 / 6.1).
"""

from __future__ import annotations

import html
import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------------------------


def json_safe(obj: Any) -> Any:
    """Recursively convert to JSON-safe values (non-finite floats -> None, numpy -> python)."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item) and getattr(obj, "ndim", 1) == 0:
        obj = obj.item()
    elif hasattr(obj, "tolist") and callable(obj.tolist):
        return json_safe(obj.tolist())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


def _fmt(x: float | None, digits: int = 4) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    return f"{x:.{digits}g}"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100.0 * x:.1f}%"


# ---------------------------------------------------------------------------------------------
# Result records
# ---------------------------------------------------------------------------------------------


@dataclass
class TargetResult:
    """Outcome of comparing one target (or one data-requiring metric) with a candidate."""

    id: str
    metric: str
    family: str
    columns: list[str]
    distance: float
    tolerance: float
    passed: bool
    reference: Any = None
    candidate: Any = None
    error: str | None = None

    @property
    def ratio(self) -> float:
        """distance / tolerance (inf for errors or a zero tolerance with positive distance)."""
        if self.error is not None or not math.isfinite(self.distance):
            return math.inf
        if self.tolerance <= 0:
            return 0.0 if self.distance <= 0 else math.inf
        return self.distance / self.tolerance

    def to_dict(self, verbose: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id, "metric": self.metric, "family": self.family,
            "columns": list(self.columns), "distance": self.distance,
            "tolerance": self.tolerance, "passed": self.passed,
        }
        if self.error is not None:
            d["error"] = self.error
        if verbose:
            d["reference"] = self.reference
            d["candidate"] = self.candidate
        return d


def worst_first(results: list[TargetResult]) -> list[TargetResult]:
    """Failures first, then by distance/tolerance descending, then by id."""
    return sorted(results, key=lambda r: (r.passed, -_finite_key(r.ratio), r.id))


def _finite_key(x: float) -> float:
    return 1e300 if math.isinf(x) or math.isnan(x) else x


@dataclass
class Section:
    """One independent section of a validation report. Never merged with another."""

    name: str                       # "calibration" | "sealed" | "holdout"
    title: str
    evidence: str                   # what the section is evidence of
    results: list[TargetResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.results)

    @property
    def n_passed(self) -> int:
        return sum(r.passed for r in self.results)

    @property
    def n_failed(self) -> int:
        return self.n - self.n_passed

    @property
    def pass_rate(self) -> float | None:
        return self.n_passed / self.n if self.n else None

    @property
    def median_ratio(self) -> float | None:
        r = sorted(_finite_key(x.ratio) for x in self.results)
        if not r:
            return None
        m = len(r) // 2
        return r[m] if len(r) % 2 else 0.5 * (r[m - 1] + r[m])

    def worst(self, k: int | None = None) -> list[TargetResult]:
        w = worst_first(self.results)
        return w if k is None else w[:k]

    def by_family(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for r in self.results:
            f = out.setdefault(r.family or r.metric, {"n": 0, "passed": 0})
            f["n"] += 1
            f["passed"] += int(r.passed)
        for f in out.values():
            f["pass_rate"] = f["passed"] / f["n"]
        return dict(sorted(out.items()))

    def to_dict(self, verbose: bool = False) -> dict[str, Any]:
        return {
            "name": self.name, "title": self.title, "evidence": self.evidence,
            "n": self.n, "n_passed": self.n_passed, "n_failed": self.n_failed,
            "pass_rate": self.pass_rate, "median_distance_ratio": self.median_ratio,
            "by_family": self.by_family(), "notes": list(self.notes),
            "results": [r.to_dict(verbose) for r in self.worst()],
        }


@dataclass
class Check:
    """A structural check (schema, row count, ...)."""

    name: str
    passed: bool
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "message": self.message,
                "details": self.details}


@dataclass
class ConstraintResult:
    id: str
    expression: str
    severity: str
    n_rows: int
    violations: int
    passed: bool
    error: str | None = None

    @property
    def violation_rate(self) -> float:
        return self.violations / self.n_rows if self.n_rows else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = {"id": self.id, "expression": self.expression, "severity": self.severity,
             "n_rows": self.n_rows, "violations": self.violations,
             "violation_rate": self.violation_rate, "passed": self.passed}
        if self.error is not None:
            d["error"] = self.error
        return d


# ---------------------------------------------------------------------------------------------
# HTML rendering (self-contained; shared by every report)
# ---------------------------------------------------------------------------------------------

_CSS = """
:root{--bg:#fbfbfa;--fg:#1d1f23;--muted:#62666d;--card:#ffffff;--line:#e3e4e6;
--ok:#1f7a3f;--ok-bg:#e6f4ea;--bad:#b42318;--bad-bg:#fdecea;--warn:#8a5a00;--warn-bg:#fff4dc;
--accent:#2d5bd7;--bar:#d9dbe0;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root{--bg:#141518;--fg:#e7e8ea;--muted:#9aa0a8;
--card:#1c1e22;--line:#2d3036;--ok:#6fd08f;--ok-bg:#16301f;--bad:#ff8a80;--bad-bg:#3a1a18;
--warn:#f2c45a;--warn-bg:#33290f;--accent:#8fb0ff;--bar:#33363d}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:28px 16px 64px}
h1{font-size:1.5rem;margin:0 0 4px}h2{font-size:1.15rem;margin:0 0 4px}
.sub{color:var(--muted);margin:0 0 16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:16px 18px;margin:16px 0}
.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px 20px;
margin:0}
.meta dt{color:var(--muted);font-size:.8rem;text-transform:uppercase;letter-spacing:.04em}
.meta dd{margin:0;font-family:var(--mono);font-size:.85rem;overflow-wrap:anywhere}
.verdict{font-weight:600;padding:10px 14px;border-radius:8px;margin:16px 0}
.verdict.ok{background:var(--ok-bg);color:var(--ok)}
.verdict.bad{background:var(--bad-bg);color:var(--bad)}
.note{background:var(--warn-bg);color:var(--warn);border-radius:6px;padding:6px 10px;
font-size:.88rem;margin:8px 0}
.stats{display:flex;flex-wrap:wrap;gap:24px;margin:8px 0 12px}
.stat b{display:block;font-size:1.35rem}.stat span{color:var(--muted);font-size:.82rem}
.tw{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.86rem}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:.78rem;text-transform:uppercase}
td.num{text-align:right;font-variant-numeric:tabular-nums;font-family:var(--mono)}
td code{font-family:var(--mono);font-size:.82rem}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:.75rem;font-weight:600}
.pill.ok{background:var(--ok-bg);color:var(--ok)}.pill.bad{background:var(--bad-bg);color:var(--bad)}
.pill.warn{background:var(--warn-bg);color:var(--warn)}
.bar{display:inline-block;width:80px;height:8px;background:var(--bar);border-radius:4px;
vertical-align:middle;margin-left:6px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--accent)}
.bar i.bad{background:var(--bad)}
.gap{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.muted{color:var(--muted)}
footer{color:var(--muted);font-size:.8rem;margin-top:32px}
"""


def esc(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def pill(ok: bool | None, text_ok: str = "pass", text_bad: str = "fail",
         text_none: str = "n/a") -> str:
    if ok is None:
        return f'<span class="pill warn">{esc(text_none)}</span>'
    return (f'<span class="pill ok">{esc(text_ok)}</span>' if ok
            else f'<span class="pill bad">{esc(text_bad)}</span>')


def ratio_bar(ratio: float) -> str:
    """A small bar for distance/tolerance (full width at 2x tolerance)."""
    r = _finite_key(ratio)
    w = max(0.0, min(1.0, r / 2.0)) * 100
    cls = "bad" if r > 1 else ""
    return f'<span class="bar"><i class="{cls}" style="width:{w:.0f}%"></i></span>'


def html_table(headers: list[str], rows: list[list[str]], numeric: set[int] | None = None,
               empty: str = "Nothing to show.") -> str:
    """Rows are pre-escaped HTML cells."""
    if not rows:
        return f'<p class="muted">{esc(empty)}</p>'
    numeric = numeric or set()
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = []
    for row in rows:
        tds = "".join(f'<td class="num">{c}</td>' if i in numeric else f"<td>{c}</td>"
                      for i, c in enumerate(row))
        body.append(f"<tr>{tds}</tr>")
    return (f'<div class="tw"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def meta_list(items: dict[str, Any]) -> str:
    return '<dl class="meta">' + "".join(
        f"<div><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>" for k, v in items.items()) + "</dl>"


def stats_row(items: dict[str, str]) -> str:
    return '<div class="stats">' + "".join(
        f'<div class="stat"><b>{esc(v)}</b><span>{esc(k)}</span></div>'
        for k, v in items.items()) + "</div>"


def render_page(title: str, subtitle: str, body: str) -> str:
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            "<meta name=\"color-scheme\" content=\"light dark\">"
            f"<title>{esc(title)}</title><style>{_CSS}</style></head><body><main>"
            f"<h1>{esc(title)}</h1><p class=\"sub\">{esc(subtitle)}</p>{body}"
            "<footer>Generated by ectype. Static report; no external assets."
            "</footer></main></body></html>\n")


def target_rows(results: list[TargetResult], limit: int = 500) -> list[list[str]]:
    rows = []
    for r in results[:limit]:
        rows.append([
            pill(r.passed),
            f"<code>{esc(r.metric)}</code>",
            esc(", ".join(r.columns)),
            _fmt(r.distance),
            _fmt(r.tolerance),
            _fmt(r.ratio, 3) + ratio_bar(r.ratio),
            esc(r.error or ""),
        ])
    return rows


TARGET_HEADERS = ["", "metric", "columns", "distance", "tolerance", "distance / tol", "note"]


# ---------------------------------------------------------------------------------------------
# Report shell
# ---------------------------------------------------------------------------------------------


class ReportShell(ABC):
    """Common surface of every report."""

    title: str = "Report"

    @abstractmethod
    def to_dict(self, verbose: bool = False) -> dict[str, Any]: ...

    @abstractmethod
    def summary(self) -> str: ...

    @abstractmethod
    def _html_body(self) -> tuple[str, str]:
        """(subtitle, body html)."""

    def to_json(self, path: str | Path, *, verbose: bool = False) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(json_safe(self.to_dict(verbose=verbose)), indent=2,
                                allow_nan=False), encoding="utf-8")
        return p

    def to_html_string(self) -> str:
        subtitle, body = self._html_body()
        return render_page(self.title, subtitle, body)

    def to_html(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_html_string(), encoding="utf-8")
        return p

    def show(self) -> None:
        print(self.summary())

    def __str__(self) -> str:
        return self.summary()


# ---------------------------------------------------------------------------------------------
# Validation report
# ---------------------------------------------------------------------------------------------

CALIBRATION_EVIDENCE = "optimizer evidence only"
SEALED_EVIDENCE = "primary evidence of fidelity"
HOLDOUT_EVIDENCE = "independent row-level evidence (trusted environment)"


@dataclass
class ValidationReport(ReportShell):
    """Validation of a synthetic table against a fingerprint.

    ``passed`` is True only if there are no structural failures, no hard-constraint violations
    and the sealed section passes. With a ``sealed_decision`` (set by ``validate``), the sealed
    section fails when a Benjamini-Hochberg-controlled test over all sealed targets finds a
    failure beyond sampling noise (``sealed_failures``); per-target ``passed`` flags keep their
    own-tolerance meaning. Without one, every sealed target must pass. Calibration failures are
    reported but never fail the report (optimizer evidence only); the holdout section is
    informational. No merged score exists.
    """

    header: dict[str, Any]
    structural: list[Check]
    constraints: list[ConstraintResult]
    calibration: Section
    sealed: Section
    holdout: Section | None = None
    title: str = "Validation report"
    sealed_decision: dict[str, Any] | None = None
    #: readable aliases of constraint ids, for display only (never in the JSON report)
    constraint_aliases: dict[str, str] = field(default_factory=dict)

    # -- verdict -------------------------------------------------------------------------
    @property
    def structural_passed(self) -> bool:
        return all(c.passed for c in self.structural)

    @property
    def hard_violations(self) -> list[ConstraintResult]:
        return [c for c in self.constraints if c.severity == "hard" and not c.passed]

    @property
    def sealed_failures(self) -> list[TargetResult]:
        """Sealed targets that fail the verdict: all failed ones without a decision, else those
        whose failure is beyond sampling noise under the multiplicity control."""
        if self.sealed_decision is None:
            return [r for r in worst_first(self.sealed.results) if not r.passed]
        ids = set(self.sealed_decision.get("failed", []))
        return [r for r in worst_first(self.sealed.results) if r.id in ids]

    @property
    def sealed_passed(self) -> bool:
        return not self.sealed_failures

    @property
    def passed(self) -> bool:
        return self.structural_passed and not self.hard_violations and self.sealed_passed

    @property
    def sections(self) -> dict[str, Section]:
        out = {"calibration": self.calibration, "sealed": self.sealed}
        if self.holdout is not None:
            out["holdout"] = self.holdout
        return out

    def failure_reasons(self) -> list[str]:
        reasons = [f"structural: {c.name}: {c.message}" for c in self.structural if not c.passed]
        reasons += [f"hard constraint {c.id} violated by {c.violations} rows"
                    + (f" ({c.error})" if c.error else "") for c in self.hard_violations]
        bad = self.sealed_failures
        if bad:
            d = self.sealed_decision
            if d is None:
                reasons.append(f"{len(bad)} of {self.sealed.n} sealed targets failed")
            else:
                reasons.append(
                    f"{len(bad)} of {self.sealed.n} sealed targets failed beyond sampling noise "
                    f"(sensitivity {d.get('sensitivity')}, FDR q={d.get('q')}): "
                    + ", ".join(r.id for r in bad[:5]) + (" ..." if len(bad) > 5 else ""))
        return reasons

    @property
    def fidelity_gap(self) -> dict[str, float | None]:
        """Calibration minus sealed: pass rate and median distance/tolerance.

        A large positive pass-rate gap means the generator fits the profile it was calibrated on
        better than properties it never saw (overfitting the profile).
        """
        cp, sp = self.calibration.pass_rate, self.sealed.pass_rate
        cm, sm = self.calibration.median_ratio, self.sealed.median_ratio
        return {
            "pass_rate_gap": None if cp is None or sp is None else cp - sp,
            "median_ratio_gap": None if cm is None or sm is None else sm - cm,
        }

    # -- serialisation -------------------------------------------------------------------
    def to_dict(self, verbose: bool = False) -> dict[str, Any]:
        return json_safe({
            "report": "validation",
            "passed": self.passed,
            "failure_reasons": self.failure_reasons(),
            "header": self.header,
            "structural": [c.to_dict() for c in self.structural],
            "constraints": [c.to_dict() for c in self.constraints],
            "sections": {k: s.to_dict(verbose) for k, s in self.sections.items()},
            "sealed_decision": self.sealed_decision,
            "fidelity_gap": self.fidelity_gap,
            "merged_score": None,   # deliberately never computed (design doc 6.1)
        })

    def summary(self) -> str:
        """A plain-language summary for a reader who has not read the guide.

        Each part says what it checked and whether it counts toward the result. The text is
        for people; scripts should read :meth:`to_dict` (or ``ectype validate --json``)."""
        h = self.header
        lines = [
            f"Validation {'PASSED' if self.passed else 'FAILED'}"
            f"  fingerprint {str(h.get('fingerprint_hash', ''))[:12]}"
            f"  policy={h.get('policy')}  rows={h.get('n_rows')}",
        ]
        n_bad = sum(not c.passed for c in self.structural)
        what = ("columns, types, one row per entity and period, whole numbers, sign, row count"
                if h.get("panel") else "columns, types, identifiers, row count")
        lines.append(f"  structural   {len(self.structural) - n_bad}/{len(self.structural)} "
                     f"checks ok ({what})")
        hard = [c for c in self.constraints if c.severity == "hard"]
        lines.append(f"  constraints  {len(hard) - len(self.hard_violations)}/{len(hard)} hard "
                     "constraints hold on every row")
        role = {"calibration": "used in tuning, so not part of the result",
                "sealed": "never used in tuning: these decide the result",
                "holdout": "real rows the fit never saw (information only)"}
        for s in self.sections.values():
            lines.append(f"  {s.name:<12} {s.n_passed}/{s.n} statistics within tolerance "
                         f"({_pct(s.pass_rate)}); {role[s.name]}")
            if s.name == "sealed" and self.sealed_decision is not None:
                lines.append(f"  {'':<12} {len(self.sealed_failures)} {self._verdict_rule()}")
        gap = self.fidelity_gap["pass_rate_gap"]
        if gap is not None:
            lines.append(f"  calibration minus sealed: {100 * gap:+.1f} points (a large positive gap "
                         "means fitted to the tuning targets, not the data)")
        worst = [(s.name, r) for s in self.sections.values() for r in s.worst(3)
                 if not r.passed]
        if worst:
            lines.append("  furthest outside tolerance:")
            for name, r in worst:
                lines.append(f"    {name:<12} {r.id}  distance {_fmt(r.distance)}, "
                             f"tolerance {_fmt(r.tolerance)}")
        if h.get("pseudonymised_columns"):
            lines.append("  pseudonymised columns (stand-in tokens, compared on their level "
                         "structure): " + ", ".join(h["pseudonymised_columns"]))
        if h.get("reference_columns"):
            lines.append("  reference keys (fresh keys, compared by group size): "
                         + ", ".join(h["reference_columns"]))
        for c in self.structural:
            if c.name == "grid" and c.details.get("duplicate_rows"):
                # information (ADR-0026): what the row-level path did to a panel's grid
                lines.append(f"  note: {c.message}")
        if h.get("panel"):
            lines.append(f"  panel output: {h.get('panel_entities')} entities; the sealed "
                         "section holds the panel targets recorded at fit time")
        for reason in self._summary_reasons()[:5]:
            lines.append(f"  ! {reason}")
        return "\n".join(lines)

    def _verdict_rule(self) -> str:
        """How the sealed verdict is named: by its sensitivity and false-discovery rate, the
        one name this summary uses for ``q``."""
        from ectype.fingerprint.comparison import rate_words

        d = self.sealed_decision or {}
        return f"fail beyond sampling noise ({rate_words(d.get('sensitivity'), d.get('q'))})"

    def _name(self, cid: str) -> str:
        """A constraint as shown to a reader: ``alias (id)`` when it has an alias."""
        alias = self.constraint_aliases.get(cid)
        return f"{alias} ({cid})" if alias and alias != cid else cid

    def _summary_reasons(self) -> list[str]:
        """:meth:`failure_reasons` in the summary's words. (``failure_reasons`` itself is part
        of the JSON report and keeps its wording.)"""
        reasons = [f"structural: {c.name}: {c.message}" for c in self.structural if not c.passed]
        reasons += [f"hard constraint {self._name(c.id)} violated by {c.violations} rows"
                    + (f" ({c.error})" if c.error else "") for c in self.hard_violations]
        bad = self.sealed_failures
        if bad:
            if self.sealed_decision is None:
                reasons.append(f"{len(bad)} of {self.sealed.n} sealed statistics outside "
                               "tolerance")
            else:
                reasons.append(f"{len(bad)} of {self.sealed.n} sealed statistics fail beyond "
                               "sampling noise: " + ", ".join(r.id for r in bad[:5])
                               + (" ..." if len(bad) > 5 else ""))
        return reasons

    def _html_body(self) -> tuple[str, str]:
        h = self.header
        parts = []
        parts.append('<section class="card">' + meta_list({
            "fingerprint hash": h.get("fingerprint_hash"),
            "dataset": h.get("dataset"),
            "disclosure policy": h.get("policy"),
            "engine version": h.get("engine_version"),
            "fingerprint engine": h.get("fingerprint_engine_version"),
            "format version": h.get("fingerprint_version"),
            "synthetic rows": h.get("n_rows"),
            "seed": h.get("seed"),
            **({"pseudonymised columns": ", ".join(h["pseudonymised_columns"])}
               if h.get("pseudonymised_columns") else {}),
        }) + "</section>")
        if self.passed:
            parts.append('<div class="verdict ok">PASSED: structure and hard constraints ok, '
                         + ("no sealed target fails beyond sampling noise."
                            if self.sealed_decision is not None
                            else "every sealed target within tolerance.") + "</div>")
        else:
            items = "".join(f"<li>{esc(r)}</li>" for r in self.failure_reasons())
            parts.append(f'<div class="verdict bad">FAILED<ul>{items}</ul></div>')

        # gap
        g = self.fidelity_gap
        gap_cells = {
            "calibration pass rate": _pct(self.calibration.pass_rate),
            "sealed pass rate": _pct(self.sealed.pass_rate),
            "pass-rate gap (calib - sealed)":
                "n/a" if g["pass_rate_gap"] is None else f"{100 * g['pass_rate_gap']:+.1f} pts",
            "median d/tol gap (sealed - calib)": _fmt(g["median_ratio_gap"], 3),
        }
        parts.append('<section class="card"><h2>Calibration vs sealed fidelity</h2>'
                     '<p class="sub">Only sealed results are evidence of fidelity. A large gap '
                     "means the generator fits the profile it was calibrated on better than "
                     "properties it never saw.</p>" + stats_row(gap_cells) + "</section>")

        # structural + constraints
        srows = [[pill(c.passed), esc(c.name), esc(c.message)] for c in self.structural]
        crows = [[pill(c.passed), f"<code>{esc(self._name(c.id))}</code>", f"<code>{esc(c.expression)}</code>",
                  esc(c.severity), str(c.violations), _pct(c.violation_rate), esc(c.error or "")]
                 for c in self.constraints]
        parts.append('<section class="card"><h2>Structure</h2>'
                     + html_table(["", "check", "result"], srows)
                     + "<h2 style=\"margin-top:14px\">Constraints</h2>"
                     + html_table(["", "id", "expression", "severity", "violations", "rate",
                                   "note"], crows, numeric={4, 5},
                                  empty="No confirmed constraints.")
                     + "</section>")

        for s in self.sections.values():
            parts.append(_section_html(s))
        if self.holdout is None:
            parts.append('<section class="card"><h2>3. Row-level holdout</h2><p class="muted">'
                         "Not run: no holdout data supplied (requires the trusted environment)."
                         "</p></section>")
        subtitle = ("Three separate sections; never merged into a single score. "
                    "Calibration = optimizer evidence only; sealed = evidence of fidelity.")
        return subtitle, "".join(parts)


_SECTION_NUM = {"calibration": "1", "sealed": "2", "holdout": "3"}


def _section_html(s: Section) -> str:
    stats = stats_row({
        "pass rate": _pct(s.pass_rate),
        "passed": f"{s.n_passed}/{s.n}",
        "median distance / tolerance": _fmt(s.median_ratio, 3),
    })
    notes = "".join(f'<div class="note">{esc(n)}</div>' for n in s.notes)
    fam_rows = [[esc(f), f"{v['passed']}/{v['n']}", _pct(v["pass_rate"])]
                for f, v in s.by_family().items()]
    fam = ("<details><summary>By family</summary>"
           + html_table(["family", "passed", "pass rate"], fam_rows, numeric={1, 2})
           + "</details>")
    rows = target_rows(s.worst())
    more = (f'<p class="muted">Showing the 500 worst of {s.n}.</p>' if s.n > 500 else "")
    return (f'<section class="card"><h2>{_SECTION_NUM.get(s.name, "")}. {esc(s.title)}</h2>'
            f'<p class="sub">{esc(s.evidence)}</p>{notes}{stats}{fam}'
            + html_table(TARGET_HEADERS, rows, numeric={3, 4, 5}, empty="No targets.")
            + more + "</section>")


__all__ = [
    "CALIBRATION_EVIDENCE",
    "HOLDOUT_EVIDENCE",
    "SEALED_EVIDENCE",
    "Check",
    "ConstraintResult",
    "ReportShell",
    "Section",
    "TargetResult",
    "ValidationReport",
    "html_table",
    "json_safe",
    "meta_list",
    "pill",
    "render_page",
    "stats_row",
    "target_rows",
    "worst_first",
]
