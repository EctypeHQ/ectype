"""Report and compare development-set results files (``run.py devset report|compare``).

Standard library only, so the engine's own test environment can import it. A results file
is JSON lines, one per table run (written by :mod:`harness.devset`); when a table appears
more than once (a retried run), its last line counts.

How ``compare`` judges a change (also printed with every comparison):

* A table **moved** when its classifier AUC changed by more than ``noise`` (default
  :data:`NOISE`) in either direction. Classifier AUC below 0.5 counts as 0.5.
* A table **newly fails** when its base run is ``ok`` and its new run is not.
* Membership AUC **rises** on a table when the new value exceeds the base value by more than
  ``mia_tol`` (default :data:`MIA_TOL`). Values at or below 0.5 (chance) count as 0.5.

Exit code 1 when a table newly fails or membership AUC rises beyond the tolerance on any
table; 2 when the new file lacks tables the base file has (the comparison is incomplete);
0 otherwise. A run with the same engine and the same seeds gives the same numbers, so the
default thresholds are a judgement of what is worth a look, not a measured seed spread; see
the development-set README for how to measure the spread.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

EXIT_PASS, EXIT_FAIL, EXIT_INCOMPLETE = 0, 1, 2
NOISE = 0.02          # classifier AUC difference that counts as a move
MIA_TOL = 0.02        # membership AUC rise that fails the comparison
BAD_AUC = 0.95        # "at 0.95 or worse"
GOOD_AUC = 0.75       # "at 0.75 or better"

Rows = dict[str, dict[str, Any]]


# ------------------------------------------------------------------------------- reading


def load_results(path: str | Path) -> tuple[Rows, int]:
    """``({table id: row}, unreadable line count)``; the last line of a table wins and rows
    keep the order in which each table first appears."""
    rows: Rows = {}
    bad = 0
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"no results file at {p}")
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if not isinstance(row, dict) or not row.get("table"):
            bad += 1
            continue
        rows[str(row["table"])] = row
    return rows, bad


def done_tables(path: str | Path) -> set[str]:
    """Tables that already have a line in ``path`` (any status); empty when it is absent."""
    p = Path(path)
    if not p.exists():
        return set()
    return set(load_results(p)[0])


# ------------------------------------------------------------------------------- values


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def is_ok(row: dict[str, Any] | None) -> bool:
    return row is not None and row.get("status") == "ok"


def auc(row: dict[str, Any] | None) -> float | None:
    """Classifier AUC of an ok row, None otherwise."""
    return _num(row.get("detection_auc")) if row and is_ok(row) else None


def feature_auc(row: dict[str, Any] | None) -> float | None:
    """Classifier AUC on the fingerprint's feature columns only (identifiers left out)."""
    return _num(row.get("feature_detection_auc")) if row and is_ok(row) else None


def mia(row: dict[str, Any] | None) -> float | None:
    return _num(row.get("mia_auc")) if row and is_ok(row) else None


def top_columns(row: dict[str, Any], k: int = 2) -> list[tuple[str, float]]:
    """The ``k`` columns a one-feature classifier separates best, with their AUC."""
    out = []
    for item in row.get("column_aucs") or []:
        if isinstance(item, (list, tuple)) and len(item) == 2 and _num(item[1]) is not None:
            out.append((str(item[0]), float(item[1])))
    out.sort(key=lambda t: -t[1])
    return out[:k]


def counts(row: dict[str, Any], key: str) -> str:
    v = row.get(key)
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return f"{v[0]}/{v[1]}"
    return "-"


def summary(rows: Rows) -> dict[str, Any]:
    """Median classifier AUC (ok tables), tables at 0.95 or worse, at 0.75 or better, and
    failures (tables whose status is not ok)."""
    aucs = [a for a in (auc(r) for r in rows.values()) if a is not None]
    mias = [m for m in (mia(r) for r in rows.values()) if m is not None]
    feats = [a for a in (feature_auc(r) for r in rows.values()) if a is not None]
    return {
        "tables": len(rows),
        "ok": sum(is_ok(r) for r in rows.values()),
        "median_auc": statistics.median(aucs) if aucs else None,
        "n_bad": sum(a >= BAD_AUC for a in aucs),
        "n_good": sum(a <= GOOD_AUC for a in aucs),
        "failures": sum(not is_ok(r) for r in rows.values()),
        "worst_mia": max(mias) if mias else None,
        "median_feature_auc": statistics.median(feats) if feats else None,
    }


def engines(rows: Rows) -> str:
    """``version (source hash)`` of the engine(s) the rows record."""
    seen: dict[str, int] = {}
    for r in rows.values():
        key = f"{r.get('ectype_version') or '?'} ({r.get('ectype_src_hash') or 'no hash'})"
        seen[key] = seen.get(key, 0) + 1
    return ", ".join(f"{k} x{n}" if len(seen) > 1 else k for k, n in seen.items()) or "-"


def _f(v: float | None, fmt: str = "{:.3f}") -> str:
    return "-" if v is None else fmt.format(v)


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def short_name(table: str) -> str:
    """``dataset/file`` from ``theme/dataset/file``."""
    parts = table.replace("\\", "/").split("/")
    return "/".join(parts[-2:])


def _summary_lines(s: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        ("tables", str(s["tables"])),
        ("median classifier AUC", _f(s["median_auc"])),
        (f"tables at {BAD_AUC} or worse", str(s["n_bad"])),
        (f"tables at {GOOD_AUC} or better", str(s["n_good"])),
        ("failures", str(s["failures"])),
        ("worst membership AUC", _f(s["worst_mia"])),
        ("median feature-column AUC", _f(s["median_feature_auc"])),
    ]


# ------------------------------------------------------------------------------- report


def render_report(rows: Rows, *, source: str = "", unreadable: int = 0) -> str:
    """The Markdown page of one results file."""
    s = summary(rows)
    lines = ["# Development set results", ""]
    if source:
        lines.append(f"Results file: `{source}`  ")
    lines.append(f"Engine: {engines(rows)}  ")
    proto = next((r.get("protocol") for r in rows.values() if r.get("protocol")), None)
    if proto:
        lines.append("Protocol: " + ", ".join(f"{k} {v}" for k, v in proto.items()))
    lines += ["", "## Summary", "", "| | |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in _summary_lines(s)]
    if unreadable:
        lines += ["", f"{unreadable} unreadable line(s) in the results file were skipped."]
    lines += ["", "## Per table", "",
              "Classifier AUC: LightGBM real holdout against synthetic rows, mean of 5 folds "
              "(± spread); 0.5 means it cannot tell them apart. Giveaway columns: the two "
              "columns a one-feature classifier separates best, with that classifier's AUC. "
              "Feature AUC: the same classifier on the fingerprint's feature columns only "
              "(identifier columns, which are regenerated, left out). "
              "Sealed and holdout: validation checks passed / run.", "",
              "| table | status | classifier AUC | giveaway 1 | giveaway 2 | feature AUC "
              "| sealed | holdout | membership AUC | fit s |",
              "|---|---|---:|---|---|---:|---:|---:|---:|---:|"]
    for table, r in rows.items():
        a = auc(r)
        sd = _num(r.get("detection_auc_sd"))
        a_txt = _f(a) + (f" ± {sd:.3f}" if a is not None and sd is not None else "")
        top = top_columns(r) if is_ok(r) else []
        give = [f"{_cell(c)} {v:.2f}" for c, v in top] + ["-", "-"]
        status = str(r.get("status") or "?")
        if not is_ok(r) and r.get("stage"):
            status += f" ({r['stage']})"
        lines.append(f"| {_cell(short_name(table))} | {status} | {a_txt} | {give[0]} | "
                     f"{give[1]} | {_f(feature_auc(r))} | {counts(r, 'sealed')} | "
                     f"{counts(r, 'holdout')} | "
                     f"{_f(mia(r))} | {_f(_num(r.get('fit_s')), '{:.1f}')} |")
    failed = [(t, r) for t, r in rows.items() if not is_ok(r)]
    if failed:
        lines += ["", "## Failures", ""]
        for t, r in failed:
            err = " ".join(str(r.get("error") or "").split())[:300]
            lines.append(f"- `{t}`: {r.get('status')}"
                         + (f" at {r['stage']}" if r.get("stage") else "")
                         + (f": {err}" if err else ""))
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------- compare


def _clip(v: float | None) -> float | None:
    return None if v is None else max(v, 0.5)


def compare(base: Rows, new: Rows, *, noise: float = NOISE, mia_tol: float = MIA_TOL,
            base_name: str = "base", new_name: str = "new") -> tuple[str, int]:
    """Per-table differences, the tables that moved, the summary side by side and the
    verdict. Returns ``(text, exit code)``."""
    tables = list(base) + [t for t in new if t not in base]
    out = [f"Development set: {base_name} -> {new_name}",
           f"engine: {engines(base)} -> {engines(new)}",
           f"rule: a table moved when |classifier AUC difference| > {noise:g} (AUC below 0.5 "
           f"counts as 0.5); FAIL when a table ok in the base is not ok in the new file, or "
           f"when membership AUC rises by more than {mia_tol:g} on a table (values at or "
           "below 0.5 count as 0.5); INCOMPLETE when the new file lacks base tables.", ""]
    w = max([len(short_name(t)) for t in tables] + [5])
    out.append(f"{'table':<{w}}  {'AUC base':>8} {'new':>6} {'diff':>7}   "
               f"{'MIA base':>8} {'new':>6} {'diff':>7}   {'sealed base':>11} {'new':>9}   "
               f"{'fit s':>6} {'new':>6}  status")
    better: list[str] = []
    worse: list[str] = []
    newly_failed: list[str] = []
    mia_rose: list[str] = []
    missing: list[str] = []
    for t in tables:
        b, n = base.get(t), new.get(t)
        name = short_name(t)
        if n is None:
            missing.append(t)
        if b is not None and n is not None and is_ok(b) and not is_ok(n):
            newly_failed.append(t)
        ab, an = _clip(auc(b)), _clip(auc(n))
        da = None if ab is None or an is None else an - ab
        if da is not None and abs(da) > noise:
            (worse if da > 0 else better).append(f"{name} {da:+.3f}")
        mb, mn = _clip(mia(b)), _clip(mia(n))
        dm = None if mb is None or mn is None else mn - mb
        if dm is not None and dm > mia_tol:
            mia_rose.append(f"{name} {mb:.3f} -> {mn:.3f}")
        status = (f"{(b or {}).get('status', 'absent')} -> "
                  f"{(n or {}).get('status', 'absent')}")
        out.append(
            f"{name:<{w}}  {_f(auc(b)):>8} {_f(auc(n)):>6} {_f(da, '{:+.3f}'):>7}   "
            f"{_f(mia(b)):>8} {_f(mia(n)):>6} {_f(dm, '{:+.3f}'):>7}   "
            f"{counts(b or {}, 'sealed'):>11} {counts(n or {}, 'sealed'):>9}   "
            f"{_f(_num((b or {}).get('fit_s')), '{:.1f}'):>6} "
            f"{_f(_num((n or {}).get('fit_s')), '{:.1f}'):>6}  {status}")
    out += ["", f"moved beyond {noise:g}: {len(better)} better, {len(worse)} worse"]
    out += [f"  better: {x}" for x in better]
    out += [f"  worse:  {x}" for x in worse]
    sb, sn = summary(base), summary(new)
    out += ["", f"{'summary':<28} {'base':>8} {'new':>8}"]
    for (k, vb), (_, vn) in zip(_summary_lines(sb), _summary_lines(sn), strict=True):
        out.append(f"{k:<28} {vb:>8} {vn:>8}")
    out.append("")
    code = EXIT_PASS
    for t in newly_failed:
        r = new[t]
        out.append(f"FAIL: {t} newly fails: {r.get('status')}"
                   + (f" at {r['stage']}" if r.get("stage") else "")
                   + f": {' '.join(str(r.get('error') or '').split())[:200]}")
    for x in mia_rose:
        out.append(f"FAIL: membership AUC rises beyond {mia_tol:g}: {x}")
    for t in missing:
        out.append(f"INCOMPLETE: {t} has no row in {new_name}")
    if newly_failed or mia_rose:
        code = EXIT_FAIL
    elif missing:
        code = EXIT_INCOMPLETE
    out.append({EXIT_PASS: "RESULT: PASS", EXIT_FAIL: "RESULT: FAIL",
                EXIT_INCOMPLETE: "RESULT: INCOMPLETE"}[code])
    return "\n".join(out) + "\n", code
