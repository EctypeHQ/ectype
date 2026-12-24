"""Protocol 0.4-R1: the summary of the judgment run, from the three results files of
``run.py devset run`` and the audits of ``r1_audit.py``.

    python benchmarks/protocols/r1_summary.py --dir .work/r1 --out-json R1.json --out-md R1.md

Reads ``base.jsonl``, ``auto.jsonl``, ``declared.jsonl`` and ``audit-<arm>.jsonl`` in ``--dir``.
Writes one JSON file with every number and a Markdown page with the tables the protocol asks
for. Development measurements; not for publication.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

KINDS = ("labels", "discrete_values", "quantile_intervals", "clip_bounds", "target_cells",
         "conditional_cells", "conditional_rests", "tree_leaves", "leaf_cells", "leaf_rests")


def load(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["table"]] = rec            # the newest line counts
    return out


def short(table: str) -> str:
    return table.split("/")[-1][:42]


def f3(x: Any) -> str:
    return "-" if x is None else f"{float(x):.3f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args(argv)
    d = Path(args.dir)
    # (a rerun of some tables after a fix found by the run, ``<arm>-rerun.jsonl``, replaces
    # their lines; the record states it)
    runs = {arm: {**load(d / f"{arm}.jsonl"), **load(d / f"{arm}-rerun.jsonl")}
            for arm in ("base", "auto", "declared")}
    audits = {arm: load(d / f"audit-{arm}.jsonl") for arm in ("base", "auto", "declared")}
    base = runs["base"]
    summary: dict[str, Any] = {"arms": {}}
    md: list[str] = ["# Protocol 0.4-R1: judgment run (development measurement)", ""]

    # hashes: tables with no unit in auto must generate the same rows as base
    no_unit = [t for t, r in runs["auto"].items() if r.get("status") == "ok"
               and not r.get("privacy_unit")]
    same = [t for t in no_unit if base.get(t, {}).get("synthetic_sha256")
            == runs["auto"][t].get("synthetic_sha256")]
    differ = sorted(set(no_unit) - set(same))
    summary["unchanged_hash"] = {"tables_without_unit": len(no_unit), "same": len(same),
                                 "differ": differ}

    for arm in ("auto", "declared"):
        rows = runs[arm]
        with_unit = sorted(t for t, r in rows.items() if r.get("status") == "ok"
                           and r.get("privacy_unit") and not r["privacy_unit"].get("counted_as"))
        per: list[dict[str, Any]] = []
        for t in with_unit:
            r, b = rows[t], base.get(t, {})
            ab, an = audits["base"].get(t, {}), audits[arm].get(t, {})
            rec = {
                "table": t, "unit": r["privacy_unit"].get("columns"),
                "source": r["privacy_unit"].get("source"),
                "units": an.get("units"), "median_rows_per_unit": an.get("median_rows_per_unit"),
                "feature_auc_base": b.get("feature_detection_auc"),
                "feature_auc": r.get("feature_detection_auc"),
                "auc_base": b.get("detection_auc"), "auc": r.get("detection_auc"),
                "mia_base": b.get("mia_auc"), "mia": r.get("mia_auc"),
                "risk_base": b.get("privacy_risk"), "risk": r.get("privacy_risk"),
                "fit_s_base": b.get("fit_s"), "fit_s": r.get("fit_s"),
                "bytes_base": b.get("fingerprint_bytes"), "bytes": r.get("fingerprint_bytes"),
                "sealed_base": b.get("sealed"), "sealed": r.get("sealed"),
                "holdout_base": b.get("holdout"), "holdout": r.get("holdout"),
                "structural": r.get("structural"), "calibration": r.get("calibration"),
                "below_base": ab.get("below", {}), "below": an.get("below", {}),
                "checked_base": ab.get("checked", {}), "checked": an.get("checked", {}),
                "not_audited": an.get("not_audited", {}),
                "coarsened": r["privacy_unit"].get("coarsened", {}),
            }
            if rec["feature_auc"] is not None and rec["feature_auc_base"] is not None:
                rec["feature_auc_change"] = max(rec["feature_auc"], 0.5) - max(
                    rec["feature_auc_base"], 0.5)
            if rec["fit_s"] and rec["fit_s_base"]:
                rec["fit_ratio"] = rec["fit_s"] / rec["fit_s_base"]
            if rec["mia"] is not None and rec["mia_base"] is not None:
                rec["mia_change"] = rec["mia"] - rec["mia_base"]
            per.append(rec)
        changes = [p["feature_auc_change"] for p in per if "feature_auc_change" in p]
        fa = [p["feature_auc"] for p in per if p["feature_auc"] is not None]
        fab = [p["feature_auc_base"] for p in per if p["feature_auc_base"] is not None]
        mias = [r.get("mia_auc") for r in rows.values() if r.get("mia_auc") is not None]
        below_b = {k: sum(p["below_base"].get(k, 0) for p in per) for k in KINDS}
        below_n = {k: sum(p["below"].get(k, 0) for p in per) for k in KINDS}
        ratios = [p["fit_ratio"] for p in per if "fit_ratio" in p]
        arm_sum = {
            "tables_with_unit": len(per),
            "median_feature_auc_base": statistics.median(fab) if fab else None,
            "median_feature_auc": statistics.median(fa) if fa else None,
            "median_feature_auc_change": statistics.median(changes) if changes else None,
            "worst_mia_auc_all_tables": max(mias) if mias else None,
            "max_mia_rise_unit_tables": max((p.get("mia_change", 0) for p in per),
                                            default=None),
            "fit_ratio_max": max(ratios) if ratios else None,
            "fit_ratio_median": statistics.median(ratios) if ratios else None,
            "below_base": below_b, "below": below_n,
            "tables": per,
            "not_in_arm": sorted(t for t, r in rows.items() if r.get("status") == "not_in_arm"),
            "failed": sorted(t for t, r in rows.items()
                             if r.get("status") not in ("ok", "not_in_arm")),
        }
        summary["arms"][arm] = arm_sum
        md += [f"## Arm `{arm}`", "",
               f"Tables with a unit: {len(per)}. Median feature-column AUC on them: "
               f"{f3(arm_sum['median_feature_auc_base'])} (base) to "
               f"{f3(arm_sum['median_feature_auc'])}; median change "
               f"{f3(arm_sum['median_feature_auc_change'])}. Worst membership AUC over the "
               f"arm's tables: {f3(arm_sum['worst_mia_auc_all_tables'])}; largest rise on a unit "
               f"table: {f3(arm_sum['max_mia_rise_unit_tables'])}. Fit time on unit tables: "
               f"median {f3(arm_sum['fit_ratio_median'])} times base, largest "
               f"{f3(arm_sum['fit_ratio_max'])}.", "",
               "Stored statistics below the minimum, summed over the tables with a unit "
               "(base audited with the same unit):", "",
               "| kind | base | " + arm + " |", "| --- | --- | --- |"]
        md += [f"| {k} | {below_b[k]} | {below_n[k]} |" for k in KINDS]
        md += ["", "| table | unit (source) | units | median rows/unit | feature AUC base -> arm "
               "| change | MIA base -> arm | fit s base -> arm | below base -> arm |",
               "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for p in per:
            md.append(
                f"| {short(p['table'])} | {', '.join(p['unit'] or [])} ({p['source']}) | "
                f"{p['units']} | {p['median_rows_per_unit']} | {f3(p['feature_auc_base'])} -> "
                f"{f3(p['feature_auc'])} | {f3(p.get('feature_auc_change'))} | "
                f"{f3(p['mia_base'])} -> {f3(p['mia'])} | {p['fit_s_base']} -> {p['fit_s']} | "
                f"{sum(p['below_base'].values())} -> {sum(p['below'].values())} |")
        md.append("")
    u = summary["unchanged_hash"]
    md += ["## Tables without a unit", "",
           f"{u['tables_without_unit']} tables have no unit in `auto`; {u['same']} generate the "
           f"same rows as `base` (SHA-256 of the generated rows). Differ: "
           f"{', '.join(map(short, u['differ'])) or 'none'}.", ""]
    Path(args.out_json).write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    Path(args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
