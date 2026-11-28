"""Three-seed Anonymeter tables and the test against the holdout reference (standard library).

Reads ``anonymeter_seeds.jsonl`` and prints Markdown.

The test, per dataset, risk and method (Ectype or a baseline) against the holdout reference:

* each run's risk is anonymeter's residual ``(main - control) / (1 - control)`` *before*
  clipping at 0, with the standard error anonymeter propagates from its Wilson intervals
  (its 95% error bound divided by 1.96);
* per seed, the difference ``d = r_method - r_holdout`` (the two runs of that seed share the
  split, the control half and the evaluation seed) and its standard error
  ``sqrt(se_method^2 + se_holdout^2)``;
* over the three seeds, the mean difference ``D`` and its standard error ``SE``, the larger of
  the within-seed error ``sqrt(sum se^2) / 3`` and the between-seed error ``sd(d) / sqrt(3)``,
  so that both the attack's sampling noise and the spread from split, generation and
  evaluation seeds are covered;
* "above" when ``D / SE > 1.96``, "below" when ``D / SE < -1.96``, otherwise "not
  distinguishable" (two-sided 5% per pair). The count at a Bonferroni level for 27 pairs
  (``|D / SE| > 3.20``) is given as well.

Usage::

    python benchmarks/compete/reference/seeds_tables.py \\
        --results benchmarks/compete/reference/results/anonymeter_seeds.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

RISKS = ("singling_out", "linkability", "inference")
RISK_LABEL = {"singling_out": "singling out", "linkability": "linkability",
              "inference": "inference"}
Z = 1.96
Z_BONF = 3.20          # two-sided 5% / 27


def residual(r: dict) -> tuple[float, float]:
    """(unclipped residual risk, its standard error) of one evaluator result."""
    a, c = r["attack_rate"], r["control_rate"]
    ea, ec = r["attack_rate_err"], r["control_rate_err"]
    if c is None or c >= 1:
        return a, ea / Z
    value = (a - c) / (1 - c)
    err = math.sqrt((ea / (1 - c)) ** 2 + (ec * (a - 1) / (1 - c) ** 2) ** 2)
    return value, err / Z


def classify(diffs: list[tuple[float, float]]) -> tuple[float, float, float, str]:
    """(D, SE, z, class) from per-seed (difference, standard error)."""
    n = len(diffs)
    d = [x for x, _ in diffs]
    mean = sum(d) / n
    se_w = math.sqrt(sum(s * s for _, s in diffs)) / n
    se_b = statistics.stdev(d) / math.sqrt(n) if n > 1 else 0.0
    se = max(se_w, se_b)
    z = mean / se if se > 0 else 0.0
    cls = "above" if z > Z else "below" if z < -Z else "not distinguishable"
    return mean, se, z, cls


def _ci(r: dict) -> str:
    return f"[{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]"


def _summary(rs: list[dict]) -> str:
    vals = [r["risk"] for r in rs]
    return f"{sum(vals) / len(vals):.3f} ({min(vals):.3f}–{max(vals):.3f})"


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def track_a(rows: list[dict]) -> tuple[str, list[dict]]:
    """Ectype against the holdout reference, independent seeds (split = evaluation seed)."""
    by = {(r["dataset"], r["split_seed"], r["method"]): r for r in rows
          if r["split_seed"] == r["eval_seed"] and r["method"] in ("ectype", "holdout_ref")}
    datasets = sorted({k[0] for k in by})
    out = ["| Dataset | Risk | Ectype: mean (min–max) | Ectype per seed | Holdout: mean (min–max) "
           "| Holdout per seed | D | z | Class |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    calls = []
    for ds in datasets:
        seeds = sorted(s for (d, s, m) in by if d == ds and m == "ectype"
                       and (d, s, "holdout_ref") in by)
        if len(seeds) < 2:
            continue
        for k in RISKS:
            e = [by[(ds, s, "ectype")][k] for s in seeds]
            h = [by[(ds, s, "holdout_ref")][k] for s in seeds]
            diffs = []
            for re_, rh in zip(e, h, strict=True):
                (ve, se_e), (vh, se_h) = residual(re_), residual(rh)
                diffs.append((ve - vh, math.hypot(se_e, se_h)))
            mean, se, z, cls = classify(diffs)
            calls.append({"dataset": ds, "risk": k, "method": "ectype", "D": mean, "SE": se,
                          "z": z, "class": cls, "seeds": seeds})
            out.append(f"| {ds} | {RISK_LABEL[k]} | {_summary(e)} | "
                       f"{' '.join(_ci(r) for r in e)} | {_summary(h)} | "
                       f"{' '.join(_ci(r) for r in h)} | {mean:+.3f} | {z:+.2f} | {cls} |")
    return "\n".join(out), calls


def track_b(rows: list[dict]) -> tuple[str, list[dict]]:
    """Seed-0 samples, three evaluation seeds, against the holdout reference on split 0."""
    sub = [r for r in rows if r["split_seed"] == 0]
    by = {(r["dataset"], r["eval_seed"], r["method"]): r for r in sub}
    methods = sorted({r["method"] for r in sub if r["method"] != "holdout_ref"})
    datasets = sorted({r["dataset"] for r in sub})
    out = ["| Dataset | Sample (seed 0) | Risk | Mean (min–max) | Per evaluation seed | "
           "Holdout: mean (min–max) | D | z | Class |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    calls = []
    for ds in datasets:
        for m in methods:
            seeds = sorted(e for (d, e, mm) in by if d == ds and mm == m
                           and (d, e, "holdout_ref") in by)
            if len(seeds) < 2:
                continue
            for k in RISKS:
                x = [by[(ds, e, m)][k] for e in seeds]
                h = [by[(ds, e, "holdout_ref")][k] for e in seeds]
                diffs = []
                for rx, rh in zip(x, h, strict=True):
                    (vx, sx), (vh, sh) = residual(rx), residual(rh)
                    diffs.append((vx - vh, math.hypot(sx, sh)))
                mean, se, z, cls = classify(diffs)
                label = m.removeprefix("pub_") + (" (published sample)" if m.startswith("pub_")
                                                  else " (this engine)")
                calls.append({"dataset": ds, "risk": k, "method": m, "D": mean, "SE": se,
                              "z": z, "class": cls, "seeds": seeds})
                out.append(f"| {ds} | {label} | {RISK_LABEL[k]} | {_summary(x)} | "
                           f"{' '.join(_ci(r) for r in x)} | {_summary(h)} | {mean:+.3f} | "
                           f"{z:+.2f} | {cls} |")
    return "\n".join(out), calls


def counts(calls: list[dict]) -> str:
    out = []
    for m in sorted({c["method"] for c in calls}):
        cs = [c for c in calls if c["method"] == m]
        n = {k: sum(c["class"] == k for c in cs) for k in ("below", "not distinguishable",
                                                          "above")}
        bonf_above = sum(c["z"] > Z_BONF for c in cs)
        bonf_below = sum(c["z"] < -Z_BONF for c in cs)
        out.append(f"- {m}: {len(cs)} pairs; below {n['below']}, not distinguishable "
                   f"{n['not distinguishable']}, above {n['above']} (at the Bonferroni level: "
                   f"below {bonf_below}, above {bonf_above})")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, required=True, nargs="+",
                    help="one or more result files; a run in a later file replaces the same "
                         "(dataset, split seed, evaluation seed, method) of an earlier one")
    ap.add_argument("--calls", type=Path, help="write the per-pair test results (JSON lines)")
    args = ap.parse_args()
    merged: dict[tuple, dict] = {}
    for path in args.results:
        for r in load(path):
            merged[(r["dataset"], r["split_seed"], r["eval_seed"], r["method"])] = r
    rows = list(merged.values())
    ta, ca = track_a(rows)
    tb, cb = track_b(rows)
    print("## Ectype, three independent seeds\n")
    print(ta)
    print()
    print(counts(ca))
    print("\n## Seed-0 samples, three evaluation seeds\n")
    print(tb)
    print()
    print(counts(cb))
    if args.calls:
        with args.calls.open("w", encoding="utf-8", newline="\n") as f:
            for c in ca:
                f.write(json.dumps({"track": "independent seeds", **c}) + "\n")
            for c in cb:
                f.write(json.dumps({"track": "seed-0 samples", **c}) + "\n")


if __name__ == "__main__":
    main()
