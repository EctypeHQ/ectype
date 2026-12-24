"""Protocol 0.4-R1, read-out (no fit): what the stored model keeps, base against the unit arm,
for every table with a unit, counted from the kept fingerprints.

    python benchmarks/protocols/r1_readout.py --dir .work/r1 --out .work/r1/readout.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "compete"))


def counts(fp: Any) -> dict[str, Any]:
    from ectype.models.base import joint_from_spec

    m = fp.manifest
    out: dict[str, Any] = {"labels": {}, "quantile_levels": 0, "summaries": 0,
                           "discrete_values": 0, "atoms": 0}
    for name, spec in m.model.marginals.items():
        a = spec.arrays
        if spec.kind == "categorical":
            labs = [x for x in fp.arrays.get(a["labels"]).astype(str) if x != "__other__"]
            out["labels"][name] = len(labs)
        elif spec.kind == "empirical":
            out["quantile_levels"] += int(fp.arrays.get(a["levels"]).size)
        elif spec.kind == "mixed":
            if "slab.levels" in a:
                out["quantile_levels"] += int(fp.arrays.get(a["slab.levels"]).size)
            if "atoms" in a:
                out["atoms"] += int(fp.arrays.get(a["atoms"]).size)
        elif spec.kind == "discrete_empirical":
            out["discrete_values"] += int(fp.arrays.get(a["values"]).size)
        elif spec.kind == "summary":
            out["summaries"] += 1
    out["kept_labels"] = sum(out["labels"].values())
    try:
        joint = joint_from_spec(m.model.joint, fp.arrays) if m.model.joint else None
        out["chain_leaves"] = int(joint.n_leaves) if hasattr(joint, "n_leaves") else None
    except Exception:  # noqa: BLE001
        out["chain_leaves"] = None
    sealed = json.loads(fp._sealed_bytes.decode("utf-8") or "{}").get("targets", [])
    allt = [t.model_dump(mode="json") for t in fp.calibration.targets] + sealed
    out["targets"] = len(allt)
    out["contingency_cells"] = sum(len((t.get("value") or {}).get("cells", []))
                                   for t in allt if t["metric"] == "bivariate.contingency")
    out["conditional_tables"] = sum(1 for s in m.model.encodings.values()
                                    if "cpt" in (s.arrays or {}))
    out["entity_groups"] = len(m.model.entities)
    out["computed_columns"] = len(m.model.derived)
    out["sums"] = len(m.model.sums)
    out["calendars"] = len(m.model.calendars)
    out["time_of_day"] = len(m.model.intraday)
    out["coordinate_pairs"] = len(m.model.coordinates or [])
    out["suggested_constraints"] = len(m.constraints.suggested)
    out["bounds_stored"] = sum((c.min_value is not None) + (c.max_value is not None)
                               for c in m.columns)
    out["bytes_arrays"] = int(sum(v.nbytes for v in fp.arrays.as_dict().values()))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    from harness import devset

    import ectype

    d = Path(args.dir)
    res: dict[str, Any] = {}
    for arm in ("auto", "declared"):
        for line in (d / f"{arm}-final.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("status") != "ok" or not r.get("privacy_unit"):
                continue
            t = r["table"]
            base = ectype.Fingerprint.load(str(devset.fingerprint_file(d / "fp-base", t)))
            arm_fp = ectype.Fingerprint.load(str(devset.fingerprint_file(d / f"fp-{arm}", t)))
            b, a = counts(base), counts(arm_fp)
            drops = sorted(((k, b["labels"].get(k, 0), a["labels"].get(k, 0))
                            for k in b["labels"]), key=lambda x: x[2] - x[1])[:4]
            res[f"{arm}:{t}"] = {"unit": arm_fp.manifest.diagnostics["privacy_unit"],
                                 "base": {k: v for k, v in b.items() if k != "labels"},
                                 "arm": {k: v for k, v in a.items() if k != "labels"},
                                 "largest_label_drops": drops}
            print(arm, t.split("/")[-1][:36], json.dumps({k: (b[k], a[k]) for k in b
                                                          if k != "labels"}), drops, flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
