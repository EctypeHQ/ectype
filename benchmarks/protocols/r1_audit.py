"""Protocol 0.4-R1, item 2: the support audit of every kept fingerprint of the judgment run.

For each table and arm, the fingerprint kept by ``run.py devset run --keep-fingerprints DIR``
is audited (``ectype.privacy.audit_support``) against the table's training rows, which are
rebuilt with the harness's own split (same file, same seed). The unit audited:

* ``auto`` and ``declared``: the unit the arm's own fit used (``manifest.diagnostics
  ["privacy_unit"]``);
* ``base``: the unit the ``auto`` arm found on the same table, else the ``declared`` arm's.

Tables without a unit in any arm are listed with no audit. One JSON line per table and arm.

    python benchmarks/protocols/r1_audit.py --arm base --fingerprints .work/r1/fp-base \\
        --auto .work/r1/fp-auto --declared .work/r1/fp-declared --out .work/r1/audit-base.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "compete"))


def unit_of(fp_path: Path) -> tuple[list[str] | None, str | None]:
    import ectype

    if not fp_path.exists():
        return None, None
    rec = ectype.Fingerprint.load(str(fp_path)).manifest.diagnostics.get("privacy_unit")
    if not rec or rec.get("counted_as"):
        return None, None
    return list(rec["columns"]), str(rec["source"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", required=True, choices=["base", "auto", "declared"])
    ap.add_argument("--fingerprints", required=True)
    ap.add_argument("--auto", default=None, help="fingerprints of the auto arm")
    ap.add_argument("--declared", default=None, help="fingerprints of the declared arm")
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import numpy as np
    from harness import devset

    import ectype
    from ectype.privacy import audit_support

    tables = devset.load_registry(devset.REGISTRY)
    root = devset.data_root(args.root)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for t in tables:
            fp_path = devset.fingerprint_file(Path(args.fingerprints), t.id)
            rec: dict[str, Any] = {"table": t.id, "arm": args.arm}
            if not fp_path.exists():
                rec["status"] = "no fingerprint"
                fh.write(json.dumps(rec) + "\n")
                continue
            own, source = unit_of(fp_path)
            unit, how = own, source
            if args.arm == "base" or unit is None:
                for other in (args.auto, args.declared):
                    if unit is None and other:
                        unit, how = unit_of(devset.fingerprint_file(Path(other), t.id))
            rec["unit"], rec["unit_source"], rec["arm_counts_units"] = unit, how, own is not None
            if unit is None:
                rec["status"] = "no unit"
                fh.write(json.dumps(rec) + "\n")
                print(f"{t.id}: no unit", flush=True)
                continue
            train, _, _ = devset.split(root / t.path, devset.SPLIT_SEED, t.comment_prefix)
            fp = ectype.Fingerprint.load(str(fp_path))
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a = audit_support(fp, train, unit)
            sizes = (train.group_by(unit).len()["len"].to_numpy() if unit
                     else np.ones(train.height))
            rec.update(status="ok", audit_s=round(time.perf_counter() - t0, 1),
                       units=a.units, median_rows_per_unit=float(np.median(sizes)),
                       largest_unit_rows=int(sizes.max()), checked=a.checked,
                       below=a.below, n_below=a.n_below, not_audited=a.not_audited,
                       findings=a.findings[:40])
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
            print(f"{t.id}: unit {unit} ({how}), {a.units} units, {a.n_below} below "
                  f"{dict(a.below)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
