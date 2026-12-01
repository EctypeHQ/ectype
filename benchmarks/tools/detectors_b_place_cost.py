"""Detectors part B (ADR-0031, 0.3.2): the cost of places 6 and 7 on the development tables.

For every development table of the registry (``benchmarks/compete/devset/tables.toml``, the
training rows of the devset protocol) and both policies, the decisions the two places touch,
read from the fitted fingerprint of the tree this runs in: the copies applied (place 6) and,
per conditionally encoded column, its parent and ``backed_off_levels`` (place 7). One JSON
line per table and policy; run it at two commits (before and after the places) on one machine
and compare the lines.

    ECTYPE_DEVSET_ROOT=/data/public-data python benchmarks/tools/detectors_b_place_cost.py \
        OUT.jsonl [processes]
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "compete"))


def _rows(fp, name: str) -> dict:
    """The stored rows of ``name``'s conditional table, by parent label, each a list of
    ``[child label, share]`` sorted by the child label (place 10; the stored order of the
    child's codes can differ between two engines, so the rows are compared by label)."""
    import numpy as np
    arrays = {ref.split("/")[-1].rsplit("-", 1)[0]: a for ref, a in fp._live_arrays().items()}
    cpt = arrays.get(f"encoding.{name}.cpt")
    labels = arrays.get(f"encoding.{name}.cpt_parent_labels")
    child = arrays.get(f"encoding.{name}.cpt_child_labels")
    if cpt is None or labels is None or child is None:
        return {}
    clab = [str(c) for c in np.asarray(child).tolist()]
    return {str(lab): sorted([c, float(v)] for c, v in zip(clab, np.asarray(row)))
            for lab, row in zip(np.asarray(labels).tolist(), np.asarray(cpt))}


def _decisions(fp) -> dict:
    m = fp.manifest.model_dump(mode="json")
    copies = ((m.get("diagnostics") or {}).get("copies") or {})
    applied = sorted(f"{r['column']} <- {r['base']} [{r['form']}]"
                     for r in copies.get("applied", []))
    cond, rows = {}, {}
    for name, spec in sorted((m["model"].get("encodings") or {}).items()):
        c = (spec.get("params") or {}).get("conditional") if isinstance(spec, dict) else None
        if c:
            cond[name] = [c.get("parent"), c.get("backed_off_levels")]
            rows[name] = _rows(fp, name)
    return {"copies": applied, "conditional": cond, "cpt_rows": rows}


def one(job: tuple[str, str | None, str]) -> dict:
    import warnings
    warnings.simplefilter("ignore")
    from harness.devset import split

    import ectype

    path, prefix, policy = job
    rec: dict = {"table": path, "policy": policy, "machine": platform.node(),
                 "engine": ectype.__file__}
    t0 = time.time()
    try:
        full = Path(os.environ["ECTYPE_DEVSET_ROOT"]) / path
        if not full.exists():
            return {**rec, "status": "missing"}
        train, _, _ = split(full, comment_prefix=prefix)
        rec["rows"] = train.height
        rec.update(status="ok", **_decisions(ectype.Profiler(policy, seed=0).fit(train)))
    except Exception as exc:                                    # noqa: BLE001
        rec.update(status="error", error=f"{type(exc).__name__}: {exc}"[:300],
                   where=traceback.format_exc().splitlines()[-3:])
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def main(argv: list[str]) -> int:
    from harness.devset import load_registry
    out_path = Path(argv[0])
    processes = int(argv[1]) if len(argv) > 1 else 8
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(t.path, t.comment_prefix, policy) for t in load_registry()
            for policy in ("standard", "strict")]
    with ProcessPoolExecutor(max_workers=processes) as pool, \
            open(out_path, "w", encoding="utf-8") as out:
        for rec in pool.map(one, jobs):
            print(json.dumps(rec), file=out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
