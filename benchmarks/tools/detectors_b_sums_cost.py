"""Detectors part B (ADR-0031, 0.3.2), place 5: the cost of R3 on a sum's support.

R3 reads ``support >= MIN_SUPPORT`` (30 rows) with ``m - 1`` rows taken away, so a sum needs 39
rows under ``standard`` and 49 under ``strict``. For every development table of the registry
(``benchmarks/compete/devset/tables.toml``, the training rows of the devset protocol) and both
policies, the table is fitted twice in this tree: as it is, and with the sums module's
``count_without`` read as the count itself (R3 off for sums only). One line per table and
policy: the sums applied each way and those lost (or gained) by R3. Every line says the
machine.

    ECTYPE_DEVSET_ROOT=/data/public-data python benchmarks/tools/detectors_b_sums_cost.py \
        OUT.txt [processes]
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


def _applied(fp) -> list[str]:
    m = fp.manifest.model_dump(mode="json")
    diag = (m.get("diagnostics") or {}).get("sums") or {}
    return sorted(f"{r.get('sum')} [{r.get('mode')}]" for r in diag.get("applied", []))


def one(job: tuple[str, str | None, str]) -> dict:
    import warnings
    warnings.simplefilter("ignore")
    from harness.devset import split

    import ectype
    from ectype.profiling import sums

    path, prefix, policy = job
    rec: dict = {"table": path, "policy": policy, "machine": platform.node()}
    t0 = time.time()
    try:
        full = Path(os.environ["ECTYPE_DEVSET_ROOT"]) / path
        if not full.exists():
            return {**rec, "status": "missing"}
        train, _, _ = split(full, comment_prefix=prefix)
        rec["rows"] = train.height
        with_r3 = _applied(ectype.Profiler(policy, seed=0).fit(train))
        original = sums.count_without
        sums.count_without = lambda count, policy=None: int(count)
        try:
            without_r3 = _applied(ectype.Profiler(policy, seed=0).fit(train))
        finally:
            sums.count_without = original
        rec.update(status="ok", with_r3=with_r3, without_r3=without_r3,
                   lost=[s for s in without_r3 if s not in with_r3],
                   gained=[s for s in with_r3 if s not in without_r3])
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
    lost = 0
    with ProcessPoolExecutor(max_workers=processes) as pool, \
            open(out_path, "w", encoding="utf-8") as out:
        for rec in pool.map(one, jobs):
            lost += len(rec.get("lost", []))
            print(json.dumps(rec), file=out, flush=True)
        print(json.dumps({"tables_policies": len(jobs), "sums_lost_by_r3": lost}), file=out)
    print("sums lost by R3:", lost)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
