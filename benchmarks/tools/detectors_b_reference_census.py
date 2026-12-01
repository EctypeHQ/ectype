"""Detectors part B, place 12 (ADR-0031, 0.3.2): the reference columns of the development tables
and the cost of two candidate repairs of their group sizes, measured without building them.

For every development table of the registry (training rows of the devset protocol) and both
policies, the fit of the tree this runs in; for every column whose role is ``reference``
(detected or declared): the number of groups (distinct keys among the filled rows), the
filled rows, how many groups hold fewer than m rows, the marginal's kind and the number of
stored values, and whether those values are an exhaustive list of the sizes (every stored
value is a group size of the source, sizes carried by fewer than m rows aside). Then, on the source's
group sizes (counts only, no value of a table is written):

  (b) a size whose complement among the filled rows is below m stored as the filled rows:
      how many sizes change (and how many rows carry them);
  (c) where the sizes are an exhaustive list, every size of at least m rows stored through
      ``stored_count`` against the filled rows: how many distinct sizes change, how many
      rows carry a changed size, and the largest relative change of a size.

One JSON line per table and policy.

    ECTYPE_DEVSET_ROOT=/data/public-data python benchmarks/tools/detectors_b_reference_census.py \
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


def _columns(fp, train, policy) -> list[dict]:
    import numpy as np
    import polars as pl

    from ectype.fingerprint.disclosure import count_minimum, resolve_policy, stored_count
    pol = resolve_policy(policy)
    m = count_minimum(pol)
    man = fp.manifest.model_dump(mode="json")
    arrays = {ref.split("/")[-1].rsplit("-", 1)[0]: np.asarray(a)
              for ref, a in fp._live_arrays().items()}
    out = []
    for col in man["columns"]:
        if str(col.get("role")) != "reference" or col["name"] not in train.columns:
            continue
        name = col["name"]
        s = train.get_column(name).drop_nulls()
        sizes = s.cast(pl.String).unique_counts().to_numpy().astype(np.int64)
        filled = int(sizes.sum())
        spec = (man["model"].get("marginals") or {}).get(name) or {}
        kind = spec.get("kind") if isinstance(spec, dict) else None
        stored = arrays.get(f"marginal.{name}values")
        stored_vals = sorted(set(np.asarray(stored).ravel().tolist())) if stored is not None else []
        source_vals = sorted(set(sizes.tolist()))
        # an exact list: every stored value is a group size of the source (not a grid or a
        # fitted family); sizes carried by fewer rows than the minimum may be left out
        exhaustive = bool(stored_vals) and set(stored_vals) <= set(float(v) for v in source_vals)
        # (b): a size whose complement among the filled rows is below m -> the filled rows
        b_change = [int(v) for v in source_vals if filled - v < m and v != filled]
        b_rows = int(sum(sizes[sizes == v].sum() for v in b_change))
        # (c): every size of at least m rows through stored_count (exhaustive lists only)
        c_change, c_rows, c_rel = 0, 0, 0.0
        if exhaustive:
            for v in (int(x) for x in stored_vals):
                if v < m:
                    continue
                w = stored_count(int(v), filled, pol)
                if w != v:
                    c_change += 1
                    c_rows += int(sizes[sizes == v].sum())
                    c_rel = max(c_rel, abs(w - v) / v)
        out.append({"column_index": [c["name"] for c in man["columns"]].index(name),
                    "groups": int(sizes.size), "filled": filled,
                    "groups_below_m": int((sizes < m).sum()), "kind": kind,
                    "stored_values": len(stored_vals), "exhaustive": exhaustive,
                    "b_sizes_changed": len(b_change), "b_rows": b_rows,
                    "c_sizes_changed": c_change, "c_rows": c_rows,
                    "c_largest_relative": round(c_rel, 4)})
    return out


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
        fp = ectype.Profiler(policy, seed=0).fit(train)
        rec.update(status="ok", references=_columns(fp, train, policy))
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
