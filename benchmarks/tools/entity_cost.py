"""The cost of a change to the entity detector (ADR-0031, reading 127) on the
development set: every entity group the planner accepts or names as a near miss, per table of
``benchmarks/compete/devset/tables.toml``, under ``standard`` and ``strict``, for a comparison
of two engines on one machine (``entity_cost_compare.py``).

The planner is run as the unit tests run it: ``profile_structure`` then ``plan_entities`` on
the table as read (no pseudonymisation, no column held back for another structure), so it
sees every pair the profiler could give it and more. Per table and policy, one record per
accepted attribute (key, attribute, source, tolerance tier, stored ``consistent_keys``,
exception rate), per anchor, and per near miss (key, attribute, reason, rate). First 200,000
rows of each file (``detect_cost.load``); files are read as data only.

    python benchmarks/tools/entity_cost.py OUT.jsonl [--index I] [table-substring ...]

The data root is ``ECTYPE_DEVSET_ROOT`` (on the rented machine ``/data/public-data``).
"""

from __future__ import annotations

import json
import os
import sys
import time
import tomllib
import warnings
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))

from detect_cost import REGISTRY, load  # noqa: E402

import ectype  # noqa: E402
from ectype.fingerprint.disclosure import resolve_policy  # noqa: E402
from ectype.profiling.entity import plan_entities  # noqa: E402
from ectype.profiling.structural import profile_structure  # noqa: E402


def records(rel: str, df: pl.DataFrame, policy: str):
    pol = resolve_policy(policy)
    base = {"table": rel, "policy": policy}
    try:
        cols = profile_structure(df, policy=pol)
        plan = plan_entities(df, cols, pol, seed=0)
    except Exception as exc:  # noqa: BLE001 - an error is a record of its own
        yield {**base, "error": f"{type(exc).__name__}: {str(exc)[:100]}"}
        return
    diag = plan.diagnostics
    for t in diag.get("applied", []):
        for a in t.get("attributes", []):
            yield {**base, "kind": "attribute", "key": t.get("key"),
                   "source": t.get("source"), "attribute": a.get("attribute"),
                   "tolerance": a.get("tolerance"), "consistent_keys": a.get("consistent_keys"),
                   "exception_rate": a.get("exception_rate")}
        anchor = t.get("anchor")
        if anchor:
            yield {**base, "kind": "anchor", "key": t.get("key"),
                   "attribute": anchor.get("attribute"),
                   "consistent_keys": anchor.get("consistent_keys")}
    for r in diag.get("not_selected", []):
        yield {**base, "kind": "near_miss", "key": r.get("key"), "attribute": r.get("attribute"),
               "reason": str(r.get("reason", ""))[:160],
               "exception_rate": r.get("exception_rate")}
    yield {**base, "kind": "done", "groups": len(plan.tables)}


def main() -> None:
    warnings.simplefilter("ignore")
    args = sys.argv[1:]
    out_path = args.pop(0)
    index = None
    if "--index" in args:
        i = args.index("--index")
        index = int(args[i + 1])
        del args[i:i + 2]
    root = os.environ.get("ECTYPE_DEVSET_ROOT", "/data/public-data")
    tables = tomllib.loads(REGISTRY.read_text(encoding="utf-8"))["table"]
    print("engine", ectype.__file__, flush=True)
    with open(out_path, "w", encoding="utf-8") as out:
        for i, t in enumerate(tables):
            rel = t["path"]
            if (index is not None and i != index) or (args and not any(a in rel for a in args)):
                continue
            path = f"{root}/{rel}"
            if not os.path.isfile(path):
                out.write(json.dumps({"table": rel, "skip": "not a file"}) + "\n")
                print("SKIP not a file", rel, flush=True)
                continue
            t0 = time.time()
            try:
                df = load(path, t.get("comment_prefix"))
                floats = [c for c, d in df.schema.items() if d.is_float()]
                if floats:
                    df = df.with_columns(pl.col(floats).fill_nan(None))
            except Exception as exc:  # noqa: BLE001
                out.write(json.dumps({"table": rel, "read_error": type(exc).__name__}) + "\n")
                print("READ ERROR", rel, type(exc).__name__, flush=True)
                continue
            for policy in ("standard", "strict"):
                for rec in records(rel, df, policy):
                    out.write(json.dumps(rec, default=str) + "\n")
                out.flush()
            print(f"{rel} rows={df.height} cols={df.width} {time.time() - t0:.1f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
