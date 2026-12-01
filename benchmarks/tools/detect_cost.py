"""The cost of the detectors' repairs (ADR-0031) on the development set: the schema decisions
per column of every table of ``benchmarks/compete/devset/tables.toml`` under ``standard`` and
``strict``, for a comparison of two engines on one machine (``detect_cost_compare.py``).

Per column: logical type, role, integer_valued, written form (pattern), is_date, decimals,
n_unique, confidence, notes, the identifier's kind and formats (``profiler._identifier_spec``),
a reference's key kind (``reference._spec``), the count of repeated values, and whether
``structural.whole_values`` rewrites the column. First 200,000 rows of each file; files are
read as data only. Self-contained, so that the same file runs on an older engine.

    python benchmarks/tools/detect_cost.py OUT.jsonl [--index I] [table-substring ...]

The data root is ``ECTYPE_DEVSET_ROOT`` (on the rented machine ``/data/public-data``).
``--index I`` runs only the I-th table of the registry (0-based), for one process per table
(``detect_cost.sh``).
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

import ectype
from ectype.fingerprint.disclosure import resolve_policy
from ectype.profiling.structural import profile_structure

ROWS = 200_000
REGISTRY = Path(__file__).resolve().parents[1] / "compete" / "devset" / "tables.toml"


def load(path: str, comment_prefix: str | None) -> pl.DataFrame:
    if path.endswith(".parquet"):
        return pl.read_parquet(path).head(ROWS)
    sep = "\t" if path.lower().endswith((".tsv", ".txt")) else ","
    return pl.scan_csv(path, separator=sep, infer_schema_length=20_000, try_parse_dates=True,
                       ignore_errors=True, truncate_ragged_lines=True, encoding="utf8-lossy",
                       comment_prefix=comment_prefix).head(ROWS).collect()


def records(rel: str, df: pl.DataFrame, policy: str):
    pol = resolve_policy(policy)
    try:
        cols = profile_structure(df, policy=pol)
    except Exception as exc:  # noqa: BLE001 - an error is a record of its own
        yield {"table": rel, "policy": policy, "error": f"{type(exc).__name__}: {str(exc)[:100]}"}
        return
    try:
        from ectype.profiling.structural import whole_values
        w = whole_values(df, cols, pol)
        touched = [c for c in df.columns if w is not df and not w[c].equals(df[c])]
    except ImportError:
        w, touched = df, None
    for c in cols:
        rec = {"table": rel, "policy": policy, "column": c.name,
               "logical_type": c.logical_type.value, "role": c.role.value,
               "integer_valued": c.integer_valued, "pattern": c.pattern,
               "n_unique": c.n_unique, "confidence": c.confidence, "notes": c.notes,
               "is_date": c.is_date, "decimals": c.decimals,
               "whole_values": None if touched is None else c.name in touched}
        s = w[c.name]
        nn = s.drop_nulls()
        rec["excess"] = int(nn.len() - nn.n_unique())
        try:
            if c.role.value == "identifier":
                from ectype.profiler import _identifier_spec
                spec, _ = _identifier_spec(w, c, pol, 0)
                rec["identifier"] = {"kind": spec.kind,
                                     "formats": [f.get("runs") for f in
                                                 spec.params.get("formats", [])]}
            elif c.role.value == "reference":
                from ectype.profiling.reference import _spec
                rec["reference"] = _spec(s, c, 0, pol).kind
        except Exception as exc:  # noqa: BLE001
            rec["spec_error"] = f"{type(exc).__name__}: {str(exc)[:80]}"
        yield rec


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
