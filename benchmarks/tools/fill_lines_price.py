"""(Tracked copy of ``internal/measurements/0.4-panel-fill/lines_fill.py`` for the rented
machine, which gets no ``internal/``; the measurement is unchanged, the paths are this
folder's, a ``--label`` names the run, and the table knows every fixture.)

The price of entity counting after the rule for local lines (ADR-0030 section 8.6, ADR-0029
section 4; ruling of 2026-11-28): F2rb as implemented on fabricated panels, fit seed 1,
``standard``, ``effort="balanced"``, generation seeds 0 to 4, the prototype's measures
(``run_proto.measure``), in two arms of the same code:

* ``lines``: entities counted, with the rule (a leaf keeps its line when the rows its trimmed
  fit keeps come from ``u_min`` entities and no ``u_min - 1`` of them hold more than half);
* ``rows``: the same fit counted in rows (the forced unit replaced by the row primitives,
  as ``.work/scratch/diag_step.py`` did for section 8.6).

The arm before the rule (entities counted, no line in any leaf) is the run labelled ``final``
in ``results-fill.jsonl`` (commit ``78dbd46``; the code of the fill is unchanged since but for
the rule). Per fixture it also writes the leaves of the drawn columns: how many keep a line,
how many lose it by (i) (too few entities behind the kept rows), by (ii) (fewer than
``u_min`` entities hold the majority of them) or to the fallback (a leaf without a density of
its own), from the chain's fit state (``keep_fit_state``: state only, the fit is the same).

    POLARS_MAX_THREADS=3 .venv/Scripts/python internal/measurements/0.4-panel-fill/lines_fill.py \\
        --fixtures retail,retail_tx,two_kind --arms lines,rows \\
        --json internal/measurements/0.4-panel-fill/results-lines.jsonl
    .venv/Scripts/python internal/measurements/0.4-panel-fill/lines_fill.py --table \\
        --json internal/measurements/0.4-panel-fill/results-lines.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RECORD = ROOT / "internal" / "measurements" / "0.4-panel-fill"
sys.path.insert(0, str(ROOT / "benchmarks" / "panels" / "gridfill_proto"))
sys.path.insert(0, str(ROOT / "benchmarks" / "panels"))
sys.path.insert(0, str(ROOT / "tests" / "panels"))

from run_proto import FIXTURES, _clean, measure, source_stats  # noqa: E402

import ectype  # noqa: E402
import ectype.profiler as P  # noqa: E402
from ectype.fingerprint.support import Support  # noqa: E402
from ectype.temporal import fill as F  # noqa: E402

_CAUGHT: list[Any] = []
_FIT = F.FillModel.fit


def _fit_keeping_state(self: Any, *a: Any, **kw: Any) -> Any:
    kw["keep_fit_state"] = True
    out = _FIT(self, *a, **kw)
    _CAUGHT.append(out)
    return out


def leaves(model: Any) -> dict[str, Any]:
    """Leaves of the drawn continuous columns of the fill component's chain, and their lines."""
    from ectype.generation.generator import Generator
    from ectype.models.chain import KIND_CONTINUOUS

    ffp = model.fit_frames["fill"][0]
    joint = Generator(ffp).joint
    state = ffp.fit_state["chain"]
    given = set(joint.info.get("conditioning", []))
    out: dict[str, Any] = {}
    rec = state.get("lines") or []
    for j, name in enumerate(joint.columns):
        rt = joint._runtime[j]
        if name in given or rt.col.kind != KIND_CONTINUOUS:
            continue
        n_leaf = int(sum(int((t[0] < 0).sum()) for t in rt.trees))
        mine = [r for r in rec if r["column"] == name]
        out[str(name)] = {
            "leaves": n_leaf, "candidates": len(mine),
            "kept": sum(1 for r in mine if r["stored"]),
            "lost_units": sum(1 for r in mine if r["why"] == "units"),
            "lost_share": sum(1 for r in mine if r["why"] == "share"),
            "lost_fallback": sum(1 for r in mine if r["kept"] and not r["stored"]),
            "shares_kept": sorted(round(r["top_share"], 3) for r in mine if r["stored"]),
            "units_kept": sorted(int(r["units"]) for r in mine if r["stored"]),
            "lost": sorted((int(r["units"]), round(r["top_share"], 3)) for r in mine
                           if not r["stored"])}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default="retail,retail_tx,two_kind")
    ap.add_argument("--arms", default="lines,rows")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--fit-seed", type=int, default=1)
    ap.add_argument("--effort", default="balanced")
    ap.add_argument("--json", required=True)
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    if a.table:
        return table(Path(a.json))
    print("engine:", ectype.__file__, flush=True)
    F.FillModel.fit = _fit_keeping_state  # type: ignore[method-assign]
    forced = P._forced_units
    path = Path(a.json)
    for arm in a.arms.split(","):
        P._forced_units = ((lambda policy, units, n: Support.rows(policy)) if arm == "rows"
                           else forced)
        for name in a.fixtures.split(","):
            build, t, e, values, attrs = FIXTURES[name]
            df = build(0)
            src = source_stats(name, df)
            opts = {"time_col": t, "entity_col": e, "value_cols": list(values),
                    "model": "fill", **({"attributes": list(attrs)} if attrs else {})}
            _CAUGHT.clear()
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fp = ectype.Profiler(seed=a.fit_seed, effort=a.effort, suggest_temporal=False,
                                     temporal=opts).fit(df)
            fit_s = time.perf_counter() - t0
            lv = leaves(_CAUGHT[-1]) if arm == "lines" else {}
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"fixture": name, "arm": arm, "kind": "leaves", "label": a.label,
                                     "leaves": lv, "fit_seconds": round(fit_s, 2)}) + "\n")
            for s in range(a.seeds):
                got = measure(name, ectype.generate_temporal(fp, seed=s), src)
                with open(path, "a", encoding="utf-8") as fh:
                    for col, g in got.items():
                        fh.write(json.dumps({
                            "fixture": name, "arm": arm, "column": col, "seed": s,
                            "label": a.label,
                            "fit_seed": a.fit_seed, "effort": a.effort,
                            "source": _clean(src[col]), "generated": _clean(g)},
                            default=str) + "\n")
            print(f"{arm:<6}{name:<10} fit {fit_s:6.1f} s  {lv}", flush=True)
    return 0


SHAPE = (("tot_step", "total: step"), ("tot_lag1", "total: lag-1"),
         ("ratio_out", "ratio outside range"))
COLUMN = (("spread", "spread"), ("step", "step"), ("lag1", "lag-1"),
          ("maxmed", "max / entity median"), ("level_ks", "level KS"))
MAIN = {"retail": ["traffic"], "retail_tx": ["traffic", "transactions"],
        "temperature": ["temp"], "tickets": ["tickets"], "branch": ["revenue", "profit"],
        "promo": ["traffic"], "two_kind": ["sales", "staff"]}


def _f(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3f}"


def table(path: Path) -> int:
    def load(p: Path) -> list[dict]:
        with open(p, encoding="utf-8") as fh:
            return [json.loads(x) for x in fh if x.strip()]

    new = [r for r in load(path) if r.get("kind") != "leaves"]
    old = [dict(r, arm="before") for r in load(RECORD / "results-fill.jsonl")
           if r.get("label") == "final" and r["method"] == "F2rb-impl"]
    proto = [dict(r, arm="proto") for r in load(
        ROOT / "benchmarks" / "panels" / "gridfill_proto" / "results-proto.jsonl")
        if "failed" not in r and int(r.get("fit_seed", 1)) == 1 and r["method"] == "F2rb"]
    rows = new + old + proto
    arms = (("proto", "prototype F2rb (rows)"), ("rows", "rows counted"),
            ("before", "entities, no line (before)"), ("lines", "entities, the rule (after)"))
    print("| fixture / column | measure | source | " + " | ".join(n for _, n in arms) + " |")
    print("| --- | --- | --- | " + " | ".join("---" for _ in arms) + " |")
    for fx, names in MAIN.items():
        for col, spec in [("__shape__", SHAPE), *[(c, COLUMN) for c in names]]:
            sel = [r for r in rows if r["fixture"] == fx and r["column"] == col]
            if not sel:
                continue
            src = next(r for r in sel if r["arm"] != "proto")["source"]
            label = fx if col == "__shape__" else f"{fx} `{col}`"
            for key, mname in spec:
                if key == "ratio_out" and fx != "retail_tx":
                    continue
                cells = []
                for arm, _ in arms:
                    v = [float(r["generated"][key]) for r in sel if r["arm"] == arm
                         and isinstance(r["generated"].get(key), (int, float))
                         and np.isfinite(r["generated"][key])]
                    cells.append(_f(float(np.mean(v))) if v else "-")
                sv = src.get(key)
                print(f"| {label} | {mname} | "
                      f"{_f(float(sv)) if isinstance(sv, (int, float)) else '-'} | "
                      + " | ".join(cells) + " |")
                label = ""
    print()
    print("| fixture | column | leaves | line candidates | kept | lost by (i) | lost by (ii) "
          "| lost to the fallback | kept: entities (min / median) | kept: largest u_min - 1 "
          "share (median / max) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in load(path):
        if r.get("kind") != "leaves" or r["arm"] != "lines":
            continue
        for col, c in r["leaves"].items():
            u, s = c["units_kept"], c["shares_kept"]
            print(f"| {r['fixture']} | `{col}` | {c['leaves']} | {c['candidates']} | "
                  f"{c['kept']} | {c['lost_units']} | {c['lost_share']} | "
                  f"{c['lost_fallback']} | "
                  f"{(f'{min(u)} / {int(np.median(u))}') if u else '-'} | "
                  f"{(f'{np.median(s):.2f} / {max(s):.2f}') if s else '-'} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
