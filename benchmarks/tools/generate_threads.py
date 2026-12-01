"""Does generation from one fingerprint depend on the number of threads?

One fingerprint per joint model of ``fit_repeat.py``'s cases (the feature table under each
joint the engine fits without extra packages), the plain table, a panel, a single series, the
relational pair, and one table of 600,000 rows (the feature table, default fit), each fitted
once (``standard``, at the job's threads). Then each fingerprint generates 200,000 rows (the
relational pair: 20,000 root rows) with seed 0 in fresh processes at 1, 3, 8 and 20 threads
(two processes each, one process at a time), and the frames are compared bit for bit (the CSV
text of the whole frame, and of each column to name the ones that differ).

``fit OUT``           fit and save every fingerprint under ``OUT/fps``.
``gen OUT TAG``       generate from each saved fingerprint in this process; ``OUT/gen/TAG.json``.
``compare OUT``       ``OUT/SUMMARY.txt``: per fingerprint, the distinct frames over all tags.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

#: GT_ROWS, GT_ROOT_ROWS, GT_BIG_ROWS and GT_CASES (a comma list) narrow a smoke run
ROWS = int(os.environ.get("GT_ROWS", "200000"))
ROOT_ROWS = int(os.environ.get("GT_ROOT_ROWS", "20000"))
SEED = 0
BIG_ROWS = int(os.environ.get("GT_BIG_ROWS", "600000"))
CASES = tuple(c for c in os.environ.get("GT_CASES", "").split(",") if c) or (
    "features-chain_copula", "features-gaussian_copula", "features-independent",
    "features-gaussian_mixture_copula", "features-vine_copula", "features-forest_copula",
    "features-auto", "plain", "panel-retail", "series", "relational")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def cmd_fit(out: Path) -> None:
    import fit_repeat as fr
    import polars as pl

    import ectype

    d = out / "fps"
    d.mkdir(parents=True, exist_ok=True)
    rec: dict[str, Any] = {"ectype": ectype.__file__, "version": ectype.__version__,
                           "threads": pl.thread_pool_size(), "fits": {}}
    for case in (*CASES, "big"):
        t0 = time.perf_counter()
        try:
            if case == "big":
                fr._helpers()
                from report_table import feature_table

                df = feature_table(BIG_ROWS, 0)
                fp = ectype.Profiler(policy="standard", seed=0).fit(df)
                rows = df.height
            else:
                fp, src = fr.CASES[case]("standard")
                rows = (sum(t.height for t in src.values()) if isinstance(src, dict)
                        else src.height)
            name = f"{case}.dfpr" if case == "relational" else f"{case}.dfp"
            fp.save(d / name)
            joint = None
            try:
                joint = fp.diagnostics.get("joint", {}).get("kind")
            except Exception:  # noqa: BLE001 (relational fingerprints have no such member)
                pass
            rec["fits"][case] = {"file": name, "rows": rows, "fit_s": time.perf_counter() - t0,
                                 "joint": joint}
        except Exception:  # noqa: BLE001 (a case this engine's helpers cannot build)
            rec["fits"][case] = {"error": traceback.format_exc()[-1500:]}
        print(f"[fit] {case}: {rec['fits'][case].get('fit_s', 'error')}", flush=True)
    (out / "fits.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=str))


def cmd_gen(out: Path, tag: str) -> None:
    import polars as pl

    import ectype

    rec: dict[str, Any] = {"tag": tag, "threads": pl.thread_pool_size(),
                           "ectype": ectype.__file__, "frames": {}}
    fits = json.loads((out / "fits.json").read_text())["fits"]
    for case, f in sorted(fits.items()):
        if "file" not in f:
            continue
        path = out / "fps" / f["file"]
        t0 = time.perf_counter()
        if case == "relational":
            from ectype.relational import RelationalGenerator

            frames = RelationalGenerator.from_fingerprint(path).generate(n_root=ROOT_ROWS,
                                                                         seed=SEED)
            whole = _sha(b"".join(frames[k].write_csv().encode() for k in sorted(frames)))
            cols = {f"{k}.{c}": _sha(frames[k].select(c).write_csv().encode())
                    for k in sorted(frames) for c in frames[k].columns}
            n = sum(v.height for v in frames.values())
        else:
            df = ectype.Generator.from_fingerprint(path).generate(ROWS, seed=SEED)
            whole = _sha(df.write_csv().encode())
            cols = {c: _sha(df.select(c).write_csv().encode()) for c in df.columns}
            n = df.height
        rec["frames"][case] = {"whole": whole, "columns": cols, "rows": n,
                               "gen_s": time.perf_counter() - t0}
        print(f"[gen] {tag} {case}: {n} rows, {whole}", flush=True)
    (out / "gen").mkdir(parents=True, exist_ok=True)
    (out / "gen" / f"{tag}.json").write_text(json.dumps(rec, indent=1, sort_keys=True))


def cmd_compare(out: Path) -> None:
    recs = [json.loads(p.read_text()) for p in sorted((out / "gen").glob("*.json"))]
    lines = [f"tags: {', '.join(r['tag'] + ' (' + str(r['threads']) + ' threads)' for r in recs)}"]
    cases = sorted({c for r in recs for c in r["frames"]})
    for case in cases:
        have = [r for r in recs if case in r["frames"]]
        wholes = {r["tag"]: r["frames"][case]["whole"] for r in have}
        distinct = sorted(set(wholes.values()))
        if len(distinct) == 1:
            lines.append(f"{case}: identical in {len(have)} processes ({distinct[0]})")
            continue
        cols = have[0]["frames"][case]["columns"]
        differ = sorted(c for c in cols if len({r["frames"][case]["columns"].get(c)
                                                for r in have}) > 1)
        groups: dict[str, list[str]] = {}
        for t, h in wholes.items():
            groups.setdefault(h, []).append(t)
        lines.append(f"{case}: {len(distinct)} distinct frames; by hash: "
                     + "; ".join(f"{h}: {', '.join(ts)}" for h, ts in sorted(groups.items()))
                     + f"; columns that differ ({len(differ)} of {len(cols)}): "
                     + ", ".join(differ[:20]))
    (out / "SUMMARY.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd, o = sys.argv[1], Path(sys.argv[2])
    if cmd == "fit":
        cmd_fit(o)
    elif cmd == "gen":
        cmd_gen(o, sys.argv[3])
    elif cmd == "compare":
        cmd_compare(o)
    else:
        raise SystemExit(__doc__)
