"""The calibration-effect test's two quantities over fit seeds (0.3.2).

For one data seed of ``tests/statistical/test_calibration_effect.py`` and one fit seed, fit as
the test does (``Profiler(constraints=["start <= end"], seed=<fit seed>, structure="off")``),
calibrate (``seed=<fit seed>``, 60 s budget) and score the fingerprint before and after
calibration on the test's fresh generations; one JSON line per case. The engine is whatever
``ectype`` imports (its file is printed in the line), so the same script measures the tag's
engine (``PYTHONPATH`` set to its ``src``) and the tree's.

    python benchmarks/tools/calib_seeds.py ENGINE_LABEL DATA_SEED FIT_SEED OUT.jsonl
    python benchmarks/tools/calib_seeds.py --cases OUT.txt      # the case list for xargs
    python benchmarks/tools/calib_seeds.py --summary OUT.jsonl  # means and spread per engine
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_SEEDS = (1, 4)
FIT_SEEDS = range(10)


def _test_module():
    path = os.path.join(ROOT, "tests", "statistical", "test_calibration_effect.py")
    spec = importlib.util.spec_from_file_location("calib_effect", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def one(engine: str, data_seed: int, fit_seed: int, out: str) -> None:
    warnings.simplefilter("ignore")
    import ectype
    from ectype.calibration import calibrate
    from ectype.profiler import Profiler

    t = _test_module()
    t0 = time.time()
    df = t.source(data_seed)
    fp = Profiler(constraints=["start <= end"], seed=fit_seed, structure="off").fit(df)
    res = calibrate(fp, seed=fit_seed, time_budget_s=60)
    cal_before, sealed_before = t.score(fp)
    cal_after, sealed_after = t.score(res.fingerprint)
    line = {"engine": engine, "ectype": ectype.__file__, "data_seed": data_seed,
            "fit_seed": fit_seed, "cal_before": cal_before, "cal_after": cal_after,
            "sealed_before": sealed_before, "sealed_after": sealed_after,
            "end_affine": any(a.kind == "marginal_affine" and a.columns == ["end"]
                              for a in res.adjustments),
            "objective_drops": bool(res.objective_after < res.objective_before),
            "seconds": round(time.time() - t0, 1)}
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


def cases(out: str) -> None:
    with open(out, "w", encoding="utf-8") as f:
        for engine in ("tag", "tree"):
            for d in DATA_SEEDS:
                for s in FIT_SEEDS:
                    f.write(f"{engine} {d} {s}\n")


def summary(path: str) -> None:
    import numpy as np

    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    for engine in ("tag", "tree"):
        for d in DATA_SEEDS:
            r = [x for x in rows if x["engine"] == engine and x["data_seed"] == d]
            if not r:
                continue
            b = np.array([x["sealed_before"] for x in r])
            a = np.array([x["sealed_after"] for x in r])
            cb = np.array([x["cal_before"] for x in r])
            ca = np.array([x["cal_after"] for x in r])
            print(f"{engine} data_seed={d} n={len(r)} sealed before {b.mean():.4f} sd {b.std(ddof=1):.4f}"
                  f" after {a.mean():.4f} sd {a.std(ddof=1):.4f} diff {np.mean(a - b):+.4f}"
                  f" sd {np.std(a - b, ddof=1):.4f} after>=before {int(np.sum(a >= b))}/{len(r)};"
                  f" cal fails {cb.mean():.3f} -> {ca.mean():.3f} (drops {int(np.sum(ca < cb))}/{len(r)})")
            for x in sorted(r, key=lambda x: x["fit_seed"]):
                print(f"   seed {x['fit_seed']} sealed {x['sealed_before']:.4f} -> {x['sealed_after']:.4f}"
                      f" cal {x['cal_before']:.3f} -> {x['cal_after']:.3f} affine {x['end_affine']}"
                      f" {x['seconds']} s")


if __name__ == "__main__":
    if sys.argv[1] == "--cases":
        cases(sys.argv[2])
    elif sys.argv[1] == "--summary":
        summary(sys.argv[2])
    else:
        one(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
