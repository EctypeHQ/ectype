"""Anonymeter at matched size over three seeds (runs in ``.venv-anonymeter``).

Reads the folders written by ``prepare_seeds.py`` (``<work>/<dataset>/s<seed>/``) and appends
one JSON line per (dataset, split seed, evaluation seed, method) to ``--out``. Every synthetic
sample is cut, with a seeded draw, to the size of the holdout reference (half the holdout), so
that every row compares like with like; see ``anonymeter_eval.py`` for the three evaluators
and their settings, which are unchanged.

Two kinds of replicate:

* **Ectype and the holdout reference, three independent seeds**: for seed ``s`` in 0, 1, 2 the
  benchmark's split ``s``, the holdout halved with seed ``s``, Ectype generated with seed ``s``
  and the evaluation (singling-out queries, attacked targets, the size-matched draw) seeded
  with ``s``.
* **Baselines, one generation seed, three evaluation seeds**: only seed-0 samples of the
  baselines exist on this machine (``pub_<method>.parquet``). They are evaluated on split 0
  with evaluation seeds 0, 1, 2; evaluation seed ``e`` also halves the holdout with seed ``e``.
  The holdout reference and Ectype's seed-0 sample are evaluated the same way, so the baselines
  have their own like-for-like reference.

Usage::

    .venv-anonymeter/Scripts/python -I benchmarks/compete/reference/anonymeter_seeds.py \\
        --work benchmarks/compete/reference/work/seeds \\
        --out benchmarks/compete/reference/results/anonymeter_seeds.jsonl --datasets adult
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from anonymeter_eval import TARGETS, _draw, evaluate  # noqa: E402


def split_holdout(holdout: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same draw as ``prepare_samples.split_holdout``: (control, holdout reference)."""
    perm = np.random.default_rng(seed + 7919).permutation(len(holdout))
    half = len(holdout) // 2
    return (holdout.iloc[np.sort(perm[:half])].reset_index(drop=True),
            holdout.iloc[np.sort(perm[half:])].reset_index(drop=True))


def plan(work: Path, dataset: str, seeds: list[int]) -> list[tuple[int, int, str]]:
    """(split seed, evaluation seed, method) for one dataset."""
    runs = []
    for s in seeds:                                    # Ectype: independent replicates
        runs += [(s, s, "holdout_ref"), (s, s, "ectype")]
    base = sorted(p.stem for p in (work / dataset / "s0").glob("pub_*.parquet"))
    for e in seeds:                                    # baselines: evaluation seeds on split 0
        if e != 0:
            runs += [(0, e, "holdout_ref"), (0, e, "ectype")]
        runs += [(0, e, m) for m in base]
    return runs


def main() -> None:
    from importlib.metadata import version

    import anonymeter  # noqa: F401
    import polars as pl

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="*", default=list(TARGETS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--n-attacks", type=int, default=1000)
    ap.add_argument("--n-targets", type=int, default=3000)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--methods", nargs="*", default=None,
                    help="only these methods (for example: ectype), default all")
    args = ap.parse_args()
    logging.getLogger("anonymeter").setLevel(logging.WARNING)
    done = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["dataset"], r["split_seed"], r["eval_seed"], r["method"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        for split_seed, eval_seed, method in plan(args.work, name, args.seeds):
            if (name, split_seed, eval_seed, method) in done:
                continue
            if args.methods is not None and method not in args.methods:
                continue
            d = args.work / name / f"s{split_seed}"
            train = pl.read_parquet(d / "train.parquet").to_pandas()
            holdout = pl.read_parquet(d / "holdout.parquet").to_pandas()
            control, ref = split_holdout(holdout, eval_seed)
            if method == "holdout_ref":
                syn = ref
            else:
                syn = pl.read_parquet(d / f"{method}.parquet").to_pandas()
                syn = _draw(syn, len(ref), np.random.default_rng(eval_seed + 1))
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            rec = {"dataset": name, "split_seed": split_seed, "eval_seed": eval_seed,
                   "method": method, "anonymeter_version": version("anonymeter"),
                   "ectype_version": meta.get("ectype_version"),
                   "engine_commit": meta.get("engine_commit"),
                   "engine_tree": meta.get("engine_tree"),
                   "ectype_src_hash": meta.get("ectype_src_hash"),
                   **evaluate(train, control, syn, secret=TARGETS[name],
                              n_attacks=args.n_attacks, n_targets=args.n_targets,
                              seed=eval_seed, n_jobs=args.n_jobs)}
            with args.out.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec) + "\n")
            print(name, split_seed, eval_seed, method,
                  *(f"{k} {rec[k]['risk']:.3f}" for k in ("singling_out", "linkability",
                                                         "inference")), flush=True)


if __name__ == "__main__":
    main()
