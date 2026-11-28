"""Exact copies of training rows over seeds: the suite's full-frame check and the published records.

Runs in the engine environment after ``prepare_seeds.py``. Two outputs:

1. ``--out``: the suite's full-frame exact-match check (``ectype.privacy.nn_distance_ratio``,
   this work tree's version: risk at one-sided p < 0.001, "suggestive" between p < 0.01 and
   p < 0.001) for every sample in the seed folders, against the training split and the *full*
   holdout of the same seed (20% of the table): Ectype for seeds 0, 1, 2 and the baseline
   samples kept for seed 0 (``pub_<method>.parquet``).
2. ``--published-out``: the benchmark's own result records for seeds 0 to 4
   (``<published>/<dataset>/<method>__s<seed>.parquet``, one row of metrics each). The
   synthetic samples of seeds 1 to 4 were not kept, so the full-frame check cannot be run on
   them; the records hold the size-matched rates of the suite version the benchmark ran
   (synthetic rows equal to a row of a training subsample of the holdout's size, averaged over
   20 subsamples, and to a row of the holdout). Multiplied by the number of synthetic rows they
   give two match counts against references of the same size, which a generator that copies
   nothing makes equal in expectation; ``z = (t - h) / sqrt(t + h)`` is the Poisson
   approximation of their difference. ``dcr_syn_exact_share`` (the share of 3,000 synthetic
   rows at distance 0 from the full training split) is copied as recorded.

Usage::

    .venv/Scripts/python benchmarks/compete/reference/cart_exact_seeds.py \\
        --work benchmarks/compete/reference/work/seeds \\
        --published-dir benchmarks/compete/results/remote \\
        --out benchmarks/compete/reference/results/exact_seeds.jsonl \\
        --published-out benchmarks/compete/reference/results/exact_published_records.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import polars as pl

from ectype.privacy import nn_distance_ratio
from ectype.privacy.report import _level

RECORD_METHODS = ("cart", "arf", "sdv-gaussiancopula", "sdv-ctgan", "sdv-tvae", "mostlyai",
                  "synthcity-ddpm", "real-train")


def full_frame(work: Path, out: Path) -> None:
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for d in sorted(p for p in work.iterdir() if p.is_dir()):
            for sd in sorted(d.glob("s*")):
                train = pl.read_parquet(sd / "train.parquet")
                holdout = pl.read_parquet(sd / "holdout.parquet")
                seed = int(sd.name[1:])
                samples = sorted(sd.glob("pub_*.parquet")) + sorted(sd.glob("ectype.parquet"))
                for path in samples:
                    syn = pl.read_parquet(path)
                    r = nn_distance_ratio(train, holdout, syn, seed=seed, n_permutations=0)
                    rec = {"dataset": d.name, "seed": seed, "method": path.stem,
                           "n_train": train.height, "n_holdout": holdout.height,
                           "n_synthetic": syn.height,
                           "train_match_count": r.train_match_count,
                           "holdout_match_count": r.holdout_match_count,
                           "train_match_expected": r.train_match_expected,
                           "train_match_sd": r.train_match_sd,
                           "exact_match_z": r.exact_match_z,
                           "exact_match_beyond_chance": r.exact_match_beyond_chance,
                           "exact_match_suggestive": r.exact_match_suggestive,
                           "level": _level("exact_match_beyond_chance",
                                           r.exact_match_beyond_chance),
                           "exact_match_detectable_rate": r.exact_match_detectable_rate,
                           "statement": r.exact_match_statement()}
                    f.write(json.dumps(rec) + "\n")
                    z = rec["exact_match_z"]
                    print(d.name, seed, path.stem, rec["train_match_count"],
                          f"{rec['train_match_expected']:.1f}",
                          "z=" + ("-" if z is None else f"{z:.2f}"), rec["level"],
                          "suggestive" if rec["exact_match_suggestive"] else "", flush=True)


def published(published_dir: Path, out: Path, seeds: range) -> None:
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for d in sorted(p for p in published_dir.iterdir() if p.is_dir()):
            for m in RECORD_METHODS:
                for s in seeds:
                    path = d / f"{m}__s{s}.parquet"
                    if not path.exists():
                        continue
                    r = pl.read_parquet(path).row(0, named=True)
                    if r.get("status") not in (None, "ok") or r.get("exact_match_rate") is None:
                        continue
                    n = int(r["n_synthetic"])
                    t = float(r["exact_match_rate"]) * n
                    h = float(r["holdout_exact_match_rate"]) * n
                    z = (t - h) / math.sqrt(t + h) if t + h > 0 else 0.0
                    rec = {"dataset": d.name, "method": m, "seed": s, "n_synthetic": n,
                           "n_train": r["n_train"], "n_holdout": r["n_holdout"],
                           "impl": r.get("impl"), "run_id": r.get("run_id"),
                           "train_subsample_matches": t, "holdout_matches": h, "z": z,
                           "dcr_syn_exact_share": r.get("dcr_syn_exact_share"),
                           "privacy_risk_recorded": r.get("privacy_risk")}
                    f.write(json.dumps(rec) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--published-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--published-out", type=Path, required=True)
    args = ap.parse_args()
    published(args.published_dir, args.published_out, range(5))
    full_frame(args.work, args.out)


if __name__ == "__main__":
    main()
