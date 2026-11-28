"""The attack suite's exact-match checks on the benchmark samples prepared for Anonymeter.

Runs in the engine environment after ``prepare_samples.py``. For each dataset and each sample
present (``ectype``, ``cart``, ``holdout_ref``) it calls
:func:`ectype.privacy.nn_distance_ratio` with the training split as train and the control half
of the holdout as holdout (the other half is the ``holdout_ref`` sample, so it cannot also be
the holdout), and appends the exact-match fields to ``--out``.

Usage::

    .venv/Scripts/python benchmarks/compete/reference/benchmark_exact.py \\
        --work benchmarks/compete/reference/work \\
        --out benchmarks/compete/reference/results/benchmark_exact.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from ectype.privacy import nn_distance_ratio
from ectype.privacy.report import _level

METHODS = ("ectype", "cart", "holdout_ref")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for d in sorted(p for p in args.work.iterdir() if (p / f"s{args.seed}").is_dir()):
            src = d / f"s{args.seed}"
            train = pl.read_parquet(src / "train.parquet")
            control = pl.read_parquet(src / "control.parquet")
            for m in METHODS:
                path = src / f"{m}.parquet"
                if not path.exists():
                    continue
                syn = pl.read_parquet(path)
                r = nn_distance_ratio(train, control, syn, seed=args.seed, n_permutations=0)
                excess = r.excess_exact_match_rate
                gated = excess if excess > r.exact_match_noise or excess == 0 else None
                rec = {"dataset": d.name, "method": m, "n_train": train.height,
                       "n_holdout": control.height, "n_synthetic": syn.height,
                       "exact_match_rate": r.exact_match_rate,
                       "holdout_exact_match_rate": r.holdout_exact_match_rate,
                       "size_matched_level": _level("excess_exact_match_rate", gated),
                       "train_match_count": r.train_match_count,
                       "holdout_match_count": r.holdout_match_count,
                       "train_match_expected": r.train_match_expected,
                       "exact_match_z": r.exact_match_z,
                       "exact_match_beyond_chance": r.exact_match_beyond_chance,
                       "full_level": _level("exact_match_beyond_chance",
                                            r.exact_match_beyond_chance),
                       "exact_match_detectable_rate": r.exact_match_detectable_rate,
                       "statement": r.exact_match_statement()}
                f.write(json.dumps(rec) + "\n")
                print(d.name, m, rec["train_match_count"], f"{rec['train_match_expected']:.1f}",
                      rec["full_level"], flush=True)


if __name__ == "__main__":
    main()
