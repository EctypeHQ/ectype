"""Fit Ectype on one NIST Diverse Communities Data Excerpt and write the deidentified CSV.

Runs in the engine environment. The excerpts are downloaded once, by hand, from the SDNist
release page (see the README of this folder) into an ignored folder and are read here as data
only. The CSV uses ``N`` for "not applicable", also in numeric columns; those values become
nulls for the fit and ``N`` again in the output, so the file passes SDNist's validation.

As in the Collaborative Research Cycle, the whole target table is the training data (SDNist has
no holdout) and the output has as many rows as the target.

Usage::

    .venv/Scripts/python benchmarks/compete/reference/sdnist_fit.py \\
        --data-root <downloads>/diverse_communities_data_excerpts --target ma2019 \\
        --out benchmarks/compete/reference/work/sdnist/ectype_ma2019.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import polars as pl

FOLDERS = {"ma2019": "massachusetts", "tx2019": "texas", "national2019": "national"}
INTEGER = ("AGEP", "NOC", "NPF", "POVPIP", "WGTP", "PWGTP")
FLOAT = ("DENSITY", "PINCP")


def read_target(path: Path) -> pl.DataFrame:
    """The excerpt with ``N`` as null in numeric columns; every other column as text."""
    raw = pl.read_csv(path, infer_schema=False)
    exprs = []
    for c in raw.columns:
        e = pl.col(c)
        if c in INTEGER or c in FLOAT:
            e = (pl.when(e == "N").then(None).otherwise(e)
                 .cast(pl.Float64).cast(pl.Int64 if c in INTEGER else pl.Float64))
        exprs.append(e.alias(c))
    return raw.select(exprs)


def to_csv_frame(syn: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """Generated rows in the excerpt's text form: nulls as ``N``, integers without decimals."""
    exprs = []
    for c in columns:
        e = pl.col(c)
        if c in INTEGER:
            e = e.cast(pl.Float64).round(0).cast(pl.Int64)
        exprs.append(e.cast(pl.Utf8).fill_null("N").alias(c))
    return syn.select(exprs)


def main() -> None:
    import ectype

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--target", choices=sorted(FOLDERS), default="ma2019")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-check", type=Path,
                    help="also fit on a seeded 80% of the target and write the attack suite's "
                         "exact-match check against the other 20% to this JSON file")
    args = ap.parse_args()
    target = read_target(args.data_root / FOLDERS[args.target] / f"{args.target}.csv")
    t0 = time.perf_counter()
    fp = ectype.Profiler(seed=args.seed).fit(target)
    syn = ectype.Generator(fp).generate(target.height, seed=args.seed)
    seconds = time.perf_counter() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    to_csv_frame(syn, target.columns).write_csv(args.out)
    roles = {c.name: str(c.role) for c in fp.manifest.columns}
    meta = {"target": args.target, "rows": target.height, "columns": target.width,
            "seed": args.seed, "ectype_version": ectype.__version__,
            "fit_and_generate_seconds": round(seconds, 1), "roles": roles}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))
    if args.split_check is not None:
        split_check(target, args.seed, args.split_check)


def split_check(target: pl.DataFrame, seed: int, out: Path) -> None:
    """SDNist has no holdout, so it cannot say whether matches are chance: fit on 80% of the
    target and run the suite's full-frame exact-match check against the other 20%."""
    import numpy as np

    import ectype
    from ectype.privacy import nn_distance_ratio

    idx = np.random.default_rng(seed).permutation(target.height)
    n_tr = int(round(0.8 * target.height))
    train, holdout = target[np.sort(idx[:n_tr])], target[np.sort(idx[n_tr:])]
    fp = ectype.Profiler(seed=seed).fit(train)
    syn = ectype.Generator(fp).generate(train.height, seed=seed)
    d = nn_distance_ratio(train, holdout, syn, seed=seed, n_permutations=0)
    rec = {"n_train": train.height, "n_holdout": holdout.height, "n_synthetic": syn.height,
           **{k: v for k, v in d.to_dict().items() if "match" in k or k.startswith("n_")}}
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(rec["exact_match_statement"])


if __name__ == "__main__":
    main()
