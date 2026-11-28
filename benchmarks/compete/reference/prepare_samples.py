"""Write the frames the outside privacy measures read: train, control, reference rows, samples.

Runs in the engine environment (the repository's ``.venv``). For each dataset it reads the
benchmark's cached split (``<splits>/<dataset>/s<seed>/train.parquet`` and ``holdout.parquet``)
and writes to ``<work>/<dataset>/s<seed>/``:

* ``train.parquet``: the training rows (covertype capped at ``--cap-train`` rows, default
  60,000, with a seeded draw);
* ``control.parquet``: one half of the holdout, drawn with a seeded permutation. These rows were
  never seen by any fit and serve as the control set of every evaluation;
* ``holdout_ref.parquet``: the other half of the holdout, used as the "synthetic" rows of the
  ideal reference (real rows from the same population that no fit has seen);
* ``ectype.parquet``: Ectype fitted on ``train.parquet`` with the engine defaults
  (``Profiler(seed=seed)``), generating as many rows as the training split;
* ``cart.parquet``: the published benchmark's sequential-tree (CART) sample for the same split,
  copied when ``--synth-dir`` holds it (``<synth-dir>/<dataset>/cart__s<seed>.parquet``) and the
  sample was drawn from a training split of the same size.

The holdout is halved because the reference "holdout as synthetic" needs real unseen rows
that are not also the control set. Every method is scored against the same control half.

Usage (paths are arguments, or the environment variables ``ECTYPE_SPLITS_DIR`` and
``ECTYPE_SYNTH_DIR``)::

    .venv/Scripts/python benchmarks/compete/reference/prepare_samples.py \\
        --splits-dir <benchmark work>/splits --synth-dir <benchmark work>/synth/local \\
        --work benchmarks/compete/reference/work
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl

PUBLIC = ("adult", "bank_marketing", "beijing_pm25", "california_housing", "covertype",
          "credit_default", "magic_gamma", "online_news", "shoppers")
CAPS = {"covertype": 60_000}


def _draw(df: pl.DataFrame, n: int, seed: int) -> pl.DataFrame:
    if df.height <= n:
        return df
    idx = np.sort(np.random.default_rng(seed).choice(df.height, n, replace=False))
    return df[idx]


def split_holdout(holdout: pl.DataFrame, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(control, holdout reference): a seeded half/half split of the holdout rows."""
    perm = np.random.default_rng(seed + 7919).permutation(holdout.height)
    half = holdout.height // 2
    return holdout[np.sort(perm[:half])], holdout[np.sort(perm[half:])]


def align(syn: pl.DataFrame, like: pl.DataFrame) -> pl.DataFrame:
    """Columns of ``like`` in its order and, where the cast succeeds, with its dtypes."""
    out = []
    for c in like.columns:
        s = syn[c]
        if s.dtype != like.schema[c]:
            try:
                s = s.cast(like.schema[c])
            except Exception:  # noqa: BLE001 - keep the generated dtype when a cast fails
                pass
        out.append(s)
    return pl.DataFrame(out)


def prepare(dataset: str, splits: Path, work: Path, seed: int, synth_dir: Path | None,
            cap_train: int, skip_ectype: bool) -> dict[str, object]:
    src = splits / dataset / f"s{seed}"
    train = pl.read_parquet(src / "train.parquet")
    holdout = pl.read_parquet(src / "holdout.parquet")
    n_train_split = train.height
    cap = CAPS.get(dataset)
    if cap is not None:
        cap = min(cap, cap_train)
        train = _draw(train, cap, seed)
    control, ref = split_holdout(holdout, seed)
    out = work / dataset / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    train.write_parquet(out / "train.parquet")
    control.write_parquet(out / "control.parquet")
    ref.write_parquet(out / "holdout_ref.parquet")
    meta: dict[str, object] = {"dataset": dataset, "seed": seed, "n_train": train.height,
                               "n_train_split": n_train_split, "n_control": control.height,
                               "n_holdout_ref": ref.height, "columns": train.columns}
    if not skip_ectype and not (out / "ectype.parquet").exists():
        import ectype

        t0 = time.perf_counter()
        fp = ectype.Profiler(seed=seed).fit(train)
        syn = ectype.Generator(fp).generate(train.height, seed=seed)
        align(syn, train).write_parquet(out / "ectype.parquet")
        meta["ectype_seconds"] = round(time.perf_counter() - t0, 1)
        meta["ectype_version"] = ectype.__version__
    if synth_dir is not None:
        cart = synth_dir / dataset / f"cart__s{seed}.parquet"
        if cart.exists() and train.height == n_train_split:
            info = synth_dir / dataset / f"cart__s{seed}.json"
            n_syn = json.loads(info.read_text())["n_synthetic"] if info.exists() else None
            if n_syn == n_train_split:
                shutil.copyfile(cart, out / "cart.parquet")
                meta["cart"] = "copied from the published benchmark's synthetic samples"
            else:
                meta["cart"] = f"not used: sample size {n_syn} differs from the split"
        else:
            meta["cart"] = "not available locally"
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--splits-dir", type=Path, default=os.environ.get("ECTYPE_SPLITS_DIR"))
    ap.add_argument("--synth-dir", type=Path, default=os.environ.get("ECTYPE_SYNTH_DIR"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--datasets", nargs="*", default=list(PUBLIC))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap-train", type=int, default=60_000)
    ap.add_argument("--skip-ectype", action="store_true")
    args = ap.parse_args()
    if args.splits_dir is None:
        ap.error("give --splits-dir or set ECTYPE_SPLITS_DIR")
    for name in args.datasets:
        if name not in PUBLIC:
            ap.error(f"{name!r} is not one of the public benchmark datasets")
        meta = prepare(name, args.splits_dir, args.work, args.seed, args.synth_dir,
                       args.cap_train, args.skip_ectype)
        print(json.dumps({k: v for k, v in meta.items() if k != "columns"}), flush=True)


if __name__ == "__main__":
    main()
