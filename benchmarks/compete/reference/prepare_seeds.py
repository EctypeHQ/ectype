"""Frames for the three-seed reference runs: the benchmark's splits for seeds 0, 1, 2 and Ectype.

Runs in the engine environment. Only the seed-0 split of each table is cached
(``<splits>/<dataset>/s0/``). The benchmark draws the split for seed ``s`` as
``numpy.random.default_rng(s).permutation(N)`` of the table in its original order, first 80% to
train (``harness/data.py``). The seed-0 files hold the table in seed-0 permuted order, so the
original order is recovered with the inverse permutation and the split for any seed is
redrawn with the same code. The published result record of each seed
(``<published>/<dataset>/real-train__s<seed>.parquet``, one row of metrics) gives the split's
sizes, which are checked; a mismatch stops the run. The rows themselves cannot be checked for
seeds 1 and 2 (the benchmark kept no copy), but no published sample of those seeds is used, so
the replicates only need to be independent 80/20 splits drawn the benchmark's way.

For each dataset and seed it writes to ``<work>/<dataset>/s<seed>/``:

* ``train.parquet`` and ``holdout.parquet``: the benchmark's split for that seed;
* ``control.parquet`` and ``holdout_ref.parquet``: the holdout halved with a seeded draw
  (``prepare_samples.split_holdout``), the control set and the "holdout as synthetic"
  reference;
* ``ectype.parquet``: Ectype from this work tree, ``Profiler(seed=s)``, as many rows as the
  training split, generation seed ``s``;
* ``meta.json``: sizes, the engine version and commit, fit time.

Baseline samples: the benchmark kept full-size synthetic samples on this machine only for
seed 0 and only for some methods and tables (``<synth>/<dataset>/<method>__s0.parquet``). Those
whose row count equals the seed-0 training split are copied as ``pub_<method>.parquet`` into
the seed-0 folder; they are evaluated with three evaluation seeds on that one sample.

Usage::

    .venv/Scripts/python benchmarks/compete/reference/prepare_seeds.py \\
        --splits-dir <benchmark work>/splits --synth-dir <benchmark work>/synth/local \\
        --published-dir benchmarks/compete/results/remote \\
        --work benchmarks/compete/reference/work/seeds --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_samples import PUBLIC, align, split_holdout  # noqa: E402

TRAIN_FRACTION = 0.8


def original_order(train0: pl.DataFrame, holdout0: pl.DataFrame) -> pl.DataFrame:
    """The table in its original row order, from the seed-0 split files."""
    pooled = pl.concat([train0, holdout0], how="vertical_relaxed")
    perm0 = np.random.default_rng(0).permutation(pooled.height)
    return pooled[np.argsort(perm0)]


def benchmark_split(table: pl.DataFrame, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The benchmark's (train, holdout) for ``seed``, in the order the harness writes them."""
    idx = np.random.default_rng(int(seed)).permutation(table.height)
    n_tr = int(round(table.height * TRAIN_FRACTION))
    return table[idx[:n_tr]], table[idx[n_tr:]]


BASELINES = ("cart", "sdv-gaussiancopula", "arf", "mostlyai", "sdv-ctgan", "sdv-tvae",
             "synthcity-ddpm")


def _engine_identity() -> dict[str, str | None]:
    """Commit, ``src/ectype`` git tree and source hash of the engine this process imports (the
    source hash is the harness's ``ectype_src_hash``: sha256 over ``src/ectype/**/*.py``)."""
    import ectype

    root = Path(ectype.__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    tree = None
    try:
        tree = subprocess.run(["git", "rev-parse", "HEAD:src/ectype"], capture_output=True,
                              text=True, check=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except Exception:  # noqa: BLE001 - informational only
        pass
    return {"engine_commit": _engine_commit(), "engine_tree": tree,
            "ectype_src_hash": h.hexdigest()[:16]}


def _engine_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], capture_output=True,
                             text=True, check=True, cwd=Path(__file__).resolve().parent)
        return out.stdout.strip()
    except Exception:  # noqa: BLE001 - informational only
        return None


def prepare(dataset: str, splits: Path, published: Path, synth: Path | None, work: Path,
            seed: int, skip_ectype: bool) -> dict[str, object]:
    src = splits / dataset / "s0"
    table = original_order(pl.read_parquet(src / "train.parquet"),
                           pl.read_parquet(src / "holdout.parquet"))
    train, holdout = benchmark_split(table, seed)
    record = published / dataset / f"real-train__s{seed}.parquet"
    if not record.exists():
        raise SystemExit(f"{record} is missing: cannot check the redrawn split")
    rec = pl.read_parquet(record).row(0, named=True)
    if (rec["n_train"], rec["n_holdout"]) != (train.height, holdout.height):
        raise SystemExit(f"{dataset} seed {seed}: split sizes {train.height}/{holdout.height} "
                         f"differ from the published {rec['n_train']}/{rec['n_holdout']}")
    control, ref = split_holdout(holdout, seed)
    out = work / dataset / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("train", train), ("holdout", holdout), ("control", control),
                        ("holdout_ref", ref)):
        frame.write_parquet(out / f"{name}.parquet")
    meta: dict[str, object] = {"dataset": dataset, "seed": seed, "n_train": train.height,
                               "n_holdout": holdout.height, "n_control": control.height,
                               "n_holdout_ref": ref.height,
                               "sizes_checked_against": record.name}
    old = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    if not skip_ectype and not (out / "ectype.parquet").exists():
        import ectype

        t0 = time.perf_counter()
        fp = ectype.Profiler(seed=seed).fit(train)
        syn = ectype.Generator(fp).generate(train.height, seed=seed)
        align(syn, train).write_parquet(out / "ectype.parquet")
        meta["ectype_seconds"] = round(time.perf_counter() - t0, 1)
        meta["ectype_version"] = ectype.__version__
        meta.update(_engine_identity())
    else:
        for k in ("ectype_seconds", "ectype_version", "engine_commit", "engine_tree",
                  "ectype_src_hash"):
            if k in old:
                meta[k] = old[k]
    if synth is not None and seed == 0:
        copied = []
        for m in BASELINES:
            src_s = synth / dataset / f"{m}__s0.parquet"
            if not src_s.exists():
                continue
            if pl.scan_parquet(src_s).select(pl.len()).collect().item() == train.height:
                shutil.copyfile(src_s, out / f"pub_{m}.parquet")
                copied.append(m)
        meta["baselines_seed0"] = copied
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--splits-dir", type=Path, default=os.environ.get("ECTYPE_SPLITS_DIR"))
    ap.add_argument("--published-dir", type=Path, required=True,
                    help="the benchmark's result records (benchmarks/compete/results/remote)")
    ap.add_argument("--synth-dir", type=Path, default=os.environ.get("ECTYPE_SYNTH_DIR"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--datasets", nargs="*", default=list(PUBLIC))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--skip-ectype", action="store_true")
    args = ap.parse_args()
    if args.splits_dir is None:
        ap.error("give --splits-dir or set ECTYPE_SPLITS_DIR")
    for name in args.datasets:
        if name not in PUBLIC:
            ap.error(f"{name!r} is not one of the public benchmark datasets")
        for seed in args.seeds:
            meta = prepare(name, args.splits_dir, args.published_dir, args.synth_dir,
                           args.work, seed, args.skip_ectype)
            print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
