"""Dataset loading and seeded 80/20 splits (main venv only: polars + numpy).

Tables are fetched and parsed by ``benchmarks/fetch.py`` (sha256-pinned). It is loaded by file
path: opacus ships a stray top-level ``benchmarks`` package that would shadow the repo's.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from harness.common import BENCH_DIR, WORK_DIR, tmp_path
from harness.specs import DATASETS

TRAIN_FRACTION = 0.8
SMOKE_SUBSAMPLE_SEED = 12345
_FETCH: ModuleType | None = None


def fetch_module() -> ModuleType:
    global _FETCH
    if _FETCH is None:
        if str(BENCH_DIR) not in sys.path:
            sys.path.append(str(BENCH_DIR))      # for fetch.py's `from _xls import ...` fallback
        spec = importlib.util.spec_from_file_location("ectype_bench_fetch",
                                                      BENCH_DIR / "fetch.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _FETCH = mod
    return _FETCH


def load_table(name: str, *, max_rows: int | None = None):  # -> pl.DataFrame
    """Full table as the harness uses it (registry columns minus ``spec.drop``)."""
    fetch = fetch_module()
    spec = DATASETS[name]
    if spec.path is not None:
        import polars as pl

        df = pl.read_parquet(spec.path)
    else:
        df = fetch.load_dataset(name, download=True)
    drop = [c for c in spec.drop if c in df.columns]
    if drop:
        df = df.drop(drop)
    if max_rows is not None and df.height > max_rows:
        import polars as pl

        keep = fetch._subsample_indices(df.height, int(max_rows), SMOKE_SUBSAMPLE_SEED)
        df = (df.with_row_index("__row__").filter(pl.col("__row__").is_in(keep))
              .drop("__row__"))
    return df


def split_dir(name: str, seed: int, max_rows: int | None = None) -> Path:
    tag = name if max_rows is None else f"{name}-n{int(max_rows)}"
    return WORK_DIR / "splits" / tag / f"s{int(seed)}"


def ensure_split(name: str, seed: int, max_rows: int | None = None) -> tuple[Path, Path]:
    """Write (once) and return the train/holdout parquet paths for ``name`` and ``seed``.

    Same procedure as ``benchmarks/multiseed.py``: permute rows with
    ``numpy.random.default_rng(seed)``, first 80% train, rest holdout.
    """
    import numpy as np

    d = split_dir(name, seed, max_rows)
    train_p, hold_p = d / "train.parquet", d / "holdout.parquet"
    if train_p.exists() and hold_p.exists():
        return train_p, hold_p
    df = load_table(name, max_rows=max_rows)
    idx = np.random.default_rng(int(seed)).permutation(df.height)
    n_tr = int(round(df.height * TRAIN_FRACTION))
    for frame, path in ((df[idx[:n_tr]], train_p), (df[idx[n_tr:]], hold_p)):
        tmp = tmp_path(path)
        frame.write_parquet(tmp)
        tmp.replace(path)
    return train_p, hold_p
