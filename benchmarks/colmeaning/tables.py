"""The 30 development tables, read the way the development-set harness reads them.

The list is ``benchmarks/compete/devset/tables.toml`` (paths relative to the data root, which
comes from the ``ECTYPE_DEVSET_ROOT`` environment variable). Reading and splitting follow the
development-set protocol (``benchmarks/compete/devset/README.md``): CSV/TSV through
``polars.scan_csv`` with dates parsed, bad values as null, ragged lines truncated and lossy
UTF-8, the first 400,000 rows; shuffle with seed 0 keeping at most 60,000 rows; the first 20%
are the holdout and the rest the training rows. The engine is fitted on the training rows, so
its decisions here are the decisions the development-set baseline measured.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY = REPO_ROOT / "benchmarks" / "compete" / "devset" / "tables.toml"
ROOT_ENV = "ECTYPE_DEVSET_ROOT"
CAP = 60_000
READ_CAP = 400_000
HOLDOUT_FRACTION = 0.2
SPLIT_SEED = 0


@dataclass(frozen=True)
class Table:
    path: str                       # relative to the data root; also the table id
    comment_prefix: str | None = None
    source: str = ""

    @property
    def id(self) -> str:
        return self.path


def load_registry(path: Path = REGISTRY) -> list[Table]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return [Table(str(t["path"]), t.get("comment_prefix") or None, str(t.get("source") or ""))
            for t in data.get("table", [])]


def select(tables: list[Table], wanted: list[str] | None) -> list[Table]:
    """Tables whose id equals or contains (case-insensitively) one of ``wanted``."""
    if not wanted:
        return list(tables)
    out = [t for t in tables
           if any(w == t.id or w.lower() in t.id.lower() for w in wanted)]
    if not out:
        raise SystemExit(f"no table matches {wanted}")
    return out


def data_root(arg: str | None = None) -> Path:
    raw = arg or os.environ.get(ROOT_ENV)
    if not raw:
        raise SystemExit(f"no data root: set {ROOT_ENV} or pass --root")
    root = Path(raw).expanduser()
    if not root.is_dir():
        raise SystemExit(f"data root {ROOT_ENV} is not a directory")
    return root


def load_table(path: Path, comment_prefix: str | None = None) -> Any:
    import polars as pl

    if path.suffix.lower() == ".parquet":
        return pl.read_parquet(path)
    sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    lf = pl.scan_csv(path, separator=sep, infer_schema_length=20_000, try_parse_dates=True,
                     ignore_errors=True, truncate_ragged_lines=True, encoding="utf8-lossy",
                     comment_prefix=comment_prefix)
    return lf.head(READ_CAP).collect()


def sample(df: Any, seed: int = SPLIT_SEED) -> Any:
    """The shuffled rows the protocol keeps (at most :data:`CAP`)."""
    if df.height > CAP:
        return df.sample(n=CAP, seed=seed, shuffle=True)
    return df.sample(fraction=1.0, seed=seed, shuffle=True)


def training_rows(df: Any, seed: int = SPLIT_SEED) -> Any:
    """The training rows of the development-set split (the holdout is dropped)."""
    df = sample(df, seed)
    n_hold = max(int(df.height * HOLDOUT_FRACTION), 1)
    return df.tail(df.height - n_hold)
