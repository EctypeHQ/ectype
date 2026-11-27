"""Download and load the real benchmark datasets listed in ``benchmarks/datasets.toml``.

Usage (from the repository root)::

    python -m benchmarks.fetch                 # fetch + verify every dataset
    python -m benchmarks.fetch adult --force   # re-download one

In code::

    from benchmarks.fetch import load_dataset
    df = load_dataset("adult")

Files land in ``benchmarks/data/`` (git-ignored). Every download is checked against the pinned
``sha256``; when the pin is empty the hash is printed so it can be recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import sys
import tomllib
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl

try:  # works both as ``python -m benchmarks.fetch`` and ``python benchmarks/fetch.py``
    from benchmarks._xls import read_xls_cells
except ImportError:  # pragma: no cover
    from _xls import read_xls_cells  # type: ignore[no-redef]

BENCH_DIR = Path(__file__).resolve().parent
DATA_DIR = BENCH_DIR / "data"
CONFIG_PATH = BENCH_DIR / "datasets.toml"
_USER_AGENT = "ectype-benchmarks/0.1 (python-urllib)"
_CHUNK = 1 << 16


class HashMismatchError(RuntimeError):
    """A downloaded file does not match its pinned sha256."""


def load_config(path: Path = CONFIG_PATH) -> dict[str, dict[str, Any]]:
    with open(path, "rb") as fh:
        return tomllib.load(fh)["datasets"]


def dataset_names() -> list[str]:
    return sorted(load_config())


def _entry(name: str) -> dict[str, Any]:
    cfg = load_config()
    if name not in cfg:
        raise KeyError(f"unknown benchmark dataset {name!r}; known: {sorted(cfg)}")
    return cfg[name]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def raw_path(name: str, data_dir: Path | None = None) -> Path:
    entry = _entry(name)
    return Path(data_dir or DATA_DIR) / f"{name}.{entry['format']}"


def _verify(name: str, path: Path, expected: str) -> str:
    actual = sha256_file(path)
    if not expected:
        print(f"[fetch] {name}: no sha256 pinned; downloaded file hash is\n  sha256 = \"{actual}\"")
    elif actual != expected:
        raise HashMismatchError(
            f"{name}: sha256 mismatch for {path}\n  expected {expected}\n  actual   {actual}\n"
            "The upstream file changed or the download is corrupt; delete it and retry, or "
            "re-pin deliberately in benchmarks/datasets.toml."
        )
    return actual


def fetch(name: str, *, data_dir: Path | None = None, force: bool = False) -> Path:
    """Ensure the raw file for ``name`` is present and verified; return its path."""
    entry = _entry(name)
    dest = raw_path(name, data_dir)
    expected = entry.get("sha256", "")
    if dest.exists() and not force:
        _verify(name, dest, expected)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    url = entry["url"]
    if not url.startswith("https://"):
        raise ValueError(f"{name}: refusing non-https url {url!r}")
    print(f"[fetch] {name}: downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:  # noqa: S310
        for block in iter(lambda: resp.read(_CHUNK), b""):
            out.write(block)
    try:
        _verify(name, tmp, expected)
    except HashMismatchError:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dest)
    for stale in dest.parent.glob(f"{name}.*.parquet"):  # derived caches of an older download
        stale.unlink()
    return dest


# ------------------------------------------------------------------ parsing


def _parse_csv(raw: bytes, entry: dict[str, Any]) -> pl.DataFrame:
    text = raw.decode("utf-8", errors="replace")
    sep = str(entry.get("separator", ","))
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("|")]
    if entry.get("strip", False):
        lines = [re.sub(rf"\s*{re.escape(sep)}\s*", sep, ln) for ln in lines]
    has_header = bool(entry.get("has_header", True))
    return pl.read_csv(
        io.BytesIO("\n".join(lines).encode()),
        has_header=has_header,
        separator=sep,
        new_columns=None if has_header else list(entry["columns"]),
        null_values=list(entry.get("null_values", [])) or None,
        try_parse_dates=True,
        infer_schema_length=None,
    )


def _read_member(path: Path, entry: dict[str, Any]) -> bytes:
    """Bytes of the CSV inside a ``zip``/``tgz`` archive or a ``gz`` file, read in memory
    (nothing is extracted to disk, so archive paths can never escape ``data_dir``)."""
    import gzip
    import tarfile
    import zipfile

    fmt = entry["format"]
    if fmt == "gz":
        with gzip.open(path, "rb") as fh:
            return fh.read()
    member = entry.get("member")
    if not member:
        raise ValueError(f"format {fmt!r} needs a `member` key naming the CSV inside {path}")
    if fmt == "zip":
        with zipfile.ZipFile(path) as zf:
            return zf.read(member)
    with tarfile.open(path, "r:gz") as tf:
        fh = tf.extractfile(member)
        if fh is None:
            raise ValueError(f"{member!r} in {path} is not a regular file")
        return fh.read()


def _subsample_indices(n_total: int, n_keep: int, seed: int) -> list[int]:
    """A fixed subsample that does not depend on numpy/polars RNG versions: rows ranked by
    blake2b("<seed>:<index>"), first ``n_keep`` kept, returned in original order."""
    def key(i: int) -> bytes:
        return hashlib.blake2b(f"{seed}:{i}".encode(), digest_size=8).digest()

    return sorted(sorted(range(n_total), key=key)[:n_keep])


def _postprocess(df: pl.DataFrame, entry: dict[str, Any]) -> pl.DataFrame:
    drop = [c for c in entry.get("drop_columns", []) if c in df.columns]
    if drop:
        df = df.drop(drop)
    n_keep = entry.get("subsample_rows")
    if n_keep is not None and int(n_keep) < df.height:
        keep = _subsample_indices(df.height, int(n_keep), int(entry.get("subsample_seed", 0)))
        df = (df.with_row_index("__row__").filter(pl.col("__row__").is_in(keep))
              .drop("__row__"))
    return df


def _grid_to_frame(grid: list[list[object]], header_row: int) -> pl.DataFrame:
    header = [str(h) if h is not None else f"column_{i}" for i, h in enumerate(grid[header_row])]
    rows = [r for r in grid[header_row + 1:] if any(v is not None for v in r)]
    cols: dict[str, pl.Series] = {}
    for j, name in enumerate(header):
        vals = [r[j] if j < len(r) else None for r in rows]
        non_null = [v for v in vals if v is not None]
        if non_null and all(isinstance(v, float) for v in non_null):
            if all(v.is_integer() for v in non_null):  # type: ignore[union-attr]
                cols[name] = pl.Series(name, [None if v is None else int(v) for v in vals],
                                       dtype=pl.Int64)
            else:
                cols[name] = pl.Series(name, vals, dtype=pl.Float64)
        else:
            cols[name] = pl.Series(name, [None if v is None else str(v) for v in vals],
                                   dtype=pl.String)
    return pl.DataFrame(list(cols.values()))


def _parse_xls(path: Path, entry: dict[str, Any], digest: str) -> pl.DataFrame:
    cache = path.with_name(f"{path.stem}.{digest[:12]}.parquet")
    if cache.exists():
        return pl.read_parquet(cache)
    grid = read_xls_cells(path.read_bytes(), sheet=int(entry.get("sheet", 0)))
    df = _grid_to_frame(grid, int(entry.get("header_row", 0)))
    df.write_parquet(cache)
    return df


def load_dataset(name: str, *, data_dir: Path | None = None,
                 download: bool = True) -> pl.DataFrame:
    """Return benchmark dataset ``name`` as a polars DataFrame (downloading if needed)."""
    entry = _entry(name)
    path = raw_path(name, data_dir)
    if download:
        path = fetch(name, data_dir=data_dir)
    elif not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m benchmarks.fetch {name}`")
    digest = sha256_file(path)
    fmt = entry["format"]
    if fmt == "csv":
        df = _parse_csv(path.read_bytes(), entry)
    elif fmt == "xls":
        df = _parse_xls(path, entry, digest)
    elif fmt in ("zip", "tgz", "gz"):
        df = _parse_csv(_read_member(path, entry), entry)
    else:
        raise ValueError(f"{name}: unsupported format {fmt!r}")
    expected = entry.get("expected_shape")
    if expected is not None and tuple(df.shape) != tuple(expected):
        raise ValueError(f"{name}: parsed shape {df.shape} != expected {tuple(expected)}")
    return _postprocess(df, entry)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", help="datasets to fetch (default: all)")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    ap.add_argument("--data-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    names = args.names or dataset_names()
    status = 0
    for name in names:
        try:
            fetch(name, data_dir=args.data_dir, force=args.force)
            df = load_dataset(name, data_dir=args.data_dir, download=False)
            print(f"[fetch] {name}: ok {df.shape[0]} rows x {df.shape[1]} columns")
        except Exception as exc:  # report every dataset, then fail
            print(f"[fetch] {name}: FAILED: {exc}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
