"""Edge adapters: get tables into and out of polars.

Everything inside the engine is polars. These functions are the only place that knows about
pandas, pyarrow and file formats. pandas is optional and imported lazily.
"""

from __future__ import annotations

import os
import re
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

if TYPE_CHECKING:  # pragma: no cover
    import pandas

__all__ = ["FORMATS", "infer_format", "read_table", "to_pandas", "write_table"]

#: file extension -> canonical format name
FORMATS: dict[str, str] = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".arrow": "ipc",
    ".feather": "ipc",
    ".ipc": "ipc",
    ".json": "json",
    ".ndjson": "ndjson",
    ".jsonl": "ndjson",
}

_FORMAT_ALIASES = {
    "csv": "csv",
    "tsv": "tsv",
    "parquet": "parquet",
    "pq": "parquet",
    "ipc": "ipc",
    "arrow": "ipc",
    "feather": "ipc",
    "json": "json",
    "ndjson": "ndjson",
    "jsonl": "ndjson",
}


def _normalize_format(fmt: str) -> str:
    key = fmt.lower().lstrip(".")
    try:
        return _FORMAT_ALIASES[key]
    except KeyError:
        raise ValueError(
            f"unsupported table format {fmt!r}; supported: {sorted(set(_FORMAT_ALIASES))}"
        ) from None


def infer_format(path: str | os.PathLike[str]) -> str:
    """Canonical format name for ``path`` from its extension (case-insensitive)."""
    suffix = Path(path).suffix.lower()
    try:
        return FORMATS[suffix]
    except KeyError:
        raise ValueError(
            f"cannot infer table format from extension {suffix or '(none)'!r} of {str(path)!r}; "
            f"supported extensions: {', '.join(sorted(FORMATS))} (or pass format=...)"
        ) from None


def _normalize_columns(columns: str | Sequence[str] | None) -> list[str] | None:
    if columns is None:
        return None
    if isinstance(columns, str):
        return [columns]
    cols = list(columns)
    bad = [c for c in cols if not isinstance(c, str)]
    if bad:
        raise TypeError(f"columns must be strings, got {bad!r}")
    return cols


def _check_columns(available: Sequence[str], wanted: list[str], what: str) -> None:
    missing = [c for c in wanted if c not in available]
    if missing:
        raise ValueError(
            f"column(s) {missing!r} not found in {what}; available: {list(available)!r}"
        )


def _select(df: pl.DataFrame, columns: list[str] | None, what: str) -> pl.DataFrame:
    if columns is None:
        return df
    _check_columns(df.columns, columns, what)
    return df.select(columns)


def _is_pandas_frame(obj: Any) -> bool:
    pd = sys.modules.get("pandas")  # if pandas was never imported, obj cannot be a pandas frame
    return pd is not None and isinstance(obj, pd.DataFrame)


def _is_arrow_table(obj: Any) -> bool:
    pa = sys.modules.get("pyarrow")
    return pa is not None and isinstance(obj, pa.Table | pa.RecordBatch)


def _from_pandas(pdf: pandas.DataFrame) -> pl.DataFrame:
    # A named index carries data (e.g. after a groupby); an unnamed one is just row labels.
    if any(n is not None for n in pdf.index.names):
        pdf = pdf.reset_index()
    if any(not isinstance(c, str) for c in pdf.columns):
        pdf = pdf.rename(columns=str)
    return pl.from_pandas(pdf)


class TextColumnWarning(UserWarning):
    """A CSV column was read as text because values further down the file are not of the
    type its first rows suggested (:func:`read_table`)."""


_BAD_COLUMN = re.compile(r"at column '([^']*)'")


def _read_csv(path: Path, columns: list[str] | None, fmt: str, what: str) -> pl.DataFrame:
    """A CSV or TSV file. Polars guesses each column's type from the first rows; when a value
    further down does not parse as that type (a code column that is numeric for thousands of
    rows and then holds ``XX``), that column is read again as text, and one
    :class:`TextColumnWarning` names the columns read so (names only, never a value). A
    whole-number column whose later values have decimals is read as floats instead, without
    a warning. Each retry reads the file again up to the failing row, so a file with ``k``
    such columns is read at most ``2k + 1`` times; inferring the schema from the whole file
    instead would read every file twice, also the files that parse at the first attempt."""
    overrides: dict[str, Any] = {}
    while True:
        lf = pl.scan_csv(path, separator="\t" if fmt == "tsv" else ",",
                         try_parse_dates=True, schema_overrides=overrides or None)
        if columns is not None:
            _check_columns(lf.collect_schema().names(), columns, what)
            lf = lf.select(columns)
        try:
            out = lf.collect()
        except pl.exceptions.ComputeError as exc:
            m = _BAD_COLUMN.search(str(exc))
            name = m.group(1) if m is not None else None
            if name is None or overrides.get(name) == pl.String:
                raise
            # a whole-number column with decimals further down is read as floats; anything
            # else, and floats that still do not parse, as text
            guessed = lf.collect_schema().get(name)
            overrides[name] = (pl.Float64 if name not in overrides and guessed is not None
                               and guessed.is_integer() else pl.String)
            continue
        text = [n for n, dt in overrides.items() if dt == pl.String]
        if text:
            warnings.warn(f"column(s) {', '.join(repr(n) for n in text)} of {what} read as "
                          f"text: values further down the file are not numbers",
                          TextColumnWarning, stacklevel=4)
        return out


def _read_path(path: Path, columns: list[str] | None, fmt: str | None) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"no such table file: {str(path)!r}")
    if path.is_dir():
        raise IsADirectoryError(f"expected a file, got a directory: {str(path)!r}")
    fmt = _normalize_format(fmt) if fmt is not None else infer_format(path)
    what = f"{str(path)!r}"

    if fmt in ("csv", "tsv"):
        return _read_csv(path, columns, fmt, what)
    if fmt in ("parquet", "ipc"):
        if fmt == "parquet":
            lf = pl.scan_parquet(path)
        else:
            lf = pl.scan_ipc(path)
        if columns is not None:
            _check_columns(lf.collect_schema().names(), columns, what)
            lf = lf.select(columns)
        return lf.collect()
    if fmt == "json":
        return _select(pl.read_json(path), columns, what)
    if fmt == "ndjson":
        return _select(pl.read_ndjson(path), columns, what)
    raise AssertionError(fmt)  # pragma: no cover


def read_table(source: Any, *, columns: str | Sequence[str] | None = None,
               format: str | None = None) -> pl.DataFrame:
    """Load ``source`` as an eager polars DataFrame.

    ``source`` may be a ``pl.DataFrame``, ``pl.LazyFrame``, ``pl.Series``, ``pandas.DataFrame``,
    ``pyarrow.Table``/``RecordBatch``, or a path (``str``/``PathLike``) to a ``.csv``, ``.tsv``,
    ``.parquet``, ``.arrow``/``.feather``/``.ipc``, ``.json`` or ``.ndjson`` file. ``format``
    overrides extension-based detection for paths. ``columns`` selects (and orders) columns;
    unknown names raise ``ValueError``. CSV input is read with ``try_parse_dates=True``.
    """
    cols = _normalize_columns(columns)
    if isinstance(source, pl.DataFrame):
        return _select(source, cols, "DataFrame")
    if isinstance(source, pl.LazyFrame):
        if cols is not None:
            _check_columns(source.collect_schema().names(), cols, "LazyFrame")
            source = source.select(cols)
        return source.collect()
    if isinstance(source, pl.Series):
        return _select(source.to_frame(), cols, "Series")
    if isinstance(source, str | os.PathLike):
        return _read_path(Path(source), cols, format)
    if _is_pandas_frame(source):
        return _select(_from_pandas(source), cols, "pandas DataFrame")
    if _is_arrow_table(source):
        df = pl.from_arrow(source)
        assert isinstance(df, pl.DataFrame)
        return _select(df, cols, "pyarrow Table")
    raise TypeError(
        f"unsupported table source of type {type(source).__module__}.{type(source).__qualname__}; "
        "expected a polars DataFrame/LazyFrame, pandas DataFrame, pyarrow Table or a path to "
        f"one of {', '.join(sorted(FORMATS))}"
    )


def write_table(df: pl.DataFrame | pl.LazyFrame, path: str | os.PathLike[str], *,
                format: str | None = None) -> Path:
    """Write ``df`` to ``path`` (format from the extension unless ``format`` is given).

    Parent directories are created. Returns the resolved path.
    """
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    if not isinstance(df, pl.DataFrame):
        raise TypeError(f"write_table expects a polars DataFrame, got {type(df).__qualname__}; "
                        "convert with read_table(...) first")
    out = Path(path)
    fmt = _normalize_format(format) if format is not None else infer_format(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "csv":
        df.write_csv(out)
    elif fmt == "tsv":
        df.write_csv(out, separator="\t")
    elif fmt == "parquet":
        df.write_parquet(out)
    elif fmt == "ipc":
        df.write_ipc(out)
    elif fmt == "json":
        df.write_json(out)
    elif fmt == "ndjson":
        df.write_ndjson(out)
    else:  # pragma: no cover
        raise AssertionError(fmt)
    return out.resolve()


def to_pandas(df: Any) -> pandas.DataFrame:
    """Convert a polars frame (or anything ``read_table`` accepts) to pandas.

    pandas is an optional dependency and is imported only here.
    """
    try:
        import pandas  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "to_pandas requires the optional dependency 'pandas' (pip install pandas)"
        ) from exc
    if _is_pandas_frame(df):
        return df
    return read_table(df).to_pandas()
