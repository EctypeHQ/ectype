"""The local page of examples for each data quality finding (ADR-0027, section 7).

:func:`write_details` reads the table again and, for each finding of the analysis a fingerprint
holds, finds up to :data:`EXAMPLES` rows or values that the check flags, and writes them to one
HTML page. **The page holds values from the data**: it says so at the top, it is meant for the
person who fixes the data, and it is not for sharing. Nothing of it enters the fingerprint.

The examples are found again from the data with the rule of each check (the fingerprint holds no
row), so a check whose rule needs the fit's own state (the panel checks, the coverage of dates,
heaping) is listed with its sentence and no example.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ectype.quality.checks import (
    _DEFAULT_DAYS,
    _ENCODING,
    DAY_US,
    EXTREME_IQR,
    MISSING_TOKENS,
    _date_us,
    _number_text,
    _Run,
    _sentinels,
)

#: examples shown per finding
EXAMPLES = 5
#: columns shown beside the ones a finding is about
CONTEXT_COLUMNS = 3

WARNING = ("This page holds values from the data: example rows and values for each finding. "
           "Keep it with the data and do not share it more widely than the data itself. The "
           "fingerprint and its profile report hold none of it.")


def _e(x: Any) -> str:
    return html.escape("" if x is None else str(x), quote=True)


def _rows(df: pl.DataFrame, mask: np.ndarray) -> list[int]:
    return [int(i) for i in np.flatnonzero(mask)[:EXAMPLES]]


def _col(df: pl.DataFrame, name: str) -> pl.Series | None:
    return df[name] if name in df.columns else None


def _text(df: pl.DataFrame, name: str) -> pl.Series | None:
    s = _col(df, name)
    if s is None:
        return None
    return s.cast(pl.String, strict=False)


def _num(df: pl.DataFrame, name: str) -> np.ndarray | None:
    s = _col(df, name)
    if s is None:
        return None
    if s.dtype.is_numeric():
        return s.cast(pl.Float64).fill_null(np.nan).to_numpy()
    us = _date_us(s, None)
    if us is not None:
        return us
    t = s.cast(pl.String, strict=False)
    return pl.select(t.str.strip_chars().cast(pl.Float64, strict=False)).to_series()\
        .fill_null(np.nan).to_numpy()


def _sentinel_rows(df: pl.DataFrame, name: str) -> np.ndarray | None:
    """The rows the check counted as sentinels (the check's own rule: a value of the pattern
    held by at least 3 rows, outside the bulk), not every value of the pattern."""
    x = _num(df, name)
    return None if x is None else _sentinels(_Run(), name, x, df.height)


def _finder(f: dict[str, Any]) -> Callable[[pl.DataFrame], np.ndarray | None] | None:
    """A function that marks the rows a finding is about, or None for a check whose examples
    cannot be found again from the data alone."""
    chk = f.get("check")
    cols = list(f.get("columns") or [])
    c0 = cols[0] if cols else None
    d = f.get("detail") or {}

    def need(fn: Callable[[pl.DataFrame], np.ndarray | None]
             ) -> Callable[[pl.DataFrame], np.ndarray | None]:
        return fn

    if chk == "missing_cells" and c0:
        return need(lambda df: df[c0].is_null().to_numpy() if c0 in df.columns else None)
    if chk == "disguised_missing" and c0:
        kind = d.get("kind")

        def disguised(df: pl.DataFrame) -> np.ndarray | None:
            if c0 not in df.columns:
                return None
            if kind == "token":
                t = _text(df, c0)
                assert t is not None
                return t.str.strip_chars().str.to_lowercase().is_in(
                    sorted(MISSING_TOKENS)).fill_null(False).to_numpy()
            if kind == "sentinel":
                return _sentinel_rows(df, c0)
            if kind == "default_date":
                us = _date_us(df[c0], None)
                return None if us is None else np.isin(np.floor(us / DAY_US),
                                                       list(_DEFAULT_DAYS))
            if kind == "null_island" and len(cols) > 1 and cols[1] in df.columns:
                a, b = _num(df, c0), _num(df, cols[1])
                return None if a is None or b is None else (a == 0) & (b == 0)
            return None
        return disguised
    if chk in ("duplicate_rows",):
        return need(lambda df: df.is_duplicated().to_numpy())
    if chk == "duplicate_rows_but_key" and c0:
        return need(lambda df: df.drop(c0).is_duplicated().to_numpy())
    if chk == "key_duplicates" and c0:
        return need(lambda df: (df[c0].is_duplicated() & df[c0].is_not_null()).to_numpy())
    if chk == "grid_duplicates" and len(cols) > 1:
        return need(lambda df: df.select(cols[:2]).is_duplicated().to_numpy())
    if chk == "numbers_as_text" and c0:
        def not_number(df: pl.DataFrame) -> np.ndarray | None:
            t = _text(df, c0)
            if t is None:
                return None
            vc = pl.DataFrame({"v": t})
            bad = _number_text(vc).is_null() & t.is_not_null() & ~t.str.strip_chars()\
                .str.to_lowercase().is_in(sorted(MISSING_TOKENS))
            return bad.fill_null(False).to_numpy()
        return not_number
    if chk in ("dates_as_text", "mixed_date_formats") and c0:
        fmts = d.get("formats") or []

        def dates(df: pl.DataFrame) -> np.ndarray | None:
            t = _text(df, c0)
            if t is None:
                return None
            from ectype.quality.checks import _DATE_FORMATS
            t = t.str.strip_chars()

            def ok(fmt: str) -> pl.Series:
                target = pl.Datetime("us") if ("%H" in fmt or "%I" in fmt) else pl.Date
                return t.str.strptime(target, fmt, strict=False).is_not_null()
            if chk == "mixed_date_formats" and len(fmts) == 2:
                return (ok(fmts[1]) & ~ok(fmts[0])).to_numpy()
            any_ok = pl.Series([False] * len(t))
            for fmt in _DATE_FORMATS:
                any_ok = any_ok | ok(fmt)
            low = t.str.to_lowercase()
            return (~any_ok & t.is_not_null() & ~low.is_in(sorted(MISSING_TOKENS))
                    ).fill_null(False).to_numpy()
        return dates
    if chk == "stray_decimals" and c0:
        def frac(df: pl.DataFrame) -> np.ndarray | None:
            x = _num(df, c0)
            return None if x is None else np.isfinite(x) & (np.abs(x - np.round(x)) > 1e-9)
        return frac
    if chk == "format_outliers" and c0 and d.get("shape"):
        shape = str(d["shape"])

        def off(df: pl.DataFrame) -> np.ndarray | None:
            t = _text(df, c0)
            if t is None:
                return None
            s = t.str.strip_chars().str.replace_all(r"[0-9]", "9").str.replace_all(
                r"[^\W\d_]", "A")
            return ((s != shape) & t.is_not_null()).fill_null(False).to_numpy()
        return off
    if chk == "label_variants" and c0:
        def variants(df: pl.DataFrame) -> np.ndarray | None:
            t = _text(df, c0)
            if t is None:
                return None
            k = t.str.strip_chars().str.replace_all(r"\s+", " ").str.to_lowercase()
            g = pl.DataFrame({"t": t, "k": k}).drop_nulls()
            multi = g.group_by("k").agg(pl.col("t").n_unique().alias("n")).filter(
                pl.col("n") > 1)["k"]
            # (on equal counts the first spelling in text order: sorted on the full key)
            top = g.group_by("k", "t").len().sort(["len", "t"], descending=[True, False]
                                                  ).unique("k", keep="first")
            common = set(zip(top["k"].to_list(), top["t"].to_list()))
            return np.array([kk in set(multi.to_list()) and (kk, tt) not in common
                             for kk, tt in zip(k.to_list(), t.to_list())], dtype=bool)
        return variants
    if chk == "sign_exceptions" and c0:
        def neg(df: pl.DataFrame) -> np.ndarray | None:
            x = _num(df, c0)
            skip = _sentinel_rows(df, c0)
            return None if x is None or skip is None else np.isfinite(x) & (x < 0) & ~skip
        return neg
    if chk == "encoding_errors" and c0:
        def enc(df: pl.DataFrame) -> np.ndarray | None:
            t = _text(df, c0)
            return None if t is None else t.str.contains(_ENCODING.pattern).fill_null(
                False).to_numpy()
        return enc
    if chk == "coordinate_range" and c0:
        def rng_(df: pl.DataFrame) -> np.ndarray | None:
            x = _num(df, c0)
            if x is None:
                return None
            lim = 90.0 if re.search(r"lat|north", c0, re.I) else 180.0
            return np.isfinite(x) & (np.abs(x) > lim)
        return rng_
    if chk == "ordering_breaks" and f.get("relation"):
        m = re.match(r"^(.+?) (<=|<|>=|>) (.+)$", str(f["relation"]))
        if m:
            a, op, b = (m.group(1).strip().strip("`"), m.group(2),
                         m.group(3).strip().strip("`"))
            if op in (">", ">="):
                a, b = b, a

            def order(df: pl.DataFrame) -> np.ndarray | None:
                xa, xb = _num(df, a), _num(df, b)
                if xa is None or xb is None:
                    return None
                return np.isfinite(xa) & np.isfinite(xb) & (xa > xb)
            return order
    if chk == "sum_breaks" and f.get("relation") and "=" in str(f["relation"]):
        left, right = str(f["relation"]).split("=", 1)
        terms = re.findall(r"([+-]?)\s*([^+\-]+)", right)

        def total(df: pl.DataFrame) -> np.ndarray | None:
            t = left.strip()
            try:
                lhs = float(t)
                tot = np.full(df.height, lhs)
            except ValueError:
                x = _num(df, t)
                if x is None:
                    return None
                tot = x
            acc = np.zeros(df.height)
            for sign, name in terms:
                x = _num(df, name.strip())
                if x is None:
                    return None
                acc = acc - x if sign == "-" else acc + x
            ok = np.isfinite(tot) & np.isfinite(acc)
            return ok & (np.abs(tot - acc) > 1e-6 * np.maximum(1.0, np.abs(tot)))
        return total
    if chk == "key_attribute_conflicts" and len(cols) > 1:
        key, attr = cols[0], cols[1]

        def conflicts(df: pl.DataFrame) -> np.ndarray | None:
            if key not in df.columns or attr not in df.columns:
                return None
            d2 = df.select(pl.col(key).alias("k"), pl.col(attr).cast(pl.String).alias("a"))
            # (on equal counts the first value in text order: sorted on the full key)
            mode = d2.drop_nulls().group_by("k", "a").len()\
                .sort(["len", "a"], descending=[True, False])\
                .unique("k", keep="first").select("k", pl.col("a").alias("m"))
            j = d2.with_row_index("i").join(mode, on="k", how="left").sort("i")
            return (j["a"].is_not_null() & j["m"].is_not_null() & (j["a"] != j["m"]))\
                .fill_null(False).to_numpy()
        return conflicts
    if chk == "extreme_values" and c0:
        def extreme(df: pl.DataFrame) -> np.ndarray | None:
            x = _num(df, c0)
            if x is None:
                return None
            ok = np.isfinite(x)
            w = np.where(ok & (x > 0), np.log(np.where(x > 0, x, 1.0)), np.nan) \
                if (f.get("detail") or {}).get("log") else np.where(ok, x, np.nan)
            v = w[np.isfinite(w)]
            if v.size < 4:
                return None
            q1, q3 = np.quantile(v, [0.25, 0.75])
            iqr = q3 - q1
            return np.isfinite(w) & ((w < q1 - EXTREME_IQR * iqr) | (w > q3 + EXTREME_IQR * iqr))
        return extreme
    if chk in ("outage_runs",) and c0:
        def low(df: pl.DataFrame) -> np.ndarray | None:
            x = _num(df, c0)
            return None if x is None else np.isfinite(x) & (x == 0)
        return low
    return None


def _example_table(df: pl.DataFrame, rows: list[int], cols: list[str]) -> str:
    show = [c for c in cols if c in df.columns]
    extra = [c for c in df.columns if c not in show][:CONTEXT_COLUMNS]
    head = "".join(f'<th scope="col">{_e(c)}</th>' for c in ["row", *show, *extra])
    body = []
    for i in rows:
        r = df.row(i, named=True)
        cells = "".join(f"<td><b>{_e(r[c])}</b></td>" for c in show)
        cells += "".join(f"<td>{_e(r[c])}</td>" for c in extra)
        body.append(f'<tr><th scope="row">{i + 1:,}</th>{cells}</tr>')
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="examples"><table>'
            f'<caption class="vh">Example rows</caption><thead><tr>{head}</tr></thead>'
            f"<tbody>{''.join(body)}</tbody></table></div>")


def details_html(df: pl.DataFrame, record: dict[str, Any], title: str = "") -> str:
    """The page as one HTML document (see the module docstring)."""
    from ectype.reporting.style import CSS

    out = [f'<section id="details"><h1>{_e(title or "Data quality: examples")}</h1>',
           f'<p class="notice serious"><b>Holds values from the data.</b> {_e(WARNING)}</p>',
           f'<p class="intro">Row numbers count from 1 in the order the table was read. Up to '
           f"{EXAMPLES} examples per finding; the columns a finding is about are in bold.</p>"]
    by_pillar: dict[str, list[dict[str, Any]]] = {}
    for f in record.get("findings") or []:
        if f.get("basis") == "columns":
            continue                      # (a span or a date's age: nothing to show)
        by_pillar.setdefault(str(f.get("pillar")), []).append(f)
    for p in record.get("pillars") or []:
        name = p.get("pillar")
        fs = by_pillar.get(str(name), [])
        if not fs:
            continue
        score = p.get("score")
        out.append(f'<h2>{_e(p.get("title") or name)} <span class="num">'
                   f'{_e(score if score is not None else "n/a")}</span></h2>')
        for f in fs:
            text = _e(f.get("text", "")).replace("`", "")
            out.append(f'<h3 class="qh">{text}</h3>')
            finder = _finder(f)
            mask = None
            if finder is not None:
                try:
                    mask = finder(df)
                except Exception as e:  # noqa: BLE001 - a page of examples never fails
                    out.append(f'<p class="small">Examples could not be read: '
                               f"{_e(type(e).__name__)}.</p>")
                    continue
            if mask is None:
                out.append('<p class="small">No examples: this check is measured over the '
                           "table as a whole (periods, entities, a column's shape), so no "
                           "single row stands for it.</p>")
                continue
            rows = _rows(df, np.asarray(mask, dtype=bool))
            if not rows:
                out.append('<p class="small">No example found in this copy of the data.</p>')
                continue
            cols = list(f.get("columns") or [])
            out.append(_example_table(df, rows, cols))
    out.append("</section>")
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="color-scheme" content="light dark">'
            '<meta name="robots" content="noindex">'
            f"<title>{_e(title or 'Data quality: examples')} (holds values from the data)"
            f"</title><style>{CSS}</style></head><body><main style=\"max-width:1100px;"
            f"margin:0 auto;padding:28px 18px\">{''.join(out)}</main></body></html>")


def write_details(data: Any, fp: Any, path: Any, *, title: str | None = None) -> Path:
    """Read ``data`` (a frame or a path) and write the page of examples of ``fp.quality`` to
    ``path``; returns the path."""
    from ectype.io import read_table
    from ectype.quality import stored_record

    rec = stored_record(fp)
    local = getattr(fp, "_quality_local", None)
    if rec is None and isinstance(local, dict) and isinstance(local.get("record"), dict):
        rec = local["record"]                 # a fresh fit under standard or strict
    if rec is None:
        raise ValueError("the fingerprint holds no quality analysis")
    if isinstance(local, dict) and local.get("findings"):
        # right after a fit: the exact findings, those on fewer than m rows included
        rec = {**rec, "findings": local["findings"]}
    df = read_table(data)
    floats = [c for c, dt in df.schema.items() if dt.is_float()]
    if floats:
        df = df.with_columns(pl.col(floats).fill_nan(None))
    name = title or f"{fp.manifest.dataset.name}: data quality examples"
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(details_html(df, rec, name), encoding="utf-8")
    return out


__all__ = ["EXAMPLES", "WARNING", "details_html", "write_details"]
