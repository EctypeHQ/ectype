"""`research` unchanged: fits of fabricated probe tables under ``research`` (content hash and a
hash of 500 generated rows, seed 3), one line per table, and the combined hash; for a
comparison of two engines on one machine (ADR-0031, step 3 of each proof). Self-contained, so
that the same file runs on an older engine.

    python benchmarks/tools/detect_research.py OUT.txt [group ...]

Groups: ``lone`` (a column empty but for a few rows, the m to 2m - 2 spreads), ``tiny``
(tables of fewer than 20 rows), ``dates`` (date numbers), ``whole`` (fractions beside whole
values), ``a3`` (boolean spellings, label widths, free text, zero-led digit codes, the shape
note). Default: all.
"""

from __future__ import annotations

import hashlib
import sys
import warnings
from datetime import date, timedelta

import numpy as np
import polars as pl

import ectype

N = 1000
KINDS = {"float": (pl.Float64, 734561.25, -3.5), "int": (pl.Int64, 734561, 12),
         "text": (pl.String, "QZX-lone-77", "QZX-other"),
         "date": (pl.Date, date(1961, 3, 17), date(2001, 1, 2)),
         "bool": (pl.Boolean, True, False)}


def _noise(n: int = N) -> np.ndarray:
    return np.random.default_rng(3).normal(0, 1, n)


def _sparse_frame(kind: str, values: list) -> pl.DataFrame:
    col: list = [None] * N
    for i, v in enumerate(values):
        col[(i * 7) % N] = v
    return pl.DataFrame({"x": pl.Series(col, dtype=KINDS[kind][0]), "noise": _noise()})


def _spread(kind: str, n: int) -> list:
    _, a, _ = KINDS[kind]
    if kind == "float":
        return [a + 1.5 * j for j in range(n)]
    if kind == "int":
        return [a + 13 * j for j in range(n)]
    if kind == "text":
        return [f"{a}-{j}" for j in range(n)]
    if kind == "date":
        return [a + timedelta(days=40 * j) for j in range(n)]
    return [bool(j % 2) for j in range(n)]


def lone():
    for kind, (_, a, b) in KINDS.items():
        yield f"lone {kind} empty", _sparse_frame(kind, [])
        for n in (1, 2, 9, 10, 18, 19, 20, 38, 40):
            yield f"lone {kind} one{n}", _sparse_frame(kind, [a] * n)
            yield f"lone {kind} two{n}", _sparse_frame(kind, [a if j % 2 == 0 else b
                                                              for j in range(n)])
            yield f"lone {kind} spread{n}", _sparse_frame(kind, _spread(kind, n))
            yield f"lone {kind} most{n}", _sparse_frame(kind, [a] * (n - 1) + [b])


def tiny():
    for n in (1, 2, 5, 8, 9, 15, 19):
        r = np.random.default_rng(n)
        yield f"tiny prices {n}", pl.DataFrame({"price": np.round(r.lognormal(3, 0.5, n), 2),
                                                "qty": r.poisson(4, n).astype(np.int64)})
        for how in ("distinct", "most", "same"):
            j = (list(range(n)) if how == "distinct" else
                 [0] * (n - 1) + [1] if how == "most" else [0] * n)
            yield f"tiny {how} {n}", pl.DataFrame({
                "num": [734561.25 + 1.5 * i for i in j], "txt": [f"QZX-{i}" for i in j],
                "day": [date(1961, 3, 17) + timedelta(days=40 * i) for i in j]})


def _sparse_days(days: int, per_day: int, bulk: int = 0, months: int = 30) -> pl.DataFrame:
    month = np.arange(days) * months // days
    v = [int(20190000 + (m // 12) * 10_000 + (m % 12 + 1) * 100 + 1 + d % 28)
         for d, m in enumerate(month)]
    vals = [x for x in v for _ in range(per_day)] + [v[0]] * bulk
    col = pl.Series("purch_dt", vals + [None] * (N - len(vals)), dtype=pl.Int64)
    return pl.DataFrame({"purch_dt": col, "noise": _noise()})


def dates():
    for k in (1, 9, 19, 20, 40):
        for planted in (True, False):
            v = (20240101 + np.arange(N) % 31).astype(np.int64)
            if planted:
                v[np.flatnonzero(v == 20240131)[:k]] = 20240215
            yield f"dates day_numbers {k} {planted}", pl.DataFrame({"day_num": v,
                                                                    "noise": _noise()})
    for days in (9, 10, 11, 19, 20, 21, 29, 30, 31, 40):
        for per in (1, 2, 20, 40):
            if days * per <= N:
                yield f"dates sparse {days} x {per}", _sparse_days(days, per)
    yield "dates sparse 31 x 1 + 262", _sparse_days(31, 1, 262)


def whole():
    for whole_n, frac in ((1, 9), (9, 9), (9, 1), (10, 9), (20, 1), (10, 0), (1, 19), (19, 19),
                          (20, 19), (40, 1)):
        vals = [734561.25] * frac + [5.0 + j for j in range(whole_n)]
        col: list = [None] * N
        for i, x in enumerate(vals):
            col[(i * 7) % N] = x
        yield f"whole {whole_n} + {frac}", pl.DataFrame({
            "x": pl.Series(col, dtype=pl.Float64), "noise": _noise()})


def _flag(true: str, false: str, k: int, n: int = N) -> pl.DataFrame:
    pos = set(np.random.default_rng(5).permutation(n)[:k].tolist())
    return pl.DataFrame({"flag": [false if i in pos else true for i in range(n)],
                         "x": _noise(n)})


def _codes(seed: int, n: int, width: int) -> list:
    r = np.random.default_rng(seed)
    alphabet = "ABCDEFGHJK0123456789"
    return ["".join(alphabet[int(i)] for i in r.integers(0, len(alphabet), width))
            for _ in range(n)]


def a3():
    """Probes of the detectors (boolean spellings, label widths, free text, zero-led digit
    codes, the shape note): plant and control of each."""
    for k in (1, 9, 19):
        for false in ("No", "no ", " NO", "NO", "no", "maybe"):
            yield f"a3 flag {k} {false!r}", _flag("Yes", false, k)
            vals = ["Yes" if i % 2 else "No" for i in range(N)]
            for i in range(0, 2 * k, 2):
                vals[i] = false
            yield f"a3 three {k} {false!r}", pl.DataFrame({"flag": vals, "x": _noise()})
    for m in (10, 20):
        for t, f in ((" YES", "No"), ("yes", "no"), (" YES", " NO"), ("No", "Yes")):
            yield f"a3 tiny flag {m} {t!r} {f!r}", _flag(t, f, m - 1, 2 * m - 2)
    for k in (1, 9, 19):
        for rare in ("Q" * 60, "QQ"):
            vals = [f"L{i % 5}" for i in range(N)]
            pos = [i for i in range(N) if vals[i] == "L4"][:k]
            for i in pos:
                vals[i] = rare
            yield f"a3 grade {k} {len(rare)}", pl.DataFrame({"grade": vals, "x": _noise()})
        base = _codes(21, N // 2, 24)
        base = base + base
        r = np.random.default_rng(7)
        rows = np.sort(r.permutation(N)[:k])
        plant, control = list(base), list(base)
        for j, i in enumerate(rows):
            plant[int(i)] = "Z" * 20_000 + str(j)
            control[int(i)] = _codes(100 + j, 1, 24)[0]
        yield f"a3 long {k} plant", pl.DataFrame({"field": plant, "x": _noise()})
        yield f"a3 long {k} control", pl.DataFrame({"field": control, "x": _noise()})
        d = [str(int(v)) for v in np.random.default_rng(8).integers(20_000, 20_300, N)]
        dp, dc = list(d), list(d)
        for j, i in enumerate(rows):
            dp[int(i)] = f"0{1000 + 7 * j:04d}"
            dc[int(i)] = str(10_000 + 7 * j)
        yield f"a3 digits {k} plant", pl.DataFrame({"field": dp, "x": _noise()})
        yield f"a3 digits {k} control", pl.DataFrame({"field": dc, "x": _noise()})
    r = np.random.default_rng(21)
    alphabet = "ABCDEFGHJK0123456789"
    codes = ["".join(alphabet[int(i)] for i in r.integers(0, len(alphabet), int(w)))
             for w in r.integers(10, 15, 500)]
    yield "a3 mixed codes", pl.DataFrame({"label": codes + codes, "x": _noise()})


GROUPS = {"lone": lone, "tiny": tiny, "dates": dates, "whole": whole, "a3": a3}


def _slack(fp) -> list:
    """The stored text arrays wider than their longest element (ref:width:longest), which the
    0.3.2 width rule stores tighter: any such array under ``research`` is a change."""
    live = fp._live_arrays() if hasattr(fp, "_live_arrays") else fp.arrays.as_dict()
    out = []
    for ref in sorted(live):
        a = live[ref]
        if a.dtype.kind == "U":
            longest = max(1, int(np.char.str_len(a).max())) if a.size else 1
            if a.dtype.itemsize // 4 != longest:
                out.append(f"{ref}:{a.dtype.itemsize // 4}:{longest}")
    return out


def main() -> None:
    warnings.simplefilter("ignore")
    out_path, groups = sys.argv[1], sys.argv[2:] or list(GROUPS)
    print("engine", ectype.__file__, flush=True)
    h = hashlib.sha256()
    lines = []
    for g in groups:
        for name, df in GROUPS[g]():
            try:
                fp = ectype.Profiler("research", seed=0).fit(df)
                out = ectype.Generator(fp).generate(500, seed=3)
                line = (f"{name} {fp.content_hash()} "
                        f"{hashlib.sha256(out.write_csv().encode()).hexdigest()[:16]}")
                slack = _slack(fp)
                if slack:
                    line += " slack " + ",".join(slack)
            except Exception as exc:  # noqa: BLE001 - an error is a line of its own
                line = f"{name} error {type(exc).__name__}: {str(exc)[:80]}"
            lines.append(line)
            h.update(line.encode())
    lines.append(f"all {h.hexdigest()}")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(lines[-1], len(lines) - 1, "tables", flush=True)


if __name__ == "__main__":
    main()
