"""Where a default fit spends its time and memory, stage by stage (ADR-0024).

Two commands:

* ``make``: write a fabricated table of ``--rows`` rows and about 25 (``--width narrow``) or
  80 (``--width wide``) columns to a parquet file. Every value is made up, from a fixed seed:
  numbers (skewed, counts, scores, nulls), categories of 2 to about 2,000 values, dates,
  timestamps with a working day, a text identifier, a person-like name column, a coordinate
  pair, and a few relationships (an entity attribute, a weekday computed from a date, an
  ordering of two dates, a product of two columns, a sum of two parts).
* ``run``: fit one table with ``Profiler(seed=0)`` (the defaults) and time every stage of
  the fit. The stages are timed by wrapping the engine's functions from outside (nothing in
  the engine changes); the time of a stage excludes the stages it calls. Peak resident
  memory is sampled every 20 ms and reported per stage (the largest value seen while the
  stage ran) and for the whole process. The result is one JSON line with the stage times,
  the fingerprint's content hash, a hash of its diagnostics and a hash of 20,000 rows
  generated from it with seed 1, so that two engines can be compared for identical output.

Usage::

    python benchmarks/fit_stages.py make --rows 300000 --width wide --out t.parquet
    python benchmarks/fit_stages.py run t.parquet --json results.jsonl --label before

This script is never run by the test suite.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

# -- the fabricated table ---------------------------------------------------------------------

_SYL = np.array(["ba", "ce", "di", "fo", "gu", "ha", "ke", "li", "mo", "nu", "pa", "re", "si",
                 "to", "vu", "wa", "ze", "lor", "ten", "mar", "vin", "sol", "dar", "kel"])
_CITIES = [(40.71, -74.0), (34.05, -118.24), (41.88, -87.63), (29.76, -95.37),
           (33.45, -112.07), (39.95, -75.17), (32.72, -117.16), (47.61, -122.33)]


def _words(r: np.random.Generator, k: int, lo: int, hi: int) -> np.ndarray:
    n_syl = r.integers(lo, hi, k)
    out = np.full(k, "", dtype=object)
    for i in range(hi - 1):
        out = out + np.where(n_syl > i, _SYL[r.integers(0, _SYL.size, k)], "")
    return np.array([w.title() for w in out])


def _zipf(r: np.random.Generator, n: int, k: int, a: float) -> np.ndarray:
    w = 1.0 / np.arange(1, k + 1) ** a
    return r.choice(k, n, p=w / w.sum())


def _with_nulls(r: np.random.Generator, s: pl.Series, share: float) -> pl.Series:
    if share <= 0:
        return s
    return s.scatter(np.flatnonzero(r.random(s.len()) < share), None)


def make_repeated(n: int, seed: int = 2024) -> pl.DataFrame:
    """A table of low-variety columns in which rows repeat: 30% of the rows are one
    default-filled record, the others combine 8 columns of 2 to 12 values (dependent on one
    another), so most rows occur many times."""
    r = np.random.default_rng(seed)
    f = r.integers(0, 4, n)
    cols: dict[str, Any] = {}
    for i, k in enumerate((2, 3, 4, 5, 6, 8, 10, 12)):
        v = (f * (i + 1) + r.integers(0, max(2, k // 2), n)) % k
        cols[f"c{i}"] = pl.Series(np.char.add(f"k{i}_", v.astype(str)))
    cols["count"] = pl.Series(r.poisson(1 + f, n).astype(np.int64))
    cols["flag"] = pl.Series(r.random(n) < 0.2 + 0.1 * f)
    df = pl.DataFrame(cols)
    common = r.random(n) < 0.3
    default = {c: df[c][0] for c in df.columns}
    return df.with_columns([pl.when(pl.Series(common)).then(pl.lit(v)).otherwise(pl.col(c))
                            .alias(c) for c, v in default.items()])


def make_table(n: int, width: str = "narrow", seed: int = 2024) -> pl.DataFrame:
    """A mixed table of ``n`` rows; ``width`` is ``"narrow"`` (27 columns), ``"wide"`` (82) or
    ``"repeated"`` (10 low-variety columns whose rows repeat, :func:`make_repeated`)."""
    if width == "repeated":
        return make_repeated(n, seed)
    r = np.random.default_rng(seed)
    meta = np.random.default_rng(seed + 1)             # lookups that do not depend on n
    stores = 200
    store_city = meta.integers(0, len(_CITIES), stores)
    city_names = np.array(["Northam", "Southby", "Eastwick", "Westfold", "Midvale", "Lakeside",
                           "Hillcrest", "Riverton"])
    products = 2000
    product_cat = meta.integers(0, 12, products)
    reps = np.char.add(np.char.add(_words(meta, 300, 2, 4).astype(str), " "),
                       _words(meta, 300, 2, 5).astype(str))

    store = _zipf(r, n, stores, 0.7)
    city = store_city[store]
    product = _zipf(r, n, products, 1.0)
    cat = product_cat[product]
    region = r.integers(0, 5, n)
    channel = r.choice(3, n, p=[0.6, 0.3, 0.1])
    member = r.random(n) < 0.35 + 0.1 * (channel == 1)
    factor = r.normal(size=n)                           # what ties the numbers together
    day0 = np.datetime64("2021-01-01")
    days = r.integers(0, 3 * 365, n)
    wd = (days + 4) % 7                                 # 2021-01-01 was a Friday (4)
    keep = r.random(n) < np.where(wd >= 5, 0.35, 1.0)   # fewer orders at the weekend
    days = np.where(keep, days, days - wd + r.integers(0, 5, n))
    days = np.clip(days, 0, 3 * 365 - 1)
    order_date = day0 + days.astype("timedelta64[D]")
    delay = r.poisson(2.0 + 2.0 * (channel == 2), n)
    ship_date = order_date + delay.astype("timedelta64[D]")
    minute = np.clip(r.normal(13 * 60, 150, n), 6 * 60, 22 * 60).astype(np.int64)
    minute = np.where(r.random(n) < 0.3, minute // 15 * 15, minute)
    created = (order_date.astype("datetime64[m]") + minute.astype("timedelta64[m]")).astype(
        "datetime64[ms]")
    qty = 1 + r.poisson(np.exp(0.3 + 0.3 * factor.clip(-2, 2)), n)
    price = np.round(np.exp(2.5 + 0.25 * cat + r.normal(0, 0.5, n)), 2)
    amount = np.round(qty * price, 2)
    part_a = np.round(r.gamma(2.0, 30.0, n) * np.exp(0.2 * factor), 2)
    part_b = np.round(r.gamma(1.5, 20.0, n), 2)
    age = np.clip(np.round(r.normal(44 + 6 * factor, 13)), 18, 90)
    income = np.round(np.exp(10.6 + 0.35 * factor + r.normal(0, 0.45, n)), -2)
    status = np.where(delay > 5, r.choice(3, n, p=[0.5, 0.3, 0.2]),
                      r.choice(3, n, p=[0.9, 0.07, 0.03]))
    lat0 = np.array([c[0] for c in _CITIES])[city]
    lon0 = np.array([c[1] for c in _CITIES])[city]
    ids = r.permutation(np.arange(10_000_000, 10_000_000 + n))
    cols: dict[str, Any] = {
        "order_id": "ORD-" + pl.Series(ids.astype(np.int64)).cast(pl.String).str.zfill(9),
        "customer_no": pl.Series(_zipf(r, n, max(1000, n // 6), 0.6).astype(np.int64) + 5000),
        "store": pl.Series(np.char.add("S", np.char.zfill(store.astype(str), 4))),
        "store_city": pl.Series(city_names[city]),
        "region": pl.Series(np.array(["north", "south", "east", "west", "central"])[region]),
        "channel": pl.Series(np.array(["web", "store", "phone"])[channel]),
        "product": pl.Series(np.char.add("P-", np.char.zfill(product.astype(str), 5))),
        "member": pl.Series(member),
        "sales_rep": pl.Series(reps[_zipf(r, n, 300, 0.8)]),
        "order_date": pl.Series(order_date).cast(pl.Date),
        "weekday": pl.Series(np.array(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])[
            (((order_date - day0).astype(np.int64) + 4) % 7)]),
        "ship_date": pl.Series(ship_date).cast(pl.Date),
        "created_at": pl.Series(created).cast(pl.Datetime("us")),
        "quantity": pl.Series(qty.astype(np.int64)),
        "unit_price": pl.Series(price),
        "amount": pl.Series(amount),
        "discount": pl.Series(np.where(r.random(n) < 0.7, 0.0,
                                       np.round(r.exponential(5.0, n), 2))),
        "fee_a": pl.Series(part_a),
        "fee_b": pl.Series(part_b),
        "fees_total": pl.Series(np.round(part_a + part_b, 2)),
        "age": _with_nulls(r, pl.Series(age.astype(np.int64)), 0.05),
        "income": _with_nulls(r, pl.Series(income), 0.12),
        "score": pl.Series(np.round(r.beta(2 + factor.clip(-1, 3), 3.0), 4)),
        "rating": _with_nulls(r, pl.Series(np.clip(np.round(3.6 + 0.6 * factor
                                                             + r.normal(0, 0.9, n)), 1, 5)
                                           .astype(np.int64)), 0.3),
        "status": pl.Series(np.array(["delivered", "late", "returned"])[status]),
        "latitude": pl.Series(np.round(lat0 + r.normal(0, 0.08, n), 5)),
        "longitude": pl.Series(np.round(lon0 + r.normal(0, 0.1, n), 5)),
    }
    if width == "wide":
        for i in range(22):                              # measurements tied to the factor
            w = 0.2 + 0.7 * meta.random()
            x = w * factor + np.sqrt(1 - w * w) * r.normal(size=n)
            x = np.exp(x * (0.2 + 0.6 * meta.random())) * 10 ** meta.integers(0, 4)
            cols[f"m{i:02d}"] = _with_nulls(r, pl.Series(np.round(x, 3)),
                                            0.25 * meta.random() if i % 3 == 0 else 0.0)
        for i in range(16):                              # categories of 2 to 60 values
            k = int(meta.integers(2, 61))
            shift = (factor * meta.normal() * 2).astype(np.int64)
            c = (r.integers(0, k, n) // 2 + np.abs(shift)) % k
            cols[f"c{i:02d}"] = pl.Series(np.char.add(f"v{i}_", c.astype(str)))
        for i in range(10):                              # small counts
            cols[f"n{i:02d}"] = pl.Series(r.poisson(0.5 + 4 * meta.random()
                                                    + 0.5 * factor.clip(-1, 2), n)
                                          .astype(np.int64))
        for i in range(5):                               # flags
            cols[f"flag{i}"] = pl.Series(r.random(n) < 0.05 + 0.4 * meta.random())
        for i in range(2):                               # more dates
            off = r.integers(-400, 400, n).astype("timedelta64[D]")
            cols[f"date{i}"] = _with_nulls(r, pl.Series(order_date + off).cast(pl.Date), 0.1)
    return pl.DataFrame(cols)


# -- timing ---------------------------------------------------------------------------------

def _rss() -> int:
    """Resident memory of this process in bytes (0 when it cannot be read)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        get = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        get.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if get(handle, ctypes.byref(pmc), pmc.cb):
            return int(pmc.WorkingSetSize)
        return 0
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        return 0


class StageClock:
    """Exclusive wall time and inclusive peak memory of named stages."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self.peak: dict[str, int] = {}
        self.stack: list[list[Any]] = []          # [name, start, child seconds]
        self.peak_all = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self._stop.wait(0.02):
            m = _rss()
            self.peak_all = max(self.peak_all, m)
            for name in {s[0] for s in list(self.stack)}:
                self.peak[name] = max(self.peak.get(name, 0), m)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        frame = [name, time.perf_counter(), 0.0]
        self.stack.append(frame)
        m = _rss()
        self.peak[name] = max(self.peak.get(name, 0), m)
        try:
            yield
        finally:
            self.stack.pop()
            took = time.perf_counter() - frame[1]
            self.seconds[name] = self.seconds.get(name, 0.0) + took - frame[2]
            self.calls[name] = self.calls.get(name, 0) + 1
            if self.stack:
                self.stack[-1][2] += took

    def wrap(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def inner(*args: Any, **kwargs: Any) -> Any:
            with self.stage(name):
                return fn(*args, **kwargs)
        return inner


#: (stage, module, attribute). A ``Class.method`` attribute wraps a method; the
#: profiler's own imports (``read_table``, ``column_to_values``, ``_identifier_spec``) are
#: wrapped where the profiler looks them up.
STAGES = [
    ("type inference", "ectype.profiling.structural", "profile_structure"),
    ("pseudonyms", "ectype.profiling.pseudonym", "pseudonymise"),
    ("reference keys", "ectype.profiling.reference", "rewrite_references"),
    ("numeric strings", "ectype.profiling.structural", "parse_numeric_strings"),
    ("coordinates", "ectype.profiling.coordinates", "plan_coordinates"),
    ("coordinates", "ectype.profiling.coordinates", "working"),
    ("functional columns", "ectype.profiling.functional", "detect_functions"),
    ("sums", "ectype.profiling.sums", "plan_sums"),
    ("sums", "ectype.profiling.sums", "sums_working"),
    ("calendars: detect", "ectype.profiling.calendar", "detect_calendars"),
    ("calendars: fit", "ectype.profiling.calendar", "fit_calendars"),
    ("calendars: fit", "ectype.profiling.calendar", "apply_calendars"),
    ("time of day: detect", "ectype.profiling.intraday", "detect_intraday"),
    ("time of day: fit", "ectype.profiling.intraday", "fit_intraday"),
    ("suggested constraints", "ectype.profiling.constraints", "suggest_constraints"),
    ("orderings and transforms", "ectype.profiling.structure", "plan_structure"),
    ("orderings and transforms", "ectype.profiling.structure", "working_frame"),
    ("entity groups", "ectype.profiling.entity", "plan_entities"),
    ("marginals", "ectype.profiling.univariate", "fit_categorical"),
    ("marginals", "ectype.profiling.univariate", "fit_marginal"),
    ("marginals", "ectype.profiler", "column_to_values"),
    ("encoding: fit", "ectype.models.encoding", "MixedEncoder.fit"),
    ("encoding: encode", "ectype.models.encoding", "MixedEncoder.encode"),
    ("model rows: decode", "ectype.models.encoding", "MixedEncoder.decode"),
    ("model rows: decode", "ectype.profiling.structure", "StructuredEncoder.decode"),
    ("joint", "ectype.models.chain", "ChainCopula.fit"),
    ("joint: encode rows", "ectype.models.chain", "_encode"),
    ("joint: order", "ectype.models.chain", "chain_order"),
    ("joint: grow trees", "ectype.models.chain", "_grow"),
    ("joint: screen predictors", "ectype.models.chain", "_screen"),
    ("joint: copies (ridges)", "ectype.models.chain", "_find_ridges"),
    ("joint: prune", "ectype.models.chain", "_prune"),
    ("joint: leaf distributions", "ectype.models.chain", "_fit_dists"),
    ("joint: column (rest)", "ectype.models.chain", "_fit_column"),
    ("joint: calibration draws", "ectype.models.chain", "_draw"),
    ("joint: assemble", "ectype.models.chain", "ChainCopula._assemble"),
    ("model rows: sample", "ectype.models.chain", "ChainCopula.sample"),
    ("joint", "ectype.models.copulas", "GaussianCopula.fit"),
    ("specs", "ectype.models.chain", "ChainCopula.to_spec"),
    ("specs", "ectype.models.encoding", "MixedEncoder.to_specs"),
    ("identifiers", "ectype.profiler", "_identifier_spec"),
    ("targets", "ectype.fingerprint.targets", "build_targets"),
    ("diagnostics: associations", "ectype.fingerprint.targets", "rare_level_columns"),
    ("diagnostics: associations", "ectype.profiling.bivariate", "association_matrix"),
    ("fingerprint build", "ectype.fingerprint.core", "Fingerprint.build"),
]


def instrument(clock: StageClock) -> list[str]:
    """Wrap every stage function; returns the ones that were not found."""
    import importlib

    missing = []
    for stage, mod_name, attr in STAGES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            missing.append(f"{mod_name}.{attr}")
            continue
        if "." in attr:
            cls_name, meth = attr.split(".")
            cls = getattr(mod, cls_name, None)
            raw = cls.__dict__.get(meth) if cls is not None else None
            if raw is None:
                missing.append(f"{mod_name}.{attr}")
                continue
            if isinstance(raw, classmethod):
                setattr(cls, meth, classmethod(clock.wrap(stage, raw.__func__)))
            elif isinstance(raw, staticmethod):
                setattr(cls, meth, staticmethod(clock.wrap(stage, raw.__func__)))
            else:
                setattr(cls, meth, clock.wrap(stage, raw))
        else:
            fn = getattr(mod, attr, None)
            if fn is None:
                missing.append(f"{mod_name}.{attr}")
                continue
            setattr(mod, attr, clock.wrap(stage, fn))
    return missing


def _canon(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


def run(path: str, *, label: str, fmt: str | None, gen_rows: int, save: str | None,
        effort: str | None, progress: bool, row_limit: str | None = None) -> dict[str, Any]:
    from ectype.io import read_table
    from ectype.profiler import Profiler

    clock = StageClock()
    missing = instrument(clock)
    clock.start()
    t0 = time.perf_counter()
    with clock.stage("read"):
        df = read_table(path, format=fmt)
    kwargs: dict[str, Any] = {"seed": 0, "name": Path(path).stem}
    if effort:
        kwargs["effort"] = effort
    if row_limit is not None:
        kwargs["row_limit"] = None if row_limit == "none" else int(row_limit)
    if progress:
        kwargs["progress"] = lambda ev: print(f"  [{time.perf_counter() - t0:7.1f}s] {ev}",
                                              file=sys.stderr, flush=True)
    with clock.stage("fit (rest)"):
        fp = Profiler(**kwargs).fit(df)
    t_fit = time.perf_counter() - t0
    out_path = Path(save) if save else Path(path).with_suffix(".dfp")
    with clock.stage("write fingerprint"):
        fp.save(out_path)
    total = time.perf_counter() - t0
    clock.stop()
    peak_all = max(clock.peak_all, max(clock.peak.values(), default=0))
    content = fp.content_hash()
    diag = hashlib.sha256(_canon(fp.diagnostics)).hexdigest()
    from ectype.generation.generator import Generator

    gen = Generator(fp).generate(gen_rows, seed=1) if gen_rows else None
    gen_hash = hashlib.sha256(gen.write_csv().encode()).hexdigest() if gen is not None else ""
    joint = fp.diagnostics.get("joint", {})
    return {
        "label": label, "row_limit": row_limit, "table": Path(path).name,
        "rows": df.height, "columns": df.width,
        "fit_s": round(t_fit, 2), "total_s": round(total, 2),
        "peak_mb": round(peak_all / 2**20), "content_hash": content, "diagnostics_hash": diag,
        "generated_hash": gen_hash, "fingerprint_bytes": out_path.stat().st_size,
        "stages": {k: round(v, 3) for k, v in sorted(clock.seconds.items(),
                                                     key=lambda kv: -kv[1])},
        "calls": clock.calls,
        "stage_peak_mb": {k: round(v / 2**20) for k, v in clock.peak.items()},
        "joint_limits": joint.get("limits") if isinstance(joint, dict) else None,
        "notes": [n for c in fp.manifest.columns for n in c.notes if "budget" in n.lower()],
        "budget": fp.diagnostics.get("budget"),
        "missing": missing,
        "threads": {k: os.environ.get(k) for k in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS")},
        "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("--rows", type=int, required=True)
    mk.add_argument("--width", choices=("narrow", "wide", "repeated"), default="narrow")
    mk.add_argument("--seed", type=int, default=2024)
    mk.add_argument("--out", required=True)
    rn = sub.add_parser("run")
    rn.add_argument("path")
    rn.add_argument("--label", default="")
    rn.add_argument("--format", default=None)
    rn.add_argument("--gen-rows", type=int, default=20_000)
    rn.add_argument("--save", default=None)
    rn.add_argument("--effort", default=None)
    rn.add_argument("--progress", action="store_true",
                    help="pass a progress callback to the fit (engines that have one)")
    rn.add_argument("--row-limit", default=None,
                    help="Profiler(row_limit=...): a number or 'none' (engines that have it)")
    rn.add_argument("--json", default=None, help="append the result to this file")
    args = ap.parse_args()
    if args.cmd == "make":
        t = time.perf_counter()
        df = make_table(args.rows, args.width, args.seed)
        df.write_parquet(args.out)
        print(f"{args.out}: {df.height} rows x {df.width} columns "
              f"({time.perf_counter() - t:.1f} s)")
        return
    res = run(args.path, label=args.label, fmt=args.format, gen_rows=args.gen_rows,
              save=args.save, effort=args.effort, progress=args.progress,
              row_limit=args.row_limit)
    line = json.dumps(res)
    if args.json:
        with open(args.json, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    print(f"{res['table']}: {res['rows']} x {res['columns']}  fit {res['fit_s']} s  "
          f"peak {res['peak_mb']} MB  content {res['content_hash'][:12]}  "
          f"generated {res['generated_hash'][:12]}")
    for k, v in res["stages"].items():
        if v >= 0.05:
            print(f"  {k:32s} {v:9.2f} s  peak {res['stage_peak_mb'].get(k, 0):6d} MB  "
                  f"({res['calls'].get(k, 0)} calls)")
    if res["missing"]:
        print("  not instrumented:", ", ".join(res["missing"]))


if __name__ == "__main__":
    main()
