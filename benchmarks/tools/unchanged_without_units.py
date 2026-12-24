"""Byte equality of two engines on tables without a privacy unit: every member of the saved
fingerprint and every generated table, over fabricated and small public tables.

Write one record per engine and compare them::

    POLARS_MAX_THREADS=3 python benchmarks/tools/unchanged_without_units.py run SRC OUT.json [PUBLIC]
    python benchmarks/tools/unchanged_without_units.py compare A.json B.json

``SRC`` is the ``src`` folder of the engine (for a release, ``git archive TAG src | tar -x``);
``PUBLIC`` the folder of the public tables (none: fabricated tables only). The members are
compared one by one, so a difference names its file. A case whose fit fails records the error.
The only thing left out is the time a fingerprint was written (``created_at``).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve()
#: small public tables: path under the public folder, rows read (None: all)
PUBLIC = {
    "failed-banks": ("health-finance/fdic-failed-banks/failures.csv", None),
    "nursing": ("small-survey-text/ct-nursing-facility-registry/Nursing_Facility_Registry.csv",
                None),
    "tax-revenue": ("small-survey-text/ct-tax-revenue-by-month/Tax_Revenue_by_Month.csv", None),
    "earthquakes": ("time-and-linked/usgs-earthquakes-2023/usgs_m2p5_2023.csv", 4000),
    "central-park": ("time-and-linked/ghcn-daily-nyc-central-park/USW00094728.csv", 3000),
    "airports": ("time-and-linked/bts-ontime-2023-01/L_AIRPORT_ID.csv", 3000),
}


def _orders(n: int, seed: int) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    qty = r.integers(1, 9, n)
    price = np.round(r.lognormal(3, 0.6, n), 2)
    day = [dt.date(2023, 1, 2) + dt.timedelta(days=int(d)) for d in r.integers(0, 500, n)]
    region = r.choice(["north", "south", "east", "west", "isle"], n, p=[.4, .3, .2, .09, .01])
    note = [None if a else str(b) for a, b in zip(r.random(n) < 0.3, r.choice(
        ["ok", "late", "x9"], n, p=[.7, .29, .01]))]
    return pl.DataFrame({"day": day, "region": region, "qty": qty, "price": price,
                         "total": np.round(qty * price, 2), "note": note,
                         "score": np.where(r.random(n) < 0.2, np.nan, r.normal(50, 9, n)),
                         "flag": r.random(n) < 0.03})


def _mixed(n: int, seed: int) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    a = r.gamma(2, 20, n)
    share = r.dirichlet([2, 3, 4], n) * a[:, None]
    p = np.round(share, 2)
    start = np.datetime64("2024-01-01T08:00", "us") + r.integers(0, 500000, n).astype("m8[m]")
    return pl.DataFrame({"a": p[:, 0], "b": p[:, 1], "c": p[:, 2], "sum": np.round(p.sum(1), 2),
                         "start": start, "end": start + r.integers(5, 400, n).astype("m8[m]"),
                         "count": r.negative_binomial(1, 0.2, n), "zero": np.where(
                             r.random(n) < 0.7, 0.0, r.lognormal(2, 1, n)),
                         "code": [f"{int(x):05d}" for x in r.integers(1, 40, n)],
                         "sparse": [None if x > 0.02 else 1.5 for x in r.random(n)]})


def cases(public: Path | None) -> list[tuple[str, pl.DataFrame, dict]]:
    out = [("orders-1200", _orders(1200, 1), {}), ("orders-60", _orders(60, 2), {}),
           ("orders-15", _orders(15, 3), {}), ("mixed-900", _mixed(900, 4), {}),
           ("orders-sampled", _orders(1500, 5), {"row_limit": 700}),
           ("orders-fast", _orders(800, 6), {"effort": "fast"}),
           ("orders-auto", _orders(500, 7), {"joint": "auto"})]
    # a repeating key and a suggested panel: units only at the levels that count them
    keyed = _orders(900, 9)
    r = np.random.default_rng(9)
    out.append(("keyed", keyed.with_columns(
        customer_id=pl.Series(r.integers(10_000, 10_150, 900))), {}))
    sys.path.insert(0, str(HERE.parents[2] / "tests" / "panels"))
    from panel_tables import PANELS
    for name, (build, t, e, v) in PANELS.items():
        out.append((f"panel-{name}", build(0), {"effort": "fast", "temporal": {
            "time_col": t, "entity_col": e, "value_cols": v}}))
    r = np.random.default_rng(8)
    t0 = dt.datetime(2024, 1, 1)
    ev = pl.DataFrame({"at": [t0 + dt.timedelta(seconds=float(s)) for s in
                              np.cumsum(r.exponential(3000, 900))],
                       "kind": r.choice(["a", "b", "c"], 900), "size": r.lognormal(1, 1, 900)})
    out.append(("events", ev, {"effort": "fast", "temporal": {"time_col": "at"}}))
    for name, (path, rows) in PUBLIC.items() if public else ():
        df = pl.read_csv(public / path, infer_schema_length=20000, ignore_errors=True,
                         encoding="utf8-lossy", n_rows=rows)
        out.append((f"public-{name}", df, {}))
    return out


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:20]


def _members(path: Path) -> dict[str, str]:
    out = {}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            b = z.read(n)
            if n.endswith("manifest.json"):
                m = json.loads(b)
                m.get("provenance", {}).pop("created_at", None)
                b = json.dumps(m, sort_keys=True).encode()
            if n.startswith("checksums."):
                continue                    # (digests of the members, the time among them)
            out[n] = _sha(b)
    return out


def run(src: str, out: str, public: str | None) -> None:
    sys.path.insert(0, str(Path(src).resolve()))
    import ectype

    assert Path(ectype.__file__).resolve().is_relative_to(Path(src).resolve()), ectype.__file__
    rec: dict = {}
    for name, df, kw in cases(Path(public) if public else None):
        for level in ("research", "standard", "strict"):
            key = f"{name}/{level}"
            with warnings.catch_warnings(record=True) as said, \
                    tempfile.TemporaryDirectory() as tmp:
                warnings.simplefilter("always")
                try:
                    fp = ectype.Profiler(policy=level, seed=3, **kw).fit(df)
                except Exception as e:  # noqa: BLE001 - the same failure is the same result
                    rec[key] = {"error": f"{type(e).__name__}: {e}"}
                    continue
                f = Path(tmp) / "x.dfp"
                fp.save(f)
                r = _members(f)
                unit = fp.manifest.diagnostics.get("privacy_unit")
                gen = (ectype.generate_temporal(fp, seed=5, mode="resample") if "temporal" in kw
                       else ectype.Generator.from_fingerprint(fp).generate(700, seed=5))
                r["generated"] = _sha(gen.write_csv().encode())
                r["warnings"] = _sha("\n".join(str(w.message) for w in said).encode())
                r["_unit"] = json.dumps(unit and [unit["columns"], unit["source"]])
            rec[key] = r
            print(key, flush=True)
    Path(out).write_text(json.dumps(rec, indent=1), encoding="utf-8")


def compare(a: str, b: str) -> int:
    x, y = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a, b))
    bad = 0
    for k in sorted({*x, *y}):
        p, q = x.get(k, {}), y.get(k, {})
        unit = q.get("_unit", "null")
        d = sorted(m for m in {*p, *q} - {"_unit"} if p.get(m) != q.get(m))
        if d and unit == "null":
            bad += 1
        if d or unit != "null":
            print(f"{k}: unit {unit}; {len(d)} differ: {d[:6]}")
    n_unit = sum(q.get("_unit", "null") != "null" for q in y.values())
    print(f"{len(y)} cases, {len(y) - n_unit} without a unit, {bad} of those differ")
    return int(bad > 0)


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    run(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
