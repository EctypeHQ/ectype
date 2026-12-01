"""Fit one table several times and compare what the fits store, generate and report.

polars fixes the size of its thread pool when it is imported, and an unordered result
(``group_by`` without ``maintain_order=True``, ``unique``, ``value_counts``, a join, a sort
whose key has ties, a Python ``set``) can come back in another order from fit to fit once it
has four or more threads. Where code below such a result takes it by position, what a fit
stores is not a function of the table. This tool measures that.

    python benchmarks/tools/fit_repeat.py list
    python benchmarks/tools/fit_repeat.py run --out DIR [--threads 1,3,8,20] [--fits 4]
        [--procs 2] [--cases all|NAME,...] [--policies standard,strict,research]
        [--jobs 12] [--jobs-at 8=4,20=1] [--src PATH] [--timeout 1800]
    python benchmarks/tools/fit_repeat.py diff DIR_A DIR_B [--threads 1,2,3]

``run`` starts, per case, policy and thread count, ``--procs`` child processes (Python,
``sys.executable`` with an argument list, never a shell), each with ``POLARS_MAX_THREADS``
(and the BLAS thread variables) set before polars is imported and ``PYTHONHASHSEED`` taken
out of its environment, so that a Python ``set`` of strings is ordered differently in each
process. Each child fits the case's fabricated table ``--fits`` times (same table, same
seed) and, for every fit:

* flattens every member of the saved file: a JSON member into one entry per leaf
  (``manifest.json.temporal.panel_targets.targets[5].sd``), an array member by its name
  without the content hash (``arrays/jointmeans.npy``) and the hash of its bytes, a file
  inside a file (a relational fingerprint) recursively; the creation time and the checksum
  list (which covers the manifest) are left out;
* generates rows with one seed and hashes them;
* keeps the text of ``ectype validate`` (against the generated rows and against the source
  table itself), ``ectype quality`` and ``ectype report`` (the page and its JSON), with clock
  times taken out.

``run`` then compares every fit of every child of one case, policy and thread count, and
writes ``summary.txt`` (one line per case, policy and thread count; the differing member
paths below) and ``summary.json``. Each thread count's first fit is also compared with the
lowest thread count's first fit ("against T1"): informative only, a thread count may change a
floating-point sum.

``diff`` compares the first fits of two runs (two commits on one machine) member by member,
for the thread counts given: the check that a repair keeps the value a fit stored at 1 to 3
threads.

``--src`` puts another tree's ``src`` first on the children's path (an export of another
commit); the fabricated tables come from this tree's ``tests`` helpers in any case.
Nothing here reads a private table: every table is made up.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HELPERS = [ROOT / "tests" / d for d in ("report", "compat", "panels", "integration", "unit")]
#: what differs between two fits of one table by design: the creation time (to the second)
#: and the checksum list, which covers the manifest
CREATION = re.compile(r"(^|\.dfp/)(manifest\.json\.provenance\.created_at|checksums\.sha256)$")
#: an array member's name carries the hash of its content: the stable key drops it
ARRAY_HASH = re.compile(r"-[0-9a-f]{12}(\.npy)$")
#: clock times in a text (the creation time on the page, a run time)
CLOCK = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2}| UTC)?")
SECONDS = re.compile(r"\b\d+(\.\d+)? ?(s|ms|seconds)\b")
GEN_ROWS = 2000
GEN_SEED = 7
POLICIES = ("standard", "strict", "research")


# ------------------------------------------------------------------------------- the tables
# (only imported in a child: polars is imported after POLARS_MAX_THREADS is set)


def _helpers() -> None:
    for p in HELPERS:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _profiler(policy: str, **kw: Any) -> Any:
    from ectype.profiler import Profiler

    return Profiler(policy=policy, **kw)


def _features(joint: str, policy: str) -> tuple[Any, Any]:
    _helpers()
    from report_table import FEATURE_FIT, feature_table

    df = feature_table(1500, 0)
    return _profiler(policy, **{**FEATURE_FIT, "joint": joint}).fit(df), df


def _compat(name: str, policy: str) -> tuple[Any, Any]:
    """A builder of ``tests/compat/feature_tables.py``, fitted under ``policy``: its table is
    caught on the way to the fit."""
    _helpers()
    import feature_tables

    seen: dict[str, Any] = {}

    class Catch:
        def __init__(self, **kw: Any) -> None:
            self.p = _profiler(policy, **kw)

        def fit(self, df: Any) -> Any:
            seen.setdefault("df", df)
            return self.p.fit(df)

    feature_tables._profiler = lambda **kw: Catch(**kw)
    fp = getattr(feature_tables, name)()
    return fp, seen.get("df")


def _plain(policy: str) -> tuple[Any, Any]:
    _helpers()
    from make_fingerprints import plain_table

    df = plain_table()
    return _profiler(policy, seed=0, name="made-up-orders").fit(df), df


def _panel_spikes(policy: str) -> tuple[Any, Any]:
    """40 stores of 30 weeks with a few spikes beyond the range: the table on which the
    stored spread of the out-of-range share (``validation/panel.py``) varied."""
    from datetime import date, timedelta

    import numpy as np
    import polars as pl

    r = np.random.default_rng(11)
    n_s, n_w = 40, 30
    stores = np.repeat([f"S{i:02d}" for i in range(n_s)], n_w)
    weeks = [date(2024, 1, 1) + timedelta(weeks=i) for i in range(n_w)] * n_s
    sales = np.repeat(r.normal(100, 20, n_s), n_w) + r.normal(0, 6, n_s * n_w)
    spikes = r.choice(n_s * n_w, 25, replace=False)
    sales[spikes] *= r.uniform(2.0, 4.0, spikes.size)
    df = pl.DataFrame({"store": stores, "week": weeks, "sales": np.round(sales, 2)})
    return _profiler(policy, seed=0, temporal={"time_col": "week", "entity_col": "store"}
                     ).fit(df), df


def _panel_named(fn: str, time_col: str, entity_col: str, policy: str, **kw: Any
                 ) -> tuple[Any, Any]:
    _helpers()
    import panel_tables

    df = getattr(panel_tables, fn)(0, **kw)
    return _profiler(policy, seed=1, temporal={"time_col": time_col, "entity_col": entity_col}
                     ).fit(df), df


def _panel_irregular(policy: str) -> tuple[Any, Any]:
    """60 made-up meters read at irregular times (exponential gaps), each on its own level,
    a reading and a status category."""
    import datetime as dt

    import numpy as np
    import polars as pl

    r = np.random.default_rng(31)
    rows: list[tuple[str, dt.datetime, float, str]] = []
    t0 = dt.datetime(2024, 1, 1)
    for e in range(60):
        k = int(r.integers(8, 60))
        gaps = np.cumsum(r.exponential(30.0, k))
        level = r.normal(50, 15)
        for i in range(k):
            rows.append((f"M{e:03d}", t0 + dt.timedelta(hours=float(gaps[i])),
                         round(float(level + r.normal(0, 4)), 2),
                         str(r.choice(["ok", "ok", "ok", "low", "high"]))))
    df = pl.DataFrame(rows, schema=["meter", "read_at", "reading", "status"], orient="row")
    return _profiler(policy, seed=2, temporal={"time_col": "read_at", "entity_col": "meter"}
                     ).fit(df), df


def _series(policy: str) -> tuple[Any, Any]:
    """One made-up daily series of three years: a weekly pattern, a slow trend, a few
    spikes."""
    import datetime as dt

    import numpy as np
    import polars as pl

    r = np.random.default_rng(41)
    n = 3 * 365
    t = np.arange(n)
    y = 200 + 0.05 * t + 30 * (t % 7 >= 5) + r.normal(0, 8, n)
    y[r.choice(n, 6, replace=False)] *= 3
    df = pl.DataFrame({"day": pl.date_range(dt.date(2022, 1, 3),
                                            dt.date(2022, 1, 3) + dt.timedelta(days=n - 1),
                                            eager=True),
                       "visits": np.round(y).astype(np.int64)})
    return _profiler(policy, seed=3, temporal={"time_col": "day"}).fit(df), df


def _text_shapes(policy: str) -> tuple[Any, Any]:
    """Made-up contacts: an e-mail address, a web domain, a city written several ways (case,
    spaces), a code in two shapes (``AB-1234`` and ``AB1234``), a phone in two shapes, an
    amount. Equal counts on purpose: ties are where an unordered result shows."""
    import numpy as np
    import polars as pl

    r = np.random.default_rng(51)
    n = 3000
    syl = ["ka", "lo", "mi", "ne", "po", "ru", "sa", "ti", "vo", "ze"]

    def word() -> str:
        return "".join(syl[i] for i in r.integers(0, 10, int(r.integers(2, 4))))

    domains = [f"{word()}.{tld}" for tld in ("com", "net", "org") for _ in range(10)]
    domains += ["mailbox.example", "post.example"] * 2
    cities = {"Oslo": ["Oslo", "oslo", "OSLO", " Oslo"], "Lima": ["Lima", "lima", "LIMA"],
              "Faro": ["Faro", "faro"], "Nice": ["Nice", "nice", "NICE", "Nice "],
              "Rome": ["Rome", "rome"], "Kyiv": ["Kyiv", "kyiv", "KYIV"]}
    base = list(cities)
    city = []
    for i in range(n):
        c = base[i % len(base)]
        city.append(cities[c][int(r.integers(0, len(cities[c])))])
    dom = [domains[int(i)] for i in r.integers(0, len(domains), n)]
    email = [f"{word()}.{word()}{int(r.integers(1, 99))}@{d}" for d in dom]
    web = [f"www.{domains[int(i)]}" if r.random() < 0.5 else domains[int(i)]
           for i in r.integers(0, len(domains), n)]
    code = [(f"{chr(65 + i % 6)}{chr(66 + i % 5)}-{1000 + i % 300}" if i % 2
             else f"{chr(65 + i % 6)}{chr(66 + i % 5)}{1000 + i % 300}") for i in range(n)]
    phone = [(f"({200 + i % 50}) 555-{i % 997:04d}" if i % 3
              else f"{200 + i % 50}.555.{i % 997:04d}") for i in range(n)]
    df = pl.DataFrame({"email": email, "website": web, "city": city, "code": code,
                       "phone": phone,
                       "amount": np.round(r.gamma(2.0, 40.0, n), 2),
                       "segment": r.choice(["a", "b", "c", "d"], n)})
    return _profiler(policy, seed=4, name="made-up-contacts").fit(df), df


def _ties(policy: str) -> tuple[Any, Any]:
    """Made-up records built on equal counts, where an unordered result taken by position
    shows: two missing-value words on exactly as many rows, each in two spellings on equal
    rows; a label in several spellings on equal rows; a key whose attribute takes two values
    on equal rows on some keys; categories of equal counts; a code in two shapes of equal
    counts."""
    import numpy as np
    import polars as pl

    r = np.random.default_rng(61)
    n = 2400
    note = (["N/A"] * 60 + ["n/a"] * 60 + ["none"] * 60 + ["None"] * 60
            + [["red", "green", "blue", "grey", "black", "white"][i % 6]
               for i in range(n - 240)])
    city = (["Oslo", "oslo", "Lima", "LIMA", "Faro", "faro", "Nice", "NICE"] * (n // 8))
    keys = [f"K{i % 120:03d}" for i in range(n)]
    attr = []
    for i in range(n):
        k = i % 120
        attr.append(f"A{k % 7}" if k >= 30 else (f"A{k % 7}" if (i // 120) % 2 else
                                                  f"B{k % 5}"))
    df = pl.DataFrame({
        "note": r.permutation(np.array(note, dtype=object)).tolist(),
        "city": r.permutation(np.array(city, dtype=object)).tolist(),
        "key": keys, "attr": attr,
        "grade": ["a", "b", "c", "d", "e", "f"] * (n // 6),
        "code": [f"X{i % 400:04d}" if i % 2 else f"X-{i % 400:03d}" for i in range(n)],
        "x": np.round(r.normal(10, 3, n), 2),
        "y": r.integers(0, 6, n),
    })
    return _profiler(policy, seed=6, name="made-up-ties").fit(df), df


def _declared(policy: str) -> tuple[Any, Any]:
    """Made-up records with a column declared a constant whose two values hold equal rows,
    and a column declared a boolean whose second and third labels hold equal rows."""
    import numpy as np
    import polars as pl

    r = np.random.default_rng(71)
    n = 3000
    const = ["x"] * 1500 + ["y"] * 1500
    flag = ["yes"] * 2000 + ["no"] * 497 + ["maybe"] * 497 + ["n/k"] * 6
    df = pl.DataFrame({"site": r.permutation(np.array(const, dtype=object)).tolist(),
                       "flag": r.permutation(np.array(flag, dtype=object)).tolist(),
                       "x": np.round(r.normal(0, 1, n), 3),
                       "k": r.integers(0, 9, n)})
    return _profiler(policy, seed=7, name="made-up-declared",
                     overrides={"site": {"role": "constant"},
                                "flag": {"logical_type": "boolean"}}).fit(df), df


def _coordinate_entities(policy: str) -> tuple[Any, Any]:
    """Made-up readings at 50 stations and 40 depots, each with its own fixed latitude and
    longitude (two coordinate pairs that are attributes of an entity group)."""
    import numpy as np
    import polars as pl

    r = np.random.default_rng(81)
    n = 4000
    st = r.integers(0, 50, n)
    dp = r.integers(0, 40, n)
    slat, slon = r.uniform(40, 41, 50), r.uniform(-4, -3, 50)
    dlat, dlon = r.uniform(50, 51, 40), r.uniform(4, 5, 40)
    df = pl.DataFrame({"station_id": [f"ST{i:02d}" for i in st],
                       "station_lat": np.round(slat[st], 5), "station_lon": np.round(slon[st], 5),
                       "depot_id": [f"DP{i:02d}" for i in dp],
                       "depot_lat": np.round(dlat[dp], 5), "depot_lon": np.round(dlon[dp], 5),
                       "value": np.round(r.normal(10, 2, n), 2)})
    return _profiler(policy, seed=8, name="made-up-stations").fit(df), df


def _dates_text(policy: str) -> tuple[Any, Any]:
    """6,000 distinct dates written as text, each once: half as ``YYYY-MM-DD``, half as
    ``DD/MM/YYYY`` (counts all equal: which 5,000 the quality check probes is a tie)."""
    import datetime as dt

    import numpy as np
    import polars as pl

    r = np.random.default_rng(91)
    days = r.permutation(np.arange(6000))
    base = dt.date(2000, 1, 1)
    text = [((base + dt.timedelta(days=int(d))).strftime("%Y-%m-%d") if i % 2 else
             (base + dt.timedelta(days=int(d))).strftime("%d/%m/%Y"))
            for i, d in enumerate(days)]
    df = pl.DataFrame({"when": text, "x": np.round(r.normal(0, 1, 6000), 3)})
    return _profiler(policy, seed=9, name="made-up-dates").fit(df), df


def _panel_large(policy: str) -> tuple[Any, Any]:
    """300 made-up stores of 60 weeks (18,000 rows), levels apart, no spikes."""
    from datetime import date, timedelta

    import numpy as np
    import polars as pl

    r = np.random.default_rng(12)
    n_s, n_w = 300, 60
    stores = np.repeat([f"S{i:03d}" for i in range(n_s)], n_w)
    weeks = [date(2024, 1, 1) + timedelta(weeks=i) for i in range(n_w)] * n_s
    y = np.repeat(np.exp(r.normal(5, 0.4, n_s)), n_w) * np.exp(r.normal(0, 0.08, n_s * n_w))
    df = pl.DataFrame({"store": stores, "week": weeks, "sales": np.round(y, 2)})
    return _profiler(policy, seed=0, temporal={"time_col": "week", "entity_col": "store"}
                     ).fit(df), df


def _series_long(policy: str) -> tuple[Any, Any]:
    """One made-up hourly series of twelve years (about 105,000 steps), 1% of the hours
    missing, a daily and a weekly pattern."""
    import datetime as dt

    import numpy as np
    import polars as pl

    r = np.random.default_rng(42)
    n = 12 * 365 * 24
    t = np.arange(n)
    y = 100 + 20 * np.sin(2 * np.pi * t / 24) + 10 * (t // 24 % 7 >= 5) + r.normal(0, 4, n)
    keep = r.random(n) >= 0.01
    start = dt.datetime(2010, 1, 1)
    ts = pl.datetime_range(start, start + dt.timedelta(hours=n - 1), interval="1h", eager=True)
    df = pl.DataFrame({"hour": ts, "load": np.round(y, 2)}).filter(pl.Series(keep))
    return _profiler(policy, seed=10, temporal={"time_col": "hour"}).fit(df), df


def _duplicated(df: Any, frac: float, seed: int) -> Any:
    import numpy as np
    import polars as pl

    # (each sampled row three times more, at other values: groups of four rows, where the
    # order of a sum can show; a sum of two numbers does not depend on it)
    r = np.random.default_rng(seed)
    extra = df.sample(fraction=frac, seed=seed)
    num = [c for c, t in extra.schema.items() if t.is_float()]
    copies = [extra.with_columns(pl.col(c) * pl.Series(r.uniform(0.7, 1.3, extra.height))
                                 for c in num) for _ in range(3)]
    return pl.concat([df, *copies]).sort(df.columns[:2])


def _panel_dups(policy: str) -> tuple[Any, Any]:
    """The spikes panel with 20% of its (store, week) rows twice, the second at another
    value: the fit averages duplicate rows per (store, week) with a grouped mean."""
    _, df = _panel_spikes("research")
    df = _duplicated(df, 0.2, 13)
    return _profiler(policy, seed=0, temporal={"time_col": "week", "entity_col": "store"}
                     ).fit(df), df


def _series_dups(policy: str) -> tuple[Any, Any]:
    """The daily series with 20% of its days twice (another value): duplicate timestamps are
    averaged with a grouped mean."""
    import polars as pl

    _, df = _series("research")
    df = _duplicated(df.with_columns(pl.col("visits").cast(pl.Float64), pl.lit(0).alias("z")
                                     ).select("day", "z", "visits"), 0.2, 14).drop("z")
    return _profiler(policy, seed=3, temporal={"time_col": "day"}).fit(df), df


def _pseudonyms(policy: str) -> tuple[Any, Any]:
    _helpers()
    from test_pseudonym_columns import permits

    df = permits(6000)
    return _profiler(policy, seed=1, name="permits").fit(df), df


def _relational(policy: str) -> tuple[Any, Any]:
    """Made-up customers and their orders (one relationship)."""
    import numpy as np
    import polars as pl

    from ectype.relational import RelationalProfiler, RelationalSchema, Relationship

    rng = np.random.default_rng(3)
    n = 600
    seg = rng.choice(["basic", "plus", "premium"], size=n, p=[0.5, 0.3, 0.2])
    rate = np.select([seg == "basic", seg == "plus"], [1.0, 3.0], 6.0)
    income = np.exp(rng.normal(10.5, 0.5, n))
    customers = pl.DataFrame({"customer_id": np.arange(1, n + 1), "segment": seg,
                              "income": np.round(income, 2)})
    k = rng.poisson(rate)
    cid = np.repeat(np.arange(1, n + 1), k)
    m = cid.size
    orders = pl.DataFrame({"order_id": np.arange(1, m + 1), "customer_id": cid,
                           "amount": np.round(np.exp(rng.normal(3.5, 0.4, m)), 2),
                           "channel": rng.choice(["web", "store", "phone"], size=m)})
    schema = RelationalSchema(tables={"customers": "customer_id", "orders": "order_id"},
                              relationships=[Relationship(parent="customers",
                                                          parent_key="customer_id",
                                                          child="orders",
                                                          child_fk="customer_id")])
    tables = {"customers": customers, "orders": orders}
    return RelationalProfiler(schema, policy, seed=1).fit(tables), tables


JOINTS = ("chain_copula", "gaussian_copula", "independent", "gaussian_mixture_copula",
          "vine_copula", "forest_copula", "auto")
COMPAT = ("coordinates", "time_of_day", "identifiers", "single_columns", "near_copy",
          "replicate_weights", "entities_measured", "entities_wide_anchor", "entity_labels",
          "row_limit", "merged_structured")

CASES: dict[str, Any] = {"panel-spikes": _panel_spikes}
CASES.update({f"features-{j}": (lambda p, j=j: _features(j, p)) for j in JOINTS})
CASES["plain"] = _plain
CASES.update({c.replace("_", "-"): (lambda p, c=c: _compat(c, p)) for c in COMPAT})
CASES.update({
    "panel-retail": lambda p: _panel_named("retail_panel", "week", "store", p, n_stores=40,
                                           n_weeks=130),
    "panel-tickets": lambda p: _panel_named("tickets_panel", "day", "team", p, n_teams=30,
                                            n_days=120),
    "panel-branch": lambda p: _panel_named("branch_panel", "week", "branch", p, n_branches=40,
                                           n_weeks=60),
    "panel-irregular": _panel_irregular,
    "series": _series,
    "text-shapes": _text_shapes,
    "ties": _ties,
    "declared": _declared,
    "coordinate-entities": _coordinate_entities,
    "dates-text": _dates_text,
    "panel-large": _panel_large,
    "series-long": _series_long,
    "panel-dups": _panel_dups,
    "series-dups": _series_dups,
    "pseudonyms": _pseudonyms,
    "relational": _relational,
})


# ------------------------------------------------------------------------------ the child


def _flat(obj: Any, prefix: str, out: dict[str, Any]) -> None:
    if isinstance(obj, dict):
        if not obj:
            out[prefix] = {}
        for key, v in obj.items():
            _flat(v, f"{prefix}.{key}", out)
    elif isinstance(obj, list):
        if not obj:
            out[prefix] = []
        for i, v in enumerate(obj):
            _flat(v, f"{prefix}[{i}]", out)
    else:
        out[prefix] = obj


def flatten_file(data: bytes, prefix: str = "") -> dict[str, Any]:
    """Every member of a saved fingerprint (a zip file), flattened; see the module text."""
    out: dict[str, Any] = {}
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for member in sorted(zf.namelist()):
            raw = zf.read(member)
            key = prefix + ARRAY_HASH.sub(r"\1", member)
            if raw[:4] == b"PK\x03\x04":
                out.update(flatten_file(raw, key + "/"))
                continue
            if member.endswith(".json"):
                try:
                    _flat(json.loads(raw), key, out)
                    continue
                except (UnicodeDecodeError, json.JSONDecodeError):
                    pass
            out[key] = "sha256:" + hashlib.sha256(raw).hexdigest()
    return {k: v for k, v in out.items() if not CREATION.search(k)}


def _clean(text: str) -> str:
    return SECONDS.sub("<t>", CLOCK.sub("<clock>", text))


def _cli(argv: list[str]) -> str:
    from ectype.cli import main

    buf, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as e:
            code = e.code
        except Exception as e:  # noqa: BLE001 - the text of a failure is compared too
            return f"error {type(e).__name__}: {e}"
    return buf.getvalue() + f"\nexit {code}\n--- stderr\n" + err.getvalue()


def _texts(fp: Any, path: Path, src: Path, syn: Path, work: Path, relational: bool
           ) -> dict[str, str]:
    t: dict[str, str] = {}
    if relational:
        return t
    t["validate.generated"] = _cli(["validate", str(path), str(syn)])
    t["validate.source"] = _cli(["validate", str(path), str(src)])
    t["quality"] = _cli(["quality", str(path)])
    page, js = work / "page.html", work / "page.json"
    t["report.text"] = _cli(["report", str(path), "-o", str(page), "--json", str(js)])
    t["report.html"] = page.read_text(encoding="utf-8") if page.exists() else "<none>"
    t["report.json"] = js.read_text(encoding="utf-8") if js.exists() else "<none>"
    # what `ectype quality TABLE` prints (the analysis of the fit in memory, also where the
    # policy does not store it) and its local page of examples (`--details`)
    try:
        import polars as pl

        from ectype.cli import _quality_text
        from ectype.quality import details

        q = fp.quality
        t["quality.table"] = ("none" if q is None else _quality_text(q) + "\n" + json.dumps(
            q.to_dict(), indent=1, sort_keys=True, default=str))
        out = details(pl.read_parquet(src), fp, work / "details.html")
        t["quality.details"] = Path(out).read_text(encoding="utf-8")
    except Exception as e:  # noqa: BLE001 - the text of a failure is compared too
        t["quality.details"] = f"error {type(e).__name__}: {e}"
    return {k: _clean(v).replace(str(work), "<work>") for k, v in t.items()}


def child(case: str, policy: str, fits: int, out_dir: Path) -> int:
    import polars as pl

    import ectype

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "texts").mkdir(exist_ok=True)
    build = CASES[case]
    result: dict[str, Any] = {"case": case, "policy": policy, "threads": pl.thread_pool_size(),
                              "ectype": ectype.__file__, "version": ectype.__version__,
                              "hashseed": os.environ.get("PYTHONHASHSEED"), "fits": []}
    first: dict[str, Any] | None = None
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        work = Path(tmp)
        for i in range(fits):
            t0 = time.perf_counter()
            fp, source = build(policy)
            fit_s = time.perf_counter() - t0
            relational = isinstance(source, dict)
            path = work / ("fit.dfpr" if relational else "fit.dfp")
            fp.save(path)
            members = flatten_file(path.read_bytes())
            if relational:
                from ectype.relational import RelationalGenerator, validate_relational

                rows = RelationalGenerator(fp).generate(n_root=300, seed=GEN_SEED)
                rows_hash = hashlib.sha256(b"".join(
                    rows[k].write_csv().encode() for k in sorted(rows))).hexdigest()
                texts = {"validate.generated": _clean(
                    validate_relational(fp, rows, per_table=False).summary()),
                    "validate.source": _clean(
                    validate_relational(fp, source, per_table=False).summary())}
            else:
                gen = ectype.Generator.from_fingerprint(path).generate(GEN_ROWS, seed=GEN_SEED)
                rows_hash = hashlib.sha256(gen.write_csv().encode()).hexdigest()
                syn, src = work / "syn.parquet", work / "src.parquet"
                gen.write_parquet(syn)
                source.write_parquet(src)
                texts = _texts(fp, path, src, syn, work, relational)
            text_hash = {}
            for k, v in texts.items():
                h = hashlib.sha256(v.encode()).hexdigest()[:16]
                text_hash[k] = h
                f = out_dir / "texts" / f"{k}.{h}.txt"
                if not f.exists():
                    f.write_text(v, encoding="utf-8")
            entry: dict[str, Any] = {"fit_s": round(fit_s, 2), "rows": rows_hash,
                                     "texts": text_hash}
            if first is None:
                first = members
                entry["members"] = members
            else:
                entry["changed"] = {k: [first.get(k), members.get(k)]
                                    for k in first.keys() | members.keys()
                                    if first.get(k) != members.get(k)}
            result["fits"].append(entry)
            print(f"{case} {policy} fit {i}: {fit_s:.1f} s, {len(entry.get('changed', {}))} "
                  "members differ from fit 0", flush=True)
    (out_dir / "result.json").write_text(json.dumps(result, default=str), encoding="utf-8")
    return 0


# ----------------------------------------------------------------------------- the parent


def _env(threads: int, src: str | None) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONHASHSEED", None)
    for v in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "MKL_NUM_THREADS"):
        env[v] = str(threads)
    if src:
        env["PYTHONPATH"] = str(Path(src).resolve()).replace("\\", "/")
    return env


def _run_one(task: tuple[str, str, int, int], args: argparse.Namespace, out: Path
             ) -> tuple[tuple[str, str, int, int], int, str]:
    case, policy, threads, proc = task
    d = out / case / policy / f"t{threads}" / f"p{proc}"
    d.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "child", case, policy,
           str(args.fits), str(d)]
    try:
        done = subprocess.run(cmd, env=_env(threads, args.src), capture_output=True, text=True,
                              timeout=args.timeout, check=False)
        (d / "log.txt").write_text(done.stdout + "\n--- stderr\n" + done.stderr[-20000:],
                                   encoding="utf-8")
        return task, done.returncode, done.stderr[-400:]
    except subprocess.TimeoutExpired:
        (d / "log.txt").write_text("timeout\n", encoding="utf-8")
        return task, -9, "timeout"


def _fits_of(d: Path) -> list[dict[str, Any]] | None:
    """Every fit of every child under ``d`` (one case, policy and thread count), each as its
    full member dict, rows hash and text hashes."""
    fits = []
    for p in sorted(d.glob("p*/result.json")):
        res = json.loads(p.read_text(encoding="utf-8"))
        base: dict[str, Any] = {}
        for i, f in enumerate(res["fits"]):
            if i == 0:
                base = f["members"]
                members = dict(base)
            else:
                members = dict(base)
                for k, (_, new) in f["changed"].items():
                    if new is None:
                        members.pop(k, None)
                    else:
                        members[k] = new
            fits.append({"members": members, "rows": f["rows"], "texts": f["texts"],
                         "fit_s": f["fit_s"], "threads": res["threads"],
                         "where": f"{p.parent.name}/fit{i}"})
    return fits or None


def _differ(fits: list[dict[str, Any]]) -> dict[str, Any]:
    keys = set().union(*(f["members"] for f in fits))
    members = {}
    for k in sorted(keys):
        vals = [json.dumps(f["members"].get(k), default=str) for f in fits]
        if len(set(vals)) > 1:
            members[k] = sorted(set(vals))[:6]
    texts = {}
    for k in sorted(set().union(*(f["texts"] for f in fits))):
        hs = {f["texts"].get(k) for f in fits}
        if len(hs) > 1:
            texts[k] = sorted(str(h) for h in hs)
    return {"members": members, "rows": len({f["rows"] for f in fits}), "texts": texts}


def summarise(out: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    lines = []
    for case_dir in sorted(p for p in out.iterdir() if p.is_dir()):
        for pol_dir in sorted(p for p in case_dir.iterdir() if p.is_dir()):
            tdirs = sorted((p for p in pol_dir.iterdir() if p.is_dir()),
                           key=lambda p: int(p.name[1:]))
            low = None
            for td in tdirs:
                fits = _fits_of(td)
                key = f"{case_dir.name} {pol_dir.name} {td.name}"
                if not fits:
                    summary[key] = {"error": "no result"}
                    lines.append(f"{key}: NO RESULT (see {td}/p*/log.txt)")
                    continue
                d = _differ(fits)
                if low is None:
                    low = fits[0]
                vs = _differ([low, fits[0]])
                threads = sorted({f["threads"] for f in fits})
                d.update({"fits": len(fits), "threads_seen": threads,
                          "fit_s": round(sum(f["fit_s"] for f in fits) / len(fits), 2),
                          "against_lowest": {"members": sorted(vs["members"]),
                                             "rows": vs["rows"] > 1,
                                             "texts": sorted(vs["texts"])}})
                summary[key] = d
                verdict = ("SAME" if not d["members"] and d["rows"] == 1 and not d["texts"]
                           else "DIFFERS")
                lines.append(f"{key}: {verdict}  fits {len(fits)} (pool {threads}), "
                             f"{len(d['members'])} members differ, rows {d['rows']} distinct, "
                             f"texts differ {sorted(d['texts'])}; against lowest thread "
                             f"count: {len(vs['members'])} members, rows "
                             f"{'differ' if vs['rows'] > 1 else 'same'}, texts "
                             f"{sorted(vs['texts'])}; mean fit {d['fit_s']} s")
                for k, v in list(d["members"].items())[:40]:
                    lines.append(f"    {k}: {' | '.join(s[:60] for s in v)}")
                if len(d["members"]) > 40:
                    lines.append(f"    ... and {len(d['members']) - 40} more members")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def run(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = list(CASES) if args.cases == "all" else args.cases.split(",")
    unknown = [c for c in cases if c not in CASES]
    if unknown:
        raise SystemExit(f"unknown cases: {unknown}; see `list`")
    policies = args.policies.split(",")
    threads = [int(t) for t in args.threads.split(",")]
    jobs_at = dict(tuple(int(x) for x in part.split("=")) for part in
                   args.jobs_at.split(",") if part) if args.jobs_at else {}
    (out / "run.json").write_text(json.dumps({**vars(args), "python": sys.version,
                                              "started": time.strftime(
                                                  "%Y-%m-%dT%H:%M:%SZ", time.gmtime())}),
                                  encoding="utf-8")
    for t in threads:
        tasks = [(c, p, t, k) for c in cases for p in policies for k in range(args.procs)]
        width = jobs_at.get(t, args.jobs)
        t0 = time.time()
        with cf.ThreadPoolExecutor(max_workers=width) as ex:
            for task, code, err in ex.map(lambda x: _run_one(x, args, out), tasks):
                if code != 0:
                    print(f"{task}: exit {code}: {err.strip().splitlines()[-1:] if err else ''}",
                          flush=True)
        print(f"threads {t}: {len(tasks)} children, {width} at a time, "
              f"{time.time() - t0:.0f} s", flush=True)
    summarise(out)
    print((out / "summary.txt").read_text(encoding="utf-8"))
    return 0


def diff(args: argparse.Namespace) -> int:
    a, b = Path(args.a), Path(args.b)
    threads = {f"t{t}" for t in args.threads.split(",")}
    n_same = n_diff = 0
    for td in sorted(a.glob("*/*/t*")):
        if td.name not in threads:
            continue
        other = b / td.relative_to(a)
        fa, fb = _fits_of(td), (_fits_of(other) if other.exists() else None)
        if not fa or not fb:
            print(f"{td.relative_to(a)}: missing on one side")
            continue
        d = _differ([fa[0], fb[0]])
        same = not d["members"] and d["rows"] == 1 and not d["texts"]
        n_same += same
        n_diff += not same
        print(f"{td.relative_to(a)}: {'SAME' if same else 'DIFFERS'}  "
              f"{len(d['members'])} members, rows {'differ' if d['rows'] > 1 else 'same'}, "
              f"texts {sorted(d['texts'])}")
        for k, v in list(d["members"].items())[:20]:
            print(f"    {k}: {' | '.join(s[:60] for s in v)}")
    print(f"same {n_same}, differ {n_diff}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--threads", default="1,3,8,20")
    r.add_argument("--fits", type=int, default=4)
    r.add_argument("--procs", type=int, default=2)
    r.add_argument("--cases", default="all")
    r.add_argument("--policies", default=",".join(POLICIES))
    r.add_argument("--jobs", type=int, default=1, help="children at a time")
    r.add_argument("--jobs-at", default="", help="children at a time per thread count: 8=4,20=1")
    r.add_argument("--src", default=None)
    r.add_argument("--timeout", type=int, default=1800)
    c = sub.add_parser("child")
    c.add_argument("case")
    c.add_argument("policy")
    c.add_argument("fits", type=int)
    c.add_argument("out")
    s = sub.add_parser("summarise")
    s.add_argument("out")
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--threads", default="1,2,3")
    args = ap.parse_args(argv)
    if args.cmd == "list":
        print("\n".join(CASES))
        return 0
    if args.cmd == "child":
        return child(args.case, args.policy, args.fits, Path(args.out))
    if args.cmd == "summarise":
        summarise(Path(args.out))
        print((Path(args.out) / "summary.txt").read_text(encoding="utf-8"))
        return 0
    if args.cmd == "diff":
        return diff(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
