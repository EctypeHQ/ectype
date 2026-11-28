"""Fit time of identifier formats, e-mail identifiers and stand-ins at scale (ADR-0019).

Builds a fabricated table with the column kinds of ``tests/integration/identifier_shapes_table.py``
(a ``CUST-`` key, one e-mail address per row, a power-law company with its phone, a sales rep,
a region, a plan and a spend) at ``--rows`` rows, fits it once with the engine on ``PYTHONPATH``
and prints the fit seconds and the seconds spent in the steps this ADR adds (from a profile of
the same fit). Every value is made up.

    PYTHONPATH=src python benchmarks/identifier_shapes_fit_time.py --rows 1000000 --cache t.parquet
"""

from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

_SYL = np.array(["ba", "ce", "di", "fo", "gu", "ha", "ke", "li", "mo", "nu", "pa", "re", "si",
                 "to", "vu", "wa", "ze", "lor", "ten", "mar", "vin", "sol", "dar", "kel"])
_PROVIDERS = np.array(["gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "icloud.com"])
_P_PROVIDERS = np.array([0.30, 0.12, 0.08, 0.06, 0.04])


def _words(r: np.random.Generator, n: int, lo: int, hi: int) -> pl.Series:
    k = r.integers(lo, hi, n)
    parts = [np.where(k > i, _SYL[r.integers(0, _SYL.size, n)], "") for i in range(hi - 1)]
    out = parts[0].astype(object)
    for p in parts[1:]:
        out = out + p
    return pl.Series(out.astype(str))


def make_table(n: int, seed: int = 7) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    k = max(9000, n // 5)                          # companies scale with the table
    w = 1.0 / np.arange(1, k + 1) ** 1.05
    who = r.choice(k, n, p=w / w.sum())
    names = _words(np.random.default_rng(1), k, 2, 5)
    companies = (names.str.to_titlecase() + " " + pl.Series(np.arange(k).astype(str))
                 + " Ltd").to_numpy()
    phones = np.array([f"({201 + i % 788}) {200 + (i // 788) % 799}-{i % 10000:04d}"
                       for i in range(k)])
    home = np.random.default_rng(99).integers(0, 5, k)
    region = np.where(r.random(n) < 0.8, home[who], r.integers(0, 5, n))
    plan = r.integers(0, 3, n)
    ids = np.sort(r.choice(np.arange(100, 100 + int(n * 1.15)), n, replace=False))
    first, last = _words(r, n, 2, 4), _words(r, n, 2, 5)
    sep = pl.Series(r.choice([".", "", "_"], n))
    digits = pl.Series(np.where(r.random(n) < 0.3, r.integers(1, 99, n).astype(str), ""))
    kind = r.random(n)
    provider = _PROVIDERS[r.choice(5, n, p=_P_PROVIDERS / _P_PROVIDERS.sum())]
    employer = np.char.add(_SYL[r.integers(0, _SYL.size, n)], "corp.com")
    small = np.char.add(np.char.add("d", r.integers(0, n // 4, n).astype(str)), ".org")
    domain = np.where(kind < 0.6, provider, np.where(kind < 0.85, employer, small))
    unique = pl.Series(np.arange(n).astype(str))
    email = first + sep + last + digits + "." + unique + "@" + pl.Series(domain)
    reps = _words(np.random.default_rng(2), 300, 2, 4).str.to_titlecase()
    rep_w = 1.0 / np.arange(1, 301) ** 0.8
    return pl.DataFrame({
        "customer_id": pl.Series(np.char.add("CUST-", np.char.zfill(ids.astype(str), 7))),
        "email": email,
        "company_name": companies[who],
        "company_phone": phones[who],
        "sales_rep_name": reps.to_numpy()[r.choice(300, n, p=rep_w / rep_w.sum())],
        "region": np.array(["north", "south", "east", "west", "central"])[region],
        "plan": np.array(["basic", "pro", "enterprise"])[plan],
        "annual_spend": np.round(r.lognormal(6.5 + 0.8 * plan, 0.6), 2),
    })


_STEPS = {
    "identifier formats (profiling.shapes.learn_formats)": ("shapes.py", "learn_formats"),
    "e-mail identifiers (profiling.shapes.email_spec)": ("shapes.py", "email_spec"),
    "pseudonymise (incl. pool tokens)": ("pseudonym.py", "pseudonymise"),
    "shape tokens (pseudonym._shape_tokens)": ("pseudonym.py", "_shape_tokens"),
    "identifier specs, all (profiler._identifier_spec)": ("profiler.py", "_identifier_spec"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--cache", default=None, help="parquet file to reuse the table from")
    ap.add_argument("--json", default=None)
    ap.add_argument("--profile", action="store_true", help="also time the steps (slower)")
    args = ap.parse_args()
    import ectype
    from ectype.profiler import Profiler

    print("ectype from", ectype.__file__, file=sys.stderr)
    cache = Path(args.cache) if args.cache else None
    if cache is not None and cache.exists():
        df = pl.read_parquet(cache)
    else:
        df = make_table(args.rows)
        if cache is not None:
            df.write_parquet(cache)
    prof = cProfile.Profile() if args.profile else None
    t0 = time.perf_counter()
    if prof is not None:
        prof.enable()
    fp = Profiler(seed=1, name="customers").fit(df)
    if prof is not None:
        prof.disable()
    total = time.perf_counter() - t0
    steps = {}
    if prof is not None:
        stats = pstats.Stats(prof)
        for label, (fname, func) in _STEPS.items():
            cum = [v[3] for k, v in stats.stats.items()  # type: ignore[attr-defined]
                   if k[0].replace("\\", "/").endswith(fname) and k[2] == func]
            steps[label] = round(max(cum), 2) if cum else 0.0
    out = {"rows": df.height, "fit_s": round(total, 1), "profiled": bool(prof),
           "steps_s": steps,
           "roles": {c.name: c.role.value for c in fp.manifest.columns}}
    print(json.dumps(out, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
