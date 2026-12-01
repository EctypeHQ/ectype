"""Where scipy's negative binomial quantile fails to return, and whether a fit lands there
(ADR-0031, the negative binomial's quantile). For the rented
machine only: every call that can hang runs in its own process under the shell's ``timeout``
(``benchmarks/tools/nbinom_ppf_grid.sh``), because the C call holds the interpreter's lock.

    python benchmarks/tools/nbinom_ppf_grid.py cases <out>            # the grid's (r, p, u)
    python benchmarks/tools/nbinom_ppf_grid.py call <idx> <r> <p> <u> <out>
    python benchmarks/tools/nbinom_ppf_grid.py collect <out>
    python benchmarks/tools/nbinom_ppf_grid.py columns <out>          # the column cases
    python benchmarks/tools/nbinom_ppf_grid.py column <case> <n> <policy> <out>

``call`` writes ``<out>/grid/<idx>.txt``: ``r p u ok seconds value cdf_at sf_at`` (the
quantile, ``P(X <= value)`` and ``P(X >= value)``); a call the shell's ``timeout`` stops writes
nothing and the shell script records ``timeout``. ``column`` fits a fabricated count column
with the engine on the path (an export of the tag, or a commit of the family) and prints, as
it goes, the plain negative binomial fit, the selected marginal and a whole fit with 200
generated rows, each with its seconds; a run the shell stops shows how far it came. No data
is read.
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

R_LOG = np.linspace(-6.0, 14.0, 21)
P_VALUES = ([10.0 ** -k for k in range(1, 21)] + [0.5, 0.9, 1 - 1e-3, 1 - 1e-6, 1 - 1e-9,
                                                   1 - 1e-12])
U_VALUES = [1e-12, 1e-9, 1e-6, 1e-3, 0.01, 0.5, 0.99, 1 - 1e-3, 1 - 1e-6, 1 - 1e-9,
            1 - 1e-12]


def cases(out: Path) -> None:
    lines, i = [], 0
    for lr in R_LOG:
        for p in P_VALUES:
            for u in U_VALUES:
                lines.append(f"{i} {math.exp(lr)!r} {p!r} {u!r}")
                i += 1
    (out / "grid_cases.txt").write_text("\n".join(lines) + "\n")
    print(len(lines), "cases")


def call(idx: str, r: str, p: str, u: str, out: Path) -> None:
    from scipy import stats

    rr, pp, uu = float(r), float(p), float(u)
    t0 = time.perf_counter()
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v = float(stats.nbinom.ppf(uu, rr, pp))
        sec = time.perf_counter() - t0
        c = float(stats.nbinom.cdf(v, rr, pp)) if math.isfinite(v) else float("nan")
        s = float(stats.nbinom.sf(v - 1.0, rr, pp)) if math.isfinite(v) else float("nan")
    (out / "grid" / f"{idx}.txt").write_text(
        f"{rr!r} {pp!r} {uu!r} ok {sec:.4f} {v!r} {c!r} {s!r}\n")


def collect(out: Path) -> None:
    cases_ = {}
    for line in (out / "grid_cases.txt").read_text().split("\n"):
        if line.strip():
            i, r, p, u = line.split()
            cases_[i] = (float(r), float(p), float(u))
    rows, hung, slow = [], [], []
    for i, (r, p, u) in cases_.items():
        f = out / "grid" / f"{i}.txt"
        status = (out / "grid" / f"{i}.status")
        st = status.read_text().strip() if status.exists() else ""
        if f.exists():
            parts = f.read_text().split()
            sec = float(parts[4])
            rows.append({"r": r, "p": p, "u": u, "status": "ok", "seconds": sec,
                         "value": float(parts[5]), "cdf_at": float(parts[6]),
                         "sf_at": float(parts[7])})
            if sec > 1.0:
                slow.append((r, p, u, sec))
        else:
            rows.append({"r": r, "p": p, "u": u, "status": st or "missing"})
            hung.append((r, p, u, st or "missing"))
    (out / "grid.json").write_text(json.dumps(rows))
    lines = [f"cases {len(rows)}, returned {len(rows) - len(hung)}, not returned {len(hung)}, "
             f"slow (> 1 s) {len(slow)}"]
    lines += [f"NOT RETURNED r={r:.6g} p={p:.6g} u={u!r} ({st})" for r, p, u, st in hung]
    lines += [f"SLOW r={r:.6g} p={p:.6g} u={u!r} {s:.2f} s" for r, p, u, s in slow]
    (out / "grid_summary.txt").write_text("\n".join(lines) + "\n")
    print(lines[0])


def _column(case: str, n: int) -> np.ndarray:
    r = np.random.default_rng([n, len(case), 31])
    if case == "two_piles":
        k = np.where(r.random(n) < 0.6, 0, 5000)
    elif case == "zero_and_amounts":
        k = np.where(r.random(n) < 0.7, 0, r.choice([1000, 2000, 5000, 10000], n))
    elif case == "zero_and_far_counts":
        k = np.where(r.random(n) < 0.5, 0, 40 + r.poisson(3, n))
    elif case == "big_amounts":
        k = np.where(r.random(n) < 0.8, 0, np.round(r.lognormal(12, 1, n)))
    elif case == "huge_amounts":
        k = np.where(r.random(n) < 0.9, 0, np.round(1e8 * (1 + r.random(n))))
    elif case == "cents_heavy":
        k = np.where(r.random(n) < 0.95, 0, np.round(r.lognormal(16, 2, n)))
    elif case == "extreme":
        k = np.where(r.random(n) < 0.99, 0, 10 ** 12)
    # the second set: many distinct huge values
    elif case == "huge_1pct":
        k = np.where(r.random(n) < 0.99, 0, r.integers(10 ** 12, 2 * 10 ** 12, n))
    elif case == "huge_10pct":
        k = np.where(r.random(n) < 0.90, 0, r.integers(10 ** 12, 2 * 10 ** 12, n))
    elif case == "big_5pct":
        k = np.where(r.random(n) < 0.95, 0, r.integers(10 ** 10, 10 ** 11, n))
    elif case == "huge_spread":
        k = np.where(r.random(n) < 0.99, 0, np.round(np.exp(r.uniform(20, 30, n))))
    elif case == "huge_all":
        k = r.integers(10 ** 12, 2 * 10 ** 12, n)
    else:
        raise SystemExit(f"unknown case {case}")
    return k.astype(np.int64)


COLUMN_CASES = ["two_piles", "zero_and_amounts", "zero_and_far_counts", "big_amounts",
                "huge_amounts", "cents_heavy", "extreme"]
COLUMN_CASES_2 = ["huge_1pct", "huge_10pct", "big_5pct", "huge_spread", "huge_all"]


def columns(out: Path, cases_: list[str] | None = None) -> None:
    lines = [f"{c} {n} {pol}" for c in (cases_ or COLUMN_CASES) for n in (2000, 20000)
             for pol in ("research", "standard", "strict")]
    (out / "column_cases.txt").write_text("\n".join(lines) + "\n")
    print(len(lines), "column cases")


def column(case: str, n: str, policy: str, out: Path) -> None:
    import polars as pl

    import ectype
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.fingerprint.schema import ColumnSchema
    from ectype.models.marginals import NegBinomMarginal
    from ectype.profiling.univariate import fit_marginal
    from ectype.rng import stream
    from ectype.types import LogicalType

    warnings.simplefilter("ignore")
    from scipy import stats as _st

    _ppf = _st.nbinom.ppf

    def logged_ppf(q, *args, **kw):
        # a call in the region where scipy may not return is printed before it is made
        pp = np.asarray(args[1] if len(args) > 1 else kw.get("p"), dtype=float)
        if pp.size and float(np.min(pp)) < 1e-9:
            qq = np.asarray(q, dtype=float)
            print(f"REGION_CALL u_min={float(np.min(qq))!r} u_max={float(np.max(qq))!r} "
                  f"r={float(np.min(np.asarray(args[0], dtype=float)))!r} "
                  f"p={float(np.min(pp))!r}", flush=True)
        return _ppf(q, *args, **kw)

    _st.nbinom.ppf = logged_ppf
    k = _column(case, int(n))
    pol = resolve_policy(policy)
    col = ColumnSchema(name="k", logical_type=LogicalType.DISCRETE, physical_dtype="Int64",
                       integer_valued=True)
    print("engine", ectype.__file__, flush=True)
    t0 = time.perf_counter()
    try:
        nb = NegBinomMarginal.fit(k.astype(float), column=col, policy=pol)
        print(f"plain_fit r={nb.r!r} mu={nb.mu!r} p={nb.p!r} shift={nb.shift!r} "
              f"{time.perf_counter() - t0:.2f}s", flush=True)
    except ValueError as exc:
        print(f"plain_fit rejected: {exc}", flush=True)
    t0 = time.perf_counter()
    model, diag = fit_marginal(k.astype(float), col, pol, stream(0, "select"))
    c = diag["candidates"].get("negbinom", {})
    print(f"select chosen={model.kind} negbinom_passed={c.get('passed')} "
          f"reasons={c.get('reject_reasons')} {time.perf_counter() - t0:.2f}s", flush=True)
    t0 = time.perf_counter()
    df = pl.DataFrame({"x": np.random.default_rng(1).normal(100, 15, int(n)), "k": k})
    fp = ectype.Profiler(policy, seed=0).fit(df)
    ectype.Generator(fp).generate(200, seed=1)
    print(f"profile kind={fp.manifest.model.marginals['k'].kind} "
          f"{time.perf_counter() - t0:.2f}s", flush=True)


def main() -> None:
    mode = sys.argv[1]
    if mode == "call":
        call(*sys.argv[2:6], Path(sys.argv[6]))
    elif mode == "column":
        column(sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5]))
    else:
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=True)
        if mode == "columns2":
            columns(out, COLUMN_CASES_2)
        else:
            {"cases": cases, "collect": collect, "columns": columns}[mode](out)


if __name__ == "__main__":
    main()
