"""Probes of the below-minimum work (ADR-0031) on fabricated tables, for the rented machine.

    python benchmarks/tools/below_minimum_probes.py <probe> <out folder>

Probes (each writes ``<out>/<probe>.json`` or ``.txt``; no data is read):

- ``grid``: heavy-tailed counts (Zipf 2.0, Zipf 2.2, negative binomial (1, 0.1); 1,000 and 5,000
  rows; standard and strict; 20 tables each): raw / rank-only / reduced distinct counts, the
  chosen kind (``fit_marginal`` on the column alone) and the share of n generated rows above
  the source's 99th percentile.
- ``anatomy``: for every table of the grid's Zipf 2.2 cells that gets a finite support: its
  largest kept value, the source's rows above it (raw, rank-only), the stored share of the
  largest value against the source's share at it, the generated maximum against the source's
  q99, q99.9 and maximum, generated over source mean and sd.
- ``shares``: two rates mixed in one count column (the test
  ``test_count_family_must_fit_as_well_as_the_observed_shares``), 12 seeds: the kind, the
  generated share error at 0 to 5, the candidates' held-out log-likelihood and penalty.
- ``research``: content and generated-row hashes of ``research`` fits (count and mixed tables).
- ``fixtures``: fingerprint hashes of the count fixtures, the golden dataset (fitted as the
  golden test fits it) and the mixed-prone survey tables, both policies.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np

import ectype
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.profiling.univariate import fit_marginal
from ectype.rng import stream
from ectype.types import LogicalType

warnings.simplefilter("ignore")
DISC = ColumnSchema(name="k", logical_type=LogicalType.DISCRETE, physical_dtype="Int64",
                    integer_valued=True)
GEN = {"zipf2.0": lambda r, n: r.zipf(2.0, n), "zipf2.2": lambda r, n: r.zipf(2.2, n),
       "negbin1_0.1": lambda r, n: r.negative_binomial(1, 0.1, n)}


def _cells():
    for name in GEN:
        for n in (1000, 5000):
            for policy in ("standard", "strict"):
                yield name, n, policy


def grid():
    from ectype.fingerprint.disclosure import rank_only  # not in 0.3.0 and earlier

    out = []
    for name, n, policy in _cells():
        pol = resolve_policy(policy)
        m = pol.min_category_support
        for seed in range(20):
            x = GEN[name](stream(seed, f"band-{name}-{n}"), n).astype(float)
            r = rank_only(x, pol)
            sizes = np.sort(np.unique(r, return_counts=True)[1])
            red = int(sizes.size - np.searchsorted(np.cumsum(sizes), m - 1, side="right"))
            model, _ = fit_marginal(x, DISC, pol, stream(seed, "band-select"))
            s = model.sample(n, stream(seed, "band-sample"))
            q99 = float(np.quantile(x, 0.99))
            out.append(dict(dist=name, n=n, policy=policy, seed=seed,
                            raw=int(np.unique(x).size), rank=int(sizes.size), reduced=red,
                            kind=model.kind, beyond=float(np.mean(s > q99)),
                            src_beyond=float(np.mean(x > q99))))
    return out


def anatomy():
    from ectype.fingerprint.disclosure import rank_only  # not in 0.3.0 and earlier

    out = []
    for name, n, policy in _cells():
        if name != "zipf2.2":
            continue
        pol = resolve_policy(policy)
        for seed in range(20):
            x = GEN[name](stream(seed, f"band-{name}-{n}"), n).astype(float)
            model, _ = fit_marginal(x, DISC, pol, stream(seed, "band-select"))
            if model.kind != "discrete_empirical":
                continue
            r = rank_only(x, pol)
            s = model.sample(n, stream(seed, "band-sample"))
            v, p = model.values, model._pmf_normalized()
            top = float(v.max())
            q99, q999 = np.quantile(x, [0.99, 0.999])
            out.append(dict(dist=name, n=n, policy=policy, seed=seed, kept=v.tolist(),
                            largest=top, stored_share_largest=float(p[-1]),
                            source_share_at_largest=float(np.mean(x == top)),
                            source_share_at_or_above=float(np.mean(x >= top)),
                            above_raw=float(np.mean(x > top)), above_rank=float(np.mean(r > top)),
                            gen_max=float(s.max()), q99=float(q99), q999=float(q999),
                            src_max=float(x.max()), mean_ratio=float(s.mean() / x.mean()),
                            sd_ratio=float(s.std() / x.std())))
    return out


def shares():
    n_rows = 5000
    pol = resolve_policy("standard")

    def gen(r):
        return r.poisson(np.where(r.random(n_rows) < 0.03, 6.0, 1.2)).astype(float)

    out = []
    for seed in range(12):
        x = gen(stream(seed, "data"))
        model, diag = fit_marginal(x, DISC, pol, stream(seed, "select"))
        drawn = model.ppf((np.arange(100_000) + 0.5) / 100_000)
        c = diag["candidates"]
        out.append(dict(seed=seed, kind=model.kind,
                        share_error=[float(np.mean(drawn == v) - np.mean(x == v))
                                     for v in range(6)],
                        candidates={k: {f: c[k].get(f) for f in ("mean_loglik", "penalty",
                                                                 "n_parameters", "score",
                                                                 "violation", "passed")}
                                    for k in c}))
    return out


def fixtures():
    import polars as pl

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "g", str(root / "tests" / "statistical" / "test_golden.py"))
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    lines = []
    fx = {"poisson3_2000": lambda r: r.poisson(3, 2000),
          "poisson5_1000": lambda r: r.poisson(5, 1000),
          "negbin_2000": lambda r: r.negative_binomial(3, 0.5, 2000),
          "even_1000": lambda r: 2 * r.poisson(3, 1000),
          "small_ints_800": lambda r: r.integers(0, 8, 800)}
    for name, f in fx.items():
        for policy in ("standard", "strict"):
            r = np.random.default_rng(len(name))
            k = f(r)
            df = pl.DataFrame({"x": r.normal(100, 15, k.size), "k": k.astype(np.int64)})
            fp = ectype.Profiler(policy, seed=0).fit(df)
            lines.append(f"{name} {policy} {fp.manifest.model.marginals['k'].kind} "
                         f"{fp.content_hash()[:16]}")
    for policy in ("standard", "strict"):
        fp = ectype.Profiler(policy, seed=11, derived={"revenue": "quantity * unit_price"},
                             constraints=["unit_price > 0"], name="golden",
                             overrides={"quantity": {"logical_type": "discrete"}}
                             ).fit(g._dataset())
        kinds = {c: s.kind for c, s in fp.manifest.model.marginals.items()}
        lines.append(f"golden {policy} {kinds} {fp.content_hash()[:16]}")
    mk = {"cents": lambda r, n: np.round(r.lognormal(3, 0.5, n), 2),
          "zero_heavy": lambda r, n: np.where(r.random(n) < 0.7, 0, r.poisson(4, n) + 1),
          "hundreds": lambda r, n: 100 * np.round(r.lognormal(2, 0.6, n)),
          "days": lambda r, n: (19000 + np.round(r.normal(0, 200, n))).astype(np.int64)}
    for name, f in mk.items():
        for n in (150, 400):
            for policy in ("standard", "strict"):
                r = np.random.default_rng([n, 7, len(name)])
                v = f(r, n)
                col = (pl.Series(v.astype(np.int32)).cast(pl.Date) if name == "days"
                       else pl.Series(v))
                df = pl.DataFrame({"x": r.normal(100, 15, n), "v": col})
                fp = ectype.Profiler(policy, seed=0).fit(df)
                lines.append(f"{name} {n} {policy} {fp.manifest.model.marginals['v'].kind} "
                             f"{fp.content_hash()[:16]}")
    return lines


def research():
    """``research`` fits (count tables, as ``research_check`` of the fix tree, and the
    mixed-prone survey tables): one line per table, content hash and a hash of 500 generated
    rows (seed 3), and a combined hash."""
    import hashlib

    import polars as pl

    def draw(kind, r, n):
        if kind == "poisson":
            return r.poisson(5, n)
        if kind == "negbin":
            return r.negative_binomial(2, 0.25, n)
        if kind == "zero_heavy":
            return np.where(r.random(n) < 0.7, 0, r.poisson(4, n) + 1)
        return 2 * r.poisson(3, n)

    h, lines = hashlib.sha256(), []
    for n in (100, 400):
        for kind in ("poisson", "negbin", "zero_heavy", "even_only"):
            for seed in (0, 1):
                r = np.random.default_rng([n, seed, 13, len(kind)])
                df = pl.DataFrame({"x": r.normal(100, 15, n),
                                   "k": draw(kind, r, n).astype(np.int64)})
                fp = ectype.Profiler("research", seed=0).fit(df)
                out = ectype.Generator(fp).generate(500, seed=3)
                line = (f"{n} {kind} {seed} {fp.content_hash()} "
                        f"{hashlib.sha256(out.write_csv().encode()).hexdigest()[:16]}")
                h.update(line.encode())
                lines.append(line)
    lines.append(f"counts {h.hexdigest()}")
    mk = {"hundreds": lambda r, n: 100 * np.round(r.lognormal(2, 0.6, n)),
          "cents": lambda r, n: np.round(r.lognormal(3, 0.5, n), 2)}
    for name, f in mk.items():
        for n in (150, 400):
            r = np.random.default_rng([n, 7, len(name)])
            df = pl.DataFrame({"x": r.normal(100, 15, n), "v": f(r, n)})
            fp = ectype.Profiler("research", seed=0).fit(df)
            out = ectype.Generator(fp).generate(500, seed=3)
            line = (f"{name} {n} {fp.manifest.model.marginals['v'].kind} {fp.content_hash()} "
                    f"{hashlib.sha256(out.write_csv().encode()).hexdigest()[:16]}")
            h.update(line.encode())
            lines.append(line)
    lines.append(f"all {h.hexdigest()}")
    return lines


def main() -> None:
    probe, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    result = {"grid": grid, "anatomy": anatomy, "shares": shares, "fixtures": fixtures,
              "research": research}[probe]()
    if probe in ("fixtures", "research"):
        (out / f"{probe}.txt").write_text("\n".join(result) + "\n")
    else:
        (out / f"{probe}.json").write_text(json.dumps(result))
    print(probe, "done;", ectype.__file__)


if __name__ == "__main__":
    main()
