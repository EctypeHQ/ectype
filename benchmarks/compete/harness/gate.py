"""The benchmark gate: Ectype's rows of one pass against another (``run.py compare``).

The release process asks for it before every release: rerun Ectype's rows of the public
benchmark, compare with the previous release per dataset, and block the release when fidelity
regresses beyond seed noise or the worst-case membership-inference AUC rises.

How a difference is judged (also printed with every comparison):

* Runs are **paired by seed**. Seed ``s`` is the same train/holdout split in both passes, so
  the difference ``new - base`` on one seed is free of split noise.
* **Per dataset**, a difference is *beyond seed noise* when the new value is on the same side
  of the base value on every paired seed, with at least five of them. For two passes that
  really are the same, that happens by chance once in 16 (exact sign test, two-sided
  p = 2/32); five seeds cannot give stronger evidence. Anything else is *within seed noise*.
  When, on top of that, the two sets of seed values do not overlap at all, the line says so
  (``ranges apart``): the change is larger than the whole spread between seeds.
* **Overall**, the paired differences of all datasets are pooled (9 x 5 = 45 on the full
  benchmark) and judged by the same exact sign test at two-sided p < 0.05.
* Identical values are ties: they count for neither side.

The gate **fails** (exit code 1) when

* a fidelity metric (classifier AUC, quality score, utility) is worse beyond seed noise on any
  dataset or overall, or
* the worst-case membership-inference AUC rises at all. Worst case = the highest per-dataset
  mean over seeds; a value at or below 0.5 (chance) counts as 0.5.

Fit time and fingerprint size are printed with the same verdicts and never fail the gate.
Exit code 2 means the comparison could not be made in full (rows missing, failed or scored on
tables of different size); a gate that cannot see every run does not pass.

With five seeds and nine datasets there are 27 per-dataset fidelity verdicts. If every one of
them were a coin flip, about one in 32 would read "worse on every seed", so a single such line
with a small difference deserves a look before it deserves a changelog entry; the sizes are
printed for that reason.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from harness.results import load_rows
from harness.specs import DATASET_ORDER, is_ectype

EXIT_PASS, EXIT_FAIL, EXIT_INCOMPLETE = 0, 1, 2
MIN_SEEDS = 5            # fewer paired seeds cannot show a difference beyond noise
POOLED_ALPHA = 0.05
EPS = 1e-12


@dataclass(frozen=True)
class GateMetric:
    key: str
    label: str
    better: int                               # +1 higher is better, -1 lower is better
    fidelity: bool                            # a regression beyond noise fails the gate
    fmt: str = "{:.4f}"
    scale: float = 1.0
    clip: Callable[[float], float] | None = None


GATE_METRICS = (
    GateMetric("detection_auc", "classifier AUC", -1, True, clip=lambda v: max(v, 0.5)),
    GateMetric("quality_score", "quality score", +1, True),
    GateMetric("tstr", "utility (TSTR)", +1, True),
    GateMetric("mia_auc", "membership AUC", -1, False),
    GateMetric("fit_s", "fit time, s", -1, False, "{:.1f}"),
    GateMetric("artifact_bytes", "fingerprint, KB", -1, False, "{:.0f}", 1 / 1024),
)


def sign_test(pos: int, neg: int) -> float:
    """Exact two-sided sign-test p-value for ``pos`` positive and ``neg`` negative
    differences (ties already dropped)."""
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


@dataclass
class Verdict:
    n: int                    # paired runs
    base: float | None        # mean of the base values (paired runs only)
    new: float | None
    better: int = 0           # paired runs where new is better
    worse: int = 0
    p: float = 1.0
    beyond: bool = False      # beyond seed noise
    apart: bool = False       # the two sets of values do not overlap
    regressed: bool = False   # beyond noise, in the worse direction

    @property
    def diff(self) -> float | None:
        return None if self.base is None or self.new is None else self.new - self.base

    def words(self, pooled: bool) -> str:
        if self.n == 0:
            return "no paired runs"
        if self.better == 0 and self.worse == 0:
            return "identical"
        tally = f"better on {self.better}, worse on {self.worse} of {self.n}"
        if not pooled and self.n < MIN_SEEDS:
            return f"{tally}: too few seeds to judge"
        if not self.beyond:
            return f"{tally}: within seed noise" + (f" ({_p(self.p)})" if pooled else "")
        side = "WORSE" if self.regressed else "better"
        how = _p(self.p) if pooled else "every seed"
        return (f"{side} beyond seed noise ({tally}; {how}"
                + (", ranges apart" if self.apart else "") + ")")


def judge(base: list[float], new: list[float], metric: GateMetric, *, pooled: bool) -> Verdict:
    """``base[i]`` and ``new[i]`` are the two values of one paired run."""
    if not base:
        return Verdict(0, None, None)
    clip = metric.clip or (lambda v: v)
    diffs = [metric.better * (clip(n) - clip(b)) for b, n in zip(base, new, strict=True)]
    v = Verdict(len(base), sum(base) / len(base), sum(new) / len(new),
                better=sum(d > EPS for d in diffs), worse=sum(d < -EPS for d in diffs))
    v.p = sign_test(v.better, v.worse)
    if pooled:
        v.beyond = v.p < POOLED_ALPHA
    else:
        v.beyond = v.n >= MIN_SEEDS and max(v.better, v.worse) == v.n
        cb, cn = [clip(x) for x in base], [clip(x) for x in new]
        v.apart = v.beyond and (min(cn) > max(cb) or max(cn) < min(cb))
    v.regressed = v.beyond and v.worse > v.better
    return v


# ------------------------------------------------------------------------------- loading


def _side(origin: str, method: str, include_smoke: bool) -> dict[str, dict[int, dict]]:
    """``{dataset: {seed: row}}`` for one origin and method."""
    import polars as pl

    df = load_rows([origin])
    if df.height == 0:
        return {}
    df = df.filter(pl.col("method") == method)
    if not include_smoke:
        df = df.filter(pl.col("smoke").fill_null(0) == 0)
    out: dict[str, dict[int, dict]] = {}
    for r in df.iter_rows(named=True):
        out.setdefault(r["dataset"], {})[int(r["seed"])] = r
    return out


def ectype_methods(origin: str, include_smoke: bool = False) -> list[str]:
    import polars as pl

    df = load_rows([origin])
    if df.height == 0:
        return []
    if not include_smoke:
        df = df.filter(pl.col("smoke").fill_null(0) == 0)
    return sorted(m for m in set(df["method"].to_list()) if is_ectype(m))


def _count(rows: list[dict], key: str, none: str = "not recorded") -> str:
    c = Counter(none if r.get(key) in (None, "") else str(r[key]) for r in rows)
    return ", ".join(f"{k} ({n})" if len(c) > 1 else k for k, n in c.most_common())


def describe_side(name: str, origin: str, method: str, side: dict[str, dict[int, dict]]
                  ) -> list[str]:
    rows = [r for seeds in side.values() for r in seeds.values()]
    ok = [r for r in rows if r["status"] == "ok"]
    seeds = sorted({int(r["seed"]) for r in rows})
    out = [f"{name}: {origin} / {method}: {len(ok)} ok of {len(rows)} rows, "
           f"{len(side)} datasets, seeds {' '.join(map(str, seeds)) or '-'}"]
    if not ok:
        return out
    limited = sum(bool(r.get("joint_limited")) for r in ok)
    known = sum(r.get("joint_limited") is not None for r in ok)
    out.append(f"      fitted: {_count(ok, 'joint_kind')}; effort: {_count(ok, 'effort')}; "
               + (f"limited by the work budget: {limited} of {known} fits" if known
                  else "work budget: not recorded (engine before ADR-0015)"))
    out.append(f"      engine: source hash {_count(ok, 'ectype_src_hash')}; "
               f"commit {_count(ok, 'ectype_commit')}; src/ectype tree "
               f"{_count(ok, 'ectype_tree')}; call {_count(ok, 'impl')}")
    hw = Counter(str(r.get("hw_label") or "").split(": ", 1)[-1] for r in ok)
    out.append("      hardware: " + " | ".join(hw))
    out.append(f"      scored with: {_count(ok, 'eval_versions')}; rows finished "
               f"{min(str(r['finished_at']) for r in ok)} to "
               f"{max(str(r['finished_at']) for r in ok)}")
    return out


# ------------------------------------------------------------------------------ compare


def compare_pair(base_origin: str, base_method: str, new_origin: str, new_method: str,
                 include_smoke: bool = False, out: Callable[[str], Any] = print) -> int:
    """Print the comparison of one (origin, method) pair against another; return the exit
    code (``EXIT_PASS``, ``EXIT_FAIL`` or ``EXIT_INCOMPLETE``)."""
    base = _side(base_origin, base_method, include_smoke)
    new = _side(new_origin, new_method, include_smoke)
    out(f"== Benchmark gate: {new_origin}/{new_method} (new) against "
        f"{base_origin}/{base_method} (base)")
    for line in (describe_side("base", base_origin, base_method, base)
                 + describe_side("new ", new_origin, new_method, new)):
        out(line)
    problems: list[str] = []
    if not base or not new:
        out(f"GATE: INCOMPLETE: no rows for "
            f"{'the base' if not base else 'the new side'}; nothing was compared")
        return EXIT_INCOMPLETE

    def facts(side: dict, key: str) -> set:
        return {r.get(key) for s in side.values() for r in s.values() if r["status"] == "ok"}

    kb, kn = facts(base, "joint_kind"), facts(new, "joint_kind")
    if kb != kn:
        out(f"note: the two sides fitted different models (base: "
            f"{', '.join(sorted(map(str, kb)))}; new: {', '.join(sorted(map(str, kn)))}). "
            "This compares two models, not one model on two engines.")
    hb, hn = facts(base, "hw_label"), facts(new, "hw_label")
    if {str(h).split(": ", 1)[-1] for h in hb} != {str(h).split(": ", 1)[-1] for h in hn}:
        out("note: the two sides ran under different hardware or lane settings (above), so "
            "the fit times are not like for like.")
    eb, en = facts(base, "eval_versions") - {None}, facts(new, "eval_versions") - {None}
    if eb and en and eb != en:
        problems.append("the two sides were scored with different library versions")
    out("")
    out("Judged per dataset on the paired seeds: 'beyond seed noise' = better (or worse) on "
        f"every seed, at least {MIN_SEEDS}; overall on all paired runs pooled, exact sign "
        f"test, two-sided p < {POOLED_ALPHA}. diff = new - base. Lower is better for "
        "classifier AUC, membership AUC, fit time and fingerprint size.")

    datasets = [d for d in DATASET_ORDER if d in base or d in new]
    datasets += sorted((set(base) | set(new)) - set(datasets))
    pooled: dict[str, tuple[list[float], list[float]]] = {m.key: ([], []) for m in GATE_METRICS}
    means: dict[str, dict[str, tuple[float, float]]] = {m.key: {} for m in GATE_METRICS}
    kept: list[tuple[float, float]] = []
    failures: list[str] = []
    for d in datasets:
        b_rows, n_rows = base.get(d, {}), new.get(d, {})
        want = sorted(set(b_rows) | set(n_rows))
        seeds = []
        for s in want:
            rb, rn = b_rows.get(s), n_rows.get(s)
            for tag, r in (("base", rb), ("new", rn)):
                if r is None:
                    problems.append(f"{d} seed {s}: no {tag} row")
                elif r["status"] != "ok":
                    problems.append(f"{d} seed {s}: {tag} row has status {r['status']}")
                elif r.get("eval_errors"):
                    problems.append(f"{d} seed {s}: {tag} row has metric errors")
            if rb and rn and rb["status"] == "ok" and rn["status"] == "ok":
                if (rb["n_train"], rb["n_holdout"]) != (rn["n_train"], rn["n_holdout"]):
                    problems.append(
                        f"{d} seed {s}: different tables (base {rb['n_train']} train rows, "
                        f"new {rn['n_train']}); not paired")
                    continue
                seeds.append(s)
        if len(seeds) < MIN_SEEDS:
            problems.append(f"{d}: {len(seeds)} paired seeds, fewer than {MIN_SEEDS}")
        out("")
        some = next(iter(n_rows.values()), None) or next(iter(b_rows.values()))
        out(f"{d} ({len(seeds)} paired seeds: {' '.join(map(str, seeds)) or '-'}; "
            f"utility metric: {some.get('tstr_metric') or 'n/a'})")
        out(f"  {'':<18}{'base':>10}{'new':>10}{'diff':>10}  verdict")
        for m in GATE_METRICS:
            pairs = [(b_rows[s].get(m.key), n_rows[s].get(m.key)) for s in seeds]
            pairs = [(float(b) * m.scale, float(n) * m.scale) for b, n in pairs
                     if b is not None and n is not None]
            if len(pairs) < len(seeds):
                problems.append(f"{d}: {m.label} missing on "
                                f"{len(seeds) - len(pairs)} paired run(s)")
            bv, nv = [p[0] for p in pairs], [p[1] for p in pairs]
            v = judge(bv, nv, m, pooled=False)
            out(_line(m, v, pooled=False))
            pooled[m.key][0].extend(bv)
            pooled[m.key][1].extend(nv)
            if v.n:
                means[m.key][d] = (v.base, v.new)       # type: ignore[assignment]
            if m.fidelity and v.regressed:
                failures.append(f"{m.label} on {d}: {m.fmt.format(v.base)} to "
                                f"{m.fmt.format(v.new)}, worse on every seed"
                                + (", ranges apart" if v.apart else ""))
        tr = [(b_rows[s].get("tstr"), b_rows[s].get("trtr"), n_rows[s].get("tstr"),
               n_rows[s].get("trtr")) for s in seeds]
        tr = [t for t in tr if None not in t and t[1] and t[3]]
        if tr:
            kept.append((sum(t[0] for t in tr) / sum(t[1] for t in tr),
                         sum(t[2] for t in tr) / sum(t[3] for t in tr)))

    out("")
    n_pairs = len(pooled["quality_score"][0])
    out(f"overall ({len(means['quality_score'])} datasets, {n_pairs} paired runs; base and "
        "new are means over datasets of the per-dataset means)")
    out(f"  {'':<18}{'base':>10}{'new':>10}{'diff':>10}  verdict")
    for m in GATE_METRICS:
        v = judge(pooled[m.key][0], pooled[m.key][1], m, pooled=True)
        per = list(means[m.key].values())
        if per:
            v.base = sum(p[0] for p in per) / len(per)
            v.new = sum(p[1] for p in per) / len(per)
        out(_line(m, v, pooled=True))
        if m.fidelity and v.regressed:
            failures.append(f"{m.label} overall: {m.fmt.format(v.base)} to "
                            f"{m.fmt.format(v.new)}, worse on {v.worse} of {v.n} paired runs "
                            f"({_p(v.p)})")
    if kept:
        kb_, kn_ = (sum(k[i] for k in kept) / len(kept) for i in (0, 1))
        out(f"  {'utility kept':<18}{kb_:>10.4f}{kn_:>10.4f}{kn_ - kb_:>+10.4f}  "
            "TSTR / TRTR, mean over datasets (judged above as utility)")
    mia = means["mia_auc"]
    if mia:
        wb_d, wn_d = max(mia, key=lambda d: mia[d][0]), max(mia, key=lambda d: mia[d][1])
        wb, wn = mia[wb_d][0], mia[wn_d][1]
        rose = max(wn, 0.5) > max(wb, 0.5) + EPS
        out(f"  {'worst-case MIA':<18}{wb:>10.4f}{wn:>10.4f}{wn - wb:>+10.4f}  "
            + (f"RISES (base worst on {wb_d}, new worst on {wn_d})" if rose else
               f"does not rise (base worst on {wb_d}, new worst on {wn_d})"))
        if rose:
            v = judge(*_paired_values(base, new, wn_d, "mia_auc"), GATE_METRICS[3],
                      pooled=False)
            failures.append(f"worst-case membership AUC rises from {wb:.4f} ({wb_d}) to "
                            f"{wn:.4f} ({wn_d}); on {wn_d} the paired seeds say: "
                            f"{v.words(pooled=False)}")
    out("")
    for p in problems:
        out(f"INCOMPLETE: {p}")
    for f in failures:
        out(f"FAIL: {f}")
    if failures:
        out(f"GATE: FAIL ({len(failures)} finding{'s' if len(failures) != 1 else ''}"
            + (f"; also incomplete: {len(problems)} problem(s)" if problems else "") + ")")
        return EXIT_FAIL
    if problems:
        out(f"GATE: INCOMPLETE ({len(problems)} problem(s)): not a pass")
        return EXIT_INCOMPLETE
    out("GATE: PASS (no fidelity metric worse beyond seed noise; worst-case membership AUC "
        "does not rise)")
    return EXIT_PASS


def _paired_values(base: dict, new: dict, dataset: str, key: str
                   ) -> tuple[list[float], list[float]]:
    b, n = base.get(dataset, {}), new.get(dataset, {})
    seeds = [s for s in sorted(set(b) & set(n))
             if b[s].get(key) is not None and n[s].get(key) is not None]
    return [float(b[s][key]) for s in seeds], [float(n[s][key]) for s in seeds]


def _line(m: GateMetric, v: Verdict, *, pooled: bool) -> str:
    if v.base is None or v.new is None:
        return f"  {m.label:<18}{'-':>10}{'-':>10}{'-':>10}  {v.words(pooled)}"
    diff = m.fmt.replace("{:", "{:+").format(v.new - v.base)
    return (f"  {m.label:<18}{m.fmt.format(v.base):>10}{m.fmt.format(v.new):>10}{diff:>10}  "
            f"{v.words(pooled)}")


def run_gate(base_origin: str, new_origin: str, base_method: str | None,
             new_method: str | None, include_smoke: bool = False) -> int:
    """Compare one method pair, or (no method named) every Ectype method that has rows under
    the same name in both origins. The exit code is the worst of the comparisons."""
    if base_method or new_method:
        pairs = [(base_method or new_method, new_method or base_method)]
    else:
        common = [m for m in ectype_methods(base_origin, include_smoke)
                  if m in ectype_methods(new_origin, include_smoke)]
        if not common:
            print(f"no Ectype method has rows in both {base_origin!r} and {new_origin!r}; "
                  "name the two with --base-method and --new-method")
            return EXIT_INCOMPLETE
        pairs = [(m, m) for m in common]
    codes = []
    for i, (bm, nm) in enumerate(pairs):
        if i:
            print()
        codes.append(compare_pair(base_origin, str(bm), new_origin, str(nm), include_smoke))
    if len(codes) > 1:
        print()
        print("summary: " + "; ".join(
            f"{bm}: {('PASS', 'FAIL', 'INCOMPLETE')[c]}"
            for (bm, _), c in zip(pairs, codes, strict=True)))
    return EXIT_FAIL if EXIT_FAIL in codes else max(codes)
