"""Head-to-head benchmark: Ectype vs established synthesizers (see docs/results/compete.md).

Run from anywhere with the compete venv (``benchmarks/compete/.venv``)::

    python benchmarks/compete/run.py prep                       # fetch datasets, make splits
    python benchmarks/compete/run.py run                        # local CPU-light lane (resumes)
    python benchmarks/compete/run.py status                     # progress of every lane
    python benchmarks/compete/run.py progress --origin remote3  # job statuses from the rows
    python benchmarks/compete/run.py report                     # docs/results/compete.md + SVG
    python benchmarks/compete/run.py compare --base remote2 --new remote3 \
        --base-method ectype-chain --new-method ectype          # the benchmark gate

Protocol per (dataset, seed): seeded 80/20 split; fit on train; generate len(train) rows;
score against the HOLDOUT with neutral metrics (SDMetrics QualityReport, LightGBM detection,
TSTR vs TRTR, the ectype privacy *attack* suite, plain DCR) plus fit/sample time and peak RSS.

Local defaults follow the shared-machine rules: 2 threads, below-normal priority, GPU hidden,
45-minute cap per run, one run at a time, and deep methods refused (they run on the remote
box, see ``remote/README.md``). ``run --smoke`` is a seconds-long end-to-end check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _lane_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--origin", default=None,
                    help="results namespace, one per pass: local (default), remote, remote2, "
                         "remote3, ...; with --smoke the default is smoke")
    ap.add_argument("--lane", default="cpu", help="lane name (own lock, log, status file)")
    ap.add_argument("--methods", nargs="+", default=["light"],
                    help="method names or groups. A method name means that one method "
                         "(ectype = the default alone). Groups: light (default), deep, "
                         "ectype-all (every Ectype method), ectype-final (the six of the "
                         "final pass), competitors, reference, all")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="dataset names, 'all', or a lane preset (gpu-a, gpu-b); "
                         "default all (smoke: adult)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="default 0 1 2 (smoke: 0)")
    ap.add_argument("--threads", type=int, default=2,
                    help="thread cap per worker (0 = no cap); default 2")
    ap.add_argument("--priority", choices=("below_normal", "normal"), default="below_normal")
    ap.add_argument("--timeout-min", type=float, default=45.0,
                    help="wall-clock cap per generation run in minutes (0 = none)")
    gpu = ap.add_mutually_exclusive_group()
    gpu.add_argument("--allow-gpu", action="store_true",
                     help="let deep methods see the GPU (never on the local machine)")
    gpu.add_argument("--no-gpu", action="store_true", help="hide the GPU (default)")
    ap.add_argument("--gpu-shared", type=int, default=0,
                    help="number of lanes sharing the GPU (recorded in each row)")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny training budgets, adult subsample, seed 0, origin 'smoke'")
    ap.add_argument("--max-rows", type=int, default=None,
                    help="subsample each table before splitting (smoke default 3000)")
    ap.add_argument("--retry-errors", action="store_true", help="re-run rows with status error")
    ap.add_argument("--retry-timeouts", action="store_true",
                    help="re-run rows with status timeout")
    ap.add_argument("--defer", nargs="+", default=[],
                    help="methods to run after every other job of the lane (e.g. arf)")
    ap.add_argument("--drop-synthetic", action="store_true",
                    help="delete each synthetic sample after scoring (default keeps them)")
    ap.add_argument("--allow-deep-local", action="store_true",
                    help="permit deep methods with origin 'local' (off by default: the local "
                         "machine's rules forbid long deep training runs)")


def cmd_run(args: argparse.Namespace) -> int:
    from harness.common import apply_env_caps, self_throttle

    origin = args.origin or ("smoke" if args.smoke else "local")
    allow_gpu = bool(args.allow_gpu) and not args.no_gpu
    apply_env_caps(args.threads, allow_gpu)
    self_throttle(args.threads, args.priority)

    from harness.common import LOGS_DIR
    from harness.lanes import Lane, LockHeld, acquire_lock, release_lock
    from harness.specs import METHODS, resolve_datasets, resolve_methods

    methods = resolve_methods(args.methods)
    if args.datasets is None:
        args.datasets = ["adult"] if args.smoke else ["all"]
    datasets = resolve_datasets(args.datasets)
    seeds = args.seeds if args.seeds is not None else ([0] if args.smoke else [0, 1, 2])
    max_rows = args.max_rows if args.max_rows is not None else (3000 if args.smoke else None)
    deep = [m for m in methods if METHODS[m].phase == "deep"]
    if deep and origin == "local" and not args.allow_deep_local:
        print(f"refusing to run deep methods ({', '.join(deep)}) locally: they run on the "
              "remote GPU box (benchmarks/compete/remote/README.md). Use --allow-deep-local "
              "only on a machine where long CPU/GPU training is allowed.", file=sys.stderr)
        return 2
    if allow_gpu and origin == "local":
        print("refusing --allow-gpu with origin 'local' (the local GPU is reserved)",
              file=sys.stderr)
        return 2
    locks = [LOGS_DIR / origin / f"lane-{args.lane}.lock"]
    if origin == "local":
        locks.append(LOGS_DIR / "local" / "ONE_RUN_AT_A_TIME.lock")
    try:
        for lock in locks:
            acquire_lock(lock)
    except LockHeld as exc:
        print(f"another orchestrator is running: {exc}", file=sys.stderr)
        return 3
    try:
        lane = Lane(origin=origin, lane=args.lane, methods=methods, datasets=datasets,
                    seeds=seeds, threads=args.threads, allow_gpu=allow_gpu,
                    gpu_shared=args.gpu_shared, priority=args.priority,
                    timeout_min=args.timeout_min, smoke=args.smoke, max_rows=max_rows,
                    retry_errors=args.retry_errors, retry_timeouts=args.retry_timeouts,
                    keep_synthetic=not args.drop_synthetic,
                    defer=resolve_methods(args.defer) if args.defer else [])
        return lane.run()
    finally:
        for lock in locks:
            release_lock(lock)


def cmd_prep(args: argparse.Namespace) -> int:
    from harness.common import apply_env_caps, self_throttle

    apply_env_caps(args.threads, False)
    self_throttle(args.threads, args.priority)
    from harness.data import ensure_split, load_table
    from harness.specs import resolve_datasets

    for name in resolve_datasets(args.datasets):
        df = load_table(name, max_rows=args.max_rows)
        for seed in args.seeds:
            tr, ho = ensure_split(name, seed, args.max_rows)
        print(f"[prep] {name}: {df.height} rows x {df.width} columns; splits for seeds "
              f"{args.seeds} in {tr.parent.parent}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    from harness.lanes import status

    origins = args.origin or ["local", "remote", "smoke"]
    for origin in origins:
        print(f"== origin {origin}")
        status(origin, args.tail)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from harness.report import build_report

    return build_report(origins=args.origins, doc=args.doc, include_smoke=args.include_smoke)


def cmd_finalize(args: argparse.Namespace) -> int:
    from harness.common import RESULTS_DIR
    from harness.lanes import finalize

    marker = Path(args.marker) if args.marker else (
        RESULTS_DIR / ("ALL_DONE" if args.origin == "remote" else f"ALL_DONE.{args.origin}"))
    return finalize(args.origin, args.lanes, marker)


def cmd_compare(args: argparse.Namespace) -> int:
    from harness.gate import run_gate

    return run_gate(args.base, args.new, args.base_method, args.new_method,
                    include_smoke=args.include_smoke)


def cmd_progress(args: argparse.Namespace) -> int:
    """Job statuses of one origin, read from its result rows (not from the lane logs): a
    dataset x method grid of ok / failed / missing seeds, the failed rows with their errors,
    and which engine and which scoring libraries the rows record. Exit code 0 only when every
    expected row is there, ok and free of metric errors, and the Ectype rows record one engine
    source hash."""
    from collections import Counter

    from harness.results import load_rows
    from harness.specs import is_ectype, resolve_datasets, resolve_methods

    df = load_rows([args.origin])
    rows = {(r["dataset"], r["method"], int(r["seed"])): r for r in df.iter_rows(named=True)}
    methods = (resolve_methods(args.methods) if args.methods
               else sorted({k[1] for k in rows}))
    datasets = resolve_datasets(args.datasets)
    seeds = args.seeds if args.seeds is not None else sorted({k[2] for k in rows})
    if not methods or not seeds:
        print(f"origin {args.origin}: no result rows yet")
        print("COMPLETE: no")
        return 1
    expected = len(datasets) * len(methods) * len(seeds)
    width = max(len(m) for m in methods) + 2
    print(f"origin {args.origin}: {len(rows)} rows on disk; expected {len(datasets)} datasets "
          f"x {len(methods)} methods x {len(seeds)} seeds "
          f"({' '.join(map(str, seeds))}) = {expected}")
    print("cell = ok seeds / expected seeds; then E failed, T timed out, M metric errors")
    print(f"{'dataset':<20}" + "".join(f"{m:>{width}}" for m in methods))
    totals: Counter = Counter()
    bad: list[str] = []
    for d in datasets:
        cells = []
        for m in methods:
            c: Counter = Counter()
            for sd in seeds:
                r = rows.get((d, m, sd))
                if r is None:
                    c["missing"] += 1
                    continue
                c[r["status"]] += 1
                if r["status"] != "ok":
                    last = " ".join(str(r.get("error") or "").strip().splitlines()[-1:])
                    bad.append(f"{r['status'].upper()}: {d} s{sd} {m} (lane {r.get('lane')}): "
                               f"{last[:240]}")
                elif r.get("eval_errors"):
                    c["metric_errors"] += 1
                    bad.append(f"METRIC ERRORS: {d} s{sd} {m}: "
                               f"{' '.join(str(r['eval_errors']).split())[:240]}")
            totals.update(c)
            cell = f"{c['ok']}/{len(seeds)}" + "".join(
                f" {c[k]}{t}" for k, t in (("error", "E"), ("timeout", "T"),
                                            ("metric_errors", "M")) if c[k])
            cells.append(f"{cell:>{width}}")
        print(f"{d:<20}" + "".join(cells))
    print(f"total: {totals['ok']} ok, {totals['error']} failed, {totals['timeout']} timed out, "
          f"{totals['missing']} not there yet, of {expected}; "
          f"{totals['metric_errors']} ok rows with metric errors")
    used = [r for (d, m, sd), r in rows.items()
            if d in datasets and m in methods and sd in seeds and r["status"] == "ok"]
    engine = [r for r in used if is_ectype(r["method"])]

    def tally(key: str) -> str:
        c = Counter("not recorded" if r.get(key) in (None, "") else str(r[key]) for r in engine)
        return ", ".join(f"{k} ({n})" for k, n in c.most_common()) or "no Ectype rows"

    print(f"engine source hash: {tally('ectype_src_hash')}")
    print(f"engine commit:      {tally('ectype_commit')}")
    print(f"src/ectype tree:    {tally('ectype_tree')}")
    fitted = Counter((r["method"], str(r.get("joint_kind")), r.get("effort") or "not recorded",
                      bool(r.get("joint_limited"))) for r in engine)
    for (m, kind, effort, limited), n in sorted(fitted.items()):
        print(f"fitted: {m}: {kind}, effort {effort}"
              + (", LIMITED by the work budget" if limited else "") + f" ({n})")
    for k, n in Counter(str(r.get("eval_versions") or "not recorded")
                        for r in used).most_common():
        print(f"scored with: {k} ({n})")
    if used:
        print(f"last row finished: {max(str(r.get('finished_at') or '') for r in used)}")
    for line in bad:
        print(line)
    builds = {r.get("ectype_src_hash") for r in engine}
    if len(builds) > 1:
        print(f"MIXED ENGINE: the Ectype rows record {len(builds)} source hashes; a pass "
              "must run one engine")
    complete = totals["ok"] == expected and not totals["metric_errors"] and len(builds) <= 1
    print("COMPLETE: " + ("yes, every expected row is there and ok" if complete else "no"))
    return 0 if complete else 1


def cmd_rows(args: argparse.Namespace) -> int:
    """One line per result row; with --check, fail unless every expected method has an ok
    row (ectype-forest is only expected when its joint is registered). ``--methods`` names
    the expected methods (default: every method of the harness)."""
    from harness.results import load_rows
    from harness.specs import METHODS, OPTIONAL_JOINTS, resolve_methods

    df = load_rows([args.origin])
    if df.height == 0:
        print(f"no result rows for origin {args.origin!r}")
        return 1 if args.check else 0
    df = df.sort(["dataset", "seed", "method"])

    def f(v: object, fmt: str = "{:.3f}") -> str:
        return fmt.format(v) if isinstance(v, (int, float)) else "-"

    if not args.check:
        print(f"{'dataset':<15}{'seed':>4}  {'method':<19}{'status':<8}{'fit_s':>8}"
              f"{'quality':>8}{'detect':>8}{'tstr':>7}{'trtr':>7}{'mia':>7}  gpu  "
              f"{'fitted':<32} note")
        for r in df.iter_rows(named=True):
            note = (r.get("error") or r.get("eval_errors") or r.get("conform_notes") or "")
            note = " ".join(str(note).split())[:90]
            fitted = ""
            if r.get("joint_kind"):
                fitted = (str(r["joint_kind"]) + (f"/{r['effort']}" if r.get("effort") else "")
                          + ("/limited" if r.get("joint_limited") else ""))
            print(f"{r['dataset']:<15}{r['seed']:>4}  {r['method']:<19}{r['status']:<8}"
                  f"{f(r.get('fit_s'), '{:.1f}'):>8}{f(r.get('quality_score')):>8}"
                  f"{f(r.get('detection_auc')):>8}{f(r.get('tstr')):>7}{f(r.get('trtr')):>7}"
                  f"{f(r.get('mia_auc')):>7}  {'yes' if r.get('gpu_used') else 'no ':<4} "
                  f"{fitted:<32} {note}")
        return 0
    bad = df.filter(df["status"] != "ok")
    present = set(df["method"].to_list())
    expected = (set(resolve_methods(args.methods)) if args.methods
                else set(METHODS) - set(OPTIONAL_JOINTS))
    missing = sorted(expected - present)
    for r in bad.iter_rows(named=True):
        print(f"NOT OK: {r['dataset']} s{r['seed']} {r['method']}: {r['status']}: "
              f"{' '.join(str(r.get('error') or '').split())[:300]}")
    if missing:
        print(f"MISSING: no row for {', '.join(missing)}")
    with_errors = df.filter(df["eval_errors"].is_not_null())
    for r in with_errors.iter_rows(named=True):
        print(f"METRIC ERRORS: {r['dataset']} s{r['seed']} {r['method']}: "
              f"{' '.join(str(r['eval_errors']).split())[:300]}")
    ok = bad.height == 0 and not missing and with_errors.height == 0
    print("SMOKE CHECK: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def cmd_probe(args: argparse.Namespace) -> int:
    from harness.specs import OPTIONAL_EFFORT, OPTIONAL_JOINTS

    if args.method in OPTIONAL_EFFORT:
        import inspect

        import ectype

        ok = "effort" in inspect.signature(ectype.Profiler.__init__).parameters
        print(f"Profiler(effort=...) available: {ok} (ectype {ectype.__version__})")
        return 0 if ok else 1
    if args.method in OPTIONAL_JOINTS:
        from ectype.models.base import JOINTS
        from ectype.plugins import load_builtin_plugins

        load_builtin_plugins()
        joint = OPTIONAL_JOINTS[args.method]
        ok = joint in JOINTS
        print(f"{joint} registered: {ok} (joints: {', '.join(JOINTS)})")
        return 0 if ok else 1
    return 0


def cmd_devset_run(args: argparse.Namespace) -> int:
    from harness.common import apply_env_caps, self_throttle

    apply_env_caps(args.threads, False)
    self_throttle(args.threads, args.priority)
    from harness import devset

    tables = devset.select(devset.load_registry(Path(args.registry)), args.tables)
    return devset.run_tables(
        tables=tables, root=devset.data_root(args.root),
        out=Path(args.out) if args.out else None, threads=args.threads,
        timeout_min=args.timeout_min, priority=args.priority, engine_src=args.engine_src,
        retry_failed=args.retry_failed, allow_mixed=args.allow_mixed_engine,
        split_seed=args.split_seed, generate_seed=args.generate_seed,
        failing_targets=Path(args.failing_targets) if args.failing_targets else None,
        keep_fingerprints=args.keep_fingerprints, unit_from=args.privacy_unit_from)


def _utf8_stdout() -> None:
    try:                                     # the Windows console defaults to a code page
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass


def cmd_devset_report(args: argparse.Namespace) -> int:
    from harness.devset_report import load_results, render_report

    _utf8_stdout()

    rows, bad = load_results(args.results)
    text = render_report(rows, source=Path(args.results).name, unreadable=bad)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        sys.stdout.write(text)
    return 0


def cmd_devset_compare(args: argparse.Namespace) -> int:
    from harness.devset_report import compare, load_results

    _utf8_stdout()
    base, _ = load_results(args.base)
    new, _ = load_results(args.new)
    text, code = compare(base, new, noise=args.noise, mia_tol=args.mia_tol,
                         base_name=Path(args.base).name, new_name=Path(args.new).name)
    sys.stdout.write(text)
    return code


def cmd_devset_tables(args: argparse.Namespace) -> int:
    import os

    from harness import devset

    tables = devset.select(devset.load_registry(Path(args.registry)), args.tables)
    raw = args.root or os.environ.get(devset.ROOT_ENV)
    return devset.list_tables(tables, Path(raw) if raw else None, args.verify)


def _devset_parser(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    from harness.devset_report import MIA_TOL, NOISE

    registry = str(HERE / "devset" / "tables.toml")
    p = sub.add_parser(
        "devset", help="the development set: default engine on 30 public tables",
        description="Measure the engine's default behaviour per table of the development "
                    "set (see benchmarks/compete/devset/README.md).")
    dsub = p.add_subparsers(dest="devset_cmd", required=True)
    r = dsub.add_parser("run", help="run every table (or --tables) in its own process; "
                                    "resumes: tables already in the results file are skipped")
    r.add_argument("--root", default=None,
                   help="data root (default: the ECTYPE_DEVSET_ROOT environment variable)")
    r.add_argument("--out", default=None,
                   help="results file (default results/devset/<version>-<source hash>.jsonl)")
    r.add_argument("--tables", nargs="+", default=None,
                   help="a subset: table ids or a part of one that matches a single table")
    r.add_argument("--registry", default=registry)
    r.add_argument("--threads", type=int, default=2,
                   help="thread cap per table process (0 = no cap); default 2")
    r.add_argument("--timeout-min", type=float, default=60.0,
                   help="wall-clock cap per table in minutes (0 = none); default 60")
    r.add_argument("--priority", choices=("below_normal", "normal"), default="below_normal")
    r.add_argument("--engine-src", default=None,
                   help="directory holding the ectype package to measure (sets PYTHONPATH "
                        "of the table processes; default: inherit this process's)")
    r.add_argument("--retry-failed", action="store_true",
                   help="run again tables whose last line is not ok")
    r.add_argument("--failing-targets", default=None, metavar="DIR",
                   help="also write each table's failing validation targets (family, columns, "
                        "the reference and candidate values the verdict used) and the kind "
                        "of every column's marginal to DIR/<table>.failing.json; off by "
                        "default, and the results lines are the same with it on or off")
    r.add_argument("--allow-mixed-engine", action="store_true",
                   help="append to a results file made by another engine source or protocol")
    r.add_argument("--split-seed", type=int, default=0,
                   help="shuffle seed of the split (protocol: 0; change only to measure "
                        "seed spread)")
    r.add_argument("--generate-seed", type=int, default=1,
                   help="generation seed (protocol: 1; change only to measure seed spread)")
    r.add_argument("--keep-fingerprints", default=None, metavar="DIR",
                   help="also save each table's fingerprint as DIR/<table>.dfp")
    r.add_argument("--privacy-unit-from", default=None, metavar="DIR",
                   help="protocol 0.4-R1, arm 'declared': declare as privacy unit the entity "
                        "of the first panel or event suggestion of DIR/<table>.dfp; tables "
                        "without one are recorded as not_in_arm")
    r.set_defaults(fn=cmd_devset_run)
    r = dsub.add_parser("report", help="Markdown page of one results file")
    r.add_argument("results")
    r.add_argument("--out", default=None, help="write the page here (default: stdout)")
    r.set_defaults(fn=cmd_devset_report)
    r = dsub.add_parser(
        "compare", help="per-table differences between two results files",
        description="Exit code 1 when a table newly fails or membership AUC rises beyond "
                    "--mia-tol on a table, 2 when the new file lacks tables of the base, "
                    "0 otherwise. The rule is printed with the output.")
    r.add_argument("--base", required=True, help="results file of the base engine")
    r.add_argument("--new", required=True, help="results file of the new engine")
    r.add_argument("--noise", type=float, default=NOISE,
                   help=f"classifier AUC difference that counts as a move (default {NOISE})")
    r.add_argument("--mia-tol", type=float, default=MIA_TOL,
                   help=f"membership AUC rise that fails (default {MIA_TOL})")
    r.set_defaults(fn=cmd_devset_compare)
    r = dsub.add_parser("tables", help="list the registry; with a data root, check the files")
    r.add_argument("--root", default=None)
    r.add_argument("--registry", default=registry)
    r.add_argument("--tables", nargs="+", default=None)
    r.add_argument("--verify", action="store_true", help="also check SHA-256 hashes")
    r.set_defaults(fn=cmd_devset_tables)
    r = dsub.add_parser("_one")
    r.add_argument("job")
    r.set_defaults(fn=lambda a: __import__("harness.devset", fromlist=["run_one"])
                   .run_one(Path(a.job)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="run one lane of jobs (resumable)")
    _lane_args(p)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("prep", help="fetch datasets and write the seeded splits")
    p.add_argument("--datasets", nargs="+", default=["all"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--priority", choices=("below_normal", "normal"), default="below_normal")
    p.set_defaults(fn=cmd_prep)
    p = sub.add_parser("status", help="done/total per lane and the last log lines")
    p.add_argument("--origin", nargs="+", default=None)
    p.add_argument("--tail", type=int, default=3)
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("report", help="write docs/results/compete.md and its SVG")
    p.add_argument("--origins", nargs="+", default=["local", "remote"],
                   help="passes to report, earliest first. Competitor rows: a later origin "
                        "replaces an earlier one per dataset, method and seed. Ectype rows: "
                        "all from the last origin that has any (one engine, never mixed). "
                        "The published report: --origins remote remote2 remote3")
    p.add_argument("--doc", default=None, help="output path (default docs/results/compete.md)")
    p.add_argument("--include-smoke", action="store_true",
                   help="testing only: also report smoke rows (use with --doc elsewhere)")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("rows", help="print result rows of one origin (--check: smoke check)")
    p.add_argument("--origin", default="smoke")
    p.add_argument("--check", action="store_true")
    p.add_argument("--methods", nargs="+", default=None,
                   help="with --check: the methods that must have an ok row (names or groups)")
    p.set_defaults(fn=cmd_rows)
    p = sub.add_parser("progress", help="job statuses of one origin, read from its result rows")
    p.add_argument("--origin", required=True)
    p.add_argument("--methods", nargs="+", default=None,
                   help="expected methods (names or groups, e.g. ectype-final); default: "
                        "the methods that have rows")
    p.add_argument("--datasets", nargs="+", default=["all"])
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help="expected seeds; default: the seeds that have rows")
    p.set_defaults(fn=cmd_progress)
    p = sub.add_parser(
        "compare", help="the benchmark gate: Ectype's rows of one pass against another",
        description="Per dataset and overall: classifier AUC, quality score, utility, "
                    "membership-inference AUC, fit time and fingerprint size of the base and "
                    "the new rows, and whether each difference exceeds seed noise. Exit code "
                    "1 when fidelity is worse beyond seed noise or the worst-case membership "
                    "AUC rises, 2 when rows are missing or failed, 0 otherwise. The rule is "
                    "printed with the output and documented in harness/gate.py.")
    p.add_argument("--base", required=True, help="origin of the base rows (e.g. remote2)")
    p.add_argument("--new", required=True, help="origin of the new rows (e.g. remote3)")
    p.add_argument("--base-method", default=None,
                   help="method in the base origin (default: the same as --new-method; with "
                        "neither, every Ectype method that has rows in both origins)")
    p.add_argument("--new-method", default=None, help="method in the new origin")
    p.add_argument("--include-smoke", action="store_true",
                   help="testing only: also compare smoke rows")
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("finalize", help="write the ALL_DONE marker once every lane finished")
    p.add_argument("--origin", default="remote")
    p.add_argument("--lanes", nargs="+", default=["cpu", "gpu-a", "gpu-b"])
    p.add_argument("--marker", default=None)
    p.set_defaults(fn=cmd_finalize)
    _devset_parser(sub)
    p = sub.add_parser("_gen")
    p.add_argument("job")
    p.set_defaults(fn=lambda a: __import__("harness.worker", fromlist=["run_gen"])
                   .run_gen(Path(a.job)))
    p = sub.add_parser("_eval")
    p.add_argument("job")
    p.set_defaults(fn=lambda a: __import__("harness.worker", fromlist=["run_eval"])
                   .run_eval(Path(a.job)))
    p = sub.add_parser("_probe")
    p.add_argument("method")
    p.set_defaults(fn=cmd_probe)
    args = ap.parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
