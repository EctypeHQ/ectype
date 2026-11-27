"""Lane orchestrator: run (seed, dataset, method) jobs one at a time, resumably.

A lane is one sequential process with its own lock, log and status file. Per job:

1. the seeded 80/20 split (``data.ensure_split``);
2. ``gen`` in a throttled subprocess of the method's venv, killed (whole process tree) after
   ``--timeout-min`` (0 = no limit), peak RSS polled across the tree;
3. ``eval`` in a throttled subprocess of the main venv, which writes the result row.

A timeout or a failure is written as a result row (status ``timeout`` / ``error``); finished
rows are skipped on the next run. Methods unavailable in this environment write no row, so a
later run picks them up once they exist (e.g. ``ectype-forest``).

Logs: ``logs/<origin>/lane-<lane>.log`` (one line per job), ``.status.json`` (heartbeat) and
``runs/<dataset>__<method>__s<seed>.{gen,eval}.log`` (worker output).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from harness.common import (
    COMPETE_DIR,
    LOGS_DIR,
    WORK_DIR,
    atomic_write_json,
    child_env,
    hardware,
    now_iso,
    popen_kwargs,
    read_json,
    venv_python,
)
from harness.specs import METHODS, OPTIONAL_EFFORT, OPTIONAL_JOINTS

RUN_PY = COMPETE_DIR / "run.py"
EVAL_TIMEOUT_S = 3 * 3600
PROBE_TTL_S = 600


class LockHeld(RuntimeError):
    pass


def _pid_alive(pid: int) -> bool:
    try:
        import psutil

        if not psutil.pid_exists(pid):
            return False
        cmd = " ".join(psutil.Process(pid).cmdline())
        return "run.py" in cmd
    except Exception:  # noqa: BLE001
        return False


def acquire_lock(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            pid = int(read_json(path).get("pid", 0))
        except Exception:  # noqa: BLE001
            pid = 0
        if pid and pid != os.getpid() and _pid_alive(pid):
            raise LockHeld(f"{path.name} is held by running process {pid}")
    atomic_write_json(path, {"pid": os.getpid(), "since": now_iso(), "argv": sys.argv})


def release_lock(path: Path) -> None:
    try:
        if path.exists() and int(read_json(path).get("pid", 0)) == os.getpid():
            path.unlink()
    except Exception:  # noqa: BLE001
        pass


def method_env(method: str) -> str | None:
    """Which venv runs ``method`` here, or None when it cannot run in this checkout."""
    spec = METHODS[method]
    if spec.env == "synthcity":
        if venv_python("synthcity").exists():
            return "synthcity"
        return "main" if method == "arf" else None     # arf falls back to arfpy
    return "main"


def _tree_rss_mb(proc: Any) -> float:
    total = 0.0
    try:
        procs = [proc, *proc.children(recursive=True)]
    except Exception:  # noqa: BLE001
        return 0.0
    for p in procs:
        try:
            total += p.memory_info().rss
        except Exception:  # noqa: BLE001
            continue
    return total / 2**20


def _kill_tree(pid: int) -> None:
    import psutil

    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    procs = [*parent.children(recursive=True), parent]
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=30)


def run_worker(python: Path, args: list[str], *, log_path: Path, threads: int, allow_gpu: bool,
               priority: str, timeout_s: float | None) -> tuple[str, int | None, float, float]:
    """Run a worker; return (outcome, exit code, wall seconds, polled peak tree RSS in MB)."""
    import psutil

    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(python), "-X", "utf8", str(RUN_PY), *args]
    t0 = time.monotonic()
    peak = 0.0
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n===== {now_iso()} {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=str(COMPETE_DIR), stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env=child_env(threads, allow_gpu),
                                **popen_kwargs(priority))
        try:
            ps = psutil.Process(proc.pid)
        except psutil.NoSuchProcess:
            ps = None
        while True:
            try:
                code = proc.wait(timeout=1.0)
                break
            except subprocess.TimeoutExpired:
                if ps is not None:
                    peak = max(peak, _tree_rss_mb(ps))
                if timeout_s and time.monotonic() - t0 > timeout_s:
                    _kill_tree(proc.pid)
                    try:
                        proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        pass
                    log.write(f"\n===== {now_iso()} killed after {timeout_s:.0f}s (timeout)\n")
                    return "timeout", None, time.monotonic() - t0, peak
    return "exited", code, time.monotonic() - t0, peak


class Lane:
    def __init__(self, *, origin: str, lane: str, methods: list[str], datasets: list[str],
                 seeds: list[int], threads: int, allow_gpu: bool, gpu_shared: int,
                 priority: str, timeout_min: float, smoke: bool, max_rows: int | None,
                 retry_errors: bool, retry_timeouts: bool, keep_synthetic: bool,
                 defer: list[str] | None = None) -> None:
        self.origin, self.lane = origin, lane
        self.methods, self.datasets, self.seeds = methods, datasets, seeds
        self.defer = [m for m in (defer or []) if m in methods]
        self.threads, self.allow_gpu, self.gpu_shared = threads, allow_gpu, gpu_shared
        self.priority, self.timeout_min = priority, timeout_min
        self.smoke, self.max_rows = smoke, max_rows
        self.retry_errors, self.retry_timeouts = retry_errors, retry_timeouts
        self.keep_synthetic = keep_synthetic
        self.logs = LOGS_DIR / origin
        self.log_path = self.logs / f"lane-{lane}.log"
        self.status_path = self.logs / f"lane-{lane}.status.json"
        self.run_id = f"{origin}-{lane}-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.hw = hardware(origin=origin, lane=lane, threads=threads, allow_gpu=allow_gpu,
                           gpu_shared=gpu_shared, priority=priority, timeout_min=timeout_min)
        self.counts: dict[str, int] = {}
        self._probe: dict[str, tuple[float, bool, str]] = {}

    # --------------------------------------------------------------------------- plumbing
    def say(self, msg: str) -> None:
        line = f"{now_iso()} [{self.origin}/{self.lane}] {msg}"
        print(line, flush=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def jobs(self) -> list[tuple[int, str, str]]:
        """Seed-major order, so every dataset gets seed 0 first. Within each seed the
        ``defer`` methods follow all the others."""
        fast = [m for m in self.methods if m not in self.defer]
        slow = [m for m in self.methods if m in self.defer]
        return [(s, d, m) for s in self.seeds
                for group in (fast, slow) for d in self.datasets for m in group]

    def heartbeat(self, total: int, done: int, current: dict[str, Any] | None,
                  finished: bool = False) -> None:
        atomic_write_json(self.status_path, {
            "origin": self.origin, "lane": self.lane, "pid": os.getpid(), "run_id": self.run_id,
            "total": total, "done": done, "counts": self.counts, "current": current,
            "methods": self.methods, "datasets": self.datasets, "seeds": self.seeds,
            "threads": self.threads, "allow_gpu": self.allow_gpu,
            "timeout_min": self.timeout_min, "smoke": self.smoke,
            "updated_at": now_iso(), "finished": finished, "hardware": self.hw["hw_label"]})

    def probe(self, method: str) -> tuple[bool, str]:
        """Availability check run in a subprocess: the joint models and the ``effort`` setting
        depend on the engine checkout under test."""
        hit = self._probe.get(method)
        if hit and time.monotonic() - hit[0] < PROBE_TTL_S:
            return hit[1], hit[2]
        env = method_env(method)
        if env is None:
            res = (False, "venv for this method is not installed")
        elif method not in OPTIONAL_JOINTS and method not in OPTIONAL_EFFORT:
            res = (True, "")
        else:
            out = subprocess.run(
                [str(venv_python("main")), "-X", "utf8", str(RUN_PY), "_probe", method],
                cwd=str(COMPETE_DIR), capture_output=True, text=True, timeout=600,
                env=child_env(self.threads, False), **popen_kwargs(self.priority))
            res = (out.returncode == 0, (out.stdout + out.stderr).strip()[-300:])
        self._probe[method] = (time.monotonic(), res[0], res[1])
        return res

    # ------------------------------------------------------------------------------- run
    def base_row(self, dataset: str, method: str, seed: int, n_train: int, n_holdout: int,
                 n_columns: int) -> dict[str, Any]:
        spec = METHODS[method]
        return {
            "dataset": dataset, "method": method, "seed": seed, "origin": self.origin,
            "run_id": self.run_id, "method_label": spec.label, "n_train": n_train,
            "n_holdout": n_holdout, "n_columns": n_columns, "smoke": int(self.smoke),
            "params": None, **self.hw,
        }

    def run(self) -> int:
        from harness.results import read_row_status, result_path

        jobs = self.jobs()
        total = len(jobs)
        self.say(f"start: {total} jobs; methods={','.join(self.methods)} "
                 f"datasets={','.join(self.datasets)} seeds={self.seeds} "
                 f"threads={self.threads or 'all'} gpu={'yes' if self.allow_gpu else 'no'} "
                 f"timeout={self.timeout_min or 'none'} min; {self.hw['hw_label']}")
        self.done = 0
        for i, (seed, dataset, method) in enumerate(jobs, 1):
            res_p = result_path(self.origin, dataset, method, seed)
            status = read_row_status(res_p) if res_p.exists() else None
            if status is not None and not ((status == "error" and self.retry_errors)
                                           or (status == "timeout" and self.retry_timeouts)):
                self.done += 1
                self._count_done(status)
                continue
            tag = f"({i}/{total}) {dataset} s{seed} {method}"
            try:
                self._job(tag, total, seed, dataset, method, res_p)
            except Exception as exc:  # noqa: BLE001 - one broken job must not stop the lane
                import traceback

                from harness.results import write_row

                err = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
                self.say(f"{tag}: ERROR in the orchestrator ({type(exc).__name__}: {exc})")
                try:
                    row = self.base_row(dataset, method, seed, 0, 0, 0)
                    row.update(lane=self.lane, status="error", finished_at=now_iso(),
                               error="orchestrator: " + err[-3000:])
                    write_row(row, res_p)
                    self.done += 1
                    self._count_done("error")
                except Exception:  # noqa: BLE001
                    pass
            self.heartbeat(total, self.done, None)
        self.heartbeat(total, self.done, None, finished=True)
        self.say(f"finished: {self.done}/{total} rows present; counts {self.counts}")
        return 0

    def _job(self, tag: str, total: int, seed: int, dataset: str, method: str,
             res_p: Path) -> None:
        """Split, generate (timed, capped), evaluate; always ends with a row or a skip."""
        import polars as pl

        from harness.data import ensure_split
        from harness.methods import method_params
        from harness.results import read_row_status, write_row
        from harness.worker import gen_fields

        ok, why = self.probe(method)
        if not ok:
            self.counts["unavailable"] = self.counts.get("unavailable", 0) + 1
            self.say(f"{tag}: skipped, unavailable ({why.splitlines()[-1] if why else 'n/a'})")
            return
        env = method_env(method) or "main"
        current = {"dataset": dataset, "method": method, "seed": seed, "step": "split",
                   "since": now_iso()}
        self.heartbeat(total, self.done, current)
        train_p, hold_p = ensure_split(dataset, seed, self.max_rows)
        n_train = pl.scan_parquet(train_p).select(pl.len()).collect().item()
        n_hold = pl.scan_parquet(hold_p).select(pl.len()).collect().item()
        n_cols = pl.scan_parquet(train_p).collect_schema().len()
        key = f"{dataset}__{method}__s{seed}"
        synth_dir = WORK_DIR / "synth" / self.origin / dataset
        synth_p = synth_dir / f"{method}__s{seed}.parquet"
        meta_p = synth_dir / f"{method}__s{seed}.json"
        workdir = WORK_DIR / "runs" / self.origin / dataset / f"{method}__s{seed}"
        params = method_params(method, self.smoke)
        row = self.base_row(dataset, method, seed, n_train, n_hold, n_cols)
        row.update(params=params or None, started_at=now_iso(), lane=self.lane)
        jobfile = self.logs / "jobs" / f"{key}.json"
        job = {"method": method, "dataset": dataset, "seed": seed, "n": n_train,
               "train": str(train_p), "holdout": str(hold_p), "synthetic": str(synth_p),
               "meta": str(meta_p), "workdir": str(workdir), "env": env,
               "threads": self.threads, "priority": self.priority,
               "allow_gpu": self.allow_gpu and METHODS[method].phase == "deep",
               "smoke": self.smoke, "params": params, "result": str(res_p), "row": row}
        atomic_write_json(jobfile, job)

        reuse = False
        if synth_p.exists() and meta_p.exists():
            try:
                reuse = read_json(meta_p).get("status") == "ok"
            except Exception:  # noqa: BLE001
                reuse = False
        if reuse:
            gen_wall = float(read_json(meta_p).get("gen_wall_s") or 0.0)
        else:
            for p in (synth_p, meta_p):
                p.unlink(missing_ok=True)
            shutil.rmtree(workdir, ignore_errors=True)
            current["step"] = "gen"
            self.heartbeat(total, self.done, current)
            timeout_s = self.timeout_min * 60 if self.timeout_min > 0 else None
            outcome, code, wall, peak = run_worker(
                venv_python(env), ["_gen", str(jobfile)],
                log_path=self.logs / "runs" / f"{key}.gen.log", threads=self.threads,
                allow_gpu=job["allow_gpu"], priority=self.priority, timeout_s=timeout_s)
            if outcome == "timeout":
                row.update(status="timeout", gen_wall_s=wall, peak_rss_mb=peak or None,
                           error=f"generation exceeded the {self.timeout_min:g}-minute cap",
                           finished_at=now_iso())
                write_row(row, res_p)
                self._count_done("timeout")
                self.done += 1
                shutil.rmtree(workdir, ignore_errors=True)
                self.say(f"{tag}: TIMEOUT after {wall / 60:.1f} min")
                return
            meta = read_json(meta_p) if meta_p.exists() else {
                "status": "error", "error": f"worker exited with code {code} and no meta"}
            meta["gen_wall_s"] = wall
            meta["gen_peak_rss_mb"] = max(peak, float(meta.get("peak_rss_mb") or 0.0)) or None
            atomic_write_json(meta_p, meta)
            if meta.get("status") == "unavailable":
                self.counts["unavailable"] = self.counts.get("unavailable", 0) + 1
                self._probe[method] = (time.monotonic(), False, str(meta.get("error")))
                self.say(f"{tag}: skipped, unavailable ({meta.get('error')})")
                return
            if meta.get("status") != "ok":
                row.update(gen_fields(meta))
                row.update(status="error", gen_wall_s=wall,
                           error="generation: " + str(meta.get("error"))[-3000:],
                           finished_at=now_iso())
                write_row(row, res_p)
                self._count_done("error")
                self.done += 1
                last = str(meta.get("error", "")).strip().splitlines()
                self.say(f"{tag}: ERROR in generation "
                         f"({last[-1][:200] if last else 'no message'})")
                return
            gen_wall = wall
        row["gen_wall_s"] = gen_wall
        job["row"] = row
        atomic_write_json(jobfile, job)
        current["step"] = "eval"
        self.heartbeat(total, self.done, current)
        outcome, code, wall, _ = run_worker(
            venv_python("main"), ["_eval", str(jobfile)],
            log_path=self.logs / "runs" / f"{key}.eval.log", threads=self.threads,
            allow_gpu=False, priority=self.priority, timeout_s=EVAL_TIMEOUT_S)
        status = read_row_status(res_p) if res_p.exists() else None
        if status is None:
            row.update(gen_fields(read_json(meta_p)))
            row.update(status="error", finished_at=now_iso(),
                       error=f"evaluation {outcome} (exit {code}) without a result row")
            write_row(row, res_p)
            status = "error"
        self._count_done(status)
        self.done += 1
        if not self.keep_synthetic and status == "ok":
            synth_p.unlink(missing_ok=True)
        shutil.rmtree(workdir, ignore_errors=True)
        self.say(f"{tag}: {status} " + self._summary(res_p, gen_wall, wall))

    def _count_done(self, status: str) -> None:
        self.counts[status] = self.counts.get(status, 0) + 1

    @staticmethod
    def _summary(path: Path, gen_wall: float, eval_wall: float) -> str:
        import polars as pl

        try:
            r = pl.read_parquet(path).row(0, named=True)
        except Exception:  # noqa: BLE001
            return ""

        def f(key: str, fmt: str = "{:.3f}") -> str:
            v = r.get(key)
            return fmt.format(v) if isinstance(v, (int, float)) else "n/a"

        fitted = ""
        if r.get("joint_kind"):
            fitted = (f"fitted {r['joint_kind']}"
                      + (f" (effort {r['effort']}"
                         + (", limited by the work budget" if r.get("joint_limited") else "")
                         + ")" if r.get("effort") else "") + "; ")
        return (f"{fitted}gen {gen_wall:.0f}s (fit {f('fit_s', '{:.1f}')}s), "
                f"eval {eval_wall:.0f}s; "
                f"quality {f('quality_score')}, detection AUC {f('detection_auc')}, "
                f"TSTR {f('tstr')} (TRTR {f('trtr')}), MIA AUC {f('mia_auc')}"
                + (f"; eval errors: {r.get('eval_errors')[:120]}" if r.get("eval_errors")
                   else ""))


def finalize(origin: str, lanes: list[str], marker: Path) -> int:
    """Write ``marker`` (ALL_DONE) when every listed lane reports finished."""
    states = {}
    for lane in lanes:
        p = LOGS_DIR / origin / f"lane-{lane}.status.json"
        states[lane] = read_json(p) if p.exists() else None
    pending = [lane for lane, st in states.items() if not st or not st.get("finished")]
    if pending:
        print(f"not finished: {', '.join(pending)}")
        return 1
    atomic_write_json(marker, {"finished_at": now_iso(), "origin": origin,
                               "lanes": {k: {"total": v["total"], "done": v["done"],
                                             "counts": v["counts"]}
                                         for k, v in states.items()}})
    print(f"wrote {marker}")
    return 0


def status(origin: str, tail: int) -> int:
    root = LOGS_DIR / origin
    files = sorted(root.glob("lane-*.status.json")) if root.is_dir() else []
    if not files:
        print(f"no lanes have run for origin {origin!r} yet ({root})")
        return 0
    for p in files:
        st = read_json(p)
        alive = _pid_alive(int(st.get("pid", 0)))
        state = "finished" if st.get("finished") else ("running" if alive else "stopped")
        cur = st.get("current")
        cur_txt = (f"; now {cur['dataset']} s{cur['seed']} {cur['method']} ({cur['step']} "
                   f"since {cur['since']})") if cur and state == "running" else ""
        print(f"[{st['lane']}] {state}: {st['done']}/{st['total']} rows, counts {st['counts']}"
              f"{cur_txt}; updated {st['updated_at']}")
        log = root / f"lane-{st['lane']}.log"
        if tail > 0 and log.exists():
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()[-tail:]
            for line in lines:
                print("    " + line[:300])
    return 0
