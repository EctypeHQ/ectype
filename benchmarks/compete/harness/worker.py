"""Worker entry points, each run in its own throttled subprocess by the lane orchestrator.

``gen``  (method's venv): fit on the train split, sample ``len(train)`` rows, write the
         synthetic Parquet and a JSON with timings, peak RSS and versions.
``eval`` (main venv):     conform, score against the holdout, write the result row.
"""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any

from harness.common import (
    WORK_DIR,
    atomic_write_json,
    dist_version,
    ectype_commit,
    ectype_src_hash,
    ectype_tree,
    now_iso,
    peak_rss_mb,
    python_tag,
    read_json,
    self_throttle,
    tmp_path,
)
from harness.specs import DATASETS, METHODS

EXIT_OK, EXIT_ERROR, EXIT_UNAVAILABLE = 0, 1, 3
#: the libraries the scores depend on; their versions are written to every row, so rows of
#: two passes can be checked to have been scored by the same code
EVAL_LIBRARIES = ("sdmetrics", "lightgbm", "scikit-learn", "numpy", "pandas", "polars")


def _tail(exc: BaseException, limit: int = 4000) -> str:
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return text[-limit:]


def _write_synthetic(syn: Any, path: Path, columns: list[str]) -> int:
    tmp = tmp_path(path)
    if type(syn).__module__.split(".")[0] == "polars":
        missing = [c for c in columns if c not in syn.columns]
        if missing:
            raise ValueError(f"synthetic output lacks columns {missing}")
        syn.select(columns).write_parquet(tmp)
        n = syn.height
    else:
        import pandas as pd

        df = pd.DataFrame(syn)
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"synthetic output lacks columns {missing}")
        df = df[columns].reset_index(drop=True)
        try:
            df.to_parquet(tmp, index=False)
        except Exception:  # noqa: BLE001 - mixed-type object columns: store them as text
            for c in df.columns:
                if df[c].dtype == object:
                    df[c] = df[c].map(lambda v: None if v is None or v != v else str(v))
            df.to_parquet(tmp, index=False)
        n = len(df)
    tmp.replace(path)
    return int(n)


def run_gen(job_path: Path) -> int:
    job = read_json(job_path)
    self_throttle(int(job["threads"]), str(job["priority"]))
    from harness.methods import Ctx, MethodUnavailable, make_adapter

    spec = METHODS[job["method"]]
    meta: dict[str, Any] = {"status": "error", "started_at": now_iso(), "python": python_tag(),
                            "env": job["env"], "method": job["method"]}
    code = EXIT_ERROR
    try:
        if spec.frame == "polars":
            import polars as pl

            train = pl.read_parquet(job["train"])
            columns = list(train.columns)
        else:
            import pandas as pd

            train = pd.read_parquet(job["train"])
            columns = list(train.columns)
        workdir = Path(job["workdir"])
        workdir.mkdir(parents=True, exist_ok=True)
        ctx = Ctx(method=job["method"], dataset=job["dataset"], seed=int(job["seed"]),
                  threads=int(job["threads"]), allow_gpu=bool(job["allow_gpu"]),
                  smoke=bool(job["smoke"]), workdir=workdir, env=job["env"],
                  params=dict(job.get("params") or {}))
        adapter = make_adapter(job["method"])
        try:
            t0 = time.perf_counter()
            adapter.fit(train, ctx)
            fit_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            syn = adapter.sample(int(job["n"]), ctx)
            sample_s = time.perf_counter() - t1
        finally:
            meta.update(impl=adapter.impl, notes=adapter.notes, info=adapter.info,
                        gpu_used=bool(adapter.gpu_used))
        n_syn = _write_synthetic(syn, Path(job["synthetic"]), columns)
        meta.update(status="ok", fit_s=fit_s, sample_s=sample_s, n_synthetic=n_syn)
        code = EXIT_OK
    except MethodUnavailable as exc:
        meta.update(status="unavailable", error=str(exc))
        code = EXIT_UNAVAILABLE
    except BaseException as exc:  # noqa: BLE001 - every failure becomes a recorded result
        meta.update(status="error", error=_tail(exc))
        traceback.print_exc()
    meta["peak_rss_mb"] = peak_rss_mb()
    meta["library_version"] = dist_version(spec.library)
    if job["method"].startswith("ectype"):
        meta["ectype_version"] = dist_version("ectype")
        meta["ectype_src_hash"] = ectype_src_hash()
        meta["ectype_commit"] = ectype_commit()
        meta["ectype_tree"] = ectype_tree()
    meta["finished_at"] = now_iso()
    atomic_write_json(Path(job["meta"]), meta)
    return code


# ---------------------------------------------------------------------------------- eval


def _trtr(job: dict[str, Any], train_pd: Any, hold_pd: Any, kinds: dict[str, str],
          threads: int) -> dict[str, Any]:
    from harness import metrics as M

    tag = Path(job["train"]).parent.parent.name
    path = WORK_DIR / "trtr" / f"{tag}__s{int(job['seed'])}.json"
    if path.exists():
        return read_json(path)
    spec = DATASETS[job["dataset"]]
    res = M.utility(train_pd, hold_pd, spec, kinds, int(job["seed"]), threads)
    atomic_write_json(path, res)
    return res


def run_eval(job_path: Path) -> int:
    job = read_json(job_path)
    threads = int(job["threads"])
    self_throttle(threads, str(job["priority"]))
    import polars as pl

    from harness import metrics as M
    from harness.results import write_row

    spec = DATASETS[job["dataset"]]
    seed = int(job["seed"])
    gen = read_json(Path(job["meta"]))
    row: dict[str, Any] = dict(job["row"])
    row.update(_gen_fields(gen))
    errors: dict[str, str] = {}
    t0 = time.perf_counter()
    try:
        train = pl.read_parquet(job["train"])
        hold = pl.read_parquet(job["holdout"])
        syn_raw = pl.read_parquet(job["synthetic"])
        syn, conform_notes = M.conform(syn_raw, train)
        row["conform_notes"] = conform_notes or None
        row["n_synthetic"] = syn.height
        kinds = M.eval_kinds(train, spec)
        tr_pd, ho_pd, sy_pd = (M.to_eval_pandas(x, kinds) for x in (train, hold, syn))

        def attempt(name: str, fn: Any) -> None:
            try:
                row.update(fn())
            except Exception as exc:  # noqa: BLE001 - keep the other metrics
                errors[name] = _tail(exc, 1500)
                traceback.print_exc()

        attempt("quality", lambda: M.quality(ho_pd, sy_pd, kinds))
        attempt("detection", lambda: M.detection(ho_pd, sy_pd, kinds, seed, threads))

        def util() -> dict[str, Any]:
            u = M.utility(sy_pd, ho_pd, spec, kinds, seed, threads)
            r = _trtr(job, tr_pd, ho_pd, kinds, threads)
            out = {"tstr": u.get("score"), "tstr_metric": u.get("metric"),
                   "tstr_f1_macro": u.get("f1_macro"), "tstr_accuracy": u.get("accuracy"),
                   "trtr": r.get("score"), "trtr_metric": r.get("metric"),
                   "trtr_f1_macro": r.get("f1_macro"), "trtr_accuracy": r.get("accuracy")}
            if u.get("note"):
                errors["tstr_note"] = str(u["note"])
            if out["tstr"] is not None and out["trtr"]:
                out["tstr_ratio"] = float(out["tstr"]) / float(out["trtr"])
            return out

        if spec.task != "none":                  # private tables have no prediction target
            attempt("utility", util)
        attempt("privacy", lambda: M.privacy_suite(syn, train, hold, seed))
        attempt("dcr", lambda: M.plain_dcr(tr_pd, ho_pd, sy_pd, kinds, seed, threads))
        row["status"] = "ok"
    except BaseException as exc:  # noqa: BLE001
        row["status"] = "error"
        row["error"] = "evaluation: " + _tail(exc, 3000)
        traceback.print_exc()
    row["eval_s"] = time.perf_counter() - t0
    row["eval_versions"] = {p: dist_version(p) for p in EVAL_LIBRARIES}
    row["eval_errors"] = errors or None
    row["finished_at"] = now_iso()
    write_row(row, Path(job["result"]))
    return EXIT_OK if row["status"] == "ok" else EXIT_ERROR


def _gen_fields(gen: dict[str, Any]) -> dict[str, Any]:
    info = gen.get("info") or {}
    return {
        "fit_s": gen.get("fit_s"), "sample_s": gen.get("sample_s"),
        "peak_rss_mb": gen.get("gen_peak_rss_mb", gen.get("peak_rss_mb")),
        "impl": gen.get("impl"), "library_version": gen.get("library_version"),
        "notes": gen.get("notes") or None, "info": info or None,
        "ectype_version": gen.get("ectype_version"),
        "ectype_src_hash": gen.get("ectype_src_hash"), "python": gen.get("python"),
        "gpu_used": gen.get("gpu_used"), "joint_kind": info.get("joint_kind"),
        "artifact_bytes": info.get("artifact_bytes"), "env": gen.get("env"),
        "effort": info.get("effort"), "joint_requested": info.get("joint_requested"),
        "joint_reason": info.get("joint_reason"), "joint_limited": info.get("joint_limited"),
        "joint_limits": info.get("joint_limits"), "ectype_commit": gen.get("ectype_commit"),
        "ectype_tree": gen.get("ectype_tree"),
    }


def gen_fields(gen: dict[str, Any]) -> dict[str, Any]:
    return _gen_fields(gen)


def dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str)
