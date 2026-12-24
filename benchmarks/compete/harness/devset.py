"""The development set: the engine's default behaviour on a fixed list of public tables.

``run.py devset run`` runs every table of the registry (``devset/tables.toml``) in its own
process and appends one JSON line per table to a results file; ``report`` and ``compare``
(:mod:`harness.devset_report`) read those files. See ``devset/README.md``.

Protocol per table (the one the earlier ad-hoc sweeps used, so their numbers stay
comparable):

* read the file as data: CSV/TSV through ``polars.scan_csv`` (dates parsed, bad values null,
  ragged lines truncated, lossy UTF-8, comment lines skipped where the registry names a
  ``comment_prefix``), first :data:`READ_CAP` rows; Parquet in full; a
  directory holding ``train.parquet`` and ``holdout.parquet`` is used as that split;
* shuffle with seed 0 (``sample(n=CAP)`` when the table has more than :data:`CAP` rows), the
  first 20% are the holdout, the rest the training rows;
* ``ectype.Profiler().fit(train)``: no argument, the engine's defaults;
* ``Generator(fp).generate(len(train), seed=1)``;
* ``ectype.validate(fp, synthetic, holdout=holdout)``: sealed and holdout pass counts;
* classifier AUC and per-column detectability: ``metrics.detection`` (the public benchmark's
  LightGBM detection, seed 0) on the columns the synthetic table has, real holdout against
  synthetic rows; dates and times enter as numbers;
* membership AUC and risk level: ``metrics.privacy_suite`` (``ectype.privacy``), seed 0.

Heavy libraries are imported inside the worker only; the orchestrator needs polars and
ectype only to name the engine it is about to measure.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import time
import tomllib
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.common import (
    COMPETE_DIR,
    REPO_ROOT,
    RESULTS_DIR,
    THREAD_VARS,
    WORK_DIR,
    atomic_write_json,
    dist_version,
    now_iso,
    popen_kwargs,
    read_json,
)

REGISTRY = COMPETE_DIR / "devset" / "tables.toml"
ROOT_ENV = "ECTYPE_DEVSET_ROOT"
DEVSET_RESULTS = RESULTS_DIR / "devset"
DEVSET_WORK = WORK_DIR / "devset"
CAP = 60_000                 # rows used per table (sampled with seed 0 above this)
READ_CAP = 400_000           # rows read from a CSV/TSV before sampling
HOLDOUT_FRACTION = 0.2
SPLIT_SEED = 0
GENERATE_SEED = 1
METRIC_SEED = 0
EVAL_LIBRARIES = ("lightgbm", "scikit-learn", "numpy", "pandas", "polars")


# ------------------------------------------------------------------------------ registry


@dataclass(frozen=True)
class Table:
    path: str                 # relative to the data root, forward slashes; also the table id
    bytes: int | None = None
    sha256: str | None = None
    source: str = ""
    comment_prefix: str | None = None     # CSV/TSV: lines starting with it are skipped

    @property
    def id(self) -> str:
        return self.path


def load_registry(path: Path = REGISTRY) -> list[Table]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    tables: list[Table] = []
    seen: set[str] = set()
    for i, t in enumerate(data.get("table", []), 1):
        rel = str(t.get("path") or "").strip()
        if not rel:
            raise ValueError(f"{path.name}: table {i} has no path")
        if "\\" in rel or rel.startswith("/") or re.match(r"^[A-Za-z]:", rel) or \
                ".." in rel.split("/"):
            raise ValueError(f"{path.name}: {rel!r} must be relative to the data root, "
                             "with forward slashes")
        if rel in seen:
            raise ValueError(f"{path.name}: {rel!r} is listed twice")
        seen.add(rel)
        size = t.get("bytes")
        tables.append(Table(rel, int(size) if size is not None else None,
                            t.get("sha256") or None, str(t.get("source") or ""),
                            t.get("comment_prefix") or None))
    return tables


def select(tables: list[Table], wanted: list[str] | None) -> list[Table]:
    """Tables matching ``wanted`` (an exact id, or a case-insensitive part of one that
    matches a single table); all when ``wanted`` is empty. Registry order is kept."""
    if not wanted:
        return list(tables)
    keep: set[str] = set()
    for w in wanted:
        exact = [t for t in tables if t.id == w]
        hits = exact or [t for t in tables if w.lower() in t.id.lower()]
        if not hits:
            raise ValueError(f"no table in the registry matches {w!r}")
        if len(hits) > 1:
            raise ValueError(f"{w!r} matches {len(hits)} tables: "
                             + ", ".join(t.id for t in hits[:5]))
        keep.add(hits[0].id)
    return [t for t in tables if t.id in keep]


def data_root(arg: str | None) -> Path:
    raw = arg or os.environ.get(ROOT_ENV)
    if not raw:
        raise SystemExit(f"no data root: set {ROOT_ENV} or pass --root")
    root = Path(raw).expanduser()
    if not root.is_dir():
        raise SystemExit(f"data root {root} is not a directory")
    return root


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------------------ helpers


def scrub(text: str, extra: list[str] | None = None) -> str:
    """Error text without the absolute paths of this machine (results files may be shared)."""
    prefixes = [str(REPO_ROOT), sys.prefix, sys.base_prefix, str(Path.home()),
                *(extra or [])]
    try:
        import ectype

        prefixes.append(str(Path(ectype.__file__).resolve().parents[2]))
    except Exception:  # noqa: BLE001
        pass
    for pfx in sorted({p for p in prefixes if p and len(p) > 3}, key=len, reverse=True):
        for form in {pfx, pfx.replace("\\", "/"), pfx.replace("/", "\\")}:
            text = text.replace(form, "<path>")
    return text


def _where(exc: BaseException) -> list[str]:
    return [f"{Path(f.filename).name}:{f.lineno}:{f.name}"
            for f in traceback.extract_tb(exc.__traceback__)[-4:]]


def _error_text(exc: BaseException) -> str:
    msg = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {msg[:600]}"


def engine_identity() -> dict[str, str]:
    import ectype
    from harness.common import ectype_commit, ectype_src_hash, ectype_tree

    return {"ectype_version": str(getattr(ectype, "__version__", "")),
            "ectype_src_hash": ectype_src_hash(), "ectype_commit": ectype_commit(),
            "ectype_tree": ectype_tree()}


def default_out(identity: dict[str, str]) -> Path:
    return DEVSET_RESULTS / f"{identity['ectype_version']}-{identity['ectype_src_hash'][:8]}.jsonl"


def protocol(split_seed: int, generate_seed: int,
             unit_from: str | None = None) -> dict[str, Any]:
    """The protocol of a results file. ``unit_from`` (protocol 0.4-R1, arm ``declared``):
    the fit declares as privacy unit the entity of the first panel or per-entity event
    suggestion of the table's fingerprint kept in that directory; the arm is recorded so its
    rows never mix with a file of default fits."""
    return {"cap": CAP, "read_cap": READ_CAP, "holdout": HOLDOUT_FRACTION,
            "split_seed": split_seed, "generate_seed": generate_seed,
            "metric_seed": METRIC_SEED,
            "profiler": "defaults" if unit_from is None else "privacy_unit=first suggestion"}


def fingerprint_file(directory: Path, table_id: str) -> Path:
    """Where ``--keep-fingerprints`` puts a table's fingerprint."""
    return Path(directory) / f"{_safe(table_id)}.dfp"


#: suggestion kinds whose entity column the ``declared`` arm of protocol 0.4-R1 declares
UNIT_KINDS = ("panel", "events")


def suggested_unit(fp: Any) -> tuple[str | None, str]:
    """The entity column of a fingerprint's first temporal suggestion when that suggestion is
    a panel or per-entity event sequences (protocol 0.4-R1, arm ``declared``), with a word on
    why there is none otherwise."""
    sugg = list(getattr(fp, "temporal_suggestions", None) or [])
    if not sugg:
        return None, "no temporal suggestion"
    first = sugg[0]
    get = (first.get if isinstance(first, dict) else lambda k, d=None: getattr(first, k, d))
    kind = str(get("shape", "") or "")
    entity = get("entity_col", None)
    if kind not in UNIT_KINDS or not entity:
        return None, f"first suggestion is {kind or 'unnamed'} without an entity"
    return str(entity), kind


def rows_hash(df: Any) -> str:
    """SHA-256 of the generated rows written as CSV (the same engine and seeds give the same
    rows, so the same hash)."""
    import hashlib

    return hashlib.sha256(df.write_csv().encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------ worker


def load_table(path: Path, comment_prefix: str | None = None) -> Any:
    import polars as pl

    if path.suffix.lower() == ".parquet":
        return pl.read_parquet(path)
    sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    lf = pl.scan_csv(path, separator=sep, infer_schema_length=20_000, try_parse_dates=True,
                     ignore_errors=True, truncate_ragged_lines=True, encoding="utf8-lossy",
                     comment_prefix=comment_prefix)
    return lf.head(READ_CAP).collect()


def split(path: Path, seed: int = SPLIT_SEED,
          comment_prefix: str | None = None) -> tuple[Any, Any, int]:
    """``(train, holdout, rows read)`` by the protocol in the module docstring."""
    import polars as pl

    if path.is_dir():
        train = pl.read_parquet(path / "train.parquet")
        hold = pl.read_parquet(path / "holdout.parquet")
        read = train.height + hold.height
        if train.height > CAP:
            train = train.sample(n=CAP, seed=seed, shuffle=True)
        if hold.height > CAP:
            hold = hold.sample(n=CAP, seed=seed, shuffle=True)
        return train, hold, read
    df = load_table(path, comment_prefix)
    read = df.height
    if df.height > CAP:
        df = df.sample(n=CAP, seed=seed, shuffle=True)
    else:
        df = df.sample(fraction=1.0, seed=seed, shuffle=True)
    n_hold = max(int(df.height * HOLDOUT_FRACTION), 1)
    return df.tail(df.height - n_hold), df.head(n_hold), read


def _times_as_numbers(df: Any) -> Any:
    """Date, time and duration columns as their integer representation, so the detection
    classifier sees them as ordered numbers rather than as text labels."""
    import polars as pl

    exprs = [pl.col(c).to_physical() for c, dt in df.schema.items() if dt.is_temporal()]
    return df.with_columns(exprs) if exprs else df


def _validation_counts(rep: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    n_bad = sum(not c.passed for c in rep.structural)
    out["structural"] = [len(rep.structural) - n_bad, len(rep.structural)]
    for name, sec in rep.sections.items():
        out[name] = [int(sec.n_passed), int(sec.n)]
    out["sealed_failed_beyond_noise"] = len(rep.sealed_failures)
    return out


def failing_targets(rep: Any) -> list[dict[str, Any]]:
    """Every target of the report's sections (calibration, sealed, holdout) that did not pass:
    section, id, metric, family, columns, distance, tolerance and the reference and candidate
    values the verdict used. For the ``--failing-targets`` read-out only."""
    out: list[dict[str, Any]] = []
    for name, sec in rep.sections.items():
        for r in sec.results:
            if r.passed:
                continue
            out.append({"section": name, "id": r.id, "metric": r.metric, "family": r.family,
                        "columns": list(r.columns), "distance": r.distance,
                        "tolerance": r.tolerance, "reference": r.reference,
                        "candidate": r.candidate, "error": r.error})
    return out


def run_one(job_path: Path) -> int:
    """Worker: one table, one result JSON (rewritten after every stage, so a timeout still
    leaves the stages it finished)."""
    job = read_json(job_path)
    threads = int(job["threads"])
    from harness.common import peak_rss_mb, self_throttle

    self_throttle(threads, str(job["priority"]))
    result_path = Path(job["result"])
    rec: dict[str, Any] = {"table": job["table"], "status": "running", "stage": "start",
                           "protocol": job["protocol"], "started_at": now_iso()}
    t_all = time.perf_counter()

    def save() -> None:
        rec["total_s"] = round(time.perf_counter() - t_all, 1)
        rec["peak_rss_mb"] = peak_rss_mb()
        atomic_write_json(result_path, rec)

    def stage(name: str) -> None:
        rec["stage"] = name
        save()

    try:
        stage("import")
        import ectype
        from harness import metrics as M
        from harness.methods import ectype_fit_facts

        rec.update(engine_identity())
        rec["python"] = platform.python_version()
        rec["platform"] = platform.platform()
        rec["threads"] = threads
        rec["eval_versions"] = {p: dist_version(p) for p in EVAL_LIBRARIES}

        stage("load")
        path = Path(job["path"])
        train, hold, read = split(path, int(job["protocol"]["split_seed"]),
                                  job.get("comment_prefix"))
        rec.update(rows_read=read, train_rows=train.height, holdout_rows=hold.height,
                   rows_used=train.height + hold.height, columns=train.width)

        stage("fit")
        kwargs: dict[str, Any] = {}
        if job.get("unit_from"):
            # protocol 0.4-R1, arm "declared": the entity of the first panel or event
            # suggestion of the base fingerprint is declared as the privacy unit
            base_fp = ectype.Fingerprint.load(str(fingerprint_file(Path(job["unit_from"]),
                                                                   job["table"])))
            unit, why = suggested_unit(base_fp)
            rec["declared_unit"] = unit
            rec["declared_unit_source"] = why
            if unit is None:
                rec["status"] = "not_in_arm"
                rec.pop("stage", None)
                rec["finished_at"] = now_iso()
                save()
                return 0
            kwargs["privacy_unit"] = unit
            # (ADR-0029: a declared unit is counted at the entity level, the level that
            # counts a known entity; standard counts rows)
            from ectype.fingerprint.levels import unit_level
            kwargs["policy"] = unit_level()
        t = time.perf_counter()
        fp = ectype.Profiler(**kwargs).fit(train)
        rec["fit_s"] = round(time.perf_counter() - t, 2)
        diag = getattr(fp.manifest, "diagnostics", None) or {}
        if isinstance(diag, dict) and diag.get("privacy_unit") is not None:
            rec["privacy_unit"] = diag["privacy_unit"]
        facts = ectype_fit_facts(fp)
        rec["joint"] = facts.get("joint_kind")
        rec["joint_facts"] = facts
        try:
            import tempfile

            with tempfile.TemporaryDirectory() as d:
                fp_path = Path(d) / "fingerprint.dfp"
                fp.save(str(fp_path))
                rec["fingerprint_bytes"] = fp_path.stat().st_size
                if job.get("keep_fingerprints"):
                    import shutil

                    kept = fingerprint_file(Path(job["keep_fingerprints"]), job["table"])
                    kept.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(fp_path, kept)
        except Exception as exc:  # noqa: BLE001 - the size is informational
            rec["fingerprint_bytes"] = None
            rec["fingerprint_error"] = scrub(_error_text(exc))

        stage("generate")
        t = time.perf_counter()
        syn = ectype.Generator(fp).generate(train.height,
                                            seed=int(job["protocol"]["generate_seed"]))
        rec["generate_s"] = round(time.perf_counter() - t, 2)
        rec["synthetic_rows"], rec["synthetic_columns"] = syn.height, syn.width
        rec["synthetic_sha256"] = rows_hash(syn)

        stage("validate")
        t = time.perf_counter()
        rep = ectype.validate(fp, syn, holdout=hold)
        rec["validate_s"] = round(time.perf_counter() - t, 2)
        rec.update(_validation_counts(rep))
        if job.get("failing_targets"):
            # a read-out beside the results line, which it does not change
            atomic_write_json(Path(job["failing_targets"]),
                              {"table": job["table"], "targets": failing_targets(rep),
                               "marginals": {c: str(m.kind) for c, m in
                                             fp.manifest.model.marginals.items()}})

        stage("detection")
        common = [c for c in train.columns if c in syn.columns]
        rec["columns_not_generated"] = [c for c in train.columns if c not in syn.columns]
        if not common:
            raise ValueError("the synthetic table has no column of the real one")
        tr, ho = train.select(common), hold.select(common)
        sy, notes = M.conform(syn.select(common), tr)
        rec["conform_notes"] = notes or None
        tr_n, ho_n, sy_n = (_times_as_numbers(x) for x in (tr, ho, sy))
        kinds = {c: ("numerical" if dt.is_numeric() else "categorical")
                 for c, dt in tr_n.schema.items()}
        ho_pd, sy_pd = (M.to_eval_pandas(x, kinds) for x in (ho_n, sy_n))
        t = time.perf_counter()
        det = M.detection(ho_pd, sy_pd, kinds, METRIC_SEED, threads, all_columns=True)
        rec["detect_s"] = round(time.perf_counter() - t, 2)
        rec.update({k: det[k] for k in ("detection_auc", "detection_auc_sd", "detection_n",
                                        "column_aucs")})
        # the same classifier on the fingerprint's feature columns only: identifier columns
        # are regenerated by design and can dominate the AUC above (the ad-hoc sweeps before
        # this tool scored feature columns only, so this is the number nearest to theirs)
        roles = {c.name: str(getattr(c.role, "value", c.role)) for c in fp.manifest.columns}
        feat = [c for c in common if roles.get(c) == "feature"]
        rec["non_feature_columns"] = [c for c in common if c not in feat]
        if feat and len(feat) < len(common):
            fk = {c: kinds[c] for c in feat}
            fdet = M.detection(ho_pd[feat], sy_pd[feat], fk, METRIC_SEED, threads,
                               score_columns=False)
            rec["feature_detection_auc"] = fdet["detection_auc"]
            rec["feature_detection_auc_sd"] = fdet["detection_auc_sd"]
        elif feat:
            rec["feature_detection_auc"] = rec["detection_auc"]
            rec["feature_detection_auc_sd"] = rec["detection_auc_sd"]
        else:
            rec["feature_detection_auc"] = rec["feature_detection_auc_sd"] = None
        rec["detect_s"] = round(time.perf_counter() - t, 2)

        stage("privacy")
        t = time.perf_counter()
        rec.update(M.privacy_suite(sy, tr, ho, METRIC_SEED))
        rec["privacy_s"] = round(time.perf_counter() - t, 2)
        rec["status"] = "ok"
        rec.pop("stage", None)
    except BaseException as exc:  # noqa: BLE001 - every failure becomes a recorded row
        rec["status"] = "error"
        rec["error"] = scrub(_error_text(exc), [str(Path(job["path"]).parent)])
        rec["where"] = _where(exc)
        traceback.print_exc()
    rec["finished_at"] = now_iso()
    save()
    return 0 if rec["status"] == "ok" else 1


# ------------------------------------------------------------------------------ orchestrator


def child_env(threads: int, engine_src: str | None) -> dict[str, str]:
    """This process's environment (PYTHONPATH kept: it names the engine under test) with the
    thread caps and the GPU hidden; ``engine_src`` replaces PYTHONPATH when given."""
    env = dict(os.environ)
    if engine_src:
        env["PYTHONPATH"] = engine_src
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["CUDA_VISIBLE_DEVICES"] = ""
    for var in THREAD_VARS:
        if threads > 0:
            env[var] = str(threads)
    return env


def _safe(table_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", table_id)[-120:]


def _kill(proc: subprocess.Popen[bytes]) -> None:
    try:
        if sys.platform != "win32":
            import signal

            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except Exception:  # noqa: BLE001
        proc.kill()
    proc.wait()


def _append(out: Path, rec: dict[str, Any]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True, default=str) + "\n")


def _log_tail(path: Path, limit: int = 1500) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    lines = [ln for ln in text.splitlines() if ln.strip() and "Warning" not in ln]
    return "\n".join(lines)[-limit:]


def run_tables(*, tables: list[Table], root: Path, out: Path | None, threads: int,
               timeout_min: float, priority: str, engine_src: str | None,
               retry_failed: bool, allow_mixed: bool, split_seed: int,
               generate_seed: int, failing_targets: Path | None = None,
               keep_fingerprints: str | None = None, unit_from: str | None = None) -> int:
    from harness.devset_report import load_results

    identity = engine_identity()
    import ectype

    if out is None:
        out = default_out(identity)
        if (split_seed, generate_seed) != (SPLIT_SEED, GENERATE_SEED):
            out = out.with_name(f"{out.stem}-seeds-{split_seed}-{generate_seed}.jsonl")
    print(f"engine: ectype {identity['ectype_version']} imported from "
          f"{Path(ectype.__file__).parent} (source hash {identity['ectype_src_hash']}, "
          f"commit {identity['ectype_commit'] or 'unknown'})")
    print(f"results: {out}")
    previous = load_results(out)[0] if out.exists() else {}
    hashes = {r.get("ectype_src_hash") for r in previous.values() if r.get("ectype_src_hash")}
    if hashes - {identity["ectype_src_hash"]} and not allow_mixed:
        print(f"refusing to add to {out.name}: its rows were made by another engine source "
              f"({', '.join(sorted(h for h in hashes if h))}); use a new --out, or "
              "--allow-mixed-engine", file=sys.stderr)
        return 2
    proto = protocol(split_seed, generate_seed, unit_from)
    old = [r.get("protocol") for r in previous.values() if r.get("protocol")]
    if any(p != proto for p in old) and not allow_mixed:
        print(f"refusing to add to {out.name}: its rows used another protocol", file=sys.stderr)
        return 2
    DEVSET_WORK.mkdir(parents=True, exist_ok=True)
    logs = DEVSET_WORK / "logs"
    logs.mkdir(exist_ok=True)
    run_py = COMPETE_DIR / "run.py"
    n_done = n_ok = 0
    for i, t in enumerate(tables, 1):
        prior = previous.get(t.id)
        if prior is not None and (prior.get("status") == "ok" or not retry_failed):
            continue
        head = f"[{i}/{len(tables)}] {t.id}"
        path = root / t.path
        if not path.exists():
            rec: dict[str, Any] = {"table": t.id, "status": "missing", "error": "file not found under the "
                   "data root", "protocol": proto, **identity, "finished_at": now_iso()}
            _append(out, rec)
            print(f"{head}: missing", flush=True)
            continue
        if t.bytes is not None and path.is_file() and path.stat().st_size != t.bytes:
            rec = {"table": t.id, "status": "error", "stage": "data",
                   "error": f"file has {path.stat().st_size} bytes, the registry says "
                            f"{t.bytes}: not the file the set was defined on",
                   "protocol": proto, **identity, "finished_at": now_iso()}
            _append(out, rec)
            print(f"{head}: size differs from the registry", flush=True)
            continue
        safe = _safe(t.id)
        job_path = DEVSET_WORK / f"{safe}.job.json"
        result_path = DEVSET_WORK / f"{safe}.result.json"
        log_path = logs / f"{safe}.log"
        result_path.unlink(missing_ok=True)
        job: dict[str, Any] = {"table": t.id, "path": str(path), "threads": threads,
                               "priority": priority, "result": str(result_path),
                               "protocol": proto, "comment_prefix": t.comment_prefix,
                               "keep_fingerprints": (str(Path(keep_fingerprints).resolve())
                                                     if keep_fingerprints else None),
                               "unit_from": (str(Path(unit_from).resolve())
                                             if unit_from else None)}
        if failing_targets is not None:
            failing_targets.mkdir(parents=True, exist_ok=True)
            job["failing_targets"] = str((failing_targets / f"{safe}.failing.json").resolve())
        atomic_write_json(job_path, job)
        t0 = time.perf_counter()
        with log_path.open("wb") as log:
            proc = subprocess.Popen([sys.executable, str(run_py), "devset", "_one",
                                     str(job_path)], stdout=log, stderr=subprocess.STDOUT,
                                    env=child_env(threads, engine_src), cwd=str(REPO_ROOT),
                                    **popen_kwargs(priority))
            timed_out = False
            try:
                proc.wait(timeout=timeout_min * 60 if timeout_min > 0 else None)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill(proc)
        wall = time.perf_counter() - t0
        rec = (read_json(result_path) if result_path.exists()
               else {"table": t.id, "protocol": proto})
        if timed_out:
            rec["status"] = "timeout"
            rec["error"] = (f"stopped after {timeout_min:g} min, during stage "
                            f"{rec.get('stage', 'start')}")
        elif rec.get("status") not in ("ok", "error", "not_in_arm"):
            rec["status"] = "crashed"
            rec["error"] = (f"worker exited with code {proc.returncode} during stage "
                            f"{rec.get('stage', 'start')}: "
                            + scrub(_log_tail(log_path), [str(root)]))
        rec["wall_s"] = round(wall, 1)
        rec.setdefault("finished_at", now_iso())
        for k, v in identity.items():
            rec.setdefault(k, v)
        _append(out, rec)
        n_done += 1
        n_ok += rec["status"] == "ok"
        auc = rec.get("detection_auc")
        print(f"{head}: {rec['status']}"
              + (f" at {rec.get('stage')}" if rec["status"] != "ok" else "")
              + f"  rows {rec.get('train_rows', '-')}+{rec.get('holdout_rows', '-')}"
              + f"  fit {rec.get('fit_s', '-')} s"
              + (f"  AUC {auc:.3f}" if isinstance(auc, float) else "")
              + f"  sealed {rec.get('sealed', '-')}  wall {wall:.0f} s", flush=True)
        job_path.unlink(missing_ok=True)
    print(f"done: {n_done} table(s) run, {n_ok} ok; results in {out}")
    return 0


def list_tables(tables: list[Table], root: Path | None, verify: bool) -> int:
    bad = 0
    for t in tables:
        state = ""
        if root is not None:
            p = root / t.path
            if not p.exists():
                state, bad = "MISSING", bad + 1
            elif t.bytes is not None and p.is_file() and p.stat().st_size != t.bytes:
                state, bad = f"SIZE {p.stat().st_size} != {t.bytes}", bad + 1
            elif verify and t.sha256 and p.is_file():
                ok = sha256_file(p) == t.sha256
                state = "hash ok" if ok else "HASH DIFFERS"
                bad += not ok
            else:
                state = "present"
        size = f"{t.bytes / 1e6:8.1f} MB" if t.bytes else "        -"
        print(f"{size}  {state:<14} {t.id}")
    if root is not None:
        print(f"{len(tables) - bad} of {len(tables)} tables usable under {root}")
    return 1 if bad else 0
