"""Paths, child-process environment, throttling, hardware description and atomic I/O.

Stdlib-only at import time (psutil is imported lazily), so every venv can import it.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

COMPETE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = COMPETE_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
RESULTS_DIR = COMPETE_DIR / "results"
LOGS_DIR = COMPETE_DIR / "logs"
WORK_DIR = COMPETE_DIR / "work"
DOC_DIR = REPO_ROOT / "docs" / "results"
DOC_PATH = DOC_DIR / "compete.md"
SVG_NAME = "compete-ranks.svg"
ENV_DIRS = {"main": COMPETE_DIR, "synthcity": COMPETE_DIR / "envs" / "synthcity"}

#: every thread-pool knob we know of; all are set to the lane's thread cap in child processes
THREAD_VARS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "NUMEXPR_MAX_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS", "LOKY_MAX_CPU_COUNT",
)


def now_iso() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def venv_python(env: str) -> Path:
    """Interpreter of the harness venv ``env``. ``ECTYPE_COMPETE_VENVS`` names another
    checkout's ``benchmarks/compete`` directory whose venvs are used instead of this one's
    (a git worktree has none of its own); pair it with ``ECTYPE_COMPETE_ENGINE_SRC`` so the
    engine under test is still this checkout's."""
    other = os.environ.get("ECTYPE_COMPETE_VENVS")
    base = ((Path(other) / ENV_DIRS[env].relative_to(COMPETE_DIR)) if other
            else ENV_DIRS[env]) / ".venv"
    return base / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def child_env(threads: int, allow_gpu: bool) -> dict[str, str]:
    """Environment for worker processes: thread caps, GPU visibility, no inherited PYTHONPATH."""
    env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"):
        env.pop(key, None)
    # Optional: test a specific engine checkout instead of the one installed in the venv.
    engine_src = os.environ.get("ECTYPE_COMPETE_ENGINE_SRC")
    if engine_src:
        env["PYTHONPATH"] = engine_src
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["MPLBACKEND"] = "Agg"
    env["TOKENIZERS_PARALLELISM"] = "false"
    for var in THREAD_VARS:
        if threads > 0:
            env[var] = str(threads)
        else:
            env.pop(var, None)
    if allow_gpu:
        if env.get("CUDA_VISIBLE_DEVICES", None) == "":
            env.pop("CUDA_VISIBLE_DEVICES")
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def apply_env_caps(threads: int, allow_gpu: bool) -> None:
    """Apply the same caps to the *current* process (call before importing numpy/polars)."""
    for var in THREAD_VARS:
        if threads > 0:
            os.environ[var] = str(threads)
    if not allow_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""


def popen_kwargs(priority: str) -> dict[str, Any]:
    if os.name == "nt":
        flags = subprocess.CREATE_NO_WINDOW
        if priority == "below_normal":
            flags |= subprocess.BELOW_NORMAL_PRIORITY_CLASS
        return {"creationflags": flags}
    kw: dict[str, Any] = {"start_new_session": True}
    if priority == "below_normal":
        kw["preexec_fn"] = lambda: os.nice(10)
    return kw


def self_throttle(threads: int, priority: str) -> None:
    """Lower this process's priority and cap BLAS/OpenMP pools (env vars do the rest)."""
    try:
        import psutil

        proc = psutil.Process()
        if priority == "below_normal":
            if os.name == "nt":
                proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            elif proc.nice() < 10:
                proc.nice(10)
    except Exception:  # noqa: BLE001 - throttling is best effort beyond the env vars
        pass
    if threads > 0:
        try:
            from threadpoolctl import threadpool_limits

            threadpool_limits(threads)
        except Exception:  # noqa: BLE001
            pass


def torch_threads(threads: int) -> None:
    """``torch.set_num_threads`` for libraries that use torch (call after importing it)."""
    if threads <= 0:
        return
    try:
        import torch

        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(threads)
        except RuntimeError:  # already set or parallel work already started
            pass
    except ImportError:
        pass


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process (Windows peak working set; Linux ru_maxrss)."""
    try:
        if os.name == "nt":
            import psutil

            return float(psutil.Process().memory_info().peak_wset) / 2**20
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------------- hardware


def cpu_model() -> str:
    if os.name == "nt":
        try:
            import winreg

            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
                return " ".join(str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).split())
        except OSError:
            pass
    else:
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return " ".join(line.split(":", 1)[1].split())
        except OSError:
            pass
    return platform.processor() or platform.machine()


def gpu_name() -> str:
    """GPU model(s) via nvidia-smi. Only called when the lane is allowed to use the GPU."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=False)
        names = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
        return "; ".join(names)
    except (OSError, subprocess.SubprocessError):
        return ""


def hardware(*, origin: str, lane: str, threads: int, allow_gpu: bool, gpu_shared: int,
             priority: str, timeout_min: float) -> dict[str, Any]:
    import psutil

    logical = psutil.cpu_count(logical=True) or 0
    ram_gb = psutil.virtual_memory().total / 2**30
    cpu = cpu_model()
    gpu = gpu_name() if allow_gpu else ""
    thread_txt = f"{threads} threads" if threads > 0 else "all threads"
    if allow_gpu and gpu:
        dev = f"GPU {gpu}" + (f", shared by {gpu_shared} lanes" if gpu_shared > 1 else "")
    elif allow_gpu:
        dev = "GPU allowed but none visible"
    else:
        dev = "CPU only (GPU hidden)"
    label = (f"{origin}/{lane}: {cpu}, {logical} logical CPUs, {ram_gb:.0f} GB RAM; "
             f"{thread_txt}; {dev}" + ("; below-normal priority" if priority == "below_normal"
                                       else ""))
    return {
        "origin": origin, "lane": lane, "hw_cpu": cpu, "hw_logical_cpus": int(logical),
        "hw_ram_gb": round(ram_gb, 1), "hw_gpu": gpu, "gpu_allowed": bool(allow_gpu),
        "gpu_shared": int(gpu_shared), "threads": int(threads), "priority": priority,
        "timeout_min": float(timeout_min), "hw_platform": platform.platform(),
        "hw_label": label,
    }


# ------------------------------------------------------------------------------------- io


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, default=str))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def tmp_path(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(f"{path.name}.{os.getpid()}.tmp")


def ectype_src_hash() -> str:
    """Content hash of src/ectype/**/*.py: the engine is under active development, so every
    result row records exactly which source it ran."""
    try:                                    # hash the engine actually imported by this process
        import ectype

        root = Path(ectype.__file__).resolve().parent
    except Exception:  # noqa: BLE001
        root = REPO_ROOT / "src" / "ectype"
    h = hashlib.sha256()
    if not root.is_dir():
        return ""
    for p in sorted(root.rglob("*.py")):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


#: written into the tarball by remote/pack.ps1 (the box has no .git); see ectype_commit()
COMMIT_STAMP = Path("benchmarks") / "compete" / "ENGINE_COMMIT"


def _engine_provenance() -> dict[str, str]:
    """``{"commit": ..., "tree": ...}`` of the checkout the imported engine lives in.

    ``commit``: HEAD, 12 hex digits, plus ``+dirty`` when ``src/ectype`` differs from it.
    ``tree``: the git tree id of ``src/ectype`` at that commit, 12 hex digits. Two commits
    with the same engine source have the same tree id whatever else differs between them, so
    ``git rev-parse <release commit>:src/ectype`` shows whether a row ran the release engine.

    Read from git where the checkout has it, else from the stamp ``remote/pack.ps1`` puts in
    the tarball (which is cut from a commit, never from the working tree). Empty strings when
    neither exists: the row then has only the source hash.
    """
    out = {"commit": "", "tree": ""}
    try:
        import ectype

        repo = Path(ectype.__file__).resolve().parents[2]
    except Exception:  # noqa: BLE001
        repo = REPO_ROOT
    try:
        if (repo / ".git").exists():
            def git(*args: str) -> str:
                return subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                                      text=True, timeout=60, check=True).stdout.strip()

            dirty = bool(git("status", "--porcelain", "--", "src/ectype"))
            out["commit"] = git("rev-parse", "HEAD")[:12] + ("+dirty" if dirty else "")
            out["tree"] = git("rev-parse", "HEAD:src/ectype")[:12]
        elif (repo / COMMIT_STAMP).is_file():
            stamp = read_json(repo / COMMIT_STAMP)
            out["commit"] = str(stamp.get("commit") or "")[:12]
            out["tree"] = str(stamp.get("tree") or "")[:12]
    except Exception:  # noqa: BLE001 - provenance is recorded when available, never fatal
        pass
    return out


def ectype_commit() -> str:
    return _engine_provenance()["commit"]


def ectype_tree() -> str:
    return _engine_provenance()["tree"]


def dist_version(name: str) -> str:
    if not name:
        return ""
    import importlib.metadata as md

    # The engine is published as "ectype-data" (the import name is still "ectype"); accept either,
    # so environments installed before the rename keep reporting a version.
    names = ("ectype-data", "ectype") if name == "ectype" else (name,)
    for candidate in names:
        try:
            return md.version(candidate)
        except Exception:  # noqa: BLE001
            continue
    return ""


def python_tag() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
