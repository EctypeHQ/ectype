"""Which call makes the covertype fingerprint (seed 0) depend on the number of threads?

The release checks of 0.3.1 found covertype seed 0 (the harness's training split) fitted to
another fingerprint at 8 threads than at 3, on 0.3.0 and 0.3.1 alike, in four arrays of the
chain copula; each thread count repeats exactly. This tool fits that split under settings
that separate polars' thread pool from the BLAS / OpenMP pools, and can trace every call of
the functions of chosen engine modules (a hash of the inputs and of the result), so that the
first call whose result differs on equal inputs names the place.

``prep OUT``  fetch covertype through the harness (sha256-pinned; generic client header) and
              write the seed-0 split; ``OUT/prep.json``.
``fit OUT TAG [MODULES]``  one fit in this process (threads from the environment), the
              fingerprint saved as ``OUT/TAG.dfp``, a record ``OUT/TAG.json``; with MODULES (a
              comma list of engine modules) every call of their functions is traced to
              ``OUT/TAG.trace.jsonl``.
``compare OUT A B``  the members that differ between two fits, and the first traced call
              whose inputs are equal and whose result differs (or whose inputs differ first).
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmarks" / "compete"))
DATASET, SEED = "covertype", 0
GENERIC_UA = "Python-urllib"
THREAD_VARS = ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "MKL_NUM_THREADS")


def cmd_prep(out: Path) -> None:
    import polars as pl
    from harness import data as D

    fetch = D.fetch_module()
    fetch._USER_AGENT = GENERIC_UA
    fetch.fetch(DATASET)
    tr, _ = D.ensure_split(DATASET, SEED)
    df = pl.read_parquet(tr)
    out.mkdir(parents=True, exist_ok=True)
    (out / "prep.json").write_text(json.dumps(
        {"train": str(tr.relative_to(REPO)), "rows": df.height, "columns": df.width,
         "train_sha256": hashlib.sha256(tr.read_bytes()).hexdigest()}, indent=1))
    print(f"[prep] {DATASET} s{SEED}: {df.height} rows, {df.width} columns", flush=True)


# ------------------------------------------------------------------------------ tracing


def _hx(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()[:16]


def digest(x: Any, depth: int = 0) -> str:
    import numpy as np
    import polars as pl

    if depth > 3:
        return type(x).__name__
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return _hx(repr(x.shape).encode(), repr(x.tolist()).encode())
        return _hx(str(x.dtype).encode(), repr(x.shape).encode(),
                   np.ascontiguousarray(x).tobytes())
    if isinstance(x, np.generic):
        return repr(x.item())
    if isinstance(x, pl.Series):
        return _hx(x.name.encode(), str(x.dtype).encode(),
                   digest(x.to_numpy(), depth + 1).encode())
    if isinstance(x, pl.DataFrame):
        return _hx(*(digest(x.get_column(c), depth + 1).encode() for c in x.columns))
    if isinstance(x, (bool, int, float, str, type(None))):
        return repr(x)
    if isinstance(x, (list, tuple)):
        return _hx(*(digest(v, depth + 1).encode() for v in x[:200]), repr(len(x)).encode())
    if isinstance(x, dict):
        items = list(x.items())[:200]
        return _hx(*(f"{k!r}={digest(v, depth + 1)}".encode() for k, v in items))
    d = getattr(x, "__dict__", None)
    if isinstance(d, dict):
        return type(x).__name__ + ":" + digest(d, depth + 1)
    return type(x).__name__


class Tracer:
    def __init__(self, path: Path) -> None:
        self.fh = open(path, "w", encoding="utf-8")  # noqa: SIM115
        self.seq = 0
        self.depth = 0

    def wrap(self, qual: str, fn: Any) -> Any:
        tracer = self

        @functools.wraps(fn)
        def inner(*args: Any, **kwargs: Any) -> Any:
            tracer.seq += 1
            seq = tracer.seq
            ins = [digest(a) for a in args] + [f"{k}={digest(v)}" for k, v in
                                               sorted(kwargs.items())]
            tracer.depth += 1
            try:
                res = fn(*args, **kwargs)
            finally:
                tracer.depth -= 1
            tracer.fh.write(json.dumps({"seq": seq, "depth": tracer.depth, "fn": qual,
                                        "in": ins, "out": digest(res)}) + "\n")
            return res

        return inner

    def install(self, modname: str) -> int:
        import importlib

        mod = importlib.import_module(modname)
        n = 0
        for name, obj in list(vars(mod).items()):
            if inspect.isfunction(obj) and obj.__module__ == modname:
                setattr(mod, name, self.wrap(f"{modname}.{name}", obj))
                n += 1
            elif inspect.isclass(obj) and obj.__module__ == modname:
                for an, av in list(vars(obj).items()):
                    if an.startswith("__"):
                        continue
                    q = f"{modname}.{name}.{an}"
                    if isinstance(av, staticmethod):
                        setattr(obj, an, staticmethod(self.wrap(q, av.__func__)))
                    elif isinstance(av, classmethod):
                        setattr(obj, an, classmethod(self.wrap(q, av.__func__)))
                    elif inspect.isfunction(av):
                        setattr(obj, an, self.wrap(q, av))
                    else:
                        continue
                    n += 1
        return n


# ------------------------------------------------------------------------------ fit


def cmd_fit(out: Path, tag: str, modules: list[str]) -> None:
    import numpy as np
    import polars as pl
    from harness import data as D

    import ectype
    from ectype.plugins import load_builtin_plugins

    out.mkdir(parents=True, exist_ok=True)
    tracer = None
    wrapped = {}
    if modules:
        tracer = Tracer(out / f"{tag}.trace.jsonl")
        wrapped = {m: tracer.install(m) for m in modules}
    load_builtin_plugins()
    tr, _ = D.ensure_split(DATASET, SEED)
    train = pl.read_parquet(tr)
    t0 = time.perf_counter()
    fp = ectype.Profiler(seed=SEED).fit(train)
    fit_s = time.perf_counter() - t0
    path = out / f"{tag}.dfp"
    fp.save(path)
    if tracer is not None:
        tracer.fh.close()
    arrays = {}
    with zipfile.ZipFile(path) as zf:
        for m in sorted(zf.namelist()):
            if m.endswith(".npy"):
                arrays[m] = hashlib.sha256(zf.read(m)).hexdigest()[:16]
    try:
        from threadpoolctl import threadpool_info
        pools = [{k: p.get(k) for k in ("internal_api", "num_threads", "version")}
                 for p in threadpool_info()]
    except ImportError:
        pools = "threadpoolctl not installed"
    rec = {"tag": tag, "env": {v: os.environ.get(v) for v in THREAD_VARS},
           "polars_threads": pl.thread_pool_size(), "polars": pl.__version__,
           "numpy": np.__version__, "ectype": ectype.__file__,
           "ectype_version": ectype.__version__, "rows": train.height, "fit_s": fit_s,
           "content_hash": fp.content_hash(), "arrays": arrays, "pools": pools,
           "traced": wrapped}
    (out / f"{tag}.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(f"[fit] {tag}: {fit_s:.1f} s, polars threads {pl.thread_pool_size()}, "
          f"content hash {rec['content_hash'][:16]}", flush=True)


# ------------------------------------------------------------------------------ compare


def cmd_compare(out: Path, a: str, b: str) -> None:
    import numpy as np

    ra = json.loads((out / f"{a}.json").read_text())
    rb = json.loads((out / f"{b}.json").read_text())
    print(f"== {a} {ra['env']} vs {b} {rb['env']}")
    print(f"content hash equal: {ra['content_hash'] == rb['content_hash']}")
    with zipfile.ZipFile(out / f"{a}.dfp") as za, zipfile.ZipFile(out / f"{b}.dfp") as zb:
        for m in sorted(set(za.namelist()) | set(zb.namelist())):
            if m in ("manifest.json", "checksums.sha256"):
                continue
            x = za.read(m) if m in za.namelist() else None
            y = zb.read(m) if m in zb.namelist() else None
            if x == y:
                continue
            note = ""
            if m.endswith(".npy") and x is not None and y is not None:
                import io
                ax, ay = np.load(io.BytesIO(x)), np.load(io.BytesIO(y))
                if ax.shape == ay.shape:
                    d = ax != ay
                    diff = np.abs(ax.astype(float) - ay.astype(float))
                    note = f"{int(d.sum())} of {d.size} values, max abs {float(diff.max()):.6g}"
            print(f"member differs: {m} {note}")
    ta, tb = out / f"{a}.trace.jsonl", out / f"{b}.trace.jsonl"
    if not (ta.exists() and tb.exists()):
        return
    first_in, first_out = None, None
    with open(ta, encoding="utf-8") as fa, open(tb, encoding="utf-8") as fb:
        n = 0
        for la, lb in zip(fa, fb):
            n += 1
            x, y = json.loads(la), json.loads(lb)
            if x["fn"] != y["fn"]:
                print(f"trace: calls part at line {n}: {x['fn']} / {y['fn']}")
                break
            if x["in"] == y["in"] and x["out"] != y["out"] and first_out is None:
                first_out = (n, x)
            if x["in"] != y["in"] and first_in is None:
                first_in = (n, x, y)
            if first_out and first_in:
                break
    print(f"trace lines compared: {n}")
    if first_out:
        print(f"first call (in completion order) with equal inputs and another result: line "
              f"{first_out[0]}, seq {first_out[1]['seq']}, depth {first_out[1]['depth']}, "
              f"{first_out[1]['fn']}")
    if first_in:
        n_, x, y = first_in
        which = [i for i, (p, q) in enumerate(zip(x["in"], y["in"])) if p != q]
        print(f"first call with other inputs: line {n_}, seq {x['seq']}, {x['fn']}, "
              f"argument positions {which}")


def main() -> None:
    cmd = sys.argv[1]
    out = Path(sys.argv[2])
    if cmd == "prep":
        cmd_prep(out)
    elif cmd == "fit":
        mods = [m for m in sys.argv[4].split(",") if m] if len(sys.argv) > 4 else []
        cmd_fit(out, sys.argv[3], mods)
    elif cmd == "compare":
        cmd_compare(out, sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
