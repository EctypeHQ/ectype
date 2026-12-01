"""The table of ``tests/unit/test_rank_only_candidate.py::
test_d_research_targets_reports_and_rows_are_unchanged`` under ``research``: the rows' hash,
the report's digest and every report row, for whatever ``ectype`` is first on the path.

    python benchmarks/tools/research_report_probe.py <out.json>

``_table`` and ``_report_digest`` are copies of the test's (as at 18a43775).
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys

import numpy as np
import polars as pl

EPOCH = np.datetime64("2022-01-01")


def _table(n: int, *, far: bool, seed: int = 0, k: int = 9) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    x = r.normal(50.0, 10.0, n)
    y = 0.6 * x + r.normal(0.0, 6.0, n)
    g = np.where(x + r.normal(0, 8, n) > 55, "hi", np.where(x > 42, "mid", "lo"))
    q = r.poisson(3.0, n).astype(np.int64)
    days = r.integers(0, 700, n)
    top = np.argsort(x)[-k:]
    rest = np.delete(x, top)
    step = 0.37 * np.arange(1, k + 1)
    x[top] = (1e6 if far else rest.max()) + step
    late = np.argsort(days, kind="stable")[-k:]
    others = np.delete(days, late)
    days[late] = (40_000 if far else others.max()) + np.arange(1, k + 1)
    return pl.DataFrame({
        "x": np.round(x, 2), "y": np.round(y, 2), "g": g, "q": q,
        "d": pl.Series(EPOCH + days.astype("timedelta64[D]")),
    })


def main() -> None:
    import scipy

    import ectype
    from ectype.generation.generator import Generator
    from ectype.validation.validator import validate

    src = _table(400, far=True, seed=11)
    fp = ectype.Profiler("research", seed=0).fit(src)
    out = Generator(fp).generate(500, seed=3)
    rows_hash = hashlib.sha256(out.write_csv().encode()).hexdigest()
    rep = validate(fp, out, include_multivariate=False)
    rows = sorted((sec.name, r.id, r.distance, r.passed) for sec in rep.sections.values()
                  for r in sec.results)
    digest = hashlib.sha256(json.dumps(rows, default=str).encode()).hexdigest()
    # the content hash as the test takes it (the version field set to the tag's), and the
    # saved file member by member (the manifest written out beside, to be read)
    import zipfile
    from pathlib import Path

    out_path = Path(sys.argv[1])
    fp.manifest.provenance.engine_version = "0.3.0"
    content_hash = fp.content_hash()
    saved = out_path.with_suffix(".dfp")
    fp.save(saved)
    members = {}
    with zipfile.ZipFile(saved) as zf:
        for name in sorted(zf.namelist()):
            data = zf.read(name)
            members[name] = hashlib.sha256(data).hexdigest()
            if name == "manifest.json":
                out_path.with_suffix(".manifest.json").write_bytes(data)
    rec = {
        "content_hash_as_030": content_hash, "members": members,
        "engine": ectype.__version__, "file": ectype.__file__,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__, "polars": pl.__version__,
        "polars_threads": pl.thread_pool_size(),
        "rows_hash": rows_hash, "report_digest": digest,
        "report_rows": [[a, b, repr(c), d] for a, b, c, d in rows],
    }
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, default=str)
        f.write("\n")


if __name__ == "__main__":
    main()
