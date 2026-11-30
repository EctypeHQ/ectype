"""Two fits of one panel store the same file, also when polars runs on many threads.

polars fixes the size of its thread pool when it is imported, so each fit here runs in a
fresh Python process with ``POLARS_MAX_THREADS=8`` set before the import (eight threads can
be made on any machine, so the test is never skipped). The child process fits one fabricated
panel several times and prints every stored member of each file; the test requires them all
equal from fit to fit, the creation time aside.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

#: what differs between two fits of one table: the creation time (to the second) and the
#: checksum list, which covers the manifest
CREATION = {"manifest.json.provenance.created_at", "checksums.sha256"}
THREADS = 8
FITS = 6

CHILD = r"""
import hashlib, json, sys, tempfile, zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

import ectype
from ectype.profiler import Profiler

policy, fits = sys.argv[1], int(sys.argv[2])


def flat(obj, prefix):
    if isinstance(obj, dict):
        out = {}
        for key, v in obj.items():
            out.update(flat(v, f"{prefix}.{key}"))
        return out or {prefix: {}}
    if isinstance(obj, list):
        out = {}
        for i, v in enumerate(obj):
            out.update(flat(v, f"{prefix}[{i}]"))
        return out or {prefix: []}
    return {prefix: obj}


# 40 stores of 30 weeks, sales on each store's own level, a few spikes beyond the range
r = np.random.default_rng(11)
n_s, n_w = 40, 30
stores = np.repeat([f"S{i:02d}" for i in range(n_s)], n_w)
weeks = [date(2024, 1, 1) + timedelta(weeks=i) for i in range(n_w)] * n_s
sales = np.repeat(r.normal(100, 20, n_s), n_w) + r.normal(0, 6, n_s * n_w)
spikes = r.choice(n_s * n_w, 25, replace=False)
sales[spikes] *= r.uniform(2.0, 4.0, spikes.size)
df = pl.DataFrame({"store": stores, "week": weeks, "sales": np.round(sales, 2)})

files = []
with tempfile.TemporaryDirectory() as tmp:
    for i in range(fits):
        fp = Profiler(policy, seed=0, temporal={"time_col": "week", "entity_col": "store"}).fit(df)
        path = Path(tmp) / f"fit{i}.dfp"
        fp.save(path)
        out = {}
        with zipfile.ZipFile(path) as zf:
            for member in sorted(zf.namelist()):
                data = zf.read(member)
                try:
                    out.update(flat(json.loads(data), member))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    out[member] = "sha256:" + hashlib.sha256(data).hexdigest()
        files.append(out)
print(json.dumps({"ectype": ectype.__file__, "threads": pl.thread_pool_size(), "files": files}))
"""


def _fits(policy: str) -> dict:
    env = dict(os.environ, POLARS_MAX_THREADS=str(THREADS))
    done = subprocess.run([sys.executable, "-c", CHILD, policy, str(FITS)], env=env,
                          capture_output=True, text=True, timeout=600, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_fits_of_one_panel_on_many_threads_store_the_same_file(policy):
    got = _fits(policy)
    assert got["threads"] == THREADS
    files = got["files"]
    first = files[0]
    # the panel's targets are there, among them the out-of-range share with a spread
    ranges = [k for k, v in first.items() if k.startswith("manifest.json.temporal.panel_targets")
              and k.endswith(".metric") and v == "panel.range"]
    assert ranges, "no panel.range target stored"
    differ: dict[str, list] = {}
    for other in files[1:]:
        for p in first.keys() | other.keys():
            if p not in CREATION and first.get(p) != other.get(p):
                differ.setdefault(p, [first.get(p)]).append(other.get(p))
    assert not differ, {p: v for p, v in sorted(differ.items())[:12]}
