"""The grid-then-fill model as two methods of the panel benchmark (``bench_run.py``, methods
``fill`` and ``fill_nolag``; ``PROTOCOL-v2-ADDENDUM-FILL.md``), on a small fabricated
panel: each produces a line with every version-1 and version-2 measure the panel method's
line has, and a fill that raises is recorded as ``failed`` without stopping the run. The
runner's measures need LightGBM and scikit-learn (the benchmark environment,
``benchmarks/compete``); skipped without them."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "panels"))
sys.path.insert(0, str(ROOT / "benchmarks" / "compete"))

has_ml = (importlib.util.find_spec("lightgbm") is not None
          and importlib.util.find_spec("sklearn") is not None)
pytestmark = pytest.mark.skipif(not has_ml, reason="needs LightGBM and scikit-learn")

WEEKS = 60


def fab_pool(n: int = 36, seed: int = 0) -> pl.DataFrame:
    """Weekly sales and visits (at most sales) per store, a region per store (an attribute),
    lognormal levels, AR(1) noise, a few late openers."""
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n):
        level = rng.normal(6.0, 0.5)
        region = "north" if e % 3 else "south"
        first = int(rng.integers(5, 20)) if e % 6 == 5 else 0
        eps = 0.0
        for w in range(first, WEEKS):
            eps = 0.7 * eps + rng.normal(0, 0.2)
            sales = float(round(np.exp(level + 0.2 * np.sin(2 * np.pi * w / 52) + eps)))
            visits = float(round(sales * rng.uniform(0.3, 0.6)))
            rows.append((f"S{e:03d}", dt.date(2022, 1, 3) + dt.timedelta(weeks=w), region,
                         sales, visits))
    return pl.DataFrame(rows, schema=["entity", "period", "region", "sales", "visits"],
                        orient="row")


@pytest.fixture
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import bench_run
    from bench_tables import TABLES, BenchTable, Rule

    tb = BenchTable("fab-fill", "none", "weekly", ("sales", "visits"), ("region",),
                    lambda root: fab_pool(),
                    (Rule("visits_le_sales", "visits", "<=", ("sales",)),))
    monkeypatch.setitem(TABLES, tb.name, tb)
    pool = tmp_path / "pool.parquet"
    fab_pool().write_parquet(pool)

    def run(methods: str) -> dict[str, dict]:
        out = tmp_path / f"out-{methods.replace(',', '-')}.jsonl"
        bench_run.run(argparse.Namespace(
            table=tb.name, work=str(tmp_path), out=str(out), seeds="0", methods=methods,
            label="test", engine_source="test", pool=str(pool)))
        lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
        return {ln["method"]: ln for ln in lines}

    return run


def _keys(d: dict, prefix: str = "") -> set[str]:
    out = set()
    for k, v in d.items():
        out.add(prefix + k)
        if isinstance(v, dict):
            out |= _keys(v, prefix + k + ".")
    return out


#: entries of a line that name a run or time it rather than score it
_RUN = {"fit_s", "generate_s", "fingerprint_bytes", "measure_s", "synthetic", "columns",
        "attribute_coverage"}


def test_both_fill_methods_produce_every_measure(bench) -> None:
    lines = bench("panel,fill,fill_nolag")
    panel = lines["panel"]
    assert panel["status"] == "ok" and "v2" in panel
    for m in ("fill", "fill_nolag"):
        line = lines[m]
        assert line["status"] == "ok", line.get("error")
        assert "v2_error" not in line
        # every version-1 and version-2 measure of the panel line, nested entries included
        missing = {k for k in _keys(panel) - _keys(line) if k.split(".")[0] not in _RUN}
        assert not missing, (m, sorted(missing))
        assert line["grid"]["dup_share"] == 0 and line["grid"]["impossible_share"] == 0
        for v2 in ("trajectory", "ngram", "totals"):
            assert v2 in line["v2"]
        # the fill is called with the table's attributes and returns them (the addendum,
        # section 1.1); the panel method is called without them, as in version 1
        assert line["attribute_coverage"] == 1.0
        assert "region" in line["columns"]
    assert panel["attribute_coverage"] == 0.0
    # the two methods are different models: with and without the lag
    assert lines["fill"]["dist"] != lines["fill_nolag"]["dist"]


def test_a_failing_fill_is_recorded_and_the_run_goes_on(bench, monkeypatch) -> None:
    from ectype.temporal import fill as fill_mod

    def boom(self, *a, **k):
        raise RuntimeError("planted failure of the fill")

    monkeypatch.setattr(fill_mod.FillModel, "fit", boom)
    lines = bench("fill,panel,fill_nolag")
    for m in ("fill", "fill_nolag"):
        assert lines[m]["status"] == "failed"
        assert "planted failure" in lines[m]["error"]
        assert "row_hgb" not in lines[m]
    assert lines["panel"]["status"] == "ok" and "row_hgb" in lines["panel"]
    assert lines["reference"]["status"] == "ok"
