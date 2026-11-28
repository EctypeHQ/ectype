"""The fit budget and fit progress (ADR-0024), on fabricated tables."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ectype import budget
from ectype.profiler import Profiler

ROOT = Path(__file__).resolve().parents[2]


def _table(n: int, seed: int = 11) -> pl.DataFrame:
    """A small mixed table: numbers, categories, a date, a flag, nulls, and repeated rows
    (the last fifth of the rows copies rows of the rest). Every value made up."""
    base = _distinct_table(n - n // 5, seed)
    copies = base[np.random.default_rng(seed + 1).integers(0, base.height, n // 5)]
    return pl.concat([base, copies])


def _distinct_table(n: int, seed: int = 11) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    day0 = np.datetime64("2023-01-01")
    return pl.DataFrame({
        "amount": np.round(np.exp(3 + 0.4 * x + r.normal(0, 0.3, n)), 2),
        "count": r.poisson(2 + (x > 0), n),
        "kind": r.choice(["a", "b", "c", "d"], n, p=[0.4, 0.3, 0.2, 0.1]),
        "region": np.where(x > 0.5, "north", r.choice(["south", "east", "west"], n)),
        "flag": r.random(n) < 0.3,
        "day": pl.Series(day0 + r.integers(0, 400, n).astype("timedelta64[D]")).cast(pl.Date),
        "score": pl.Series(np.round(r.beta(2, 3, n), 3)).scatter(
            np.flatnonzero(r.random(n) < 0.1), None),
    })


FAST = {"joint": "gaussian_copula", "suggest_constraints": False}


# -- the plan ---------------------------------------------------------------------------------

def test_plan_limits_rows_by_effort_and_notes_exactly_then():
    for effort, lim in budget.ROW_LIMITS.items():
        within = budget.plan(1000, 10, effort)
        assert not within.limited and within.notes == []
        if lim is None:
            assert not budget.plan(10**9, 10, effort).limited
            continue
        at = budget.plan(lim, 10, effort)
        assert not at.limited and at.notes == []
        above = budget.plan(lim + 1, 10, effort)
        assert above.limited and above.fit_rows == lim and len(above.notes) == 1
        assert f"{lim:,}" in above.notes[0]
    assert budget.ROW_LIMITS["fast"] < budget.ROW_LIMITS["balanced"]   # type: ignore[operator]
    assert budget.ROW_LIMITS["best"] is None


def test_plan_override_and_bad_values():
    assert budget.plan(500, 3, "balanced", limit=100).fit_rows == 100
    assert not budget.plan(10**8, 3, "balanced", limit=None).limited
    with pytest.raises(ValueError):
        budget.plan(500, 3, "balanced", limit=1)
    with pytest.raises(ValueError):
        budget.plan(500, 3, "fastest")
    with pytest.raises(ValueError):
        Profiler(row_limit=1)


def test_estimate_grows_with_rows_and_columns_and_stops_at_the_limit():
    e = budget.estimate_seconds
    assert e(10_000, 10) < e(100_000, 10) < e(100_000, 40)
    lim = budget.ROW_LIMITS["balanced"]
    assert lim is not None
    # above the limit only reading-scale work grows with the rows
    assert e(lim * 4, 20) - e(lim, 20) < e(lim, 20) - e(lim // 4, 20)
    assert e(10**6, 20, "fast") < e(10**6, 20, "balanced")


# -- the sample -------------------------------------------------------------------------------

def _chi2_p(sample: pl.Series, table: pl.Series) -> float:
    """p-value of a chi-square test of the sample's category counts against the table's
    shares (finite-population correction applied)."""
    from scipy import stats

    want = table.value_counts().sort(table.name)
    got = dict(sample.value_counts().rows())
    labels = want[table.name].to_list()
    share = want["count"].to_numpy() / table.len()
    obs = np.array([got.get(lab, 0) for lab in labels], dtype=float)
    exp = share * sample.len()
    fpc = 1.0 - sample.len() / table.len()
    chi2 = float(((obs - exp) ** 2 / exp).sum()) / fpc
    return float(stats.chi2.sf(chi2, len(labels) - 1))


def test_sample_keeps_the_shares_of_repeated_rows():
    """Two categorical columns with 100 combinations and nothing else: every row is one of
    100 values, repeated about 1,000 times. The sample holds each combination in its share."""
    r = np.random.default_rng(3)
    n, k = 100_000, 10_000
    w = r.dirichlet(np.ones(100))
    combo = r.choice(100, n, p=w)
    df = pl.DataFrame({"a": (combo // 10).astype(str), "b": (combo % 10).astype(str)})
    key = pl.concat_str(["a", "b"]).alias("ab")
    for seed in (0, 1, 2):
        got = budget.sample_rows(df, k, seed)
        assert got.height == k
        assert _chi2_p(got.select(key).to_series(), df.select(key).to_series()) > 1e-3
        # every combination expected at least 10 times in the sample is in it (the old
        # sample held every copy of about a fifth of the combinations and none of the rest)
        counts = dict(df.select(key).to_series().value_counts().rows())
        seen = set(got.select(key).to_series().to_list())
        assert {c for c, m in counts.items() if m * k / n >= 10} <= seen


def test_sample_keeps_the_share_of_a_very_common_row():
    """30% of the rows are one default-filled record; it is 30% of the sample, within
    sampling error, and the other rows keep their spread."""
    rest = _distinct_table(70_000, seed=5)
    common = rest[:1].with_columns(pl.lit(None).cast(pl.Float64).alias("score"))
    df = pl.concat([rest, pl.concat([common] * 30_000)])
    k = 8_000
    se = np.sqrt(0.3 * 0.7 / k * (1 - k / df.height))
    for seed in (0, 1, 2):
        got = budget.sample_rows(df, k, seed)
        share = float(got.join(common, on=got.columns, how="semi", nulls_equal=True).height) / k
        assert abs(share - 0.3) < 4 * se, (seed, share)


def test_sample_of_a_table_of_one_repeated_row():
    df = pl.concat([_distinct_table(1)] * 5_000)
    got = budget.sample_rows(df, 1_000, seed=0)
    assert got.height == 1_000 and got.unique().height == 1
    fp = Profiler(seed=0, row_limit=1_000, **FAST).fit(df)
    assert fp.manifest.diagnostics["budget"]["fit_rows"] == 1_000


def test_sample_does_not_depend_on_row_order():
    df = _table(3000)
    assert df.unique().height < df.height          # repeated rows are present
    a = budget.sample_rows(df, 700, seed=5)
    b = budget.sample_rows(df.sample(fraction=1.0, shuffle=True, seed=3), 700, seed=5)
    assert a.height == 700
    assert a.equals(b)
    assert not a.equals(budget.sample_rows(df, 700, seed=6))
    assert budget.sample_rows(df, 3000, seed=5) is df


# -- the fit ----------------------------------------------------------------------------------

def test_note_appears_exactly_when_the_limit_is_applied():
    df = _table(1200)
    within = Profiler(seed=1, row_limit=1200, **FAST).fit(df)
    assert "budget" not in within.manifest.diagnostics
    limited = Profiler(seed=1, row_limit=800, **FAST).fit(df)
    rec = limited.manifest.diagnostics["budget"]
    assert rec["fit_rows"] == 800 and rec["source_rows"] == 1200
    assert len(rec["notes"]) == 1 and "800 of the 1,200 rows" in rec["notes"][0]
    assert limited.manifest.dataset.source_records == 1200
    assert limited.manifest.provenance.config["row_limit"] == 800
    # every target is measured on the rows the statistics come from
    assert {t.params["n"] for t in limited.calibration.targets} == {800}


def test_a_fit_within_the_budget_is_unchanged_by_it():
    df = _table(900)
    default = Profiler(seed=2, **FAST).fit(df)
    explicit = Profiler(seed=2, row_limit=None, **FAST).fit(df)
    assert "row_limit" not in default.manifest.provenance.config
    assert "budget" not in default.manifest.diagnostics
    # the configuration records the option, so only the configuration differs
    a = default.manifest.model_dump(mode="json")
    b = explicit.manifest.model_dump(mode="json")
    for m in (a, b):
        m["provenance"].pop("config")
        m["provenance"].pop("config_hash")
        m["provenance"].pop("created_at", None)
    assert a == b


def test_limited_fit_does_not_depend_on_row_order():
    df = _table(1500)
    shuffled = df.sample(fraction=1.0, shuffle=True, seed=9)
    a = Profiler(seed=4, row_limit=1000, **FAST).fit(df)
    b = Profiler(seed=4, row_limit=1000, **FAST).fit(shuffled)
    assert a.content_hash() == b.content_hash()


_CHILD = """
import json, sys
import polars as pl
from ectype.profiler import Profiler
df = pl.read_parquet(sys.argv[1])
fp = Profiler(seed=4, row_limit=1000, joint="gaussian_copula",
              suggest_constraints=False).fit(df)
print(json.dumps({"hash": fp.content_hash(), "budget": fp.manifest.diagnostics["budget"]}))
"""


def test_limited_fit_does_not_depend_on_thread_count(tmp_path: Path):
    path = tmp_path / "t.parquet"
    _table(1500).write_parquet(path)
    out = []
    for threads in ("1", "4"):
        env = {**os.environ, "POLARS_MAX_THREADS": threads, "OMP_NUM_THREADS": threads}
        r = subprocess.run([sys.executable, "-c", _CHILD, str(path)], env=env, cwd=ROOT,
                           capture_output=True, text=True, check=True)
        out.append(json.loads(r.stdout.strip().splitlines()[-1]))
    assert out[0] == out[1]


# -- progress ---------------------------------------------------------------------------------

def test_progress_callback_sees_every_step_and_changes_nothing():
    df = _table(1200)
    events: list[budget.FitProgress] = []
    with_cb = Profiler(seed=3, row_limit=800, progress=events.append, **FAST).fit(df)
    without = Profiler(seed=3, row_limit=800, **FAST).fit(df)
    assert with_cb.content_hash() == without.content_hash()
    stages = [e.stage for e in events]
    assert stages[0] == "column types" and stages[-1] == "done"
    assert "sampling rows" in stages and "joint model" in stages and "targets" in stages
    assert [e.index for e in events] == sorted(e.index for e in events)
    assert all(e.rows == 1200 and e.fit_rows == 800 and e.estimate > 0 for e in events)
    assert all(b.elapsed >= a.elapsed for a, b in zip(events, events[1:]))


def test_progress_reports_reading_a_file(tmp_path: Path):
    path = tmp_path / "t.csv"
    _table(300).write_csv(path)
    events: list[budget.FitProgress] = []
    Profiler(seed=0, progress=events.append, **FAST).fit(path)
    assert events[0].stage == "reading the table" and events[0].estimate == 0
    assert "sampling rows" not in [e.stage for e in events]


# -- the command line -------------------------------------------------------------------------

def _profile(tmp_path: Path, capsys: pytest.CaptureFixture[str], *extra: str
             ) -> tuple[int, str, str]:
    from ectype.cli import main

    src = tmp_path / "t.parquet"
    _table(1200).write_parquet(src)
    rc = main(["profile", str(src), "-o", str(tmp_path / "t.dfp"), "--joint",
               "gaussian_copula", *extra])
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def test_cli_is_silent_on_stderr_by_default(tmp_path, capsys):
    rc, out, err = _profile(tmp_path, capsys)
    assert rc == 0 and err == ""
    assert "budget:" not in out


def test_cli_is_silent_when_the_fit_is_short(tmp_path, capsys):
    rc, out, err = _profile(tmp_path, capsys, "--progress")
    assert rc == 0 and err == ""            # the estimate is far below 10 seconds


def test_cli_progress_when_asked_and_long(tmp_path, capsys, monkeypatch):
    import ectype.cli as cli

    monkeypatch.setattr(cli, "PROGRESS_AFTER", 0.0)
    rc, out, err = _profile(tmp_path, capsys, "--progress")
    assert rc == 0
    lines = err.strip().splitlines()
    assert lines[0].startswith("ectype: fitting 1,200 rows x 7 columns; expected to take")
    assert any(line.endswith("] joint model") for line in lines)
    assert lines[-1].startswith("ectype: fitted in")
    assert out.startswith("wrote ")         # standard output is what it always was
    rc, out2, err2 = _profile(tmp_path, capsys, "--no-progress")
    assert rc == 0 and err2 == ""
    assert out2.splitlines()[1:] == out.splitlines()[1:]


def test_cli_prints_budget_notes(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(budget.ROW_LIMITS, "balanced", 1000)
    rc, out, err = _profile(tmp_path, capsys)
    assert rc == 0 and err == ""
    notes = [line for line in out.splitlines() if line.startswith("  budget: ")]
    assert len(notes) == 1 and "1,000 of the 1,200 rows" in notes[0]
