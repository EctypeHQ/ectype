"""The development-set report and comparison (benchmarks/compete, ``run.py devset``) on small
made-up results files, and the registry. Standard library only: no engine run."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

COMPETE = Path(__file__).resolve().parents[2] / "benchmarks" / "compete"
if str(COMPETE) not in sys.path:
    sys.path.insert(0, str(COMPETE))

from harness import devset  # noqa: E402
from harness import devset_report as R  # noqa: E402


def row(table: str, auc: float | None = 0.7, *, status: str = "ok", mia: float = 0.51,
        cols: list[list[object]] | None = None, feature: float | None = None,
        **extra: object) -> dict[str, object]:
    r: dict[str, object] = {
        "table": table, "status": status, "detection_auc": auc, "detection_auc_sd": 0.01,
        "feature_detection_auc": auc if feature is None else feature,
        "mia_auc": mia, "privacy_risk": "low", "sealed": [80, 100], "holdout": [150, 160],
        "fit_s": 12.5, "ectype_version": "0.1.0", "ectype_src_hash": "abc123",
        "column_aucs": cols if cols is not None else [["b", 0.61], ["a", 0.83], ["c", 0.55]],
    }
    r.update(extra)
    return r


def write(path: Path, rows: list[dict[str, object]], junk: bool = False) -> Path:
    lines = [json.dumps(r) for r in rows]
    if junk:
        lines.insert(1, "{not json")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------------------- reading


def test_load_last_line_wins_and_order_kept(tmp_path):
    p = write(tmp_path / "r.jsonl", [row("t/x/one.csv", 0.9), row("t/y/two.csv", 0.6),
                                     row("t/x/one.csv", 0.8)], junk=True)
    rows, bad = R.load_results(p)
    assert list(rows) == ["t/x/one.csv", "t/y/two.csv"]
    assert rows["t/x/one.csv"]["detection_auc"] == 0.8
    assert bad == 1
    assert R.done_tables(p) == {"t/x/one.csv", "t/y/two.csv"}
    assert R.done_tables(tmp_path / "absent.jsonl") == set()


def test_summary_counts():
    rows = {t: r for t, r in (
        ("a", row("a", 0.97)), ("b", row("b", 0.95)), ("c", row("c", 0.80)),
        ("d", row("d", 0.75)), ("e", row("e", 0.60, mia=0.56)),
        ("f", row("f", None, status="error")), ("g", row("g", 0.99, status="timeout")))}
    s = R.summary(rows)
    assert s["tables"] == 7 and s["ok"] == 5 and s["failures"] == 2
    assert s["median_auc"] == pytest.approx(0.80)       # ok rows only: .97 .95 .80 .75 .60
    assert s["n_bad"] == 2                               # 0.95 counts as "0.95 or worse"
    assert s["n_good"] == 2                              # 0.75 counts as "0.75 or better"
    assert s["worst_mia"] == pytest.approx(0.56)


def test_top_columns_sorted_and_tolerant():
    r = row("a", cols=[["b", 0.61], ["a", 0.83], ["bad"], ["c", "x"], ["d", 0.7]])
    assert R.top_columns(r) == [("a", 0.83), ("d", 0.7)]
    assert R.top_columns(row("a", cols=[])) == []


# ------------------------------------------------------------------------------- report


def test_report_page(tmp_path):
    rows, _ = R.load_results(write(tmp_path / "r.jsonl", [
        row("theme/set/one.csv", 0.912, cols=[["x|y", 0.88], ["z", 0.71], ["w", 0.5]],
            protocol={"cap": 60000, "split_seed": 0}),
        row("theme/set/two.csv", None, status="error", stage="fit",
            error="ValueError: something broke"),
    ]))
    page = R.render_report(rows, source="r.jsonl")
    assert page.startswith("# Development set results")
    assert "Protocol: cap 60000, split_seed 0" in page
    assert "| median feature-column AUC | 0.912 |" in page
    assert "| failures | 1 |" in page
    line = next(ln for ln in page.splitlines() if ln.startswith("| set/one.csv"))
    assert "0.912 ± 0.010" in line and "x\\|y 0.88" in line and "z 0.71" in line
    assert "80/100" in line and "150/160" in line and "0.510" in line and "12.5" in line
    bad = next(ln for ln in page.splitlines() if ln.startswith("| set/two.csv"))
    assert "error (fit)" in bad
    assert "## Failures" in page and "something broke" in page


# ------------------------------------------------------------------------------- compare


def test_compare_pass_and_moves():
    base = {t: row(t, a) for t, a in (("s/a.csv", 0.90), ("s/b.csv", 0.70), ("s/c.csv", 0.6))}
    new = {"s/a.csv": row("s/a.csv", 0.80), "s/b.csv": row("s/b.csv", 0.75),
           "s/c.csv": row("s/c.csv", 0.61)}
    text, code = R.compare(base, new, noise=0.02)
    assert code == R.EXIT_PASS
    assert "moved beyond 0.02: 1 better, 1 worse" in text
    assert "better: s/a.csv -0.100" in text and "worse:  s/b.csv +0.050" in text
    assert "c.csv" not in "".join(ln for ln in text.splitlines() if "better:" in ln
                                  or "worse:" in ln)
    assert "median feature-column AUC" in text and "RESULT: PASS" in text


def test_compare_below_chance_counts_as_chance():
    base = {"s/a.csv": row("s/a.csv", 0.40)}
    new = {"s/a.csv": row("s/a.csv", 0.51)}
    text, code = R.compare(base, new, noise=0.02)
    assert code == R.EXIT_PASS and "0 better, 0 worse" in text


def test_compare_newly_failing_table_fails():
    base = {"s/a.csv": row("s/a.csv"), "s/b.csv": row("s/b.csv", status="error")}
    new = {"s/a.csv": row("s/a.csv", None, status="timeout", stage="fit",
                          error="stopped after 60 min"),
           "s/b.csv": row("s/b.csv", status="error")}
    text, code = R.compare(base, new)
    assert code == R.EXIT_FAIL
    assert "FAIL: s/a.csv newly fails: timeout at fit" in text
    assert "s/b.csv newly" not in text                   # failed in both: not new


def test_compare_membership_rise_fails_beyond_tolerance_only():
    base = {"s/a.csv": row("s/a.csv", mia=0.52), "s/b.csv": row("s/b.csv", mia=0.45)}
    small = {"s/a.csv": row("s/a.csv", mia=0.535), "s/b.csv": row("s/b.csv", mia=0.515)}
    assert R.compare(base, small, mia_tol=0.02)[1] == R.EXIT_PASS   # 0.45 counts as 0.5
    big = {"s/a.csv": row("s/a.csv", mia=0.55), "s/b.csv": row("s/b.csv", mia=0.45)}
    text, code = R.compare(base, big, mia_tol=0.02)
    assert code == R.EXIT_FAIL
    assert "FAIL: membership AUC rises beyond 0.02: s/a.csv 0.520 -> 0.550" in text


def test_compare_membership_rise_inside_the_runs_interval_is_a_check_not_a_failure():
    base = {"s/a.csv": row("s/a.csv", mia=0.52)}
    # a tiny holdout: the rise is beyond the tolerance but the base value is inside the
    # new run's own 95% interval
    wide = {"s/a.csv": {**row("s/a.csv", mia=0.556), "mia_auc_lo": 0.44, "mia_auc_hi": 0.67,
                        "holdout_rows": 36}}
    text, code = R.compare(base, wide, mia_tol=0.02)
    assert code == R.EXIT_PASS
    assert "CHECK: membership AUC rises beyond 0.02" in text and "36 holdout rows" in text
    assert "RESULT: PASS (1 membership rise(s) to confirm" in text
    # a large holdout: the same rise with a narrow interval above the base value fails
    narrow = {"s/a.csv": {**row("s/a.csv", mia=0.556), "mia_auc_lo": 0.545, "mia_auc_hi": 0.567,
                          "holdout_rows": 12000}}
    text, code = R.compare(base, narrow, mia_tol=0.02)
    assert code == R.EXIT_FAIL and "FAIL: membership AUC rises beyond 0.02" in text
    # no interval recorded: the old rule applies
    assert R.compare(base, {"s/a.csv": row("s/a.csv", mia=0.556)}, mia_tol=0.02)[1] == R.EXIT_FAIL


def test_compare_missing_table_is_incomplete_and_new_tables_listed():
    base = {"s/a.csv": row("s/a.csv"), "s/b.csv": row("s/b.csv")}
    new = {"s/a.csv": row("s/a.csv"), "s/n.csv": row("s/n.csv")}
    text, code = R.compare(base, new)
    assert code == R.EXIT_INCOMPLETE
    assert "INCOMPLETE: s/b.csv has no row in new" in text
    assert "absent -> ok" in text                        # a table only the new file has


def test_compare_cli_exit_code(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("compete_run", COMPETE / "run.py")
    assert spec and spec.loader
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    b = write(tmp_path / "b.jsonl", [row("s/a.csv")])
    n = write(tmp_path / "n.jsonl", [row("s/a.csv", None, status="crashed")])
    assert run.main(["devset", "compare", "--base", str(b), "--new", str(b)]) == 0
    assert run.main(["devset", "compare", "--base", str(b), "--new", str(n)]) == 1
    out = tmp_path / "page.md"
    assert run.main(["devset", "report", str(b), "--out", str(out)]) == 0
    assert "| tables | 1 |" in out.read_text(encoding="utf-8")


# ------------------------------------------------------------------------------- registry


def test_registry_lists_thirty_relative_paths():
    tables = devset.load_registry()
    assert len(tables) == 30
    for t in tables:
        assert not Path(t.path).is_absolute() and ":" not in t.path and "\\" not in t.path
        assert t.bytes and t.sha256 and len(t.sha256) == 64 and t.source.startswith("http")


def test_registry_rejects_bad_paths(tmp_path):
    for bad in ('C:/data/x.csv', '/abs/x.csv', 'a/../x.csv', 'a\\\\x.csv'):
        p = tmp_path / "t.toml"
        p.write_text(f'[[table]]\npath = "{bad}"\n', encoding="utf-8")
        with pytest.raises(ValueError):
            devset.load_registry(p)
    p.write_text('[[table]]\npath = "a/x.csv"\n[[table]]\npath = "a/x.csv"\n',
                 encoding="utf-8")
    with pytest.raises(ValueError, match="twice"):
        devset.load_registry(p)


def test_select_subset():
    tables = [devset.Table("t/a/one.csv"), devset.Table("t/b/two.csv"),
              devset.Table("t/b/three.csv")]
    assert [t.id for t in devset.select(tables, None)] == [t.id for t in tables]
    assert [t.id for t in devset.select(tables, ["three", "t/a/one.csv"])] == [
        "t/a/one.csv", "t/b/three.csv"]                  # registry order kept
    with pytest.raises(ValueError, match="matches 2"):
        devset.select(tables, ["t/b"])
    with pytest.raises(ValueError, match="no table"):
        devset.select(tables, ["nothing"])


def test_the_feature_column_score_is_the_headline():
    """A table is judged on its feature columns: an identifier column is regenerated, so the
    all-column classifier always tells it apart."""
    rows = {"a": row("a", 1.0, feature=0.62, non_feature_columns=["id"],
                     cols=[["id", 1.0], ["x", 0.58], ["y", 0.55]]),
            "b": row("b", 0.70, feature=0.70)}
    s = R.summary(rows)
    assert s["median_auc"] == pytest.approx(0.66) and s["median_all_auc"] == pytest.approx(0.85)
    assert s["n_bad"] == 0
    assert R.top_columns(rows["a"]) == [("x", 0.58), ("y", 0.55)]
    assert R.top_columns(rows["a"], features_only=False)[0] == ("id", 1.0)
    text, code = R.compare(rows, {"a": row("a", 1.0, feature=0.55), "b": row("b", 0.70)})
    assert "1 better, 0 worse" in text and code == R.EXIT_PASS


# ------------------------------------------------------------------- failing-targets read-out

def test_failing_targets_lists_what_did_not_pass():
    from types import SimpleNamespace as NS

    def res(i, passed):
        return NS(id=f"t{i}", metric="univariate.ks", family="univariate.ks", columns=["a"],
                  distance=0.2, tolerance=0.1, passed=passed, reference={"q": 1},
                  candidate={"q": 2}, error=None)

    rep = NS(sections={"sealed": NS(results=[res(1, True), res(2, False)]),
                       "calibration": NS(results=[res(3, False)])})
    out = devset.failing_targets(rep)
    assert [(r["section"], r["id"]) for r in out] == [("sealed", "t2"), ("calibration", "t3")]
    assert out[0]["reference"] == {"q": 1} and out[0]["candidate"] == {"q": 2}
    assert set(out[0]) == {"section", "id", "metric", "family", "columns", "distance",
                           "tolerance", "reference", "candidate", "error"}
