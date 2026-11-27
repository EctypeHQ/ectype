"""The comparison report end to end: ``compare_report`` and ``ectype report A.dfp B.dfp``.

The page itself is tested in ``test_report_drift.py``; here: the API, the size budget (fewer
changed columns drawn with a chart, never a failure) and the command's messages.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_report_drift import (
    SEED_A,
    SEED_SAME,
    SEED_SHIFTED,
    _table,
    _text,
    check_drift_page,
    wide_view,
)

import ectype.reporting as reporting
from ectype.cli import main
from ectype.reporting import ComparisonReport, compare_report
from ectype.reporting.drift import render_drift, summary
from ectype.reporting.view import DriftView


@pytest.fixture(scope="module")
def paths(tmp_path_factory) -> tuple[Path, Path, Path]:
    """Three saved fingerprints: a reference, a second sample of the same distribution and a
    shifted table with one column dropped and one added."""
    import ectype

    d = tmp_path_factory.mktemp("compare")
    a = ectype.fit(_table(SEED_A), name="accounts", seed=1).save(d / "jan.dfp")
    same = ectype.fit(_table(SEED_SAME), name="accounts", seed=1).save(d / "feb.dfp")
    shifted = ectype.fit(_table(SEED_SHIFTED, shift=25.0, mix=[0.25, 0.3, 0.3, 0.15],
                                drop="member", add=True), name="accounts",
                         seed=1).save(d / "mar.dfp")
    return Path(a), Path(same), Path(shifted)


def _run(argv, capsys):
    rc = main([str(a) for a in argv])
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


# -- the API ----------------------------------------------------------------------------------


def test_compare_report_from_paths_and_from_fingerprints(paths):
    import ectype

    a, _, shifted = paths
    rep = compare_report(a, shifted)
    assert isinstance(rep, ComparisonReport)
    assert rep.verdict == "drift" and rep.charted is None and rep.warnings == []
    page = rep.to_html_string()
    check_drift_page(page)
    assert rep.size_bytes == len(page.encode("utf-8"))
    by = {c.name: c.status for c in rep.view.columns}
    assert by["amount"] == "drifted" and by["score"] == "added" and by["member"] == "removed"

    loaded = compare_report(ectype.load(a), ectype.load(shifted))
    assert loaded.view.to_dict() == rep.view.to_dict()
    assert loaded.to_html_string() == page


def test_summary_is_short_and_says_the_verdict(paths):
    a, same, shifted = paths
    lines = compare_report(a, shifted).summary().splitlines()
    assert lines[0] == "Two fingerprints of accounts"
    assert lines[1].startswith("Drift found: ")
    assert lines[2].startswith("Columns: ") and "1 added" in lines[2] and "1 removed" in lines[2]
    assert lines[3].startswith("Most changed: ")
    assert len(lines) == 4
    steady = compare_report(a, same)
    assert steady.verdict == "none"
    assert steady.summary().splitlines()[1].startswith("No drift found: ")
    assert str(steady) == steady.summary()


def test_to_dict_is_strict_json_and_writes(paths, tmp_path):
    a, _, shifted = paths
    rep = compare_report(a, shifted, title="January and March")
    d = rep.to_dict()
    assert d["report"] == "comparison" and d["verdict"] == "drift"
    json.dumps(d, allow_nan=False)
    out = rep.to_json(tmp_path / "deep" / "c.json")
    assert json.loads(out.read_text(encoding="utf-8"))["view"]["verdict"] == "drift"
    page = rep.to_html(tmp_path / "deep" / "c.html").read_text(encoding="utf-8")
    assert "<title>January and March</title>" in page


def test_bad_arguments(paths):
    a, same, _ = paths
    with pytest.raises(ValueError, match="sensitivity"):
        compare_report(a, same, sensitivity="bogus")
    with pytest.raises(ValueError, match="at least 100,000"):
        compare_report(a, same, max_bytes=10)
    with pytest.raises(TypeError, match="the second is builtins.int"):
        compare_report(a, 3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="title"):
        compare_report(a, same, title=3)  # type: ignore[arg-type]


def test_sensitivity_reaches_the_decision(paths):
    a, _, shifted = paths
    strict = compare_report(a, shifted, sensitivity="strict")
    lenient = compare_report(a, shifted, sensitivity="lenient")
    assert strict.view.q is not None and lenient.view.q is not None
    assert strict.view.q > lenient.view.q
    assert (strict.view.n_drifted or 0) >= (lenient.view.n_drifted or 0)


# -- the size budget --------------------------------------------------------------------------


def test_max_cards_lists_the_rest_in_a_table():
    v = wide_view(60, 30)
    full = render_drift(v)
    cut = render_drift(v, max_cards=10)
    check_drift_page(cut)                      # every link still has its target
    assert full.count('<article class="col dcol"') == 30
    assert cut.count('<article class="col dcol"') == 10
    assert "Other changed columns (20)" in _text(cut)
    assert len(cut) < len(full)
    none = render_drift(v, max_cards=0)
    check_drift_page(none)
    assert none.count('<article class="col dcol"') == 0
    assert "Changed columns (30)" in _text(none)
    assert "No column drifted or changed." not in _text(none)


def test_over_budget_draws_fewer_charts_and_says_so(monkeypatch):
    import ectype.reporting.adapter as adapter

    v = wide_view(300, 300)
    monkeypatch.setattr(adapter, "compare_view", lambda a, b, sensitivity="standard": v)
    whole = compare_report("a.dfp", "b.dfp", max_bytes=50_000_000)
    assert whole.charted is None and whole.warnings == []
    budget = max(100_000, whole.size_bytes // 3)
    cut = compare_report("a.dfp", "b.dfp", max_bytes=budget)
    assert cut.charted is not None and cut.charted < 300
    assert cut.size_bytes <= budget
    assert len(cut.warnings) == 1
    w = cut.warnings[0]
    assert "changed columns the page would be" in w and "--max-bytes" in w
    page = cut.to_html_string()
    check_drift_page(page)
    assert "changed columns the page would be" in _text(page)      # the page says so too
    assert page.count('<article class="col dcol"') == cut.charted
    assert cut.summary().splitlines()[-1].startswith("warning: ")
    assert not cut.summary(warnings=False).splitlines()[-1].startswith("warning: ")


def test_a_budget_nothing_fits_still_gives_a_page(monkeypatch):
    import ectype.reporting.adapter as adapter

    v = wide_view(1200, 40)
    monkeypatch.setattr(adapter, "compare_view", lambda a, b, sensitivity="standard": v)
    rep = compare_report("a.dfp", "b.dfp", max_bytes=100_000)
    assert rep.charted == 0 and rep.size_bytes > 100_000
    assert rep.warnings[-1].startswith("The page is ") and "over the 100 KB budget" in \
        rep.warnings[-1]
    check_drift_page(rep.to_html_string())


def test_summary_of_an_empty_view():
    assert summary(DriftView()).splitlines()[0] == "Two fingerprints compared"
    assert reporting.ComparisonReport(DriftView()).to_html_string().startswith("<!doctype html>")


# -- the command ------------------------------------------------------------------------------


def test_two_fingerprints_write_the_comparison_page(paths, tmp_path, capsys):
    a, _, shifted = paths
    out = tmp_path / "c.html"
    rc, text, err = _run(["report", a, shifted, "-o", out, "--json", tmp_path / "c.json"],
                         capsys)
    assert rc == 0 and err == ""
    lines = text.splitlines()
    assert lines[0] == "Two fingerprints of accounts" and lines[1].startswith("Drift found: ")
    assert lines[-2].startswith(f"wrote {out} (") and \
        lines[-2].endswith("comparison of two fingerprints)")
    assert lines[-1] == f"wrote {tmp_path / 'c.json'}"
    check_drift_page(out.read_text(encoding="utf-8"))
    assert json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))["report"] == \
        "comparison"


def test_drift_is_not_a_failure_of_the_command(paths, tmp_path, capsys):
    a, same, shifted = paths
    assert _run(["report", a, shifted, "-o", tmp_path / "1.html"], capsys)[0] == 0
    rc, text, _ = _run(["report", a, same, "-o", tmp_path / "2.html"], capsys)
    assert rc == 0 and "No drift found" in text


def test_default_name_and_no_overwrite(paths, tmp_path, capsys, monkeypatch):
    a, same, _ = paths
    monkeypatch.chdir(tmp_path)
    rc, text, _ = _run(["report", a, same], capsys)
    assert rc == 0 and (tmp_path / "jan-vs-feb-report.html").exists()
    rc, _, err = _run(["report", a, same], capsys)
    assert rc == 2 and "output exists: jan-vs-feb-report.html (pass --force" in err
    assert _run(["report", a, same, "--force"], capsys)[0] == 0


@pytest.mark.parametrize(("extra", "said"), [
    (["--columns", "amount"], "--columns applies to the report of one input"),
    (["--detail", "list"], "--detail applies to the report of one input"),
    (["--policy", "strict"], "--policy applies to the report of one input"),
])
def test_options_of_the_single_report_are_refused(extra, said, paths, tmp_path, capsys):
    a, same, _ = paths
    rc, _, err = _run(["report", a, same, "-o", tmp_path / "x.html", *extra], capsys)
    assert rc == 2 and said in err and not (tmp_path / "x.html").exists()


def test_usage_errors(paths, tmp_path, capsys):
    a, same, shifted = paths
    rc, _, err = _run(["report", a, same, shifted], capsys)
    assert rc == 2 and "not 3" in err
    rc, _, err = _run(["report", a, "--sensitivity", "strict", "-o", tmp_path / "x.html"],
                      capsys)
    assert rc == 2 and "--sensitivity applies to a comparison" in err
    table = tmp_path / "t.csv"
    table.write_text("a,b\n1,2\n", encoding="utf-8")
    rc, _, err = _run(["report", a, table, "-o", tmp_path / "x.html"], capsys)
    assert rc == 2 and "a comparison takes two fingerprints (.dfp)" in err and "t.csv" in err
    rc, _, err = _run(["report", a, tmp_path / "missing.dfp"], capsys)
    assert rc == 2 and "input not found" in err


def test_sensitivity_option(paths, tmp_path, capsys):
    a, _, shifted = paths
    rc, _, _ = _run(["report", a, shifted, "-o", tmp_path / "s.html", "--sensitivity",
                     "strict"], capsys)
    assert rc == 0
    assert "sensitivity strict" in _text((tmp_path / "s.html").read_text(encoding="utf-8"))
