"""``ectype report`` (ADR-0016): the command around :func:`ectype.reporting.report`.

Runs through ``ectype.cli.main`` with the saved compatibility fingerprints (no fit), except for
the table input, which fits a tiny table.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ectype._version import FORMAT_VERSION
from ectype.cli import main
from ectype.reporting import DETAIL_CHOICES

ROOT = Path(__file__).resolve().parents[2]
COMPAT = ROOT / "tests" / "compat" / "fingerprints" / FORMAT_VERSION
SECTIONS = ("overview", "quality", "columns", "relationships", "structure", "privacy", "alerts",
            "reading")


@pytest.fixture(scope="module")
def fp_src(tmp_path_factory) -> Path:
    saved = COMPAT / "plain.dfp"
    if saved.exists():
        return saved
    sys.path.insert(0, str(ROOT / "tests" / "compat"))
    from make_fingerprints import plain_table

    from ectype.profiler import Profiler

    return Profiler(name="plain-orders").fit(plain_table()).save(
        tmp_path_factory.mktemp("cli") / "plain.dfp")


@pytest.fixture
def fp_path(fp_src, tmp_path) -> Path:
    """A copy of the fingerprint in this test's folder, named ``orders.dfp``."""
    return Path(shutil.copy(fp_src, tmp_path / "orders.dfp"))


def _run(argv, capsys):
    rc = main([str(a) for a in argv])
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def _page_ok(path: Path) -> str:
    page = path.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>") and page.endswith("</html>")
    assert [s for s in SECTIONS if f'<section id="{s}"' not in page] == []
    return page


def test_writes_the_page_and_prints_summary_and_path(fp_path, tmp_path, capsys):
    out = tmp_path / "pages" / "orders.html"
    rc, stdout, err = _run(["report", fp_path, "-o", out], capsys)
    assert rc == 0, err
    assert err == ""
    _page_ok(out)
    lines = stdout.splitlines()
    assert lines[0].startswith("plain-orders: 500 rows x 6 columns")
    [wrote] = [ln for ln in lines if ln.startswith("wrote ")]
    assert wrote.startswith(f"wrote {out} (") and wrote.endswith(", 6 columns, full detail)")
    assert " KB, " in wrote
    assert lines[-1] == wrote                           # nothing after it: no warnings
    assert "fitted in memory" not in stdout
    assert not list(out.parent.glob("*.tmp"))           # the temp file is gone


def test_default_output_name(fp_path, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rc, stdout, err = _run(["report", fp_path], capsys)
    assert rc == 0, err
    _page_ok(tmp_path / "orders-report.html")
    assert "wrote orders-report.html (" in stdout


def test_overwrites_an_existing_output_like_every_command(fp_path, tmp_path, capsys):
    out = tmp_path / "page.html"
    out.write_text("old page", encoding="utf-8")
    rc, _, err = _run(["report", fp_path, "-o", out], capsys)
    assert rc == 0, err
    _page_ok(out)
    rc, _, err = _run(["report", fp_path, "-o", out, "--force"], capsys)  # still accepted
    assert rc == 0, err
    _page_ok(out)


def test_missing_input(tmp_path, capsys):
    rc, _, err = _run(["report", tmp_path / "nope.dfp", "-o", tmp_path / "x.html"], capsys)
    assert rc == 2 and err.startswith("ectype: error: input not found:")
    assert not (tmp_path / "x.html").exists()


@pytest.mark.parametrize("case", ["not_a_zip", "flipped_byte", "empty"])
def test_bad_fingerprints_exit_3(case, fp_path, tmp_path, capsys):
    bad = tmp_path / "bad.dfp"
    if case == "not_a_zip":
        bad.write_text("name,amount\na,1\n", encoding="utf-8")
    elif case == "empty":
        bad.write_bytes(b"")
    else:
        data = bytearray(fp_path.read_bytes())
        data[len(data) // 2] ^= 0xFF
        bad.write_bytes(bytes(data))
    rc, stdout, err = _run(["report", bad, "-o", tmp_path / "x.html"], capsys)
    assert rc == 3 and stdout == ""
    assert len(err.strip().splitlines()) == 1
    assert err.startswith("ectype: error: IntegrityError: ")
    assert "not a valid fingerprint archive" in err
    if case == "not_a_zip":   # a table passed where a fingerprint belongs: say what to do
        assert "ectype profile" in err
    assert not (tmp_path / "x.html").exists()


def test_output_must_be_html(fp_path, tmp_path, capsys):
    rc, _, err = _run(["report", fp_path, "-o", tmp_path / "x.pdf"], capsys)
    assert rc == 2 and "must end in .html or .htm" in err
    rc, _, err = _run(["report", fp_path, "-o", tmp_path / "x.HTM"], capsys)
    assert rc == 0, err


def test_columns(fp_path, tmp_path, capsys):
    out = tmp_path / "x.html"
    rc, stdout, err = _run(["report", fp_path, "-o", out, "--columns", "amount, region"], capsys)
    assert rc == 0, err
    assert "2 columns, full detail)" in stdout
    assert "Showing 2 of 6 columns." in _page_ok(out)
    rc, _, err = _run(["report", fp_path, "-o", tmp_path / "y.html", "--columns",
                       "amount,colour,size"], capsys)
    assert rc == 2
    assert err.strip() == "ectype: error: --columns: unknown columns: 'colour', 'size'"
    assert not (tmp_path / "y.html").exists()
    rc, _, err = _run(["report", fp_path, "-o", tmp_path / "z.html", "--columns", " , "],
                      capsys)
    assert rc == 2 and "--columns names no column" in err


@pytest.mark.parametrize("detail", ["auto", "full", "compact", "list"])
def test_detail(detail, fp_path, tmp_path, capsys):
    out = tmp_path / "x.html"
    rc, stdout, err = _run(["report", fp_path, "-o", out, "--detail", detail], capsys)
    assert rc == 0, err
    level = "full" if detail == "auto" else detail
    assert f"6 columns, {level} detail)" in stdout
    _page_ok(out)


def test_detail_choices_match_the_api():
    import argparse

    from ectype.cli import build_parser

    sub = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    rp = sub.choices["report"]
    [act] = [a for a in rp._actions if a.dest == "detail"]
    assert tuple(act.choices) == DETAIL_CHOICES


def test_json(fp_path, tmp_path, capsys):
    out, js = tmp_path / "x.html", tmp_path / "data" / "x.json"
    rc, stdout, err = _run(["report", fp_path, "-o", out, "--json", js], capsys)
    assert rc == 0, err
    d = json.loads(js.read_text(encoding="utf-8"))
    assert d["report"] == "profile" and d["detail"] == "full"
    assert d["view"]["overview"]["name"] == "plain-orders"
    assert f"wrote {js}" in stdout
    rc, _, err = _run(["report", fp_path, "-o", tmp_path / "y.html", "--json", js], capsys)
    assert rc == 0, err  # an existing JSON output is overwritten too


def test_max_bytes_and_title(fp_path, tmp_path, capsys):
    rc, _, err = _run(["report", fp_path, "-o", tmp_path / "x.html", "--max-bytes", "99999"],
                      capsys)
    assert rc == 2 and "--max-bytes must be at least 100000" in err
    rc, _, err = _run(["report", fp_path, "-o", tmp_path / "x.html", "--max-bytes", "lots"],
                      capsys)
    assert rc == 2
    rc, stdout, err = _run(["report", fp_path, "-o", tmp_path / "x.html", "--max-bytes",
                            "100000", "--title", "Orders, first look"], capsys)
    assert rc == 0, err
    assert "Orders, first look" in _page_ok(tmp_path / "x.html")


def test_warnings_are_printed_last(tmp_path, capsys):
    src = COMPAT / "features-gaussian_copula.dfp"
    if not src.exists():
        pytest.skip("compat fingerprints missing (run tests/compat/make_fingerprints.py)")
    rc, stdout, err = _run(["report", src, "-o", tmp_path / "x.html", "--detail", "full",
                            "--max-bytes", "100000"], capsys)
    assert rc == 0, err
    lines = stdout.splitlines()
    assert lines[-1].startswith("warning: The page is ") and "over the 100 KB budget" in lines[-1]
    assert lines[-2].startswith("wrote ") and lines[-2].endswith("full detail)")


def test_two_fingerprints_give_a_comparison_page(fp_path, tmp_path, capsys):
    # the comparison itself is tested in test_report_compare.py
    out = tmp_path / "x.html"
    rc, text, err = _run(["report", fp_path, fp_path, "-o", out], capsys)
    assert rc == 0 and err == ""
    assert "No drift found" in text and "comparison of two fingerprints" in text
    assert '<section id="changed"' in out.read_text(encoding="utf-8")


def test_a_table_input_is_fitted_and_reported(tmp_path, capsys, monkeypatch):
    rng = np.random.default_rng(3)
    n = 300
    pl.DataFrame({
        "amount": np.round(rng.gamma(2.0, 10.0, n), 2),
        "items": rng.poisson(2, n),
        "region": rng.choice(["north", "south", "east"], n),
        "member": rng.random(n) < 0.4,
        "score": rng.normal(50, 10, n),
    }).write_csv(tmp_path / "shop.csv")
    monkeypatch.chdir(tmp_path)
    rc, stdout, err = _run(["report", "shop.csv", "--policy", "strict"], capsys)
    assert rc == 0, err
    page = _page_ok(tmp_path / "shop-report.html")
    # the page is headed with the file's name, at report time (ADR-0015, addendum)
    assert '<h1 id="overview-h">shop</h1>' in page
    assert stdout.splitlines()[0].startswith("shop: 300 rows x 5 columns")
    assert "Policy strict" in stdout
    assert ("fitted in memory; the fingerprint was not saved (ectype profile keeps one)"
            in stdout.splitlines())
    assert not list(tmp_path.glob("*.dfp"))


def test_policy_with_a_fingerprint_is_a_usage_error(fp_path, tmp_path, capsys):
    rc, _, err = _run(["report", fp_path, "-o", tmp_path / "x.html", "--policy", "strict"],
                      capsys)
    assert rc == 2 and "--policy applies to a table" in err


def test_help(capsys):
    rc, stdout, _ = _run(["report", "--help"], capsys)
    assert rc == 0
    assert "usage: ectype report" in stdout and "built from the fingerprint alone" in stdout
    rc, stdout, _ = _run(["--help"], capsys)
    assert rc == 0 and "one-page HTML profile of a fingerprint" in stdout


def test_open_calls_the_browser(fp_path, tmp_path, capsys, monkeypatch):
    import webbrowser

    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **k: opened.append(url) or True)
    rc, _, err = _run(["report", fp_path, "-o", tmp_path / "x.html", "--open"], capsys)
    assert rc == 0, err
    assert opened == [(tmp_path / "x.html").resolve().as_uri()]


def _fingerprint(tmp_path: Path, name: str | None) -> Path:
    import ectype

    rng = np.random.default_rng(5)
    df = pl.DataFrame({"x": rng.normal(size=200), "k": rng.choice(["a", "b"], 200)})
    fp = ectype.fit(df, suggest_constraints=False, max_pairs=0,
                    **({} if name is None else {"name": name}))
    path = tmp_path / "q3_ledger.dfp"
    fp.save(path)
    return path


@pytest.mark.parametrize(("name", "title", "heading"), [
    (None, None, "q3_ledger"),              # unnamed: the stem of the file reported on
    ("north_sales", None, "north_sales"),   # a stored name that is not the default
    ("north_sales", "Quarterly", "Quarterly"),   # --title wins
    (None, "Quarterly", "Quarterly"),
])
def test_report_heading_of_a_fingerprint(tmp_path, capsys, name, title, heading):
    import hashlib

    path = _fingerprint(tmp_path, name)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    out = tmp_path / "page.html"
    argv = ["report", path, "-o", out] + (["--title", title] if title else [])
    rc, stdout, err = _run(argv, capsys)
    assert rc == 0, err
    page = _page_ok(out)
    assert f'<h1 id="overview-h">{heading}</h1>' in page
    if title is None:
        assert stdout.splitlines()[0].startswith(f"{heading}: 200 rows")
    # the report never changes the fingerprint
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_display_name_is_display_only():
    import ectype

    rng = np.random.default_rng(5)
    fp = ectype.fit(pl.DataFrame({"x": rng.normal(size=200)}), suggest_constraints=False,
                    max_pairs=0)
    content = fp.content_hash()
    rep = ectype.report(fp, display_name="shop")
    assert rep.view.overview.name == "shop" and rep.summary().startswith("shop: 200 rows")
    assert fp.manifest.dataset.name == "dataset"
    assert fp.content_hash() == content
    named = ectype.fit(pl.DataFrame({"x": rng.normal(size=200)}), suggest_constraints=False,
                       max_pairs=0, name="kept")
    assert ectype.report(named, display_name="shop").view.overview.name == "kept"
