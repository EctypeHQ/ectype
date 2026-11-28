"""The public API of the profile report (ADR-0016): ``ectype.report`` and ``ProfileReport``.

Fingerprints come from the saved compatibility files (``tests/compat/fingerprints``) where a
test only needs one; the size logic is tested on views built by hand, so no wide fit is needed.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

import ectype
from ectype._version import FORMAT_VERSION
from ectype.reporting import (
    COMPACT_MAX_COLUMNS,
    DEFAULT_MAX_BYTES,
    DETAIL_CHOICES,
    FULL_MAX_COLUMNS,
    ProfileReport,
    _render_within,
    report,
)
from ectype.reporting.select import select_columns
from ectype.reporting.view import (
    ColumnView,
    Computed,
    EntityAttribute,
    EntityGroup,
    Histogram,
    Level,
    Levels,
    Matrix,
    Ordering,
    Overview,
    Pair,
    PersonalColumn,
    PooledColumn,
    Privacy,
    ReferenceKey,
    Relationships,
    ReportView,
    Structure,
    SumRule,
    Unread,
    WeeklyPattern,
)

ROOT = Path(__file__).resolve().parents[2]
COMPAT = ROOT / "tests" / "compat" / "fingerprints" / FORMAT_VERSION
SECTIONS = ("overview", "quality", "columns", "relationships", "structure", "privacy", "alerts",
            "reading")


@pytest.fixture(scope="module")
def fp_path(tmp_path_factory) -> Path:
    """A fingerprint of the feature table: the saved one, or a fresh fit if it is missing."""
    saved = COMPAT / "features-gaussian_copula.dfp"
    if saved.exists():
        return saved
    sys.path.insert(0, str(Path(__file__).parent))
    from report_table import fit_feature_table

    return fit_feature_table("gaussian_copula", n=1500).save(
        tmp_path_factory.mktemp("api") / "features.dfp")


@pytest.fixture(scope="module")
def fp(fp_path):
    return ectype.load(str(fp_path))


@pytest.fixture(scope="module")
def rep(fp_path) -> ProfileReport:
    return report(fp_path)


def _sections_present(page: str) -> list[str]:
    return [s for s in SECTIONS if f'<section id="{s}"' not in page]


# -- hand-built views -------------------------------------------------------------------------


def _hist(seed: int) -> Histogram:
    edges = [float(i + seed % 7) for i in range(41)]
    return Histogram(edges=edges, shares=[1 / 40] * 40,
                     quantiles=[[p, edges[0] + 40 * p] for p in (0.05, 0.25, 0.5, 0.75, 0.95)],
                     mean=20.0, sd=5.0, low=edges[0], high=edges[-1])


def _wide_view(n: int, *, charts: bool = True) -> ReportView:
    cols = []
    for i in range(n):
        c = ColumnView(name=f"c{i:04d}", index=i, logical_type="continuous", role="feature",
                       handling="modeled", missing=0.01, distinct=500, model_kind="normal",
                       notes=[f"note {i}"])
        if charts:
            c.histogram = _hist(i)
        cols.append(c)
    return ReportView(overview=Overview(name="wide", rows=10_000, columns=n,
                                        format_version="0.4.0"), columns=cols)


def _small_view() -> ReportView:
    """Six columns with one of each structure, for the selection tests."""
    names = ["a", "b", "c", "d", "e", "f"]
    cols = [ColumnView(name=n, index=i, logical_type="continuous", handling="modeled",
                       histogram=_hist(i)) for i, n in enumerate(names)]
    cols[4] = ColumnView(name="e", index=4, logical_type="categorical", handling="pseudonym",
                         levels=Levels(bars=[Level("tok1", 0.6), Level("tok2", 0.4)]))
    return ReportView(
        overview=Overview(name="small", rows=1000, columns=6),
        columns=cols,
        relationships=Relationships(
            pairs=[Pair("a", "b", "spearman", 0.9, 1), Pair("a", "c", "spearman", 0.5, -1),
                   Pair("d", "f", "spearman", 0.3, 1)],
            n_pairs=15,
            matrix=Matrix(columns=["a", "b", "c"],
                          values=[[1.0, 0.9, 0.5], [0.9, 1.0, 0.2], [0.5, 0.2, 1.0]]),
            left_out=["f"]),
        structure=Structure(
            orderings=[Ordering(target="b", lower=["a"], how="gap", base="a")],
            computed=[Computed(column="c", formula="a * 2", inputs=["a"])],
            sums=[SumRule(total="d", parts=["a", "b"])],
            entities=[EntityGroup(key="e", attributes=[EntityAttribute("f")])],
            references=[ReferenceKey(column="f")],
            weekly=[WeeklyPattern(column="d", weekday_shares=[1 / 7] * 7)]),
        privacy=Privacy(personal=[PersonalColumn("e", "pseudonym")],
                        pooled=[PooledColumn("e", 3, 0.1)], coarse_columns=["f"]),
        unread=[Unread(where="model.widgets", what="unknown section")],
    )


# -- report() from a fingerprint and from a path ----------------------------------------------


def test_report_from_a_fingerprint_and_from_a_path_give_the_same_page(fp, fp_path, rep):
    other = report(fp)
    assert other.to_html_string() == rep.to_html_string()
    assert other.to_dict() == rep.to_dict()


def test_ectype_report_is_the_same_function_and_is_lazy():
    assert ectype.report is report
    assert ectype.ProfileReport is ProfileReport
    assert "report" in ectype.__all__ and "ProfileReport" in ectype.__all__
    code = ("import sys, ectype; assert 'ectype.reporting' not in sys.modules, 'eager'; "
            "f = ectype.report; assert 'ectype.reporting' in sys.modules; print('ok')")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120, cwd=ROOT)
    assert res.returncode == 0 and "ok" in res.stdout, res.stderr


def test_importing_the_package_loads_no_engine_module():
    # beyond what `import ectype` itself loads, only the report's own modules (not the adapter)
    code = ("import sys, ectype; before = set(sys.modules); import ectype.reporting; "
            "new = sorted(set(sys.modules) - before); "
            "bad = [m for m in new if m.startswith('ectype') and (not m.startswith("
            "'ectype.reporting') or m == 'ectype.reporting.adapter') or m.split('.')[0] in "
            "('numpy', 'polars', 'scipy')]; assert not bad, bad; print('ok')")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120, cwd=ROOT)
    assert res.returncode == 0 and "ok" in res.stdout, res.stderr


def test_the_page_has_every_section(rep):
    page = rep.to_html_string()
    assert page.startswith("<!doctype html>") and page.endswith("</html>")
    assert _sections_present(page) == []
    assert rep.detail == "full" and rep.warnings == []
    assert rep.view.all_unread() == []


def test_outputs(rep, tmp_path):
    page = rep.to_html_string()
    assert rep.to_html_string() is page                 # rendered once
    assert rep.size_bytes == len(page.encode("utf-8"))
    out = rep.to_html(tmp_path / "deep" / "er" / "page.html")
    assert out == tmp_path / "deep" / "er" / "page.html"
    assert out.read_text(encoding="utf-8") == page
    d = rep.to_dict()
    assert d["report"] == "profile" and d["detail"] == "full" and d["warnings"] == []
    assert d["view_version"] == rep.view.view_version
    assert d["view"]["overview"]["name"] == rep.view.overview.name
    assert len(d["alerts"]) == len(rep.alerts)
    assert [x["text"] for x in d["alerts"]] == [a.text for a in rep.alerts]
    assert all("{cols}" not in a.text for a in rep.alerts)
    json.dumps(d, allow_nan=False)
    j = rep.to_json(tmp_path / "j" / "report.json", indent=1)
    assert json.loads(j.read_text(encoding="utf-8")) == d
    s = rep.summary()
    assert s == str(rep) and s.splitlines()[0].startswith(rep.view.overview.name)
    assert "warning:" not in s


def test_to_dict_is_strict_json_even_with_nan():
    view = _wide_view(2)
    view.columns[0].missing = math.nan
    assert view.columns[0].histogram is not None
    view.columns[0].histogram.mean = math.inf
    rep = ProfileReport(view=view)
    text = json.dumps(rep.to_dict(), allow_nan=False)
    assert '"missing": null' in text
    assert _sections_present(rep.to_html_string()) == []


def test_summary_lists_the_warnings():
    rep = ProfileReport(view=_wide_view(1), warnings=["one thing.", "another."])
    lines = rep.summary().splitlines()
    assert lines[-2:] == ["warning: one thing.", "warning: another."]
    assert "warning:" not in rep.summary(warnings=False)


# -- detail and the size budget ---------------------------------------------------------------


def test_constants():
    assert DEFAULT_MAX_BYTES == 5_000_000
    assert DETAIL_CHOICES == ("auto", "full", "compact", "list")
    assert (FULL_MAX_COLUMNS, COMPACT_MAX_COLUMNS) == (200, 1000)


@pytest.mark.parametrize(("n", "level"), [(1, "full"), (200, "full"), (201, "compact"),
                                          (1000, "compact"), (1001, "list")])
def test_auto_detail_by_column_count(n, level):
    page, got, warns = _render_within(_wide_view(n, charts=False), "auto", 10**9)
    assert got == level
    if level == "full":
        assert warns == []
    else:
        [w] = warns
        assert w.startswith(f"This table has {n:,} columns, so each column is drawn")
        assert "--columns A,B,C" in w and "--detail full" in w and "columns=[...]" in w
        assert "keep the page small" in page or "keep the page small" in page.replace("\n", " ")


def test_a_300_column_table_fits_the_default_budget_with_a_warning_and_advice():
    view = _wide_view(300)                      # every column with a chart
    page, level, warns = _render_within(view, "auto", DEFAULT_MAX_BYTES)
    assert level == "compact"
    assert len(page.encode("utf-8")) < DEFAULT_MAX_BYTES // 2
    assert _sections_present(page) == []
    [w] = warns
    assert w.startswith("This table has 300 columns") and "--columns A,B,C" in w
    assert "This table has 300 columns" in page          # the page says it too
    assert page.count('<article class="col compact"') == 300     # no column is dropped
    assert page.count("<svg") >= 300                              # and each keeps its chart


def _sizes(view: ReportView) -> dict[str, int]:
    return {lv: _render_within(view, lv, 10**9)[0].encode("utf-8").__len__()
            for lv in ("full", "compact", "list")}


def test_auto_steps_down_while_over_budget():
    view = _wide_view(40)
    size = _sizes(view)
    assert size["full"] > size["compact"] > size["list"]
    # between compact and full: compact
    page, level, warns = _render_within(view, "auto", (size["full"] + size["compact"]) // 2)
    assert level == "compact"
    [w] = warns
    assert w.startswith("At full detail the page would be ")
    assert "over the " in w and "budget, so each column is drawn in compact detail" in w
    assert w in page.replace("&#x27;", "'") or "At full detail the page would be" in page
    # between list and compact: list
    page, level, warns = _render_within(view, "auto", (size["compact"] + size["list"]) // 2)
    assert level == "list"
    [w] = warns
    assert w.startswith("At compact detail the page would be ")
    assert "drawn as one row of a list, without a chart," in w
    # below list: list, and a second warning that the page is over the budget
    page, level, warns = _render_within(view, "auto", size["list"] // 2)
    assert level == "list" and len(warns) == 2
    assert warns[1].startswith("The page is ") and "budget" in warns[1]
    assert "raise the budget with `--max-bytes`" in warns[1]
    assert "The page is " in page


def test_a_forced_level_is_never_stepped_down():
    view = _wide_view(40)
    size = _sizes(view)
    for level in ("full", "compact"):
        page, got, warns = _render_within(view, level, size["list"] // 2)
        assert got == level
        [w] = warns
        assert w.startswith("The page is ") and "over the" in w
        assert "Report on fewer columns with `--columns`, or use `--detail list`." in w
    # within the budget: no warning, even below full detail
    assert _render_within(view, "compact", 10**9)[1:] == ("compact", [])
    assert _render_within(_wide_view(300, charts=False), "full", 10**9)[1:] == ("full", [])


def test_size_warning_wording():
    from ectype.reporting import _size_warning

    assert _size_warning(7_200_000, 5_000_000, "full") == (
        "The page is 7.2 MB, over the 5 MB budget. Report on fewer columns with `--columns`, "
        "or use `--detail list`.")


def test_report_passes_the_budget_and_warnings_through(fp_path):
    rep = report(fp_path, max_bytes=100_000)
    assert rep.detail in ("compact", "list")
    assert rep.warnings
    assert all(w in rep.summary() for w in rep.warnings)
    page = rep.to_html_string()
    assert _sections_present(page) == []
    forced = report(fp_path, detail="full", max_bytes=100_000)
    assert forced.detail == "full" and forced.size_bytes > 100_000
    [w] = forced.warnings
    assert w.startswith("The page is ") and "100 KB budget" in w
    for level in ("compact", "list"):
        assert report(fp_path, detail=level).detail == level


# -- columns= ---------------------------------------------------------------------------------


def test_report_on_a_selection(fp_path):
    rep = report(fp_path, columns=["weight_kg", "depot", "pallets"])
    assert [c.name for c in rep.view.columns] == ["depot", "pallets", "weight_kg"]
    total = rep.view.overview.columns
    page = rep.to_html_string()
    assert f"Showing 3 of {total} columns." in page
    assert _sections_present(page) == []


def test_report_selection_errors(fp_path):
    with pytest.raises(ValueError, match="unknown column: 'nope'"):
        report(fp_path, columns=["nope", "depot"])
    with pytest.raises(ValueError, match="no columns selected"):
        report(fp_path, columns=[])
    with pytest.raises(TypeError, match="not a single string"):
        report(fp_path, columns="depot")


def test_select_columns_keeps_what_concerns_the_selection():
    view = _small_view()
    before = view.to_dict()
    out = select_columns(view, ["b", "a"])
    assert view.to_dict() == before                     # input untouched
    assert [(c.name, c.index) for c in out.columns] == [("a", 0), ("b", 1)]
    rel = out.relationships
    assert [(p.a, p.b) for p in rel.pairs] == [("a", "b")]
    assert rel.matrix is not None and rel.matrix.columns == ["a", "b"]
    assert rel.matrix.values == [[1.0, 0.9], [0.9, 1.0]]
    assert rel.left_out == [] and rel.n_pairs == 15
    st = out.structure
    assert [o.target for o in st.orderings] == ["b"]
    assert [c.column for c in st.computed] == ["c"]         # its input a is selected
    assert [s.total for s in st.sums] == ["d"]              # its parts a and b are selected
    assert st.entities == [] and st.references == [] and st.weekly == []
    assert out.privacy.personal == [] and out.privacy.pooled == []
    assert out.privacy.coarse_columns == []
    assert out.overview == view.overview and out.overview.columns == 6
    assert out.unread == view.unread


def test_select_columns_structures_with_one_selected_column():
    out = select_columns(_small_view(), ["f", "e"])
    assert [c.name for c in out.columns] == ["e", "f"]
    assert out.relationships.pairs == [] and out.relationships.matrix is None
    assert out.relationships.left_out == ["f"]
    st = out.structure
    assert [g.key for g in st.entities] == ["e"]
    assert [r.column for r in st.references] == ["f"]
    assert st.orderings == [] and st.computed == [] and st.sums == [] and st.weekly == []
    assert [p.column for p in out.privacy.personal] == ["e"]
    assert [p.column for p in out.privacy.pooled] == ["e"]
    assert out.privacy.coarse_columns == ["f"]


def test_select_columns_errors():
    view = _small_view()
    with pytest.raises(ValueError, match=r"unknown columns: 'x', 'y'$"):
        select_columns(view, ["a", "x", "y", "x"])
    with pytest.raises(ValueError, match=r"'q1', 'q2', 'q3', 'q4', 'q5' and 2 more"):
        select_columns(view, [f"q{i}" for i in range(1, 8)])
    with pytest.raises(ValueError, match="no columns selected"):
        select_columns(view, [])
    with pytest.raises(TypeError):
        select_columns(view, "a")


def test_a_selected_view_renders():
    from ectype.reporting.render import render

    page = render(select_columns(_small_view(), ["a", "e"]))
    assert _sections_present(page) == []


# -- bad arguments ----------------------------------------------------------------------------


def test_bad_arguments(fp_path):
    with pytest.raises(ValueError, match="detail must be one of"):
        report(fp_path, detail="huge")
    with pytest.raises(ValueError, match="at least 100,000"):
        report(fp_path, max_bytes=99_999)
    with pytest.raises(TypeError, match="max_bytes must be an integer"):
        report(fp_path, max_bytes=1e7)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Fingerprint or the path"):
        report(42)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Fingerprint or the path"):
        report({"manifest": {}})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="title"):
        report(fp_path, title=3)  # type: ignore[arg-type]
    with pytest.raises(ectype.EctypeError):
        report(Path(__file__))


# -- built from the fingerprint only ----------------------------------------------------------


def test_report_reads_no_rows_and_never_opens_the_seal(fp_path, monkeypatch):
    import polars as pl

    import ectype.io
    import ectype.io.adapters
    from ectype.fingerprint.core import Fingerprint

    def boom(*a, **k):
        raise AssertionError("the report must not read a table")

    def no_seal(self):
        raise AssertionError("the report must not open the sealed targets")

    monkeypatch.setattr(ectype.io, "read_table", boom)
    monkeypatch.setattr(ectype.io.adapters, "read_table", boom)
    monkeypatch.setattr(pl, "read_csv", boom)
    monkeypatch.setattr(pl, "read_parquet", boom)
    monkeypatch.setattr(Fingerprint, "open_seal", no_seal)
    rep = report(fp_path)
    assert _sections_present(rep.to_html_string()) == []
    rep2 = report(ectype.load(str(fp_path)), detail="compact")
    assert rep2.detail == "compact"
