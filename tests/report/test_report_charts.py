"""Inline SVG charts of the profile report (ectype.reporting.charts), from hand-built views."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

import pytest

from ectype.reporting import charts
from ectype.reporting.charts import StripCell
from ectype.reporting.view import Atom, Histogram, Level, Levels, Matrix

HOSTILE = ['<img src=x onerror=1>', '"quoted" & \'single\'', "x" * 500,
           "line\nbreak\ttab\x00nul", "emoji 🦄 & <b>", "{cols} {0}"]


def _hist(n: int = 20, lo: float = 0.0, hi: float = 100.0, **kw: object) -> Histogram:
    edges = [lo + (hi - lo) * i / n for i in range(n + 1)]
    raw = [math.exp(-((i - n / 2) / (n / 5)) ** 2) for i in range(n)]
    total = sum(raw)
    shares = [r / total * 0.8 for r in raw]
    q = [[0.05, lo + 0.2 * (hi - lo)], [0.25, lo + 0.4 * (hi - lo)], [0.5, (lo + hi) / 2],
         [0.75, lo + 0.6 * (hi - lo)], [0.95, lo + 0.8 * (hi - lo)]]
    args: dict[str, object] = {"edges": edges, "shares": shares, "quantiles": q,
                               "atoms": [Atom(0.0, 0.18), Atom(50.0, 0.02)]}
    args.update(kw)
    return Histogram(**args)  # type: ignore[arg-type]


def _levels(n: int = 12, **kw: object) -> Levels:
    bars = [Level(f"value {i}", 0.5 / (i + 1)) for i in range(n)]
    bars.append(Level("pooled", 0.05, "pooled"))
    args: dict[str, object] = {"bars": bars, "n_levels": n, "n_pooled": 3}
    args.update(kw)
    return Levels(**args)  # type: ignore[arg-type]


def check(svg: str, cls: str = "chart") -> ET.Element:
    """The rules every chart keeps."""
    root = ET.fromstring(svg)
    assert root.tag == "svg"
    assert root.get("role") == "img"
    assert cls in (root.get("class") or "").split()
    assert "chart" in (root.get("class") or "").split()
    labelled = (root.get("aria-labelledby") or "").split()
    assert len(labelled) == 2
    title = root.find("title")
    desc = root.find("desc")
    assert title is not None and (title.text or "").strip()
    assert desc is not None and (desc.text or "").strip()
    assert title.get("id") == labelled[0] and desc.get("id") == labelled[1]
    low = svg.lower()
    assert "nan" not in re.sub(r">[^<]*<", "><", low)  # no NaN in markup
    assert not re.search(r'="[^"]*(nan|inf)[^"]*"', low)
    assert "style=" not in low
    assert "<script" not in low
    assert "http" not in low
    for el in root.iter():
        for attr, val in el.attrib.items():
            if attr == "href" or attr.endswith("}href"):
                assert val.startswith("#")
        assert "width" not in el.attrib or el.tag != "svg"
    assert root.get("height") is None and root.get("width") is None
    for num in re.findall(r'(?<![\w-])(?:x|y|x1|x2|y1|y2|cx|cy|width|height|r)="([^"]*)"', svg):
        assert re.fullmatch(r"-?\d+(\.\d{1,2})?", num), num
    return root


def classes(root: ET.Element, tag: str) -> list[str]:
    return [el.get("class") or "" for el in root.iter(tag)]


# -- histogram --------------------------------------------------------------------------------


def test_histogram_marks() -> None:
    h = _hist()
    svg = charts.histogram(h, uid="c1", title="Price")
    root = check(svg, "hist")
    bars = [c for c in classes(root, "rect") if c == "bar"]
    assert len(bars) == sum(1 for s in h.shares if s > 0)
    assert classes(root, "g").count("atom") == 2
    assert "median" in classes(root, "path")
    assert "exactly 0: 18%" in svg
    assert svg.count("exactly 0: 18%") == 2  # tooltip and the one direct label
    assert "<title>0 to 5: " in svg
    ticks = [t.text for t in root.iter("text") if (t.get("class") or "").startswith("tick")]
    assert ticks[0] == "0" and ticks[1] == "100"
    desc = root.find("desc")
    assert desc is not None and desc.text is not None
    assert desc.text.startswith("Median 50; middle half from 40 to 60; 5% below 20 and 5% above 80.")
    assert "18% of values are exactly 0" in desc.text


def test_histogram_log_scale_and_zero_atom() -> None:
    edges = [10 ** (1 + i / 5) for i in range(21)]
    h = Histogram(edges=edges, shares=[0.03] * 20, scale="log", atoms=[Atom(0.0, 0.4)],
                  quantiles=[[0.5, 300.0]])
    svg = charts.histogram(h, uid="log", title="Income")
    root = check(svg)
    assert "log scale" in svg
    assert classes(root, "g").count("atom") == 1
    assert len([c for c in classes(root, "rect") if c == "bar"]) == 20
    # bars are evenly wide on a log axis
    widths = {el.get("width") for el in root.iter("rect")}
    assert len(widths) == 1


def test_histogram_second() -> None:
    a = _hist()
    b = _hist(lo=40, hi=200, atoms=[])
    svg = charts.histogram(a, uid="cmp", title="Compared", second=b)
    root = check(svg)
    assert "second" in classes(root, "path")
    desc = root.find("desc")
    assert desc is not None and "First:" in (desc.text or "") and "Second:" in (desc.text or "")
    ticks = [t.text for t in root.iter("text") if t.get("class") == "tick"]
    assert ticks[0] == "0" and ticks[-1] == "200"


def test_histogram_compact_is_smaller() -> None:
    h = _hist(40)
    full = charts.histogram(h, uid="f", title="t")
    small = charts.histogram(h, uid="s", title="t", compact=True)
    check(small)
    assert len(small) < len(full)
    root = ET.fromstring(small)
    assert len([c for c in classes(root, "rect") if c == "bar"]) <= 20
    assert "atom-lab" not in small


def test_histogram_date_axis() -> None:
    h = _hist(lo=1640995200, hi=1672531200, axis="date", unit="s", atoms=[])
    svg = charts.histogram(h, uid="d", title="When")
    check(svg)
    assert "1 Jan 2022" in svg and "1 Jan 2023" in svg


@pytest.mark.parametrize("h", [
    None, Histogram(), Histogram(edges=[1.0], shares=[]), Histogram(edges=[0, 1], shares=[0.0]),
    Histogram(edges=[5, 5], shares=[1.0]), Histogram(edges=[0, 1, 2], shares=[0.5]),
    Histogram(edges=[0, float("nan"), 2], shares=[0.5, 0.5]),
    Histogram(edges=[0, 1, 2], shares=[float("nan"), float("inf")]),
    Histogram(edges=[2, 1, 0], shares=[0.5, 0.5]),
    Histogram(atoms=[Atom(3.0, 1.0)]), Histogram(edges=[-1, 1], shares=[1.0], scale="log"),
    Histogram(edges=[0, 1], shares=[1.0], quantiles=[[0.5], [float("nan"), 1.0]]),
    Histogram(edges=[0, 1e308, 1.7e308], shares=[0.5, 0.5]),
])
def test_histogram_degenerate(h: Histogram | None) -> None:
    svg = charts.histogram(h, uid="x", title="degenerate")
    check(svg)
    assert isinstance(charts.has_data(h), bool)
    if not charts.has_data(h):
        assert "<rect" not in svg and "<g" not in svg
    charts.describe_histogram(h)


def test_histogram_single_value_and_one_bin() -> None:
    svg = charts.histogram(Histogram(atoms=[Atom(3.0, 1.0)]), uid="one", title="t")
    root = check(svg)
    assert classes(root, "g") == ["atom"]
    svg = charts.histogram(Histogram(edges=[0, 1], shares=[1.0]), uid="bin", title="t")
    assert [c for c in classes(check(svg), "rect") if c == "bar"] == ["bar"]


# -- levels -----------------------------------------------------------------------------------


def test_levels_fold_and_pooled_last() -> None:
    lv = _levels(12)
    svg = charts.levels(lv, uid="lv", title="Town", max_bars=8)
    root = check(svg, "levels")
    rects = classes(root, "rect")
    assert rects.count("bar") == 8
    assert rects[-2:] == ["bar rest", "bar pooled"]
    labels = [t.text for t in root.iter("text") if (t.get("class") or "").startswith("lab")]
    assert labels[-2:] == ["4 more values", "pooled rare values"]
    desc = root.find("desc")
    assert desc is not None and "3 rare values pooled (5.0%)" in (desc.text or "")


def test_levels_adds_to_existing_rest() -> None:
    bars = [Level(f"v{i}", 0.1) for i in range(6)] + [Level("89 more", 0.3, "rest", count=89)]
    svg = charts.levels(Levels(bars=bars), uid="r", title="t", max_bars=4)
    root = check(svg)
    assert classes(root, "rect").count("bar rest") == 1
    assert "91 more values" in svg
    assert "<title>91 more values: 50%</title>" in svg


def test_levels_ordered_keep_order() -> None:
    bars = [Level("1", 0.05), Level("2", 0.3), Level("3", 0.1), Level("4", 0.4),
            Level("5", 0.15)]
    svg = charts.levels(Levels(bars=bars, ordered=True), uid="o", title="t", max_bars=3)
    root = check(svg)
    labels = [t.text for t in root.iter("text") if t.get("class") == "lab"]
    assert labels == ["2", "4", "5"]
    svg = charts.levels(Levels(bars=bars), uid="u", title="t", max_bars=8)
    labels = [t.text for t in ET.fromstring(svg).iter("text") if t.get("class") == "lab"]
    assert labels == ["4", "2", "5", "3", "1"]


def test_levels_compact_at_most_four_bars() -> None:
    svg = charts.levels(_levels(12), uid="c", title="t", compact=True)
    root = check(svg)
    assert len(list(root.iter("rect"))) == 4
    assert len(svg) < len(charts.levels(_levels(12), uid="c", title="t"))


def test_describe_levels() -> None:
    lv = Levels(bars=[Level("CCNH", 0.94), Level("CCNH/RHNS", 0.051), Level("RHNS", 0.005),
                      Level("", 0.004, "pooled")], n_pooled=1)
    assert charts.describe_levels(lv) == "CCNH 94%, CCNH/RHNS 5.1%, RHNS 0.5%; 1 rare value pooled (0.4%)."
    assert charts.describe_levels(None) == charts.NO_DATA


@pytest.mark.parametrize("lv", [
    None, Levels(), Levels(bars=[Level("a", 0.0)]), Levels(bars=[Level("a", float("nan"))]),
    Levels(bars=[Level("", 1.0, "pooled")]), Levels(bars=[Level("a", 1.0, "weird")]),
    Levels(bars=[Level("a", 1.0, "rest")], n_levels=None),
])
def test_levels_degenerate(lv: Levels | None) -> None:
    check(charts.levels(lv, uid="x", title="t"))
    charts.describe_levels(lv)


# -- hostile strings --------------------------------------------------------------------------


@pytest.mark.parametrize("bad", HOSTILE)
def test_hostile_strings_are_escaped(bad: str) -> None:
    lv = Levels(bars=[Level(bad, 0.6), Level("ok", 0.4)])
    outs = [
        charts.levels(lv, uid=bad, title=bad),
        charts.histogram(_hist(), uid="h", title=bad),
        charts.weekdays([0.1] * 7, uid="w", title=bad),
        charts.matrix(Matrix([bad, "b", "c"], [[1, .5, .2], [.5, 1, .3], [.2, .3, 1]]),
                      uid="m", title=bad, hrefs={bad: "#col-0", "b": "javascript:x"}),
        charts.strip([StripCell(bad, 0.5, href="#col-0"),
                      StripCell("b", 1.0, href="http://evil")], uid="s", title=bad),
        charts.parts([bad, "b"], [0.5, 0.5], uid="p", title=bad),
    ]
    for svg in outs:
        check(svg)
        assert "<img" not in svg and "<b>" not in svg and "\x00" not in svg
        assert "javascript" not in svg


# -- other charts -----------------------------------------------------------------------------


def test_weekdays() -> None:
    svg = charts.weekdays([0.22, 0.18, 0.17, 0.16, 0.15, 0.08, 0.04], uid="w", title="Days")
    root = check(svg, "weekdays")
    assert classes(root, "rect").count("bar") == 7
    ticks = [t.text for t in root.iter("text") if t.get("class") == "tick"]
    assert ticks == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    desc = root.find("desc")
    assert desc is not None and desc.text == "Most rows on Monday (22%), fewest on Sunday (4.0%)."
    for bad in ([], [0.1] * 6, [0.0] * 7, None, [float("nan")] * 7):
        root = check(charts.weekdays(bad, uid="w", title="t"))
        assert not list(root.iter("rect"))


@pytest.mark.parametrize("n", [2, 3, 10, 24, 30])
def test_matrix_cells(n: int) -> None:
    names = [f"column {i}" for i in range(n)]
    vals = [[1.0 if i == j else ((i * 7 + j * 3) % 10) / 10 for j in range(n)] for i in range(n)]
    hrefs = {name: f"#col-{i}" for i, name in enumerate(names)}
    svg = charts.matrix(Matrix(names, vals), uid="m", title="Pairs", hrefs=hrefs)
    root = check(svg, "matrix")
    k = min(n, 24)
    cells = [el for el in root.iter("rect") if "cell" in (el.get("class") or "")]
    assert len(cells) == k * (k - 1) // 2
    opac = {el.get("fill-opacity") for el in cells}
    assert opac <= {"0.2", "0.4", "0.6", "0.8", "1.0"}
    assert len(list(root.iter("a"))) == 2 * (k - 1)


def test_matrix_degenerate_and_ragged() -> None:
    check(charts.matrix(None, uid="m", title="t"))
    check(charts.matrix(Matrix(["a"], [[1]]), uid="m", title="t"))
    root = check(charts.matrix(Matrix(["a", "b", "c"], [[1], [float("nan")]]), uid="m",
                               title="t"))
    assert classes(root, "rect").count("cell none") == 3
    svg = charts.matrix(Matrix(["a", "b"], [[1, 0.83], [0.83, 1]]), uid="m", title="t")
    assert "<title>b and a: 0.83</title>" in svg


@pytest.mark.parametrize("n", [0, 1, 5, 300, 2000])
def test_strip(n: int) -> None:
    cells = [StripCell("c" * 500 if i == 0 else f"col {i}", None if i % 50 == 3 else 0.7,
                       "off" if i % 9 == 0 else "on", f"#col-{i}", flagged=i % 7 == 0)
             for i in range(n)]
    svg = charts.strip(cells, uid="s", title="Columns")
    root = check(svg, "strip")
    assert root.get("preserveAspectRatio") == "none"
    if n:
        if n >= 5:
            assert len(svg) / n < 400
        assert len(list(root.iter("a"))) == n
        assert classes(root, "circle").count("flag") == len([c for c in cells if c.flagged])
        assert classes(root, "rect").count("track") == n
        assert "off" in classes(root, "rect")


def test_parts() -> None:
    svg = charts.parts(["a", "b", "c"], [0.5, 0.3, 0.2], uid="p", title="Parts")
    root = check(svg, "parts")
    assert classes(root, "rect") == ["track", "seg a", "seg b", "seg a"]
    for labels, shares in (([], []), (["a"], [0.0]), (["a", "b"], [float("nan"), 2.0]),
                           (["a"], [0.5, 0.5])):
        check(charts.parts(labels, shares, uid="p", title="t"))


def test_ids_come_from_uid() -> None:
    svg = charts.histogram(_hist(), uid="col 3!", title="t")
    root = ET.fromstring(svg)
    assert root.get("aria-labelledby") == "col-3--t col-3--d"


def test_markup_escapes_formatted_values() -> None:
    h = Histogram(edges=[0, 1, 2], shares=[0.0004, 0.9996])
    assert "&lt;0.1%" in charts.histogram(h, uid="e", title="t")
    lv = Levels(bars=[Level("a", 0.9996), Level("b", 0.0004)])
    svg = charts.levels(lv, uid="e", title="t")
    assert "&lt;0.1%" in svg and "&gt;99.9%" in svg


def test_only_standard_library_imports() -> None:
    import ast
    import sys
    from pathlib import Path

    import ectype.reporting as pkg

    allowed = {"ectype.reporting.view", "ectype.reporting.fmt", "ectype.reporting"}
    for name in ("fmt", "charts", "findings"):
        tree = ast.parse((Path(pkg.__file__).parent / f"{name}.py").read_text("utf-8"))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                top = m.split(".")[0]
                assert m in allowed or top in sys.stdlib_module_names or top == "__future__", m


def test_labels_are_fitted_by_width_not_by_count() -> None:
    from ectype.reporting.charts import _fit

    # capitals and digits are wider than lower case: 20 of them do not fit beside the bars
    assert _fit("549300FGXN1K3HLB1R50", 118.0) == "549300FGXN1K3H…"
    assert _fit("pooled rare values", 118.0) == "pooled rare values"
    assert _fit("W" * 30, 118.0).endswith("…") and len(_fit("W" * 30, 118.0)) <= 12
    assert _fit(None, 118.0) == "" and _fit("a\tb\x00c", 118.0) == "a bc"
    lv = Levels(bars=[Level("549300FGXN1K3HLB1R50", 0.6), Level("north", 0.4)], n_levels=2)
    svg = charts.levels(lv, uid="w", title="t")
    check(svg)
    assert "549300FGXN1K3H…</text>" in svg and "549300FGXN1K3HLB1R50: 60%" in svg
