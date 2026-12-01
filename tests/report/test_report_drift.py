"""The comparison page (ectype.reporting.drift), its chart (charts.levels_pair) and its view
(adapter.compare_view).

Most tests use hand-built views (nothing fitted). One module-scoped fixture fits three small
made-up tables (about 2,000 rows each) for the tests of ``compare_view`` against the engine.
"""

from __future__ import annotations

import json
import math
import re
import time
import xml.etree.ElementTree as ET

import pytest
from test_report_charts import check as check_svg
from test_report_render import BANNED, HOSTILE, _Checker, col, hist, levels, many_view, rich_view

from ectype.reporting import charts
from ectype.reporting.drift import SECTIONS, metric_words, render_drift
from ectype.reporting.view import (
    Atom,
    ColumnView,
    DriftColumn,
    DriftPair,
    DriftView,
    Histogram,
    Level,
    Levels,
    Overview,
    Privacy,
    ReportView,
    Unread,
)

SECTION_IDS = tuple(sid for sid, _ in SECTIONS)

# -- views ------------------------------------------------------------------------------------


def two_views() -> tuple[ReportView, ReportView]:
    a = rich_view()
    b = rich_view()
    a.overview = Overview(name="Clinics 2024", rows=2771, columns=len(a.columns),
                          created="2026-01-05T10:00:00Z", content_id="aaaa1111bbbb",
                          format_version="0.4.0", engine_version="0.1.0", policy="standard")
    b.overview = Overview(name="Clinics 2025", rows=3012, columns=len(b.columns),
                          created="2026-11-20T10:00:00Z", content_id="cccc2222dddd",
                          format_version="0.4.0", engine_version="0.1.0", policy="strict")
    b.privacy = Privacy(policy="strict", min_category_support=20, tail_clip=[0.01, 0.99])
    a.privacy = Privacy(policy="standard", min_category_support=10, tail_clip=[0.005, 0.995])
    # shift the second's histograms, change the second's category mix
    for c in b.columns:
        if c.histogram is not None and c.histogram.axis == "number" and c.histogram.edges:
            h = c.histogram
            c.histogram = Histogram(**{**h.__dict__, "edges": [e * 1.3 for e in h.edges],
                                       "quantiles": [[p, x * 1.3] for p, x in h.quantiles]})
        if c.levels is not None and c.name == "Level of Care":
            c.levels = levels(["RHNS", "CCNH", "CCNH/RHNS", "New level"], pooled=0.01)
    # one column only in the first, one only in the second
    a.columns.append(col("Old code", 30, logical_type="categorical",
                         levels=levels(["x", "y"])))
    b.columns.append(col("New score", 31, histogram=hist(0, 10)))
    # a type change: whole number in the second, levels in one and histogram in the other
    b.columns[2] = col("Admitted", 2, logical_type="discrete",
                       levels=levels(["1", "2", "3"], ordered=True))
    return a, b


def drift_view() -> DriftView:
    a, b = two_views()
    cols = [
        DriftColumn("Total Licensed Beds", "drifted", 12.5, 4, "univariate.ks", 6.25),
        DriftColumn("Level of Care", "drifted", 3.1, 1, "univariate.frequencies", 4.1,
                    ["1 category appears only in the second: New level",
                     "2 categories appear only in the first: X, Y"]),
        DriftColumn("Revenue", "drifted", 2.0, 2, "univariate.wasserstein", None),
        DriftColumn("Admitted", "changed", 0.0, 0, "", None,
                    ["type changed from datetime to discrete"]),
        DriftColumn("ADDRESS", "changed", 0.0, 0, "", None,
                    ["role changed from feature to pseudonym",
                     "category sets are not compared: the labels are stand-in tokens"]),
        DriftColumn("Stay length", "drifted", 1.2, 1, "univariate.custom_thing", 2.2),
        DriftColumn("New score", "added"),
        DriftColumn("Old code", "removed"),
        *[DriftColumn(c.name) for c in a.columns
          if c.name not in ("Total Licensed Beds", "Level of Care", "Revenue", "Admitted",
                            "ADDRESS", "Stay length", "Old code")],
    ]
    pairs = [DriftPair("Revenue", "Total Licensed Beds", 4.2, 2, "bivariate.spearman"),
             DriftPair("Level of Care", "TOWN", 2.1, 1, "bivariate.cramers_v"),
             DriftPair("Flag", "Mystery", 0.4, 1, "bivariate.unknown_metric")]
    pairs += [DriftPair(f"TOWN {i}", "Revenue", 0.1, 1, "bivariate.contingency")
              for i in range(20)]
    return DriftView(verdict="drift", a=a, b=b, sensitivity="standard", q=0.05, n_targets=120,
                     n_drifted=9, only_a=3, only_b=4, columns=cols, pairs=pairs, n_pairs=55,
                     notes=["ADDRESS: pseudonymised (stand-in tokens are assigned independently "
                            "in every fingerprint): category sets not compared"],
                     policy_warnings=["disclosure policies differ (standard vs strict)"],
                     unread=[Unread("comparison.extra", "unknown section", 2)])


def wide_view(n: int = 300, n_drifted: int = 30) -> DriftView:
    """Two 300-column views, 30 drifted columns (histograms and levels), 40 shown pairs."""
    a, b = many_view(n), many_view(n)
    for c in b.columns:
        if c.histogram is not None and c.histogram.edges:
            h = c.histogram
            c.histogram = Histogram(**{**h.__dict__, "edges": [e * 1.2 for e in h.edges]})
    cols = []
    drifted = [c.name for c in a.columns if c.histogram is not None or c.levels is not None]
    drifted = drifted[:n_drifted]
    for k, name in enumerate(drifted):
        cols.append(DriftColumn(name, "drifted", 30.0 - k, 3, "univariate.ks", 4.0))
    cols += [DriftColumn(c.name) for c in a.columns if c.name not in drifted]
    pairs = [DriftPair(f"column_{i}", f"column_{i + 1}", 5.0 - i / 10, 1, "bivariate.spearman")
             for i in range(40)]
    return DriftView(verdict="drift", a=a, b=b, sensitivity="standard", q=0.05,
                     n_targets=5000, n_drifted=90, columns=cols, pairs=pairs, n_pairs=400)


def none_view() -> DriftView:
    a, b = two_views()
    b.columns = [c for c in b.columns if c.name != "New score"]
    a.columns = [c for c in a.columns if c.name != "Old code"]
    b.columns[2] = a.columns[2]
    b.privacy = a.privacy
    b.overview.policy = a.overview.policy
    return DriftView(verdict="none", a=a, b=b, sensitivity="standard", q=0.05, n_targets=80,
                     n_drifted=0, columns=[DriftColumn(c.name) for c in a.columns])


def odd_view() -> DriftView:
    """Every optional field None or odd, lists empty, values out of range."""
    a = ReportView(overview=Overview(rows=None, columns=None, created="not a date"),
                   columns=[ColumnView(name="", histogram=Histogram(
                       edges=[0.0, 1.0], shares=[float("nan")],
                       quantiles=[[0.5, float("inf")]]), missing=float("nan"))])
    return DriftView(verdict="weird", a=a, b=ReportView(), q=float("nan"),
                     n_targets=None, n_drifted=None, n_errors=-1,
                     columns=[DriftColumn("", "drifted", float("nan"), 0, "", float("inf")),
                              DriftColumn("ghost", "changed", changes=["", "role changed"]),
                              DriftColumn("x", "unknown-status")],
                     pairs=[DriftPair("", "", float("nan"), 0, "")], n_pairs=-3)


# -- page checker -----------------------------------------------------------------------------


def check_drift_page(page: str) -> _Checker:
    c = _Checker()
    c.feed(page)
    c.close()
    assert not c.errors, c.errors[:5]
    assert not c.stack, c.stack
    assert page.startswith('<!doctype html><html lang="en">')
    for meta in ('<meta charset="utf-8">', 'name="viewport"',
                 '<meta name="color-scheme" content="light dark">'):
        assert meta in page
    assert c.headings.count(1) == 1 and c.headings[0] == 1
    for x, y in zip(c.headings, c.headings[1:], strict=False):
        assert y <= x + 1, f"heading level skips from h{x} to h{y}"
    assert len(c.ids) == len(set(c.ids)), [i for i in c.ids if c.ids.count(i) > 1][:5]
    ids = set(c.ids)
    assert [i for i in c.ids if i in SECTION_IDS] == list(SECTION_IDS)
    for h in c.hrefs:
        assert h.startswith("#") and h[1:] in ids, h
    for s in c.svgs:
        assert s.get("role") == "img"
    for t in c.tables:
        assert t["caption"] and t["thead"], t
        assert t["th"] and all(s in ("col", "row") for s in t["th"]), t  # type: ignore[attr-defined]
    assert page.count("<script") == 1 and page.count("<style") == 1
    assert page.index("<script>") > page.index("</main>")
    assert c.tags.count("main") == 1 and c.tags.count("nav") == 1
    lower = page.lower()
    for bad in ("http://", "https://", "<link", "src=", "url(", "@import", 'href="//'):
        assert bad not in lower, bad
    text = " ".join(c.text)
    assert not re.search(r"\b(nan|NaN|inf|Infinity|None)\b", text), re.search(
        r".{40}\b(nan|NaN|inf|Infinity|None)\b.{40}", text)
    for word in BANNED:
        assert word.lower() not in lower, word
    assert "could not be drawn" not in text
    return c


def _text(page: str) -> str:
    c = _Checker()
    c.feed(page)
    c.close()
    text = re.sub(r"\s+", " ", " ".join(c.text))
    return re.sub(r" ([:.,;)])", lambda m: m.group(1), text)  # nodes split at links


VIEWS = {"drift": drift_view, "empty": DriftView, "none": none_view, "odd": odd_view,
         "wide": lambda: wide_view(60, 10)}


@pytest.mark.parametrize("which", list(VIEWS))
def test_page_is_well_formed(which: str) -> None:
    check_drift_page(render_drift(VIEWS[which]()))


def test_drift_page_says_what_it_should() -> None:
    page = render_drift(drift_view())
    text = _text(page)
    assert "Clinics 2024 compared with Clinics 2025" in text
    assert ("Drift found: 9 of 120 measured properties moved by more than sampling noise "
            "explains.") in text
    assert 'class="verdict v-drift"' in page
    # lede
    assert "4 drifted" in text and "2 changed type, role or categories" in text
    assert "1 was added and 1 was removed" in text
    assert "Total Licensed Beds, Level of Care, Revenue, Stay length and Admitted" in text
    assert "2,771 rows" in text and "3,012 rows" in text
    # facts and decision
    assert "aaaa1111bbbb" in text and "cccc2222dddd" in text
    assert "false-discovery rate held at 0.05 (sensitivity standard)" in text
    assert "disclosure policies differ (standard vs strict)" in text
    # cards: drifted and changed columns, most changed first, anchors by position
    cards = re.findall(r'<article class="col dcol" id="(col-\d+)"', page)
    assert cards == ["col-0", "col-1", "col-2", "col-3", "col-4", "col-5"]
    assert ("Worst property: shape of the distribution at 6.2 times its threshold; "
            "4 properties drifted.") in text
    assert "Worst property: location and spread beyond its threshold; 2 properties" in text
    assert "univariate.custom_thing at 2.2 times its threshold" in text
    assert "Type changed from datetime to discrete." in text
    assert "1 category appears only in the second: New level." in text
    # one two-series chart for the shifted number, a levels pair for the categories
    beds = page[page.index('id="col-0"'):page.index("</article>", page.index('id="col-0"'))]
    assert beds.count("<svg") == 1 and 'class="second"' in beds
    care = page[page.index('id="col-1"'):page.index("</article>", page.index('id="col-1"'))]
    assert care.count("<svg") == 1 and 'class="chart levels pair"' in care
    # different kinds of chart: two charts, labelled
    adm = page[page.index('id="col-3"'):page.index("</article>", page.index('id="col-3"'))]
    assert adm.count("<svg") == 2 and ">First</p>" in adm and ">Second</p>" in adm
    # legend under every chart, with both names
    assert page.count('class="legend"') >= 6
    assert "first: Clinics 2024" in text and "second: Clinics 2025" in text
    # added and removed
    assert "Added in the second (1)" in text and "Only in the first (1)" in text
    assert "Old code" in text
    # relationships: capped list with the full count and a fold
    assert "Showing 23 of 55." in text
    assert "Revenue and Total Licensed Beds: their correlation moved (2 properties drifted)" \
        in text
    assert "their association moved" in text and "bivariate.unknown_metric moved" in text
    assert "<details class=\"more\"><summary>11 more pairs" in page
    # schema and policy
    assert "Added in the second (decimal number)" in text
    assert "Only in the first (category)" in text
    assert "Role changed from feature to pseudonym" in text
    assert "Fewest rows a stored value needs" in text
    assert "ADDRESS: pseudonymised" in text
    # steady: a folded table with the count
    n_steady = sum(1 for c in drift_view().columns if c.status == "steady")
    assert f"<summary>{n_steady} steady columns</summary>" in page
    # reading: unread records of the comparison and of both views
    assert "comparison.extra" in text
    assert "In the first: " in text and "In the second: " in text
    assert "model.widgets" in text
    assert "No row of the source table was read" in text
    assert "A file that Ectype fits to a table once" in text      # the page defines its words


def test_verdict_sentences() -> None:
    t = _text(render_drift(none_view()))
    assert ("No drift found: none of the 80 measured properties moved by more than sampling "
            "noise explains.") in t
    assert "No column drifted or changed." in t
    assert "No relationship between columns moved by more than sampling noise explains." in t
    assert "The two fingerprints have the same columns, types and policy." in t

    v = none_view()
    v.verdict, v.n_errors = "inconclusive", 3
    t = _text(render_drift(v))
    assert ("Inconclusive: 3 properties could not be compared; no drift was found among the "
            "rest.") in t
    assert 'class="verdict v-inconclusive"' in render_drift(v)

    v.unread = [Unread("comparison", "the comparison could not be made", None, "RuntimeError")]
    v.n_errors = 0
    t = _text(render_drift(v))
    assert "Inconclusive: the comparison could not be completed" in t
    assert "RuntimeError" in t

    v = none_view()
    v.verdict, v.n_drifted = "drift", 0
    v.columns[0].status = "removed"
    t = _text(render_drift(v))
    assert "Drift found: the schema changed (1 column removed)" in t

    t = _text(render_drift(DriftView()))
    assert "No verdict: this comparison holds no result." in t
    assert "Two fingerprints compared" in t


def test_same_name_uses_fitted_dates() -> None:
    v = drift_view()
    v.b.overview.name = v.a.overview.name
    t = _text(render_drift(v))
    assert "Two fingerprints of Clinics 2024" in t
    assert "first, fitted 5 Jan 2026" in t and "second, fitted 20 Nov 2026" in t
    v.b.overview.created = v.a.overview.created
    t = _text(render_drift(v))
    assert "first, fitted" not in t


def test_title_argument_and_notices() -> None:
    page = render_drift(drift_view(), title="My <comparison>", notices=["Read <this>"])
    assert "<title>My &lt;comparison&gt;</title>" in page
    assert "Read &lt;this&gt;" in page


def test_hostile_strings_are_escaped() -> None:
    v = drift_view()
    k = 0

    def h() -> str:
        nonlocal k
        k += 1
        return HOSTILE[k % len(HOSTILE)] + f" {k}"

    def walk(obj: object) -> None:
        from dataclasses import fields, is_dataclass

        if not is_dataclass(obj):
            return
        for f in fields(obj):
            val = getattr(obj, f.name)
            if isinstance(val, str) and f.name not in ("handling", "axis", "scale", "kind",
                                                      "status", "verdict"):
                setattr(obj, f.name, h())
            elif isinstance(val, list):
                for i, item in enumerate(val):
                    if isinstance(item, str):
                        val[i] = h()
                    else:
                        walk(item)
            else:
                walk(val)

    walk(v)
    v.a.overview.name = HOSTILE[0]
    v.b.overview.name = HOSTILE[1]
    page = render_drift(v)
    assert page.count("<script") == 1
    assert "<img" not in page and "<b>bold" not in page
    assert "\x00" not in page and "\ud800" not in page
    page.encode("utf-8")
    c = _Checker()
    c.feed(page)
    c.close()
    assert not c.errors and not c.stack
    assert not any(k_.startswith("on") for _, k_, _ in c.attrs)
    assert c.headings.count(1) == 1
    assert len(c.ids) == len(set(c.ids))
    ids = set(c.ids)
    assert all(h_.startswith("#") and h_[1:] in ids for h_ in c.hrefs)
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page


def test_deterministic() -> None:
    assert render_drift(drift_view()) == render_drift(drift_view())


def test_wide_comparison_is_small_and_fast() -> None:
    v = wide_view(300, 30)
    t0 = time.perf_counter()
    page = render_drift(v)
    took = time.perf_counter() - t0
    check_drift_page(page)
    assert len(page.encode("utf-8")) < 1_000_000, len(page.encode("utf-8"))
    assert took < 2.0, took
    assert page.count('<article class="col dcol"') == 30
    assert "<summary>270 steady columns</summary>" in page
    assert "Showing 40 of 400." in _text(page)


def test_metric_words() -> None:
    assert metric_words("univariate.ks") == "shape of the distribution"
    assert metric_words("bivariate.cramers_v") == "association"
    assert metric_words("something.new") == "something.new"
    assert metric_words("") == "a property"


# -- levels_pair ------------------------------------------------------------------------------


def _lv(shares: dict[str, float], *, rest: tuple[float, int] | None = None,
        pooled: float | None = None, stand_ins: bool = False) -> Levels:
    bars = [Level(k, v) for k, v in shares.items()]
    if rest:
        bars.append(Level("", rest[0], "rest", rest[1]))
    if pooled:
        bars.append(Level("pooled", pooled, "pooled"))
    return Levels(bars=bars, n_levels=len(shares) + (rest[1] if rest else 0),
                  pooled_share=pooled, stand_ins=stand_ins)


def _rows(root: ET.Element) -> list[ET.Element]:
    ns = "{http://www.w3.org/2000/svg}"
    return [g for g in root.iter() if g.tag in ("g", ns + "g")]


def test_levels_pair_two_bars_per_label() -> None:
    a = _lv({"web": 0.5, "store": 0.3, "phone": 0.2})
    b = _lv({"web": 0.25, "store": 0.3, "phone": 0.3, "kiosk": 0.15})
    svg = charts.levels_pair(a, b, uid="p1", title="Channel")
    root = check_svg(svg, "levels")
    groups = _rows(root)
    assert len(groups) == 4
    labels = [g.find("text").text for g in groups]  # type: ignore[union-attr]
    assert labels == ["web", "phone", "store", "kiosk"] or labels[0] == "web"
    for g in groups[:3]:
        rects = [r.get("class") for r in g.iter("rect")]
        assert rects == ["bar", "bar second"]
    kiosk = groups[-1]
    assert [r.get("class") for r in kiosk.iter("rect")] == ["bar second"]
    assert any(t.text == "–" for t in kiosk.iter("text"))
    desc = root.find("desc").text or ""  # type: ignore[union-attr]
    assert "Largest differences: web 50% in the first and 25% in the second" in desc
    assert "kiosk none in the first and 15% in the second" in desc
    assert "style=" not in svg and "nan" not in svg.lower()


def test_levels_pair_rest_and_pooled_rows() -> None:
    a = _lv({f"v{i}": 0.08 for i in range(10)}, rest=(0.1, 30), pooled=0.1)
    b = _lv({f"v{i}": 0.09 for i in range(10)}, pooled=0.1)
    svg = charts.levels_pair(a, b, uid="p2", title="Many", max_bars=4)
    root = check_svg(svg, "levels")
    groups = _rows(root)
    assert len(groups) == 6
    rest, pooled = groups[-2], groups[-1]
    assert (rest.find("text").text or "").startswith("36 more values")  # type: ignore[union-attr]
    assert [r.get("class") for r in rest.iter("rect")] == ["bar rest", "bar second rest"]
    assert (pooled.find("text").text or "") == "pooled rare values"  # type: ignore[union-attr]
    assert [r.get("class") for r in pooled.iter("rect")] == ["bar pooled", "bar second pooled"]
    vals = [t.text for t in rest.iter("text") if "val" in (t.get("class") or "")]
    assert vals == ["58%", "54%"]          # 6 hidden labels added to the rest of each side


def test_levels_pair_stand_ins_are_compared_by_rank() -> None:
    a = _lv({"tok_a": 0.2, "tok_b": 0.5, "tok_c": 0.3}, stand_ins=True)
    b = _lv({"tok_x": 0.6, "tok_y": 0.4}, stand_ins=True)
    svg = charts.levels_pair(a, b, uid="p3", title="Address")
    root = check_svg(svg, "levels")
    labels = [g.find("text").text for g in _rows(root)]  # type: ignore[union-attr]
    assert labels == ["rank 1", "rank 2", "rank 3"]
    assert "tok_" not in svg.split("</desc>", 1)[1]
    desc = root.find("desc").text or ""  # type: ignore[union-attr]
    assert "stand-in tokens" in desc and "compared by rank" in desc
    # one side with stand-ins is enough
    plain = _lv({"x": 1.0})
    assert "rank 1" in charts.levels_pair(plain, b, uid="p4", title="t")


def test_levels_pair_hostile_and_none() -> None:
    a = _lv({h: 1 / len(HOSTILE) for h in HOSTILE})
    b = _lv({HOSTILE[0]: 0.7, "other": 0.3})
    svg = charts.levels_pair(a, b, uid="p<5>", title=HOSTILE[0])
    check_svg(svg, "levels")
    assert "<img" not in svg and "<b>" not in svg
    for x, y in ((None, None), (Levels(), None), (None, Levels(bars=[Level("a", 0.0)]))):
        out = charts.levels_pair(x, y, uid="p6", title="t")
        check_svg(out, "levels")
        assert "<rect" not in out
    one = charts.levels_pair(None, b, uid="p7", title="t")
    root = check_svg(one, "levels")
    assert "Only the first" not in one and "Only the second fingerprint" in one
    assert [r.get("class") for r in root.iter("rect")] == ["bar second", "bar second"]
    odd = Levels(bars=[Level("a", float("nan")), Level("b", float("inf")), Level("c", -1.0),
                       Level("d", 0.5)])
    check_svg(charts.levels_pair(odd, odd, uid="p8", title="t", compact=True), "levels")


# -- against the engine -----------------------------------------------------------------------

#: seeds of the three tables: the first two come from one distribution
SEED_A, SEED_SAME, SEED_SHIFTED = 11, 12, 13


def _table(seed: int, *, shift: float = 0.0, mix: list[float] | None = None,
           drop: str | None = None, add: bool = False, n: int = 2000):  # noqa: ANN202
    import numpy as np
    import polars as pl

    rng = np.random.default_rng(seed)
    labels = ["web", "store", "phone"] + (["kiosk"] if mix and len(mix) == 4 else [])
    df = pl.DataFrame({
        "amount": np.round(rng.gamma(3.0, 20.0, n) + shift, 2),
        "visits": rng.poisson(4, n),
        "channel": rng.choice(labels, n, p=mix or [0.5, 0.3, 0.2]),
        "region": rng.choice(["north", "south", "east", "west"], n, p=[0.4, 0.3, 0.2, 0.1]),
        "opened": np.datetime64("2024-01-01")
        + rng.integers(0, 365, n).astype("timedelta64[D]"),
        "member": rng.random(n) < 0.3,
    })
    if drop:
        df = df.drop(drop)
    if add:
        df = df.with_columns(pl.Series("score", np.round(rng.normal(50, 10, n), 1)))
    return df


@pytest.fixture(scope="module")
def fps():  # noqa: ANN201
    import ectype

    a = ectype.fit(_table(SEED_A), name="accounts", seed=1)
    same = ectype.fit(_table(SEED_SAME), name="accounts", seed=1)
    shifted = ectype.fit(_table(SEED_SHIFTED, shift=25.0, mix=[0.25, 0.3, 0.3, 0.15],
                                drop="member", add=True), name="accounts", seed=1)
    return a, same, shifted


def test_same_distribution_is_steady(fps) -> None:  # noqa: ANN001
    from ectype.reporting.adapter import compare_view

    a, same, _ = fps
    v = compare_view(a, same)
    assert v.verdict == "none", [(c.name, c.status) for c in v.columns]
    assert [c.status for c in v.columns] == ["steady"] * 6
    assert v.n_targets and v.n_drifted == 0 and not v.unread
    assert v.sensitivity == "standard" and v.q == 0.05
    page = render_drift(v)
    check_drift_page(page)
    assert "No drift found: none of the" in _text(page)


def test_shifted_pair(fps) -> None:  # noqa: ANN001
    from ectype.reporting.adapter import compare_view

    a, _, shifted = fps
    v = compare_view(a, shifted)
    assert v.verdict == "drift"
    first = v.columns[0]
    assert first.name == "amount" and first.status == "drifted"
    assert first.score > 0 and first.n_drifted >= 1 and first.worst_metric
    assert first.worst_ratio is not None and first.worst_ratio > 1
    status = {c.name: c.status for c in v.columns}
    assert status["member"] == "removed" and status["score"] == "added"
    assert status["channel"] in ("drifted", "changed")
    channel = v.column("channel")
    assert channel is not None
    assert "1 category appears only in the second: kiosk" in channel.changes
    assert status["visits"] == "steady"
    assert len(v.columns) == 7
    assert v.only_a > 0 and v.only_b > 0
    page = render_drift(v)
    check_drift_page(page)
    k = next(i for i, c in enumerate(v.columns) if c.name == "amount")
    start = page.index(f'id="col-{k}"')
    card = page[start:page.index("</article>", start)]
    assert card.count("<svg") == 1 and 'class="second"' in card
    assert 'class="legend"' in card


def test_bad_sensitivity_raises(fps) -> None:  # noqa: ANN001
    from ectype.reporting.adapter import compare_view

    a, same, _ = fps
    with pytest.raises(ValueError):
        compare_view(a, same, sensitivity="wild")
    with pytest.raises(ValueError):
        compare_view(a, same, sensitivity=1.5)
    v = compare_view(a, same, sensitivity=0.2)
    assert v.sensitivity == "q=0.2" and v.q == 0.2


def test_failed_comparison_is_inconclusive(fps, monkeypatch) -> None:  # noqa: ANN001
    import ectype.fingerprint.comparison as comparison
    from ectype.reporting.adapter import compare_view

    def boom(*args: object, **kw: object) -> None:
        raise RuntimeError("comparison exploded")

    monkeypatch.setattr(comparison, "compare", boom)
    a, _, shifted = fps
    v = compare_view(a, shifted)
    assert v.verdict == "inconclusive"
    assert [u.where for u in v.unread] == ["comparison"]
    assert "comparison exploded" in v.unread[0].reason
    status = {c.name: c.status for c in v.columns}
    assert status["member"] == "removed" and status["score"] == "added"
    page = render_drift(v)
    check_drift_page(page)
    text = _text(page)
    assert "Inconclusive: the comparison could not be completed" in text
    assert "comparison exploded" in text


def test_sealed_values_never_reach_the_view(fps) -> None:  # noqa: ANN001
    from ectype.reporting.adapter import compare_view

    a, _, shifted = fps
    floats: list[float] = []

    def collect(x: object) -> None:
        if isinstance(x, float) and math.isfinite(x):
            floats.append(x)
        elif isinstance(x, dict):
            for y in x.values():
                collect(y)
        elif isinstance(x, (list, tuple)):
            for y in x:
                collect(y)

    for t in a.open_seal().targets:
        collect(t.value)
    distinctive = sorted({repr(x) for x in floats
                          if len(re.sub(r"[^0-9]", "", repr(x)).lstrip("0")) >= 6})
    assert len(distinctive) >= 5
    dumped = json.dumps(compare_view(a, shifted).to_dict())
    # a whole number token, not a prefix of another number (19726.0 is not 19726.0707, the
    # model's own quantile, which the view shows)
    leaked = [x for x in distinctive
              if re.search(r"(?<![0-9.])" + re.escape(x) + r"(?![0-9])", dumped)]
    assert not leaked, leaked[:5]


def test_atoms_in_both_histograms_draw() -> None:
    a, b = two_views()
    v = DriftView(verdict="drift", a=a, b=b, n_targets=3, n_drifted=1,
                  columns=[DriftColumn("Total Licensed Beds", "drifted", 1.0, 1,
                                       "univariate.ks", 1.5)])
    b.columns[0].histogram = hist(0, 400, atoms=[Atom(0.0, 0.3)])
    page = render_drift(v)
    check_drift_page(page)
    assert 'class="atom second"' in page
