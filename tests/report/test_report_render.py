"""The profile report page (ectype.reporting.render, ectype.reporting.style), from hand-built
views only: nothing is fitted and no engine module is imported."""

from __future__ import annotations

import math
import re
import time
from html.parser import HTMLParser

import pytest

from ectype.reporting import findings
from ectype.reporting.render import DETAILS, render
from ectype.reporting.style import CSS, SCRIPT
from ectype.reporting.view import (
    Atom,
    ColumnView,
    Computed,
    Constraint,
    EntityAttribute,
    EntityGroup,
    Fact,
    Histogram,
    Level,
    Levels,
    Matrix,
    NotApplied,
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

SECTION_IDS = ("overview", "columns", "relationships", "structure", "privacy", "alerts",
               "reading")
BANNED = ("GDPR", "HIPAA", "compliant", "anonymous", "anonymised", "anonymized")
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source",
        "track", "wbr"}

# -- views ------------------------------------------------------------------------------------


def _quantiles(lo: float, hi: float) -> list[list[float]]:
    span = hi - lo
    return [[0.05, lo + 0.1 * span], [0.25, lo + 0.3 * span], [0.5, lo + 0.45 * span],
            [0.75, lo + 0.6 * span], [0.95, lo + 0.85 * span]]


def hist(lo: float = 0.0, hi: float = 360.0, n: int = 40, *, axis: str = "number",
         unit: str = "", scale: str = "linear", atoms: list[Atom] | None = None,
         **kw: object) -> Histogram:
    if scale == "log":
        edges = [lo * (hi / lo) ** (i / n) for i in range(n + 1)]
    else:
        edges = [lo + (hi - lo) * i / n for i in range(n + 1)]
    raw = [math.exp(-((i - n * 0.45) / (n / 6)) ** 2) for i in range(n)]
    atoms = list(atoms or [])
    rest = 1 - sum(a.share for a in atoms)
    shares = [r / sum(raw) * rest for r in raw]
    args: dict[str, object] = dict(edges=edges, shares=shares, scale=scale, axis=axis, unit=unit,
                                   atoms=atoms, n_atoms=len(atoms),
                                   quantiles=_quantiles(lo, hi), low=lo, high=hi)
    args.update(kw)
    return Histogram(**args)  # type: ignore[arg-type]


def levels(labels: list[str], *, rest: int = 0, pooled: float | None = None,
           **kw: object) -> Levels:
    n = len(labels)
    weights = [1 / (i + 1) for i in range(n)]
    budget = 1 - (pooled or 0) - (0.1 if rest else 0)
    bars = [Level(lab, w / sum(weights) * budget) for lab, w in zip(labels, weights, strict=True)]
    if rest:
        bars.append(Level("", 0.1, "rest", rest))
    if pooled:
        bars.append(Level("pooled", pooled, "pooled"))
    args: dict[str, object] = dict(bars=bars, n_levels=n + rest, pooled_share=pooled)
    args.update(kw)
    return Levels(**args)  # type: ignore[arg-type]


def col(name: str, index: int, **kw: object) -> ColumnView:
    args: dict[str, object] = dict(name=name, index=index, logical_type="continuous",
                                   role="feature", handling="modeled", missing=0.0,
                                   confidence=0.95, distinct=500)
    args.update(kw)
    return ColumnView(**args)  # type: ignore[arg-type]


def rich_columns() -> list[ColumnView]:
    """Every kind of column the page knows, and some it does not."""
    day = 86400 * 1000
    cols = [
        col("Total Licensed Beds", 0, logical_type="discrete", model_kind="mixed",
            slab_kind="lognormal", integer=True,
            histogram=hist(0, 360, atoms=[Atom(0.0, 0.18), Atom(120.0, 0.04)],
                           heap_steps=[5.0, 10.0], integer=True),
            notes=["Values heap on multiples of 5.", "Point masses at 0 and 120."]),
        col("Revenue", 1, missing=0.12, model_kind="lognormal",
            histogram=hist(10, 100000, scale="log", atoms=[Atom(0.0, 0.4)], clipped=True),
            conditional_on="Level of Care", confidence=0.62),
        col("Admitted", 2, logical_type="datetime", is_date=True, model_kind="date", unit="ms",
            histogram=hist(1640995200000, 1672531200000, axis="date", unit="ms")),
        col("Stay length", 3, model_kind="gamma",
            histogram=hist(0, 40 * day, axis="duration", unit="ms")),
        col("Occupancy share", 4, model_kind="beta", histogram=hist(0, 1, axis="share")),
        col("Level of Care", 5, logical_type="categorical", model_kind="categorical", distinct=4,
            levels=levels(["CCNH", "CCNH/RHNS", "RHNS"], pooled=0.004, n_pooled=1)),
        col("TOWN", 6, logical_type="categorical", model_kind="categorical", distinct=110,
            levels=levels([f"Town {i}" for i in range(10)], rest=89, pooled=0.023, n_pooled=14)),
        col("ADDRESS", 7, logical_type="categorical", role="pseudonym", handling="pseudonym",
            personal=True, stand_in_style="indexed",
            levels=levels([f"address_m2m8_{i:03d}" for i in range(6)], rest=190, pooled=0.094,
                          n_pooled=60, stand_ins=True)),
        col("STATE", 8, logical_type="categorical", role="constant", handling="constant",
            constant="CT", distinct=1),
        col("Federal Provider Number", 9, logical_type="string", role="excluded",
            handling="excluded", missing=0.49, pattern="999999", notes=["Structured text."]),
        col("Notes", 10, logical_type="text", role="excluded", handling="excluded",
            missing=0.97),
        col("Row id", 11, logical_type="discrete", role="identifier", handling="identifier",
            distinct=2771),
        col("MEDICAID CERTIFIED", 12, logical_type="boolean", role="derived", handling="computed",
            formula="step(`Medicaid fee-for-service -- CT`, false, 1, true)",
            inputs=["Licensed CCNH Beds"]),
        col("Long formula", 13, role="derived", handling="computed",
            formula=" + ".join(f"column_{i}" for i in range(40)), inputs=["Revenue"]),
        col("Discharged", 14, logical_type="datetime", handling="offset", inputs=["Admitted"],
            gap_sign=1, chart_of="gap", unit="ms",
            histogram=hist(0, 30 * day, axis="duration", unit="ms")),
        col("Licensed CCNH Beds", 15, logical_type="discrete", handling="share",
            inputs=["Total Licensed Beds"], chart_of="share", histogram=hist(0, 1, axis="share")),
        col("Total Revenue", 16, handling="total", inputs=["Revenue", "Licensed CCNH Beds"]),
        col("Visit key", 17, logical_type="discrete", role="reference", handling="reference",
            chart_of="group sizes", histogram=hist(1, 40, integer=True)),
        col("Mystery", 18, role="widget", handling="unknown", model_kind="beta_prime",
            chart_note="This model kind is not known to the report; no chart is drawn.",
            unread=[Unread("model.marginals.Mystery", "unknown model kind 'beta_prime'", 2)]),
        col("Strange", 19, logical_type="hyperreal", handling="sideways",
            model_kind="quantum_kde"),
        col("Plain modeled", 20, model_kind="normal", overridden=True, missing=None),
        col("Empty hist", 21, model_kind="normal", histogram=Histogram()),
        col("Wide pool", 22, logical_type="categorical", model_kind="categorical",
            levels=levels(["a", "b"], pooled=0.4, n_pooled=300)),
        col("Flag", 23, logical_type="boolean", model_kind="categorical",
            levels=levels(["true", "false"], ordered=True)),
    ]
    return cols


def rich_view() -> ReportView:
    cols = rich_columns()
    names = [c.name for c in cols]
    pairs = [
        Pair("Revenue", "Total Licensed Beds", "spearman", 0.93, 1),
        Pair("Revenue", "Stay length", "spearman", 0.72, -1),
        Pair("Admitted", "Stay length", "spearman", 0.45, 0),
        Pair("Level of Care", "TOWN", "cramers_v", 0.95, 0, "entity"),
        Pair("Level of Care", "Flag", "cramers_v", 0.3),
        Pair("Revenue", "Level of Care", "correlation_ratio", 0.81),
        Pair("TOWN", "Total Licensed Beds", "correlation_ratio", 0.5, 0, "sum"),
        Pair("Mystery", "Strange", "correlation_ratio", 0.2, 0, "offset"),
        Pair("Admitted", "Discharged", "mutual_wobble", 0.99, 0, "ordering"),
        Pair("Revenue", "Total Revenue", "spearman", 0.99, 1, "computed"),
        Pair("Revenue", "Licensed CCNH Beds", "spearman", 0.55, 1, "glued"),
    ] + [Pair(f"Town {i}", f"Town {i + 1}", "cramers_v", 0.1) for i in range(6)]
    mcols = names[:6]
    matrix = Matrix(mcols, [[1.0 if i == j else (0.1 * (i + j)) % 1 for j in range(6)]
                            for i in range(6)])
    structure = Structure(
        orderings=[
            Ordering("Discharged", lower=["Admitted"], how="gap", base="Admitted",
                     gap=hist(0, 30 * 86400000, axis="duration", unit="ms"), source="detected",
                     exceptions=0.002),
            Ordering("Revenue", upper=["Total Revenue"], strict=True, how="redraw",
                     signed=True, exceptions=0.01, source="confirmed",
                     constraint="Revenue < `Total Revenue`"),
            Ordering("Stay length", lower=["Occupancy share"], how="teleport", source="user"),
        ],
        computed=[
            Computed("MEDICAID CERTIFIED", "step(`Medicaid fee-for-service -- CT`, false, 1, true)",
                     ["Licensed CCNH Beds"], "step", 0.004, 3, "detected"),
            Computed("Long formula", " + ".join(f"column_{i}" for i in range(40)), ["Revenue"],
                     "declared"),
            Computed("Weekday", "weekday(Admitted)", ["Admitted"], "calendar"),
            Computed("Odd", "x % 7", ["Row id"], "periodic"),
            Computed("Copy", "Revenue", ["Revenue"], "identity"),
            Computed("Other", "f(x)", ["Revenue"], "wavelet"),
        ],
        sums=[
            SumRule("Total Revenue", None, ["Revenue", "Licensed CCNH Beds"], [1, -1], "split",
                    "independent", [0.7, 0.3], 0.01, 0.5, "detected"),
            SumRule(None, 100.0, [f"part {i}" for i in range(11)], [1] * 11, "scale"),
            SumRule("Total Licensed Beds", None, ["a", "b"], [1, 1], "sum"),
            SumRule("Totals", None, ["c", "d"], [1, 1], "fold", "banker"),
        ],
        entities=[EntityGroup("ADDRESS", 196, [
            EntityAttribute("TOWN", 190, 0.01), EntityAttribute("Level of Care", 196, None),
            EntityAttribute("STATE", 196, None, anchor=True)], "detected", key_stand_ins=True)],
        references=[ReferenceKey("Visit key", 3.2, 40, 0.31, [Fact("Keys", number=870,
                                                                    unit="keys")])],
        weekly=[WeeklyPattern("Admitted", [0.18, 0.17, 0.16, 0.16, 0.15, 0.1, 0.08]),
                WeeklyPattern("Discharged", [], ["Admitted"])],
        confirmed=[Constraint("c1", "Revenue >= 0", "confirmed", "bound",
                              enforcement="redraw")],
        suggested=[Constraint(f"s{i}", f"`Town {i}` <= `Town {i + 1}`", "suggested", "ordering",
                              "", "medium", 2771, i) for i in range(3)],
        n_suggested=12,
        suggested_families=[Fact("ordering", number=8), Fact("bound", number=4)],
        not_applied=[NotApplied("sum", "a + b = c", "only 61% of rows add up {0} %s"),
                     NotApplied("entity", "TOWN -> COUNTY", "too few keys")],
        n_not_applied=5,
    )
    privacy = Privacy(
        policy="standard", sensitive=True, min_category_support=10, quantile_resolution=101,
        tail_clip=[0.005, 0.995], significant_digits=4, smallest_stored_support=10,
        personal=[PersonalColumn("ADDRESS", "pseudonym", "indexed", "Looks like an address."),
                  PersonalColumn("Phone", "pseudonym", "shape", "x" * 400),
                  PersonalColumn("Other", "pseudonym", "glitter"),
                  PersonalColumn("Row id", "identifier", reason="Unique per row."),
                  PersonalColumn("Visit key", "reference"),
                  PersonalColumn("Notes", "excluded"),
                  PersonalColumn("Odd one", "vaporised")],
        pooled=[PooledColumn("TOWN", 14, 0.023), PooledColumn("ADDRESS", 60, 0.094),
                PooledColumn("Wide pool", 300, 0.4), PooledColumn("Unknown share", 3, None)]
        + [PooledColumn(f"Extra {i}", i, 0.001 * i) for i in range(30)],
        coarse_columns=["Plain modeled"],
        warnings=["Column 'Notes' looks like free text and was left out.", "Braces {cols} {0}"],
        other_facts=[Fact("Noise", text="none added"), Fact("Clip", number=0.01, unit="share")],
    )
    overview = Overview(
        name="ct-nursing", description="Nursing homes in Connecticut, one row per facility.",
        rows=2771, columns=len(cols), format_version="0.4.0", engine_version="0.1.0",
        created="2026-11-26T10:20:30+00:00", content_id="fp-3a9c1e", policy="standard",
        fit_seed=42, lineage=["fit", "with_policy"], targets_calibration=3, targets_sealed=2,
        reader_format="0.4.0", reader_engine="0.1.0")
    return ReportView(
        overview=overview, columns=cols,
        relationships=Relationships(pairs, n_pairs=861, n_columns=42, n_notable=20,
                                    threshold=0.3, matrix=matrix, joint_kind="gaussian_copula",
                                    joint_columns=18,
                                    joint_facts=[Fact("Components", number=3)],
                                    left_out=["Notes", "Row id"]),
        structure=structure, privacy=privacy,
        unread=[Unread("model.widgets", "unknown section", 3),
                Unread("diagnostics.extra", "unreadable", None, "KeyError: 'x'")],
        extra_sections=["temporal"])


def many_view(n: int, *, kinds: int = 4) -> ReportView:
    """A view of ``n`` generated columns cycling through histogram, log histogram, levels and
    a column without a chart."""
    cols = []
    for i in range(n):
        k = i % kinds
        if k == 0:
            c = col(f"column_{i}", i, missing=0.01 * (i % 7), model_kind="mixed",
                    histogram=hist(0, 100 + i, atoms=[Atom(0.0, 0.1)]))
        elif k == 1:
            c = col(f"column_{i}", i, model_kind="lognormal",
                    histogram=hist(1, 10000 + i, scale="log"))
        elif k == 2:
            c = col(f"column_{i}", i, logical_type="categorical", model_kind="categorical",
                    levels=levels([f"value {j}" for j in range(8)], rest=20, pooled=0.05,
                                  n_pooled=12))
        else:
            c = col(f"column_{i}", i, handling="computed", formula=f"column_{i - 1} * 2",
                    inputs=[f"column_{i - 1}"], notes=["Computed from the previous column."])
        cols.append(c)
    pairs = [Pair(f"column_{i}", f"column_{i + 1}", "spearman", 0.5, 1) for i in range(min(n - 1, 40))]
    return ReportView(overview=Overview(name=f"wide {n}", rows=1000, columns=n), columns=cols,
                      relationships=Relationships(pairs, n_pairs=n * (n - 1) // 2, n_columns=n))


def all_none_view() -> ReportView:
    """Every optional field None, every list empty, odd but well-typed values."""
    c = ColumnView(name="", index=0, handling="", missing=None, histogram=None, levels=None)
    c2 = ColumnView(name="x", index=0, handling="modeled",
                    histogram=Histogram(edges=[0.0, 1.0], shares=[float("nan")],
                                        quantiles=[[0.5, float("inf")]], low=float("nan")),
                    levels=None, missing=float("nan"), confidence=float("nan"))
    c3 = ColumnView(name="y", index=-3, handling="computed", levels=Levels(bars=[Level("a", 0.0)]))
    return ReportView(
        overview=Overview(rows=None, columns=None, created="not a date"), columns=[c, c2, c3],
        relationships=Relationships(pairs=[Pair("x", "nowhere", "spearman", float("nan"))],
                                    matrix=Matrix(["x"], [[1.0]])),
        structure=Structure(orderings=[Ordering()], computed=[Computed()], sums=[SumRule()],
                            entities=[EntityGroup()], references=[ReferenceKey()],
                            weekly=[WeeklyPattern(weekday_shares=[0.0] * 7)],
                            confirmed=[Constraint()], suggested=[Constraint()],
                            not_applied=[NotApplied()]),
        privacy=Privacy(tail_clip=[float("nan")], personal=[PersonalColumn()],
                        pooled=[PooledColumn()]),
        unread=[Unread()])


# -- page checker -----------------------------------------------------------------------------


class _Checker(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.ids: list[str] = []
        self.hrefs: list[str] = []
        self.headings: list[int] = []
        self.text: list[str] = []
        self.attrs: list[tuple[str, str, str | None]] = []
        self.tables: list[dict[str, object]] = []
        self.svgs: list[dict[str, str | None]] = []
        self.in_raw = 0
        self.tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        d = dict(attrs)
        for k, v in attrs:
            self.attrs.append((tag, k, v))
        if "id" in d and d["id"] is not None:
            self.ids.append(d["id"])
        if tag == "a" and d.get("href") is not None:
            self.hrefs.append(d["href"] or "")
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.headings.append(int(tag[1]))
        if tag == "svg":
            self.svgs.append(d)
        if tag == "table":
            self.tables.append({"caption": False, "th": [], "thead": False})
        if self.tables:
            if tag == "caption":
                self.tables[-1]["caption"] = True
            if tag == "thead":
                self.tables[-1]["thead"] = True
            if tag == "th":
                self.tables[-1]["th"].append(d.get("scope"))  # type: ignore[attr-defined]
        if tag in ("script", "style"):
            self.in_raw += 1
        if tag not in VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # self-closing (SVG): count as open and close
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unbalanced </{tag}>, open: {self.stack[-5:]}")
            if tag in self.stack:
                while self.stack and self.stack[-1] != tag:
                    self.stack.pop()
                self.stack.pop()
            return
        self.stack.pop()
        if tag in ("script", "style"):
            self.in_raw -= 1

    def handle_data(self, data: str) -> None:
        if not self.in_raw:
            self.text.append(data)


def check_page(page: str) -> _Checker:
    c = _Checker()
    c.feed(page)
    c.close()
    assert not c.errors, c.errors[:5]
    assert not c.stack, c.stack
    assert page.startswith('<!doctype html><html lang="en">')
    for meta in ('<meta charset="utf-8">', 'name="viewport"',
                 '<meta name="color-scheme" content="light dark">',
                 '<meta name="generator" content="Ectype profile report">'):
        assert meta in page
    assert c.headings.count(1) == 1
    assert c.headings[0] == 1
    for a, b in zip(c.headings, c.headings[1:], strict=False):
        assert b <= a + 1, f"heading level skips from h{a} to h{b}"
    assert len(c.ids) == len(set(c.ids)), [i for i in c.ids if c.ids.count(i) > 1][:5]
    ids = set(c.ids)
    for sid in SECTION_IDS:
        assert c.ids.count(sid) == 1, sid
    sec = [i for i in c.ids if i in SECTION_IDS]
    assert sec == list(SECTION_IDS)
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


VIEWS = {"rich": rich_view, "empty": ReportView, "many": lambda: many_view(300),
         "none": all_none_view}


@pytest.mark.parametrize("detail", DETAILS)
@pytest.mark.parametrize("which", list(VIEWS))
def test_page_is_well_formed(which: str, detail: str) -> None:
    page = render(VIEWS[which](), detail=detail)
    check_page(page)


def test_rich_page_says_what_it_should() -> None:
    v = rich_view()
    page = render(v, detail="full", notices=["Drawn in compact detail to stay within budget."])
    c = check_page(page)
    text = " ".join("".join(c.text).split())
    assert '<p class="notice">Drawn in compact detail' in page
    missing = []
    for want in (
        "ct-nursing", "Rows", "2,771", "standard, sensitive", "26 Nov 2026", "fp-3a9c1e",
        "Always CT.", "Left out of the model: the fingerprint holds no values of this column.",
        "A unique key. Its values are regenerated; none is stored.",
        "This version of the report does not know how this column is produced",
        "the fingerprint calls it sideways", "The chart shows rows per key.",
        "The chart shows the gap after Admitted.", "share of Total Licensed Beds",
        "Heaps", "on multiples of 5 and 10", "Exactly 0", "Labels are stand-in tokens",
        "Tied directly to Level of Care in the model.", "Shape: 999999", "Inferred with confidence 62%",
        "Type set by the user", "Not described here: unknown model kind 'beta_prime'",
        "2 engine notes",
        "Revenue and Total Licensed Beds rise together, almost in step",
        "Stay length falls as Revenue rises, strongly",
        "move together, moderately (direction not recorded)",
        "Level of Care and TOWN almost determine each other", "same entity",
        "Revenue differs between the values of Level of Care, strongly",
        "Total Licensed Beds differs between the values of TOWN, moderately",
        "Mystery and Strange are associated, weakly", "parts of one total",
        "are associated (mutual_wobble)", "kept in order", "glued", "5 more pairs",
        "Rank correlation measures", "Cramér's V measures", "The correlation ratio measures",
        "move together is a Gaussian copula", "darker cell is a stronger association",
        "rarer values: Notes and Row id.",
        "Discharged is never before Admitted", "Modeled as Admitted plus a gap",
        "Revenue is always below Total Revenue", "drawn again", "is reproduced",
        "Method as stored: teleport", "One value for each of 3 bands of ",
        "A calendar part of a date",
        "A repeating function of a whole number", "Of the kind the fingerprint calls wavelet",
        "Total Revenue = Revenue − Licensed CCNH Beds", "part 7 + 3 more parts",
        "= 100",
        "The parts are modeled as shares of the total", "Mode as stored: fold",
        "rounding as stored: banker", "within 0.5", "Largest parts on average",
        "ADDRESS names an entity (196 keys)", "It follows STATE.", "Keys are stand-in tokens.",
        "about 3.2 rows per key", "at most 40", "31% of keys occur once",
        "Key values are issued fresh.", "most rows fall on Monday", "fall on a weekend",
        "moves together with Admitted", "Revenue >= 0", "suggests 12 rules",
        "8 orderings", "ectype constraints FILE --confirm ID", "Showing 3 of 12.",
        "5 structures the engine considered", "only 61% of rows add up {0} %s",
        "fitted under the standard policy", "fewer than 10 rows is pooled",
        "at most 101 quantiles between its 0.5th and 99.5th percentiles",
        "4 significant digits", "fewer than 10 rows is described on its own",
        "marked sensitive", "numbered tokens", "random values of the same shape",
        "style as stored: glitter", "regenerated; no value stored",
        "fresh keys; the pattern of repeats is kept", "vaporised",
        "And 4 more columns.", "Stored as a mean and spread only", "none added",
        "Braces {cols} {0}", "What this does and does not mean",
        "They are not a formal privacy guarantee",
        "a section this version of the report does not describe: 3 entries",
        "Reading it failed: KeyError", "also has a temporal section",
        "3 calibration, 2 sealed", "fit, then with_policy", "engine 0.1.0 (format 0.4.0)",
        "No row of the source table was read to make this page.",
        # the page explains its own words to a reader who has not met the engine
        "This page is drawn from the fingerprint of the table", "What this page is",
        "a file that Ectype fits to the table once", "How a column is kept",
        "Values pile up on round numbers", "Tied directly to another column",
    ):
        if want not in text:
            missing.append(want)
    assert not missing, missing
    # all unread items in the reading section
    reading = page[page.index('id="reading"'):]
    for u in v.all_unread():
        assert u.where in reading
    # the rail counts
    assert '<a href="#columns">Columns <span>24</span></a>' in page
    n_alerts = len(findings.alerts(v))
    assert f'<a href="#alerts">Alerts <span>{n_alerts}</span></a>' in page
    assert f"All {n_alerts} alerts" in text
    # the long formula is folded
    assert '<details class="more"><summary><code>column_0 + column_1' in page
    # an act alert has the word as well as the marker
    assert '<li class="serious"><span class="lvl serious">Act</span>' in page


def test_privacy_limits_sentence_is_exact() -> None:
    page = render(ReportView())
    assert ("These measures limit what the fingerprint stores about any one row. They are not "
            "a formal privacy guarantee: a table with few rows or many columns can still "
            "describe an unusual record closely.") in page


def test_empty_view_has_plain_sentences() -> None:
    page = render(ReportView())
    for want in ("Untitled table", "This fingerprint describes no columns.",
                 "This fingerprint holds no measured associations between columns.",
                 "The engine found no rules that tie columns together in this table.",
                 "Nothing stands out.", "Nothing flagged.",
                 "Everything in this fingerprint that the report reads is described above."):
        assert want in page, want
    assert "<title>Untitled table: profile report</title>" in page


def test_title_and_formats() -> None:
    v = rich_view()
    v.overview.older_format = True
    v.overview.format_version = "0.3.0"
    page = render(v, title="My <table>")
    assert "<title>My &lt;table&gt;</title>" in page
    assert "Written by format 0.3.0, read by format 0.4.0: sections added since are empty." in page
    v.overview.older_format = False
    v.overview.newer_format = True
    v.overview.format_version = "0.9.0"
    page = render(v)
    assert "Written by a newer format (0.9.0) than this engine reads (0.4.0)" in page


def test_alerts_argument_is_used() -> None:
    a = findings.Alert("custom", "act", ["Revenue"], "Look at {cols} {0} %s {cols}.", "Do it.")
    page = render(rich_view(), alerts=[a])
    assert 'Look at <a href="#col-1">Revenue</a> {0} %s {cols}.' in page
    assert '<a href="#alerts">Alerts <span>1</span></a>' in page


# -- escaping ---------------------------------------------------------------------------------

HOSTILE = ["<script>alert(1)</script>", '"><img src=x onerror=1>', "{cols}", "{0}", "%s",
           "line\nbreak", "emoji \U0001f984 & <b>bold</b>", "x" * 5000, "bad\x00\ud800char"]


def hostile_view() -> ReportView:
    v = rich_view()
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
                                                      "severity", "status"):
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
    v.overview.name = HOSTILE[1] + "x" * 5000
    v.columns[0].name = HOSTILE[0]
    v.columns[1].name = HOSTILE[1]
    return v


@pytest.mark.parametrize("detail", DETAILS)
def test_hostile_strings_are_escaped(detail: str) -> None:
    v = hostile_view()
    page = render(v, detail=detail)
    assert page.count("<script") == 1
    assert "<img" not in page
    assert "<b>bold" not in page
    assert "\x00" not in page and "\ud800" not in page
    page.encode("utf-8")
    c = _Checker()
    c.feed(page)
    c.close()
    assert not c.errors and not c.stack
    assert not any(k.startswith("on") for _, k, _ in c.attrs)
    assert c.headings.count(1) == 1
    assert len(c.ids) == len(set(c.ids))
    ids = set(c.ids)
    assert all(h_.startswith("#") and h_[1:] in ids for h_ in c.hrefs)
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page


def test_unknown_vocabulary_is_shown_as_stored() -> None:
    v = rich_view()
    c = v.columns[20]
    c.role, c.logical_type, c.handling, c.model_kind = "r-x", "t-x", "h-x", "k-x"
    v.columns[0].handling, v.columns[0].model_kind = "modeled", "k-y"
    v.relationships.pairs.append(Pair("Revenue", "TOWN", "m-x", 0.4))
    v.relationships.joint_kind = "j-x"
    v.structure.sums[0].mode = "s-x"
    v.structure.orderings[0].how = "o-x"
    v.structure.computed[0].family = "f-x"
    page = render(v)
    check_page(page)
    for raw in ("t-x", "h-x", "k-y", "(m-x)", "j-x", "s-x", "o-x", "f-x"):
        assert raw in page, raw
    for d in DETAILS:
        check_page(render(v, detail=d))


def test_column_level_unread_shows_in_card() -> None:
    page = render(rich_view())
    card = page[page.index('id="col-18"'):]
    card = card[: card.index("</article>")]
    assert "unknown model kind" in card and "model.marginals.Mystery" in card


def test_list_detail_links_to_rows() -> None:
    page = render(rich_view(), detail="list")
    assert '<tr id="col-5" data-name="level of care" data-flag=' in page
    assert '<a href="#col-5">Level of Care</a>' in page
    columns = page[page.index('id="columns"'):page.index('id="relationships"')]
    assert "<svg" not in columns


def test_unknown_detail_raises() -> None:
    with pytest.raises(ValueError):
        render(ReportView(), detail="nonsense")


def test_deterministic() -> None:
    for d in DETAILS:
        assert render(rich_view(), detail=d) == render(rich_view(), detail=d)


def test_duplicate_indices_still_give_unique_ids() -> None:
    v = ReportView(columns=[ColumnView(name="a"), ColumnView(name="a"), ColumnView(name="b")])
    for d in DETAILS:
        check_page(render(v, detail=d))


# -- sizes and speed --------------------------------------------------------------------------


def _per_column(n: int, detail: str) -> float:
    base = len(render(many_view(1), detail=detail).encode())
    big = len(render(many_view(n + 1), detail=detail).encode())
    return (big - base) / n


def _columns_bytes(page: str) -> int:
    part = page[page.index('<section id="columns"'):page.index('<section id="relationships"')]
    return len(part.encode())


def test_card_sizes() -> None:
    v = rich_view()
    n = len(v.columns)
    sizes = {d: _columns_bytes(render(v, detail=d)) / n for d in DETAILS}
    assert sizes["full"] < 6000, sizes
    assert sizes["compact"] < 3200, sizes
    assert sizes["list"] < 700, sizes
    assert sizes["compact"] < 0.7 * sizes["full"], sizes
    gen = {d: _columns_bytes(render(many_view(80), detail=d)) / 80 for d in DETAILS}
    assert gen["full"] < 6000 and gen["compact"] < 3200 and gen["list"] < 700, gen
    # the whole page grows by little more than the columns section
    page = {d: _per_column(40, d) for d in DETAILS}
    assert page["full"] < 6500 and page["compact"] < 3700 and page["list"] < 1000, page


def test_300_columns_full_under_2mb() -> None:
    t = time.perf_counter()
    page = render(many_view(300), detail="full")
    assert len(page.encode()) < 2_000_000
    assert time.perf_counter() - t < 3


def test_2000_columns_list_is_small_and_fast() -> None:
    v = many_view(2000)
    t = time.perf_counter()
    page = render(v, detail="list")
    elapsed = time.perf_counter() - t
    assert elapsed < 2.0, elapsed
    assert len(page.encode()) < 1_500_000, len(page.encode())
    assert page.count("<tr id=\"col-") == 2000


# -- stylesheet and script --------------------------------------------------------------------


def _tokens(block: str) -> dict[str, str]:
    return dict(re.findall(r"--([a-z0-9-]+):(#[0-9a-fA-F]{6})", block))


def _lum(hex_: str) -> float:
    rgb = [int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _ratio(a: str, b: str) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def test_contrast_meets_wcag_aa_in_both_modes() -> None:
    light = _tokens(CSS[CSS.index(":root{"):CSS.index("}")])
    dark_start = CSS.index("@media (prefers-color-scheme:dark)")
    dark = _tokens(CSS[dark_start:CSS.index("}}", dark_start)])
    assert len(light) >= 15 and len(dark) >= 15
    for mode in (light, dark):
        for fg in ("ink", "ink-2", "ink-3", "purple-ink", "rose-ink", "teal-ink"):
            for bg in ("ground", "surface"):
                assert _ratio(mode[fg], mode[bg]) >= 4.5, (fg, bg, _ratio(mode[fg], mode[bg]))
        assert _ratio(mode["ink"], mode["rose-wash"]) >= 4.5
        assert _ratio(mode["ink"], mode["teal-wash"]) >= 4.5
        assert _ratio(mode["teal-ink"], mode["teal-wash"]) >= 4.5
        assert _ratio(mode["rose-ink"], mode["rose-wash"]) >= 4.5


def test_stylesheet_and_script() -> None:
    assert "prefers-color-scheme:dark" in CSS
    assert "@media print" in CSS
    assert "max-width:860px" in CSS
    for bad in ("url(", "@import", "http", "@font-face"):
        assert bad not in CSS and bad not in SCRIPT
    assert len(SCRIPT.encode()) < 2048
    assert SCRIPT.startswith("(function(){") and SCRIPT.endswith("})();")
    for bad in ("eval", "innerHTML", "fetch", "XMLHttpRequest", "localStorage", "src"):
        assert bad not in SCRIPT


def test_imports_are_limited() -> None:
    import ast
    import pathlib

    import ectype.reporting.render as r
    import ectype.reporting.style as s

    allowed = {f"ectype.reporting.{m}" for m in ("view", "fmt", "charts", "findings", "style")}
    for mod in (r, s):
        tree = ast.parse(pathlib.Path(str(mod.__file__)).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "ectype.reporting":
                    assert all(f"ectype.reporting.{a.name}" in allowed for a in node.names)
                elif node.module.startswith("ectype"):
                    assert node.module in allowed, node.module
                else:
                    assert node.module.split(".")[0] in {"__future__", "collections", "datetime",
                                                         "functools", "html", "math", "typing"}
            elif isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] in {"html", "math", "re"}, a.name


def test_rule_with_a_bare_literal_shows_its_description_and_family_in_words() -> None:
    view = rich_view()
    view.structure.suggested = [
        Constraint("s_fd", "true", "suggested", "fd", "depot_yard -> depot", "high", 1500, 0),
        Constraint("s_new", "a < b", "suggested", "a-family-not-known", "a < b"),
    ]
    page = render(view)
    assert "<code>depot_yard -&gt; depot</code>" in page
    assert "<code>true</code>" not in page
    assert "<td>column fixed by another</td>" in page
    assert "<td>a-family-not-known</td>" in page
