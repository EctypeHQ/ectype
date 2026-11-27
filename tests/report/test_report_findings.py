"""Alerts, overview and terminal summary of the profile report (ectype.reporting.findings)."""

from __future__ import annotations

import pytest

from ectype.reporting import findings
from ectype.reporting.findings import THRESHOLDS, Alert
from ectype.reporting.view import (
    Atom,
    ColumnGroup,
    ColumnView,
    Computed,
    EntityAttribute,
    EntityGroup,
    Histogram,
    Level,
    Levels,
    Ordering,
    Overview,
    Pair,
    PersonalColumn,
    PooledColumn,
    Privacy,
    Relationships,
    ReportView,
    Structure,
    SumRule,
    Unread,
)


def col(name: str, index: int, **kw: object) -> ColumnView:
    args: dict[str, object] = {"name": name, "index": index, "logical_type": "continuous",
                               "role": "feature", "handling": "modeled", "missing": 0.0,
                               "confidence": 0.95}
    args.update(kw)
    return ColumnView(**args)  # type: ignore[arg-type]


def calm_hist() -> Histogram:
    return Histogram(edges=[0, 1, 2, 3], shares=[0.3, 0.4, 0.3],
                     quantiles=[[0.05, 0.2], [0.25, 0.8], [0.5, 1.5], [0.75, 2.2], [0.95, 2.8]])


def clean_view() -> ReportView:
    return ReportView(
        overview=Overview(name="clean", rows=1000, columns=3, policy="standard",
                          format_version="0.4.0"),
        columns=[col("a", 0, histogram=calm_hist()),
                 col("b", 1, logical_type="categorical",
                     levels=Levels(bars=[Level("x", 0.6), Level("y", 0.4)])),
                 col("c", 2, logical_type="discrete", missing=0.1, histogram=calm_hist())],
        relationships=Relationships(pairs=[Pair("a", "c", "spearman", 0.4, 1)]),
        privacy=Privacy(policy="standard"),
    )


def test_clean_view_has_no_alerts() -> None:
    assert findings.alerts(clean_view()) == []


def kinds(view: ReportView) -> list[str]:
    return [a.kind for a in findings.alerts(view)]


def one(view: ReportView, kind: str) -> list[Alert]:
    return [a for a in findings.alerts(view) if a.kind == kind]


CASES: list[tuple[str, str, ReportView]] = [
    ("sensitive", "act", ReportView(privacy=Privacy(sensitive=True))),
    ("left_out", "act", ReportView(columns=[col("t", 0, handling="excluded")])),
    ("personal", "act", ReportView(columns=[col("p", 0, handling="pseudonym")])),
    ("personal", "act", ReportView(privacy=Privacy(personal=[PersonalColumn("p", "pseudonym")]))),
    ("unread", "act", ReportView(unread=[Unread(where="model.widgets")])),
    ("unread", "act", ReportView(columns=[col("u", 0, unread=[Unread(where="x")])])),
    ("engine_warning", "act", ReportView(privacy=Privacy(warnings=["careful"]))),
    ("nearly_empty", "act", ReportView(columns=[col("e", 0, missing=0.97)])),
    ("mostly_empty", "note", ReportView(columns=[col("e", 0, missing=0.6)])),
    ("constant", "note", ReportView(columns=[col("k", 0, handling="constant")])),
    ("key", "note", ReportView(columns=[col("id", 0, handling="identifier")])),
    ("key", "note", ReportView(columns=[col("ref", 0, handling="reference")])),
    ("near_duplicate", "note", ReportView(relationships=Relationships(
        pairs=[Pair("a", "b", "spearman", 0.99, 1)]))),
    ("exceptions", "note", ReportView(structure=Structure(
        computed=[Computed("c", "a + 1", ["a"], exceptions=0.004)]))),
    ("exceptions", "note", ReportView(structure=Structure(
        orderings=[Ordering("end", ["start"], exceptions=0.01)]))),
    ("exceptions", "note", ReportView(structure=Structure(
        sums=[SumRule("total", parts=["x", "y"], exceptions=0.02)]))),
    ("exceptions", "note", ReportView(structure=Structure(
        entities=[EntityGroup("key", attributes=[EntityAttribute("town", exceptions=0.03)])]))),
    ("dominant_value", "note", ReportView(columns=[col("d", 0, levels=Levels(
        bars=[Level("x", 0.97), Level("y", 0.03)]))])),
    ("zero_heavy", "note", ReportView(columns=[col("z", 0, histogram=Histogram(
        edges=[1, 2], shares=[0.4], atoms=[Atom(0.0, 0.6)]))])),
    ("sentinel", "note", ReportView(columns=[col("s", 0, histogram=Histogram(
        edges=[0.0, 1.0, 2.0], shares=[0.4, 0.36], atoms=[Atom(-9.99, 0.24)]))])),
    ("skew", "note", ReportView(columns=[col("s", 0, histogram=Histogram(
        edges=[0, 100], shares=[1.0],
        quantiles=[[0.05, 9], [0.5, 10], [0.95, 100]]))])),
    ("skew", "note", ReportView(columns=[col("s", 0, histogram=Histogram(
        edges=[0, 100], shares=[1.0], quantiles=[[0.05, 0], [0.5, 90], [0.95, 91]]))])),
    ("skew", "note", ReportView(columns=[col("s", 0, histogram=Histogram(
        edges=[1, 10], shares=[1.0], scale="log"))])),
    ("pooled_heavy", "note", ReportView(columns=[col("p", 0, levels=Levels(
        bars=[Level("x", 0.7), Level("", 0.3, "pooled")], pooled_share=0.3))])),
    ("pooled_heavy", "note", ReportView(columns=[col("p", 0)],
                                        privacy=Privacy(pooled=[PooledColumn("p", 9, 0.25)]))),
    ("coarse", "note", ReportView(privacy=Privacy(coarse_columns=["m"]))),
    ("low_confidence", "note", ReportView(columns=[col("l", 0, confidence=0.5)])),
    ("uncharted", "note", ReportView(columns=[col("u", 0, handling="unknown")])),
    ("uncharted", "note", ReportView(columns=[col("u", 0, chart_note="Drawn from quantiles.")])),
]


@pytest.mark.parametrize(("kind", "severity", "view"), CASES)
def test_each_kind(kind: str, severity: str, view: ReportView) -> None:
    found = one(view, kind)
    assert len(found) == 1, findings.alerts(view)
    a = found[0]
    assert a.severity == severity
    assert a.kind in findings.KINDS
    if a.columns:
        assert a.message.count("{cols}") == 1
    else:
        assert "{cols}" not in a.message
    assert a.message.endswith(".") or kind == "engine_warning"
    assert not a.advice or a.advice.endswith(".")


def test_messages() -> None:
    a = one(ReportView(structure=Structure(
        computed=[Computed("c", "a + 1", ["a"], exceptions=0.004)])), "exceptions")[0]
    assert findings.render_message(a) == (
        "c does not follow the rule that computes it in 0.4% of source rows; the fingerprint "
        "does not keep these exceptions.")
    a = one(ReportView(relationships=Relationships(
        pairs=[Pair("a", "b", "spearman", 0.99, 1)])), "near_duplicate")[0]
    assert a.columns == ["a", "b"]
    assert findings.render_message(a) == (
        "a and b move together almost exactly (rank correlation 0.99).")
    # the finished sentence is a member of the alert; the template keeps its placeholder
    assert a.text == findings.render_message(a)
    assert findings.PLACEHOLDER in a.message and findings.PLACEHOLDER not in a.text
    a = one(ReportView(unread=[Unread(), Unread()]), "unread")[0]
    assert a.message.startswith("2 items in this fingerprint are not described")


def test_not_alerted() -> None:
    explained = ReportView(relationships=Relationships(
        pairs=[Pair("a", "b", "spearman", 0.99, 1, explained_by="sum")]))
    assert kinds(explained) == []
    signed = ReportView(structure=Structure(
        orderings=[Ordering("end", ["start"], exceptions=0.01, signed=True)]))
    assert kinds(signed) == []
    overridden = ReportView(columns=[col("l", 0, confidence=0.5, overridden=True)])
    assert kinds(overridden) == []
    no_exceptions = ReportView(structure=Structure(
        computed=[Computed("c", exceptions=0.0)], sums=[SumRule("t", exceptions=None)]))
    assert kinds(no_exceptions) == []
    border = ReportView(columns=[col("e", 0, missing=0.5)])
    assert kinds(border) == ["mostly_empty"]
    border = ReportView(columns=[col("e", 0, missing=0.95)])
    assert kinds(border) == ["nearly_empty"]


def test_grouping_and_order() -> None:
    cols = [col(f"k{i}", i, handling="constant") for i in range(300)]
    cols[5] = col("gone", 5, handling="excluded")
    cols[3] = col("id", 3, handling="identifier", missing=0.99)
    view = ReportView(columns=list(reversed(cols)), privacy=Privacy(sensitive=True))
    al = findings.alerts(view)
    assert [a.kind for a in al] == ["sensitive", "left_out", "nearly_empty", "constant", "key"]
    const = al[3]
    assert len(const.columns) == 298
    assert const.columns[:3] == ["k0", "k1", "k2"]
    assert const.message == "{cols} each hold a single value."
    assert findings.render_message(const) == "k0, k1, k2 and 295 more each hold a single value."
    sev = [a.severity for a in al]
    assert sev == sorted(sev)  # "act" < "note"


def test_caps() -> None:
    view = ReportView(privacy=Privacy(warnings=[f"warning {{cols}} {i}" for i in range(12)]),
                      relationships=Relationships(
                          pairs=[Pair(f"a{i}", f"b{i}", "cramers_v", 0.99) for i in range(14)]))
    w = one(view, "engine_warning")
    assert len(w) == 9
    assert w[0].message == "Warning {cols} 0."
    assert w[-1].message == "The engine gave 4 more warnings, listed in the privacy section."
    d = one(view, "near_duplicate")
    assert len(d) == 11
    assert d[-1].columns == [] and d[-1].message.startswith("4 more groups of columns move")
    assert "Cramér's V 0.99" in d[0].message


def test_hostile_vocabulary_keeps_one_placeholder() -> None:
    view = ReportView(relationships=Relationships(
        groups=[ColumnGroup(["{cols}", "b", "c"], 0.99, "{cols}")]))
    a = one(view, "near_duplicate")[0]
    assert a.message.count("{cols}") == 1
    # a measure that does not treat the two columns alike never makes a near duplicate
    lop = ReportView(relationships=Relationships(pairs=[Pair("a", "b", "correlation_ratio", 1.0)]))
    assert not [x for x in findings.alerts(lop) if x.kind == "near_duplicate"]


def test_headline() -> None:
    al = [Alert("constant", "note", ["a"], "{cols} x."), Alert("left_out", "act", ["b"], "{cols} y."),
          Alert("key", "note", ["c"], "{cols} z."), Alert("sensitive", "act", [], "s.")]
    h = findings.headline(al, limit=3)
    assert [a.kind for a in h] == ["left_out", "sensitive", "constant"]
    assert findings.headline(al, 0) == []
    assert findings.headline([]) == []


def test_empty_view() -> None:
    v = ReportView()
    assert findings.alerts(v) == []
    assert findings.overview(v) == ["This fingerprint describes no columns."]
    s = findings.summary(v, [])
    assert 4 <= len(s.splitlines()) <= 8
    assert "\x1b" not in s


def rich_view() -> ReportView:
    cols = [col(f"n{i}", i, logical_type="discrete") for i in range(48)]
    cols += [col(f"c{i}", 48 + i, logical_type="categorical") for i in range(7)]
    cols += [col(f"d{i}", 55 + i) for i in range(4)]
    cols += [col(f"b{i}", 59 + i, logical_type="boolean") for i in range(3)]
    cols += [col("ADDRESS", 62, logical_type="categorical", handling="pseudonym"),
             col("PHONE", 63, logical_type="categorical", handling="pseudonym")]
    cols += [col("FREE", 64, logical_type="text", handling="excluded", missing=0.6),
             col("CODE", 65, logical_type="string", handling="excluded", missing=0.7)]
    for c in cols[:10]:
        c.missing = 0.5 if c.index < 1 else 0.02
    cols[1].missing = 0.9
    return ReportView(
        overview=Overview(name="ct-nursing", rows=2771, columns=66, policy="standard",
                          format_version="0.4.0"),
        columns=cols,
        structure=Structure(
            sums=[SumRule(f"t{i}", parts=["a", "b"]) for i in range(7)],
            entities=[EntityGroup("ADDRESS", attributes=[EntityAttribute("TOWN")])],
            computed=[Computed("x"), Computed("y")]),
        relationships=Relationships(pairs=[Pair("A", "B", "spearman", 0.99, 1, "sum"),
                                           Pair("C", "D", "cramers_v", 0.5)]),
    )


def test_overview_reads_well() -> None:
    s = findings.overview(rich_view())
    assert s[0] == ("A table of 2,771 rows and 66 columns: 48 whole numbers, 9 categories, "
                    "4 decimal numbers, 3 yes/no flags, 1 structured text column and "
                    "1 free text column.")
    assert s[1] == ("The engine found 7 totals that add up from their parts, 1 entity whose "
                    "attributes follow its key and 2 columns computed from others.")
    assert s[2] == ("The fingerprint shows 2 personal-looking columns as stand-in tokens and "
                    "leaves 2 text columns out of the model.")
    assert s[3] == "About 4.3% of all cells are empty; 3 columns are more than half empty."
    assert s[4] == "The strongest relationship is between A and B (rank correlation 0.99)."
    assert 2 <= len(s) <= 5


def test_overview_singulars_and_absences() -> None:
    v = ReportView(overview=Overview(rows=1, columns=1),
                   columns=[col("only", 0, logical_type="mystery")])
    s = findings.overview(v)
    assert s == ["A table of 1 row and 1 column: 1 column of type mystery."]
    v = ReportView(columns=[col("d", 0, logical_type="datetime", is_date=True)],
                   structure=Structure(sums=[SumRule("t")], orderings=[Ordering("x")]))
    s = findings.overview(v)
    assert s[0] == "A table of 1 column: 1 date."
    assert s[1] == ("The engine found 1 total that adds up from its parts and 1 pair of columns "
                    "kept in order.")


def test_summary() -> None:
    v = rich_view()
    v.unread = [Unread(where="model.widgets")]
    al = findings.alerts(v)
    s = findings.summary(v, al)
    lines = s.splitlines()
    assert 4 <= len(lines) <= 8
    assert lines[0] == "ct-nursing: 2,771 rows x 66 columns"
    assert lines[1] == "Policy standard, format 0.4.0"
    assert lines[2].startswith("Columns: 62 modeled, 2 with stand-in tokens, 2 left out")
    assert lines[3] == "Structure: 7 sums, 1 entity group, 2 computed columns"
    n_act = sum(a.severity == "act" for a in al)
    assert lines[4].startswith(f"Alerts: {n_act} worth acting on, ")
    assert lines[5] == ("  - FREE and CODE were left out of the model: nothing of their values "
                        "is in the fingerprint, so this page cannot describe them.")
    assert "{cols}" not in s
    assert lines[-1].startswith("Not described: 1 item")


def test_thresholds_are_numbers() -> None:
    assert all(isinstance(v, float | int) for v in THRESHOLDS.values())


def _far(name: str, index: int, value: float = -9.99, share: float = 0.24,
         **kw: object) -> ColumnView:
    return col(name, index, histogram=Histogram(
        edges=[0.0, 1.0, 2.0], shares=[(1 - share) / 2] * 2, atoms=[Atom(value, share)], **kw))


def test_a_value_far_outside_the_rest_is_named() -> None:
    a = one(ReportView(columns=[_far("sdev", 0)]), "sentinel")[0]
    assert findings.render_message(a) == (
        "sdev is exactly -9.99 in 24% of rows, far outside its other values.")
    assert "placeholder for a missing value" in a.advice
    # above the range counts too, and the value is written as the axis writes it
    a = one(ReportView(columns=[_far("age", 0, value=999.0, share=0.02)]), "sentinel")[0]
    assert "exactly 999 in 2.0% of rows" in findings.render_message(a)


def test_what_is_not_a_far_value() -> None:
    def none(c: ColumnView) -> bool:
        return one(ReportView(columns=[c]), "sentinel") == []

    assert none(col("zero", 0, histogram=Histogram(
        edges=[5.0, 6.0], shares=[0.4], atoms=[Atom(0.0, 0.6)])))    # 0 is a value
    assert none(_far("near", 0, value=-1.5))             # nearer than the width of the rest
    assert none(_far("inside", 0, value=1.0))            # inside the range of the rest
    assert none(_far("rare", 0, share=0.005))            # too few rows to matter
    assert none(_far("share", 0, axis="share"))          # only numbers and dates
    assert none(col("empty", 0, histogram=Histogram(atoms=[Atom(-9.99, 1.0)])))


def test_a_far_value_is_not_also_called_a_long_tail() -> None:
    quantiles = [[0.05, -9.99], [0.5, 1.0], [0.95, 1.9]]
    v = ReportView(columns=[_far("sdev", 0, quantiles=quantiles)])
    assert one(v, "sentinel") and one(v, "skew") == []
    plain = ReportView(columns=[col("t", 0, histogram=Histogram(
        edges=[-10.0, 2.0], shares=[1.0], quantiles=quantiles))])
    assert one(plain, "skew") and one(plain, "sentinel") == []


def test_many_far_values_are_one_note() -> None:
    v = ReportView(columns=[_far(f"m{i}", i) for i in range(5)])
    found = one(v, "sentinel")
    assert len(found) == 1 and found[0].columns == [f"m{i}" for i in range(5)]
    assert findings.render_message(found[0], 8) == (
        "m0, m1, m2, m3 and m4 each hold one exact value far outside their other values; "
        "each column's chart marks it.")
    three = ReportView(columns=[_far(f"m{i}", i) for i in range(3)])
    assert len(one(three, "sentinel")) == 3
