"""The comparison page: two fingerprints side by side, as one self-contained HTML document.

ADR-0016, section 7. The page is drawn from a :class:`~ectype.reporting.view.DriftView`, which
``adapter.compare_view`` builds from the engine's drift comparison; this module imports only
the standard library and ``ectype.reporting.{view, fmt, charts, findings, style, render}``. It
keeps the rules of :mod:`ectype.reporting.render` and reuses its helpers: every string of the
view is escaped, every optional field may be ``None``, every part of the page is drawn inside
its own guard, ids and links are built from integers and fixed words only.

The colour rule of the product: purple is the first fingerprint (the reference), teal the
second. The two never differ by colour alone: the first is drawn as filled bars, the second as
an outline, and every chart has a legend line under it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from ectype.reporting import charts, fmt
from ectype.reporting.render import (
    FOOTER,
    _axis_formatter,
    _e,
    _f,
    _fitted,
    _guard,
    _nochart_text,
    _notice,
    _quantile,
    _section,
    _sentence,
    _table,
    _unread_li,
)
from ectype.reporting.style import CSS, SCRIPT
from ectype.reporting.view import (
    ColumnView,
    DriftColumn,
    DriftPair,
    DriftView,
    Histogram,
    Levels,
    Privacy,
    QualityFinding,
    QualityPillar,
    ReportView,
)

#: section ids in page order, with their rail labels
SECTIONS = (
    ("overview", "Overview"),
    ("changed", "What changed"),
    ("quality", "Data quality"),
    ("relationships", "Relationships"),
    ("schema", "Schema and policy"),
    ("steady", "Steady columns"),
    ("reading", "How to read this page"),
)

#: drifted pairs listed before the rest are folded into a ``<details>``
PAIRS_VISIBLE = 12
#: columns named in the lede
LEDE_NAMES = 5

#: metric names in words; any other is printed as stored
METRIC_WORDS = {
    "univariate.ks": "shape of the distribution",
    "univariate.wasserstein": "location and spread",
    "univariate.mean_std": "mean and spread",
    "univariate.frequencies": "category frequencies",
    "univariate.missing_rate": "share of empty cells",
    "univariate.quantiles": "quantiles",
    "univariate.tail": "the extreme values (the tails)",
    "univariate.granularity": "rounding of the values",
    "temporal.acf": "how a value follows the ones before it",
    "temporal.trend": "trend over time",
    "temporal.spectrum": "cycles over time",
    "temporal.seasonal_profile": "seasonal pattern",
    "temporal.interarrival": "gaps between events",
    "temporal.burstiness": "how events cluster in time",
    "temporal.transition": "moves from one state to the next",
    "multivariate.energy": "joint distribution of several columns",
    "multivariate.c2st": "joint distribution of several columns",
    "bivariate.spearman": "correlation",
    "bivariate.pearson": "correlation",
    "bivariate.kendall": "correlation",
    "bivariate.cramers_v": "association",
    "bivariate.correlation_ratio": "group differences",
    "bivariate.mutual_information": "mutual information",
    "bivariate.mutual_info": "mutual information",
    "bivariate.contingency": "joint frequencies",
}

#: the adapter's sentence for a pseudonymised column starts with this; it is not a change
_STAND_IN_PREFIX = "category sets are not compared"

#: policy fields compared when the two policies differ
_POLICY_FIELDS: tuple[tuple[str, str], ...] = (
    ("policy", "Policy"),
    ("sensitive", "Marked as sensitive"),
    ("min_category_support", "Fewest rows a stored value needs"),
    ("quantile_resolution", "Stored quantiles"),
    ("tail_clip", "Tails clipped at"),
    ("rare_cell_min", "Fewest rows a stored pair cell needs"),
    ("significant_digits", "Significant digits"),
    ("identifiers", "Identifiers"),
)

_DEFS = (
    ("A fingerprint", "A file that Ectype fits to a table once: a model of each column and of "
                      "how columns move together, with no rows. This page compares two of them "
                      "and reads neither table."),
    ("A measured property", "One thing a fingerprint records about a column or a pair of "
                            "columns: the shape of a distribution, its location and spread, "
                            "the share of empty cells, the strength of an association."),
    ("First and second", "The first fingerprint is the reference (the original); the second is "
                         "the one compared with it."),
    ("Purple bars, teal outline", "In every chart the first fingerprint is drawn as purple "
                                  "filled bars and the second as a teal outline, with a legend "
                                  "line under the chart."),
    ("Drifted", "A measured property of a column, or of a pair of columns, moved by more than "
                "sampling noise explains."),
    ("Sampling noise and the threshold", "Two samples of one population never agree exactly. "
                                         "Each property has a threshold set from the noise of "
                                         "two samples of these sizes; the page says how many "
                                         "times its threshold a property moved."),
    ("False-discovery rate", "Of the properties called drifted, at most this share is expected "
                             "to be noise."),
    ("Stand-in tokens", "A pseudonymised column's labels are replaced independently in each "
                        "fingerprint, so equal labels mean nothing: the column is compared by "
                        "its profile (how concentrated it is), not by its labels."),
)

_CANNOT = (
    "The rows themselves.",
    "The targets the validator holds back (sealed): only how far each moved is used.",
    "Whether a change matters for your use of the data.",
    "Why a column changed.",
)


# -- small words ------------------------------------------------------------------------------


def metric_words(metric: str | None) -> str:
    """A metric name in words (``univariate.ks`` -> ``shape of the distribution``)."""
    if not metric or not isinstance(metric, str):
        return "a property"
    return METRIC_WORDS.get(metric, metric)


def _times(ratio: float | None) -> str:
    r = _f(ratio)
    if r is None:
        return "beyond its threshold"
    if r >= 100:
        return f"{fmt.count(round(r))} times its threshold"
    return f"{r:.1f} times its threshold"


def _score(x: object) -> str:
    v = _f(x)
    if v is None:
        return "–"
    return f"{v:.2f}" if v < 100 else fmt.number(v)


def _type_of(c: ColumnView | None) -> str:
    if c is None or not c.logical_type:
        return "type not recorded"
    return fmt.type_label(c.logical_type, c.is_date)


def _is_change(sentence: str) -> bool:
    return bool(sentence) and not sentence.startswith(_STAND_IN_PREFIX)


def _status_words(dc: DriftColumn) -> str:
    bits = []
    if dc.status == "drifted":
        bits.append("drifted")
    for s in dc.changes or []:
        if not isinstance(s, str) or not _is_change(s):
            continue
        if s.startswith("type changed"):
            w = "type changed"
        elif s.startswith("role changed"):
            w = "role changed"
        elif "categor" in s:
            w = "categories changed"
        else:
            w = "changed"
        if w not in bits:
            bits.append(w)
    if not bits:
        bits.append({"added": "added", "removed": "removed", "changed": "changed"}.get(
            dc.status, dc.status or "steady"))
    return ", ".join(bits)


# -- the page context -------------------------------------------------------------------------


class _Ctx:
    """What every part of the page needs: the view, the names of the two sides, anchors."""

    def __init__(self, view: DriftView) -> None:
        self.view = view
        self.a: ReportView = view.a if isinstance(view.a, ReportView) else ReportView()
        self.b: ReportView = view.b if isinstance(view.b, ReportView) else ReportView()
        self.cols: list[DriftColumn] = [c for c in view.columns or []
                                        if isinstance(c, DriftColumn)]
        self.anchors: dict[str, str] = {}
        for k, c in enumerate(self.cols):
            if c.status in ("drifted", "changed", "added") and isinstance(c.name, str) \
                    and c.name not in self.anchors:
                self.anchors[c.name] = f"col-{k}"
        self.na = self._name(self.a)
        self.nb = self._name(self.b)
        same = self.na == self.nb
        da, db = self._date(self.a), self._date(self.b)
        if same and da and db and da != db:
            self.la, self.lb = f"first, fitted {da}", f"second, fitted {db}"
        elif same or not self.na or not self.nb:
            self.la, self.lb = "first", "second"
        else:
            self.la, self.lb = f"first: {self.na}", f"second: {self.nb}"
        self._uid = 0
        self._a_cols = {c.name: c for c in self.a.columns if isinstance(c.name, str)}
        self._b_cols = {c.name: c for c in self.b.columns if isinstance(c.name, str)}

    @staticmethod
    def _name(v: ReportView) -> str:
        n = v.overview.name
        return n if isinstance(n, str) else ""

    @staticmethod
    def _date(v: ReportView) -> str:
        c = v.overview.created
        return _fitted(c) if isinstance(c, str) and c else ""

    def uid(self) -> str:
        self._uid += 1
        return f"d{self._uid}"

    def link(self, name: object) -> str:
        text = _e(name) if name not in (None, "") else "(unnamed column)"
        h = self.anchors.get(name) if isinstance(name, str) else None
        return f'<a href="#{h}">{text}</a>' if h else text

    def col_a(self, name: str) -> ColumnView | None:
        return self._a_cols.get(name)

    def col_b(self, name: str) -> ColumnView | None:
        return self._b_cols.get(name)

    def legend(self, first: bool = True, second: bool = True) -> str:
        bits = []
        if first:
            bits.append(f'<span><i class="sw sw1"></i>{_e(self.la)}</span>')
        if second:
            bits.append(f'<span><i class="sw sw2"></i>{_e(self.lb)}</span>')
        return f'<p class="legend">{"".join(bits)}</p>'

    def by_status(self, *status: str) -> list[DriftColumn]:
        return [c for c in self.cols if c.status in status]


# -- overview ---------------------------------------------------------------------------------


def _verdict(p: _Ctx) -> tuple[str, str]:
    """The verdict's class and sentence (plain text, "Head: rest")."""
    v = p.view
    fm, fn = _f(v.n_targets), _f(v.n_drifted)
    m = int(fm) if fm is not None else None
    n = int(fn) if fn is not None else None
    noise = "by more than sampling noise explains"
    if v.verdict == "drift":
        if n:
            of = (f"{fmt.count(m)} measured {'property' if m == 1 else 'properties'}"
                  if m is not None else "the measured properties")
            return "v-drift", f"Drift found: {fmt.count(n)} of {of} moved {noise}."
        schema = []
        n_changed = len([c for c in p.cols if c.status in ("changed", "drifted")
                         and any(_is_change(s) for s in c.changes or [])])
        for k, word in ((len(p.by_status("added")), "added"),
                        (len(p.by_status("removed")), "removed"), (n_changed, "changed")):
            if k:
                schema.append(f"{fmt.plural(k, 'column')} {word}")
        what = fmt.join(schema, 3) if schema else "columns, types or categories differ"
        if m == 0:
            return "v-drift", (f"Drift found: the schema changed ({what}); the two "
                               "fingerprints share no measured property to compare.")
        rest = ("none of the measured properties moved" if m is None
                else f"none of the {fmt.plural(m, 'measured property', 'measured properties')} "
                     "moved")
        return "v-drift", f"Drift found: the schema changed ({what}); {rest} {noise}."
    if v.verdict == "none":
        if m is None:
            return "v-none", f"No drift found: no measured property moved {noise}."
        if m == 1:
            return "v-none", f"No drift found: the 1 measured property did not move {noise}."
        return "v-none", (f"No drift found: none of the {fmt.count(m)} measured properties "
                          f"moved {noise}.")
    failed = any(u.where == "comparison" for u in v.unread or [])
    if v.verdict == "inconclusive" and not failed and v.n_errors:
        k = int(v.n_errors)
        what = "1 property" if k == 1 else f"{fmt.count(k)} properties"
        return "v-inconclusive", (f"Inconclusive: {what} could not be compared; no drift was "
                                  "found among the rest.")
    if v.verdict == "inconclusive" or failed:
        return "v-inconclusive", ("Inconclusive: the comparison could not be completed, so no "
                                  "verdict is given. The two fingerprints are described side "
                                  "by side below.")
    return "v-inconclusive", "No verdict: this comparison holds no result."


def _heading(p: _Ctx, title: str | None) -> str:
    if title:
        return title
    if p.na and p.nb and p.na != p.nb:
        return f"{p.na} compared with {p.nb}"
    if p.na or p.nb:
        return f"Two fingerprints of {p.na or p.nb}"
    return "Two fingerprints compared"


def _lede(p: _Ctx) -> str:
    drifted = p.by_status("drifted")
    changed = p.by_status("changed")
    added, removed = p.by_status("added"), p.by_status("removed")
    n = len(p.cols)
    if not n:
        return ""
    parts = []
    if drifted:
        parts.append(f"{fmt.count(len(drifted))} drifted")
    if changed:
        parts.append(f"{fmt.count(len(changed))} changed type, role or categories")
    if added:
        parts.append(f"{fmt.count(len(added))} {'was' if len(added) == 1 else 'were'} added")
    if removed:
        parts.append(f"{fmt.count(len(removed))} {'was' if len(removed) == 1 else 'were'} "
                     "removed")
    s = [f"Of the {fmt.plural(n, 'column')} of either fingerprint, "
         + (fmt.join(parts, 4) + "." if parts else "none drifted, changed, appeared or "
            "disappeared.")]
    top = [c.name for c in [*drifted, *changed] if isinstance(c.name, str)][:LEDE_NAMES]
    if top:
        word = "The most changed" if len(top) > 1 else "The one that moved"
        s.append(f"{word}: {fmt.join(top, LEDE_NAMES)}.")
    ra, rb = _f(p.a.overview.rows), _f(p.b.overview.rows)
    if ra is not None and rb is not None:
        s.append(f"The first holds {fmt.plural(ra, 'row')}, the second "
                 f"{fmt.plural(rb, 'row')}.")
    return " ".join(s)


def _facts_table(p: _Ctx) -> str:
    def facts(v: ReportView) -> list[str]:
        o = v.overview
        n_cols = o.columns if _f(o.columns) is not None else (len(v.columns) or None)
        policy = o.policy or v.privacy.policy or ""
        if v.privacy.sensitive:
            policy = (policy or "not recorded") + ", sensitive"
        return [
            o.name if isinstance(o.name, str) else "",
            fmt.count(o.rows) if _f(o.rows) is not None else "",
            fmt.count(n_cols) if n_cols is not None else "",
            policy,
            o.format_version or "",
            o.engine_version or "",
            _fitted(o.created) if isinstance(o.created, str) and o.created else "",
            o.content_id or "",
        ]

    labels = ("Name", "Rows", "Columns", "Policy", "Format", "Engine", "Fitted", "Fingerprint id")
    fa, fb = facts(p.a), facts(p.b)
    rows = []
    for i, label in enumerate(labels):
        cls = ' class="mono"' if label == "Fingerprint id" else ""
        rows.append(f'<tr><th scope="row">{label}</th><td{cls}>{_e(fa[i]) or "–"}</td>'
                    f"<td{cls}>{_e(fb[i]) or '–'}</td></tr>")
    return _table("The two fingerprints", ("", "First", "Second"), rows,
                  "The two fingerprints", cls="two")


def _decision(p: _Ctx) -> str:
    v = p.view
    q = _f(v.q)
    ra, rb = _f(p.a.overview.rows), _f(p.b.overview.rows)
    sizes = (f" ({fmt.plural(ra, 'row')} and {fmt.plural(rb, 'row')})"
             if ra is not None and rb is not None else "")
    rate = f"{q:g}" if q is not None else "the chosen level"
    sens = f" (sensitivity {v.sensitivity})" if v.sensitivity else ""
    text = (f"How the decision is made: each measured property is compared against the "
            f"sampling noise of two samples of these sizes{sizes}, and all of them are tested "
            f"together with the false-discovery rate held at {rate}{sens}.")
    if v.only_a or v.only_b:
        text += (f" {fmt.plural(v.only_a, 'property', 'properties')} measured only in the "
                 f"first and {fmt.count(v.only_b)} only in the second could not be compared.")
    return f'<p class="decision">{_e(text)}</p>'


def _overview(p: _Ctx, heading: str, notices: Sequence[str]) -> str:
    out = [f'<section id="overview" aria-labelledby="overview-h"><h1 id="overview-h">'
           f"{_e(heading)}</h1>"]
    cls, sentence = _verdict(p)
    head, _, rest = sentence.partition(": ")
    out.append(f'<p class="verdict {cls}"><span class="mark" aria-hidden="true"></span>'
               f"<span><b>{_e(head)}:</b> {_e(rest)}</span></p>")
    lede = _lede(p)
    if lede:
        out.append(f'<p class="lede">{_e(lede)}</p>')
    for n in notices or ():
        out.append(f'<p class="notice">{_notice(n)}</p>')
    for w in p.view.policy_warnings or []:
        out.append(f'<p class="notice serious">{_e(w)}</p>')
    out.append(_guard(lambda: _facts_table(p), "table"))
    out.append(_decision(p))
    out.append("</section>")
    return "".join(out)


# -- what changed -----------------------------------------------------------------------------


def _usable_hist(c: ColumnView | None) -> Histogram | None:
    if c is None or c.histogram is None or not charts.has_data(c.histogram):
        return None
    return c.histogram


def _usable_levels(c: ColumnView | None) -> Levels | None:
    if c is None or c.levels is None or not charts.has_data(c.levels):
        return None
    return c.levels


def _missing(c: ColumnView | None) -> str:
    m = None if c is None else _f(c.missing)
    return fmt.share(m) if m is not None else "–"


def _hist_figures(h: Histogram | None) -> dict[str, str]:
    if h is None:
        return {}
    f = _axis_formatter(h)
    out = {}
    q25, q50, q75 = _quantile(h, 0.25), _quantile(h, 0.5), _quantile(h, 0.75)
    if q50 is not None:
        out["Median"] = f(q50)
    if q25 is not None and q75 is not None:
        out["Middle half"] = f"{f(q25)} to {f(q75)}"
    return out


def _level_figures(lv: Levels | None) -> dict[str, str]:
    if lv is None:
        return {}
    out = {}
    if _f(lv.n_levels) is not None:
        out["Number of values"] = fmt.count(lv.n_levels)
    plain = [b for b in lv.bars or [] if b.kind == "level" and _f(b.share) is not None]
    if plain:
        top = max(plain, key=lambda b: _f(b.share) or 0.0)
        label = "a stand-in token" if lv.stand_ins else fmt.truncate(str(top.label), 30)
        out["Most common"] = f"{label} ({fmt.share(top.share)})"
    return out


def _key_figures(p: _Ctx, name: str, ca: ColumnView | None, cb: ColumnView | None) -> str:
    ha, hb = _usable_hist(ca), _usable_hist(cb)
    la, lb = _usable_levels(ca), _usable_levels(cb)
    fa = {**_hist_figures(ha), **_level_figures(la if ha is None else None)}
    fb = {**_hist_figures(hb), **_level_figures(lb if hb is None else None)}
    keys: list[str] = []
    for k in [*fa, *fb]:
        if k not in keys:
            keys.append(k)
    rows = [f'<tr><th scope="row">{_e(k)}</th><td>{_e(fa.get(k, "–"))}</td>'
            f'<td>{_e(fb.get(k, "–"))}</td></tr>' for k in keys]
    rows.append(f'<tr><th scope="row">Empty cells</th><td>{_e(_missing(ca))}</td>'
                f"<td>{_e(_missing(cb))}</td></tr>")
    cap = f"Key figures of {_e(fmt.truncate(name, 80))}"
    return ('<div class="kfw">' + _table(cap, ("", "First", "Second"), rows, cap, cls="kf")
            + "</div>")


def _one_chart(p: _Ctx, c: ColumnView, title: str, compact: bool) -> str:
    h, lv = _usable_hist(c), _usable_levels(c)
    if h is not None:
        return charts.histogram(h, uid=p.uid(), title=title, compact=compact)
    if lv is not None:
        return charts.levels(lv, uid=p.uid(), title=title, max_bars=4 if compact else 8,
                             compact=compact)
    return ""


def _charts(p: _Ctx, name: str, ca: ColumnView | None, cb: ColumnView | None) -> str:
    title = name if len(name) <= 120 else fmt.truncate(name, 120)
    ha, hb = _usable_hist(ca), _usable_hist(cb)
    la, lb = _usable_levels(ca), _usable_levels(cb)
    if ha is not None and hb is not None and (ha.axis or "number") == (hb.axis or "number"):
        svg = charts.histogram(ha, uid=p.uid(), title=f"{title}: first and second", second=hb)
        return svg + p.legend()
    if ha is None and hb is None and la is not None and lb is not None:
        svg = charts.levels_pair(la, lb, uid=p.uid(), title=f"{title}: first and second")
        return svg + p.legend()
    out = []
    drawn = {side: _one_chart(p, c, f"{title}: {side.lower()}", compact=False)
             for c, side in ((ca, "First"), (cb, "Second")) if c is not None}
    why = {side: _nochart_text(c) for c, side in ((ca, "First"), (cb, "Second"))
           if c is not None and not drawn[side]}
    if len(why) == 2 and why["First"] == why["Second"]:
        # neither side has a distribution, for one reason: say it once
        return f'<p class="side">No chart. {_e(why["First"])}</p>'
    for c, side, first in ((ca, "First", True), (cb, "Second", False)):
        if c is None:
            continue
        svg = drawn[side]
        if not svg:
            out.append(f'<p class="side">{side}: no chart. {_e(why[side])}</p>')
            continue
        if side == "Second":
            # a lone chart of the second is drawn as the outline it has everywhere else
            svg = svg.replace('class="bar"', 'class="bar second"')
        out.append(f'<p class="side">{side}</p>{svg}'
                   + p.legend(first=first, second=not first))
    return "".join(out)


def _card(p: _Ctx, k: int, dc: DriftColumn) -> str:
    name = dc.name if isinstance(dc.name, str) else str(dc.name)
    ca, cb = p.col_a(name), p.col_b(name)
    ta, tb = _type_of(ca), _type_of(cb)
    kind = ta if ta == tb else f"{ta}, then {tb}"
    out = [f'<article class="col dcol" id="col-{k}"><header><h3>'
           f'{_e(name) or "(unnamed column)"}</h3><p class="kind"><span>{_e(kind)}</span>'
           f"<span>{_e(_status_words(dc))}</span></p></header>"]
    if dc.status == "drifted" or dc.n_drifted:
        bits = []
        if dc.worst_metric:
            r = _f(dc.worst_ratio)
            where = f"at {_times(r)}" if r is not None else "beyond its threshold"
            bits.append(f"worst property: {metric_words(dc.worst_metric)} {where}")
        if dc.n_drifted:
            n = int(dc.n_drifted)
            bits.append(f"{fmt.plural(n, 'property', 'properties')} drifted")
        if bits:
            out.append(f'<p class="howfar">{_e(_sentence("; ".join(bits)))}.</p>')
    out.append(_charts(p, name, ca, cb))
    out.append(_key_figures(p, name, ca, cb))
    changes = [s for s in dc.changes or [] if isinstance(s, str) and s]
    if changes:
        out.append('<ul class="changes">' + "".join(
            f"<li>{_e(_sentence(s))}.</li>" for s in changes) + "</ul>")
    out.append("</article>")
    return "".join(out)


def _added_card(p: _Ctx, k: int, dc: DriftColumn) -> str:
    name = dc.name if isinstance(dc.name, str) else str(dc.name)
    cb = p.col_b(name)
    out = [f'<article class="col compact dcol" id="col-{k}"><header><h3>'
           f'{_e(name) or "(unnamed column)"}</h3><p class="kind"><span>{_e(_type_of(cb))}'
           "</span><span>only in the second</span></p></header>"]
    svg = "" if cb is None else _one_chart(p, cb, f"{fmt.truncate(name, 120)}: second", True)
    if svg:
        out.append(svg.replace('class="bar"', 'class="bar second"'))
        out.append(p.legend(first=False))
    else:
        out.append('<p class="nochart">No distribution to draw.</p>')
    out.append("</article>")
    return "".join(out)


def _listed(p: _Ctx, rest: list[tuple[int, DriftColumn]]) -> str:
    """The changed columns beyond ``max_cards``: one table row each, no chart."""
    rows = []
    for k, c in rest:
        how = ""
        if c.worst_metric:
            r = _f(c.worst_ratio)
            how = metric_words(c.worst_metric) + (f", {_times(r)}" if r is not None else "")
        rows.append(f'<tr id="col-{k}"><th scope="row">{_e(c.name) or "(unnamed column)"}</th>'
                    f"<td>{_e(_status_words(c))}</td><td>{_e(how) or '–'}</td></tr>")
    cap = "Changed columns listed without a chart"
    return _table(cap, ("Column", "What changed", "Worst property"), rows, cap, cls="cols")


def _changed(p: _Ctx, max_cards: int | None = None) -> str:
    moved = [(k, c) for k, c in enumerate(p.cols) if c.status in ("drifted", "changed")]
    rest: list[tuple[int, DriftColumn]] = []
    if max_cards is not None and len(moved) > max_cards:
        moved, rest = moved[:max(0, max_cards)], moved[max(0, max_cards):]
    added = [(k, c) for k, c in enumerate(p.cols) if c.status == "added"]
    removed = [c for c in p.cols if c.status == "removed"]
    out = []
    if moved:
        out.append('<p class="intro">Each column that drifted or changed, most changed first. '
                   "Its chart draws both fingerprints on one axis: the first as filled purple "
                   "bars, the second as a teal outline. Charts are rebuilt from the fitted "
                   "models, not from rows.</p>")
        out.append('<div class="grid">')
        for k, c in moved:
            card = _guard(partial(_card, p, k, c), "column")
            if not card.startswith("<article"):
                card = (f'<article class="col dcol" id="col-{k}"><h3>{_e(c.name)}</h3>'
                        f"{card}</article>")
            out.append(card)
        out.append("</div>")
    elif not rest:
        out.append("<p>No column drifted or changed.</p>")
    if rest:
        out.append(f"<h3>{'Other changed' if moved else 'Changed'} columns "
                   f"({fmt.count(len(rest))})</h3>"
                   '<p class="intro">Listed without a chart to keep the page small, most '
                   "changed first.</p>")
        out.append(_guard(partial(_listed, p, rest), "table"))
    if added:
        out.append(f"<h3>Added in the second ({fmt.count(len(added))})</h3>")
        out.append('<div class="grid">')
        for k, c in added:
            card = _guard(partial(_added_card, p, k, c), "column")
            if not card.startswith("<article"):
                card = (f'<article class="col compact dcol" id="col-{k}"><h3>{_e(c.name)}</h3>'
                        f"{card}</article>")
            out.append(card)
        out.append("</div>")
    if removed:
        out.append(f"<h3>Only in the first ({fmt.count(len(removed))})</h3><ul>")
        for c in removed:
            out.append(f"<li>{_e(c.name) or '(unnamed column)'} "
                       f'<span class="num">({_e(_type_of(p.col_a(c.name)))})</span></li>')
        out.append("</ul>")
    return _section("changed", "What changed", "".join(out))


# -- relationships ----------------------------------------------------------------------------


def _pair_li(p: _Ctx, pr: DriftPair, peak: float) -> str:
    s = _f(pr.score) or 0.0
    width = f"{100 * min(max(s / peak, 0.0), 1.0):.1f}".rstrip("0").rstrip(".") + "%"
    what = metric_words(pr.worst_metric) if pr.worst_metric else "joint behaviour"
    more = ""
    n = int(pr.n_drifted) if _f(pr.n_drifted) is not None else 0
    if n > 1:
        more = f" ({fmt.count(n)} properties drifted)"
    return (f'<li><span class="meter"><span style="width:{width}"></span></span>'
            f'<span class="num">{_e(_score(s))}</span><span class="say">{p.link(pr.a)} and '
            f"{p.link(pr.b)}: their {_e(what)} moved{_e(more)}</span></li>")


def _relationships(p: _Ctx) -> str:
    v = p.view
    pairs = [x for x in v.pairs or [] if isinstance(x, DriftPair)]
    if not pairs:
        return _section("relationships", "Relationships",
                        "<p>No relationship between columns moved by more than sampling noise "
                        "explains.</p>")
    peak = max((_f(x.score) or 0.0 for x in pairs), default=0.0) or 1.0
    total = v.n_pairs if _f(v.n_pairs) is not None and v.n_pairs >= len(pairs) else len(pairs)
    out = [f'<p class="intro">{_e(fmt.plural(total, "pair"))} of columns moved together '
           "differently in the second. The number is the drift score: how far the pair's "
           "properties moved beyond their thresholds, added up; the largest first.</p>"]
    if total > len(pairs):
        out.append(f"<p>Showing {fmt.count(len(pairs))} of {fmt.count(total)}.</p>")
    out.append('<ol class="pairs">')
    out += [_pair_li(p, x, peak) for x in pairs[:PAIRS_VISIBLE]]
    out.append("</ol>")
    rest = pairs[PAIRS_VISIBLE:]
    if rest:
        out.append(f'<details class="more"><summary>{fmt.plural(len(rest), "more pair")}'
                   f'</summary><ol class="pairs" start="{PAIRS_VISIBLE + 1}">')
        out += [_pair_li(p, x, peak) for x in rest]
        out.append("</ol></details>")
    return _section("relationships", "Relationships", "".join(out))


# -- schema and policy ------------------------------------------------------------------------


def _policy_value(pv: Privacy, key: str) -> str:
    val = getattr(pv, key, None)
    if key == "tail_clip":
        nums = [x for x in (_f(t) for t in val or []) if x is not None]
        return " and ".join(fmt.share(x) for x in nums) if nums else ""
    if isinstance(val, bool):
        return "yes" if val else "no"
    if val is None:
        return ""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return fmt.number(val) if _f(val) is not None else ""
    return str(val)


def _policy_rows(p: _Ctx) -> list[str]:
    pa, pb = p.a.privacy, p.b.privacy
    rows = []
    for key, label in _POLICY_FIELDS:
        x, y = _policy_value(pa, key), _policy_value(pb, key)
        if key == "policy":
            x = x or p.a.overview.policy or ""
            y = y or p.b.overview.policy or ""
        if x != y:
            rows.append(f'<tr><th scope="row">{label}</th><td>{_e(x) or "not recorded"}</td>'
                        f'<td>{_e(y) or "not recorded"}</td></tr>')
    return rows


def _schema(p: _Ctx) -> str:
    v = p.view
    rows = []
    for c in p.cols:
        what = []
        if c.status == "added":
            what.append(f"added in the second ({_type_of(p.col_b(c.name))})")
        elif c.status == "removed":
            what.append(f"only in the first ({_type_of(p.col_a(c.name))})")
        what += [s for s in c.changes or [] if isinstance(s, str) and _is_change(s)]
        if what:
            rows.append(f'<tr><th scope="row">{p.link(c.name)}</th>'
                        f"<td>{_e(_sentence('; '.join(what)))}</td></tr>")
    policy = _policy_rows(p)
    notes = [n for n in v.notes or [] if isinstance(n, str) and n]
    out = []
    if not rows and not policy:
        out.append("<p>The two fingerprints have the same columns, types and policy.</p>")
    if rows:
        out.append(_table("Changes to the columns", ("Column", "What changed"), rows,
                          "Changes to the columns"))
    if policy:
        out.append("<p>The two fingerprints were made under different policies, so their "
                   "stored summaries are coarsened differently: a small difference can come "
                   "from the policy rather than the data.</p>")
        out.append(_table("The policies that differ", ("Setting", "First", "Second"), policy,
                          "The policies that differ", cls="two"))
    if notes:
        out.append("<h3>Notes of the engine</h3>"
                   '<p class="small">What the comparison itself noted, quoted as written. '
                   "A name such as <code>bivariate.contingency:a|b</code> is one measured "
                   "property: the kind of measurement, then the column or columns.</p><ul>"
                   + "".join(f"<li>{_e(n)}</li>" for n in notes) + "</ul>")
    return _section("schema", "Schema and policy", "".join(out))


# -- steady columns ---------------------------------------------------------------------------


def _summary_value(c: ColumnView | None) -> str:
    if c is None:
        return "–"
    h = _usable_hist(c)
    if h is not None:
        q = _quantile(h, 0.5)
        return f"median {_axis_formatter(h)(q)}" if q is not None else "–"
    lv = _usable_levels(c)
    if lv is not None:
        top = _level_figures(lv).get("Most common")
        return f"most common: {top}" if top else "–"
    return "–"


def _steady(p: _Ctx) -> str:
    steady = p.by_status("steady")
    if not p.cols:
        return _section("steady", "Steady columns", "<p>This comparison lists no columns.</p>")
    if not steady:
        return _section("steady", "Steady columns",
                        "<p>No column is steady: every column drifted, changed, was added or "
                        "was removed.</p>")
    out = []
    if p.view.verdict == "inconclusive":
        out.append('<p class="intro">The comparison was inconclusive: these columns were not '
                   "found to move, which is not the same as having been shown to stay.</p>")
    else:
        out.append('<p class="intro">Columns in which no measured property moved by more than '
                   "sampling noise explains. They have no chart, which keeps a wide comparison "
                   "small.</p>")
    rows = []
    for c in steady:
        name = c.name if isinstance(c.name, str) else str(c.name)
        ca, cb = p.col_a(name), p.col_b(name)
        rows.append(f'<tr><th scope="row">{_e(name) or "(unnamed column)"}</th>'
                    f"<td>{_e(_type_of(ca if ca is not None else cb))}</td>"
                    f"<td>{_e(_summary_value(ca))}</td><td>{_e(_summary_value(cb))}</td>"
                    f'<td class="num">{_e(_missing(ca))}</td>'
                    f'<td class="num">{_e(_missing(cb))}</td></tr>')
    table = _table("Steady columns", ("Column", "Type", "First", "Second", "Empty, first",
                                      "Empty, second"), rows, "Steady columns",
                   cls="cols wide", num_cols=(4, 5))
    out.append(f'<details class="more"><summary>{fmt.plural(len(steady), "steady column")}'
               f"</summary>{table}</details>")
    return _section("steady", "Steady columns", "".join(out))


# -- how to read this page --------------------------------------------------------------------


def _reading(p: _Ctx) -> str:
    out = ['<h3>Reading the page</h3><dl class="defs">']
    out += [f"<dt>{k}</dt><dd>{d}</dd>" for k, d in _DEFS]
    out.append("</dl><h3>What this page cannot show</h3><ul>")
    out += [f"<li>{x}</li>" for x in _CANNOT]
    out.append("</ul><h3>What this page does not describe</h3>")
    items = [_unread_li(u) for u in p.view.unread or []]
    for side, rv in (("In the first: ", p.a), ("In the second: ", p.b)):
        for u in rv.all_unread():
            li = _unread_li(u)
            items.append("<li>" + side + li[4:])
        for name in rv.extra_sections or []:
            items.append(f"<li>{side}a {_e(name)} section, which this page does not cover</li>")
    if items:
        out.append("<ul>" + "".join(items) + "</ul>")
    else:
        out.append("<p>Everything in the two fingerprints and their comparison that the report "
                   "reads is described above.</p>")
    return _section("reading", "How to read this page", "".join(out))


# -- the document -----------------------------------------------------------------------------


def quality_changes(a: ReportView, b: ReportView) -> tuple[list[QualityFinding],
                                                            list[QualityFinding]]:
    """Scored findings of ``b`` that ``a`` does not have (appeared), and of ``a`` that ``b``
    does not have (went away), matched by check and columns."""
    def key(f: QualityFinding) -> tuple[str, tuple[str, ...]]:
        return f.check, tuple(f.columns)

    qa = a.quality.findings if a.quality is not None else []
    qb = b.quality.findings if b.quality is not None else []
    ka = {key(f) for f in qa if f.weight > 0}
    kb = {key(f) for f in qb if f.weight > 0}
    return ([f for f in qb if f.weight > 0 and key(f) not in ka],
            [f for f in qa if f.weight > 0 and key(f) not in kb])


def _q_score(qp: QualityPillar | None) -> str:
    if qp is None:
        return "\u2014"
    if qp.score is None:
        return "n/a"
    return str(int(qp.score))


def _quality(p: _Ctx) -> str:
    qa, qb = p.a.quality, p.b.quality
    out = ['<section id="quality" aria-labelledby="quality-h"><h2 id="quality-h">Data quality'
           "</h2>"]
    if qa is None and qb is None:
        out.append('<p class="intro">Neither fingerprint holds a data quality analysis.</p>'
                   "</section>")
        return "".join(out)
    out.append('<p class="intro">The data quality scores of each source table, from 0 to 100 '
               "(the share of the table the checks did not flag, weighted), side by side, and "
               "the findings that appeared or went away. Each side is described in full on "
               "its own profile report.</p>")
    pa = {x.name: x for x in (qa.pillars if qa is not None else [])}
    pb = {x.name: x for x in (qb.pillars if qb is not None else [])}
    names = list(dict.fromkeys([*pa, *pb]))
    rows = []
    for n in names:
        xa, xb = pa.get(n), pb.get(n)
        title = (xa or xb).title if (xa or xb) is not None else n  # type: ignore[union-attr]
        change = ""
        if xa is not None and xb is not None and xa.score is not None and xb.score is not None:
            d = int(xb.score) - int(xa.score)
            change = "no change" if d == 0 else f"{d:+d}"
        rows.append(f"<tr><th scope=\"row\">{_e(title or n)}</th><td class=\"num\">"
                    f"{_e(_q_score(xa))}</td><td class=\"num\">{_e(_q_score(xb))}</td>"
                    f"<td class=\"num\">{_e(change)}</td></tr>")
    out.append(_table("Data quality scores of the two fingerprints",
                      ["Pillar", _e(p.la.capitalize()), _e(p.lb.capitalize()), "Change"], rows,
                      "Data quality scores", cls="two", num_cols=(1, 2, 3)))
    if qa is None or qb is None:
        out.append('<p class="small">Only one fingerprint holds the analysis: findings are not '
                   "compared.</p></section>")
        return "".join(out)
    came, went = quality_changes(p.a, p.b)
    for label, items in (("Appeared in the second", came), ("Went away", went)):
        out.append(f'<h3>{label} <span class="num">{len(items)}</span></h3>')
        if not items:
            out.append('<p class="small">No finding.</p>')
            continue
        out.append('<ul class="rules">' + "".join(
            f"<li>{_notice(f.text)} <span class=\"with\">({_e(f.pillar)}: "
            f"{_e(f.label or f.check)})</span></li>" for f in items[:20]) + "</ul>")
        if len(items) > 20:
            out.append(f'<p class="small">{fmt.plural(len(items) - 20, "more finding")}.</p>')
    out.append("</section>")
    return "".join(out)


def summary(view: DriftView) -> str:
    """The short terminal summary of a comparison: three to five plain lines."""
    try:
        p = _Ctx(view)
    except Exception:  # noqa: BLE001
        p = _Ctx(DriftView())
    lines = [_heading(p, None), _verdict(p)[1]]
    counts = [(len(p.by_status(s)), s) for s in ("drifted", "changed", "added", "removed",
                                                 "steady")]
    said = [f"{fmt.count(n)} {s}" for n, s in counts if n]
    if said:
        lines.append("Columns: " + ", ".join(said))
    top = [c.name for c in p.by_status("drifted", "changed") if isinstance(c.name, str)]
    if top:
        lines.append("Most changed: " + fmt.join(top, LEDE_NAMES))
    if p.a.quality is not None and p.b.quality is not None:
        came, went = quality_changes(p.a, p.b)
        if came or went:
            lines.append(f"Data quality: {len(came)} finding(s) appeared, {len(went)} went "
                         "away")
    unread = [*(view.unread or []), *p.a.all_unread(), *p.b.all_unread()]
    if unread:
        lines.append(f"Not described: {fmt.plural(len(unread), 'item')} this version of the "
                     "report does not read")
    return "\n".join(lines)


def render_drift(view: DriftView, *, title: str | None = None,
                 notices: Sequence[str] = (), max_cards: int | None = None) -> str:
    """The comparison page as one HTML document. Never raises on a view of the documented
    types (including ``DriftView()``). ``max_cards`` draws charts for at most that many
    changed columns (the most changed) and lists the rest in a table."""
    try:
        p = _Ctx(view)
    except Exception:  # noqa: BLE001 - a malformed view still gives a page
        p = _Ctx(DriftView())
    try:
        heading = _heading(p, title if isinstance(title, str) else None)
    except Exception:  # noqa: BLE001
        heading = "Two fingerprints compared"
    page_title = f"{heading}: comparison report" if not title else heading

    counts = {"changed": len(p.by_status("drifted", "changed")),
              "steady": len(p.by_status("steady"))}
    rail = ['<nav class="rail" aria-label="Sections"><p class="brand">Ectype <span>comparison '
            "report</span></p><ol>"]
    for sid, label in SECTIONS:
        count = f" <span>{fmt.count(counts[sid])}</span>" if sid in counts else ""
        rail.append(f'<li><a href="#{sid}">{label}{count}</a></li>')
    rail.append("</ol></nav>")

    builders: list[Callable[[], str]] = [
        lambda: _overview(p, heading, notices),
        lambda: _changed(p, max_cards if isinstance(max_cards, int) else None),
        lambda: _quality(p),
        lambda: _relationships(p),
        lambda: _schema(p),
        lambda: _steady(p),
        lambda: _reading(p),
    ]
    sections = []
    for (sid, label), build in zip(SECTIONS, builders, strict=True):
        html_ = _guard(build, "overview" if sid == "overview" else "section")
        if not html_.startswith("<section"):
            head = (f'<h1 id="{sid}-h">{_e(heading)}</h1>' if sid == "overview"
                    else f'<h2 id="{sid}-h">{label}</h2>')
            html_ = f'<section id="{sid}" aria-labelledby="{sid}-h">{head}{html_}</section>'
        sections.append(html_)

    return "".join([
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        '<meta name="generator" content="Ectype profile report">'
        f"<title>{_e(page_title)}</title><style>{CSS}</style></head><body>"
        '<a class="skip" href="#main">Skip to the report</a><div class="shell">',
        "".join(rail),
        '<main id="main">',
        "".join(sections),
        f"<footer><p>{FOOTER}</p></footer></main></div><script>{SCRIPT}</script></body></html>",
    ])


__all__ = ["METRIC_WORDS", "SECTIONS", "metric_words", "render_drift", "summary"]
