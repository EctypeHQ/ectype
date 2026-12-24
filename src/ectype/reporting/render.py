"""The profile report page: one self-contained HTML document from a :class:`ReportView`.

ADR-0016. Imports only the standard library and ``ectype.reporting.{view, fmt, charts,
findings, style}``. Rules this module keeps:

* Every string of the view is untrusted and goes through :func:`_e` (``html.escape`` after
  dropping characters HTML cannot carry). Ids and links are built from integers and fixed
  words only (``col-12``, ``columns``).
* Every optional field may be ``None`` and every list may be empty; each section and each
  column card is drawn inside its own guard, so a surprise in one cannot take the page down.
* Unknown vocabulary (a role, kind, measure or mode this module has no words for) is printed
  as stored, inside a neutral sentence.
* Strings are built with lists and ``"".join``; no regular expression runs per column, so a
  table of thousands of columns renders in well under a second in ``list`` detail.
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Callable, Sequence
from datetime import datetime
from functools import partial

from ectype.reporting import charts, findings, fmt
from ectype.reporting.findings import Alert
from ectype.reporting.style import CSS, SCRIPT
from ectype.reporting.view import (
    HANDLINGS,
    ColumnGroup,
    ColumnView,
    Computed,
    Constraint,
    Fact,
    Histogram,
    Levels,
    Ordering,
    Pair,
    Quality,
    QualityCheck,
    QualityFinding,
    QualityPillar,
    ReportView,
    SumRule,
    Unread,
)

#: levels of detail for the columns section, most detailed first
DETAILS = ("full", "compact", "list")

#: section ids in page order, with their rail labels
SECTIONS = (
    ("overview", "Overview"),
    ("quality", "Data quality"),
    ("columns", "Columns"),
    ("relationships", "Relationships"),
    ("structure", "Structure"),
    ("privacy", "Privacy"),
    ("alerts", "Alerts"),
    ("reading", "How to read this page"),
)

#: pairs listed before the rest are folded into a ``<details>``
CARD_ALERTS = 2          # alert lines on one column card
MANY_VALUES = 50         # a category of this many values is tagged in a pair
#: alert kinds a card does not repeat: the card says the same in its own words
CARD_SILENT = frozenset({"constant", "left_out", "key", "personal"})
GROUP_VISIBLE = 8        # columns of a group named before the rest is folded
PAIRS_VISIBLE = 12
#: formulas longer than this are folded into a ``<details>``
FORMULA_FOLD = 160
#: pooled columns listed in the privacy table
POOLED_ROWS = 30

LIMITS_SENTENCE = (
    "These measures limit what the fingerprint stores about any one row. They are not a formal "
    "privacy guarantee: a table with few rows or many columns can still describe an unusual "
    "record closely."
)
FOOTER = "Made by Ectype from a fingerprint. No row of the source table was read to make this page."

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

# control characters and lone surrogates: dropped from every string before escaping
_CLEAN: dict[int, None] = {
    **{c: None for c in range(0x20) if c not in (0x09, 0x0A, 0x0D)},
    0x7F: None,
    **{c: None for c in range(0xD800, 0xE000)},
    0xFFFE: None,
    0xFFFF: None,
}

_OFF = frozenset(("identifier", "constant", "excluded", "unknown"))


def _e(s: object) -> str:
    """Untrusted text, escaped for HTML content and attribute values."""
    if s is None:
        return ""
    t = s if isinstance(s, str) else str(s)
    return html.escape(t.translate(_CLEAN), quote=True)


_TICKED = re.compile(r"`([^`<>]{1,120})`")


def _notice(s: object) -> str:
    """A notice sentence, escaped, with backtick-quoted spans drawn as code (the same
    sentences are printed in the terminal, where the backticks stay)."""
    return _TICKED.sub(lambda m: "<code>" + m.group(1) + "</code>", _e(s))


def _f(x: object) -> float | None:
    """``x`` as a finite float, or ``None``."""
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) else None


def _share01(x: object) -> float:
    v = _f(x)
    return 0.0 if v is None else min(max(v, 0.0), 1.0)


def _pct_width(x: object) -> str:
    return f"{100 * _share01(x):.1f}".rstrip("0").rstrip(".") + "%"


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _full_sentence(text: str) -> str:
    """The engine's own note as a sentence: first letter capital, one full stop."""
    s = " ".join(str(text).split())
    if not s:
        return ""
    s = s[0].upper() + s[1:]
    return s if s[-1] in ".!?" else s + "."


def _known(label: str, raw: str | None) -> bool:
    """Whether a ``fmt`` label function had words for ``raw`` (it returns unknowns as-is)."""
    return bool(raw) and label != raw


def _ordinal(p: float) -> str:
    """A percentile number with its suffix: 1st, 2nd, 3rd, 0.5th, 99.5th."""
    text = fmt.number(p)
    if p.is_integer():
        n = int(p)
        if n % 100 not in (11, 12, 13) and n % 10 in (1, 2, 3):
            return text + ("st", "nd", "rd")[n % 10 - 1]
    return text + "th"


def _fitted(created: str) -> str:
    try:
        d = datetime.fromisoformat(created.strip().replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return created
    return f"{d.day} {_MONTHS[d.month - 1]} {d.year}"


def _fact_value(f: Fact) -> str:
    """A :class:`Fact`'s value as plain text (not escaped)."""
    if f.text:
        return f.text
    v = _f(f.number)
    if v is None:
        return ""
    unit = f.unit or ""
    if unit == "share":
        return fmt.share(v)
    if unit.startswith("date:"):
        return fmt.date(v, unit[5:])
    if unit.startswith("duration:"):
        return fmt.duration(v, unit[9:])
    if unit in ("rows", "columns", "keys", "entries", "values"):
        return f"{fmt.count(v)} {unit}"
    return f"{fmt.number(v)} {unit}" if unit else fmt.number(v)


def _quantile(h: Histogram, p: float) -> float | None:
    for q in h.quantiles or []:
        try:
            qp, qv = _f(q[0]), _f(q[1])
        except (IndexError, TypeError, KeyError):
            continue
        if qp is not None and qv is not None and abs(qp - p) < 1e-6:
            return qv
    return None


def _axis_formatter(h: Histogram) -> Callable[[float | None], str]:
    vals = [v for v in (_f(x) for x in [*(h.edges or []), h.low, h.high]) if v is not None]
    for q in h.quantiles or []:
        try:
            v = _f(q[1])
        except (IndexError, TypeError, KeyError):
            v = None
        if v is not None:
            vals.append(v)
    span = (max(vals) - min(vals)) if vals else None
    axis, unit = h.axis or "number", h.unit or ""
    return lambda v: fmt.axis_value(v, axis, unit, span=span)


# -- the page context ------------------------------------------------------------------------


class _Page:
    """What every part of the page needs: the view, the alerts, column anchors, chart ids."""

    def __init__(self, view: ReportView, alerts: list[Alert], detail: str) -> None:
        self.view = view
        self.alerts = alerts
        self.detail = detail
        cols = list(view.columns)
        idx = [c.index for c in cols]
        good = all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in idx)
        if not good or len(set(idx)) != len(idx):
            idx = list(range(len(cols)))
        self.anchors: list[str] = [f"col-{int(i)}" for i in idx]
        self.positions: list[int] = [int(i) for i in idx]
        self.by_name: dict[str, int] = {}
        for k, c in enumerate(cols):
            if isinstance(c.name, str):
                self.by_name.setdefault(c.name, k)
        self.named: dict[str, list[Alert]] = {}
        self.act: set[str] = set()
        for a in alerts:
            for n in a.columns or []:
                if not isinstance(n, str):
                    continue
                lst = self.named.setdefault(n, [])
                if not lst or lst[-1] is not a:
                    lst.append(a)
                if a.severity == "act":
                    self.act.add(n)
        self._uid = 0

    def uid(self, prefix: str = "ch") -> str:
        self._uid += 1
        return f"{prefix}{self._uid}"

    def href(self, name: str) -> str | None:
        k = self.by_name.get(name) if isinstance(name, str) else None
        return None if k is None else "#" + self.anchors[k]

    def link(self, name: object) -> str:
        """A column name, linked to its card (or list row) when the page has one."""
        text = _e(name) if name not in (None, "") else "(unnamed column)"
        h = self.href(name) if isinstance(name, str) else None
        return f'<a href="{h}">{text}</a>' if h else text

    def links(self, names: Sequence[str], limit: int = 3) -> str:
        return fmt.join([self.link(n) for n in names or []], limit)

    def column(self, name: object) -> ColumnView | None:
        k = self.by_name.get(name) if isinstance(name, str) else None
        return None if k is None else self.view.columns[k]

    def message(self, a: Alert, limit: int = 3, linked: bool = True) -> str:
        """An alert's message as HTML, with the column names put in place of ``{cols}``."""
        msg = _e(a.message)
        if a.columns:
            names = (self.links(a.columns, limit) if linked
                     else fmt.join([_e(n) for n in a.columns], limit))
            msg = msg.replace(findings.PLACEHOLDER, names, 1)
        return msg

    def advice(self, a: Alert, limit: int = 3) -> str:
        text = _e(a.advice or "")
        if a.columns and findings.PLACEHOLDER in text:
            text = text.replace(findings.PLACEHOLDER, self.links(a.columns, limit), 1)
        return text


def _guard(build: Callable[[], str], what: str) -> str:
    """Run one part of the page; a failure becomes a sentence instead of a broken page."""
    try:
        return build()
    except Exception as exc:  # noqa: BLE001 - the page must render whatever the view holds
        return (f'<p class="notice serious">This {what} could not be drawn: '
                f"{_e(fmt.truncate(f'{type(exc).__name__}: {exc}', 300))}</p>")


def _level(a: Alert) -> str:
    if a.severity == "act":
        return '<span class="lvl serious">Act</span>'
    return '<span class="lvl">Note</span>'


def _section(sid: str, title: str, body: str) -> str:
    return (f'<section id="{sid}" aria-labelledby="{sid}-h"><h2 id="{sid}-h">{title}</h2>'
            f"{body}</section>")


def _table(caption: str, head: Sequence[str], rows: list[str], label: str,
           cls: str = "", num_cols: Sequence[int] = (), hide_caption: bool = True) -> str:
    """A table inside a keyboard-scrollable wrapper. ``rows`` are complete ``<tr>`` strings;
    ``caption`` and ``head`` are fixed words (not escaped here)."""
    num = ' class="num"'
    ths = "".join(f'<th scope="col"{num if i in num_cols else ""}>{h}</th>'
                  for i, h in enumerate(head))
    vh = ' class="vh"' if hide_caption else ""
    cap = f"<caption{vh}>{caption}</caption>"
    klass = f' class="{cls}"' if cls else ""
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="{label}">'
            f"<table{klass}>{cap}<thead><tr>{ths}</tr></thead><tbody>{''.join(rows)}</tbody>"
            f"</table></div>")


def _formula(text: str, cls: str = "") -> str:
    """A formula in ``<code>``; a long one folded into ``<details>``."""
    t = text or ""
    if len(t) > FORMULA_FOLD:
        return (f'<details class="more{" " + cls if cls else ""}"><summary><code>'
                f"{_e(fmt.truncate(t, 120))}</code></summary><code>{_e(t)}</code></details>")
    return f"<code>{_e(t)}</code>"


# -- data quality (ADR-0027) ------------------------------------------------------------------

#: findings listed per pillar before the rest are folded
QUALITY_VISIBLE = 8
#: quality lines on one column card
CARD_QUALITY = 2
#: checks a column card does not repeat (the card shows the empty share already)
CARD_QUALITY_SILENT = frozenset({"missing_cells"})

_QUALITY_INTRO = (
    "Six pillars, each a set of named checks the engine ran on every row of the table when it "
    "fitted the fingerprint. A pillar's score, from 0 to 100, is the share of the table its "
    "checks did not flag, weighted by how serious each check is; 100 means no check flagged "
    "anything. The scores measure what the checks flag. They are not a certification, and "
    "no analysis of a table alone can tell whether a value is true.")

_QUALITY_RULE = (
    "Each count comes from the fingerprint, which holds counts and shares only: no row, no "
    "example value, and a count below the policy's minimum written as \u201cfewer than N\u201d "
    "(it enters a score as N/2). The local command <code>ectype quality DATA --fingerprint "
    "FP.dfp --details OUT.html</code> shows examples of each finding to whoever holds the data.")


def _qtext(p: _Page, text: str, linked: bool = True) -> str:
    """An engine sentence: escaped, with backticked column names linked to their cards."""
    def sub(m: re.Match[str]) -> str:
        inner = m.group(1)
        name = html.unescape(inner)
        if linked and p.href(name):
            return f'<a href="{p.href(name)}">{inner}</a>'
        return f"<code>{inner}</code>"

    return _TICKED.sub(sub, _e(text))


def _pillar_id(name: str) -> str:
    safe = "".join(ch for ch in str(name) if ch.isalnum() or ch == "_")[:40]
    return f"q-{safe or 'pillar'}"


def _qnum(x: float | None) -> str:
    if x is None:
        return "?"
    if x == 0:
        return "0"
    return f"{x:.4g}"


def _made_of(qp: QualityPillar) -> str:
    """The score's formula with this pillar's numbers, so it can be recomputed."""
    r, c, e = _f(qp.R), _f(qp.C), _f(qp.E)
    k = qp.K
    keep = None if None in (r, c, e) else (1 - r) * (1 - c) * (1 - e)  # type: ignore[operator]
    eq = (f"score = \u230a100 \u00d7 (1 \u2212 R)(1 \u2212 C)(1 \u2212 E)\u230b = "
          f"\u230a100 \u00d7 (1 \u2212 {_qnum(r)})(1 \u2212 {_qnum(c)})(1 \u2212 {_qnum(e)})"
          f"\u230b")
    if keep is not None:
        eq += f" = \u230a{100 * keep:.2f}\u230b"
    if qp.score is not None:
        eq += f" = {qp.score}"
        if keep is not None and qp.score < math.floor(100 * keep + 1e-9):
            eq += " (99 at most when anything is flagged)"
    return (f'<details class="qmade"><summary>What it is made of</summary>'
            f"<p><code>{_e(eq)}</code></p><ul>"
            f"<li><b>R</b> = {_e(_qnum(r))}: rows flagged, 1 \u2212 \u220f(1 \u2212 w\u00b7s) "
            "over the findings about rows.</li>"
            f"<li><b>C</b> = {_e(_qnum(c))}: cells flagged, the mean over the "
            f"{_e(fmt.count(k) if k is not None else '?')} columns this pillar examined of each "
            "column\u2019s 1 \u2212 \u220f(1 \u2212 w\u00b7s).</li>"
            f"<li><b>E</b> = {_e(_qnum(e))}: entities flagged, as R.</li></ul>"
            "<p>s is a finding\u2019s share, w its check\u2019s weight (1 for a value that "
            "cannot be valid or a row that breaks a rule, 0.5 for one that is suspicious or "
            "inconsistent and may be valid, 0 for what is stated and not scored).</p>"
            "</details>")


def _scorecard(p: _Page, q: Quality) -> str:
    out = ['<ol class="qcard" aria-label="Scores by pillar">']
    for qp in q.pillars:
        pid = _pillar_id(qp.name)
        title = _e(qp.title or qp.name)
        low = qp.name == q.lowest and qp.score is not None and qp.score < 100
        if qp.score is None:
            word = "not applicable" if qp.status == "not_applicable" else "not measured"
            out.append(
                f'<li class="qp na"><p class="qhead"><a href="#{pid}" class="qt">{title}</a>'
                f'<span class="qs">n/a</span></p><span class="qbar"></span>'
                f'<p class="qq">{_e(qp.question)}</p><p class="qn">{_e(word.capitalize())}: '
                f"{_e(qp.reason)}</p></li>")
            continue
        score = max(0, min(100, int(qp.score)))
        n = qp.n_findings
        what = (fmt.plural(n, "finding") if n else "nothing flagged")
        tag = ' <span class="tag plain">lowest</span>' if low else ""
        out.append(
            f'<li class="qp"><p class="qhead"><a href="#{pid}" class="qt">{title}</a>'
            f'<span class="qs">{score}</span></p>'
            f'<span class="qbar" role="img" aria-label="{score} of 100">'
            f'<span style="width:{score}%"></span></span>'
            f'<p class="qq">{_e(qp.question)}</p><p class="qn">{_e(what)}{tag}</p>'
            f"{_made_of(qp)}</li>")
    out.append("</ol>")
    return "".join(out)


def _finding_li(p: _Page, f: QualityFinding) -> str:
    share = _f(f.share)
    meter = (f'<span class="meter" aria-hidden="true"><span style="width:'
             f'{_pct_width(min(1.0, share))}"></span></span>' if share is not None
             else '<span class="meter few" aria-hidden="true"></span>')
    seen = " \u00b7 measured on the rows the fit learned from" if f.rows == "fit" else ""
    meta = (f"{_e(f.label or f.check)} \u00b7 weight {_e(fmt.number(f.weight))} \u00b7 "
            f"{_e(fmt.number(f.points, 2))} points{seen}" if f.weight > 0 else
            f"{_e(f.label or f.check)} \u00b7 stated, not scored")
    return (f'<li>{meter}<span><span class="qtext">{_qtext(p, f.text)}</span>'
            f'<span class="qmeta">{meta}</span></span></li>')


def _quality(p: _Page) -> str:
    q = p.view.quality
    head = '<section id="quality" aria-labelledby="quality-h"><h2 id="quality-h">Data quality</h2>'
    if q is None:
        return (head + '<p class="intro">This fingerprint holds no data quality analysis: it '
                "is stored only under the <code>research</code> policy (under "
                "<code>standard</code> and <code>strict</code> it stays with the data: "
                "<code>ectype quality DATA</code>), and not when fitted with "
                "<code>quality=\"off\"</code> or by an engine that did not make one.</p>"
                "</section>")
    if q.error:
        return (head + f'<p class="notice serious">The analysis could not be completed when the '
                f"fingerprint was fitted: {_e(q.error)}</p></section>")
    out = [head, f'<p class="intro">{_e(_QUALITY_INTRO)}</p>']
    out.append(_scorecard(p, q))
    rows = q.rows
    fit = q.rows_fit
    seen = ""
    if rows is not None and fit is not None and fit < rows:
        seen = (f" The relations between columns (consistency) were measured on the "
                f"{fmt.count(fit)} rows the fit learned from, a sample of the {fmt.count(rows)}.")
    out.append(f'<p class="small intro">{_QUALITY_RULE}{_e(seen)}</p>')
    by_pillar: dict[str, list[QualityFinding]] = {}
    for f in q.findings:
        by_pillar.setdefault(f.pillar, []).append(f)
    checks: dict[str, list[QualityCheck]] = {}
    for c in q.checks:
        checks.setdefault(c.pillar, []).append(c)
    for qp in q.pillars:
        pid = _pillar_id(qp.name)
        score = ("not applicable" if qp.status == "not_applicable" else "not measured"
                 ) if qp.score is None else f"{int(qp.score)}"
        out.append(f'<h3 id="{pid}" class="qh">{_e(qp.title or qp.name)} '
                   f'<span class="num">{_e(score)}</span></h3>')
        if qp.score is None:
            out.append(f'<p class="small">{_e(qp.reason)}</p>')
            # (a stated finding, such as a tendency, can exist where nothing is scored)
            stated_only = by_pillar.get(qp.name, [])
            if stated_only:
                out.append(f'<details class="more"><summary>Stated, not scored '
                           f'({len(stated_only)})</summary><ol class="qf">'
                           + "".join(_finding_li(p, f) for f in stated_only) + "</ol></details>")
            continue
        fs = by_pillar.get(qp.name, [])
        scored = [f for f in fs if f.weight > 0]
        stated = [f for f in fs if f.weight <= 0]
        if scored:
            out.append('<ol class="qf">')
            out.extend(_finding_li(p, f) for f in scored[:QUALITY_VISIBLE])
            out.append("</ol>")
            if len(scored) > QUALITY_VISIBLE:
                rest = scored[QUALITY_VISIBLE:]
                out.append(f'<details class="more"><summary>{fmt.plural(len(rest), "more finding")}'
                           '</summary><ol class="qf">' + "".join(_finding_li(p, f) for f in rest)
                           + "</ol></details>")
        else:
            out.append('<p class="small">No check of this pillar flagged anything.</p>')
        if stated:
            out.append(f'<details class="more"><summary>Stated, not scored ({len(stated)})'
                       '</summary><ol class="qf">' + "".join(_finding_li(p, f) for f in stated)
                       + "</ol></details>")
        cs = checks.get(qp.name, [])
        if cs:
            items = []
            for c in cs:
                status = ("ran" if c.status == "ran" else
                          "not applicable" if c.status == "not_applicable" else "did not run")
                why = f": {_e(c.reason)}" if c.reason and c.status != "ran" else ""
                items.append(f"<li><b>{_e(c.label or c.check)}</b> ({_e(status)}{why}). "
                             f'<span class="with">{_e(c.about)}</span></li>')
            out.append(f'<details class="more"><summary>The {len(cs)} checks of '
                       f"{_e((qp.title or qp.name).lower())}</summary><ul class=\"rules\">"
                       + "".join(items) + "</ul></details>")
    if q.not_listed:
        out.append(f'<p class="small">{fmt.plural(q.not_listed, "finding")} that flag the least '
                   "are not listed; the scores are computed from the listed ones.</p>")
    if q.cannot:
        out.append(f'<p class="small">{_e(q.cannot)}</p>')
    out.append("</section>")
    return "".join(out)


def _card_quality(p: _Page, name: str, compact: bool) -> str:
    q = p.view.quality
    if q is None or compact:
        return ""
    mine = [f for f in q.findings if f.weight > 0 and name in f.columns
            and f.check not in CARD_QUALITY_SILENT]
    if not mine:
        return ""
    mine.sort(key=lambda f: -f.points)
    out = []
    for f in mine[:CARD_QUALITY]:
        out.append(f'<p class="flagline qline"><a class="lvl" href="#{_pillar_id(f.pillar)}">'
                   f"{_e((f.pillar or 'quality').capitalize())}</a> "
                   f"{_qtext(p, f.text, linked=False)}</p>")
    if len(mine) > CARD_QUALITY:
        out.append(f'<p class="small"><a href="#quality">{fmt.plural(len(mine) - CARD_QUALITY, "more quality finding")}</a>'
                   " about this column.</p>")
    return "".join(out)


# -- overview ---------------------------------------------------------------------------------


def _overview(p: _Page, heading: str, notices: Sequence[str]) -> str:
    v = p.view
    o = v.overview
    out = [f'<section id="overview" aria-labelledby="overview-h"><h1 id="overview-h">'
           f"{_e(heading)}</h1>"]
    if o.description:
        out.append(f'<p class="desc">{_e(o.description)}</p>')
    try:
        lede = " ".join(findings.overview(v))
    except Exception:  # noqa: BLE001
        lede = ""
    if lede:
        out.append(f'<p class="lede">{_e(lede)}</p>')
    out.append('<p class="small intro">This page is drawn from the fingerprint of the table: a '
               "statistical summary fitted by Ectype (the engine) that holds no rows. "
               '<a href="#reading">How to read this page</a> explains the words and the '
               "marks.</p>")
    for n in notices or ():
        out.append(f'<p class="notice">{_notice(n)}</p>')
    if o.lineage:
        steps = fmt.join([str(x) for x in o.lineage], 4)
        out.append(f'<p class="notice">This fingerprint was not fitted to a table as it '
                   f"stands: it was made from another fingerprint ({_e(steps)}). The page "
                   "describes the result.</p>")
    if o.older_format:
        x = o.format_version or "an older version"
        y = o.reader_format or "a newer one"
        out.append(f'<p class="notice">Written by format {_e(x)}, read by format {_e(y)}: '
                   "sections added since are empty.</p>")
    if o.newer_format:
        x = o.format_version or "not recorded"
        y = o.reader_format or "not recorded"
        out.append(f'<p class="notice serious">Written by a newer format ({_e(x)}) than this '
                   f"engine reads ({_e(y)}): fields it does not know were ignored and are "
                   'listed at the end, under <a href="#reading">How to read this page</a>.</p>')

    facts: list[tuple[str, str, str]] = []
    if o.rows is not None and _f(o.rows) is not None:
        facts.append(("Rows", fmt.count(o.rows), ""))
    n_cols = o.columns if o.columns is not None else (len(v.columns) or None)
    if n_cols is not None and _f(n_cols) is not None:
        facts.append(("Columns", fmt.count(n_cols), ""))
    policy = o.policy or v.privacy.policy
    if policy or v.privacy.sensitive:
        text = policy or "not recorded"
        if v.privacy.sensitive:
            text += ", sensitive"
        facts.append(("Policy", text, ""))
    if o.format_version:
        facts.append(("Format", o.format_version, ""))
    if o.engine_version:
        facts.append(("Engine", o.engine_version, ""))
    if o.created:
        facts.append(("Fitted", _fitted(o.created), ""))
    if o.content_id:
        facts.append(("Fingerprint", o.content_id, "mono"))
    if facts:
        out.append('<dl class="facts">')
        for label, value, cls in facts:
            c = f' class="{cls}"' if cls else ""
            out.append(f"<div><dt>{label}</dt><dd{c}>{_e(value)}</dd></div>")
        out.append("</dl>")

    q = v.quality
    if q is not None and not q.error and q.pillars:
        scored = [x for x in q.pillars if x.score is not None]
        if scored:
            low = min(scored, key=lambda x: x.score or 0)
            out.append(f'<p class="small qlink">Data quality: six pillar scores from 0 to 100, the '
                       f"lowest {_e(low.title or low.name)} at {int(low.score or 0)}. "
                       '<a href="#quality">See the scores and what they are made of</a>.</p>')
    if v.columns:
        out.append(_guard(lambda: _strip(p), "column strip"))

    top = findings.headline(p.alerts)
    only_acts = bool(top) and all(a.severity == "act" for a in top)
    out.append(f'<h2 class="minor">{"Worth acting on" if only_acts else "Worth knowing first"}'
               "</h2>")
    if top:
        out.append('<ul class="act">')
        for a in top:
            cls = ' class="serious"' if a.severity == "act" else ""
            adv = p.advice(a)
            adv_html = f' <span class="advice">{adv}</span>' if adv else ""
            out.append(f"<li{cls}>{_level(a)} {p.message(a)}{adv_html}</li>")
        out.append("</ul>")
        if len(p.alerts) > len(top):
            out.append(f'<p><a href="#alerts">All {fmt.count(len(p.alerts))} alerts</a></p>')
    else:
        out.append("<p>Nothing stands out.</p>")
    out.append("</section>")
    return "".join(out)


def _strip(p: _Page) -> str:
    cells = []
    for k, c in enumerate(p.view.columns):
        m = _f(c.missing)
        present = None if m is None else 1 - min(max(m, 0.0), 1.0)
        off = c.handling in _OFF or c.handling not in HANDLINGS
        cells.append(charts.StripCell(
            name=c.name if isinstance(c.name, str) else str(c.name), present=present,
            state="off" if off else "on", href="#" + p.anchors[k],
            flagged=c.name in p.act))
    svg = charts.strip(cells, uid="strip", title="Every column, in table order")
    return ('<figure class="stripfig"><figcaption>Every column, in table order. The filled '
            "height is the share of rows that hold a value; grey columns are not modeled; a dot "
            "marks a column with an alert worth acting on. Select one to jump to it."
            f"</figcaption>{svg}</figure>")


# -- columns ----------------------------------------------------------------------------------


def _type_text(c: ColumnView) -> str:
    if not c.logical_type:
        return "type not recorded"
    return fmt.type_label(c.logical_type, c.is_date)


def _how_text(c: ColumnView) -> str:
    if c.handling == "modeled":
        if not c.model_kind:
            return "modeled"
        return fmt.model_label(c.model_kind, c.slab_kind)
    if not c.handling:
        return "not recorded"
    return fmt.handling_label(c.handling)


def _offset_words(c: ColumnView, name: str) -> str:
    sign = c.gap_sign
    if sign == 1:
        return f"{name} plus a modeled gap"
    if sign == -1:
        return f"{name} minus a modeled gap"
    return f"{name} and a modeled gap"


def _nochart_html(p: _Page, c: ColumnView) -> str:
    """The sentence a card shows in place of a chart (HTML)."""
    h = c.handling
    first = c.inputs[0] if c.inputs else None
    if h == "constant":
        if c.constant is None:
            return "Always the same value; the value is not recorded."
        return f"Always <b>{_e(c.constant)}</b>."
    if h == "excluded":
        return "Left out of the model: the fingerprint holds no values of this column."
    if h == "identifier":
        return "A unique key. Its values are regenerated; none is stored."
    if h == "computed":
        if c.formula:
            return "Computed: " + _formula(c.formula)
        if c.inputs:
            return f"Computed from {p.links(c.inputs, 4)}."
        return "Computed from other columns."
    if h == "offset":
        base = p.link(first) if first else "another column"
        return f"Computed as {_offset_words(c, base)}."
    if h == "share":
        total = p.link(first) if first else "a total"
        return f"A modeled share of {total}."
    if h == "total":
        if c.inputs:
            return f"The sum of its parts: {p.links(c.inputs, 4)}."
        if c.formula:
            return "The sum of its parts: " + _formula(c.formula)
        return "The sum of its parts."
    if h == "reference":
        return ("A repeating key: how many rows share a key is modeled, and key values are "
                "issued fresh.")
    if h == "pseudonym":
        return "Values replaced by stand-in tokens; the fingerprint holds no chart of them."
    if h == "modeled":
        return "The fingerprint holds no distribution this page can draw for this column."
    if h in HANDLINGS or not h:
        return "This version of the report does not know how this column is produced."
    return ("This version of the report does not know how this column is produced (the "
            f"fingerprint calls it {_e(h)}).")


def _nochart_text(c: ColumnView) -> str:
    """The same sentence as plain text, for the list detail (not escaped)."""
    h = c.handling
    first = c.inputs[0] if c.inputs else ""
    if h == "constant":
        return f"Always {c.constant}." if c.constant is not None else "Always the same value."
    if h == "excluded":
        return "Left out of the model."
    if h == "identifier":
        return "A unique key, regenerated; none of its values is stored."
    if h == "computed":
        if c.formula:
            return f"Computed: {c.formula}"
        return f"Computed from {fmt.join(c.inputs, 4)}." if c.inputs else "Computed."
    if h == "offset":
        return f"Computed as {_offset_words(c, first or 'another column')}."
    if h == "share":
        return f"A modeled share of {first or 'a total'}."
    if h == "total":
        return f"The sum of {fmt.join(c.inputs, 4)}." if c.inputs else "The sum of its parts."
    if h == "reference":
        return "A repeating key; key values are issued fresh."
    if h == "pseudonym":
        return "Values replaced by stand-in tokens."
    if h == "modeled":
        return "No distribution to show."
    if h in HANDLINGS or not h:
        return "Not described by this version of the report."
    return f"Not described by this version of the report ({h})."


def _chart_of(p: _Page, c: ColumnView) -> str:
    what = c.chart_of
    if not what:
        return ""
    first = c.inputs[0] if c.inputs else None
    if what == "gap":
        if first:
            return f'<p class="small">The chart shows the gap after {p.link(first)}.</p>'
        return '<p class="small">The chart shows the modeled gap, not the column itself.</p>'
    if what == "share":
        if first:
            return f'<p class="small">The chart shows this column\'s share of {p.link(first)}.</p>'
        return '<p class="small">The chart shows this column\'s share of its total.</p>'
    if what == "group sizes":
        return '<p class="small">The chart shows rows per key.</p>'
    return f'<p class="small">The chart shows what the fingerprint calls {_e(what)}.</p>'


def _hist_items(h: Histogram) -> list[tuple[str, str]]:
    f = _axis_formatter(h)
    items: list[tuple[str, str]] = []
    q25, q50, q75 = _quantile(h, 0.25), _quantile(h, 0.5), _quantile(h, 0.75)
    if q50 is not None:
        items.append(("Median", f(q50)))
    if q25 is not None and q75 is not None:
        items.append(("Middle half", f"{f(q25)} to {f(q75)}"))
    q05, q95 = _quantile(h, 0.05), _quantile(h, 0.95)
    if q05 is not None and q95 is not None:
        items.append(("Middle 90%", f"{f(q05)} to {f(q95)}"))
    atoms = [(v, s) for v, s in ((_f(a.value), _f(a.share)) for a in h.atoms or [])
             if v is not None and s is not None and s > 0]
    if atoms:
        v, s = max(atoms, key=lambda t: t[1])
        items.append((f"Exactly {f(v)}", fmt.share(s)))
    steps = [s for s in (_f(x) for x in h.heap_steps or []) if s is not None and s > 0]
    if steps:
        if h.axis in ("date", "duration"):
            words = [fmt.duration(s, h.unit or "") for s in steps[:3]]
        elif h.axis == "share":
            words = [fmt.share(s) for s in steps[:3]]
        else:
            words = [fmt.number(s) for s in steps[:3]]
        items.append(("Heaps", "on multiples of " + fmt.join(words, 3)))
    return items


def _level_items(lv: Levels) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    if lv.n_levels is not None and _f(lv.n_levels) is not None:
        items.append(("Values", fmt.count(lv.n_levels)))
    plain = [b for b in lv.bars or [] if b.kind == "level" and _f(b.share) is not None]
    if plain:
        top = max(plain, key=lambda b: _f(b.share) or 0.0)
        items.append(("Most common", f"{fmt.truncate(top.label, 40)} ({fmt.share(top.share)})"))
    pooled_share = _f(lv.pooled_share)
    if pooled_share is None:
        pooled_share = sum(_f(b.share) or 0.0 for b in lv.bars or [] if b.kind == "pooled") or None
    if lv.n_pooled or pooled_share:
        what = fmt.plural(lv.n_pooled, "rare value") if lv.n_pooled else "rare values"
        if pooled_share:
            what += f" ({fmt.share(pooled_share)} of rows)"
        items.append(("Pooled", what))
    return items


def _dl(items: list[tuple[str, str]]) -> str:
    if not items:
        return ""
    return ('<dl class="stats">'
            + "".join(f"<div><dt>{_e(k)}</dt><dd>{_e(v)}</dd></div>" for k, v in items)
            + "</dl>")


def _card(p: _Page, k: int, c: ColumnView, compact: bool) -> str:
    name = c.name if isinstance(c.name, str) else str(c.name)
    anchor = p.anchors[k]
    flag = "1" if name in p.named else "0"
    out = [f'<article class="col{" compact" if compact else ""}" id="{anchor}" '
           f'data-name="{_e(name.lower())}" data-flag="{flag}"><header><h3>'
           f'{_e(name) or "(unnamed column)"}</h3><p class="kind"><span>{_e(_type_text(c))}</span>'
           f"<span>{_e(_how_text(c))}</span></p></header>"]
    m = _f(c.missing)
    if m is not None:
        if m > 0:
            out.append(f'<p class="missline has"><span class="miss"><span style="width:'
                       f'{_pct_width(m)}"></span></span>{_e(fmt.share(m))} empty</p>')
        else:
            out.append('<p class="missline">No empty cells</p>')

    title = name if len(name) <= 120 else fmt.truncate(name, 120)
    if c.histogram is not None and len(c.histogram.atoms or []) == 1 \
            and not (c.histogram.shares or []):
        only = _axis_formatter(c.histogram)(c.histogram.atoms[0].value)
        what = {"gap": "gap", "share": "share", "group sizes": "group size"}.get(
            c.chart_of, "value")
        out.append(f'<p class="nochart">Every stored {what} is <b>{_e(only)}</b>.</p>')
        out.append(_chart_of(p, c))
    elif c.histogram is not None and charts.has_data(c.histogram):
        h = c.histogram
        out.append(charts.histogram(h, uid=p.uid(), title=f"{title}: distribution",
                                    compact=compact))
        out.append(_chart_of(p, c))
        items = _hist_items(h)
        if compact:
            keep = []
            for k_, v in items:
                if k_ == "Median":
                    keep.append(f"median {v}")
                elif k_ == "Middle half":
                    keep.append(f"middle half {v}")
                elif k_.startswith("Exactly "):
                    keep.append(f"{v} exactly {k_[8:]}")
            line = _sentence("; ".join(keep))
            if not line:
                line = fmt.truncate(charts.describe_histogram(h), 100)
            out.append(f'<p class="stats1">{_e(line)}</p>')
        else:
            out.append(_dl(items))
    elif c.levels is not None and charts.has_data(c.levels):
        lv = c.levels
        out.append(charts.levels(lv, uid=p.uid(), title=f"{title}: values",
                                 max_bars=4 if compact else 8, compact=compact))
        out.append(_chart_of(p, c))
        items = _level_items(lv)
        if compact:
            bits = []
            for k_, v in items:
                if k_ == "Values":
                    bits.append(f"{v} values")
                elif k_ == "Most common":
                    bits.append(f"most common {v}")
            line = "; ".join(bits) or fmt.truncate(charts.describe_levels(lv), 100)
            out.append(f'<p class="stats1">{_e(_sentence(line))}</p>')
        else:
            out.append(_dl(items))
        if lv.stand_ins:
            out.append('<p class="small">Labels are stand-in tokens.</p>')
    else:
        out.append(f'<p class="nochart">{_nochart_html(p, c)}</p>')

    if c.chart_note:
        out.append(f'<p class="small">{_e(c.chart_note)}</p>')
    if c.time_of_day is not None:
        out.append(_time_of_day(p, c, title, compact))
    if not compact:
        if c.conditional_on:
            out.append(f'<p class="small">Tied directly to {p.link(c.conditional_on)} in the '
                       "model.</p>")
        if c.pattern:
            out.append(f'<p class="small">Shape: <code>{_e(c.pattern)}</code></p>')
        conf = _f(c.confidence)
        if conf is not None and conf < 0.7 and not c.overridden:
            out.append(f'<p class="small">Inferred with confidence {_e(fmt.share(conf))}.</p>')
    if c.overridden:
        out.append('<p class="small">Type set by the user.</p>')
    # an alert the card already states in its own words is not repeated on it, and a compact
    # card keeps only what is worth acting on
    named = [a for a in p.named.get(name, []) if a.kind not in CARD_SILENT
             and (not compact or a.severity == "act")]
    for a in named[:CARD_ALERTS]:
        cls = "flagline serious" if a.severity == "act" else "flagline"
        out.append(f'<p class="{cls}">{_level(a)} {p.message(a, 2, linked=False)}</p>')
    if len(named) > CARD_ALERTS:
        rest = len(named) - CARD_ALERTS
        more = fmt.plural(rest, "more alert")
        verb = "names" if rest == 1 else "name"
        out.append(f'<p class="small"><a href="#alerts">{more}</a> {verb} this column.</p>')
    out.append(_guard(lambda: _card_quality(p, name, compact), "quality line"))
    for u in c.unread or []:
        out.append(f'<p class="small">Not described here: {_e(u.what or "an entry")} '
                   f"(<code>{_e(u.where)}</code>).</p>")
    notes = [n for n in c.notes or [] if n]
    if notes:
        out.append(f'<details class="notes"><summary>{fmt.plural(len(notes), "engine note")}'
                   "</summary><ul>" + "".join(f"<li>{_e(n)}</li>" for n in notes)
                   + "</ul></details>")
    out.append("</article>")
    return "".join(out)


def _span_words(seconds: float) -> str:
    """A step or heaping level in words: "a whole second", "15 minutes", "an hour"."""
    if seconds >= 86_400:
        return "midnight"
    if seconds >= 3_600:
        h = seconds / 3_600
        return "the hour" if h == 1 else f"{h:g} hours"
    if seconds >= 60:
        m = seconds / 60
        return "the minute" if m == 1 else f"{m:g} minutes"
    if seconds >= 1:
        return "the second" if seconds == 1 else f"{seconds:g} seconds"
    if seconds >= 1e-3:
        return "the millisecond"
    return "the microsecond"


def _time_of_day(p: _Page, c: ColumnView, title: str, compact: bool) -> str:
    """The time-of-day part of a timestamp card (ADR-0018): the step, the heaping and, when a
    shape of the day is stored, its hours."""
    t = c.time_of_day
    if t is None:
        return ""
    if t.date_only:
        return ('<p class="small">Time of day: every value is at midnight (a date stored as a '
                "timestamp); generated values are too.</p>")
    bits: list[str] = []
    step = _f(t.step)
    if step is not None and step > 1e-6:
        word = _span_words(step)
        whole = {"the second": "whole seconds", "the minute": "whole minutes",
                 "the hour": "whole hours", "the millisecond": "whole milliseconds"}
        bits.append(_e(f"every value on {whole.get(word, 'multiples of ' + word)}"))
    for pair in t.heaping or []:
        if len(pair) != 2:
            continue
        lv, w = _f(pair[0]), _f(pair[1])
        if lv is None or w is None:
            continue
        where = "at midnight" if lv >= 86_400 else f"rounded to {_span_words(lv)}"
        bits.append(_e(f"{fmt.share(w)} of the rows {where}"))
    if t.hour_shares:
        bits.append("the shape of the day is kept" + (", by weekday" if t.by_weekday else ""))
    elif t.follows:
        bits.append(f"the time of day follows {p.link(t.follows)}")
    if t.clock == "hhmm":
        bits.insert(0, "a time written as HHMM, generated as valid times")
    text = ("Time of day: " + "; ".join(bits) + "."
            if bits else "Time of day: restored after generation.")
    out = [f'<p class="small">{text}</p>']
    if t.hour_shares and not compact:
        out.append(charts.hours(t.hour_shares, uid=p.uid(), title=f"{title}: rows per hour"))
    return "".join(out)


_CHART_OF_PREFIX = {"gap": "Gap after {}: ", "share": "Share of {}: ", "group sizes": "Rows per key: "}


def _list_row(p: _Page, k: int, c: ColumnView) -> str:
    name = c.name if isinstance(c.name, str) else str(c.name)
    flag = "1" if name in p.named else "0"
    if c.histogram is not None and charts.has_data(c.histogram):
        summary = _CHART_OF_PREFIX.get(c.chart_of, "").replace(
            "{}", c.inputs[0] if c.inputs else "its input") + charts.describe_histogram(c.histogram)
    elif c.levels is not None and charts.has_data(c.levels):
        summary = charts.describe_levels(c.levels)
    else:
        summary = _nochart_text(c)
    m = _f(c.missing)
    return (f'<tr id="{p.anchors[k]}" data-name="{_e(name.lower())}" data-flag="{flag}">'
            f'<td class="num">{p.positions[k] + 1}</td><th scope="row">'
            f'{_e(name) or "(unnamed column)"}</th><td>{_e(_type_text(c))}</td>'
            f"<td>{_e(_how_text(c))}</td>"
            f'<td class="num">{_e(fmt.share(m)) if m is not None else ""}</td>'
            f'<td class="num">{_e(fmt.count(c.distinct)) if c.distinct is not None else ""}</td>'
            f"<td>{_e(fmt.truncate(summary, 140))}</td></tr>")


def _columns(p: _Page) -> str:
    v = p.view
    out = []
    clip = [x for x in (_f(t) for t in v.privacy.tail_clip or []) if x is not None]
    clipped = len(clip) >= 2 and (clip[0] > 0 or clip[1] < 1)
    if p.detail == "list":
        intro = ("One row per column. Charts are left out at this level of detail; the summary "
                 "gives the key figures, rebuilt from the model fitted to each column, not from "
                 "its rows.")
    else:
        intro = ("Each chart is rebuilt from the model fitted to the column, not from its "
                 "rows.")
        if clipped:
            intro += (f" Axes of numbers end where the policy clips the tails, at the "
                      f"{_ordinal(100 * clip[0])} and {_ordinal(100 * clip[1])} percentiles.")
    if not v.columns:
        return _section("columns", "Columns", "<p>This fingerprint describes no columns.</p>")
    out.append(f'<p class="intro">{_e(intro)}</p>')
    out.append('<form class="filter" hidden aria-label="Filter columns"><label>Filter columns by '
               'name<input type="search" name="q" autocomplete="off" spellcheck="false"></label>'
               '<label><input type="checkbox" name="flag">Only columns with alerts</label>'
               '<p class="count" aria-live="polite"></p></form>')
    if p.detail == "list":
        rows = []
        for k, c in enumerate(v.columns):
            try:
                rows.append(_list_row(p, k, c))
            except Exception:  # noqa: BLE001
                rows.append(f'<tr id="{p.anchors[k]}" data-name="" data-flag="0"><td class="num">'
                            f'{k + 1}</td><th scope="row">{_e(c.name)}</th><td colspan="5">'
                            "This column could not be drawn.</td></tr>")
        out.append(_table("All columns", ("#", "Column", "Type", "How it is produced", "Empty",
                                          "Distinct", "Summary"),
                          rows, "Columns, one row each", cls="cols wide", num_cols=(0, 4, 5)))
    else:
        compact = p.detail == "compact"
        out.append('<div class="grid">')
        for k, c in enumerate(v.columns):
            card = _guard(partial(_card, p, k, c, compact), "column")
            if not card.startswith("<article"):
                card = (f'<article class="col" id="{p.anchors[k]}" data-name="" data-flag="0">'
                        f"<h3>{_e(c.name)}</h3>{card}</article>")
            out.append(card)
        out.append("</div>")
    return _section("columns", "Columns", "".join(out))


# -- relationships ----------------------------------------------------------------------------

_TAGS = {
    "sum": "parts of one total",
    "offset": "one is the other plus a gap",
    "computed": "one is computed from the other",
    "entity": "same entity",
    "ordering": "kept in order",
}

_MEASURE_SENTENCES = {
    "spearman": ("Rank correlation measures how far two columns rise or fall together, "
                 "whatever the shape of the relation."),
    "cramers_v": ("Cramér's V measures how far the values of two categories go together: 0 "
                  "when knowing one says nothing about the other, 1 when it fixes it."),
    "correlation_ratio": ("The correlation ratio measures how much of the spread of a number "
                          "is explained by the values of a category. A category of very many "
                          "values scores high on it by its number of groups alone, so such "
                          "pairs are tagged."),
}


#: a strength below this is stated as "close to unrelated" rather than as a weak direction
UNRELATED = 0.1


def _band(s: float, top: str) -> str:
    if s >= 0.9:
        return top
    if s >= 0.7:
        return "strongly"
    if s >= 0.4:
        return "moderately"
    return "weakly"


def _is_category(c: ColumnView | None) -> bool | None:
    if c is None:
        return None
    if c.logical_type in ("categorical", "boolean"):
        return True
    if c.levels is not None and not c.levels.ordered:
        return True
    if c.histogram is not None or c.logical_type in ("continuous", "discrete", "datetime"):
        return False
    return None


def _side(p: _Page, name: str, group: int | None) -> str:
    """One side of a pair: the column, and a word about the group it stands for."""
    text = p.link(name)
    groups = p.view.relationships.groups or []
    if isinstance(group, int) and 0 <= group < len(groups):
        others = len(groups[group].columns or []) - 1
        if others > 0:
            twin = [c for c in groups[group].columns if c != name]
            like = p.link(twin[0]) if others == 1 else fmt.plural(others, "other column")
            text += f' <span class="with">(like {like})</span>'
    return text


def _group_li(p: _Page, g: ColumnGroup) -> str:
    cols = [c for c in g.columns or [] if isinstance(c, str)]
    weakest = _f(g.weakest)
    label = fmt.measure_label(g.measure) if g.measure else "strength"
    floor = (f": every pair among them has a {_e(label)} of at least "
             f"{math.floor(weakest * 100) / 100:.2f}" if weakest is not None else "")
    tag = (f' <span class="tag">{_e(_TAGS.get(g.explained_by, g.explained_by))}</span>'
           if g.explained_by else "")
    if len(cols) == 2 and weakest is not None:
        floor = f" ({_e(label)} {math.floor(weakest * 100) / 100:.2f})"
    if len(cols) <= GROUP_VISIBLE:
        names = p.links(cols, GROUP_VISIBLE)
        return f"<li>{names} move together almost exactly{floor}.{tag}</li>"
    names = p.links(cols, GROUP_VISIBLE - 2)
    rest = ", ".join(p.link(c) for c in cols)
    return (f"<li>{names} ({fmt.count(len(cols))} columns) move together almost exactly"
            f"{floor}.{tag}<details class=\"more\"><summary>All {fmt.count(len(cols))} "
            f"columns</summary><p>{rest}</p></details></li>")


def _statement(p: _Page, pr: Pair, s: float) -> str:
    a, b = _side(p, pr.a, pr.a_group), _side(p, pr.b, pr.b_group)
    m = pr.measure
    if s < UNRELATED and m in ("spearman", "cramers_v", "correlation_ratio"):
        return f"{a} and {b} are close to unrelated"
    if m == "spearman":
        band = _band(s, "almost in step")
        if pr.sign == 1:
            return f"{a} and {b} rise together, {band}"
        if pr.sign == -1:
            return f"{b} falls as {a} rises, {band}"
        return f"{a} and {b} move together, {band} (direction not recorded)"
    if m == "cramers_v":
        if s >= 0.9:
            return f"{a} and {b} almost determine each other"
        return f"{a} and {b} go together, {_band(s, '')}"
    if m == "correlation_ratio":
        band = _band(s, "very strongly")
        ca, cb = _is_category(p.column(pr.a)), _is_category(p.column(pr.b))
        if ca is True and cb is False:
            return f"{b} differs between the values of {a}, {band}"
        if cb is True and ca is False:
            return f"{a} differs between the values of {b}, {band}"
        return f"{a} and {b} are associated, {band}"
    label = fmt.measure_label(m) if m else "measure not recorded"
    return f"{a} and {b} are associated ({_e(label)})"


def _pair_li(p: _Page, pr: Pair) -> str:
    s = _share01(pr.strength)
    tag = ""
    if pr.explained_by:
        tag = f' <span class="tag">{_e(_TAGS.get(pr.explained_by, pr.explained_by))}</span>'
    elif pr.measure == "correlation_ratio":
        # a category with very many values explains much of any number by its count of groups
        for name in (pr.a, pr.b):
            c = p.column(name)
            n = _f(c.levels.n_levels) if c is not None and c.levels is not None else None
            if c is not None and _is_category(c) and n is not None and n >= MANY_VALUES:
                tag = f' <span class="tag plain">a category of {fmt.count(n)} values</span>'
                break
    return (f'<li><span class="meter"><span style="width:{_pct_width(s)}"></span></span>'
            f'<span class="num">{s:.2f}</span><span class="say">{_statement(p, pr, s)}'
            f"{tag}</span></li>")


def _relationships(p: _Page) -> str:
    r = p.view.relationships
    pairs = list(r.pairs or [])
    out = []
    intro = []
    n_pairs = r.n_pairs if _f(r.n_pairs) is not None else None
    n_cols = r.n_columns if _f(r.n_columns) is not None else None
    if pairs or n_pairs:
        measured = (f"The engine measured {fmt.plural(n_pairs or 0, 'pair')} of columns"
                    if n_pairs is not None else "The engine measured pairs of columns")
        if n_cols is not None:
            measured += f" over {fmt.plural(n_cols, 'column')}"
        if pairs:
            if n_pairs is not None and len(pairs) >= n_pairs:
                measured += "; all are stated below, strongest first."
            elif r.groups:
                measured += ("; the strongest are stated below. Columns that move together "
                             "almost exactly are stated once, as a group.")
            else:
                measured += f"; the {fmt.count(len(pairs))} strongest are stated below."
        else:
            measured += "."
        intro.append(measured)
        intro.append("Strength runs from 0 (unrelated) to 1 (one column fixes the other).")
    jk = r.joint_kind
    if jk:
        label = fmt.joint_label(jk)
        over = (f" over {fmt.plural(r.joint_columns or 0, 'column')}"
                if _f(r.joint_columns) is not None else "")
        if jk == "independent":
            intro.append("The model generates each column on its own: it does not tie columns "
                         "together.")
        elif _known(label, jk):
            intro.append(f"The fingerprint's model of how columns move together is a {label}.")
        else:
            intro.append(f"How columns move together is held by a model the fingerprint "
                         f"calls {jk}{over}.")
        if r.joint_reason:
            intro.append(f"Why this model: {_full_sentence(r.joint_reason)}")
        if r.joint_limit:
            intro.append(_full_sentence(r.joint_limit))
    if intro:
        out.append(f'<p class="intro">{_e(" ".join(intro))}</p>')
    groups = [g for g in r.groups or [] if len(g.columns or []) >= 2]
    has_matrix = r.matrix is not None and len(r.matrix.columns or []) >= 3
    if not pairs and not has_matrix and not groups:
        out.append("<p>This fingerprint holds no measured associations between columns.</p>")
    if groups:
        out.append('<h3 id="same-h">Columns that move as one</h3><ul class="rules">')
        out += [_group_li(p, g) for g in groups]
        out.append("</ul>")
        if pairs:
            out.append("<h3>Strongest relationships between the rest</h3>")
    if pairs:
        out.append('<ol class="pairs">')
        out += [_pair_li(p, pr) for pr in pairs[:PAIRS_VISIBLE]]
        out.append("</ol>")
        rest = pairs[PAIRS_VISIBLE:]
        if rest:
            out.append(f'<details class="more"><summary>{fmt.plural(len(rest), "more pair")}'
                       f'</summary><ol class="pairs" start="{PAIRS_VISIBLE + 1}">')
            out += [_pair_li(p, pr) for pr in rest]
            out.append("</ol></details>")
        seen = []
        for pr in pairs:
            if pr.measure in _MEASURE_SENTENCES and pr.measure not in seen:
                seen.append(pr.measure)
        if seen:
            out.append('<p class="explain">' + " ".join(_MEASURE_SENTENCES[m] for m in seen)
                       + "</p>")
    if has_matrix and r.matrix is not None:
        mx = r.matrix
        n = min(len(mx.columns), charts.MATRIX_MAX)
        hrefs = {c: h for c in mx.columns if isinstance(c, str) and (h := p.href(c))}
        svg = charts.matrix(mx, uid="matrix", title="Association strengths", hrefs=hrefs)
        # draw the matrix at its own size (text at 12px), never wider than 600px
        try:
            width = float(svg.split('viewBox="', 1)[1].split('"', 1)[0].split()[2])
        except (IndexError, ValueError):
            width = 600.0
        width = min(max(width, 120.0), 600.0)
        box = f"width:{width:.0f}px;min-width:{min(width, 480.0):.0f}px;max-width:100%"
        out.append(f'<figure class="matrixfig"><figcaption>The {fmt.count(n)} columns that '
                   "appear in the strongest pairs, each pair once. A darker cell is a stronger "
                   "association.</figcaption>"
                   f'<div class="scroll" tabindex="0" role="region" aria-label="Matrix of '
                   f'association strengths"><div style="{box}">{svg}</div></div></figure>')
    if r.left_out:
        out.append("<p>Not measured against other columns, because too few rows hold their "
                   f"rarer values: {p.links(r.left_out, 6)}.</p>")
    return _section("relationships", "Relationships", "".join(out))


# -- structure --------------------------------------------------------------------------------

#: how fresh key values are issued, by the engine's name for it
_SURROGATES = {
    "surrogate_sequence": "Key values are issued fresh, as new whole numbers.",
    "surrogate_token": "Key values are issued fresh, as made-up tokens.",
}

_SOURCES = {
    "detected": "found by the engine",
    "suggested": "from a suggested rule",
    "confirmed": "confirmed by the user",
    "user": "declared by the user",
    "declared": "declared by the user",
}

_FAMILIES = {
    "calendar": "a calendar part of a date",
    "periodic": "a repeating function of a whole number",
    "identity": "a copy of another column",
    "declared": "declared by the user",
}

_SUM_MODES = {
    "split": "the parts are modeled as shares of the total",
    "scale": "in generated rows the parts are scaled so that they add up",
    "sum": "the total is computed from the parts",
    "ratio": "the column is the base column times a ratio of its own (replicate weights)",
}

_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


#: families of suggested rules, in words (singular, plural)
_RULE_FAMILIES = {
    "ordering": ("ordering", "orderings"),
    "bound": ("bound", "bounds"),
    "nullability": ("rule about empty cells", "rules about empty cells"),
    "identity": ("identity", "identities"),
    "fd": ("column fixed by another", "columns fixed by another"),
    "sum": ("sum", "sums"),
}


def _family_word(family: str) -> str:
    words = _RULE_FAMILIES.get(family)
    return words[0] if words else family


def _rule_text(c: Constraint) -> str:
    """The rule as text. Some families store a bare ``true`` as their expression and say what
    they mean in the description (``a -> b``: a fixes b); the description is shown then."""
    expr = (c.expression or "").strip()
    if expr.lower() in ("", "true", "false") and c.description:
        return c.description
    return expr or c.description


def _family_count(f: Fact) -> str:
    n = _f(f.number)
    words = _RULE_FAMILIES.get(f.label)
    if n is None:
        return words[1] if words else f"of family {f.label}"
    if words:
        return fmt.plural(int(n), *words)
    return f"{fmt.count(n)} of family {f.label}"


def _source(s: str) -> str:
    if not s:
        return ""
    return _SOURCES.get(s, f"source: {s}")


def _ordering(p: _Page, o: Ordering) -> str:
    target = p.column(o.target)
    dated = target is not None and target.logical_type == "datetime"
    t = p.link(o.target)
    clauses = []
    if o.lower:
        lows = p.links(o.lower, 4)
        if o.strict:
            clauses.append(f"always {'after' if dated else 'above'} {lows}")
        else:
            clauses.append(f"never {'before' if dated else 'below'} {lows}")
    if o.upper:
        ups = p.links(o.upper, 4)
        if o.strict:
            clauses.append(f"always {'before' if dated else 'below'} {ups}")
        else:
            clauses.append(f"never {'after' if dated else 'above'} {ups}")
    head = (f"{t} is " + " and ".join(clauses) + "."
            if clauses else f"{t} keeps an order with other columns.")
    how = []
    chart = ""
    if o.how == "gap":
        base = o.base or (o.lower[0] if o.lower else (o.upper[0] if o.upper else ""))
        if base:
            if base in (o.upper or []) and base not in (o.lower or []):
                how.append(f"modeled as {p.link(base)} minus a gap")
            elif base in (o.lower or []):
                how.append(f"modeled as {p.link(base)} plus a gap")
            else:
                how.append(f"modeled as {p.link(base)} plus (or minus) a gap")
        else:
            how.append("modeled as another column plus a gap")
        if o.gap is not None and charts.has_data(o.gap):
            f = _axis_formatter(o.gap)
            bits = []
            med, q1, q3 = (_quantile(o.gap, x) for x in (0.5, 0.25, 0.75))
            if med is not None:
                bits.append(f"median {f(med)}")
            if q1 is not None and q3 is not None:
                bits.append(f"middle half {f(q1)} to {f(q3)}")
            top = max(o.gap.atoms or [], key=lambda a: _share01(a.share), default=None)
            if top is not None and _share01(top.share) >= 0.01:
                bits.append(f"{fmt.share(top.share)} exactly {f(top.value)}")
            line = "; ".join(bits) or charts.describe_histogram(o.gap)
            chart = (f'<div class="mini">'
                     f'{charts.histogram(o.gap, uid=p.uid(), title="The gap", compact=True)}'
                     f'</div><span class="how">The gap: {_e(line)}</span>')
    elif o.how == "redraw":
        how.append("a generated row that breaks the order is drawn again")
    elif o.how:
        how.append(f"method as stored: {_e(o.how)}")
    if o.signed:
        how.append("the share of source rows that break the order is reproduced")
    exc = _f(o.exceptions)
    if exc is not None and exc > 0:
        how.append(f"{_e(fmt.share(exc))} of source rows break it")
    if o.source:
        how.append(_e(_source(o.source)))
    tail = f'<span class="how">{_sentence("; ".join(how))}.</span>' if how else ""
    return f"<li>{head}{tail}{chart}</li>"


def _assignment(p: _Page, column: str, rhs: str) -> str:
    """``column = rhs`` in ``<code>``, the column linked; a long one folded."""
    if len(column) + len(rhs) + 3 > FORMULA_FOLD:
        return _formula(f"{column} = {rhs}")
    return f"<code>{p.link(column)} = {_e(rhs)}</code>"


def _computed_li(p: _Page, comp: Computed) -> str:
    head = (_assignment(p, comp.column, comp.formula) if comp.formula
            else f"{p.link(comp.column)}: formula not recorded")
    words = []
    fam = comp.family
    if fam == "step":
        segs = _f(comp.segments)
        src = p.link(comp.inputs[0]) if comp.inputs else "a number"
        n = f"{fmt.plural(comp.segments or 0, 'band')}" if segs is not None else "bands"
        words.append(f"one value for each of {n} of {src}: the formula gives the first "
                     "band's value, then each cut point and the value above it")
    elif fam in _FAMILIES:
        words.append(_FAMILIES[fam])
    elif fam:
        words.append(f"of the kind the fingerprint calls {_e(fam)}")
    exc = _f(comp.exceptions)
    if exc is not None and exc > 0:
        words.append(f"{_e(fmt.share(exc))} of source rows do not follow it; the fingerprint does not "
                     "keep these exceptions")
    if comp.source:
        words.append(_e(_source(comp.source)))
    tail = f'<span class="how">{_sentence("; ".join(words))}.</span>' if words else ""
    return f"<li>{head}{tail}</li>"


#: parts written out in a sum's equation before the rest are counted
SUM_PARTS = 8


def _parts_html(p: _Page, sr: SumRule) -> str:
    """The parts as linked names joined by plus and minus signs, at most :data:`SUM_PARTS`.
    Names are links, not code: a part called ``18 - 24`` must not read as arithmetic."""
    signs = list(sr.signs or [])
    bits = []
    for i, name in enumerate(list(sr.parts or [])[:SUM_PARTS]):
        neg = i < len(signs) and signs[i] == -1
        if i == 0:
            bits.append(("minus " if neg else "") + p.link(name))
        else:
            bits.append((" − " if neg else " + ") + p.link(name))
    return "".join(bits)


def _sum_li(p: _Page, sr: SumRule) -> str:
    rhs = _parts_html(p, sr)
    n_parts = len(sr.parts or [])
    more = (f" + {fmt.plural(n_parts - SUM_PARTS, 'more part')}" if n_parts > SUM_PARTS
            else "")
    const = _f(sr.constant)
    if sr.total:
        head = f'<span class="eq">{p.link(sr.total)} = {rhs}{more}</span>'
    elif const is not None:
        head = f'<span class="eq">{rhs}{more} = {_e(fmt.number(const))}</span>'
    else:
        head = f'<span class="eq">{rhs}{more}</span>'
    words = []
    if sr.mode:
        words.append(_e(_SUM_MODES.get(sr.mode, f"mode as stored: {sr.mode}")))
    if sr.rounding == "independent":
        tol = _f(sr.tolerance)
        words.append("each part is rounded on its own, so the sum holds within "
                     + (_e(fmt.number(tol)) if tol is not None else "a rounding step"))
    elif sr.rounding and sr.rounding != "exact":
        words.append(f"rounding as stored: {_e(sr.rounding)}")
    exc = _f(sr.exceptions)
    if exc is not None and exc > 0:
        words.append(f"{_e(fmt.share(exc))} of source rows do not add up; the fingerprint does not keep "
                     "these exceptions")
    if sr.source:
        words.append(_e(_source(sr.source)))
    tail = f'<span class="how">{_sentence("; ".join(words))}.</span>' if words else ""
    chart = ""
    shares = [_share01(s) for s in sr.mean_shares or []][:n_parts]
    if shares and sum(shares) > 0:
        title = f"Mean shares of {sr.total or 'the total'}"
        chart = f'<div class="mini">{charts.parts(sr.parts, shares, uid=p.uid(), title=title)}</div>'
        top = sorted(zip(sr.parts, shares, strict=False), key=lambda t: -t[1])[:3]
        text = fmt.join([f"{_e(n)} {_e(fmt.share(s))}" for n, s in top], 3)
        chart += f'<span class="how">Largest parts on average: {text}.</span>'
    return f"<li>{head}{tail}{chart}</li>"


def _structure(p: _Page) -> str:
    s = p.view.structure
    out = ['<p class="intro">Rules that hold in the table: the engine found them, or the '
           "user declared them. Rows generated from this fingerprint obey them.</p>"]
    any_part = False

    if s.orderings:
        any_part = True
        out.append("<h3>Values that stay in order</h3><ul class=\"rules\">")
        out += [_ordering(p, o) for o in s.orderings]
        out.append("</ul>")
    if s.computed:
        any_part = True
        out.append("<h3>Computed columns</h3><ul class=\"rules\">")
        out += [_computed_li(p, comp) for comp in s.computed]
        out.append("</ul>")
    if s.sums:
        any_part = True
        out.append("<h3>Totals and their parts</h3><ul class=\"rules\">")
        out += [_sum_li(p, sr) for sr in s.sums]
        out.append("</ul>")
    if s.entities:
        any_part = True
        out.append("<h3>Entities</h3>")
        for g in s.entities:
            attrs = [a for a in g.attributes or [] if not a.anchor]
            anchors = [a for a in g.attributes or [] if a.anchor]
            n = (f" ({fmt.plural(g.n_keys or 0, 'key')})" if _f(g.n_keys) is not None else "")
            text = f"{p.link(g.key)} names an entity{n}."
            if attrs:
                text += f" Each key has one {p.links([a.column for a in attrs], 6)}."
            if anchors:
                text += f" It follows {p.links([a.column for a in anchors], 3)}."
            if g.key_stand_ins:
                text += " Keys are stand-in tokens."
            if g.source:
                text += f" {_e(_sentence(_source(g.source)))}."
            out.append(f"<p>{text}</p>")
            if g.attributes:
                rows = []
                for a in g.attributes:
                    exc = _f(a.exceptions)
                    rows.append(
                        f'<tr><th scope="row">{p.link(a.column)}'
                        f"{' (followed)' if a.anchor else ''}</th>"
                        f'<td class="num">{_e(fmt.count(a.entries)) if a.entries is not None else ""}</td>'
                        f'<td class="num">{_e(fmt.share(exc)) if exc is not None else ""}</td></tr>')
                out.append(_table(f"Attributes of {_e(g.key)}",
                                  ("Attribute", "Keys with a value", "Rows that disagree"),
                                  rows, f"Attributes of {_e(g.key)}", num_cols=(1, 2)))
    if s.references:
        any_part = True
        out.append("<h3>Keys that repeat</h3><ul class=\"rules\">")
        for ref in s.references:
            bits = []
            mg, mx, sg = _f(ref.mean_group), _f(ref.max_group), _f(ref.singletons)
            if mg is not None:
                bits.append(f"about {_e(fmt.number(mg, 2))} rows per key")
            if mx is not None:
                bits.append(f"at most {_e(fmt.number(mx))}")
            text = ", ".join(bits)
            if sg is not None:
                text += ("; " if text else "") + f"{_e(fmt.share(sg))} of keys occur once"
            issued = "Key values are issued fresh."
            extra = ""
            for f in ref.facts or []:
                if f.label == "surrogate kind" and f.text in _SURROGATES:
                    issued = _SURROGATES[f.text]
                else:
                    extra += f" {_e(_sentence(str(f.label)))}: {_e(_fact_value(f))}."
            body = f"{text}." if text else ""
            out.append(f"<li>{p.link(ref.column)}: {body} {issued}{extra}</li>")
        out.append("</ul>")
    if s.weekly:
        any_part = True
        out.append("<h3>Weekly patterns</h3><ul class=\"rules\">")
        for w in s.weekly:
            vals = [_f(x) for x in w.weekday_shares or []]
            cycle = (f" (a cycle of {fmt.plural(w.period, 'day')})"
                     if w.period and w.period != 7 else "")
            if len(vals) == 7 and all(x is not None for x in vals) and sum(
                    x or 0.0 for x in vals) > 0:
                nums = [x or 0.0 for x in vals]
                busiest = max(range(7), key=lambda i: nums[i])
                weekend = (nums[5] + nums[6]) / (sum(nums) or 1.0)
                svg = charts.weekdays(nums, uid=p.uid(), title=f"{fmt.truncate(w.column, 80)}: rows per weekday")
                out.append(f"<li>{p.link(w.column)}{cycle}: most rows fall on "
                           f"{_DAYS[busiest]} ({_e(fmt.share(nums[busiest] / (sum(nums) or 1.0)))}); "
                           f"{_e(fmt.share(weekend))} fall on a weekend."
                           f'<div class="mini">{svg}</div></li>')
            elif w.tied_to:
                out.append(f"<li>{p.link(w.column)}{cycle} moves together with "
                           f"{p.links(w.tied_to, 4)} over the week.</li>")
            else:
                out.append(f"<li>{p.link(w.column)}{cycle} follows a weekly pattern; its "
                           "shares are not recorded.</li>")
        out.append("</ul>")
    if s.confirmed or s.suggested or s.n_suggested:
        any_part = True
        out.append("<h3>Rules</h3>")
        if s.confirmed:
            rows = [f'<tr><th scope="row">{_formula(_rule_text(c) or c.alias or c.id)}</th>'
                    f"<td>{_e(c.enforcement or 'not recorded')}</td></tr>" for c in s.confirmed]
            out.append(_table("Confirmed rules", ("Rule", "How it is enforced"), rows,
                              "Confirmed rules"))
        n_sugg = max(int(_f(s.n_suggested) or 0), len(s.suggested))
        if n_sugg:
            fams = [_e(_family_count(f)) for f in s.suggested_families or []]
            by = f" ({fmt.join(fams, 6)})" if fams else ""
            out.append(f"<p>The engine also suggests {fmt.plural(n_sugg, 'rule')}{by}. "
                       "Suggestions are not enforced until confirmed, with "
                       "<code>ectype constraints FILE --confirm ID</code> (the id below).</p>")
        if s.suggested:
            rows = []
            for c in s.suggested:
                rows.append(
                    f'<tr><td>{_e(c.alias or c.id)}</td><th scope="row">'
                    f"{_formula(_rule_text(c))}</th><td>{_e(_family_word(c.family))}</td>"
                    f"<td>{_e(c.confidence)}</td>"
                    f'<td class="num">{_e(fmt.count(c.support)) if c.support is not None else ""}</td>'
                    f'<td class="num">{_e(fmt.count(c.violations)) if c.violations is not None else ""}</td></tr>')
            shown = ""
            if n_sugg > len(s.suggested):
                shown = (f"<p class=\"small\">Showing {fmt.count(len(s.suggested))} of "
                         f"{fmt.count(n_sugg)}.</p>")
            out.append('<details class="more"><summary>The suggested rules</summary>'
                       + _table("Suggested rules", ("Id", "Rule", "Family", "Confidence",
                                                    "Rows checked", "Rows that break it"),
                                rows, "Suggested rules", cls="wide", num_cols=(4, 5))
                       + shown + "</details>")
    if s.panel:
        any_part = True
        out.append("<h3>The panel model</h3><ul>"
                   + "".join(f"<li>{_e(x)}</li>" for x in s.panel) + "</ul>")
    if s.temporal:
        any_part = True
        out.append("<h3>Rows that follow an entity over time</h3>")
        for ts in s.temporal:
            what = {"panel": "a panel", "events": "event sequences per entity",
                    "series": "one time series"}.get(ts.shape, _e(ts.shape))
            text = f"The rows look like {what}: time {p.link(ts.time_col)}"
            if ts.entity_col:
                text += f", entity {p.link(ts.entity_col)}"
                if ts.n_entities is not None:
                    text += f" ({fmt.plural(ts.n_entities, 'entity', 'entities')}"
                    if len(ts.rows_per_entity) == 3:
                        text += (f", {_e(fmt.number(ts.rows_per_entity[1]))} rows each "
                                 "at the median")
                    text += ")"
            if ts.spacing:
                text += f", {_e(ts.spacing)} spacing"
                if ts.cadence:
                    text += f" every {_e(ts.cadence)}"
            text += "."
            per = " per entity" if ts.entity_col else ""
            out.append(f"<p>{text} This was found and not applied (id {_e(ts.id)}). For "
                       f"time-ordered output{per}, profile again with "
                       f"<code>--temporal {_e(ts.confirm)}</code> (then generate with "
                       "<code>ectype timeseries</code>). The table model is unchanged if you "
                       "do nothing.</p>")
            if ts.grid:
                out.append(f"<p>{_e(ts.grid)}</p>")
    if s.not_applied or s.n_not_applied:
        any_part = True
        n_na = max(int(_f(s.n_not_applied) or 0), len(s.not_applied))
        out.append("<h3>Considered and turned down</h3>")
        items = "".join(f"<li>{_e(_sentence(x.kind) or 'Structure')}, <b>{_e(x.subject)}</b>"
                        f"{': ' + _e(x.reason) if x.reason else ''}</li>"
                        for x in s.not_applied)
        more = ""
        if n_na > len(s.not_applied):
            more = f"<p class=\"small\">Showing {fmt.count(len(s.not_applied))} of {fmt.count(n_na)}.</p>"
        out.append(f'<details class="more"><summary>{fmt.plural(n_na, "structure")} the engine '
                   f'considered and did not use</summary><ul class="rules">{items}</ul>{more}'
                   "</details>")
    if not any_part:
        out.append("<p>The engine found no rules that tie columns together in this table.</p>")
    return _section("structure", "Structure", "".join(out))


# -- privacy ----------------------------------------------------------------------------------

_STYLES = {"indexed": "numbered tokens", "shape": "random values of the same shape"}
_DONE = {
    "identifier": "regenerated; no value stored",
    "reference": "fresh keys; the pattern of repeats is kept",
    "excluded": "left out",
}


def _privacy(p: _Page) -> str:
    v = p.view
    pv = v.privacy
    out = []
    policy = pv.policy or v.overview.policy
    clauses = []
    mcs = _f(pv.min_category_support)
    # (ADR-0029) with a privacy unit the minimum counts units, not rows
    held = f"privacy units ({_e(pv.unit)})" if pv.unit else "rows"
    if mcs is not None:
        clauses.append(f"a value seen in fewer than {_e(fmt.count(mcs))} {held} is pooled "
                       "with other rare values")
    qr = _f(pv.quantile_resolution)
    clip = [x for x in (_f(t) for t in pv.tail_clip or []) if x is not None]
    if len(clip) >= 2:
        lo, hi = _ordinal(100 * clip[0]), _ordinal(100 * clip[1])
        stored = (f"each number is stored as at most {_e(fmt.count(qr))} quantiles"
                  if qr is not None else "each number is stored")
        clauses.append(f"{stored} between its {_e(lo)} and {_e(hi)} percentiles, so its "
                       "extremes are not in the fingerprint or on this page")
    elif qr is not None:
        clauses.append(f"each number is stored as at most {_e(fmt.count(qr))} quantiles")
    sd = _f(pv.significant_digits)
    if sd is not None:
        clauses.append(f"stored numbers are rounded to {_e(fmt.plural(sd, 'significant digit'))}")
    sss = _f(pv.smallest_stored_support)
    if sss is not None:
        clauses.append(f"no group of fewer than {_e(fmt.count(sss))} "
                       f"{'units' if pv.unit else 'rows'} is described on its own")
    items = "".join(f"<li>{_sentence(c)}.</li>" for c in clauses)
    if policy:
        lead = f"This fingerprint was fitted under the <b>{_e(policy)}</b> policy"
        out.append(f"<p>{lead}{'. Under it:' if clauses else '.'}</p>")
        if clauses:
            out.append(f'<ul class="rules">{items}</ul>')
    elif clauses:
        out.append(f'<p>What the fingerprint stores is limited as follows.</p>'
                   f'<ul class="rules">{items}</ul>')
    else:
        out.append("<p>The fingerprint does not record the policy it was fitted under.</p>")
    for line in pv.level:
        out.append(f"<p>{_e(line)}</p>")
    if pv.sensitive:
        out.append('<p class="notice serious">This policy keeps finer detail than usual, and the '
                   "fingerprint is marked sensitive. Share this page only with people who may see "
                   "the fingerprint.</p>")

    if pv.personal:
        rows = []
        for pc in pv.personal:
            if pc.handling == "pseudonym":
                done = "values replaced by stand-in tokens"
                if pc.style:
                    done += f" ({_STYLES.get(pc.style, 'style as stored: ' + pc.style)})"
            else:
                done = _DONE.get(pc.handling, pc.handling or "not recorded")
            rows.append(f'<tr><th scope="row">{p.link(pc.column)}</th><td>{_e(done)}</td>'
                        f"<td class=\"why\">{_e(fmt.truncate(pc.reason or '', 200))}</td></tr>")
        out.append("<h3>Columns handled specially</h3>")
        out.append(_table("Columns handled specially", ("Column", "What was done", "Why"),
                          rows, "Columns handled specially", cls="special"))
    if pv.pooled:
        pooled = sorted(pv.pooled, key=lambda x: (_f(x.share) is None, -(_f(x.share) or 0.0)))
        rows = [f'<tr><th scope="row">{p.link(x.column)}</th>'
                f'<td class="num">{_e(fmt.count(x.n_pooled)) if x.n_pooled is not None else ""}</td>'
                f'<td class="num">{_e(fmt.share(x.share)) if _f(x.share) is not None else ""}</td></tr>'
                for x in pooled[:POOLED_ROWS]]
        out.append("<h3>Rare values pooled</h3>")
        out.append(_table("Rare values pooled", ("Column", "Rare values pooled",
                                                 "Rows in the pooled bucket"),
                          rows, "Rare values pooled", num_cols=(1, 2)))
        if len(pooled) > POOLED_ROWS:
            out.append(f"<p class=\"small\">And {fmt.plural(len(pooled) - POOLED_ROWS, 'more column')}.</p>")
    if pv.coarse_columns:
        out.append(f"<p>Stored as a mean and spread only, with no finer shape: "
                   f"{p.links(pv.coarse_columns, 8)}.</p>")
    if pv.other_facts:
        out.append('<ul class="small">' + "".join(
            f"<li>{_e(f.label)}: {_e(_fact_value(f))}</li>" for f in pv.other_facts) + "</ul>")
    if pv.warnings:
        out.append("<h3>Warnings from the engine</h3><ul>"
                   + "".join(f"<li>{_e(w)}</li>" for w in pv.warnings) + "</ul>")

    holds = ["No row of the source table is in the fingerprint or on this page."]
    if mcs is not None or pv.pooled:
        holds.append("Values seen in only a few rows are pooled, so none of them is shown.")
    if any(c.handling == "pseudonym" for c in v.columns) or any(
            x.handling == "pseudonym" for x in pv.personal):
        holds.append("Columns that look personal show stand-in tokens, not their values.")
    if any(c.handling in ("identifier", "reference") for c in v.columns) or any(
            x.handling in ("identifier", "reference") for x in pv.personal):
        holds.append("Keys are regenerated; no key value is stored.")
    out.append("<h3>What this does and does not mean</h3><ul>"
               + "".join(f"<li>{h}</li>" for h in holds) + f"</ul><p>{LIMITS_SENTENCE}</p>")
    return _section("privacy", "Privacy", "".join(out))


# -- alerts -----------------------------------------------------------------------------------


def _alerts(p: _Page) -> str:
    if not p.alerts:
        return _section("alerts", "Alerts", "<p>Nothing flagged.</p>")
    acts = sum(1 for a in p.alerts if a.severity == "act")
    intro = (f'<p class="intro">{fmt.plural(acts, "alert")} worth acting on and '
             f'{fmt.plural(len(p.alerts) - acts, "note")}.</p>')
    rows = []
    for a in p.alerts:
        adv = p.advice(a, 8)
        adv_html = f'<span class="advice">{adv}</span>' if adv else ""
        rows.append(f"<tr><td>{_level(a)}</td><th scope=\"row\">{p.message(a, 8)}{adv_html}"
                    "</th></tr>")
    return _section("alerts", "Alerts", intro + _table(
        "All alerts", ("Level", "What, and what to do about it"), rows, "All alerts",
        cls="alerts"))


# -- how to read this page --------------------------------------------------------------------

#: what the page is, for a reader who has not met Ectype (plain sentences, inline HTML)
_ABOUT = (
    "This page describes a table from its <b>fingerprint</b>: a file that Ectype fits to the "
    "table once. A fingerprint holds a model of each column, a model of how columns move "
    "together and the rules found in the table. It holds no rows, and this page was drawn "
    "from it without the table.",
    "<b>The engine</b> is the Ectype software that fitted the fingerprint. <b>The policy</b> is "
    "the set of limits on what a fingerprint may store, such as how many rows must share a "
    "value before the value is kept; see <a href=\"#privacy\">Privacy</a>. A column is "
    "<b>modeled</b> when the fingerprint holds a distribution fitted to it, and its chart is "
    "drawn from that distribution.",
)

#: the words at the top right of a column card: how the column is stored or produced
_CARD_WORDS = (
    ("Stored quantiles, stored values, stored frequencies",
     "The column's distribution is kept as it was measured: evenly spaced percentiles of a "
     "number or date, or the share of rows of each value."),
    ("Point masses and a curve",
     "A number where a few exact values hold many rows: those values are kept one by one, "
     "and a smooth distribution covers the rest."),
    ("A named family (normal, gamma, Poisson …)",
     "The column is kept as that distribution's few parameters."),
    ("Computed", "Not modeled on its own: worked out from other columns by the formula shown."),
    ("Modeled as a gap",
     "Not modeled on its own: the distance to another column is modeled, so the two stay in "
     "order. The chart draws that distance."),
    ("Share of a total, sum of its parts",
     "Columns bound by a sum: the total or its parts are worked out so that they add up."),
    ("Regenerated key",
     "A unique identifier. Its values are not kept; generated rows get new ones of the same "
     "shape."),
    ("Repeating key",
     "An identifier shared by several rows. How many rows share a key is modeled; the key "
     "values are not kept."),
    ("Constant", "Every row holds the same value."),
    ("Left out", "The fingerprint holds nothing of this column's values."),
)

_DEFS = (
    ("Empty cells", "The share of rows with no value in the column, drawn as a short rose bar."),
    ("A histogram bar", "The share of rows whose value falls in that stretch of the axis."),
    ("A point mass", "One exact value held by many rows (often 0), drawn as a rose line with a "
                     "dot, apart from the bars."),
    ("The triangle", "Marks the median: half of the values lie below it."),
    ("Clipped axis ends", "Where the policy stops storing the tails, the axis ends; the true "
                          "smallest and largest values are not stored."),
    ("Log scale", "Each step along the axis multiplies the value; used for long-tailed numbers."),
    ("Pooled rare values", "Values seen in too few rows to be stored one by one, added up into "
                           "one bar."),
    ("N more values", "The stored values that are not drawn one by one, added up."),
    ("Heaps", "Values pile up on round numbers, such as multiples of 5 or 100, more than a "
              "smooth distribution would give."),
    ("Tied directly to another column", "The model draws this column's value given the other "
                                        "column's value, a closer tie than the general model "
                                        "of how columns move together."),
    ("Stand-in tokens", "Labels that replace the values of a column that looks personal; they "
                        "keep the frequencies, not the values."),
    ("Strength", "How closely two columns are tied, from 0 (unrelated) to 1. Rank correlation is "
                 "used for two numbers or dates, Cramér's V for two categories, the correlation "
                 "ratio for a number and a category."),
)

_CANNOT = (
    "The rows themselves.",
    "The exact minimum and maximum of a number.",
    "Values seen in fewer rows than the policy allows.",
    "Any value of a column that was left out of the model.",
    "How three or more columns depend on each other jointly: the model holds it, the page "
    "states pairs.",
    "The distribution of a column computed from others: the page gives its rule instead.",
    "The measurements the fingerprint keeps sealed for checking generated data.",
    "Whether any single record is correct.",
)


def _unread_li(u: Unread) -> str:
    what = u.what or "an entry"
    if what == "unknown section":
        what = "a section this version of the report does not describe"
    text = f"<code>{_e(u.where or 'unknown place')}</code>: {_e(what)}"
    n = _f(u.entries)
    if n is not None:
        text += f": {_e(fmt.plural(n, 'entry', 'entries'))}"
    if u.reason:
        text += f". Reading it failed: {_e(fmt.truncate(u.reason, 300))}"
    return f"<li>{text}</li>"


def _reading(p: _Page) -> str:
    v = p.view
    o = v.overview
    out = ["<h3>What this page is</h3>"]
    out += [f"<p>{x}</p>" for x in _ABOUT]
    out.append("<h3>Reading the charts</h3><dl class=\"defs\">")
    out += [f"<dt>{k}</dt><dd>{d}</dd>" for k, d in _DEFS]
    out.append("</dl><h3>How a column is kept</h3><p class=\"small\">The words at the top "
               "right of a column's card.</p><dl class=\"defs\">")
    out += [f"<dt>{k}</dt><dd>{d}</dd>" for k, d in _CARD_WORDS]
    out.append("</dl><h3>What this page cannot show</h3><ul>")
    out += [f"<li>{x}</li>" for x in _CANNOT]
    out.append("</ul><h3>What this page does not describe</h3>")
    unread = v.all_unread()
    if unread:
        out.append("<ul>" + "".join(_unread_li(u) for u in unread) + "</ul>")
    for name in v.extra_sections or []:
        out.append(f"<p>This fingerprint also has a {_e(name)} section, which this page does not "
                   "cover.</p>")
    if not unread and not v.extra_sections:
        out.append("<p>Everything in this fingerprint that the report reads is described "
                   "above.</p>")

    facts: list[tuple[str, str]] = []
    if o.content_id:
        facts.append(("Fingerprint id", o.content_id))
    if o.created:
        fitted = _fitted(o.created)
        facts.append(("Created", fitted if fitted == o.created else f"{fitted} ({o.created})"))
    if o.fit_seed is not None and _f(o.fit_seed) is not None:
        facts.append(("Fit seed", str(o.fit_seed)))
    tc, ts = _f(o.targets_calibration), _f(o.targets_sealed)
    if tc is not None or ts is not None:
        bits = []
        if tc is not None:
            bits.append(f"{fmt.count(tc)} calibration")
        if ts is not None:
            bits.append(f"{fmt.count(ts)} sealed")
        facts.append(("Targets", ", ".join(bits)))
    if o.lineage:
        facts.append(("Lineage", ", then ".join(str(x) for x in o.lineage)))
    if o.reader_engine or o.reader_format:
        rb = f"engine {o.reader_engine or 'not recorded'}"
        if o.reader_format:
            rb += f" (format {o.reader_format})"
        facts.append(("Read by", rb))
    facts.append(("View version", str(v.view_version)))
    out.append("<h3>About this fingerprint</h3><dl class=\"about\">")
    out += [f"<dt>{k}</dt><dd>{_e(val)}</dd>" for k, val in facts]
    out.append("</dl>")
    return _section("reading", "How to read this page", "".join(out))


# -- the document -----------------------------------------------------------------------------


def render(view: ReportView, *, detail: str = "full", alerts: Sequence[Alert] | None = None,
           title: str | None = None, notices: Sequence[str] = ()) -> str:
    """The whole page as one HTML document.

    ``detail`` is one of :data:`DETAILS`: ``"full"`` column cards with charts, ``"compact"``
    smaller cards, ``"list"`` one table row per column. ``alerts=None`` computes them with
    :func:`findings.alerts`. ``notices`` are sentences shown at the top. Raises
    :class:`ValueError` for an unknown ``detail``; never raises on a well-typed view.
    """
    if detail not in DETAILS:
        raise ValueError(f"detail must be one of {', '.join(DETAILS)}, not {detail!r}")
    if alerts is None:
        try:
            alerts = findings.alerts(view)
        except Exception:  # noqa: BLE001
            alerts = []
    p = _Page(view, list(alerts), detail)
    name = view.overview.name if isinstance(view.overview.name, str) else ""
    heading = title or name or "Untitled table"
    page_title = title or f"{name or 'Untitled table'}: profile report"
    n_cols = len(view.columns)

    rail = ['<nav class="rail" aria-label="Sections"><p class="brand">Ectype <span>profile '
            "report</span></p><ol>"]
    for sid, label in SECTIONS:
        count = ""
        if sid == "columns":
            count = f" <span>{fmt.count(n_cols)}</span>"
        elif sid == "alerts":
            count = f" <span>{fmt.count(len(p.alerts))}</span>"
        rail.append(f'<li><a href="#{sid}">{label}{count}</a></li>')
    rail.append("</ol></nav>")

    sections = [
        _guard(lambda: _overview(p, heading, notices), "overview"),
        _guard(lambda: _quality(p), "section"),
        _guard(lambda: _columns(p), "section"),
        _guard(lambda: _relationships(p), "section"),
        _guard(lambda: _structure(p), "section"),
        _guard(lambda: _privacy(p), "section"),
        _guard(lambda: _alerts(p), "section"),
        _guard(lambda: _reading(p), "section"),
    ]
    # a section that failed still carries its id and heading
    for i, (sid, label) in enumerate(SECTIONS):
        if not sections[i].startswith("<section"):
            head = (f'<h1 id="{sid}-h">{_e(heading)}</h1>' if sid == "overview"
                    else f'<h2 id="{sid}-h">{label}</h2>')
            sections[i] = (f'<section id="{sid}" aria-labelledby="{sid}-h">{head}'
                           f"{sections[i]}</section>")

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


__all__ = ["DETAILS", "SECTIONS", "render"]
