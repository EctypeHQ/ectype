"""Inline SVG charts drawn from the report's view model (ADR-0016).

Standard library only. Each chart function returns one ``<svg class="chart ...">`` string with
``role="img"``, a ``<title>`` and a ``<desc>`` (the text alternative) referenced by
``aria-labelledby``. The SVG carries classes only, never colours or inline styles: the page's
stylesheet draws it. The one data-encoding attribute is ``fill-opacity`` on matrix cells.

Rules every function keeps:

* Every string is escaped and stripped of characters XML cannot hold; labels are truncated.
* Every number is checked: no NaN or infinity reaches the output, and coordinates carry at
  most two decimals.
* **Degenerate input never raises and always gives an SVG.** When there is nothing to draw (no
  bins, all shares zero, ``None``), the chart is a small SVG with its title and a ``<desc>``
  that says so, and no marks. The renderer should call :func:`has_data` first and write a
  sentence instead of an empty chart.
* Column charts use a viewBox 300 units wide, so their 12px text is never drawn smaller than
  12px in a card 300px wide.
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from ectype.reporting import fmt
from ectype.reporting.view import Atom, Histogram, Level, Levels, Matrix

#: viewBox width of the column charts
WIDTH = 300
#: average advance of a 12px character, used to keep labels apart
CHAR_W = 6.6
#: the column strip's fixed viewBox
STRIP_W, STRIP_H = 1000, 54

_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff￾￿]")
_WHITESPACE = re.compile(r"[\t\r\n]+")
_ID_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")

NO_DATA = "No distribution to draw."


@dataclass
class StripCell:
    """One column of the column strip. ``present`` is the share of rows that hold a value
    (``None`` when not recorded); ``state`` is ``"on"`` (modeled) or ``"off"`` (not modeled);
    ``href`` is the link to the column's card (``"#col-12"``); ``flagged`` puts a dot under it.
    """

    name: str
    present: float | None
    state: str = "on"
    href: str = ""
    flagged: bool = False


# -- small helpers ----------------------------------------------------------------------------


def _text(s: object, limit: int | None = None) -> str:
    """Untrusted text, made safe for XML content and attributes."""
    t = "" if s is None else str(s)
    t = _WHITESPACE.sub(" ", t)
    t = _CONTROL.sub("", t)
    if limit is not None:
        t = fmt.truncate(t, limit)
    return html.escape(t, quote=True)


_WIDE_CHARS = frozenset("MWmw@%")
_NARROW_CHARS = frozenset("iljtfrI.,:;'|!()[]{} -/")


def _fit(s: object, px: float) -> str:
    """``s`` cut, with an ellipsis, to about ``px`` pixels of 12px text. Widths are estimated
    by class of character (capitals and digits are wider than lower case), on the wide side, so
    a label never runs into the bar beside it. Not escaped: pass the result to :func:`_text`."""
    t = _CONTROL.sub("", _WHITESPACE.sub(" ", "" if s is None else str(s)))
    used = 0.0
    for i, ch in enumerate(t):
        if ch in _WIDE_CHARS:
            w = 10.8
        elif ch in _NARROW_CHARS:
            w = 4.2
        elif ord(ch) >= 0x1100:
            w = 12.5                       # full-width scripts
        elif ch.isupper():
            w = 8.0
        elif ch.isdigit():
            w = 6.9
        else:
            w = 6.4
        used += w
        if used > px:
            # room for the ellipsis: drop characters until it fits
            cut = t[:i]
            while cut and used + 9.0 - w > px:
                used -= 6.9
                cut = cut[:-1]
            return cut.rstrip() + "…"
    return t


def _pct(v: float | None) -> str:
    """A share for markup ("<0.1%" must be escaped)."""
    return html.escape(fmt.share(v))


def _n(v: float) -> str:
    """A coordinate: finite, at most two decimals, no ``-0``."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        x = 0.0
    if not math.isfinite(x):
        x = 0.0
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "", "-") else s


def _f(v: object) -> float | None:
    if v is None:
        return None
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None


def _share(v: object) -> float:
    """A share in [0, 1]; anything else is 0."""
    x = _f(v)
    return 0.0 if x is None else min(max(x, 0.0), 1.0)


def _uid(uid: str) -> str:
    return _ID_UNSAFE.sub("-", str(uid)) or "chart"


def _open(uid: str, cls: str, w: float, h: float, title: str, desc: str,
          extra: str = "") -> str:
    u = _uid(uid)
    return (f'<svg class="chart {cls}" viewBox="0 0 {_n(w)} {_n(h)}"{extra} role="img" '
            f'aria-labelledby="{u}-t {u}-d"><title id="{u}-t">{_text(title, 300)}</title>'
            f'<desc id="{u}-d">{_text(desc, 1200)}</desc>')


def _empty(uid: str, cls: str, title: str, desc: str = NO_DATA) -> str:
    return _open(uid, cls, WIDTH, 24, title, desc) + "</svg>"


def _fits(text: str, width: float) -> bool:
    return len(text) * CHAR_W <= width


# -- histograms -------------------------------------------------------------------------------


@dataclass
class _Hist:
    """A histogram checked and cleaned: finite edges, non-negative shares, valid atoms."""

    edges: list[float]
    shares: list[float]
    log: bool
    atoms: list[Atom]
    median: float | None


def _clean_hist(h: Histogram, compact: bool) -> _Hist:
    edges = [_f(e) for e in (h.edges or [])]
    shares = [_share(s) for s in (h.shares or [])]
    n = min(len(edges) - 1, len(shares)) if edges else 0
    good: list[float] = []
    out_shares: list[float] = []
    if n > 0 and all(e is not None for e in edges[: n + 1]):
        good = [float(e) for e in edges[: n + 1] if e is not None]
        if any(b < a for a, b in zip(good, good[1:], strict=False)):
            good = []
        else:
            out_shares = shares[:n]
    log = h.scale == "log" and bool(good) and good[0] > 0
    if compact and len(out_shares) > 1:
        merged_edges = good[0::2]
        if len(out_shares) % 2:
            merged_edges.append(good[-1])
        out_shares = [sum(out_shares[i:i + 2]) for i in range(0, len(out_shares), 2)]
        good = merged_edges
    if not good:
        out_shares = []
    atoms = []
    for a in h.atoms or []:
        v, s = _f(getattr(a, "value", None)), _share(getattr(a, "share", 0.0))
        if v is not None and s > 0:
            atoms.append(Atom(value=v, share=s))
    return _Hist(good, out_shares, log, atoms, _quantile(h, 0.5))


def _quantile(h: Histogram, p: float) -> float | None:
    for q in h.quantiles or []:
        try:
            qp, qv = _f(q[0]), _f(q[1])
        except (IndexError, TypeError, KeyError):
            continue
        if qp is not None and qv is not None and abs(qp - p) < 1e-6:
            return qv
    return None


def has_data(chart: Histogram | Levels | None) -> bool:
    """Whether :func:`histogram` or :func:`levels` would draw any mark for ``chart``."""
    if chart is None:
        return False
    if isinstance(chart, Histogram):
        c = _clean_hist(chart, False)
        return any(s > 0 for s in c.shares) or bool(c.atoms)
    if isinstance(chart, Levels):
        return any(_share(b.share) > 0 for b in chart.bars or [])
    return False


def _span(h: Histogram) -> float | None:
    vals = [v for v in (_f(e) for e in h.edges or []) if v is not None]
    vals += [v for v in (_f(q[1]) for q in h.quantiles or [] if len(q) > 1) if v is not None]
    return max(vals) - min(vals) if vals else None


def _formatter(h: Histogram) -> Callable[[float | None], str]:
    span = _span(h)
    axis, unit = h.axis or "number", h.unit or ""
    return lambda v: fmt.axis_value(v, axis, unit, span=span)


def describe_histogram(h: Histogram | None) -> str:
    """One or two plain sentences describing the distribution: the median, the middle half,
    the tails, the point masses. Used as the chart's ``<desc>``."""
    if h is None:
        return NO_DATA
    c = _clean_hist(h, False)
    f = _formatter(h)
    q = {p: _quantile(h, p) for p in (0.05, 0.25, 0.5, 0.75, 0.95)}
    parts: list[str] = []
    if q[0.5] is not None:
        parts.append(f"Median {f(q[0.5])}")
    if q[0.25] is not None and q[0.75] is not None:
        parts.append(f"middle half from {f(q[0.25])} to {f(q[0.75])}")
    if q[0.05] is not None and q[0.95] is not None:
        parts.append(f"5% below {f(q[0.05])} and 5% above {f(q[0.95])}")
    sentences = []
    if parts:
        sentences.append("; ".join(parts) + ".")
    elif c.edges and any(s > 0 for s in c.shares):
        sentences.append(f"Values from {f(c.edges[0])} to {f(c.edges[-1])}.")
    if c.atoms:
        top = sorted(c.atoms, key=lambda a: -a.share)[:3]
        bits = [f"{fmt.share(a.share)} {'of values are ' if i == 0 else ''}exactly {f(a.value)}"
                for i, a in enumerate(top)]
        sentences.append(fmt.join(bits, 3) + ".")
    extra = []
    if c.log:
        extra.append("drawn on a log scale")
    if h.clipped:
        extra.append("the axis ends at the policy's clip points")
    if extra and sentences:
        sentences.append(extra[0][0].upper() + "; ".join(extra)[1:] + ".")
    return " ".join(sentences) if sentences else NO_DATA


def histogram(h: Histogram | None, *, uid: str, title: str, compact: bool = False,
              second: Histogram | None = None) -> str:
    """Bars for the binned part, rose lollipops (``atom``) for point masses, a triangle under
    the axis at the median and the two axis ends labelled.

    With ``second`` the two distributions share one x range: the first as bars, the second as
    a stepped outline (``second``) with its point masses as ``atom second``. ``compact`` merges
    pairs of bins, lowers the chart and drops the labels inside it. Without data: a small SVG
    with title and description and no marks (see :func:`has_data`).
    """
    if h is None and second is not None:
        h, second = second, None
    if h is None or not (has_data(h) or (second is not None and has_data(second))):
        return _empty(uid, "hist", title)
    a = _clean_hist(h, compact)
    b = _clean_hist(second, compact) if second is not None else None
    log = a.log and (b is None or b.log or not b.edges)

    def tr(v: float) -> float | None:
        if log:
            return math.log10(v) if v > 0 else None
        return v

    # x domain (transformed): edges and atoms of both
    dom: list[float] = []
    zero_slot = False
    for c in (a, b):
        if c is None:
            continue
        for v in [*(c.edges[:1] + c.edges[-1:]), *(x.value for x in c.atoms)]:
            t = tr(v)
            if t is None:
                zero_slot = True
            elif math.isfinite(t):
                dom.append(t)
    if not dom:
        dom = [0.0, 1.0]
    lo, hi = min(dom), max(dom)
    if hi - lo <= 0 or not math.isfinite(hi - lo):
        pad = 1.0 if log else max(abs(lo) * 0.1, 1.0)
        lo, hi = lo - pad, hi + pad

    pad_x = 6.0
    slot = 18.0 if zero_slot else 0.0
    x0, x1 = pad_x + slot, WIDTH - pad_x
    if compact:
        top_y, ph = 6.0, 40.0
    else:
        top_y, ph = (18.0 if a.atoms or (b and b.atoms) else 6.0), 64.0
    base = top_y + ph
    tick_y = base + (20.0 if compact else 22.0)
    height = tick_y + 4.0

    def X(v: float) -> float:
        t = tr(v)
        if t is None:
            return pad_x + slot / 2
        return x0 + (x1 - x0) * (t - lo) / (hi - lo)

    def heights(c: _Hist) -> list[float]:
        """Share per bin, rescaled to the first histogram's bin width so that bins of
        different widths compare (equal to the shares when there is one histogram)."""
        if not c.shares:
            return []
        ref_edges = a.edges if a.edges else c.edges
        ref = ((tr(ref_edges[-1]) or 0.0) - (tr(ref_edges[0]) or 0.0)) / max(len(ref_edges) - 1, 1)
        out = []
        for i, s in enumerate(c.shares):
            ta, tb = tr(c.edges[i]), tr(c.edges[i + 1])
            w = (tb - ta) if ta is not None and tb is not None else 0.0
            out.append(s * ref / w if w > 0 and ref > 0 else s)
        return out

    ha = heights(a)
    hb = heights(b) if b is not None else []
    peak = max([*ha, *hb, *(x.share for x in a.atoms), *((x.share for x in b.atoms) if b else [])],
               default=0.0)
    if peak <= 0:
        peak = 1.0

    f = _formatter(h)
    desc = describe_histogram(h)
    if second is not None:
        desc = f"First: {desc} Second: {describe_histogram(second)}"
    out = [_open(uid, "hist" + (" compact" if compact else ""), WIDTH, height, title, desc)]
    out.append(f'<line class="axis" x1="{_n(pad_x)}" x2="{_n(x1)}" '
               f'y1="{_n(base + 0.5)}" y2="{_n(base + 0.5)}"/>')

    # bars of the first
    for i, s in enumerate(a.shares):
        if s <= 0:
            continue
        xa, xb = X(a.edges[i]), X(a.edges[i + 1])
        gap = 1.5 if xb - xa > 3 else 0.0
        w = max(xb - xa - gap, 0.6)
        bh = max(ph * ha[i] / peak, 1.0)  # every non-empty bin stays visible
        rx = min(1.5, w / 2)
        out.append(f'<rect class="bar" x="{_n(xa + gap / 2)}" y="{_n(base - bh)}" '
                   f'width="{_n(w)}" height="{_n(bh)}" rx="{_n(rx)}"><title>'
                   f'{_text(f(a.edges[i]))} to {_text(f(a.edges[i + 1]))}: {_pct(s)}'
                   f'</title></rect>')

    # stepped outline of the second
    if b is not None and b.shares:
        d = [f"M{_n(X(b.edges[0]))} {_n(base)}"]
        for i, s in enumerate(b.shares):
            y = base - (ph * hb[i] / peak if s > 0 else 0.0)
            d.append(f"V{_n(y)}H{_n(X(b.edges[i + 1]))}")
        d.append(f"V{_n(base)}")
        out.append(f'<path class="second" d="{"".join(d)}"><title>second: '
                   f'{_text(f(b.edges[0]))} to {_text(f(b.edges[-1]))}</title></path>')

    # point masses
    r = 3.0 if compact else 3.5
    for c, cls in ((a, "atom"), (b, "atom second")):
        if c is None:
            continue
        for at in c.atoms:
            ax = X(at.value)
            ah = max(ph * at.share / peak, 3.0)
            out.append(f'<g class="{cls}"><title>exactly {_text(f(at.value))}: '
                       f'{_pct(at.share)}</title><line x1="{_n(ax)}" x2="{_n(ax)}" '
                       f'y1="{_n(base)}" y2="{_n(base - ah)}"/><circle cx="{_n(ax)}" '
                       f'cy="{_n(base - ah)}" r="{_n(r)}"/></g>')
    if a.atoms and not compact:
        big = max(a.atoms, key=lambda x: x.share)
        ax = X(big.value)
        label = f"exactly {f(big.value)}: {fmt.share(big.share)}"
        anchor = "start" if ax < WIDTH / 2 else "end"
        lx = ax - 4 if anchor == "start" else ax + 4
        out.append(f'<text class="lab atom-lab" x="{_n(lx)}" y="12" text-anchor="{anchor}">'
                   f'{_text(label, 40)}</text>')

    # medians
    for c, cls in ((a, "median"), (b, "median second")):
        if c is None or c.median is None:
            continue
        mx = min(max(X(c.median), pad_x), x1)
        out.append(f'<path class="{cls}" d="M{_n(mx)} {_n(base + 2)}l-3.5 6h7z"><title>median '
                   f'{_text(f(c.median))}</title></path>')

    # axis ends, scale note, median value
    lo_v = (10 ** lo) if log else lo
    hi_v = (10 ** hi) if log else hi
    left, right = f(lo_v), f(hi_v)
    if zero_slot:
        out.append(f'<text class="tick" x="{_n(pad_x + slot / 2 - 2)}" y="{_n(tick_y)}" '
                   f'text-anchor="middle">{_text(f(0.0))}</text>')
    out.append(f'<text class="tick" x="{_n(x0)}" y="{_n(tick_y)}">{_text(left, 24)}</text>')
    out.append(f'<text class="tick" x="{_n(x1)}" y="{_n(tick_y)}" text-anchor="end">'
               f'{_text(right, 24)}</text>')
    used_l = x0 + len(left) * CHAR_W
    used_r = x1 - len(right) * CHAR_W
    if log:
        note = "log scale"
        cx = (used_l + used_r) / 2
        if not compact and _fits(note, used_r - used_l - 12):
            out.append(f'<text class="tick" x="{_n(cx)}" y="{_n(tick_y)}" '
                       f'text-anchor="middle">{note}</text>')
    elif not compact and a.median is not None and b is None:
        med = f"median {f(a.median)}"
        wm = len(med) * CHAR_W
        mx = min(max(X(a.median), used_l + 8 + wm / 2), used_r - 8 - wm / 2)
        if used_r - used_l - 16 >= wm and abs(mx - X(a.median)) < 40:
            out.append(f'<text class="tick med" x="{_n(mx)}" y="{_n(tick_y)}" '
                       f'text-anchor="middle">{_text(med, 30)}</text>')
    out.append("</svg>")
    return "".join(out)


# -- levels -----------------------------------------------------------------------------------


def _fold(l: Levels, max_bars: int, compact: bool) -> list[Level]:  # noqa: E741
    """The bars to draw: at most ``max_bars`` levels (4 bars in all when compact), the surplus
    added to the rest bar, the pooled bar last."""
    plain: list[Level] = []
    rest: Level | None = None
    pooled: Level | None = None
    for bar in l.bars or []:
        s = _share(bar.share)
        if bar.kind == "rest":
            if rest is None:
                rest = Level(label=bar.label, share=s, kind="rest", count=bar.count)
            else:
                rest.share += s
                rest.count = (rest.count + bar.count
                              if rest.count is not None and bar.count is not None else None)
        elif bar.kind == "pooled":
            if pooled is None:
                pooled = Level(label=bar.label, share=s, kind="pooled", count=bar.count)
            else:
                pooled.share += s
        else:
            plain.append(Level(label=bar.label, share=s, kind="level", count=bar.count))
    limit = max(1, int(max_bars))
    if compact:
        room = 4 - (1 if pooled else 0)
        needs_rest = rest is not None or len(plain) > room
        limit = max(1, min(limit, room - (1 if needs_rest else 0)))
    if len(plain) > limit:
        order = sorted(range(len(plain)), key=lambda i: -plain[i].share)
        keep = set(order[:limit])
        surplus = [plain[i] for i in range(len(plain)) if i not in keep]
        kept = [plain[i] for i in range(len(plain)) if i in keep]
        if not l.ordered:
            kept.sort(key=lambda x: -x.share)
        add = sum(x.share for x in surplus)
        if rest is None:
            rest = Level(label="", share=add, kind="rest", count=len(surplus))
        else:
            rest.share += add
            rest.count = rest.count + len(surplus) if rest.count is not None else None
        plain = kept
    elif not l.ordered:
        plain.sort(key=lambda x: -x.share)
    bars = list(plain)
    if rest is not None:
        if rest.count is None and l.n_levels is not None:
            n = int(l.n_levels) - len(plain)
            rest.count = n if n > 0 else None
        rest.label = (fmt.plural(rest.count, "more value") if rest.count
                      else (rest.label or "other values"))
        bars.append(rest)
    if pooled is not None:
        pooled.label = "pooled rare values"
        bars.append(pooled)
    return bars


def describe_levels(l: Levels | None) -> str:  # noqa: E741
    """One sentence listing the largest values and their shares, then the rest and the pooled
    rare values: ``"CCNH 94%, CCNH/RHNS 5.1%, RHNS 0.5%; 1 rare value pooled (0.4%)."``"""
    if l is None or not has_data(l):
        return NO_DATA
    bars = _fold(l, 8, False)
    plain = [b for b in bars if b.kind == "level"]
    shown, hidden = plain[:5], plain[5:]
    bits = [f"{fmt.truncate(b.label, 40)} {fmt.share(b.share)}" for b in shown]
    rest = next((b for b in bars if b.kind == "rest"), None)
    if rest is not None or hidden:
        more = len(hidden) + ((rest.count or 0) if rest is not None else 0)
        other = sum(b.share for b in hidden) + (rest.share if rest is not None else 0.0)
        what = fmt.plural(more, "other value") if more else "other values"
        bits.append(f"{what} {fmt.share(other)}")
    text = ", ".join(bits)
    pooled = next((b for b in bars if b.kind == "pooled"), None)
    if pooled is not None:
        n = l.n_pooled
        what = f"{fmt.plural(n, 'rare value')} pooled" if n else "rare values pooled"
        text = f"{text}; {what}" if text else what[0].upper() + what[1:]
        text += f" ({fmt.share(pooled.share)})"
    note = " The labels are stand-in tokens." if l.stand_ins else ""
    return text + "." + note


def levels(l: Levels | None, *, uid: str, title: str, max_bars: int = 8,  # noqa: E741
           compact: bool = False) -> str:
    """Horizontal bars, largest first (or in value order when ``ordered``): the label on the
    left, the share right of the bar. Levels beyond ``max_bars`` are added to the ``rest`` bar;
    the ``pooled`` bar is always last. ``compact`` draws at most four bars. Without data: a
    small SVG with title and description and no marks (see :func:`has_data`)."""
    if l is None or not has_data(l):
        return _empty(uid, "levels", title)
    bars = _fold(l, max_bars, compact)
    row = 18.0 if compact else 20.0
    label_w = 118.0
    bx = label_w + 6
    bw = WIDTH - bx - 44
    height = len(bars) * row + 4
    peak = max((b.share for b in bars), default=0.0) or 1.0
    out = [_open(uid, "levels" + (" compact" if compact else ""), WIDTH, height, title,
                 describe_levels(l))]
    for i, b in enumerate(bars):
        y = 2 + i * row
        kind = "" if b.kind == "level" else f" {b.kind}"
        tip = f"{b.label}: {fmt.share(b.share)}"
        if b.kind == "pooled" and l.n_pooled:
            tip = f"pooled rare values ({fmt.plural(l.n_pooled, 'source value')}): " \
                  f"{fmt.share(b.share)}"
        out.append(f"<g><title>{_text(tip, 300)}</title>")
        out.append(f'<text class="lab{kind}" x="0" y="{_n(y + 12)}">'
                   f'{_text(_fit(b.label, label_w))}</text>')
        w = bw * b.share / peak
        if b.share > 0:
            w = max(w, 1.5)
            out.append(f'<rect class="bar{kind}" x="{_n(bx)}" y="{_n(y + 3)}" width="{_n(w)}" '
                       f'height="12" rx="2"/>')
        out.append(f'<text class="val" x="{_n(bx + w + 5)}" y="{_n(y + 13)}">'
                   f'{_pct(b.share)}</text></g>')
    out.append("</svg>")
    return "".join(out)


# -- two label distributions ------------------------------------------------------------------


@dataclass
class _Side:
    """One side of :func:`levels_pair`: plain levels by label, the rest and the pooled bucket."""

    shares: dict[str, float]
    order: list[str]
    rest: float
    rest_count: int | None
    pooled: float | None
    n_pooled: int | None
    stand_ins: bool
    ordered: bool


def _side(l: Levels | None) -> _Side | None:  # noqa: E741
    if l is None or not has_data(l):
        return None
    shares: dict[str, float] = {}
    order: list[str] = []
    rest, rest_count, pooled = 0.0, 0, None
    counted = True
    for bar in l.bars or []:
        s = _share(bar.share)
        if bar.kind == "rest":
            rest += s
            if bar.count is None:
                counted = False
            else:
                rest_count += max(int(bar.count), 0)
        elif bar.kind == "pooled":
            pooled = (pooled or 0.0) + s
        else:
            label = "" if bar.label is None else str(bar.label)
            if label not in shares:
                order.append(label)
                shares[label] = 0.0
            shares[label] += s
    if rest > 0 and not counted and l.n_levels is not None:
        n = int(l.n_levels) - len(shares)
        rest_count, counted = (n, True) if n > 0 else (0, False)
    return _Side(shares, order, rest, rest_count if counted and rest > 0 else None, pooled,
                 l.n_pooled, bool(l.stand_ins), bool(l.ordered))


def _as_profile(s: _Side | None) -> _Side | None:
    """Stand-in labels are not comparable between two fingerprints: the side as its sorted
    share profile, labelled by rank."""
    if s is None:
        return None
    vals = sorted(s.shares.values(), reverse=True)
    labels = [f"rank {i + 1}" for i in range(len(vals))]
    return _Side(dict(zip(labels, vals, strict=True)), labels, s.rest, s.rest_count, s.pooled,
                 s.n_pooled, s.stand_ins, True)


def _pair_rows(a: _Side | None, b: _Side | None, max_bars: int
               ) -> list[tuple[str, str, float | None, float | None]]:
    """``(kind, label, share in a, share in b)`` rows: the largest labels, the rest, pooled."""
    labels: list[str] = []
    seen: set[str] = set()
    for s in (a, b):
        for lab in s.order if s is not None else []:
            if lab not in seen:
                seen.add(lab)
                labels.append(lab)

    def get(s: _Side | None, lab: str) -> float | None:
        return None if s is None else s.shares.get(lab)

    both_ordered = all(s is None or s.ordered for s in (a, b))
    pos = {lab: i for i, lab in enumerate(labels)}
    by_size = sorted(labels, key=lambda x: (-max(get(a, x) or 0.0, get(b, x) or 0.0), pos[x]))
    limit = max(1, int(max_bars))
    keep = set(by_size[:limit])
    shown = [x for x in (labels if both_ordered else by_size) if x in keep]
    hidden = [x for x in labels if x not in keep]
    rows: list[tuple[str, str, float | None, float | None]] = [
        ("level", lab, get(a, lab), get(b, lab)) for lab in shown]
    rest_a = None if a is None else a.rest + sum(get(a, x) or 0.0 for x in hidden)
    rest_b = None if b is None else b.rest + sum(get(b, x) or 0.0 for x in hidden)
    if hidden or (rest_a or 0.0) > 0 or (rest_b or 0.0) > 0:
        extra = max((s.rest_count or 0) if s is not None else 0 for s in (a, b))
        n = len(hidden) + extra
        label = fmt.plural(n, "more value") if n else "other values"
        rows.append(("rest", label, rest_a, rest_b))
    if (a is not None and a.pooled is not None) or (b is not None and b.pooled is not None):
        rows.append(("pooled", "pooled rare values",
                     None if a is None else (a.pooled or 0.0),
                     None if b is None else (b.pooled or 0.0)))
    return rows


def describe_levels_pair(a: Levels | None, b: Levels | None) -> str:
    """The text alternative of :func:`levels_pair`: the three largest differences in words."""
    sa, sb = _side(a), _side(b)
    if sa is None and sb is None:
        return NO_DATA
    profile = (sa is not None and sa.stand_ins) or (sb is not None and sb.stand_ins)
    if profile:
        sa, sb = _as_profile(sa), _as_profile(sb)
    rows = _pair_rows(sa, sb, 10 ** 6)
    lead = ""
    if profile:
        lead = ("The labels are stand-in tokens, assigned independently in each fingerprint, so "
                "the two are compared by rank: the most common value of each, then the second "
                "most common, and so on. ")
    if sa is None or sb is None:
        only = "first" if sb is None else "second"
        return lead + f"Only the {only} fingerprint has values for this column."
    diffs = sorted(((abs((x or 0.0) - (y or 0.0)), lab, x, y) for _, lab, x, y in rows
                    if (x or 0.0) != (y or 0.0)), key=lambda t: -t[0])
    if not diffs:
        return lead + "The two distributions hold the same shares."
    bits = []
    for _, lab, x, y in diffs[:3]:
        fx = fmt.share(x) if x is not None else "none"
        fy = fmt.share(y) if y is not None else "none"
        bits.append(f"{fmt.truncate(lab, 40)} {fx} in the first and {fy} in the second")
    return lead + "Largest differences: " + "; ".join(bits) + "."


def levels_pair(a: Levels | None, b: Levels | None, *, uid: str, title: str, max_bars: int = 8,
                compact: bool = False) -> str:
    """Two label distributions on one chart: per label (the union of the two, ordered by the
    larger of its two shares, at most ``max_bars``; then the rest, then the pooled bucket) two
    thin bars, the first's filled (``bar``), the second's outlined (``bar second``), each with
    its share after it; "–" for a side without the label. With stand-in tokens on either side
    the labels are not comparable and the two sorted share profiles are drawn instead (rank 1,
    2, 3, ...). Without data: a small SVG with title and description and no marks."""
    sa, sb = _side(a), _side(b)
    if sa is None and sb is None:
        return _empty(uid, "levels pair", title)
    if (sa is not None and sa.stand_ins) or (sb is not None and sb.stand_ins):
        sa, sb = _as_profile(sa), _as_profile(sb)
    rows = _pair_rows(sa, sb, 3 if compact else max_bars)
    bar_h = 7.0 if compact else 8.0
    row = 30.0 if compact else 34.0
    label_w = 118.0
    bx = label_w + 6
    bw = WIDTH - bx - 44
    height = len(rows) * row + 2
    peak = max((v for _, _, x, y in rows for v in (x, y) if v is not None), default=0.0) or 1.0
    out = [_open(uid, "levels pair" + (" compact" if compact else ""), WIDTH, height, title,
                 describe_levels_pair(a, b))]
    for i, (kind, label, x, y) in enumerate(rows):
        top = 1 + i * row
        k = "" if kind == "level" else f" {kind}"
        tip = (f"{label}: first {fmt.share(x) if x is not None else '–'}, "
               f"second {fmt.share(y) if y is not None else '–'}")
        out.append(f"<g><title>{_text(tip, 300)}</title>")
        out.append(f'<text class="lab{k}" x="0" y="{_n(top + row / 2 + 3)}">'
                   f'{_text(_fit(label, label_w))}</text>')
        for j, (v, cls, vcls) in enumerate(((x, "bar", "val"), (y, "bar second", "val v2"))):
            by = top + 4 + j * (bar_h + 7)
            if v is None:
                out.append(f'<text class="{vcls}" x="{_n(bx)}" y="{_n(by + bar_h)}">–</text>')
                continue
            w = bw * v / peak
            if v > 0:
                w = max(w, 1.5)
                out.append(f'<rect class="{cls}{k}" x="{_n(bx)}" y="{_n(by)}" width="{_n(w)}" '
                           f'height="{_n(bar_h)}" rx="1.5"/>')
            out.append(f'<text class="{vcls}" x="{_n(bx + w + 5)}" y="{_n(by + bar_h)}">'
                       f'{_pct(v)}</text>')
        out.append("</g>")
    out.append("</svg>")
    return "".join(out)


# -- weekdays ---------------------------------------------------------------------------------

_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def weekdays(shares: Sequence[float] | None, *, uid: str, title: str) -> str:
    """Seven vertical bars, Monday first, the largest and smallest labelled with their share.
    Anything but seven numbers with a positive total gives the empty chart."""
    vals = [_share(s) for s in (shares or [])]
    if len(vals) != 7 or sum(vals) <= 0:
        return _empty(uid, "weekdays", title, "No weekday pattern to draw.")
    hi_i = max(range(7), key=lambda i: vals[i])
    lo_i = min(range(7), key=lambda i: vals[i])
    desc = (f"Most rows on {_DAY_NAMES[hi_i]} ({fmt.share(vals[hi_i])}), fewest on "
            f"{_DAY_NAMES[lo_i]} ({fmt.share(vals[lo_i])}).")
    top_y, ph = 18.0, 56.0
    base = top_y + ph
    height = base + 20
    slot = WIDTH / 7
    bw = 18.0
    peak = max(vals)
    out = [_open(uid, "weekdays", WIDTH, height, title, desc)]
    out.append(f'<line class="axis" x1="0" x2="{WIDTH}" y1="{_n(base + 0.5)}" '
               f'y2="{_n(base + 0.5)}"/>')
    for i, s in enumerate(vals):
        cx = slot * i + slot / 2
        bh = max(ph * s / peak, 1.0) if s > 0 else 0.0
        out.append(f"<g><title>{_DAY_NAMES[i]}: {_pct(s)}</title>")
        if bh:
            out.append(f'<rect class="bar" x="{_n(cx - bw / 2)}" y="{_n(base - bh)}" '
                       f'width="{_n(bw)}" height="{_n(bh)}" rx="2"/>')
        if i in (hi_i, lo_i):
            out.append(f'<text class="val" x="{_n(cx)}" y="{_n(base - bh - 4)}" '
                       f'text-anchor="middle">{_pct(s)}</text>')
        out.append(f'<text class="tick" x="{_n(cx)}" y="{_n(base + 16)}" '
                   f'text-anchor="middle">{_DAYS[i]}</text></g>')
    out.append("</svg>")
    return "".join(out)


def hours(shares: Sequence[float] | None, *, uid: str, title: str) -> str:
    """Twenty-four vertical bars, midnight first, a tick every six hours, the busiest hour
    labelled with its share. Anything but 24 numbers with a positive total gives the empty
    chart."""
    vals = [_share(s) for s in (shares or [])]
    if len(vals) != 24 or sum(vals) <= 0:
        return _empty(uid, "hours", title, "No time-of-day shape to draw.")
    hi_i = max(range(24), key=lambda i: vals[i])
    lo_i = min(range(24), key=lambda i: vals[i])
    desc = (f"Busiest hour {hi_i:02d}:00 ({fmt.share(vals[hi_i])}), quietest "
            f"{lo_i:02d}:00 ({fmt.share(vals[lo_i])}).")
    top_y, ph = 18.0, 56.0
    base = top_y + ph
    height = base + 20
    slot = WIDTH / 24
    bw = max(slot - 3.0, 2.0)
    peak = max(vals)
    out = [_open(uid, "hours", WIDTH, height, title, desc)]
    out.append(f'<line class="axis" x1="0" x2="{WIDTH}" y1="{_n(base + 0.5)}" '
               f'y2="{_n(base + 0.5)}"/>')
    for i, s in enumerate(vals):
        cx = slot * i + slot / 2
        bh = max(ph * s / peak, 1.0) if s > 0 else 0.0
        out.append(f"<g><title>{i:02d}:00 to {i:02d}:59: {_pct(s)}</title>")
        if bh:
            out.append(f'<rect class="bar" x="{_n(cx - bw / 2)}" y="{_n(base - bh)}" '
                       f'width="{_n(bw)}" height="{_n(bh)}" rx="1"/>')
        if i == hi_i:
            out.append(f'<text class="val" x="{_n(cx)}" y="{_n(base - bh - 4)}" '
                       f'text-anchor="middle">{_pct(s)}</text>')
        if i % 6 == 0:
            out.append(f'<text class="tick" x="{_n(slot * i)}" y="{_n(base + 16)}" '
                       f'text-anchor="start">{i:02d}:00</text>')
        out.append("</g>")
    out.append("</svg>")
    return "".join(out)


# -- matrix -----------------------------------------------------------------------------------

#: largest viewBox width of the matrix (narrower when it has few columns)
MATRIX_W = 600
MATRIX_MAX = 24
_LABEL_CHARS = 18


def _href(hrefs: Mapping[str, str] | None, name: str) -> str | None:
    if not hrefs:
        return None
    h = hrefs.get(name)
    return h if isinstance(h, str) and h.startswith("#") else None


def matrix(m: Matrix | None, *, uid: str, title: str,
           hrefs: Mapping[str, str] | None = None) -> str:
    """The lower triangle of a symmetric matrix of association strengths: one ``cell`` per
    pair, its ``fill-opacity`` one of five steps of the strength (the stylesheet sets the hue);
    a strength that is not a number is a ``cell none``. Row labels on the left, column labels
    along the bottom at 45 degrees, linked when ``hrefs`` gives an anchor. At most 24 columns.
    """
    cols = [str(c) for c in (m.columns if m is not None else [])][:MATRIX_MAX]
    n = len(cols)
    if n < 2:
        return _empty(uid, "matrix", title, "No pairs to draw.")
    vals = m.values if m is not None else []

    def val(i: int, j: int) -> float | None:
        try:
            v = _f(vals[i][j])
        except (IndexError, TypeError, KeyError):
            v = None
        return None if v is None else min(max(abs(v), 0.0), 1.0)

    label_w = _LABEL_CHARS * CHAR_W + 8
    cell = min(28.0, max(12.0, (MATRIX_W - label_w - 90) / (n - 1)))
    width = min(float(MATRIX_W), label_w + (n - 1) * cell + 90)
    top = 4.0
    grid_h = (n - 1) * cell
    height = top + grid_h + _LABEL_CHARS * CHAR_W * 0.75 + 16
    best: tuple[float, str, str] | None = None
    cells = []
    for i in range(1, n):
        for j in range(i):
            v = val(i, j)
            x = label_w + j * cell
            y = top + (i - 1) * cell
            if v is None:
                cells.append(f'<rect class="cell none" x="{_n(x + 1)}" y="{_n(y + 1)}" '
                             f'width="{_n(cell - 2)}" height="{_n(cell - 2)}" rx="1.5"><title>'
                             f'{_text(cols[i], 60)} and {_text(cols[j], 60)}: not measured'
                             f'</title></rect>')
                continue
            if best is None or v > best[0]:
                best = (v, cols[i], cols[j])
            step = min(4, int(v * 5)) + 1
            cells.append(f'<rect class="cell" x="{_n(x + 1)}" y="{_n(y + 1)}" '
                         f'width="{_n(cell - 2)}" height="{_n(cell - 2)}" rx="1.5" '
                         f'fill-opacity="{step / 5:.1f}"><title>{_text(cols[i], 60)} and '
                         f'{_text(cols[j], 60)}: {v:.2f}</title></rect>')
    desc = f"Association strengths of {n} columns, {n * (n - 1) // 2} pairs."
    if best is not None:
        desc += (f" The strongest is between {fmt.truncate(best[1], 60)} and "
                 f"{fmt.truncate(best[2], 60)} ({best[0]:.2f}).")
    out = [_open(uid, "matrix", width, height, title, desc), *cells]

    def label(name: str, body: str) -> str:
        link = _href(hrefs, name)
        return f'<a href="{_text(link)}">{body}</a>' if link else body

    for i in range(1, n):
        y = top + (i - 1) * cell + cell / 2 + 4
        out.append(label(cols[i], f'<text class="lab" x="{_n(label_w - 6)}" y="{_n(y)}" '
                                  f'text-anchor="end"><title>{_text(cols[i], 300)}</title>'
                                  f'{_text(cols[i], _LABEL_CHARS)}</text>'))
    ly = top + grid_h + 10
    for j in range(n - 1):
        x = label_w + j * cell + cell / 2 + 4
        out.append(label(cols[j], f'<text class="lab" x="{_n(x)}" y="{_n(ly)}" '
                                  f'text-anchor="end" transform="rotate(-45 {_n(x)} {_n(ly)})">'
                                  f'<title>{_text(cols[j], 300)}</title>'
                                  f'{_text(cols[j], _LABEL_CHARS)}</text>'))
    out.append("</svg>")
    return "".join(out)


# -- column strip -----------------------------------------------------------------------------


def strip(cells: Sequence[StripCell] | None, *, uid: str, title: str) -> str:
    """One cell per column across a fixed viewBox (stretched to the page width with
    ``preserveAspectRatio="none"``): a ``track``, an ``on`` or ``off`` bar as tall as the share
    of rows that hold a value, a ``flag`` dot under a flagged column, each cell a link with a
    tooltip. Cells lose their gap below about 1.2 units each, so 2,000 columns stay readable.
    """
    items = list(cells or [])
    n = len(items)
    extra = ' preserveAspectRatio="none"'
    if n == 0:
        return _open(uid, "strip", STRIP_W, STRIP_H, title, "No columns.", extra) + "</svg>"
    cw = STRIP_W / n
    gap = 1.0 if cw >= 4 else (0.3 * cw if cw >= 1.2 else 0.0)
    w = max(cw - gap, 0.01)
    track_h = 40.0
    filled = [c for c in items if _f(c.present) is not None and _share(c.present) < 1]
    off = sum(1 for c in items if c.state == "off")
    flagged = sum(1 for c in items if c.flagged)
    desc_bits = [f"{fmt.plural(n, 'column')}",
                 f"{fmt.plural(len(filled), 'column')} with empty cells"]
    if off:
        desc_bits.append(f"{off} not modeled")
    if flagged:
        desc_bits.append(f"{flagged} with an alert")
    out = [_open(uid, "strip", STRIP_W, STRIP_H, title, ", ".join(desc_bits) + ".", extra)]
    for i, c in enumerate(items):
        x = i * cw + gap / 2
        p = _f(c.present)
        tip = _text(c.name, 80)
        if p is None:
            tip += ": emptiness not recorded"
        else:
            tip += f": {_pct(1 - _share(p))} empty"
        if c.state == "off":
            tip += ", not modeled"
        if c.flagged:
            tip += ", has an alert"
        href = c.href if isinstance(c.href, str) and c.href.startswith("#") else ""
        open_tag, close_tag = (f'<a href="{_text(href)}">', "</a>") if href else ("<g>", "</g>")
        body = (f'{open_tag}<title>{tip}</title><rect class="track" x="{_n(x)}" y="2" '
                f'width="{_n(w)}" height="{_n(track_h)}"/>')
        if p is not None and _share(p) > 0:
            hgt = track_h * _share(p)
            state = "off" if c.state == "off" else "on"
            body += (f'<rect class="{state}" x="{_n(x)}" y="{_n(2 + track_h - hgt)}" '
                     f'width="{_n(w)}" height="{_n(hgt)}"/>')
        if c.flagged:
            body += f'<circle class="flag" cx="{_n(i * cw + cw / 2)}" cy="49" r="2.4"/>'
        out.append(body + close_tag)
    out.append("</svg>")
    return "".join(out)


# -- parts of a total -------------------------------------------------------------------------


def parts(labels: Sequence[str] | None, shares: Sequence[float] | None, *, uid: str,
          title: str) -> str:
    """One thin segmented bar (8 units high) of a total's parts, with 2-unit gaps, each
    segment a ``seg a`` or ``seg b`` in turn, with a tooltip. Shares adding up to less than 1
    leave the remainder of the ``track`` empty; more than 1 is rescaled."""
    labs = [str(x) for x in (labels or [])]
    vals = [_share(s) for s in (shares or [])][: len(labs)]
    total = sum(vals)
    height = 8.0
    if not vals or total <= 0:
        return _open(uid, "parts", WIDTH, height, title, "No parts to draw.") + "</svg>"
    scale = WIDTH / max(total, 1.0)
    desc = "; ".join(f"{fmt.truncate(lab, 40)} {fmt.share(v / max(total, 1.0))}"
                     for lab, v in zip(labs, vals, strict=False) if v > 0)
    out = [_open(uid, "parts", WIDTH, height, title, desc + ".")]
    out.append(f'<rect class="track" x="0" y="0" width="{WIDTH}" height="{_n(height)}" rx="2"/>')
    x = 0.0
    k = 0
    for lab, v in zip(labs, vals, strict=False):
        if v <= 0:
            continue
        w = v * scale
        gap_l = 1.0 if x > 0 else 0.0
        gap_r = 1.0 if x + w < WIDTH - 0.01 else 0.0
        sw = max(w - gap_l - gap_r, 0.5)
        cls = "seg a" if k % 2 == 0 else "seg b"
        out.append(f'<rect class="{cls}" x="{_n(x + gap_l)}" y="0" width="{_n(sw)}" '
                   f'height="{_n(height)}" rx="2"><title>{_text(lab, 120)}: '
                   f'{_pct(v / max(total, 1.0))}</title></rect>')
        x += w
        k += 1
    out.append("</svg>")
    return "".join(out)


__all__ = [
    "NO_DATA", "StripCell", "describe_histogram", "describe_levels", "has_data", "histogram",
    "hours",
    "levels", "matrix", "parts", "strip", "weekdays",
]
