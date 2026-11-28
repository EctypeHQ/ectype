"""What is worth saying about a fingerprint: alerts, the overview paragraph, the terminal
summary (ADR-0016).

Works on a :class:`~ectype.reporting.view.ReportView` only: standard library, no engine
knowledge. Every rule's threshold is in :data:`THRESHOLDS`.

An :class:`Alert` message is one sentence. When the alert concerns columns, the message holds
the placeholder ``{cols}`` exactly once, where the renderer puts the linked column names (the
renderer should substitute it with ``str.replace``, not ``str.format``, and only when
``columns`` is not empty: engine warnings are carried verbatim and may hold braces).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from ectype.reporting import fmt
from ectype.reporting.view import HANDLINGS, ColumnView, ReportView

PLACEHOLDER = "{cols}"

THRESHOLDS: dict[str, float] = {
    # missing share at or above which a column is "nearly empty" (act)
    "nearly_empty": 0.95,
    # missing share at or above which a column is "mostly empty" (note), below nearly_empty
    "mostly_empty": 0.5,
    # association strength at or above which two columns are near duplicates
    "near_duplicate": 0.98,
    # near-duplicate pairs listed one by one before the rest are counted
    "max_near_duplicates": 10,
    # engine warnings listed one by one before the rest are counted
    "max_engine_warnings": 8,
    # share of the largest level at or above which one value dominates a column
    "dominant_value": 0.95,
    # share of a point mass at 0 at or above which a column is zero-heavy
    "zero_heavy": 0.5,
    # (p95 - p50) / (p50 - p05), or the mirror ratio, at or above which a column is skewed
    "skew_ratio": 8.0,
    # a point mass is a likely placeholder when it holds at least this share of the rows ...
    "sentinel_share": 0.01,
    # ... and lies at least this many times the width of the other values away from them
    "sentinel_gap": 1.0,
    # share of rows in the pooled bucket at or above which pooling is heavy
    "pooled_heavy": 0.2,
    # confidence of the inferred type and role below which it is low
    "low_confidence": 0.7,
}

#: kinds in the order they are listed ("act" kinds first)
ACT_KINDS = ("sensitive", "left_out", "personal", "unread", "engine_warning", "nearly_empty")
NOTE_KINDS = ("near_duplicate", "mostly_empty", "constant", "key", "exceptions",
              "dominant_value", "sentinel", "zero_heavy", "skew", "pooled_heavy", "coarse",
              "low_confidence", "uncharted")

#: measures that treat two columns alike, so that a strength near 1 means "the same information"
SYMMETRIC = ("spearman", "cramers_v")
KINDS = ACT_KINDS + NOTE_KINDS


@dataclass
class Alert:
    """One finding. ``severity`` is ``"act"`` (worth acting on) or ``"note"``."""

    kind: str
    severity: str
    columns: list[str] = field(default_factory=list)
    message: str = ""
    advice: str = ""

    @property
    def text(self) -> str:
        """The finished sentence: :attr:`message` with the column names in place."""
        return render_message(self)


# -- helpers ----------------------------------------------------------------------------------


def _num(x: object) -> float | None:
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def _is(n: int, one: str = "is", many: str = "are") -> str:
    return one if n == 1 else many


def _safe(text: object) -> str:
    """Untrusted vocabulary put into a message: no braces, so ``{cols}`` stays unique."""
    return str(text).replace("{", "(").replace("}", ")")


def _as_sentence(text: str) -> str:
    """An engine warning as a sentence: its words untouched, a capital first, a full stop last."""
    t = text.strip()
    if not t:
        return t
    t = t[0].upper() + t[1:]
    return t if t[-1] in ".!?:" else t + "."


def _unique(names: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _sorted_by_index(view: ReportView, names: Iterable[str]) -> list[str]:
    pos = {c.name: i for i, c in enumerate(view.columns)}
    idx = {c.name: c.index for c in view.columns}
    unique = _unique(names)
    return sorted(unique, key=lambda n: (idx.get(n, 10**9), pos.get(n, 10**9)))


def _group(view: ReportView, kind: str, severity: str, names: Iterable[str], one: str,
           many: str, advice: str = "") -> list[Alert]:
    cols = _sorted_by_index(view, names)
    if not cols:
        return []
    return [Alert(kind, severity, cols, one if len(cols) == 1 else many, advice)]


def _quantile(c: ColumnView, p: float) -> float | None:
    if c.histogram is None:
        return None
    for q in c.histogram.quantiles or []:
        try:
            qp, qv = _num(q[0]), _num(q[1])
        except (IndexError, TypeError):
            continue
        if qp is not None and qv is not None and abs(qp - p) < 1e-6:
            return qv
    return None


def _sentinel(c: ColumnView) -> tuple[float, float] | None:
    """``(value, share)`` of the point mass that lies far outside the column's other values
    (the largest such), or ``None``. "Far" is at least ``sentinel_gap`` times the width of the
    range the other values occupy: -9.99 beside values between 0 and 2, 9999 beside ages."""
    h = c.histogram
    if h is None or h.axis not in ("number", "date") or not h.atoms:
        return None
    edges = [_num(e) for e in h.edges or []]
    shares = [_num(x) or 0.0 for x in h.shares or []]
    held = [i for i, x in enumerate(shares) if x > 0 and i + 1 < len(edges)]
    if not held:
        return None
    lo, hi = edges[held[0]], edges[held[-1] + 1]
    if lo is None or hi is None or not hi > lo:
        return None
    best: tuple[float, float] | None = None
    for a in h.atoms:
        val, share = _num(a.value), _num(a.share)
        if val is None or share is None or share < THRESHOLDS["sentinel_share"] or val == 0:
            continue                         # an exact 0 is a value in its own right
        gap = lo - val if val < lo else val - hi
        if gap >= THRESHOLDS["sentinel_gap"] * (hi - lo) and (best is None or share > best[1]):
            best = (val, share)
    return best


def _skewed(c: ColumnView) -> bool:
    h = c.histogram
    if h is None or _sentinel(c) is not None:      # the far value is the story, not a tail
        return False
    if h.scale == "log":
        return True
    p05, p50, p95 = _quantile(c, 0.05), _quantile(c, 0.5), _quantile(c, 0.95)
    if p05 is None or p50 is None or p95 is None:
        return False
    r = THRESHOLDS["skew_ratio"]
    return (p50 > p05 and (p95 - p50) >= r * (p50 - p05)) or (
        p95 > p50 and (p50 - p05) >= r * (p95 - p50))


def _pooled_share(view: ReportView, c: ColumnView) -> float:
    shares: list[float] = []
    if c.levels is not None:
        shares.append(_num(c.levels.pooled_share) or 0.0)
        shares += [_num(b.share) or 0.0 for b in c.levels.bars or [] if b.kind == "pooled"]
    shares += [_num(p.share) or 0.0 for p in view.privacy.pooled if p.column == c.name]
    return max(shares, default=0.0)


# -- alerts -----------------------------------------------------------------------------------


def alerts(view: ReportView) -> list[Alert]:
    """The alerts of a view: "act" first, then notes, kinds in the order of :data:`KINDS`,
    each kind's alerts by column index. Columns that share a finding share one alert, except
    where the message needs a number of its own (near duplicates, exceptions)."""
    t = THRESHOLDS
    cols = list(view.columns)
    out: list[Alert] = []

    if view.privacy.sensitive:
        out.append(Alert("sensitive", "act", [],
                         "The policy marks this fingerprint as sensitive: it and this page hold "
                         "finer detail than usual.",
                         "Share the page only with people who may see the fingerprint."))

    out += _group(view, "left_out", "act",
                  [c.name for c in cols if c.handling == "excluded"],
                  "{cols} was left out of the model: nothing of its values is in the "
                  "fingerprint, so this page cannot describe it.",
                  "{cols} were left out of the model: nothing of their values is in the "
                  "fingerprint, so this page cannot describe them.")

    personal = [c.name for c in cols if c.handling == "pseudonym"]
    personal += [p.column for p in view.privacy.personal if p.handling == "pseudonym"]
    out += _group(view, "personal", "act", personal,
                  "{cols} looks personal: its values are replaced by stand-in tokens.",
                  "{cols} look personal: their values are replaced by stand-in tokens.",
                  "Check that this is intended; to keep the real values, override the role "
                  "to feature.")

    unread = view.all_unread()
    if unread:
        n = len(unread)
        out.append(Alert("unread", "act", [],
                         f"{fmt.plural(n, 'item')} in this fingerprint {_is(n)} not described "
                         "by this version of the report.",
                         "They are listed under What this page does not describe."))

    warns = [str(w) for w in view.privacy.warnings]
    cap = int(t["max_engine_warnings"])
    quoted = "A warning the engine gave when it fitted the table, quoted as written."
    out += [Alert("engine_warning", "act", [], _as_sentence(w), quoted) for w in warns[:cap]]
    if len(warns) > cap:
        more = len(warns) - cap
        out.append(Alert("engine_warning", "act", [],
                         f"The engine gave {fmt.plural(more, 'more warning')}, listed in the "
                         "privacy section."))

    def missing(c: ColumnView) -> float | None:
        return _num(c.missing)

    pct_ne = fmt.share(t["nearly_empty"])
    out += _group(view, "nearly_empty", "act",
                  [c.name for c in cols if (missing(c) or 0.0) >= t["nearly_empty"]],
                  f"{{cols}} is empty in {pct_ne} or more of rows.",
                  f"{{cols}} are empty in {pct_ne} or more of rows.",
                  "Check whether these columns are worth keeping.")

    # columns that carry the same information: one alert per group the adapter formed, and
    # one per remaining pair (a view without groups, or a pair across two groups)
    dup: list[tuple[list[str], float | None, str]] = []
    grouped: set[str] = set()
    for grp in view.relationships.groups or []:
        names = _unique(grp.columns or [])
        if len(names) >= 2 and not grp.explained_by:
            dup.append((names, _num(grp.weakest), grp.measure))
        grouped.update(names)
    for p in view.relationships.pairs:
        if ((_num(p.strength) or 0.0) >= t["near_duplicate"] and not p.explained_by
                and p.measure in SYMMETRIC and p.a_group is None and p.b_group is None
                and not (p.a in grouped and p.b in grouped)):
            dup.append((_unique([p.a, p.b]), _num(p.strength), p.measure))
    dcap = int(t["max_near_duplicates"])
    for names, strength, raw in dup[:dcap]:
        measure = _safe(fmt.measure_label(raw)) if raw else "strength"
        if strength is not None:
            strength = math.floor(strength * 100) / 100      # "at least": never rounded up
        if len(names) == 2:
            detail = f" ({measure} {strength:.2f})" if strength is not None else ""
        else:
            detail = (f" ({measure} of at least {strength:.2f} between any two)"
                      if strength is not None else "")
        out.append(Alert("near_duplicate", "note", names,
                         f"{{cols}} move together almost exactly{detail}.",
                         "Check whether the table needs all of them, or whether one is "
                         "computed from another."))
    if len(dup) > dcap:
        more = len(dup) - dcap
        out.append(Alert("near_duplicate", "note", [],
                         f"{fmt.plural(more, 'more group')} of columns "
                         f"{_is(more, 'moves', 'move')} together almost exactly."))

    # -- notes --
    pct_me = fmt.share(t["mostly_empty"])
    out += _group(view, "mostly_empty", "note",
                  [c.name for c in cols
                   if t["mostly_empty"] <= (missing(c) or 0.0) < t["nearly_empty"]],
                  f"{{cols}} is empty in more than {pct_me} of rows.",
                  f"{{cols}} are empty in more than {pct_me} of rows.")
    out += _group(view, "constant", "note", [c.name for c in cols if c.handling == "constant"],
                  "{cols} holds a single value.", "{cols} each hold a single value.")
    out += _group(view, "key", "note",
                  [c.name for c in cols if c.handling in ("identifier", "reference")],
                  "{cols} is a key: its values are regenerated, never copied.",
                  "{cols} are keys: their values are regenerated, never copied.")

    exc: list[tuple[str, float, str]] = []
    s = view.structure
    for comp in s.computed:
        exc.append((comp.column, _num(comp.exceptions) or 0.0,
                    "{cols} does not follow the rule that computes it in"))
    seen_sums: dict[str, int] = {}
    for sr in s.sums:
        seen_sums[sr.total or ""] = seen_sums.get(sr.total or "", 0) + 1
    for o in s.orderings:
        if not o.signed:
            exc.append((o.target, _num(o.exceptions) or 0.0, "{cols} breaks its ordering in"))
    for sr in s.sums:
        name = sr.total or (sr.parts[0] if sr.parts else "")
        which = ""
        if seen_sums.get(sr.total or "", 0) > 1 and sr.parts:      # say which of its sums
            which = f" ({_safe(fmt.join(list(sr.parts), 2))})"
        exc.append((name, _num(sr.exceptions) or 0.0,
                    f"{{cols}} does not equal the sum of its "
                    f"{fmt.plural(len(sr.parts or []), 'part')}{which} in"))
    for g in s.entities:
        for a in g.attributes:
            key = f" for its {_safe(g.key)}" if g.key else ""
            exc.append((a.column, _num(a.exceptions) or 0.0,
                        f"{{cols}} differs from the usual value{key} in"))
    order = {n: i for i, n in enumerate(_sorted_by_index(view, [e[0] for e in exc]))}
    for name, share, text in sorted((e for e in exc if e[1] > 0 and e[0]),
                                    key=lambda e: order.get(e[0], 10**9)):
        out.append(Alert("exceptions", "note", [name],
                         f"{text} {fmt.share(share)} of source rows; the fingerprint does "
                         "not keep these exceptions."))

    def dominant(c: ColumnView) -> bool:
        if c.levels is None:
            return False
        top = max((_num(b.share) or 0.0 for b in c.levels.bars or [] if b.kind == "level"),
                  default=0.0)
        return top >= t["dominant_value"]

    pct_dv = fmt.share(t["dominant_value"])
    out += _group(view, "dominant_value", "note", [c.name for c in cols if dominant(c)],
                  f"One value holds {pct_dv} or more of the rows of {{cols}}.",
                  f"In each of {{cols}}, one value holds {pct_dv} or more of the rows.")

    far = [(c, x) for c in cols for x in [_sentinel(c)] if x is not None]
    advice = ("A value like this is often a placeholder for a missing value. If it is, treat "
              "it as empty before analysing the column.")
    if len(far) <= 3:
        for c, (val, share) in far:
            h = c.histogram
            shown = fmt.axis_value(val, h.axis, h.unit) if h is not None else fmt.number(val)
            out.append(Alert("sentinel", "note", [c.name],
                             f"{{cols}} is exactly {shown} in {fmt.share(share)} of rows, far "
                             "outside its other values.", advice))
    else:
        out += _group(view, "sentinel", "note", [c.name for c, _ in far], "",
                      "{cols} each hold one exact value far outside their other values; "
                      "each column's chart marks it.",
                      "Values like these are often placeholders for a missing value. If they "
                      "are, treat them as empty before analysing the columns.")

    def zero_heavy(c: ColumnView) -> bool:
        return c.histogram is not None and any(
            _num(a.value) == 0 and (_num(a.share) or 0.0) >= t["zero_heavy"]
            for a in c.histogram.atoms or [])

    out += _group(view, "zero_heavy", "note", [c.name for c in cols if zero_heavy(c)],
                  "Half or more of the values of {cols} are exactly 0.",
                  "Half or more of the values of each of {cols} are exactly 0.")
    out += _group(view, "skew", "note", [c.name for c in cols if _skewed(c)],
                  "{cols} has a long tail: a few values lie far from the rest.",
                  "{cols} have long tails: a few values lie far from the rest.",
                  "Read them by their median and quantiles rather than the mean.")
    pct_ph = fmt.share(t["pooled_heavy"])
    out += _group(view, "pooled_heavy", "note",
                  [c.name for c in cols if _pooled_share(view, c) >= t["pooled_heavy"]],
                  f"{pct_ph} or more of the rows of {{cols}} are in the pooled bucket of rare "
                  "values.",
                  f"{pct_ph} or more of the rows of each of {{cols}} are in the pooled bucket "
                  "of rare values.")
    out += _group(view, "coarse", "note", view.privacy.coarse_columns,
                  "{cols} is stored as a mean and spread only.",
                  "{cols} are stored as a mean and spread only.")
    out += _group(view, "low_confidence", "note",
                  [c.name for c in cols if not c.overridden and c.confidence is not None
                   and (_num(c.confidence) or 0.0) < t["low_confidence"]],
                  "The type or role of {cols} was inferred with low confidence.",
                  "The types or roles of {cols} were inferred with low confidence.",
                  "An override sets a type or role the engine guessed wrong.")
    out += _group(view, "uncharted", "note",
                  [c.name for c in cols
                   if c.handling == "unknown" or c.handling not in HANDLINGS or c.chart_note],
                  "{cols} is not fully described by this version of the report.",
                  "{cols} are not fully described by this version of the report.",
                  "The column card says what is missing.")

    rank = {k: i for i, k in enumerate(KINDS)}
    sev = {"act": 0, "note": 1}
    return sorted(out, key=lambda a: (sev.get(a.severity, 2), rank.get(a.kind, len(KINDS))))


def headline(alerts: Sequence[Alert], limit: int = 6) -> list[Alert]:
    """The alerts for the top of the page: "act" first, then notes, at most ``limit``, and one
    alert of every kind before a second of any kind, so one busy kind cannot fill the list."""
    acts = [a for a in alerts if a.severity == "act"]
    notes = [a for a in alerts if a.severity != "act"]
    ordered = acts + notes
    first: list[Alert] = []      # one alert of each kind before a second of any
    seen: set[str] = set()
    for a in ordered:
        if a.kind not in seen:
            seen.add(a.kind)
            first.append(a)
    rest = [a for a in ordered if not any(a is f for f in first)]
    picked = (first + rest)[: max(0, int(limit))]
    return [a for a in ordered if any(a is x for x in picked)]


def render_message(alert: Alert, limit: int = 3) -> str:
    """The message as plain text, with the column names joined in place of ``{cols}``."""
    if not alert.columns:
        return alert.message
    return alert.message.replace(PLACEHOLDER, fmt.join(alert.columns, limit), 1)


# -- overview ---------------------------------------------------------------------------------

_TYPE_WORDS = {
    "discrete": ("whole number", "whole numbers"),
    "continuous": ("decimal number", "decimal numbers"),
    "categorical": ("category", "categories"),
    "boolean": ("yes/no flag", "yes/no flags"),
    "date": ("date", "dates"),
    "datetime": ("timestamp", "timestamps"),
    "string": ("structured text column", "structured text columns"),
    "text": ("free text column", "free text columns"),
}


def _and(items: Sequence[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f" and {items[-1]}"


def _count(n: int, one: str, many: str) -> str:
    return f"{fmt.count(n)} {one if n == 1 else many}"


def overview(view: ReportView) -> list[str]:
    """The "what was found" paragraph: two to five short sentences built from the view."""
    cols = list(view.columns)
    n_cols = view.overview.columns if view.overview.columns else len(cols)
    rows = view.overview.rows
    if not cols and not n_cols:
        return ["This fingerprint describes no columns."]

    # 1. size and types
    counts: dict[str, int] = {}
    for c in cols:
        key = "date" if c.logical_type == "datetime" and c.is_date else (c.logical_type or "")
        counts[key] = counts.get(key, 0) + 1
    order = list(_TYPE_WORDS)
    kinds = sorted(counts, key=lambda k: (-counts[k], order.index(k) if k in order else 99, k))
    bits = []
    for k in kinds:
        n = counts[k]
        if k in _TYPE_WORDS:
            bits.append(_count(n, *_TYPE_WORDS[k]))
        elif k:
            bits.append(f"{_count(n, 'column', 'columns')} of type {k}")
        else:
            bits.append(f"{_count(n, 'column', 'columns')} of unrecorded type")
    size = (f"A table of {_count(rows, 'row', 'rows')} and {_count(n_cols, 'column', 'columns')}"
            if rows is not None else f"A table of {_count(n_cols, 'column', 'columns')}")
    first = size + (": " + fmt.join(bits, limit=len(bits)) if bits else "") + "."
    out = [first]

    # 2. structure
    s = view.structure
    found = []
    if s.sums:
        found.append(_count(len(s.sums), "total that adds up from its parts",
                            "totals that add up from their parts"))
    if s.entities:
        found.append(_count(len(s.entities), "entity whose attributes follow its key",
                            "entities whose attributes follow their keys"))
    if s.computed:
        found.append(_count(len(s.computed), "column computed from another",
                            "columns computed from others"))
    if s.orderings:
        found.append(_count(len(s.orderings), "pair of columns kept in order",
                            "pairs of columns kept in order"))
    if s.weekly:
        found.append(_count(len(s.weekly), "date column with a weekly pattern",
                            "date columns with a weekly pattern"))
    if s.confirmed:
        found.append(_count(len(s.confirmed), "confirmed rule", "confirmed rules"))
    if found:
        out.append(f"The engine found {_and(found)}.")

    # 3. privacy handling
    stand_ins = len(_unique([c.name for c in cols if c.handling == "pseudonym"]
                            + [p.column for p in view.privacy.personal
                               if p.handling == "pseudonym"]))
    left = [c for c in cols if c.handling == "excluded"]
    keys = [c for c in cols if c.handling in ("identifier", "reference")]
    priv = []
    if stand_ins:
        priv.append("shows " + _count(stand_ins, "personal-looking column",
                                      "personal-looking columns") + " as stand-in tokens")
    if keys:
        priv.append("regenerates " + _count(len(keys), "key column", "key columns"))
    if left:
        texty = all(c.logical_type in ("text", "string") for c in left)
        noun = ("text column", "text columns") if texty else ("column", "columns")
        priv.append(f"leaves {_count(len(left), *noun)} out of the model")
    if priv:
        out.append(f"The fingerprint {_and(priv)}.")

    # 4. empty cells
    miss = [m for m in (_num(c.missing) for c in cols) if m is not None]
    if miss:
        mean = sum(miss) / len(miss)
        half = sum(1 for m in miss if m > 0.5)
        if mean > 0:
            if mean < 0.001:
                text = "Fewer than 0.1% of all cells are empty"
            else:
                text = f"About {fmt.share(mean)} of all cells are empty"
            if half:
                text += f"; {_count(half, 'column is', 'columns are')} more than half empty"
            out.append(text + ".")

    # 5. strongest relationship
    pairs = [p for p in view.relationships.pairs if _num(p.strength) is not None]
    groups = sorted((g for g in view.relationships.groups or [] if len(g.columns or []) >= 3),
                    key=lambda g: -len(g.columns))
    if groups:
        big = groups[0]
        out.append(f"A group of {fmt.count(len(big.columns))} columns moves together almost "
                   f"exactly ({fmt.join(list(big.columns), 2)}).")
    elif pairs:
        p = max(pairs, key=lambda x: _num(x.strength) or 0.0)
        measure = fmt.measure_label(p.measure) if p.measure else "strength"
        out.append(f"The strongest relationship is between {p.a} and {p.b} "
                   f"({measure} {(_num(p.strength) or 0.0):.2f}).")
    return [s_[0].upper() + s_[1:] if s_ and s_[0].islower() else s_ for s_ in out[:5]]


# -- terminal summary -------------------------------------------------------------------------


#: handlings whose label is a noun phrase: how they read after a count (one, several)
_COUNTED_HANDLINGS = {
    "share": ("share of a total", "shares of a total"),
    "total": ("sum of its parts", "sums of their parts"),
    "identifier": ("regenerated key", "regenerated keys"),
    "reference": ("repeating key", "repeating keys"),
    "pseudonym": ("with stand-in tokens", "with stand-in tokens"),
}


def _counted_handling(handling: str, n: int) -> str:
    """A handling's label as it reads after a count: "1 regenerated key", "2 regenerated keys"."""
    one, several = _COUNTED_HANDLINGS.get(handling, (fmt.handling_label(handling),) * 2)
    return one if n == 1 else several


def summary(view: ReportView, alerts: Sequence[Alert]) -> str:
    """The short terminal summary: four to eight plain lines (no colour codes, no path)."""
    o = view.overview
    name = o.name or "Unnamed fingerprint"
    n_cols = o.columns if o.columns else len(view.columns)
    rows = fmt.count(o.rows) if o.rows is not None else "unknown"
    lines = [f"{name}: {rows} rows x {fmt.count(n_cols)} columns"]
    policy = o.policy or view.privacy.policy
    lines.append(f"Policy {policy or fmt.NOT_RECORDED}, format {o.format_version or fmt.NOT_RECORDED}")

    by: dict[str, int] = {}
    for c in view.columns:
        by[c.handling] = by.get(c.handling, 0) + 1
    order = list(HANDLINGS)
    parts = [f"{n} {_counted_handling(h, n)}"
             for h, n in sorted(by.items(), key=lambda kv: (order.index(kv[0])
                                                            if kv[0] in order else 99, kv[0]))]
    lines.append("Columns: " + (", ".join(parts) if parts else "none"))

    s = view.structure
    st = [x for x in (
        _count(len(s.sums), "sum", "sums") if s.sums else "",
        _count(len(s.entities), "entity group", "entity groups") if s.entities else "",
        _count(len(s.computed), "computed column", "computed columns") if s.computed else "",
        _count(len(s.orderings), "ordering", "orderings") if s.orderings else "",
        _count(len(s.confirmed), "confirmed rule", "confirmed rules") if s.confirmed else "",
    ) if x]
    if st:
        lines.append("Structure: " + ", ".join(st))

    q = view.quality
    if q is not None and q.pillars:
        bits = [f"{x.title or x.name} {x.score if x.score is not None else 'n/a'}"
                for x in q.pillars]
        lines.append("Data quality: " + ", ".join(bits))
    acts = [a for a in alerts if a.severity == "act"]
    notes = [a for a in alerts if a.severity != "act"]
    if acts or notes:
        lines.append(f"Alerts: {fmt.count(len(acts))} worth acting on, "
                     f"{_count(len(notes), 'note', 'notes')}")
    else:
        lines.append("Alerts: none")
    unread = view.all_unread()
    tail = []
    if unread:
        tail.append(f"Not described: {_count(len(unread), 'item', 'items')} this version of "
                    "the report does not read")
    room = max(0, min(3, 8 - len(lines) - len(tail)))  # at most eight lines in all
    lines += [f"  - {render_message(a)}" for a in acts[:room]]
    return "\n".join(lines + tail)


__all__ = ["ACT_KINDS", "KINDS", "NOTE_KINDS", "THRESHOLDS", "Alert", "alerts", "headline",
           "overview", "render_message", "summary"]
