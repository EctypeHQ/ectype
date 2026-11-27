"""Words and numbers for the profile report (ADR-0016).

Pure functions of plain values: standard library only, no engine knowledge. Every function
accepts ``None`` and non-finite numbers and returns a printable string (``"–"``, an en dash,
for "no value"). Label functions return any string they have no words for unchanged, so new
vocabulary in a fingerprint is shown as found, never guessed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta

#: shown for a value that is missing, not a number or infinite
DASH = "–"
#: shown where a label is needed and the fingerprint recorded nothing
NOT_RECORDED = "not recorded"

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

#: seconds per epoch / duration unit
_UNIT_SECONDS: dict[str, float] = {
    "d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0,
    "ms": 1e-3, "us": 1e-6, "ns": 1e-9,
}

_EPOCH = datetime(1970, 1, 1)


def _finite(x: object) -> float | None:
    """``x`` as a finite float, or ``None``."""
    if x is None:
        return None
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) else None


def _no_negative_zero(text: str) -> str:
    if text.startswith("-") and not any(ch in "123456789" for ch in text.split("e")[0]):
        return text[1:]
    return text


def _strip_zeros(text: str) -> str:
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


# -- numbers ----------------------------------------------------------------------------------

_COMPACT = ((1e12, "T"), (1e9, "B"), (1e6, "M"))


def _compact(v: float, digits: int) -> str:
    av = abs(v)
    if av >= 1e15:
        return _scientific(v, digits)
    for i, (size, suffix) in enumerate(_COMPACT):
        if av >= size:
            scaled = float(f"{v / size:.{digits}g}")
            if abs(scaled) >= 1000 and i > 0:      # 999.96M rounds to 1,000M: say 1B
                bigger, big_suffix = _COMPACT[i - 1]
                scaled = float(f"{v / bigger:.{digits}g}")
                suffix = big_suffix
            elif abs(scaled) >= 1000:
                return _scientific(v, digits)
            return _no_negative_zero(_strip_zeros(f"{scaled:.{digits}g}")) + suffix
    return _scientific(v, digits)  # pragma: no cover - callers pass values >= 1e6


def _scientific(v: float, digits: int) -> str:
    mant, _, exp = f"{v:.{max(digits, 1)}g}".partition("e")
    if not exp:  # .g chose fixed notation; force the exponent form
        mant, _, exp = f"{v:.{max(digits - 1, 0)}e}".partition("e")
    mant = _strip_zeros(mant)
    sign = "-" if exp.startswith("-") else ""
    return f"{mant}e{sign}{int(exp.lstrip('+-'))}"


def number(x: float | None, digits: int = 3) -> str:
    """A number for reading: ``"1,284"``, ``"0.042"``, ``"12,900"``, ``"4.2M"``, ``"3.1e-6"``.

    Whole numbers below a million are written in full with thousands separators; other values
    keep at most ``digits`` significant digits. From a million up the value is compact
    (``M``, ``B``, ``T``), then scientific. Values below ``1e-4`` are scientific. ``None``,
    NaN and infinities give ``"–"``. Never ``"-0"``.
    """
    v = _finite(x)
    if v is None:
        return DASH
    digits = max(1, int(digits))
    if v == 0:
        return "0"
    av = abs(v)
    if av >= 1e6:
        return _compact(v, digits)
    if v.is_integer():
        return f"{int(v):,}"
    if av < 1e-4:
        return _no_negative_zero(_scientific(v, digits))
    decimals = digits - 1 - math.floor(math.log10(av))
    if decimals > 0:
        text = _strip_zeros(f"{v:,.{decimals}f}")
    else:
        rounded = round(v, decimals)
        if abs(rounded) >= 1e6:
            return _compact(rounded, digits)
        text = f"{int(rounded):,}"
    return _no_negative_zero(text)


def count(n: int | float | None) -> str:
    """A whole number with thousands separators (``"12,900"``); ``"–"`` when not known."""
    v = _finite(n)
    if v is None:
        return DASH
    if abs(v) >= 1e18:
        return number(v)
    text = f"{round(v):,}"
    return _no_negative_zero(text)


def share(x: float | None) -> str:
    """A share of a whole as a percentage: ``"0%"``, ``"<0.1%"``, ``"4.2%"``, ``"37%"``,
    ``">99.9%"``, ``"100%"``. Values are clamped to ``[0, 1]``; ``None`` and NaN give ``"–"``."""
    v = _finite(x)
    if v is None:
        return DASH
    if v <= 0:
        return "0%"
    if v >= 1:
        return "100%"
    if v < 0.001:
        return "<0.1%"
    if v > 0.999:
        return ">99.9%"
    pct = 100 * v
    if pct < 9.95:
        return f"{pct:.1f}%"
    if pct >= 99.5:  # would round to 100%: keep the decimal
        return f"{pct:.1f}%"
    return f"{pct:.0f}%"


# -- time -------------------------------------------------------------------------------------


def _to_datetime(value: float | None, unit: str) -> datetime | None:
    v = _finite(value)
    factor = _UNIT_SECONDS.get(unit)
    if v is None or factor is None:
        return None
    try:
        if unit == "d":
            return _EPOCH + timedelta(days=v)
        whole = math.floor(v)
        seconds = whole * factor
        frac = (v - whole) * factor
        return _EPOCH + timedelta(seconds=seconds) + timedelta(seconds=frac)
    except (OverflowError, ValueError):
        return None


def date(value: float | None, unit: str, *, time: bool = False) -> str:
    """An epoch value (in ``unit``: ``"d"``, ``"s"``, ``"ms"``, ``"us"``, ``"ns"``, since
    1970-01-01 UTC) as ``"3 Jan 2023"`` or, with ``time``, ``"3 Jan 2023 14:05"``. Month names
    are English whatever the locale. ``"–"`` for a missing, non-finite or out-of-range value;
    an unknown unit gives the plain number."""
    if _finite(value) is not None and unit not in _UNIT_SECONDS:
        return number(value)
    d = _to_datetime(value, unit)
    if d is None:
        return DASH
    text = f"{d.day} {_MONTHS[d.month - 1]} {d.year}"
    if time:
        text += f" {d.hour:02d}:{d.minute:02d}"
    return text


def _unit_word(n_text: str, one: str, many: str) -> str:
    return f"{n_text} {one if n_text == '1' else many}"


def duration(value: float | None, unit: str) -> str:
    """A length of time in ``unit`` in its one or two largest sensible units: ``"0"``,
    ``"850 ms"``, ``"42 s"``, ``"4 min 12 s"``, ``"2 h 5 min"``, ``"3.2 days"`` (days up to
    730), ``"2.4 years"``. Negative values carry a minus sign. An unknown unit gives the
    number followed by the unit as stored."""
    v = _finite(value)
    if v is None:
        return DASH
    factor = _UNIT_SECONDS.get(unit)
    if factor is None:
        text = number(v)
        return f"{text} {unit}" if unit else text
    secs = v * factor
    if not math.isfinite(secs):
        return DASH
    if secs == 0:
        return "0"
    sign = "-" if secs < 0 else ""
    s = abs(secs)
    if s < 1e-6:
        body = f"{number(s * 1e9)} ns"
    elif s < 1e-3:
        body = f"{number(s * 1e6)} µs"
    elif s < 1:
        body = f"{number(s * 1e3)} ms"
    elif s < 59.5:
        body = f"{number(s)} s"
    elif s < 3600 - 0.5:
        m, sec = divmod(round(s), 60)
        body = f"{m} min" + (f" {sec} s" if sec else "")
    elif s < 86400:
        h, m = divmod(round(s / 60), 60)
        if h >= 24:
            body = "1 day"
        else:
            body = f"{h} h" + (f" {m} min" if m else "")
    else:
        days = s / 86400
        if days < 730:
            text = f"{days:.1f}" if days < 10 else f"{round(days):,}"
            text = _strip_zeros(text)
            body = _unit_word(text, "day", "days")
        else:
            years = days / 365.25
            text = _strip_zeros(f"{years:.1f}") if years < 10 else number(years)
            body = _unit_word(text, "year", "years")
    return sign + body


def axis_value(x: float | None, axis: str, unit: str = "", *, span: float | None = None) -> str:
    """A value of a histogram axis (:attr:`Histogram.axis`): numbers with :func:`number`,
    dates with :func:`date` (with the time of day when ``span``, the axis length in the same
    unit, is under three days), durations with :func:`duration`, shares with :func:`share`.
    An unknown axis is treated as numbers."""
    if axis == "date":
        with_time = False
        span_v = _finite(span)
        factor = _UNIT_SECONDS.get(unit)
        if span_v is not None and factor is not None:
            with_time = abs(span_v) * factor < 3 * 86400
        return date(x, unit, time=with_time)
    if axis == "duration":
        return duration(x, unit)
    if axis == "share":
        return share(x)
    return _number_on_axis(x, span)


def _number_on_axis(x: float | None, span: float | None) -> str:
    """A number on an axis of length ``span``: with enough digits to tell the two ends of the
    axis apart. Three digits do for most columns, but a counter that runs from 230,011,000 to
    230,613,000 would read "230M to 231M"; such values are written in full, rounded to the
    digits that matter."""
    v, s = _finite(x), _finite(span)
    if v is None:
        return DASH
    if s is None or s <= 0 or v == 0 or abs(v) <= s:
        return number(v)
    digits = min(max(3, math.ceil(math.log10(abs(v) / s)) + 3), 12)
    if digits <= 4:
        return number(v)
    if abs(v) >= 1e6:
        if abs(v) >= 1e15:
            return number(v, digits)
        place = digits - 1 - math.floor(math.log10(abs(v)))
        return _no_negative_zero(f"{round(v, place):,.{max(place, 0)}f}")
    return number(v, digits)


# -- words ------------------------------------------------------------------------------------


def plural(n: int | float, one: str, many: str | None = None) -> str:
    """``"1 column"``, ``"3 columns"`` (``many`` defaults to ``one + "s"``)."""
    word = one if n == 1 else (many if many is not None else one + "s")
    return f"{count(n)} {word}"


def join(names: Sequence[str], limit: int = 3) -> str:
    """``"A"``, ``"A and B"``, ``"A, B and C"``, ``"A, B, C and 4 more"``."""
    items = [str(n) for n in names]
    limit = max(1, int(limit))
    if not items:
        return ""
    if len(items) > limit:
        return ", ".join(items[:limit]) + f" and {count(len(items) - limit)} more"
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def truncate(text: str, limit: int) -> str:
    """``text`` cut to at most ``limit`` characters, ending with an ellipsis when cut."""
    text = "" if text is None else str(text)
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return "…"
    return text[: limit - 1].rstrip() + "…"


def _label(table: dict[str, str], key: str | None) -> str:
    if key is None or key == "":
        return NOT_RECORDED
    return table.get(key, key)


_TYPES = {
    "continuous": "decimal number",
    "discrete": "whole number",
    "categorical": "category",
    "boolean": "yes / no",
    "datetime": "date and time",
    "date": "date",
    "string": "structured text",
    "text": "free text",
}


def type_label(logical_type: str | None, is_date: bool = False) -> str:
    """The logical type in words; ``is_date`` turns ``"datetime"`` into ``"date"``."""
    if logical_type == "datetime" and is_date:
        return "date"
    return _label(_TYPES, logical_type)


_FAMILIES = {
    "normal": "normal",
    "lognormal": "log-normal",
    "gamma": "gamma",
    "beta": "beta",
    "uniform": "uniform",
    "poisson": "Poisson",
    "negbinom": "negative binomial",
    "exponential": "exponential",
    "weibull": "Weibull",
}

_MODELS = {
    **_FAMILIES,
    "mixed": "point masses and a curve",
    "empirical": "stored quantiles",
    "discrete_empirical": "stored values",
    "categorical": "stored frequencies",
    "summary": "mean and spread only",
    "date": "stored dates",
}


def model_label(kind: str | None, slab: str | None = None) -> str:
    """The kind of a fitted column model in words. A ``"mixed"`` model whose smooth part is a
    named family says so (``"point masses and a log-normal curve"``)."""
    if kind == "mixed" and slab in _FAMILIES:
        return f"point masses and a {_FAMILIES[slab]} curve"
    return _label(_MODELS, kind)


_HANDLINGS = {
    "modeled": "modeled",
    "computed": "computed",
    "offset": "modeled as a gap",
    "share": "share of a total",
    "total": "sum of its parts",
    "identifier": "regenerated key",
    "reference": "repeating key",
    "pseudonym": "stand-in tokens",
    "constant": "constant",
    "excluded": "left out",
    "unknown": "not described",
}


def handling_label(handling: str | None) -> str:
    """How a column is produced (:attr:`ColumnView.handling`), in a few words."""
    return _label(_HANDLINGS, handling)


_MEASURES = {
    "spearman": "rank correlation",
    "pearson": "correlation",
    "kendall": "Kendall's tau",
    "cramers_v": "Cramér's V",
    "correlation_ratio": "correlation ratio",
    "mutual_information": "mutual information",
    "theils_u": "Theil's U",
}


def measure_label(measure: str | None) -> str:
    """An association measure in words."""
    return _label(_MEASURES, measure)


_JOINTS = {
    "independent": "independent columns",
    "gaussian_copula": "Gaussian copula",
    "gaussian_mixture_copula": "mixture of Gaussian copulas",
    "vine_copula": "vine copula",
    "forest_copula": "forest copula",
    "chain_copula": "chain of copulas",
}


def joint_label(kind: str | None) -> str:
    """The model of how columns move together, in words."""
    return _label(_JOINTS, kind)


def anchor(prefix: str, index: int) -> str:
    """A stable id for links: ``anchor("col", 12) == "col-12"``."""
    return f"{prefix}-{int(index)}"


__all__ = [
    "DASH", "NOT_RECORDED", "anchor", "axis_value", "count", "date", "duration", "handling_label",
    "join", "joint_label", "measure_label", "model_label", "number", "plural", "share",
    "truncate", "type_label",
]
