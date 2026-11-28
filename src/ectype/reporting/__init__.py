"""The profile report: a self-contained HTML page describing a fingerprint (ADR-0016).

::

    import ectype

    rep = ectype.report("customers.dfp")          # or a loaded Fingerprint
    print(rep.summary())
    rep.to_html("customers-report.html")

The page is built from the fingerprint alone: :mod:`ectype.reporting.adapter` turns it into a
plain :class:`~ectype.reporting.view.ReportView`, :mod:`~ectype.reporting.findings` says what is
worth saying and :mod:`~ectype.reporting.render` draws the page. This module joins them and
keeps the page within a size budget by drawing columns in less detail.

Two fingerprints give a comparison page instead (what drifted between them, side by side)::

    from ectype.reporting import compare_report

    compare_report("january.dfp", "february.dfp").to_html("jan-feb-report.html")

Engine imports stay lazy and go through the adapter only (``tests/report/
test_report_boundary.py``): ``import ectype.reporting`` loads no part of the engine.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ectype.reporting import findings
from ectype.reporting import render as _render
from ectype.reporting.findings import Alert
from ectype.reporting.select import select_columns
from ectype.reporting.view import VIEW_VERSION, DriftView, ReportView

if TYPE_CHECKING:  # pragma: no cover
    from ectype.fingerprint.core import Fingerprint

#: the page's default size budget, in UTF-8 bytes
DEFAULT_MAX_BYTES = 5_000_000

#: the name a fingerprint stores when it is given none (``Profiler(name="dataset")``)
UNNAMED = "dataset"
#: the smallest budget accepted
MIN_MAX_BYTES = 100_000
#: values of ``detail``: ``auto`` chooses from the number of columns and the budget
DETAIL_CHOICES = ("auto", "full", "compact", "list")
#: ``auto``: full detail up to this many columns
FULL_MAX_COLUMNS = 200
#: ``auto``: compact detail up to this many columns, a list beyond
COMPACT_MAX_COLUMNS = 1000

_LEVELS = _render.DETAILS          # ("full", "compact", "list"), most detailed first
_LEVEL_WORDS = {
    "compact": "in compact detail",
    "list": "as one row of a list, without a chart,",
}


def _budget(n: int) -> str:
    """A budget in words: ``5 MB``, ``2.5 MB``, ``100 KB``."""
    return f"{n / 1_000_000:g} MB" if n >= 1_000_000 else f"{n / 1000:g} KB"


def _mb(n: int, budget: int | None = None) -> str:
    """A page size in words (``7.2 MB``, ``312 KB``), one decimal finer when it would read the
    same as ``budget``."""
    unit, name, places = (1_000_000, "MB", 1) if n >= 1_000_000 else (1000, "KB", 0)
    shown = round(n / unit, places)
    if budget is not None and n > budget and shown * unit <= budget:
        places += 2 if name == "MB" else 1
    return f"{n / unit:.{places}f} {name}"


def _auto_level(n_columns: int) -> str:
    if n_columns <= FULL_MAX_COLUMNS:
        return "full"
    if n_columns <= COMPACT_MAX_COLUMNS:
        return "compact"
    return "list"


def _level_warning(level: str, n_columns: int, *, by_size: tuple[str, int] | None,
                   max_bytes: int, subject: str) -> str:
    """The sentence that says why an ``auto`` page is drawn below full detail.

    ``by_size`` is ``(level, size)`` of the page one level up when that page was over the
    budget, or ``None`` when the number of columns alone set the level."""
    how = _LEVEL_WORDS.get(level, f"in {level} detail")
    if by_size is not None:
        why = (f"At {by_size[0]} detail the page would be {_mb(by_size[1], max_bytes)}, over the "
               f"{_budget(max_bytes)} budget, so each column is drawn {how} instead.")
    else:
        why = (f"{subject} has {n_columns:,} columns, so each column is drawn {how} to keep "
               "the page small.")
    return (f"{why} For full detail on some of them, select them (`ectype report FILE "
            "--columns A,B,C`, or `columns=[...]`), or force it with `--detail full`.")


def _size_warning(size: int, max_bytes: int, level: str) -> str:
    advice = ("Report on fewer columns with `--columns`, or raise the budget with "
              "`--max-bytes`." if level == "list" else
              "Report on fewer columns with `--columns`, or use `--detail list`.")
    return f"The page is {_mb(size, max_bytes)}, over the {_budget(max_bytes)} budget. {advice}"


def _render_within(view: ReportView, detail: str, max_bytes: int, *,
                   alerts: Sequence[Alert] | None = None, title: str | None = None,
                   notices: Sequence[str] = (), subject: str = "This table",
                   ) -> tuple[str, str, list[str]]:
    """Render ``view`` within ``max_bytes``: ``(page, level rendered, warnings)``.

    ``detail="auto"`` starts at the level the number of columns calls for and steps down while
    the page is over the budget and a lower level exists. A forced level is rendered as asked.
    Each warning is also shown on the page, after ``notices``.
    """
    n = len(view.columns)

    def draw(level: str, warns: Sequence[str]) -> tuple[str, int]:
        page = _render.render(view, detail=level, alerts=alerts, title=title,
                              notices=[*notices, *warns])
        return page, len(page.encode("utf-8"))

    if detail != "auto":
        page, size = draw(detail, [])
        if size <= max_bytes:
            return page, detail, []
        warns = [_size_warning(size, max_bytes, detail)]
        page, size = draw(detail, warns)
        return page, detail, [_size_warning(size, max_bytes, detail)]

    level = _auto_level(n)
    too_big: tuple[str, int] | None = None      # the level above and its size, once over
    while True:
        warns = ([] if level == "full" else
                 [_level_warning(level, n, by_size=too_big, max_bytes=max_bytes,
                                 subject=subject)])
        page, size = draw(level, warns)
        lower = _LEVELS.index(level) + 1
        if size <= max_bytes or lower >= len(_LEVELS):
            break
        too_big = (level, size)
        level = _LEVELS[lower]
    if size > max_bytes:
        warns = [*warns, _size_warning(size, max_bytes, level)]
        page, size = draw(level, warns)
        warns[-1] = _size_warning(size, max_bytes, level)
    return page, level, list(warns)


def _finite(x: Any) -> Any:
    """``x`` with every non-finite float replaced by ``None`` (strict JSON)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(val) for k, val in x.items()}
    if isinstance(x, list | tuple):
        return [_finite(val) for val in x]
    return x


@dataclass
class ProfileReport:
    """A profile report: the view of a fingerprint, its alerts and the page drawn from them.

    ``detail`` is the level actually rendered (``"full"``, ``"compact"`` or ``"list"``);
    ``warnings`` are sentences about how the page was cut to its budget (also shown on it).
    """

    view: ReportView
    alerts: list[Alert] = field(default_factory=list)
    detail: str = "full"
    warnings: list[str] = field(default_factory=list)
    title: str | None = field(default=None, repr=False)
    notices: list[str] = field(default_factory=list, repr=False)
    _html: str | None = field(default=None, init=False, repr=False, compare=False)

    def summary(self, *, warnings: bool = True) -> str:
        """The short terminal summary, then one ``warning: ...`` line per warning (left out
        with ``warnings=False``)."""
        lines = [findings.summary(self.view, self.alerts)]
        if warnings:
            lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)

    def to_html_string(self) -> str:
        """The page as one HTML document (rendered once, then cached)."""
        if self._html is None:
            self._html = _render.render(self.view, detail=self.detail, alerts=self.alerts,
                                        title=self.title,
                                        notices=[*self.notices, *self.warnings])
        return self._html

    @property
    def size_bytes(self) -> int:
        """Size of the page in UTF-8 bytes."""
        return len(self.to_html_string().encode("utf-8"))

    def to_html(self, path: str | os.PathLike[str]) -> Path:
        """Write the page (UTF-8), creating parent folders; returns the path."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_html_string(), encoding="utf-8")
        return p

    def to_dict(self) -> dict[str, Any]:
        """The report as plain data (strict JSON: no NaN or infinity)."""
        return _finite({
            "report": "profile",
            "view_version": getattr(self.view, "view_version", VIEW_VERSION),
            "detail": self.detail,
            "warnings": list(self.warnings),
            "alerts": [{**asdict(a), "text": a.text} for a in self.alerts],
            "view": self.view.to_dict(),
        })

    def to_json(self, path: str | os.PathLike[str], *, indent: int = 2) -> Path:
        """Write :meth:`to_dict` as JSON (UTF-8), creating parent folders; returns the path."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=indent, ensure_ascii=False,
                                allow_nan=False) + "\n", encoding="utf-8")
        return p

    def __str__(self) -> str:
        return self.summary()


def _view_of(source: Any) -> ReportView:
    if isinstance(source, str | os.PathLike):
        from ectype.reporting.adapter import load_view

        return load_view(source)
    # A Fingerprint can only exist once its module is loaded: look it up without importing it.
    core = sys.modules.get("ectype.fingerprint.core")
    cls = getattr(core, "Fingerprint", None) if core is not None else None
    if isinstance(cls, type) and isinstance(source, cls):
        from ectype.reporting.adapter import build_view

        return build_view(cast("Fingerprint", source))
    raise TypeError("report() takes a Fingerprint or the path to a .dfp file, not "
                    f"{type(source).__module__}.{type(source).__qualname__}")


def report(source: Fingerprint | str | os.PathLike[str], *, detail: str = "auto",
           columns: Sequence[str] | None = None, max_bytes: int = DEFAULT_MAX_BYTES,
           title: str | None = None, display_name: str | None = None) -> ProfileReport:
    """The profile report of a fingerprint (a loaded :class:`Fingerprint` or a ``.dfp`` path).

    ``detail`` is ``"auto"`` (full detail up to :data:`FULL_MAX_COLUMNS` columns, compact up
    to :data:`COMPACT_MAX_COLUMNS`, a list beyond, and one level lower while the page is over
    ``max_bytes``) or a level to render as asked: ``"full"``, ``"compact"`` or ``"list"``.
    ``columns`` reports on a selection of the columns. ``title`` replaces the page's heading.
    ``display_name`` is the name the page and the summary show when the fingerprint has no name
    of its own (its stored name is the default ``"dataset"``, or empty); for a ``.dfp`` path it
    defaults to the file's name without its extension. It is display only: nothing is stored
    in the fingerprint.

    Raises :class:`ValueError` for an unknown ``detail``, a ``max_bytes`` below 100,000 or an
    unknown column; :class:`TypeError` for a source that is neither a fingerprint nor a path.
    Errors of loading a ``.dfp`` (:class:`~ectype.errors.EctypeError`) propagate.
    """
    if detail not in DETAIL_CHOICES:
        raise ValueError(f"detail must be one of {', '.join(DETAIL_CHOICES)}, not {detail!r}")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
        raise TypeError(f"max_bytes must be an integer, not {type(max_bytes).__name__}")
    if max_bytes < MIN_MAX_BYTES:
        raise ValueError(f"max_bytes must be at least {MIN_MAX_BYTES:,}, not {max_bytes:,}")
    if title is not None and not isinstance(title, str):
        raise TypeError(f"title must be a string, not {type(title).__name__}")
    if display_name is not None and not isinstance(display_name, str):
        raise TypeError(f"display_name must be a string, not {type(display_name).__name__}")
    if columns is not None and isinstance(columns, str):
        raise TypeError("columns must be a list of column names, not a single string")

    view = _view_of(source)
    if display_name is None and isinstance(source, str | os.PathLike):
        display_name = Path(source).stem or None
    if display_name and view.overview.name in ("", UNNAMED):
        view.overview.name = display_name          # the view only, never the fingerprint
    notices: list[str] = []
    subject = "This table"
    if columns is not None:
        total = view.overview.columns if view.overview.columns else len(view.columns)
        view = select_columns(view, list(columns))
        notices.append(f"Showing {len(view.columns):,} of {total:,} columns.")
        subject = "This selection"
    alerts = findings.alerts(view)
    page, level, warns = _render_within(view, detail, max_bytes, alerts=alerts, title=title,
                                        notices=notices, subject=subject)
    out = ProfileReport(view=view, alerts=alerts, detail=level, warnings=warns, title=title,
                        notices=notices)
    out._html = page
    return out


#: charts drawn for at most this many changed columns, tried in turn while a comparison page
#: is over its budget (``None``: every changed column has a chart)
_CARD_STEPS: tuple[int | None, ...] = (None, 200, 100, 50, 20, 0)


@dataclass
class ComparisonReport:
    """A comparison report: the view of two fingerprints side by side and the page drawn from
    it. The first fingerprint is the reference, the second the one compared with it.

    ``charted`` is the number of changed columns drawn with a chart (``None``: all of them);
    ``warnings`` are sentences about how the page was cut to its budget (also shown on it).
    """

    view: DriftView
    warnings: list[str] = field(default_factory=list)
    charted: int | None = None
    title: str | None = field(default=None, repr=False)
    _html: str | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def verdict(self) -> str:
        """``"drift"``, ``"none"`` or ``"inconclusive"``."""
        return self.view.verdict

    def summary(self, *, warnings: bool = True) -> str:
        """The short terminal summary, then one ``warning: ...`` line per warning (left out
        with ``warnings=False``)."""
        from ectype.reporting import drift

        lines = [drift.summary(self.view)]
        if warnings:
            lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)

    def to_html_string(self) -> str:
        """The page as one HTML document (rendered once, then cached)."""
        if self._html is None:
            from ectype.reporting import drift

            self._html = drift.render_drift(self.view, title=self.title,
                                            notices=self.warnings, max_cards=self.charted)
        return self._html

    @property
    def size_bytes(self) -> int:
        """Size of the page in UTF-8 bytes."""
        return len(self.to_html_string().encode("utf-8"))

    def to_html(self, path: str | os.PathLike[str]) -> Path:
        """Write the page (UTF-8), creating parent folders; returns the path."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_html_string(), encoding="utf-8")
        return p

    def to_dict(self) -> dict[str, Any]:
        """The report as plain data (strict JSON: no NaN or infinity)."""
        return _finite({
            "report": "comparison",
            "view_version": getattr(self.view, "view_version", VIEW_VERSION),
            "verdict": self.view.verdict,
            "charted": self.charted,
            "warnings": list(self.warnings),
            "view": self.view.to_dict(),
        })

    def to_json(self, path: str | os.PathLike[str], *, indent: int = 2) -> Path:
        """Write :meth:`to_dict` as JSON (UTF-8), creating parent folders; returns the path."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=indent, ensure_ascii=False,
                                allow_nan=False) + "\n", encoding="utf-8")
        return p

    def __str__(self) -> str:
        return self.summary()


def _comparable(source: Any, which: str) -> Any:
    """``source`` when it is a path or a loaded fingerprint; ``TypeError`` otherwise."""
    if isinstance(source, str | os.PathLike):
        return source
    core = sys.modules.get("ectype.fingerprint.core")
    cls = getattr(core, "Fingerprint", None) if core is not None else None
    if isinstance(cls, type) and isinstance(source, cls):
        return source
    raise TypeError(f"compare_report() takes two fingerprints or .dfp paths; the {which} is "
                    f"{type(source).__module__}.{type(source).__qualname__}")


def compare_report(a: Fingerprint | str | os.PathLike[str],
                   b: Fingerprint | str | os.PathLike[str], *,
                   sensitivity: str | float = "standard", max_bytes: int = DEFAULT_MAX_BYTES,
                   title: str | None = None) -> ComparisonReport:
    """The comparison report of two fingerprints: ``a`` the reference, ``b`` the one compared
    with it (each a loaded :class:`Fingerprint` or a ``.dfp`` path).

    The decision of what drifted is the engine's (:func:`ectype.compare`, with the same
    ``sensitivity``); the page shows it column by column, both fingerprints on one axis.
    While the page is over ``max_bytes``, fewer of the changed columns are drawn with a chart
    and the rest are listed in a table.

    Raises :class:`ValueError` for an unknown ``sensitivity`` or a ``max_bytes`` below
    100,000; :class:`TypeError` for a source that is neither a fingerprint nor a path. Errors
    of loading a ``.dfp`` (:class:`~ectype.errors.EctypeError`) propagate.
    """
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
        raise TypeError(f"max_bytes must be an integer, not {type(max_bytes).__name__}")
    if max_bytes < MIN_MAX_BYTES:
        raise ValueError(f"max_bytes must be at least {MIN_MAX_BYTES:,}, not {max_bytes:,}")
    if title is not None and not isinstance(title, str):
        raise TypeError(f"title must be a string, not {type(title).__name__}")
    a, b = _comparable(a, "first"), _comparable(b, "second")
    from ectype.reporting import drift
    from ectype.reporting.adapter import compare_view

    view = compare_view(a, b, sensitivity=sensitivity)
    n_changed = sum(1 for c in view.columns if c.status in ("drifted", "changed"))
    page, size, first_size = "", 0, 0
    warns: list[str] = []
    charted: int | None = None
    for step in _CARD_STEPS:
        if step is not None and step >= n_changed:
            continue
        charted = step
        warns = [] if step is None else [
            f"With a chart for each of the {n_changed:,} changed columns the page would be "
            f"{_mb(first_size, max_bytes)}, over the {_budget(max_bytes)} budget, so "
            + (f"only the {step:,} most changed are drawn" if step else "none is drawn")
            + " and the rest are listed in a table. Raise the budget with `--max-bytes` "
            "(`max_bytes=`) to draw them all."]
        page = drift.render_drift(view, title=title, notices=warns, max_cards=step)
        size = len(page.encode("utf-8"))
        if step is None:
            first_size = size
        if size <= max_bytes:
            break
    else:
        warns = [*warns, f"The page is {_mb(size, max_bytes)}, over the {_budget(max_bytes)} "
                         "budget. Raise the budget with `--max-bytes` (`max_bytes=`)."]
        page = drift.render_drift(view, title=title, notices=warns, max_cards=charted)
    out = ComparisonReport(view=view, warnings=warns, charted=charted, title=title)
    out._html = page
    return out


__all__ = ["COMPACT_MAX_COLUMNS", "DEFAULT_MAX_BYTES", "DETAIL_CHOICES", "FULL_MAX_COLUMNS",
           "ComparisonReport", "ProfileReport", "compare_report", "report", "select_columns"]
