"""Data quality analysis of the source table, scored by pillar (ADR-0027).

The analysis runs when a fingerprint is fitted (``Profiler(quality="auto")``, the default) and
is stored in the fingerprint under its disclosure policy: counts and shares, never a row, an
entity or an example value. Read it with :attr:`ectype.Fingerprint.quality` or
:func:`from_fingerprint`::

    fp = ectype.fit("table.csv")
    q = fp.quality
    for p in q.pillars:
        print(p.title, p.score)
    print(q.summary())

Six pillars (completeness, uniqueness, validity, consistency, timeliness, plausibility), each
a set of named checks; each pillar scored from 0 to 100 by a stated function of the shares its
checks flag (:func:`ectype.quality.record.score_pillar`). No analysis of a table alone can
tell whether a value is true; the scores measure what the checks flag.

Examples of each finding, read from the data again, are in a separate local page that is not
for sharing: :func:`details` (``ectype quality DATA --fingerprint FP.dfp --details OUT.html``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from ectype.quality.record import CANNOT, CHECKS, PILLARS, _share_words, count_words, fmt_share

if TYPE_CHECKING:  # pragma: no cover
    from ectype.fingerprint.core import Fingerprint

#: the key of the record among a fingerprint's diagnostics
KEY = "quality"


@dataclass
class CheckStatus:
    """Whether a check ran: ``"ran"``, ``"not_applicable"`` or ``"not_run"`` (with why)."""

    check: str
    label: str = ""
    about: str = ""
    pillar: str = ""
    basis: str = ""
    weight: float = 0.0
    status: str = ""
    reason: str = ""
    rows: str = "all"


@dataclass
class Finding:
    """One finding. ``count`` is the stored count: rounded to a multiple of the policy's
    minimum ``m`` (``"about 120"``), the whole (``"all"``), or exact under ``research``;
    ``share`` is ``count / of`` then also ``None``. ``points`` is how much of its pillar's
    score it costs (its weighted share of the table)."""

    pillar: str
    check: str
    label: str
    basis: str
    weight: float
    columns: list[str] = field(default_factory=list)
    count: int | None = None
    #: the policy's minimum: counts are multiples of it (1: exact)
    m: int = 1
    of: int = 0
    share: float | None = None
    points: float = 0.0
    text: str = ""
    value: str | None = None
    relation: str | None = None
    rows: str = "all"
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def scored(self) -> bool:
        return self.weight > 0

    def amount(self) -> str:
        """``"123 (3.1%)"`` or ``"fewer than 10"``."""
        n = count_words(self.count, self.of, self.m)
        s = fmt_share(self.share)
        if not s or self.count is None or n == "all" or n.startswith("more than"):
            return n
        return f"{n}{_share_words(self.share, self.m)}"


@dataclass
class Pillar:
    """One pillar: ``score`` is 0 to 100, or ``None`` with ``status`` ``"not_applicable"`` or
    ``"not_measured"`` and the ``reason``. ``R``, ``C``, ``E`` and ``K`` are the inputs of the
    formula (rows, cells, entities, columns examined)."""

    name: str
    title: str
    question: str
    status: str
    score: int | None = None
    reason: str = ""
    R: float = 0.0
    C: float = 0.0
    E: float = 0.0
    K: int = 0
    findings: list[Finding] = field(default_factory=list)
    checks: list[CheckStatus] = field(default_factory=list)


@dataclass
class QualityReport:
    """The data quality analysis stored in a fingerprint (ADR-0027)."""

    rows: int
    columns: int
    pillars: list[Pillar]
    findings: list[Finding]
    rows_checked: dict[str, int] = field(default_factory=dict)
    min_count: int = 1
    policy: str = ""
    lowest: tuple[str, int] | None = None
    findings_not_listed: int = 0
    record: dict[str, Any] = field(default_factory=dict, repr=False)
    #: findings the fingerprint does not store because fewer than m rows hold them; known
    #: only right after a fit, from the data (``None`` for a loaded fingerprint)
    withheld: int | None = None
    #: the analysis with exact counts, right after a fit (``ectype quality DATA``); empty
    #: for a loaded fingerprint. Computed from the data, never stored
    exact_findings: list[Finding] = field(default_factory=list, repr=False)
    #: False for the analysis of a fresh fit under standard or strict: shown to whoever holds
    #: the data, not stored in the fingerprint
    stored: bool = True
    #: why the analysis could not be completed at fit time ("" when it was)
    error: str = ""

    def pillar(self, name: str) -> Pillar | None:
        return next((p for p in self.pillars if p.name == name), None)

    @property
    def scores(self) -> dict[str, int | None]:
        return {p.name: p.score for p in self.pillars}

    def top(self, n: int = 3) -> list[Finding]:
        """The ``n`` scored findings that cost the most points."""
        return sorted((f for f in self.findings if f.scored and f.points > 0),
                      key=lambda f: (-f.points, -(f.count or 0)))[:n]

    def for_column(self, name: str) -> list[Finding]:
        return [f for f in self.findings if name in f.columns]

    def summary(self, top: int = 3) -> str:
        """The six scores and the ``top`` findings that cost the most, as text."""
        lines = ["Data quality (scores from 0 to 100; what each check flags, not whether "
                 "values are true):"]
        if self.error:
            lines.append(f"  the analysis could not be completed when the fingerprint was "
                         f"fitted: {self.error}")
            return "\n".join(lines)
        for p in self.pillars:
            score = (f"{p.score:>3}" if p.score is not None else
                     "n/a" if p.status == "not_applicable" else "  -")
            why = f"  ({p.reason})" if p.score is None and p.reason else ""
            n = sum(1 for f in p.findings if f.scored)
            what = f"  {n} finding{'s' if n != 1 else ''}" if p.score is not None else ""
            lines.append(f"  {p.title:<13} {score}{what}{why}")
        best = self.top(top)
        if best:
            lines.append("  Most important:")
            lines.extend(f"    - {f.text}" for f in best)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """The stored record, as JSON-ready data."""
        return json.loads(json.dumps(self.record))

    def as_dataclasses(self) -> dict[str, Any]:
        return asdict(self)


def from_record(record: Mapping[str, Any]) -> QualityReport:
    """A :class:`QualityReport` from a stored record (missing fields read as empty)."""
    rec = dict(record)
    findings = []
    for f in rec.get("findings") or []:
        if not isinstance(f, Mapping):
            continue
        chk = CHECKS.get(str(f.get("check")))
        findings.append(Finding(
            pillar=str(f.get("pillar", chk.pillar if chk else "")),
            check=str(f.get("check", "")),
            label=chk.label if chk else str(f.get("check", "")),
            basis=str(f.get("basis", "")), weight=float(f.get("weight") or 0.0),
            columns=[str(c) for c in f.get("columns") or []],
            count=f.get("count"), of=int(f.get("of") or 0),
            m=int(rec.get("min_count") or 1),
            share=f.get("share"), points=float(f.get("points") or 0.0),
            text=str(f.get("text", "")), value=f.get("value"), relation=f.get("relation"),
            rows=str(f.get("rows", "all")), detail=dict(f.get("detail") or {})))
    checks = [CheckStatus(check=str(c["check"]), label=str(c.get("label") or ""),
                          about=str(c.get("about") or ""), pillar=str(c.get("pillar") or ""),
                          basis=str(c.get("basis") or ""), weight=float(c.get("weight") or 0),
                          status=str(c.get("status") or ""), reason=str(c.get("reason") or ""),
                          rows=str(c.get("rows") or "all"))
              for c in rec.get("checks") or [] if isinstance(c, Mapping) and c.get("check")]
    pillars = []
    titles = {p[0]: (p[1], p[2]) for p in PILLARS}
    for p in rec.get("pillars") or []:
        if not isinstance(p, Mapping):
            continue
        name = str(p.get("pillar", ""))
        t, q = titles.get(name, (name.title(), ""))
        pillars.append(Pillar(
            name=name, title=str(p.get("title", t)), question=str(p.get("question", q)),
            status=str(p.get("status", "")), score=p.get("score"),
            reason=str(p.get("reason") or ""), R=float(p.get("R") or 0.0),
            C=float(p.get("C") or 0.0), E=float(p.get("E") or 0.0), K=int(p.get("K") or 0),
            findings=[f for f in findings if f.pillar == name],
            checks=[c for c in checks if c.pillar == name]))
    low = rec.get("lowest")
    return QualityReport(
        rows=int(rec.get("rows") or 0), columns=int(rec.get("columns") or 0),
        pillars=pillars, findings=findings,
        rows_checked=dict(rec.get("rows_checked") or {}),
        min_count=int(rec.get("min_count") or 1), policy=str(rec.get("policy") or ""),
        lowest=(str(low["pillar"]), int(low["score"])) if isinstance(low, Mapping)
        and low.get("score") is not None else None,
        findings_not_listed=int(rec.get("findings_not_listed") or 0), record=rec,
        error=str(rec.get("error") or ""))


def stored_record(fp: Fingerprint) -> dict[str, Any] | None:
    """The record a fingerprint holds: in the container's diagnostics, or in the manifest's."""
    rec = (getattr(fp, "diagnostics", None) or {}).get(KEY)
    if not isinstance(rec, Mapping):
        rec = (fp.manifest.diagnostics or {}).get(KEY)
    return dict(rec) if isinstance(rec, Mapping) else None


def from_fingerprint(fp: Fingerprint) -> QualityReport | None:
    """The analysis stored in ``fp``, or ``None`` when it holds none (fitted with
    ``quality="off"``, or by an engine before ADR-0027). Right after a fit, the report also
    knows how many findings the fingerprint leaves out (``withheld``) and the exact findings
    (``exact_findings``), from the data."""
    rec = stored_record(fp)
    local = getattr(fp, "_quality_local", None)
    if rec is None:
        # right after a fit under standard or strict: the exact analysis, not stored
        if isinstance(local, Mapping) and isinstance(local.get("record"), Mapping) \
                and not local.get("stored", True):
            q = from_record(local["record"])
            q.stored = False
            q.exact_findings = q.findings
            return q
        return None
    q = from_record(rec)
    if isinstance(local, Mapping):
        q.withheld = int(local.get("withheld") or 0)
        exact = from_record({"findings": local.get("findings") or [], "min_count": 1})
        q.exact_findings = exact.findings
    return q


def analyse(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """The fit-time analysis (:func:`ectype.quality.checks.analyse`)."""
    from ectype.quality.checks import analyse as _analyse

    return _analyse(*args, **kwargs)


def details(data: Any, fp: Fingerprint, path: Any, **kwargs: Any) -> Any:
    """Write the local page of examples (:func:`ectype.quality.examples.write_details`)."""
    from ectype.quality.examples import write_details

    return write_details(data, fp, path, **kwargs)


__all__ = ["CANNOT", "KEY", "CheckStatus", "Finding", "Pillar", "QualityReport", "analyse",
           "details", "from_fingerprint", "from_record", "stored_record"]
