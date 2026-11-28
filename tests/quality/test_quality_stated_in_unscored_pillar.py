"""A stated finding of a pillar that is not scored (consistency with no relation that holds
on most rows, but a tendency) is shown by every view, not only stored (ADR-0027, section 9)."""

from __future__ import annotations

import numpy as np
import polars as pl

import ectype
from ectype.cli import _quality_text  # type: ignore[attr-defined]
from ectype.quality import from_record
from ectype.quality.record import Raw, build_record
from ectype.reporting import report


def _record() -> dict:
    tendency = Raw("relation_tendencies", ["taxable", "total"], 1400, 10_000,
                   relation="taxable <= total", rows="fit", detail={"kind": "ordering_breaks"})
    return build_record(
        [tendency], [], rows=10_000, columns=2, fit_rows=10_000, m=10, policy="standard",
        examined={}, unnameable=[],
        applicable={"timeliness": "the table has no date or time column",
                    "consistency": "the engine found no relation between columns that holds "
                                   "on most rows, so there is none to check"})


def test_the_tendency_is_in_the_text_output():
    q = from_record(_record())
    assert q.pillar("consistency").score is None
    assert "taxable <= total" in _quality_text(q)


def test_the_tendency_is_on_the_report_page():
    rng = np.random.default_rng(0)
    fp = ectype.Profiler(seed=0).fit(pl.DataFrame({"a": rng.normal(size=300)}))
    fp.diagnostics["quality"] = _record()
    page = report(fp).to_html_string()
    part = page[page.index('<section id="quality"'):page.index('<section id="columns"')]
    assert "taxable &lt;= total" in part or "taxable <= total" in part
