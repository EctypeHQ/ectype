"""The local page of examples (ADR-0027, section 7): marked, and complete for planted rows."""

from __future__ import annotations

from quality_tables import defects

import ectype
from ectype.quality.examples import WARNING


def test_details_page_is_marked_and_shows_examples(tmp_path):
    df, _ = defects(2, n=3000)
    fp = ectype.Profiler(seed=2).fit(df)
    out = ectype.quality.details(df, fp, tmp_path / "details.html")
    page = out.read_text(encoding="utf-8")
    assert "Holds values from the data" in page and WARNING[:40] in page
    assert "-999999" in page and "1900-01-01" in page
    scored = [f for f in fp.quality.findings if f.scored]
    assert page.count("<table>") >= len(scored) - 2
    # nothing of the page went into the fingerprint
    assert "details" not in fp.quality.to_dict()
