"""The quality analysis never changes the model (ADR-0027): a fit with ``quality="off"`` has the
same content hash and generates the same rows as one with ``quality="auto"``."""

from __future__ import annotations

from quality_tables import defects

import ectype


def test_quality_off_and_auto_fit_the_same_model():
    df, _ = defects(3, n=1500)
    on = ectype.Profiler(seed=4, quality="auto").fit(df)
    off = ectype.Profiler(seed=4, quality="off").fit(df)
    assert on.quality is not None and off.quality is None
    # (the configuration records quality only when it is off: compare everything else)
    a = on.manifest.model_copy(deep=True)
    b = off.manifest.model_copy(deep=True)
    assert b.provenance.config.pop("quality") == "off"
    for m in (a, b):
        m.provenance.config_hash = ""
        m.provenance.created_at = None  # type: ignore[assignment]
    assert a.model_dump(mode="json") == b.model_dump(mode="json")
    gen_on = ectype.Generator.from_fingerprint(on).generate(400, seed=9)
    gen_off = ectype.Generator.from_fingerprint(off).generate(400, seed=9)
    assert gen_on.equals(gen_off)


def test_default_fit_hash_does_not_include_the_record():
    df, _ = defects(3, n=1500)
    fp = ectype.Profiler(seed=4).fit(df)
    h = fp.content_hash()
    fp.diagnostics.pop("quality")
    assert fp.content_hash() == h
