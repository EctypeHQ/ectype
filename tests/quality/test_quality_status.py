"""Every check of the record says whether it ran, and a check that did not says why
(ADR-0027, section 2: "a check that could not run says why")."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from quality_tables import clean_orders

import ectype
from ectype.cli import _quality_text  # type: ignore[attr-defined]
from ectype.quality.record import CHECKS


def _numbers_only(n: int = 600) -> pl.DataFrame:
    rng = np.random.default_rng(3)
    return pl.DataFrame({"a": rng.normal(size=n), "b": rng.lognormal(size=n)})


@pytest.fixture(scope="module", params=["orders", "numbers"])
def quality(request):
    df = clean_orders(0, 1500) if request.param == "orders" else _numbers_only()
    return ectype.Profiler(seed=0).fit(df).quality


def test_every_check_has_a_status_and_a_reason_when_it_did_not_run(quality):
    statuses = {c.check: c for p in quality.pillars for c in p.checks}
    assert set(statuses) == set(CHECKS)
    for c in statuses.values():
        assert c.status in ("ran", "not_applicable", "not_run"), c
        if c.status != "ran":
            # a reason that says something: not empty, and not the status repeated
            assert c.reason and c.reason.strip().lower() not in ("not run", "not_run"), c
            assert c.reason != "the analysis did not reach this check", c


def test_the_text_output_does_not_call_a_check_that_does_not_apply_not_run(quality):
    text = _quality_text(quality)
    for line in text.splitlines():
        if line.strip().startswith("not run:"):
            assert "(not run)" not in line, line
            named = [part.split(" (")[0].strip() for part in
                     line.split("not run:", 1)[1].split(";")]
            for name in named:
                c = next(x for p in quality.pillars for x in p.checks if x.check == name)
                assert c.status == "not_run", (name, c.status)
