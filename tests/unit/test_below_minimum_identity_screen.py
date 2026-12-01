"""Fewer than ``m`` rows that break an identity do not refuse its suggestion in the row screen
(ADR-0031, R1; ``profiling.constraints._identity``, reading 150).

The identity ``c == a + b`` was screened on a sample of up to 256 rows and refused when more
than one of them broke it, while the full check allows ``max(the share, m - 1)`` rows: two
breaking rows in a table of 256 refused the suggestion that the full check keeps. Now, under a
minimum above 1, the screen allows ``m - 1`` too. All values are fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import fit, minimum

N = 256


def _table(k: int, broken: bool) -> pl.DataFrame:
    """``c == a + b`` on ``N`` rows (every row in the screen); ``k`` rows where ``c`` is off
    by 7 (plant) or ``k`` where it is right (control: no row breaks it)."""
    r = np.random.default_rng(2)
    a = r.integers(100, 1000, N)
    b = r.integers(100, 1000, N)
    c = a + b
    if broken:
        c[:k] += 7
    return pl.DataFrame({"a": a, "b": b, "c": c})


def _identities(fp) -> list[str]:
    """The stored identity suggestions, every field."""
    return sorted(s.model_dump_json() for s in fp.manifest.constraints.suggested
                  if s.family == "identity")


@pytest.mark.parametrize(("policy", "k"), [("standard", 2), ("standard", 9), ("strict", 2),
                                           ("strict", 19)])
def test_k_breaking_rows_leave_the_identity_suggested(policy, k):
    """``k`` breaking rows (2 to m - 1) store the identity suggestion as no breaking row
    does."""
    assert _identities(fit(policy, _table(0, False)))
    assert _identities(fit(policy, _table(k, True))) == _identities(fit(policy,
                                                                        _table(0, False)))


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_two_m_breaking_rows_refuse_it(policy):
    """Counter-test: 2m breaking rows of 256 (above the full check's allowance) refuse it."""
    assert not _identities(fit(policy, _table(2 * minimum(policy), True)))


def test_research_refuses_it_on_two_rows():
    """Under ``research`` the released screen: two breaking rows refuse it."""
    assert not _identities(fit("research", _table(2, True)))
