"""With ``email_domains="providers"`` the stored domain weights, the pool's weight and the
pool's count follow the stored counts of the rows (ADR-0031, R6; ``profiling.shapes.
email_spec``).

The weights were exact shares of the addresses (3 digits) and the pool count was
``rest / size_law_mean`` of the exact rows of the rare domains: ``k`` addresses moved from a
provider to a rare domain changed both. Now, under a minimum above 1, they are formed from
stored counts. All values are fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import fit

N = 4_000
_L = np.array(list("abcdefghijklmnopqrstuvwxyz"))


def _addresses(k: int, planted: bool, gmail: int = 2004, rare: int = 395) -> pl.DataFrame:
    """Distinct ``letters.letters`` addresses: ``gmail`` at gmail.com, 1,000 at yahoo.com,
    ``rare`` at single-row domains and the rest at company.test; ``k`` of the gmail rows
    written at new single-row domains (plant) or at gmail.com (control)."""
    r = np.random.default_rng(31)
    out = []
    for i in range(N):
        local = f"{''.join(_L[r.integers(0, 26, 6)])}.{''.join(_L[r.integers(0, 26, 6)])}"
        if i < gmail:
            dom = f"new{i}.test" if planted and i < k else "gmail.com"
        elif i < gmail + 1000:
            dom = "yahoo.com"
        elif i < gmail + 1000 + rare:
            dom = f"rare{i}.test"
        else:
            dom = "company.test"
        out.append(f"{local}@{dom}")
    return pl.DataFrame({"email": out, "x": np.random.default_rng(3).normal(0, 1, N)})


def _domains(fp) -> dict:
    e = fp.manifest.model.identifiers["email"].params["email"]
    return {"domains": e["domains"], "stand_in_weights": [d["weight"] for d in
                                                           e["stand_in_domains"]],
            "pool": {k: v for k, v in (e.get("pool") or {}).items() if k != "base"}}


#: (policy, k, gmail rows, rare rows): gmail's rows less k and the pooled rows plus k store
#: the same multiple of m as the control's (2,000 and 400), clear of the stored counts' edge
@pytest.mark.parametrize(("policy", "k", "gmail", "rare"),
                         [("standard", 1, 2004, 395), ("standard", 9, 2004, 395),
                          ("strict", 1, 2009, 390), ("strict", 19, 2009, 390)])
def test_k_addresses_at_rare_domains_store_the_provider_weights(policy, k, gmail, rare):
    """``k`` gmail addresses written at new single-row domains store the domain weights and
    the pool that the control stores."""
    a = _domains(fit(policy, _addresses(k, True, gmail, rare), email_domains="providers"))
    b = _domains(fit(policy, _addresses(k, False, gmail, rare), email_domains="providers"))
    assert b["pool"]
    assert a == b


def test_research_weights_are_exact_shares():
    """Under ``research`` the exact shares, as released."""
    a = _domains(fit("research", _addresses(1, True), email_domains="providers"))
    b = _domains(fit("research", _addresses(1, False), email_domains="providers"))
    assert a != b
