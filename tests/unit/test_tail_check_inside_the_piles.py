"""The selection's tail check under a minimum above 1 reads the levels just inside the piles
that bringing-in by rank makes at the ends of the held-out values (decision 5 of the release review).

4a9ad41 clipped a candidate's 1% and 99% quantiles to the training split's rank-only range,
so that a count family is not judged against those piles. But a family whose tails run far
beyond the range then passes as well: on a column of whole numbers uniform on 0..99 (400
rows) a gamma passed the check (0.885 and 2.63 beyond the allowed 0.2 before) and won, and the
generated column failed its validation targets (13 of 16 against 15 of 16). The check now
compares the candidate's quantiles with the held-out values' at the first levels inside the
piles (where neither is moved by the bringing-in); with piles that leave no such level, the
clipped comparison as before. ``research`` is not touched (no bringing-in there).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.generation.generator import Generator
from ectype.profiler import Profiler


def _uniform_whole(n: int = 400, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 100, n)
    return pl.DataFrame({"a": [None if i % 37 == 0 else int(v) for i, v in enumerate(a)]})


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_uniform_whole_number_column_gets_no_family_with_long_tails(policy):
    fp = Profiler(policy, seed=0).fit(_uniform_whole())
    sel = fp.diagnostics["marginal_selection"]["a"]
    assert sel["chosen"] not in ("gamma", "lognormal"), sel["chosen"]
    out = Generator(fp).generate(2000, seed=1)["a"].drop_nulls().to_numpy()
    assert np.quantile(out, 0.99) <= 110          # a gamma put its 99% quantile far beyond


def test_the_numeric_string_form_round_trips_as_its_released_kind():
    """The same column written as text (the case of ``test_review_fixes_remaining``)."""
    rng = np.random.default_rng(0)
    a = rng.integers(0, 100, 400)
    df = pl.DataFrame({"a": [None if i % 37 == 0 else str(v) for i, v in enumerate(a)]})
    fp = Profiler(seed=0).fit(df)
    assert fp.diagnostics["marginal_selection"]["a"]["chosen"] not in ("gamma", "lognormal")
