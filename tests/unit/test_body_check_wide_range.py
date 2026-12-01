"""The count family's body check (``univariate._body_check``, a77cb6c, under a minimum above 1)
on a column whose rank-only range spans many integers: the dense lattice of every integer in
the range asked for 562 GiB on a fabricated column under ``strict`` (2,000 rows, 95 % zeros,
5 % between 1e10 and 1e11; the rented machine's column set of decision 5) and the fit failed.
Above ``BODY_LATTICE_MAX`` cells the check reads the distinct values and the gaps between
them; at or below it the dense lattice is kept, so no result that was computed changes."""

from __future__ import annotations

import numpy as np

from ectype.models.marginals import PoissonMarginal
from ectype.profiling import univariate as u


def _values(n: int, top: float, seed: int = 3) -> np.ndarray:
    r = np.random.default_rng(seed)
    return np.where(r.random(n) < 0.95, 0.0, np.floor(r.uniform(top / 10, top, n)))


def test_a_wide_range_is_checked_without_a_dense_lattice():
    v = _values(2000, 1e11)
    model = PoissonMarginal(lam=float(v.mean()))
    p, dist = u._body_check(model, v)
    assert 0.0 <= p <= 1.0 and 0.0 <= dist <= 1.0
    assert p < 1e-6                  # a Poisson at the mean does not hold two piles


def test_below_the_limit_the_dense_lattice_is_kept_bit_for_bit():
    r = np.random.default_rng(5)
    v = r.poisson(30.0, 4000).astype(np.float64)
    model = PoissonMarginal(lam=30.0)
    dense = u._body_check_dense(model, v)
    assert u._body_check(model, v) == dense


def test_the_sparse_form_agrees_with_the_dense_lattice_on_its_distance():
    """On a range the dense lattice can hold, the sparse form's distance is the dense one's
    (both are the largest gap of the cumulative shares, read where it can be largest)."""
    v = _values(3000, 5e4, seed=8)
    model = PoissonMarginal(lam=float(v.mean()))
    assert abs(u._body_check_sparse(model, v)[1] - u._body_check_dense(model, v)[1]) < 1e-12
