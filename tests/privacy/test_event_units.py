"""The event section counts entities exactly (ADR-0029, ruling 3): with a confirmed event
sequence at a level that counts units, a mark's label, value grid and transition cell need
the minimum of entities, not the bounded minimum of rows. Fabricated customer events."""

from __future__ import annotations

import datetime as dt
import warnings
from typing import Any

import numpy as np
import polars as pl

import ectype
from ectype.fingerprint.schema import ENTITY_LEVEL

TEMPORAL = {"time_col": "t", "entity_col": "cust"}


def events(seed: int = 0) -> pl.DataFrame:
    """60 customers with 20 to 60 events; the label ``shared`` on 3 events of each of 12
    customers (36 events), the label ``alone`` on every event of one customer."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(60):
        n = int(rng.integers(20, 60))
        t0 = dt.datetime(2024, 1, 1) + dt.timedelta(hours=float(rng.uniform(0, 500)))
        gaps = np.cumsum(rng.exponential(30, n))
        kinds = rng.choice(np.array(["a", "b"], dtype=object), n)
        if c < 12:
            kinds[:3] = "shared"
        if c == 59:
            kinds[:] = "alone"
        for g, k in zip(gaps, kinds):
            rows.append((f"C{c:03d}", t0 + dt.timedelta(hours=float(g)), str(k),
                         float(rng.lognormal(3, 0.5))))
    return pl.DataFrame(rows, schema=["cust", "t", "kind", "amount"], orient="row")


def _labels(policy: str) -> list[str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp: Any = ectype.Profiler(seed=0, policy=policy, temporal=TEMPORAL).fit(events())
    sec = fp.manifest.temporal.model_extra
    return [str(x) for x in fp.arrays.get(sec["marks"]["categorical"]["kind"]["labels"])]


def test_a_label_of_twelve_customers_is_kept_one_of_one_is_pooled() -> None:
    rows = _labels("standard")
    assert "alone" in rows and "shared" in rows          # rows count: one customer suffices
    units = _labels(ENTITY_LEVEL)
    assert "alone" not in units                          # one customer
    assert "shared" in units                             # 12 customers, 36 events: exact


def test_transition_cells_need_sequences() -> None:
    from ectype.temporal.events import transition_matrix

    marginal = np.array([0.5, 0.5])
    one = [np.array([0, 1] * 20)]                         # one sequence, 39 transitions
    p_rows, _ = transition_matrix(one, 2, marginal, 10)
    p_units, _ = transition_matrix(one, 2, marginal, 10, by_sequence=True)
    assert p_rows[0, 1] == 1.0
    assert np.allclose(p_units, marginal)                 # backed off: one sequence
