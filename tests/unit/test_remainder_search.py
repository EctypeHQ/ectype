"""Protocol 0.4-F1, part B: other places where a remainder below the minimum could be stored.

Each test plants rows below the minimum next to a stored object and checks what it stores
against the fit without them (ADR-0031, table "Other places of the pattern").
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import POLICIES
from ectype.fingerprint.schema import ColumnSchema
from ectype.profiling.coordinates import fit_cells
from ectype.types import LogicalType
from ectype.validation.metrics.bivariate import Contingency


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_point_mass_cell_stores_nothing_of_rows_beside_it(policy):
    """Coordinates: a cell whose rows share one location (a dock), and ``k`` rows just beside
    it. The rows beside it are trimmed from the cell's density (they lie beyond three robust
    standard deviations of a cell whose spread is the point's), so the point mass, the mean
    and the spread are what they are without them."""
    pol = POLICIES[policy]
    m = pol.rare_cell_min
    rng = np.random.default_rng(0)
    base = np.column_stack([rng.normal(45.0, 0.5, 3000), rng.normal(7.0, 0.5, 3000)]).round(4)
    dock = np.array([[45.3, 7.2]])

    def cell(k: int) -> tuple[np.ndarray, ...]:
        near = dock + np.array([[0.0004, -0.0003]]) * np.arange(1, k + 1)[:, None]
        cells, _ = fit_cells(np.vstack([base, np.repeat(dock, 4 * m, axis=0), near]),
                             "geographic", pol)
        j = int(np.argmax(cells.atom_share))
        return cells.atom_share[j], cells.atom[j], cells.mean[j], cells.sd[j]

    none = cell(0)
    assert none[0] == 1.0
    for k in range(1, m):
        for a, b in zip(cell(k), none):
            np.testing.assert_array_equal(a, b, err_msg=f"k={k}")


def _pair_table(k: int, n: int = 5000) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    dept = rng.choice(["ops", "sales", "it", "hr"], n)
    shift = np.where(dept == "ops", rng.choice(["night", "day"], n), "day")
    shift[np.flatnonzero(dept == "hr")[:k]] = "night"
    return pl.DataFrame({"dept": dept, "shift": shift})


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_contingency_target_stores_no_remainder_below_the_minimum(policy):
    """The sealed ``bivariate.contingency`` target folds cells below ``rare_cell_min`` into
    ``suppressed``. Stored exactly (before ADR-0031), ``suppressed`` was ``k / n`` for ``k``
    planted pairs, and the planted level's kept cell ``k / n`` below the level's marginal. As a
    partition under the stored-count rule both are what they are without the plant."""
    pol = POLICIES[policy]
    cols = [ColumnSchema(name=c, physical_dtype="String", logical_type=LogicalType.CATEGORICAL)
            for c in ("dept", "shift")]
    none = Contingency().measure(_pair_table(0), cols, pol)
    for k in range(1, pol.rare_cell_min):
        got = Contingency().measure(_pair_table(k), cols, pol)
        assert got["suppressed"] == none["suppressed"] == 0.0, (k, got["suppressed"])
        cells = {(a, b): p for a, b, p in got["cells"]}
        cells0 = {(a, b): p for a, b, p in none["cells"]}
        assert set(cells) == set(cells0), k                  # no cell for (hr, night)
        m, n = pol.rare_cell_min, 5000
        for key, p in cells.items():
            # every cell a multiple of the minimum of rows (one cell holds the remainder of
            # the row count); the planted level's cell lost the planted rows, which moves it
            # by at most one multiple
            assert abs(p - cells0[key]) <= m / n + 1e-12, (k, key, p, cells0[key])
