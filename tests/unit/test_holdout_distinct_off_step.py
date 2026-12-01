"""The selection's holdout distinct count reads no value off the step held by fewer than m rows
(ADR-0031; the sweep's place even_support x off_step 150:19:strict).

A column of even numbers (2 x Poisson(30), 150 rows); the plant moves 19 rows (m - 1 under
strict) one unit off the step, the control keeps other even values there (the sweep's frames,
`even_support:off_step:150:19:strict:body:0`). Since 07935c0a no parametric family passes, and
the fallback is the first non-parametric candidate whose holdout checks pass. The distinct
check counts the holdout's distinct values exactly: the plant's odd values add values of their
own (12 against 10 on the 30-row holdout), the finite support's violation falls under 1 (0.92
against 1.26), and the plant's column is a coarse summary (with the warning "too few rows for
a policy-safe quantile") where the control's is the mixed model with a level-step lattice.
Fewer than m rows off the step decide the step nothing (dd2b4ea0); they decide this nothing
either. Not repaired in 0.3.2: a strict expected failure, open (ADR-0031, "Open places").
"""

from __future__ import annotations

import numpy as np
import pytest

from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.profiling.univariate import fit_marginal
from ectype.rng import stream
from ectype.types import LogicalType, Role

BASE = [70, 48, 62, 52, 60, 48, 34, 68, 66, 70, 52, 58, 72, 66, 56, 68, 56, 56, 48, 62, 74, 46,
        46, 50, 52, 50, 50, 64, 48, 54, 42, 54, 46, 46, 66, 54, 58, 68, 38, 60, 60, 48, 56, 78,
        74, 54, 46, 44, 42, 48, 64, 82, 80, 64, 70, 54, 56, 58, 54, 62, 66, 68, 34, 64, 64, 72,
        54, 48, 44, 50, 66, 60, 54, 78, 68, 60, 68, 52, 72, 60, 60, 58, 72, 56, 42, 72, 58, 68,
        66, 48, 62, 62, 66, 44, 44, 58, 36, 50, 48, 62, 64, 42, 54, 64, 60, 56, 44, 34, 64, 72,
        46, 56, 84, 64, 52, 52, 34, 62, 62, 56, 70, 68, 58, 74, 54, 46, 66, 52, 58, 54, 58, 60,
        50, 90, 54, 56, 48, 68, 64, 68, 74, 44, 46, 72, 80, 58, 44, 60, 62, 52]
ROWS = [1, 8, 18, 45, 48, 55, 58, 63, 83, 92, 99, 103, 105, 107, 117, 119, 126, 132, 144]
OFF = [59, 57, 61, 57, 57, 57, 63, 61, 59, 57, 57, 55, 57, 55, 63, 63, 61, 61, 57]
COL = ColumnSchema(name="v", logical_type=LogicalType.DISCRETE, role=Role.FEATURE,
                   physical_dtype="Int64", integer_valued=True)


def _fit(values):
    model, diag = fit_marginal(np.asarray(values, dtype=np.float64), COL,
                               resolve_policy("strict"), stream(0, "probe"))
    return model.kind, diag["chosen"], np.asarray(getattr(model, "level_steps", [])).tolist()


@pytest.mark.xfail(strict=True, reason="fewer rows than the minimum off the step move the "
                   "held-out distinct count and the model chosen; open, see ADR-0031")
def test_m_minus_1_rows_off_the_step_choose_no_other_model():
    plant = list(BASE)
    for i, v in zip(ROWS, OFF):
        plant[i] = v
    assert sum(1 for v in plant if v % 2) == 19
    assert _fit(plant) == _fit(BASE)
