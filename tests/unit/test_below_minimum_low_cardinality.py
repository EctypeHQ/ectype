"""Labels of fewer than ``m`` rows do not refuse a categorical's value-implies candidates
(ADR-0031, R4; ``profiling.constraints`` ``MAX_LOW_CARDINALITY`` read on the labels of
``_prepare``, reading 142).

A categorical gave value-implies candidates ("x is L00 implies y is empty") only with at most
20 labels, counted with the rare ones: one row with a new label made 21 and the suggestion
was not stored. Now, under a minimum above 1, the labels left with ``m - 1`` rows taken away
are counted. All values are fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import fit, minimum

N = 2000


def _table(rare: int, k: int, planted: bool) -> pl.DataFrame:
    """``x``: 18 labels of about 110 rows, ``rare`` single-row labels, and ``k`` rows of new
    single-row labels (plant) or of label L01 (control); ``y`` is empty exactly where ``x`` is
    L00."""
    r = np.random.default_rng(3)
    x = [f"L{int(v):02d}" for v in r.integers(0, 18, N)]
    for j in range(rare):
        x[100 + j] = f"R{j:02d}" if x[100 + j] != "L00" else x[100 + j]
    for j in range(k):
        i = 500 + j
        if x[i] == "L00":
            continue
        x[i] = f"N{j:02d}" if planted else "L01"
    y = [None if v == "L00" else float(r.normal()) for v in x]
    return pl.DataFrame({"x": x, "y": y})


def _implies(fp) -> list[str]:
    return sorted(s.model_dump_json() for s in fp.manifest.constraints.suggested
                  if s.family == "nullability")


@pytest.mark.parametrize(("policy", "k"), [("standard", 1), ("standard", 9), ("strict", 1),
                                           ("strict", 19)])
def test_k_rows_of_new_labels_leave_the_value_implies_suggestion(policy, k):
    """With 20 labels (18 common, 2 rare), ``k`` rows of new labels store the suggestions
    that ``k`` rows of a common label do: the same suggestions, and every field of those
    that do not name L01 (the control's k rows are L01's, so its own statistics move by
    their share, outside the rule by design)."""
    a, b = fit(policy, _table(2, k, True)), fit(policy, _table(2, k, False))
    assert _implies(b)
    expr = [sorted(s.expression for s in f.manifest.constraints.suggested
                   if s.family == "nullability") for f in (a, b)]
    assert expr[0] == expr[1]
    assert [s for s in _implies(a) if "L01" not in s] == \
        [s for s in _implies(b) if "L01" not in s]


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_many_labels_of_m_rows_refuse_it(policy):
    """Counter-test: 3 more labels of 2m rows each (21 labels held by at least m rows) refuse
    the candidates."""
    m = minimum(policy)
    df = _table(0, 0, False)
    x = df["x"].to_list()
    for j in range(3):
        for i in range(2 * m):
            idx = 1000 + j * 2 * m + i
            if x[idx] != "L00":
                x[idx] = f"M{j}"
    df = df.with_columns(pl.Series("x", x))
    assert not _implies(fit(policy, df))


def _fd_table(k: int, planted: bool) -> pl.DataFrame:
    """``x`` -> ``y`` one to one over 6 labels each (about 330 rows each); ``k`` rows of ``y``
    hold new single-row labels (plant) or the label ``x`` gives them (control)."""
    r = np.random.default_rng(4)
    xs = r.integers(0, 6, N)
    x = [f"X{int(v)}" for v in xs]
    y = [f"Y{int(v)}" for v in xs]
    for j in range(k):
        if planted:
            y[j] = f"Z{j:02d}"
    return pl.DataFrame({"x": x, "y": y, "z": r.normal(size=N)})


def _fds(fp) -> list[tuple]:
    return sorted((s.evidence.get("determinant"), s.evidence.get("dependent"))
                  for s in fp.manifest.constraints.suggested if s.family == "fd")


@pytest.mark.parametrize(("policy", "k"), [("standard", 1), ("standard", 9), ("strict", 1),
                                           ("strict", 19)])
def test_k_rows_of_new_dependent_labels_leave_the_fd_candidate(policy, k):
    """``k`` rows whose dependent holds a new label (``ky`` 7 against ``kx`` 6 counted raw)
    leave the candidate ``x -> y`` as the control has it."""
    a, b = fit(policy, _fd_table(k, True)), fit(policy, _fd_table(k, False))
    assert ("x", "y") in _fds(b)
    assert ("x", "y") in _fds(a)


def test_research_counts_every_label():
    """Under ``research`` one rare label more (21) refuses them, as released."""
    assert _implies(fit("research", _table(2, 0, False)))
    assert not _implies(fit("research", _table(2, 1, True)))
