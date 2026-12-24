"""Conditional sampling for the chain copula, outside the package (feasibility prototype for
ADR-0030; nothing under ``src/ectype`` is changed).

``ChainCopula.sample`` draws every latent column in chain order from the column's trees given
the columns before it. Drawing *given the values of a prefix of that order* needs no new model
and stores nothing new: the prefix columns are put into the sampling state the way the fit's
``_encode`` puts training rows there (atom, predictor bin, de-jittered score, missingness), and
the draw loop then continues from the first column after the prefix with the existing
``_draw``. That is all this module does (:func:`sample_given`).

:func:`check_equivalence` is the test the real implementation would carry: with the prefix
taken from an unconditional draw and the random stream consumed as ``sample`` consumes it,
the conditional draw reproduces ``sample`` bit for bit.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import special

from ectype.models import chain as ch


def prefix_length(cc: ch.ChainCopula, names: Sequence[str]) -> int:
    """How many leading columns of the chain order are the columns ``names`` (all of them,
    in any order). Raises when they are not a prefix of the order."""
    want = {cc.columns.index(n) for n in names}
    order = [int(j) for j in cc.order]
    k = len(want)
    if set(order[:k]) != want:
        placed = [cc.columns[j] for j in order[:k]]
        raise ValueError(f"conditioning columns are not the first {k} of the chain order: "
                         f"{placed}")
    return k


def sample_given(cc: ch.ChainCopula, names: Sequence[str], z_prefix: np.ndarray,
                 rng: np.random.Generator, *, consume_prefix: bool = False) -> np.ndarray:
    """Latent rows (all columns, in ``cc.columns`` order) whose columns ``names`` are the
    given latent scores ``z_prefix`` (rows x len(names), columns in the order of ``names``)
    and whose other columns are drawn from the chain given them.

    ``names`` must be exactly the first ``len(names)`` columns of the chain order.
    ``consume_prefix`` draws (and discards) the uniforms ``sample`` would have used for the
    prefix columns, so that a prefix taken from ``sample`` gives back ``sample``'s rows (the
    equivalence test); generation does not need it."""
    k = prefix_length(cc, names)
    z_prefix = np.asarray(z_prefix, dtype=np.float64)
    n, d = z_prefix.shape[0], len(cc.columns)
    st = ch._State(n, d)
    pos = {cc.columns.index(c): i for i, c in enumerate(names)}
    u = special.ndtr(z_prefix)
    for j in (int(j) for j in cc.order[:k]):
        # the fit's _encode, column by column (indicators and parents come first in the order)
        col = cc._cols[j]
        if consume_prefix:
            rng.random((4, n))
        missing = st.atom[:, col.indicator] == 1 if col.indicator >= 0 else None
        prow = col.table_rows(st.atom, st.missing)
        uj = u[:, pos[j]]
        atom = col.assign(uj, prow)
        up = np.full(n, np.nan)
        if col.kind == ch.KIND_CONTINUOUS:
            cont = atom < 0
            up[cont] = col.excise(uj[cont])
        st.put(j, col, z_prefix[:, pos[j]], atom, up, prow, missing)
    for j in cc.order[k:]:
        ch._draw(cc._runtime[int(j)], st, rng.random((4, n)))
    return st.z


def check_equivalence(cc: ch.ChainCopula, names: Sequence[str], n: int = 2000,
                      seed: int = 0) -> float:
    """Largest absolute difference between ``sample(n)`` and the conditional draw given the
    prefix of that very sample, with the same stream: 0.0 when the conditional path is the
    unconditional one cut in two."""
    full = cc.sample(n, np.random.default_rng(seed))
    idx = [cc.columns.index(c) for c in names]
    again = sample_given(cc, names, full[:, idx], np.random.default_rng(seed),
                         consume_prefix=True)
    return float(np.max(np.abs(full - again)))
