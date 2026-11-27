"""A report on some of a table's columns: a view cut down to a selection (ADR-0016).

Pure: standard library and :mod:`ectype.reporting.view` only. The input view is never
changed; :func:`select_columns` returns a new one.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Sequence

from ectype.reporting.view import Matrix, ReportView

#: unknown names quoted in the error before the rest are counted
MAX_NAMED = 5


def _any(names: Iterable[str | None], keep: set[str]) -> bool:
    return any(n in keep for n in names if n)


def select_columns(view: ReportView, names: Sequence[str]) -> ReportView:
    """A copy of ``view`` that describes only the columns ``names``.

    Columns keep their table order and their ``index``. A pair, or a matrix entry, is kept when
    both its columns are selected; a structure (an ordering, a computed column, a sum, an entity
    group, a reference key, a weekly pattern) when at least one of its columns is; a privacy row
    when its column is. The overview (including ``overview.columns``, the source table's width),
    the rules over rows and the unread records are kept as they are.

    Raises :class:`ValueError` when a name is not a column of the view, naming up to five of
    them, and when ``names`` is empty.
    """
    if isinstance(names, str):
        raise TypeError("names must be a sequence of column names, not a single string")
    wanted = [str(n) for n in names]
    if not wanted:
        raise ValueError("no columns selected")
    present = {c.name for c in view.columns}
    unknown = list(dict.fromkeys(n for n in wanted if n not in present))
    if unknown:
        shown = ", ".join(repr(n) for n in unknown[:MAX_NAMED])
        more = f" and {len(unknown) - MAX_NAMED} more" if len(unknown) > MAX_NAMED else ""
        word = "column" if len(unknown) == 1 else "columns"
        raise ValueError(f"unknown {word}: {shown}{more}")
    keep = set(wanted)

    out = copy.deepcopy(view)
    out.columns = [c for c in out.columns if c.name in keep]

    rel = out.relationships
    rel.pairs = [p for p in rel.pairs if p.a in keep and p.b in keep]
    rel.left_out = [n for n in rel.left_out if n in keep]
    if rel.matrix is not None:
        idx = [i for i, n in enumerate(rel.matrix.columns) if n in keep]
        if len(idx) < 2:
            rel.matrix = None
        else:
            vals = rel.matrix.values
            rel.matrix = Matrix(
                columns=[rel.matrix.columns[i] for i in idx],
                values=[[vals[i][j] for j in idx] for i in idx]
                if all(len(row) == len(rel.matrix.columns) for row in vals)
                and len(vals) == len(rel.matrix.columns) else [],
            )

    st = out.structure
    st.orderings = [o for o in st.orderings
                    if _any([o.target, *o.lower, *o.upper, o.base], keep)]
    st.computed = [c for c in st.computed if _any([c.column, *c.inputs], keep)]
    st.sums = [s for s in st.sums if _any([s.total, *s.parts], keep)]
    st.entities = [g for g in st.entities
                   if _any([g.key, *(a.column for a in g.attributes)], keep)]
    st.references = [r for r in st.references if r.column in keep]
    st.weekly = [w for w in st.weekly if _any([w.column, *w.tied_to], keep)]

    pv = out.privacy
    pv.personal = [p for p in pv.personal if p.column in keep]
    pv.pooled = [p for p in pv.pooled if p.column in keep]
    pv.coarse_columns = [n for n in pv.coarse_columns if n in keep]
    return out


__all__ = ["MAX_NAMED", "select_columns"]
