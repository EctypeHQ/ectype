"""Missingness metrics.

``missingness.co_missing`` stores ``{"both": p11, "a": pa, "b": pb}``: the fraction of rows where
both columns are null and each marginal null rate. Any rate whose underlying row count is below
``rare_cell_min`` is stored as 0 (suppressed). Distance = max absolute difference of the three
rates (default tolerance 0.02).
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
import polars as pl

from ectype.fingerprint.disclosure import stored_share
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.validation.metrics.base import METRICS, Metric
from ectype.validation.metrics.univariate import frame_support


def null_mask(s: pl.Series) -> np.ndarray:
    m = s.is_null()
    if s.dtype.is_float():
        m = m | s.is_nan().fill_null(False)
    return m.to_numpy().astype(bool)


@METRICS.register()
class CoMissing(Metric):
    kind = "missingness.co_missing"
    family = "missingness.co_missing"
    arity: ClassVar[Literal[1, 2, "all"]] = 2
    default_tolerance = 0.02

    @classmethod
    def applies_to(cls, columns: tuple[ColumnSchema, ...]) -> bool:
        return len(columns) == 2

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        n = df.height
        if n == 0:
            return {"both": 0.0, "a": 0.0, "b": 0.0}
        ma = null_mask(df[columns[0].name])
        mb = null_mask(df[columns[1].name])
        sup = frame_support(df)

        def rate(mask: np.ndarray) -> float:
            if sup is not None:
                return sup.stored_share(mask, n)         # (in privacy units, ADR-0029)
            return stored_share(int(mask.sum()), n, policy)        # ADR-0031

        return {"both": rate(ma & mb), "a": rate(ma), "b": rate(mb)}

    def distance(self, reference: Any, candidate: Any) -> float:
        return max(abs(float(reference[k]) - float(candidate[k])) for k in ("both", "a", "b"))
