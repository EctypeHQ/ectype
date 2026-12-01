"""Metric protocol.

A metric turns data into a JSON-safe *summary value* (``measure``) and compares two summary
values with a normalized, non-negative *distance* (``distance``; 0 = identical). Targets store
reference summary values; the validator measures synthetic data the same way and compares.
Fingerprint-vs-fingerprint comparison compares stored values directly, with no data.

Summary values are subject to the disclosure policy (e.g. quantile resolution, minimum cell
support) - metrics must coarsen what they store via ``policy``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Literal

import numpy as np
import polars as pl

from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.registry import Registry
from ectype.types import LogicalType


class Metric(ABC):
    kind: ClassVar[str]                 # registry key, e.g. "univariate.wasserstein"
    family: ClassVar[str]               # partition unit for sealing (usually == kind)
    arity: ClassVar[Literal[1, 2, "all"]]
    #: default tolerance on ``distance`` if no noise-floor estimate is available
    default_tolerance: ClassVar[float] = 0.05
    #: a target of the fourth form (ADR-0031): its value is a function of magnitudes, which
    #: the fit measures on ``rank_only`` values, so the fit writes the number brought in on
    #: each side into the target (``disclosure.RANK_ONLY_PARAM``) and a candidate is measured
    #: the same way, at the reference's level (``targets.measured_as_reference``).
    #: ``tests/unit/test_rank_only_candidate.py`` walks the registry: a metric whose distance
    #: moves when a candidate's far values replace their tail control must set it.
    rank_only: ClassVar[bool] = False

    @classmethod
    def applies_to(cls, columns: tuple[ColumnSchema, ...]) -> bool:
        """Whether this metric is meaningful for the given column types."""
        return True

    @abstractmethod
    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        """JSON-safe summary of ``df[columns]`` (policy-coarsened)."""

    @abstractmethod
    def distance(self, reference: Any, candidate: Any) -> float:
        """Normalized distance >= 0 between two summaries (0 = identical)."""

    def noise_floor(self, df: pl.DataFrame, columns: list[ColumnSchema],
                    policy: DisclosurePolicySpec, rng: np.random.Generator,
                    n_boot: int = 20, sample_size: int | None = None) -> float:
        """Typical distance between the full-data summary and a resample-of-size-n summary.

        Used to set tolerances: a synthetic sample of size n cannot be expected to be closer
        than sampling noise. Default: bootstrap with replacement.
        """
        ref = self.measure(df, columns, policy)
        n = df.height if sample_size is None else min(sample_size, df.height)
        if n == 0:
            return 0.0
        ds = []
        for _ in range(n_boot):
            idx = rng.integers(0, df.height, size=n)
            ds.append(self.distance(ref, self.measure(df[idx], columns, policy)))
        return float(np.quantile(ds, 0.95))


METRICS: Registry[Metric] = Registry("metric")

NUMERIC_TYPES = (LogicalType.CONTINUOUS, LogicalType.DISCRETE, LogicalType.DATETIME)
CATEGORY_TYPES = (LogicalType.CATEGORICAL, LogicalType.BOOLEAN)
