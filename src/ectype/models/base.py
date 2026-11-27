"""Plug-in protocols for statistical models.

Every model must round-trip through ``ModelSpec`` (JSON params + array refs) so fingerprints
stay declarative. ``from_spec`` must never execute code from the spec.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, ModelSpec
from ectype.registry import Registry


class MarginalModel(ABC):
    """A univariate distribution over the *non-null* values of one column.

    Values are float64 in the model's natural scale. Categorical/boolean columns are handled as
    integer codes ``0..k-1`` (the category labels live in the model's arrays). Datetimes are
    float epoch values in the column's ``datetime_unit``.
    """

    kind: ClassVar[str]
    discrete: bool = False                  # class default; wrappers may set it per instance

    @classmethod
    @abstractmethod
    def fit(cls, x: np.ndarray, *, column: ColumnSchema, policy: DisclosurePolicySpec,
            rng: np.random.Generator) -> MarginalModel:
        """Fit to a 1-D float64 array without NaNs."""

    @abstractmethod
    def cdf(self, x: np.ndarray) -> np.ndarray:
        """P(X <= x)."""

    def cdf_left(self, x: np.ndarray) -> np.ndarray:
        """P(X < x). Equals ``cdf`` for continuous models; needed for randomized PIT."""
        return self.cdf(x)

    @abstractmethod
    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Quantile function; ``u`` in (0, 1). Must be implemented in-engine (no library
        convenience samplers) so output is stable within an engine version."""

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.ppf(rng.random(n))

    def logpdf(self, x: np.ndarray) -> np.ndarray | None:
        """Log density/mass for model selection. ``None`` if not available."""
        return None

    @property
    def n_parameters(self) -> int:
        """Number of stored scalars (for size accounting on the frontier)."""
        return 0

    @abstractmethod
    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        """Serialise. Arrays go into ``store`` under names starting with ``prefix``."""

    @classmethod
    @abstractmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> MarginalModel:
        ...


class JointModel(ABC):
    """A dependence model over latent standard-normal scores (n, d)."""

    kind: ClassVar[str]

    columns: list[str]

    @classmethod
    @abstractmethod
    def fit(cls, z: np.ndarray, columns: list[str], *, policy: DisclosurePolicySpec,
            rng: np.random.Generator) -> JointModel:
        ...

    @abstractmethod
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Return (n, d) latent standard-normal scores with the fitted dependence."""

    @property
    def n_parameters(self) -> int:
        return 0

    @abstractmethod
    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        ...

    @classmethod
    @abstractmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> JointModel:
        ...


MARGINALS: Registry[MarginalModel] = Registry("marginal")
JOINTS: Registry[JointModel] = Registry("joint")

#: the joint model a profiler fits when none is named, and the one ``joint="auto"`` starts
#: from (ADR-0015)
DEFAULT_JOINT = "chain_copula"


def marginal_from_spec(spec: ModelSpec, store: ArrayStore) -> MarginalModel:
    return MARGINALS.get(spec.kind).from_spec(spec, store)


def joint_from_spec(spec: ModelSpec, store: ArrayStore) -> JointModel:
    return JOINTS.get(spec.kind).from_spec(spec, store)


def json_float(x: Any) -> float:
    """Convert numpy scalars to plain floats for JSON params."""
    return float(x)
