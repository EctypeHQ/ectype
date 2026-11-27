"""Scenario engine (M26): mutate, merge, interpolate and extrapolate fingerprints.

Importing this package registers the scenario model kinds (marginals ``affine``, ``mixture``,
``discrete_mixture`` and the joint ``mixture_of_fingerprints``), which fingerprints produced by
these operations need in order to load and generate.
"""

from ectype.scenarios.merge import (
    ExtrapolationResult,
    MixtureOfFingerprints,
    component_proportions,
    extrapolate,
    generate_merged,
    interpolate,
    merge,
)
from ectype.scenarios.mutate import AffineMarginal, ScenarioResult, mutate

__all__ = [
    "AffineMarginal",
    "ExtrapolationResult",
    "MixtureOfFingerprints",
    "ScenarioResult",
    "component_proportions",
    "extrapolate",
    "generate_merged",
    "interpolate",
    "merge",
    "mutate",
]
