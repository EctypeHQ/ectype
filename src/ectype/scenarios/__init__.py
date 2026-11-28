"""Scenario engine (M26): mutate, merge, interpolate and extrapolate fingerprints.

Importing this package registers the scenario model kinds (marginals ``affine``, ``mixture``,
``discrete_mixture`` and the joints ``mixture_of_fingerprints`` and
``mixture_of_structured_fingerprints``), which fingerprints produced by
these operations need in order to load and generate.
"""

from ectype.scenarios.effects import effects, summarize
from ectype.scenarios.merge import (
    ExtrapolationResult,
    MixtureOfFingerprints,
    StructuredMixture,
    component_proportions,
    extrapolate,
    generate_merged,
    interpolate,
    merge,
)
from ectype.scenarios.mutate import AffineMarginal, ScenarioResult, check_rules, mutate
from ectype.scenarios.provenance import origin

__all__ = [
    "AffineMarginal",
    "ExtrapolationResult",
    "MixtureOfFingerprints",
    "ScenarioResult",
    "StructuredMixture",
    "check_rules",
    "component_proportions",
    "effects",
    "extrapolate",
    "generate_merged",
    "interpolate",
    "merge",
    "mutate",
    "origin",
    "summarize",
]
