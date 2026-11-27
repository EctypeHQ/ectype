"""Built-in plug-in registration.

Model kinds are registered by importing their modules. ``load_builtin_plugins`` imports every
built-in module that registers a kind, so a fingerprint produced by any feature (calibration,
scenarios, temporal, ...) can be compiled by a fresh process. Third-party plug-ins are never
loaded implicitly.
"""

from __future__ import annotations

import importlib

_BUILTIN = (
    "ectype.models.marginals",
    "ectype.models.copulas",
    "ectype.models.mixtures",
    "ectype.models.vines",
    "ectype.models.forest",
    "ectype.models.chain",
    "ectype.models.neural",
    "ectype.calibration.adjustments",
    "ectype.scenarios.mutate",
    "ectype.scenarios.merge",
    "ectype.validation.metrics",
)

_loaded = False


def load_builtin_plugins() -> None:
    global _loaded
    if _loaded:
        return
    for name in _BUILTIN:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as e:   # optional module not present in this build
            if e.name != name:
                raise
    _loaded = True
