"""The report's adapter knows every field of the manifest (ADR-0016 section 4).

Checked from the published JSON Schema, without fitting anything: a field added to the
manifest fails here, in under a second, until ``ectype/reporting/adapter.py`` describes it
(or lists it among the keys it deliberately does not show) in the same change. The
vocabulary the adapter has words for (roles, logical types, transform kinds, methods and
modes) is checked against the engine's own lists the same way.
"""

from __future__ import annotations

import pytest

from ectype.fingerprint.schema import manifest_json_schema
from ectype.reporting import adapter
from ectype.reporting.view import HANDLINGS
from ectype.types import LogicalType, Role

#: schema definition -> the adapter's level for it
LEVELS = {
    "Manifest": "manifest",
    "DatasetInfo": "dataset",
    "ColumnSchema": "column",
    "DisclosurePolicySpec": "disclosure_policy",
    "DisclosureDiagnostics": "disclosure_diagnostics",
    "ModelSection": "model",
    "ConstraintsSection": "constraints",
    "Provenance": "provenance",
}

ADVICE = ("describe the new field in src/ectype/reporting/adapter.py (read it into the view, "
          "or add it to KNOWN_KEYS[{level!r}] as a key deliberately not shown) in the same "
          "change that adds it to the manifest")


def _properties(definition: str) -> set[str]:
    schema = manifest_json_schema()
    node = schema if definition == "Manifest" else schema.get("$defs", {})[definition]
    return set(node.get("properties", {}))


@pytest.mark.parametrize("definition", sorted(LEVELS))
def test_adapter_covers_the_schema(definition):
    level = LEVELS[definition]
    props = _properties(definition)
    assert props, f"the schema has no properties for {definition}"
    missing = sorted(props - adapter.KNOWN_KEYS[level])
    assert not missing, (f"{definition} has field(s) {missing} that the profile report does "
                         f"not know: " + ADVICE.format(level=level))


def test_every_role_has_a_handling():
    for role in Role:
        assert role.value in adapter.ROLE_HANDLING, (
            f"role {role.value!r} has no handling in the profile report: add it to "
            f"ROLE_HANDLING in src/ectype/reporting/adapter.py")
        assert adapter.ROLE_HANDLING[role.value] in HANDLINGS


def test_every_logical_type_is_known():
    unknown = sorted(t.value for t in LogicalType if t.value not in adapter.LOGICAL_TYPES)
    assert not unknown, (f"logical type(s) {unknown} are unknown to the profile report: add "
                         f"them to LOGICAL_TYPES in src/ectype/reporting/adapter.py")


def test_the_adapter_knows_the_engine_vocabulary():
    from ectype.profiling import calendar, entity, structure, sums

    pairs = [
        ("TRANSFORM_KINDS", structure.KINDS),
        ("ORDERING_METHODS", structure.ORDERING_METHODS),
        ("CALENDAR_METHODS", calendar.METHODS),
        ("ENTITY_METHODS", entity.METHODS),
        ("SUM_MODES", sums.MODES),
        ("SUM_ROUNDINGS", sums.ROUNDINGS),
    ]
    for name, engine in pairs:
        missing = sorted(set(engine) - getattr(adapter, name))
        assert not missing, (f"the engine knows {missing} that the profile report does not: "
                             f"add them to {name} in src/ectype/reporting/adapter.py and "
                             f"describe them")


def test_the_adapter_knows_the_association_measures():
    from ectype.fingerprint.schema import ColumnSchema
    from ectype.profiling import bivariate

    kinds = list(LogicalType)
    found = set()
    for a in kinds:
        for b in kinds:
            m = bivariate._measure_for(
                ColumnSchema(name="a", logical_type=a, physical_dtype="x"),
                ColumnSchema(name="b", logical_type=b, physical_dtype="x"))
            if m is not None:
                found.add(m)
    assert found and found <= adapter.MEASURES, sorted(found - adapter.MEASURES)


def test_every_marginal_kind_of_the_engine_can_be_drawn():
    """A marginal kind the engine registers is drawn by the engine's own code; this checks
    that the adapter's registry sees the built-in kinds."""
    from ectype.models.base import MARGINALS

    for kind in ("normal", "lognormal", "gamma", "beta", "uniform", "empirical", "summary",
                 "poisson", "negbinom", "discrete_empirical", "categorical", "mixed"):
        assert kind in MARGINALS
