"""Multi-table / relational synthesis (M30).

Typical use::

    from ectype.relational import (RelationalSchema, Relationship,
        RelationalProfiler, RelationalGenerator, validate_relational)

    schema = RelationalSchema(
        tables={"customers": "customer_id", "orders": "order_id"},
        relationships=[Relationship(parent="customers", parent_key="customer_id",
                                    child="orders", child_fk="customer_id")])
    rfp = RelationalProfiler(schema, policy="standard", seed=0).fit(
        {"customers": customers, "orders": orders})
    rfp.save("shop.dfpr")
    tables = RelationalGenerator(rfp).generate(n_root=1000, seed=42)
    print(validate_relational(rfp, tables).summary())
"""

from __future__ import annotations

import os

from ectype.relational.container import read_relational, write_relational
from ectype.relational.fit import (
    RelationalFingerprint,
    RelationalProfiler,
    RelationalSection,
)
from ectype.relational.generate import RelationalGenerator, generate_relational
from ectype.relational.schema import (
    CrossTableConstraint,
    RelationalSchema,
    Relationship,
    RelationshipSuggestion,
    infer_relationships,
)
from ectype.relational.validate import RelationalReport, validate_relational


def load_relational(path: str | os.PathLike[str]) -> RelationalFingerprint:
    """Load and fully validate a ``.dfpr`` relational fingerprint."""
    return read_relational(path)


__all__ = [
    "CrossTableConstraint",
    "RelationalFingerprint",
    "RelationalGenerator",
    "RelationalProfiler",
    "RelationalReport",
    "RelationalSchema",
    "RelationalSection",
    "Relationship",
    "RelationshipSuggestion",
    "generate_relational",
    "infer_relationships",
    "load_relational",
    "read_relational",
    "validate_relational",
    "write_relational",
]
