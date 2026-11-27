"""Relational schema: tables, primary keys and parent -> child foreign-key relationships.

``RelationalSchema`` is a pydantic model validated on construction:

* table names are safe identifiers (``[A-Za-z0-9_-]``, they become ``tables/<name>.dfp``
  members of the ``.dfpr`` container);
* every relationship names known tables, the parent key is the parent's primary key, the child
  is not its own parent and the foreign key is not the child's primary key;
* the parent -> child graph is acyclic (a forest of hierarchies is the common case; a table with
  several parents is a valid schema but the M30 generator supports one parent per table).

:func:`infer_relationships` proposes relationships from data (name match + value inclusion).
Its output is evidence for a human, never binding.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, cast

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ectype.errors import ProfilingError

_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,127}$")
#: Helper-column prefixes reserved by the relational layer.
COUNT_PREFIX = "__n_"
PARENT_PREFIX = "__parent_"


def count_column(child: str) -> str:
    """Name of the per-parent child-count helper column added to the parent table."""
    return f"{COUNT_PREFIX}{child}"


def parent_column(col: str) -> str:
    """Name of the parent-attribute helper column joined onto child rows."""
    return f"{PARENT_PREFIX}{col}"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Relationship(_Model):
    """``child.child_fk`` references ``parent.parent_key`` (one parent, many children)."""

    parent: str
    parent_key: str
    child: str
    child_fk: str

    @property
    def key(self) -> str:
        return f"{self.parent}.{self.parent_key}->{self.child}.{self.child_fk}"


class CrossTableConstraint(_Model):
    """A hard constraint over a child row joined with its parent row.

    ``expression`` uses the normal expression grammar; child columns are referenced by name and
    parent columns as ``parent.<col>`` (rewritten to the backquoted joined column
    ```parent.<col>```), e.g. ``"order_day >= parent.signup_day"``. Enforced by rejection per
    child row at generation time.
    """

    id: str
    child: str
    expression: str
    description: str | None = None


class RelationalSchema(_Model):
    """``tables`` maps table name -> primary-key column."""

    tables: dict[str, str]
    relationships: list[Relationship] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> RelationalSchema:
        if not self.tables:
            raise ValueError("a relational schema needs at least one table")
        for name, pk in self.tables.items():
            if not _NAME_RE.match(name):
                raise ValueError(f"invalid table name {name!r}: use letters, digits, '_' "
                                 f"and '-' only")
            if not pk:
                raise ValueError(f"table {name!r} has an empty primary key")
        seen = set()
        for r in self.relationships:
            for t in (r.parent, r.child):
                if t not in self.tables:
                    raise ValueError(f"relationship {r.key} references unknown table {t!r}")
            if r.parent == r.child:
                raise ValueError(f"self-referencing relationship {r.key} is not supported")
            if r.parent_key != self.tables[r.parent]:
                raise ValueError(f"relationship {r.key}: parent key must be the primary key "
                                 f"{self.tables[r.parent]!r} of {r.parent!r}")
            if r.child_fk == self.tables[r.child]:
                raise ValueError(f"relationship {r.key}: the foreign key cannot be the child's "
                                 f"primary key")
            if (r.parent, r.child) in seen:
                raise ValueError(f"duplicate relationship between {r.parent!r} and "
                                 f"{r.child!r}")
            seen.add((r.parent, r.child))
        self.topological_order()   # raises on cycles
        return self

    # -- graph helpers ---------------------------------------------------------------------
    def parents_of(self, table: str) -> list[Relationship]:
        return [r for r in self.relationships if r.child == table]

    def children_of(self, table: str) -> list[Relationship]:
        return [r for r in self.relationships if r.parent == table]

    @property
    def roots(self) -> list[str]:
        children = {r.child for r in self.relationships}
        return [t for t in self.tables if t not in children]

    def topological_order(self) -> list[str]:
        """Parents before children (stable: schema order among ready tables)."""
        indeg = {t: 0 for t in self.tables}
        for r in self.relationships:
            indeg[r.child] += 1
        order: list[str] = []
        ready = [t for t in self.tables if indeg[t] == 0]
        while ready:
            t = ready.pop(0)
            order.append(t)
            for r in self.relationships:
                if r.parent == t:
                    indeg[r.child] -= 1
                    if indeg[r.child] == 0:
                        ready.append(r.child)
        if len(order) != len(self.tables):
            cyc = sorted(t for t, d in indeg.items() if d > 0)
            raise ValueError(f"relationships contain a cycle among tables {cyc}")
        return order

    def check_tables(self, tables: dict[str, pl.DataFrame]) -> None:
        """Keys exist in the data, primary keys are unique and non-null."""
        missing = sorted(set(self.tables) - set(tables))
        if missing:
            raise ProfilingError(f"tables missing from the input: {missing}")
        for name, pk in self.tables.items():
            df = tables[name]
            if pk not in df.columns:
                raise ProfilingError(f"primary key {pk!r} not found in table {name!r}")
            s = df.get_column(pk)
            if s.null_count():
                raise ProfilingError(f"primary key {name}.{pk} has nulls")
            if s.n_unique() != s.len():
                raise ProfilingError(f"primary key {name}.{pk} is not unique")
        for r in self.relationships:
            if r.child_fk not in tables[r.child].columns:
                raise ProfilingError(f"foreign key {r.child}.{r.child_fk} not found")


# ---------------------------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------------------------


@dataclass
class RelationshipSuggestion:
    """A proposed relationship with its evidence (not binding)."""

    relationship: Relationship
    inclusion: float              # share of non-null child values found among parent keys
    name_match: str | None        # which naming rule matched, if any
    child_coverage: float         # share of child rows with a non-null FK
    parent_coverage: float        # share of parent keys referenced at least once
    score: float
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {**self.relationship.model_dump(), "inclusion": self.inclusion,
                "name_match": self.name_match, "child_coverage": self.child_coverage,
                "parent_coverage": self.parent_coverage, "score": self.score,
                "evidence": list(self.evidence)}


def _singular(name: str) -> str:
    n = name.lower()
    if n.endswith("ies") and len(n) > 3:
        return n[:-3] + "y"
    if n.endswith("ses") or n.endswith("xes"):
        return n[:-2]
    if n.endswith("s") and not n.endswith("ss"):
        return n[:-1]
    return n


def _name_rule(parent: str, pk: str, fk: str) -> str | None:
    f, k, p = fk.lower(), pk.lower(), parent.lower()
    s = _singular(parent)
    if f == k and k != "id":
        return "same_name"
    if k == "id" and f in (f"{s}_id", f"{p}_id", f"{s}id"):
        return "table_id"
    if f in (f"{s}_{k}", f"{p}_{k}"):
        return "table_prefixed_key"
    if f.endswith(f"_{k}") and k != "id":
        return "key_suffix"
    return None


def _key_candidates(name: str, df: pl.DataFrame) -> list[str]:
    out = []
    for c in df.columns:
        s = df.get_column(c)
        if s.dtype.is_float() or s.len() == 0 or s.null_count():
            continue
        if not (s.dtype.is_integer() or s.dtype == pl.String):
            continue
        if s.n_unique() == s.len():
            out.append(c)
    hint = {"id", f"{_singular(name)}_id", f"{name.lower()}_id"}
    out.sort(key=lambda c: (c.lower() not in hint, not c.lower().endswith("id"), c))
    return out


def infer_relationships(tables: dict[str, pl.DataFrame], *, min_inclusion: float = 0.99,
                        require_name_match: bool = True,
                        primary_keys: dict[str, str] | None = None
                        ) -> list[RelationshipSuggestion]:
    """Suggest foreign keys: a child column whose non-null values are (>= ``min_inclusion``)
    contained in a parent's unique key column, preferably with a matching name.

    ``primary_keys`` pins the key per table; otherwise every unique, non-null integer/string
    column is a key candidate. Suggestions are sorted by score (best first)."""
    pks = dict(primary_keys or {})
    keys = {t: ([pks[t]] if t in pks else _key_candidates(t, df)) for t, df in tables.items()}
    out: list[RelationshipSuggestion] = []
    for parent, pdf in tables.items():
        for pk in keys[parent]:
            if pk not in pdf.columns:
                continue
            pvals = pdf.get_column(pk)
            pset = pvals.unique()
            for child, cdf in tables.items():
                if child == parent:
                    continue
                for fk in cdf.columns:
                    if fk in keys[child][:1]:
                        continue
                    s = cdf.get_column(fk)
                    if s.dtype != pvals.dtype and not (s.dtype.is_integer()
                                                       and pvals.dtype.is_integer()):
                        continue
                    rule = _name_rule(parent, pk, fk)
                    if require_name_match and rule is None:
                        continue
                    nn = s.drop_nulls()
                    if nn.len() == 0:
                        continue
                    inc = float(cast(float, nn.is_in(pset.cast(nn.dtype).implode()).mean()))
                    if inc < min_inclusion:
                        continue
                    pcov = float(cast(float, pset.is_in(nn.unique().cast(pset.dtype).implode()).mean()))
                    ccov = nn.len() / max(s.len(), 1)
                    score = inc + (0.5 if rule else 0.0) + 0.1 * pcov
                    ev = [f"{inc:.2%} of {child}.{fk} values found in {parent}.{pk}",
                          f"{pcov:.0%} of {parent} keys referenced",
                          f"{ccov:.0%} of {child} rows have a non-null {fk}"]
                    if rule:
                        ev.append(f"name rule: {rule}")
                    out.append(RelationshipSuggestion(
                        Relationship(parent=parent, parent_key=pk, child=child, child_fk=fk),
                        inc, rule, ccov, pcov, score, ev))
    out.sort(key=lambda s: (-s.score, s.relationship.key))
    return out


__all__ = ["COUNT_PREFIX", "PARENT_PREFIX", "CrossTableConstraint", "RelationalSchema",
           "Relationship", "RelationshipSuggestion", "count_column", "infer_relationships",
           "parent_column"]
