"""Validate synthetic related tables against a :class:`RelationalFingerprint`.

Sections:

* **Referential integrity** per relationship: share of non-null foreign keys that resolve to a
  parent primary key (must be 100%), plus null foreign keys and duplicate primary keys.
* **Child-count distribution** per relationship: 1-Wasserstein distance between the synthetic
  per-parent child counts and the stored (policy-coarsened) count quantiles, computed on the
  stored quantile levels and reported relative to ``max(stored mean, 1)``.
* **Parent-child associations**: Spearman (numeric parent attribute) or correlation ratio
  ``eta`` (categorical parent attribute) between parent attributes and child aggregates (count,
  mean of a numeric child column per parent), compared to the stored values by absolute
  difference.
* **Cross-table constraints**: violations on the child rows joined with their parents.
* **Per-table reports**: :func:`ectype.validate` for every table, after re-deriving
  the helper columns (``__n_*`` from the synthetic children, ``__parent_*`` by joining the
  synthetic parent) and dropping foreign keys, which the per-table models exclude.

``passed`` requires every relational check to pass and every per-table report to pass;
``relational_passed`` covers the relational sections only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ectype.fingerprint.disclosure import resolve_policy
from ectype.io import read_table
from ectype.relational.fit import (
    NUMERIC_TYPES,
    RelationalFingerprint,
    association,
    child_counts,
    child_means,
    count_quantiles,
    cross_violations,
    join_parent,
)
from ectype.types import Role


@dataclass
class IntegrityResult:
    relationship: str
    n_child_rows: int
    n_null_fk: int
    n_orphans: int
    duplicate_parent_keys: int
    passed: bool

    @property
    def integrity(self) -> float:
        nn = self.n_child_rows - self.n_null_fk
        return 1.0 if nn == 0 else (nn - self.n_orphans) / nn

    def to_dict(self) -> dict[str, Any]:
        return {"relationship": self.relationship, "n_child_rows": self.n_child_rows,
                "n_null_fk": self.n_null_fk, "n_orphans": self.n_orphans,
                "duplicate_parent_keys": self.duplicate_parent_keys,
                "integrity": self.integrity, "passed": self.passed}


@dataclass
class CountResult:
    relationship: str
    wasserstein: float
    relative: float
    tolerance: float
    stored_mean: float
    synthetic_mean: float
    stored_zero_fraction: float
    synthetic_zero_fraction: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class AssociationResult:
    relationship: str
    parent_column: str
    aggregate: str
    metric: str
    stored: float
    synthetic: float
    tolerance: float
    passed: bool

    @property
    def error(self) -> float:
        return abs(self.synthetic - self.stored) if np.isfinite(self.synthetic) else float("inf")

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "error": self.error}


@dataclass
class CrossConstraintResult:
    id: str
    child: str
    expression: str
    violations: int
    n_rows: int
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class RelationalReport:
    integrity: list[IntegrityResult] = field(default_factory=list)
    counts: list[CountResult] = field(default_factory=list)
    associations: list[AssociationResult] = field(default_factory=list)
    cross_constraints: list[CrossConstraintResult] = field(default_factory=list)
    tables: dict[str, Any] = field(default_factory=dict)     # name -> ValidationReport
    notes: list[str] = field(default_factory=list)

    @property
    def referential_integrity(self) -> float:
        return min((r.integrity for r in self.integrity), default=1.0)

    @property
    def relational_passed(self) -> bool:
        return (all(r.passed for r in self.integrity) and all(r.passed for r in self.counts)
                and all(r.passed for r in self.associations)
                and all(r.passed for r in self.cross_constraints))

    @property
    def tables_passed(self) -> bool:
        return all(r.passed for r in self.tables.values())

    @property
    def passed(self) -> bool:
        return self.relational_passed and self.tables_passed

    def summary(self) -> str:
        lines = [f"Relational validation {'PASSED' if self.passed else 'FAILED'}  "
                 f"(relational {'ok' if self.relational_passed else 'FAILED'}, tables "
                 f"{'ok' if self.tables_passed else 'FAILED'})",
                 f"Referential integrity: {self.referential_integrity:.2%}"]
        for r in self.integrity:
            lines.append(f"  [{'ok' if r.passed else 'FAIL'}] {r.relationship}: "
                         f"{r.integrity:.2%} ({r.n_orphans} orphans, {r.n_null_fk} null FKs)")
        lines.append("Child-count distribution (W1 / max(mean, 1)):")
        for c in self.counts:
            lines.append(f"  [{'ok' if c.passed else 'FAIL'}] {c.relationship}: "
                         f"{c.relative:.3f} (tol {c.tolerance}); mean {c.synthetic_mean:.3g} "
                         f"vs {c.stored_mean:.3g}")
        n_ok = sum(a.passed for a in self.associations)
        lines.append(f"Parent-child associations: {n_ok}/{len(self.associations)} within "
                     f"tolerance")
        for a in sorted(self.associations, key=lambda a: (a.passed, -a.error))[:8]:
            lines.append(f"  [{'ok' if a.passed else 'FAIL'}] {a.relationship} "
                         f"{a.metric}({a.parent_column}, {a.aggregate}): "
                         f"{a.synthetic:.3f} vs {a.stored:.3f}")
        for x in self.cross_constraints:
            lines.append(f"  [{'ok' if x.passed else 'FAIL'}] cross {x.id} ({x.child}): "
                         f"{x.violations} violations")
        for name, rep in self.tables.items():
            lines.append(f"Table {name}: {'PASSED' if rep.passed else 'FAILED'}")
        lines.extend(f"Note: {n}" for n in self.notes)
        return "\n".join(lines)

    def to_dict(self, verbose: bool = False) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "relational_passed": self.relational_passed,
            "tables_passed": self.tables_passed,
            "referential_integrity": self.referential_integrity,
            "integrity": [r.to_dict() for r in self.integrity],
            "child_counts": [r.to_dict() for r in self.counts],
            "associations": [r.to_dict() for r in self.associations],
            "cross_constraints": [r.to_dict() for r in self.cross_constraints],
            "tables": {n: r.to_dict(verbose=verbose) if hasattr(r, "to_dict") else r
                       for n, r in self.tables.items()},
            "notes": list(self.notes),
        }


def with_helpers(rfp: RelationalFingerprint, tables: dict[str, pl.DataFrame], name: str
                 ) -> pl.DataFrame:
    """``tables[name]`` in the per-table fingerprint's layout: helper columns re-derived from
    the related tables, foreign keys dropped, columns in manifest order."""
    from ectype.validation.validator import expected_columns

    schema = rfp.schema
    df = tables[name]
    pk = schema.tables[name]
    for rel in schema.children_of(name):
        fit = rfp.section.fit_for(rel.child)
        assert fit is not None, f"no relationship fit for child table {rel.child!r}"
        n = child_counts(df.get_column(pk), tables[rel.child].get_column(rel.child_fk))
        df = df.with_columns(pl.Series(fit.count_column, n, dtype=pl.Int64))
    for rel in schema.parents_of(name):
        fit = rfp.section.fit_for(name)
        if fit and fit.conditioning:
            joined = join_parent(df.select(rel.child_fk),
                                 tables[rel.parent].select([rel.parent_key] +
                                                           [c.parent_column
                                                            for c in fit.conditioning]), rel)
            df = df.with_columns(joined.get_column(f"parent.{c.parent_column}")
                                 .alias(c.helper_column) for c in fit.conditioning)
    fp = rfp.fingerprints[name]
    want = expected_columns(fp)
    return df.select([c for c in want if c in df.columns])


def validate_relational(rfp: RelationalFingerprint, synthetic_tables: dict[str, Any], *,
                        seed: int = 0, association_tolerance: float = 0.1,
                        count_tolerance: float = 0.15, per_table: bool = True
                        ) -> RelationalReport:
    """Validate ``synthetic_tables`` (name -> table) against ``rfp`` (see module doc)."""
    from ectype.validation.validator import validate

    schema = rfp.schema
    tables = {n: read_table(synthetic_tables[n]) for n in schema.tables
              if n in synthetic_tables}
    report = RelationalReport()
    missing = sorted(set(schema.tables) - set(tables))
    if missing:
        raise ValueError(f"synthetic tables missing: {missing}")
    policy = resolve_policy(rfp.section.disclosure_policy)

    for fit in rfp.section.relationships:
        rel = fit.relationship
        parent, child = tables[rel.parent], tables[rel.child]
        pk = parent.get_column(rel.parent_key)
        fk = child.get_column(rel.child_fk)
        nn = fk.drop_nulls()
        orphans = int((~nn.is_in(pk.cast(nn.dtype, strict=False).drop_nulls().implode())).sum())
        dup = int(pk.len() - pk.n_unique())
        report.integrity.append(IntegrityResult(rel.key, child.height, fk.null_count(),
                                                orphans, dup, orphans == 0 and dup == 0))

        n = child_counts(pk, fk)
        levels = np.asarray(fit.count_levels)
        q_syn = count_quantiles(n, levels)
        q_ref = np.asarray(fit.count_quantiles)
        w1 = float(np.mean(np.abs(q_syn - q_ref)))
        rel_w1 = w1 / max(fit.count_mean, 1.0)
        report.counts.append(CountResult(
            rel.key, w1, rel_w1, count_tolerance, fit.count_mean,
            float(n.mean()) if n.size else 0.0, fit.zero_fraction,
            float((n == 0).mean()) if n.size else 0.0, rel_w1 <= count_tolerance))

        pschema = {c.name: c for c in rfp.fingerprints[rel.parent].manifest.columns}
        cschema = {c.name: c for c in rfp.fingerprints[rel.child].manifest.columns}
        numeric_child = {c: s for c, s in cschema.items() if s.role == Role.FEATURE
                         and s.logical_type in NUMERIC_TYPES and c in child.columns}
        means = child_means(pk, child, rel.child_fk, numeric_child)
        for t in fit.associations:
            if t.aggregate == "count":
                y = n.astype(float)
            else:
                y = means.get(t.aggregate.split(":", 1)[1], np.full(pk.len(), np.nan))
            if t.parent_column in parent.columns:
                _, val = association(parent.get_column(t.parent_column),
                                     pschema[t.parent_column], y, policy)
            else:
                val = float("nan")
            ok = bool(np.isfinite(val) and abs(val - t.value) <= association_tolerance)
            report.associations.append(AssociationResult(
                rel.key, t.parent_column, t.aggregate, t.metric, t.value, float(val),
                association_tolerance, ok))

    for c in rfp.section.cross_constraints:
        rel = schema.parents_of(c.child)[0]
        joined = join_parent(tables[c.child], tables[rel.parent], rel)
        v = int(cross_violations(joined, [c])[c.id].sum())
        report.cross_constraints.append(CrossConstraintResult(
            c.id, c.child, c.expression, v, joined.height, v == 0))

    if per_table:
        for name in schema.tables:
            report.tables[name] = validate(rfp.fingerprints[name],
                                           with_helpers(rfp, tables, name), seed=seed)
    report.notes.extend(rfp.section.notes)
    return report


__all__ = ["AssociationResult", "CountResult", "CrossConstraintResult", "IntegrityResult",
           "RelationalReport", "validate_relational", "with_helpers"]
