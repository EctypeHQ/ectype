"""Fit a relational fingerprint: one single-table fingerprint per table plus a relational section.

Design (M30)
------------
For every relationship ``parent -> child`` (``child.fk`` references ``parent.pk``):

1. **Child counts conditioned on the parent.** The number of children of each parent row is
   added to the parent frame as the helper column ``__n_<child>`` (a discrete feature) before
   the parent is fitted, so the parent's joint model (copula) carries the dependence between
   parent attributes and how many children a parent has. Generation reads the counts back from
   the generated parent rows.
2. **Child attributes conditioned on parent features.** The ``k`` parent columns most associated
   with the child's columns (bias-corrected plug-in mutual information on rank-binned values,
   ``k = 3`` by default) are joined onto the child rows as ``__parent_<col>`` helper columns and
   the child is fitted *with* them. At generation time the helper latents are fixed to the
   encoded values of the generated parent and the remaining child latents are drawn from the
   Gaussian conditional (see :mod:`ectype.relational.generate`).

Keys: each table's primary key is an identifier (regenerated fresh), each foreign key is
excluded from the per-table model (it is assigned from the synthetic parents, so referential
integrity is 100% by construction).

Fit order is topological (parents first) so the child's ``__parent_*`` helper columns can reuse
the parent's logical types; child counts are taken from the source data, i.e. parents are always
fitted *after* their children have been counted.

Stored relational targets (policy-safe: quantiles at the policy's quantile levels and coarsened
to its significant digits, statistics only for groups with at least ``min_category_support``
parents) are the child-count quantiles and parent-child associations (Spearman for numeric parent
attributes, correlation ratio ``eta`` for categorical ones) between parent attributes and child
aggregates (child count; mean of each numeric child column per parent).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from ectype.errors import ProfilingError
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.disclosure import (
    coarsen,
    coarsen_array,
    quantile_levels,
    resolve_policy,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, ReservedSection
from ectype.io import read_table
from ectype.io.values import column_to_values
from ectype.relational.schema import (
    CrossTableConstraint,
    RelationalSchema,
    Relationship,
    count_column,
    parent_column,
)
from ectype.rng import stream
from ectype.types import LogicalType, Role

RELATIONAL_FORMAT_VERSION = "1.0"
NUMERIC_TYPES = (LogicalType.CONTINUOUS, LogicalType.DISCRETE, LogicalType.DATETIME)
CATEGORY_TYPES = (LogicalType.CATEGORICAL, LogicalType.BOOLEAN)
MODELED = NUMERIC_TYPES + CATEGORY_TYPES
_PARENT_REF = re.compile(r"(?<![`\w.])parent\.([A-Za-z_]\w*)")
_MI_BINS = 10
#: Minimum correlation ratio for count stratification by a categorical parent column.
STRATA_MIN_ETA = 0.1
OTHER = "__other__"


def strata_labels(s: pl.Series) -> np.ndarray:
    return s.cast(pl.String).fill_null("<null>").to_numpy().astype(str)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConditioningColumn(_Model):
    parent_column: str
    helper_column: str
    mutual_information: float


class AssociationTarget(_Model):
    """``metric(parent_column, aggregate)`` over parents; aggregate is ``"count"`` or
    ``"mean:<child column>"``."""

    parent_column: str
    aggregate: str
    metric: str                      # "spearman" | "eta"
    value: float
    n_parents: int


class CountStrata(_Model):
    """Per-category child-count quantiles for the categorical parent column most associated
    with the count (``eta``). Categories with fewer than ``min_category_support`` parents are
    pooled into ``"__other__"`` (also used for unseen labels)."""

    column: str
    eta: float
    labels: list[str]
    levels: list[list[float]]
    quantiles: list[list[float]]


class RelationshipFit(_Model):
    relationship: Relationship
    count_column: str
    conditioning: list[ConditioningColumn] = Field(default_factory=list)
    count_strata: CountStrata | None = None
    n_parents: int
    n_children: int
    count_levels: list[float]
    count_quantiles: list[float]
    count_mean: float
    zero_fraction: float
    associations: list[AssociationTarget] = Field(default_factory=list)


class TableInfo(_Model):
    columns: list[str]                       # source column order (output order)
    primary_key: str
    foreign_keys: dict[str, str] = Field(default_factory=dict)   # fk column -> parent table
    count_columns: list[str] = Field(default_factory=list)
    parent_columns: list[str] = Field(default_factory=list)
    source_records: int
    content_hash: str


class RelationalSection(_Model):
    format: str = "dfpr"
    version: str = RELATIONAL_FORMAT_VERSION
    schema_: RelationalSchema = Field(alias="schema")
    tables: dict[str, TableInfo]
    relationships: list[RelationshipFit]
    cross_constraints: list[CrossTableConstraint] = Field(default_factory=list)
    disclosure_policy: DisclosurePolicySpec
    seed: int
    notes: list[str] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    def fit_for(self, child: str) -> RelationshipFit | None:
        for f in self.relationships:
            if f.relationship.child == child:
                return f
        return None


@dataclass
class RelationalFingerprint:
    """Per-table fingerprints plus the relational section (``relational.json``)."""

    section: RelationalSection
    fingerprints: dict[str, Fingerprint] = field(default_factory=dict)

    @property
    def schema(self) -> RelationalSchema:
        return self.section.schema_

    def save(self, path: str | Path) -> Path:
        from ectype.relational.container import write_relational

        return write_relational(self, path)

    @classmethod
    def load(cls, path: str | Path) -> RelationalFingerprint:
        from ectype.relational.container import read_relational

        return read_relational(path)

    def __repr__(self) -> str:
        rels = ", ".join(f.relationship.key for f in self.section.relationships)
        return (f"RelationalFingerprint(tables={list(self.fingerprints)}, "
                f"relationships=[{rels}], policy={self.section.disclosure_policy.profile!r})")


# ---------------------------------------------------------------------------------------------
# Shared statistics (used by fit and validate)
# ---------------------------------------------------------------------------------------------


def rewrite_parent_refs(expression: str) -> str:
    """``parent.x`` -> ```parent.x``` so the grammar sees one column of the joined frame."""
    return _PARENT_REF.sub(lambda m: f"`parent.{m.group(1)}`", expression)


def child_counts(parent_keys: pl.Series, child_fk: pl.Series) -> np.ndarray:
    """Number of children per parent row (in parent row order)."""
    vc = child_fk.drop_nulls().value_counts(name="__n__")
    vc.columns = ["__key", "__n"]
    keys = pl.DataFrame({"__key": parent_keys.cast(vc.schema["__key"], strict=False)})
    joined = keys.join(vc, on="__key", how="left", maintain_order="left")
    return joined.get_column("__n").fill_null(0).to_numpy().astype(np.int64)


def child_means(parent_keys: pl.Series, child: pl.DataFrame, fk: str,
                columns: dict[str, ColumnSchema]) -> dict[str, np.ndarray]:
    """Mean of each numeric child column per parent (NaN for parents without children)."""
    out: dict[str, np.ndarray] = {}
    if not columns or child.height == 0:
        return {c: np.full(parent_keys.len(), np.nan) for c in columns}
    vals = {c: column_to_values(child.get_column(c), s) for c, s in columns.items()}
    frame = pl.DataFrame({"__key": child.get_column(fk), **{f"__v{i}": v for i, v in
                                                           enumerate(vals.values())}})
    frame = frame.with_columns(pl.col(f"__v{i}").fill_nan(None) for i in range(len(vals)))
    # (the sum over the count of filled cells, not polars' grouped mean: that takes one of
    # several summation orders from call to call, at any thread count, and two parents whose
    # means are equal on paper then differ in the last bit, which moves a rank)
    agg = frame.group_by("__key").agg(pl.col(f"__v{i}").sum() / pl.col(f"__v{i}").count()
                                      for i in range(len(vals)))
    keys = pl.DataFrame({"__key": parent_keys.cast(agg.schema["__key"], strict=False)})
    joined = keys.join(agg, on="__key", how="left", maintain_order="left")
    for i, c in enumerate(vals):
        out[c] = joined.get_column(f"__v{i}").cast(pl.Float64).fill_null(np.nan).to_numpy()
    return out


def _rank(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(x)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    rx, ry = _rank(x[ok]), _rank(y[ok])
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def correlation_ratio(labels: np.ndarray, y: np.ndarray, min_support: int) -> float:
    """``eta`` of ``y`` by group; groups smaller than ``min_support`` are pooled together."""
    ok = np.isfinite(y)
    lab, y = np.asarray(labels, dtype=str)[ok], y[ok]
    if y.size < 3 or y.std() == 0:
        return 0.0
    uniq, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
    small = cnt[inv] < max(1, min_support)
    inv = np.where(small, -1, inv)
    groups = np.unique(inv)
    mu = y.mean()
    between = sum(((inv == g).sum()) * (y[inv == g].mean() - mu) ** 2 for g in groups)
    total = float(((y - mu) ** 2).sum())
    return float(np.sqrt(max(between, 0.0) / total)) if total > 0 else 0.0


def association(parent: pl.Series, schema: ColumnSchema, y: np.ndarray,
                policy: DisclosurePolicySpec) -> tuple[str, float]:
    if schema.logical_type in CATEGORY_TYPES:
        labels = parent.cast(pl.String).fill_null("<null>").to_numpy()
        return "eta", correlation_ratio(labels, y, policy.min_category_support)
    return "spearman", spearman(column_to_values(parent, schema), y)


def count_quantiles(counts: np.ndarray, levels: np.ndarray) -> np.ndarray:
    if counts.size == 0:
        return np.zeros_like(levels)
    return np.quantile(counts.astype(float), levels)


def _codes(s: pl.Series, schema: ColumnSchema) -> np.ndarray:
    if schema.logical_type in NUMERIC_TYPES:
        v = column_to_values(s, schema)
        out = np.full(v.shape[0], -1, dtype=np.int64)
        ok = np.isfinite(v)
        if ok.any():
            r = _rank(v[ok]) / ok.sum()
            out[ok] = np.minimum((r * _MI_BINS).astype(np.int64), _MI_BINS - 1)
        return out
    _, inv = np.unique(s.cast(pl.String).fill_null("<null>").to_numpy().astype(str),
                       return_inverse=True)
    return inv.astype(np.int64)


def mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    """Plug-in MI (nats) with the Miller-Madow bias correction."""
    n = x.size
    if n == 0:
        return 0.0
    _, xi = np.unique(x, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    kx, ky = int(np.max(xi)) + 1, int(np.max(yi)) + 1
    joint = np.zeros((kx, ky))
    np.add.at(joint, (xi, yi), 1.0)
    p = joint / n
    px, py = p.sum(axis=1, keepdims=True), p.sum(axis=0, keepdims=True)
    nz = p > 0
    mi = float(np.sum(p[nz] * np.log(p[nz] / (px @ py)[nz])))
    return mi - (kx - 1) * (ky - 1) / (2.0 * n)


# ---------------------------------------------------------------------------------------------
# Profiler
# ---------------------------------------------------------------------------------------------


def _merge_overrides(*parts: Mapping[str, Mapping[str, Any]] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for p in parts:
        for k, v in (p or {}).items():
            out.setdefault(k, {}).update(dict(v))
    return out


class RelationalProfiler:
    """Fit a :class:`RelationalFingerprint` from a dict of tables.

    Parameters
    ----------
    schema: the :class:`RelationalSchema` (or a dict accepted by it).
    policy: disclosure policy for every table and for the relational targets.
    seed: fit seed; per-table seeds are derived streams.
    per_table_kwargs: extra :class:`~ectype.profiler.Profiler` arguments per table
        (``overrides`` are merged with the relational key overrides). A table without a
        parent gets the profiler's default joint model; a child table gets
        ``joint="gaussian_copula"`` unless named otherwise here, because its rows are drawn
        from the Gaussian conditional given the parent's values.
    k_parent_features: number of parent columns joined onto child rows (default 3).
    cross_constraints: :class:`CrossTableConstraint` objects or dicts
        (``{"child": ..., "expression": "order_day >= parent.signup_day"}``).
    stratify_counts: store per-category child-count quantiles for the categorical parent
        column most associated with the count (``eta >= 0.1``); generation then quantile-maps
        the copula's counts within each category (see ``generate``). A Gaussian copula alone
        attenuates category -> count relations.
    """

    def __init__(self, schema: RelationalSchema | Mapping[str, Any],
                 policy: str | DisclosurePolicySpec | None = "standard", *, seed: int = 0,
                 per_table_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
                 k_parent_features: int = 3,
                 cross_constraints: Iterable[CrossTableConstraint | Mapping[str, Any]]
                 | None = None, stratify_counts: bool = True) -> None:
        self.schema = schema if isinstance(schema, RelationalSchema) \
            else RelationalSchema.model_validate(dict(schema))
        self.policy = resolve_policy(policy)
        self.seed = int(seed)
        self.per_table_kwargs = {k: dict(v) for k, v in (per_table_kwargs or {}).items()}
        unknown = sorted(set(self.per_table_kwargs) - set(self.schema.tables))
        if unknown:
            raise ProfilingError(f"per_table_kwargs for unknown tables {unknown}")
        if k_parent_features < 0:
            raise ValueError("k_parent_features must be >= 0")
        self.k = int(k_parent_features)
        self.stratify_counts = bool(stratify_counts)
        self.cross_constraints: list[CrossTableConstraint] = []
        for i, c in enumerate(cross_constraints or []):
            if isinstance(c, CrossTableConstraint):
                self.cross_constraints.append(c)
            else:
                d = dict(c)
                d.setdefault("id", f"cross_{i + 1}")
                self.cross_constraints.append(CrossTableConstraint.model_validate(d))
        for t in self.schema.tables:
            if len(self.schema.parents_of(t)) > 1:
                raise ProfilingError(f"table {t!r} has several parents; the relational "
                                     f"generator supports one parent per table")
        for c in self.cross_constraints:
            if not self.schema.parents_of(c.child):
                raise ProfilingError(f"cross-table constraint {c.id!r}: table {c.child!r} has "
                                     f"no parent")

    # -----------------------------------------------------------------------------------------
    def _table_seed(self, name: str) -> int:
        return int(stream(self.seed, "relational", "fit", name).integers(0, 2**31 - 1))

    def _rank_parent_columns(self, rel: Relationship, parent_df: pl.DataFrame,
                             parent_fp: Fingerprint, child_df: pl.DataFrame,
                             child_cols: list[ColumnSchema]) -> list[ConditioningColumn]:
        if self.k == 0 or not child_cols or child_df.height == 0:
            return []
        pschema = {c.name: c for c in parent_fp.manifest.columns}
        cand = [pschema[c] for c in parent_df.columns
                if c in pschema and pschema[c].role == Role.FEATURE
                and pschema[c].logical_type in MODELED and not c.startswith("__")]
        if not cand:
            return []
        joined = child_df.select(rel.child_fk).join(
            parent_df.select([rel.parent_key] + [c.name for c in cand]),
            left_on=rel.child_fk, right_on=rel.parent_key, how="left", maintain_order="left")
        ycodes = {c.name: _codes(child_df.get_column(c.name), c) for c in child_cols}
        scored = []
        for pc in cand:
            x = _codes(joined.get_column(pc.name), pc)
            mi = max(mutual_information(x, y) for y in ycodes.values())
            scored.append((mi, pc.name))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [ConditioningColumn(parent_column=n, helper_column=parent_column(n),
                                   mutual_information=coarsen(float(mi), self.policy))
                for mi, n in scored[: self.k] if mi > 0]

    def _fit_table(self, name: str, df: pl.DataFrame, overrides: dict[str, dict[str, Any]],
                   *, child: bool = False) -> Fingerprint:
        from ectype.profiler import Profiler

        kw = dict(self.per_table_kwargs.get(name, {}))
        kw["overrides"] = _merge_overrides(overrides, kw.get("overrides"))
        kw.setdefault("name", name)
        if child:
            # A child's rows are drawn conditionally on the generated parent's values, in
            # closed form from a Gaussian copula (relational.generate). Another joint model
            # would only be used through its moment-matched Gaussian approximation, so a
            # child keeps the Gaussian copula unless per_table_kwargs names another.
            kw.setdefault("joint", "gaussian_copula")
        return Profiler(self.policy, seed=self._table_seed(name), **kw).fit(df)

    def fit(self, tables: Mapping[str, Any]) -> RelationalFingerprint:
        schema = self.schema
        frames = {name: read_table(tables[name]) for name in schema.tables if name in tables}
        schema.check_tables(frames)
        policy = self.policy
        for name, df in frames.items():
            bad = [c for c in df.columns if c.startswith(("__n_", "__parent_"))]
            if bad:
                raise ProfilingError(f"table {name!r} uses reserved helper column names {bad}")

        # 1. child counts from the source data, added to every parent before it is fitted
        augmented = {n: df for n, df in frames.items()}
        counts: dict[str, np.ndarray] = {}
        for rel in schema.relationships:
            pk = frames[rel.parent].get_column(rel.parent_key)
            n = child_counts(pk, frames[rel.child].get_column(rel.child_fk))
            counts[rel.child] = n
            augmented[rel.parent] = augmented[rel.parent].with_columns(
                pl.Series(count_column(rel.child), n, dtype=pl.Int64))

        fps: dict[str, Fingerprint] = {}
        infos: dict[str, TableInfo] = {}
        fits: list[RelationshipFit] = []
        notes: list[str] = []
        for name in schema.topological_order():
            src = frames[name]
            df = augmented[name]
            pk_name = schema.tables[name]
            overrides: dict[str, dict[str, Any]] = {pk_name: {"role": Role.IDENTIFIER.value}}
            fks: dict[str, str] = {}
            for rel in schema.parents_of(name):
                overrides[rel.child_fk] = {"role": Role.EXCLUDED.value}
                fks[rel.child_fk] = rel.parent
            count_cols = [count_column(r.child) for r in schema.children_of(name)]
            for cc in count_cols:
                overrides[cc] = {"logical_type": LogicalType.DISCRETE.value,
                                "role": Role.FEATURE.value}
            helper_parent: list[str] = []
            rel_fit: RelationshipFit | None = None
            parents = schema.parents_of(name)
            if parents:
                rel = parents[0]
                pfp = fps[rel.parent]
                pdf = augmented[rel.parent]
                own = self._fit_table_probe(name, src, overrides)
                child_feats = [c for c in own if c.role == Role.FEATURE
                               and c.logical_type in MODELED]
                cond = self._rank_parent_columns(rel, frames[rel.parent], pfp, src, child_feats)
                if cond:
                    joined = src.select(rel.child_fk).join(
                        pdf.select([rel.parent_key] + [c.parent_column for c in cond]),
                        left_on=rel.child_fk, right_on=rel.parent_key, how="left",
                        maintain_order="left")
                    pschema = {c.name: c for c in pfp.manifest.columns}
                    df = df.with_columns(joined.get_column(c.parent_column)
                                         .alias(c.helper_column) for c in cond)
                    for c in cond:
                        overrides[c.helper_column] = {
                            "logical_type": pschema[c.parent_column].logical_type.value,
                            "role": Role.FEATURE.value}
                    helper_parent = [c.helper_column for c in cond]
                rel_fit = self._relationship_fit(rel, frames, counts[name], cond, pfp, own)
                fits.append(rel_fit)
            fp = self._fit_table(name, df, overrides, child=bool(parents))
            fp.manifest.relational = ReservedSection(
                enabled=True, table=name, primary_key=pk_name, foreign_keys=fks,
                count_columns=count_cols, parent_columns=helper_parent)
            fps[name] = fp
            infos[name] = TableInfo(columns=list(src.columns), primary_key=pk_name,
                                    foreign_keys=fks,
                                    count_columns=count_cols, parent_columns=helper_parent,
                                    source_records=src.height, content_hash=fp.content_hash())

        for xc in self.cross_constraints:
            notes.extend(self._check_cross(xc, frames, fps))
        section = RelationalSection(
            schema=schema, tables={n: infos[n] for n in schema.tables}, relationships=fits,
            cross_constraints=list(self.cross_constraints), disclosure_policy=policy,
            seed=self.seed, notes=notes)
        return RelationalFingerprint(section=section,
                                     fingerprints={n: fps[n] for n in schema.tables})

    def _fit_table_probe(self, name: str, df: pl.DataFrame,
                         overrides: dict[str, dict[str, Any]]) -> list[ColumnSchema]:
        """Structural profile of the source child table (to know its modelled columns)."""
        from ectype.profiling.structural import profile_structure

        kw = self.per_table_kwargs.get(name, {})
        ov = {k: v for k, v in _merge_overrides(overrides, kw.get("overrides")).items()
              if k in df.columns}
        return profile_structure(df, policy=self.policy, overrides=ov or None)

    def _relationship_fit(self, rel: Relationship, frames: dict[str, pl.DataFrame],
                          n: np.ndarray, cond: list[ConditioningColumn], pfp: Fingerprint,
                          child_cols: list[ColumnSchema]) -> RelationshipFit:
        policy = self.policy
        parent_df = frames[rel.parent]
        levels = quantile_levels(n.size, policy)
        if levels.size > 21:
            levels = np.linspace(levels[0], levels[-1], 21)
        q = coarsen_array(count_quantiles(n, levels), policy)
        pschema = {c.name: c for c in pfp.manifest.columns}
        numeric_child = {c.name: c for c in child_cols if c.role == Role.FEATURE
                         and c.logical_type in NUMERIC_TYPES}
        means = child_means(parent_df.get_column(rel.parent_key), frames[rel.child],
                            rel.child_fk, numeric_child)
        assoc: list[AssociationTarget] = []
        if n.size >= 2 * policy.min_category_support:
            feats = [c for c in parent_df.columns if c in pschema
                     and pschema[c].role == Role.FEATURE and pschema[c].logical_type in MODELED]
            cond_names = {c.parent_column for c in cond}
            for pc in feats:
                aggs: dict[str, np.ndarray] = {"count": n.astype(float)}
                if pc in cond_names:
                    aggs.update({f"mean:{k}": v for k, v in means.items()})
                for agg, y in aggs.items():
                    ok = np.isfinite(y)
                    if ok.sum() < 2 * policy.min_category_support:
                        continue
                    metric, val = association(parent_df.get_column(pc), pschema[pc], y, policy)
                    if not np.isfinite(val):
                        continue
                    assoc.append(AssociationTarget(parent_column=pc, aggregate=agg,
                                                   metric=metric, value=coarsen(val, policy),
                                                   n_parents=int(ok.sum())))
        strata = self._count_strata(parent_df, pschema, n) if self.stratify_counts else None
        return RelationshipFit(
            relationship=rel, count_column=count_column(rel.child), conditioning=cond,
            count_strata=strata,
            n_parents=int(n.size), n_children=int(n.sum()),
            count_levels=[float(x) for x in levels], count_quantiles=[float(x) for x in q],
            count_mean=coarsen(float(n.mean()) if n.size else 0.0, policy),
            zero_fraction=coarsen(float((n == 0).mean()) if n.size else 0.0, policy),
            associations=assoc)

    def _count_strata(self, parent_df: pl.DataFrame, pschema: dict[str, ColumnSchema],
                      n: np.ndarray) -> CountStrata | None:
        policy = self.policy
        support = max(1, policy.min_category_support)
        best: tuple[float, str] | None = None
        y = n.astype(float)
        for c in parent_df.columns:
            sc = pschema.get(c)
            if sc is None or sc.role != Role.FEATURE or sc.logical_type not in CATEGORY_TYPES:
                continue
            lab = parent_df.get_column(c).cast(pl.String).fill_null("<null>").to_numpy()
            eta = correlation_ratio(lab, y, support)
            if eta >= STRATA_MIN_ETA and (best is None or eta > best[0]):
                best = (eta, c)
        if best is None:
            return None
        eta, col = best
        lab = strata_labels(parent_df.get_column(col))
        uniq, cnt = np.unique(lab, return_counts=True)
        keep = [str(u) for u, k in zip(uniq, cnt, strict=True) if k >= support and u != OTHER]
        grouped = np.where(np.isin(lab, keep), lab, OTHER)
        labels, levels, quants = [], [], []
        for g in [*keep, OTHER]:
            v = n[grouped == g]
            if v.size < support:
                v = n           # the pool is too small: fall back to the marginal counts
            lv = quantile_levels(v.size, policy)
            labels.append(g)
            levels.append([float(x) for x in lv])
            quants.append([float(x) for x in coarsen_array(np.quantile(v.astype(float), lv),
                                                           policy)])
        if len(keep) < 2:
            return None
        return CountStrata(column=col, eta=coarsen(eta, policy), labels=labels, levels=levels,
                           quantiles=quants)

    def _check_cross(self, c: CrossTableConstraint, frames: dict[str, pl.DataFrame],
                     fps: dict[str, Fingerprint]) -> list[str]:
        from ectype.fingerprint import expressions

        rel = self.schema.parents_of(c.child)[0]
        cols = {s.name: s for s in fps[c.child].manifest.columns}
        for s in fps[rel.parent].manifest.columns:
            cols[f"parent.{s.name}"] = s.model_copy(update={"name": f"parent.{s.name}"})
        expressions.check(rewrite_parent_refs(c.expression), cols)
        joined = join_parent(frames[c.child], frames[rel.parent], rel)
        mask = cross_violations(joined, [c])[c.id]
        if mask.any():
            return [f"cross-table constraint {c.id!r} is violated by {mask.mean():.2%} of the "
                    f"source {c.child} rows"]
        return []


def join_parent(child: pl.DataFrame, parent: pl.DataFrame, rel: Relationship) -> pl.DataFrame:
    """Child rows with every parent column attached as ``parent.<col>``."""
    p = parent.rename({c: f"parent.{c}" for c in parent.columns})
    key = f"parent.{rel.parent_key}"
    fk = child.get_column(rel.child_fk)
    if p.schema[key] != fk.dtype:
        p = p.with_columns(pl.col(key).cast(fk.dtype, strict=False))
    return child.join(p, left_on=rel.child_fk, right_on=key, how="left",
                      maintain_order="left").with_columns(fk.alias(key))


def cross_violations(joined: pl.DataFrame, constraints: list[CrossTableConstraint]
                     ) -> dict[str, np.ndarray]:
    """``True`` where a joined row violates the constraint (``null`` counts as satisfied)."""
    from ectype.fingerprint import expressions

    out = {}
    for c in constraints:
        if joined.height == 0:
            out[c.id] = np.zeros(0, dtype=bool)
            continue
        res = expressions.evaluate(rewrite_parent_refs(c.expression), joined)
        out[c.id] = (res.cast(pl.Boolean) == False).fill_null(False).to_numpy().astype(bool)  # noqa: E712
    return out


__all__ = ["AssociationTarget", "ConditioningColumn", "CountStrata", "RELATIONAL_FORMAT_VERSION",
           "RelationalFingerprint", "RelationalProfiler", "RelationalSection",
           "RelationshipFit", "TableInfo", "association", "child_counts", "child_means",
           "count_quantiles", "cross_violations", "join_parent", "mutual_information",
           "rewrite_parent_refs"]
