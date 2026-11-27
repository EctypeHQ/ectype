"""Fit pipeline: DataFrame -> Fingerprint.

    structural profile -> pseudonymisation (ADR-0010) -> reference keys become group sizes
    (ADR-0013) -> columns that are a function of another (computed, not modeled; ADR-0011)
    -> totals and their parts (ADR-0014) -> suggested constraints -> structural transforms
    and orderings (working frame, with the shares of the parts of a split in their place) ->
    entity groups (tables of key -> attributes, applied after decoding; ADR-0013) ->
    marginals -> mixed-type encoding -> joint
    model -> calendars (the weekly pattern of date columns, fitted on rows drawn from the
    model; ADR-0012) -> targets (calibration + sealed, on the *source* columns) ->
    diagnostics -> manifest -> Fingerprint.build (commits seal hash)

Structural transforms (``profiling.structure``, ADR-0005) model relationships such as
``end = start + duration`` and ``total = qty * price`` directly: the marginals, encoder and joint
model are fitted on a working frame in which a hidden ``__delta__<target>`` column replaces each
``difference`` target and ``identity`` targets are not modeled at all. Targets and validation
still measure the original columns. An ordering whose gap depends on its base is not modeled as
a difference (ADR-0009): its target keeps its marginal and the ordering is enforced at
generation by a truncated redraw (``manifest.model.orderings``).
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import polars as pl

from ectype._version import __version__
from ectype.errors import ProfilingError
from ectype.fingerprint.container import canonical_json
from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import (
    CalendarSpec,
    ColumnSchema,
    ConstraintSpec,
    DatasetInfo,
    DerivedSpec,
    DisclosureDiagnostics,
    DisclosurePolicySpec,
    Manifest,
    ModelSpec,
    Provenance,
    SuggestedConstraint,
    TargetSet,
    TargetsSection,
)
from ectype.io import read_table
from ectype.io.values import column_to_values
from ectype.models.base import DEFAULT_JOINT
from ectype.rng import stream
from ectype.types import MODELED_ROLES, Enforcement, LogicalType, Role, Severity

#: smallest table a fingerprint can be fitted to (statistics need at least two rows)
MIN_ROWS = 2

#: ``Profiler(effort=...)``: how much fitting time to spend, for users who think in time
#: rather than in model names (ADR-0015). Each level names the joint model that is fitted when
#: ``joint=`` names none, and the options its fit gets; an explicit ``joint=`` always wins,
#: and ``joint_options`` override the level's options.
#:
#: * ``"fast"``: the Gaussian copula, one correlation matrix. The shortest fit and the
#:   smallest fingerprint, and clearly the least faithful of the three.
#: * ``"balanced"`` (default): the chain copula within its work budget
#:   (``models.chain.DEFAULT_WORK_BUDGET``): in full on most tables, with its tree search
#:   limited on very wide or tall ones.
#: * ``"best"``: the chain copula in full, however long a wide table takes.
EFFORTS: dict[str, tuple[str, dict[str, Any]]] = {
    "fast": ("gaussian_copula", {}),
    "balanced": (DEFAULT_JOINT, {}),
    "best": (DEFAULT_JOINT, {"work_budget": None}),
}
DEFAULT_EFFORT = "balanced"

MODELED_TYPES = {LogicalType.CONTINUOUS, LogicalType.DISCRETE, LogicalType.BOOLEAN,
                 LogicalType.CATEGORICAL, LogicalType.DATETIME}


def _dependency_versions() -> dict[str, str]:
    out = {}
    for pkg in ("polars", "numpy", "scipy", "pyarrow", "pydantic"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return out


def _as_constraints(constraints: Iterable[str | Mapping[str, Any] | ConstraintSpec] | None
                    ) -> list[ConstraintSpec]:
    out: list[ConstraintSpec] = []
    for i, c in enumerate(constraints or []):
        if isinstance(c, ConstraintSpec):
            out.append(c)
        elif isinstance(c, str):
            out.append(ConstraintSpec(id=f"user_{i + 1}", expression=c,
                                      severity=Severity.HARD, enforcement=Enforcement.REJECTION))
        else:
            d = dict(c)
            d.setdefault("id", f"user_{i + 1}")
            out.append(ConstraintSpec.model_validate(d))
    return out


def _json_safe(obj: Any) -> Any:
    """Diagnostics must be strict JSON: non-finite floats become strings, numpy -> python."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, float) and not np.isfinite(obj):
        return str(obj)
    return obj


def _coerce_mixed_object_columns(data: Any) -> Any:
    """pandas ``object`` columns holding values of different Python types (``[1, "two", 3.0]``)
    cannot be converted to Arrow; cast those columns to strings (missing values stay missing).
    Anything else is returned unchanged."""
    if type(data).__module__.split(".")[0] != "pandas" or not hasattr(data, "dtypes"):
        return data
    import pandas as pd

    mixed = []
    for name, dt in data.dtypes.items():
        if str(dt) != "object":
            continue
        kinds = {type(v) for v in data[name] if v is not None and not _is_scalar_na(v)}
        if len(kinds) > 1:
            mixed.append(name)
    if not mixed:
        return data
    out = data.copy()
    for name in mixed:
        out[name] = pd.Series([None if v is None or _is_scalar_na(v) else str(v)
                               for v in data[name]], index=data.index, dtype="string")
    return out


def _is_scalar_na(v: Any) -> bool:
    import pandas as pd

    r = pd.isna(v)
    return isinstance(r, (bool, np.bool_)) and bool(r)


def _identifier_spec(df: pl.DataFrame, col: ColumnSchema) -> ModelSpec:
    s = df[col.name].drop_nulls()
    if s.dtype.is_integer() or (s.dtype.is_float() and col.integer_valued):
        return ModelSpec(kind="int_sequence", params={"start": 1})
    sample = s.cast(pl.String).head(1000).to_list()
    lengths = [len(x) for x in sample] or [12]
    if sample and all(len(x) == 36 and x.count("-") == 4 for x in sample[:50]):
        return ModelSpec(kind="uuid4", params={})
    return ModelSpec(kind="string_token", params={
        "length": int(np.median(lengths)),
        "pattern": col.pattern,
    })


def _joint_diagnostics(requested: str, kind: str, model: Any, options: Mapping[str, Any],
                       selection: Mapping[str, Any] | None, *, effort: str = DEFAULT_EFFORT,
                       named: bool = True) -> dict[str, Any]:
    """``diagnostics["joint"]``: which joint model was fitted, why that one, and what was
    limited to keep the fit short (the chain copula's work budget, ``models.chain``)."""
    if not named:
        reason = f'effort="{effort}"' + (", the default" if effort == DEFAULT_EFFORT else "")
    elif requested == "auto":
        base = str((selection or {}).get("baseline", DEFAULT_JOINT))
        reason = (f'joint="auto": no candidate clearly beat {base} (the default) on the '
                  f"calibration targets and the energy distance" if kind == base else
                  f'joint="auto": {kind} was no worse than {base} (the default) on the '
                  f"calibration targets and the energy distance, and clearly better on one")
    else:
        reason = "named by joint="
    out: dict[str, Any] = {"requested": requested if named else None, "effort": effort,
                           "kind": kind, "reason": reason}
    if options:
        out["options"] = dict(options)
    info = getattr(model, "info", None)
    if kind == "chain_copula" and isinstance(info, Mapping):
        k, rows, source, n_limited = (
            int(info.get(name, 0) or 0)
            for name in ("max_predictors", "fit_rows", "source_rows", "limited_columns"))
        budget = float(info.get("work_budget", 0.0) or 0.0)
        d = len(getattr(model, "columns", []))
        limits: dict[str, Any] = {
            "work_budget": budget, "tree_work": float(info.get("tree_work", 0.0) or 0.0),
            "screen_work": float(info.get("screen_work", 0.0) or 0.0),
            "unlimited_work": float(info.get("unlimited_work", 0.0) or 0.0),
            "max_predictors": k, "limited_columns": n_limited, "fit_rows": rows,
            "source_rows": source, "latent_columns": d}
        said = []
        if k and k < d - 1 and budget:
            # (the budget is applied as the fit goes, so the later columns of the chain are
            # the ones limited, and not all to the same number)
            said.append(f"the trees of {n_limited} of the model's {d} columns chose among "
                        f"their best-screened earlier columns (at least {k} each)")
        elif k and k < d - 1:
            said.append(f"each column's trees chose among the {k} best-screened of its up to "
                        f"{d - 1} earlier columns")
        if rows and rows < source:
            said.append(f"{rows} of {source} rows were used")
        limits["limited"] = bool(said)
        if said:
            limits["note"] = (
                ("to keep the fit within its work budget, " if budget else "as asked, ")
                + " and ".join(said)
                + (' (effort="best" fits in full)' if budget else ""))
        out["limits"] = limits
    return out


class Profiler:
    """Learn a fingerprint from a source table.

    Parameters
    ----------
    policy: disclosure policy name or spec (mandatory concept; defaults to "standard").
    sealed_fraction: share of pair-level targets withheld from calibration.
    seed: fit seed (randomized PIT, holdout splits, target partition).
    overrides: per-column structural overrides, e.g. ``{"zip": {"logical_type": "categorical"}}``.
    constraints: user-declared hard constraints (expressions or ConstraintSpec/dicts).
    derived: ``{"revenue": "quantity * unit_price"}`` - columns computed, not modeled.
    joint: the model of how columns move together; ``None`` (default) leaves the choice to
        ``effort``, which fits ``"chain_copula"`` unless told otherwise.
        ``"chain_copula"`` (ADR-0008 and ADR-0015): sequential conditional trees, the closest
        to the source of the built-in models. ``"gaussian_copula"``: one correlation matrix;
        the fastest and smallest, and the only one whose pairwise dependence the calibrator
        and correlation scenarios adjust. ``"forest_copula"``,
        ``"gaussian_mixture_copula"``, ``"vine_copula"``, ``"independent"`` (baseline: no
        dependence). ``"auto"``: every candidate is fitted, a sample of ``min(n, 5000)`` rows
        is decoded from each and scored against the calibration targets (never the sealed
        ones) and by its energy distance to the source; the default model is kept unless
        another is no worse on both and clearly better on one
        (``profiling.multivariate.select_joint_by_targets``; scores in
        ``diagnostics["marginal_selection"]["__joint_selection__"]``). Auto fits five models
        and takes several times as long as the default.
        Which model was fitted and why, and any limit applied to keep the fit short, is in
        ``diagnostics["joint"]``. The chain copula keeps the fit of a wide or tall table
        within a work budget (``models.chain.DEFAULT_WORK_BUDGET``): it counts the work its
        tree search does, and once the columns still to come would exceed the budget their
        trees choose among the best-screened earlier columns only; if even that could not
        fit, fewer rows are used. ``effort="best"`` (or
        ``joint_options={"work_budget": None}``) lifts it.
    effort: ``"fast"``, ``"balanced"`` (default) or ``"best"``: how much fitting time to
        spend, when you would rather not choose a model (``EFFORTS``). ``"fast"`` fits the
        Gaussian copula; ``"balanced"`` the chain copula within its work budget; ``"best"``
        the chain copula in full. An explicit ``joint=`` wins over the level's model; the
        work budget follows the level whenever a chain copula is fitted.
    joint_options: keyword options for the joint model's fit, e.g.
        ``{"work_budget": None}``, ``{"max_predictors": 32}`` or ``{"n_trees": 3}`` for the
        chain copula. They override what ``effort`` sets. With ``joint="auto"`` they go to
        the candidate of the default kind.
    name: dataset name recorded in the manifest.
    temporal: ``"auto"`` (detect series/panel/events) or a dict with ``time_col``,
        ``entity_col`` and ``value_cols``. Adds a temporal section used by
        ``ectype.temporal.pipeline.generate_temporal``.
    structure: structural relationship modeling (``profiling.structure``). ``"auto"``
        (default): confirmed hard orderings (``a <= b``) become ``difference`` transforms and
        confirmed identities (``c == a * b``) ``identity`` transforms, and so do suggested
        orderings and identities that are near-certain (no violations, high confidence, and
        ``|Spearman| >= 0.3`` for an ordering). A difference is only used when the gap does
        not depend on its base so much that the target would be distorted
        (``profiling.structure.gap_dependence``); an ordering that holds but fails that test
        keeps both columns modeled and is enforced by a truncated redraw of one of them. In
        auto mode an ordering that a few rows break (at most 0.5% of them, or up to 2% when
        the out-of-order rows are isolated; ``profiling.tolerance``, ADR-0015) is modeled as
        a *signed* difference, which reproduces about that share of out-of-order rows;
        confirm the ordering to rule them out. The same rule decides whether a computed
        column, a sum or an entity group holds despite a few dirty rows; those are generated
        without the exceptions, and the share found is in the column's notes.
        ``"confirmed"``: confirmed constraints only.
        ``"off"``: none (every column modeled separately, constraints enforced by rejection
        only). Auto mode acts on the profiler's suggestions, so with
        ``suggest_constraints=False`` it behaves like ``"confirmed"``. What was applied and
        why is recorded in ``manifest.diagnostics["structure"]``.
        In ``"auto"`` mode a column that is a pure function of one other column (a weekday
        name, a calendar or fiscal year, a band; ``profiling.functional``, ADR-0011) is not
        modeled either: the function is written to ``manifest.model.derived`` and the column is
        computed from the generated value of its base (``manifest.diagnostics["functions"]``).
        In the other modes only the columns you declare with ``derived=`` are computed. (This
        detection does not use the suggestions: it also runs with ``suggest_constraints=False``.)
        In ``"auto"`` mode a date column (or a column of day numbers) whose rows are clearly
        not spread evenly over the week also gets a *calendar* (``profiling.calendar``,
        ADR-0012): after decoding, generated rows are moved by whole days so that the column
        has the source's share of rows per weekday, and same-day ties and the order between
        related dates stay as generated (``manifest.model.calendars``,
        ``manifest.diagnostics["calendars"]``). The other modes leave generated dates smooth
        over the week.
        In ``"auto"`` mode *entity groups* are detected too (``profiling.entity``, ADR-0013):
        when every value of a categorical key column has one value of another column (the
        bank's city and registration number on every loan of that bank), that column is an
        attribute of the key. Every column is modeled as before, and a generated row then
        takes its attributes from its key, so an entity carries the same attributes on every
        row (``manifest.model.entities``, ``manifest.diagnostics["entities"]``). ``"off"``
        leaves the columns as the model generates them.
        In ``"auto"`` mode totals and their parts are found as well (``profiling.sums``,
        ADR-0014): a total and the columns that add up to it, several partitions of one total,
        nested totals, a subtotal of lines that can be negative, columns that add up to 100 or
        to 1. One side of each adopted sum is computed after decoding, so the sum holds on
        every generated row: the parts from the total and a modeled composition (their own
        decoded values scaled to it or, with ``joint="chain_copula"`` and parts that are small
        counts, their shares of it), in whole units, or the total from its parts
        (``manifest.model.sums``, ``manifest.diagnostics["sums"]``). A sum you
        declare as a hard constraint (``"total == a + b + c"``, ``"a + b == 100"``) is
        computed in ``"confirmed"`` mode too; ``"off"`` computes none.
    entities: entity groups you declare, ``{"bank_name": ["bank_city", "bank_state"]}``: a key
        column and its attribute columns. Declared groups are used as stated with
        ``structure="auto"`` and ``"confirmed"`` (which detects none itself); they need one of
        the two.
    """

    def __init__(self, policy: str | DisclosurePolicySpec | None = "standard", *,
                 sealed_fraction: float = 0.3, seed: int = 0,
                 overrides: dict[str, dict[str, Any]] | None = None,
                 constraints: Iterable[str | Mapping[str, Any] | ConstraintSpec] | None = None,
                 derived: Mapping[str, str] | None = None,
                 joint: str | None = None, name: str = "dataset",
                 max_pairs: int = 200, suggest_constraints: bool = True,
                 temporal: str | Mapping[str, Any] | None = None,
                 structure: str = "auto",
                 entities: Mapping[str, Iterable[str]] | None = None,
                 joint_options: Mapping[str, Any] | None = None,
                 effort: str = DEFAULT_EFFORT) -> None:
        from ectype.profiling.structure import MODES

        if structure not in MODES:
            raise ValueError(f"structure must be one of {list(MODES)}, got {structure!r}")
        if entities and structure == "off":
            raise ValueError("entities= declares entity groups, which structure='off' "
                             "disables; use structure='confirmed' or 'auto'")
        self.entities = {str(k): [str(a) for a in v] for k, v in (entities or {}).items()}
        self.policy = resolve_policy(policy)
        self.sealed_fraction = sealed_fraction
        self.seed = int(seed)
        self.overrides = dict(overrides or {})
        self.constraints = _as_constraints(constraints)
        self.derived = dict(derived or {})
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {list(EFFORTS)}, got {effort!r}")
        self.effort = effort
        #: the joint model that is fitted: the one named, else the effort level's
        self.joint = str(joint) if joint is not None else EFFORTS[effort][0]
        self.joint_named = joint is not None
        self.joint_options = dict(joint_options or {})
        self.name = name
        self.max_pairs = max_pairs
        self.suggest_constraints = suggest_constraints
        self.temporal = temporal
        self.structure = structure

    def config(self) -> dict[str, Any]:
        return {
            "policy": self.policy.model_dump(mode="json"),
            "sealed_fraction": self.sealed_fraction,
            "seed": self.seed,
            "overrides": self.overrides,
            "constraints": [c.model_dump(mode="json") for c in self.constraints],
            "derived": self.derived,
            "joint": self.joint,
            "effort": self.effort,
            "joint_options": self.joint_options,
            "max_pairs": self.max_pairs,
            "suggest_constraints": self.suggest_constraints,
            "temporal": self.temporal if not isinstance(self.temporal, Mapping)
            else dict(self.temporal),
            "structure": self.structure,
            "entities": self.entities,
        }

    # ---------------------------------------------------------------------------------------
    def fit(self, data: Any) -> Fingerprint:
        from ectype.fingerprint import expressions
        from ectype.fingerprint.targets import build_targets
        from ectype.models import (  # noqa: F401 (registers)
            chain,
            copulas,
            forest,
            mixtures,
            vines,
        )
        from ectype.models import marginals as _register_marginals  # noqa: F401
        from ectype.models.base import JOINTS
        from ectype.models.encoding import MixedEncoder, split_specs
        from ectype.profiling.bivariate import association_matrix
        from ectype.profiling.structural import (
            NUMERIC_PATTERNS,
            parse_numeric_strings,
            profile_structure,
        )
        from ectype.profiling.univariate import fit_categorical, fit_marginal

        df = read_table(_coerce_mixed_object_columns(data))
        if df.height == 0 or df.width == 0:
            raise ProfilingError("cannot fit a fingerprint to an empty table")
        if df.height < MIN_ROWS:
            raise ProfilingError(f"cannot fit a fingerprint to a table with {df.height} row(s); "
                                 f"at least {MIN_ROWS} rows are needed")
        # Float NaN is a missing value everywhere (schema, marginals, encoder, targets).
        floats = [c for c, dt in df.schema.items() if dt.is_float()]
        if floats:
            df = df.with_columns(pl.col(floats).fill_nan(None))
        policy = self.policy

        overrides = dict(self.overrides)
        for col in self.derived:
            if col in df.columns:
                overrides.setdefault(col, {})["role"] = Role.DERIVED.value
        # (the temporal pipeline has entity keys of its own: no reference keys by default)
        columns = profile_structure(df, policy=policy, overrides=overrides or None,
                                    references=not self.temporal)
        # Pseudonym columns (ADR-0010): their labels become stand-in tokens here, before
        # anything is fitted, so no later stage sees (or can store) a source label.
        from ectype.profiling.pseudonym import pseudonymise
        df, columns, pseudonyms = pseudonymise(df, columns, policy, self.seed)
        # Reference keys (ADR-0013): each key becomes the number of rows that share it, here,
        # so the model, the targets and the diagnostics never see (or store) a key value.
        from ectype.profiling.reference import rewrite_references
        df, columns, references = rewrite_references(df, columns, policy, self.seed)
        by_name = {c.name: c for c in columns}
        # Numeric strings ("12.5", "N/A", "40%") are modeled as numbers: parse them once here
        # so every later stage (marginals, encoder, targets, constraints) sees the numbers.
        parsed = [parse_numeric_strings(df[c.name], c.pattern) for c in columns
                  if c.pattern in NUMERIC_PATTERNS and df[c.name].dtype == pl.String]
        if parsed:
            df = df.with_columns(parsed)

        # Validate expressions against the schema before any heavy work.
        for expr in self.derived.values():
            expressions.check(expr, by_name)
        for cons in self.constraints:
            expressions.check(cons.expression, by_name)

        # Columns that are a pure function of another column (a weekday, a year, a band) are
        # computed from the generated value of that column, not modeled (ADR-0011). They stay
        # features of the table (their targets are measured) with the function in their notes.
        functions: dict[str, str] = {}
        functions_diag: dict[str, Any] | None = None
        if self.structure == "auto":
            from ectype.profiling.functional import detect_functions
            found, functions_diag = detect_functions(df, columns, policy,
                                                     exclude=[*self.derived, *references])
            functions = {f.column: f.expression for f in found}
            notes = {f.column: f.note(policy) for f in found}
            columns = [c.model_copy(update={"notes": [*c.notes, notes[c.name]]})
                       if c.name in notes else c for c in columns]
            by_name = {c.name: c for c in columns}

        features = [c for c in columns
                    if c.role in MODELED_ROLES and c.logical_type in MODELED_TYPES
                    and c.name not in functions]
        # Totals and their parts (ADR-0014): the columns a sum computes are not modeled; the
        # parts of a split are replaced by their hidden shares in the working frame below.
        from ectype.profiling.sums import (
            computed_columns,
            plan_sums,
            scaled_columns,
            share_schemas,
            sums_working,
        )
        # (auto starts from the default joint model, so its working frame is that model's)
        sums, sums_diag = plan_sums(df, columns, policy, self.constraints, mode=self.structure,
                                    exclude=[*self.derived, *functions], seed=self.seed,
                                    joint=DEFAULT_JOINT if self.joint == "auto" else self.joint)
        summed = {*computed_columns(sums), *scaled_columns(sums)}
        # (the share of source rows that break an adopted sum goes into the columns' notes)
        sum_notes = sums_diag.pop("notes", {})
        if sum_notes:
            columns = [c.model_copy(update={"notes": [*c.notes, sum_notes[c.name]]})
                       if c.name in sum_notes else c for c in columns]
            by_name = {c.name: c for c in columns}
        # Date columns whose rows are not spread evenly over the week (ADR-0012). Detected
        # here, on the source; their kernels are fitted below, on rows drawn from the model.
        weekly: dict[str, np.ndarray] = {}
        calendars_diag: dict[str, Any] | None = None
        if self.structure == "auto":
            from ectype.profiling.calendar import detect_calendars
            weekly, calendars_diag = detect_calendars(
                df, [c for c in features if c.name not in summed], policy)
        calendars: list[CalendarSpec] = []

        # Suggestions first: auto-mode structure acts on them (the screening itself is the
        # same as before, on the same frame).
        suggestions: list[SuggestedConstraint] = []
        if self.suggest_constraints:
            from ectype.profiling.constraints import suggest_constraints
            suggestions = suggest_constraints(df, columns, policy, seed=self.seed)
        # Structural transforms and the working frame the models are fitted on: each
        # difference target is replaced by its hidden latent, identity targets are derived.
        from ectype.profiling.structure import (
            StructuredEncoder,
            latent_schema,
            plan_structure,
            working_frame,
        )
        # (a computed column takes no part in a transform or an ordering)
        plannable = [c.model_copy(update={"role": Role.DERIVED})
                     if c.name in functions or c.name in summed else c for c in columns]
        structure = plan_structure(
            df, plannable, policy, self.constraints,
            suggestions if self.suggest_constraints else None, mode=self.structure,
            seed=self.seed)
        transforms, orderings = structure.transforms, structure.orderings
        structure_diag = structure.diagnostics
        if structure.notes:               # orderings modeled with their out-of-order rows
            columns = [c.model_copy(update={"notes": [*c.notes, structure.notes[c.name]]})
                       if c.name in structure.notes else c for c in columns]
            by_name = {c.name: c for c in columns}
        # Entity groups (ADR-0013): a column that is an attribute of a key column is read
        # from the key after decoding. Columns with a structure of their own stay out.
        from ectype.profiling.entity import plan_entities
        from ectype.profiling.sums import sum_columns
        busy = {*functions, *references, *weekly, *self.derived, *sum_columns(sums),
                *(c for t in transforms for c in (t.target, *t.inputs)),
                *(c for o in orderings for c in (o.target, *o.lower, *o.upper))}
        entity_plan = plan_entities(df, columns, policy, mode=self.structure,
                                    declared=self.entities, exclude=sorted(busy),
                                    seed=self.seed)
        if entity_plan:
            columns = entity_plan.annotate(columns)
            by_name = {c.name: c for c in columns}
        working = sums_working(working_frame(df, features, transforms, policy, seed=self.seed),
                               df, sums, by_name, seed=self.seed)
        work, modeled = working.frame, working.columns
        hidden = {**{latent_schema(t).name: latent_schema(t)
                     for t in transforms if t.kind == "difference"}, **share_schemas(sums)}
        for rec in structure_diag["applied"]:
            if working.clamped.get(rec.get("target", "")):
                rec["clamped_rows"] = working.clamped[rec["target"]]

        store = ArrayStore()
        manifest_model_marginals: dict[str, ModelSpec] = {}
        marginals = {}
        fit_diags: dict[str, Any] = {}
        pooled: dict[str, int] = {}
        for c in modeled:
            rng = stream(self.seed, "marginal", c.name)
            if c.logical_type in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
                model = fit_categorical(work[c.name], c, policy)
                diag: dict[str, Any] = {"kind": model.kind}
                n_pooled = int(getattr(model, "n_pooled", 0) or 0)
                if n_pooled:
                    pooled[c.name] = n_pooled
            else:
                x = column_to_values(work[c.name], c)
                x = x[~np.isnan(x)]
                if x.size == 0:
                    raise ProfilingError(f"column {c.name!r} has no non-null values to model")
                model, diag = fit_marginal(x, c, policy, rng)
            marginals[c.name] = model
            manifest_model_marginals[c.name] = model.to_spec(store, f"marginal.{c.name}")
            fit_diags[c.name] = diag

        manifest_encodings: dict[str, ModelSpec] = {}
        manifest_missing: dict[str, ModelSpec] = {}
        joint_spec = None
        joint_diag_out: dict[str, Any] | None = None
        calibration: TargetSet | None = None
        sealed: TargetSet | None = None
        if modeled:
            feat_df = working.encoded.select([c.name for c in modeled])
            encoder = MixedEncoder.fit(feat_df, modeled, marginals, policy,
                                       stream(self.seed, "encoder"))
            z = encoder.encode(feat_df, stream(self.seed, "encode"))
            gauss_kwargs: dict[str, Any] = {"attenuation": encoder.latent_attenuation}
            if encoder.latent_hermite is not None:
                gauss_kwargs["hermite"] = encoder.latent_hermite
            # the chain copula models tied values as atoms of the encoder's intervals, and
            # rows that copy another column through the marginals' quantile functions
            chain_kwargs: dict[str, Any] = {"atoms": encoder.latent_atoms,
                                            "values": encoder.latent_values}
            # the effort level's options for a chain copula (its work budget), then the
            # caller's own for the model that is fitted
            level_joint, level_options = EFFORTS[self.effort]
            if level_joint == "chain_copula":
                chain_kwargs.update(level_options)
            options_for = DEFAULT_JOINT if self.joint == "auto" else self.joint
            if options_for == "chain_copula":
                chain_kwargs.update(self.joint_options)
            elif options_for in ("gaussian_copula", "forest_copula"):
                gauss_kwargs = {**gauss_kwargs, **self.joint_options}
            if self.joint == "auto":
                # Choose by generated-data fidelity to the calibration targets (never the
                # sealed ones); see profiling.multivariate.select_joint_by_targets. Samples
                # are scored in the source columns: transform targets are recomputed.
                from ectype.profiling.multivariate import select_joint_by_targets
                calibration, sealed = build_targets(
                    df, columns, policy, seed=self.seed,
                    sealed_fraction=self.sealed_fraction, max_pairs=self.max_pairs)
                decode: Any = encoder.decode
                reference = feat_df
                view: Any = encoder
                if transforms or orderings or sums:
                    view = StructuredEncoder(encoder, transforms, {**by_name, **hidden},
                                             orderings, sums=sums)
                    decode = view.decode
                    reference = df.select([c.name for c in features])
                if entity_plan:
                    decode = entity_plan.view(view).decode
                if functions:
                    # the calibration targets on computed columns need those columns
                    computed = [expressions.to_polars(e, by_name).alias(col)
                                for col, e in functions.items()]

                    def decode(z: Any, rng: Any = None, _inner: Any = decode) -> pl.DataFrame:
                        out: pl.DataFrame = _inner(z, rng)
                        for expr in computed:
                            out = out.with_columns(expr)
                        return out
                joint_kind, joint, joint_diag = select_joint_by_targets(
                    z, list(encoder.latent_columns), decode,
                    list(calibration.targets), by_name, seed=self.seed, policy=policy,
                    reference=reference, fit_rng=lambda _kind: stream(self.seed, "joint"),
                    fit_kwargs={"gaussian_copula": gauss_kwargs,
                                "chain_copula": chain_kwargs})
                fit_diags["__joint_selection__"] = {"chosen": joint_kind, **dict(joint_diag)}
            else:
                joint_cls = JOINTS.get(self.joint)
                joint_kwargs = (gauss_kwargs if self.joint in ("gaussian_copula", "forest_copula")
                                else chain_kwargs if self.joint == "chain_copula"
                                else dict(self.joint_options))
                joint = joint_cls.fit(z, list(encoder.latent_columns), policy=policy,
                                      rng=stream(self.seed, "joint"), **joint_kwargs)
                joint_kind = self.joint
            joint_diag_out = _joint_diagnostics(self.joint, joint_kind, joint,
                                                self.joint_options,
                                                fit_diags.get("__joint_selection__"),
                                                effort=self.effort, named=self.joint_named)
            if weekly and calendars_diag is not None:
                from ectype.profiling.calendar import SIM_ROWS, fit_calendars, plan_calendars
                cal_plan = plan_calendars(list(weekly), transforms, orderings,
                                          [c.name for c in features])
                sampler: Any = encoder
                if transforms or orderings or sums:
                    sampler = StructuredEncoder(encoder, transforms, {**by_name, **hidden},
                                                orderings, sums=sums)
                zs = np.asarray(joint.sample(SIM_ROWS, stream(self.seed, "calendar", "joint")),
                                dtype=np.float64)
                if list(joint.columns) != list(encoder.latent_columns):
                    at = {c: j for j, c in enumerate(joint.columns)}
                    zs = zs[:, [at[c] for c in encoder.latent_columns]]
                zs = zs[np.isfinite(zs).all(axis=1)]
                calendars, fitted = fit_calendars(
                    sampler.decode(zs), cal_plan, weekly, by_name, policy,
                    stream(self.seed, "calendar", "fit"))
                planned = {c.column for c in calendars}
                for rec in calendars_diag["applied"]:
                    rec.update(fitted.get(rec["column"], {}))
                    if rec["column"] not in planned:
                        calendars_diag["not_selected"].append({
                            **rec, "reason": "part of an identity transform: the value is a "
                                             "formula of other columns and does not move"})
                calendars_diag["applied"] = [r for r in calendars_diag["applied"]
                                             if r["column"] in planned]
                calendars_diag["following"] = [
                    {"column": c.column, **fitted.get(c.column, {})}
                    for c in calendars if c.column not in weekly]
            joint_spec = joint.to_spec(store, "joint")
            manifest_encodings, manifest_missing = split_specs(encoder.to_specs(store))

        identifiers = {c.name: _identifier_spec(df, c) for c in columns
                       if c.role == Role.IDENTIFIER}
        constants: dict[str, Any] = {}
        for c in columns:
            if c.role == Role.CONSTANT:
                v = df[c.name].drop_nulls()
                val = v[0] if v.len() else None
                if val is not None and hasattr(val, "isoformat"):
                    val = val.isoformat()
                constants[c.name] = val

        if calibration is None or sealed is None:
            calibration, sealed = build_targets(
                df, columns, policy, seed=self.seed, sealed_fraction=self.sealed_fraction,
                max_pairs=self.max_pairs)

        # Diagnostics follow the same disclosure rule as targets: no pairwise statistics for
        # columns with rare levels (they could single out a few rows).
        from ectype.fingerprint.targets import rare_level_columns

        rare = rare_level_columns(df, features, policy)
        assoc_features = [c for c in features if c.name not in rare]
        assoc = association_matrix(df, assoc_features, policy, max_pairs=self.max_pairs) \
            if len(assoc_features) > 1 else {}
        if rare:
            assoc = {**assoc, "excluded_rare_level_columns": sorted(rare)}

        summarised = sorted(n for n, sp in manifest_model_marginals.items()
                            if sp.kind == "summary")
        summary_warning = ([f"too few rows for a policy-safe quantile grid: marginal(s) of "
                            f"{', '.join(summarised)} stored as a coarse location/scale summary "
                            f"(mean and standard deviation; shape and tails are not preserved)"]
                           if summarised else [])
        diag_disclosure = DisclosureDiagnostics(
            smallest_stored_support=policy.min_category_support,
            max_quantiles_per_row=float(policy.quantile_resolution) / max(1, df.height),
            pooled_categories=pooled,
            warnings=(["research profile: fingerprint is sensitive"] if policy.sensitive
                      else []) + ([f"small table ({df.height} rows): stored quantiles are "
                                   f"coarse by policy"] if df.height < 2000 else [])
            + summary_warning,
        )

        cfg = self.config()
        manifest = Manifest(
            dataset=DatasetInfo(name=self.name, source_records=df.height,
                                source_columns=df.width),
            columns=columns,
            disclosure_policy=policy,
            disclosure_diagnostics=diag_disclosure,
            targets=TargetsSection(seal_hash="0" * 64, sealed_fraction=self.sealed_fraction,
                                   partition_seed=self.seed),
            provenance=Provenance(engine_version=__version__,
                                  dependencies=_dependency_versions(), config=cfg,
                                  config_hash=hashlib.sha256(canonical_json(cfg)).hexdigest(),
                                  fit_seed=self.seed),
        )
        manifest.model.marginals = manifest_model_marginals
        manifest.model.encodings = manifest_encodings
        manifest.model.missingness = manifest_missing
        manifest.model.joint = joint_spec
        manifest.model.identifiers = identifiers
        manifest.model.constants = constants
        manifest.model.derived = [DerivedSpec(column=k, expression=v)
                                  for k, v in {**functions, **self.derived}.items()]
        manifest.model.transforms = list(transforms)
        manifest.model.orderings = list(orderings)
        manifest.model.calendars = list(calendars)
        manifest.model.entities = entity_plan.specs(store)
        manifest.model.references = dict(references)
        manifest.model.sums = list(sums)
        manifest.model.column_order = [c.name for c in columns if c.role != Role.EXCLUDED]
        manifest.constraints.confirmed = list(self.constraints)
        if self.suggest_constraints:
            confirmed_exprs = {c.expression for c in self.constraints}
            manifest.constraints.suggested = [
                s for s in suggestions if s.expression not in confirmed_exprs]
        manifest.diagnostics["structure"] = _json_safe(structure_diag)
        if calendars_diag is not None and (calendars_diag["applied"]
                                           or calendars_diag["not_selected"]):
            manifest.diagnostics["calendars"] = _json_safe(calendars_diag)
        if functions_diag is not None and (functions_diag["applied"]
                                           or functions_diag["not_selected"]):
            manifest.diagnostics["functions"] = _json_safe(functions_diag)
        if entity_plan.diagnostics["applied"] or entity_plan.diagnostics["not_selected"]:
            manifest.diagnostics["entities"] = _json_safe(entity_plan.diagnostics)
        if any(sums_diag[k] for k in ("applied", "not_enforced", "not_selected", "skipped")):
            manifest.diagnostics["sums"] = _json_safe(sums_diag)

        if self.temporal:
            from ectype.fingerprint.schema import ReservedSection
            from ectype.temporal.pipeline import fit_temporal_section
            opts = dict(self.temporal) if isinstance(self.temporal, Mapping) else {}
            section = fit_temporal_section(df, columns, policy, self.seed, store, **opts)
            if section is not None:
                manifest.temporal = ReservedSection(**section)

        excluded = {c.name: c.notes for c in columns if c.role == Role.EXCLUDED}
        diagnostics = {
            "marginal_selection": fit_diags,
            "associations": assoc,
            "excluded_columns": excluded,
        }
        if pseudonyms:
            diagnostics["pseudonymised_columns"] = pseudonyms
        if joint_diag_out is not None:
            diagnostics["joint"] = joint_diag_out
        return Fingerprint.build(manifest, store, calibration, sealed,
                                 diagnostics=_json_safe(diagnostics))


def fit(data: Any, **kwargs: Any) -> Fingerprint:
    """Shortcut for ``Profiler(**kwargs).fit(data)``."""
    return Profiler(**kwargs).fit(data)
