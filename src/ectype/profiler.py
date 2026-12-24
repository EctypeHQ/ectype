"""Fit pipeline: DataFrame -> Fingerprint.

    structural profile -> pseudonymisation (ADR-0010) -> reference keys become group sizes
    (ADR-0013) -> columns that are a function of another (computed, not modeled; ADR-0011)
    -> totals and their parts (ADR-0014) -> suggested constraints -> structural transforms
    and orderings (working frame, with the shares of the parts of a split in their place) ->
    entity groups (tables of key -> attributes, applied after decoding; ADR-0013) ->
    marginals -> mixed-type encoding -> joint
    model -> calendars (the weekly pattern of date columns, fitted on rows drawn from the
    model; ADR-0012) -> time of day of timestamps (fitted on the same kind of rows;
    ADR-0018) -> targets (calibration + sealed, on the *source* columns) ->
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
import os
import time
import warnings
from collections.abc import Iterable, Mapping
from typing import Any, cast

import numpy as np
import polars as pl

from ectype._version import __version__
from ectype.budget import ProgressCallback
from ectype.errors import ProfilingError
from ectype.fingerprint.container import canonical_json
from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.disclosure import (
    OTHER,
    count_minimum,
    resolve_policy,
    stored_count,
    stored_share,
)
from ectype.fingerprint.disclosure import (
    rank_only_frame as disclosure_rank_only_frame,
)
from ectype.fingerprint.schema import (
    CalendarSpec,
    ColumnSchema,
    ConstraintSpec,
    DatasetInfo,
    DerivedSpec,
    DisclosureDiagnostics,
    DisclosurePolicySpec,
    IntradaySpec,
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


def _stand_in_specs(pools: Mapping[str, Mapping[str, Any]], entities: Iterable[Any],
                    modeled: set[str], store: ArrayStore) -> dict[str, ModelSpec]:
    """``model.stand_ins`` from the pools ``pseudonymise`` set aside (ADR-0019): one
    ``rare_pool`` spec per modeled pseudonymised column with pooled rows. An attribute of an
    entity group whose key has a pool follows the key's pool."""
    follows: dict[str, str] = {}
    for group in entities:
        if group.key in pools:
            for attr in group.attributes:
                if attr.column in pools and attr.column != group.key:
                    follows.setdefault(attr.column, group.key)
    out: dict[str, ModelSpec] = {}
    for col, pool in pools.items():
        if col not in modeled:
            continue
        params = {k: v for k, v in pool.items() if k != "tokens"}
        f = follows.get(col)
        params["follows"] = f if f in modeled else None
        arrays = {}
        if pool.get("style") == "shape":
            arrays["tokens"] = store.put(f"stand_ins.{col}.tokens",
                                         np.asarray(pool["tokens"], dtype=str))
        out[col] = ModelSpec(kind="rare_pool", params=params, arrays=arrays)
    return out


def _identifier_spec(df: pl.DataFrame, col: ColumnSchema, policy: DisclosurePolicySpec,
                     seed: int, email_domains: str = "replace"
                     ) -> tuple[ModelSpec, list[str]]:
    """How an identifier is regenerated, and notes for its column. Text identifiers keep the
    formats their values share and e-mail addresses look like e-mail addresses (ADR-0019,
    ``profiling.shapes``)."""
    s = df[col.name].drop_nulls()
    if s.dtype.is_integer() or (s.dtype.is_float() and col.integer_valued):
        return ModelSpec(kind="int_sequence", params={"start": 1}), []
    if count_minimum(policy) <= 1:
        sample = s.cast(pl.String).head(1000).to_list()
        if sample and all(len(x) == 36 and x.count("-") == 4 for x in sample[:50]):
            return ModelSpec(kind="uuid4", params={}), []
    else:
        # every value, in no order: the form is refused only by at least the minimum of rows
        # of another shape and stands only if at least the minimum have it (ADR-0031, R1
        # with its support side)
        from ectype.fingerprint.disclosure import few

        text = s.cast(pl.String)
        shaped = int((text.str.len_chars().eq(36) & text.str.count_matches("-").eq(4)).sum())
        if few(text.len() - shaped, policy) and not few(shaped, policy):
            return ModelSpec(kind="uuid4", params={}), []
    from ectype.profiling.shapes import identifier_spec
    # the whole column: identifier_spec drops the empty cells itself and reads the column's
    # length for the stored count of its filled rows (ADR-0031)
    return identifier_spec(df[col.name], col, policy, seed, email_domains)


class _Steps:
    """Calls a fit's progress callback (``Profiler(progress=...)``) at the start of each step;
    does nothing without one. Never changes what is fitted."""

    STAGES = ("reading the table", "column types", "sampling rows", "structure", "marginals",
              "encoding", "joint model", "calendars and time of day", "targets", "done")

    def __init__(self, callback: ProgressCallback | None) -> None:
        self.callback = callback
        self.t0 = time.perf_counter()
        self.estimate = 0.0
        self.rows = self.columns = self.fit_rows = 0

    def size(self, rows: int, columns: int, fit_rows: int, estimate: float) -> None:
        self.rows, self.columns, self.fit_rows = int(rows), int(columns), int(fit_rows)
        self.estimate = float(estimate)

    def __call__(self, stage: str) -> None:
        if self.callback is None:
            return
        from ectype.budget import FitProgress

        self.callback(FitProgress(stage=stage, index=self.STAGES.index(stage) + 1,
                                  stages=len(self.STAGES),
                                  elapsed=time.perf_counter() - self.t0,
                                  estimate=self.estimate, rows=self.rows,
                                  columns=self.columns, fit_rows=self.fit_rows))


def lone_columns(df: pl.DataFrame, policy: DisclosurePolicySpec,
                 columns: Iterable[ColumnSchema] | None = None, *,
                 sample: pl.DataFrame | None = None) -> list[str]:
    """The columns to be fitted as empty under the policy's minimum ``m`` (the larger of
    ``min_category_support`` and ``rare_cell_min``: 10 under ``standard``, 20 under
    ``strict``; none under ``research``, where ``m = 1``): those that hold a value in between
    1 and ``m - 1`` rows: a nearly empty column, a column of one value (a value becomes a
    column's constant only if at least ``m`` rows hold it), and every filled column of a
    table with fewer than ``m`` rows, full and varied as it may be (no value of any row of
    such a table is stored or generated; ADR-0031, "Small tables"). Every other column is
    fitted as before.

    One rule, read at the three places ``Profiler.fit`` asks it:

    * without ``columns``: the cells of ``df`` as they are (the door);
    * with ``columns`` (the structure profiled from ``df``): the text columns it reads as
      numbers written as text, by their numbers once parsed (their other cells are the
      engine's missing-value tokens);
    * with ``columns`` and ``sample`` (the rows a limited fit reads): the ``feature`` columns,
      whose models are fitted from the sample, by their cells among the sampled rows, and also
      those with no filled cell there while ``df`` (every row) has some. A constant, an
      identifier, an excluded, pseudonym or reference column is learned from every row (or
      holds no source value) and is not asked."""
    m = max(1, int(policy.min_category_support), int(policy.rare_cell_min))
    if m <= 1:
        return []

    def lone(s: pl.Series) -> bool:
        # (a full column of varied values is taken only in a table of fewer than m rows)
        return 0 < s.len() - s.null_count() < m

    if columns is None:
        return [s.name for s in df.iter_columns() if lone(s)]
    if sample is not None:
        return [c.name for c in columns if c.role == Role.FEATURE and c.name in sample.columns
                and df[c.name].null_count() < df.height
                and (sample[c.name].null_count() == sample.height or lone(sample[c.name]))]
    from ectype.io.values import numeric_rule
    from ectype.profiling.structural import NUMERIC_PATTERNS, parse_numeric_strings
    return [c.name for c in columns
            if numeric_rule(c.pattern) in NUMERIC_PATTERNS and df[c.name].dtype == pl.String
            and lone(parse_numeric_strings(df[c.name], c.pattern))]


def _constants_as_stored(df: pl.DataFrame, columns: Iterable[ColumnSchema]) -> pl.DataFrame:
    """``df`` with every constant column that holds more than one value set to its most
    frequent value in each filled cell (empty cells stay empty): the column a rule made a
    constant is in the frame what the fingerprint stores of it."""
    fixes = []
    for c in columns:
        if c.role != Role.CONSTANT or c.name not in df.columns:
            continue
        v = df[c.name].drop_nulls()
        if v.n_unique() <= 1:
            continue
        top = v.rename("v").value_counts(sort=True, name="n")[0, 0]
        fixes.append(pl.when(pl.col(c.name).is_null()).then(None)
                     .otherwise(pl.lit(top, dtype=df.schema[c.name])).alias(c.name))
    return df.with_columns(fixes) if fixes else df


def _emptied(df: pl.DataFrame, names: list[str]) -> pl.DataFrame:
    """``df`` with the columns ``names`` entirely empty, their types kept."""
    return df.with_columns(df[c].clear(df.height) for c in names) if names else df


def _numbers_to_placeholder(df: pl.DataFrame, policy: DisclosurePolicySpec,
                            columns: Iterable[ColumnSchema]) -> pl.DataFrame:
    """``df`` with the numbers of every text column read as categories that holds one of the
    engine's missing-value texts (``NUMERIC_NA_TOKENS``, one spelling) and numbers written as
    text in fewer than ``m`` rows (of a table of at least ``m`` rows) replaced by that text:
    the column of the placeholder only. It warns once, naming the columns and ``m``."""
    from ectype.profiling.structural import (
        NUMERIC_NA_TOKENS,
        NUMERIC_PARSE_PERCENT,
        parse_numeric_strings,
    )
    m = max(1, int(policy.min_category_support), int(policy.rare_cell_min))
    found: dict[str, str] = {}
    for c in columns if 1 < m <= df.height else []:
        s = df[c.name].drop_nulls()
        if c.logical_type != LogicalType.CATEGORICAL or s.dtype != pl.String:
            continue
        na = s.str.strip_chars().str.to_lowercase().is_in(list(NUMERIC_NA_TOKENS))
        rest, token = s.filter(~na), s.filter(na).unique()
        if token.len() == 1 and 0 < rest.len() < m and \
                parse_numeric_strings(rest, NUMERIC_PARSE_PERCENT).null_count() == 0:
            found[c.name] = token[0]
    if not found:
        return df
    warnings.warn(f"column(s) {', '.join(map(repr, found))} hold numbers in fewer than {m} rows "
                  f"beside one missing-value text, the minimum of the {policy.profile!r} policy: "
                  f"the numbers are left out of the fingerprint and the columns are generated as "
                  f"that text (the 'research' policy keeps every value)", UserWarning,
                  stacklevel=4)
    return df.with_columns(pl.when(pl.col(c).is_null()).then(None).otherwise(pl.lit(t))
                           .alias(c) for c, t in found.items())


def _warn_lone_columns(names: list[str], width: int, policy: DisclosurePolicySpec,
                       stacklevel: int, sampled: list[str] | None = None,
                       fit_rows: int = 0, note: str = "") -> None:
    """The one warning of a fit that empties columns: their names and the minimum (and, for
    columns emptied because of the row limit, the rows the fit reads and how to read more),
    never a count of filled cells or a value (to whoever fits; nothing of it is stored)."""
    m = max(1, int(policy.min_category_support), int(policy.rare_cell_min))
    sampled = sampled or []
    every = len(names) + len(sampled) == width
    parts = []
    if names:
        parts.append("every column of the table holds" if every and not sampled
                     else f"column(s) {', '.join(repr(c) for c in names)} hold")
        parts[-1] += f" a value in fewer than {m} rows"
    if sampled:
        parts.append(f"column(s) {', '.join(repr(c) for c in sampled)} hold a value in fewer "
                     f"than {m} of the {fit_rows:,} rows the fit reads (the row limit)")
    warnings.warn("; ".join(parts) + f", the minimum of the {policy.profile!r} policy: their "
                  f"values are left out of the fingerprint and the columns are generated empty"
                  + (", so the generated table has only empty columns" if every else "")
                  + " (the 'research' policy keeps every value"
                  + ("; a larger row_limit, or effort='best', which reads every row, keeps the "
                     "columns the row limit empties" if sampled else "") + ")" + note,
                  UserWarning, stacklevel=stacklevel + 1)


def withhold_lone_values(df: pl.DataFrame, policy: DisclosurePolicySpec) -> pl.DataFrame:
    """``df`` with every column that :func:`lone_columns` names (a value in fewer rows than
    the policy's minimum ``m``, beside empty cells or as the column's only value) made
    entirely empty, its type kept. ``Profiler.fit`` does
    this before anything reads the table, so no stage (column types, constants, marginals,
    targets, the joint model, diagnostics, notes, the data quality analysis) sees those few
    values: the fingerprint is that of the table with the column empty; it does it once more
    after the column types, for numbers written as text beside missing-value tokens. A column
    with no value at all or with at least ``m`` is left as it is, and under ``research``
    (``m = 1``) the frame itself is returned.

    When it empties a column it warns once (a ``UserWarning``, to whoever fits; nothing of it
    is stored), naming the columns and ``m``, never a count of filled cells or a value."""
    names = lone_columns(df, policy)
    if not names:
        return df
    _warn_lone_columns(names, df.width, policy, stacklevel=2)
    return _emptied(df, names)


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


def stored_distinct(s: pl.Series, policy: DisclosurePolicySpec,
                    kept_labels: int | None = None, support: Any = None) -> int:
    """``n_unique`` under the stored-count rule (ADR-0031): the values held by at least the
    policy's minimum of rows (or the ``kept_labels`` of a categorical marginal) plus the
    number of rarer values as a stored count (none below the minimum, else a multiple of it).
    One rare value more or less does not change it. With privacy units in ``support`` (aligned
    with ``s``) a value is common when at least the minimum of units hold it too, and rarer
    values held by fewer units than the minimum in all are none (ADR-0029)."""
    m = count_minimum(policy)
    if support is not None and support.counts_units:
        codes = (s.rank("dense").cast(pl.Int64) - 1).fill_null(-1).to_numpy()
        k = int(codes.max()) + 1 if codes.size else 0
        if k <= 0:
            return 0
        rows = np.bincount(codes[codes >= 0], minlength=k)
        ok = (rows >= m) & (support.per_code(codes, k) >= m)
        other = (codes >= 0) & ~np.append(ok, False)[codes]
        n_rare = 0 if support.few(other) else int((~ok).sum())
        return ((int(ok.sum()) if kept_labels is None else int(kept_labels))
                + stored_count(n_rare, max(int(rows.sum()), n_rare), policy))
    # the helper names are the engine's own (a column may be named "__n__")
    vc = s.drop_nulls().rename("v").value_counts(name="n")
    counts = vc["n"].to_numpy() if vc.height else np.zeros(0, dtype=np.int64)
    common = int((counts >= m).sum()) if kept_labels is None else int(kept_labels)
    rare = int((counts < m).sum())
    return common + stored_count(rare, max(int(counts.sum()), rare), policy)


#: keys of the marginal-selection diagnostics that count rows or values of a column: stored
#: counts (ADR-0031), so that, with the row count, they give back no number of empty cells and
#: no number of rare values
_DIAGNOSTIC_COUNTS = frozenset({"n", "n_train", "n_holdout", "distinct_holdout",
                                "distinct_allowed", "distinct_expected"})


def stored_diagnostic_counts(diag: Any, n_rows: int, policy: DisclosurePolicySpec) -> Any:
    """``diag`` with every value under a key of ``_DIAGNOSTIC_COUNTS`` passed through
    ``stored_count`` against the table's row count (recursively)."""
    if count_minimum(policy) <= 1:
        return diag
    if isinstance(diag, dict):
        return {k: (stored_count(v, n_rows, policy) if k in _DIAGNOSTIC_COUNTS
                    and isinstance(v, (int, float)) and not isinstance(v, bool)
                    else stored_diagnostic_counts(v, n_rows, policy))
                for k, v in diag.items()}
    if isinstance(diag, list):
        return [stored_diagnostic_counts(v, n_rows, policy) for v in diag]
    return diag


def rank_only_frame(df: pl.DataFrame, columns: Iterable[ColumnSchema],
                    policy: DisclosurePolicySpec) -> pl.DataFrame:
    """``df`` with every numeric and date-time column of ``columns`` passed through the fourth
    form of the rule (ADR-0031, ``disclosure.rank_only``): its ``m - 1`` lowest values brought
    up to the ``m``-th lowest and its ``m - 1`` highest down to the ``m``-th highest, so that
    what is computed from it (the encoder's latent scores, the targets, the association
    diagnostics) depends on the most extreme values only through their rank. Structure is
    detected on the values themselves, before. Under a minimum of 1 nothing changes. The
    helper is ``disclosure.rank_only_frame``, which validation and calibration use for a
    candidate at the reference's level."""
    return disclosure_rank_only_frame(df, columns, count_minimum(policy) - 1)


def _ranked_frame(df: pl.DataFrame, columns: Iterable[ColumnSchema],
                  policy: DisclosurePolicySpec, support: Any) -> pl.DataFrame:
    """:func:`rank_only_frame`; with privacy units in ``support`` (aligned with ``df``) the
    values of the ``m - 1`` most extreme units on each side count by rank only too
    (``targets.unit_ranges``, ADR-0029)."""
    cols = list(columns)
    out = rank_only_frame(df, cols, policy)
    if not support.counts_units:
        return out
    from ectype.fingerprint.targets import clip_frame, unit_ranges

    return clip_frame(out, unit_ranges(out, cols, support))


def _lone_in_units(df: pl.DataFrame, columns: Iterable[ColumnSchema], support: Any,
                   given: Iterable[str] = ()) -> list[str]:
    """:func:`lone_columns` in privacy units (ADR-0029): the columns that hold a value (a
    number, for numbers written as text) in rows of fewer units than the minimum. Unit
    columns, reference keys, derived and conditioning columns are not asked; a table with
    fewer units than the minimum in all keeps ADR-0029's coarse summaries (none here)."""
    if not support.counts_units or support.unit_count() < support.count_minimum:
        return []
    from ectype.io.values import numeric_rule
    from ectype.profiling.structural import NUMERIC_PATTERNS, parse_numeric_strings
    skip = {*given, *(support.info.columns if support.info is not None else ())}
    out = []
    for c in columns:
        if c.name in skip or c.name not in df.columns or c.role in (Role.REFERENCE, Role.DERIVED):
            continue
        s = df.get_column(c.name)
        if s.dtype == pl.String and numeric_rule(c.pattern) in NUMERIC_PATTERNS:
            s = parse_numeric_strings(s, c.pattern)
        filled = s.is_not_null().to_numpy()
        if filled.any() and support.few(filled):
            out.append(c.name)
    return out


def withhold_rare_empty_cells(df: pl.DataFrame, policy: DisclosurePolicySpec, seed: int
                              ) -> tuple[pl.DataFrame, dict[str, str]]:
    """Rules 1 and 2 of the stored counts (ADR-0031) for empty cells, where their count is
    born. A column with fewer empty cells than the policy's minimum keeps them: every step
    that judges rows judges the rows that have a value, and nothing counts the empty ones (the
    stored share of empty cells and the missing rate are none, so there is no indicator; the
    encoder gives each such cell an independent draw of the column's latent score, as for any
    empty cell). A column with fewer values than the minimum is emptied. Returns the frame and,
    per column concerned, ``"kept empty"`` or ``"emptied"``. Under a minimum of 1
    (``research``) nothing changes. ``seed`` is not used (kept for the signature)."""
    m = count_minimum(policy)
    n = df.height
    done: dict[str, str] = {}
    if m <= 1 or n == 0:
        return df, done
    out = []
    for name in df.columns:
        s = df.get_column(name)
        k = int(s.null_count())
        if k == 0 or k == n:
            continue
        if n - k < m:
            out.append(pl.Series(name, [None] * n, dtype=s.dtype))
            done[name] = "emptied"
        elif k < m:
            done[name] = "kept empty"
    return (df.with_columns(out) if out else df), done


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
        work budget follows the level whenever a chain copula is fitted. The level also sets
        the row limit (``row_limit``).
    row_limit: the most rows the fit learns its statistics from (ADR-0024). ``"default"``
        takes the effort level's (``budget.ROW_LIMITS``: 200,000 for ``"fast"``, 500,000
        for ``"balanced"``, none for ``"best"``), ``None`` uses every row, a number sets it.
        A table with more rows is fitted on a simple random sample of that many of them,
        chosen by a seeded hash of each row's values and its occurrence among equal rows (so
        the choice does not depend on the order of the rows); column types,
        reference keys, pseudonyms, identifiers and constants are still learned from every
        row. When a limit is applied it is a note in ``manifest.diagnostics["budget"]``; a
        fit within the limit is unchanged by it. A temporal fit has no row limit.
    progress: a callable that receives a :class:`ectype.budget.FitProgress` at the start of
        every step of the fit: the step, the seconds since the fit started and the seconds
        the fit is expected to take on the reference machine (``budget.estimate_seconds``).
        It never changes what is fitted.
    joint_options: keyword options for the joint model's fit, e.g.
        ``{"work_budget": None}``, ``{"max_predictors": 32}`` or ``{"n_trees": 3}`` for the
        chain copula. They override what ``effort`` sets. With ``joint="auto"`` they go to
        the candidate of the default kind.
    name: dataset name recorded in the manifest. Default ``"dataset"``, also when ``data`` is a
        file path: a file name can carry a client or project name, and a fingerprint is meant
        to be shared, so a file's name is stored only when you pass it here.
    temporal: ``"auto"`` (detect series/panel/events) or a dict with ``time_col``,
        ``entity_col`` and ``value_cols``, or a suggestion from
        ``Fingerprint.temporal_suggestions`` (which confirms it). Adds a temporal section used
        by ``ectype.temporal.pipeline.generate_temporal``.
    suggest_temporal: with ``temporal`` unset (the default), look for a panel, per-entity
        event sequences or a single series and record what is found in
        ``Fingerprint.temporal_suggestions`` (``ectype.temporal.suggest``, ADR-0020). A
        suggestion changes nothing in the fit or in the output until you confirm it by
        fitting again with ``temporal=suggestion``. ``False`` skips the search.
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
        only). With ``"confirmed"`` or ``"off"`` the relationships the auto mode would model
        and this fit does not are recorded in ``manifest.diagnostics["not_modelled"]``, and
        ``validate`` reports how often generated rows keep them (ADR-0025). Auto mode acts on the profiler's suggestions, so with
        ``suggest_constraints=False`` it behaves like ``"confirmed"``. What was applied and
        why is recorded in ``manifest.diagnostics["structure"]``.
        In ``"auto"`` mode a column that is a pure function of one other column (a weekday
        name, a calendar or fiscal year, a band; ``profiling.functional``, ADR-0011) is not
        modeled either: the function is written to ``manifest.model.derived`` and the column is
        computed from the generated value of its base (``manifest.diagnostics["functions"]``).
        In ``"auto"`` mode *copies and near-copies* are found too (``profiling.copies``,
        ADR-0021): a column that equals another (or the other times a power of ten, or rounded)
        on most rows is computed from it when it does on all but a few dirty rows, and
        otherwise modeled as a copy plus a hidden column for the rows where it differs
        (``manifest.diagnostics["copies"]``). ``copies="off"`` turns this off alone.
        In the other modes only the columns you declare with ``derived=`` are computed. (This
        detection does not use the suggestions: it also runs with ``suggest_constraints=False``.)
        In ``"auto"`` mode a date column (or a column of day numbers) whose rows are clearly
        not spread evenly over the week also gets a *calendar* (``profiling.calendar``,
        ADR-0012): after decoding, generated rows are moved by whole days so that the column
        has the source's share of rows per weekday, and same-day ties and the order between
        related dates stay as generated (``manifest.model.calendars``,
        ``manifest.diagnostics["calendars"]``). The other modes leave generated dates smooth
        over the week.
        In ``"auto"`` mode a timestamp column also keeps the structure of its time of day
        (``profiling.intraday``, ADR-0018): the step every source value is on (whole seconds,
        whole minutes, or midnight for a date stored as a timestamp), the share of rows
        rounded to coarser times (heaping), and the shape of the day, by weekday where it
        differs. A whole-number column in which every value is a valid ``HHMM`` time gets
        the same treatment and generates valid times. Same-day ties and the order between
        related timestamps stay as generated (``manifest.model.intraday``,
        ``manifest.diagnostics["intraday"]``, and a note on each column).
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
    rare_stand_ins: how the rows of a pseudonymised column that hold a value below the
        support minimum are generated (ADR-0019). ``"expand"`` (default): the model pools them
        as ever, and each pooled cell is written as a fresh stand-in of the column's style,
        from a pool whose size is set by the pooled share and the policy only (sizes of 1 to
        ``min_category_support - 1`` rows from a fixed law, ``model.stand_ins``); nothing is
        learned from the rare values. ``"pool"``: the pooled rows are generated as
        ``"__other__"``, as in 0.1.0.
    email_domains: the domains of an identifier column of e-mail addresses (ADR-0019).
        ``"replace"`` (default): every domain is replaced by one reserved example domain, and
        nothing about the source's domains is stored, as in 0.1.0. ``"providers"``: a public
        mail provider (``profiling.shapes.PUBLIC_MAIL_PROVIDERS``) held by
        ``min_category_support`` distinct addresses is kept with its share; every other domain
        is replaced by a stand-in under a reserved example domain. This stores which public
        providers the source's addresses use, and their shares.
    copies: ``"auto"`` (default) or ``"off"``: whether ``structure="auto"`` looks for copies
        and near-copies (ADR-0021). ``"off"`` models such a pair as two columns, as before;
        ``merge`` keeps a near-copy that every input has (ADR-0025).
    entities: entity groups you declare, ``{"bank_name": ["bank_city", "bank_state"]}``: a key
        column and its attribute columns. Declared groups are used as stated with
        ``structure="auto"`` and ``"confirmed"`` (which detects none itself); they need one of
        the two.
    coordinates: ``"auto"`` (default), ``"off"``, or the pairs you declare,
        ``[("latitude", "longitude"), ...]`` (ADR-0017). In ``"auto"`` with ``structure="auto"``
        two numeric columns whose names read as the halves of a location (``lat``/``lon``,
        ``latitude``/``longitude``, ``pickup_lat``/``pickup_lng``, ``northing``/``easting``)
        are modelled as one place when the data agree on every row: both halves present or
        both missing, a latitude within ±90 and a longitude within ±180, neither constant,
        at least 30 distinct locations. The pair is replaced by a hidden column that names a
        cell of a tiling of the points (cells of at least ``min_category_support`` rows and a
        fifth more), the chain copula generates it first, and a generated point is drawn
        inside its cell. What was found and why a candidate was not used is in
        ``manifest.diagnostics["coordinates"]``. ``"off"`` models every column on its own, as
        before; declared pairs are used as stated (any numeric pair, also projected
        coordinates), with ``structure="auto"`` or ``"confirmed"``.
    privacy_unit: the column, or columns, whose distinct values are the entities to protect
        (a customer, a store), ADR-0029; a statement about the table and nothing else. The
        level (``policy``) decides what is counted: ``research`` and ``standard`` count rows
        (naming a column there is an error), ``entity`` counts the known entity (this
        declaration, the reference keys, the entity of a confirmed ``temporal=``), ``strict``
        also the entity of a suggested panel or event sequence (``fingerprint.levels``). A
        declared column that is not an identifier or a reference key becomes a reference key
        (fresh keys, group sizes), so no label of it is stored. With a unit, a stored
        category, value, cell, quantile interval, bound or tree leaf stands for at least
        ``min_category_support`` distinct units (the smallest count over the unit columns; a
        row whose unit is null is a unit of its own), not rows, and the rows of a unit beyond
        those of the ``m``-th largest are left out by a seeded draw (the size rule). The unit
        used, how it was found and what was withheld are in
        ``manifest.diagnostics["privacy_unit"]``. Not differential privacy.
    """

    def __init__(self, policy: str | DisclosurePolicySpec | None = "standard", *,
                 sealed_fraction: float = 0.3, seed: int = 0,
                 overrides: dict[str, dict[str, Any]] | None = None,
                 constraints: Iterable[str | Mapping[str, Any] | ConstraintSpec] | None = None,
                 derived: Mapping[str, str] | None = None,
                 joint: str | None = None, name: str = "dataset",
                 max_pairs: int = 200, suggest_constraints: bool = True,
                 temporal: str | Mapping[str, Any] | Any | None = None,
                 suggest_temporal: bool = True,
                 structure: str = "auto",
                 entities: Mapping[str, Iterable[str]] | None = None,
                 joint_options: Mapping[str, Any] | None = None,
                 effort: str = DEFAULT_EFFORT,
                 coordinates: str | Iterable[tuple[str, str]] = "auto",
                 rare_stand_ins: str = "expand",
                 email_domains: str = "replace", copies: str = "auto",
                 row_limit: int | None | str = "default",
                 progress: ProgressCallback | None = None,
                 quality: str = "auto",
                 privacy_unit: str | Iterable[str] | None = None) -> None:
        from ectype.profiling.pseudonym import RARE_STAND_INS
        from ectype.profiling.structure import MODES

        if structure not in MODES:
            raise ValueError(f"structure must be one of {list(MODES)}, got {structure!r}")
        if entities and structure == "off":
            raise ValueError("entities= declares entity groups, which structure='off' "
                             "disables; use structure='confirmed' or 'auto'")
        self.entities = {str(k): [str(a) for a in v] for k, v in (entities or {}).items()}
        self.coordinates: str | list[tuple[str, str]]
        if isinstance(coordinates, str):
            if coordinates not in ("auto", "off"):
                raise ValueError(f"coordinates must be 'auto', 'off' or a list of (latitude, "
                                 f"longitude) pairs, got {coordinates!r}")
            self.coordinates = coordinates
        else:
            pairs = [tuple(str(c) for c in p) for p in coordinates]
            if any(len(p) != 2 for p in pairs):
                raise ValueError("coordinates= takes (latitude, longitude) pairs")
            if pairs and structure == "off":
                raise ValueError("coordinates= declares coordinate pairs, which structure='off' "
                                 "disables; use structure='confirmed' or 'auto'")
            self.coordinates = [(p[0], p[1]) for p in pairs]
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
        from ectype.temporal.suggest import as_option
        self.temporal = as_option(temporal)
        self.suggest_temporal = bool(suggest_temporal)
        self.structure = structure
        if rare_stand_ins not in RARE_STAND_INS:
            raise ValueError(f"rare_stand_ins must be one of {list(RARE_STAND_INS)}, got "
                             f"{rare_stand_ins!r}")
        self.rare_stand_ins = rare_stand_ins
        if email_domains not in ("providers", "replace"):
            raise ValueError(f"email_domains must be 'providers' or 'replace', got "
                             f"{email_domains!r}")
        self.email_domains = email_domains
        if not (row_limit == "default" or row_limit is None
                or (isinstance(row_limit, int) and not isinstance(row_limit, bool)
                    and row_limit >= 2)):
            raise ValueError(f"row_limit must be 'default', None or an integer of at least 2, "
                             f"got {row_limit!r}")
        self.row_limit = row_limit
        self.progress = progress
        if copies not in ("auto", "off"):
            raise ValueError(f"copies must be 'auto' or 'off', got {copies!r}")
        self.copies = copies
        if quality not in ("auto", "off"):
            raise ValueError(f"quality must be 'auto' or 'off', got {quality!r}")
        self.quality = quality
        from ectype.fingerprint.levels import counts_units, unit_level
        from ectype.fingerprint.support import resolve_unit_option
        self.privacy_unit = resolve_unit_option(
            privacy_unit if privacy_unit is None or isinstance(privacy_unit, str)
            else list(privacy_unit))
        if self.privacy_unit and not counts_units(str(self.policy.profile)):
            names = ", ".join(repr(n) for n in self.privacy_unit)
            level = unit_level()
            raise ValueError(
                f"privacy_unit={names} names the entity to protect, but the level "
                f"{self.policy.profile!r} counts rows; level {level!r} counts distinct "
                f"entities (policy={level!r}, CLI --policy {level}), and 'strict' does too "
                f"with a minimum of 20")

    def config(self) -> dict[str, Any]:
        cfg = self._config()
        if not self.suggest_temporal:
            # (only when not the default, so fingerprints written before ADR-0020 keep their
            # configuration hash)
            cfg["suggest_temporal"] = False
        return cfg

    def _config(self) -> dict[str, Any]:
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
            # (only when not the default, so that the configuration of a fit without it is
            # what it was before ADR-0017)
            **({"coordinates": self.coordinates if isinstance(self.coordinates, str)
                else [list(p) for p in self.coordinates]}
               if self.coordinates != "auto" else {}),
            # (recorded only when not the default, so fingerprints of default fits keep the
            # configuration hash they had before the option existed)
            **({"rare_stand_ins": self.rare_stand_ins}
               if self.rare_stand_ins != "expand" else {}),
            **({"email_domains": self.email_domains}
               if self.email_domains != "replace" else {}),
            # (near-copies, ADR-0021: recorded only when turned off)
            **({"copies": self.copies} if self.copies != "auto" else {}),
            **({"row_limit": self.row_limit} if self.row_limit != "default" else {}),
            # (the data quality analysis, ADR-0027: recorded only when turned off)
            **({"quality": self.quality} if self.quality != "auto" else {}),
            # (the privacy unit, ADR-0029: recorded only when a column is declared)
            **({"privacy_unit": self.privacy_unit} if self.privacy_unit else {}),
        }

    # ---------------------------------------------------------------------------------------
    def _declared(self) -> set[str]:
        """The columns a declaration of this profiler names (``overrides``, ``derived``,
        ``coordinates``, ``temporal``, ``entities``)."""
        named = {*self.overrides, *self.derived, *self.entities,
                 *(a for attrs in self.entities.values() for a in attrs)}
        if not isinstance(self.coordinates, str):
            named.update(c for pair in self.coordinates for c in pair)
        if isinstance(self.temporal, Mapping):
            named.update(str(self.temporal[k]) for k in ("time_col", "entity_col")
                         if self.temporal.get(k))
            named.update(str(c) for c in self.temporal.get("value_cols") or [])
        return named

    def fit(self, data: Any, *, keep_fit_state: bool = False) -> Fingerprint:
        """Fit the fingerprint. ``keep_fit_state=True`` (for ``privacy.audit_support``) also
        hands over, on ``fp.fit_state``, what the chain copula's trees were fitted on (the
        binned predictors, the cells, the rows used); nothing stored changes."""
        self._withheld: list[str] = []
        self._sampled: list[str] = []
        from ectype.profiling import tolerance
        # fewer rows than the policy's minimum that break a relationship are none
        # (ADR-0031)
        token = tolerance.MINIMUM.set(count_minimum(self.policy))
        try:
            try:
                return self._fit(data, keep_fit_state=keep_fit_state)
            finally:
                tolerance.MINIMUM.reset(token)
        except (ProfilingError, ValueError, TypeError) as exc:
            # a failure after the fit warned about withheld columns that a declaration names:
            # the message as it was, then that condition (the fit cannot know the cause)
            named = [c for c in [*self._withheld, *self._sampled] if c in self._declared()]
            if not named:
                raise
            m = max(1, int(self.policy.min_category_support), int(self.policy.rare_cell_min))
            cols = ", ".join(map(repr, named))
            one = len(named) == 1
            old = str(exc)
            fitted = ("it is fitted as an empty column" if one
                      else "they are fitted as empty columns")
            try:
                err = type(exc)(
                    f"{old}{'' if old.endswith('.') else '.'} Column{'' if one else 's'} "
                    f"{cols} hold{'s' if one else ''} a value in fewer than {m} rows, the "
                    f"minimum of the {self.policy.profile!r} policy: "
                    f"{'its' if one else 'their'} values are withheld and {fitted}"
                    f", and a declaration names {'it' if one else 'them'}. If the fit fails "
                    f"for that reason, remove the declaration for column{'' if one else 's'} "
                    f"{cols}, or fit under the 'research' policy, which keeps every value")
            except Exception:  # noqa: BLE001 (a type that takes more than a message)
                err = None
            if err is None:
                raise
            raise err from exc

    def _fit(self, data: Any, *, conditioning: Iterable[str] = (),
             scores: Iterable[str] = (),
             units: np.ndarray | None = None, keep_fit_state: bool = False,
             targets: bool = True, _size_round: int = 0) -> Fingerprint:
        """:meth:`fit`, and the internal entry point that fits a frame with *conditioning
        columns* (ADR-0030): columns that are given at generation and never drawn (the
        inputs of a panel fill). They lead the chain copula's order with their missingness
        indicators (``joint="chain_copula"`` only), their trees are stored as stumps, no
        structural step computes, redraws or moves one (each may be a base: functions,
        transforms, orderings, copies and ratio families take them as an input only; sums,
        entity groups, coordinate pairs, calendars and times of day leave them out), and
        their conditional categorical forest is learned apart from the other columns'. The
        fitted joint is checked to have them as the first columns of its order. The
        simulations that draw from the model without its inputs are skipped in such a fit:
        no calendar kernel and no time-of-day map is detected or fitted, and the check of
        entity groups against model draws is not made (ADR-0030, ruling 4).

        ``units`` (internal, for a panel fill): one unit code per row of ``data``; the fit
        then counts these units, through the support layer of ADR-0029, at every level whose
        minimum is above 1, whatever the level counts otherwise (the panel's entity of a
        fill, ADR-0030). ``scores`` (internal, for a panel fill): conditioning columns that
        hold normal scores of a quantity modelled elsewhere (an entity's level or attribute,
        whose distribution the entity component stores, one row per entity): their marginal
        is the data-free standard normal and their bounds are not stored, so nothing of
        their values is stored here. ``targets=False`` (internal, for the components of a
        panel fill, which store neither targets nor diagnostics): the calibration and sealed
        targets and the association diagnostics are not measured, unless the joint model is
        chosen by them (``joint="auto"``); the model is the same. Without ``conditioning``,
        ``scores``, ``units`` and ``targets`` this is :meth:`fit`, byte for byte."""
        from ectype.budget import estimate_seconds
        from ectype.budget import plan as plan_budget
        from ectype.fingerprint import expressions
        from ectype.fingerprint.targets import build_targets
        from ectype.io.values import numeric_rule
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
            whole_values,
        )
        from ectype.profiling.univariate import fit_categorical, fit_marginal, marginal_note

        step = _Steps(self.progress)
        if isinstance(data, (str, os.PathLike)):
            step("reading the table")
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
        as_read = df
        # a column with fewer filled cells than the policy's minimum (beside empty cells, or one
        # value only) is fitted as empty: its few values are withheld here, before anything
        # below reads the table
        withheld = lone_columns(df, policy)
        df = _emptied(df, withheld)
        # the source frame as read, for the data quality analysis (ADR-0027): every row, before
        # pseudonyms, reference keys and parsed numbers; only counts are kept from it
        source = df
        # fewer empty cells than the policy minimum are stored as none (ADR-0031)
        df, self._withheld_cells = withhold_rare_empty_cells(df, policy, self.seed)

        overrides = dict(self.overrides)
        for col in self.derived:
            if col in df.columns:
                overrides.setdefault(col, {})["role"] = Role.DERIVED.value
        # The budget (ADR-0024), decided from the size of the table and the effort level
        # only. (A temporal section models every series in full: no row limit.)
        budget = plan_budget(df.height, df.width, self.effort,
                             limit=None if self.temporal else self.row_limit)
        step.size(df.height, df.width, budget.fit_rows,
                  estimate_seconds(df.height, df.width, self.effort,
                                   None if self.joint == "auto" else self.joint,
                                   row_limit=budget.row_limit))
        step("column types")
        # (the temporal pipeline has entity keys of its own: no reference keys by default)
        columns = profile_structure(df, policy=policy, overrides=overrides or None,
                                    references=not self.temporal)
        # Numbers written as text whose other cells are missing-value tokens: a column that
        # holds fewer numbers than the minimum is emptied too, and the types profiled once more
        # (each column's type is read from its own cells only: no other column changes)
        texts = lone_columns(df, policy, columns)
        if texts:
            withheld += texts
            df = source = _emptied(df, texts)
            columns = profile_structure(df, policy=policy, overrides=overrides or None,
                                        references=not self.temporal)
        # Numbers beside one missing-value text in a column read as categories: fewer numbers
        # than the minimum take that text, and the types are profiled once more
        if (placed := _numbers_to_placeholder(df, policy, columns)) is not df:
            df = source = placed
            columns = profile_structure(df, policy=policy, overrides=overrides or None,
                                        references=not self.temporal)
        # A column the schema reads as whole holds whole values (ADR-0031): the fewer than the
        # minimum of rows with a fraction are made whole here, as the final schema was
        # profiled, before any later reader sees them (the quality analysis reads the source
        # as it was read).
        df = whole_values(df, columns, policy)
        given = _conditioning(self, [str(c) for c in conditioning], columns)
        scored = {str(c) for c in scores}
        if scored - set(given):
            raise ProfilingError(f"score columns must be conditioning columns: "
                                 f"{sorted(scored - set(given))}")
        # Panels and series (ADR-0020): looked for on the source frame (a key that is later
        # pseudonymised or rewritten as a reference still names the entity); only column
        # names, counts and test statistics are kept, and only as suggestions.
        temporal_found: dict[str, Any] | None = None
        if self.suggest_temporal and not self.temporal:
            from ectype.temporal.suggest import suggest_temporal
            temporal_found = suggest_temporal(df, columns, policy, seed=self.seed)
        suggested_on = columns      # (the types the suggestions were looked for with)
        # The privacy unit (ADR-0029): the entities the level counts (declared, reference
        # keys, a confirmed panel's entity; at strict also a suggested one), on the frame as
        # read, before keys are rewritten or values pseudonymised; its codes follow the rows
        # from here on. A level that counts rows has none.
        columns, support = _privacy_unit(df, columns, policy, self.privacy_unit, self.temporal,
                                         temporal_found)
        unit_keys = None if units is None else [pl.Series(FILL_UNIT, np.asarray(units))]
        if units is not None:
            support = _forced_units(policy, units, df.height)
        if support.counts_units and _size_round < 4:
            # The size rule (ADR-0029): a unit's size is a value like any other. The rows of a
            # unit beyond c, the rows of the m-th largest unit, are left out by a seeded draw
            # here, before anything is learned, and the fit starts again on the rows kept: it
            # is then, bit for bit, the fit of the table in which those units hold c rows.
            from ectype.fingerprint.support import size_trim

            keep = size_trim(support.units, support.minimum, self.seed,
                             keys=unit_keys if unit_keys is not None
                             else [df.get_column(c) for c in support.info.columns],
                             times=_time_order(df, columns, self.temporal))
            if not keep.all():
                trimmed = self._fit(as_read.filter(pl.Series(keep)), conditioning=given,
                                    scores=sorted(scored),
                                    units=None if units is None
                                    else np.asarray(units)[keep],
                                    keep_fit_state=keep_fit_state, targets=targets,
                                    _size_round=_size_round + 1)
                # What the rule left out, told to the caller (who owns the table) on the
                # console and on the returned object, never stored in the file: two stored
                # numbers must not differ by one unit's size.
                left = int((~keep).sum())
                units_cut = int(sum(np.unique(support.units[~keep, j]).size
                                    for j in range(support.units.shape[1])))
                prior = getattr(trimmed, "size_rule", None) or {}
                told = {"rows_left_out": left + int(prior.get("rows_left_out", 0)),
                        "units_trimmed": max(units_cut, int(prior.get("units_trimmed", 0)))}
                vars(trimmed)["size_rule"] = told       # (on the object, never in the file)
                if _size_round == 0:
                    import warnings as _warnings
                    _warnings.warn(
                        f"the size rule left out {told['rows_left_out']} rows of "
                        f"{told['units_trimmed']} privacy unit(s) with more rows than the "
                        f"{support.minimum}th largest (ADR-0029); this is not stored in the "
                        f"fingerprint, whose row count is the rows the fit kept",
                        UserWarning, stacklevel=2)
                state = getattr(trimmed, "fit_state", None)
                if keep_fit_state and isinstance(state, dict):
                    # (for the audit: which of the rows given were kept, composed over rounds)
                    inner = state.get("kept_rows")
                    if inner is not None:
                        kept_at = np.flatnonzero(keep)
                        keep = np.zeros(keep.size, dtype=bool)
                        keep[kept_at[np.asarray(inner)]] = True
                    state["kept_rows"] = keep
                return trimmed
        # A column that fewer privacy units than the minimum hold a value of is fitted as empty,
        # as one held by fewer rows is (ADR-0031's lone columns, in units)
        if lone_units := _lone_in_units(df, columns, support, given):
            df, source = (_emptied(f, lone_units) for f in (df, source))
            retyped = {c.name: c for c in profile_structure(
                df.select(lone_units), policy=policy,
                overrides={c: v for c, v in overrides.items() if c in lone_units} or None,
                references=not self.temporal)}
            columns = [retyped.get(c.name, c) for c in columns]
            warnings.warn(f"column(s) {', '.join(map(repr, lone_units))} hold a value in rows of "
                          f"fewer than {support.count_minimum} privacy units, the minimum of the "
                          f"{policy.profile!r} policy: their values are left out of the "
                          f"fingerprint and the columns are generated empty (ADR-0029)",
                          UserWarning, stacklevel=3)
        # Pseudonym columns (ADR-0010): their labels become stand-in tokens here, before
        # anything is fitted, so no later stage sees (or can store) a source label.
        from ectype.profiling.pseudonym import pseudonymise
        pools: dict[str, dict[str, Any]] = {}
        df, columns, pseudonyms = pseudonymise(df, columns, policy, self.seed,
                                               rare_stand_ins=self.rare_stand_ins, pools=pools,
                                               support=support)
        # Reference keys (ADR-0013): each key becomes the number of rows that share it, here,
        # so the model, the targets and the diagnostics never see (or store) a key value.
        from ectype.profiling.reference import rewrite_references
        df, columns, references = rewrite_references(df, columns, policy, self.seed)
        by_name = {c.name: c for c in columns}
        # Numeric strings ("12.5", "N/A", "40%") are modeled as numbers: parse them once here
        # so every later stage (marginals, encoder, targets, constraints) sees the numbers.
        parsed = [parse_numeric_strings(df[c.name], c.pattern) for c in columns
                  if numeric_rule(c.pattern) in NUMERIC_PATTERNS
                  and df[c.name].dtype == pl.String]
        if parsed:
            df = df.with_columns(parsed)
        # Dates written as whole numbers (YYYYMMDD, ADR-0022) are modeled as dates: every later
        # stage sees a date, and the codec writes generated days back as such numbers.
        from ectype.io.values import date_number_days, is_date_number_column
        numbered = [c.name for c in columns if is_date_number_column(c)
                    and df[c.name].dtype != pl.Date]
        if numbered:
            df = df.with_columns([
                pl.Series(c, date_number_days(df[c].cast(pl.Float64, strict=False)
                                              .fill_null(np.nan).to_numpy()))
                .fill_nan(None).cast(pl.Int32).cast(pl.Date) for c in numbered])
        # The schema's bounds and written forms under privacy units (ADR-0029)
        if support.counts_units:
            columns = _unit_schema(columns, df, source, support, policy)
            by_name = {c.name: c for c in columns}
        # Identifiers and constants are learned from every row (a regenerated identifier must
        # never equal a source value); every statistic below from the budget's rows.
        full = df
        sampled: list[str] = []
        support_full = support
        if budget.limited:
            step("sampling rows")
            from ectype.budget import sample_index
            if count_minimum(policy) > 1:
                # a column the rule makes a constant (its other values held by fewer than the
                # minimum of rows) holds that constant in every filled cell before the sample
                # is drawn: the sample's order is a hash of the rows' cells, and the values
                # that are none must not order it (ADR-0031)
                full = df = _constants_as_stored(df, columns)
            picked = sample_index(df, budget.fit_rows, self.seed)
            df, support = df[picked], support_full.take(picked)
            # the rule once more, on the rows the models are fitted from: a feature column with
            # too few filled cells among them is emptied (in the sample, in every row and in
            # the source frame) and its type profiled again as that of an empty column (each
            # column's type is read from its own cells only). The sample is then drawn again
            # from the emptied rows, as for the table with those columns empty from the start
            # (the order of the sampled rows is a hash of their values, the emptied cells
            # among them), until no further column is emptied.
            again: dict[str, ColumnSchema] = {}
            while more := [*(few_rows := lone_columns(full, policy, columns, sample=df)),
                           *(c for c in _lone_in_units(df, columns, support, given)
                             if c not in few_rows)]:
                sampled += more
                full, source = (_emptied(f, more) for f in (full, source))
                picked = sample_index(full, budget.fit_rows, self.seed)
                df, support = full[picked], support_full.take(picked)
                again.update({c.name: c for c in profile_structure(
                    full.select(more), policy=policy,
                    overrides={c: v for c, v in overrides.items() if c in more} or None,
                    references=not self.temporal)})
                columns = [again.get(c.name, c) for c in columns]
            if sampled:
                by_name = {c.name: c for c in columns}
                # the series and panels were looked for on every row, with these columns
                # still filled: looked for again, on the source frame as emptied
                if temporal_found is not None:
                    from ectype.temporal.suggest import suggest_temporal
                    temporal_found = suggest_temporal(
                        source, [again.get(c.name, c) for c in suggested_on], policy,
                        seed=self.seed)
        if withheld or sampled:
            # a declaration that now applies to an emptied column is named in the warning
            declared = [c for c in [*withheld, *sampled] if c in self._declared()]
            ids = [c for c in declared if self.overrides.get(c, {}).get("role") == "identifier"
                   and (source[c].dtype.is_float() or source[c].dtype.is_temporal())]
            note = "".join(
                f". The declaration for column {c!r} now applies to an empty column"
                + (", and an identifier of numbers or dates cannot be generated from it: "
                   "remove the declaration or fit under the 'research' policy"
                   if c in ids else "") for c in declared)
            _warn_lone_columns(withheld, full.width, policy, stacklevel=3, sampled=sampled,
                               fit_rows=df.height, note=note)
            # (from here on a failure may concern these columns: fit's message says so)
            self._withheld, self._sampled = list(withheld), list(sampled)
        step("structure")
        # (ADR-0029) components that are not counted in units exactly run under the bounded
        # policy: both minima times the rows of the largest unit, so whatever they store
        # stands for the minimum of units; the policy itself when rows count
        bounded = support_full.bounded_policy()

        # Coordinate pairs (ADR-0017): latitude and longitude are modelled as one place, a
        # hidden column that names a cell of a tiling of the points. Found here, before any
        # other structure, which leaves the two columns alone.
        store = ArrayStore()
        from ectype.profiling.coordinates import CoordinatePlan, plan_coordinates
        from ectype.profiling.coordinates import note as coordinate_note
        coord_plan = CoordinatePlan()
        if self.coordinates != "off" and not self.temporal and self.structure != "off":
            coord_plan = plan_coordinates(
                df, columns, bounded, store, mode=self.structure,
                declared=None if isinstance(self.coordinates, str) else self.coordinates,
                exclude=[*self.derived, *references, *given])
        paired = set(coord_plan.columns)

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
            found, functions_diag = detect_functions(df, columns, bounded,
                                                     exclude=[*self.derived, *references,
                                                              *paired], not_targets=given)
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
                                    exclude=[*self.derived, *functions, *paired, *given],
                                    seed=self.seed,
                                    joint=DEFAULT_JOINT if self.joint == "auto" else self.joint)
        # Columns that are another column times a factor of their own (replicate weights,
        # ADR-0023): modelled through their ratio to that column, a hidden column in their
        # place, and computed after decoding like the parts of a sum. With the chain copula,
        # whose order and trees see the ratio's clusters; a parametric copula has no use for it.
        ratios_diag: dict[str, Any] | None = None
        fitted_joint = (EFFORTS[self.effort][0] if self.joint == "auto" else self.joint)
        if self.structure == "auto" and fitted_joint == "chain_copula":
            from ectype.profiling.ratios import plan_ratios
            from ectype.profiling.sums import sum_columns as _sum_columns
            ratio_specs, ratios_diag = plan_ratios(
                df, columns, policy, mode=self.structure,
                exclude=[*self.derived, *functions, *paired, *references,
                         *_sum_columns(sums)], seed=self.seed, not_targets=given)
            sums = [*sums, *ratio_specs]
            for rec in ratios_diag["applied"]:
                note = (f"modelled as {rec['base']!r} times a ratio of its own, a hidden column "
                        f"(replicate family of {len(rec['members'])}, ADR-0023)")
                columns = [c.model_copy(update={"notes": [*c.notes, note]})
                           if c.name in rec["members"] else c for c in columns]
            by_name = {c.name: c for c in columns}
        summed = {*computed_columns(sums), *scaled_columns(sums)}
        # (the share of source rows that break an adopted sum goes into the columns' notes)
        sum_notes = sums_diag.pop("notes", {})
        if sum_notes:
            columns = [c.model_copy(update={"notes": [*c.notes, sum_notes[c.name]]})
                       if c.name in sum_notes else c for c in columns]
            by_name = {c.name: c for c in columns}
        # Date columns whose rows are not spread evenly over the week (ADR-0012). Detected
        # here, on the source; their kernels are fitted below, on rows drawn from the model.
        # Timestamps that take a few values, each held by many rows (ADR-0022), are a set of
        # exact values: no calendar or time of day moves them off it.
        from ectype.profiling.univariate import few_valued_times
        few_times = {c.name for c in features if c.logical_type == LogicalType.DATETIME
                     and c.name not in summed and c.name not in paired
                     and few_valued_times(column_to_values(df[c.name], c), c, policy, support)}
        weekly: dict[str, np.ndarray] = {}
        calendars_diag: dict[str, Any] | None = None
        if self.structure == "auto" and not given:
            from ectype.profiling.calendar import detect_calendars
            weekly, calendars_diag = detect_calendars(
                df, [c for c in features if c.name not in summed and c.name not in paired
                     and c.name not in few_times and c.name not in given],
                bounded)
        calendars: list[CalendarSpec] = []
        # Timestamps whose time of day has structure (ADR-0018): a step, heaping, the shape
        # of the day. Detected here, on the source; their maps are fitted below, on rows drawn
        # from the model.
        intraday_found: dict[str, Any] = {}
        intraday_diag: dict[str, Any] | None = None
        if self.structure == "auto" and not given:
            from ectype.profiling.intraday import detect_intraday
            intraday_found, intraday_diag = detect_intraday(
                df, [c for c in features if c.name not in summed and c.name not in few_times
                     and c.name not in given],
                bounded)
        intraday: list[IntradaySpec] = []
        if intraday_diag is not None and intraday_diag["not_selected"]:
            from ectype.profiling.intraday import zone_note
            zoned = {r["column"] for r in intraday_diag["not_selected"] if "time_zone" in r}
            columns = [c.model_copy(update={"notes": [*c.notes, zone_note(c)]})
                       if c.name in zoned else c for c in columns]
            by_name = {c.name: c for c in columns}

        # Suggestions first: auto-mode structure acts on them (the screening itself is the
        # same as before, on the same frame).
        suggestions: list[SuggestedConstraint] = []
        if self.suggest_constraints:
            from ectype.profiling.constraints import suggest_constraints
            # all of them for the structure below; the manifest keeps the strongest
            # MAX_SUGGESTIONS, as before
            suggestions = suggest_constraints(df, columns, bounded, seed=self.seed, limit=None)
        # Structural transforms and the working frame the models are fitted on: each
        # difference target is replaced by its hidden latent, identity targets are derived.
        from ectype.profiling.structure import (
            StructuredEncoder,
            has_latent,
            latent_schema,
            plan_structure,
            working_frame,
        )
        # (a computed column takes no part in a transform or an ordering)
        plannable = [c.model_copy(update={"role": Role.DERIVED})
                     if c.name in functions or c.name in summed or c.name in paired else c
                     for c in columns]
        structure = plan_structure(
            df, plannable, policy, self.constraints,
            suggestions if self.suggest_constraints else None, mode=self.structure,
            seed=self.seed, not_targets=given)
        transforms, orderings = structure.transforms, structure.orderings
        structure_diag = structure.diagnostics
        if structure.notes:               # orderings modeled with their out-of-order rows
            columns = [c.model_copy(update={"notes": [*c.notes, structure.notes[c.name]]})
                       if c.name in structure.notes else c for c in columns]
            by_name = {c.name: c for c in columns}
        # Copies and near-copies (ADR-0021): a column that is another one (or the same value
        # in another unit, or rounded) on most rows. One that holds by the dirty-row rule is
        # computed like a function; one that differs on more rows is a ``copy`` transform
        # whose hidden latent models when and how it differs. Planned after the relationships
        # that hold on every row, which keep their columns.
        copies_diag: dict[str, Any] | None = None
        found_copies: list[Any] = []
        if self.structure == "auto" and self.copies == "auto":
            from ectype.profiling.copies import detect_copies
            from ectype.profiling.sums import sum_columns as _sum_columns
            # A signed difference (an ordering a few rows break, ADR-0015) guarantees nothing:
            # it is a dependence model of its target, like a near-copy, and gives way to a
            # copy of that target from another column. A copy of its own base it already
            # models (its gap is zero on those rows), so that pair keeps the difference. Every
            # other transform or ordering keeps its target.
            soft = {t.target: t for t in transforms
                    if t.kind == "difference" and t.params.get("signed") is True}
            claimed = {*(t.target for t in transforms if t.target not in soft),
                       *(o.target for o in orderings)}
            used = {*(c for t in transforms for c in t.inputs),
                    *(c for o in orderings for c in (*o.lower, *o.upper))}
            found_copies, copies_diag = detect_copies(
                df, columns, policy,
                exclude=[*self.derived, *references, *functions, *_sum_columns(sums)],
                not_targets=sorted({*claimed, *given}), inputs=sorted(used),
                edges={**{o.target: [*o.lower, *o.upper] for o in orderings},
                       **{t.target: list(t.inputs) for t in transforms}},
                modeled_pairs={(t.inputs[0], t.target): (
                    f"{t.target!r} is a signed difference from {t.inputs[0]!r}, whose gap is "
                    f"zero on the rows where it is a copy") for t in soft.values()},
                seed=self.seed)
            replaced = {cp.column for cp in found_copies if cp.column in soft}
            if replaced:
                transforms = [t for t in transforms if t.target not in replaced]
                for rec in structure_diag.get("applied", []):
                    if rec.get("target") in replaced:
                        rec["replaced_by"] = "copy (ADR-0021)"
                for cp in found_copies:
                    if cp.column in replaced:
                        for rec in copies_diag["applied"]:
                            if rec["column"] == cp.column:
                                rec["replaces"] = (f"signed difference from "
                                                   f"{soft[cp.column].inputs[0]!r}")
                columns = [c.model_copy(update={"notes": [
                    x for x in c.notes if x != structure.notes.get(c.name)]})
                    if c.name in replaced else c for c in columns]
            if found_copies:
                copy_notes = {cp.column: cp.note(policy) for cp in found_copies}
                columns = [c.model_copy(update={"notes": [*c.notes, copy_notes[c.name]]})
                           if c.name in copy_notes else c for c in columns]
                by_name = {c.name: c for c in columns}
                for cp in found_copies:
                    if cp.computed:
                        functions[cp.column] = cp.expression
                    else:
                        transforms = [*transforms, cp.transform()]
                    weekly.pop(cp.column, None)       # a copy follows its base's calendar
                features = [c for c in features if c.name not in functions]
                if calendars_diag is not None:
                    gone = {cp.column for cp in found_copies}
                    calendars_diag["applied"] = [r for r in calendars_diag["applied"]
                                                 if r["column"] not in gone]
        # Entity groups (ADR-0013): a column that is an attribute of a key column is read
        # from the key after decoding. Columns with a structure of their own stay out.
        from ectype.profiling.entity import (
            ANCHOR_MAX_LEVELS,
            CHAIN_ANCHOR_LEVELS,
            plan_entities,
        )
        from ectype.profiling.sums import sum_columns
        busy = {*functions, *references, *weekly, *intraday_found, *self.derived,
                *sum_columns(sums), *given,
                *(c for t in transforms for c in (t.target, *t.inputs)),
                *(f.base for f in found_copies),
                *(c for o in orderings for c in (o.target, *o.lower, *o.upper))}
        entity_plan = plan_entities(df, columns, bounded, mode=self.structure,
                                    declared=self.entities, exclude=sorted(busy),
                                    seed=self.seed, no_measures=sorted(paired),
                                    anchor_levels=(CHAIN_ANCHOR_LEVELS
                                                   if fitted_joint == "chain_copula"
                                                   else ANCHOR_MAX_LEVELS))
        if entity_plan:
            columns = entity_plan.annotate(columns)
            by_name = {c.name: c for c in columns}
            # a coordinate that is an attribute of an entity (a station's position on every
            # reading) keeps its group: one place per key, read from the key
            used = {*entity_plan.attributes, *entity_plan.anchors.values(),
                    *(t.key for t in entity_plan.tables)}
            coord_plan = coord_plan.drop(used, "a column of the pair is part of an entity "
                                               "group, which gives every key one location")
            paired = set(coord_plan.columns)
        # Relationships the auto detectors find that this fit does not model (ADR-0025):
        # recorded so that validate can say how often generated rows keep them
        not_modelled: list[dict[str, Any]] = []
        if self.structure != "auto":
            from ectype.profiling.constraints import MAX_SUGGESTIONS
            from ectype.profiling.unmodelled import found_not_modelled
            not_modelled = found_not_modelled(
                df, columns, policy, constraints=self.constraints,
                # the 50 the manifest keeps (ADR-0023 hands the planner all of them; the
                # list of what is not modelled stays as bounded as the stored suggestions)
                suggestions=(suggestions[:MAX_SUGGESTIONS] if self.suggest_constraints
                             else None),
                exclude=[*self.derived, *references, *paired], seed=self.seed,
                joint=DEFAULT_JOINT if self.joint == "auto" else self.joint, sums=sums,
                entities=entity_plan.tables, transforms=transforms, orderings=orderings,
                functions=list(functions))
        if coord_plan.tables:
            notes_c = {}
            for t, rec in zip(coord_plan.tables, coord_plan.diagnostics["applied"]):
                notes_c[t.spec.latitude] = coordinate_note(rec, t.spec.longitude, policy)
                notes_c[t.spec.longitude] = coordinate_note(rec, t.spec.latitude, policy)
            columns = [c.model_copy(update={"notes": [*c.notes, notes_c[c.name]]})
                       if c.name in notes_c else c for c in columns]
            by_name = {c.name: c for c in columns}
        working = sums_working(working_frame(df, features, transforms, bounded, seed=self.seed),
                               df, sums, by_name, seed=self.seed)
        if coord_plan.tables:
            from ectype.profiling.coordinates import working as coordinates_working
            from ectype.profiling.structure import WorkingFrame
            c_frame, c_encoded, c_columns = coordinates_working(
                working.frame, working.encoded, working.columns, df, coord_plan, self.seed)
            working = WorkingFrame(c_frame, c_encoded, c_columns, working.clamped)
        work, modeled = working.frame, working.columns
        from ectype.profiling.coordinates import place_schema
        hidden = {**{latent_schema(t, by_name).name: latent_schema(t, by_name)
                     for t in transforms if has_latent(t)}, **share_schemas(sums),
                  **{t.spec.latent: place_schema(t.spec) for t in coord_plan.tables}}
        places = coord_plan.tables
        for rec in structure_diag["applied"]:
            # every difference transform says how many source rows it clamped, as a stored
            # count (ADR-0031): 0 for none and for fewer than the minimum, so the key's
            # presence says nothing of them
            if count_minimum(policy) <= 1:
                # research as released: only a target that clamped rows says so
                if working.clamped.get(rec.get("target", "")):
                    rec["clamped_rows"] = working.clamped[rec["target"]]
            elif rec.get("target", "") in working.clamped:
                rec["clamped_rows"] = stored_count(working.clamped[rec["target"]], df.height,
                                                   policy)

        # A constant's empty cells (ADR-0031): where its empty rows and its filled rows both
        # number at least the minimum, its empty-cell indicator is a hidden boolean column of
        # the joint model, as for any nullable column, and the generator writes the constant's
        # value where the indicator is false. Decided on every row; fitted on the model's rows.
        from ectype.profiling.structural import constant_empty_columns, empty_name, empty_schema
        from ectype.profiling.structure import WorkingFrame
        empties = [c for c in constant_empty_columns(full, columns, policy)
                   # (nor where fewer privacy units than the minimum hold either side, ADR-0029)
                   if not support_full.counts_units
                   or not (support_full.few(full.get_column(c).is_null().to_numpy())
                           or support_full.few(full.get_column(c).is_not_null().to_numpy()))]
        if empties:
            flags = [df.get_column(c).is_null().alias(empty_name(c)) for c in empties]
            extra = [empty_schema(c) for c in empties]

            def _flagged(frame: pl.DataFrame) -> pl.DataFrame:
                if frame.width == 0:
                    return pl.DataFrame(flags)
                if frame.height != df.height:
                    raise ProfilingError("internal: the working frame does not align with "
                                         "the table's rows")
                return frame.with_columns(flags)

            working = WorkingFrame(_flagged(working.frame), _flagged(working.encoded),
                                   [*working.columns, *extra], working.clamped)
            work, modeled = working.frame, working.columns
            hidden.update({s.name: s for s in extra})

        step("marginals")
        if support.counts_units and work.height != df.height:
            raise ProfilingError(f"internal: the working frame has {work.height} rows, the fit "
                                 f"{df.height}; privacy units would not be aligned")
        manifest_model_marginals: dict[str, ModelSpec] = {}
        marginals = {}
        fit_diags: dict[str, Any] = {}
        pooled: dict[str, int] = {}
        few_notes: dict[str, str] = {}
        for c in modeled:
            rng = stream(self.seed, "marginal", c.name)
            if c.logical_type in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
                model = fit_categorical(work[c.name], c, policy, support)
                diag: dict[str, Any] = {"kind": model.kind}
                # the number of pooled labels is a stored count (ADR-0031)
                n_pooled = stored_count(int(getattr(model, "n_pooled", 0) or 0),
                                        int(work[c.name].drop_nulls().len()), policy)
                if n_pooled:
                    pooled[c.name] = n_pooled
            else:
                x = column_to_values(work[c.name], c)
                filled = ~np.isnan(x)
                x = x[filled]
                if x.size == 0:
                    raise ProfilingError(f"column {c.name!r} has no non-null values to model")
                if c.name in scored:
                    from ectype.models.marginals import SummaryMarginal
                    model, diag = SummaryMarginal(0.0, 1.0), {"kind": "summary",
                                                              "given": "normal score"}
                else:
                    model, diag = fit_marginal(x, c, policy, rng, filled=filled,
                                               support=support.take(filled))
            marginals[c.name] = model
            manifest_model_marginals[c.name] = model.to_spec(store, f"marginal.{c.name}")
            fit_diags[c.name] = diag
            note_ = marginal_note(diag, policy) if c.name in by_name else None
            merged = (merged_values_note(work[c.name], c, model, policy, support)
                      if c.name in by_name else None)
            if note_ or merged:
                few_notes[c.name] = "; ".join(x for x in (note_, merged) if x)
        if few_notes:
            columns = [c.model_copy(update={"notes": [*c.notes, few_notes[c.name]]})
                       if c.name in few_notes else c for c in columns]
            by_name = {c.name: c for c in columns}

        manifest_encodings: dict[str, ModelSpec] = {}
        manifest_missing: dict[str, ModelSpec] = {}
        joint_spec = None
        joint_diag_out: dict[str, Any] | None = None
        calibration: TargetSet | None = None
        sealed: TargetSet | None = None
        if modeled:
            step("encoding")
            # the latent scores see the most extreme values by rank only (ADR-0031)
            # (and those of the most extreme privacy units, where units count)
            feat_df = _ranked_frame(working.encoded.select([c.name for c in modeled]),
                                    modeled, policy, support)
            encoder = MixedEncoder.fit(feat_df, modeled, marginals, policy,
                                       stream(self.seed, "encoder"), separate=given,
                                       support=support)
            z = encoder.encode(feat_df, stream(self.seed, "encode"), policy=policy,
                               support=support)
            gauss_kwargs: dict[str, Any] = {"attenuation": encoder.latent_attenuation}
            if encoder.latent_hermite is not None:
                gauss_kwargs["hermite"] = encoder.latent_hermite
            # the chain copula models tied values as atoms of the encoder's intervals (those
            # beyond a count column's m-th values merged with them, as the scores hold them),
            # and rows that copy another column through the marginals' quantile functions
            chain_kwargs: dict[str, Any] = {"atoms": encoder.fitted_atoms,
                                            "values": encoder.latent_values}
            if support.counts_units:
                # (ADR-0029) the chain's leaves, cells and blocks count privacy units
                chain_kwargs["support"] = support
            if keep_fit_state:
                chain_kwargs["keep_state"] = True
            if places:
                # every other column is drawn given where the row is (ADR-0017)
                chain_kwargs["first"] = [t.spec.latent for t in places]
                # ... and is seen by the later columns through about one bin per cell, so a
                # column that is nearly a function of the location (a ZIP code, a district)
                # can follow it at the scale of the cells
                from ectype.models.chain import DEFAULT_BINS, MAX_BINS
                chain_kwargs["column_bins"] = {
                    t.spec.latent: int(min(MAX_BINS, max(DEFAULT_BINS, t.cells.share.size)))
                    for t in places}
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
            if given:
                chain_kwargs["conditioning"] = _given_latent(given, encoder.latent_columns)
            step("joint model")
            if self.joint == "auto":
                # Choose by generated-data fidelity to the calibration targets (never the
                # sealed ones); see profiling.multivariate.select_joint_by_targets. Samples
                # are scored in the source columns: transform targets are recomputed.
                from ectype.profiling.multivariate import select_joint_by_targets
                calibration, sealed = build_targets(
                    df, columns, policy, seed=self.seed, sealed_fraction=self.sealed_fraction,
                    max_pairs=self.max_pairs, rank_only=count_minimum(policy) - 1,
                    support=support)
                decode: Any = encoder.decode
                reference = feat_df
                view: Any = encoder
                if transforms or orderings or sums or places:
                    view = StructuredEncoder(encoder, transforms, {**by_name, **hidden},
                                             orderings, sums=sums, coordinates=places)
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
                    list(calibration.targets), by_name, seed=self.seed,
                    # (ADR-0029: the candidates run under the bounded policy with a unit)
                    policy=bounded, reference=reference, fit_rng=lambda _kind: stream(self.seed, "joint"),
                    fit_kwargs={"gaussian_copula": gauss_kwargs,
                                "chain_copula": chain_kwargs})
                fit_diags["__joint_selection__"] = {"chosen": joint_kind, **dict(joint_diag)}
            else:
                joint_cls = JOINTS.get(self.joint)
                joint_kwargs = (gauss_kwargs if self.joint in ("gaussian_copula", "forest_copula")
                                else chain_kwargs if self.joint == "chain_copula"
                                else dict(self.joint_options))
                # (ADR-0029: the chain copula counts privacy units in its leaves; every other
                # model runs under the bounded policy)
                joint = joint_cls.fit(z, list(encoder.latent_columns),
                                      policy=policy if self.joint == "chain_copula" else bounded,
                                      rng=stream(self.seed, "joint"), **joint_kwargs)
                joint_kind = self.joint
                if given:
                    _check_prefix(joint, chain_kwargs["conditioning"])
            if places:
                # (ADR-0017) only the chain copula has an order to put the place first in;
                # every other model holds it as one more column of its joint density
                conditioned = joint_kind == "chain_copula"
                how = ("generated first: every other column is drawn given the place"
                       if conditioned else
                       f"modelled without conditioning: {joint_kind} has no generation order, "
                       f"so the place is one more column of its joint density and the other "
                       f"columns depend on it only as far as that model's dependence reaches")
                for rec in coord_plan.diagnostics["applied"]:
                    rec["conditioning"] = "first" if conditioned else "none"
                    rec["joint"] = joint_kind
                if not conditioned:
                    unconditioned = {c for t in places for c in (t.spec.latitude,
                                                                 t.spec.longitude)}
                    columns = [c.model_copy(update={"notes": [
                        *c.notes, f"coordinate pair {how} (ADR-0017)"]})
                        if c.name in unconditioned else c for c in columns]
                    by_name = {c.name: c for c in columns}
            joint_diag_out = _joint_diagnostics(self.joint, joint_kind, joint,
                                                self.joint_options,
                                                fit_diags.get("__joint_selection__"),
                                                effort=self.effort, named=self.joint_named)
            sampler: Any = encoder
            if transforms or orderings or sums or places:
                sampler = StructuredEncoder(encoder, transforms, {**by_name, **hidden},
                                            orderings, sums=sums, coordinates=places)

            def simulate(component: str) -> pl.DataFrame:
                """Rows drawn from the fitted model, decoded with the transforms, orderings,
                sums and coordinate pairs (no calendar, no time of day)."""
                from ectype.profiling.calendar import SIM_ROWS
                zs = np.asarray(joint.sample(SIM_ROWS, stream(self.seed, component, "joint")),
                                dtype=np.float64)
                if list(joint.columns) != list(encoder.latent_columns):
                    at = {c: j for j, c in enumerate(joint.columns)}
                    zs = zs[:, [at[c] for c in encoder.latent_columns]]
                zs = zs[np.isfinite(zs).all(axis=1)]
                out: pl.DataFrame = sampler.decode(zs)
                return out

            sim: pl.DataFrame | None = None
            if (weekly and calendars_diag is not None) or intraday_found:
                step("calendars and time of day")
            if weekly and calendars_diag is not None:
                from ectype.profiling.calendar import fit_calendars, plan_calendars
                cal_plan = plan_calendars(list(weekly), transforms, orderings,
                                          [c.name for c in features])
                sim = simulate("calendar")
                calendars, fitted = fit_calendars(
                    sim, cal_plan, weekly, by_name, policy,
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
            if intraday_found and intraday_diag is not None:
                from ectype.profiling.calendar import apply_calendars
                from ectype.profiling.intraday import fit_intraday, plan_intraday
                from ectype.profiling.intraday import note as intraday_note
                day_fit: dict[str, dict[str, Any]] = {}
                day_plan, left_out = plan_intraday(intraday_found, transforms, orderings,
                                                   [c.name for c in features], by_name)
                if day_plan:
                    if sim is None:
                        sim = simulate("intraday")
                    if calendars:
                        sim = apply_calendars(sim, calendars, by_name,
                                              stream(self.seed, "intraday", "calendar"))
                    intraday, day_fit = fit_intraday(sim, day_plan, intraday_found, by_name,
                                                     policy, stream(self.seed, "intraday",
                                                                    "fit"),
                                                     keep_day=[c.column for c in calendars])
                planned_days = {c.column for c in intraday}
                for rec in intraday_diag["applied"]:
                    rec.update(day_fit.get(rec["column"], {}))
                    if rec["column"] not in planned_days:
                        intraday_diag["not_selected"].append({
                            **rec, "reason": left_out.get(rec["column"],
                                                          "not generated by decoding")})
                intraday_diag["applied"] = [r for r in intraday_diag["applied"]
                                            if r["column"] in planned_days]
                intraday_diag["following"] = [
                    {"column": c.column, **day_fit.get(c.column, {})}
                    for c in intraday if c.column not in intraday_found]
                day_notes = {c.column: intraday_note(c, policy) for c in intraday}
                columns = [c.model_copy(update={"notes": [*c.notes, day_notes[c.name]]})
                           if day_notes.get(c.name) else c for c in columns]
                by_name = {c.name: c for c in columns}
            if entity_plan and not given:
                # the guard on the groups: rows drawn from the fitted model meet the stored
                # tables at about the source's rate (labels that do not match would not)
                from ectype.profiling.entity import check_note, check_tables
                if sim is None:
                    sim = simulate("entities")
                checks = check_tables(entity_plan.tables, df, sim, policy)
                entity_plan.diagnostics["checks"] = checks
                bad = {r["key"]: check_note(r) for r in checks if not r["ok"]}
                if bad:
                    columns = [c.model_copy(update={"notes": [*c.notes, bad[c.name]]})
                               if c.name in bad else c for c in columns]
                    by_name = {c.name: c for c in columns}
            joint_spec = joint.to_spec(store, "joint")
            manifest_encodings, manifest_missing = split_specs(encoder.to_specs(store))

        step("targets")
        identifiers: dict[str, ModelSpec] = {}
        id_notes: dict[str, list[str]] = {}
        for c in columns:
            if c.role == Role.IDENTIFIER:
                identifiers[c.name], id_notes[c.name] = _identifier_spec(
                    full, c, bounded, self.seed, self.email_domains)
        if any(id_notes.values()):
            columns = [c.model_copy(update={"notes": [*c.notes, *id_notes[c.name]]})
                       if id_notes.get(c.name) else c for c in columns]
        constants: dict[str, Any] = {}
        for c in columns:
            if c.role == Role.CONSTANT:
                v = full[c.name].drop_nulls()
                # the most frequent value: a column whose other values hold fewer rows than
                # the minimum is a constant too (ADR-0031)
                val = (v.rename("v").value_counts(sort=True, name="n")[0, 0] if v.len()
                       else None)
                if val is not None and hasattr(val, "isoformat"):
                    val = val.isoformat()
                constants[c.name] = val

        # (the target pairs and the diagnostics below measure the same pairs on the same rows)
        from ectype.profiling.bivariate import association_cache

        if not targets:
            from ectype.fingerprint.schema import TargetSet

            calibration = calibration or TargetSet(kind="calibration")
            sealed = sealed or TargetSet(kind="sealed")
        with association_cache():
            if calibration is None or sealed is None:
                calibration, sealed = build_targets(
                    df, columns, policy, seed=self.seed, sealed_fraction=self.sealed_fraction,
                    max_pairs=self.max_pairs, rank_only=count_minimum(policy) - 1,
                    support=support)
            # Diagnostics follow the same rule as the targets: rank-only values, and a label
            # pool below the minimum has no code (ADR-0031: a few rows decide no pair)
            assoc = association_matrix(_ranked_frame(df, features, policy, support), features,
                                       bounded, max_pairs=self.max_pairs) \
                if targets and len(features) > 1 else {}

        summarised = sorted(n for n, sp in manifest_model_marginals.items()
                            if sp.kind == "summary")
        summary_warning = ([f"too few rows for a policy-safe quantile grid: marginal(s) of "
                            f"{', '.join(summarised)} stored as a coarse location/scale summary "
                            f"(mean and standard deviation; shape and tails are not preserved)"]
                           if summarised else [])
        if entity_plan.shared_keys:
            warnings.warn("entity groups: " + "; ".join(entity_plan.shared_keys)
                          + ". To keep them, give each its own key before fitting (for "
                          "example the two columns joined into one), or leave the group out "
                          "(entities=, structure=\"confirmed\")", UserWarning, stacklevel=3)
        # up to 2 m - 1 rows the fourth form brings every numeric value to one value (at
        # 2 m - 1 both sides meet at the middle; ADR-0031, "Small tables"): the fit says so,
        # names the level for tables this small, and quotes no count below the minimum
        m_pol = count_minimum(policy)
        # (below m rows every column is emptied, and the fit has said so already)
        if m_pol > 1 and m_pol <= df.height < 2 * m_pol and any(
                c.logical_type in (LogicalType.CONTINUOUS, LogicalType.DISCRETE,
                                   LogicalType.DATETIME)
                and c.role in (Role.FEATURE, Role.CONSTANT) for c in columns):
            # (constants included: a value held by at least m rows)
            tiny = (f"the table has fewer than {2 * m_pol} rows: numeric and date columns "
                    f"are generated as one value each under the {policy.profile} policy (the "
                    f"most extreme values count by rank only, and no value is between them; "
                    f"ADR-0031); Profiler(policy=\"research\") (CLI --policy research) keeps "
                    f"their values for tables this small, and its fingerprint is sensitive")
            warnings.warn(tiny, UserWarning, stacklevel=3)
            summary_warning = [*summary_warning, tiny]
        # from 2 m rows on the spread is estimated from the few values between the most
        # extreme ones, and below 6 m it is understated for skewed and count columns
        # (ADR-0031, "Small tables": 0.77 to 0.86 of the source's for a skewed column)
        if m_pol > 1 and 2 * m_pol <= df.height < 6 * m_pol and any(
                c.logical_type in (LogicalType.CONTINUOUS, LogicalType.DISCRETE)
                and c.role == Role.FEATURE for c in columns):
            few = (f"the table has fewer than {6 * m_pol} rows: the spread of a numeric "
                   f"column is estimated from the few values between its most extreme ones "
                   f"(which count by rank only under the {policy.profile} policy; ADR-0031) "
                   f"and may be understated, most for skewed and count columns; "
                   f"Profiler(policy=\"research\") (CLI --policy research) keeps their values "
                   f"for tables this small, and its fingerprint is sensitive")
            warnings.warn(few, UserWarning, stacklevel=3)
            summary_warning = [*summary_warning, few]
        unit_warnings = _unit_messages(support_full, policy, temporal_found)
        diag_disclosure = DisclosureDiagnostics(
            smallest_stored_support=support.minimum,
            max_quantiles_per_row=float(policy.quantile_resolution) / max(1, df.height),
            pooled_categories=pooled,
            warnings=(["research profile: fingerprint is sensitive"] if policy.sensitive
                      else []) + ([f"small table ({df.height} rows): stored quantiles are "
                                   f"coarse by policy"] if df.height < 2000 else [])
            + summary_warning + unit_warnings,
        )

        # every column's share of empty cells under the stored-count rule (ADR-0031); the
        # row count is stored as it is
        def _stored_nulls(c: ColumnSchema) -> ColumnSchema:
            nf = stored_share(round(c.null_fraction * full.height), full.height, policy)
            if support_full.counts_units and c.name in full.columns:
                # (ADR-0029: nor by fewer privacy units than the minimum, on either side)
                gone = full.get_column(c.name).is_null().to_numpy()
                nf = 0.0 if support_full.few(gone) else 1.0 if support_full.few(~gone) else nf
            return c.model_copy(update={"null_fraction": nf, "nullable": c.nullable and nf > 0})

        # (under a minimum of 1, ``research``, the share is stored as it is, as released)
        if count_minimum(policy) > 1:
            columns = [_stored_nulls(c) if c.null_fraction > 0 else c for c in columns]
        # an exact n_unique counts the rare values one by one: stored as kept values plus a
        # stored count of the rarer ones (a coarsened n_unique of a wide column stays as it is)
        if count_minimum(policy) > 1:
            from ectype.profiling.structural import CATEGORICAL_MAX_LEVELS, _coarse_n_unique
            fixed = []
            for c in columns:
                if c.n_unique is not None and c.name in full.columns:
                    mg = marginals.get(c.name)
                    labels = getattr(mg, "labels", None)
                    probs = getattr(mg, "probs", None)
                    kept = (None if labels is None or probs is None or c.logical_type not in
                            (LogicalType.CATEGORICAL, LogicalType.BOOLEAN)
                            else int(sum(1 for x, q in zip(labels, probs)
                                         if str(x) != OTHER and q > 0)))
                    # of the values by rank only for numbers and dates (ADR-0031)
                    k = stored_distinct(_ranked_frame(full.select(c.name), [c], policy,
                                                      support_full)
                                        .get_column(c.name), policy, kept, support_full)
                    if c.n_unique > CATEGORICAL_MAX_LEVELS:          # as coarse as before
                        k = _coarse_n_unique(k, policy)
                    c = c.model_copy(update={"n_unique": k})
                fixed.append(c)
            columns = fixed
        cfg = self.config()
        if scored:
            columns = [c.model_copy(update={"min_value": None, "max_value": None})
                       if c.name in scored else c for c in columns]
        manifest = Manifest(
            dataset=DatasetInfo(name=self.name, source_records=full.height,
                                source_columns=full.width),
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
        manifest.model.intraday = list(intraday)
        manifest.model.entities = entity_plan.specs(store)
        manifest.model.references = dict(references)
        manifest.model.sums = list(sums)
        manifest.model.coordinates = coord_plan.specs
        manifest.model.stand_ins = _stand_in_specs(pools, manifest.model.entities,
                                                   set(manifest_model_marginals), store)
        manifest.model.date_numbers = [c.name for c in columns if is_date_number_column(c)]
        manifest.model.column_order = [c.name for c in columns if c.role != Role.EXCLUDED]
        manifest.constraints.confirmed = list(self.constraints)
        if self.suggest_constraints:
            confirmed_exprs = {c.expression for c in self.constraints}
            from ectype.profiling.constraints import MAX_SUGGESTIONS
            manifest.constraints.suggested = [
                s for s in suggestions[:MAX_SUGGESTIONS] if s.expression not in confirmed_exprs]
        manifest.diagnostics["structure"] = _json_safe(structure_diag)
        if calendars_diag is not None and (calendars_diag["applied"]
                                           or calendars_diag["not_selected"]):
            manifest.diagnostics["calendars"] = _json_safe(calendars_diag)
        if intraday_diag is not None and (intraday_diag["applied"]
                                          or intraday_diag["not_selected"]):
            manifest.diagnostics["intraday"] = _json_safe(intraday_diag)
        if functions_diag is not None and (functions_diag["applied"]
                                           or functions_diag["not_selected"]):
            manifest.diagnostics["functions"] = _json_safe(functions_diag)
        if copies_diag is not None and (copies_diag["applied"] or copies_diag["not_selected"]):
            manifest.diagnostics["copies"] = _json_safe(copies_diag)
        if entity_plan.diagnostics["applied"] or entity_plan.diagnostics["not_selected"]:
            manifest.diagnostics["entities"] = _json_safe(entity_plan.diagnostics)
        if coord_plan.diagnostics["applied"] or coord_plan.diagnostics["not_selected"]:
            manifest.diagnostics["coordinates"] = _json_safe(coord_plan.diagnostics)
        if any(sums_diag[k] for k in ("applied", "not_enforced", "not_selected", "skipped")):
            stored = _json_safe(sums_diag)
            # the number of least-squares problems the search solved moves with a few empty
            # cells and with nothing else (ADR-0031): it is not stored (stored as released
            # under a minimum of 1, research)
            if count_minimum(policy) > 1 and isinstance(stored.get("searched"), dict):
                stored["searched"] = {k: v for k, v in stored["searched"].items()
                                      if k != "least_squares_problems"}
            manifest.diagnostics["sums"] = stored
        if budget.notes:
            # (only when a limit was applied: a fit within the budget is what it was before)
            manifest.diagnostics["budget"] = _json_safe(budget.record())
        if ratios_diag is not None and (ratios_diag["applied"] or ratios_diag["not_selected"]):
            manifest.diagnostics["ratios"] = _json_safe(ratios_diag)
        if not_modelled:
            manifest.diagnostics["not_modelled"] = _json_safe(not_modelled)
        if support_full.info is not None:
            # (only when a unit is known: a fit that counts rows is what it was before)
            manifest.diagnostics["privacy_unit"] = _json_safe(support_full.info.record(policy))
        if temporal_found is not None and temporal_found["suggested"]:
            # (written only when something is suggested: a table without one keeps the
            # fingerprint it had before ADR-0020, byte for byte)
            manifest.diagnostics["temporal"] = _json_safe(temporal_found)

        if self.temporal:
            from ectype.fingerprint.schema import ReservedSection
            from ectype.temporal.pipeline import fit_temporal_section
            opts = dict(self.temporal) if isinstance(self.temporal, Mapping) else {}
            if opts.get("model") == "fill":
                opts.setdefault("effort", self.effort)      # (ADR-0030: the table model's)
            # (ADR-0029: under a privacy unit the temporal section runs under the bounded
            # policy, which also asks its statistics over entities for that many entities)
            # The event section counts entities exactly when the confirmed entity is the
            # unit in force, alone (ADR-0029); the other sections stay bounded.
            ent_col = opts.get("entity_col")
            info = support_full.info
            exact = (policy if support_full.counts_units and info is not None
                     and list(info.columns) == [ent_col] else None)
            section = fit_temporal_section(df, columns, bounded, self.seed, store,
                                           entity_policy=exact, **opts)
            if section is not None:
                manifest.temporal = ReservedSection(**section)

        quality_record: dict[str, Any] | None = None
        quality_local: dict[str, Any] = {}
        if self.quality == "auto":
            quality_record = _quality(
                source, columns, bounded, df, manifest, seed=self.seed,
                evidence={"suggestions": suggestions, "structure": structure_diag,
                          "functions": functions_diag, "copies": copies_diag,
                          "entities": entity_plan.diagnostics, "sums": sums_diag,
                          "temporal": temporal_found if temporal_found is not None
                          else _confirmed_shape(source, self.temporal)},
                exclude={*references, *paired, *self.derived}, local=quality_local)
            # stored only under research (m = 1, exact); under standard and strict the analysis
            # stays with the data: shown at fit time, never written (ADR-0027, section 4)
            if not _quality_stored(policy):
                if "record" not in quality_local:
                    quality_local["record"] = quality_record      # (an error record)
                quality_record = None
            elif QUALITY_IN_MANIFEST:
                manifest.diagnostics["quality"] = _json_safe(quality_record)

        excluded = {c.name: c.notes for c in columns if c.role == Role.EXCLUDED}
        diagnostics = {
            "marginal_selection": stored_diagnostic_counts(fit_diags, full.height, policy),
            "associations": assoc,
            "excluded_columns": excluded,
        }
        if pseudonyms:
            diagnostics["pseudonymised_columns"] = pseudonyms
        if joint_diag_out is not None:
            diagnostics["joint"] = joint_diag_out
        if quality_record is not None and not QUALITY_IN_MANIFEST:
            diagnostics["quality"] = quality_record
        fp = Fingerprint.build(manifest, store, calibration, sealed,
                               diagnostics=_json_safe(diagnostics))
        if quality_local:
            # the exact analysis, for whoever holds the data at fit time: an attribute of the
            # object, never written to the file (Fingerprint.save writes diagnostics only)
            quality_local["stored"] = quality_record is not None
            fp._quality_local = _json_safe(quality_local)  # type: ignore[attr-defined]
        if keep_fit_state:
            vars(fp)["fit_state"] = {
                "chain": getattr(joint, "fit_state", None) if modeled else None,
                "sample": picked if budget.limited else None}
        step("done")
        return fp


def _quality_stored(policy: DisclosurePolicySpec) -> bool:
    """Whether the data quality record is written to the fingerprint: only under a policy
    whose minimum support is 1 (research). Under standard and strict the analysis is shown to
    whoever holds the data and not stored (ADR-0027, section 4)."""
    return int(policy.min_category_support) <= 1


def _unit_schema(columns: list[ColumnSchema], frame: pl.DataFrame, raw: pl.DataFrame,
                 support: Any, policy: DisclosurePolicySpec) -> list[ColumnSchema]:
    """The schema's stored bounds and written forms under privacy units (ADR-0029): each
    ``min_value`` / ``max_value`` is moved inward to the clip bound that the minimum of units
    reach (computed on the column's values on the model's scale, ``frame``: after reference
    keys became group sizes and numbers and dates were parsed), and the decimals per decade of
    a number kept as text are learned under the bounded minimum. ``columns`` unchanged when
    rows count."""
    if not support.counts_units:
        return columns
    from ectype.io.values import STYLE_SEPARATOR, numeric_rule
    from ectype.profiling.structural import NUMERIC_PATTERNS, written_form

    out: list[ColumnSchema] = []
    for c in columns:
        upd: dict[str, Any] = {}
        if c.name in frame.columns and (c.min_value is not None or c.max_value is not None):
            try:
                x = column_to_values(frame[c.name], c)
            except Exception:  # noqa: BLE001 - a column without a numeric view keeps its bounds
                x = None
            if x is not None and np.isfinite(x).any() and support.unit_count(
                    np.isfinite(x)) < support.minimum:
                # (fewer units than the minimum hold a value: no bound is stored, not even a
                # coarse one)
                support.tally("clip_bounds", int(c.min_value is not None)
                              + int(c.max_value is not None))
                upd.update(min_value=None, max_value=None)
            elif x is not None and np.isfinite(x).any():
                ulo, uhi = support.clip_bounds(x)
                if not (np.isfinite(ulo) and np.isfinite(uhi)):
                    # (the units' ranges do not overlap enough for any bound, ADR-0029)
                    out.append(c.model_copy(update={**upd, "min_value": None,
                                                    "max_value": None}))
                    continue
                lo = c.min_value if c.min_value is None else max(float(c.min_value), ulo)
                hi = c.max_value if c.max_value is None else min(float(c.max_value), uhi)
                if lo is not None and hi is not None and lo > hi:
                    lo = hi = min(max(ulo, float(cast(float, c.min_value))),
                                  float(cast(float, c.max_value)))
                upd.update(min_value=lo, max_value=hi)
        pattern = c.pattern
        rule = numeric_rule(pattern)
        if (pattern and rule in NUMERIC_PATTERNS and STYLE_SEPARATOR in pattern
                and c.name in raw.columns and c.name in frame.columns):
            old_style, old_note = written_form(raw[c.name], frame[c.name], policy)
            style, note = written_form(raw[c.name], frame[c.name], support.bounded_policy())
            if style != old_style:
                notes = [n for n in c.notes if n != old_note] + ([note] if note else [])
                upd.update(pattern=rule + style, notes=notes)
        out.append(c.model_copy(update=upd) if upd else c)
    return out


def _time_order(df: pl.DataFrame, columns: list[ColumnSchema], temporal: Any
                ) -> np.ndarray | None:
    """One number per row that sorts the rows in time, by the confirmed time column (NaN: no
    time); ``None`` without one."""
    name = temporal.get("time_col") if isinstance(temporal, Mapping) else None
    if not name or name not in df.columns:
        return None
    from ectype.validation.metrics.univariate import is_numeric_like, numeric_values

    schema = next((c for c in columns if c.name == name), None)
    if schema is not None and is_numeric_like(schema):
        return numeric_values(df[name], schema)
    return df[name].rank("dense").cast(pl.Float64).fill_null(float("nan")).to_numpy()


def _privacy_unit(df: pl.DataFrame, columns: list[ColumnSchema], policy: DisclosurePolicySpec,
                  declared: list[str] | None, temporal: Any,
                  suggested: Mapping[str, Any] | None) -> tuple[list[ColumnSchema], Any]:
    """The support layer of a fit (ADR-0029): which columns are the privacy unit at the
    policy's level, how they were found, and the unit codes of ``df``'s rows. A level that
    counts rows has none. A declared unit column (or, at ``strict``, a suggested entity) that
    is not an identifier or a reference key becomes a reference key (fresh keys and group
    sizes; with ``temporal=`` the temporal section keeps it as its entity)."""
    from ectype.fingerprint.levels import units_counted_by
    from ectype.fingerprint.support import (
        SOURCE_DECLARED,
        SOURCE_PANEL,
        SOURCE_REFERENCE,
        SOURCE_SUGGESTED_EVENTS,
        SOURCE_SUGGESTED_PANEL,
        Support,
        unit_support,
    )

    counted = units_counted_by(str(policy.profile))
    if not counted:
        return columns, Support.rows(policy)
    names: list[str] = []
    sources: list[str] = []
    to_reference: list[str] = []
    if declared and "declared" in counted:
        missing = [n for n in declared if n not in df.columns]
        if missing:
            raise ProfilingError(f"privacy_unit names {', '.join(map(repr, missing))}, which "
                                 f"the table does not have (columns: {', '.join(df.columns)})")
        names += list(declared)
        sources.append(SOURCE_DECLARED)
        to_reference += list(declared)
    if "reference" in counted:
        refs = [c.name for c in columns if c.role == Role.REFERENCE and c.name not in names]
        if refs:
            names += refs
            sources.append(SOURCE_REFERENCE)
    entity = temporal.get("entity_col") if isinstance(temporal, Mapping) else None
    if "temporal" in counted and entity and entity in df.columns:
        if entity not in names:
            names.append(str(entity))
        sources.append(SOURCE_PANEL)
    if "suggested" in counted and suggested and not temporal:
        by_name = {c.name: c for c in columns}
        for sug in suggested.get("suggested", []) or []:
            e = sug.get("entity_col") if isinstance(sug, Mapping) else None
            per = sug.get("rows_per_entity") or [] if isinstance(sug, Mapping) else []
            median = float(per[1]) if len(per) > 1 else 0.0
            if (e and e in df.columns and e not in names and median >= 2
                    and _can_be_reference(df, by_name.get(e))):
                names.append(str(e))
                sources.append(SOURCE_SUGGESTED_PANEL if sug.get("shape") == "panel"
                               else SOURCE_SUGGESTED_EVENTS)
                to_reference.append(str(e))
            break                                   # (the first suggestion only)
    if not names:
        return columns, Support.rows(policy)
    support = unit_support(policy, df, names, ", ".join(sources))
    if support.info is not None and not support.info.one_row_each and not temporal:
        out: list[ColumnSchema] = []
        for c in columns:
            if c.name in to_reference and c.role not in (Role.IDENTIFIER, Role.REFERENCE):
                if not _can_be_reference(df, c):
                    s = df.get_column(c.name)
                    raise ProfilingError(
                        f"column {c.name!r} ({s.dtype}) cannot be the privacy unit: a unit "
                        f"column is modelled as a reference key, which needs text or whole "
                        f"numbers (cast it to strings first)")
                how = "declared" if c.name in (declared or []) else "suggested entity"
                c = c.model_copy(update={"role": Role.REFERENCE, "notes": [
                    *c.notes, f"privacy unit ({how}): modelled as a reference key, so no "
                              f"label of it is stored; fresh keys are generated (ADR-0029)"]})
            out.append(c)
        columns = out
    return columns, support


#: the name of the unit column of a fit given ``units=`` (never a column of the table)
FILL_UNIT = "__fill_unit__"


def _forced_units(policy: DisclosurePolicySpec, units: np.ndarray, n_rows: int) -> Any:
    """The support of a fit given unit codes (``Profiler._fit(units=...)``, the panel fill of
    ADR-0030): the units counted through the support layer at the policy's minimum. A policy
    whose minima are 1 (``research``) counts rows (the layer's own rule)."""
    from ectype.fingerprint.support import SOURCE_PANEL, unit_support

    codes = np.asarray(units)
    if codes.ndim != 1 or codes.shape[0] != n_rows:
        raise ProfilingError(f"units= needs one code per row ({n_rows}), got shape "
                             f"{codes.shape}")
    return unit_support(policy, pl.DataFrame({FILL_UNIT: codes}), [FILL_UNIT], SOURCE_PANEL)


def _can_be_reference(df: pl.DataFrame, col: ColumnSchema | None) -> bool:
    """Whether a column can hold reference keys (text or whole numbers, not derived)."""
    from ectype.profiling.reference import supports_reference

    if col is None or col.role == Role.DERIVED:
        return False
    if col.role in (Role.IDENTIFIER, Role.REFERENCE):
        return True
    s = df.get_column(col.name)
    nn = s.fill_nan(None).drop_nulls() if s.dtype.is_float() else s.drop_nulls()
    integral = bool((nn == nn.round(0)).all()) if s.dtype.is_float() else True
    return bool(supports_reference(s.dtype, integral))


def _unit_messages(support: Any, policy: DisclosurePolicySpec,
                   temporal_found: Mapping[str, Any] | None) -> list[str]:
    """What a fit at a level that counts units writes to ``disclosure_diagnostics.warnings``
    (ADR-0029): the unit in force, too few units, or a suggested entity the level does not
    count. A level that counts rows writes nothing here (its fingerprint is what it was); what
    it protects is said from the stored fields (``fingerprint.levels.level_lines``)."""
    import warnings as _warnings

    from ectype.fingerprint.levels import counts_units
    from ectype.fingerprint.support import round_sig

    m = int(policy.min_category_support)
    if not counts_units(str(policy.profile)):
        return []
    info = support.info
    out: list[str] = []
    if info is not None:
        cols = ", ".join(f"'{c}'" for c in info.columns)
        if info.one_row_each:
            return [f"privacy unit {cols} ({info.source}) has one row per value: support "
                    f"counts rows (ADR-0029)"]
        n_coarse = sum(info.coarsened.values())
        withheld = (f"{n_coarse} statistics the row rule would have stored were withheld"
                    if n_coarse >= m else f"fewer than {m} statistics the row rule would "
                                          f"have stored were withheld")
        out.append(f"support counts privacy units: {round_sig(info.units)} distinct values of "
                   f"{cols} ({info.source}), a median of {round_sig(info.rows_per_unit)} rows "
                   f"each; {withheld}; level 'standard' counts rows instead (ADR-0029)")
        if m > 1 and info.units < m:
            msg = (f"fewer privacy units ({cols}) than the minimum of {m}: no category, "
                   f"discrete value, quantile grid, tree split or cell is stored; numeric "
                   f"columns are coarse summaries and categories are pooled. If {cols} is not "
                   f"what must be protected, level 'standard' counts rows (policy='standard')")
            out.append(msg)
            _warnings.warn(msg, UserWarning, stacklevel=3)
        return out
    if m <= 1 or not temporal_found or str(policy.profile) == "strict":
        return out
    for sug in temporal_found.get("suggested", []):
        entity = sug.get("entity_col")
        per = sug.get("rows_per_entity") or []
        median = float(per[1]) if len(per) > 1 else 0.0
        if not entity or median < 2:
            continue
        shape = "a panel" if sug.get("shape") == "panel" else "per-entity event sequences"
        out.append(f"thresholds count rows for '{entity}': it looks like the entity of {shape} "
                   f"(a median of {round_sig(median)} rows each), so one entity can reach "
                   f"the minimum of {m} rows alone; to count it, confirm the suggestion, "
                   f"declare privacy_unit='{entity}' (CLI --privacy-unit {entity}) or fit at "
                   f"level 'strict' (ADR-0029)")
        break
    return out


#: where the data quality record is written (ADR-0027, section 5): False writes it to the
#: container's diagnostics (``diagnostics/quality.json``, outside the content hash, like the
#: association strengths); True to ``manifest.diagnostics["quality"]``, inside it
QUALITY_IN_MANIFEST = False


def _quality(source: pl.DataFrame, columns: list[ColumnSchema], policy: DisclosurePolicySpec,
             fit_frame: pl.DataFrame, manifest: Manifest, *, seed: int,
             evidence: dict[str, Any], exclude: set[str],
             local: dict[str, Any] | None = None) -> dict[str, Any]:
    """The data quality record (ADR-0027). Never fails the fit: an error is recorded.
    ``local`` receives the exact findings for the owner at fit time (never stored)."""
    import datetime as dt

    from ectype.quality.checks import analyse, pair_orderings

    try:
        created = manifest.provenance.created_at
        today = (created.date() if isinstance(created, dt.datetime)
                 else dt.date.fromisoformat(str(created)[:10]))
    except Exception:  # noqa: BLE001
        today = None
    try:
        evidence = {**evidence, "pairs": pair_orderings(fit_frame, columns, seed, exclude),
                    "frame": fit_frame}
        record = analyse(source, columns, policy, evidence=evidence,
                         fit_rows=fit_frame.height, today=today, local=local)
    except Exception as e:  # noqa: BLE001 - the analysis describes; it never stops a fit
        record = {"version": 1, "error": f"{type(e).__name__}: {e}"[:300], "pillars": [],
                  "findings": []}
    out: dict[str, Any] = _json_safe(record)
    return out


def _confirmed_shape(df: pl.DataFrame, temporal: Any) -> dict[str, Any] | None:
    """For a fit with ``temporal=`` confirmed: the shape the quality checks of a panel read
    (the suggestion search does not run then)."""
    if not isinstance(temporal, Mapping) or not temporal.get("time_col"):
        return None
    try:
        from ectype.temporal.detect import detect_temporal_shape

        shape = detect_temporal_shape(df, time_col=str(temporal["time_col"]),
                                      entity_col=temporal.get("entity_col"))
    except Exception:  # noqa: BLE001
        return None
    if shape.shape not in ("panel", "series") or not shape.cadence:
        return None
    return {"suggested": [{"shape": shape.shape, "time_col": temporal["time_col"],
                           "entity_col": temporal.get("entity_col"),
                           "cadence": shape.cadence}]}


def _conditioning(profiler: Profiler, given: list[str], columns: list[ColumnSchema]
                  ) -> list[str]:
    """The conditioning columns of :meth:`Profiler._fit`, checked: modelled feature columns
    of the table, each named once, fitted with the chain copula and without a temporal
    section."""
    if not given:
        return []
    if profiler.joint != "chain_copula":
        raise ProfilingError(f"conditioning columns are given and the other columns drawn "
                             f"given them, which only joint='chain_copula' does (this fit "
                             f"has joint={profiler.joint!r})")
    if profiler.temporal:
        raise ProfilingError("conditioning columns and a temporal section do not go together")
    if len(set(given)) != len(given):
        raise ProfilingError(f"a conditioning column is named more than once: {given}")
    by_name = {c.name: c for c in columns}
    for name in given:
        col = by_name.get(name)
        if col is None:
            raise ProfilingError(f"conditioning column {name!r} is not a column of the table")
        if col.role != Role.FEATURE or col.logical_type not in MODELED_TYPES \
                or name in profiler.derived:
            raise ProfilingError(f"conditioning column {name!r} is not modelled as a feature "
                                 f"(role {col.role.value}, type {col.logical_type.value})")
    return given


def _given_latent(given: list[str], latent: list[str]) -> list[str]:
    """The latent columns of the conditioning columns and of their missingness indicators,
    in latent order; a conditioning column without a latent column of its own is refused."""
    from ectype.models.encoding import MISSING_PREFIX
    lost = [c for c in given if c not in latent]
    if lost:
        raise ProfilingError(f"conditioning columns that are not modelled as latent columns "
                             f"of the joint model: {lost}")
    want = set(given)
    return [c for c in latent if c in want
            or (c.startswith(MISSING_PREFIX) and c[len(MISSING_PREFIX):] in want)]


def _check_prefix(joint: Any, names: list[str]) -> None:
    """The conditioning columns are exactly the first columns of the chain order."""
    try:
        joint.prefix_of(names)
    except ValueError as e:
        raise ProfilingError(f"the conditioning columns do not lead the chain order: {e}"
                             ) from None


def merged_values_note(values: pl.Series, column: ColumnSchema, model: Any,
                       policy: DisclosurePolicySpec, units: Any = None) -> str | None:
    """The column note when the minimum-support rule merged rare values (ADR-0026, item 9b):
    a categorical whose rare labels were pooled into ``__other__``, or a whole-number column
    modelled as a finite support whose rare values were merged into the nearest kept value.
    Says how many distinct values were merged and how many rows they hold (``"fewer than
    m"`` below the policy's support), never which values, and the option that keeps them."""
    def few_units(gone: np.ndarray) -> bool:
        # (rows of fewer privacy units than the minimum get no note, ADR-0029)
        return units is not None and units.counts_units and units.few(gone)

    m = int(policy.min_category_support)
    keep = 'Profiler(policy="research") (CLI --policy research) keeps every value'
    if column.logical_type in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
        k = int(getattr(model, "n_pooled", 0) or 0)
        if not k:
            return None
        kept = {str(x) for x in getattr(model, "labels", [])}
        lab = values.drop_nulls().cast(pl.String)
        rows = int((~lab.is_in(sorted(kept))).sum())
        if few_units((values.is_not_null() & ~values.cast(pl.String).is_in(sorted(kept)))
                     .fill_null(False).to_numpy()):
            return None
        # the counts in words are stored counts (ADR-0031): a pool below the minimum is not
        # stored (its rows are counted in the kept labels), so it gets no note either
        if rows < count_minimum(policy) or OTHER not in kept:
            return None
        k_s = stored_count(k, lab.len(), policy)
        many = f"{k_s} categories" if k_s else f"fewer than {count_minimum(policy)} categories"
        return (f"{many} held by fewer than {m} rows each ({stored_count(rows, lab.len(), policy)}"
                f" rows in all) are pooled into one '__other__' category and generated as it; "
                f"{keep}")
    if getattr(model, "kind", None) != "discrete_empirical" or not column.integer_valued:
        return None
    cells = column_to_values(values, column)
    x = cells[~np.isnan(cells)]
    support = np.asarray(getattr(model, "values", []), dtype=np.float64)
    if x.size == 0 or support.size == 0:
        return None
    gone = ~np.isin(x, support)
    if few_units(~np.isnan(cells) & ~np.isin(cells, support)):
        return None
    vals, counts = np.unique(x[gone], return_counts=True)
    if not vals.size:
        return None
    rows = int(gone.sum())
    mc = count_minimum(policy)
    # stored counts (ADR-0031): fewer merged rows than the minimum get no note
    if rows < mc:
        return None
    n = f"{stored_count(rows, x.size, policy)} rows"
    if mc <= 1:                                   # research: exact, as released
        why = (f"held by fewer than {m} rows each" if int(np.max(counts)) < m else
               f"held by fewer than {m} rows each or beyond the {support.size} values the "
               f"policy stores")
        return (f"{int(vals.size)} distinct value(s) {why} ({n} in all) are merged into the "
                f"nearest kept value and are not generated; {keep}")
    # the number counts only the merged values held by at least the minimum: a value of
    # fewer rows adds one of its own, so rows on new values of their own against the same
    # rows on one value moved it (ADR-0031); below the minimum it says "fewer than"
    if int(np.max(counts)) < m:
        # every merged value is held by fewer than the minimum: no number of values and no
        # count of rows (the release review's decision (a) of 2026-11-30)
        return (f"values held by fewer than {m} rows each are merged into the nearest kept "
                f"value and are not generated; {keep}")
    k_s = stored_count(int((counts >= mc).sum()), x.size, policy)
    many = f"{k_s} distinct value(s)" if k_s else f"fewer than {mc} distinct values"
    return (f"{many} beyond the {support.size} values the policy stores, and any values held "
            f"by fewer than {m} rows each, ({n} in all) are merged into the nearest kept value "
            f"and are not generated; {keep}")


def fit(data: Any, *, name: str = "dataset", **kwargs: Any) -> Fingerprint:
    """Shortcut for ``Profiler(name=name, **kwargs).fit(data)``.

    ``name`` is the dataset name recorded in the manifest (shown by ``ectype inspect`` and in
    reports). Default ``"dataset"``, also when ``data`` is a file path: the file's name is not
    stored unless you pass it. Every other keyword is a :class:`Profiler` option.
    """
    return Profiler(name=name, **kwargs).fit(data)
