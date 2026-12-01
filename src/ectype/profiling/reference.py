"""Reference keys (ADR-0013): repeating keys that are regenerated, with their repeat structure.

A *reference* is a key to another record that occurs on several rows: a parent or master
record, an order on its order lines, a household on its members. It is not unique, so it is not
an identifier; its values are not levels worth keeping either, because nearly all of them occur
on a handful of rows. What such a column holds is a **repeat structure**: how many rows share a
key, which rows have none, and how both relate to the other columns.

A column with the role ``reference`` is therefore modeled by one number per row, the *group
size*: the number of rows that carry the same key (null where the cell is empty).

* **At the door.** :func:`rewrite_references` runs right after the structural profile and
  pseudonymisation, before anything is fitted. It replaces every key by its group size, so the
  marginal, the encoding, the slot in the joint model, the targets and the diagnostics are those
  of an ordinary discrete column whose values are counts. No stage that stores something ever
  sees a key value, and nothing derived from a single key is kept.
* **At generation.** The model draws a group size per row (or an empty cell, through the
  column's missingness indicator, which the joint model ties to the other columns like any
  other). :func:`assign_keys` then forms the groups: among the rows of a chunk that drew size
  ``s``, every ``s`` rows get one fresh key (the last group of a size is smaller when the rows
  do not divide). Rows are matched at random, so nothing but the size ties the members of a
  group together.
* **Surrogate values** never equal a source value:

  ``sequence``  integer columns: ``start + n`` with ``start`` above every key of the source
                (the largest key rounded up to two significant digits, so the stored number
                says how long the keys are and nothing more precise).
  ``token``     text columns: ``<column>_<tag>_<n>``, with a tag drawn at fit time such that no
                source value starts with it.

  ``n`` is the position of the group in the whole output (the offset of the chunk plus a
  number shuffled inside the chunk), so keys are unique across chunks and parallel generation
  equals sequential generation.

Validation compares a table through the same lens: :func:`size_view` replaces the reference
columns of any frame (synthetic or real) by group sizes before a target is measured, so no
comparison ever needs a key to match.

Limits. A group lives inside one chunk (``chunk_size`` rows, 100,000 by default), and group
sizes are counts, not shares: a table generated at another size has groups as large as the
source's, and more or fewer of them.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl

from ectype.errors import GenerationError, ProfilingError
from ectype.fingerprint.disclosure import clip_bounds, count_minimum, few, stored_count
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, ModelSpec
from ectype.rng import stream
from ectype.types import LogicalType, Role

__all__ = ["KINDS", "KIND_SEQUENCE", "KIND_TOKEN", "START_DIGITS", "TAG_LENGTH",
           "assign_keys", "check_references", "finish_references", "group_sizes", "has_room",
           "model_view", "reference_capacity",
           "rewrite_references", "size_view", "supports_reference"]

KIND_SEQUENCE = "surrogate_sequence"
KIND_TOKEN = "surrogate_token"
KINDS = (KIND_SEQUENCE, KIND_TOKEN)
#: significant digits of the first surrogate integer (the largest source key, rounded up)
START_DIGITS = 2
#: length and alphabet of the tag of text surrogates (as for pseudonym tokens: no vowels, no
#: characters that are easily confused)
TAG_LENGTH = 4
_TAG_ALPHABET = "bcdfghjkmnpqrstvwxz23456789"
#: an integer column needs room for this many times its rows above ``start``
_ROOM_FACTOR = 100
_FLOAT_MAX = 2.0 ** 53
_TAG_DRAWS = 50


def supports_reference(dtype: pl.DataType, integral: bool = True) -> bool:
    """Whether a column of ``dtype`` can be a reference: text, or integer keys (an integer
    dtype, or a float column whose values are all whole numbers)."""
    if dtype in (pl.String, pl.Categorical) or isinstance(dtype, pl.Enum):
        return True
    if dtype.is_integer():
        return True
    return bool(dtype.is_float() and integral)


def _clean(s: pl.Series) -> pl.Series:
    return s.fill_nan(None) if s.dtype.is_float() else s


def group_sizes(s: pl.Series) -> pl.Series:
    """For every row, the number of rows of ``s`` that hold the same value (null for an empty
    cell), as ``Int64``."""
    s = _clean(s)
    if isinstance(s.dtype, pl.Categorical | pl.Enum):
        s = s.cast(pl.String)
    frame = pl.DataFrame({"k": s})
    return frame.select(
        pl.when(pl.col("k").is_null()).then(None).otherwise(pl.len().over("k"))
        .cast(pl.Int64).alias(s.name)).to_series()


def _dtype_max(dtype: pl.DataType) -> float:
    if dtype.is_float():
        return _FLOAT_MAX
    try:
        return float(np.iinfo(str(dtype).lower()).max)
    except (TypeError, ValueError):
        return _FLOAT_MAX


def _round_up(value: int, digits: int = START_DIGITS,
              policy: DisclosurePolicySpec | None = None) -> int:
    """The smallest integer with at most ``digits`` significant digits that is above
    ``value``; with a policy whose count minimum is above 1, the smallest power of ten above
    it (ADR-0031: one key then decides only how many digits fresh keys have, not two of their
    leading digits)."""
    v = max(int(value), 0) + 1
    if policy is not None and count_minimum(policy) > 1:
        p = 1
        while p < v:
            p *= 10
        return p
    scale = 10 ** max(len(str(v)) - digits, 0)
    return int(math.ceil(v / scale) * scale)


def _slug(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(name).lower()).strip("_") or "key"


def has_room(dtype: pl.DataType, nonnull: pl.Series,
             policy: DisclosurePolicySpec | None = None, n_rows: int | None = None) -> bool:
    """Whether a numeric dtype has room for fresh keys above the largest of ``nonnull``.
    ``n_rows`` is the column's length: under a minimum above 1 the room is compared with the
    stored count of the filled rows among them, not the exact one (ADR-0031, R3: one empty
    cell decided the role at the edge)."""
    top = int(nonnull.max()) if nonnull.len() else 0  # type: ignore[arg-type]
    filled = nonnull.len()
    if policy is not None and n_rows is not None and count_minimum(policy) > 1 and filled:
        filled = stored_count(filled, n_rows, policy) or filled
    return _dtype_max(dtype) - _round_up(top, policy=policy) >= \
        _ROOM_FACTOR * max(filled, 1)


def _spec(s: pl.Series, col: ColumnSchema, seed: int,
          policy: DisclosurePolicySpec | None = None) -> ModelSpec:
    """How the surrogate keys of ``s`` are written (see the module docstring)."""
    nn = _clean(s).drop_nulls()
    if s.dtype.is_numeric():
        if not has_room(s.dtype, nn, policy, s.len()):
            raise ProfilingError(
                f"column {col.name!r} cannot have the role 'reference': its dtype {s.dtype} "
                f"has no room for fresh keys above the source's (cast the column to Int64 or "
                f"to strings first)")
        top = int(nn.max()) if nn.len() else 0  # type: ignore[arg-type]
        return ModelSpec(kind=KIND_SEQUENCE, params={"start": _round_up(top, policy=policy)})
    text = nn.cast(pl.String)
    digits = text.str.contains(r"^[0-9]{1,17}$")
    n_digits = int(digits.sum())
    # digit strings, but for fewer keys than the minimum beside at least the minimum of digit
    # keys (ADR-0031, R1): the few other keys are none for the kind, and the fresh keys are
    # digit strings above every digit key of the source (they cannot equal the few others)
    if text.len() and n_digits and (n_digits == text.len()
                                    or (few(text.len() - n_digits, policy)
                                        and not few(n_digits, policy))):
        top = int(text.filter(digits).cast(pl.Int64).max())  # type: ignore[arg-type]
        return ModelSpec(kind=KIND_SEQUENCE, params={"start": _round_up(top, policy=policy)})
    rng = stream(seed, "reference", col.name, "tag")
    slug = _slug(col.name)
    for _ in range(_TAG_DRAWS):
        tag = "".join(_TAG_ALPHABET[int(i)]
                      for i in rng.integers(0, len(_TAG_ALPHABET), TAG_LENGTH))
        prefix = f"{slug}_{tag}_"
        if not bool(text.str.starts_with(prefix).any()):
            return ModelSpec(kind=KIND_TOKEN, params={"prefix": prefix})
    raise ProfilingError(f"cannot give column {col.name!r} the role 'reference': no free "
                         f"prefix for its surrogate keys")  # pragma: no cover


def _rewrite(s: pl.Series, col: ColumnSchema, policy: DisclosurePolicySpec, seed: int
             ) -> tuple[pl.Series, ColumnSchema, ModelSpec]:
    clean = _clean(s)
    nn = clean.drop_nulls()
    integral = bool((nn == nn.round(0)).all()) if s.dtype.is_float() and nn.len() else True
    if not supports_reference(s.dtype, integral):
        raise ProfilingError(
            f"column {col.name!r} ({s.dtype}) cannot have the role 'reference': it needs text "
            f"or integer keys")
    spec = _spec(s, col, seed, policy)
    sizes = group_sizes(s)
    values = sizes.drop_nulls().cast(pl.Float64).to_numpy()
    lo, hi = (None, None)
    if values.size:
        a, b = clip_bounds(values, policy)
        if math.isfinite(a) and math.isfinite(b):
            lo, hi = max(float(a), 1.0), float(b)
    physical = col.physical_dtype
    if physical.startswith(("Enum", "Categorical")):
        physical = "String"            # an Enum dtype lists the source keys
    nulls = int(clean.null_count())
    how = ("fresh integers above every key of the source" if spec.kind == KIND_SEQUENCE
           else f"fresh tokens such as '{spec.params['prefix']}000123'")
    note = (f"reference key: modeled by the number of rows that share a key (and by its empty "
            f"cells); generated keys are {how}, never a source value")
    schema = col.model_copy(update={
        "logical_type": LogicalType.DISCRETE, "physical_dtype": physical,
        "nullable": nulls > 0, "null_fraction": float(nulls / s.len()) if s.len() else 0.0,
        "n_unique": None, "decimals": 0, "min_value": lo, "max_value": hi,
        "integer_valued": True, "pattern": None, "bool_labels": None,
        "datetime_unit": None, "timezone": None, "is_date": False,
        "notes": [*col.notes, note]})
    return sizes.alias(col.name), schema, spec


def rewrite_references(df: pl.DataFrame, columns: Sequence[ColumnSchema],
                       policy: DisclosurePolicySpec, seed: int
                       ) -> tuple[pl.DataFrame, list[ColumnSchema], dict[str, ModelSpec]]:
    """Replace the keys of every ``reference`` column of ``df`` by group sizes.

    Returns the rewritten frame, the column schemas (each reference column as a discrete
    column of counts, with a note) and the surrogate-key spec of each such column
    (``manifest.model.references``). ``df`` is returned unchanged when no column has the role.
    """
    out: list[ColumnSchema] = []
    replaced: list[pl.Series] = []
    specs: dict[str, ModelSpec] = {}
    for col in columns:
        if col.role != Role.REFERENCE or col.name not in df.columns:
            out.append(col)
            continue
        series, schema, spec = _rewrite(df.get_column(col.name), col, policy, seed)
        replaced.append(series)
        out.append(schema)
        specs[col.name] = spec
    if replaced:
        df = df.with_columns(replaced)
    return df, out, specs


def size_view(df: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    """``df`` with each of ``columns`` (reference columns holding keys) replaced by the group
    size of its rows: the form in which a reference column is modeled and measured."""
    present = [c for c in columns if c in df.columns]
    if not present:
        return df
    return df.with_columns([group_sizes(df.get_column(c)) for c in present])


def model_view(df: pl.DataFrame, manifest: Any) -> pl.DataFrame:
    """Generated (or real) rows as the model and its targets see them: the ``reference``
    columns of ``manifest`` as group sizes (:func:`size_view`). Everything that measures a
    table against a fingerprint's targets (validation, calibration, the scenario operations)
    reads it through this."""
    return size_view(df, [c.name for c in manifest.columns if c.role == Role.REFERENCE])


# ---------------------------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------------------------


def check_references(references: Mapping[str, ModelSpec],
                     schemas: Mapping[str, ColumnSchema]) -> list[str]:
    """Problems that make ``references`` unusable (empty when they are fine)."""
    problems: list[str] = []
    for col, spec in references.items():
        schema = schemas.get(col)
        if schema is None or schema.role != Role.REFERENCE:
            problems.append(f"reference {col!r}: not a column with the role 'reference'")
            continue
        if spec.kind == KIND_SEQUENCE:
            start = spec.params.get("start")
            if isinstance(start, bool) or not isinstance(start, int) or start < 0:
                problems.append(f"reference {col!r}: 'start' must be a non-negative integer")
            unknown = sorted(set(spec.params) - {"start"})
        elif spec.kind == KIND_TOKEN:
            prefix = spec.params.get("prefix")
            if not isinstance(prefix, str) or not prefix:
                problems.append(f"reference {col!r}: 'prefix' must be a non-empty string")
            unknown = sorted(set(spec.params) - {"prefix"})
        else:
            problems.append(f"reference {col!r}: unknown kind {spec.kind!r}")
            continue
        if unknown:
            problems.append(f"reference {col!r}: unknown parameter(s) {unknown}")
    return problems


def reference_capacity(spec: ModelSpec, dtype: pl.DataType | None) -> int | None:
    """How many rows a reference column can be generated for (``None``: no limit)."""
    if spec.kind != KIND_SEQUENCE or dtype is None or not dtype.is_numeric():
        return None
    return max(int(_dtype_max(dtype) - int(spec.params["start"])), 0)  # type: ignore[call-overload]


def assign_keys(sizes: pl.Series, spec: ModelSpec, offset: int,
                rng: np.random.Generator) -> pl.Series:
    """Fresh keys for one chunk of generated rows.

    ``sizes`` holds the group size the model drew for each row (null: an empty cell; any
    dtype, read as numbers). Among the rows with size ``s``, taken in a random order, every
    ``s`` consecutive rows form a group. Group ``g`` of the chunk gets the surrogate number
    ``offset + p(g) + 1`` with ``p`` a random permutation of the chunk's rows, so numbers are
    unique within the chunk, unrelated to the sizes, and (``offset`` being the number of rows
    emitted before the chunk) unique across chunks. Returns ``Int64`` keys for a
    ``sequence`` spec and text for a ``token`` spec.
    """
    m = sizes.len()
    raw = sizes.cast(pl.Float64, strict=False).fill_nan(None)
    empty = raw.is_null().to_numpy()
    s = np.where(empty, 1.0, np.maximum(np.rint(raw.fill_null(1.0).to_numpy()), 1.0))
    s = s.astype(np.int64)
    shuffle = rng.random(m)
    slots = rng.permutation(m)
    order = np.lexsort((shuffle, s, empty))              # filled rows first, by size, shuffled
    n_filled = int((~empty).sum())
    filled = order[:n_filled]
    number = np.zeros(m, dtype=np.int64)
    if n_filled:
        ss = s[filled]
        first = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
        run = np.repeat(first, np.diff(np.r_[first, n_filled]))
        within = (np.arange(n_filled) - run) // ss            # group number inside a size
        new_group = np.r_[True, (ss[1:] != ss[:-1]) | (within[1:] != within[:-1])]
        group = np.cumsum(new_group) - 1                      # group number inside the chunk
        number[filled] = int(offset) + slots[group] + 1
    keys: pl.Series
    if spec.kind == KIND_SEQUENCE:
        keys = pl.Series(sizes.name, number + int(spec.params["start"]),  # type: ignore[call-overload]
                         dtype=pl.Int64)
    elif spec.kind == KIND_TOKEN:
        prefix = str(spec.params["prefix"])
        keys = (prefix + pl.Series(sizes.name, number).cast(pl.String).str.zfill(6)
                ).alias(sizes.name)
    else:
        raise GenerationError(f"reference {sizes.name!r}: unknown kind {spec.kind!r}")
    return pl.select(pl.when(pl.Series(empty)).then(None).otherwise(keys)
                     .alias(sizes.name)).to_series()


def finish_references(df: pl.DataFrame, references: Mapping[str, ModelSpec], offset: int,
                      rng_for: Callable[[str], np.random.Generator]) -> pl.DataFrame:
    """Replace the group sizes in the reference columns of a finished chunk by fresh keys
    (:func:`assign_keys`); ``rng_for(column)`` gives the stream of each column."""
    done: list[pl.Series] = []
    for col, spec in references.items():
        if col in df.columns:
            done.append(assign_keys(df.get_column(col), spec, offset, rng_for(col)))
    return df.with_columns(done) if done else df


def describe(references: Mapping[str, ModelSpec]) -> dict[str, Any]:
    return {c: s.kind for c, s in references.items()}
