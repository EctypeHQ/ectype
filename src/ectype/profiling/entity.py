"""Entity groups (ADR-0013): the attributes of a repeated entity are read from its key.

A table that repeats an entity on many rows (the lending bank on every loan, the contractor on
every permit, the hospital on every stay) carries, next to the column that names the entity,
columns that describe it: its city, its registration number, its phone. Each value of the *key*
has one value of each *attribute*. Modeled as separate categoricals these columns are tied by
pairwise conditional tables and rare-level pooling at best, and a synthetic row then names one
bank with the city of a second and the registration number of a third.

:func:`plan_entities` finds such groups (or takes the ones the user declared) and the profiler
records them in ``manifest.model.entities``. A group is **a step after decoding**
(:class:`EntityEncoder`), on the generated values; marginals, encodings and the joint model
are fitted and sampled exactly as without it:

* the **key** is what it was: a categorical in the joint model, with its frequencies, its
  pooled rare levels and its dependence on the other columns;
* an **attribute** of a generated row is replaced by the entry of the group's table,
  ``attribute = table[key]``, so every row of an entity carries that entity's values;
* a row whose key has **no entry** (a pooled rare key, an empty key, a key whose rows
  disagree) keeps the attribute the model generated for it, as before, as long as that
  value is one the source rows without an entry hold: a pooled entity has the attributes of
  the pooled rows, drawn by the joint model with the other columns. A value that only
  entities with an entry have (the name of a large bank next to a pooled bank's key) is
  replaced by a draw from the attribute's distribution among the rows without an entry
  (its *rest*), which is mostly the pooled level ``__other__``;
* a group may have one **anchor**: the attribute with the most values among those with at
  most :data:`ANCHOR_MAX_LEVELS` (:data:`CHAIN_ANCHOR_LEVELS` when the joint model is the
  chain copula, which draws a nominal column of that many values whole; ADR-0023). A column
  of that few levels is what the joint model holds best, and other columns depend on it
  directly (the borrower's
  state on the bank's state), so the anchor is *not* overwritten. Instead the key follows
  it: a row whose key belongs to another anchor value gets a key drawn among the entities of
  its own (:meth:`EntityTable.reconcile`), by their frequencies. The other attributes are
  then read from that key. Rows on a pooled key stay there, so the pooled share is the
  model's. Where the anchor says nothing it is filled in like an attribute: an empty anchor
  beside a key that has one takes the key's, and a row without a key has the anchor that
  rows without a key have (usually none).

Acceptance (detected groups)
----------------------------
``key -> attribute`` is accepted when all of the following hold, on the rows that have a key.
The first two are the rule every relationship is held to (:mod:`ectype.profiling.tolerance`,
ADR-0015), with this module's meaning of "isolated":

* **It holds.** At most :data:`MAX_EXCEPTIONS` of the rows hold another value than most rows
  of their key do (``floor(0.005 n)``): a handful of stray rows is dirt wherever it falls.
* **Or it holds for nearly every entity.** A real directory is dirtier than that, and not at
  random: a company has a second phone line, two firms share a name. Up to
  :data:`MAX_DIRTY` of the rows may disagree when the disagreement is isolated, which for an
  entity means confined to a few keys: at least :data:`MIN_CONSISTENT_KEYS` of the kept key
  values must be consistent on their own (at most one row of the key, or
  :data:`MAX_EXCEPTIONS` of its rows, hold another value). A relationship that is only
  statistical (a ZIP code and its county, an office and the state of its clients) leaks a
  little in most keys and fails this; an entity table with a few ambiguous entries passes.
* **It says something.** If the attribute were unrelated to the key (its values shuffled over
  the rows), at least :data:`MIN_EVIDENCE_ROWS` rows would break the function, and the source
  breaks it in at most :data:`MAX_EVIDENCE_RATIO` of that number. A nearly constant column is
  a function of anything; it is not an attribute.
* **There is an entity table to speak of.** At least :data:`MIN_KEYS` key values are kept
  (seen on ``min_category_support`` rows or more), and they hold at least
  :data:`MIN_COVERAGE` of the rows with a key. Fewer levels are within reach of the
  conditional tables of the encoder; a table that serves a minority of the rows is not worth
  a second mechanism.
* **Key and attribute are filled together.** The kept key values must also hold at least
  :data:`MIN_COVERAGE` of the rows on which the key *or the attribute* is filled. A column
  that is empty on most rows where the attribute has a value cannot own it, however exactly
  it determines it on the few rows where both are present (an applicant who is sometimes the
  contractor does not determine the contractor).

Keys are categorical columns; attributes are categorical, boolean or whole-number columns
(a registration number or a ZIP stored as an integer is a label here, not a quantity), and,
since ADR-0023, *measured* numbers (a census tract's population share, a site's elevation)
when the key is not a personal (pseudonymised) column and the number is not half of a
coordinate pair (ADR-0017 models a place as one). A measured attribute is held to the same
rules: one value per key, and a stored value is held by ``min_category_support`` rows of
that key.

Planning
--------
Every attribute gets **one** key: of the keys that determine it, the one whose table gets
the most rows right (rows on a kept key value that hold the value most rows of that key hold;
then the key with the fewest distinct values, then the first in the table). Edges are settled
in that order and an edge that would close a cycle is dropped.

Of two columns that determine each other (a name and a registration number, a company and
its phone) one direction is dropped first: the key is the column that is the better key of
the *other* columns both determine (the sum of the rows its tables get right). Two banks
under one name have two streets, cities and numbers, so the street is the key and the name
its attribute; a company with a second phone line has one address, so the company is the key
and the second line is dirt. Without other columns to judge by, the key is the direction that
gets more rows right (the column with fewer empty cells), then the column with fewer
distinct values, then the first in the table. A key may itself be an attribute of another key: ``zip -> city -> state`` is
a chain of two groups, and a row whose ZIP is too rare to keep still gets the state of its
city. The anchor of a group is taken from everything its key determines, directly or through
such a chain, and only a key that is not itself looked up has one.

Disclosure
----------
A table entry ``(key, value)`` is stored only when at least ``min_category_support`` rows hold
exactly that pair, and the entries of one key are stored only as far as that many rows hold
all of them together: every stored tuple is backed by that many rows, the rule for a category
label. Keys below the support minimum have no entry (the key itself is pooled into
``__other__`` by its marginal, as before). Detection runs after pseudonymisation (ADR-0010),
so for a ``pseudonym`` key or attribute the table holds stand-in tokens: one entity has one
name token, one phone token and one address token on every row, and no source label is
stored. The rest of an attribute is the share of each of its levels among the rows without an
entry: a level is listed when at least ``min_category_support`` of those rows hold it (rarer
ones are left out), and the shares are coarsened. An anchor stores its value per key, like
an attribute, and nothing else.

Exceptions are not reproduced: a generated row whose key has an entry carries that entry.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ectype.errors import FingerprintError, ProfilingError
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import (
    OTHER,
    coarsen,
    count_minimum,
    distinct_kept,
    resolve_policy,
    stored_count,
    stored_rate,
)
from ectype.fingerprint.schema import (
    ColumnSchema,
    DisclosurePolicySpec,
    EntityAnchor,
    EntityAttribute,
    EntitySpec,
)
from ectype.io.values import (
    category_labels,
    column_to_values,
    is_date_number_column,
    values_to_column,
)
from ectype.profiling import tolerance
from ectype.rng import stream
from ectype.types import LogicalType, Role

__all__ = [
    "ANCHOR_MAX_LEVELS",
    "CHAIN_ANCHOR_LEVELS",
    "MAX_DIRTY",
    "MAX_EVIDENCE_RATIO",
    "MAX_EXCEPTIONS",
    "METHODS",
    "MIN_CONSISTENT_KEYS",
    "MIN_COVERAGE",
    "MIN_EVIDENCE_ROWS",
    "MIN_KEYS",
    "EntityEncoder",
    "EntityPlan",
    "EntityTable",
    "array_refs",
    "check_entities",
    "load_tables",
    "plan_entities",
]

METHODS = ("lookup",)
#: largest share of the rows with a key that may disagree with their key's value, wherever
#: the disagreeing rows are (the shared rule of ``profiling.tolerance``)
MAX_EXCEPTIONS = tolerance.STRAY
#: ... and the largest share when they are isolated, which here means confined to a few
#: keys: at least ``MIN_CONSISTENT_KEYS`` of the kept key values are consistent on their own
#: (at most one row, or ``MAX_EXCEPTIONS`` of the key's rows, hold another value)
MAX_DIRTY = tolerance.DIRTY
MIN_CONSISTENT_KEYS = tolerance.CONSISTENT_KEYS
#: fewest kept key values (seen on ``min_category_support`` rows or more) of a detected group
MIN_KEYS = 30
#: ... and the smallest share of the rows with a key that those values must hold; for an
#: edge, also of the rows on which the key or the attribute is filled
MIN_COVERAGE = 0.5
#: rows that would break the function if the attribute were unrelated to the key: at least ...
MIN_EVIDENCE_ROWS = 100
#: ... and the source may break it in at most this share of them
MAX_EVIDENCE_RATIO = 0.1
#: most distinct values of an attribute that can be the anchor of its group
ANCHOR_MAX_LEVELS = 64
#: a key is shared by two values of an attribute when the second holds this share of its rows
SHARED_KEY_SHARE = 0.2
#: ... when the joint model is the chain copula, which models a nominal column of up to this
#: many values as atoms, each drawn whole (ADR-0008's ``MAX_ATOMS``; ADR-0023)
CHAIN_ANCHOR_LEVELS = 255
#: most (key, attribute) pairs examined
_MAX_PAIRS = 4000
#: pairs are screened on a sample of this many rows first ...
_SCREEN_ROWS = 100_000
#: ... and dropped when the sample breaks the function this many times more often than allowed
_SCREEN_FACTOR = 4.0
#: a pair refused with at most this share of exceptions is reported as a near miss
_NEAR_MISS = tolerance.NEAR_MISS

_STATE_NONE, _STATE_VALUE, _STATE_NULL = 0, 1, 2
_KEY_TYPES = (LogicalType.CATEGORICAL,)
_ROLES = (Role.FEATURE, Role.PSEUDONYM)
#: stands for an empty anchor cell while rows are grouped by anchor value
_EMPTY = "\x00"


def _labels(s: pl.Series) -> pl.Series:
    if s.dtype.is_float():
        s = s.fill_nan(None)
    return category_labels(s).cast(pl.String)


# One label per value, whatever form the frame holds it in. The profiler's frame holds a
# column as the source does after the profiler's own conversions (numbers parsed from text,
# dates read from whole numbers); the frame being decoded holds it as the codec writes it (a
# 0/1 number that is a boolean as ``True``/``False``, numbers kept as text as text). Both are
# labelled here by their value, so a stored label is found on either side, and a label of a
# fingerprint written before this rule is put in the same form when its table is loaded.
_LABELLED_BY_VALUE = (LogicalType.CONTINUOUS, LogicalType.DISCRETE, LogicalType.DATETIME)


def _number_labels(v: np.ndarray) -> pl.Series:
    """Canonical labels of numbers: a whole number without a decimal point (``1``, not
    ``1.0``), any other number as Polars writes a float; NaN is a null label."""
    x = np.asarray(v, dtype=np.float64)
    whole = np.isfinite(x) & (x == np.rint(x)) & (np.abs(x) < 2.0 ** 53)
    text = pl.Series(np.where(np.isfinite(x), x, 0.0)).cast(pl.String).to_numpy().astype(object)
    ints = np.where(whole, x, 0.0).astype(np.int64).astype(str).astype(object)
    out = np.where(whole, ints, text)
    out = np.where(np.isfinite(x), out, np.array(None, dtype=object))
    return pl.Series(out.tolist(), dtype=pl.String)


def _truth(s: pl.Series, col: ColumnSchema) -> np.ndarray:
    """1.0 / 0.0 / NaN per row of a boolean column in any form (Boolean, 0/1 numbers, source
    labels, ``True``/``False`` labels)."""
    if s.dtype == pl.Boolean:
        return s.cast(pl.Float64).fill_null(np.nan).to_numpy()
    if s.dtype.is_numeric():
        x = s.cast(pl.Float64).fill_null(np.nan).to_numpy()
        return np.where(np.isfinite(x), (x != 0).astype(np.float64), np.nan)
    out = np.full(s.len(), np.nan)
    labels = s.cast(pl.String).to_list()
    true = str(col.bool_labels[1]) if col.bool_labels else None
    false = str(col.bool_labels[0]) if col.bool_labels else None
    for i, lab in enumerate(labels):
        if lab is None or lab == OTHER:
            continue
        if true is not None and lab == true:
            out[i] = 1.0
        elif false is not None and lab == false:
            out[i] = 0.0
        elif lab.strip().lower() in _TRUE_LABELS:
            out[i] = 1.0
        elif lab.strip().lower() in _FALSE_LABELS:
            out[i] = 0.0
    return out


_TRUE_LABELS = frozenset({"1", "1.0", "true", "t", "yes", "y"})
_FALSE_LABELS = frozenset({"0", "0.0", "false", "f", "no", "n"})


def entity_labels(s: pl.Series, col: ColumnSchema | None) -> pl.Series:
    """The canonical label of every value of ``s`` (column ``col``), the same for the
    profiler's frame and a decoded one: ``True``/``False`` for a boolean, the number for a
    numeric column (numbers kept as text included), the epoch value for a date or timestamp
    (dates written as whole numbers included); other columns as ``category_labels``. Without
    a schema, ``category_labels``."""
    if col is None:
        return _labels(s)
    lt = col.logical_type
    if lt == LogicalType.BOOLEAN:
        t = _truth(s, col)
        out = np.where(np.isnan(t), np.array(None, dtype=object),
                       np.where(t > 0, "True", "False").astype(object))
        return pl.Series(s.name, out.tolist(), dtype=pl.String)
    if lt in _LABELLED_BY_VALUE:
        if lt != LogicalType.DATETIME and s.dtype == pl.String:
            v = column_to_values(s, col) if col.pattern else                 s.str.strip_chars().cast(pl.Float64, strict=False).fill_null(np.nan).to_numpy()
        elif s.dtype.is_float():
            v = s.fill_nan(None).cast(pl.Float64).fill_null(np.nan).to_numpy()
        else:
            v = column_to_values(s, col)
        return _number_labels(np.asarray(v, dtype=np.float64)).alias(s.name)
    return _labels(s)


def stored_labels(labels: np.ndarray, col: ColumnSchema | None) -> np.ndarray:
    """Stored labels (str, ``""`` where there is none) in the canonical form of
    :func:`entity_labels`. A fingerprint written before this form labelled a 0/1 boolean
    ``"0"``/``"1"``, a float series ``"1.0"`` and a timestamp as text; each is read here as
    the value it names."""
    lab = np.asarray(labels).astype(str)
    if col is None or lab.size == 0:
        return lab
    lt = col.logical_type
    s = pl.Series(lab.tolist(), dtype=pl.String)
    if lt == LogicalType.BOOLEAN:
        t = _truth(s, col)
        out = np.where(np.isnan(t), lab, np.where(t > 0, "True", "False"))
        return np.asarray(out).astype(str)
    if lt in _LABELLED_BY_VALUE:
        v = s.cast(pl.Float64, strict=False).fill_null(np.nan).to_numpy()
        if lt == LogicalType.DATETIME:
            text = np.isnan(v) & (lab != "")
            if text.any():         # a date or timestamp stored as text by an earlier engine
                plain = col.model_copy(update={"pattern": None})                     if is_date_number_column(col) else col
                v[text] = column_to_values(pl.Series(lab[text].tolist(), dtype=pl.String), plain)
        known = np.isfinite(v)
        canon = _number_labels(v).fill_null("").to_numpy().astype(str)
        return np.where(known, canon, lab).astype(str)
    return lab


def entity_values(labels: pl.Series, model: pl.Series, col: ColumnSchema | None) -> pl.Series:
    """Canonical labels as the values of the decoded column ``model``: through the column's
    own codec for a boolean, numeric or date column, so a stored value is written as the
    model writes it; as :func:`_like` otherwise."""
    if col is None or col.logical_type not in (LogicalType.BOOLEAN, *_LABELLED_BY_VALUE):
        return _like(labels, model)
    if col.logical_type == LogicalType.BOOLEAN:
        v = _truth(labels.cast(pl.String), col)
    else:
        v = labels.cast(pl.Float64, strict=False).fill_null(np.nan).to_numpy()
    out = values_to_column(np.asarray(v, dtype=np.float64), col).alias(model.name)
    if out.dtype != model.dtype:
        cast = out.cast(model.dtype, strict=False)
        if cast.null_count() == out.null_count():
            return cast
    return out


def _like(labels: pl.Series, model: pl.Series) -> pl.Series:
    """Labels as values of the kind ``model`` (a decoded column) holds."""
    dtype = model.dtype
    if dtype == pl.String:
        return labels
    if dtype == pl.Boolean:
        return pl.select(pl.when(labels == "True").then(True).when(labels == "False")
                         .then(False).otherwise(None).alias(labels.name)).to_series()
    if dtype.is_numeric():
        num = labels.cast(pl.Float64, strict=False)
        return (num.round(0) if dtype.is_integer() else num).cast(dtype, strict=False)
    return labels.cast(dtype, strict=False)


# ---------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------


@dataclass
class _Attribute:
    column: str
    values: np.ndarray            # str per key ("" where there is no value)
    state: np.ndarray             # int8 per key: 0 no entry, 1 value, 2 empty
    missing_state: int = _STATE_NONE
    missing_value: str | None = None
    rest_levels: np.ndarray | None = None      # str: values a row without an entry may hold
    rest_probs: np.ndarray | None = None       # float, aligned
    rest_null: float = 0.0                     # ... and the share of empty cells among them


@dataclass
class _Anchor:
    column: str
    values: np.ndarray            # as for an attribute
    state: np.ndarray
    missing_state: int = _STATE_NONE
    missing_value: str | None = None


@dataclass
class EntityTable:
    """One entity group with its table in memory (the compiled form of an ``EntitySpec``)."""

    key: str
    keys: np.ndarray              # str, distinct
    attributes: list[_Attribute]
    anchor: _Anchor | None = None
    source: str | None = None
    #: the schemas of the group's columns: labels are canonical (:func:`entity_labels`) when
    #: a column's schema is known
    schemas: dict[str, ColumnSchema] = field(default_factory=dict)

    def _lab(self, s: pl.Series) -> pl.Series:
        return entity_labels(s, self.schemas.get(str(s.name)))

    def _val(self, labels: pl.Series, model: pl.Series) -> pl.Series:
        return entity_values(labels, model, self.schemas.get(str(model.name)))

    def canonical(self, schemas: Mapping[str, ColumnSchema]) -> EntityTable:
        """This table with its stored labels in the canonical form (:func:`stored_labels`)
        and the schemas kept for labelling decoded rows. Idempotent; a fingerprint written
        before the canonical form gets its labels read as the values they name."""
        mine = {c: schemas[c] for c in self.columns() if c in schemas}
        keys = stored_labels(self.keys, mine.get(self.key))

        def miss(v: str | None, col: ColumnSchema | None) -> str | None:
            return None if v is None else str(stored_labels(np.array([v]), col)[0])

        attrs = []
        for a in self.attributes:
            col = mine.get(a.column)
            attrs.append(_Attribute(
                a.column, stored_labels(a.values, col), a.state, a.missing_state,
                miss(a.missing_value, col),
                None if a.rest_levels is None else stored_labels(a.rest_levels, col),
                a.rest_probs, a.rest_null))
        anchor = None
        if self.anchor is not None:
            col = mine.get(self.anchor.column)
            anchor = _Anchor(self.anchor.column, stored_labels(self.anchor.values, col),
                             self.anchor.state, self.anchor.missing_state,
                             miss(self.anchor.missing_value, col))
        if np.unique(keys).size != keys.size:     # two old labels name one value
            keys = self.keys
        return EntityTable(self.key, keys, attrs, anchor, self.source, mine)

    def columns(self) -> list[str]:
        return [self.key, *(a.column for a in self.attributes),
                *([self.anchor.column] if self.anchor is not None else [])]

    def index(self, key_labels: pl.Series) -> np.ndarray:
        """Row of the table for each key label (``-1``: not in the table, ``-2``: empty)."""
        n = key_labels.len()
        if self.keys.size == 0:
            idx = np.full(n, -1, dtype=np.int64)
        else:
            idx = key_labels.replace_strict(
                pl.Series(self.keys, dtype=pl.String),
                pl.Series(np.arange(self.keys.size, dtype=np.int64)),
                default=-1, return_dtype=pl.Int64).fill_null(-1).to_numpy()
        return np.where(key_labels.is_null().to_numpy(), -2, idx)

    def lookup(self, attr: _Attribute | _Anchor, idx: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
        """``(state, value)`` per row for the table rows ``idx`` (see :meth:`index`)."""
        inside = idx >= 0
        safe = np.where(inside, idx, 0)
        if self.keys.size:
            state = np.where(inside, attr.state[safe], _STATE_NONE).astype(np.int8)
            value = np.where(inside, attr.values[safe], "")
        else:
            state = np.zeros(idx.size, dtype=np.int8)
            value = np.full(idx.size, "", dtype=str)
        empty = idx == -2
        if empty.any():
            state = np.where(empty, attr.missing_state, state).astype(np.int8)
            value = np.where(empty, attr.missing_value or "", value)
        return state, value

    def disagreeing(self, df: pl.DataFrame) -> np.ndarray:
        """Rows whose key (or whose lack of a key) has an entry for another anchor value than
        the row holds."""
        anchor = self.anchor
        if anchor is None or anchor.column not in df.columns or self.key not in df.columns:
            return np.zeros(df.height, dtype=bool)
        state, value = self.lookup(anchor, self.index(self._lab(df.get_column(self.key))))
        have = self._lab(df.get_column(anchor.column))
        empty = have.is_null().to_numpy()
        same = have.fill_null("").to_numpy().astype(str) == value
        agrees = np.where(state == _STATE_VALUE, ~empty & same,
                          np.where(state == _STATE_NULL, empty, True))
        return np.asarray(~agrees, dtype=bool)

    def reconcile(self, df: pl.DataFrame, weights: Mapping[str, float],
                  u: np.ndarray) -> pl.DataFrame:
        """Make the key agree with the anchor.

        A row whose key has an entry for another anchor value than the row's gets a new key:
        one of the keys of its anchor value, by their frequencies (``weights``: label ->
        probability, the key's marginal). When no key has that anchor value the row goes to
        the pooled ``__other__`` key, or is left alone when the key has no pooled level. ``u``
        holds one uniform number per row. Rows whose key is pooled or without an entry for
        the anchor are consistent with any anchor value and are never touched.

        The anchor itself changes only where it says nothing about the entity: a row whose
        anchor is empty while its key has a value for it (and no key has an empty anchor)
        takes that value, and a row whose key is empty takes the entry of rows without a key.
        """
        anchor = self.anchor
        off = self.disagreeing(df)
        if anchor is None or not off.any():
            return df
        key = self._lab(df.get_column(self.key))
        idx = self.index(key)
        state, value = self.lookup(anchor, idx)
        seen = df.get_column(anchor.column)
        labels = self._lab(seen)
        # rows the anchor is filled in on: no key, or no anchor where every key has one
        fill = off & ((idx == -2) | (labels.is_null().to_numpy() & (state == _STATE_VALUE)
                                     & ~np.any(anchor.state == _STATE_NULL)))
        if fill.any():
            entry = self._val(pl.Series(anchor.column, value, dtype=pl.String), seen)
            if entry.dtype != seen.dtype:
                seen, entry = seen.cast(pl.String), entry.cast(pl.String)
            df = df.with_columns(pl.select(
                pl.when(pl.Series(fill & (state == _STATE_VALUE))).then(entry)
                .when(pl.Series(fill)).then(None).otherwise(seen)
                .alias(anchor.column)).to_series())
        bad = np.flatnonzero(off & ~fill)
        if bad.size == 0:
            return df
        have = labels.fill_null(_EMPTY).to_numpy().astype(str)
        pooled = OTHER if OTHER in weights else None
        w = np.asarray([float(weights.get(k, 0.0)) for k in self.keys.tolist()])
        new = key.to_numpy().astype(object)
        wanted = have[bad]
        for a in np.unique(wanted):
            rows = bad[wanted == a]
            if a == _EMPTY:
                cand = np.flatnonzero(anchor.state == _STATE_NULL)
            else:
                cand = np.flatnonzero((anchor.state == _STATE_VALUE) & (anchor.values == a))
            mass = w[cand]
            total = float(mass.sum())
            if total <= 0.0:
                if pooled is not None:
                    new[rows] = pooled
                continue
            pick = np.searchsorted(np.cumsum(mass) / total, u[rows], side="right")
            new[rows] = self.keys[cand][np.minimum(pick, cand.size - 1)]
        labels = pl.Series(self.key, new.tolist(), dtype=pl.String)
        return df.with_columns(self._val(labels, df.get_column(self.key)).alias(self.key))

    def rest_columns(self) -> list[str]:
        """The attributes that have a rest: one uniform number per row is needed for each."""
        return [a.column for a in self.attributes if a.rest_levels is not None]

    def _rest(self, attr: _Attribute, have: pl.Series, open_rows: np.ndarray,
              u: np.ndarray) -> pl.Series:
        """``have`` with the values of ``open_rows`` (rows without an entry) that no source
        row without an entry holds replaced by draws from the attribute's rest."""
        levels, probs = attr.rest_levels, attr.rest_probs
        if levels is None or probs is None or not open_rows.any():
            return have
        labels = self._lab(have)
        known = labels.is_in(pl.Series(levels, dtype=pl.String).implode()).fill_null(False)
        fine = known.to_numpy() | (labels.is_null().to_numpy() & (attr.rest_null > 0.0))
        redo = np.flatnonzero(open_rows & ~fine)
        mass = np.r_[np.asarray(probs, dtype=np.float64), attr.rest_null]
        if redo.size == 0 or mass.sum() <= 0.0:
            return have
        pick = np.searchsorted(np.cumsum(mass) / mass.sum(), u[redo], side="right")
        pick = np.minimum(pick, mass.size - 1)
        new = labels.to_numpy().astype(object)
        new[redo] = np.r_[np.asarray(levels).astype(object), [None]][pick]
        drawn = self._val(pl.Series(have.name, new.tolist(), dtype=pl.String), have)
        if drawn.dtype != have.dtype:
            have = have.cast(pl.String)
        mask = np.zeros(have.len(), dtype=bool)
        mask[redo] = True
        return pl.select(pl.when(pl.Series(mask)).then(drawn).otherwise(have)
                         .alias(have.name)).to_series()

    def apply(self, df: pl.DataFrame, uniforms: Mapping[str, np.ndarray] | None = None
              ) -> pl.DataFrame:
        """Replace the attributes of ``df`` by the entries of its keys. A row whose key has no
        entry keeps what it holds; with ``uniforms`` (one array of uniform numbers per column
        of :meth:`rest_columns`), a value such a row cannot have is drawn again from the
        attribute's rest. Columns ``df`` lacks are skipped."""
        if self.key not in df.columns:
            return df
        idx = self.index(self._lab(df.get_column(self.key)))
        done: list[pl.Series] = []
        for attr in self.attributes:
            if attr.column not in df.columns:
                continue
            state, value = self.lookup(attr, idx)
            have = df.get_column(attr.column)
            if uniforms is not None and attr.column in uniforms:
                have = self._rest(attr, have, state == _STATE_NONE, uniforms[attr.column])
            entry = self._val(pl.Series(attr.column, value, dtype=pl.String), have)
            if entry.dtype != have.dtype:                     # e.g. an Enum without the label
                have, entry = have.cast(pl.String), entry.cast(pl.String)
            done.append(pl.select(
                pl.when(pl.Series(state == _STATE_VALUE)).then(entry)
                .when(pl.Series(state == _STATE_NULL)).then(None)
                .otherwise(have).alias(attr.column)).to_series())
        return df.with_columns(done) if done else df

    def to_spec(self, store: ArrayStore) -> EntitySpec:
        base = f"entity.{self.key}"

        def put(what: str, column: str, arr: np.ndarray, dtype: Any) -> str:
            return store.put(f"{base}.{what}.{column}", np.asarray(arr, dtype=dtype))

        attrs = [EntityAttribute(
            column=a.column, values=put("values", a.column, a.values, str),
            state=put("state", a.column, a.state, np.int8),
            missing_state=int(a.missing_state), missing_value=a.missing_value,
            rest_levels=None if a.rest_levels is None
            else put("rest_levels", a.column, a.rest_levels, str),
            rest_probs=None if a.rest_probs is None
            else put("rest_probs", a.column, a.rest_probs, np.float64),
            rest_null=float(a.rest_null))
            for a in self.attributes]
        anchor = None
        if self.anchor is not None:
            a = self.anchor
            anchor = EntityAnchor(
                column=a.column, values=put("values", a.column, a.values, str),
                state=put("state", a.column, a.state, np.int8),
                missing_state=int(a.missing_state), missing_value=a.missing_value)
        return EntitySpec(key=self.key, attributes=attrs, anchor=anchor, source=self.source,
                          keys=store.put(f"{base}.keys", np.asarray(self.keys, dtype=str)))

    @classmethod
    def from_spec(cls, spec: EntitySpec, store: ArrayStore) -> EntityTable:
        keys = np.asarray(store.get(spec.keys)).astype(str)

        def table(column: str, values_ref: str, state_ref: str
                  ) -> tuple[np.ndarray, np.ndarray]:
            values = np.asarray(store.get(values_ref)).astype(str)
            state = np.asarray(store.get(state_ref)).astype(np.int8)
            if values.shape != keys.shape or state.shape != keys.shape:
                raise FingerprintError(f"entity group of {spec.key!r}: the table of "
                                       f"{column!r} does not match its keys")
            return values, state

        attrs = []
        for a in spec.attributes:
            attr = _Attribute(a.column, *table(a.column, a.values, a.state),
                              int(a.missing_state), a.missing_value)
            if a.rest_levels is not None and a.rest_probs is not None:
                levels = np.asarray(store.get(a.rest_levels)).astype(str)
                probs = np.asarray(store.get(a.rest_probs), dtype=np.float64)
                if levels.shape != probs.shape or np.any(probs < 0) \
                        or not np.all(np.isfinite(probs)):
                    raise FingerprintError(f"entity group of {spec.key!r}: malformed rest "
                                           f"of {a.column!r}")
                attr.rest_levels, attr.rest_probs = levels, probs
                attr.rest_null = float(a.rest_null)
            attrs.append(attr)
        anchor = None
        if spec.anchor is not None:
            anchor = _Anchor(spec.anchor.column,
                             *table(spec.anchor.column, spec.anchor.values, spec.anchor.state),
                             int(spec.anchor.missing_state), spec.anchor.missing_value)
        return cls(spec.key, keys, attrs, anchor, spec.source)


#: the guard on a fitted group (``check_tables``) notes a group whose generated keys are found
#: in its table less than this share of the times its source keys are ...
CHECK_MIN_FOUND_RATIO = 0.5
#: ... or whose generated rows disagree with their key's anchor this much more often than the
#: source's rows do (a model that ties key and anchor loosely stays well below it; labels that
#: do not match, the defect this guards against, put it near 1)
CHECK_MAX_EXTRA_DISAGREEMENT = 0.5


def check_tables(tables: Sequence[EntityTable], source: pl.DataFrame,
                 sample: pl.DataFrame, policy: DisclosurePolicySpec | str | None
                 ) -> list[dict[str, Any]]:
    """For each group, whether rows drawn from the fitted model (``sample``, decoded before
    the groups run) meet its table as the source rows do: the share of rows with a key whose
    key has an entry (``found``), and the share of those that hold another anchor value than
    their key's entry (``disagree``), each next to the source's. A group with ``ok`` false
    would serve, or reassign, its rows at a rate the fit did not see: its key gets a note."""
    pol = resolve_policy(policy)
    out: list[dict[str, Any]] = []

    def share(hits: np.ndarray, rows: int) -> float:
        # a stored count over the table's rows (ADR-0031)
        return stored_count(int(hits.sum()), rows, pol) / rows if rows else 0.0

    def rates(df: pl.DataFrame, t: EntityTable) -> tuple[float, float]:
        keys = t._lab(df.get_column(t.key))
        idx = t.index(keys)
        have = idx != -2
        found = share(idx[have] >= 0, int(have.sum())) if have.any() else 0.0
        if t.anchor is None or t.anchor.column not in df.columns:
            return found, 0.0
        off = t.disagreeing(df)
        inside = idx >= 0
        return found, share(off[inside], int(inside.sum())) if inside.any() else 0.0

    for t in tables:
        if t.key not in source.columns or t.key not in sample.columns:
            continue
        f_src, d_src = rates(source, t)
        f_gen, d_gen = rates(sample, t)
        ok = (f_gen >= CHECK_MIN_FOUND_RATIO * f_src
              and d_gen <= d_src + CHECK_MAX_EXTRA_DISAGREEMENT)
        out.append({"key": t.key, "anchor": t.anchor.column if t.anchor else None,
                    "found_source": coarsen(f_src, pol), "found_model": coarsen(f_gen, pol),
                    "disagree_source": coarsen(d_src, pol),
                    "disagree_model": coarsen(d_gen, pol), "ok": bool(ok)})
    return out


def check_note(record: Mapping[str, Any]) -> str:
    """The note of a group whose check failed."""
    what = (f"generated keys have an entry {record['found_model']:.0%} of the time "
            f"(source {record['found_source']:.0%})")
    if record.get("anchor"):
        what += (f", and hold another {record['anchor']!r} than their entry "
                 f"{record['disagree_model']:.0%} of the time (source "
                 f"{record['disagree_source']:.0%})")
    return (f"entity group check: {what}; generated rows will be served or reassigned at a "
            f"rate the source does not show (ADR-0013)")


def load_tables(specs: Sequence[EntitySpec], store: ArrayStore,
                schemas: Mapping[str, ColumnSchema] | None = None) -> list[EntityTable]:
    """The compiled tables; with ``schemas`` their labels are canonical
    (:meth:`EntityTable.canonical`), as a fit now stores them."""
    tables = [EntityTable.from_spec(s, store) for s in specs]
    return [t.canonical(schemas) for t in tables] if schemas is not None else tables


def array_refs(specs: Sequence[EntitySpec]) -> list[str]:
    """Every array the entity groups reference."""
    refs: list[str] = []
    for g in specs:
        refs.append(g.keys)
        for a in g.attributes:
            refs += [a.values, a.state]
            refs += [r for r in (a.rest_levels, a.rest_probs) if r is not None]
        if g.anchor is not None:
            refs += [g.anchor.values, g.anchor.state]
    return refs


def check_entities(specs: Sequence[EntitySpec], schemas: Mapping[str, ColumnSchema],
                   generated: Sequence[str]) -> list[str]:
    """Problems that make ``specs`` unusable (empty when they are fine). ``generated`` are
    the columns decoding produces (modeled features and transform targets)."""
    problems: list[str] = []
    have = set(generated)
    seen: set[str] = set()
    for spec in specs:
        what = f"entity group of {spec.key!r}"
        if spec.method not in METHODS:
            problems.append(f"{what}: unknown method {spec.method!r}")
        if spec.key not in schemas:
            problems.append(f"{what}: unknown key column")
        elif spec.key not in have:
            problems.append(f"{what}: the key is not a column decoding generates")
        if not spec.attributes and spec.anchor is None:
            problems.append(f"{what}: no attributes")
        if spec.anchor is not None and spec.key in seen:
            problems.append(f"{what}: a key that is looked up cannot follow an anchor")
        for column in [a.column for a in spec.attributes] + (
                [spec.anchor.column] if spec.anchor is not None else []):
            if column not in schemas:
                problems.append(f"{what}: unknown column {column!r}")
            elif column not in have:
                problems.append(f"{what}: {column!r} is not a column decoding generates")
            if column == spec.key:
                problems.append(f"{what}: {column!r} is its own key")
        for a in spec.attributes:
            if a.column in seen:
                problems.append(f"{what}: attribute {a.column!r} is looked up more than once")
            seen.add(a.column)
        if spec.anchor is not None and spec.anchor.column in seen:
            problems.append(f"{what}: the anchor {spec.anchor.column!r} is looked up from "
                            f"another key")
    return problems


# ---------------------------------------------------------------------------------------------
# Encoder facade
# ---------------------------------------------------------------------------------------------


class EntityEncoder:
    """An encoder whose decoded rows go through the entity groups.

    ``base`` is the encoder beneath (a :class:`~ectype.models.encoding.MixedEncoder`, or a
    :class:`~ectype.profiling.structure.StructuredEncoder` over one); ``inner`` is the
    innermost ``MixedEncoder``, as for a ``StructuredEncoder``. Columns, latent columns and
    ``encode`` are the base's: the groups change values, not columns.

    ``decode`` runs the groups in their order on the decoded rows: the key is first made to
    agree with the group's anchor (:meth:`EntityTable.reconcile`), then the attributes are
    read from the key (:meth:`EntityTable.apply`). From the ``rng`` given to ``decode`` one
    uniform number per row is drawn for the anchor of a group and then for each of its
    attributes that has a rest, in the order of the groups and of their attributes, whether or
    not a row needs it; nothing else here is random. ``complete`` only reads the attributes:
    it is idempotent on rows that went through ``decode``.
    """

    def __init__(self, base: Any, tables: Sequence[EntityTable]) -> None:
        self.base = base
        self.inner = getattr(base, "inner", base)
        self.tables = list(tables)
        self.columns = list(base.columns)

    @property
    def latent_columns(self) -> list[str]:
        return list(self.base.latent_columns)

    @property
    def conditional_parents(self) -> dict[str, str]:
        return dict(self.base.conditional_parents)

    @property
    def missing_rates(self) -> dict[str, float]:
        return dict(self.base.missing_rates)

    @property
    def missing_columns(self) -> list[str]:
        return list(self.base.missing_columns)

    def encode(self, df: pl.DataFrame, rng: np.random.Generator, **options: Any
               ) -> np.ndarray:
        return np.asarray(self.base.encode(df, rng, **options))

    def encode_columns(self, df: pl.DataFrame, names: list[str] | tuple[str, ...],
                       rng: np.random.Generator) -> np.ndarray:
        """The latent scores of ``names`` from the encoder it wraps (ADR-0030)."""
        return np.asarray(self.base.encode_columns(df, names, rng))

    def weights(self, key: str) -> dict[str, float]:
        """Label -> probability of a key column, from its marginal."""
        marginal = self.inner.marginals.get(key)
        labels = getattr(marginal, "labels", None)
        probs = getattr(marginal, "probs", None)
        if labels is None or probs is None:
            return {}
        col = next((t.schemas[key] for t in self.tables if key in t.schemas), None)
        canon = stored_labels(np.asarray(labels).astype(str), col)
        out: dict[str, float] = {}
        for lab, p in zip(canon.tolist(), np.asarray(probs).tolist()):
            out[str(lab)] = out.get(str(lab), 0.0) + float(p)
        return out

    def apply(self, df: pl.DataFrame, rng: np.random.Generator | None = None, *,
              reconcile: bool = True) -> pl.DataFrame:
        if reconcile and rng is None:
            rng = stream(0, "entity")
        for t in self.tables:
            if t.key not in df.columns:
                continue
            uniforms = None
            if reconcile and rng is not None:
                if t.anchor is not None:
                    df = t.reconcile(df, self.weights(t.key), rng.random(df.height))
                uniforms = {c: rng.random(df.height) for c in t.rest_columns()}
            df = t.apply(df, uniforms)
        return df

    def complete(self, df: pl.DataFrame) -> pl.DataFrame:
        out = self.base.complete(df) if hasattr(self.base, "complete") else df
        return self.apply(out, reconcile=False)

    def decode(self, z: np.ndarray, rng: np.random.Generator | None = None) -> pl.DataFrame:
        return self.apply(self.base.decode(z, rng), rng)


# ---------------------------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------------------------


@dataclass
class _Coded:
    col: ColumnSchema
    labels: list[str]             # distinct values, sorted
    codes: np.ndarray             # int32 per row, -1 for an empty cell
    order: int                    # position in the table

    @property
    def n_values(self) -> int:
        return len(self.labels)


def _code(df: pl.DataFrame, col: ColumnSchema, order: int) -> _Coded:
    lab = entity_labels(df.get_column(col.name), col)
    uniq = lab.drop_nulls().unique().sort()
    if uniq.len() == 0:
        return _Coded(col, [], np.full(lab.len(), -1, dtype=np.int32), order)
    codes = np.asarray(uniq.search_sorted(lab.fill_null(uniq[0])).to_numpy(), dtype=np.int32)
    codes = np.where(lab.is_null().to_numpy(), np.int32(-1), codes)
    return _Coded(col, [str(x) for x in uniq.to_list()], codes, order)


def _modal(key: np.ndarray, val: np.ndarray, n_keys: int, n_vals: int
           ) -> tuple[np.ndarray, np.ndarray]:
    """For key ``0..n_keys-1``: the value code most of its rows hold (``val`` in
    ``0..n_vals-1``; ties go to the smallest code) and how many rows hold it. ``key`` and
    ``val`` list the rows that have a key."""
    best = np.full(n_keys, -1, dtype=np.int64)
    count = np.zeros(n_keys, dtype=np.int64)
    if key.size == 0:
        return best, count
    pair, cnt = np.unique(key.astype(np.int64) * np.int64(n_vals) + val,
                          return_counts=True)
    k, v = pair // n_vals, pair % n_vals
    order = np.lexsort((v, -cnt, k))
    first = np.r_[True, k[order][1:] != k[order][:-1]]
    top = order[first]
    best[k[top]] = v[top]
    count[k[top]] = cnt[top]
    return best, count


def _exceptions(key: np.ndarray, val: np.ndarray, n_keys: int, n_vals: int) -> int:
    return int(key.size - _modal(key, val, n_keys, n_vals)[1].sum())


@dataclass
class _Edge:
    key: str
    attribute: str
    rows: int                     # rows with a key
    exceptions: int
    shuffled: int                 # exceptions with the attribute shuffled over those rows
    kept_keys: int
    coverage: int                 # rows whose key value is kept
    declared: bool = False
    served: int = 0               # rows on a kept key that hold the value its table would give
    consistent: float = 1.0       # share of the kept keys that are consistent on their own
    #: how the exceptions were judged (``profiling.tolerance``); None for a declared edge
    verdict: tolerance.Verdict | None = None

    def record(self, policy: DisclosurePolicySpec) -> dict[str, Any]:
        rate = self.exceptions / max(self.rows, 1)
        shuffled = self.shuffled / max(self.rows, 1)
        if count_minimum(policy) > 1:
            # shares of the stored counts of the rows, as the column notes quote them
            # (ADR-0031, R6: the exact exceptions moved the stored rate by one row)
            rate = stored_rate(rate, max(self.rows, 1), policy)
            shuffled = stored_rate(shuffled, max(self.rows, 1), policy)
        return {"attribute": self.attribute,
                "exception_rate": coarsen(rate, policy) if self.exceptions else 0.0,
                **({"tolerance": self.verdict.tier} if self.verdict is not None else {}),
                "consistent_keys": coarsen(self.consistent, policy),
                "shuffled_exception_rate": coarsen(shuffled, policy),
                "declared": self.declared}


@dataclass
class EntityPlan:
    """What :func:`plan_entities` decided: the groups with their tables, in the order they
    run, a note for every column that takes part and a JSON-safe record."""

    tables: list[EntityTable] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    #: for whoever runs the fit, never stored: keys that several values of an attribute share
    shared_keys: list[str] = field(default_factory=list)
    notes: dict[str, str] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.tables)

    @property
    def attributes(self) -> list[str]:
        """The columns that are looked up (anchors are not)."""
        return [a.column for t in self.tables for a in t.attributes]

    @property
    def anchors(self) -> dict[str, str]:
        """Key -> anchor column of the groups that have one."""
        return {t.key: t.anchor.column for t in self.tables if t.anchor is not None}

    def view(self, base: Any) -> Any:
        """``base`` (an encoder) with the groups applied to what it decodes; ``base`` itself
        without groups."""
        return EntityEncoder(base, self.tables) if self.tables else base

    def specs(self, store: ArrayStore) -> list[EntitySpec]:
        return [t.to_spec(store) for t in self.tables]

    def annotate(self, columns: Sequence[ColumnSchema]) -> list[ColumnSchema]:
        return [c.model_copy(update={"notes": [*c.notes, self.notes[c.name]]})
                if c.name in self.notes else c for c in columns]


class _Detector:
    def __init__(self, df: pl.DataFrame, columns: Sequence[ColumnSchema],
                 policy: DisclosurePolicySpec, exclude: set[str], seed: int,
                 no_measures: set[str] | None = None) -> None:
        self.df = df
        #: columns that may not be a measured attribute (the halves of a coordinate pair)
        self.no_measures = set(no_measures or ())
        self.n = df.height
        self.policy = policy
        self.seed = seed
        self.support = max(int(policy.min_category_support), 1)
        self.order = {c.name: i for i, c in enumerate(columns)}
        self.schemas = {c.name: c for c in columns if c.name in df.columns}
        self.excluded = set(exclude)
        self.usable = {c.name: c for c in self.schemas.values()
                       if c.role in _ROLES and c.name not in exclude
                       and not c.name.startswith("__")}
        self._coded: dict[str, _Coded] = {}
        self._counts: dict[str, np.ndarray] = {}
        #: (key, attribute) -> exception rate of a pair that was refused narrowly
        self.near: dict[tuple[str, str], float] = {}
        if self.n > _SCREEN_ROWS:
            self.sample: np.ndarray | None = np.linspace(
                0, self.n - 1, _SCREEN_ROWS).round().astype(np.int64)
        else:
            self.sample = None

    # -- columns ------------------------------------------------------------------------------
    def coded(self, name: str) -> _Coded:
        if name not in self._coded:
            self._coded[name] = _code(self.df, self.schemas[name], self.order[name])
        return self._coded[name]

    def counts(self, name: str) -> np.ndarray:
        """Rows per value of a column."""
        if name not in self._counts:
            c = self.coded(name)
            self._counts[name] = np.bincount(c.codes[c.codes >= 0], minlength=c.n_values)
        return self._counts[name]

    def levels(self, name: str) -> int:
        """The number of distinct values of a column that the choices of keys and anchors
        read: under a minimum above 1 the values left with ``m - 1`` rows taken away, the
        rarest first (ADR-0031, R4: a value of fewer rows chooses nothing); under ``research``
        every value, as before."""
        if count_minimum(self.policy) <= 1:
            return self.coded(name).n_values
        return distinct_kept(self.counts(name), self.policy)

    def _unusable(self, name: str) -> str:
        if name in self.excluded:
            return ("it takes part in another structure (a sum, a transform or ordering, a "
                    "calendar, a computed or derived column, or a reference key)")
        return "not a modeled column"

    def can_be_key(self, name: str) -> str | None:
        col = self.usable.get(name)
        if col is None:
            return self._unusable(name)
        if col.logical_type not in _KEY_TYPES:
            return f"a key must be a categorical column (it is {col.logical_type.value})"
        return None

    def can_be_attribute(self, name: str) -> str | None:
        col = self.usable.get(name)
        if col is None:
            return self._unusable(name)
        lt = col.logical_type
        if lt in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
            return None
        if (lt == LogicalType.DISCRETE and col.integer_valued
                and col.physical_dtype.startswith(("Int", "UInt", "Float"))):
            return None
        if self.measured(name):
            if name in self.no_measures:
                return ("a coordinate of a place is modelled as one (ADR-0017), not read from "
                        "a key")
            return None
        return f"an attribute must be a categorical, boolean or numeric column (it is " \
               f"{lt.value})"

    def measured(self, name: str) -> bool:
        """A measured attribute (ADR-0023): a number that is not a whole-number label, such as
        a percentage or an amount that every row of an entity repeats."""
        col = self.schemas.get(name)
        if col is None:
            return False
        lt = col.logical_type
        return lt == LogicalType.CONTINUOUS or (
            lt == LogicalType.DISCRETE and not col.integer_valued
            and col.physical_dtype.startswith(("Int", "UInt", "Float")))

    def keys_per_value(self, key: str, attribute: str) -> float:
        """How many distinct values of ``key`` share the value of ``attribute`` that a row
        holds, on average over the rows with a key (an empty attribute cell is one value).
        Under a minimum above 1 a (value, key) pair counts only when at least ``m`` rows hold
        it, and only the rows of such pairs are averaged (ADR-0031, R2: a pair of fewer rows
        chooses no anchor)."""
        k, a = self.coded(key), self.coded(attribute)
        has = k.codes >= 0
        if not has.any():
            return math.inf
        kk = k.codes[has].astype(np.int64)
        vv = a.codes[has].astype(np.int64) + 1                  # 0: empty
        m = count_minimum(self.policy)
        if m > 1:
            code = vv * np.int64(k.n_values + 1) + kk
            pairs, inverse, held = np.unique(code, return_inverse=True, return_counts=True)
            kept = held >= m
            per_value = np.bincount(pairs[kept] // np.int64(k.n_values + 1),
                                    minlength=a.n_values + 1)
            rows = kept[inverse.reshape(-1)]
            return float(per_value[vv[rows]].mean()) if rows.any() else math.inf
        pairs = np.unique(vv * np.int64(k.n_values + 1) + kk)
        per_value = np.bincount(pairs // np.int64(k.n_values + 1), minlength=a.n_values + 1)
        return float(per_value[vv].mean())

    def kept(self, name: str) -> tuple[int, int, int]:
        """Kept values of a column (seen on the support minimum or more), the rows they
        hold, and the rows that have a value."""
        cnt = self.counts(name)
        keep = cnt >= self.support
        return int(keep.sum()), int(cnt[keep].sum()), int(cnt.sum())

    def is_table(self, name: str) -> str | None:
        """Why the values of ``name`` make no entity table worth having (None: they do)."""
        kept_keys, coverage, rows = self.kept(name)
        if kept_keys < MIN_KEYS:
            return f"fewer than {MIN_KEYS} key values are seen on {self.support} rows or more"
        if coverage < MIN_COVERAGE * rows:
            return (f"the key values seen on {self.support} rows or more hold less than "
                    f"{MIN_COVERAGE:.0%} of the rows")
        return None

    # -- one pair -----------------------------------------------------------------------------
    def edge(self, key: str, attribute: str, *, declared: bool = False) -> _Edge | str:
        """The edge ``key -> attribute`` when it is accepted, else the reason it is not."""
        if self.measured(attribute) and self.schemas[key].role == Role.PSEUDONYM:
            # a personal key: one exact number per person would be a measurement of that
            # person read back verbatim (ADR-0023); labels of a pseudonymised key are tokens
            return ("a measured attribute needs a key that is not a personal (pseudonymised) "
                    "column")
        k, a = self.coded(key), self.coded(attribute)
        has = k.codes >= 0
        kept_keys, coverage, rows = self.kept(key)
        if declared:
            if rows == 0:
                return "the key column is empty"
        else:
            why = self.is_table(key)
            if why is not None:
                return why
            if a.n_values < 2:
                return "the attribute takes a single value"
            filled = int((has | (a.codes >= 0)).sum())
            if coverage < MIN_COVERAGE * filled:
                return (f"the key values seen on {self.support} rows or more hold less than "
                        f"{MIN_COVERAGE:.0%} of the rows on which the key or the attribute is "
                        f"filled")
        n_vals = a.n_values + 1
        if not declared and self.sample is not None:
            ks, vs = k.codes[self.sample], a.codes[self.sample] + 1
            sub = ks >= 0
            exc = _exceptions(ks[sub], vs[sub], k.n_values, n_vals)
            if exc > _SCREEN_FACTOR * MAX_DIRTY * max(int(sub.sum()), 1) + 5:
                return "screened out on a sample"
        kk, vv = k.codes[has], a.codes[has] + 1
        _, held = _modal(kk, vv, k.n_values, n_vals)
        per_key = self.counts(key)
        keep = per_key >= self.support
        exc = int(rows - held.sum())
        # rows the table would get right: on a kept key whose usual value has the support
        served = int(held[keep & (held >= self.support)].sum())
        stray = np.maximum(1, np.floor(MAX_EXCEPTIONS * per_key[keep]))
        consistent = float(np.mean((per_key[keep] - held[keep]) <= stray)) if keep.any() else 1.0
        if count_minimum(self.policy) > 1 and keep.any():
            # the inconsistent keys are a count: fewer than the minimum are none, and the share
            # is formed, stored and decided from the stored count (ADR-0031, decisions F and F2)
            n_keep = int(keep.sum())
            bad = int(((per_key[keep] - held[keep]) > stray).sum())
            consistent = 1.0 - stored_count(bad, n_keep, self.policy) / n_keep
        if declared:
            return _Edge(key, attribute, rows, exc, 0, kept_keys, coverage, True, served,
                         consistent)
        # the shared rule: stray rows anywhere, or isolated ones, which for an entity means
        # confined to a few keys
        verdict = tolerance.judge(exc, rows, lambda: tolerance.Isolation(
            consistent >= MIN_CONSISTENT_KEYS,
            f"they are not confined to a few keys: {consistent:.0%} of the kept keys are "
            f"consistent (fewer than {MIN_CONSISTENT_KEYS:.0%})",
            {"consistent_keys": float(coarsen(consistent, self.policy))}))
        if not verdict.holds:
            if verdict.near_miss:
                near = exc / max(rows, 1)
                if count_minimum(self.policy) > 1:   # (the stored count's share, R6)
                    near = stored_rate(near, max(rows, 1), self.policy)
                self.near[key, attribute] = near
            return verdict.reason("hold another value than most rows of their key",
                                  self.policy)
        rng = stream(self.seed, "entity", "shuffle", key, attribute)
        shuffled = _exceptions(kk, rng.permutation(vv), k.n_values, n_vals)
        if shuffled < MIN_EVIDENCE_ROWS or exc > MAX_EVIDENCE_RATIO * shuffled:
            return (f"the attribute is nearly constant: unrelated to the key it would break "
                    f"the function in {shuffled} rows only")
        # the stored exceptions are the verdict's: fewer than the minimum are none (ADR-0031),
        # and so are the keys they make inconsistent
        if verdict.exceptions == 0:
            consistent = 1.0
        return _Edge(key, attribute, rows, verdict.exceptions, shuffled, kept_keys, coverage,
                     False, served, consistent, verdict)

    def shared(self, e: _Edge) -> str | None:
        """What to tell the user when keys of an applied edge belong to several values of the
        attribute (one site code used by two regions): the table gives such a key one
        value, so the rows of the others are not generated. Not dirt: a second value held by
        at least the support minimum of the key's rows and ``SHARED_KEY_SHARE`` of them. For a
        detected edge only an attribute of few values is read (a second phone number is not a
        second business)."""
        if not e.declared and self.levels(e.attribute) > ANCHOR_MAX_LEVELS:
            return None
        k, a = self.coded(e.key), self.coded(e.attribute)
        both = (k.codes >= 0) & (a.codes >= 0)
        if not both.any():
            return None
        pair, n = np.unique(k.codes[both].astype(np.int64) * a.n_values + a.codes[both],
                            return_counts=True)
        key = pair // a.n_values
        rows = np.bincount(key, weights=n, minlength=k.n_values)
        top = np.zeros(k.n_values)
        np.maximum.at(top, key, n)
        # (of equal largest values the first is the key's; the others are second values)
        first = np.zeros(k.n_values, dtype=np.int64) - 1
        for i in np.flatnonzero(n == top[key]):
            if first[key[i]] < 0:
                first[key[i]] = i
        second = first[key] != np.arange(key.size)
        real = second & (n >= self.support) & (n >= SHARED_KEY_SHARE * rows[key])
        if not real.any():
            return None
        which = np.unique(key[real])
        lost = float(n[real].sum()) / max(self.df.height, 1)
        names = ", ".join(repr(k.labels[i]) for i in which[:3]) + (", ..." if which.size > 3
                                                                   else "")
        return (f"{which.size} value(s) of {e.key!r} ({names}) belong to more than one "
                f"{e.attribute!r}, on {lost:.1%} of the rows; generated rows hold each value "
                f"of {e.key!r} with its usual {e.attribute!r} only, so those rows are not "
                f"reproduced")

    # -- tables -------------------------------------------------------------------------------
    def rest(self, attr: _Attribute, a: _Coded, open_rows: np.ndarray) -> None:
        """Give ``attr`` its rest: the share of each level of the column among the rows the
        table does not serve. Levels are the column's own (a value seen on fewer rows than the
        support minimum is the pooled ``__other__``, as in its marginal); a level held by
        fewer than that many unserved rows is left out. Only for columns modeled as
        categories: a number has no pooled level to fall back on."""
        if a.col.logical_type not in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
            return
        n_open = int(open_rows.sum())
        if n_open < self.support:
            return
        codes = a.codes[open_rows]
        n_null = int((codes < 0).sum())
        cnt = np.bincount(codes[codes >= 0], minlength=a.n_values)
        pooled = self.counts(a.col.name) < self.support
        if a.col.logical_type == LogicalType.BOOLEAN:
            pooled = np.zeros(a.n_values, dtype=bool)        # a flag's levels are never pooled
        levels = [a.labels[i] for i in np.flatnonzero(~pooled & (cnt >= self.support))]
        mass = [float(cnt[i]) for i in np.flatnonzero(~pooled & (cnt >= self.support))]
        other = float(cnt[pooled].sum())
        for i in np.flatnonzero(~pooled):
            if a.labels[i] == OTHER:
                other += float(cnt[i])
        if other >= self.support and OTHER not in levels:
            levels.append(OTHER)
            mass.append(other)
        null = float(n_null) if n_null >= self.support else 0.0
        total = float(sum(mass)) + null
        if total <= 0.0:
            return
        attr.rest_levels = np.asarray(levels, dtype=str) if levels else np.zeros(0, dtype="<U1")
        attr.rest_probs = np.asarray([coarsen(m / total, self.policy) for m in mass],
                                     dtype=np.float64)
        attr.rest_null = float(coarsen(null / total, self.policy))

    def table(self, key: str, edges: Sequence[_Edge], anchor: _Edge | None
              ) -> tuple[EntityTable, dict[str, Any]]:
        """The table of one group: ``edges`` are looked up, ``anchor`` is followed."""
        k = self.coded(key)
        has = k.codes >= 0
        kk = k.codes[has]
        keep = self.counts(key) >= self.support
        every = [*edges, *([anchor] if anchor is not None else [])]
        # the modal value of each attribute, where enough rows of the key hold it
        modal: dict[str, np.ndarray] = {}
        covered: dict[str, np.ndarray] = {}
        held: dict[str, np.ndarray] = {}
        for e in every:
            a = self.coded(e.attribute)
            best, count = _modal(kk, a.codes[has] + 1, k.n_values, a.n_values + 1)
            modal[e.attribute], held[e.attribute] = best, count
            covered[e.attribute] = keep & (count >= self.support)
        # the entries of one key are stored only as far as enough rows hold all of them
        big = np.iinfo(np.int64).max
        for _ in range(len(every)):
            agree = np.ones(kk.size, dtype=bool)
            for e in every:
                a = self.coded(e.attribute)
                agree &= ~covered[e.attribute][kk] | (a.codes[has] + 1 == modal[e.attribute][kk])
            together = np.bincount(kk[agree], minlength=k.n_values)
            thin = (together < self.support) & np.any([covered[e.attribute] for e in every],
                                                      axis=0)
            if not thin.any():
                break
            # drop, for each thin key, the entry held by the fewest rows
            weakest = np.stack([np.where(covered[e.attribute], held[e.attribute], big)
                                for e in every]).argmin(axis=0)
            for j, e in enumerate(every):
                covered[e.attribute] = covered[e.attribute] & ~(thin & (weakest == j))
        listed = np.flatnonzero(np.any([covered[e.attribute] for e in every], axis=0)) \
            if every else np.zeros(0, dtype=np.int64)
        keys = np.asarray([k.labels[i] for i in listed], dtype=str)
        if keys.size == 0:
            keys = np.zeros(0, dtype="<U1")
        empty_rows = ~has
        n_empty = int(empty_rows.sum())
        info: dict[str, Any] = {"key": key, "keys": int(listed.size), "attributes": []}

        def column(e: _Edge) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
            """Values and state per listed key, the rows served, the rows changed."""
            a = self.coded(e.attribute)
            cov, best = covered[e.attribute][listed], modal[e.attribute][listed]
            state = np.where(~cov, _STATE_NONE, np.where(best == 0, _STATE_NULL,
                                                         _STATE_VALUE)).astype(np.int8)
            values = np.asarray([a.labels[b - 1] if s == _STATE_VALUE else ""
                                 for b, s in zip(best.tolist(), state.tolist())], dtype=str)
            if values.size == 0:
                values = np.zeros(0, dtype="<U1")
            served = np.zeros(self.n, dtype=bool)
            served[has] = covered[e.attribute][kk]
            wrong = int(np.sum(served[has] & (a.codes[has] + 1 != modal[e.attribute][kk])))
            return values, state, served, wrong

        def without_key(a: _Coded) -> tuple[int, str | None]:
            """The entry of the rows without a key: one value, when nearly all of them
            (the stray-row tolerance) agree on it and enough of them hold it."""
            if n_empty < self.support:
                return _STATE_NONE, None
            vals, cnt = np.unique(a.codes[empty_rows] + 1, return_counts=True)
            top = int(np.argmax(cnt))
            # (fewer than m other rows refuse nothing: ADR-0031, R1; the value holds the
            # support, which is at least m, by the line above)
            allowed = max(tolerance.stray_limit(n_empty),
                          count_minimum(self.policy) - 1)
            if cnt[top] < self.support or n_empty - cnt[top] > allowed:
                return _STATE_NONE, None
            if vals[top] == 0:
                return _STATE_NULL, None
            return _STATE_VALUE, a.labels[int(vals[top]) - 1]

        attrs: list[_Attribute] = []
        for e in edges:
            a = self.coded(e.attribute)
            values, state, served, wrong = column(e)
            attr = _Attribute(e.attribute, values, state)
            attr.missing_state, attr.missing_value = without_key(a)
            if attr.missing_state != _STATE_NONE:
                served |= empty_rows
            self.rest(attr, a, ~served)
            attrs.append(attr)
            info["attributes"].append({
                **e.record(self.policy), "entries": int((state != _STATE_NONE).sum()),
                "rows_served": coarsen(float(served.mean()), self.policy),
                "rest_levels": 0 if attr.rest_levels is None else int(attr.rest_levels.size),
                "rows_changed": coarsen(wrong / max(self.n, 1), self.policy) if wrong else 0.0})
        anchored = None
        if anchor is not None:
            values, state, _, _ = column(anchor)
            anchored = _Anchor(anchor.attribute, values, state,
                               *without_key(self.coded(anchor.attribute)))
            info["anchor"] = {**anchor.record(self.policy),
                              "entries": int((state != _STATE_NONE).sum())}
        table = EntityTable(key, keys, attrs, anchored)
        return table.canonical(self.schemas), info


def plan_entities(df: pl.DataFrame, columns: Sequence[ColumnSchema],
                  policy: DisclosurePolicySpec | str | None = None, *, mode: str = "auto",
                  declared: Mapping[str, Sequence[str]] | None = None,
                  exclude: Sequence[str] = (), seed: int = 0,
                  no_measures: Sequence[str] = (),
                  anchor_levels: int = ANCHOR_MAX_LEVELS) -> EntityPlan:
    """The entity groups of ``df`` (see the module docstring).

    ``mode`` is the profiler's ``structure`` setting: ``"auto"`` detects groups and adds the
    declared ones, ``"confirmed"`` uses the declared ones only, ``"off"`` none. ``declared``
    maps a key column to its attribute columns; a declared group is taken as stated (the
    acceptance tests are not applied; the disclosure rules are). Columns in ``exclude`` take
    no part. Run this on the frame ``pseudonymise`` returned.
    """
    pol = resolve_policy(policy)
    declared = {k: list(v) for k, v in (declared or {}).items()}
    diag: dict[str, Any] = {
        "mode": mode, "applied": [], "not_selected": [],
        "thresholds": {"max_exception_rate": MAX_EXCEPTIONS, "max_dirty_rate": MAX_DIRTY,
                       "min_consistent_keys": MIN_CONSISTENT_KEYS, "min_keys": MIN_KEYS,
                       "min_coverage": MIN_COVERAGE,
                       "min_evidence_rows": MIN_EVIDENCE_ROWS,
                       "max_evidence_ratio": MAX_EVIDENCE_RATIO,
                       "anchor_max_levels": int(anchor_levels),
                       "min_support": max(int(pol.min_category_support), 1)}}
    if mode == "off" or df.height < 2:
        return EntityPlan(diagnostics=diag)
    det = _Detector(df, columns, pol, set(exclude), seed, set(no_measures))

    edges: list[_Edge] = []
    taken: set[str] = set()
    for key, attrs in declared.items():
        why = det.can_be_key(key) if key in det.schemas else "unknown column"
        if why is not None:
            raise ProfilingError(f"entities: {key!r} cannot be the key of a group: {why}")
        if not attrs:
            raise ProfilingError(f"entities: the group of {key!r} has no attributes")
        for a in attrs:
            why = "unknown column" if a not in det.schemas else \
                "it is the key" if a == key else det.can_be_attribute(a)
            if why is not None:
                raise ProfilingError(f"entities: {a!r} cannot be an attribute of {key!r}: "
                                     f"{why}")
            if a in taken:
                raise ProfilingError(f"entities: {a!r} is declared as an attribute of more "
                                     f"than one key")
            taken.add(a)
            found = det.edge(key, a, declared=True)
            if isinstance(found, str):
                raise ProfilingError(f"entities: {a!r} cannot be an attribute of {key!r}: "
                                     f"{found}")
            edges.append(found)

    if mode == "auto":
        keys = [n for n in det.usable if det.can_be_key(n) is None and det.is_table(n) is None]
        targets = [n for n in det.usable if det.can_be_attribute(n) is None and n not in taken]
        pairs = 0
        for key in keys:
            for a in targets:
                if a == key or pairs >= _MAX_PAIRS:
                    continue
                pairs += 1
                found = det.edge(key, a)
                if isinstance(found, _Edge):
                    edges.append(found)
                elif (key, a) in det.near:                     # a near miss worth reporting
                    diag["not_selected"].append({
                        "key": key, "attribute": a, "reason": found,
                        "exception_rate": coarsen(det.near[key, a], pol)})

    # Two columns that determine each other: which of them names the entity? The one that
    # is the better key of the *other* columns both determine. Two banks under one name have
    # two streets, cities and numbers (the name is ambiguous: the street is the key); a
    # company with two phone lines has one address (the company is the key, the second line
    # is dirt). Without other columns to judge by, the direction that gets more rows right.
    accepted = {(e.key, e.attribute): e for e in edges}
    lost: set[tuple[str, str]] = set()
    for (a, b), ab in accepted.items():
        ba = accepted.get((b, a))
        if ba is None or ab.declared or ba.declared or det.order[a] > det.order[b]:
            continue
        shared = [x for (key, x) in accepted if key == a and (b, x) in accepted]
        score_a = (sum(accepted[a, x].served for x in shared), ab.served,
                   -det.levels(a))
        score_b = (sum(accepted[b, x].served for x in shared), ba.served,
                   -det.levels(b))
        lost.add((b, a) if score_a >= score_b else (a, b))
    edges = [e for e in edges if (e.key, e.attribute) not in lost]
    # one key per attribute: the key whose table gets the most rows right; no cycles
    edges.sort(key=lambda e: (not e.declared, -e.served, det.levels(e.key),
                              det.order[e.key], det.order[e.attribute]))
    parent: dict[str, _Edge] = {}

    def root(name: str) -> str:
        while name in parent:
            name = parent[name].key
        return name

    def depends(name: str, on: str) -> bool:
        while name in parent:
            name = parent[name].key
            if name == on:
                return True
        return False

    for e in edges:
        if e.attribute in parent:
            continue
        if e.key == e.attribute or depends(e.key, e.attribute):
            if e.declared:
                raise ProfilingError(f"entities: the declared groups form a cycle through "
                                     f"{e.key!r} and {e.attribute!r}")
            continue
        parent[e.attribute] = e

    # the anchor of a root key: of the columns it determines (directly, or through a chain),
    # the one with the most values among those with few. It stays modeled; the key follows it.
    anchors: dict[str, _Edge] = {}
    for r in sorted({root(a) for a in parent}, key=lambda name: det.order[name]):
        cands = [accepted[r, a] for a in parent
                 if root(a) == r and (r, a) in accepted]
        coarse = [e for e in cands if det.levels(e.attribute) <= ANCHOR_MAX_LEVELS]
        if coarse:
            # a column of few values: what the joint model holds best (the rule of ADR-0013)
            anchors[r] = max(coarse, key=lambda e: (det.levels(e.attribute),
                                                    -det.order[e.attribute]))
            continue
        # none: with the chain copula a column of up to ``anchor_levels`` values may anchor
        # the group (ADR-0023), so that the key follows a ZIP code of 83 values instead of
        # overwriting it under columns drawn for another ZIP. Of those, the most specific: a
        # row's key is drawn among the keys of its anchor value (an empty cell counts as one)
        # (only among detected attributes: a declared one keeps the role it was declared in,
        # as before ADR-0023, where a declared attribute became the anchor only with at most
        # ANCHOR_MAX_LEVELS values)
        fine = [e for e in cands if not e.declared
                and det.levels(e.attribute) <= int(anchor_levels)]
        if fine:
            anchors[r] = min(fine, key=lambda e: (det.keys_per_value(r, e.attribute),
                                                  -det.levels(e.attribute),
                                                  det.order[e.attribute]))
    followed = {e.attribute for e in anchors.values()}
    by_key: dict[str, list[_Edge]] = {}
    for e in parent.values():
        if e.attribute not in followed:
            by_key.setdefault(e.key, []).append(e)
    # a group runs after the group that produces its key (an anchor is produced by the model)
    ordered: list[str] = []

    def place(key: str) -> None:
        if key in ordered:
            return
        if key in parent and key not in followed:
            place(parent[key].key)
        ordered.append(key)

    for key in sorted({*by_key, *anchors}, key=lambda name: det.order[name]):
        place(key)
    plan = EntityPlan(diagnostics=diag)
    for key in ordered:
        if key not in by_key and key not in anchors:
            continue
        group = sorted(by_key.get(key, []), key=lambda e: det.order[e.attribute])
        table, info = det.table(key, group, anchors.get(key))
        members = [*group, *([anchors[key]] if key in anchors else [])]
        table.source = "declared" if all(e.declared for e in members) else "detected"
        plan.tables.append(table)
        diag["applied"].append({**info, "source": table.source})
        for e in members:
            told = det.shared(e)
            if told is not None:
                plan.shared_keys.append(told)
            if e.attribute in followed:
                note = (f"anchor of the {table.source} entity group of {key!r}: modeled as "
                        f"before; a generated key that belongs to another value of this "
                        f"column is drawn again among the keys of the row's own")
            else:
                note = (f"attribute of {key!r} ({table.source} entity group): a generated "
                        f"row whose key has an entry takes this column from the key")
            if e.exceptions:
                note += "; " + tolerance.note(
                    e.verdict if e.verdict is not None else tolerance.Verdict(
                        "declared", e.exceptions, e.rows),
                    pol, breaks="hold another value than their key's")
            plan.notes[e.attribute] = note
    return plan
