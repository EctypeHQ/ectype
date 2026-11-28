"""Fresh stand-ins for the pooled rows of pseudonymised columns (ADR-0019).

A pseudonymised column (ADR-0010) keeps a level only when ``min_category_support`` rows hold
it; the model generates the rest as the pooled ``__other__``. With a ``model.stand_ins`` entry
(kind ``rare_pool``) each pooled cell is written as a stand-in drawn from a pool instead:

* the pool has ``count`` stand-ins, a number set at fit time from the pooled share and the
  policy only (``round(pooled rows / mean size)``, two significant digits);
* each stand-in's weight is a size drawn from the fixed law ``P(s) ~ 1 / s^2`` on
  ``1 .. max_size`` (``generation.identifiers.pool_weights``), once per run from the stream
  ``(seed, "stand_in", column, "key")``; each pooled cell then draws a stand-in by weight from
  the chunk's stream ``(seed, "chunk", i, "stand_in")``;
* an attribute that ``follows`` an entity key (ADR-0013) and is pooled on a row whose key is
  a kept level takes the stand-in that a keyed hash assigns to the key;
* every column of an entity group (and of groups chained to it, and its anchor) on a row whose
  key became stand-in ``j`` is taken from template row ``j``: one pooled row decoded for that
  stand-in once per run from the streams ``(seed, "stand_in", "template", key, ...)``, its
  pooled attributes turned into stand-ins (a keyed permutation of ``j`` for an attribute with
  a pool that follows the key). A stand-in entity therefore has the same attributes on every
  row whatever the chunk size, and parallel generation equals sequential generation.

Nothing of it is learned from the rare values: not their number, not their sizes, not their
relation to the other columns, which stay those of the pooled level.

Stand-ins are numbered tokens (``style`` ``indexed`` or ``email``: ``prefix + number + suffix``,
numbered from ``first`` with ``width`` digits, under a prefix that no source value starts
with) or, for ``shape`` style, tokens drawn at fit time and checked against every source value
(the ``tokens`` array; a larger pool reuses them).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import polars as pl

from ectype.errors import FingerprintError
from ectype.fingerprint.schema import ModelSpec
from ectype.generation.identifiers import _FEISTEL_ROUNDS, keyed_permutation, pool_weights
from ectype.io.values import OTHER
from ectype.rng import stream

__all__ = ["KIND", "StandIns", "check_stand_ins", "pool_tokens"]

KIND = "rare_pool"
_STYLES = ("indexed", "email", "shape")
_PARAMS = frozenset({"style", "count", "max_size", "prefix", "first", "width", "suffix",
                     "follows"})


def check_stand_ins(stand_ins: Mapping[str, ModelSpec], pseudonyms: set[str],
                    arrays: Any) -> list[str]:
    """Problems with ``model.stand_ins`` (closed kind and parameters)."""
    problems = []
    for col, spec in stand_ins.items():
        if spec.kind != KIND:
            problems.append(f"stand-ins {col!r}: unknown kind {spec.kind!r}")
            continue
        if col not in pseudonyms:
            problems.append(f"stand-ins {col!r}: the column does not have the role "
                            f"'pseudonym'")
        unknown = sorted(set(spec.params) - _PARAMS)
        if unknown:
            problems.append(f"stand-ins {col!r}: unknown parameter(s) {unknown}")
        style = spec.params.get("style")
        if style not in _STYLES:
            problems.append(f"stand-ins {col!r}: unknown style {style!r}")
        if int(spec.params.get("count", 0) or 0) < 1:
            problems.append(f"stand-ins {col!r}: count must be at least 1")
        if style == "shape" and spec.arrays.get("tokens") not in arrays:
            problems.append(f"stand-ins {col!r}: missing tokens array")
        follows = spec.params.get("follows")
        if follows is not None and follows not in stand_ins:
            problems.append(f"stand-ins {col!r}: follows {follows!r}, which has no stand-ins")
    return problems


def pool_tokens(spec: ModelSpec, arrays: Any, j: np.ndarray | None = None
                ) -> list[str]:
    """The stand-ins of pool numbers ``j`` (every stand-in of the pool when ``None``)."""
    p = spec.params
    count = int(p["count"])
    if j is None:
        j = np.arange(count, dtype=np.int64)
    if p.get("style") == "shape":
        ref = spec.arrays["tokens"]
        tokens = np.asarray(arrays.get(ref) if hasattr(arrays, "get") else arrays[ref]
                            ).astype(str)
        if tokens.size == 0:
            raise FingerprintError("stand-ins: empty tokens array")
        return tokens[np.asarray(j, dtype=np.int64) % tokens.size].tolist()
    prefix, suffix = str(p.get("prefix", "")), str(p.get("suffix", ""))
    first, width = int(p.get("first", 1)), int(p.get("width", 2))
    return [f"{prefix}{first + int(k):0{width}d}{suffix}" for k in np.asarray(j).tolist()]


class StandIns:
    """The pools of one fingerprint, for one generation seed."""

    def __init__(self, specs: Mapping[str, ModelSpec], arrays: Any,
                 seed: int, templates: Mapping[str, pl.DataFrame] | None = None) -> None:
        #: entity key -> a template row per stand-in number: the group's attribute (and
        #: anchor) columns of one pooled row decoded for that stand-in, once per run. Every
        #: row whose key became stand-in ``j`` takes them from row ``j``, so a stand-in entity
        #: has the same attributes whatever the chunk size or the number of workers
        self.specs = dict(specs)
        self.arrays = arrays
        self.weights: dict[str, np.ndarray] = {}
        self.links: dict[str, np.ndarray] = {}
        for col, spec in self.specs.items():
            rng = stream(seed, "stand_in", col, "key")
            self.weights[col] = pool_weights(int(spec.params["count"]),
                                             int(spec.params.get("max_size", 1) or 1), rng)
            self.links[col] = rng.integers(0, 2**63, size=_FEISTEL_ROUNDS, dtype=np.uint64)
        # keys before the attributes that follow them
        self.order = sorted(self.specs, key=lambda c: (self.specs[c].params.get("follows")
                                                       is not None, c))
        self.templates = {k: self._fill_template(k, t) for k, t in (templates or {}).items()
                          if k in self.specs and t.height and t.width}

    def _fill_template(self, key: str, t: pl.DataFrame) -> pl.DataFrame:
        """Pooled attribute cells of a template become stand-ins: a keyed permutation of the
        key's stand-in number for an attribute that follows the key, else a keyed hash of the
        key's stand-in."""
        count = int(self.specs[key].params["count"])
        j = np.arange(t.height, dtype=np.int64) % count
        key_tokens = pool_tokens(self.specs[key], self.arrays, j)
        cols = []
        for a in t.columns:
            spec = self.specs.get(a)
            if spec is None:
                continue
            values = t.get_column(a).cast(pl.String).to_list()
            rows = [i for i, v in enumerate(values) if v == OTHER]
            if not rows:
                continue
            n = int(spec.params["count"])
            if spec.params.get("follows") == key:
                pick = keyed_permutation(j[rows].astype(np.uint64) % np.uint64(n), n,
                                         self.links[a]).astype(np.int64)
            else:
                pick = _keyed_index([key_tokens[i] for i in rows], n, self.links[a])
            for i, tok in zip(rows, pool_tokens(spec, self.arrays, pick)):
                values[i] = tok
            new = pl.Series(a, values, dtype=pl.String)
            cols.append(new if t.schema[a] == pl.String else new.cast(t.schema[a], strict=False))
        return t.with_columns(cols) if cols else t

    def expand(self, df: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
        """``df`` with every pooled cell of a column with a pool replaced by a stand-in."""
        final: dict[str, list[Any]] = {}
        expanded: dict[str, np.ndarray] = {}
        drawn: dict[str, np.ndarray] = {}           # pool number per row, -1 when none
        out = []
        for col in self.order:
            if col not in df.columns:
                continue
            s = df.get_column(col)
            values = s.cast(pl.String).to_list()
            rows = np.flatnonzero(np.array([v == OTHER for v in values], dtype=bool))
            spec = self.specs[col]
            count = int(spec.params["count"])
            expanded[col] = rows
            if rows.size:
                pick = rng.choice(count, size=rows.size, p=self.weights[col])
                follows = spec.params.get("follows")
                key = (final.get(str(follows)) if str(follows) in final
                       else df.get_column(str(follows)).cast(pl.String).to_list()
                       if follows is not None and str(follows) in df.columns else None)
                if key is not None:
                    # the stand-in of a row whose key is known is a keyed function of the key
                    # (a kept level or a stand-in of the key's own pool), so one key has one
                    # attribute stand-in on every row
                    kv = [key[r] for r in rows]
                    linked = np.array([k is not None and k != OTHER for k in kv], dtype=bool)
                    if linked.any():
                        pick[linked] = _keyed_index([k for k, ok in zip(kv, linked) if ok],
                                                    count, self.links[col])
                    # a key stand-in maps to an attribute stand-in one to one (a permutation
                    # of its pool number), so two stand-in entities never share one
                    kj = drawn.get(str(follows))
                    if kj is not None:
                        own = kj[rows] >= 0
                        if own.any():
                            pick[own] = keyed_permutation(
                                kj[rows][own].astype(np.uint64) % np.uint64(count), count,
                                self.links[col]).astype(np.int64)
                if col in self.templates and follows is None:
                    pick = self._agreeing(col, df, rows, pick, rng)
                j = np.full(df.height, -1, dtype=np.int64)
                j[rows] = pick
                drawn[col] = j
                tokens = pool_tokens(spec, self.arrays, pick)
                for r, t in zip(rows.tolist(), tokens):
                    values[r] = t
                new = pl.Series(col, values, dtype=pl.String)
                out.append(new if s.dtype == pl.String else new.cast(s.dtype, strict=False))
            final[col] = values
        df = df.with_columns(out) if out else df
        return self._apply_templates(df, drawn) if self.templates else df

    def _agreeing(self, key: str, df: pl.DataFrame, rows: np.ndarray, pick: np.ndarray,
                  rng: np.random.Generator) -> np.ndarray:
        """Stand-in numbers for the pooled ``rows`` of the key ``key``: among the stand-ins
        whose template agrees with the row on every group column the template sets (other
        than pooled personal columns, which become stand-ins anyway), by weight. The row then
        keeps the values the model generated for those columns, and with them the columns the
        model generated given them (a city next to a ZIP code). A row that no template agrees
        with keeps its draw, and takes the template's values as before."""
        t = self.templates[key]
        attrs = [a for a in t.columns if a in df.columns and a != key and a not in self.specs]
        if not attrs:
            return pick
        count = int(self.specs[key].params["count"])
        w = self.weights[key]
        tvals = t.select(attrs).cast(pl.String).rows()
        by_tuple: dict[tuple[Any, ...], list[int]] = {}
        for jj in range(count):
            by_tuple.setdefault(tvals[jj % t.height], []).append(jj)
        mine = df.select(attrs).cast(pl.String).rows()
        out = pick.copy()
        u = rng.random(rows.size)
        cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
        for i, r in enumerate(rows.tolist()):
            key_t = mine[r]
            if key_t not in cache:
                cand = np.asarray(by_tuple.get(key_t, []), dtype=np.int64)
                cw = np.cumsum(w[cand]) if cand.size else np.zeros(0)
                cache[key_t] = (cand, cw)
            cand, cw = cache[key_t]
            if cand.size and cw[-1] > 0:
                out[i] = cand[min(int(np.searchsorted(cw, u[i] * cw[-1], side="right")),
                                  cand.size - 1)]
        return out

    def _apply_templates(self, df: pl.DataFrame, drawn: dict[str, np.ndarray]
                         ) -> pl.DataFrame:
        """Rows whose key became stand-in ``j`` take the group's columns from template row
        ``j`` (see ``__init__``)."""
        for key, t in self.templates.items():
            j = drawn.get(key)
            if j is None:
                continue
            rows = np.flatnonzero(j >= 0)
            attrs = [a for a in t.columns if a in df.columns and a != key]
            if rows.size == 0 or not attrs:
                continue
            take = (j[rows] % t.height).tolist()
            df = df.with_columns([
                df.get_column(a).scatter(rows, t.get_column(a)[take].cast(df.schema[a]))
                for a in attrs])
        return df


def _keyed_index(keys: list[str], count: int, link: np.ndarray) -> np.ndarray:
    """A stand-in number in ``[0, count)`` per key string: a keyed hash (the key is the run's
    link key, so another seed links differently)."""
    secret = b"".join(int(k).to_bytes(8, "little") for k in link.tolist())[:64]
    memo: dict[str, int] = {}
    out = np.empty(len(keys), dtype=np.int64)
    for i, k in enumerate(keys):
        v = memo.get(k)
        if v is None:
            h = hashlib.blake2b(k.encode("utf-8", "surrogatepass"), digest_size=8, key=secret)
            v = memo[k] = int.from_bytes(h.digest(), "little") % max(count, 1)
        out[i] = v
    return out
