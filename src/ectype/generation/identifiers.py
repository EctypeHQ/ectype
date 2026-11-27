"""Synthetic identifier generators (identifiers are always regenerated, never copied).

Kinds (``manifest.model.identifiers[col].kind``):

* ``int_sequence`` ``{start}`` -- ``start + global_row_index``. Globally unique across chunks
  because the generator passes the number of rows already emitted as ``offset``.
* ``uuid4`` ``{}`` -- RFC 4122 version-4 UUID strings built from the chunk's identifier stream
  bytes (deterministic for a given seed and chunk layout).
* ``string_token`` ``{length, pattern}`` -- tokens shaped like ``pattern`` (``A`` becomes an
  upper-case letter, ``9`` a digit, other characters are kept). Without a pattern the token is
  ``length`` upper-case alphanumerics. Tokens are a keyed pseudo-random *permutation* of the
  global row index (a Feistel network with cycle walking over the token space), so they look
  random but are unique across chunks without keeping state, and they depend only on the seed
  and the global row index (hence they are invariant to chunk size). Requesting more rows than
  the token space holds raises :class:`GenerationError`.

Every generator has the signature ``(spec, column, n, offset, key_rng, chunk_rng) -> pl.Series``:
``key_rng`` is a per-run stream (same for all chunks), ``chunk_rng`` a per-chunk stream.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl

from ectype.errors import GenerationError
from ectype.fingerprint.schema import ColumnSchema, ModelSpec

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
ALNUM = DIGITS + LETTERS

#: Largest index space handled by the permutation (positions beyond it are filled randomly).
_MAX_PERM_BITS = 60
_FEISTEL_ROUNDS = 6

IdentifierFn = Callable[[ModelSpec, "ColumnSchema | None", int, int, np.random.Generator,
                         np.random.Generator], pl.Series]
IDENTIFIERS: dict[str, IdentifierFn] = {}


def register(kind: str) -> Callable[[IdentifierFn], IdentifierFn]:
    def deco(fn: IdentifierFn) -> IdentifierFn:
        IDENTIFIERS[kind] = fn
        return fn

    return deco


def _name(column: ColumnSchema | None, spec: ModelSpec) -> str:
    return column.name if column is not None else str(spec.params.get("column", "id"))


# ---------------------------------------------------------------------------------------------
# int_sequence
# ---------------------------------------------------------------------------------------------


@register("int_sequence")
def int_sequence(spec: ModelSpec, column: ColumnSchema | None, n: int, offset: int,
                 key_rng: np.random.Generator, chunk_rng: np.random.Generator) -> pl.Series:
    start = int(spec.params.get("start", 1) or 0)
    return pl.Series(_name(column, spec), np.arange(n, dtype=np.int64) + start + offset)


# ---------------------------------------------------------------------------------------------
# uuid4
# ---------------------------------------------------------------------------------------------

_HEX = np.frombuffer(b"0123456789abcdef", dtype=np.uint8)
_DASHES = (8, 13, 18, 23)


@register("uuid4")
def uuid4(spec: ModelSpec, column: ColumnSchema | None, n: int, offset: int,
          key_rng: np.random.Generator, chunk_rng: np.random.Generator) -> pl.Series:
    name = _name(column, spec)
    if n == 0:
        return pl.Series(name, [], dtype=pl.String)
    b = np.frombuffer(chunk_rng.bytes(16 * n), dtype=np.uint8).reshape(n, 16).copy()
    b[:, 6] = (b[:, 6] & 0x0F) | 0x40      # version 4
    b[:, 8] = (b[:, 8] & 0x3F) | 0x80      # RFC 4122 variant
    hexed = np.empty((n, 32), dtype=np.uint8)
    hexed[:, 0::2] = _HEX[b >> 4]
    hexed[:, 1::2] = _HEX[b & 0x0F]
    out = np.full((n, 36), ord("-"), dtype=np.uint8)
    keep = [i for i in range(36) if i not in _DASHES]
    out[:, keep] = hexed
    strs = out.view("S36").ravel().astype("U36")
    return pl.Series(name, strs.tolist(), dtype=pl.String)


# ---------------------------------------------------------------------------------------------
# string_token
# ---------------------------------------------------------------------------------------------


def token_alphabets(length: int, pattern: str | None) -> list[str]:
    """Per-position alphabets for a token (a one-character alphabet is a literal)."""
    alphabets: list[str] = []
    if pattern:
        for ch in pattern:
            alphabets.append(LETTERS if ch == "A" else DIGITS if ch == "9" else ch)
    while len(alphabets) < max(int(length), 1):
        alphabets.append(ALNUM)
    return alphabets


def _mix(x: np.ndarray, key: np.uint64) -> np.ndarray:
    """splitmix64-style mixing of uint64 values (wrapping arithmetic)."""
    z = x ^ key
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def keyed_permutation(idx: np.ndarray, space: int, keys: np.ndarray) -> np.ndarray:
    """Bijection of ``[0, space)`` (balanced Feistel network plus cycle walking)."""
    if space <= 1:
        return np.zeros_like(idx)
    bits = max(2, int(space - 1).bit_length())
    bits += bits % 2
    half = np.uint64(bits // 2)
    mask = np.uint64((1 << (bits // 2)) - 1)
    lim = np.uint64(space)
    x = idx.astype(np.uint64)
    todo = np.ones(x.shape[0], dtype=bool)
    out = x.copy()
    with np.errstate(over="ignore"):
        while todo.any():
            v = out[todo]
            left, right = v >> half, v & mask
            for k in keys:
                left, right = right, left ^ (_mix(right, k) & mask)
            v = (left << half) | right
            out[todo] = v
            todo[todo] = v >= lim
    return out


@register("string_token")
def string_token(spec: ModelSpec, column: ColumnSchema | None, n: int, offset: int,
                 key_rng: np.random.Generator, chunk_rng: np.random.Generator) -> pl.Series:
    name = _name(column, spec)
    pattern = spec.params.get("pattern")
    alphabets = token_alphabets(int(spec.params.get("length", 12) or 12),
                                pattern if isinstance(pattern, str) else None)
    if n == 0:
        return pl.Series(name, [], dtype=pl.String)
    radices = [len(a) for a in alphabets]
    # Trailing variable positions carry the permuted index; leading ones beyond the
    # permutation capacity are filled from the chunk stream.
    perm_pos: list[int] = []
    space = 1
    for p in range(len(alphabets) - 1, -1, -1):
        r = radices[p]
        if r == 1:
            continue
        if (space * r).bit_length() > _MAX_PERM_BITS:
            break
        perm_pos.append(p)
        space *= r
    if offset + n > space and len(perm_pos) == sum(r > 1 for r in radices):
        raise GenerationError(
            f"identifier column {name!r}: token space ({space} values for pattern "
            f"{pattern!r}) is too small for {offset + n} unique rows")
    keys = key_rng.integers(0, 2**63, size=_FEISTEL_ROUNDS, dtype=np.uint64)
    idx = np.arange(offset, offset + n, dtype=np.uint64) % np.uint64(max(space, 1))
    v = keyed_permutation(idx, space, keys)
    digits = np.zeros((n, len(alphabets)), dtype=np.int64)
    for p in perm_pos:                      # least significant first
        rad = np.uint64(radices[p])
        digits[:, p] = (v % rad).astype(np.int64)
        v = v // rad
    perm_set = set(perm_pos)
    for p, r in enumerate(radices):
        if r > 1 and p not in perm_set:
            digits[:, p] = chunk_rng.integers(0, r, size=n)
    cols = []
    for p, alpha in enumerate(alphabets):
        table = np.frombuffer(alpha.encode("utf-32-le"), dtype=np.uint32)
        cols.append(table[digits[:, p]])
    chars = np.stack(cols, axis=1).astype(np.uint32)
    strs = np.ascontiguousarray(chars).view(f"U{len(alphabets)}").ravel()
    return pl.Series(name, strs.tolist(), dtype=pl.String)


def generate_identifier(spec: ModelSpec, column: ColumnSchema | None, n: int, offset: int,
                        key_rng: np.random.Generator, chunk_rng: np.random.Generator
                        ) -> pl.Series:
    try:
        fn = IDENTIFIERS[spec.kind]
    except KeyError:
        known = ", ".join(sorted(IDENTIFIERS))
        raise GenerationError(f"unknown identifier kind {spec.kind!r}; known: {known}") from None
    return fn(spec, column, n, offset, key_rng, chunk_rng)


#: Value ranges of the integer dtypes an ``int_sequence`` identifier may be stored as.
_INT_RANGES: dict[str, tuple[int, int]] = {
    "Int8": (-(2**7), 2**7 - 1), "Int16": (-(2**15), 2**15 - 1),
    "Int32": (-(2**31), 2**31 - 1), "Int64": (-(2**63), 2**63 - 1),
    "UInt8": (0, 2**8 - 1), "UInt16": (0, 2**16 - 1), "UInt32": (0, 2**32 - 1),
    "UInt64": (0, 2**64 - 1),
}


def identifier_capacity(spec: ModelSpec, column: ColumnSchema | None = None) -> int | None:
    """Number of distinct values a generator can produce (``None`` = effectively unbounded).

    For ``int_sequence`` the capacity is bounded by the output column's integer dtype: values
    ``start .. dtype max`` (``int64`` arithmetic when the dtype is unknown)."""
    if spec.kind == "int_sequence":
        start = int(spec.params.get("start", 1) or 0)
        dtype = column.physical_dtype if column is not None else "Int64"
        lo, hi = _INT_RANGES.get(str(dtype).strip(), _INT_RANGES["Int64"])
        if start < lo or start > hi:
            return 0
        return hi - start + 1
    if spec.kind != "string_token":
        return None
    pattern: Any = spec.params.get("pattern")
    alphabets = token_alphabets(int(spec.params.get("length", 12) or 12),
                                pattern if isinstance(pattern, str) else None)
    cap = 1
    for a in alphabets:
        cap *= len(a)
    return cap


__all__ = ["IDENTIFIERS", "generate_identifier", "identifier_capacity", "keyed_permutation",
           "register", "token_alphabets"]
