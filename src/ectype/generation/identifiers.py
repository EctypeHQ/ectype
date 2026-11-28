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

import re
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


def keyed_permutation_inverse(v: np.ndarray, space: int, keys: np.ndarray) -> np.ndarray:
    """Inverse of :func:`keyed_permutation` (same ``space`` and ``keys``)."""
    if space <= 1:
        return np.zeros_like(v)
    bits = max(2, int(space - 1).bit_length())
    bits += bits % 2
    half = np.uint64(bits // 2)
    mask = np.uint64((1 << (bits // 2)) - 1)
    lim = np.uint64(space)
    out = np.asarray(v, dtype=np.uint64).copy()
    todo = np.ones(out.shape[0], dtype=bool)
    with np.errstate(over="ignore"):
        while todo.any():
            x = out[todo]
            left, right = x >> half, x & mask
            for k in keys[::-1]:
                left, right = right ^ (_mix(left, k) & mask), left
            x = (left << half) | right
            out[todo] = x
            todo[todo] = x >= lim
    return out


# ---------------------------------------------------------------------------------------------
# formats (ADR-0019): runs of literals and classes, encoded as mixed-radix numbers
# ---------------------------------------------------------------------------------------------

#: alphabets of the variable classes of an identifier format
CLASSES: dict[str, str] = {
    "digit": DIGITS, "upper": LETTERS, "lower": LETTERS.lower(),
    "hex": DIGITS + "abcdef", "HEX": DIGITS + "ABCDEF",
    "alnum_upper": DIGITS + LETTERS, "alnum_lower": DIGITS + LETTERS.lower(),
    "alnum": DIGITS + LETTERS + LETTERS.lower(),
}
#: letters of pronounceable runs (``syllable`` class: consonant, vowel, consonant, ...)
CONSONANTS = "bcdfghjklmnprstvz"
VOWELS = "aeiou"


def run_alphabets(runs: Any) -> list[str]:
    """Per-position alphabets of a format's runs (a one-character alphabet is a literal)."""
    out: list[str] = []
    for r in runs or []:
        if "literal" in r:
            out.extend(str(r["literal"]))
            continue
        cls, length = str(r["class"]), int(r["length"])
        if cls == "syllable":
            out.extend(CONSONANTS if i % 2 == 0 else VOWELS for i in range(length))
        elif cls in CLASSES:
            out.extend([CLASSES[cls]] * length)
        else:
            raise GenerationError(f"unknown identifier format class {cls!r}")
    return out


class Layout:
    """Mixed-radix layout of a format: the trailing variable positions that fit in
    ``_MAX_PERM_BITS`` carry a number (``space`` values); any further variable positions are
    filled by a keyed hash of that number (``extra``), so the string is still a function of the
    number alone and distinct numbers give distinct strings."""

    def __init__(self, alphabets: list[str]) -> None:
        self.alphabets = alphabets
        self.radices = [len(a) for a in alphabets]
        self.perm: list[int] = []                 # least significant first
        self.space = 1
        for p in range(len(alphabets) - 1, -1, -1):
            r = self.radices[p]
            if r == 1:
                continue
            if (self.space * r).bit_length() > _MAX_PERM_BITS:
                break
            self.perm.append(p)
            self.space *= r
        taken = set(self.perm)
        self.extra = [p for p, r in enumerate(self.radices) if r > 1 and p not in taken]
        self.full = 1
        for r in self.radices:
            self.full *= r

    def _extra_digits(self, v: np.ndarray, key: int) -> np.ndarray:
        out = np.zeros((v.shape[0], len(self.extra)), dtype=np.int64)
        with np.errstate(over="ignore"):
            for j, p in enumerate(self.extra):
                k = np.uint64((int(key) + 0x9E3779B97F4A7C15 * (j + 1)) % 2**64)
                out[:, j] = (_mix(v.astype(np.uint64), k) % np.uint64(self.radices[p])
                             ).astype(np.int64)
        return out

    def decode(self, v: np.ndarray, extra_key: int = 0) -> list[str]:
        """The strings of numbers ``v`` (each below ``space``)."""
        n = v.shape[0]
        if n == 0:
            return []
        digits = np.zeros((n, len(self.alphabets)), dtype=np.int64)
        x = np.asarray(v, dtype=np.uint64).copy()
        for p in self.perm:
            rad = np.uint64(self.radices[p])
            digits[:, p] = (x % rad).astype(np.int64)
            x = x // rad
        if self.extra:
            digits[:, self.extra] = self._extra_digits(np.asarray(v, dtype=np.uint64),
                                                       extra_key)
        cols = []
        for p, alpha in enumerate(self.alphabets):
            table = np.frombuffer(alpha.encode("utf-32-le"), dtype=np.uint32)
            cols.append(table[digits[:, p]])
        chars = np.ascontiguousarray(np.stack(cols, axis=1).astype(np.uint32))
        return chars.view(f"U{len(self.alphabets)}").ravel().tolist()

    def encode(self, values: Any, extra_key: int = 0
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(ok, number, extra_match)`` for each string: whether it can be written in this
        layout, its number (trailing positions) and whether its further positions are the ones
        ``decode`` would write for that number."""
        length = len(self.alphabets)
        arr = np.asarray(values, dtype=np.str_)
        n = arr.shape[0]
        ok = (np.char.str_len(arr) == length) if n else np.zeros(0, dtype=bool)
        num = np.zeros(n, dtype=np.uint64)
        if n == 0 or not ok.any() or length == 0:
            return ok, num, np.zeros(n, dtype=bool)
        sel = np.ascontiguousarray(arr[ok].astype(f"U{length}"))
        codes = sel.view(np.uint32).reshape(sel.shape[0], length)
        digits = np.zeros(codes.shape, dtype=np.int64)
        good = np.ones(len(sel), dtype=bool)
        top = int(np.max(codes)) if codes.size else 0
        for p, alpha in enumerate(self.alphabets):
            points = np.frombuffer(alpha.encode("utf-32-le"), dtype=np.uint32)
            lut = np.full(max(top, int(np.max(points))) + 1, -1, dtype=np.int64)
            lut[points] = np.arange(points.size)
            idx = lut[codes[:, p]]
            good &= idx >= 0
            digits[:, p] = np.maximum(idx, 0)
        x = np.zeros(len(sel), dtype=np.uint64)
        w = 1
        for p in self.perm:
            x += np.uint64(w) * digits[:, p].astype(np.uint64)
            w *= self.radices[p]
        match = np.ones(len(sel), dtype=bool)
        if self.extra:
            match = (self._extra_digits(x, extra_key) == digits[:, self.extra]).all(axis=1)
        ok_idx = np.flatnonzero(ok)
        ok[ok_idx[~good]] = False
        num[ok_idx] = x
        em = np.zeros(n, dtype=bool)
        em[ok_idx] = match & good
        return ok, num, em


def _keys(values: Any) -> np.ndarray:
    return np.array([int(k) for k in values], dtype=np.uint64)


def _row_uniform(g: np.ndarray, key: int) -> np.ndarray:
    """A uniform number in [0, 1) per global row index, from a keyed hash."""
    with np.errstate(over="ignore"):
        z = _mix(g.astype(np.uint64), np.uint64(int(key) % 2**64))
    return (z >> np.uint64(11)).astype(np.float64) / float(2**53)


def _pick(g: np.ndarray, weights: list[float], key: int) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if w.size <= 1:
        return np.zeros(g.shape[0], dtype=np.int64)
    cum = np.cumsum(w / w.sum())
    return np.minimum(np.searchsorted(cum, _row_uniform(g, key), side="right"), w.size - 1)


def single_number(runs: Any) -> int | None:
    """The index of the run of a format whose only variable run is a run of digits."""
    var = [i for i, r in enumerate(runs) if "literal" not in r]
    if len(var) == 1 and runs[var[0]].get("class") == "digit":
        return var[0]
    return None


def format_values(fmt: dict[str, Any], g: np.ndarray, gen_keys: np.ndarray) -> list[str]:
    """Values of one identifier format for global row indices ``g`` (ADR-0019).

    ``sequence``: ``start + g`` (a single-number format keeps counting with more digits once
    its width is used up). ``random``: position ``P_gen(g)`` below ``limit`` (a permutation
    keyed by this run) mapped through the fit's verified permutation (``key``)."""
    runs = fmt["runs"]
    if g.shape[0] == 0:
        return []
    if fmt.get("mode") == "sequence":
        idx = np.asarray(g, dtype=np.uint64) + np.uint64(int(fmt["start"]))
        one = single_number(runs)
        if one is not None:
            width = int(runs[one]["length"])
            head = "".join(str(r["literal"]) for r in runs[:one])
            tail = "".join(str(r["literal"]) for r in runs[one + 1:])
            nums = np.char.zfill(idx.astype(str), width)
            return [f"{head}{x}{tail}" for x in nums.tolist()]
        return Layout(run_alphabets(runs)).decode(idx)
    layout = Layout(run_alphabets(runs))
    limit = int(fmt["limit"])
    p = keyed_permutation(np.asarray(g, dtype=np.uint64) % np.uint64(max(limit, 1)), limit,
                          gen_keys)
    v = keyed_permutation(p, layout.space, _keys(fmt["key"]))
    return layout.decode(v, int(fmt.get("extra_key", 0)))


def format_capacity(fmt: dict[str, Any]) -> int | None:
    """Rows a format can number (``None``: unbounded)."""
    if fmt.get("mode") == "sequence":
        if single_number(fmt["runs"]) is not None:
            return None
        return max(Layout(run_alphabets(fmt["runs"])).full - int(fmt["start"]), 0)
    return int(fmt["limit"])


def _apply_case(values: list[str], case: str) -> list[str]:
    if case == "upper":
        return [v.upper() for v in values]
    if case == "title":
        return [re.sub(r"[a-z]+", lambda m: m.group(0).capitalize(), v) for v in values]
    return values


def _domain_word(j: np.ndarray, key: int) -> list[str]:
    """A pronounceable six-letter word per pool number (stand-in domain names)."""
    layout = Layout(run_alphabets([{"class": "syllable", "length": 6}]))
    with np.errstate(over="ignore"):
        v = _mix(j.astype(np.uint64), np.uint64(int(key) % 2**64)) % np.uint64(layout.space)
    return layout.decode(v)


def size_law_mean(max_size: int) -> float:
    """Mean size of the fixed stand-in size law ``P(s) ~ 1 / s^2`` on ``1 .. max_size``."""
    s = np.arange(1, max(int(max_size), 1) + 1, dtype=np.float64)
    p = 1.0 / s**2
    return float((s * p).sum() / p.sum())


def pool_weights(count: int, max_size: int, rng: np.random.Generator) -> np.ndarray:
    """Weights of ``count`` stand-ins whose sizes follow the fixed law ``P(s) ~ 1 / s^2`` on
    ``1 .. max_size`` (ADR-0019): drawn per stand-in, normalised to sum to one."""
    count, max_size = max(int(count), 1), max(int(max_size), 1)
    s = np.arange(1, max_size + 1, dtype=np.float64)
    p = 1.0 / s**2
    sizes = rng.choice(s, size=count, p=p / p.sum())
    return sizes / sizes.sum()


def _email_values(spec_email: dict[str, Any], g: np.ndarray, key_rng: np.random.Generator,
                  chunk_rng: np.random.Generator) -> list[str]:
    forms = list(spec_email["forms"])
    choose_key = int(key_rng.integers(0, 2**63))
    gen_keys = [key_rng.integers(0, 2**63, size=_FEISTEL_ROUNDS, dtype=np.uint64)
                for _ in forms]
    domain_key = int(key_rng.integers(0, 2**63))
    which = _pick(g, [float(f["weight"]) for f in forms], choose_key)
    local = np.empty(g.shape[0], dtype=object)
    for i, f in enumerate(forms):
        rows = np.flatnonzero(which == i)
        if rows.size:
            local[rows] = format_values(f, g[rows], gen_keys[i])
    case = str(spec_email.get("case", "lower"))
    locals_ = _apply_case([str(x) for x in local], case)
    # domains: kept providers, stand-ins of frequent replaced domains, the pooled rest
    names = [str(d["name"]) for d in spec_email.get("domains", [])]
    weights = [float(d["weight"]) for d in spec_email.get("domains", [])]
    names += [str(d["name"]) for d in spec_email.get("stand_in_domains", [])]
    weights += [float(d["weight"]) for d in spec_email.get("stand_in_domains", [])]
    pool = spec_email.get("pool") or {}
    pool_w = float(pool.get("weight", 0.0) or 0.0)
    if pool_w > 0:
        weights.append(pool_w)
    if not weights:
        names, weights = ["example.com"], [1.0]
    pick = _pick(g, weights, domain_key)
    out_dom = np.empty(g.shape[0], dtype=object)
    for i, name in enumerate(names):
        out_dom[pick == i] = name
    if pool_w > 0:
        rows = np.flatnonzero(pick == len(names))
        if rows.size:
            count = int(pool.get("count", 1) or 1)
            w = pool_weights(count, int(pool.get("max_size", 1) or 1), key_rng)
            j = chunk_rng.choice(count, size=rows.size, p=w)
            words = _domain_word(j.astype(np.uint64), domain_key)
            base = str(pool.get("base", "example.com"))
            out_dom[rows] = [f"{wd}.{base}" for wd in words]
    return [f"{a}@{b}" for a, b in zip(locals_, out_dom.tolist())]


def _format_tokens(params: dict[str, Any], n: int, offset: int, key_rng: np.random.Generator,
                   chunk_rng: np.random.Generator) -> list[str]:
    g = np.arange(offset, offset + n, dtype=np.uint64)
    email = params.get("email")
    if isinstance(email, dict):
        return _email_values(email, g, key_rng, chunk_rng)
    formats = list(params["formats"])
    choose_key = int(key_rng.integers(0, 2**63))
    gen_keys = [key_rng.integers(0, 2**63, size=_FEISTEL_ROUNDS, dtype=np.uint64)
                for _ in formats]
    which = _pick(g, [float(f["weight"]) for f in formats], choose_key)
    out = np.empty(n, dtype=object)
    for i, f in enumerate(formats):
        rows = np.flatnonzero(which == i)
        if rows.size:
            out[rows] = format_values(f, g[rows], gen_keys[i])
    return [str(x) for x in out]


@register("string_token")
def string_token(spec: ModelSpec, column: ColumnSchema | None, n: int, offset: int,
                 key_rng: np.random.Generator, chunk_rng: np.random.Generator) -> pl.Series:
    name = _name(column, spec)
    if spec.params.get("formats") or isinstance(spec.params.get("email"), dict):
        return pl.Series(name, _format_tokens(dict(spec.params), n, offset, key_rng,
                                              chunk_rng), dtype=pl.String)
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
    email = spec.params.get("email")
    formats: Any = (email.get("forms") if isinstance(email, dict)
                    else spec.params.get("formats"))
    if formats:
        caps = [c for c in (format_capacity(f) for f in formats) if c is not None]
        return min(caps) if caps else None
    pattern: Any = spec.params.get("pattern")
    alphabets = token_alphabets(int(spec.params.get("length", 12) or 12),
                                pattern if isinstance(pattern, str) else None)
    cap = 1
    for a in alphabets:
        cap *= len(a)
    return cap


__all__ = ["CLASSES", "IDENTIFIERS", "Layout", "format_capacity", "format_values",
           "generate_identifier", "identifier_capacity", "keyed_permutation",
           "keyed_permutation_inverse", "pool_weights", "register", "run_alphabets",
           "single_number", "size_law_mean", "token_alphabets"]
