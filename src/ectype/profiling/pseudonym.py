"""Pseudonymised categoricals (ADR-0010): the labels of ``pseudonym`` columns become tokens.

``pseudonymise`` runs once, right after the structural profile and before anything is fitted.
It returns the frame with every ``pseudonym`` column rewritten: each distinct value is replaced
by a stand-in token, the same value always by the same token. Marginals, encodings, the joint
model, targets, diagnostics and suggestions are then computed on that frame exactly as for an
ordinary categorical, so no code that stores something ever sees a source label of the column.
No real-to-token map is kept: it lives in this function's local variables only.

Tokens
------
* **Distinct per level and never a value of the column.** A candidate token that equals any
  source value of the column (rare ones included) or an earlier token is discarded.
* **Unrelated to the value.** Tokens are handed out in an order drawn from a random stream, not
  in the order of the values, their frequencies or their rows. The stream is seeded with the
  fit seed, the column name and a SHA-256 digest of the column's *whole* set of values and
  counts. The digest is not stored. The same table and seed therefore give the same tokens
  (fitting stays reproducible), while a different table, sample, seed or column gives an
  unrelated assignment; equal tokens in two fingerprints mean nothing. Only someone who
  already holds every value of the column with its count can recompute the assignment, and
  they learn nothing from it. No token is a hash, an encryption or any other function of the
  single value it stands for. Under a policy with a minimum ``m`` above 1 (ADR-0031) the
  digest is of what the fingerprint stores for the column (its counts after pooling, the row
  count) and of the values held by at least ``m`` rows, without their counts
  (``_stored_streams``): fewer than ``m`` rows of any value then decide no token, and the
  file alone still cannot rebuild the stream.
* **Visibly different in every fingerprint.** Numbered tokens carry a four-character tag
  drawn from the same stream (``company_k7q2_0042``). Two fingerprints, or one table fitted
  with two seeds, therefore never share a token by accident: nobody joins synthetic tables on
  tokens that only happen to be equal, and ``scenarios.merge`` keeps the levels of separately
  fitted fingerprints apart.
* **Levels the policy keeps get the low numbers.** Levels below ``min_category_support`` are
  pooled into ``__other__`` by the model like any rare level; they are numbered after the kept
  ones and after the numbers left free for the stand-ins of pooled rows (ADR-0019), so the
  tokens that are stored and generated do not reveal how many rare levels exist, and neither
  does their zero-padding width.
* **Pooled rows get fresh stand-ins** (ADR-0019, ``rare_stand_ins="expand"``, the default):
  the pool's size is set by the pooled share and the policy alone (``pool_size``), its
  numbered stand-ins continue the kept levels' numbers, and shape-style stand-ins are drawn
  here, checked against every source value, and stored (at most ``POOL_TOKENS_MAX``).
  ``generation.stand_ins`` writes them.
* **Style** (``token_style``), chosen from the column's values:

  ``email``    most values are e-mail addresses: ``<column>_<tag>_<number>@example.com``.
  ``shape``    most values are code-like (digits and punctuation, at most a third letters:
               phone numbers, licence numbers): each token takes one of the column's common
               shapes (``(999) 999-9999``), drawn at random and independently of the value it
               replaces, and fills it with random digits and letters. Integer columns always
               use this style, without leading zeros, so the column keeps its dtype.
  ``indexed``  anything else (names, addresses): ``<column>_<tag>_<number>``.

Blank values (empty or whitespace only) and a literal ``__other__`` are not labels of anyone and
stay as they are; nulls stay null.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import numpy as np
import polars as pl

from ectype.errors import ProfilingError
from ectype.fingerprint.disclosure import (
    OTHER,
    count_minimum,
    pool_categories,
    stored_count,
    stored_partition,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.generation.identifiers import size_law_mean
from ectype.io.values import category_labels
from ectype.rng import stream
from ectype.types import Role

__all__ = ["pseudonymise", "pool_size", "repeat_share", "supports_pseudonym", "token_style",
           "RARE_STAND_INS", "POOL_TOKENS_MAX",
           "EMAIL_DOMAIN", "TAG_LENGTH", "STYLE_MIN_SHARE", "CODE_MAX_LETTER_SHARE", "SHAPE_MIN_SHARE",
           "SHAPE_MAX", "CAPACITY_FACTOR"]

#: reserved domain (RFC 2606) of e-mail style tokens
EMAIL_DOMAIN = "example.com"
#: length and alphabet of the per-fingerprint tag of numbered tokens (no vowels, so a tag
#: spells no word; no characters that are easily confused)
TAG_LENGTH = 4
_TAG_ALPHABET = "bcdfghjkmnpqrstvwxz23456789"
#: share of the levels that must be e-mail addresses / code-like for that token style
STYLE_MIN_SHARE = 0.9
#: a code-like value has at least one digit and at most this share of letters among its
#: letters and digits
CODE_MAX_LETTER_SHARE = 0.34
#: a shape is used for tokens when at least this share of the levels have it ...
SHAPE_MIN_SHARE = 0.05
#: ... and at most this many shapes are used
SHAPE_MAX = 8
#: a shape must offer this many times more strings than the column has values
CAPACITY_FACTOR = 20
#: how pooled rows are written (ADR-0019): fresh stand-ins, or the pooled ``__other__``
RARE_STAND_INS = ("expand", "pool")
#: shape-style stand-ins stored for a pool at most (a larger pool reuses them)
POOL_TOKENS_MAX = 50_000
#: the largest integer a float column represents exactly has 15 safe decimal digits
_FLOAT_DIGITS = 15
_MAX_DRAWS = 200

_EMAIL = r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$"
_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_LOWER = _UPPER.lower()
_DIGITS = "0123456789"


def supports_pseudonym(dtype: pl.DataType, integral: bool = True) -> bool:
    """Whether a column of ``dtype`` can be pseudonymised: text, or integer codes (an integer
    dtype, or a float column whose values are all whole numbers)."""
    if dtype in (pl.String, pl.Categorical) or isinstance(dtype, pl.Enum):
        return True
    if dtype.is_integer():
        return True
    return bool(dtype.is_float() and integral)


def _labels(s: pl.Series) -> pl.Series:
    if s.dtype.is_float():
        s = s.fill_nan(None)
    return category_labels(s)


def _is_blank(label: str) -> bool:
    return label.strip() == "" or label == OTHER


def repeat_share(s: pl.Series, policy: DisclosurePolicySpec) -> float:
    """Share of the non-null rows of ``s`` whose value occurs at least
    ``policy.min_category_support`` times: the part of the column a categorical model keeps as
    levels of their own (the rest is pooled into ``__other__``)."""
    counts = _labels(s).drop_nulls().value_counts(name="__n__").to_series(1).to_numpy()
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    return float(counts[counts >= max(1, int(policy.min_category_support))].sum()) / total


def _round_sig(x: float, digits: int = 2) -> int:
    if x <= 0:
        return 0
    scale = 10 ** max(int(math.floor(math.log10(x))) + 1 - digits, 0)
    return max(int(round(x / scale) * scale), 1)


def _slug(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(name).lower()).strip("_") or "value"


def _shapes(levels: pl.Series) -> pl.Series:
    """Every letter becomes ``A`` (upper case) or ``a`` (any other letter), every digit ``9``;
    punctuation and spaces are kept."""
    return (levels.str.replace_all(r"\p{Lu}", "A").str.replace_all(r"[^\P{L}A]", "a")
            .str.replace_all(r"\p{Nd}", "9"))


def token_style(levels: pl.Series) -> str:
    """``"email"``, ``"shape"`` or ``"indexed"`` for a column with these distinct values (see
    the module docstring)."""
    if levels.len() == 0:
        return "indexed"
    if float(levels.str.contains(_EMAIL).mean() or 0.0) >= STYLE_MIN_SHARE:  # type: ignore[arg-type]
        return "email"
    digits = levels.str.count_matches(r"\p{Nd}")
    letters = levels.str.count_matches(r"\p{L}")
    code = (digits >= 1) & (letters <= CODE_MAX_LETTER_SHARE * (digits + letters))
    if float(code.mean() or 0.0) >= STYLE_MIN_SHARE:  # type: ignore[arg-type]
        return "shape"
    return "indexed"


def _capacity(shape: str, numeric: bool) -> float:
    d = shape.count("9")
    letters = shape.count("A") + shape.count("a")
    if numeric:
        return 9.0 * 10.0 ** max(d - 1, 0) if d else 0.0
    return 10.0 ** d * 26.0 ** letters


def _common_shapes(levels: pl.Series, min_levels: int, n_values: int, numeric: bool
                   ) -> tuple[list[str], np.ndarray]:
    """The shapes tokens may take and their weights: shapes of at least ``SHAPE_MIN_SHARE`` of
    the levels that are also held by ``min_levels`` levels (always the most common one), with
    room for ``CAPACITY_FACTOR`` times the column's values."""
    vc = _shapes(levels).alias("shape").value_counts(name="n").sort(
        ["n", "shape"], descending=[True, False])
    shapes = [str(x) for x in vc[:, 0].to_list()]
    counts = np.asarray(vc[:, 1].to_list(), dtype=np.float64)
    total = float(counts.sum())
    keep: list[int] = []
    for i, (shape, c) in enumerate(zip(shapes, counts)):
        if len(keep) >= SHAPE_MAX or c < SHAPE_MIN_SHARE * total:
            break
        if i > 0 and c < min_levels:
            break
        if _capacity(shape, numeric) >= CAPACITY_FACTOR * (n_values + 1):
            keep.append(i)
    w = counts[keep]
    return [shapes[i] for i in keep], (w / w.sum() if w.size else w)


def _fill_many(shape: str, n: int, rng: np.random.Generator, numeric: bool) -> list[str]:
    """``n`` random fillings of ``shape`` (one draw per variable position for all of them)."""
    cols = []
    first_digit = numeric
    for ch in shape:
        if ch == "9":
            lo = 1 if first_digit else 0
            first_digit = False
            cols.append(np.frombuffer(_DIGITS.encode("utf-32-le"), dtype=np.uint32)[
                rng.integers(lo, 10, size=n)])
        elif ch == "A":
            cols.append(np.frombuffer(_UPPER.encode("utf-32-le"), dtype=np.uint32)[
                rng.integers(0, 26, size=n)])
        elif ch == "a":
            cols.append(np.frombuffer(_LOWER.encode("utf-32-le"), dtype=np.uint32)[
                rng.integers(0, 26, size=n)])
        else:
            cols.append(np.full(n, ord(ch), dtype=np.uint32))
    if not cols or n == 0:
        return [""] * n
    chars = np.ascontiguousarray(np.stack(cols, axis=1).astype(np.uint32))
    return chars.view(f"U{len(shape)}").ravel().tolist()


def _int_limit(dtype: pl.DataType) -> float:
    if dtype.is_float():
        return 10.0 ** _FLOAT_DIGITS - 1
    try:
        return float(np.iinfo(str(dtype).lower()).max)
    except (TypeError, ValueError):
        return 10.0 ** _FLOAT_DIGITS - 1


def _shape_tokens(name: str, levels: pl.Series, n: int, taken: set[str], min_levels: int,
                  rng: np.random.Generator, dtype: pl.DataType | None, *,
                  n_values: int | None = None, extra: int = 0,
                  positional: bool = False, room_for: int | None = None
                  ) -> list[str] | None:
    """``n`` distinct shape-preserving tokens, none of them in ``taken``; ``None`` when the
    column's shapes have too little room (text columns then use indexed tokens).
    ``n_values`` (default: ``len(taken)``) is the number of the column's values the shapes
    must have room for; ``extra`` tokens drawn in another call count for the fallback width.
    ``positional`` (ADR-0031, a minimum above 1): a token drawn again (it met a source value
    or an earlier token) is drawn from a stream of its own position and attempt, so a
    collision changes that token only, not the other tokens drawn again with it.
    ``room_for`` (a minimum above 1): the count the fallback width is sized for, in place of
    the values and tokens counted one by one."""
    numeric = dtype is not None
    n_values = len(taken) if n_values is None else n_values
    shapes, weights = _common_shapes(levels, min_levels, n_values, numeric)
    limit = _int_limit(dtype) if dtype is not None else math.inf
    if numeric:
        fits = [i for i, s in enumerate(shapes) if 10.0 ** max(s.count("9") - 1, 0) <= limit]
        shapes, weights = [shapes[i] for i in fits], weights[fits]
        if not shapes:
            # no common digit count has room: use the shortest width that does
            count = n_values + n + extra if room_for is None else room_for
            d = max(2, math.ceil(math.log10(CAPACITY_FACTOR * (count + 1) / 9.0)) + 1)
            if 10.0 ** (d - 1) > limit:
                raise ProfilingError(
                    f"cannot pseudonymise column {name!r}: its integer dtype {dtype} has no "
                    f"room for distinct stand-in codes; cast the column to strings first")
            shapes, weights = ["9" * d], np.ones(1)
        weights = weights / weights.sum()
    if not shapes:
        return None
    roomiest = max(range(len(shapes)), key=lambda i: _capacity(shapes[i], numeric))
    retry_base = int(rng.integers(0, 2 ** 63)) if positional else 0
    picks = rng.choice(len(shapes), size=n, p=weights)
    out = np.empty(n, dtype=object)
    todo = np.arange(n)
    used = set(taken)
    for attempt in range(_MAX_DRAWS):
        if todo.size == 0:
            break
        # after repeated collisions the remaining tokens take the roomiest shape
        k = picks[todo] if attempt < _MAX_DRAWS // 2 else np.full(todo.size, roomiest)
        drawn = np.empty(todo.size, dtype=object)
        if positional and attempt > 0:
            for j, pos in enumerate(todo.tolist()):
                drawn[j] = _fill_many(shapes[int(k[j])], 1,
                                      stream(retry_base, "retry", int(pos), attempt),
                                      numeric)[0]
        else:
            for i in np.unique(k):
                rows = np.flatnonzero(k == i)
                drawn[rows] = _fill_many(shapes[int(i)], rows.size, rng, numeric)
        retry = []
        for pos, tok in zip(todo.tolist(), drawn.tolist()):
            if tok in used or (numeric and float(tok) > limit):
                retry.append(pos)
                continue
            used.add(tok)
            out[pos] = tok
        todo = np.asarray(retry, dtype=np.int64)
    if todo.size:
        raise ProfilingError(f"cannot pseudonymise column {name!r}: no room for distinct "
                             f"tokens in its value shapes")
    return [str(t) for t in out]


def _indexed_tokens(name: str, n_kept: int, n_pool: int, n_rare: int, taken: set[str],
                    email: bool, rng: np.random.Generator
                    ) -> tuple[list[str], dict[str, Any]]:
    """Numbered tokens: ``1 .. n_kept`` for the kept levels, then ``n_pool`` numbers left free
    for the stand-ins of pooled rows (ADR-0019), then the rare levels. The tag is drawn until
    no source value starts with the prefix, so no number can be a source value. The width
    follows the kept levels and the pool, not the number of rare values."""
    for _ in range(_MAX_DRAWS):
        tag = "".join(_TAG_ALPHABET[int(i)]
                      for i in rng.integers(0, len(_TAG_ALPHABET), TAG_LENGTH))
        prefix = f"{_slug(name)}_{tag}_"
        if not any(t.startswith(prefix) for t in taken):
            break
    else:                                       # pragma: no cover - 27^4 tags
        raise ProfilingError(f"cannot pseudonymise column {name!r}: no free token prefix")
    width = max(2, len(str(n_kept + n_pool)))
    suffix = f"@{EMAIL_DOMAIN}" if email else ""
    numbers = [*range(1, n_kept + 1),
               *range(n_kept + n_pool + 1, n_kept + n_pool + n_rare + 1)]
    pool = {"prefix": prefix, "first": n_kept + 1, "width": width, "suffix": suffix}
    return [f"{prefix}{i:0{width}d}{suffix}" for i in numbers], pool


def _stream(seed: int, name: str, levels: list[str], counts: list[int]) -> np.random.Generator:
    """The column's token stream: seeded from the fit seed, the column name and a digest of
    every value with its count (see the module docstring). Nothing of it is stored."""
    h = hashlib.sha256()
    h.update(f"ectype.pseudonym\x1f{int(seed)}\x1f{name}\x1f".encode("utf-8", "surrogatepass"))
    for label, count in sorted(zip(levels, counts)):
        h.update(label.encode("utf-8", "surrogatepass"))
        h.update(f"\x1e{int(count)}\x1f".encode())
    return stream(int.from_bytes(h.digest()[:16], "little"), "pseudonym", name)


def _stored_parts(levels: list[str], counts: list[int], rows: int,
                  policy: DisclosurePolicySpec, units: Any = None,
                  labels: pl.Series | None = None) -> tuple[list[str], list[int], int]:
    """The counts the categorical marginal stores for a column with these levels (ADR-0031):
    the levels pooled as ``pool_categories`` does (``__other__`` last), then a partition of
    the stored count of the filled rows, as ``profiling.univariate`` stores them. Returns the
    pooled labels, their stored counts and the stored count of the filled rows. ``units`` (a
    ``Support`` that counts privacy units, aligned with ``labels``, the column's labels) pools
    the levels too few units hold as well (ADR-0029)."""
    if units is not None and labels is not None:
        present = labels.is_not_null().to_numpy()
        kept, kc, _ = units.silent().take(present).pool_categories(
            np.asarray(levels, dtype=str), np.asarray(counts, dtype=np.int64),
            row_labels=labels.drop_nulls().to_numpy().astype(str))
        filled = units.stored_count(present, int(rows))
    else:
        kept, kc, _ = pool_categories(np.asarray(levels, dtype=str),
                                      np.asarray(counts, dtype=np.int64), policy)
        filled = stored_count(int(sum(counts)), int(rows), policy)
    parts = stored_partition(kc, filled, policy) if len(kc) else np.zeros(0)
    return ([str(x) for x in kept.tolist()], [int(round(float(c))) for c in parts.tolist()],
            int(filled))


def _stored_streams(seed: int, name: str, levels: list[str], counts: list[int], rows: int,
                    policy: DisclosurePolicySpec, units: Any = None,
                    labels: pl.Series | None = None
                    ) -> tuple[np.random.Generator, np.random.Generator]:
    """The token streams under a policy with a minimum above 1 (ADR-0031): seeded from the fit
    seed, the column name, the counts the categorical marginal stores for the column (the
    levels pooled as ``pool_categories`` does, then a partition of the stored count of the
    filled rows, as ``profiling.univariate`` stores them) and a digest of the values held by
    at least ``m`` rows (sorted, without their counts). So two tables whose stored counts and
    whose values of at least ``m`` rows are equal draw the same tokens, fewer than ``m`` rows
    of any value decide none of them, and the file alone cannot rebuild the stream (a holder
    of the fingerprint could otherwise replay it and read a source value off a token the fit
    skipped because it equals one). Returns the stream of the kept levels and the pool, and a
    stream of its own for the rare levels (their number is not stored). With ``units``, only
    values that ``m`` privacy units hold are in the digest."""
    m = count_minimum(policy)
    kept, parts, _ = _stored_parts(levels, counts, rows, policy, units, labels)
    held = [m] * len(levels)
    if units is not None and labels is not None:
        present = labels.is_not_null().to_numpy()
        held = units.take(present).per_label(labels.drop_nulls().to_numpy().astype(str),
                                             levels).tolist()
    h = hashlib.sha256()
    h.update(f"ectype.pseudonym.stored\x1f{int(seed)}\x1f{name}\x1f{int(rows)}\x1f"
             .encode("utf-8", "surrogatepass"))
    for lab, c in zip(kept, parts):
        h.update(f"{'o' if lab == OTHER else 'k'}{c}\x1f".encode())
    h.update(b"\x1d")
    for label in sorted(lv for lv, c, h in zip(levels, counts, held) if c >= m and h >= m):
        h.update(label.encode("utf-8", "surrogatepass") + b"\x1f")
    entropy = int.from_bytes(h.digest()[:16], "little")
    return stream(entropy, "pseudonym", name), stream(entropy, "pseudonym-rare", name)


def _describe(style: str, tokens: list[str], levels: pl.Series) -> str:
    if style == "shape":
        shapes = sorted(set(_shapes(pl.Series(levels.name, tokens[:1000], dtype=pl.String))
                            .to_list()))
        shown = ", ".join(repr(s) for s in shapes[:3]) + (", ..." if len(shapes) > 3 else "")
        return (f"stand-in codes that keep the column's common shape(s) {shown} with random "
                f"digits and letters")
    example = tokens[0] if tokens else ""
    return (f"numbered stand-in tokens such as {example!r} (numbered in random order; the "
            f"tag before the number is specific to this fingerprint)")


def pool_size(pooled_rows: int, support: int) -> int:
    """Stand-ins for ``pooled_rows`` pooled rows (ADR-0019): the rows divided by the mean of
    the fixed size law on ``1 .. support - 1``, to two significant digits. A function of the
    pooled share and the policy only."""
    if pooled_rows <= 0 or support <= 1:
        return 0
    return _round_sig(pooled_rows / size_law_mean(support - 1))


def _pseudonymise_column(s: pl.Series, col: ColumnSchema, policy: DisclosurePolicySpec,
                         seed: int, expand: bool = True, support: Any = None
                         ) -> tuple[pl.Series, ColumnSchema, dict[str, Any],
                                    dict[str, Any] | None]:
    dtype = s.dtype
    integral = True
    if dtype.is_float():
        nn = s.fill_nan(None).drop_nulls()
        integral = bool((nn == nn.round(0)).all()) if nn.len() else True
    if not supports_pseudonym(dtype, integral):
        raise ProfilingError(
            f"column {col.name!r} ({dtype}) cannot have the role 'pseudonym': it needs text "
            f"or integer codes (cast the column to strings to pseudonymise it anyway)")
    numeric = dtype.is_numeric()
    labels = _labels(s)
    vc = labels.drop_nulls().value_counts(name="__n__")
    all_levels = [str(x) for x in vc[:, 0].to_list()]
    all_counts = [int(x) for x in vc[:, 1].to_list()]
    units = support if support is not None and support.counts_units else None
    if count_minimum(policy) > 1:
        # seeded from what the fingerprint stores, not from the values (ADR-0031)
        rng, rare_rng = _stored_streams(seed, col.name, all_levels, all_counts, s.len(), policy,
                                        units, labels)
    else:
        rng = _stream(seed, col.name, all_levels, all_counts)
        rare_rng = rng

    support = max(1, int(policy.min_category_support))
    real = sorted((lv, c) for lv, c in zip(all_levels, all_counts) if not _is_blank(lv))
    if units is not None:
        # (ADR-0029) a level gets a token of its own only when the minimum of privacy units
        # hold it; the others are pooled like rare levels
        present = labels.is_not_null().to_numpy()
        held = units.take(present).per_label(labels.drop_nulls().to_numpy().astype(str),
                                             [lv for lv, _ in real])
        few = {lv for (lv, c), h in zip(real, held) if c >= support and h < units.minimum}
        units.tally("categories", len(few))
        real_rare = {lv for lv, c in real if c < support} | few
    else:
        real_rare = {lv for lv, c in real if c < support}
    kept = [lv for lv, c in real if lv not in real_rare]
    rare = [lv for lv, c in real if lv in real_rare]
    # kept levels first, each group in an order drawn from the stream
    ordered = ([kept[i] for i in rng.permutation(len(kept))]
               + [rare[i] for i in rare_rng.permutation(len(rare))])
    level_series = pl.Series(col.name, [lv for lv, _ in real], dtype=pl.String)
    if count_minimum(policy) > 1 and kept:
        # the style and the stand-ins' shapes are decided on the levels held by at least the
        # minimum of rows: a rare value's shape decides nothing (ADR-0031, R2/R4). With no
        # kept level, every level as before (the support side).
        level_series = pl.Series(col.name, kept, dtype=pl.String)
    taken = set(all_levels)
    style = "shape" if numeric else token_style(level_series)
    pooled_rows = sum(c for lv, c in real if lv in real_rare)
    filled = sum(c for _, c in real)
    if count_minimum(policy) > 1:
        # the pool and its note follow the pooled rows as the marginal stores them (ADR-0031):
        # the stored count of ``__other__`` in the stored partition, not the exact rows
        labs, parts, filled_stored = _stored_parts(all_levels, all_counts, s.len(), policy,
                                                   units, labels)
        pooled_rows = sum(c for lab, c in zip(labs, parts) if lab == OTHER)
        filled = filled_stored
    # fewer pooled rows than the policy's count minimum are none (ADR-0031): no stand-in pool
    # and no note say that rare values exist
    few_pooled = pooled_rows < count_minimum(policy)
    n_pool = pool_size(pooled_rows, support) if expand and not few_pooled else 0
    tokens: list[str] | None = None
    pool: dict[str, Any] | None = None
    if style == "shape":
        n_stored = min(n_pool, POOL_TOKENS_MAX)
        shape_dtype = dtype if numeric else None
        if rare_rng is rng:
            drawn = _shape_tokens(col.name, level_series, len(ordered) + n_stored, taken,
                                  support, rng, shape_dtype)
        else:
            # the kept levels' and the pool's tokens first, the rare levels' from their own
            # stream: the number of rare levels draws none of the stored tokens. The room is
            # sized for the kept levels and the stored count of the pooled rows (at least as
            # many as the rare levels), not for the rare levels counted one by one
            n_values = len(kept) + pooled_rows
            room = n_values + len(kept) + n_stored + pooled_rows
            drawn = _shape_tokens(col.name, level_series, len(kept) + n_stored, taken, support,
                                  rng, shape_dtype, n_values=n_values, positional=True,
                                  room_for=room)
            if drawn is not None and rare:
                more = _shape_tokens(col.name, level_series, len(rare), taken | set(drawn),
                                     support, rare_rng, shape_dtype, n_values=n_values,
                                     positional=True, room_for=room)
                drawn = None if more is None else drawn + more
        if drawn is not None:
            k = len(kept)
            tokens = drawn[:k] + drawn[k + n_stored:]
            if n_pool:
                pool = {"style": "shape", "tokens": drawn[k:k + n_stored]}
        else:
            style = "indexed"
    if tokens is None:
        tokens, numbering = _indexed_tokens(col.name, len(kept), n_pool, len(rare), taken,
                                            style == "email", rng)
        if n_pool:
            pool = {"style": "email" if style == "email" else "indexed", **numbering}
    if pool is not None:
        pool.update(count=n_pool, max_size=support - 1)

    old = ordered + [lv for lv in all_levels if _is_blank(lv)]
    new = tokens + [lv for lv in all_levels if _is_blank(lv)]
    if old:
        out = labels.replace_strict(pl.Series(old, dtype=pl.String),
                                    pl.Series(new, dtype=pl.String), default=None,
                                    return_dtype=pl.String)
    else:
        out = labels
    physical = col.physical_dtype
    if numeric:
        out = out.cast(dtype)
    elif dtype == pl.Categorical:
        out = out.cast(pl.Categorical)
    elif isinstance(dtype, pl.Enum):
        physical = "String"            # the Enum dtype lists the source labels
    note = (f"pseudonymised: every value replaced by {_describe(style, tokens, level_series)}; "
            f"no source value of this column is stored or generated")
    notes = [*col.notes, note]
    if rare and not few_pooled:
        by = "privacy units" if units is not None else "rows"
        share = stored_count(pooled_rows, filled, policy) / max(filled, 1)
        if pool is not None:
            notes.append(
                f"values held by fewer than {support} {by} ({share:.1%} of the filled rows) "
                f"are pooled by the model and generated as {n_pool} fresh stand-ins of this "
                f"column's style, with sizes of 1 to {support - 1} rows drawn from a fixed law "
                f"(not learned from the rare values); rare_stand_ins='pool' generates them "
                f"as {OTHER!r}")
        else:
            notes.append(f"values held by fewer than {support} {by} ({share:.1%} of the filled "
                         f"rows) are pooled and generated as {OTHER!r}"
                         + (" (rare_stand_ins='pool')" if not expand else ""))
    schema = col.model_copy(update={"physical_dtype": physical, "pattern": None,
                                    "min_value": None, "max_value": None, "decimals": None,
                                    "integer_valued": False, "bool_labels": None,
                                    "notes": notes})
    return out.alias(col.name), schema, {"token_style": style}, pool


def pseudonymise(df: pl.DataFrame, columns: list[ColumnSchema], policy: DisclosurePolicySpec,
                 seed: int, *, rare_stand_ins: str = "expand",
                 pools: dict[str, dict[str, Any]] | None = None, support: Any = None
                 ) -> tuple[pl.DataFrame, list[ColumnSchema], dict[str, Any]]:
    """Replace the values of every ``pseudonym`` column of ``df`` by tokens.

    Returns the rewritten frame, the column schemas (each pseudonym column with a note on its
    tokens; an ``Enum`` dtype, which would list the source labels, recorded as ``String``) and
    a diagnostics dict ``{column: {"token_style": ...}}``. ``df`` is returned unchanged when
    no column has the role.

    With ``rare_stand_ins="expand"`` (the default) a column with values below the support
    minimum gets a pool of fresh stand-ins for its pooled rows (ADR-0019): its parameters
    (and, for shape-style tokens, the tokens) are written to ``pools`` when a dict is passed.
    ``"pool"`` keeps the pooled rows as ``__other__``.
    """
    if rare_stand_ins not in RARE_STAND_INS:
        raise ProfilingError(f"rare_stand_ins must be one of {list(RARE_STAND_INS)}, got "
                             f"{rare_stand_ins!r}")
    diag: dict[str, Any] = {}
    out_cols: list[ColumnSchema] = []
    replaced: list[pl.Series] = []
    for col in columns:
        if col.role != Role.PSEUDONYM or col.name not in df.columns:
            out_cols.append(col)
            continue
        series, schema, info, pool = _pseudonymise_column(
            df.get_column(col.name), col, policy, seed, rare_stand_ins == "expand", support)
        if pool is not None and pools is not None:
            pools[col.name] = pool
        replaced.append(series)
        out_cols.append(schema)
        diag[col.name] = info
    if replaced:
        df = df.with_columns(replaced)
    return df, out_cols, diag
