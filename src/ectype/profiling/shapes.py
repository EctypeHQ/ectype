"""Identifier formats and e-mail identifiers (ADR-0019): what a text identifier looks like.

``identifier_spec`` learns, from the source values of an ``identifier`` column, how its fresh
values are written, and returns the ``string_token`` spec with a note for the column. Nothing
it stores is a source value: only what every value of a large group of values shares (a
*format*), and for e-mail addresses only the lengths of the local part's runs, its case and
the domains that are public mail providers.

Formats
-------
Values are grouped by their *skeleton* (every letter and digit becomes one placeholder, other
characters are kept). A group is a format when it holds at least ``min_category_support``
distinct values and ``FORMAT_MIN_SHARE`` of them (at most ``FORMAT_MAX`` formats). Each position
gets a class from the group's values; runs of one kind (digits, letters, mixed) between the
skeleton's punctuation are literals only when every value of the group has the same run.

A format whose values are dense (``IDENTIFIER_DENSE_SPAN_FACTOR``) is a *sequence*: generated
values continue above the largest source value (rounded up to two significant digits). Any
other format is *random*: a keyed permutation of its space whose key is checked at fit time
so that no source value of the format lies among the positions generation may use.

E-mail addresses
----------------
An identifier whose values are e-mail addresses (``EMAIL_MIN_SHARE``) keeps the forms of its
local parts (letter runs, digit runs and punctuation with their lengths; ``EMAIL_FORM_MIN_SHARE``
and ``min_category_support`` addresses each) and their case. By default (``email_domains=
"replace"``) every address is generated at one reserved example domain and nothing about the
source's domains is stored. With ``email_domains="providers"`` the domains that are on
``PUBLIC_MAIL_PROVIDERS`` and held by ``min_category_support`` addresses are kept with their
shares, and every other domain is replaced by a stand-in under a reserved example domain: one
stand-in each for domains held by ``min_category_support`` addresses, and fresh stand-ins of
the fixed size law of ``generation.identifiers.pool_weights`` for the pooled rest. Letter runs
are generated as
pronounceable syllables, checked like a random format against the source's local parts (in
lower case), so no generated address has a source address's local part.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import polars as pl

from ectype.fingerprint.disclosure import (
    count_minimum,
    count_without,
    distinct_without,
    resolve_policy,
    stored_count,
    stored_rate,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, ModelSpec
from ectype.generation.identifiers import (
    _FEISTEL_ROUNDS,
    CLASSES,
    Layout,
    format_values,
    keyed_permutation_inverse,
    run_alphabets,
    size_law_mean,
)
from ectype.rng import stream

__all__ = ["identifier_spec", "learn_formats", "email_spec", "PUBLIC_MAIL_PROVIDERS",
           "FORMAT_MIN_SHARE", "FORMAT_MAX", "EMAIL_MIN_SHARE", "EMAIL_FORM_MIN_SHARE",
           "EMAIL_FORM_MAX"]

#: a skeleton is a format when this share of the values (and min_category_support of them)
#: have it
FORMAT_MIN_SHARE = 0.05
FORMAT_MAX = 8
#: dense values (span at most this times their count) are continued as a sequence
DENSE_SPAN_FACTOR = 2.0
#: an identifier is generated as e-mail addresses when this share of its values are ones
EMAIL_MIN_SHARE = 0.9
#: a local-part form is kept when this share of the addresses have it (and
#: min_category_support of them)
EMAIL_FORM_MIN_SHARE = 0.005
EMAIL_FORM_MAX = 64
#: generation may use at least this many positions of a random format ...
LIMIT_MIN = 1_000_000
#: ... and at least this many times the source's rows
LIMIT_ROWS_FACTOR = 20
_KEY_TRIES = 64
#: digits of the stored shares
_WEIGHT_DIGITS = 3
#: domains that hold mail for many unrelated people (a fixed vocabulary, not a lookup: a
#: provider that is missing is treated as a private domain, which errs on the safe side)
PUBLIC_MAIL_PROVIDERS = frozenset({
    "gmail.com", "googlemail.com", "yahoo.com", "yahoo.co.uk", "yahoo.fr", "yahoo.de",
    "ymail.com", "outlook.com", "hotmail.com", "hotmail.co.uk", "hotmail.fr", "live.com",
    "msn.com", "aol.com", "icloud.com", "me.com", "mac.com", "proton.me", "protonmail.com",
    "gmx.com", "gmx.de", "gmx.net", "web.de", "mail.com", "yandex.ru", "yandex.com",
    "mail.ru", "qq.com", "163.com", "126.com", "zoho.com", "fastmail.com", "tutanota.com",
    "comcast.net", "verizon.net", "att.net", "sbcglobal.net", "orange.fr", "free.fr",
    "laposte.net", "libero.it", "t-online.de", "btinternet.com", "naver.com",
})
#: reserved second-level domains for stand-in domains (RFC 2606), tried in order
_STAND_IN_BASES = ("example.com", "example.net", "example.org")

_EMAIL = r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$"


def _round_up(value: int, digits: int = 2, policy: DisclosurePolicySpec | None = None) -> int:
    """The smallest integer with at most ``digits`` significant digits above ``value``; with
    a policy whose count minimum is above 1, the smallest power of ten above it (ADR-0031)."""
    v = max(int(value), 0) + 1
    if policy is not None and count_minimum(policy) > 1:
        p = 1
        while p < v:
            p *= 10
        return p
    scale = 10 ** max(len(str(v)) - digits, 0)
    return int(math.ceil(v / scale) * scale)


def _round_sig(x: float, digits: int = 2) -> int:
    if x <= 0:
        return 0
    scale = 10 ** max(int(math.floor(math.log10(x))) + 1 - digits, 0)
    return max(int(round(x / scale) * scale), 1)


def _weights(counts: list[int]) -> list[float]:
    total = float(sum(counts)) or 1.0
    return [round(c / total, _WEIGHT_DIGITS) or 10.0 ** -_WEIGHT_DIGITS for c in counts]


# ---------------------------------------------------------------------------------------------
# formats
# ---------------------------------------------------------------------------------------------


def _position_class(chars: set[str]) -> str:
    if all(c.isdigit() for c in chars):
        return "digit"
    if all("A" <= c <= "Z" for c in chars):
        return "upper"
    if all("a" <= c <= "z" for c in chars):
        return "lower"
    for name in ("hex", "HEX", "alnum_upper", "alnum_lower"):
        if chars <= set(CLASSES[name]):
            return name
    return "alnum"


def _kind(cls: str) -> str:
    return "digit" if cls == "digit" else "letter" if cls in ("upper", "lower") else "mixed"


def _char_kind(c: str) -> str:
    if not (c.isalnum() and c.isascii()):
        return "other"
    return "digit" if c.isdigit() else "upper" if c.isupper() else "lower"


def _position_chars(column: np.ndarray, m: int) -> set[str]:
    """The characters a position of a format is made of, from the code points of its values
    there (ADR-0031): a kind of character (digits, upper-case or lower-case letters) held by
    fewer than ``m`` values is none for the format (R2), unless no kind has ``m``; a position
    on which all but fewer than ``m`` values agree, and at least ``m`` do, is that character
    (R1). With ``m = 1`` every character that occurs."""
    codes, counts = np.unique(column, return_counts=True)
    chars = [chr(int(c)) for c in codes]
    if m <= 1:
        return set(chars)
    by_kind: dict[str, int] = {}
    for c, n in zip(chars, counts):
        by_kind[_char_kind(c)] = by_kind.get(_char_kind(c), 0) + int(n)
    kinds = {k for k, n in by_kind.items() if n >= m}
    if kinds:
        keep = [i for i, c in enumerate(chars) if _char_kind(c) in kinds]
        chars, counts = [chars[i] for i in keep], counts[keep]
    if len({_char_kind(c) for c in chars}) > 1:
        # digits and letters: the narrowest mixed class that all but fewer than m values fit
        # (a letter beyond a-f at a hex position, held by fewer than m values, is none: R2)
        for name in ("hex", "HEX", "alnum_upper", "alnum_lower"):
            inside = np.array([c in CLASSES[name] for c in chars])
            if int(counts[inside].sum()) >= m and int(counts[~inside].sum()) < m:
                chars, counts = [c for c, i in zip(chars, inside) if i], counts[inside]
                break
    top = int(np.argmax(counts))
    if int(column.size) - int(counts[top]) < m <= int(counts[top]):
        return {chars[top]}
    return set(chars)


def _runs_of(values: list[str], policy: DisclosurePolicySpec | None = None
             ) -> list[dict[str, Any]]:
    """Runs of one format's values (all of one skeleton): literals where every value agrees
    on a whole run, classes elsewhere. With a policy, a kind of character at a position held
    by fewer values than its minimum is none, and a position on which all but fewer than the
    minimum agree is a literal (ADR-0031, R1 and R2): those few values are outside the format,
    and generated values never take their characters."""
    length = len(values[0])
    codes = np.array(values, dtype=f"U{length}").view(np.uint32).reshape(len(values), length)
    m = 1 if policy is None else count_minimum(policy)
    columns = [_position_chars(codes[:, p], m) for p in range(length)]
    runs: list[dict[str, Any]] = []
    p = 0
    while p < length:
        chars = columns[p]
        c0 = next(iter(chars))
        if not c0.isalnum() or not c0.isascii():
            runs.append({"literal": c0})       # punctuation of the skeleton
            p += 1
            continue
        cls = _position_class(chars)
        kind = _kind(cls)
        q = p
        classes = []
        while q < length:
            cq = columns[q]
            c = next(iter(cq))
            if not (c.isalnum() and c.isascii()):
                break
            k = _position_class(cq)
            if _kind(k) != kind:
                break
            classes.append((k, cq))
            q += 1
        if all(len(cq) == 1 for _, cq in classes):
            runs.append({"literal": "".join(next(iter(cq)) for _, cq in classes)})
        else:
            # a run with one varying position is variable as a whole (constant leading zeros
            # of a counter are part of its number); its class covers every position
            merged: set[str] = set().union(*(cq for _, cq in classes))
            runs.append({"class": _position_class(merged), "length": q - p})
        p = q
    out: list[dict[str, Any]] = []
    for r in runs:                              # join adjacent literals
        if "literal" in r and out and "literal" in out[-1]:
            out[-1] = {"literal": out[-1]["literal"] + r["literal"]}
        else:
            out.append(r)
    return out


def _verified_key(values: list[str], layout: Layout, n_rows: int, rng: np.random.Generator,
                  ) -> tuple[list[int], int, int] | None:
    """A permutation key and limit such that no value of ``values`` is among the first
    ``limit`` positions generation may use; ``None`` when none is found."""
    ok, num, extra_ok = layout.encode(values)
    limit = int(min(layout.space, max(LIMIT_MIN, LIMIT_ROWS_FACTOR * n_rows)))
    floor = 2 * max(n_rows, 1)
    while limit >= floor:
        for _ in range(_KEY_TRIES):
            keys = rng.integers(0, 2**63, size=_FEISTEL_ROUNDS, dtype=np.uint64)
            extra_key = int(rng.integers(0, 2**63))
            if layout.extra:
                ok, num, extra_ok = layout.encode(values, extra_key)
                cand = extra_ok
            else:
                cand = ok
            if not cand.any():
                return [int(k) for k in keys], extra_key, limit
            pos = keyed_permutation_inverse(num[cand], layout.space, keys)
            if not bool((pos < np.uint64(limit)).any()):
                return [int(k) for k in keys], extra_key, limit
        limit //= 2
    return None


def _widen(runs: list[dict[str, Any]], by: int) -> list[dict[str, Any]]:
    """``runs`` with the longest variable run ``by`` positions longer."""
    var = [i for i, r in enumerate(runs) if "literal" not in r]
    i = max(var, key=lambda j: (int(runs[j]["length"]), -j))
    out = [dict(r) for r in runs]
    out[i]["length"] = int(out[i]["length"]) + by
    return out


#: how many positions a random format may be widened by when its own space is too tight
_MAX_WIDEN = 3


def _random_format(runs: list[dict[str, Any]], group: list[str], every: list[str],
                   n_rows: int, rng: np.random.Generator
                   ) -> tuple[dict[str, Any] | None, int]:
    """A verified random format for ``runs`` (checked against the format's own ``group`` of
    source values), or, when its space is too tight, the same format with its longest variable
    run widened by up to ``_MAX_WIDEN`` positions (checked against ``every`` source value: a
    widened format has a skeleton of its own). Returns the format and the widening."""
    for by in range(_MAX_WIDEN + 1):
        r = runs if by == 0 else _widen(runs, by)
        layout = Layout(run_alphabets(r))
        if layout.space < 2 * max(n_rows, 1):
            continue
        found = _verified_key(group if by == 0 else every, layout, n_rows, rng)
        if found is None:
            continue
        keys, extra_key, limit = found
        fmt: dict[str, Any] = {"runs": r, "mode": "random", "key": keys, "limit": limit}
        if layout.extra:
            fmt["extra_key"] = extra_key
        return fmt, by
    return None, 0


def _format_label(runs: list[dict[str, Any]]) -> str:
    parts = []
    for r in runs:
        if "literal" in r:
            parts.append(repr(r["literal"]))
        else:
            cls = {"digit": "digits", "upper": "upper-case letters",
                   "lower": "lower-case letters", "hex": "hex digits", "HEX": "hex digits",
                   "syllable": "letters"}.get(str(r["class"]), "letters or digits")
            parts.append(f"{r['length']} {cls}")
    return " then ".join(parts)


def legacy_pattern(runs: list[dict[str, Any]]) -> str:
    """The ``pattern`` parameter kept beside ``formats`` for engines that do not know them
    (ADR-0019, section 5): the format's shape in the 0.1.0 pattern language, ``9`` for a
    digit, ``A`` for a letter or any other variable position, punctuation as it is. The
    letters and digits of a literal run are written as their class too: an engine before 0.2
    fills every ``A`` and ``9`` at random, so a literal prefix in the pattern (``CUST-``)
    would make it draw from the space the source keys are in."""
    out = []
    for a in run_alphabets(runs):
        if a == CLASSES["digit"] or (len(a) == 1 and a.isdigit()):
            out.append("9")
        elif len(a) == 1 and not a.isalnum():
            out.append(a)
        else:
            out.append("A")
    return "".join(out)


def _as_series(values: Any) -> pl.Series:
    if isinstance(values, pl.Series):
        return values.cast(pl.String).drop_nulls()
    return pl.Series("v", [str(v) for v in values], dtype=pl.String)


def learn_formats(values: Any, policy: DisclosurePolicySpec, n_rows: int,
                  rng: np.random.Generator) -> tuple[list[dict[str, Any]], float, list[str]]:
    """``(formats, share of values in no format, descriptions)`` (see the module docstring).
    ``values`` is a list or a Series of the column's values; only their set matters."""
    distinct = _as_series(values).unique().sort()
    if distinct.len() == 0:
        return [], 1.0, []
    support = max(1, int(policy.min_category_support))
    frame = pl.DataFrame({"v": distinct,
                          "skel": distinct.str.replace_all(r"[0-9A-Za-z]", "x")})
    sizes = (frame.group_by("skel").agg(pl.len().alias("n"))
             .sort(["n", "skel"], descending=[True, False]))
    total = distinct.len()
    formats: list[dict[str, Any]] = []
    counts: list[int] = []
    described: list[str] = []
    every: list[str] | None = None
    for skel, size in sizes.iter_rows():
        if len(formats) >= FORMAT_MAX:
            break
        if size < support or size < FORMAT_MIN_SHARE * total:
            break
        vals = frame.filter(pl.col("skel") == skel)["v"].to_list()
        runs = _runs_of(vals, policy)
        layout = Layout(run_alphabets(runs))
        if layout.full < 2:
            continue                            # every value the same: not an identifier
        fmt: dict[str, Any] | None = None
        if layout.full < 2**60 and not layout.extra:
            fits, num, _ = layout.encode(vals)
            # (the values the format writes; the few outside it are never generated)
            num = num[fits] if fits.any() else num
            lo, hi = int(num.min()), int(num.max())
            # dense or not is judged on the values by rank (the m - 1 most extreme on each
            # side count by rank only, ADR-0031); the start lies above every value
            ranked = np.sort(np.asarray(num, dtype=np.float64))
            m = count_minimum(policy)
            r_lo, r_hi = ((int(ranked[m - 1]), int(ranked[-m])) if 1 < m and 2 * m - 1 <= ranked.size
                          else (lo, hi))
            start = _round_up(hi, policy=policy)
            room = layout.full - start
            if r_hi - r_lo + 1 <= DENSE_SPAN_FACTOR * len(vals) and room >= n_rows:
                fmt = {"runs": runs, "mode": "sequence", "start": start}
        widened = 0
        if fmt is None:
            if every is None:
                every = distinct.to_list()
            fmt, widened = _random_format(runs, vals, every, n_rows, rng)
            if fmt is None:
                continue
        formats.append(fmt)
        counts.append(len(vals))
        if fmt["mode"] == "sequence":
            first = format_values(fmt, np.zeros(1, dtype=np.uint64), np.zeros(0, np.uint64))
            how = f"a sequence from {first[0]!r}, above every source value"
        else:
            how = "random values, none of them a source value"
            if widened:
                how += (f"; {widened} position(s) longer than the source's, because its "
                        f"space has too little room beside the source values")
        described.append(f"{_format_label(fmt['runs'])} ({how})")
    for f, w in zip(formats, _weights(counts)):
        f["weight"] = w
    covered = sum(counts)
    return formats, 1.0 - covered / total, described


# ---------------------------------------------------------------------------------------------
# e-mail addresses
# ---------------------------------------------------------------------------------------------


def _skeleton_runs(skel: str) -> list[dict[str, Any]]:
    """Runs of a local part's skeleton (``a`` letters, ``9`` digits, punctuation kept):
    letter runs become pronounceable syllables, digit runs digits, punctuation literals."""
    runs: list[dict[str, Any]] = []
    for m in re.finditer(r"a+|9+|[._+\-]", skel):
        tok = m.group(0)
        if tok[0] == "a":
            runs.append({"class": "syllable", "length": len(tok)})
        elif tok[0] == "9":
            runs.append({"class": "digit", "length": len(tok)})
        else:
            runs.append({"literal": tok})
    return runs


def _case(locals_: pl.Series) -> str:
    letters = locals_.filter(locals_.str.contains(r"[A-Za-z]"))
    n = letters.len()
    if n == 0:
        return "lower"
    if int((letters == letters.str.to_lowercase()).sum()) >= EMAIL_MIN_SHARE * n:
        return "lower"
    if int((letters == letters.str.to_uppercase()).sum()) >= EMAIL_MIN_SHARE * n:
        return "upper"
    # every letter run starts with an upper-case letter followed by lower-case ones
    title = ~letters.str.contains(r"(^|[^A-Za-z])[a-z]|[A-Za-z][A-Z]")
    return "title" if int(title.sum()) >= EMAIL_MIN_SHARE * n else "lower"


def email_spec(values: Any, policy: DisclosurePolicySpec, n_rows: int,
               rng: np.random.Generator, domain_rule: str = "replace"
               ) -> tuple[dict[str, Any] | None, str]:
    """The ``email`` parameters of a ``string_token`` spec, and a note; ``None`` when no
    local-part form is common enough. ``domain_rule="replace"`` (the default) keeps no domain
    at all: every address gets one reserved domain, and nothing about the source's domains is
    stored. ``domain_rule="providers"`` keeps the public mail providers held by
    ``min_category_support`` distinct addresses, with their shares, and replaces every other
    domain by a stand-in.
    ``values`` is a list or a Series of the column's values; only their counts matter."""
    support = max(1, int(policy.min_category_support))
    text = _as_series(values)
    em = text.filter(text.str.contains(_EMAIL))
    total = em.len()
    if total == 0:
        return None, ""
    local = em.str.replace(r"@[^@]*$", "")
    low = local.str.to_lowercase()
    frame = pl.DataFrame({
        "low": low,
        "skel": low.str.replace_all(r"[a-z]", "a").str.replace_all(r"[0-9]", "9"),
        "dom": em.str.extract(r"@([^@]*)$", 1).str.to_lowercase(),
    })
    valid = frame.filter(pl.col("skel").str.contains(r"^[a9._+\-]+$"))
    ranked = (valid.group_by("skel").agg(pl.len().alias("n"), pl.col("low").n_unique()
                                         .alias("d"))
              .sort(["n", "skel"], descending=[True, False]))
    # (skeleton, rows, rows tested, distinct local parts tested), in the order forms are taken
    rows = [(str(sk), int(n), int(n), int(d)) for sk, n, d in ranked.iter_rows()]
    m_min = count_minimum(policy)
    if m_min > 1:
        # ADR-0031 (R3): the share and the distinct local parts must hold with m - 1 rows
        # taken away, and forms are ordered by the multiple of the minimum at or below their
        # rows (ties by the skeleton): fewer than the minimum of rows keep, drop or order none
        sizes = dict(valid.group_by(["skel", "low"]).len().group_by("skel")
                     .agg(pl.col("len")).iter_rows())
        rows = sorted(((sk, n, count_without(n, policy),
                        distinct_without(np.asarray(sizes[sk], dtype=np.int64), policy))
                       for sk, n, _, _ in rows), key=lambda r: (-(r[1] // m_min), r[0]))
    # the candidate forms (the loop below stops at the first below the thresholds), with their
    # distinct local parts gathered in one pass
    eligible = [sk for sk, _, nt, dt in rows
                if dt >= support and nt >= EMAIL_FORM_MIN_SHARE * total]
    groups = dict(valid.filter(pl.col("skel").is_in(eligible))
                  .group_by("skel").agg(pl.col("low").unique().sort()).iter_rows())
    forms: list[dict[str, Any]] = []
    counts: list[int] = []
    for skel, n, n_test, d in rows:
        if len(forms) >= EMAIL_FORM_MAX:
            break
        if d < support or n_test < EMAIL_FORM_MIN_SHARE * total:
            break
        runs = _skeleton_runs(skel)
        layout = Layout(run_alphabets(runs))
        if layout.space < 2 * max(n_rows, 1):
            continue
        locs = groups[skel]
        found = _verified_key(locs, layout, n_rows, rng)
        if found is None:
            continue
        keys, extra_key, limit = found
        f: dict[str, Any] = {"runs": runs, "mode": "random", "key": keys, "limit": limit}
        if layout.extra:
            f["extra_key"] = extra_key
        forms.append(f)
        # the weights follow the stored counts of the forms' rows (ADR-0031, R6)
        counts.append(n if m_min <= 1 else stored_count(n, total, policy))
    if not forms:
        return None, ""
    for f, w in zip(forms, _weights(counts)):
        f["weight"] = w
    # domains: rows and distinct local parts per domain
    per = frame.group_by("dom").agg(pl.len().alias("n"), pl.col("low").n_unique().alias("d"))
    dcount = dict(zip(per["dom"].to_list(), per["n"].to_list()))
    ddistinct = dict(zip(per["dom"].to_list(), per["d"].to_list()))
    replace_all = domain_rule == "replace"
    kept = [] if replace_all else sorted((d for d in dcount if d in PUBLIC_MAIL_PROVIDERS
                                          and ddistinct[d] >= support),
                                         key=lambda d: (-(dcount[d] // support), d))
    # (by the multiple of the minimum at or below a domain's rows, ties by the domain:
    # fewer than the minimum of rows never order two domains, ADR-0031)
    frequent = sorted((d for d in dcount if d not in kept and ddistinct[d] >= support),
                      key=lambda d: (-(dcount[d] // support), d))
    rest = total - sum(dcount[d] for d in kept) - sum(dcount[d] for d in frequent)
    base = next((b for b in _STAND_IN_BASES
                 if not any(d == b or d.endswith("." + b) for d in dcount)), None)
    if base is None:                            # pragma: no cover - every reserved base used
        base = "example.invalid"
    words: set[str] = set()
    stand_ins: list[str] = []
    word_layout = Layout(run_alphabets([{"class": "syllable", "length": 6}]))
    while len(stand_ins) < len(frequent):
        word = word_layout.decode(np.array([int(rng.integers(0, word_layout.space))],
                                           dtype=np.uint64))[0]
        if word not in words:
            words.add(word)
            stand_ins.append(f"{word}.{base}")
    if m_min > 1:
        # the weights and the pool follow the stored counts of the rows (ADR-0031, R6: the
        # exact shares and the pool's count moved with each address)
        dcount = {d: (stored_count(c, total, policy) if d in kept or d in frequent else c)
                  for d, c in dcount.items()}
        rest = stored_count(rest, total, policy)
    shares = [dcount[d] / total for d in kept] + [dcount[d] / total for d in frequent]
    rounded = [round(s, _WEIGHT_DIGITS) for s in shares]
    email: dict[str, Any] = {
        "forms": forms,
        "case": _case(local),
        "domains": [{"name": d, "weight": w} for d, w in zip(kept, rounded[:len(kept)])],
        "stand_in_domains": [{"name": s, "weight": w}
                             for s, w in zip(stand_ins, rounded[len(kept):])],
    }
    if replace_all:
        email["domains"], email["stand_in_domains"] = [{"name": base, "weight": 1.0}], []
        note = (f"e-mail addresses generated in {len(forms)} local-part form(s) learned from "
                f"their run lengths ({email['case']} case; letters are pronounceable "
                f"syllables, never a source local part); every domain replaced by {base} "
                f"(email_domains='replace': nothing about the source's domains is stored)")
        return email, note
    if rest >= support:                      # a smaller pool is not stored (ADR-0031)
        m = max(1, support - 1)
        email["pool"] = {"weight": round(rest / total, _WEIGHT_DIGITS) or 0.001,
                         "count": _round_sig(rest / size_law_mean(m)), "max_size": m,
                         "base": base}
    replaced = stored_rate(1.0 - sum(dcount[d] for d in kept) / total, int(total), policy)
    note = (f"e-mail addresses generated in {len(forms)} local-part form(s) learned from "
            f"their run lengths ({email['case']} case; letters are pronounceable syllables, "
            f"never a source local part); domains kept: "
            f"{', '.join(kept) if kept else 'none'} (public mail providers held by at least "
            f"{support} addresses); {replaced:.1%} of the addresses had another domain, "
            f"replaced by stand-in domains under {base}")
    return email, note


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------


def identifier_spec(s: pl.Series, col: ColumnSchema,
                    policy: DisclosurePolicySpec | str | None, seed: int,
                    email_domains: str = "replace") -> tuple[ModelSpec, list[str]]:
    """How a text identifier's fresh values are written (``string_token``), and notes. Every
    decision is a function of the column's values and counts, not of their order."""
    pol = resolve_policy(policy)
    text = s.drop_nulls().cast(pl.String)
    n_rows = text.len()
    median = text.str.len_chars().median() if n_rows else None
    if n_rows and count_minimum(pol) > 1:
        # the room a format needs, its search floor and its stored limit follow the stored
        # count of the filled rows, not the exact one (ADR-0031: the limit was 20 times the
        # filled rows and gave the number of empty cells back)
        n_rows = stored_count(n_rows, s.len(), pol) or n_rows
    params: dict[str, Any] = {"length": int(median) if median is not None else 12}  # type: ignore[arg-type]
    rng = stream(seed, "identifier", col.name, "format")
    if n_rows and float(text.str.contains(_EMAIL).mean() or 0.0) >= EMAIL_MIN_SHARE:  # type: ignore[arg-type]
        email, note = email_spec(text, pol, n_rows, rng, email_domains)
        if email is not None:
            params["pattern"] = None
            params["email"] = email
            return ModelSpec(kind="string_token", params=params), [note]
    formats, rest, described = learn_formats(text, pol, n_rows, rng)
    if not formats:
        every = text.unique().sort().to_list()
        fmt, _ = _random_format([{"class": "alnum_upper", "length": max(1, params["length"])}],
                                every, every, n_rows, rng)
        params["pattern"] = None
        why = (f"identifier values share no format held by at least "
               f"{max(1, pol.min_category_support)} values and {FORMAT_MIN_SHARE:.0%} of them")
        if fmt is None:                     # pragma: no cover - 36^(L+3) always has room
            return ModelSpec(kind="string_token", params=params), [
                f"{why}: generated as letters and digits of the median length"]
        fmt["weight"] = 1.0
        params["formats"] = [fmt]
        return ModelSpec(kind="string_token", params=params), [
            f"{why}: generated as {_format_label(fmt['runs'])} (random values, none of them "
            f"a source value)"]
    params["pattern"] = legacy_pattern(formats[0]["runs"])
    params["formats"] = formats
    note = (f"identifier generated in {len(formats)} format(s) learned from its values: "
            + "; ".join(described)
            + (f"; {stored_rate(rest, n_rows, pol):.1%} of the values had a format held by "
               f"too few values and are generated in these"
               if stored_rate(rest, n_rows, pol) > 0 else "")
            + "; no generated value equals a source value")
    return ModelSpec(kind="string_token", params=params), [note]
