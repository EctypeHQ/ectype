"""Readable aliases of constraint ids.

The stored ids of constraints are opaque: ``user_1`` for the first declared constraint and
``c_<12 hex digits>`` for a suggestion. They stay as they are (they are part of the fingerprint's
content), and every constraint also has an **alias** derived from its rule, which a reader can map
to the columns: ``start <= end`` is ``start_le_end``, ``total == price * quantity`` (stored as
``abs(total - price * quantity) <= 0.01``) is ``total_eq_price_times_quantity``, a functional
dependency ``zip -> city`` is ``zip_determines_city``. Aliases are computed when they are shown,
so fingerprints written by any earlier engine get them too, and wherever a constraint id is
accepted its alias is accepted as well.

An id that a person chose (anything but ``user_<n>`` and ``c_<hex>``) is its own alias.

**Ties.** Two constraints never get the same alias. Chosen ids are kept as they are. Among the
other constraints whose rule gives the same alias, the one whose stored id sorts first keeps
the plain alias and the next ones get ``_2``, ``_3``, ... in the order of their stored ids. An
alias is never equal to another constraint's stored id (such a candidate is skipped to the next
number). The order depends on the stored ids only, so the aliases of a fingerprint are the same
on every run, and confirming a suggestion (which keeps its id) does not change any alias.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from ectype.fingerprint import expressions as ex

__all__ = ["alias_for", "constraint_aliases", "resolve_constraint_id"]

#: the longest alias before the numeric tie suffix
MAX_ALIAS = 48

_GENERATED = re.compile(r"^(user_\d+|c_[0-9a-f]{12})$")
_OPS = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge", "+": "plus",
        "-": "minus", "*": "times", "/": "div", "%": "mod", "and": "and", "or": "or",
        "implies": "implies"}


def _slug(text: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^0-9a-z]+", "_", text.lower())).strip("_")


def _literal(lit: ex.Literal) -> str:
    if lit.kind in ("bool", "null"):
        return "null" if lit.value is None else str(lit.value).lower()
    if lit.kind in ("int", "float"):
        text = repr(lit.value)
        return ("minus_" + text[1:] if text.startswith("-") else text).replace(".", "_")
    return _slug(str(lit.value))


def _words(node: ex.Node) -> str:
    if isinstance(node, ex.Column):
        return _slug(node.name)
    if isinstance(node, ex.Literal):
        return _literal(node)
    if isinstance(node, ex.Unary):
        return f"{'minus' if node.op == '-' else 'not'}_{_words(node.operand)}"
    if isinstance(node, ex.Binary):
        # an identity stored with its tolerance: abs(a - b) <= tol reads as a == b
        if node.op == "<=" and isinstance(node.right, ex.Literal) \
                and isinstance(node.left, ex.Call) and node.left.name == "abs" \
                and len(node.left.args) == 1 and isinstance(node.left.args[0], ex.Binary) \
                and node.left.args[0].op == "-":
            inner = node.left.args[0]
            return f"{_words(inner.left)}_eq_{_words(inner.right)}"
        return f"{_words(node.left)}_{_OPS.get(node.op, _slug(node.op))}_{_words(node.right)}"
    if isinstance(node, ex.InList):
        return "_".join([_words(node.operand), "in", *(_literal(i) for i in node.items)])
    if isinstance(node, ex.Call):
        return "_".join([_slug(node.name), *(_words(a) for a in node.args)])
    return ""


def _get(c: Any, key: str) -> Any:
    return c.get(key) if isinstance(c, Mapping) else getattr(c, key, None)


def alias_for(constraint: Any) -> str:
    """The alias of one constraint before ties are broken (``""`` if nothing readable)."""
    cid = str(_get(constraint, "id") or "")
    if cid and not _GENERATED.match(cid):
        return cid
    expression = str(_get(constraint, "expression") or "").strip()
    text = ""
    if expression and expression != "true":
        try:
            text = _slug(_words(ex.parse(expression)))
        except Exception:  # noqa: BLE001 - an unparsable rule falls back to its text
            text = _slug(expression)
    if not text:                         # evidence-only suggestions: fd, unique
        evidence = _get(constraint, "evidence") or {}
        desc = str(_get(evidence, "description") or _get(constraint, "description") or "")
        desc = desc.replace("->", " determines ").replace(" is unique", " unique")
        text = _slug(desc)
    if len(text) > MAX_ALIAS:
        text = text[:MAX_ALIAS].rsplit("_", 1)[0] or text[:MAX_ALIAS]
    return text


def constraint_aliases(constraints: Iterable[Any]) -> dict[str, str]:
    """``{stored id: alias}`` for every constraint (confirmed and suggested together); no two
    aliases are equal (see the module docstring for how ties are broken)."""
    items = list(constraints)
    ids = [str(_get(c, "id")) for c in items]
    stored = set(ids)
    out: dict[str, str] = {}
    taken: set[str] = set()
    for cid in ids:                       # chosen ids are their own alias
        if not _GENERATED.match(cid):
            out[cid] = cid
            taken.add(cid)
    rest = sorted(((alias_for(c) or cid, cid) for c, cid in zip(items, ids)
                   if cid not in out), key=lambda t: (t[0], t[1]))
    for base, cid in rest:
        if cid in out:
            continue
        name, k = base, 1
        while name in taken or (name in stored and name != cid):
            k += 1
            name = f"{base}_{k}"
        out[cid] = name
        taken.add(name)
    return {cid: out[cid] for cid in ids}       # in the order given


def resolve_constraint_id(constraints: Iterable[Any], name: str) -> str | None:
    """The stored id named by ``name``, which is a stored id or an alias; ``None`` if neither."""
    items = list(constraints)
    ids = {str(_get(c, "id")) for c in items}
    if name in ids:
        return name
    for cid, alias in constraint_aliases(items).items():
        if alias == name:
            return cid
    return None
