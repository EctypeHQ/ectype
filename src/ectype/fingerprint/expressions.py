"""Constraint / derived-column expression language.

A small, safe expression grammar used by constraints and derived columns. Text is tokenized
and parsed by a hand-written recursive-descent parser into an immutable AST, type-checked
against the column schema and compiled to native Polars expressions. Nothing is ever passed
to ``eval``/``exec`` and no Python UDFs are produced.

Grammar (lowest to highest precedence)::

    expr        := implies
    implies     := or_expr ("implies" implies)?          # right-associative: (not a) or b
    or_expr     := and_expr ("or" and_expr)*
    and_expr    := not_expr ("and" not_expr)*
    not_expr    := "not" not_expr | comparison
    comparison  := additive (CMP additive | "in" "[" literal ("," literal)* "]")?
    additive    := term (("+" | "-") term)*
    term        := unary (("*" | "/" | "%") unary)*
    unary       := "-" unary | atom
    atom        := NUMBER | STRING | "true" | "false" | "null" | column
                 | FUNC "(" args ")" | "(" expr ")"
    column      := IDENT | "`" any text ("``" escapes a backquote) "`"

Comparisons do not chain (``a < b < c`` is an error). Integer literals must fit in int64.
Arithmetic on unsigned integer columns is done in Int64 (Float64 for ``/``), so ``a - b`` can
be negative instead of wrapping around. A categorical (string-labelled) value cannot be
compared with a number. An ISO string compared with a time-zone-aware datetime is read in
that column's time zone. Every error is an
:class:`~ectype.errors.ExpressionError` whose message names the position, and
which carries a ``position`` attribute (0-based character offset, or ``None``).

Calendar parts of a date or datetime (in the column's own time zone): ``year``, ``quarter``
(1-4), ``month``, ``day``, ``weekday`` (ISO: Monday is 1, Sunday is 7), ``week`` (ISO week
number, 1-53) and ``fiscal_year(d, m)``, the fiscal year that starts in month ``m`` (an
integer literal 1-12) named by the calendar year in which it ends: ``year(d) + 1`` from month
``m`` on, ``year(d)`` before, and ``year(d)`` itself for ``m = 1``.

Two functions hold a table of literals, so that a column that is a pure function of another
can be written down (``profiling.functional`` detects such columns, ADR-0011):

``lookup(x, k1, v1, ..., kn, vn)`` or ``lookup(x, k1, v1, ..., kn, vn, default)``
    ``vi`` where ``x == ki``; otherwise ``default``, or null without one. The keys are distinct
    literals of the kind of ``x`` (numbers, or strings for a string or categorical ``x``).
``step(x, v0, c1, v1, ..., cn, vn)``
    A step function of a numeric ``x``: ``v0`` below ``c1``, ``vi`` from ``ci`` (included) up
    to ``c(i+1)`` (excluded), ``vn`` from ``cn`` on. The cut points are numeric literals in
    strictly increasing order.

The values ``vi`` are literals of one kind (numbers, strings or booleans; ``null`` is allowed).
Both give null for a null ``x`` (``step`` also for NaN).
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ectype.errors import ExpressionError
from ectype.fingerprint.schema import ColumnSchema
from ectype.io.values import DATE_NUMBER_PATTERN, is_date_number_column
from ectype.types import LogicalType

__all__ = [
    "MAX_DEPTH",
    "MAX_LENGTH",
    "FUNCTIONS",
    "Node",
    "Literal",
    "Column",
    "Unary",
    "Binary",
    "InList",
    "Call",
    "parse",
    "referenced_columns",
    "check",
    "to_polars",
    "evaluate",
    "unparse",
]

MAX_LENGTH = 2000
MAX_DEPTH = 64
_INT64_MAX = 2**63 - 1
_INT64_MIN = -(2**63)

# ---------------------------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Node:
    """Base class of all AST nodes. ``pos`` is the source offset and is ignored by ``==``."""


@dataclass(frozen=True)
class Literal(Node):
    value: int | float | str | bool | None
    kind: str  # "int" | "float" | "str" | "bool" | "null" (keeps 1, 1.0 and true distinct)
    pos: int = field(default=0, compare=False, repr=False)


@dataclass(frozen=True)
class Column(Node):
    name: str
    pos: int = field(default=0, compare=False, repr=False)


@dataclass(frozen=True)
class Unary(Node):
    op: str  # "-" | "not"
    operand: Node
    pos: int = field(default=0, compare=False, repr=False)


@dataclass(frozen=True)
class Binary(Node):
    op: str  # + - * / % == != < <= > >= and or implies
    left: Node
    right: Node
    pos: int = field(default=0, compare=False, repr=False)


@dataclass(frozen=True)
class InList(Node):
    operand: Node
    items: tuple[Literal, ...]
    pos: int = field(default=0, compare=False, repr=False)


@dataclass(frozen=True)
class Call(Node):
    name: str
    args: tuple[Node, ...]
    pos: int = field(default=0, compare=False, repr=False)


# name -> (min arity, max arity or None for variadic)
FUNCTIONS: dict[str, tuple[int, int | None]] = {
    "abs": (1, 1),
    "round": (1, 2),
    "min": (2, None),
    "max": (2, None),
    "coalesce": (1, None),
    "is_null": (1, 1),
    "is_not_null": (1, 1),
    "floor": (1, 1),
    "ceil": (1, 1),
    "log": (1, 1),
    "exp": (1, 1),
    "sqrt": (1, 1),
    "year": (1, 1),
    "month": (1, 1),
    "day": (1, 1),
    "date_diff_days": (2, 2),
    "quarter": (1, 1),
    "weekday": (1, 1),
    "week": (1, 1),
    "fiscal_year": (2, 2),
    "lookup": (3, None),
    "step": (4, None),
}
#: functions whose arguments after the first are literals (a table)
_TABLE_FUNCTIONS = ("lookup", "step")

_KEYWORDS = {"and", "or", "not", "implies", "in", "true", "false", "null"}
_COMPARISONS = ("==", "!=", "<=", ">=", "<", ">")
_ARITH = ("+", "-", "*", "/", "%")

# precedence levels (higher binds tighter)
_PREC = {
    "implies": 1,
    "or": 2,
    "and": 3,
    "not": 4,
    "==": 5, "!=": 5, "<": 5, "<=": 5, ">": 5, ">=": 5, "in": 5,
    "+": 6, "-": 6,
    "*": 7, "/": 7, "%": 7,
    "neg": 8,
}
_ATOM_PREC = 9


def _error(msg: str, pos: int | None, text: str | None = None) -> ExpressionError:
    if pos is None:
        err = ExpressionError(msg)
    else:
        detail = f"{msg} (at position {pos})"
        if text is not None and len(text) <= 200:
            detail += f"\n  {text}\n  {' ' * pos}^"
        err = ExpressionError(detail)
    err.position = pos  # type: ignore[attr-defined]
    return err


# ---------------------------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Tok:
    kind: str  # NUM STR IDENT QIDENT KW OP EOF
    value: Any
    pos: int


_OPS2 = ("==", "!=", "<=", ">=")
_OPS1 = "+-*/%<>()[],"
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"', "0": "\0"}


def _tokenize(text: str) -> list[_Tok]:
    toks: list[_Tok] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        start = i
        if c.isdigit() or (c == "." and i + 1 < n and text[i + 1].isdigit()):
            while i < n and text[i].isdigit():
                i += 1
            is_float = False
            if i < n and text[i] == ".":
                is_float = True
                i += 1
                while i < n and text[i].isdigit():
                    i += 1
            if i < n and text[i] in "eE":
                j = i + 1
                if j < n and text[j] in "+-":
                    j += 1
                if j < n and text[j].isdigit():
                    is_float = True
                    i = j
                    while i < n and text[i].isdigit():
                        i += 1
                else:
                    raise _error("malformed exponent in number", i, text)
            if i < n and (text[i].isalpha() or text[i] == "_"):
                raise _error("invalid character after number", i, text)
            lexeme = text[start:i]
            value: int | float = float(lexeme) if is_float else int(lexeme)
            if isinstance(value, int) and value > _INT64_MAX:
                raise _error("integer literal is outside the int64 range "
                             "(write it as a float, e.g. 1e19)", start, text)
            toks.append(_Tok("NUM", value, start))
        elif c in "'\"":
            quote = c
            i += 1
            buf: list[str] = []
            while True:
                if i >= n:
                    raise _error("unterminated string literal", start, text)
                ch = text[i]
                if ch == "\\":
                    if i + 1 >= n:
                        raise _error("unterminated string literal", start, text)
                    esc = text[i + 1]
                    if esc not in _ESCAPES:
                        raise _error(f"unknown escape sequence '\\{esc}'", i, text)
                    buf.append(_ESCAPES[esc])
                    i += 2
                elif ch == quote:
                    i += 1
                    break
                else:
                    buf.append(ch)
                    i += 1
            toks.append(_Tok("STR", "".join(buf), start))
        elif c == "`":
            i += 1
            buf = []
            while True:
                if i >= n:
                    raise _error("unterminated backquoted column name", start, text)
                if text[i] == "`":
                    if i + 1 < n and text[i + 1] == "`":
                        buf.append("`")
                        i += 2
                        continue
                    i += 1
                    break
                buf.append(text[i])
                i += 1
            name = "".join(buf)
            if not name:
                raise _error("empty column name", start, text)
            toks.append(_Tok("QIDENT", name, start))
        elif c.isalpha() or c == "_":
            while i < n and (text[i].isalnum() or text[i] == "_"):
                i += 1
            word = text[start:i]
            toks.append(_Tok("KW" if word in _KEYWORDS else "IDENT", word, start))
        elif text.startswith(_OPS2, i):
            toks.append(_Tok("OP", text[i : i + 2], start))
            i += 2
        elif c in _OPS1:
            toks.append(_Tok("OP", c, start))
            i += 1
        elif c == "=":
            raise _error("unexpected '=' (use '==' for equality)", i, text)
        else:
            raise _error(f"unexpected character {c!r}", i, text)
    toks.append(_Tok("EOF", None, n))
    return toks


# ---------------------------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------------------------


def _depth(node: Node) -> int:
    return getattr(node, "_depth", 1)


def _mk(node: Node, *children: Node) -> Node:
    d = 1 + max((_depth(c) for c in children), default=0)
    if d > MAX_DEPTH:
        raise _error(f"expression nesting deeper than {MAX_DEPTH}", node.pos)  # type: ignore[attr-defined]
    object.__setattr__(node, "_depth", d)
    return node


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.toks = _tokenize(text)
        self.i = 0
        self.nesting = 0

    # -- helpers --------------------------------------------------------------------------
    def peek(self) -> _Tok:
        return self.toks[self.i]

    def advance(self) -> _Tok:
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def at_op(self, *ops: str) -> bool:
        t = self.peek()
        return t.kind == "OP" and t.value in ops

    def at_kw(self, kw: str) -> bool:
        t = self.peek()
        return t.kind == "KW" and t.value == kw

    def expect_op(self, op: str, context: str) -> _Tok:
        if not self.at_op(op):
            raise self.err(f"expected '{op}' {context}, found {self.describe(self.peek())}")
        return self.advance()

    def describe(self, tok: _Tok) -> str:
        if tok.kind == "EOF":
            return "end of expression"
        if tok.kind == "STR":
            return f"string {tok.value!r}"
        if tok.kind == "QIDENT":
            return f"`{tok.value}`"
        return f"'{tok.value}'"

    def err(self, msg: str, pos: int | None = None) -> ExpressionError:
        return _error(msg, self.peek().pos if pos is None else pos, self.text)

    def enter(self, pos: int) -> None:
        self.nesting += 1
        if self.nesting > MAX_DEPTH:
            raise _error(f"expression nesting deeper than {MAX_DEPTH}", pos, self.text)

    def leave(self) -> None:
        self.nesting -= 1

    # -- grammar --------------------------------------------------------------------------
    def parse(self) -> Node:
        if self.peek().kind == "EOF":
            raise self.err("empty expression")
        node = self.expr()
        if self.peek().kind != "EOF":
            raise self.err(f"unexpected {self.describe(self.peek())}")
        return node

    def expr(self) -> Node:
        return self.implies()

    def implies(self) -> Node:
        operands = [self.or_expr()]
        positions: list[int] = []
        while self.at_kw("implies"):
            positions.append(self.advance().pos)
            operands.append(self.or_expr())
        node = operands[-1]
        for left, pos in zip(reversed(operands[:-1]), reversed(positions)):
            node = _mk(Binary("implies", left, node, pos), left, node)
        return node

    def or_expr(self) -> Node:
        node = self.and_expr()
        while self.at_kw("or"):
            pos = self.advance().pos
            right = self.and_expr()
            node = _mk(Binary("or", node, right, pos), node, right)
        return node

    def and_expr(self) -> Node:
        node = self.not_expr()
        while self.at_kw("and"):
            pos = self.advance().pos
            right = self.not_expr()
            node = _mk(Binary("and", node, right, pos), node, right)
        return node

    def not_expr(self) -> Node:
        if self.at_kw("not"):
            pos = self.advance().pos
            self.enter(pos)
            operand = self.not_expr()
            self.leave()
            return _mk(Unary("not", operand, pos), operand)
        return self.comparison()

    def comparison(self) -> Node:
        left = self.additive()
        if self.at_op(*_COMPARISONS):
            tok = self.advance()
            right = self.additive()
            node = _mk(Binary(tok.value, left, right, tok.pos), left, right)
        elif self.at_kw("in"):
            tok = self.advance()
            node = self.in_list(left, tok.pos)
        else:
            return left
        if self.at_op(*_COMPARISONS) or self.at_kw("in"):
            raise self.err("comparisons cannot be chained; combine them with 'and'")
        return node

    def in_list(self, operand: Node, pos: int) -> Node:
        self.expect_op("[", "after 'in'")
        items: list[Literal] = []
        if self.at_op("]"):
            raise self.err("'in' list must not be empty")
        while True:
            items.append(self.list_literal())
            if self.at_op(","):
                self.advance()
                continue
            self.expect_op("]", "to close 'in' list")
            break
        return _mk(InList(operand, tuple(items), pos), operand)

    def list_literal(self) -> Literal:
        tok = self.peek()
        if self.at_op("-"):
            self.advance()
            num = self.peek()
            if num.kind != "NUM":
                raise self.err("'in' list items must be literals")
            self.advance()
            return Literal(-num.value, "int" if isinstance(num.value, int) else "float", tok.pos)
        lit = self.literal()
        if lit is None:
            raise self.err(f"'in' list items must be literals, found {self.describe(tok)}")
        return lit

    def literal(self) -> Literal | None:
        tok = self.peek()
        if tok.kind == "NUM":
            self.advance()
            return Literal(tok.value, "int" if isinstance(tok.value, int) else "float", tok.pos)
        if tok.kind == "STR":
            self.advance()
            return Literal(tok.value, "str", tok.pos)
        if tok.kind == "KW" and tok.value in ("true", "false"):
            self.advance()
            return Literal(tok.value == "true", "bool", tok.pos)
        if tok.kind == "KW" and tok.value == "null":
            self.advance()
            return Literal(None, "null", tok.pos)
        return None

    def additive(self) -> Node:
        node = self.term()
        while self.at_op("+", "-"):
            tok = self.advance()
            right = self.term()
            node = _mk(Binary(tok.value, node, right, tok.pos), node, right)
        return node

    def term(self) -> Node:
        node = self.unary()
        while self.at_op("*", "/", "%"):
            tok = self.advance()
            right = self.unary()
            node = _mk(Binary(tok.value, node, right, tok.pos), node, right)
        return node

    def unary(self) -> Node:
        if self.at_op("-"):
            pos = self.advance().pos
            self.enter(pos)
            operand = self.unary()
            self.leave()
            return _mk(Unary("-", operand, pos), operand)
        return self.atom()

    def atom(self) -> Node:
        tok = self.peek()
        lit = self.literal()
        if lit is not None:
            return lit
        if tok.kind == "QIDENT":
            self.advance()
            return Column(tok.value, tok.pos)
        if tok.kind == "IDENT":
            self.advance()
            if self.at_op("("):
                return self.call(tok)
            return Column(tok.value, tok.pos)
        if self.at_op("("):
            self.advance()
            self.enter(tok.pos)
            node = self.expr()
            self.leave()
            self.expect_op(")", "to close '('")
            return node
        if tok.kind == "EOF":
            raise self.err("unexpected end of expression")
        raise self.err(f"unexpected {self.describe(tok)}")

    def call(self, name_tok: _Tok) -> Node:
        name = name_tok.value
        if name not in FUNCTIONS:
            known = ", ".join(sorted(FUNCTIONS))
            raise _error(f"unknown function '{name}' (known: {known})", name_tok.pos, self.text)
        self.advance()  # "("
        self.enter(name_tok.pos)
        args: list[Node] = []
        if not self.at_op(")"):
            while True:
                args.append(self.expr())
                if self.at_op(","):
                    self.advance()
                    continue
                break
        self.expect_op(")", f"to close call to '{name}'")
        self.leave()
        lo, hi = FUNCTIONS[name]
        if len(args) < lo or (hi is not None and len(args) > hi):
            want = f"{lo}" if lo == hi else (f"at least {lo}" if hi is None else f"{lo} to {hi}")
            raise _error(
                f"function '{name}' takes {want} argument(s), got {len(args)}",
                name_tok.pos,
                self.text,
            )
        if name == "round" and len(args) == 2:
            nd = args[1]
            if not (isinstance(nd, Literal) and nd.kind == "int" and 0 <= nd.value <= 15):  # type: ignore[operator]
                raise _error(
                    "round(x, n): n must be an integer literal between 0 and 15",
                    getattr(nd, "pos", name_tok.pos),
                    self.text,
                )
        if name == "fiscal_year":
            m = args[1]
            if not (isinstance(m, Literal) and m.kind == "int" and 1 <= m.value <= 12):  # type: ignore[operator]
                raise _error(
                    "fiscal_year(d, m): m (the month the fiscal year starts in) must be an "
                    "integer literal between 1 and 12",
                    getattr(m, "pos", name_tok.pos),
                    self.text,
                )
        if name in _TABLE_FUNCTIONS:
            self.check_table(name, args, name_tok.pos)
        return _mk(Call(name, tuple(args), name_tok.pos), *args)

    def check_table(self, name: str, args: list[Node], pos: int) -> None:
        """The literal table of ``lookup`` / ``step``: literals only, distinct keys, increasing
        cut points, values of one kind."""
        for a in args[1:]:
            if not (isinstance(a, Literal) or _is_num_literal(a)):
                raise _error(f"{name}(): every argument after the first must be a literal",
                             getattr(a, "pos", pos), self.text)
        if name == "step":
            if len(args) % 2:
                raise _error("step(x, v0, c1, v1, ..., cn, vn) takes an even number of "
                             f"arguments, got {len(args)}", pos, self.text)
            values, cuts = args[1::2], args[2::2]
            if not all(_is_num_literal(c) for c in cuts):
                raise _error("step(): the cut points must be numeric literals", pos, self.text)
            nums = [_num_value(c) for c in cuts]
            if any(b <= a for a, b in zip(nums, nums[1:])):
                raise _error("step(): the cut points must be strictly increasing", pos,
                             self.text)
        else:
            pairs = args[1:] if len(args) % 2 else args[1:-1]
            keys, values = pairs[0::2], [*pairs[1::2], *([] if len(args) % 2 else [args[-1]])]
            kinds = {"num" if _is_num_literal(k) else _literal_kind(k)  # type: ignore[arg-type]
                     for k in keys}
            if not kinds <= {"num"} and not kinds <= {"str"}:
                raise _error("lookup(): the keys must be all numbers or all strings", pos,
                             self.text)
            seen = [_num_value(k) if _is_num_literal(k) else k.value  # type: ignore[attr-defined]
                    for k in keys]
            if len(set(seen)) != len(seen):
                raise _error("lookup(): the keys must be distinct", pos, self.text)
        vkinds = {"num" if _is_num_literal(v) else _literal_kind(v)  # type: ignore[arg-type]
                  for v in values} - {"null"}
        if len(vkinds) > 1:
            raise _error(f"{name}(): the values must be of one kind (numbers, strings or "
                         f"booleans), got {sorted(vkinds)}", pos, self.text)


def parse(text: str) -> Node:
    """Parse expression text into an immutable AST. Raises :class:`ExpressionError`."""
    if not isinstance(text, str):
        raise _error(f"expression must be a string, got {type(text).__name__}", None)
    if len(text) > MAX_LENGTH:
        raise _error(f"expression is {len(text)} characters long; the limit is {MAX_LENGTH}", MAX_LENGTH)
    return _Parser(text).parse()


def _as_node(text_or_node: str | Node) -> Node:
    if isinstance(text_or_node, Node):
        return text_or_node
    return parse(text_or_node)


def _children(node: Node) -> tuple[Node, ...]:
    if isinstance(node, Unary):
        return (node.operand,)
    if isinstance(node, Binary):
        return (node.left, node.right)
    if isinstance(node, InList):
        return (node.operand, *node.items)
    if isinstance(node, Call):
        return node.args
    return ()


def referenced_columns(text_or_node: str | Node) -> set[str]:
    """Return the set of column names an expression references."""
    out: set[str] = set()
    stack = [_as_node(text_or_node)]
    while stack:
        node = stack.pop()
        if isinstance(node, Column):
            out.add(node.name)
        stack.extend(_children(node))
    return out


# ---------------------------------------------------------------------------------------------
# Unparse (canonical text)
# ---------------------------------------------------------------------------------------------


def _prec(node: Node) -> int:
    if isinstance(node, Binary):
        return _PREC[node.op]
    if isinstance(node, InList):
        return _PREC["in"]
    if isinstance(node, Unary):
        return _PREC["not"] if node.op == "not" else _PREC["neg"]
    if isinstance(node, Literal) and node.kind in ("int", "float") and node.value < 0:  # type: ignore[operator]
        return _PREC["neg"]
    return _ATOM_PREC


def _literal_text(lit: Literal) -> str:
    if lit.kind == "null":
        return "null"
    if lit.kind == "bool":
        return "true" if lit.value else "false"
    if lit.kind == "str":
        s = str(lit.value)
        for raw, esc in (("\\", "\\\\"), ("'", "\\'"), ("\n", "\\n"), ("\t", "\\t"), ("\r", "\\r"), ("\0", "\\0")):
            s = s.replace(raw, esc)
        return f"'{s}'"
    if lit.kind == "float":
        v = float(lit.value)  # type: ignore[arg-type]
        if v != v or v in (float("inf"), float("-inf")):
            raise _error(f"float literal {v} cannot be written as expression text", lit.pos)
        return repr(v)
    return str(lit.value)


def _column_text(name: str) -> str:
    if (
        name
        and (name[0].isalpha() or name[0] == "_")
        and all(ch.isalnum() or ch == "_" for ch in name)
        and name.isascii()
        and name not in _KEYWORDS
    ):
        return name
    return "`" + name.replace("`", "``") + "`"


def unparse(text_or_node: str | Node) -> str:
    """Render an AST as canonical expression text with minimal parentheses.

    ``parse(unparse(node)) == node`` for every AST produced by :func:`parse`.
    """
    node = _as_node(text_or_node)

    def wrap(child: Node, need: bool) -> str:
        s = render(child)
        return f"({s})" if need else s

    def render(n: Node) -> str:
        if isinstance(n, Literal):
            return _literal_text(n)
        if isinstance(n, Column):
            return _column_text(n.name)
        if isinstance(n, Call):
            return f"{n.name}({', '.join(render(a) for a in n.args)})"
        if isinstance(n, InList):
            items = ", ".join(_literal_text(i) for i in n.items)
            return f"{wrap(n.operand, _prec(n.operand) <= _PREC['in'])} in [{items}]"
        if isinstance(n, Unary):
            p = _prec(n)
            if n.op == "not":
                return f"not {wrap(n.operand, _prec(n.operand) < p)}"
            return f"-{wrap(n.operand, _prec(n.operand) < p)}"
        if isinstance(n, Binary):
            p = _PREC[n.op]
            lp, rp = _prec(n.left), _prec(n.right)
            if n.op == "implies":
                left_paren, right_paren = lp <= p, rp < p
            elif p == _PREC["=="]:
                left_paren, right_paren = lp <= p, rp <= p
            else:
                left_paren, right_paren = lp < p, rp <= p
            return f"{wrap(n.left, left_paren)} {n.op} {wrap(n.right, right_paren)}"
        raise _error(f"unknown node type {type(n).__name__}", None)

    return render(node)


# ---------------------------------------------------------------------------------------------
# Type checking
# ---------------------------------------------------------------------------------------------

# value kinds: num bool str cat date datetime null any
_TEMPORAL = ("date", "datetime")


def _kind_from_schema(col: ColumnSchema) -> str:
    lt = col.logical_type
    if lt in (LogicalType.CONTINUOUS, LogicalType.DISCRETE):
        return "num"
    if lt == LogicalType.BOOLEAN:
        return "bool"
    if lt == LogicalType.CATEGORICAL:
        # integer/float coded categories are numbers in the data (compare as numbers)
        return "num" if col.physical_dtype.startswith(_NUMERIC_DTYPES) else "cat"
    if lt == LogicalType.DATETIME:
        return "date" if (col.is_date or col.datetime_unit == "d") else "datetime"
    return "str"


_NUMERIC_DTYPES = ("Int", "UInt", "Float", "Decimal")


@dataclass(frozen=True)
class _Meta:
    """Physical facts the value kinds do not carry."""

    unsigned: frozenset[str] = frozenset()        # unsigned integer columns
    tz: dict[str, str] = field(default_factory=dict)  # tz-aware datetime column -> zone
    #: Float32 columns: numeric literals compared with them are rounded to float32 first, so
    #: ``x <= 1.1`` holds for the stored value ``float32(1.1)`` (a float64 comparison does not)
    float32: frozenset[str] = frozenset()
    #: dates written as whole numbers ``YYYYMMDD`` (ADR-0022): read as dates
    date_numbers: frozenset[str] = frozenset()


def _meta_from_columns(columns: dict[str, ColumnSchema]) -> _Meta:
    return _Meta(
        unsigned=frozenset(n for n, c in columns.items()
                           if c.physical_dtype.startswith("UInt")
                           and _kind_from_schema(c) == "num"),
        tz={n: c.timezone for n, c in columns.items()
            if c.timezone and _kind_from_schema(c) == "datetime"},
        float32=frozenset(n for n, c in columns.items()
                          if c.physical_dtype == "Float32" and _kind_from_schema(c) == "num"),
        date_numbers=frozenset(n for n, c in columns.items() if is_date_number_column(c)))


def _meta_from_frame(schema: dict[str, pl.DataType]) -> _Meta:
    return _Meta(
        unsigned=frozenset(n for n, dt in schema.items() if dt.is_unsigned_integer()),
        tz={n: dt.time_zone for n, dt in schema.items()
            if isinstance(dt, pl.Datetime) and dt.time_zone},
        float32=frozenset(n for n, dt in schema.items() if dt == pl.Float32))


def _kind_from_dtype(dtype: pl.DataType) -> str:
    if dtype.is_numeric():
        return "num"
    if dtype == pl.Boolean:
        return "bool"
    if dtype == pl.String:
        return "str"
    if isinstance(dtype, pl.Categorical | pl.Enum):
        return "cat"
    if dtype == pl.Date:
        return "date"
    if isinstance(dtype, pl.Datetime):
        return "datetime"
    if dtype == pl.Null:
        return "null"
    return "any"


def _literal_kind(lit: Literal) -> str:
    return {"int": "num", "float": "num", "str": "str", "bool": "bool", "null": "null"}[lit.kind]


_KIND_LABELS = {"cat": "categorical", "str": "string", "num": "numeric", "bool": "boolean"}


def _describe(node: Node, kind: str) -> str:
    label = _KIND_LABELS.get(kind, kind)
    if isinstance(node, Column):
        return f"{label} column '{node.name}'"
    return f"{label} value"


def _parse_temporal(lit: Literal, kind: str) -> _dt.date | _dt.datetime:
    s = str(lit.value)
    try:
        if kind == "date":
            if len(s) == 10:
                return _dt.date.fromisoformat(s)
            return _dt.datetime.fromisoformat(s)
        return _dt.datetime.fromisoformat(s)
    except ValueError:
        raise _error(
            f"string {s!r} is not an ISO date/datetime and cannot be compared with a {kind} value",
            lit.pos,
        ) from None


class _Checker:
    """Infers value kinds bottom-up and records how temporal string literals are coerced."""

    def __init__(self, kinds: dict[str, str] | None, text: str | None,
                 meta: _Meta | None = None) -> None:
        self.kinds = kinds
        self.text = text
        self.meta = meta or _Meta()
        # id(Literal) -> converted python value (ISO strings compared with temporal values)
        self.coerce: dict[int, Any] = {}
        # id(Literal) -> time zone of the tz-aware datetime value it is compared with
        self.coerce_tz: dict[int, str] = {}

    def tz_of(self, node: Node) -> str | None:
        if isinstance(node, Column):
            return self.meta.tz.get(node.name)
        if isinstance(node, Call) and node.name in ("min", "max", "coalesce"):
            for a in node.args:
                tz = self.tz_of(a)
                if tz:
                    return tz
        return None

    def err(self, msg: str, node: Node) -> ExpressionError:
        return _error(msg, getattr(node, "pos", None), self.text)

    def kind(self, node: Node) -> str:
        if isinstance(node, Literal):
            return _literal_kind(node)
        if isinstance(node, Column):
            if self.kinds is None:
                return "any"
            if node.name not in self.kinds:
                known = ", ".join(sorted(self.kinds)[:20])
                raise self.err(f"unknown column '{node.name}' (known: {known})", node)
            return self.kinds[node.name]
        if isinstance(node, Unary):
            k = self.kind(node.operand)
            if node.op == "not":
                self.require(node.operand, k, ("bool",), "'not'")
                return "bool"
            self.require_numeric(node.operand, k, "unary '-'")
            return "num"
        if isinstance(node, Binary):
            return self.binary(node)
        if isinstance(node, InList):
            return self.in_list(node)
        if isinstance(node, Call):
            return self.call(node)
        raise self.err(f"unknown node type {type(node).__name__}", node)

    def require(self, node: Node, k: str, allowed: tuple[str, ...], what: str) -> None:
        if k not in (*allowed, "null", "any"):
            want = " or ".join(allowed)
            raise self.err(f"{what} expects {want}, got {_describe(node, k)}", node)

    def require_numeric(self, node: Node, k: str, what: str) -> None:
        if k in ("str", "cat"):
            raise self.err(f"arithmetic on {_describe(node, k)} is not allowed ({what})", node)
        self.require(node, k, ("num",), what)

    def binary(self, node: Binary) -> str:
        lk, rk = self.kind(node.left), self.kind(node.right)
        op = node.op
        if op in _ARITH:
            self.require_numeric(node.left, lk, f"'{op}'")
            self.require_numeric(node.right, rk, f"'{op}'")
            return "num"
        if op in ("and", "or", "implies"):
            self.require(node.left, lk, ("bool",), f"'{op}'")
            self.require(node.right, rk, ("bool",), f"'{op}'")
            return "bool"
        # comparison
        for side, k in ((node.left, lk), (node.right, rk)):
            if k == "null" and isinstance(side, Literal):
                raise self.err(
                    f"comparison '{op}' with null is always null; use is_null()/is_not_null()",
                    side,
                )
        self.compatible(node.left, lk, node.right, rk, op)
        if op not in ("==", "!="):
            for side, k in ((node.left, lk), (node.right, rk)):
                if k == "bool":
                    raise self.err(f"ordering comparison '{op}' on {_describe(side, k)}", side)
        return "bool"

    def compatible(self, a: Node, ak: str, b: Node, bk: str, op: str) -> None:
        if "any" in (ak, bk) or "null" in (ak, bk) or ak == bk:
            return
        pair = {ak, bk}
        if pair <= {"str", "cat"}:
            return
        if pair <= {"date", "datetime"}:
            return
        for lit, lk, other, other_k in ((a, ak, b, bk), (b, bk, a, ak)):
            if lk == "str" and other_k in _TEMPORAL and isinstance(lit, Literal):
                self.coerce[id(lit)] = _parse_temporal(lit, other_k)
                tz = self.tz_of(other) if other_k == "datetime" else None
                if tz and isinstance(self.coerce[id(lit)], _dt.datetime):
                    self.coerce_tz[id(lit)] = tz
                return
        raise self.err(
            f"cannot compare {_describe(a, ak)} with {_describe(b, bk)} using '{op}'", b
        )

    def in_list(self, node: InList) -> str:
        k = self.kind(node.operand)
        for item in node.items:
            if item.kind == "null":
                raise self.err("null is not allowed in an 'in' list; use is_null()", item)
            self.compatible(node.operand, k, item, _literal_kind(item), "in")
        return "bool"

    def call(self, node: Call) -> str:
        name = node.name
        kinds = [self.kind(a) for a in node.args]
        what = f"{name}()"
        if name in ("is_null", "is_not_null"):
            return "bool"
        if name in ("abs", "floor", "ceil", "log", "exp", "sqrt", "round"):
            self.require_numeric(node.args[0], kinds[0], what)
            return "num"
        if name in ("year", "month", "day", "quarter", "weekday", "week", "fiscal_year"):
            self.require(node.args[0], kinds[0], _TEMPORAL, what)
            return "num"
        if name in _TABLE_FUNCTIONS:
            if name == "step":
                self.require_numeric(node.args[0], kinds[0], what)
                values = node.args[1::2]
            else:
                pairs = node.args[1:] if len(node.args) % 2 else node.args[1:-1]
                key_kind = "num" if _is_num_literal(pairs[0]) else "str"
                allowed = ("num",) if key_kind == "num" else ("str", "cat")
                if kinds[0] not in (*allowed, "null", "any"):
                    raise self.err(f"lookup(): the keys are {_KIND_LABELS[key_kind]} literals "
                                   f"but the first argument is a {_describe(node.args[0], kinds[0])}",
                                   node.args[0])
                values = (*pairs[1::2], *(() if len(node.args) % 2 else (node.args[-1],)))
            vkinds = {"num" if _is_num_literal(v) else _literal_kind(v)  # type: ignore[arg-type]
                      for v in values} - {"null"}
            return vkinds.pop() if vkinds else "null"
        if name == "date_diff_days":
            for a, k in zip(node.args, kinds):
                self.require(a, k, _TEMPORAL, what)
            return "num"
        # min / max / coalesce: arguments must share a kind
        concrete = [k for k in kinds if k not in ("null", "any")]
        if name in ("min", "max"):
            for a, k in zip(node.args, kinds):
                if k in ("str", "cat", "bool"):
                    raise self.err(f"{what} expects numeric or temporal values, got {_describe(a, k)}", a)
        for a, k in zip(node.args, kinds):
            if concrete and not self._same_family(k, concrete[0]):
                raise self.err(
                    f"{what} arguments must have the same type; got {_describe(a, k)} "
                    f"alongside {concrete[0]}",
                    a,
                )
        if not concrete:
            return "any" if "any" in kinds else "null"
        return concrete[0]

    @staticmethod
    def _same_family(k: str, ref: str) -> bool:
        if k in ("null", "any") or k == ref or {k, ref} == {"cat", "str"}:
            return True
        fam = {"num": "num", "cat": "cat", "str": "str", "bool": "bool", "date": "t", "datetime": "t"}
        return fam.get(k) == fam.get(ref)


def _kinds_from_columns(columns: dict[str, ColumnSchema]) -> dict[str, str]:
    return {name: _kind_from_schema(col) for name, col in columns.items()}


def check(text: str, columns: dict[str, ColumnSchema]) -> Node:
    """Parse and type-check ``text`` against ``columns``; returns the AST.

    Flags unknown columns and functions, wrong arity, arithmetic on string/categorical values,
    non-boolean operands of logical operators, incompatible comparisons (including categorical
    vs numeric) and comparisons with a ``null`` literal.
    """
    node = _as_node(text)
    _Checker(_kinds_from_columns(columns), text if isinstance(text, str) else None,
             _meta_from_columns(columns)).kind(node)
    return node


# ---------------------------------------------------------------------------------------------
# Compilation to Polars
# ---------------------------------------------------------------------------------------------

_US_PER_DAY = 86_400_000_000


def _date_number_expr(name: str) -> pl.Expr:
    """A date column written as whole numbers ``YYYYMMDD`` (ADR-0022), read as a date. The
    frame holds the numbers on output and the dates while profiling; both are read."""
    text = pl.col(name).cast(pl.String)
    return pl.coalesce(text.str.to_date(DATE_NUMBER_PATTERN, strict=False),
                       text.str.to_date("%Y-%m-%d", strict=False))


class _Compiler:
    def __init__(self, checker: _Checker) -> None:
        self.checker = checker

    def kind(self, node: Node) -> str:
        return self.checker.kind(node)

    def compile(self, node: Node) -> pl.Expr:
        if isinstance(node, Literal):
            return self.literal(node)
        if isinstance(node, Column):
            if node.name in self.checker.meta.date_numbers:
                return _date_number_expr(node.name)
            return pl.col(node.name)
        if isinstance(node, Unary):
            inner = self.compile(node.operand)
            if node.op == "not":
                return ~(inner.cast(pl.Boolean) if _is_null_lit(node.operand) else inner)
            if self.unsigned(node.operand):
                inner = inner.cast(pl.Int64)
            return -inner
        if isinstance(node, Binary):
            return self.binary(node)
        if isinstance(node, InList):
            operand = self.compile(node.operand)
            values = [self.checker.coerce.get(id(i), i.value) for i in node.items]
            if all(i.kind in ("int", "float") for i in node.items):
                # Polars' is_in is dtype-strict; compare numerics on a common Float64 footing
                # (items rounded to float32 first for a Float32 column, see ``float32_column``)
                nums = [float(v) for v in values if v is not None]
                if self.float32_column(node.operand):
                    nums = [float(np.float32(v)) for v in nums]
                return operand.cast(pl.Float64).is_in(nums)
            if any(id(i) in self.checker.coerce_tz for i in node.items):
                # tz-aware items: materialise them with the column's zone attached
                tz_items = pl.concat([pl.select(self.literal(i)).to_series()
                                      for i in node.items])
                return operand.is_in(tz_items)
            return operand.is_in(values)
        if isinstance(node, Call):
            return self.call(node)
        raise _error(f"unknown node type {type(node).__name__}", None)

    def float32_column(self, node: Node) -> bool:
        """True when ``node`` is a Float32 column."""
        return isinstance(node, Column) and node.name in self.checker.meta.float32

    def _float32_pair(self, node: Binary, left: pl.Expr, right: pl.Expr
                      ) -> tuple[pl.Expr, pl.Expr]:
        """Compare a Float32 column with a numeric literal in float32: the literal is rounded
        to the column's precision (``x <= 1.1`` must hold for a stored ``float32(1.1)``)."""
        if self.float32_column(node.left) and _is_num_literal(node.right):
            right = right.cast(pl.Float32)
        elif self.float32_column(node.right) and _is_num_literal(node.left):
            left = left.cast(pl.Float32)
        return left, right

    def unsigned(self, node: Node) -> bool:
        """True when ``node`` evaluates to an unsigned integer dtype."""
        if isinstance(node, Column):
            return node.name in self.checker.meta.unsigned
        if isinstance(node, Call) and node.name in ("abs", "min", "max", "coalesce"):
            args = [a for a in node.args if not _is_null_lit(a)]
            return bool(args) and all(self.unsigned(a) for a in args)
        return False

    def literal(self, lit: Literal) -> pl.Expr:
        if id(lit) in self.checker.coerce:
            value = self.checker.coerce[id(lit)]
            tz = self.checker.coerce_tz.get(id(lit))
            if tz is None:
                return pl.lit(value)
            if value.tzinfo is None:   # naive ISO text: read it in the column's time zone
                return pl.lit(value).dt.replace_time_zone(tz, ambiguous="earliest")
            return pl.lit(value).dt.convert_time_zone(tz)
        if lit.kind == "int":
            if not _INT64_MIN <= int(lit.value) <= _INT64_MAX:  # type: ignore[arg-type]
                raise _error("integer literal is outside the int64 range", lit.pos)
            return pl.lit(lit.value, dtype=pl.Int64)
        if lit.kind == "float":
            return pl.lit(lit.value, dtype=pl.Float64)
        if lit.kind == "str":
            return pl.lit(lit.value, dtype=pl.String)
        if lit.kind == "bool":
            return pl.lit(lit.value, dtype=pl.Boolean)
        return pl.lit(None)

    def binary(self, node: Binary) -> pl.Expr:
        op = node.op
        left, right = self.compile(node.left), self.compile(node.right)
        if op in _ARITH:
            # unsigned arithmetic would wrap around (UInt8 3 - 5 == 254)
            wide = pl.Float64 if op == "/" else pl.Int64
            if self.unsigned(node.left):
                left = left.cast(wide)
            if self.unsigned(node.right):
                right = right.cast(wide)
        if op in ("and", "or", "implies"):
            # make untyped nulls boolean so Kleene logic applies
            if _is_null_lit(node.left):
                left = left.cast(pl.Boolean)
            if _is_null_lit(node.right):
                right = right.cast(pl.Boolean)
        if op in _COMPARE:
            left, right = self._float32_pair(node, left, right)
        if op == "+":
            return left + right
        if op == "-":
            return left - right
        if op == "*":
            return left * right
        if op == "/":
            return left / right
        if op == "%":
            # Floor-modulo. With a tiny float divisor, x / y can round across an integer and
            # Polars then returns a remainder on the wrong side of zero (3 % 1e-05 gives
            # -4.4e-16). Move such a result back to the divisor's side, as floor-modulo requires.
            # A zero remainder takes the divisor's sign (-0.0 % 1 is +0.0), as in Python.
            rem = left % right
            wrong_side = ((right > 0) & (rem < 0)) | ((right < 0) & (rem > 0))
            return (pl.when(wrong_side).then(rem + right)
                    .when(rem == 0).then(right.sign() * 0)
                    .otherwise(rem))
        if op == "==":
            return left == right
        if op == "!=":
            return left != right
        if op == "<":
            return left < right
        if op == "<=":
            return left <= right
        if op == ">":
            return left > right
        if op == ">=":
            return left >= right
        if op == "and":
            return left & right
        if op == "or":
            return left | right
        if op == "implies":
            return (~left) | right
        raise _error(f"unknown operator '{op}'", node.pos)

    def call(self, node: Call) -> pl.Expr:
        name = node.name
        args = [self.compile(a) for a in node.args]
        if name == "abs":
            return args[0].abs()
        if name == "round":
            nd = node.args[1].value if len(node.args) == 2 else 0  # type: ignore[attr-defined]
            return args[0].cast(pl.Float64).round(int(nd))
        if name == "floor":
            return args[0].cast(pl.Float64).floor()
        if name == "ceil":
            return args[0].cast(pl.Float64).ceil()
        if name == "log":
            return args[0].cast(pl.Float64).log()
        if name == "exp":
            return args[0].cast(pl.Float64).exp()
        if name == "sqrt":
            return args[0].cast(pl.Float64).sqrt()
        if name == "min":
            return pl.min_horizontal(*args)
        if name == "max":
            return pl.max_horizontal(*args)
        if name == "coalesce":
            return pl.coalesce(*args)
        if name == "is_null":
            return args[0].is_null()
        if name == "is_not_null":
            return args[0].is_not_null()
        if name == "year":
            return args[0].dt.year().cast(pl.Int64)
        if name == "month":
            return args[0].dt.month().cast(pl.Int64)
        if name == "day":
            return args[0].dt.day().cast(pl.Int64)
        if name == "quarter":
            return args[0].dt.quarter().cast(pl.Int64)
        if name == "weekday":
            return args[0].dt.weekday().cast(pl.Int64)
        if name == "week":
            return args[0].dt.week().cast(pl.Int64)
        if name == "fiscal_year":
            start = int(node.args[1].value)  # type: ignore[attr-defined]
            year = args[0].dt.year().cast(pl.Int64)
            if start == 1:
                return year
            return year + (args[0].dt.month() >= start).cast(pl.Int64)
        if name == "lookup":
            x = args[0]
            if self.kind(node.args[0]) == "cat":
                x = x.cast(pl.String)
            has_default = len(args) % 2 == 0
            pairs = args[1:-1] if has_default else args[1:]
            default = args[-1] if has_default else pl.lit(None)
            chain: Any = pl.when(x == pairs[0]).then(pairs[1])
            for key, value in zip(pairs[2::2], pairs[3::2]):
                chain = chain.when(x == key).then(value)
            return pl.when(x.is_null()).then(None).otherwise(chain.otherwise(default))
        if name == "step":
            x = args[0].cast(pl.Float64)
            values, cuts = args[1::2], args[2::2]
            chain = pl.when(x < cuts[0]).then(values[0])
            for cut, value in zip(cuts[1:], values[1:]):
                chain = chain.when(x < cut).then(value)
            return pl.when(x.is_null() | x.is_nan()).then(None).otherwise(
                chain.otherwise(values[-1]))
        if name == "date_diff_days":
            a, b = args
            ka, kb = self.kind(node.args[0]), self.kind(node.args[1])
            if {ka, kb} == {"date", "datetime"}:
                a = a.cast(pl.Datetime("us")) if ka == "date" else a
                b = b.cast(pl.Datetime("us")) if kb == "date" else b
            return (a - b).dt.total_microseconds() / _US_PER_DAY
        raise _error(f"unknown function '{name}'", node.pos)


def _is_null_lit(node: Node) -> bool:
    return isinstance(node, Literal) and node.kind == "null"


_COMPARE = frozenset({"==", "!=", "<", "<=", ">", ">="})


def _is_num_literal(node: Node) -> bool:
    """A numeric literal, possibly negated (``-1.5``)."""
    if isinstance(node, Unary) and node.op == "-":
        return _is_num_literal(node.operand)
    return isinstance(node, Literal) and node.kind in ("int", "float")


def _num_value(node: Node) -> float:
    """The value of a numeric literal (see :func:`_is_num_literal`)."""
    if isinstance(node, Unary):
        return -_num_value(node.operand)
    return float(node.value)  # type: ignore[attr-defined]


def _compile(node: Node, kinds: dict[str, str] | None, text: str | None,
             meta: _Meta | None = None) -> pl.Expr:
    checker = _Checker(kinds, text, meta)
    checker.kind(node)  # type-check and collect temporal literal coercions
    return _Compiler(checker).compile(node)


def to_polars(node_or_text: str | Node, columns: dict[str, ColumnSchema] | None = None) -> pl.Expr:
    """Compile an expression to a native Polars expression.

    With ``columns`` the expression is fully type-checked first (and ISO date strings compared
    with temporal columns become date literals); without, only operand kinds that are evident
    from literals are checked.
    """
    node = _as_node(node_or_text)
    kinds = _kinds_from_columns(columns) if columns is not None else None
    meta = _meta_from_columns(columns) if columns is not None else None
    text = node_or_text if isinstance(node_or_text, str) else None
    return _compile(node, kinds, text, meta)


def evaluate(text: str | Node, df: pl.DataFrame) -> pl.Series:
    """Evaluate an expression against ``df`` and return the result as a Series named ``result``.

    Column kinds are taken from the frame's dtypes, so the expression is type-checked against
    ``df`` (unknown columns raise :class:`ExpressionError`). Scalar results are broadcast to
    the frame height.
    """
    node = _as_node(text)
    kinds = {name: _kind_from_dtype(dtype) for name, dtype in df.schema.items()}
    expr = _compile(node, kinds, text if isinstance(text, str) else None,
                    _meta_from_frame(dict(df.schema)))
    try:
        out = df.select(expr.alias("result")).to_series()
    except pl.exceptions.PolarsError as exc:
        raise _error(f"evaluation failed: {exc}", None) from exc
    if out.len() == 1 and df.height != 1:
        out = out.new_from_index(0, df.height)
    return out
