"""Property tests: random ASTs round-trip through text and evaluate like a reference model.

The pure-Python reference evaluator mirrors Polars semantics:
* arithmetic or comparison with null gives null; ``and``/``or``/``not`` use Kleene logic;
* int ``/`` is true division; float division by zero gives +-inf or NaN;
* int ``%`` is floored and gives null on a zero divisor; float ``%`` is ``a - b*floor(a/b)``;
* NaN compares equal to NaN and greater than every other number;
* ``min``/``max`` skip nulls and NaNs (NaN only if nothing else is left); ``coalesce`` skips nulls.
"""

from __future__ import annotations

import math

import polars as pl
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ectype.fingerprint.expressions import (
    Binary,
    Call,
    Column,
    InList,
    Literal,
    Node,
    Unary,
    parse,
    to_polars,
    unparse,
)

FLOAT_COLS = ("a", "b")
INT_COLS = ("i",)
ARITH = ("+", "-", "*", "/", "%")
CMP = ("==", "!=", "<", "<=", ">", ">=")
LOGIC = ("and", "or", "implies")

# ------------------------------------------------------------------------------------------
# AST strategies
# ------------------------------------------------------------------------------------------

int_lit = st.integers(0, 9).map(lambda v: Literal(v, "int"))
float_lit = st.sampled_from([0.0, 0.5, 1.5, 2.0, 3.25, 0.001, 1e-05, 100.0]).map(
    lambda v: Literal(v, "float")
)
col = st.sampled_from(FLOAT_COLS + INT_COLS).map(Column)


def num_expr(depth: int) -> st.SearchStrategy[Node]:
    leaves = st.one_of(int_lit, float_lit, col, col)
    if depth == 0:
        return leaves
    sub = num_expr(depth - 1)
    return st.one_of(
        leaves,
        st.builds(lambda x: Unary("-", x), sub),
        st.builds(Binary, st.sampled_from(ARITH), sub, sub),
        st.builds(Binary, st.sampled_from(ARITH), sub, sub),
        st.builds(lambda x: Call("abs", (x,)), sub),
        st.builds(
            lambda name, args: Call(name, tuple(args)),
            st.sampled_from(["min", "max", "coalesce"]),
            st.lists(sub, min_size=2, max_size=3),
        ),
    )


list_item = st.one_of(
    st.integers(-3, 3).map(lambda v: Literal(v, "int")),
    st.sampled_from([-1.5, 0.0, 0.5, 2.0]).map(lambda v: Literal(v, "float")),
)


def bool_expr(depth: int) -> st.SearchStrategy[Node]:
    num = num_expr(max(depth - 1, 0))
    leaves = st.one_of(
        st.sampled_from([Literal(True, "bool"), Literal(False, "bool"), Literal(None, "null")]),
        st.builds(Binary, st.sampled_from(CMP), num, num),
        st.builds(Binary, st.sampled_from(CMP), num, num),
        st.builds(InList, num, st.lists(list_item, min_size=1, max_size=3).map(tuple)),
        st.builds(lambda f, x: Call(f, (x,)), st.sampled_from(["is_null", "is_not_null"]), num),
    )
    if depth == 0:
        return leaves
    sub = bool_expr(depth - 1)
    return st.one_of(
        leaves,
        st.builds(lambda x: Unary("not", x), sub),
        st.builds(Binary, st.sampled_from(LOGIC), sub, sub),
    )


any_expr = st.one_of(num_expr(4), bool_expr(3))

# ------------------------------------------------------------------------------------------
# Fully parenthesised renderer (independent of the module's ``unparse``)
# ------------------------------------------------------------------------------------------


def render(node: Node) -> str:
    if isinstance(node, Literal):
        if node.kind == "null":
            return "null"
        if node.kind == "bool":
            return "true" if node.value else "false"
        return repr(node.value)
    if isinstance(node, Column):
        return node.name
    if isinstance(node, Unary):
        return f"({node.op} {render(node.operand)})"
    if isinstance(node, Binary):
        return f"({render(node.left)} {node.op} {render(node.right)})"
    if isinstance(node, InList):
        return f"({render(node.operand)} in [{', '.join(render(i) for i in node.items)}])"
    if isinstance(node, Call):
        return f"{node.name}({', '.join(render(a) for a in node.args)})"
    raise TypeError(node)


# ------------------------------------------------------------------------------------------
# Reference evaluator
# ------------------------------------------------------------------------------------------


def static_type(node: Node) -> str:
    """'int', 'float' or 'bool' - the Polars result dtype family."""
    if isinstance(node, Literal):
        return {"int": "int", "float": "float", "bool": "bool", "null": "bool"}[node.kind]
    if isinstance(node, Column):
        return "int" if node.name in INT_COLS else "float"
    if isinstance(node, Unary):
        return "bool" if node.op == "not" else static_type(node.operand)
    if isinstance(node, Binary):
        if node.op in CMP or node.op in LOGIC:
            return "bool"
        if node.op == "/":
            return "float"
        types = {static_type(node.left), static_type(node.right)}
        return "float" if "float" in types else "int"
    if isinstance(node, InList):
        return "bool"
    if isinstance(node, Call):
        if node.name in ("is_null", "is_not_null"):
            return "bool"
        types = {static_type(a) for a in node.args}
        return "float" if "float" in types else "int"
    raise TypeError(node)


def _fdiv(x: float, y: float) -> float:
    if y == 0:
        if x == 0 or math.isnan(x):
            return math.nan
        return math.copysign(math.inf, x) * math.copysign(1.0, y)
    return x / y


def _fmod(x: float, y: float) -> float:
    q = _fdiv(x, y)
    if math.isnan(q):
        return math.nan
    if math.isinf(q):  # x / y overflowed (e.g. a subnormal y): x - y*inf, as Polars does
        return x - y * q
    r = x - y * math.floor(q)
    # floor(x / y) can land one off when x / y rounds across an integer (tiny divisors). Keep
    # the result on the divisor's side, as floor-modulo must, so it matches Polars to rounding.
    if (y > 0 and r < 0) or (y < 0 and r > 0):
        r += y
    if r == 0:                      # a zero remainder takes the divisor's sign
        r = math.copysign(0.0, y)
    return r


def _cmp_key(v: float) -> tuple[int, float]:
    return (1, 0.0) if isinstance(v, float) and math.isnan(v) else (0, v)


def _compare(op: str, x, y) -> bool:
    kx, ky = _cmp_key(x), _cmp_key(y)
    return {
        "==": kx == ky,
        "!=": kx != ky,
        "<": kx < ky,
        "<=": kx <= ky,
        ">": kx > ky,
        ">=": kx >= ky,
    }[op]


def _kleene_and(x, y):
    if x is False or y is False:
        return False
    if x is None or y is None:
        return None
    return True


def _kleene_or(x, y):
    if x is True or y is True:
        return True
    if x is None or y is None:
        return None
    return False


def _not(x):
    return None if x is None else not x


def ref_eval(node: Node, row: dict):
    if isinstance(node, Literal):
        return node.value
    if isinstance(node, Column):
        return row[node.name]
    if isinstance(node, Unary):
        v = ref_eval(node.operand, row)
        if node.op == "not":
            return _not(v)
        return None if v is None else -v
    if isinstance(node, Binary):
        op = node.op
        x, y = ref_eval(node.left, row), ref_eval(node.right, row)
        if op == "and":
            return _kleene_and(x, y)
        if op == "or":
            return _kleene_or(x, y)
        if op == "implies":
            return _kleene_or(_not(x), y)
        if x is None or y is None:
            return None
        if op in CMP:
            return _compare(op, float(x), float(y))
        is_float = static_type(node) == "float"
        if op == "/":
            return _fdiv(float(x), float(y))
        if is_float:
            x, y = float(x), float(y)
            if op == "+":
                return x + y
            if op == "-":
                return x - y
            if op == "*":
                return x * y
            return _fmod(x, y)
        if op == "%":
            return None if y == 0 else x % y
        return {"+": x + y, "-": x - y, "*": x * y}[op]
    if isinstance(node, InList):
        v = ref_eval(node.operand, row)
        if v is None:
            return None
        return any(not math.isnan(float(v)) and float(v) == float(i.value) for i in node.items)
    if isinstance(node, Call):
        vals = [ref_eval(a, row) for a in node.args]
        cast = float if static_type(node) == "float" else (lambda z: z)
        if node.name == "is_null":
            return vals[0] is None
        if node.name == "is_not_null":
            return vals[0] is not None
        if node.name == "abs":
            return None if vals[0] is None else abs(vals[0])
        if node.name == "coalesce":
            return next((cast(v) for v in vals if v is not None), None)
        present = [cast(v) for v in vals if v is not None]
        if not present:
            return None
        finite = [v for v in present if not (isinstance(v, float) and math.isnan(v))]
        if not finite:
            return math.nan
        return min(finite) if node.name == "min" else max(finite)
    raise TypeError(node)


def same(x, y) -> bool:
    if x is None or y is None:
        return x is None and y is None
    if isinstance(x, bool) or isinstance(y, bool):
        return x == y and isinstance(x, bool) and isinstance(y, bool)
    x, y = float(x), float(y)
    if math.isnan(x) or math.isnan(y):
        return math.isnan(x) and math.isnan(y)
    if math.isinf(x) or math.isinf(y):
        # The sign of a zero is not part of the expression semantics: Polars may simplify
        # ``0 + -a`` to ``-a`` (keeping -0.0 where IEEE addition gives +0.0), and a division by
        # that zero then yields the opposite infinity. Two infinities therefore compare equal.
        return math.isinf(x) and math.isinf(y)
    return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)


# ------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------

float_value = st.one_of(
    st.none(),
    st.sampled_from([0.0, -0.0, 1.0, -1.0, 0.5, 2.5, -3.75, 7.0, math.nan, math.inf]),
    st.floats(-10, 10, allow_nan=False, allow_infinity=False),
)
int_value = st.one_of(st.none(), st.integers(-5, 5))


@st.composite
def frames(draw) -> pl.DataFrame:
    n = draw(st.integers(1, 6))
    data = {
        "a": draw(st.lists(float_value, min_size=n, max_size=n)),
        "b": draw(st.lists(float_value, min_size=n, max_size=n)),
        "i": draw(st.lists(int_value, min_size=n, max_size=n)),
    }
    return pl.DataFrame(data, schema={"a": pl.Float64, "b": pl.Float64, "i": pl.Int64})


# ------------------------------------------------------------------------------------------
# Properties
# ------------------------------------------------------------------------------------------


@settings(max_examples=300, deadline=None)
@given(any_expr)
def test_render_parse_roundtrip(node):
    assert parse(render(node)) == node
    text = unparse(node)
    assert parse(text) == node
    assert unparse(parse(text)) == text


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(any_expr, frames())
def test_to_polars_matches_reference(node, df):
    parsed = parse(unparse(node))
    out = df.select(to_polars(parsed).alias("r")).to_series().to_list()
    if len(out) == 1 and df.height != 1:
        out = out * df.height
    expected = [ref_eval(node, row) for row in df.iter_rows(named=True)]
    assert len(out) == len(expected)
    for got, want in zip(out, expected):
        assert same(got, want), (unparse(node), df.to_dicts(), out, expected)
