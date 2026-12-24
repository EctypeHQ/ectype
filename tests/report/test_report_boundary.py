"""The boundary of the profile report (ADR-0016, section 1): one module knows the engine.

Every module of ``ectype.reporting`` is parsed with :mod:`ast`, imports inside functions and
under ``if TYPE_CHECKING:`` included. Only ``adapter.py`` may import the engine or a
third-party package, and what it imports is pinned here: widening its reach is a design
decision, made in review, not an accident.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

import ectype.reporting as pkg

PACKAGE = Path(pkg.__file__).parent
MODULES = sorted(PACKAGE.glob("*.py"))

#: engine modules the adapter imports today, as listed in ADR-0016 section 1. Widening this
#: list is a design decision: update ADR-0016 and this list together.
ADAPTER_ENGINE_IMPORTS = frozenset({
    "ectype._version",
    "ectype.fingerprint.core",
    "ectype.fingerprint.schema",
    "ectype.models.base",
    "ectype.plugins",
    "ectype.fingerprint.comparison",      # the comparison page (ADR-0016 section 7)
    "ectype.fingerprint.aliases",         # readable constraint aliases (ADR-0016 section 1)
    "ectype.fingerprint.levels",          # what a disclosure level protects (ADR-0029)
})
#: third-party packages the adapter imports today (same rule)
ADAPTER_THIRD_PARTY = frozenset({"numpy"})

#: engine modules any module of the package may import: constants, leaf modules
ANYWHERE = frozenset({"ectype._version", "ectype.errors"})
#: allowed in ``__init__.py`` only under ``if TYPE_CHECKING:`` (for the signature of report())
TYPE_CHECKING_ONLY = {"__init__.py": frozenset({"ectype.fingerprint.core"})}

WIDENING = ("widening the adapter's reach is a design decision: update ADR-0016 and the "
            "allow-list in tests/report/test_report_boundary.py together")


def _is_type_checking(test: ast.expr) -> bool:
    return ((isinstance(test, ast.Name) and test.id == "TYPE_CHECKING")
            or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"))


def imports(path: Path) -> list[tuple[str, bool, int]]:
    """``(module, under TYPE_CHECKING, line)`` for every import in ``path``.

    ``from ectype.reporting import view`` gives ``ectype.reporting``; relative imports are
    resolved against the package."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[tuple[str, bool, int]] = []

    def visit(node: ast.AST, guarded: bool) -> None:
        if isinstance(node, ast.If) and _is_type_checking(node.test):
            for child in node.body:
                visit(child, True)
            for child in node.orelse:
                visit(child, guarded)
            return
        if isinstance(node, ast.Import):
            out.extend((a.name, guarded, node.lineno) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg.__name__.split(".")
                base = base[: len(base) - (node.level - 1)]
                mod = ".".join([*base, *([node.module] if node.module else [])])
            else:
                mod = node.module or ""
            out.append((mod, guarded, node.lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, guarded)

    visit(tree, False)
    return out


def _top(mod: str) -> str:
    return mod.split(".")[0]


def _is_own(mod: str) -> bool:
    return mod == "ectype.reporting" or mod.startswith("ectype.reporting.")


def test_the_package_has_the_expected_modules():
    names = {p.name for p in MODULES}
    assert {"__init__.py", "adapter.py", "view.py", "render.py", "findings.py", "charts.py",
            "fmt.py", "style.py", "select.py", "drift.py"} <= names
    for p in MODULES:
        assert imports(p) or p.name in ("view.py",), p.name  # every module parses


@pytest.mark.parametrize("path", [p for p in MODULES if p.name != "adapter.py"],
                         ids=lambda p: p.name)
def test_only_the_adapter_imports_the_engine(path: Path):
    bad = []
    for mod, guarded, line in imports(path):
        if _top(mod) == "__future__" or _top(mod) in sys.stdlib_module_names:
            continue
        if _top(mod) != "ectype":
            bad.append(f"line {line}: third-party import {mod!r}")
            continue
        if _is_own(mod) and mod != "ectype.reporting.adapter" or mod in ANYWHERE:
            continue
        if mod == "ectype.reporting.adapter" and path.name == "__init__.py" and not guarded:
            continue          # report() goes through the adapter (inside the function)
        if guarded and mod in TYPE_CHECKING_ONLY.get(path.name, frozenset()):
            continue
        bad.append(f"line {line}: engine import {mod!r}"
                   + (" (under TYPE_CHECKING)" if guarded else ""))
    assert not bad, (f"{path.name} imports outside the report's boundary (ADR-0016: only "
                     f"adapter.py knows the engine): " + "; ".join(bad))


def test_only_the_package_entry_point_uses_the_adapter():
    users = sorted(p.name for p in MODULES if p.name not in ("adapter.py", "__init__.py")
                   and any(m == "ectype.reporting.adapter" for m, _, _ in imports(p)))
    assert users == [], f"modules other than __init__.py import the adapter: {users}"


def test_the_adapter_imports_only_what_is_pinned():
    mods = imports(PACKAGE / "adapter.py")
    engine = {m for m, _, _ in mods if _top(m) == "ectype" and not _is_own(m)}
    third = {_top(m) for m, _, _ in mods
             if _top(m) not in sys.stdlib_module_names and _top(m) not in ("ectype", "__future__")}
    assert engine <= ADAPTER_ENGINE_IMPORTS, (
        f"adapter.py imports {sorted(engine - ADAPTER_ENGINE_IMPORTS)}: {WIDENING}")
    assert third <= ADAPTER_THIRD_PARTY, (
        f"adapter.py imports third-party {sorted(third - ADAPTER_THIRD_PARTY)}: {WIDENING}")


@pytest.mark.parametrize("path", [p for p in MODULES if p.name != "adapter.py"],
                         ids=lambda p: p.name)
def test_no_module_but_the_adapter_reads_a_manifest_or_imports_dynamically(path: Path):
    text = path.read_text(encoding="utf-8")
    assert ".manifest" not in text, (
        f"{path.name} mentions '.manifest': only adapter.py reads the fingerprint (ADR-0016)")
    for needle in ("import_module(", "__import__("):
        assert needle not in text, f"{path.name} imports dynamically ({needle})"


def test_the_checker_sees_nested_and_guarded_imports(tmp_path):
    src = tmp_path / "probe.py"
    src.write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n    from ectype.fingerprint.core import Fingerprint\n"
        "else:\n    import json\n"
        "def f():\n    import numpy\n    from . import view\n"
        "class C:\n    def g(self):\n        from ectype.profiler import Profiler\n",
        encoding="utf-8")
    got = {(m, g) for m, g, _ in imports(src)}
    assert got == {("typing", False), ("ectype.fingerprint.core", True), ("json", False),
                   ("numpy", False), ("ectype.reporting", False), ("ectype.profiler", False)}
