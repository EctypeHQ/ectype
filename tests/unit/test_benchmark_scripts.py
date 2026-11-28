"""Every script under ``benchmarks/`` still matches the code it imports.

The benchmark scripts are not run by the test suite (they need LightGBM, public data or hours),
so a renamed function in the engine or in the comparison harness used to break one silently:
``benchmarks/identifier_shapes.py`` imported ``harness.metrics._column_detectability`` long
after the harness had replaced it. This test reads each script without running it and checks,
for every ``from X import a, b`` (at any depth, inside functions too) and every ``M.attr`` on a
module imported as ``import X as M``:

* ``X`` in ``ectype``: the module imports and has the name (or a submodule of that name);
* ``X`` a module of this repository (the harness under ``benchmarks/compete``, the fabricated
  tables under ``tests/integration``, a sibling script): its source defines the name at top
  level, read with ``ast`` (so the harness's own dependencies, LightGBM and the like, are not
  needed);
* anything else (third-party packages) is not checked.

Every script must also parse.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"
#: virtual environments (the harness has its own), caches and downloaded data are not scripts
_SKIP = {"__pycache__", "envs", "work", "site-packages"}
SCRIPTS = sorted(p for p in BENCH.rglob("*.py")
                 if not any(part.startswith(".") or part in _SKIP
                            for part in p.relative_to(BENCH).parts[:-1]))
#: where the scripts' own modules are found (each puts some of these on ``sys.path``)
SEARCH = (BENCH, BENCH / "compete", ROOT / "tests" / "integration", ROOT)


def _source_of(module: str, script: Path, level: int = 0) -> Path | None:
    rel = Path(*module.split(".")) if module else Path()
    bases = [script.parent] if level == 0 else [script.parents[level - 1]]
    if level == 0:
        bases += list(SEARCH)
    for base in bases:
        for cand in (base / rel.with_suffix(".py"), base / rel / "__init__.py"):
            if module and cand.is_file():
                return cand
    return None


def _top_level_names(path: Path) -> set[str]:
    """Names a module defines at top level (also inside top-level ``if`` and ``try``), and
    its submodules when it is a package."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()

    def visit(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    names.update(n.id for n in ast.walk(t) if isinstance(n, ast.Name))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
            elif isinstance(node, ast.Import | ast.ImportFrom):
                names.update((a.asname or a.name).split(".")[0] for a in node.names)
            elif isinstance(node, ast.If | ast.Try | ast.With):
                for part in ("body", "orelse", "finalbody"):
                    visit(getattr(node, part, []) or [])
                for h in getattr(node, "handlers", []):
                    visit(h.body)
    visit(tree.body)
    if path.name == "__init__.py":
        names.update(p.stem for p in path.parent.glob("*.py"))
        names.update(p.name for p in path.parent.iterdir() if (p / "__init__.py").is_file())
    return names


def _missing(module: str, names: list[str], script: Path, level: int) -> list[str]:
    if level == 0 and (module == "ectype" or module.startswith("ectype.")):
        mod = importlib.import_module(module)
        out = []
        for n in names:
            if hasattr(mod, n):
                continue
            try:
                importlib.import_module(f"{module}.{n}")
            except ImportError:
                out.append(f"{module}.{n}")
        return out
    src = _source_of(module, script, level)
    if src is None:
        return []                                   # a third-party package: not checked
    have = _top_level_names(src)
    return [f"{module}.{n}" for n in names if n != "*" and n not in have]


@pytest.mark.parametrize("script", SCRIPTS, ids=[str(p.relative_to(BENCH)) for p in SCRIPTS])
def test_benchmark_script_matches_what_it_imports(script: Path) -> None:
    tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
    problems: list[str] = []
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            problems += _missing(node.module or "", [a.name for a in node.names], script,
                                 node.level)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    aliases[a.asname] = a.name
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id in aliases):
            module = aliases[node.value.id]
            problems += _missing(module, [node.attr], script, 0)
    assert not sorted(set(problems)), f"{script.relative_to(ROOT)}: " + ", ".join(
        sorted(set(problems)))


def test_the_check_finds_a_name_the_harness_no_longer_has(tmp_path: Path) -> None:
    script = BENCH / "probe_for_test.py"            # resolved like a script in benchmarks/
    assert _missing("harness.metrics", ["_column_detectability"], script, 0) == [
        "harness.metrics._column_detectability"]
    assert _missing("harness.metrics", ["detection", "lgbm_frames"], script, 0) == []
    assert _missing("ectype.privacy.report", ["EXACT_MATCH_Z", "nope"], script, 0) == [
        "ectype.privacy.report.nope"]
    assert _missing("lightgbm", ["LGBMClassifier"], script, 0) == []
