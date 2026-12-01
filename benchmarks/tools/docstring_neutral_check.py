"""Proof that an edit of Python files changed comments and docstrings only.

Usage: python benchmarks/tools/docstring_neutral_check.py <base commit> [<path> ...]

For each `.py` file changed between <base commit> and the working tree (or the paths given),
both versions are parsed with `ast`, every docstring (the first statement of a module, class
or function when it is a string constant) is removed, and `ast.dump` of the two trees is
compared. Comments are not in the tree, so a file whose dumps are equal differs from its base
in comments, docstrings or layout only. Prints one line per file and a summary; exit 1 if any
file differs or does not parse. Needs `git` on PATH; reads files only.
"""

from __future__ import annotations

import ast
import subprocess
import sys


def _strip(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
    return tree


def _dump(src: str) -> str:
    return ast.dump(_strip(ast.parse(src)), include_attributes=False)


def main() -> int:
    base = sys.argv[1]
    paths = sys.argv[2:] or subprocess.run(
        ["git", "diff", "--name-only", base, "--", "*.py"],
        capture_output=True, text=True, check=True).stdout.split()
    same = bad = 0
    for p in paths:
        shown = subprocess.run(["git", "show", f"{base}:{p}"], capture_output=True, text=True,
                               encoding="utf-8")
        if shown.returncode != 0:
            print(f"new file  {p} (not in {base}; not compared)")
            continue
        old = shown.stdout
        with open(p, encoding="utf-8") as f:
            new = f.read()
        try:
            ok = _dump(old) == _dump(new)
        except SyntaxError as exc:
            ok = False
            print(f"SYNTAX {p}: {exc}")
        print(f"{'identical' if ok else 'DIFFERS  '} {p}")
        same += ok
        bad += not ok
    print(f"files compared: {same + bad}; identical without docstrings: {same}; differing: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
