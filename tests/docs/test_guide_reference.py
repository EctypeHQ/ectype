"""Reference tables of the guide stay in step with the code they describe.

* Guide page 04's "Profiler options" table lists every parameter of ``Profiler`` (and no other),
  with its default as the code has it.
* Every usage block of guide page 14 (``ectype profile`` and the other commands) is the real
  ``--help`` output. The comparison leaves out what ``argparse`` lays out differently from one
  Python version to the next: the width of the first column (and with it where lines wrap),
  and ``-o OUTPUT, --output OUTPUT`` against ``-o, --output OUTPUT``.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import io
import re
from pathlib import Path

import pytest

from ectype.cli import main
from ectype.profiler import Profiler

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "guide"
#: the terminal width the CLI reference's help blocks are written at
HELP_COLUMNS = 99


def _options_table() -> dict[str, str]:
    """``{option: default cell}`` of the table under "## Profiler options"."""
    text = (GUIDE / "04-profiling.md").read_text(encoding="utf-8")
    section = text.split("## Profiler options", 1)[1].split("\n## ", 1)[0]
    rows = {}
    for line in section.splitlines():
        m = re.match(r"^\| `(\w+)` \| (.*?) \|", line)
        if m:
            rows[m.group(1)] = m.group(2)
    return rows


def test_profiler_options_table_lists_every_parameter():
    params = {n: p for n, p in inspect.signature(Profiler).parameters.items()}
    rows = _options_table()
    assert sorted(set(params) - set(rows)) == [], "missing from the table"
    assert sorted(set(rows) - set(params)) == [], "in the table, not a parameter"


def test_profiler_options_table_states_each_default():
    rows = _options_table()
    wrong = []
    for name, p in inspect.signature(Profiler).parameters.items():
        cell = rows[name]
        m = re.match(r"`([^`]*)`", cell)
        if m is None:
            wrong.append((name, cell))
            continue
        try:
            shown = ast.literal_eval(m.group(1))
        except (ValueError, SyntaxError):
            wrong.append((name, cell))
            continue
        if shown != p.default:
            wrong.append((name, cell, p.default))
    assert not wrong


def _help(words: list[str], monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("COLUMNS", str(HELP_COLUMNS))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            code = main([*words, "--help"])
        except SystemExit as exc:            # pragma: no cover - main returns the code
            code = exc.code
    assert code in (0, None)
    return buf.getvalue()


def _doc_blocks() -> list[tuple[list[str], str]]:
    """Every ``usage: ectype ...`` block of the CLI reference, with its command words."""
    text = (GUIDE / "14-cli-reference.md").read_text(encoding="utf-8")
    out = []
    for m in re.finditer(r"```text\n(usage: ectype .*?)```", text, re.S):
        block = m.group(1)
        words = []
        for w in block.split()[2:]:
            if w.startswith(("[", "-", "{")) or not w.isidentifier():
                break
            words.append(w)
        out.append((words, block))
    return out


BLOCKS = _doc_blocks()

#: ``-o OUTPUT, --output OUTPUT``, as Python before 3.13 writes an option that takes a value
_REPEATED_VALUE = re.compile(r"(?<![\w-])(-\w) (\S+), (--[\w-]+) \2(?!\S)")


def _without_layout(text: str) -> str:
    """Help text with the value of an option named once and all white space removed."""
    return "".join(_REPEATED_VALUE.sub(r"\1, \3 \2", text).split())


def test_the_help_comparison_ignores_layout_and_nothing_else():
    old = ("  -o OUTPUT, --output OUTPUT\n"
           "                        write post-\n"
           "                        processed rows\n")
    new = "  -o, --output OUTPUT   write post-processed rows\n"
    assert _without_layout(old) == _without_layout(new)
    assert _without_layout(old) != _without_layout(new.replace("rows", "tables"))
    assert _without_layout("  --seed SEED  the seed") == "--seedSEEDtheseed"


def test_cli_reference_has_the_profile_block():
    assert ["profile"] in [w for w, _ in BLOCKS]


@pytest.mark.parametrize(("words", "block"), BLOCKS,
                         ids=[" ".join(w) or "ectype" for w, _ in BLOCKS])
def test_cli_reference_usage_block_is_the_real_help(words, block, monkeypatch):
    assert _without_layout(block) == _without_layout(_help(words, monkeypatch))
