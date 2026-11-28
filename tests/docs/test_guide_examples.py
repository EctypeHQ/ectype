"""Execute the examples in the user guide (docs/guide/*.md) and check its links.

For every guide page, in a fresh temporary working directory:

* every ```python block runs in order in one shared namespace, so later blocks can use the
  variables of earlier ones. Blocks fenced as ```python no-run are skipped (used sparingly,
  for code that needs network access or secrets);
* every ```bash block whose first command starts with ``ectype `` runs line by line
  through ``ectype.cli.main(shlex.split(...))``. A line ending in ``# no-run`` is
  skipped. A line ending in ``# exit N`` must exit with code ``N`` (``# exit 0|1`` accepts
  either, for commands whose result is a statistical outcome); every other line must exit 0. Lines ending in a backslash continue on the next line.

Bash blocks that do not start with ``ectype`` (``pip install``, ``python -m ...``) are
documentation only and are not run.

Links: every relative link in a guide page must resolve to an existing file, and a ``#anchor``
on a link to another guide page (or the same page) must match one of its headings.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
GUIDE = REPO / "docs" / "guide"
PAGES = sorted(GUIDE.glob("*.md"))

_FENCE = re.compile(r"^```([^\n`]*)\n(.*?)^```[ \t]*$", re.S | re.M)
_EXIT = re.compile(r"#\s*exit\s+(\d+(?:\|\d+)*)\s*$")
_NO_RUN = re.compile(r"#\s*no-run\s*$")
_LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)|!\[[^\]]*\]\(([^)\s]+)\)")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$", re.M)

# Environment variables that would change what the examples do.
_ISOLATE_ENV = ("ECTYPE_LLM_PROVIDER", "ECTYPE_LLM_MODEL", "ANTHROPIC_API_KEY")


@dataclass
class Block:
    lang: str
    info: str
    code: str
    line: int

    @property
    def runnable_python(self) -> bool:
        return self.lang == "python" and "no-run" not in self.info.split()[1:]

    @property
    def runnable_cli(self) -> bool:
        if self.lang not in ("bash", "sh", "shell", "console"):
            return False
        cmds = [ln for ln in self.code.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        return bool(cmds) and cmds[0].startswith("ectype ")


def blocks(page: Path) -> list[Block]:
    text = page.read_text(encoding="utf-8")
    out = []
    for m in _FENCE.finditer(text):
        info = m.group(1).strip()
        lang = info.split()[0].lower() if info else ""
        out.append(Block(lang, info, m.group(2), text.count("\n", 0, m.start()) + 1))
    return out


def cli_commands(code: str) -> list[tuple[str, set[int] | None]]:
    """``(command, expected_exit)`` pairs; ``expected_exit`` is None for ``# no-run`` lines."""
    joined: list[str] = []
    buf = ""
    for raw in code.splitlines():
        line = raw.rstrip()
        if line.endswith("\\"):
            buf += line[:-1] + " "
            continue
        joined.append(buf + line)
        buf = ""
    if buf:
        joined.append(buf)
    out: list[tuple[str, set[int] | None]] = []
    for line in joined:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if _NO_RUN.search(s):
            out.append((s, None))
            continue
        m = _EXIT.search(s)
        out.append((s, {int(c) for c in m.group(1).split('|')} if m else {0}))
    return out


def run_page(page: Path, workdir: Path, echo: bool = False) -> dict[str, int]:
    """Run every executable example of ``page`` in ``workdir``. Returns counts."""
    from ectype.cli import main

    counts = {"python": 0, "cli": 0, "skipped": 0}
    ns: dict[str, object] = {"__name__": "__guide__"}
    old = Path.cwd()
    os.chdir(workdir)
    try:
        for b in blocks(page):
            where = f"{page.name}:{b.line}"
            if b.lang == "python":
                if not b.runnable_python:
                    counts["skipped"] += 1
                    continue
                if echo:
                    print(f"\n----- {where} (python)")
                exec(compile(b.code, where, "exec"), ns)  # noqa: S102 - our own docs
                counts["python"] += 1
            elif b.runnable_cli:
                for cmd, expected in cli_commands(b.code):
                    if expected is None:
                        counts["skipped"] += 1
                        continue
                    assert cmd.startswith("ectype "), (
                        f"{where}: an ectype block may only contain "
                        f"ectype commands, got {cmd!r}")
                    argv = shlex.split(cmd, comments=True)[1:]
                    if echo:
                        print(f"\n----- {where} $ {cmd}")
                    rc = main(argv)
                    assert rc in expected, f"{where}: {cmd!r} exited {rc}, expected {expected}"
                    counts["cli"] += 1
    finally:
        os.chdir(old)
    return counts


def _slug(heading: str) -> str:
    """GitHub's heading anchor: lower case, punctuation dropped, spaces become hyphens."""
    text = re.sub(r"`([^`]*)`", r"\1", heading)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = text.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def anchors(page: Path) -> set[str]:
    text = _FENCE.sub("", page.read_text(encoding="utf-8"))
    seen: dict[str, int] = {}
    out = set()
    for m in _HEADING.finditer(text):
        base = _slug(m.group(2))
        n = seen.get(base, 0)
        seen[base] = n + 1
        out.add(base if n == 0 else f"{base}-{n}")
    return out


# ---------------------------------------------------------------------------------------------


EXPECTED_PAGES = {
    "README.md",
    "01-installation.md",
    "02-quickstart.md",
    "03-concepts.md",
    "04-profiling.md",
    "05-generating.md",
    "06-validating.md",
    "07-drift.md",
    "08-calibration.md",
    "09-scenarios-and-authoring.md",
    "10-time-series.md",
    "11-multi-table.md",
    "12-privacy.md",
    "13-sql-and-scale.md",
    "14-cli-reference.md",
    "15-python-api.md",
    "16-file-format.md",
    "17-troubleshooting.md",
    "18-profile-report.md",
    "19-agents-and-mcp.md",
    "20-versions-and-compatibility.md",
    "21-data-quality.md",
}


def test_guide_has_pages():
    names = {p.name for p in PAGES}
    assert names == EXPECTED_PAGES, sorted(names ^ EXPECTED_PAGES)
    assert len(PAGES) == 22


@pytest.mark.parametrize("page", PAGES, ids=[p.name for p in PAGES])
def test_examples_run(page: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for var in _ISOLATE_ENV:
        monkeypatch.delenv(var, raising=False)
    with contextlib.redirect_stdout(io.StringIO()):
        run_page(page, tmp_path)


@pytest.mark.parametrize("page", PAGES, ids=[p.name for p in PAGES])
def test_links_resolve(page: Path):
    text = _FENCE.sub("", page.read_text(encoding="utf-8"))
    text = re.sub(r"`[^`\n]*`", "", text)          # inline code is not a link
    problems = []
    for m in _LINK.finditer(text):
        target = m.group(1) or m.group(2)
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I):   # http:, https:, mailto:
            continue
        path_part, _, anchor = target.partition("#")
        dest = page if not path_part else (page.parent / path_part).resolve()
        if not dest.exists():
            problems.append(f"{target}: no such file")
            continue
        if anchor and dest.suffix == ".md" and dest.parent == GUIDE.resolve():
            if anchor not in anchors(dest):
                problems.append(f"{target}: no heading with anchor #{anchor}")
    assert not problems, f"{page.name}: " + "; ".join(problems)
