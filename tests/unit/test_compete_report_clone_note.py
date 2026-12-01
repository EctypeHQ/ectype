"""The head-to-head report says which published rows a clone of the repository cannot rerun.

The `arf` and `synthcity-ddpm` rows were made in the synthcity environment
(`benchmarks/compete/envs/synthcity/`), which is not in the repository. From a clone the
harness reports `synthcity-ddpm` as unavailable and runs `arf` through arfpy directly
(`harness/lanes.py`, `harness/methods.py`). The generated page has to say so, and the
committed page has to carry the same sentence.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMPETE = ROOT / "benchmarks" / "compete"
if str(COMPETE) not in sys.path:
    sys.path.insert(0, str(COMPETE))

from harness import report as R  # noqa: E402

PAGE = ROOT / "docs" / "results" / "compete.md"


def _note_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if "not in the repository" in line]


def test_the_generated_page_says_what_a_clone_cannot_rerun(tmp_path: Path) -> None:
    doc = tmp_path / "compete.md"
    assert R.build_report(["remote", "remote2", "remote5"], doc=str(doc)) == 0
    lines = _note_lines(doc.read_text(encoding="utf-8"))
    assert len(lines) == 1, lines
    line = lines[0]
    assert "`benchmarks/compete/envs/synthcity/`" in line
    assert "`synthcity-ddpm` (TabDDPM) is unavailable" in line
    assert "`arf` runs through arfpy" in line
    assert "`benchmarks/compete/uv.lock`" in line


def test_the_committed_page_carries_the_generated_sentence(tmp_path: Path) -> None:
    doc = tmp_path / "compete.md"
    assert R.build_report(["remote", "remote2", "remote5"], doc=str(doc)) == 0
    generated = _note_lines(doc.read_text(encoding="utf-8"))
    committed = _note_lines(PAGE.read_text(encoding="utf-8"))
    assert generated and committed == generated


def test_no_sentence_without_rows_from_the_synthcity_environment() -> None:
    assert R.clone_note({"ectype", "cart", "sdv-ctgan", "real-train"}) == ""
    only_arf = R.clone_note({"ectype", "arf"})
    assert "`arf` runs through arfpy" in only_arf
    assert "synthcity-ddpm" not in only_arf
