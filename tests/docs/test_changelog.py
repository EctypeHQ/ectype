"""The changelog keeps up with the design records.

A merge once dropped the whole Unreleased section and no test noticed. These checks are
cheap: every design record from the first one written after 0.1.0 is named in the changelog,
and the changelog's first section is either ``Unreleased`` or the version in the package.
"""

from __future__ import annotations

import re
from pathlib import Path

import ectype

ROOT = Path(__file__).resolve().parents[2]
#: the first design record written after the 0.1.0 release; earlier ones predate the changelog
FIRST_RECORD_CHECKED = 17


def _changelog() -> str:
    return (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_every_design_record_since_the_first_release_is_named():
    text = _changelog()
    missing = []
    for path in sorted((ROOT / "docs" / "adr").glob("[0-9][0-9][0-9][0-9]-*.md")):
        number = path.name[:4]
        if int(number) < FIRST_RECORD_CHECKED:
            continue
        if f"ADR-{number}" not in text and f"adr/{path.name}" not in text:
            missing.append(path.name)
    assert not missing, (f"design records the changelog does not name: {missing}. Add an "
                         "entry to the changelog (or restore a section a merge dropped).")


def test_the_first_section_is_unreleased_or_the_package_version():
    headings = re.findall(r"^## (.+)$", _changelog(), flags=re.M)
    assert headings, "the changelog has no sections"
    first = headings[0].strip()
    assert first == "Unreleased" or first.startswith(ectype.__version__ + " "), (
        f"the changelog starts with {first!r}; expected 'Unreleased' or a section for "
        f"{ectype.__version__}")
    # sections are in release order: no version heading appears twice
    versions = [h.split()[0] for h in headings]
    assert len(versions) == len(set(versions)), f"a section appears twice: {versions}"


def test_the_citation_file_names_the_package_version():
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    found = re.findall(r"^version:\s*(\S+)\s*$", text, flags=re.M)
    assert found == [ectype.__version__], (
        f"CITATION.cff names version {found}; the package is {ectype.__version__}")
