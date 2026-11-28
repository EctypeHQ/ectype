"""Saved fingerprints of every format version still load, report and generate (ADR-0016).

``fingerprints/<format version>/*.dfp`` are written once per format version by
``make_fingerprints.py`` and never regenerated; see ``README.md`` in this folder. A file here
that the engine can no longer read is a breaking change, not a stale file.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import ectype
from ectype._version import FORMAT_VERSION

HERE = Path(__file__).resolve().parent
FOLDER = HERE / "fingerprints"
FILES = sorted(FOLDER.glob("*/*.dfp"))
SECTIONS = ("overview", "columns", "relationships", "structure", "privacy", "alerts", "reading")
MAX_PAGE_BYTES = 2_000_000


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(p) for p in text.split("."))


def _id(path: Path) -> str:
    return f"{path.parent.name}/{path.stem}"


def test_the_current_format_version_has_fingerprints():
    current = FOLDER / FORMAT_VERSION
    assert current.is_dir() and any(current.glob("*.dfp")), (
        f"no compatibility fingerprints for format {FORMAT_VERSION} in {current}: run "
        "`POLARS_MAX_THREADS=4 python tests/compat/make_fingerprints.py` and commit the files "
        "(see tests/compat/README.md)")


@pytest.fixture(scope="module", params=FILES, ids=[_id(p) for p in FILES])
def saved(request) -> tuple[Path, ectype.Fingerprint]:
    path: Path = request.param
    return path, ectype.load(str(path))


def test_loads_with_the_version_of_its_folder(saved):
    path, fp = saved
    assert fp.manifest.fingerprint_version == path.parent.name


def test_reports(saved):
    path, fp = saved
    rep = ectype.report(path)
    page = rep.to_html_string()
    assert [s for s in SECTIONS if f'<section id="{s}"' not in page] == []
    assert rep.size_bytes < MAX_PAGE_BYTES
    if _version(path.parent.name) <= _version(FORMAT_VERSION):
        # a version this engine knows: every part of the fingerprint is described
        assert rep.view.all_unread() == [], [(u.where, u.what) for u in rep.view.all_unread()]
    assert len(rep.view.columns) == len(fp.manifest.columns)


def test_generates(saved):
    _, fp = saved
    df = ectype.Generator.from_fingerprint(fp).generate(50, seed=1)
    assert df.height == 50
    expected = [c.name for c in fp.manifest.columns if c.role.value != "excluded"]
    assert df.columns == expected


def test_generates_time_ordered_output(saved):
    _, fp = saved
    if fp.manifest.temporal is None:
        pytest.skip("no temporal section")
    out = ectype.generate_temporal(fp, seed=1)
    assert out.height > 0
