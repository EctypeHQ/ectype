"""Panel output, byte for byte: the fingerprints of the fabricated panels and the rows they
generate (section format 2), and the rows of the stored format-1 fixture, against the hashes
in ``fixtures/panel-output-hashes.json``.

The hashes were recorded on ``integ-0.4`` before the grid, lifetimes and gaps moved out of
``PanelModel`` into ``temporal/skeleton.py`` (ADR-0030 plan step 3), which must not change a
byte. As for the golden test, the values hold for one engine version and one set of pinned
dependencies; the test is skipped for another. To (re)record after an intentional change::

    ECTYPE_UPDATE_PANEL_HASHES=1 .venv/Scripts/python -m pytest tests/panels/test_panel_output_hashes.py
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from panel_tables import PANELS

import ectype
from ectype._version import __version__
from ectype.generation.manifest import dependency_versions

FIXTURES = Path(__file__).parent / "fixtures"
HASHES = FIXTURES / "panel-output-hashes.json"
#: generation requests per fingerprint: the source's shape (lifetimes and gaps drawn), every
#: entity over the whole window, and periods after the window
REQUESTS: dict[str, dict] = {
    "seed0": {"seed": 0},
    "seed1": {"seed": 1},
    "fixed": {"seed": 2, "count_policy": "fixed"},
    "after": {"seed": 3, "mode": "new_period", "periods": 12, "count_policy": "natural"},
}


def _sha(df) -> str:
    return hashlib.sha256(df.write_csv().encode("utf-8")).hexdigest()


def _outputs(fp: ectype.Fingerprint) -> dict[str, str]:
    return {name: _sha(ectype.generate_temporal(fp, **kw)) for name, kw in REQUESTS.items()}


def _record() -> dict:
    out: dict = {"engine_version": __version__, "dependencies": dependency_versions(),
                 "panels": {}}
    for name, (build, t, e, v) in PANELS.items():
        fp = ectype.Profiler(seed=1, effort="fast", suggest_temporal=False,
                             temporal={"time_col": t, "entity_col": e, "value_cols": v}
                             ).fit(build(0))
        assert fp.manifest.temporal.model_dump()["format"] == 2
        out["panels"][name] = {"fingerprint": fp.content_hash(), **_outputs(fp)}
    old = ectype.load(str(FIXTURES / "retail-panel-0.1.1.dfp"))
    assert old.manifest.temporal.model_dump()["format"] == 1
    out["format_1"] = _outputs(old)
    return out


def test_panel_output_is_unchanged():
    current = _record()
    if os.environ.get("ECTYPE_UPDATE_PANEL_HASHES") == "1":
        HASHES.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n",
                          encoding="utf-8")
        return
    stored = json.loads(HASHES.read_text(encoding="utf-8"))
    if (stored["engine_version"], stored["dependencies"]) != (current["engine_version"],
                                                              current["dependencies"]):
        pytest.skip("panel hashes were recorded for another engine or dependency set")
    assert current["format_1"] == stored["format_1"]
    for name, want in stored["panels"].items():
        assert current["panels"][name] == want, name
