"""``requires``: the features a reader must know (ADR-0028).

* the writer lists exactly the features of the content that an older reader would get wrong;
* every version gate added from format 0.5 on is either named in ``requires`` or declared
  harmless here, so a new gate cannot be added without that decision;
* a simulated later file: a newer minor version with an unknown section that owns an array
  loads (the array goes with the section), and one that requires an unknown feature is refused
  at load with one clear error, by ``ectype.load`` and by ``ectype inspect``.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest
from test_format_gates import GATES, _base

import ectype
from ectype.errors import IntegrityError, UnsupportedFeatureError, VersionError
from ectype.fingerprint import schema
from ectype.fingerprint.features import KNOWN_FEATURES, required_features
from ectype.fingerprint.schema import Manifest

COMPAT = Path(__file__).resolve().parents[1] / "compat" / "fingerprints" / "0.5.0"

#: every gate of format 0.5 and later: the ``requires`` name it maps to, or ``None`` for a
#: feature whose absence in an older reader is harmless (it is dropped with a warning and the
#: rows lack that feature). Adding a gate means adding a line here.
GATE_DECISIONS: dict[str, str | None] = {
    "COORDINATES_SINCE": "coordinates",
    "STAND_INS_SINCE": "stand_in_tokens",       # only pools that store tokens; see below
    "DATE_NUMBERS_SINCE": "date_numbers",
    "COPIES_SINCE": "copy_transform",
    "RATIOS_SINCE": "ratio_sum",
    "PANEL_FORMAT_2_SINCE": "panel_format_2",
    "INTRADAY_SINCE": None,                     # timestamps come out without their time of day
    "REQUIRES_SINCE": None,                     # the field itself
}
#: names with no gate of their own: a kind a reader dispatches on, a hidden column a reader
#: must know (a constant's empty-cell indicator in the joint model, ADR-0031), a level a
#: reader validates (ADR-0029: the format version does not move for the level that counts a
#: known entity), and the fill's panel section (ADR-0030: the format bump is decided once for
#: the whole 0.4 release at integration)
UNGATED = {"structured_mixture", "constant_empty_indicator", "power_tail", "entity_level",
           "panel_format_3"}


def test_every_gate_since_0_5_is_decided():
    gates = {name for name in dir(schema) if name.endswith("_SINCE")
             and getattr(schema, name) >= (0, 5)}
    assert gates == set(GATE_DECISIONS), (
        "a version gate of format 0.5 or later was added or removed: decide whether an older "
        "reader would get the feature wrong (ADR-0028) and record it in GATE_DECISIONS")
    named = {v for v in GATE_DECISIONS.values() if v is not None} | UNGATED
    assert named == set(KNOWN_FEATURES)


@pytest.mark.parametrize(("feature", "name"), [
    ("coordinates", "coordinates"), ("date_numbers", "date_numbers"),
    ("copy", "copy_transform"), ("ratio", "ratio_sum"), ("panel_format_2", "panel_format_2"),
    ("intraday", None), ("stand_ins", None)])
def test_the_writer_lists_what_the_content_needs(feature, name):
    raw = _base()
    GATES[feature][0](raw)
    m = Manifest.model_validate(raw)
    assert required_features(m) == ([name] if name else [])
    dumped = m.model_dump(mode="json")
    assert dumped.get("requires", []) == ([name] if name else [])
    if name is None:
        assert "requires" not in dumped           # written only when not empty


def test_stand_ins_that_store_tokens_and_a_structured_mixture_are_named():
    raw = _base()
    raw["model"] = {"stand_ins": {"lat": {"kind": "rare_pool", "params": {"style": "shape"},
                                          "arrays": {"tokens": "arrays/t-0.npy"}}},
                    "joint": {"kind": "mixture_of_structured_fingerprints"}}
    assert required_features(Manifest.model_validate(raw)) == ["stand_in_tokens",
                                                              "structured_mixture"]


def test_requires_needs_format_0_5():
    raw = _base()
    raw["requires"] = ["coordinates"]
    raw["fingerprint_version"] = "0.4.0"
    with pytest.raises(ValueError, match="the field 'requires' requires fingerprint_version >= 0.5"):
        Manifest.model_validate(raw)


# -- a simulated later file -------------------------------------------------------------------


def _rewrite(src: Path, dst: Path, edit, extra: dict[str, bytes] | None = None) -> Path:
    z = zipfile.ZipFile(src)
    files = {n: z.read(n) for n in z.namelist() if n != "checksums.sha256"}
    m = json.loads(files["manifest.json"])
    edit(m)
    files["manifest.json"] = json.dumps(m, sort_keys=True, separators=(",", ":")).encode()
    files.update(extra or {})
    lines = [f"{hashlib.sha256(files[n]).hexdigest()}  {n}" for n in sorted(files)]
    files["checksums.sha256"] = ("\n".join(lines) + "\n").encode()
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as out:
        for n in sorted(files):
            out.writestr(n, files[n])
    return dst


def _npy(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return buf.getvalue()


WIDGET = "arrays/model.widgets.table-000000000000.npy"


def _later(m: dict) -> None:
    m["fingerprint_version"] = "0.6.0"
    m["model"]["widgets"] = [{"column": "amount", "table": WIDGET}]


def test_a_later_file_with_an_unknown_section_that_owns_an_array_loads(tmp_path):
    path = _rewrite(COMPAT / "plain.dfp", tmp_path / "later.dfp", _later,
                    {WIDGET: _npy(np.arange(4.0))})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fp = ectype.load(str(path))
    text = [str(x.message) for x in w]
    assert any("ignoring unknown field(s): model.widgets" in t for t in text)
    assert any("skipping 1 array(s) used only by the unknown field(s)" in t for t in text)
    assert WIDGET not in fp.arrays
    assert ectype.Generator(fp).generate(20, seed=1).height == 20


def test_an_array_nothing_refers_to_is_still_an_integrity_error(tmp_path):
    path = _rewrite(COMPAT / "plain.dfp", tmp_path / "stray.dfp",
                    lambda m: m.__setitem__("fingerprint_version", "0.6.0"),
                    {WIDGET: _npy(np.arange(4.0))})
    with pytest.raises(IntegrityError, match="arrays the manifest does not reference"):
        ectype.load(str(path))


def _needs_widgets(m: dict) -> None:
    _later(m)
    m["requires"] = sorted([*m.get("requires", []), "widgets"])
    m["provenance"]["engine_version"] = "0.3.0"


def test_a_later_file_that_requires_an_unknown_feature_is_refused_at_load(tmp_path):
    path = _rewrite(COMPAT / "plain.dfp", tmp_path / "needs.dfp", _needs_widgets,
                    {WIDGET: _npy(np.arange(4.0))})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with pytest.raises(UnsupportedFeatureError) as err:
            ectype.load(str(path))
    assert w == []                                    # refused before anything else is read
    e = err.value
    assert isinstance(e, VersionError)
    assert e.features == ["widgets"] and e.written_by == "0.3.0"
    assert e.format_version == "0.6.0"
    assert "requires feature(s) widgets" in str(e)
    assert "read it with that version or later" in str(e) and "ectype 0.3.0" in str(e)


def test_requires_that_is_not_a_list_of_names_is_an_integrity_error(tmp_path):
    path = _rewrite(COMPAT / "plain.dfp", tmp_path / "bad.dfp",
                    lambda m: m.__setitem__("requires", "coordinates"))
    with pytest.raises(IntegrityError, match="requires must be a list"):
        ectype.load(str(path))


def test_inspect_says_what_a_refused_file_is_and_needs(tmp_path, capsys):
    from ectype.cli import main

    path = _rewrite(COMPAT / "plain.dfp", tmp_path / "needs.dfp", _needs_widgets,
                    {WIDGET: _npy(np.arange(4.0))})
    assert main(["inspect", str(path)]) == 3
    out, err = capsys.readouterr()
    assert "format version : 0.6.0" in out and "engine version : 0.3.0" in out
    assert "requires       : widgets" in out
    assert "not known here : widgets" in out
    assert "UnsupportedFeatureError" in err


def test_a_known_requirement_loads_and_round_trips(tmp_path):
    src = tmp_path / "c.dfp"
    shutil.copy(COMPAT / "coordinates.dfp", src)
    fp = ectype.load(str(src))
    again = ectype.load(str(fp.save(tmp_path / "again.dfp")))
    assert again.content_hash() == fp.content_hash()
    assert again.manifest.model_dump(mode="json")["requires"] == ["coordinates"]
def test_compat_files_carry_what_they_need():
    def needs(name: str) -> list[str]:
        z = zipfile.ZipFile(COMPAT / name)
        return json.loads(z.read("manifest.json")).get("requires", [])
    assert needs("coordinates.dfp") == ["coordinates"]
    assert needs("single-columns.dfp") == ["date_numbers"]
    assert needs("near-copy.dfp") == ["copy_transform"]
    assert needs("replicate-weights.dfp") == ["ratio_sum"]
    assert needs("panel.dfp") == ["panel_format_2"]
    assert "structured_mixture" in needs("merged-structured.dfp")
    assert "stand_in_tokens" in needs("identifiers.dfp")
    assert needs("time-of-day.dfp") == [] and needs("plain.dfp") == []


