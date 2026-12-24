"""Format governance: the published JSON Schema must match the code (regenerate with
`ectype schema -o docs/format/manifest.schema.json` and bump FORMAT_VERSION)."""

import json
import re
from pathlib import Path

from ectype.fingerprint.schema import manifest_json_schema

SCHEMA = Path(__file__).resolve().parents[2] / "docs" / "format" / "manifest.schema.json"


def test_published_schema_matches_code():
    published = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert published == json.loads(json.dumps(manifest_json_schema())), (
        "manifest schema changed: regenerate docs/format/manifest.schema.json and add an ADR; "
        "bump FORMAT_VERSION, or, for a value an older reader would get wrong that a file "
        "announces in `requires` (ADR-0028), name the feature there (the version is bumped "
        "once per release)")


def test_no_pickle_or_eval_in_package():
    src = Path(__file__).resolve().parents[2] / "src" / "ectype"
    offenders = []
    for p in src.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        for bad in ("import pickle", "pickle.load", "allow_pickle=True"):
            if bad in text:
                offenders.append(f"{p.relative_to(src)}: {bad}")
        # bare eval/exec calls; ast.literal_eval (literals only) is safe and allowed
        for m in re.finditer(r"(?<![\w.])(eval|exec)\(", text):
            offenders.append(f"{p.relative_to(src)}: {m.group(0)}")
    assert not offenders, offenders
