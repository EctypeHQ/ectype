"""The saved file of test_d's table under ``research``, as the engine writes it (its own
version in the manifest): the manifest written out, each member's sha256, the content hash.

    python benchmarks/tools/manifest_probe.py <out prefix>

Writes ``<out prefix>.manifest.json`` and ``<out prefix>.json``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_report_probe import _table  # noqa: E402


def main() -> None:
    import ectype

    prefix = Path(sys.argv[1])
    fp = ectype.Profiler("research", seed=0).fit(_table(400, far=True, seed=11))
    saved = prefix.with_suffix(".dfp")
    fp.save(saved)
    members = {}
    with zipfile.ZipFile(saved) as zf:
        for name in sorted(zf.namelist()):
            data = zf.read(name)
            members[name] = hashlib.sha256(data).hexdigest()
            if name == "manifest.json":
                prefix.with_suffix(".manifest.json").write_bytes(data)
    rec = {"engine": ectype.__version__, "file": ectype.__file__,
           "content_hash": fp.content_hash(), "members": members}
    prefix.with_suffix(".json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
