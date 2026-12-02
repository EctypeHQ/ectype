"""Write the fixture files of a constant's empty cells with a RELEASED engine.

    PYTHONPATH=<export of the release tag>/src python tests/compat/earlier_engines/make_constant_files.py

Run once per released engine, that engine's ``src`` first on ``PYTHONPATH`` (0.3.0: the tag
``released-0.3.0``; 0.3.1: ``released-0.3.1``; ``git archive <tag> src | tar -x -C <folder>``).
It writes, for the three policies:

* ``<engine version>/constant-<policy>.dfp``: the fingerprint that engine fits to the made-up
  table below (1,000 rows; five columns hold the one value 7 in some rows and are empty in
  the others);
* ``frames/<engine version>__constant-<policy>.parquet``: the 200 rows (seed 1) the same
  engine generates from it (it writes the value in every row of such a column);
* the file's entry in ``record.json``: the SHA-256 of those rows as CSV without the constant
  columns that have a value and a stored share of empty cells.

These files are the evidence of what a released engine wrote: never regenerated or edited
(the script refuses to overwrite). This is a script, not a test module.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import polars as pl

import ectype
from ectype.generation.manifest import dependency_versions

HERE = Path(__file__).resolve().parent
ROWS = 1000
#: column -> rows that hold the value (the others are empty)
FILLED = {"few_empty": ROWS - 5, "few_filled": 5, "both": 400, "edge_empty": ROWS - 12,
          "edge_filled": 12}
POLICIES = ("standard", "strict", "research")
GENERATED, SEED = 200, 1


def table() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    cols: dict[str, object] = {"x": rng.normal(size=ROWS), "y": rng.integers(0, 5, ROWS)}
    for name, filled in FILLED.items():
        cols[name] = pl.Series([7 if i < filled else None for i in range(ROWS)], dtype=pl.Int64)
    return pl.DataFrame(cols)


def constants_with_empty_cells(fp) -> list[str]:
    """The constant columns of a fingerprint that have a value and a stored share of empty
    cells above 0 (the same reading as the test's)."""
    share = {c.name: float(c.null_fraction or 0.0) for c in fp.manifest.columns}
    return sorted(c for c, v in fp.manifest.model.constants.items()
                  if v is not None and share.get(c, 0.0) > 0.0)


def machine_key() -> str:
    """The key of this machine (``tests/compat/machine_key.py``, loaded by path under its own
    name, so that no folder is added to ``sys.path`` for it)."""
    spec = importlib.util.spec_from_file_location("compat_machine_key",
                                                  HERE.parent / "machine_key.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return str(module.machine_key())


def main() -> int:
    version = ectype.__version__
    print("engine", version, ectype.__file__)
    folder = HERE / version
    record_path = HERE / "record.json"
    record = (json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists()
              else {"rows": GENERATED, "seed": SEED, "platform": platform.system(),
                    "machine_key": machine_key(), "dependencies": dependency_versions(),
                    "files": {}})
    if (record["dependencies"] != dependency_versions()
            or record["platform"] != platform.system()
            or record.get("machine_key") != machine_key()):
        print("the record was written with other dependency versions or on another machine",
              file=sys.stderr)
        return 1
    names = [f"{version}/constant-{p}.dfp" for p in POLICIES]
    if any((HERE / n).exists() for n in names):
        print(f"refusing to overwrite the files of {version}", file=sys.stderr)
        return 1
    folder.mkdir(parents=True, exist_ok=True)
    (HERE / "frames").mkdir(exist_ok=True)
    for policy, name in zip(POLICIES, names, strict=True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fp = ectype.Profiler(policy, seed=0, name=f"constant-{policy}").fit(table())
        fp.save(HERE / name)
        fp = ectype.load(HERE / name)
        df = ectype.Generator.from_fingerprint(fp).generate(GENERATED, seed=SEED)
        df.write_parquet(HERE / "frames" / (name.replace("/", "__") + ".parquet"))
        left_out = constants_with_empty_cells(fp)
        buf = io.BytesIO()
        df.drop(left_out).write_csv(buf)
        record["files"][name] = {
            "engine": version, "policy": policy, "left_out": left_out,
            "sha256_without_them": hashlib.sha256(buf.getvalue()).hexdigest()}
        print(name, "left out", left_out,
              {c: (int(df[c].null_count()), df[c].drop_nulls().unique().to_list())
               for c in FILLED})
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
