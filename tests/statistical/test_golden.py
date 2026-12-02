"""Golden-file test of the reproducibility contract (§5.3).

A fixed small synthetic dataset is fitted with a fixed seed, 500 rows are generated with seed 7
and the SHA-256 of the Parquet and CSV bytes is compared with ``tests/golden/generation.json``.

The contract covers one platform: the same machine (its processor and the builds of the
numerical libraries), engine version and pinned dependency versions. The record was taken on
one machine, named by its machine key (``tests/compat/machine_key.py``). So:

* another engine version FAILS (a version bump re-records the golden values);
* other dependency versions skip;
* on the machine of the record, the fingerprint hash and the Parquet and CSV hashes are
  compared exactly;
* on any other machine at the recorded dependency versions, two fits and two generations must
  agree with each other exactly (``test_golden_run_is_repeatable``, which runs everywhere), and
  the fitted fingerprint must hold the stored choices of the record
  (``tests/golden/fingerprint_members.json``, the recorded fingerprint member by member):
  every path on both sides, strings, booleans, integers, array lengths and dtypes equal,
  floats within a relative 1e-9. Only one kind of integer may differ, and by at most
  ``THRESHOLD_SLACK`` (3) bins: the bin threshold of a split of the default joint's trees (see
  :data:`ALLOWED`); a larger move is another split and fails.

Why the threshold may differ: the chain copula sees a continuous column with atoms through bins
made of an even grid and one cut per atom (``models/chain.py``, ``_Column.__init__``,
``np.unique`` of both). Where atoms touch, the cuts are one number in exact arithmetic and
several last-bit variants in floating point, each kept as a cut, so the count of bins below an
atom can differ by one between machines, and a split's threshold with it, while the rows on
each side of the split are the same. Measured: on macOS (arm64) the fit of this table differs
from the record in one element, the threshold of the root of ``income``'s tree (a split on
``age``: bin 129 on the recording machine and on two hosted x86-64 machines, 130 on macOS); no
fitted float differed, and the generated Parquet and CSV equalled the record there.

To (re)record the golden values after an intentional change, run on the recording machine::

    ECTYPE_UPDATE_GOLDEN=1 .venv/Scripts/python -m pytest tests/statistical/test_golden.py
"""

from __future__ import annotations

import copy
import functools
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from ectype._version import __version__
from ectype.fingerprint.container import canonical_json
from ectype.generation.generator import Generator
from ectype.generation.manifest import dependency_versions
from ectype.profiler import Profiler

TESTS = Path(__file__).resolve().parents[1]
GOLDEN = TESTS / "golden" / "generation.json"
#: the recorded fingerprint, member by member (written by the update path)
MEMBERS = TESTS / "golden" / "fingerprint_members.json"
N, SEED, CHUNK = 500, 7, 128
#: a float may differ from the record's by this share of the larger of the two
FLOAT_RTOL = 1e-9
#: ... or by this much, for values at or near zero, where a share means nothing
FLOAT_ATOL = 1e-12
#: the integers allowed to differ: field 1 (the bin threshold) of the node array of every chain
#: copula. A threshold is a bin index of the predictor column, whose bins are recomputed from
#: stored floats (``_Column.__init__``) and can number one more or one less on another machine.
#: No other stored array holds a predictor bin: ``cell_atom`` indexes the target column's cells
#: (atoms and its continuous mass), the other integer arrays are structure (columns, children,
#: offsets, parents); the bins of a continuous target's residual (``RESIDUAL_CLASSES``) are
#: classes of the split criterion during the fit and are not stored.
ALLOWED = ("the bin threshold (field 1 of each inner node) of a chain copula's node array, "
           "by at most 3 bins,")
#: how far a split's bin threshold may move from the record's. The measured case is 1: one more
#: last-bit variant of the cuts of touching atoms on another machine numbers every bin above
#: them one higher. The recording machine has 3 variants for that run, so a machine with one
#: variant or with six still passes; a larger move is another split and fails.
THRESHOLD_SLACK = 3
#: a string derived from other members: the SHA-256 of the sealed targets, which are compared
#: member by member themselves (``Fingerprint`` checks ``seal_hash`` against the sealed bytes)
DERIVED = ("manifest.targets.seal_hash",)


def _dataset() -> pl.DataFrame:
    rng = np.random.default_rng(20240601)
    n = 400
    qty = rng.poisson(4, size=n) + 1
    price = np.round(rng.lognormal(3, 0.5, size=n), 2)
    age = np.round(rng.normal(40, 12, size=n))
    income = np.where(rng.random(n) < 0.08, np.nan, np.round(1000 + 50 * age +
                                                             rng.normal(0, 300, n), 2))
    return pl.DataFrame({
        "order_id": np.arange(1, n + 1),
        "sku": [f"SK-{i:05d}" for i in rng.permutation(n)],
        "region": rng.choice(["north", "south", "east", "west"], n, p=[.4, .3, .2, .1]),
        "member": rng.random(n) < 0.35,
        "age": age,
        "income": pl.Series(income).fill_nan(None),
        "quantity": qty.astype(np.int64),
        "unit_price": price,
        "ordered": pl.date_range(pl.date(2023, 1, 1), pl.date(2024, 12, 31), eager=True)
        .sample(n, with_replacement=True, seed=3),
        "revenue": qty * price,
    })


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fit_and_generate(tmp_path: Path) -> tuple[dict, Any]:
    """The record of one fit and generation, and the fitted fingerprint."""
    fp = Profiler(seed=11, derived={"revenue": "quantity * unit_price"},
                  constraints=["unit_price > 0"], name="golden",
                  overrides={"quantity": {"logical_type": "discrete"}}).fit(_dataset())
    gen = Generator.from_fingerprint(fp)
    pq_path, csv_path = tmp_path / "golden.parquet", tmp_path / "golden.csv"
    gen.generate_to(pq_path, N, SEED, chunk_size=CHUNK)
    gen.generate_to(csv_path, N, SEED, chunk_size=CHUNK)
    return {
        "engine_version": __version__,
        "dependencies": dependency_versions(),
        "n": N, "seed": SEED, "chunk_size": CHUNK,
        "fingerprint_hash": fp.content_hash(),
        "parquet_sha256": _sha(pq_path),
        "csv_sha256": _sha(csv_path),
    }, fp


def _record(tmp_path: Path) -> dict:
    return _fit_and_generate(tmp_path)[0]


@functools.cache
def _machine_key() -> str:
    """The key of this machine (``tests/compat/machine_key.py``, loaded by path under its own
    name, so that no folder is added to ``sys.path`` for it)."""
    spec = importlib.util.spec_from_file_location("compat_machine_key",
                                                  TESTS / "compat" / "machine_key.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return str(module.machine_key())


def _this_machine() -> str | None:
    """The machine key, or None where it cannot be computed (it reads a numpy internal)."""
    try:
        return _machine_key()
    except Exception:  # another numpy may lack the internal: then not the recording machine
        return None


# -- a fingerprint member by member ------------------------------------------------------------
def fingerprint_members(fp: Any) -> dict:
    """What ``Fingerprint.content_hash`` covers, as JSON: the manifest without its creation
    time, every live array (dtype, shape, values), the calibration and the sealed targets."""
    m = fp.manifest.model_dump(mode="json")
    m.get("provenance", {}).pop("created_at", None)
    arrays = {ref: {"dtype": str(a.dtype), "shape": list(a.shape), "values": a.ravel().tolist()}
              for ref, a in sorted(fp._live_arrays().items())}
    return {"manifest": m, "arrays": arrays,
            "calibration": fp.calibration.model_dump(mode="json"),
            "sealed": fp._sealed_bytes.decode("utf-8")}


def members_hash(members: dict) -> str:
    """``Fingerprint.content_hash`` computed from :func:`fingerprint_members`' JSON."""
    h = hashlib.sha256(canonical_json(members["manifest"]))
    for ref in sorted(members["arrays"]):
        a = members["arrays"][ref]
        arr = np.asarray(a["values"], dtype=a["dtype"]).reshape(a["shape"])
        h.update(ref.encode())
        h.update(str(arr.dtype).encode())
        h.update(str(arr.shape).encode())
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update(canonical_json(members["calibration"]))
    h.update(members["sealed"].encode("utf-8"))
    return h.hexdigest()


def _node_arrays(manifest: Any) -> set[str]:
    """The node arrays of every chain copula the manifest names."""
    out: set[str] = set()
    if isinstance(manifest, dict):
        if manifest.get("kind") == "chain_copula" and isinstance(manifest.get("arrays"), dict):
            ref = manifest["arrays"].get("nodes")
            if isinstance(ref, str):
                out.add(ref)
        for v in manifest.values():
            out |= _node_arrays(v)
    elif isinstance(manifest, list):
        for v in manifest:
            out |= _node_arrays(v)
    return out


def _float_close(a: float, b: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= max(FLOAT_RTOL * max(abs(a), abs(b)), FLOAT_ATOL)


def _walk(a: Any, b: Any, path: str, out: list[str]) -> None:
    """Every path where ``a`` (the record) and ``b`` (this fit) differ beyond the criterion."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            p = f"{path}.{k}" if path else str(k)
            if k not in b:
                out.append(f"{p}: in the record only")
            elif k not in a:
                out.append(f"{p}: in this fit only")
            elif p not in DERIVED:
                _walk(a[k], b[k], p, out)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} in the record, {len(b)} here")
            return
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _walk(x, y, f"{path}[{i}]", out)
        return
    if type(a) is not type(b):
        if isinstance(a, int | float) and isinstance(b, int | float) \
                and not isinstance(a, bool) and not isinstance(b, bool) \
                and float(a) == float(b):
            return                                        # 1 and 1.0 in JSON
        out.append(f"{path}: {a!r} in the record, {b!r} here")
    elif isinstance(a, float):
        if not _float_close(a, b):
            out.append(f"{path}: {a!r} in the record, {b!r} here (beyond a relative "
                       f"{FLOAT_RTOL:g})")
    elif a != b:
        out.append(f"{path}: {a!r} in the record, {b!r} here")


def _walk_array(ref: str, a: dict, b: dict, nodes: set[str], out: list[str]) -> None:
    p = f"arrays.{ref}"
    if a.get("dtype") != b.get("dtype") or a.get("shape") != b.get("shape"):
        out.append(f"{p}: dtype {a.get('dtype')} and shape {a.get('shape')} in the record, "
                   f"{b.get('dtype')} and {b.get('shape')} here")
        return
    va, vb = a["values"], b["values"]
    if len(va) != len(vb):
        out.append(f"{p}: {len(va)} values in the record, {len(vb)} here")
        return
    kind = np.dtype(a["dtype"]).kind
    # the threshold field exists only where the node array has its shape [n, 4]
    nodes_shape = ref in nodes and len(a["shape"]) == 2 and a["shape"][1] == 4
    for i, (x, y) in enumerate(zip(va, vb, strict=True)):
        if kind == "f":
            if not _float_close(float(x), float(y)):
                out.append(f"{p}[{i}]: {x!r} in the record, {y!r} here (beyond a relative "
                           f"{FLOAT_RTOL:g})")
        elif x != y:
            if nodes_shape and i % 4 == 1 and x >= 0 and y >= 0:
                if abs(x - y) <= THRESHOLD_SLACK:
                    continue
                out.append(f"{p}[{i}]: {x!r} in the record, {y!r} here (a split's bin "
                           f"threshold may differ by at most {THRESHOLD_SLACK} bins)")
            else:
                out.append(f"{p}[{i}]: {x!r} in the record, {y!r} here")


def stored_choices_differ(record: dict, got: dict) -> list[str]:
    """Every path where the fingerprint ``got`` differs from the ``record`` beyond what may
    differ between machines (empty: the stored choices are the record's). Both are
    :func:`fingerprint_members`; the sealed targets are compared as parsed JSON."""
    out: list[str] = []
    ra, rb = dict(record), dict(got)
    for side in (ra, rb):
        if isinstance(side.get("sealed"), str):
            side["sealed"] = json.loads(side["sealed"])
    nodes = _node_arrays(ra.get("manifest")) & _node_arrays(rb.get("manifest"))
    arrays_a, arrays_b = ra.pop("arrays", {}), rb.pop("arrays", {})
    _walk(ra, rb, "", out)
    for ref in sorted(set(arrays_a) | set(arrays_b)):
        if ref not in arrays_b:
            out.append(f"arrays.{ref}: in the record only")
        elif ref not in arrays_a:
            out.append(f"arrays.{ref}: in this fit only")
        else:
            _walk_array(ref, arrays_a[ref], arrays_b[ref], nodes, out)
    return out


# -- the tests ---------------------------------------------------------------------------------
def test_golden_generation(tmp_path):
    current, fp = _fit_and_generate(tmp_path)
    if os.environ.get("ECTYPE_UPDATE_GOLDEN") == "1":
        key = _machine_key()
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps({**current, "machine_key": key}, indent=2,
                                     sort_keys=True) + "\n", encoding="utf-8")
        members = fingerprint_members(fp)
        assert members_hash(members) == current["fingerprint_hash"]
        MEMBERS.write_text(json.dumps(
            {"engine_version": current["engine_version"],
             "dependencies": current["dependencies"], "machine_key": key,
             "fingerprint_hash": current["fingerprint_hash"], "members": members},
            sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
        return
    if not GOLDEN.exists():
        pytest.fail(f"{GOLDEN} is missing; record it with ECTYPE_UPDATE_GOLDEN=1")
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    # A version bump re-records the golden values: a file recorded by another engine version
    # is a stale record, not another environment, and fails (it skipped silently from the
    # merge of 0.3.1 into the 0.3.2 work on, while the generated rows moved).
    assert golden["engine_version"] == current["engine_version"], (
        f"the golden values were recorded by engine {golden['engine_version']}, this is "
        f"{current['engine_version']}: re-record them with ECTYPE_UPDATE_GOLDEN=1")
    if golden["dependencies"] != current["dependencies"]:
        pytest.skip("golden values were recorded with other library versions "
                    f"({golden['dependencies']}, here {current['dependencies']}); outside "
                    "the bit-for-bit contract")
    here = _this_machine()
    if here is not None and golden.get("machine_key") == here:
        # the machine of the record: exact
        assert current["fingerprint_hash"] == golden["fingerprint_hash"], (
            "the fitted fingerprint changed (profiler/model change); if intended, re-record "
            "with ECTYPE_UPDATE_GOLDEN=1")
        assert current["parquet_sha256"] == golden["parquet_sha256"]
        assert current["csv_sha256"] == golden["csv_sha256"]
        return
    # another machine: the stored choices must be the record's (the exact repeat on this
    # machine is test_golden_run_is_repeatable)
    stored = json.loads(MEMBERS.read_text(encoding="utf-8"))
    assert stored["fingerprint_hash"] == golden["fingerprint_hash"], (
        f"{MEMBERS.name} is not the record of {GOLDEN.name}: re-record both")
    problems = stored_choices_differ(stored["members"], fingerprint_members(fp))
    assert not problems, (
        f"a stored choice differs from the record on this machine ({len(problems)} paths; "
        f"only {ALLOWED} may differ, and floats within a relative {FLOAT_RTOL:g}):\n  "
        + "\n  ".join(problems[:20]))


def test_golden_run_is_repeatable(tmp_path):
    """Independent of the stored file, on every machine: two fits and two generations in this
    process give identical bytes (the contract on one platform)."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert _record(tmp_path / "a") == _record(tmp_path / "b")


def test_the_stored_members_are_the_record():
    """The stored fingerprint members reproduce the record's fingerprint hash (a pure
    computation, the same on every machine)."""
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    stored = json.loads(MEMBERS.read_text(encoding="utf-8"))
    assert stored["engine_version"] == golden["engine_version"]
    assert stored["fingerprint_hash"] == golden["fingerprint_hash"]
    assert members_hash(stored["members"]) == golden["fingerprint_hash"]


# -- the comparison, on the record doctored --------------------------------------------------
@functools.cache
def _stored_members() -> dict:
    return json.loads(MEMBERS.read_text(encoding="utf-8"))["members"]


def _doctored(change: Any) -> dict:
    m = copy.deepcopy(_stored_members())
    change(m)
    return m


def _nodes(m: dict) -> list:
    (ref,) = _node_arrays(m["manifest"])
    return m["arrays"][ref]["values"]


def _first_float_array(m: dict) -> list:
    return m["arrays"][next(r for r, a in sorted(m["arrays"].items())
                            if a["dtype"] == "float64" and a["values"]
                            and a["values"][0] != 0.0)]["values"]


def _set(m: dict, keys: tuple, value: Any) -> None:
    d = m
    for k in keys[:-1]:
        d = d[k]
    d[keys[-1]] = value


def _scale_first_float(m: dict, factor: float) -> None:
    v = _first_float_array(m)
    v[0] = v[0] * factor


def _node(i: int, value: int) -> Any:
    def change(m: dict) -> None:
        _nodes(m)[i] = value
    return change


def _drop_member(m: dict) -> None:
    del m["manifest"]["model"]["encodings"]["age"]["params"]["attenuation"]


def _shorter_array(m: dict) -> None:
    ref = next(r for r, a in sorted(m["arrays"].items()) if a["dtype"] == "float32")
    m["arrays"][ref]["values"] = m["arrays"][ref]["values"][:-1]


@pytest.mark.parametrize(("change", "agrees"), [
    (lambda m: None, True),
    (_node(21, 130), True),                                # the measured case: 129 -> 130
    (_node(21, 132), True),
    (_node(21, 133), False),
    (_node(21, 126), True),
    (_node(21, 60), False),                                # another split
    (lambda m: _scale_first_float(m, 1 + 1e-12), True),
    (lambda m: _scale_first_float(m, 1 + 1e-6), False),
    (lambda m: _set(m, ("manifest", "model", "marginals", "age", "kind"), "normal"), False),
    (lambda m: _set(m, ("manifest", "columns", 4, "logical_type"), "continuous"), False),
    (lambda m: _set(m, ("manifest", "model", "joint", "kind"), "gaussian_copula"), False),
    (_node(20, 3), False),                                 # the column of a split
    (_node(22, 2), False),                                 # a child
    (_node(1, 5), False),                                  # a leaf's threshold (-1)
    (_shorter_array, False),
    (_drop_member, False),
], ids=["unchanged", "threshold-129-130", "threshold-129-132", "threshold-129-133",
        "threshold-129-126", "threshold-129-60", "float-1e-12", "float-1e-6", "marginal-family",
        "column-kind", "joint-name", "node-column", "node-child", "leaf-threshold",
        "array-length", "missing-key"])
def test_stored_choices_differ(change: Any, agrees: bool) -> None:
    """Only a split's bin threshold (by at most 3 bins) and floats within 1e-9 relative may
    differ from the record; any other stored value, a missing member or an array of another length is a
    stored choice that differs."""
    assert (stored_choices_differ(_stored_members(), _doctored(change)) == []) == agrees


def test_a_differing_choice_names_its_path_and_both_values() -> None:
    got = _doctored(lambda m: _set(m, ("manifest", "model", "joint", "kind"), "gaussian_copula"))
    assert stored_choices_differ(_stored_members(), got) == [
        "manifest.model.joint.kind: 'chain_copula' in the record, 'gaussian_copula' here"]
