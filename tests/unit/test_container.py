from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest

from ectype.errors import FingerprintError, IntegrityError, VersionError
from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.schema import (
    ColumnSchema,
    DatasetInfo,
    DisclosurePolicySpec,
    Manifest,
    ModelSpec,
    Target,
    TargetSet,
    TargetsSection,
    manifest_json_schema,
)
from ectype.types import LogicalType


def make_fp() -> Fingerprint:
    store = ArrayStore()
    ref = store.put("age_q", np.linspace(0, 1, 11))
    cats = store.put("region_cats", np.array(["n", "s", "e"]))
    m = Manifest(
        dataset=DatasetInfo(name="t", source_records=100, source_columns=2),
        columns=[
            ColumnSchema(name="age", logical_type=LogicalType.CONTINUOUS, physical_dtype="Float64"),
            ColumnSchema(name="region", logical_type=LogicalType.CATEGORICAL, physical_dtype="String"),
        ],
        disclosure_policy=DisclosurePolicySpec(),
        targets=TargetsSection(seal_hash="0" * 64),
    )
    m.model.marginals["age"] = ModelSpec(kind="empirical", params={"lo": 0.0}, arrays={"q": ref})
    m.model.marginals["region"] = ModelSpec(kind="categorical", arrays={"categories": cats})
    cal = TargetSet(kind="calibration", targets=[
        Target(id="t1", metric="univariate.mean", columns=["age"], value=0.5, family="univariate.mean")])
    sealed = TargetSet(kind="sealed", targets=[
        Target(id="t2", metric="bivariate.spearman", columns=["age", "region"], value=0.1,
               family="bivariate.spearman")])
    return Fingerprint.build(m, store, cal, sealed, diagnostics={"fit": {"ok": True}})


def test_roundtrip(tmp_path):
    fp = make_fp()
    p = fp.save(tmp_path / "x.dfp")
    fp2 = Fingerprint.load(p)
    assert fp2.content_hash() == fp.content_hash()
    assert fp2.open_seal().targets[0].id == "t2"
    np.testing.assert_array_equal(fp2.arrays.get(ArrayStore.ref("region_cats")), ["n", "s", "e"])
    assert fp2.diagnostics["fit"] == {"ok": True}


def test_deterministic_bytes(tmp_path):
    fp = make_fp()
    a = fp.save(tmp_path / "a.dfp").read_bytes()
    b = fp.save(tmp_path / "b.dfp").read_bytes()
    assert a == b


def _rewrite(src, dst, mutate):
    with zipfile.ZipFile(src) as zf:
        files = {n: zf.read(n) for n in zf.namelist()}
    mutate(files)
    with zipfile.ZipFile(dst, "w") as zf:
        for n, d in files.items():
            zf.writestr(n, d)


def test_tamper_detected(tmp_path):
    p = make_fp().save(tmp_path / "x.dfp")

    def flip(files):
        files["targets/calibration.json"] = files["targets/calibration.json"].replace(b"0.5", b"0.6")

    _rewrite(p, tmp_path / "bad.dfp", flip)
    with pytest.raises(IntegrityError, match="checksum mismatch"):
        Fingerprint.load(tmp_path / "bad.dfp")


@pytest.mark.parametrize("name", ["../evil.json", "arrays/x.pkl", "evil.py", "arrays/sub/x.npy"])
def test_unsafe_members_rejected(tmp_path, name):
    p = make_fp().save(tmp_path / "x.dfp")
    _rewrite(p, tmp_path / "bad.dfp", lambda f: f.__setitem__(name, b"x"))
    with pytest.raises(IntegrityError):
        Fingerprint.load(tmp_path / "bad.dfp")


def test_pickled_array_rejected(tmp_path):
    p = make_fp().save(tmp_path / "x.dfp")
    buf = io.BytesIO()
    np.save(buf, np.array([{"a": 1}], dtype=object), allow_pickle=True)

    def put(files):
        files[ArrayStore.ref("age_q")] = buf.getvalue()
        lines = [ln for ln in files["checksums.sha256"].decode().splitlines() if "age_q" not in ln]
        import hashlib
        lines.append(f"{hashlib.sha256(buf.getvalue()).hexdigest()}  {ArrayStore.ref('age_q')}")
        files["checksums.sha256"] = ("\n".join(lines) + "\n").encode()

    _rewrite(p, tmp_path / "bad.dfp", put)
    with pytest.raises(IntegrityError, match="safely"):
        Fingerprint.load(tmp_path / "bad.dfp")


def test_major_version_rejected(tmp_path):
    p = make_fp().save(tmp_path / "x.dfp")

    def bump(files):
        m = json.loads(files["manifest.json"])
        m["fingerprint_version"] = "9.0.0"
        data = json.dumps(m).encode()
        files["manifest.json"] = data
        import hashlib
        lines = [ln for ln in files["checksums.sha256"].decode().splitlines()
                 if not ln.endswith("manifest.json")]
        lines.append(f"{hashlib.sha256(data).hexdigest()}  manifest.json")
        files["checksums.sha256"] = ("\n".join(lines) + "\n").encode()

    _rewrite(p, tmp_path / "bad.dfp", bump)
    with pytest.raises(VersionError):
        Fingerprint.load(tmp_path / "bad.dfp")


def test_missing_file_and_not_zip(tmp_path):
    with pytest.raises(FingerprintError):
        Fingerprint.load(tmp_path / "nope.dfp")
    (tmp_path / "junk.dfp").write_bytes(b"not a zip")
    with pytest.raises(IntegrityError):
        Fingerprint.load(tmp_path / "junk.dfp")


def test_json_schema_exports():
    s = manifest_json_schema()
    assert s["title"].startswith("ectype")
    assert "columns" in s["properties"]


def test_confirm_constraint():
    from ectype.fingerprint.schema import SuggestedConstraint

    fp = make_fp()
    fp.manifest.constraints.suggested.append(SuggestedConstraint(
        id="c1", expression="age >= 0", family="bound", support=100, confidence=0.9))
    fp2 = fp.confirm_constraint("c1")
    assert [c.id for c in fp2.manifest.constraints.confirmed] == ["c1"]
    assert fp.manifest.constraints.confirmed == []


# ---------------------------------------------------------------------------------------------
# Review regressions (format review)
# ---------------------------------------------------------------------------------------------


def _members(path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as zf:
        return {n: zf.read(n) for n in zf.namelist()}


def _write_members(path, files: dict[str, bytes], compression=zipfile.ZIP_DEFLATED):
    """Write ``files`` with a freshly regenerated checksum list (what an attacker can do)."""
    import hashlib

    files = {k: v for k, v in files.items() if k != "checksums.sha256"}
    lines = [f"{hashlib.sha256(d).hexdigest()}  {n}" for n, d in sorted(files.items())]
    files["checksums.sha256"] = ("\n".join(lines) + "\n").encode()
    with zipfile.ZipFile(path, "w", compression) as zf:
        for n in sorted(files):
            zf.writestr(n, files[n])
    return path


def _with_manifest(files, edit):
    m = json.loads(files["manifest.json"])
    edit(m)
    out = dict(files)
    out["manifest.json"] = json.dumps(m).encode()
    return out


# finding 1: ArrayStore refs are injective and put() never overwrites -----------------------


def test_arraystore_refs_are_injective():
    names = ["marginal.a b", "marginal.a_b", "price($)", "price___", "x/y", "x_y", "é", "_"]
    refs = [ArrayStore.ref(n) for n in names]
    assert len(set(refs)) == len(refs)
    for r in refs:
        assert r.startswith("arrays/") and r.endswith(".npy") and "/" not in r[7:]
    assert ArrayStore.ref("same") == ArrayStore.ref("same")            # deterministic
    assert len(ArrayStore.ref("n" * 1000)) < 140                         # length-capped


def test_arraystore_put_never_overwrites_a_different_array():
    store = ArrayStore()
    r1 = store.put("a b", np.array([1.0, 2.0]))
    r2 = store.put("a_b", np.array([9.0]))
    assert r1 != r2
    np.testing.assert_array_equal(store.get(r1), [1.0, 2.0])
    assert store.put("a b", np.array([1.0, 2.0])) == r1                 # identical: same ref
    r3 = store.put("a b", np.array([3.0]))                              # different: new ref
    assert r3 != r1
    np.testing.assert_array_equal(store.get(r1), [1.0, 2.0])
    np.testing.assert_array_equal(store.get(r3), [3.0])


def test_colliding_column_names_keep_their_own_arrays():
    import polars as pl

    from ectype.generation.generator import generate
    from ectype.profiler import Profiler

    rng = np.random.default_rng(0)
    df = pl.DataFrame({"a b": rng.choice(["red", "green", "blue"], 600),
                       "a_b": rng.choice(["cat", "dog", "emu"], 600)})
    fp = Profiler(seed=0).fit(df)
    out = generate(fp, 500, seed=1)
    assert set(out["a b"].unique().to_list()) <= {"red", "green", "blue"}
    assert set(out["a_b"].unique().to_list()) <= {"cat", "dog", "emu"}


def test_unreferenced_arrays_are_not_saved(tmp_path):
    fp = make_fp()
    fp.arrays.put("orphan", np.arange(3))
    p = fp.save(tmp_path / "x.dfp")
    assert not any("orphan" in n for n in _members(p))
    assert Fingerprint.load(p).content_hash() == fp.content_hash()


# finding 3: zip bombs ----------------------------------------------------------------------


def test_zip_bomb_by_ratio_is_refused(tmp_path):
    p = tmp_path / "bomb.dfp"
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", b"{}")
        zf.writestr("checksums.sha256", b"")
        zf.writestr("arrays/a.npy", b"\0" * (40 * 1024**2))
    with pytest.raises(IntegrityError, match="compression ratio"):
        Fingerprint.load(p)


def test_member_lying_about_its_size_is_refused(tmp_path):
    import struct

    p = tmp_path / "lie.dfp"
    name = b"arrays/x.npy"
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", b"{}")
        zf.writestr("checksums.sha256", b"")
        zf.writestr(name.decode(), b"\0" * (4 * 1024**2))
    raw = bytearray(p.read_bytes())
    for sig, name_off, size_off, len_off in ((b"PK\x03\x04", 30, 22, 26),
                                             (b"PK\x01\x02", 46, 24, 28)):
        i = 0
        while (i := raw.find(sig, i)) >= 0:
            nlen = struct.unpack_from("<H", raw, i + len_off)[0]
            if raw[i + name_off:i + name_off + nlen] == name:
                struct.pack_into("<I", raw, i + size_off, 10)
            i += 4
    p.write_bytes(bytes(raw))
    with pytest.raises(IntegrityError):
        Fingerprint.load(p)


def test_total_and_member_caps(tmp_path, monkeypatch):
    from ectype.fingerprint import container

    p = make_fp().save(tmp_path / "x.dfp")
    monkeypatch.setattr(container, "_MAX_TOTAL_BYTES", 600)
    with pytest.raises(IntegrityError, match="too large"):
        Fingerprint.load(p)
    monkeypatch.setattr(container, "_MAX_TOTAL_BYTES", 2 * 1024**3)
    monkeypatch.setattr(container, "_MAX_MEMBER_BYTES", 100)
    with pytest.raises(IntegrityError, match="too large"):
        Fingerprint.load(p)


def test_corrupt_deflate_stream_is_an_integrity_error(tmp_path):
    p = make_fp().save(tmp_path / "x.dfp")
    raw = bytearray(p.read_bytes())
    with zipfile.ZipFile(p) as zf:
        info = zf.getinfo("manifest.json")
    start = info.header_offset + 30 + len(info.filename) + len(info.extra)
    for k in range(start + 2, start + min(info.compress_size, 40)):
        raw[k] ^= 0xFF
    (tmp_path / "bad.dfp").write_bytes(bytes(raw))
    with pytest.raises(IntegrityError):
        Fingerprint.load(tmp_path / "bad.dfp")


# finding 4: .npy headers are checked before allocation; only referenced arrays load ----------


def _npy_header(shape) -> bytes:
    from numpy.lib import format as npf

    b = io.BytesIO()
    npf.write_array_header_1_0(b, {"descr": "<f8", "fortran_order": False, "shape": shape})
    return b.getvalue()


@pytest.mark.parametrize("shape", [(50_000_000,), (10**13,)])
def test_npy_header_declaring_huge_shape_is_refused(tmp_path, shape):
    p = make_fp().save(tmp_path / "x.dfp")
    files = _members(p)
    files[ArrayStore.ref("age_q")] = _npy_header(shape)
    with pytest.raises(IntegrityError, match="header declares"):
        Fingerprint.load(_write_members(tmp_path / "bad.dfp", files))


def test_unreferenced_array_member_is_refused(tmp_path):
    p = make_fp().save(tmp_path / "x.dfp")
    files = _members(p)
    buf = io.BytesIO()
    np.save(buf, np.arange(3.0))
    files["arrays/evil.npy"] = buf.getvalue()
    with pytest.raises(IntegrityError, match="does not reference"):
        Fingerprint.load(_write_members(tmp_path / "bad.dfp", files))


def test_truncated_npy_payload_is_refused(tmp_path):
    p = make_fp().save(tmp_path / "x.dfp")
    files = _members(p)
    ref = ArrayStore.ref("age_q")
    files[ref] = files[ref][:-8]
    with pytest.raises(IntegrityError, match="header declares"):
        Fingerprint.load(_write_members(tmp_path / "bad.dfp", files))


# finding 6: canonical target paths and kinds -------------------------------------------------


def test_calibration_ref_cannot_point_at_sealed_targets(tmp_path):
    p = make_fp().save(tmp_path / "x.dfp")
    files = _with_manifest(_members(p), lambda m: m["targets"].__setitem__(
        "calibration_ref", "targets/sealed.json"))
    with pytest.raises(FingerprintError):
        Fingerprint.load(_write_members(tmp_path / "bad.dfp", files))


def test_target_set_kinds_must_match_their_files(tmp_path):
    p = make_fp().save(tmp_path / "x.dfp")
    files = _members(p)
    cal = json.loads(files["targets/calibration.json"])
    cal["kind"] = "sealed"
    files["targets/calibration.json"] = json.dumps(cal).encode()
    with pytest.raises(IntegrityError, match="not a calibration target set"):
        Fingerprint.load(_write_members(tmp_path / "bad.dfp", files))


def test_open_seal_checks_kind():
    import hashlib

    from ectype.fingerprint.container import encode_sealed

    fp = make_fp()
    bogus = encode_sealed(TargetSet(kind="calibration"))
    fp._sealed_bytes = bogus
    fp.manifest.targets.seal_hash = hashlib.sha256(bogus).hexdigest()
    with pytest.raises(IntegrityError, match="not a sealed target set"):
        fp.open_seal()


# finding 8: newer minor versions load with warnings; newer majors are refused ----------------


def _newer_minor() -> str:
    from ectype._version import FORMAT_VERSION

    major, minor, _ = FORMAT_VERSION.split(".")
    return f"{major}.{int(minor) + 1}.0"


@pytest.mark.parametrize("where", ["top", "column", "targets", "calibration_target"])
def test_newer_minor_version_unknown_fields_warn(tmp_path, where):
    p = make_fp().save(tmp_path / "x.dfp")

    def edit(m):
        m["fingerprint_version"] = _newer_minor()
        if where == "top":
            m["new_minor_section"] = {"x": 1}
        elif where == "column":
            m["columns"][0]["new_minor_field"] = 1
        elif where == "targets":
            m["targets"]["new_minor_field"] = 1

    files = _with_manifest(_members(p), edit)
    if where == "calibration_target":
        cal = json.loads(files["targets/calibration.json"])
        cal["targets"][0]["new_minor_field"] = [1, 2]
        files["targets/calibration.json"] = json.dumps(cal).encode()
    with pytest.warns(UserWarning, match="newer minor format version"):
        fp = Fingerprint.load(_write_members(tmp_path / "minor.dfp", files))
    assert fp.manifest.column_names == ["age", "region"]
    assert fp.open_seal().targets[0].id == "t2"


def test_unknown_field_in_current_version_is_still_rejected(tmp_path):
    p = make_fp().save(tmp_path / "x.dfp")
    files = _with_manifest(_members(p), lambda m: m.__setitem__("new_minor_section", 1))
    with pytest.raises(FingerprintError, match="schema validation"):
        Fingerprint.load(_write_members(tmp_path / "bad.dfp", files))


def test_newer_minor_still_fails_on_real_schema_errors(tmp_path):
    p = make_fp().save(tmp_path / "x.dfp")

    def edit(m):
        m["fingerprint_version"] = _newer_minor()
        m["dataset"]["source_records"] = -5

    files = _with_manifest(_members(p), edit)
    with pytest.raises(FingerprintError, match="schema validation"):
        Fingerprint.load(_write_members(tmp_path / "bad.dfp", files))


@pytest.mark.parametrize("version", ["9.0.0", "1.0.0", "0.x.0", "0.2"])
def test_other_major_or_malformed_versions_rejected(tmp_path, version):
    p = make_fp().save(tmp_path / "x.dfp")
    files = _with_manifest(_members(p), lambda m: m.__setitem__("fingerprint_version", version))
    with pytest.raises(VersionError):
        Fingerprint.load(_write_members(tmp_path / "bad.dfp", files))


def test_previous_minor_version_loads_without_warnings(tmp_path):
    import warnings

    p = make_fp().save(tmp_path / "x.dfp")
    files = _with_manifest(_members(p), lambda m: m.__setitem__("fingerprint_version", "0.1.0"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Fingerprint.load(_write_members(tmp_path / "old.dfp", files))
