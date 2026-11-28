"""The ``.dfp`` container: a deterministic zip of JSON + ``.npy`` arrays + checksums.

Layout::

    manifest.json
    arrays/<name>.npy          numeric / fixed-width unicode arrays (never object dtype)
    targets/calibration.json
    targets/sealed.json
    diagnostics/<name>.json    optional
    checksums.sha256           "<sha256-hex>  <path>" for every other file

Loading order (fail closed): open zip -> path safety -> file allow-list -> bounded
decompression (per-member, total and ratio caps) -> checksums -> JSON parse -> version
compatibility -> manifest schema -> cross references -> seal hash -> ``.npy`` header checks.
Nothing in the archive is ever imported or executed; ``np.load`` runs with
``allow_pickle=False`` and only after the header's declared size matches the payload.

The checksums and the seal hash protect *integrity* (accidental corruption, partial edits),
not *authenticity*: anyone can rewrite a member and regenerate them.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import struct
import warnings
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from ectype._version import FORMAT_VERSION, __version__
from ectype.errors import (
    FingerprintError,
    IntegrityError,
    UnsupportedFeatureError,
    VersionError,
)
from ectype.fingerprint.features import unknown_features
from ectype.fingerprint.schema import (
    CALIBRATION_REF,
    SEALED_REF,
    Manifest,
    TargetSet,
    validate_lenient,
)

CHECKSUMS = "checksums.sha256"
MANIFEST = "manifest.json"
_ALLOWED_DIRS = ("arrays/", "targets/", "diagnostics/")
#: Hard decompression limits (zip-bomb defence). Every member is streamed and the read aborts
#: as soon as one of them is exceeded, whatever sizes the archive declares.
_MAX_MEMBER_BYTES = 1024**3            # one member, uncompressed
_MAX_TOTAL_BYTES = 2 * 1024**3         # all members together, uncompressed
_MAX_RATIO = 250                       # uncompressed / compressed, for members above ...
_RATIO_MIN_BYTES = 8 * 1024**2         # ... this size (small members compress arbitrarily)
_CHUNK = 1024**2
_MAX_MEMBERS = 100_000
_ZIP_DATE = (2000, 1, 1, 0, 0, 0)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(obj: Any) -> bytes:
    """Deterministic JSON encoding used for every JSON file in the container."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _array_bytes(arr: np.ndarray) -> bytes:
    if arr.dtype == object:
        raise FingerprintError("object-dtype arrays cannot be stored; use numeric or 'U' dtype")
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr), allow_pickle=False)
    return buf.getvalue()


def _check_member_name(name: str) -> None:
    p = PurePosixPath(name)
    if (
        name.startswith("/")
        or "\\" in name
        or ".." in p.parts
        or ":" in name
        or name.endswith("/")
    ):
        raise IntegrityError(f"unsafe path in fingerprint archive: {name!r}")
    if name in (MANIFEST, CHECKSUMS):
        return
    if not name.startswith(_ALLOWED_DIRS) or len(p.parts) != 2:
        raise IntegrityError(f"unexpected file in fingerprint archive: {name!r}")
    if name.startswith("arrays/") and not name.endswith(".npy"):
        raise IntegrityError(f"arrays must be .npy files: {name!r}")
    if name.startswith(("targets/", "diagnostics/")) and not name.endswith(".json"):
        raise IntegrityError(f"targets/diagnostics must be .json files: {name!r}")


def _parse_version(version: str) -> tuple[int, int]:
    parts = str(version).split(".")
    try:
        if len(parts) != 3:
            raise ValueError
        major, minor, _ = (int(x) for x in parts)
    except ValueError:
        raise VersionError(f"invalid fingerprint_version {version!r}") from None
    return major, minor


def _check_version(version: str) -> bool:
    """Refuse other major versions. Returns True when ``version`` is a *newer minor* version
    of the supported major (load permissively, warning about unknown fields)."""
    major, minor = _parse_version(version)
    s_major, s_minor = _parse_version(FORMAT_VERSION)
    if major != s_major:
        raise VersionError(
            f"fingerprint format {version} is not supported by this engine "
            f"(supports {s_major}.x); upgrade or downgrade ectype"
        )
    return minor > s_minor


def is_newer_minor(version: str) -> bool:
    """True for a same-major, newer-minor ``version`` (never raises)."""
    try:
        return _check_version(version)
    except VersionError:
        return False


@dataclass
class ContainerPayload:
    """Raw validated contents of a container (used by ``Fingerprint``)."""

    manifest: Manifest
    arrays: dict[str, np.ndarray] = field(default_factory=dict)       # key: "arrays/x.npy"
    calibration: TargetSet = field(default_factory=lambda: TargetSet(kind="calibration"))
    sealed_bytes: bytes = b""
    diagnostics: dict[str, Any] = field(default_factory=dict)          # key: "diagnostics/x.json"


def encode_sealed(sealed: TargetSet) -> bytes:
    return canonical_json(sealed.model_dump(mode="json"))


def write_container(payload: ContainerPayload, path: str | Path) -> Path:
    """Write a deterministic ``.dfp`` zip. Returns the path written."""
    files: dict[str, bytes] = {}
    for name, arr in payload.arrays.items():
        _check_member_name(name)
        files[name] = _array_bytes(np.asarray(arr))
    unreferenced = sorted(set(files) - referenced_arrays(payload.manifest))
    if unreferenced:
        raise IntegrityError(f"arrays not referenced by the manifest: {unreferenced[:10]}")
    files[payload.manifest.targets.calibration_ref] = canonical_json(
        payload.calibration.model_dump(mode="json")
    )
    files[payload.manifest.targets.sealed_ref] = payload.sealed_bytes
    for name, obj in payload.diagnostics.items():
        _check_member_name(name)
        files[name] = canonical_json(obj)
    files[MANIFEST] = canonical_json(payload.manifest.model_dump(mode="json"))
    _check_references(payload.manifest, set(files))

    lines = [f"{sha256_bytes(data)}  {name}" for name, data in sorted(files.items())]
    files[CHECKSUMS] = ("\n".join(lines) + "\n").encode("utf-8")

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=_ZIP_DATE)
            info.compress_type = _compress_type(files[name])
            info.external_attr = 0o644 << 16
            zf.writestr(info, files[name])
    tmp.replace(out)
    return out


def check_requires(raw_manifest: dict[str, Any]) -> None:
    """Refuse a manifest whose ``requires`` names a feature this engine does not know
    (ADR-0028), before anything else of it is read."""
    unknown = unknown_features(raw_manifest.get("requires"))
    if unknown is None:
        raise IntegrityError("manifest.json: requires must be a list of feature names")
    if not unknown:
        return
    prov = raw_manifest.get("provenance")
    engine = prov.get("engine_version") if isinstance(prov, dict) else None
    engine = engine if isinstance(engine, str) else None
    fmt = raw_manifest.get("fingerprint_version")
    fmt = fmt if isinstance(fmt, str) else None
    dataset = raw_manifest.get("dataset")
    name = dataset.get("name") if isinstance(dataset, dict) else None
    by = f"ectype {engine}" if engine else "a newer engine"
    raise UnsupportedFeatureError(
        f"this fingerprint requires feature(s) {', '.join(unknown)} that this engine "
        f"(ectype {__version__}, format {FORMAT_VERSION}) does not know; it was written by "
        f"{by} (format {fmt or 'unknown'}): read it with "
        f"{'that version' if engine else 'a newer engine'} or later",
        features=unknown, written_by=engine, format_version=fmt,
        name=name if isinstance(name, str) else None)


def read_header(path: str | os.PathLike[str]) -> dict[str, Any]:
    """The manifest of a ``.dfp`` as JSON, after the archive and checksum checks but without
    validating it: for describing a file this engine cannot load (``ectype inspect``)."""
    p = Path(path)
    if not p.is_file():
        raise FingerprintError(f"fingerprint file not found: {p}")
    _, data = _read_members(p)
    _verify_checksums(data)
    raw = _json(data[MANIFEST], MANIFEST)
    if not isinstance(raw, dict):
        raise IntegrityError("manifest.json must be a JSON object")
    return raw


def _verify_checksums(data: dict[str, bytes]) -> None:
    expected: dict[str, str] = {}
    try:
        checksum_text = data[CHECKSUMS].decode("utf-8")
    except UnicodeDecodeError:
        raise IntegrityError("checksums.sha256 is not UTF-8") from None
    for line in checksum_text.splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        if not name or len(digest) != 64:
            raise IntegrityError(f"malformed checksum line: {line!r}")
        expected[name] = digest
    actual_names = set(data) - {CHECKSUMS}
    if set(expected) != actual_names:
        extra = sorted(actual_names - set(expected))
        absent = sorted(set(expected) - actual_names)
        raise IntegrityError(f"checksum list mismatch (unlisted: {extra}, missing: {absent})")
    for name, digest in expected.items():
        if sha256_bytes(data[name]) != digest:
            raise IntegrityError(f"checksum mismatch for {name}: file was modified")


def _array_paths(obj: Any) -> set[str]:
    found: set[str] = set()

    def walk(x: Any) -> None:
        if isinstance(x, str):
            if x.startswith("arrays/") and x.endswith(".npy"):
                found.add(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list | tuple):
            for v in x:
                walk(v)

    walk(obj)
    return found


def referenced_arrays(manifest: Manifest) -> set[str]:
    """Every ``arrays/*.npy`` path the manifest mentions (model specs and free-form sections
    such as ``temporal``)."""
    found: set[str] = set()

    def walk(obj: Any) -> None:
        if isinstance(obj, str):
            if obj.startswith("arrays/") and obj.endswith(".npy"):
                found.add(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list | tuple):
            for v in obj:
                walk(v)

    walk(manifest.model_dump(mode="json"))
    return found


def _check_references(manifest: Manifest, present: set[str]) -> None:
    refs: list[str] = [manifest.targets.calibration_ref, manifest.targets.sealed_ref]
    m = manifest.model
    specs = list(m.marginals.values()) + list(m.encodings.values()) + list(
        m.conditional.values()) + list(m.missingness.values()) + list(m.identifiers.values()) \
        + list(m.stand_ins.values())
    if m.joint is not None:
        specs.append(m.joint)
    for spec in specs:
        refs.extend(spec.arrays.values())
    for group in m.entities:
        refs.append(group.keys)
        for attr in group.attributes:
            refs.extend((attr.values, attr.state))
            refs.extend(r for r in (attr.rest_levels, attr.rest_probs) if r is not None)
        if group.anchor is not None:
            refs.extend((group.anchor.values, group.anchor.state))
    missing = sorted(r for r in refs if r not in present)
    if missing:
        raise IntegrityError(f"manifest references missing files: {missing}")


def _compress_type(data: bytes) -> int:
    """``ZIP_DEFLATED``, unless the member is large and so compressible that ``read_container``
    would refuse it as a possible zip bomb (ratio cap ``_MAX_RATIO`` above
    ``_RATIO_MIN_BYTES``, e.g. a big identity correlation): such a member is stored
    uncompressed, so the writer never produces a file the reader refuses. Half the cap is used
    as the margin; the deflate settings are those ``zipfile`` uses."""
    if len(data) <= _RATIO_MIN_BYTES:
        return zipfile.ZIP_DEFLATED
    co = zlib.compressobj(zlib.Z_DEFAULT_COMPRESSION, zlib.DEFLATED, -15)
    size = len(co.compress(data)) + len(co.flush())
    if len(data) > (_MAX_RATIO // 2) * max(size, 1):
        return zipfile.ZIP_STORED
    return zipfile.ZIP_DEFLATED


def _read_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, budget: int,
                 archive_bytes: int) -> bytes:
    """Stream one member under hard limits (never trusts the declared sizes)."""
    limit = min(_MAX_MEMBER_BYTES, budget)
    compressed = max(1, min(info.compress_size, archive_bytes))
    buf = bytearray()
    with zf.open(info, "r") as fh:
        while True:
            chunk = fh.read(_CHUNK)
            if not chunk:
                break
            buf += chunk
            n = len(buf)
            if n > info.file_size:
                raise IntegrityError(
                    f"member {info.filename} inflates beyond its declared size")
            if n > limit:
                raise IntegrityError(f"member too large: {info.filename}")
            if n > _RATIO_MIN_BYTES and n > _MAX_RATIO * compressed:
                raise IntegrityError(
                    f"member {info.filename} exceeds the maximum compression ratio "
                    f"({_MAX_RATIO}:1); refusing a possible zip bomb")
    if len(buf) != info.file_size:
        raise IntegrityError(f"member {info.filename} is shorter than its declared size")
    return bytes(buf)


_ZIP_ERRORS = (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, EOFError,
               NotImplementedError, RuntimeError, ValueError, OSError, struct.error)


def _read_members(p: Path) -> tuple[list[str], dict[str, bytes]]:
    try:
        archive_bytes = p.stat().st_size
        with zipfile.ZipFile(p, "r") as zf:
            infos = zf.infolist()
            if len(infos) > _MAX_MEMBERS:
                raise IntegrityError("fingerprint archive has too many members")
            names = []
            declared = 0
            for info in infos:
                _check_member_name(info.filename)
                if info.file_size > _MAX_MEMBER_BYTES:
                    raise IntegrityError(f"member too large: {info.filename}")
                declared += info.file_size
                names.append(info.filename)
            if declared > _MAX_TOTAL_BYTES:
                raise IntegrityError("fingerprint archive is too large when decompressed")
            if len(set(names)) != len(names):
                raise IntegrityError("duplicate members in fingerprint archive")
            if CHECKSUMS not in names or MANIFEST not in names:
                raise IntegrityError(
                    "fingerprint archive lacks manifest.json or checksums.sha256")
            data: dict[str, bytes] = {}
            total = 0
            for info in infos:
                raw = _read_member(zf, info, _MAX_TOTAL_BYTES - total, archive_bytes)
                total += len(raw)
                data[info.filename] = raw
    except FingerprintError:
        raise
    except _ZIP_ERRORS as e:
        hint = ""
        if isinstance(e, zipfile.BadZipFile):
            hint = (" (if this is a data table, fit it first: "
                    "`ectype profile <table> -o <name>.dfp`, or `ectype.fit(...)` in Python)")
        raise IntegrityError(f"{p} is not a valid fingerprint archive: "
                             f"{type(e).__name__}: {e}{hint}") from None
    return names, data


def _json(data: bytes, name: str) -> Any:
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
        raise IntegrityError(f"{name} is not valid JSON: {e}") from None


def _load_npy(name: str, raw: bytes) -> np.ndarray:
    """Validate the ``.npy`` header before allocating anything, then load."""
    from numpy.lib import format as npf

    fh = io.BytesIO(raw)
    try:
        version = npf.read_magic(fh)
        if version == (1, 0):
            shape, fortran, dtype = npf.read_array_header_1_0(fh)
        elif version == (2, 0):
            shape, fortran, dtype = npf.read_array_header_2_0(fh)
        else:
            raise ValueError(f"unsupported .npy version {version}")
    except (ValueError, TypeError, SyntaxError, struct.error, EOFError) as e:
        raise IntegrityError(f"array {name} could not be loaded safely: invalid .npy header: "
                             f"{e}") from None
    if dtype.hasobject:
        raise IntegrityError(f"array {name} could not be loaded safely: object dtype")
    count = 1
    for d in shape:
        if not isinstance(d, int) or d < 0:
            raise IntegrityError(f"array {name} has an invalid shape {shape!r}")
        count *= d
    payload = len(raw) - fh.tell()
    if count * dtype.itemsize != payload:
        raise IntegrityError(
            f"array {name}: header declares shape {shape} of {dtype} "
            f"({count * dtype.itemsize} bytes) but the payload has {payload} bytes")
    try:
        return np.load(io.BytesIO(raw), allow_pickle=False)
    except ValueError as e:
        raise IntegrityError(f"array {name} could not be loaded safely: {e}") from None


def read_container(path: str | os.PathLike[str]) -> ContainerPayload:
    """Load and fully validate a ``.dfp`` container. Raises on any integrity problem."""
    p = Path(path)
    if not p.is_file():
        raise FingerprintError(f"fingerprint file not found: {p}")
    names, data = _read_members(p)
    _verify_checksums(data)

    raw_manifest = _json(data[MANIFEST], MANIFEST)
    if not isinstance(raw_manifest, dict):
        raise IntegrityError("manifest.json must be a JSON object")
    lenient = _check_version(str(raw_manifest.get("fingerprint_version", "")))
    check_requires(raw_manifest)
    # the arrays the manifest refers to as written, before unknown fields are dropped
    written_refs = _array_paths(raw_manifest) if lenient else set()
    manifest = validate_lenient(Manifest, copy.deepcopy(raw_manifest), lenient=lenient,
                                what="manifest.json")
    targets = manifest.targets
    if targets.calibration_ref != CALIBRATION_REF or targets.sealed_ref != SEALED_REF:
        raise IntegrityError(
            f"target references must be {CALIBRATION_REF!r} and {SEALED_REF!r}")
    _check_references(manifest, set(data))

    sealed_bytes = data[targets.sealed_ref]
    if sha256_bytes(sealed_bytes) != targets.seal_hash:
        raise IntegrityError("sealed targets do not match the seal hash committed at fit time")
    sealed_raw = _json(sealed_bytes, SEALED_REF)
    if not isinstance(sealed_raw, dict) or sealed_raw.get("kind") != "sealed":
        raise IntegrityError(f"{SEALED_REF} is not a sealed target set")

    cal_raw = _json(data[targets.calibration_ref], CALIBRATION_REF)
    calibration = validate_lenient(TargetSet, cal_raw, lenient=lenient, what=CALIBRATION_REF)
    if calibration.kind != "calibration":
        raise IntegrityError(f"{CALIBRATION_REF} is not a calibration target set")

    array_names = [n for n in names if n.startswith("arrays/")]
    unreferenced = sorted(set(array_names) - referenced_arrays(manifest))
    # an array that only a dropped field referred to goes with that field (ADR-0028)
    dropped = [n for n in unreferenced if n in written_refs]
    if dropped:
        warnings.warn(f"manifest.json: skipping {len(dropped)} array(s) used only by the "
                      f"unknown field(s) dropped above", UserWarning, stacklevel=2)
        array_names = [n for n in array_names if n not in set(dropped)]
        unreferenced = [n for n in unreferenced if n not in set(dropped)]
    if unreferenced:
        raise IntegrityError("archive contains arrays the manifest does not reference: "
                             f"{unreferenced[:10]}")
    arrays = {name: _load_npy(name, data[name]) for name in array_names}
    diagnostics = {n: _json(data[n], n) for n in names if n.startswith("diagnostics/")}
    return ContainerPayload(manifest=manifest, arrays=arrays, calibration=calibration,
                            sealed_bytes=sealed_bytes, diagnostics=diagnostics)
