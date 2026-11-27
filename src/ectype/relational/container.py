"""The ``.dfpr`` relational container: a deterministic zip of per-table ``.dfp`` fingerprints.

Layout::

    relational.json            the relational section (schema, relationships, targets)
    tables/<name>.dfp          one complete single-table fingerprint per table
    checksums.sha256           "<sha256-hex>  <path>" for every other file

Loading fails closed, like ``.dfp``: path safety -> file allow-list -> size limits ->
checksums -> JSON parse -> section schema -> version -> table set matches the schema -> each
inner ``.dfp`` loaded with :meth:`Fingerprint.load` (its own checksums, schema and seal hash)
from a temporary file -> each table's content hash matches the one committed in
``relational.json``. Nothing is imported or executed.
"""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from pydantic import ValidationError

from ectype.errors import FingerprintError, IntegrityError, VersionError
from ectype.fingerprint.container import canonical_json, sha256_bytes
from ectype.fingerprint.core import Fingerprint
from ectype.relational.fit import (
    RELATIONAL_FORMAT_VERSION,
    RelationalFingerprint,
    RelationalSection,
)

RELATIONAL = "relational.json"
CHECKSUMS = "checksums.sha256"
_TABLES = "tables/"
_MAX_MEMBER_BYTES = 4 * 1024**3
_MAX_MEMBERS = 10_000
_ZIP_DATE = (2000, 1, 1, 0, 0, 0)


def _check_member_name(name: str) -> None:
    p = PurePosixPath(name)
    if (name.startswith("/") or "\\" in name or ".." in p.parts or ":" in name
            or name.endswith("/")):
        raise IntegrityError(f"unsafe path in relational archive: {name!r}")
    if name in (RELATIONAL, CHECKSUMS):
        return
    if not name.startswith(_TABLES) or len(p.parts) != 2 or not name.endswith(".dfp"):
        raise IntegrityError(f"unexpected file in relational archive: {name!r}")


def _check_version(version: str) -> None:
    try:
        major = int(str(version).split(".")[0])
    except ValueError:
        raise VersionError(f"invalid relational format version {version!r}") from None
    if major != int(RELATIONAL_FORMAT_VERSION.split(".")[0]):
        raise VersionError(f"relational format {version} is not supported by this engine "
                           f"(supports {RELATIONAL_FORMAT_VERSION.split('.')[0]}.x)")


def write_relational(rfp: RelationalFingerprint, path: str | Path) -> Path:
    """Write a deterministic ``.dfpr``. Returns the path written."""
    files: dict[str, bytes] = {}
    section = rfp.section.model_copy(deep=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name in section.schema_.tables:
            fp = rfp.fingerprints[name]
            section.tables[name] = section.tables[name].model_copy(
                update={"content_hash": fp.content_hash()})
            p = fp.save(Path(tmp) / f"{name}.dfp")
            files[f"{_TABLES}{name}.dfp"] = p.read_bytes()
    files[RELATIONAL] = canonical_json(section.model_dump(mode="json", by_alias=True))
    for n in files:
        _check_member_name(n)
    lines = [f"{sha256_bytes(data)}  {n}" for n, data in sorted(files.items())]
    files[CHECKSUMS] = ("\n".join(lines) + "\n").encode("utf-8")

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_suffix(out.suffix + ".tmp")
    with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for n in sorted(files):
            info = zipfile.ZipInfo(n, date_time=_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, files[n])
    tmp_out.replace(out)
    return out


def _check_consistency(section: RelationalSection) -> None:
    """Cross-check the parts of ``relational.json`` that must agree with each other.

    Checksums only prove the archive was not modified after writing; a section written (or
    re-signed) with contradictory parts would otherwise load and generate tables that break
    referential integrity. Raises :class:`IntegrityError` on any disagreement.
    """
    from ectype.relational.schema import count_column

    schema = section.schema_
    rels = schema.relationships
    for table, info in section.tables.items():
        if info.primary_key != schema.tables[table]:
            raise IntegrityError(f"table {table!r}: primary key {info.primary_key!r} does not "
                                 f"match the schema's {schema.tables[table]!r}")
        parents = [r for r in rels if r.child == table]
        if len(parents) > 1:
            raise IntegrityError(f"table {table!r} has several parents; the relational "
                                 f"generator supports one parent per table")
        expected_fks = {r.child_fk: r.parent for r in parents}
        if dict(info.foreign_keys) != expected_fks:
            raise IntegrityError(f"table {table!r}: foreign keys {dict(info.foreign_keys)} do "
                                 f"not match the schema relationships {expected_fks}")
        for fk in info.foreign_keys:
            if fk not in info.columns:
                raise IntegrityError(f"table {table!r}: foreign key {fk!r} is not one of its "
                                     f"columns")
        if info.primary_key not in info.columns:
            raise IntegrityError(f"table {table!r}: primary key {info.primary_key!r} is not "
                                 f"one of its columns")
        expected_counts = [count_column(r.child) for r in rels if r.parent == table]
        if sorted(info.count_columns) != sorted(expected_counts):
            raise IntegrityError(f"table {table!r}: count columns {info.count_columns} do not "
                                 f"match its child relationships")
    fitted = [f.relationship for f in section.relationships]
    if sorted(r.key for r in fitted) != sorted(r.key for r in rels):
        raise IntegrityError("fitted relationships "
                             f"{sorted(r.key for r in fitted)} do not match the schema "
                             f"relationships {sorted(r.key for r in rels)}")
    for f in section.relationships:
        if f.count_column != count_column(f.relationship.child):
            raise IntegrityError(f"relationship {f.relationship.key}: count column "
                                 f"{f.count_column!r} is not the expected "
                                 f"{count_column(f.relationship.child)!r}")


def read_relational(path: str | os.PathLike[str]) -> RelationalFingerprint:
    """Load and fully validate a ``.dfpr``. Raises on any integrity problem."""
    p = Path(path)
    if not p.is_file():
        raise FingerprintError(f"relational fingerprint not found: {p}")
    try:
        zf = zipfile.ZipFile(p, "r")
    except zipfile.BadZipFile as e:
        raise IntegrityError(f"{p} is not a valid relational archive: {e}") from None
    with zf:
        infos = zf.infolist()
        if len(infos) > _MAX_MEMBERS:
            raise IntegrityError("relational archive has too many members")
        names = []
        for info in infos:
            _check_member_name(info.filename)
            if info.file_size > _MAX_MEMBER_BYTES:
                raise IntegrityError(f"member too large: {info.filename}")
            names.append(info.filename)
        if len(set(names)) != len(names):
            raise IntegrityError("duplicate members in relational archive")
        if CHECKSUMS not in names or RELATIONAL not in names:
            raise IntegrityError("relational archive lacks relational.json or checksums.sha256")
        data = {n: zf.read(n) for n in names}

    expected: dict[str, str] = {}
    for line in data[CHECKSUMS].decode("utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        if not name or len(digest) != 64:
            raise IntegrityError(f"malformed checksum line: {line!r}")
        expected[name] = digest
    actual = set(data) - {CHECKSUMS}
    if set(expected) != actual:
        raise IntegrityError(f"checksum list mismatch (unlisted: {sorted(actual - set(expected))}"
                             f", missing: {sorted(set(expected) - actual)})")
    for name, digest in expected.items():
        if sha256_bytes(data[name]) != digest:
            raise IntegrityError(f"checksum mismatch for {name}: file was modified")

    try:
        raw = json.loads(data[RELATIONAL])
    except json.JSONDecodeError as e:
        raise IntegrityError(f"relational.json is not valid JSON: {e}") from None
    if not isinstance(raw, dict) or raw.get("format") != "dfpr":
        raise FingerprintError("relational.json is not a dfpr section")
    _check_version(raw.get("version", ""))
    try:
        section = RelationalSection.model_validate(raw)
    except ValidationError as e:
        raise FingerprintError(f"relational.json failed schema validation:\n{e}") from None

    tables = set(section.schema_.tables)
    members = {n[len(_TABLES):-len(".dfp")] for n in data if n.startswith(_TABLES)}
    if members != tables or set(section.tables) != tables:
        raise IntegrityError(f"archive tables {sorted(members)} do not match the schema "
                             f"tables {sorted(tables)}")
    _check_consistency(section)
    fps: dict[str, Fingerprint] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in section.schema_.tables:
            fpath = Path(tmp) / f"{name}.dfp"
            fpath.write_bytes(data[f"{_TABLES}{name}.dfp"])
            fp = Fingerprint.load(fpath)
            if fp.content_hash() != section.tables[name].content_hash:
                raise IntegrityError(f"table {name!r}: fingerprint content does not match the "
                                     f"hash committed in relational.json")
            fps[name] = fp
    return RelationalFingerprint(section=section, fingerprints=fps)


__all__ = ["read_relational", "write_relational"]
