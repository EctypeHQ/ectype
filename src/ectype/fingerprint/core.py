"""The in-memory ``Fingerprint`` object.

A fingerprint holds the manifest, its arrays, the calibration targets and the *sealed* targets.
Sealed targets are deliberately hard to reach: they are stored as committed bytes and only
decoded by ``open_seal()``, which the validator calls. The calibrator receives a
``CalibrationView`` that has no route to them.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ectype.fingerprint.container import (
    ContainerPayload,
    canonical_json,
    encode_sealed,
    is_newer_minor,
    read_container,
    referenced_arrays,
    sha256_bytes,
    write_container,
)
from ectype.fingerprint.schema import (
    Manifest,
    ModelSpec,
    Target,
    TargetSet,
    validate_lenient,
)

_REF_HASH_CHARS = 12
_REF_NAME_CHARS = 96


class ArrayStore:
    """Named arrays referenced from model specs as ``arrays/<name>.npy``."""

    def __init__(self, arrays: dict[str, np.ndarray] | None = None) -> None:
        self._arrays: dict[str, np.ndarray] = dict(arrays or {})

    @staticmethod
    def ref(name: str) -> str:
        """The container path for logical array ``name``.

        Injective: a readable, sanitised (and length-capped) form of ``name`` plus a short
        hash of the *original* name, so ``"a b"`` and ``"a_b"`` never share a file.
        """
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)
        safe = safe[:_REF_NAME_CHARS]
        digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:_REF_HASH_CHARS]
        return f"arrays/{safe}-{digest}.npy"

    def put(self, name: str, arr: np.ndarray) -> str:
        """Store ``arr`` under ``name`` and return its ref.

        An existing entry is never overwritten: putting an identical array again returns the
        existing ref, and putting a *different* array under a ref that is already taken
        stores it under a fresh, suffixed ref instead (callers always use the returned ref).

        A text array is stored as wide as its own longest element (at least 1), nothing else:
        an array cut from a wider one would otherwise keep, in its dtype, the length of a value
        it no longer holds (ADR-0031, R6). An entry already in the store (an older file's wider
        array) is kept as it is and matches the same content put again.
        """
        a = np.asarray(arr)
        if a.dtype == object:
            a = a.astype(str)
        if a.dtype.kind == "U":
            width = max(1, int(np.char.str_len(a).max())) if a.size else 1
            if a.dtype.itemsize != 4 * width:
                a = a.astype(f"<U{width}")
        base = self.ref(name)
        ref, k = base, 0
        while ref in self._arrays:
            old = self._arrays[ref]
            if _same_array(old, a) or (old.dtype.kind == "U" and old.dtype != a.dtype
                                       and old.shape == a.shape and np.array_equal(old, a)):
                return ref
            k += 1
            ref = f"{base.removesuffix('.npy')}-{k}.npy"
        self._arrays[ref] = a
        return ref

    def get(self, ref: str) -> np.ndarray:
        return self._arrays[ref]

    def __contains__(self, ref: object) -> bool:
        return ref in self._arrays

    def as_dict(self) -> dict[str, np.ndarray]:
        return dict(self._arrays)

    def subset(self, refs: set[str]) -> ArrayStore:
        return ArrayStore({k: v for k, v in self._arrays.items() if k in refs})


def _same_array(a: np.ndarray, b: np.ndarray) -> bool:
    return (a.dtype == b.dtype and a.shape == b.shape
            and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


@dataclass
class CalibrationView:
    """What calibration may see: the model and calibration targets. Never sealed targets."""

    manifest: Manifest
    arrays: ArrayStore
    calibration: TargetSet


@dataclass
class Fingerprint:
    manifest: Manifest
    arrays: ArrayStore = field(default_factory=ArrayStore)
    calibration: TargetSet = field(default_factory=lambda: TargetSet(kind="calibration"))
    _sealed_bytes: bytes = b""
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __getstate__(self) -> dict[str, Any]:
        # The exact quality findings of a fresh fit (``_quality_local``, ADR-0027 section 4)
        # are for the data's owner in this process: a pickled fingerprint travels like a saved
        # one, without them.
        state = dict(self.__dict__)
        state.pop("_quality_local", None)
        return state

    # -- construction --------------------------------------------------------------------
    @classmethod
    def build(cls, manifest: Manifest, arrays: ArrayStore, calibration: TargetSet,
              sealed: TargetSet, diagnostics: dict[str, Any] | None = None) -> Fingerprint:
        """Assemble a fingerprint, committing the seal hash for ``sealed``."""
        sealed_bytes = encode_sealed(sealed)
        m = manifest.model_copy(deep=True)
        m.targets.seal_hash = sha256_bytes(sealed_bytes)
        m.targets.n_calibration = len(calibration.targets)
        m.targets.n_sealed = len(sealed.targets)
        m.targets.sealed_families = sorted({t.family or t.metric for t in sealed.targets})
        return cls(manifest=m, arrays=arrays, calibration=calibration,
                   _sealed_bytes=sealed_bytes, diagnostics=dict(diagnostics or {}))

    # -- persistence ---------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        # Arrays no model spec references (superseded by mutate/calibrate, or fitted for a
        # candidate model that was not selected) are not written.
        payload = ContainerPayload(
            manifest=self.manifest,
            arrays=self._live_arrays(),
            calibration=self.calibration,
            sealed_bytes=self._sealed_bytes,
            diagnostics={
                (k if k.startswith("diagnostics/") else f"diagnostics/{k}.json"): v
                for k, v in self.diagnostics.items()
            },
        )
        return write_container(payload, path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Fingerprint:
        p = read_container(path)
        diags = {k.removeprefix("diagnostics/").removesuffix(".json"): v
                 for k, v in p.diagnostics.items()}
        return cls(manifest=p.manifest, arrays=ArrayStore(p.arrays), calibration=p.calibration,
                   _sealed_bytes=p.sealed_bytes, diagnostics=diags)

    def _live_arrays(self) -> dict[str, np.ndarray]:
        refs = referenced_arrays(self.manifest)
        return {k: v for k, v in self.arrays.as_dict().items() if k in refs}

    # -- identity ------------------------------------------------------------------------
    def content_hash(self) -> str:
        """Identity of the fingerprint's content (ignores creation timestamp and arrays that
        nothing references, which are not saved; covers the library versions the fit recorded
        in ``provenance.dependencies``)."""
        m = self.manifest.model_dump(mode="json")
        m.get("provenance", {}).pop("created_at", None)
        h = hashlib.sha256(canonical_json(m))
        live = self._live_arrays()
        for ref in sorted(live):
            a = live[ref]
            h.update(ref.encode())
            h.update(str(a.dtype).encode())
            h.update(str(a.shape).encode())
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(canonical_json(self.calibration.model_dump(mode="json")))
        h.update(self._sealed_bytes)
        return h.hexdigest()

    # -- targets -------------------------------------------------------------------------
    def open_seal(self) -> TargetSet:
        """Decode sealed targets (validation only). Verifies the committed hash."""
        from ectype.errors import IntegrityError

        if sha256_bytes(self._sealed_bytes) != self.manifest.targets.seal_hash:
            raise IntegrityError("sealed targets do not match the committed seal hash")
        try:
            raw = json.loads(self._sealed_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise IntegrityError(f"sealed targets are not valid JSON: {e}") from None
        sealed = validate_lenient(TargetSet, raw, lenient=is_newer_minor(
            self.manifest.fingerprint_version), what="sealed targets")
        if sealed.kind != "sealed":
            raise IntegrityError("the committed sealed targets are not a sealed target set")
        return sealed

    def calibration_view(self) -> CalibrationView:
        return CalibrationView(manifest=self.manifest.model_copy(deep=True),
                               arrays=self.arrays, calibration=self.calibration)

    def all_target_ids(self) -> list[str]:
        return [t.id for t in self.calibration.targets] + [t.id for t in self.open_seal().targets]

    # -- convenience ---------------------------------------------------------------------
    def spec_arrays(self, spec: ModelSpec) -> dict[str, np.ndarray]:
        return {name: self.arrays.get(ref) for name, ref in spec.arrays.items()}

    def copy(self) -> Fingerprint:
        return Fingerprint(manifest=self.manifest.model_copy(deep=True),
                           arrays=ArrayStore(self.arrays.as_dict()),
                           calibration=self.calibration.model_copy(deep=True),
                           _sealed_bytes=self._sealed_bytes,
                           diagnostics=copy.deepcopy(self.diagnostics))

    @property
    def suggested_constraints(self) -> list[Any]:
        return list(self.manifest.constraints.suggested)

    @property
    def temporal_suggestions(self) -> list[Any]:
        """Panels, per-entity event sequences or a series the profiler found and did not
        apply (``ectype.temporal.suggest.TemporalSuggestion``, strongest evidence first; ADR-0020).
        Confirm one by fitting again: ``Profiler(temporal=fp.temporal_suggestions[0])``."""
        from ectype.temporal.suggest import suggestions_from

        return list(suggestions_from(self.manifest.diagnostics))

    @property
    def quality(self) -> Any:
        """The data quality analysis of the source table stored in this fingerprint
        (``ectype.quality.QualityReport``: six pillar scores and the findings, ADR-0027), or
        ``None`` when it holds none (fitted with ``quality="off"`` or by an older engine)."""
        from ectype.quality import from_fingerprint

        return from_fingerprint(self)

    def constraint_aliases(self) -> dict[str, str]:
        """``{stored id: readable alias}`` for every confirmed and suggested constraint, e.g.
        ``{"user_1": "start_le_end"}``. Aliases are derived from the rules when asked for and
        are never stored; no two are equal (``ectype.fingerprint.aliases``)."""
        from ectype.fingerprint.aliases import constraint_aliases

        c = self.manifest.constraints
        return constraint_aliases([*c.confirmed, *c.suggested])

    def constraint_id(self, name: str) -> str:
        """The stored id of the constraint named by ``name``: its id or its alias."""
        from ectype.errors import ConstraintError
        from ectype.fingerprint.aliases import resolve_constraint_id

        c = self.manifest.constraints
        found = resolve_constraint_id([*c.confirmed, *c.suggested], name)
        if found is None:
            raise ConstraintError(f"no constraint with id or alias {name!r}")
        return found

    def confirm_constraint(self, constraint_id: str) -> Fingerprint:
        """Promote a suggested constraint to a confirmed hard constraint (returns a copy).

        ``constraint_id`` is the suggestion's stored id or its alias
        (:meth:`constraint_aliases`); the confirmed constraint keeps the stored id."""
        from ectype.errors import ConstraintError
        from ectype.fingerprint.aliases import resolve_constraint_id
        from ectype.fingerprint.schema import ConstraintSpec
        from ectype.types import Enforcement, Severity

        cons = self.manifest.constraints
        resolved = resolve_constraint_id([*cons.confirmed, *cons.suggested], constraint_id)
        if resolved is not None and resolved in {s.id for s in cons.suggested}:
            constraint_id = resolved
        fp = self.copy()
        sugg = {s.id: s for s in fp.manifest.constraints.suggested}
        if constraint_id not in sugg:
            raise ConstraintError(f"no suggested constraint with id or alias "
                                  f"{constraint_id!r}")
        s = sugg[constraint_id]
        if s.expression.strip() == "true":
            raise ConstraintError(
                f"suggestion {constraint_id!r} ({s.family}) is evidence only and cannot be "
                f"enforced as an expression in this format version")
        fp.manifest.constraints.suggested = [
            x for x in fp.manifest.constraints.suggested if x.id != constraint_id
        ]
        fp.manifest.provenance.lineage.append({
            "op": "confirm_constraint", "parent": self.content_hash(),
            "constraint_id": constraint_id, "expression": s.expression})
        fp.manifest.constraints.confirmed.append(ConstraintSpec(
            id=s.id, expression=s.expression, severity=Severity.HARD,
            enforcement=Enforcement.REJECTION, source="confirmed_suggestion",
            description=f"confirmed from suggestion ({s.family}, support={s.support})",
        ))
        return fp

    # -- scenario conveniences (design §7.3 chaining) ----------------------------------------
    def mutate(self, **changes: Any) -> Fingerprint:
        """Return a mutated copy (see ``ectype.scenarios.mutate`` for the full
        ``ScenarioResult`` with achieved values and collateral diagnostics)."""
        from ectype.scenarios import mutate

        return mutate(self, **changes).fingerprint

    def merge(self, *others: Fingerprint, weights: list[float] | None = None) -> Fingerprint:
        from ectype.scenarios import merge

        return merge([self, *others], weights)

    def __repr__(self) -> str:
        m = self.manifest
        return (f"Fingerprint(dataset={m.dataset.name!r}, rows={m.dataset.source_records}, "
                f"columns={len(m.columns)}, policy={m.disclosure_policy.profile!r}, "
                f"targets={m.targets.n_calibration}+{m.targets.n_sealed} sealed)")


__all__ = ["ArrayStore", "CalibrationView", "Fingerprint", "Target", "TargetSet"]
