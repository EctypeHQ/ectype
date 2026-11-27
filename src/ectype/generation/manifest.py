"""The generation manifest written for every generation run (§5.3)."""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ectype._version import __version__
from ectype.fingerprint.container import canonical_json

DEPENDENCIES = ("polars", "numpy", "scipy", "pyarrow", "pydantic")


def dependency_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for pkg in DEPENDENCIES:
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return out


def config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config)).hexdigest()


@dataclass
class ConstraintStats:
    enforcement: str
    violations: int = 0          # rows rejected because they violated this constraint
    repaired: int = 0            # rows clamped by repair (repair constraints only)


@dataclass
class GenerationManifest:
    fingerprint_hash: str
    seed: int
    n_rows: int
    chunk_size: int
    n_chunks: int
    engine_version: str = __version__
    dependencies: dict[str, str] = field(default_factory=dependency_versions)
    config: dict[str, Any] = field(default_factory=dict)
    config_hash: str = ""
    rows_sampled: int = 0                    # candidate rows drawn, including rejected ones
    acceptance_rate: float = 1.0             # n_rows / rows_sampled
    constraints: dict[str, ConstraintStats] = field(default_factory=dict)
    chunk_size_invariant: bool = False
    #: per column: generated "__other__" values of numerically coded categoricals emitted as null
    pooled_to_null: dict[str, int] = field(default_factory=dict)
    wall_time_s: float = 0.0
    output_path: str | None = None
    format: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path | None = None, *, indent: int = 2) -> str:
        text = json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=str)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text


__all__ = ["ConstraintStats", "GenerationManifest", "config_hash", "dependency_versions"]
