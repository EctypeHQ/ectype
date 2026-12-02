"""A short key of the machine and its numerical libraries, for records of exact hashes.

Generated floats can differ in their last bits between machines at the same dependency
versions (another processor's instruction set, another BLAS build), so an exact hash of
generated rows holds on the machine it was recorded on. ``machine_key()`` names that machine
by the first 16 hex digits of the SHA-256 of: the operating system, the processor
architecture, the CPU features numpy found at run time (sorted) and the name and version of
numpy's BLAS. Nothing readable about the machine is stored: no processor or host name.

Loaded by path (``importlib.util.spec_from_file_location``) by the tests and scripts that use
it, so that no folder is added to ``sys.path`` for it.
"""

from __future__ import annotations

import hashlib
import json
import platform

import numpy as np


def machine_parts() -> dict[str, object]:
    """What the key is made of."""
    from numpy._core._multiarray_umath import __cpu_features__

    blas = np.__config__.CONFIG["Build Dependencies"]["blas"]
    return {"system": platform.system(), "machine": platform.machine(),
            "cpu_features": sorted(k for k, found in __cpu_features__.items() if found),
            "blas": f"{blas.get('name')} {blas.get('version')}"}


def machine_key() -> str:
    """First 16 hex digits of the SHA-256 of :func:`machine_parts` as canonical JSON."""
    text = json.dumps(machine_parts(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


if __name__ == "__main__":
    print(machine_key())
