"""Deterministic random streams.

All randomness flows from a root seed through ``numpy.random.SeedSequence``. Components derive
independent child streams by *name* (stable across runs and code reordering), never from
global state.
"""

from __future__ import annotations

import hashlib

import numpy as np


def _name_key(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "little")


def stream(seed: int | np.random.SeedSequence, *names: str | int) -> np.random.Generator:
    """Return a PCG64 generator for ``seed`` specialised by a path of names/ints.

    ``stream(42, "marginal", "age", "chunk", 3)`` is stable regardless of what other streams
    exist or in which order they are created.
    """
    keys = [_name_key(n) if isinstance(n, str) else int(n) for n in names]
    if isinstance(seed, np.random.SeedSequence):
        # keep the sequence's own spawn path as a prefix, so spawned children stay distinct
        entropy = seed.entropy
        keys = [int(k) for k in seed.spawn_key] + keys
    else:
        entropy = int(seed)
    ss = np.random.SeedSequence(entropy=entropy, spawn_key=tuple(keys))
    return np.random.Generator(np.random.PCG64(ss))
