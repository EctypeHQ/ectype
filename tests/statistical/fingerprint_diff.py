"""Whole-file comparison of two serialised fingerprints (protocol 0.4-F2, part A).

``flatten`` reads a saved ``.dfp`` (a zip of JSON members and ``.npy`` arrays) into one map from
a path (``member:key.key[3]``) to a value: every number, string and boolean of every JSON
member, and every array as a whole. ``differences`` lists the paths whose values differ
between two files, leaving out what changes with every fit (times, hashes, sizes).
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

#: paths that differ between any two fits: when, how long, content hashes and sizes
VOLATILE = re.compile(
    r"(created|fitted_at|timestamp|_seconds|seconds|elapsed|duration|hash|sha256|checksum|"
    r"size_bytes|bytes|peak_memory|fit_time|wall|host|python|platform|engine_source)",
    re.IGNORECASE)


def _walk(prefix: str, obj: Any, out: dict[str, Any]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _walk(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _walk(f"{prefix}[{i}]", v, out)
    else:
        out[prefix] = obj


def flatten(path: str | Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            raw = zf.read(name)
            if name.endswith(".npy"):
                out[name] = np.load(io.BytesIO(raw), allow_pickle=False)
            elif name.endswith(".json"):
                _walk(name + ":", json.loads(raw.decode("utf-8")), out)
            else:
                out[name] = raw
    return out


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
                and a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b))
    return a == b


def differences(a: str | Path, b: str | Path) -> dict[str, tuple[Any, Any]]:
    """Paths whose values differ between the files ``a`` and ``b`` (``None`` where a path is in
    one file only), without the volatile ones."""
    fa, fb = flatten(a), flatten(b)
    out: dict[str, tuple[Any, Any]] = {}
    for key in sorted(set(fa) | set(fb)):
        if VOLATILE.search(key):
            continue
        va, vb = fa.get(key), fb.get(key)
        if not _same(va, vb):
            out[key] = (va, vb)
    return out


def describe(diff: dict[str, tuple[Any, Any]], limit: int = 60) -> str:
    lines = []
    for key, (va, vb) in list(diff.items())[:limit]:
        if isinstance(va, np.ndarray) or isinstance(vb, np.ndarray):
            lines.append(f"{key}: array {getattr(va, 'shape', None)} -> "
                         f"{getattr(vb, 'shape', None)}")
        else:
            lines.append(f"{key}: {va!r} -> {vb!r}")
    return "\n".join(lines)
