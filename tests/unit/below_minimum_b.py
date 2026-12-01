"""Shared helpers of the part B ``test_below_minimum_*`` modules (a copy of part A's
``below_minimum.py``, kept apart so that the two branches merge without a conflict; to be
folded into one at integration). The rest of the docstring is part A's:
a plant of fewer than ``m`` rows against its control, compared end to end by the content of
the fingerprint (manifest, arrays, calibration targets, sealed targets, the container's
diagnostics) and by generated rows.

One part is left out of every comparison: the container's ``diagnostics/quality``, the data
quality record of ADR-0027, which stores a finding of 1 to ``m - 1`` rows as "fewer than m"
(ADR-0027's record, a named exception of ADR-0031 until the owner decides).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import polars as pl

import ectype
from ectype.fingerprint.disclosure import count_minimum, resolve_policy

GENERATED = 2000
POLICIES = ("standard", "strict")


def minimum(policy: str) -> int:
    return count_minimum(resolve_policy(policy))


def ks(policy: str) -> tuple[int, int]:
    """The plant sizes of the proofs: 1 and ``m - 1`` rows."""
    return 1, minimum(policy) - 1


def _flat(obj: Any, path: str, out: dict[str, Any]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flat(v, f"{path}/{k}", out)
    elif isinstance(obj, list) and obj and all(isinstance(x, dict) and "name" in x
                                               for x in obj):
        for x in obj:
            _flat(x, f"{path}[{x['name']}]", out)
    else:
        out[path] = obj


def content(fp: ectype.Fingerprint) -> dict[str, Any]:
    """Everything a fingerprint stores, flattened to paths: the manifest (but its creation
    time), every live array by content, the calibration targets, the sealed bytes and the
    container's diagnostics."""
    m = fp.manifest.model_dump(mode="json")
    m.get("provenance", {}).pop("created_at", None)
    out: dict[str, Any] = {}
    _flat(m, "manifest", out)
    for ref, a in sorted(fp._live_arrays().items()):
        out[f"arrays/{ref}"] = (str(a.dtype), a.shape, np.asarray(a).tolist())
    _flat(fp.calibration.model_dump(mode="json"), "calibration", out)
    out["sealed"] = fp._sealed_bytes
    # the container's diagnostics (the quality record, association strengths): written to the
    # file outside the content hash, but stored all the same
    _flat(json.loads(json.dumps(fp.diagnostics, default=str)), "container_diagnostics", out)
    return out


#: the data quality record (ADR-0027): left out of every comparison (see the module docstring)
QUALITY = ("container_diagnostics/quality",)


def differences(a: ectype.Fingerprint, b: ectype.Fingerprint, limit: int = 12,
                ignore: tuple[str, ...] = QUALITY) -> list[str]:
    """The stored paths whose content differs between two fingerprints (empty when equal),
    but for the paths that start with one of ``ignore`` (the quality record)."""
    ca, cb = content(a), content(b)
    out = []
    for k in sorted(set(ca) | set(cb)):
        if ignore and k.startswith(ignore):
            continue
        x, y = ca.get(k, "<none>"), cb.get(k, "<none>")
        if json.dumps(x, default=str, sort_keys=True) != json.dumps(y, default=str,
                                                                     sort_keys=True):
            out.append(f"{k}: {str(x)[:70]!r} / {str(y)[:70]!r}")
    return out[:limit] + ([f"... {len(out) - limit} more"] if len(out) > limit else [])


def fit(policy: str, df: pl.DataFrame, **kw: Any) -> ectype.Fingerprint:
    return ectype.Profiler(policy, seed=0, **kw).fit(df)


def generated(fp: ectype.Fingerprint, n: int = GENERATED) -> pl.DataFrame:
    return ectype.Generator(fp).generate(n, seed=1)


def assert_plant_is_control(policy: str, plant: pl.DataFrame, control: pl.DataFrame,
                            ignore: tuple[str, ...] = QUALITY, **kw: Any
                            ) -> ectype.Fingerprint:
    """The plant's fingerprint stores what the control's stores (but for ``ignore``, the
    quality record), and generates the same rows. Returns the control's fingerprint."""
    fp, fc = fit(policy, plant, **kw), fit(policy, control, **kw)
    diff = differences(fp, fc, ignore=ignore)
    assert not diff, "\n".join(diff)
    gp, gc = generated(fp), generated(fc)
    assert gp.equals(gc), (gp.head(3), gc.head(3))
    return fc


def mid_rows(v: np.ndarray, k: int) -> np.ndarray:
    """``k`` rows at the median of ``v``."""
    order = np.argsort(np.asarray(v, dtype=float), kind="stable")
    return order[len(v) // 2: len(v) // 2 + k]


def rand_rows(n: int, k: int, seed: int = 7) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).permutation(n)[:k])
