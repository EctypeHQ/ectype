"""Where a planted record of :mod:`unit_tables` shows up: in the serialised fingerprint (the
manifest, the calibration and sealed targets, the diagnostics and every array) and in
generated rows. Used by the planted-record tests and by the record of what released versions
do (ADR-0029)."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from unit_tables import (
    PLANT_AMOUNT,
    PLANT_CELL,
    PLANT_CODE_PREFIX,
    PLANT_LABEL,
    PLANT_POINT,
    PLANT_VALUE,
)

PLANTS = ("label", "discrete_value", "extreme_run", "joint_cell", "coordinate", "shape")


class Serialised:
    """The fingerprint as written to disk, read back member by member."""

    def __init__(self, fp: Any) -> None:
        from ectype.fingerprint.container import read_container

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fp.dfp"
            fp.save(str(path))
            p = read_container(path)
        self.docs: list[Any] = [p.manifest.model_dump(mode="json"),
                                p.calibration.model_dump(mode="json") if p.calibration else {},
                                json.loads(p.sealed_bytes.decode("utf-8") or "{}"),
                                {k: v for k, v in p.diagnostics.items()}]
        self.text = json.dumps(self.docs, default=str)
        self.arrays = {k: np.asarray(v) for k, v in p.arrays.items()}

    def numbers(self) -> Iterator[float]:
        def walk(x: Any) -> Iterator[float]:
            if isinstance(x, bool):
                return
            if isinstance(x, (int, float)):
                yield float(x)
            elif isinstance(x, dict):
                for v in x.values():
                    yield from walk(v)
            elif isinstance(x, (list, tuple)):
                for v in x:
                    yield from walk(v)
        yield from walk(self.docs)
        for a in self.arrays.values():
            # (stored values are floats; integer arrays are indices, offsets and counts)
            if a.dtype.kind == "f":
                yield from a.astype(np.float64).ravel()

    def has_number(self, lo: float, hi: float) -> bool:
        return any(lo <= v <= hi for v in self.numbers())

    def has_string(self, needle: str) -> bool:
        if needle in self.text:
            return True
        for a in self.arrays.values():
            if a.dtype.kind in "USO" and any(needle in str(v) for v in a.ravel()):
                return True
        return False

    def stored_cell(self, a: str, b: str, la: str, lb: str) -> int | None:
        """1 when a stored contingency target of ``(a, b)`` keeps the cell ``(a=la, b=lb)``,
        0 when the target is stored without it, ``None`` when no such target is stored."""
        found: int | None = None
        for doc in self.docs[1:3]:
            for t in (doc or {}).get("targets", []):
                if t.get("metric") != "bivariate.contingency":
                    continue
                cols = list(t.get("columns", []))
                if sorted(cols) != sorted([a, b]):
                    continue
                want = (la, lb) if cols[0] == a else (lb, la)
                cells = (t.get("value") or {}).get("cells", [])
                hit = any((c[0], c[1]) == want for c in cells)
                found = max(found or 0, int(hit))
        return found


def cpt_cell(fp: Any, parent: str, child: str, pl_: str, cl: str) -> float | None:
    """``P(child = cl | parent = pl_)`` in the encoder's stored conditional table
    (``model.encodings.<child>``: arrays ``cpt``, ``cpt_parent_labels``,
    ``cpt_child_labels``), ``None`` when the child has no table on that parent."""
    enc = fp.manifest.model.model_dump().get("encodings", {}).get(child) or {}
    arrays = enc.get("arrays") or {}
    cond = (enc.get("params") or {}).get("conditional") or {}
    if "cpt" not in arrays or cond.get("parent") != parent:
        return None
    cpt = np.asarray(fp.arrays.get(arrays["cpt"]), dtype=float)
    parents = [str(x) for x in fp.arrays.get(arrays["cpt_parent_labels"]).tolist()]
    children = [str(x) for x in fp.arrays.get(arrays["cpt_child_labels"]).tolist()]
    if pl_ not in parents or cl not in children:
        return 0.0
    return float(cpt[parents.index(pl_), children.index(cl)])


def find_plants(fp: Any, synthetic: pl.DataFrame | None,
                source: pl.DataFrame | None = None) -> dict[str, dict[str, Any]]:
    """For every plant: whether it is in the serialised fingerprint, whether it is in the
    generated rows, and the numbers behind both. With the ``source`` table the joint cell is
    also looked for in the encoder's conditional tables (a stored share of at least half the
    pair's share among the parent's rows; the smoothing alone gives far less)."""
    s = Serialised(fp)
    out: dict[str, dict[str, Any]] = {}
    syn = synthetic

    def gen(expr: pl.Expr) -> int:
        if syn is None:
            return 0
        return int(syn.select(expr.sum()).item() or 0)

    out["label"] = {"fingerprint": s.has_string(PLANT_LABEL),
                    "generated_rows": gen((pl.col("segment") == PLANT_LABEL).cast(pl.Int64))}
    out["discrete_value"] = {
        "fingerprint": s.has_number(PLANT_VALUE - 1e-9, PLANT_VALUE + 1e-9),
        "generated_rows": gen((pl.col("qty") == PLANT_VALUE).cast(pl.Int64))
        if syn is not None and "qty" in syn.columns else 0}
    lo, hi = PLANT_AMOUNT
    out["extreme_run"] = {
        "fingerprint": s.has_number(0.98 * lo, 1.02 * hi),
        "generated_rows": gen(pl.col("amount").is_between(0.98 * lo, 1.02 * hi)
                              .cast(pl.Int64)),
        "generated_above_1e6": gen((pl.col("amount") > 1e6).cast(pl.Int64))}
    cell = s.stored_cell("channel", "region", *PLANT_CELL)
    in_cpt = False
    cpt_values: dict[str, float | None] = {}
    if source is not None:
        pair = int(((source["channel"] == PLANT_CELL[0])
                    & (source["region"] == PLANT_CELL[1])).sum())
        for par, ch, plab, clab in (("channel", "region", PLANT_CELL[0], PLANT_CELL[1]),
                                    ("region", "channel", PLANT_CELL[1], PLANT_CELL[0])):
            v = cpt_cell(fp, par, ch, plab, clab)
            cpt_values[f"{ch}|{par}"] = v
            n_par = int((source[par] == plab).sum())
            if v is not None and n_par and v >= 0.5 * pair / n_par:
                in_cpt = True
    out["joint_cell"] = {
        "fingerprint": bool(cell) or in_cpt,
        "conditional_table": cpt_values,
        "target_stored": cell is not None,
        "generated_rows": gen(((pl.col("channel") == PLANT_CELL[0])
                               & (pl.col("region") == PLANT_CELL[1])).cast(pl.Int64))}
    la, lo_ = PLANT_POINT
    out["coordinate"] = {
        "fingerprint": s.has_number(la - 5e-6, la + 5e-6) and s.has_number(lo_ - 5e-6,
                                                                            lo_ + 5e-6),
        "generated_rows": gen((((pl.col("lat") - la).abs() < 1e-6)
                               & ((pl.col("lon") - lo_).abs() < 1e-6)).cast(pl.Int64))
        if syn is not None and {"lat", "lon"} <= set(syn.columns) else 0}
    out["shape"] = {"fingerprint": s.has_string(PLANT_CODE_PREFIX),
                    "generated_rows": gen(pl.col("ref_code").cast(pl.String)
                                          .str.starts_with(PLANT_CODE_PREFIX)
                                          .fill_null(False).cast(pl.Int64))
                    if syn is not None and "ref_code" in syn.columns else 0}
    for rec in out.values():
        rec["found"] = bool(rec["fingerprint"]) or rec["generated_rows"] > 0
    return out
