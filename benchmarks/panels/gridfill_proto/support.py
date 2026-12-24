"""How hard entity-counted support bites in the fill model (ADR-0030, question 6).

On the F2 fit of a fixture (default ``retail``): for every column the chain draws (the ones
after the conditioning prefix), the number of **distinct entities** behind

* each tree leaf (the rows a leaf's distribution is fitted on);
* each stored cell of a leaf (an atom, "continuous" or a copy with at least ``cell_min`` of
  the leaf's rows: what is stored with its share);
* each block of a leaf's continuous density (equal-count blocks of the leaf's continuous
  rows, at most 32, ``rows // cell_min`` of them; sorted here by the column's latent score,
  while the fit sorts by the residual after its linear base, so the blocks are approximate);

and, for every numeric column of the row frame, behind each interval between consecutive
stored quantiles of its marginal. Rows count today; ADR-0029 makes these counts entities.

``--emulate`` then refits with every tree's leaves collapsed until each has at least
``--min-entities`` distinct entities (the chain's pruning is wrapped in this process; cells,
blocks and marginals are not emulated) and measures the output like ``run_proto.py``.

    python benchmarks/panels/gridfill_proto/support.py --fixture retail --emulate --seeds 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import gridfill  # noqa: E402
import run_proto  # noqa: E402

from ectype.models import chain as ch  # noqa: E402

#: entity of every row the chain is fitted on, set while an emulated fit runs
_ENTITY: np.ndarray | None = None
_MIN_ENTITIES = 10


def _distinct(groups: np.ndarray, ent: np.ndarray) -> np.ndarray:
    """Distinct entities per group id (groups >= 0)."""
    ok = groups >= 0
    pairs = np.unique(np.column_stack([groups[ok], ent[ok]]), axis=0)
    return np.bincount(pairs[:, 0], minlength=int(groups.max(initial=-1)) + 1)


def _summary(counts: list[int] | np.ndarray, m: int) -> dict[str, Any]:
    c = np.asarray(counts)
    if not c.size:
        return {"n": 0}
    return {"n": int(c.size), "min": int(c.min()), "q10": float(np.quantile(c, 0.1)),
            "median": float(np.median(c)), "q90": float(np.quantile(c, 0.9)),
            "max": int(c.max()), f"share_below_{m}": float(np.mean(c < m)),
            "below_1": int(np.sum(c < 2))}


def leaf_support(gf: gridfill.GridFill, m: int) -> dict[str, Any]:
    gen, cc = gf.gen, gf.gen.joint
    latent = list(gen.encoder.latent_columns)
    z_lat = gen.encoder.encode(gf.row_frame, np.random.default_rng(0))
    z = z_lat[:, [latent.index(c) for c in cc.columns]]
    ent = gf.row_entity.astype(np.int64)
    cell_min = int(cc.info.get("cell_min", m))
    out: dict[str, Any] = {"cell_min_rows": cell_min, "columns": {}}
    all_leaf, all_cell, all_block, all_leaf_rows = [], [], [], []
    lr = cc.leaf_rows(z)
    drawn = [cc.columns[int(j)] for j in cc.order[gf.prefix_k:]]
    for name in drawn:
        j = cc.columns.index(name)
        leaves, cell = lr[j]
        rec: dict[str, Any] = {}
        lv, cl, bl, rows_per_leaf = [], [], [], []
        for t in range(leaves.shape[0]):
            leaf = leaves[t]
            ok = leaf >= 0
            ids = np.unique(leaf[ok])
            for lf in ids:
                sel = np.flatnonzero(leaf == lf)
                lv.append(int(np.unique(ent[sel]).size))
                rows_per_leaf.append(int(sel.size))
                cells, cnt = np.unique(cell[sel], return_counts=True)
                for c_, n_ in zip(cells, cnt):
                    if n_ >= cell_min:
                        cl.append(int(np.unique(ent[sel[cell[sel] == c_]]).size))
                if cc.col_kind[j] == ch.KIND_CONTINUOUS:
                    cont = sel[cell[sel] == cc._cols[j].n_atoms]
                    k = min(cont.size // max(cell_min, 1), ch.MAX_BLOCKS)
                    if k >= 1:
                        srt = cont[np.argsort(z[cont, j], kind="stable")]
                        for b in np.array_split(srt, k):
                            bl.append(int(np.unique(ent[b]).size))
        rec["leaves"] = _summary(lv, m)
        rec["rows_per_leaf"] = _summary(rows_per_leaf, m)
        rec["cells"] = _summary(cl, m)
        rec["blocks"] = _summary(bl, m)
        out["columns"][name] = rec
        all_leaf += lv
        all_cell += cl
        all_block += bl
        all_leaf_rows += rows_per_leaf
    out["all_leaves"] = _summary(all_leaf, m)
    out["all_cells"] = _summary(all_cell, m)
    out["all_blocks"] = _summary(all_block, m)
    out["all_rows_per_leaf"] = _summary(all_leaf_rows, m)
    return out


def _quantiles(model: Any) -> np.ndarray | None:
    """The stored quantile grid of a marginal, wherever the model keeps it."""
    for attr in ("quantiles", "q"):
        q = getattr(model, attr, None)
        if isinstance(q, np.ndarray) and q.ndim == 1 and q.size >= 2:
            return q
    for attr in ("slab", "continuous", "body", "inner", "base"):
        sub = getattr(model, attr, None)
        if sub is not None and sub is not model:
            q = _quantiles(sub)
            if q is not None:
                return q
    return None


def marginal_support(gf: gridfill.GridFill, m: int) -> dict[str, Any]:
    inner = gridfill._innermost(gf.gen.encoder)
    out: dict[str, Any] = {}
    ent = gf.row_entity
    for name, model in inner.marginals.items():
        if name not in gf.row_frame.columns or not gf.row_frame.schema[name].is_numeric():
            continue
        q = _quantiles(model)
        if q is None:
            out[name] = {"kind": type(model).__name__, "quantiles": None}
            continue
        y = gf.row_frame[name].cast(float).to_numpy()
        ok = np.isfinite(y)
        qs = np.unique(q)
        if qs.size < 2:
            out[name] = {"kind": type(model).__name__, "quantiles": int(q.size)}
            continue
        bin_ = np.searchsorted(qs, y[ok], side="right") - 1
        inside = (bin_ >= 0) & (bin_ < qs.size - 1)
        cnt = _distinct(np.where(inside, bin_, -1), ent[ok])
        cnt = cnt[: qs.size - 1]
        out[name] = {"kind": type(model).__name__, "stored_quantiles": int(q.size),
                     "intervals": _summary(cnt, m),
                     "tails": {"below_first": int(np.unique(ent[ok][y[ok] < qs[0]]).size),
                               "above_last": int(np.unique(ent[ok][y[ok] > qs[-1]]).size)}}
    return out


# ---------------------------------------------------------------------------- emulation
_ORIG_PRUNE = ch._prune


def _prune_by_entities(tree: Any, xb: np.ndarray, grown: np.ndarray, held: np.ndarray,
                       target: Any, *, penalty: float, max_leaves: int) -> Any:
    """The chain's pruning, then: collapse the parent of every leaf whose rows (grown and
    held out: what the leaf's distribution is fitted on) come from fewer than
    ``_MIN_ENTITIES`` distinct entities, until no such leaf is left (or the tree is a stump)."""
    t = _ORIG_PRUNE(tree, xb, grown, held, target, penalty=penalty, max_leaves=max_leaves)
    if _ENTITY is None:
        return t
    rows = np.sort(np.concatenate([grown, held]))
    ent = _ENTITY[rows]
    while t.feature.size > 1:
        node = np.zeros(rows.size, dtype=np.int64)
        for idx, nd in ch._walk(t, xb, rows):
            node[idx] = nd
        cnt = _distinct(node, ent)
        cnt = np.pad(cnt, (0, t.feature.size - cnt.size))
        parent = ch._parents(t)
        thin = np.flatnonzero((t.feature < 0) & (cnt < _MIN_ENTITIES) & (parent >= 0))
        if not thin.size:
            break
        keep = t.feature >= 0
        keep[np.unique(parent[thin])] = False
        t = ch._collapse(t, keep)
    return t


class _EmulatedFit(gridfill.GridFill):
    def fit(self, df: Any, *a: Any, **kw: Any) -> Any:
        global _ENTITY
        # the entity of every row frame row is only known inside fit: wrap Profiler.fit
        import ectype
        orig_fit = ectype.Profiler.fit
        outer = self

        def fit(prof: Any, data: Any) -> Any:
            global _ENTITY
            if hasattr(outer, "row_frame") and data is outer.row_frame:
                _ENTITY = outer.row_entity.astype(np.int64)
            try:
                return orig_fit(prof, data)
            finally:
                _ENTITY = None

        ectype.Profiler.fit = fit  # type: ignore[method-assign]
        ch._prune = _prune_by_entities
        try:
            return super().fit(df, *a, **kw)
        finally:
            ectype.Profiler.fit = orig_fit  # type: ignore[method-assign]
            ch._prune = _ORIG_PRUNE
            _ENTITY = None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default="retail")
    ap.add_argument("--variant", default="F2")
    ap.add_argument("--min-entities", type=int, default=10)
    ap.add_argument("--emulate", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--json", default=str(ROOT / ".work" / "gridfill" / "support.jsonl"))
    a = ap.parse_args()
    global _MIN_ENTITIES
    _MIN_ENTITIES = a.min_entities
    build, t, e, values, attrs = run_proto.FIXTURES[a.fixture]
    df = build(0)
    gf = gridfill.GridFill(a.variant).fit(df, t, e, values, attrs)
    rec = {"fixture": a.fixture, "variant": a.variant, "min_entities": a.min_entities,
           "leaves": leaf_support(gf, a.min_entities),
           "marginals": marginal_support(gf, a.min_entities),
           "n_leaves": int(gf.gen.joint.n_leaves)}
    print(json.dumps({k: rec["leaves"][k] for k in rec["leaves"] if k.startswith("all")},
                     indent=1))
    for c, v in rec["leaves"]["columns"].items():
        print(c, "leaves", v["leaves"], "cells", v["cells"])
    for c, v in rec["marginals"].items():
        print("marginal", c, v)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    with open(a.json, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": "support", **rec}, default=str) + "\n")
    if a.emulate:
        em = _EmulatedFit(a.variant).fit(df, t, e, values, attrs)
        after = leaf_support(em, a.min_entities)
        print("emulated: leaves", after["all_leaves"], "n_leaves", em.gen.joint.n_leaves,
              "(was", gf.gen.joint.n_leaves, ")")
        src = run_proto.source_stats(a.fixture, df)
        with open(a.json, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"kind": "emulated_support", "fixture": a.fixture,
                                 "leaves": after, "n_leaves": int(em.gen.joint.n_leaves)},
                                default=str) + "\n")
            for s in range(a.seeds):
                got = run_proto.measure(a.fixture, em.generate(s), src)
                for col, g in got.items():
                    fh.write(json.dumps({
                        "fixture": a.fixture, "method": f"{a.variant}-e{a.min_entities}",
                        "column": col, "seed": s, "label": "emulated", "fit_seconds": 0,
                        "gen_seconds": round(em.last["seconds"], 2), "info": {},
                        "source": run_proto._clean(src[col]),
                        "generated": run_proto._clean(g)}, default=str) + "\n")
                print("emulated seed", s, "done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
