"""Where the rows of a rare boolean level stand in the chain's leaves (the counts, printed).

    python benchmarks/tools/chain_leaf_probe.py <k> <table rows> <policy> <out.txt>

The bools arrangement of ``rare_more.py`` (six ordinary boolean features, each true on its own
``k`` rows), fitted once (``seed=0``) by whatever ``ectype`` is first on the path, with
``ectype.models.chain``'s ``_fit_column``, ``_fit_dists`` and ``_pool`` wrapped (their
results unchanged): for every call of ``_pool`` the column (by the chain's index, named from
the fitted spec's ``params["columns"]``), the tree's number, ``cell_min``, and for every leaf
of the tree its row count and its count per cell; then for every internal node the same.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rare_more import arrangement  # noqa: E402


def main() -> None:
    k, n, policy, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    import ectype
    from ectype.models import chain

    state: dict = {"j": None, "tree": None, "tree_no": 0, "kind": None}
    log: list[str] = []
    real_fit_column, real_fit_dists, real_pool = chain._fit_column, chain._fit_dists, chain._pool

    def fit_column(j, *a, **kw):
        state["j"], state["tree_no"] = j, 0
        return real_fit_column(j, *a, **kw)

    def fit_dists(tree, *a, **kw):
        state["tree"] = tree
        state["kind"] = a[2] if len(a) > 2 else kw.get("kind")
        state["tree_no"] += 1
        return real_fit_dists(tree, *a, **kw)

    def pool(counts, total, cell_min, *a, **kw):
        tree = state["tree"]
        feature = np.asarray(tree.feature) if tree is not None else None
        log.append(f"== column j={state['j']} tree={state['tree_no']} kind={state['kind']} "
                   f"cell_min={cell_min} nodes={counts.shape[0]} cells={counts.shape[1]}")
        for v in range(counts.shape[0]):
            leaf = feature is None or feature[v] < 0
            cells = " ".join(str(int(round(x))) for x in counts[v])
            log.append(f"   {'leaf' if leaf else 'node'} {v}: rows {int(round(total[v]))} | "
                       f"cells {cells}")
        return real_pool(counts, total, cell_min, *a, **kw)

    chain._fit_column, chain._fit_dists, chain._pool = fit_column, fit_dists, pool
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(policy, seed=0).fit(arrangement("bools", k, n))
    joint = fp.manifest.model.joint
    names = list((joint.params or {}).get("columns", [])) if joint is not None else []
    head = [f"engine {ectype.__version__} {ectype.__file__}",
            f"case bools k={k} rows={n} policy={policy}",
            f"joint kind {getattr(joint, 'kind', None)}",
            "chain columns (j: name): " + ", ".join(f"{i}: {c}" for i, c in enumerate(names))]
    Path(out).write_text("\n".join(head + log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
