"""The marginal kind chosen for every column of the development tables, per engine and policy
(0.3.2: the cost of the negative binomial's own quantile and of the numeric
strings repair, counted as selections that change).

One case is one (table, policy, engine): the table's training split by the development set's
protocol (``harness.devset.split``, split seed 0), ``Profiler(policy, seed=0).fit``, and one
JSON line with each column's marginal kind (and the slab's kind of a mixed model). The engine
is whatever ``ectype`` imports; ``ENGINE`` names a ``src`` folder put first on the path.

    python benchmarks/tools/selection_kinds.py cases ROOT OUT_DIR LABEL:SRC [LABEL:SRC ...]
    python benchmarks/tools/selection_kinds.py one ROOT TABLE_INDEX POLICY LABEL:SRC OUT_DIR
    python benchmarks/tools/selection_kinds.py compare OUT_DIR LABEL_A LABEL_B
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "benchmarks" / "compete"))

POLICIES = ("standard", "strict")


def _tables():
    from harness import devset

    return devset.load_registry(ROOT / "benchmarks" / "compete" / "devset" / "tables.toml")


def cases(root: str, out: str, engines: list[str]) -> None:
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "cases.txt", "w", encoding="utf-8") as f:
        for i, t in enumerate(_tables()):
            if not (Path(root) / t.path).exists():
                continue
            for pol in POLICIES:
                for e in engines:
                    f.write(f"{i} {pol} {e}\n")


def one(root: str, idx: int, policy: str, engine: str, out: str) -> None:
    """``engine``: ``LABEL:SRC_FOLDER``."""
    label, _, engine_src = engine.partition(":")
    sys.path.insert(0, str(Path(engine_src).resolve()))
    warnings.simplefilter("ignore")
    from harness import devset

    import ectype

    t = _tables()[idx]
    rec = {"table": t.id, "policy": policy, "engine": label, "ectype": ectype.__file__}
    t0 = time.time()
    try:
        train, _hold, _read = devset.split(Path(root) / t.path, 0, t.comment_prefix)
        fp = ectype.Profiler(policy, seed=0).fit(train)
        kinds = {}
        for name, spec in fp.manifest.model.marginals.items():
            k = spec.kind
            slab = spec.params.get("slab") if isinstance(spec.params, dict) else None
            if isinstance(slab, dict) and "kind" in slab:
                k = f"{k}/{slab['kind']}"
            kinds[name] = k
        rec["kinds"] = kinds
        rec["content_hash"] = fp.content_hash()
    except Exception as exc:  # noqa: BLE001 - recorded, the comparison counts it
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    rec["seconds"] = round(time.time() - t0, 1)
    safe = t.id.replace("/", "__")
    with open(Path(out) / f"{safe}--{policy}--{label}.json", "w", encoding="utf-8") as f:
        json.dump(rec, f)


def compare(out: str, a: str, b: str) -> None:
    rows: dict[tuple[str, str, str], dict] = {}
    for p in Path(out).glob("*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        rows[(r["table"], r["policy"], r["engine"])] = r
    keys = sorted({(t, pol) for t, pol, _ in rows})
    n_cols = n_diff = n_tables = n_missing = 0
    lines = []
    for t, pol in keys:
        ra, rb = rows.get((t, pol, a)), rows.get((t, pol, b))
        if ra is None or rb is None or "kinds" not in ra or "kinds" not in rb:
            n_missing += 1
            lines.append(f"MISSING {t} {pol} {a}: {None if ra is None else ra.get('error')} "
                         f"{b}: {None if rb is None else rb.get('error')}")
            continue
        diff = [(c, ra["kinds"].get(c), rb["kinds"].get(c))
                for c in sorted(set(ra["kinds"]) | set(rb["kinds"]))
                if ra["kinds"].get(c) != rb["kinds"].get(c)]
        n_cols += len(ra["kinds"])
        n_diff += len(diff)
        n_tables += bool(diff)
        for c, ka, kb in diff:
            lines.append(f"CHANGED {t} {pol} {c}: {ka} -> {kb}")
    print(f"{a} -> {b}: {n_diff} of {n_cols} column selections changed, on {n_tables} "
          f"table-policy pairs of {len(keys) - n_missing}; missing or failed {n_missing}")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cases":
        cases(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif cmd == "one":
        one(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6])
    elif cmd == "compare":
        compare(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)
