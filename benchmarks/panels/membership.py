"""Membership of panel output across entity splits and generation seeds (ADR-0026, addendum).

Two phases, so that both engines are attacked by the same code:

``generate`` (run with the engine to measure, older ones included: public API only) splits the
table into training and holdout entities for each ``--splits`` seed, fits the panel on the
training entities and writes the generated panels for each ``--seeds`` seed under ``--out``.
``bls-laus`` is split as in ADR-0020 (``tables.split_entities``, at most 30,000 rows each);
``retail`` is the fabricated store panel of ``tests/panels/panel_tables.py`` with 222 stores,
split into halves of whole stores. ``--ablate`` switches parts of the current panel model off
(``ectype.temporal.panel.ABLATIONS``)::

    python benchmarks/panels/membership.py generate --table bls-laus --data <public-data> \\
        --engine now --out .work/mem [--splits 5] [--seeds 3] [--ablate level_guard]

``attack`` (run with the current engine and the harness on ``PYTHONPATH``) computes, for every
generated panel, the row membership AUC of ``harness.metrics.privacy_suite`` on the panel's
columns and the entity membership AUC of ``measure.entity_membership``, and prints means,
standard deviations and the paired differences against ``--baseline``::

    python benchmarks/panels/membership.py attack --table bls-laus --out .work/mem \\
        --baseline 0.1.1 --engines now,now-level_guard

Only AUCs and counts are printed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tests" / "panels"))

SEED_FIT = 1


def _split(table: str, data: str | None, split: int, out: Path
           ) -> tuple[pl.DataFrame, pl.DataFrame, str, str]:
    tp, hp = out / f"{table}-s{split}-train.parquet", out / f"{table}-s{split}-hold.parquet"
    if table == "retail":
        e, t = "store", "week"
    else:
        from tables import TABLES

        e, t = TABLES[table].entity, TABLES[table].time
    if not tp.exists():
        if table == "retail":
            from panel_tables import retail_panel

            df = retail_panel(0, n_stores=222, n_late=14)
            keys = sorted(df[e].unique().to_list())
            order = np.random.default_rng(split).permutation(len(keys))
            half = {keys[i] for i in order[: len(keys) // 2]}
            tr = df.filter(pl.col(e).is_in(sorted(half)))
            ho = df.filter(~pl.col(e).is_in(sorted(half)))
        else:
            from tables import TABLES, split_entities

            spec = TABLES[table]
            tr, ho = split_entities(spec.load(Path(str(data))), e, split, 30_000)
        tr.write_parquet(tp)
        ho.write_parquet(hp)
    return pl.read_parquet(tp), pl.read_parquet(hp), e, t


def generate(args: argparse.Namespace) -> None:
    import ectype
    from ectype.temporal.pipeline import generate_temporal

    if args.ablate:
        from ectype.temporal import panel

        panel.ABLATIONS.update(args.ablate.split(","))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    label = args.engine + (f"-{args.ablate.replace(',', '+')}" if args.ablate else "")
    for split in range(args.splits):
        train, _, e, t = _split(args.table, args.data, split, out)
        values = [c for c in ("value", "traffic", "traffic_days") if c in train.columns]
        fp = ectype.Profiler(seed=SEED_FIT, effort="fast", suggest_temporal=False,
                             temporal={"time_col": t, "entity_col": e,
                                       "value_cols": values}).fit(train)
        for seed in range(args.seeds):
            sim = generate_temporal(fp, mode="resample", count_policy="natural", seed=seed)
            sim.write_parquet(out / f"{args.table}-{label}-s{split}-g{seed}.parquet")
        print(f"{args.table} {label} split {split}: {train[e].n_unique()} training entities",
              flush=True)


def _as_eval(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([pl.col(c).cast(pl.Date).cast(pl.Int32).cast(pl.Float64)
                            for c, dt in df.schema.items()
                            if dt == pl.Date or isinstance(dt, pl.Datetime)])


def attack(args: argparse.Namespace) -> None:
    from harness import metrics as M
    from measure import entity_features, entity_membership

    out = Path(args.out)
    engines = [args.baseline, *[x for x in args.engines.split(",") if x]]
    res: dict[str, dict[tuple[int, int], tuple[float, float]]] = {g: {} for g in engines}
    for split in range(args.splits):
        train, hold, e, t = _split(args.table, args.data, split, out)
        for g in engines:
            for seed in range(args.seeds):
                path = out / f"{args.table}-{g}-s{split}-g{seed}.parquet"
                if not path.exists():
                    continue
                syn = pl.read_parquet(path)
                values = [c for c in syn.columns if c not in (e, t)]
                cols = [t, *values]
                pr = M.privacy_suite(_as_eval(syn.select(cols)), _as_eval(train.select(cols)),
                                     _as_eval(hold.select(cols)), SEED_FIT)
                em = entity_membership(entity_features(train, e, t, values),
                                       entity_features(hold, e, t, values),
                                       entity_features(syn, e, t, values))
                res[g][(split, seed)] = (float(pr["mia_auc"]), float(em or math.nan))
    rows = []
    for g in engines:
        r = np.array(list(res[g].values()))
        if not r.size:
            continue
        line = {"engine": g, "n": int(r.shape[0]),
                "row_mean": float(r[:, 0].mean()), "row_sd": float(r[:, 0].std(ddof=1)),
                "entity_mean": float(r[:, 1].mean()), "entity_sd": float(r[:, 1].std(ddof=1))}
        if g != args.baseline:
            keys = sorted(set(res[g]) & set(res[args.baseline]))
            d = np.array([[res[g][k][i] - res[args.baseline][k][i] for i in (0, 1)]
                          for k in keys])
            se = d.std(axis=0, ddof=1) / math.sqrt(len(keys))
            line.update({"pairs": len(keys),
                         "row_diff": float(d[:, 0].mean()), "row_diff_se": float(se[0]),
                         "entity_diff": float(d[:, 1].mean()), "entity_diff_se": float(se[1])})
        rows.append(line)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in line.items()}), flush=True)
    with open(out / f"{args.table}-attack.jsonl", "a", encoding="utf-8") as fh:
        for line in rows:
            fh.write(json.dumps(line) + "\n")
    with open(out / f"{args.table}-pairs.jsonl", "a", encoding="utf-8") as fh:
        for g in engines:
            for (split, seed), (row, ent) in sorted(res[g].items()):
                fh.write(json.dumps({"engine": g, "split": split, "seed": seed,
                                     "row": row, "entity": ent}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "attack"):
        p = sub.add_parser(name)
        p.add_argument("--table", required=True, choices=["bls-laus", "retail"])
        p.add_argument("--data", default=None)
        p.add_argument("--out", required=True)
        p.add_argument("--splits", type=int, default=5)
        p.add_argument("--seeds", type=int, default=3)
        if name == "generate":
            p.add_argument("--engine", required=True)
            p.add_argument("--ablate", default="")
        else:
            p.add_argument("--baseline", required=True)
            p.add_argument("--engines", required=True)
    args = ap.parse_args()
    generate(args) if args.cmd == "generate" else attack(args)


if __name__ == "__main__":
    main()
