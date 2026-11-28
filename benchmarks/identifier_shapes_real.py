"""Before and after numbers for ADR-0019 on a real table: counts, shares and AUCs only.

Reads a table (CSV or Parquet), takes a seeded sample of at most ``--rows`` rows (60% fitted,
40% held out), fits it with the engine on ``PYTHONPATH``, generates as many rows as were fitted
and prints, as JSON:

* the role of every column (counted by role; no names of values, no values);
* for each identifier and pseudonymised column: the share of generated values equal to a real
  value of the sample (must be 0), the share of ``__other__``, distinct counts, and a
  label-free single-column AUC (identifiers by their shape features, pseudonymised columns by
  how often their value occurs, in powers of two);
* the harness ``detection`` AUC on the feature columns, the membership AUC
  (``privacy_suite``) and the fit seconds.

Nothing printed is a cell value or a shape of one. Run with an interpreter that has LightGBM,
with ``src`` (or another engine's source) and ``benchmarks/compete`` on ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

OTHER = "__other__"


def _shape(s: pl.Series) -> pl.Series:
    return (s.str.replace_all(r"\p{Lu}", "A").str.replace_all(r"[^\P{L}A]", "a")
            .str.replace_all(r"[0-9]", "9"))


def _single_auc(a: pd.DataFrame, b: pd.DataFrame, kinds: dict[str, str], seed: int) -> float:
    from harness.metrics import lgbm_frames
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import cross_val_score

    Xa, Xb = lgbm_frames([a.reset_index(drop=True), b.reset_index(drop=True)], kinds,
                         list(kinds))
    X = pd.concat([Xa, Xb], ignore_index=True)
    y = np.r_[np.zeros(len(Xa), dtype=int), np.ones(len(Xb), dtype=int)]
    clf = LGBMClassifier(n_estimators=50, n_jobs=2, random_state=seed, verbose=-1)
    return round(float(np.mean(cross_val_score(clf, X, y, cv=3, scoring="roc_auc"))), 4)


def _id_view(s: pl.Series) -> pd.DataFrame:
    t = s.cast(pl.String).fill_null("")
    return pd.DataFrame({"shape": _shape(t).to_list(), "head": _shape(t.str.slice(0, 5)).to_list(),
                         "len": t.str.len_chars().to_numpy()})


def _freq_view(s: pl.Series) -> pd.DataFrame:
    t = s.cast(pl.String)
    count = t.to_frame("v").select(pl.len().over("v")).to_series().cast(pl.Float64).to_numpy()
    return pd.DataFrame({"freq": np.floor(np.log2(count)), "empty": t.is_null().to_numpy()
                         .astype(float)})


def measure(path: Path, rows: int, seed: int) -> dict[str, Any]:
    from harness.metrics import detection, privacy_suite, to_eval_pandas

    import ectype
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler

    if path.suffix == ".parquet":
        df = pl.read_parquet(path)
    else:
        df = pl.read_csv(path, infer_schema_length=50_000, ignore_errors=True,
                         try_parse_dates=False)
    if df.height > rows:
        df = df.sample(rows, seed=seed, shuffle=True)
    n_train = int(df.height * 0.6)
    train, holdout = df[:n_train], df[n_train:]
    t0 = time.perf_counter()
    fp = Profiler(seed=1, name="real").fit(train)
    fit_s = time.perf_counter() - t0
    syn = Generator(fp).generate(train.height, seed=3)
    roles = {c.name: c.role.value for c in fp.manifest.columns}
    out: dict[str, Any] = {
        "engine": str(Path(ectype.__file__).parent.parent.parent.name),
        "rows_fitted": train.height, "rows_held_out": holdout.height,
        "columns": df.width, "fit_s": round(fit_s, 1),
        "roles": {r: sum(1 for v in roles.values() if v == r) for r in sorted(set(roles.values()))},
        "stand_in_columns": len(getattr(fp.manifest.model, "stand_ins", {}) or {}),
        "identifier_kinds": sorted({s.kind + (":formats" if s.params.get("formats") else "")
                                    + (":email" if isinstance(s.params.get("email"), dict)
                                       else "")
                                    for s in fp.manifest.model.identifiers.values()}),
    }
    per: list[dict[str, Any]] = []
    for i, (name, role) in enumerate(roles.items()):
        if role not in ("identifier", "pseudonym") or name not in syn.columns:
            continue
        real = set(pl.concat([train[name], holdout[name]]).cast(pl.String).drop_nulls()
                   .to_list())
        s = syn[name].cast(pl.String)
        filled = s.drop_nulls()
        rec: dict[str, Any] = {
            "column": f"{role} #{i}", "role": role,
            "equal_to_real_share": round(float(filled.is_in(sorted(real)).mean() or 0.0), 6)
            if filled.len() else 0.0,
            "other_share": round(float((filled == OTHER).mean() or 0.0), 4) if filled.len()
            else 0.0,
            "distinct_real": int(train[name].n_unique()),
            "distinct_synthetic": int(s.n_unique()),
        }
        n = min(train.height, syn.height)
        if role == "identifier":
            va, vb = _id_view(train[name].head(n)), _id_view(syn[name].head(n))
            rec["shape_auc"] = _single_auc(va, vb, {"shape": "categorical",
                                                    "head": "categorical",
                                                    "len": "numerical"}, seed)
            fmts = fp.manifest.model.identifiers[name].params.get("formats") or []
            rec["formats"] = len(fmts)
            rec["modes"] = sorted({f.get("mode") for f in fmts})
        else:
            va, vb = _freq_view(train[name].head(n)), _freq_view(syn[name].head(n))
            rec["frequency_auc"] = _single_auc(va, vb, {"freq": "numerical",
                                                        "empty": "numerical"}, seed)
            vc = train[name].drop_nulls().value_counts(name="n")
            rec["rare_share_real"] = round(float(vc.filter(pl.col("n") < 10)["n"].sum())
                                           / max(int(vc["n"].sum()), 1), 4)
        per.append(rec)
    out["columns_checked"] = per
    feats = [c for c, r in roles.items() if r == "feature" and c in syn.columns]
    if feats:
        tr = train.select(feats)
        sy = syn.select(feats)
        from harness.metrics import conform
        sy, _ = conform(sy, tr)
        kinds = {c: ("numerical" if tr.schema[c].is_numeric() else "categorical")
                 for c in feats}
        det = detection(to_eval_pandas(holdout.select(feats), kinds),
                        to_eval_pandas(sy, kinds), kinds, seed, threads=2)
        out["detection_auc_features"] = round(det["detection_auc"], 4)
    try:
        mem = privacy_suite(syn, train, holdout, seed)
        out["membership_auc"] = round(float(mem["mia_auc"]), 4)
        out["exact_match_rate"] = mem["exact_match_rate"]
    except Exception as exc:  # noqa: BLE001 - report, do not hide
        out["membership_auc"] = f"failed: {type(exc).__name__}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--rows", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = measure(Path(args.table), min(args.rows, 60_000), args.seed)
    text = json.dumps(out, indent=1)
    print(text)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")
    print("engine source:", __import__("ectype").__file__, file=sys.stderr)


if __name__ == "__main__":
    main()
