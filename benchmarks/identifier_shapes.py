"""Before and after numbers for identifier and stand-in shapes (ADR-0019).

Fits the fabricated customer table of ``tests/integration/identifier_shapes_table.py`` (train
part), generates as many rows, and prints what a reader of the output sees (counts and shapes,
never cell values), the share of rows in ``__other__``, the single-column classifier AUC of the
affected columns and the membership AUC.

The classifier and membership measures are those of the comparison harness
(``benchmarks/compete/harness/metrics.py``), so run this with an interpreter that has
LightGBM and with ``src`` and ``benchmarks/compete`` on ``PYTHONPATH``::

    PYTHONPATH=src:benchmarks/compete python benchmarks/identifier_shapes.py [--rows 50000]

``--policy``, ``--rare`` (``expand`` or ``pool``) and ``--email-domains`` (``replace`` or
``providers``) select the fit; ``--json`` writes the numbers to a file.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests" / "integration"))

from identifier_shapes_table import COMMON_PROVIDERS, make_table  # noqa: E402

PERSONAL = ("company_name", "company_phone", "sales_rep_name")
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
OTHER = "__other__"


def shape(s: pl.Series) -> pl.Series:
    return (s.str.replace_all(r"\p{Lu}", "A").str.replace_all(r"[^\P{L}A]", "a")
            .str.replace_all(r"[0-9]", "9"))


def top_shares(s: pl.Series, k: int = 3) -> list[tuple[str, float]]:
    vc = s.value_counts(name="n").sort("n", descending=True)
    total = float(s.len())
    return [(str(a), round(float(b) / total, 3)) for a, b in vc.head(k).iter_rows()]


def reader_view(real: pl.DataFrame, syn: pl.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ids = syn["customer_id"].cast(pl.String)
    real_ids = set(real["customer_id"].to_list())
    out["customer_id"] = {
        "prefix_CUST-": round(float(ids.str.starts_with("CUST-").mean() or 0.0), 3),
        "shapes_real": top_shares(shape(real["customer_id"])),
        "shapes_synthetic": top_shares(shape(ids)),
        "distinct_share": round(ids.n_unique() / max(ids.len(), 1), 4),
        "equal_to_a_real_id": int(sum(v in real_ids for v in ids.to_list())),
    }
    em = syn["email"].cast(pl.String)
    domain = em.str.split("@").list.last()
    real_dom = real["email"].str.split("@").list.last()
    counts = real_dom.value_counts(name="n")
    rare = set(counts.filter(pl.col("n") < 10)["email"].to_list())
    providers = {d for d, _ in COMMON_PROVIDERS}
    real_set = set(real["email"].to_list())
    out["email"] = {
        "looks_like_email": round(float(em.str.contains(EMAIL.pattern).mean() or 0.0), 3),
        "lower_case_real": round(float((real["email"] == real["email"].str.to_lowercase())
                                       .mean() or 0.0), 3),
        "lower_case_synthetic": round(float((em == em.str.to_lowercase()).mean() or 0.0), 3),
        "at_common_provider_real": round(float(real_dom.is_in(providers).mean() or 0.0), 3),
        "at_common_provider_synthetic": round(float(domain.is_in(providers).mean() or 0.0),
                                              3),
        "distinct_domains_real": int(real_dom.n_unique()),
        "distinct_domains_synthetic": int(domain.n_unique()),
        "rows_at_a_real_non_provider_domain": int(
            (domain.is_in(set(real_dom.to_list()) - providers)).sum()),
        "rows_at_a_rare_real_domain": int(domain.is_in(rare).sum()),
        "equal_to_a_real_address": int(sum(v in real_set for v in em.to_list())),
        "shapes_synthetic": top_shares(shape(em.str.split("@").list.first()), 3),
    }
    for c in PERSONAL:
        s = syn[c].cast(pl.String)
        r = real[c]
        vc_r = r.value_counts(name="n")
        out[c] = {
            "other_share_synthetic": round(float((s == OTHER).mean() or 0.0), 4),
            "rare_share_real": round(float(vc_r.filter(pl.col("n") < 10)["n"].sum())
                                     / r.len(), 4),
            "distinct_real": int(r.n_unique()),
            "distinct_synthetic": int(s.n_unique()),
            "values_seen_once_real": int((vc_r["n"] == 1).sum()),
            "values_seen_once_synthetic": int(
                (s.value_counts(name="n")["n"] == 1).sum()),
            "real_values_in_output": int(s.is_in(set(r.to_list())).sum()),
        }
    return out


def fingerprint_leaks(path: Path, real: pl.DataFrame) -> dict[str, int]:
    """Real values of the personal columns, of the e-mail addresses and of the ids found as
    substrings of anything in the saved fingerprint."""
    blob = []
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            data = z.read(name)
            blob.append(name)
            if name.endswith(".npy"):
                import numpy as _np

                arr = _np.load(io.BytesIO(data), allow_pickle=False)
                if arr.dtype.kind in "US":
                    blob.extend(map(str, arr.ravel().tolist()))
            else:
                blob.append(data.decode("utf-8", "replace"))
    text = "\x00".join(blob)
    out = {}
    for c in (*PERSONAL, "email", "customer_id"):
        vals = [v for v in real[c].unique().to_list() if v]
        out[c] = int(sum(v in text for v in vals))
    rare = real["email"].str.split("@").list.last().value_counts(name="n")
    providers = {d for d, _ in COMMON_PROVIDERS}
    non_provider = [d for d in rare["email"].to_list() if d not in providers]
    out["non_provider_domains"] = int(sum(d in text for d in non_provider))
    return out


def classifier(real: pl.DataFrame, syn: pl.DataFrame, seed: int) -> dict[str, Any]:
    from harness.metrics import detection, lgbm_frames, to_eval_pandas

    kinds = {c: ("numerical" if real.schema[c].is_numeric() else "categorical")
             for c in real.columns}
    r_pd, s_pd = to_eval_pandas(real, kinds), to_eval_pandas(syn.select(real.columns), kinds)
    # every column's one-feature AUC comes with the whole-table classifier (all_columns=True),
    # as in the development set (harness/devset.py)
    det = detection(r_pd, s_pd, kinds, seed, threads=2, all_columns=True)
    single = _aucs(det)
    # the same classifier on the feature columns only, as the development set records it
    feat = ["region", "plan", "annual_spend"]
    det_feat = detection(r_pd[feat], s_pd[feat], {c: kinds[c] for c in feat}, seed, threads=2,
                         score_columns=False)
    n = min(len(r_pd), len(s_pd))
    # the classifier sees an id or an address as one opaque level per row; a reader sees its
    # shape, so the same classifier is also given the shape features of those two columns
    feats = {}
    for name, df in (("real", real.head(n)), ("syn", syn.head(n))):
        ids = df["customer_id"].cast(pl.String)
        em = df["email"].cast(pl.String)
        feats[name] = pd.DataFrame({
            "id_shape": shape(ids).to_list(), "id_head": ids.str.slice(0, 5).to_list(),
            "id_len": ids.str.len_chars().to_numpy(),
            "em_shape": shape(em.str.split("@").list.first()).to_list(),
            "em_domain": em.str.split("@").list.last().to_list(),
            "em_len": em.str.len_chars().to_numpy(),
            "em_lower": (em == em.str.to_lowercase()).cast(pl.Int8).to_numpy(),
        })
    fk = {c: ("numerical" if c.endswith(("_len", "_lower")) else "categorical")
          for c in feats["real"].columns}
    Fr, Fs = lgbm_frames([feats["real"], feats["syn"]], fk, list(fk))
    by_shape = {}
    for col, group in (("customer_id", ["id_shape", "id_head", "id_len"]),
                       ("email", ["em_shape", "em_domain", "em_len", "em_lower"])):
        idx = [list(fk).index(g) for g in group]
        sub_r = Fr[[f"f{i}" for i in idx]]
        sub_s = Fs[[f"f{i}" for i in idx]]
        by_shape[col] = _shape_auc(sub_r, sub_s, seed)
    # Tokens never equal real labels, so the plain classifier separates every pseudonymised
    # column perfectly whatever its shape. Label-free view: each personal value is replaced by
    # how many rows of its own frame hold it, in powers of two (1, 2-3, 4-7, ...: the repeat
    # structure a reader sees, not the exact count, which would name a level), and the id and
    # address by their shape features.
    def label_free(df: pl.DataFrame) -> pl.DataFrame:
        cols = []
        for c in PERSONAL:
            s = df[c].cast(pl.String)
            count = s.to_frame("v").select(pl.len().over("v")).to_series().cast(pl.Float64)
            cols.append(pl.Series(c, np.floor(np.log2(count.to_numpy()))))
        return df.select("region", "plan", "annual_spend").with_columns(cols)

    lf_r, lf_s = label_free(real.head(n)), label_free(syn.head(n))
    lk = {c: ("numerical" if lf_r.schema[c].is_numeric() else "categorical")
          for c in lf_r.columns}
    lr_pd = pd.concat([to_eval_pandas(lf_r, lk), feats["real"]], axis=1)
    ls_pd = pd.concat([to_eval_pandas(lf_s, lk), feats["syn"]], axis=1)
    det_lf = detection(lr_pd, ls_pd, {**lk, **fk}, seed, threads=2, all_columns=True)
    single_lf = {c: a for c, a in _aucs(det_lf).items() if c in lk}
    return {"detection_auc": round(det["detection_auc"], 4), "single_column": single,
            "feature_detection_auc": round(det_feat["detection_auc"], 4),
            "shape_features_auc": by_shape,
            "label_free_detection_auc": round(det_lf["detection_auc"], 4),
            "label_free_single_column": single_lf}


def _aucs(det: dict[str, Any]) -> dict[str, float]:
    """``{column: one-feature AUC}`` from ``detection(..., all_columns=True)``."""
    return {c: round(float(a), 4) for c, a in det.get("column_aucs", [])}


def _shape_auc(Xr: pd.DataFrame, Xs: pd.DataFrame, seed: int) -> float:
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import cross_val_score

    X = pd.concat([Xr, Xs], ignore_index=True)
    y = np.r_[np.zeros(len(Xr), dtype=int), np.ones(len(Xs), dtype=int)]
    clf = LGBMClassifier(n_estimators=50, n_jobs=2, random_state=seed, verbose=-1)
    return round(float(np.mean(cross_val_score(clf, X, y, cv=3, scoring="roc_auc"))), 4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=int, default=50_000)
    ap.add_argument("--policy", default="standard")
    ap.add_argument("--rare", default=None, help="expand or pool (default: the engine's)")
    ap.add_argument("--email-domains", default=None,
                    help="replace or providers (default: the engine's)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--json", default=None)
    ap.add_argument("--save", default=None, help="write the fingerprint here")
    args = ap.parse_args()

    import ectype
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler

    print("ectype from", ectype.__file__, file=sys.stderr)
    df = make_table(args.rows, seed=7)
    perm = np.random.default_rng(5).permutation(df.height)
    n_train = int(df.height * 0.6)
    train, holdout = df[perm[:n_train]], df[perm[n_train:]]
    kwargs: dict[str, Any] = {"seed": args.seed, "name": "customers"}
    if args.rare is not None:
        kwargs["rare_stand_ins"] = args.rare
    if args.email_domains is not None:
        kwargs["email_domains"] = args.email_domains
    t0 = time.perf_counter()
    fp = Profiler(args.policy, **kwargs).fit(train)
    fit_s = time.perf_counter() - t0
    syn = Generator(fp).generate(train.height, seed=3)
    roles = {c.name: c.role.value for c in fp.manifest.columns}
    out: dict[str, Any] = {"rows_train": train.height, "rows_holdout": holdout.height,
                           "policy": args.policy, "fit_s": round(fit_s, 1), "roles": roles}
    out["reader"] = reader_view(train, syn)
    save = Path(args.save) if args.save else Path("identifier_shapes.dfp")
    fp.save(save)
    out["fingerprint_leaks"] = fingerprint_leaks(save, train)
    if not args.save:
        save.unlink()
    import importlib.util

    if importlib.util.find_spec("lightgbm") is None:
        # only a missing LightGBM skips the step; a harness that changed its API must fail
        out["classifier"] = "skipped: no LightGBM in this interpreter"
    else:
        from harness.metrics import privacy_suite

        out["classifier"] = classifier(train, syn, args.seed)
        out["membership"] = privacy_suite(syn, train, holdout, args.seed)
    text = json.dumps(out, indent=1)
    print(text)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
