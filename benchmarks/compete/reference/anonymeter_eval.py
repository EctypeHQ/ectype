"""Anonymeter's three privacy risks for one synthetic sample (Giomi et al., PoPETs 2023).

Runs in its own environment (``.venv-anonymeter``, see the README of this folder), never in the
engine's. Given the training rows (``ori``), control rows (real rows no fit has seen) and the
synthetic rows, it runs

* ``SinglingOutEvaluator`` (multivariate queries on ``n_cols`` columns, the package default 3),
* ``LinkabilityEvaluator`` (the columns split into two halves in table order, the attacker
  links the halves of a record through its nearest synthetic neighbour, ``n_neighbors`` 1 by
  default),
* ``InferenceEvaluator`` (the secret is the dataset's prediction target, every other column is
  auxiliary knowledge; a regression when the target is numeric with more than 20 values),

and records each risk with its confidence interval, plus the raw success rates of the main,
control and baseline attacks behind it. Singling out makes ``n_attacks`` queries (default
1000); linkability and inference attack ``n_targets`` records of the training and of the control
rows each (default 3000, fewer when the control set is smaller): their residual risk divides by
one minus the control success rate, which is large for inference, so they need more targets
for the same interval width.

Methods: ``train`` (the training rows themselves, the worst case), ``ectype`` and ``cart``
(samples as large as the training split), ``holdout_ref`` (real rows no fit has seen, the
ideal; only half the holdout, so a smaller "synthetic" set), and ``ectype_matched`` and
``cart_matched``: the same samples cut, with a seeded draw, to the size of ``holdout_ref``.
Singling-out risk depends on the size of the synthetic set (queries that single out a record
in a larger set are more specific), so only the size-matched rows compare like with like
against the holdout reference.

Seeds: the singling-out queries use the evaluator's own ``seed``. The linkability and inference
evaluators of anonymeter 1.1.0 take no seed and draw their targets with ``DataFrame.sample``;
the targets are therefore drawn here, with a seeded generator, as exactly ``n_attacks`` rows of
the training and control frames, and passed whole, so the attacks see the same rows on every
run. The global numpy seed is also set. Only the random-guess baselines of linkability, which do
not enter the reported risk, remain unseeded inside the package.

Usage::

    .venv-anonymeter/Scripts/python -I benchmarks/compete/reference/anonymeter_eval.py \\
        --work benchmarks/compete/reference/work --out <results>/anonymeter.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NA_LABEL = "<NA>"
TARGETS = {
    "adult": "income",
    "bank_marketing": "y",
    "beijing_pm25": "pm2.5",
    "california_housing": "median_house_value",
    "covertype": "Cover_Type",
    "credit_default": "default payment next month",
    "magic_gamma": "class",
    "online_news": "shares",
    "shoppers": "Revenue",
}
METHODS = ("train", "ectype", "cart", "holdout_ref", "ectype_matched", "cart_matched")
REGRESSION_MIN_VALUES = 20


def harmonise(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Same columns (those of the first frame) and the same kind per column in every frame.

    A column numeric in the first frame is numeric (float) everywhere; any other column becomes
    text, with nulls replaced by ``NA_LABEL`` (anonymeter's label encoder needs one type).
    """
    first = next(iter(frames.values()))
    cols = list(first.columns)
    numeric = {c: pd.api.types.is_numeric_dtype(first[c]) and not
               pd.api.types.is_bool_dtype(first[c]) for c in cols}
    out = {}
    for name, df in frames.items():
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"{name} lacks columns {missing}")
        parts = {}
        for c in cols:
            s = df[c]
            if numeric[c]:
                parts[c] = pd.to_numeric(s, errors="coerce").astype("float64")
            else:
                parts[c] = s.astype(object).where(s.notna(), NA_LABEL).astype(str).astype(object)
        out[name] = pd.DataFrame(parts, index=pd.RangeIndex(len(df)))
    return out


def is_regression(train: pd.DataFrame, secret: str) -> bool:
    s = train[secret]
    return bool(pd.api.types.is_float_dtype(s) and s.nunique() > REGRESSION_MIN_VALUES)


def link_columns(cols: list[str]) -> tuple[list[str], list[str]]:
    """Two halves of the columns in table order (the first half gets the extra column)."""
    half = (len(cols) + 1) // 2
    return cols[:half], cols[half:]


def _draw(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if len(df) <= n:
        return df
    idx = np.sort(rng.choice(len(df), n, replace=False))
    return df.iloc[idx].reset_index(drop=True)


def _risk(evaluator: Any, confidence: float) -> dict[str, Any]:
    res = evaluator.results(confidence_level=confidence)
    risk = res.risk()
    out = {"risk": float(risk.value), "ci": [float(risk.ci[0]), float(risk.ci[1])],
           "attack_rate": float(res.attack_rate.value),
           "attack_rate_err": float(res.attack_rate.error),
           "baseline_rate": float(res.baseline_rate.value),
           "control_rate": None if res.control_rate is None else float(res.control_rate.value),
           "control_rate_err": (None if res.control_rate is None
                                else float(res.control_rate.error)),
           "n_success": int(res.n_success), "n_baseline": int(res.n_baseline),
           "n_control": None if res.n_control is None else float(res.n_control)}
    out["attack_beats_baseline"] = out["attack_rate"] > out["baseline_rate"]
    return out


def evaluate(train: pd.DataFrame, control: pd.DataFrame, syn: pd.DataFrame, *, secret: str,
             n_attacks: int = 1000, n_targets: int = 3000, seed: int = 0, n_jobs: int = 2, n_cols: int = 3,
             n_neighbors: int = 1, max_attempts: int | None = 2_000_000,
             confidence: float = 0.95, regression: bool | None = None) -> dict[str, Any]:
    """The three anonymeter risks of ``syn`` (see the module docstring)."""
    from anonymeter.evaluators import (
        InferenceEvaluator,
        LinkabilityEvaluator,
        SinglingOutEvaluator,
    )

    frames = harmonise({"train": train, "control": control, "syn": syn})
    ori, ctl, sy = frames["train"], frames["control"], frames["syn"]
    if secret not in ori.columns:
        raise ValueError(f"secret column {secret!r} is not in the table")
    if regression is None:
        regression = is_regression(ori, secret)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"n_train": len(ori), "n_control": len(ctl), "n_synthetic": len(sy),
                           "n_attacks": n_attacks, "seed": seed, "confidence": confidence}
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        so = SinglingOutEvaluator(ori=ori, syn=sy, control=ctl, n_attacks=n_attacks,
                                  n_cols=n_cols, max_attempts=max_attempts, seed=seed)
        so.evaluate(mode="multivariate")
    out["singling_out"] = {**_risk(so, confidence), "mode": "multivariate", "n_cols": n_cols,
                           "n_queries": len(so.queries()),
                           "warnings": sorted({str(w.message)[:200] for w in caught})}
    timings["singling_out"] = time.perf_counter() - t0

    n_link = min(n_targets, len(ori), len(ctl))
    out["n_targets"] = n_link
    ori_t, ctl_t = _draw(ori, n_link, rng), _draw(ctl, n_link, rng)

    t0 = time.perf_counter()
    aux = link_columns(list(ori.columns))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        le = LinkabilityEvaluator(ori=ori_t, syn=sy, control=ctl_t, n_attacks=n_link,
                                  aux_cols=aux, n_neighbors=n_neighbors)
        le.evaluate(n_jobs=n_jobs)
    out["linkability"] = {**_risk(le, confidence), "n_neighbors": n_neighbors,
                          "aux_cols": [aux[0], aux[1]],
                          "warnings": sorted({str(w.message)[:200] for w in caught})}
    timings["linkability"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    aux_cols = [c for c in ori.columns if c != secret]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ie = InferenceEvaluator(ori=ori_t, syn=sy, control=ctl_t, aux_cols=aux_cols,
                                secret=secret, regression=regression, n_attacks=n_link)
        ie.evaluate(n_jobs=n_jobs)
    out["inference"] = {**_risk(ie, confidence), "secret": secret,
                        "regression": bool(regression),
                        "warnings": sorted({str(w.message)[:200] for w in caught})}
    timings["inference"] = time.perf_counter() - t0
    out["seconds"] = {k: round(v, 1) for k, v in timings.items()}
    return out


def main() -> None:
    import anonymeter
    import polars as pl

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, required=True,
                    help="folder written by prepare_samples.py")
    ap.add_argument("--out", type=Path, required=True, help="JSON lines, appended")
    ap.add_argument("--datasets", nargs="*", default=list(TARGETS))
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-attacks", type=int, default=1000, help="singling-out queries")
    ap.add_argument("--n-targets", type=int, default=3000,
                    help="records attacked by linkability and inference")
    ap.add_argument("--n-jobs", type=int, default=2)
    args = ap.parse_args()
    logging.getLogger("anonymeter").setLevel(logging.WARNING)
    version = getattr(anonymeter, "__version__", None)
    if version is None:
        from importlib.metadata import version as _v

        version = _v("anonymeter")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["dataset"], r["method"], r["seed"], r["n_attacks"]))
    for name in args.datasets:
        d = args.work / name / f"s{args.seed}"
        train = pl.read_parquet(d / "train.parquet").to_pandas()
        control = pl.read_parquet(d / "control.parquet").to_pandas()
        for method in args.methods:
            if (name, method, args.seed, args.n_attacks) in done:
                continue
            base = method.removesuffix("_matched")
            path = d / f"{base}.parquet"
            if method == "train":
                syn = train
            elif path.exists():
                syn = pl.read_parquet(path).to_pandas()
            else:
                print(f"{name} {method}: no sample, skipped", flush=True)
                continue
            if method.endswith("_matched"):
                n_ref = pl.scan_parquet(d / "holdout_ref.parquet").select(pl.len()).collect()
                syn = _draw(syn, int(n_ref.item()), np.random.default_rng(args.seed + 1))
            rec = {"dataset": name, "method": method, "anonymeter_version": version,
                   **evaluate(train, control, syn, secret=TARGETS[name],
                              n_attacks=args.n_attacks, n_targets=args.n_targets,
                              seed=args.seed, n_jobs=args.n_jobs)}
            with args.out.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec) + "\n")
            print(name, method, *(f"{k} {rec[k]['risk']:.4f} [{rec[k]['ci'][0]:.4f}, "
                                  f"{rec[k]['ci'][1]:.4f}]"
                                  for k in ("singling_out", "linkability", "inference")),
                  rec["seconds"], flush=True)


if __name__ == "__main__":
    main()
