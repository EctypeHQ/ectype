"""Result rows: one Parquet file per (origin, dataset, method, seed), fixed schema (main venv).

``results/<origin>/<dataset>/<method>__s<seed>.parquet``. An origin is one pass on one
machine: ``local``, ``remote`` (first pass, every method), ``remote2`` and ``remote3``
(Ectype's methods again on later engines), ``smoke*`` (plumbing checks, never reported).
``report.select_rows`` says how the report combines them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harness.common import RESULTS_DIR, tmp_path

STATUSES = ("ok", "error", "timeout")

_STR = ("dataset", "method", "origin", "lane", "run_id", "status", "error", "started_at",
        "finished_at", "method_label", "impl", "library_version", "params", "notes",
        "info", "ectype_version", "ectype_src_hash", "python", "hw_cpu", "hw_gpu",
        "priority", "hw_platform", "hw_label", "tstr_metric", "trtr_metric", "privacy_risk",
        "worst_shape_column", "eval_errors", "conform_notes", "joint_kind", "env",
        "detectable_columns",
        # what an Ectype row actually fitted (fp.diagnostics["joint"]; null in rows of engines
        # before ADR-0015), the commit of the engine checkout and the git tree id of its
        # src/ectype, and the versions of the evaluation libraries
        "effort", "joint_requested", "joint_reason", "joint_limits", "ectype_commit",
        "ectype_tree", "eval_versions")
_INT = ("seed", "n_train", "n_holdout", "n_synthetic", "n_columns", "hw_logical_cpus",
        "gpu_shared", "threads", "detection_n", "pairs_scored", "pairs_total",
        "artifact_bytes", "smoke")
_FLOAT = ("fit_s", "sample_s", "gen_wall_s", "eval_s", "peak_rss_mb", "hw_ram_gb",
          "timeout_min", "quality_score", "column_shapes", "column_pair_trends",
          "pair_trends_all", "detection_auc", "detection_auc_sd", "tstr", "trtr",
          "tstr_f1_macro", "trtr_f1_macro", "tstr_accuracy", "trtr_accuracy", "tstr_ratio",
          "mia_auc", "mia_auc_lo", "mia_auc_hi", "mia_advantage", "dcr_median_ratio",
          "dcr_closer_share", "exact_match_rate", "holdout_exact_match_rate",
          "exact_match_excess", "dcr_syn_train_median", "dcr_hold_train_median",
          "dcr_plain_ratio", "dcr_syn_exact_share")
_BOOL = ("gpu_allowed", "gpu_used", "joint_limited")


def schema() -> dict[str, Any]:
    import polars as pl

    out: dict[str, Any] = {}
    out.update({k: pl.String for k in _STR})
    out.update({k: pl.Int64 for k in _INT})
    out.update({k: pl.Float64 for k in _FLOAT})
    out.update({k: pl.Boolean for k in _BOOL})
    return out


def result_path(origin: str, dataset: str, method: str, seed: int) -> Path:
    return RESULTS_DIR / origin / dataset / f"{method}__s{int(seed)}.parquet"


def _coerce(key: str, value: Any) -> Any:
    if value is None:
        return None
    if key in _STR:
        if isinstance(value, (dict, list, tuple)):
            return json.dumps(value, sort_keys=True, default=str)
        return str(value)
    if key in _INT:
        return int(value)
    if key in _FLOAT:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return None
        return v if v == v and abs(v) != float("inf") else None
    if key in _BOOL:
        return bool(value)
    return value


def write_row(row: dict[str, Any], path: Path) -> None:
    import polars as pl

    sch = schema()
    data = {k: [_coerce(k, row.get(k))] for k in sch}
    df = pl.DataFrame(data, schema=sch)
    tmp = tmp_path(path)
    df.write_parquet(tmp)
    tmp.replace(path)


def read_row_status(path: Path) -> str | None:
    import polars as pl

    try:
        return str(pl.read_parquet(path, columns=["status"])["status"][0])
    except Exception:  # noqa: BLE001 - unreadable rows are re-run
        return None


def load_rows(origins: list[str]):  # -> pl.DataFrame
    import polars as pl

    frames = []
    for origin in origins:
        root = RESULTS_DIR / origin
        if not root.is_dir():
            continue
        for p in sorted(root.glob("*/*.parquet")):
            try:
                frames.append(pl.read_parquet(p))
            except Exception:  # noqa: BLE001 - a half-copied file is skipped, not fatal
                continue
    if not frames:
        return pl.DataFrame(schema=schema())
    df = pl.concat(frames, how="diagonal_relaxed")
    # rows written before a column existed (effort, ectype_commit, ...) read as null there
    missing = {k: t for k, t in schema().items() if k not in df.columns}
    if missing:
        df = df.with_columns([pl.lit(None, dtype=t).alias(k) for k, t in missing.items()])
    return df
