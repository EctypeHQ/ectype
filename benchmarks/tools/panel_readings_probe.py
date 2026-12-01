"""Probes of the open readings of ``temporal/`` (ADR-0031, panel stage merged forward): each
plant against its control, under ``standard`` and ``strict``, ``k = 1`` and ``m - 1`` (and
``2 m`` as the counter case), by stored content and by generated rows. Fabricated tables only
(``tests/panels/floor_*.py`` and tables built here). One JSON line per case to
``out/probe-<label>.jsonl``.

    python benchmarks/tools/panel_readings_probe.py <label> [<processes>] [<reading> ...]
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import traceback
import warnings
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "3")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "panels"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

M = {"standard": 10, "strict": 20}
_HASH = re.compile(r"-[0-9a-f]{12}\.npy")


# ---- comparison ------------------------------------------------------------------------------

def _norm(x):
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_norm(v) for v in x]
    if isinstance(x, str):
        return _HASH.sub(".npy", x)
    return x


def _diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += _diff(a.get(k), b.get(k), f"{path}.{k}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += _diff(x, y, f"{path}[{i}]")
        return out
    return [] if a == b else [f"{path}: {str(a)[:80]} -> {str(b)[:80]}"]


def stored(fp) -> tuple[dict, dict]:
    m = fp.manifest.model_dump(mode="json")
    m.pop("provenance", None)
    arrays = {}
    for n in fp.arrays.as_dict():
        a = np.asarray(fp.arrays.get(n))
        arrays[_HASH.sub(".npy", n)] = hashlib.sha256(
            str(a.dtype).encode() + str(a.shape).encode()
            + np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
    return _norm(m), arrays


def compare(fa, fb) -> dict:
    ma, aa = stored(fa)
    mb, ab = stored(fb)
    d = _diff(ma, mb)
    ad = [k for k in sorted(set(aa) | set(ab)) if aa.get(k) != ab.get(k)]
    return {"stored_equal": not d and not ad, "manifest_diffs": len(d), "diffs": d[:12],
            "array_diffs": ad[:12]}


def frame_hash(df: pl.DataFrame) -> str:
    return hashlib.sha256(df.write_csv().encode()).hexdigest()[:16]


# ---- fits ---------------------------------------------------------------------------------------

def fit(df, policy, temporal=None, suggest=False):
    import ectype
    return ectype.Profiler(policy=policy, seed=0, effort="fast", suggest_temporal=suggest,
                           quality="off", temporal=temporal).fit(df)


def gen_temporal(fp, seeds=(0, 1, 2), **kw):
    import ectype
    return [ectype.generate_temporal(fp, seed=s, **kw) for s in seeds]


# ---- tables ----------------------------------------------------------------------------------

def ev_ties(n_ties: int = 40) -> pl.DataFrame:
    """The event table with ``n_ties`` tied events (a copy of the 3rd event of the first
    ``n_ties`` customers)."""
    from floor_events import EV_ENTITY, EV_TIME, event_table
    df = event_table()
    ents = df[EV_ENTITY].unique().sort().to_list()[:n_ties]
    third = (df.filter(pl.col(EV_ENTITY).is_in(ents)).group_by(EV_ENTITY, maintain_order=True)
             .agg(pl.all().slice(2, 1)).explode(pl.all().exclude(EV_ENTITY)))
    return pl.concat([df, third.select(df.columns)]).sort(EV_ENTITY, EV_TIME)


def _min_pos_gap(df) -> float:
    from floor_events import EV_ENTITY, EV_TIME
    d = df.sort(EV_ENTITY, EV_TIME)
    t = d[EV_TIME].dt.epoch("us").to_numpy().astype(np.float64)
    g = np.diff(t)
    return float(np.min(g[g > 0]))


def ev_close_pairs(df, k, gap_us) -> pl.DataFrame:
    """``k`` customers (the last ones) get one more event ``gap_us`` after their 5th."""
    from floor_events import EV_ENTITY, EV_TIME
    ents = df[EV_ENTITY].unique().sort().to_list()[-k:]
    fifth = (df.filter(pl.col(EV_ENTITY).is_in(ents)).group_by(EV_ENTITY, maintain_order=True)
             .agg(pl.all().slice(4, 1)).explode(pl.all().exclude(EV_ENTITY)))
    fifth = fifth.select(df.columns).with_columns(
        pl.col(EV_TIME) + pl.duration(microseconds=int(gap_us)))
    return pl.concat([df, fifth]).sort(EV_ENTITY, EV_TIME)


def ev_few_marks(k, value) -> pl.DataFrame:
    """The event table with ``amount`` empty except on ``k`` events (the 2nd of the first
    ``k`` customers), set to ``value``."""
    from floor_events import EV_ENTITY, event_table
    df = event_table().with_row_index("__i")
    pick = df.group_by(EV_ENTITY).agg(pl.col("__i").sort().get(1)).sort(EV_ENTITY).head(k)["__i"]
    return df.with_columns(pl.when(pl.col("__i").is_in(pick.implode())).then(pl.lit(value))
                           .otherwise(None).cast(pl.Float64).alias("amount")).drop("__i")


def panel_sparse_margin(n_ent, n_steps, obs) -> pl.DataFrame:
    """A floor panel with ``margin`` observed on the first ``obs`` weeks of each shop only."""
    from floor_tables import ENTITY, TIME, floor_panel
    df = floor_panel(n_ent=n_ent, n_steps=n_steps)
    r = pl.col(TIME).rank("dense").over(ENTITY)
    return df.with_columns(pl.when(r <= obs).then(pl.col("margin")).otherwise(None)
                           .alias("margin")).sort(ENTITY, TIME)


def add_short_shops(df, k, rows, margin_obs=None, slope=0.0, seed=5) -> pl.DataFrame:
    """``k`` shops of ``rows`` consecutive weeks in the middle (values of a floor shop, times
    ``1 + slope * week``), ``margin`` on the first ``margin_obs`` of them (all if None)."""
    from floor_tables import ENTITY, TIME, floor_panel
    weeks = df[TIME].unique().sort().to_list()
    w0 = len(weeks) // 2 - rows // 2
    src = floor_panel(n_ent=k, n_steps=len(weeks), seed=seed)
    out = []
    for j, (_, g) in enumerate(src.group_by(ENTITY, maintain_order=True)):
        g = g.sort(TIME).slice(w0, rows).with_columns(pl.lit(f"Y{j:03d}").alias(ENTITY))
        fac = 1.0 + slope * np.arange(rows)
        g = g.with_columns((pl.col("sales") * pl.Series(fac)).round(2).alias("sales"))
        if margin_obs is not None:
            g = g.with_columns(pl.when(pl.int_range(pl.len()) < margin_obs)
                               .then(pl.col("margin")).otherwise(None).alias("margin"))
        out.append(g.select(df.columns))
    return pl.concat([df, *out]).sort(ENTITY, TIME) if out else df


def panel_whole() -> pl.DataFrame:
    from floor_tables import floor_panel
    return floor_panel().with_columns(pl.col("sales").round(0))


def whole_plant(df, k, add) -> pl.DataFrame:
    """``k`` cells of ``sales`` (shop i, week 10 + 3 i) with ``add`` added."""
    from floor_tables import ENTITY, TIME
    ents = df[ENTITY].unique().sort().to_list()
    weeks = df[TIME].unique().sort().to_list()
    keys = pl.DataFrame({ENTITY: [ents[i % len(ents)] for i in range(k)],
                         TIME: [weeks[(10 + 3 * i) % len(weeks)] for i in range(k)],
                         "__p": [True] * k})
    d = df.join(keys, on=[ENTITY, TIME], how="left")
    return d.with_columns(pl.when(pl.col("__p")).then(pl.col("sales") + add)
                          .otherwise(pl.col("sales")).alias("sales")).drop("__p")


def key_edge(k, new_keys) -> pl.DataFrame:
    """30 shops of 5 weekly rows and 30 of 1 row (180 rows, 60 keys = n // 3); ``k`` more
    rows: shops of their own (``new_keys``) or a second week of one-row shops."""
    rng = np.random.default_rng(7)
    rows = []
    start = dt.date(2024, 1, 1)
    for s in range(60):
        n = 5 if s < 30 else 1
        lvl = rng.lognormal(6, 0.5)
        v = lvl * np.exp(np.cumsum(rng.normal(0, 0.1, n)))
        for w in range(n):
            rows.append((f"S{s:03d}", start + dt.timedelta(weeks=w), float(round(v[w], 2))))
    for j in range(k):
        if new_keys:
            rows.append((f"N{j:03d}", start, float(round(rng.lognormal(6, 0.5), 2))))
        else:
            rows.append((f"S{30 + j:03d}", start + dt.timedelta(weeks=1),
                         float(round(rng.lognormal(6, 0.5), 2))))
    return pl.DataFrame(rows, schema=["shop", "week", "sales"], orient="row")


def panel_with_constant(k, second) -> pl.DataFrame:
    """The floor panel of 79 shops with ``lat`` constant per shop; ``k`` rows of the first
    shop with a second value (``second``) or with the shop's own (control)."""
    from floor_tables import ENTITY, TIME, floor_panel
    df = floor_panel()
    ents = df[ENTITY].unique().sort().to_list()
    lat = pl.DataFrame({ENTITY: ents, "lat": [40.0 + 0.1 * i for i in range(len(ents))]})
    df = df.join(lat, on=ENTITY).sort(ENTITY, TIME)
    r = pl.col(TIME).rank("dense").over(ENTITY)
    if k and second:
        df = df.with_columns(pl.when((pl.col(ENTITY) == ents[0]) & (r <= k))
                             .then(pl.lit(99.0)).otherwise(pl.col("lat")).alias("lat"))
    return df


def panel_with_grade(k) -> pl.DataFrame:
    """The floor panel of 79 shops with a categorical ``grade``: ``A`` on every row and ``B``
    on ``k`` rows (control: ``k = 0``)."""
    from floor_tables import ENTITY, TIME, floor_panel
    df = floor_panel().with_row_index("__i")
    return df.with_columns(pl.when(pl.col("__i") < k).then(pl.lit("B")).otherwise(pl.lit("A"))
                           .alias("grade")).drop("__i").sort(ENTITY, TIME)


def dates_two_plus(k, third) -> pl.DataFrame:
    """60 rows over two dates; ``k`` rows on a third date (control: on the first)."""
    rng = np.random.default_rng(3)
    d0 = dt.date(2024, 1, 1)
    dates = [d0 + dt.timedelta(days=7 * (i % 2)) for i in range(60)]
    dates[:k] = [d0 + dt.timedelta(days=14 if third else 0)] * k
    return pl.DataFrame({"shop": [f"S{i % 20:02d}" for i in range(60)], "week": dates,
                         "sales": np.round(rng.lognormal(6, 0.4, 60), 2)})


def series_dups(k) -> pl.DataFrame:
    from floor_events import daily_series, sr_duplicated
    return sr_duplicated(daily_series(), k)


# ---- cases ---------------------------------------------------------------------------------------

def case_ties(policy, k):
    from floor_events import EV_ENTITY, EV_TIME
    base = ev_ties()
    gmin = _min_pos_gap(base)
    opt = {"time_col": EV_TIME, "entity_col": EV_ENTITY, "value_cols": ["kind", "amount"]}
    plant = fit(ev_close_pairs(base, k, 1000.0), policy, opt)
    ctl = fit(ev_close_pairs(base, k, gmin), policy, opt)
    gp = gen_temporal(plant, mode="resample", count_policy="natural")
    gc = gen_temporal(ctl, mode="resample", count_policy="natural")
    return {"control": f"tail control: the pairs at the smallest other positive gap {gmin:.0f} us",
            **compare(plant, ctl),
            "generated_equal": [frame_hash(a) == frame_hash(b) for a, b in zip(gp, gc)]}


def case_few_marks(policy, k):
    from floor_events import EV_ENTITY, EV_TIME
    opt = {"time_col": EV_TIME, "entity_col": EV_ENTITY, "value_cols": ["kind", "amount"]}
    plant = fit(ev_few_marks(k, 5000.0), policy, opt)
    ctl = fit(ev_few_marks(k, 20.0), policy, opt)
    gp = gen_temporal(plant, mode="resample", count_policy="natural")
    gc = gen_temporal(ctl, mode="resample", count_policy="natural")
    return {"control": "the same events at 20.0 (plant 5000.0)", **compare(plant, ctl),
            "generated_amount_max": [float(g["amount"].max() or 0) for g in gp],
            "control_amount_max": [float(g["amount"].max() or 0) for g in gc],
            "generated_amount_filled": [int(g["amount"].is_not_null().sum()) for g in gp]}


def case_long_ok(policy, k):
    from floor_tables import option
    m = M[policy]
    n_steps = 2 * m + 4
    base = panel_sparse_margin(30, n_steps, 7)
    plant = fit(add_short_shops(base, k, m - 1), policy, option())
    ctl = fit(add_short_shops(base, k, m - 1, margin_obs=7), policy, option())
    gp, gc = gen_temporal(plant), gen_temporal(ctl)
    return {"control": "the short shops with margin on 7 of their m - 1 weeks (n_min 7)",
            **compare(plant, ctl),
            "generated_equal": [frame_hash(a) == frame_hash(b) for a, b in zip(gp, gc)],
            "within_sd_sales": [float(g.group_by("shop").agg(pl.col("sales").std())["sales"]
                                      .median()) for g in gp],
            "within_sd_sales_control": [float(g.group_by("shop").agg(pl.col("sales").std())
                                              ["sales"].median()) for g in gc]}


def case_copula(policy, k):
    """Scan: 3 shops, margin on the first ``obs`` weeks; ``k`` more margin cells in one shop."""
    from floor_tables import ENTITY, TIME, option
    m = M[policy]
    out = {}
    for obs in range(4, 16):
        rows = []
        for extra in (0, k):
            df = panel_sparse_margin(3, 2 * m + 12, obs)
            full = panel_sparse_margin(3, 2 * m + 12, 999)
            if extra:
                ent = df[ENTITY].unique().sort().to_list()[-1]
                r = pl.col(TIME).rank("dense").over(ENTITY)
                keep = (pl.col(ENTITY) == ent) & (r > obs) & (r <= obs + extra)
                df = df.with_columns(pl.when(keep).then(full["margin"]).otherwise(pl.col("margin"))
                                     .alias("margin"))
            try:
                fp = fit(df, policy, option(["sales", "margin"]))
                sec = fp.manifest.temporal.model_dump(mode="json")
                rows.append(sec.get("copula") is not None)
            except Exception as e:  # noqa: BLE001
                rows.append(f"error {type(e).__name__}")
        out[obs] = rows
    return {"scan": "margin on the first obs weeks of 3 shops; copula stored [base, +k cells]",
            "copula": out}


def case_slope(policy, k):
    from floor_tables import floor_panel, option

    import ectype.temporal.panel as P
    m = M[policy]
    df = add_short_shops(floor_panel(), k, m - 1, slope=0.05)
    a = fit(df, policy, option())
    orig = P._time_effects

    def patched(y, iters=50, min_slope_rows=8, policy=None):
        return orig(y, iters, max(min_slope_rows, m), policy)

    P._time_effects = patched
    try:
        b = fit(df, policy, option())
    finally:
        P._time_effects = orig
    ga, gb = gen_temporal(a), gen_temporal(b)
    return {"what": "same table (k short shops of m - 1 rows with a 5% weekly slope); the fit "
                    "against one where an entity needs m rows (not 8) for a slope in the "
                    "time effects", **compare(a, b),
            "generated_equal": [frame_hash(x) == frame_hash(y) for x, y in zip(ga, gb)]}


def case_whole(policy, k):
    from floor_tables import option
    base = panel_whole()
    plant = fit(whole_plant(base, k, 0.5), policy, option())
    ctl = fit(whole_plant(base, k, 1.0), policy, option())
    gp, gc = gen_temporal(plant), gen_temporal(ctl)

    def frac(gs):
        return [int(((g["sales"] - g["sales"].round(0)).abs() > 1e-9).sum()) for g in gs]

    cols = lambda fp: {c: v.get("whole") for c, v in  # noqa: E731
                       fp.manifest.temporal.model_dump(mode="json").get("columns", {}).items()}
    return {"control": "the same cells + 1.0 (plant + 0.5)", **compare(plant, ctl),
            "whole_plant": cols(plant), "whole_control": cols(ctl),
            "generated_nonwhole_sales": frac(gp), "control_nonwhole_sales": frac(gc),
            "rows_generated": [g.height for g in gp]}


def _sugg(fp):
    d = fp.manifest.model_dump(mode="json").get("diagnostics", {}).get("temporal") or {}
    return {"suggested": [(s.get("time_col"), s.get("entity_col"), s.get("shape"))
                          for s in d.get("suggested", [])],
            "not_selected": [(s.get("time_col"), s.get("entity_col"), s.get("reason", "")[:70])
                             for s in d.get("not_selected", [])]}


def case_key_edge(policy, k):
    import ectype.temporal.detect as D
    plant_df, ctl_df = key_edge(k, True), key_edge(k, False)
    plant, ctl = fit(plant_df, policy, suggest=True), fit(ctl_df, policy, suggest=True)
    return {"control": "the k rows as second weeks of one-row shops (plant: shops of their own)",
            **compare(plant, ctl), "plant": _sugg(plant), "ctl": _sugg(ctl),
            "detect_candidates_plant": D._entity_candidates(plant_df, {"week"}),
            "detect_candidates_ctl": D._entity_candidates(ctl_df, {"week"})}


def case_constant(policy, k):
    from floor_tables import ENTITY, TIME
    opt = {"time_col": TIME, "entity_col": ENTITY}
    plant = fit(panel_with_constant(k, True), policy, opt)
    ctl = fit(panel_with_constant(k, False), policy, opt)
    vc = lambda fp: fp.manifest.temporal.model_dump(mode="json").get("value_cols")  # noqa: E731
    return {"control": "the k rows with the shop's own lat", "value_cols_plant": vc(plant),
            "value_cols_ctl": vc(ctl), **compare(plant, ctl)}


def case_grade(policy, k):
    plant, ctl = fit(panel_with_grade(k), policy, suggest=True), fit(panel_with_grade(0), policy,
                                                                     suggest=True)
    return {"control": "grade A on every row", **compare(plant, ctl), "plant": _sugg(plant),
            "ctl": _sugg(ctl)}


def case_time3(policy, k):
    plant, ctl = fit(dates_two_plus(k, True), policy, suggest=True), fit(
        dates_two_plus(k, False), policy, suggest=True)
    return {"control": "the k rows on the first date", **compare(plant, ctl),
            "plant": _sugg(plant), "ctl": _sugg(ctl)}


def case_series_dups(policy, k):
    from floor_events import SR_TIME
    opt = {"time_col": SR_TIME, "value_cols": ["visits"]}
    a, b = fit(series_dups(k), policy, opt), fit(series_dups(0), policy, opt)
    diag = lambda fp: {kk: v for kk, v in fp.manifest.temporal.model_dump(  # noqa: E731
        mode="json").get("diagnostics", {}).items() if kk.startswith("n_") or kk == "regularity"}
    return {"control": "no duplicated day", "diag_plant": diag(a), "diag_ctl": diag(b),
            **compare(a, b)}


def _carriers(fp, values, tol=1e-6) -> list[str]:
    """Paths of the stored file (manifest numbers and arrays) that hold one of ``values``."""
    vals = np.asarray(values, dtype=np.float64)
    out = []

    def hit(x):
        return bool(np.any(np.abs(vals - float(x)) <= tol * np.maximum(1.0, np.abs(vals))))

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{path}.{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]")
        elif isinstance(x, (int, float)) and not isinstance(x, bool) and hit(x):
            out.append(path)

    m = fp.manifest.model_dump(mode="json")
    m.pop("provenance", None)
    walk(m, "")
    for n in fp.arrays.as_dict():
        a = np.asarray(fp.arrays.get(n))
        if a.dtype.kind in "fiu" and a.size:
            f = a.astype(np.float64).ravel()
            if np.any(np.abs(f[:, None] - vals[None, :]) <= tol * np.maximum(1.0, np.abs(vals))):
                out.append(_HASH.sub(".npy", n))
    return out


def _gen_hits(frames, col, values, tol=1e-6) -> list[int]:
    vals = np.asarray(values, dtype=np.float64)
    out = []
    for g in frames:
        if col not in g.columns:
            out.append(0)
            continue
        x = g[col].cast(pl.Float64).drop_nulls().to_numpy()
        out.append(int(np.sum(np.any(np.abs(x[:, None] - vals[None, :])
                                     <= tol * np.maximum(1.0, np.abs(vals)), axis=1))))
    return out


def _try(f):
    try:
        return f(), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:160]}"


def _near_empty_panel(k, several):
    from floor_tables import ENTITY, TIME, floor_panel
    df = floor_panel().with_row_index("__i")
    vals = [777.25 + (13.5 * i if several else 0.0) for i in range(max(k, 1))]
    pick = df["__i"].to_numpy()[::97][:k] if k else np.zeros(0, dtype=np.int64)
    x = np.full(df.height, np.nan)
    x[pick] = vals[:k]
    df = df.with_columns(pl.Series("extra", x).fill_nan(None)).drop("__i").sort(ENTITY, TIME)
    return df, vals[:k]


def case_near_empty_panel(policy, k):
    """(a) panel: ``extra`` empty but for ``k`` rows (one value / several), against empty."""
    from floor_tables import ENTITY, TIME, VALUES
    out = {}
    for several in (False, True):
        pdf, vals = _near_empty_panel(k, several)
        cdf, _ = _near_empty_panel(0, several)
        for mode, opt in (("explicit", {"time_col": TIME, "entity_col": ENTITY,
                                        "value_cols": [*VALUES, "extra"]}),
                          ("auto", {"time_col": TIME, "entity_col": ENTITY})):
            p, pe = _try(lambda pdf=pdf, opt=opt: fit(pdf, policy, opt))
            c, ce = _try(lambda cdf=cdf, opt=opt: fit(cdf, policy, opt))
            r = {"plant_error": pe, "control_error": ce}
            if p is not None:
                r["stored_with_value"] = _carriers(p, vals)[:10]
                g, ge = _try(lambda p=p: gen_temporal(p))
                r["generated_rows_with_value"] = _gen_hits(g, "extra", vals) if g else ge
                r["value_cols"] = p.manifest.temporal.model_dump(mode="json").get("value_cols")
            if p is not None and c is not None:
                r.update(compare(p, c))
            out[f"{'several' if several else 'one'}-{mode}"] = r
    return out


def case_near_empty_events(policy, k):
    """(a) event-style: the mark ``amount`` empty but for ``k`` events, against empty."""
    from floor_events import EV_ENTITY, EV_TIME
    out = {}
    for several in (False, True):
        def tab(kk, several=several):
            df = ev_few_marks(kk, 0.0)
            if kk:
                vals = [777.25 + (13.5 * i if several else 0.0) for i in range(kk)]
                idx = np.flatnonzero(df["amount"].is_not_null().to_numpy())
                x = df["amount"].to_numpy().copy()
                x[idx] = vals[: idx.size]
                df = df.with_columns(pl.Series("amount", x))
                return df, vals
            return df, []
        pdf, vals = tab(k)
        cdf, _ = tab(0)
        for mode, opt in (("explicit", {"time_col": EV_TIME, "entity_col": EV_ENTITY,
                                        "value_cols": ["kind", "amount"]}),
                          ("auto", {"time_col": EV_TIME, "entity_col": EV_ENTITY})):
            p, pe = _try(lambda pdf=pdf, opt=opt: fit(pdf, policy, opt))
            c, ce = _try(lambda cdf=cdf, opt=opt: fit(cdf, policy, opt))
            r = {"plant_error": pe, "control_error": ce}
            if p is not None:
                r["stored_with_value"] = _carriers(p, vals)[:10]
                g, ge = _try(lambda p=p: gen_temporal(p, mode="resample", count_policy="natural"))
                r["generated_rows_with_value"] = _gen_hits(g, "amount", vals) if g else ge
            if p is not None and c is not None:
                r.update(compare(p, c))
            out[f"{'several' if several else 'one'}-{mode}"] = r
    return out


def case_entity_lone_value(policy, k):
    """(b) one shop's ``sales`` empty but for one row (``k`` ignored but for 2m: three shops);
    and one extra shop of ``min(k, m - 1)`` rows whose every row holds 987654.32."""
    from floor_tables import ENTITY, TIME, floor_panel, option
    m = M[policy]
    base = floor_panel()
    ents = base[ENTITY].unique().sort().to_list()
    n_sh = 3 if k >= 2 * m else 1
    r_ = pl.col(TIME).rank("dense").over(ENTITY)
    sel = pl.col(ENTITY).is_in(ents[:n_sh])
    lone_vals = (base.filter(sel & (r_ == 30))["sales"]).to_list()
    plant = base.with_columns(pl.when(sel & (r_ != 30)).then(None).otherwise(pl.col("sales"))
                              .alias("sales"))
    ctl = base.with_columns(pl.when(sel).then(None).otherwise(pl.col("sales")).alias("sales"))
    out = {}
    p, pe = _try(lambda: fit(plant, policy, option()))
    c, ce = _try(lambda: fit(ctl, policy, option()))
    r = {"plant_error": pe, "control_error": ce, "values": lone_vals}
    if p is not None:
        r["stored_with_value"] = _carriers(p, lone_vals, 1e-9)[:10]
        g = gen_temporal(p)
        r["generated_rows_with_value"] = _gen_hits(g, "sales", lone_vals, 1e-9)
    if p is not None and c is not None:
        r.update(compare(p, c))
    out["lone_row_in_entity"] = r
    # a short shop whose every row holds a value no other shop holds
    rows = min(k, m - 1) if k < 2 * m else m - 1
    uniq = 987654.32
    shop = base.filter(pl.col(ENTITY) == ents[0]).sort(TIME).slice(20, rows)
    plant2 = pl.concat([base, shop.with_columns(pl.lit("Z999").alias(ENTITY),
                                                pl.lit(uniq).alias("sales"))]).sort(ENTITY, TIME)
    ctl2 = pl.concat([base, shop.with_columns(pl.lit("Z999").alias(ENTITY))]).sort(ENTITY, TIME)
    p, pe = _try(lambda: fit(plant2, policy, option()))
    c, ce = _try(lambda: fit(ctl2, policy, option()))
    r = {"plant_error": pe, "control_error": ce, "rows": rows}
    if p is not None:
        r["stored_with_value"] = _carriers(p, [uniq], 1e-9)[:10]
        g = gen_temporal(p)
        r["generated_rows_with_value"] = _gen_hits(g, "sales", [uniq], 1e-9)
        r["generated_sales_max"] = [float(x["sales"].max()) for x in g]
        r["source_max_without_short_shop"] = float(base["sales"].max())
    if p is not None and c is not None:
        r.update(compare(p, c))
    out["short_shop_unique_value"] = r
    return out


def case_few_entities_steps(policy, k):
    """(c) a panel of fewer than m entities (3 and m - 1 shops) and one of fewer than m steps
    (strict only: 15 weeks): what one entity (one step) decides beyond n_entities and
    n_steps, as the paths that differ when that entity's (step's) sales are 1.5 times."""
    from floor_tables import ENTITY, TIME, floor_panel, option
    m = M[policy]
    out = {}
    if k != 1:
        return {"skipped": "run once per policy (k = 1)"}
    for n_ent in (3, m - 1):
        base = floor_panel(n_ent=n_ent)
        e0 = base[ENTITY].unique().sort().to_list()[0]
        plant = base.with_columns(pl.when(pl.col(ENTITY) == e0).then(pl.col("sales") * 1.5)
                                  .otherwise(pl.col("sales")).alias("sales"))
        p, pe = _try(lambda plant=plant: fit(plant, policy, option()))
        c, ce = _try(lambda base=base: fit(base, policy, option()))
        r = {"plant_error": pe, "control_error": ce}
        if p is not None and c is not None:
            cmp = compare(p, c)
            ma, _ = stored(p)
            mb, _ = stored(c)
            d = _diff(ma.get("temporal"), mb.get("temporal"), ".temporal")
            r.update({"temporal_paths_differing": len(d), "temporal_diffs": d[:25],
                      "array_diffs": cmp["array_diffs"]})
        out[f"{n_ent}_entities_one_entity_x1.5"] = r
    if m > 12:
        base = floor_panel(n_steps=15)
        w7 = base[TIME].unique().sort().to_list()[7]
        plant = base.with_columns(pl.when(pl.col(TIME) == w7).then(pl.col("sales") * 1.5)
                                  .otherwise(pl.col("sales")).alias("sales"))
        p, pe = _try(lambda: fit(plant, policy, option()))
        c, ce = _try(lambda: fit(base, policy, option()))
        r = {"plant_error": pe, "control_error": ce}
        if p is not None and c is not None:
            ma, _ = stored(p)
            mb, _ = stored(c)
            d = _diff(ma.get("temporal"), mb.get("temporal"), ".temporal")
            r.update({"temporal_paths_differing": len(d), "temporal_diffs": d[:25],
                      "array_diffs": compare(p, c)["array_diffs"]})
        out["15_steps_one_step_x1.5"] = r
    return out


def case_long_ok_sides(policy, k):
    from floor_tables import option
    m = M[policy]
    base = panel_sparse_margin(30, 2 * m + 4, 7)
    out = {}
    for name, df in (("base", base), ("plant", add_short_shops(base, k, m - 1)),
                     ("control", add_short_shops(base, k, m - 1, margin_obs=7))):
        fp, err = _try(lambda df=df: fit(df, policy, option()))
        out[name] = err or "fits"
    return out


def grade64(k, new) -> pl.DataFrame:
    """The floor panel with ``grade``: 64 labels over the shops; ``k`` rows with labels of
    their own (``new``) or with an existing label (control)."""
    from floor_tables import ENTITY, TIME, floor_panel
    df = floor_panel().with_row_index("__i")
    lab = [f"G{(i // 7) % 64:02d}" for i in range(df.height)]
    for j in range(k):
        lab[j * 53] = f"N{j:02d}" if new else lab[j * 53 + 1]
    return df.with_columns(pl.Series("grade", lab)).drop("__i").sort(ENTITY, TIME)


def case_grade64(policy, k):
    import ectype.temporal.suggest as S
    p, c = fit(grade64(k, True), policy, suggest=True), fit(grade64(k, False), policy, suggest=True)
    cols = {cc.name: cc for cc in p.manifest.columns}
    pc = S._value_columns(list(p.manifest.columns), grade64(k, True), {"week", "shop"})
    cc_ = S._value_columns(list(c.manifest.columns), grade64(k, False), {"week", "shop"})
    return {"control": "the k rows with an existing label", **compare(p, c), "plant": _sugg(p),
            "ctl": _sugg(c), "value_columns_plant": pc, "value_columns_ctl": cc_,
            "grade_role": str(cols["grade"].role)}


CASES = {"near_empty_panel": case_near_empty_panel, "near_empty_events": case_near_empty_events,
         "entity_lone_value": case_entity_lone_value,
         "few_entities_steps": case_few_entities_steps, "long_ok_sides": case_long_ok_sides,
         "grade64": case_grade64,
         "ties": case_ties, "few_marks": case_few_marks, "long_ok": case_long_ok,
         "copula": case_copula, "slope": case_slope, "whole": case_whole,
         "key_edge": case_key_edge, "constant": case_constant, "grade": case_grade,
         "time3": case_time3, "series_dups": case_series_dups}


def run(args):
    name, policy, k = args
    warnings.simplefilter("ignore")
    try:
        res = CASES[name](policy, k)
    except Exception as e:  # noqa: BLE001
        res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
    return json.dumps({"reading": name, "policy": policy, "k": k, **res}, default=str)


def main():
    label = sys.argv[1]
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    names = sys.argv[3:] or list(CASES)
    jobs = [(n, p, k) for n in names for p in M for k in (1, M[p] - 1, 2 * M[p])]
    Path("out").mkdir(exist_ok=True)
    import ectype
    with open(f"out/probe-{label}.jsonl", "w") as f:
        f.write(json.dumps({"engine": ectype.__file__}) + "\n")
        with mp.get_context("spawn").Pool(procs) as pool:
            for line in pool.imap_unordered(run, jobs):
                f.write(line + "\n")
                f.flush()


if __name__ == "__main__":
    main()
