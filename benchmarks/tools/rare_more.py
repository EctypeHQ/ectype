"""The rare level beside other rare columns, and one filled row under ``research``.

    python benchmarks/tools/rare_more.py lone  <k> <table rows> <policy> <out.json>
    python benchmarks/tools/rare_more.py bools <k> <table rows> <policy> <out.json>
    python benchmarks/tools/rare_more.py research1 <kind> <k> <out.json>

``lone``: the table of ``tests/statistical/test_lone_value.py::table(k, "one", n=<rows>)``
(a copy, as at 6f55374e): four ordinary columns and six columns of one value (a number, a
whole number, a text, a date, a timestamp, a boolean), each filled on its own ``k`` rows,
row ``(37 j + 5 i) mod n`` of column ``i``, empty elsewhere. ``bools``: the same arrangement
with six ordinary boolean features in place of the six columns, true on the same rows and
false elsewhere. One fit (``seed=0``), 20,000 rows generated with seeds 1, 2, 3: the rare cells
(filled, or true) per column and seed.

``research1``: the frame of ``tests/unit/test_below_minimum_lone.py::_frame`` (a copy, as at
3e3ae8e3): 1,000 rows, ``x`` empty but for ``k`` rows (every seventh row) holding the planted
value of ``kind``, and a noise column; fitted under ``research``. Filled cells of ``x`` in
20,000 rows for seeds 1 to 5, and in the test's own draw (2,000 rows, seed 1); what the file
holds of ``x`` (role, stored constant, the indicator's encoding and marginal, ``requires``).
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

GENERATED = 20_000

LONE: dict[str, Any] = {
    "x_f": 734561.25,
    "x_i": 8675309,
    "x_t": "QZX-lone-77",
    "x_d": date(1961, 3, 17),
    "x_dt": datetime(1961, 3, 17, 13, 47, 29),
    "x_b": True,
}
DTYPES: dict[str, pl.DataType] = {
    "x_f": pl.Float64(), "x_i": pl.Int64(), "x_t": pl.String(), "x_d": pl.Date(),
    "x_dt": pl.Datetime("us"), "x_b": pl.Boolean(),
}
KINDS = {
    "float": (pl.Float64, 734561.25),
    "int": (pl.Int64, 734561),
    "text": (pl.String, "QZX-lone-77"),
    "date": (pl.Date, date(1961, 3, 17)),
    "bool": (pl.Boolean, True),
}


def arrangement(kind: str, k: int, n: int) -> pl.DataFrame:
    r = np.random.default_rng(3)
    cols: dict[str, Any] = {
        "noise": r.normal(0, 1, n),
        "count": r.integers(0, 50, n),
        "grp": r.choice(["a", "b", "c"], n),
        "day": [date(2020, 1, 1) + timedelta(days=int(x)) for x in r.integers(0, 365, n)],
    }
    for ci, c in enumerate(LONE):
        rows = [(j * 37 + ci * 5) % n for j in range(k)]
        if kind == "lone":
            vals: list[Any] = [None] * n
            for pos in rows:
                vals[pos] = LONE[c]
            cols[c] = pl.Series(vals, dtype=DTYPES[c])
        else:
            flags = [False] * n
            for pos in rows:
                flags[pos] = True
            cols[c] = pl.Series(flags, dtype=pl.Boolean)
    return pl.DataFrame(cols)


def research_frame(kind: str, k: int) -> pl.DataFrame:
    dt, value = KINDS[kind]
    col: list[Any] = [None] * 1000
    for i in range(k):
        col[i * 7] = value
    return pl.DataFrame({"x": pl.Series(col, dtype=dt),
                         "noise": np.random.default_rng(3).normal(0, 1, 1000)})


def fit(policy: str, df: pl.DataFrame) -> tuple[Any, float]:
    import ectype

    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(policy, seed=0).fit(df)
    return fp, round(time.time() - t0, 1)


def generate(fp: Any, n: int, seed: int) -> pl.DataFrame:
    import ectype

    return ectype.Generator(fp).generate(n, seed=seed)


def role(fp: Any, name: str) -> str | None:
    try:
        col = next(c for c in fp.manifest.columns if c.name == name)
        return str(getattr(col.role, "value", col.role))
    except Exception as e:  # noqa: BLE001 (written down, not fatal)
        return f"? {type(e).__name__}"


def has_indicator(fp: Any, name: str) -> bool | None:
    try:
        return "__empty__" + name in (fp.manifest.model.encodings or {})
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    import ectype

    mode = sys.argv[1]
    rec: dict[str, Any] = {"mode": mode, "engine": ectype.__version__, "file": ectype.__file__}
    if mode in ("lone", "bools"):
        k, n, policy, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
        fp, secs = fit(policy, arrangement(mode, k, n))
        rare: dict[str, list[int]] = {c: [] for c in LONE}
        odd: dict[str, list[int]] = {c: [] for c in LONE}
        for seed in (1, 2, 3):
            g = generate(fp, GENERATED, seed)
            for c in LONE:
                s = g[c]
                if mode == "lone":
                    filled = s.drop_nulls()
                    rare[c].append(filled.len())
                    odd[c].append(int((filled != LONE[c]).sum()))
                else:
                    rare[c].append(int(s.fill_null(False).sum()))
                    odd[c].append(int(s.null_count()))
        rec.update({"k": k, "n": n, "policy": policy, "rare": rare, "neither_side": odd,
                    "roles": {c: role(fp, c) for c in LONE},
                    "indicator": {c: has_indicator(fp, c) for c in LONE}, "fit_s": secs})
    elif mode == "research1":
        kind, k, out = sys.argv[2], int(sys.argv[3]), sys.argv[4]
        fp, secs = fit("research", research_frame(kind, k))
        filled = [generate(fp, GENERATED, s)["x"].drop_nulls().len() for s in (1, 2, 3, 4, 5)]
        test_draw = generate(fp, 2000, 1)["x"].drop_nulls().len()
        model = fp.manifest.model
        marginal = None
        try:
            spec = (model.marginals or {}).get("__empty__x")
            if spec is not None:
                marginal = {"kind": spec.kind, "params": json.loads(json.dumps(spec.params, default=str))}
        except Exception as e:  # noqa: BLE001
            marginal = f"? {type(e).__name__}"
        constants = getattr(model, "constants", None) or {}
        try:  # computed when the manifest is serialised (ADR-0028)
            requires = fp.manifest.model_dump(mode="json").get("requires", [])
        except Exception as e:  # noqa: BLE001
            requires = f"? {type(e).__name__}"
        rec.update({"kind": kind, "k": k, "policy": "research", "filled_20000": filled,
                    "filled_test_draw_2000_seed1": test_draw, "role": role(fp, "x"),
                    "constant": str(constants.get("x")), "indicator": has_indicator(fp, "x"),
                    "indicator_marginal": marginal,
                    "requires": requires,
                    "fit_s": secs})
    elif mode == "researchbool":
        # B's frame with an ordinary boolean feature: true on k rows (every seventh), false
        # on the others; under research
        k, out = int(sys.argv[2]), sys.argv[3]
        flags = [False] * 1000
        for i in range(k):
            flags[i * 7] = True
        df = pl.DataFrame({"x": pl.Series(flags, dtype=pl.Boolean),
                           "noise": np.random.default_rng(3).normal(0, 1, 1000)})
        fp, secs = fit("research", df)
        true = []
        for s in (1, 2, 3, 4, 5):
            x = generate(fp, GENERATED, s)["x"]
            true.append(int(x.fill_null(False).sum()))
        rec.update({"k": k, "policy": "research", "true_20000": true, "role": role(fp, "x"),
                    "fit_s": secs})
    else:
        raise SystemExit(f"unknown mode {mode!r}")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rec, f, default=str)
        f.write("\n")


if __name__ == "__main__":
    main()
