"""Reproduction: a pair of labels held by fewer rows than ``rare_cell_min`` leaves a trace.

Found on 2026-11-28 by the planted-record audit (protocol 0.4-R5) on a fabricated table, before
the protocol's measurement was run. This script needs no data: it builds a two-column table of
5,000 fabricated rows in which ``shift`` is ``night`` only in department ``ops``, then writes
``night`` into ``k`` rows of department ``hr``. The pair (``hr``, ``night``) is then held by
exactly ``k`` rows. The policy promises that a pair held by fewer than ``rare_cell_min`` rows
(10 under ``standard``, 20 under ``strict``) is not stored.

It prints, for each ``k``:

* **file**: the stored conditional table ``P(shift | dept)`` (fingerprint member
  ``model.encodings.shift`` -> ``arrays/cpt``), row ``hr``, column ``night``. Written by
  ``profiling/conditional.py::fit_cpt``: inside a parent level, cells below ``rare_cell_min``
  are suppressed, their pooled mass is rounded *up* to ``rare_cell_min`` and spread over the
  suppressed cells in proportion to the marginal. With one suppressed cell all of it lands on
  that cell, so a single row is stored as ``rare_cell_min`` rows.
* **output, default model** (chain copula): (``hr``, ``night``) rows among 100,000 generated
  rows. In ``models/chain.py`` a leaf pools its cells below ``cell_min`` into a *rest*; a rest
  of at least ``cell_min / 2`` rows is rounded up to ``cell_min`` (``_pool``) and spread over
  the atoms the leaf does not store, like its parent node (``_ChainColumn._dense``). With one
  such atom the whole rest lands on it.
* **output, fast model** (Gaussian copula, ``effort="fast"``), which samples from the table
  above.

Run from the repository root::

    python benchmarks/privacy/repro_pair_below_minimum.py            # standard
    python benchmarks/privacy/repro_pair_below_minimum.py strict

The numbers are a measurement on this fabricated table, not a general rate.
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

import ectype


def table(k: int, n: int = 5000) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    dept = rng.choice(["ops", "sales", "it", "hr"], n)
    shift = np.where(dept == "ops", rng.choice(["night", "day"], n), "day")
    shift[np.flatnonzero(dept == "hr")[:k]] = "night"
    return pl.DataFrame({"dept": dept, "shift": shift})


def stored_share(fp: ectype.Fingerprint) -> float | None:
    enc = fp.manifest.model.model_dump()["encodings"].get("shift") or {}
    arrays = enc.get("arrays") or {}
    if "cpt" not in arrays:
        return None
    cpt = np.asarray(fp.arrays.get(arrays["cpt"]), dtype=float)
    parents = [str(x) for x in fp.arrays.get(arrays["cpt_parent_labels"]).tolist()]
    children = [str(x) for x in fp.arrays.get(arrays["cpt_child_labels"]).tolist()]
    return float(cpt[parents.index("hr"), children.index("night")])


def generated(fp: ectype.Fingerprint, seed: int = 0) -> int:
    g = ectype.Generator(fp).generate(100_000, seed=seed)
    return int(((g["dept"] == "hr") & (g["shift"] == "night")).sum())


def main(policy: str) -> None:
    m = 10 if policy == "standard" else 20
    ks = sorted({0, 1, m // 2 - 1, m // 2, m - 1, m})
    n_hr = int((table(0)["dept"] == "hr").sum())
    print(f"policy {policy}: rare_cell_min {m}; department hr has {n_hr} rows")
    print(f"{'k':>3}  {'file P(night|hr)':>17}  {'default output':>15}  {'fast output':>12}  "
          f"{'k rows at their real rate':>26}")
    for k in ks:
        df = table(k)
        fp = ectype.Profiler(policy=policy, seed=0).fit(df)
        fast = ectype.Profiler(policy=policy, seed=0, effort="fast").fit(df)
        share = stored_share(fp)
        print(f"{k:>3}  {share if share is not None else float('nan'):>17.4f}  "
              f"{generated(fp):>15,}  {generated(fast):>12,}  {k / 5000 * 100_000:>26,.0f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "standard")
