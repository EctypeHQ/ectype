"""Fabricated tables for the remainders below the minimum (protocol 0.4-F1).

Each builder plants a combination held by a chosen number of rows. ``pair`` is the table of
``benchmarks/privacy/repro_pair_below_minimum.py``. The others keep every column's marginal
fixed while the plant moves (the rows that leave a stored cell of one parent level go back to
another), so that a stored number of the planted level can be compared with the fit without
the plant exactly, without the column's own marginal moving with it.
"""

from __future__ import annotations

import numpy as np
import polars as pl

import ectype

DEPTS = ["ops", "sales", "it", "hr"]
SHIFTS = ["day", "night", "evening", "weekend"]


def pair(k: int, n: int = 5000) -> pl.DataFrame:
    """The reproduction's table: ``shift`` is ``night`` only in ``ops``, and ``k`` rows of
    ``hr`` are ``night``."""
    rng = np.random.default_rng(0)
    dept = rng.choice(DEPTS, n)
    shift = np.where(dept == "ops", rng.choice(["night", "day"], n), "day")
    shift[np.flatnonzero(dept == "hr")[:k]] = "night"
    return pl.DataFrame({"dept": dept, "shift": shift})


def cells(plant: tuple[int, ...], n: int = 6000, seed: int = 2) -> pl.DataFrame:
    """``ops`` holds the four shifts, every other department only ``day``. The first rows of
    ``hr`` get ``plant[i]`` rows of ``SHIFTS[i + 1]``; as many ``ops`` rows of that shift
    become ``day``, so the marginal of ``shift`` and of ``dept`` is the same for every plant."""
    rng = np.random.default_rng(seed)
    dept = rng.choice(DEPTS, n)
    shift = np.where(dept == "ops", rng.choice(SHIFTS, n, p=[.4, .2, .2, .2]), "day")
    hr = np.flatnonzero(dept == "hr")
    start = 0
    for i, c in enumerate(plant):
        label = SHIFTS[i + 1]
        shift[hr[start:start + c]] = label
        start += c
        shift[np.flatnonzero((dept == "ops") & (shift == label))[:c]] = "day"
    return pl.DataFrame({"dept": dept, "shift": shift})


def three(k: int, n: int = 6000) -> pl.DataFrame:
    """Four columns: ``dept``, ``shift`` (``night`` only in ``ops``), ``site`` (depends on
    ``dept``) and ``hours`` (longer at night). ``k`` rows of ``hr`` are ``night``; as many
    ``ops`` night rows become ``day``."""
    rng = np.random.default_rng(1)
    dept = rng.choice(DEPTS, n)
    shift = np.where(dept == "ops", rng.choice(["night", "day"], n), "day")
    site = np.where(dept == "ops", rng.choice(["plant", "depot"], n),
                    rng.choice(["office", "plant"], n, p=[.8, .2]))
    shift[np.flatnonzero(dept == "hr")[:k]] = "night"
    shift[np.flatnonzero((dept == "ops") & (shift == "night"))[:k]] = "day"
    hours = np.round(rng.normal(8.0, 1.0, n) + 2.0 * (shift == "night"), 1)
    return pl.DataFrame({"dept": dept, "shift": shift, "site": site, "hours": hours})


def numeric(k: int, n: int = 5000) -> pl.DataFrame:
    """A numeric child with an atom: ``bonus`` is 0 outside ``ops`` and a positive amount in
    ``ops``. ``k`` rows of ``hr`` get a positive bonus; as many ``ops`` rows get 0."""
    rng = np.random.default_rng(3)
    dept = rng.choice(DEPTS, n)
    amount = np.round(np.exp(rng.normal(6.0, 0.5, n)), 0)
    bonus = np.where(dept == "ops", amount, 0.0)
    bonus[np.flatnonzero(dept == "hr")[:k]] = amount[:k]
    bonus[np.flatnonzero(dept == "ops")[:k]] = 0.0
    return pl.DataFrame({"dept": dept, "bonus": bonus})


# -- what the fingerprint stores ----------------------------------------------------------------

def cpt_row(fp: ectype.Fingerprint, child: str, level: str) -> dict[str, float] | None:
    """The stored conditional table of ``child``, row ``level`` (``None`` without a table)."""
    enc = fp.manifest.model.model_dump()["encodings"].get(child) or {}
    arrays = enc.get("arrays") or {}
    if "cpt" not in arrays:
        return None
    cpt = np.asarray(fp.arrays.get(arrays["cpt"]), dtype=float)
    parents = [str(x) for x in fp.arrays.get(arrays["cpt_parent_labels"]).tolist()]
    children = [str(x) for x in fp.arrays.get(arrays["cpt_child_labels"]).tolist()]
    return dict(zip(children, cpt[parents.index(level)].tolist()))


def marginal_probs(fp: ectype.Fingerprint, column: str) -> dict[str, float]:
    """The stored marginal of a categorical column, by label."""
    spec = fp.manifest.model.marginals[column]
    labels = [str(x) for x in fp.arrays.get(spec.arrays["labels"]).tolist()]
    probs = np.asarray(fp.arrays.get(spec.arrays["probs"]), dtype=float)
    return dict(zip(labels, probs.tolist()))


def chain_leaves(fp: ectype.Fingerprint, df: pl.DataFrame, child: str, parent: str,
                 level: str) -> list[np.ndarray]:
    """For every tree of ``child`` in a chain copula: the cell probabilities (before the tilt)
    of the leaves the source rows with ``parent == level`` fall into, one row per distinct
    leaf. For a categorical child the columns are its labels in sorted order; for a numeric
    one its cells (its atoms, then "continuous")."""
    gen = ectype.Generator(fp)
    joint = gen.joint
    assert joint.kind == "chain_copula"
    z = gen.encoder.encode(df, np.random.default_rng(0))
    j = list(joint.columns).index(child)
    leaves, _ = joint.leaf_rows(z)[j]
    rt = joint._runtime[j]
    codec = next((c for c in gen.encoder._codecs if c.col.name == child), None)
    order = getattr(codec, "order", None)
    base = rt.base
    if order is not None and base.shape[1] == len(order):
        labels = codec.label_array()
        by_label = np.zeros_like(base)
        by_label[:, np.asarray(order)] = base            # latent order -> label order
        base = by_label[:, np.argsort(labels)]
    rows = (df[parent] == level).to_numpy()
    out = []
    for t in range(leaves.shape[0]):
        reached = np.unique(leaves[t][rows & (leaves[t] >= 0)])
        out.append(base[reached])
    return out


def count(df: pl.DataFrame, **where: object) -> int:
    mask = np.ones(df.height, dtype=bool)
    for col, value in where.items():
        v = df[col].to_numpy()
        mask &= (v > 0) if value == ">0" else (v == value)
    return int(mask.sum())
