"""Protocol 0.4-F2: no stored number gives back a count below the minimum.

Fabricated tables with ``k`` plants (empty cells, also in columns that take part in a key, a
sum, an ordering and a dependency; a rare label; a rare boolean level; a rare value; rows that
break a suggested ordering). Each fit is saved and compared with the fit without the plants. The rule (ADR-0031): a count
below the minimum is stored as none; a count whose complement is below the minimum as the
total; every other count as a multiple of the minimum; the row count as it is.
"""

from __future__ import annotations

import functools
import json
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from fingerprint_diff import flatten

import ectype
from ectype.fingerprint.disclosure import POLICIES, count_minimum

pytestmark = pytest.mark.slow

M = {"standard": 10, "strict": 20}
#: what moves with any row of the table: statistics over at least the minimum of rows. The
#: quality record (ADR-0027) is held for its own fix of the same pattern and is not judged here.
QUALITY = "diagnostics/quality.json"


def _empty_cells(k: int, n: int = 10_000) -> pl.DataFrame:
    """A numeric, a categorical, a date and a boolean column, ``k`` empty cells in each."""
    rng = np.random.default_rng(0)
    x = rng.normal(50, 10, n).round(1).tolist()
    c = rng.choice(["a", "b", "c"], n).tolist()
    d = (np.datetime64("2024-01-01") + rng.integers(0, 365, n).astype("timedelta64[D]")).tolist()
    b = (rng.random(n) < 0.3).tolist()
    for i in range(k):
        x[i * 7] = None
        c[i * 11 + 1] = None
        d[i * 13 + 2] = None
        b[i * 17 + 3] = None
    return pl.DataFrame({"x": x, "c": c, "d": d, "b": b, "y": rng.integers(0, 100, n)})


@functools.cache
def _saved(tmp: str, name: str, policy: str, df_key: tuple) -> Path:
    kind, k = df_key
    df = {"empty": _empty_cells, "structured": _structured}[kind](k)
    path = Path(tmp) / f"{kind}-{k}-{name}-{policy}.dfp"
    ectype.Profiler(policy=policy, seed=0).fit(df).save(path)
    return path


@pytest.fixture(scope="module")
def tmp(tmp_path_factory) -> str:
    return str(tmp_path_factory.mktemp("small_counts"))


def _manifest(path: Path) -> dict:
    with zipfile.ZipFile(path) as zf:
        return json.loads(zf.read("manifest.json"))


def _structured(k: int, n: int = 6000) -> pl.DataFrame:
    """Columns that take part in structure (the release review's review table): a unique key,
    ``total = a + b``, ``start <= end``, ``zip -> city``. ``k`` empty cells in each of ``id``,
    ``b``, ``end`` and ``city``."""
    rng = np.random.default_rng(7)
    ident = [f"C{100000 + i}" for i in rng.permutation(n)]
    a = rng.integers(10, 500, n)
    b = rng.integers(0, 300, n)
    total = (a + b).tolist()
    b = b.tolist()
    start = np.datetime64("2023-01-01") + rng.integers(0, 600, n).astype("timedelta64[D]")
    end = (start + rng.integers(0, 90, n).astype("timedelta64[D]")).tolist()
    zips = rng.integers(0, 40, n)
    city = [f"city{z % 12}" for z in zips]
    zipc = [f"{10000 + int(z)}" for z in zips]
    grp = rng.choice(["x", "y", "z"], n).tolist()
    for i in range(k):
        ident[i * 5] = None
        b[i * 7 + 1] = None
        end[i * 11 + 2] = None
        city[i * 13 + 3] = None
    return pl.DataFrame({"id": ident, "a": a, "b": b, "total": total, "start": start.tolist(),
                         "end": end, "zip": zipc, "city": city, "grp": grp})


#: what a fit stores that counts, or follows from, empty cells and rows that break a relationship
def _structure_counts(man: dict) -> dict:
    out: dict = {}
    for col in man["columns"]:
        out[f"columns.{col['name']}"] = (col.get("null_fraction"), col.get("nullable"),
                                         col.get("n_unique"), col.get("role"),
                                         col.get("confidence"),
                                         [x for x in col.get("notes", []) if "%" in x
                                          or "rows" in x])
    out["missingness"] = sorted(man["model"]["missingness"])
    out["joint columns"] = man["model"]["joint"]["params"].get("columns")
    out["transforms"] = [(t.get("kind"), t.get("target"), (t.get("params") or {}).get("signed"))
                         for t in man["model"].get("transforms", [])]
    for s in man.get("constraints", {}).get("suggested", []):
        ev = s.get("evidence", {})
        out[f"rule {s['expression']}"] = (s["support"], s["violations"], ev.get("soft"),
                                          ev.get("violation_rate"), s.get("confidence_label"),
                                          s.get("candidates_screened"))
    diag = man.get("diagnostics", {})
    for i, rec in enumerate((diag.get("sums") or {}).get("applied", [])):
        out[f"sum {i}"] = (rec.get("support"), rec.get("violation_rate"), rec.get("tolerance"))
    for i, rec in enumerate((diag.get("entities") or {}).get("applied", [])):
        anchor = rec.get("anchor") or {}
        out[f"entity {i}"] = (anchor.get("exception_rate"), anchor.get("tolerance"),
                              anchor.get("consistent_keys"))
    for i, rec in enumerate((diag.get("entities") or {}).get("checks", [])):
        out[f"entity check {i}"] = (rec.get("disagree_source"), rec.get("found_source"))
    for i, rec in enumerate((diag.get("structure") or {}).get("applied", [])):
        out[f"structure {i}"] = (rec.get("violation_rate"), rec.get("signed"),
                                 rec.get("clamped_rows"), rec.get("tolerance"))
    out["targets"] = (man["targets"].get("n_calibration"), man["targets"].get("n_sealed"),
                      man["targets"].get("sealed_families"))
    return out


def _changed(a: dict, b: dict) -> dict:
    return {key: (a.get(key), b.get(key)) for key in set(a) | set(b) if a.get(key) != b.get(key)}


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("kind", ["empty", "structured"])
def test_fewer_empty_cells_than_the_minimum_are_fitted_as_none(tmp, kind, policy):
    """With ``k < m`` empty cells in a column the fit stores what the fit without them stores
    (against the fit with none, protocol 0.4-F2 part A): no share of empty cells, no indicator,
    no missing-value target, no violation of a key, a sum, an ordering or a dependency, no
    note; at ``k = m`` the empty cells are stored (the rule's own step)."""
    m = M[policy]
    none = _manifest(_saved(tmp, "plain", policy, (kind, 0)))
    for k in (1, 3, m - 1):
        got = _manifest(_saved(tmp, "plain", policy, (kind, k)))
        changed = _changed(_structure_counts(none), _structure_counts(got))
        assert not changed, (kind, k, changed)
        assert all(c["null_fraction"] == 0.0 for c in got["columns"]), k
        assert not got["model"]["missingness"], k
    at = _manifest(_saved(tmp, "plain", policy, (kind, m)))
    assert any(c["null_fraction"] > 0 for c in at["columns"])


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_shares_of_empty_cells_are_multiples_of_the_minimum(tmp, policy):
    m, n = M[policy], 10_000
    for k in (m, m + 3, 3 * m - 1):
        man = _manifest(_saved(tmp, "plain", policy, ("empty", k)))
        for col in man["columns"]:
            if col["name"] == "y":
                continue
            count = col["null_fraction"] * n
            assert round(count) % m == 0 and abs(count - round(count)) < 1e-6, (k, col)
            assert abs(round(count) - k) <= m
        for spec in man["model"]["missingness"].values():
            count = spec["params"]["rate"] * n
            assert round(count) % m == 0 and abs(count - round(count)) < 1e-6, (k, spec)


def test_research_keeps_exact_counts(tmp):
    man = _manifest(_saved(tmp, "plain", "research", ("empty", 3)))
    assert {c["name"]: c["null_fraction"] for c in man["columns"]}["x"] == 0.0003
    assert count_minimum(POLICIES["research"]) == 1


def test_flatten_reads_every_member(tmp):
    flat = flatten(_saved(tmp, "plain", "standard", ("empty", 0)))
    assert any(k.startswith("manifest.json:") for k in flat)
    assert any(k.endswith(".npy") for k in flat)


# -- other plants: a rare label, a rare boolean level, a rare discrete value, rows that break
#    a suggested ordering ------------------------------------------------------------------

def _plants(kind: str, k: int, n: int = 5_000) -> pl.DataFrame:
    rng = np.random.default_rng(1)
    c = rng.choice(["a", "b", "c"], n).astype(object)
    flag = np.zeros(n, dtype=bool)
    grade = rng.integers(1, 6, n)
    start = rng.integers(0, 1_000, n)
    end = start + rng.integers(1, 50, n)
    if kind == "label":
        c[:k] = "d"
    elif kind == "flag":
        flag[:k] = True
    elif kind == "value":
        grade[:k] = 99
    elif kind == "ordering":
        end[:k] = start[:k] - 5
    return pl.DataFrame({"c": c.astype(str), "flag": flag, "grade": grade, "start": start,
                         "end": end, "x": rng.normal(0, 1, n)})


#: stored numbers that count rows, labels or values (protocol 0.4-F2, part B); after the fix a
#: plant of fewer rows than the minimum leaves every one of them as it is without the plant
def _counts(man: dict) -> dict:
    out = {}
    for col in man["columns"]:
        out[f"columns.{col['name']}.null_fraction"] = col.get("null_fraction")
        out[f"columns.{col['name']}.n_unique"] = col.get("n_unique")
        out[f"columns.{col['name']}.notes"] = [x for x in col.get("notes", [])
                                               if "merged" in x or "pooled" in x]
    out["pooled_categories"] = man["disclosure_diagnostics"].get("pooled_categories")
    out["missingness"] = sorted(man["model"]["missingness"])
    for s in man.get("constraints", {}).get("suggested", []):
        ev = s.get("evidence", {})
        out[f"rule {s['expression']}"] = (s["support"], s["violations"], ev.get("soft"),
                                          ev.get("violation_rate"))
    return out


def _labels(path: Path) -> dict:
    flat = flatten(path)
    return {k: v.tolist() for k, v in flat.items()
            if k.startswith("arrays/marginal.") and "labels" in k}


@functools.cache
def _plant_fit(tmp: str, kind: str, k: int, policy: str) -> Path:
    path = Path(tmp) / f"plant-{kind}-{k}-{policy}.dfp"
    ectype.Profiler(policy=policy, seed=0).fit(_plants(kind, k)).save(path)
    return path


def _label_order_holds(path: Path, n: int = 5_000) -> None:
    """The stored order of the categorical's labels is a function of the stored counts and
    nothing else (ADR-0031, the release review's decision of 2026-11-29): the labels sorted by stored
    count, descending, then by the label (``__other__`` last); and the planted label ``d`` is
    stored nowhere, in no array and in no text of the file."""
    flat = flatten(path)
    (labels,) = ([str(v) for v in a] for key, a in flat.items()
                 if key.startswith("arrays/marginal.clabels-"))
    (probs,) = (np.asarray(a, dtype=np.float64) for key, a in flat.items()
                if key.startswith("arrays/marginal.cprobs-"))
    stored = {lb: int(round(p * n)) for lb, p in zip(labels, probs, strict=True)}
    plain = [lb for lb in labels if lb != "__other__"]
    assert plain == sorted(plain, key=lambda lb: (-stored[lb], lb)), stored
    assert labels[len(plain):] in ([], ["__other__"]), labels
    for key, value in flat.items():
        if isinstance(value, np.ndarray):
            assert not (value.dtype.kind in "US" and "d" in value.astype(str)), key
        else:
            assert value != "d", key


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("kind", ["label", "flag", "value", "ordering"])
def test_a_plant_below_the_minimum_changes_no_stored_count(tmp, kind, policy):
    m = M[policy]
    none = _plant_fit(tmp, kind, 0, policy)
    for k in (1, m - 1):
        got = _plant_fit(tmp, kind, k, policy)
        a, b = _counts(_manifest(none)), _counts(_manifest(got))
        changed = {key: (a.get(key), b.get(key)) for key in set(a) | set(b)
                   if a.get(key) != b.get(key)}
        assert not changed, (kind, k, changed)
        if kind == "label":
            # restated with the release review's word (2026-11-29; detectors B's form, approved
            # for the 0.3.2 development line 2026-11-30): the k planted rows of ``d`` move the exact counts of
            # the others, and so their stored partition's remainder edge (outside by design);
            # the invariant holds on plant and control alike
            _label_order_holds(got)
            _label_order_holds(none)
        else:
            assert _labels(got) == _labels(none), (kind, k)
    # at the minimum the plant is a stored value (the rule's own step)
    if kind in ("label", "value"):
        assert _counts(_manifest(_plant_fit(tmp, kind, m, policy))) != _counts(_manifest(none))
