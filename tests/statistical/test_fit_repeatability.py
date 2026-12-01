"""Fits of one table store, generate and report the same, also on many threads and in
another process.

polars fixes the size of its thread pool when it is imported, and the order in which an
unordered result comes back (``group_by`` without ``maintain_order=True``, ``unique``,
``value_counts``) depends on its threads and, for text keys, on a hash seed drawn in each
process. So each fit here runs in a fresh Python process with ``POLARS_MAX_THREADS=8`` set
before the import (eight threads can be made on any machine: the test is never skipped) and
``PYTHONHASHSEED`` taken out of its environment. Two such processes fit one fabricated table
several times each; the test requires every stored member of the file (the creation time
aside), the generated rows and the data quality analysis equal from fit to fit.

The stored spread of a panel's out-of-range share (``validation/panel.py``) is repaired in
release 0.3.1 and has a test of its own; the tables here are not panels.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

#: what differs between two fits of one table by design: the creation time (to the second)
#: and the checksum list, which covers the manifest
CREATION = {"manifest.json.provenance.created_at", "checksums.sha256"}
THREADS = 8
FITS = 4
PROCESSES = 2

CHILD = r"""
import hashlib, json, re, sys, tempfile, zipfile
from pathlib import Path

import numpy as np
import polars as pl

import ectype
from ectype.profiler import Profiler

case, policy, fits = sys.argv[1], sys.argv[2], int(sys.argv[3])


def flat(obj, prefix, out):
    if isinstance(obj, dict):
        if not obj:
            out[prefix] = {}
        for key, v in obj.items():
            flat(v, f"{prefix}.{key}", out)
    elif isinstance(obj, list):
        if not obj:
            out[prefix] = []
        for i, v in enumerate(obj):
            flat(v, f"{prefix}[{i}]", out)
    else:
        out[prefix] = obj


def token_ties():
    # four missing-value words on exactly as many rows each, each in two spellings on equal
    # rows, beside six colours on equal rows
    words = ["N/A", "n/a", "none", "None", "null", "NULL", "unknown", "Unknown"]
    note = [w for w in words for _ in range(30)]
    colours = ["red", "green", "blue", "grey", "black", "white"]
    note += [colours[i % 6] for i in range(2400 - len(note))]
    r = np.random.default_rng(61)
    return pl.DataFrame({"note": r.permutation(np.array(note, dtype=object)).tolist(),
                         "x": np.round(r.normal(10, 3, 2400), 2),
                         "y": r.integers(0, 6, 2400)}), {}


def label_ties():
    # a city in two spellings on exactly as many rows each; a key whose attribute takes two
    # values on equal rows on 30 of its 120 values
    n = 2400
    city = ["Oslo", "oslo", "Lima", "LIMA", "Faro", "faro", "Nice", "NICE"] * (n // 8)
    keys = [f"K{i % 120:03d}" for i in range(n)]
    attr = [f"A{i % 120 % 7}" if i % 120 >= 30 or (i // 120) % 2 else f"B{i % 120 % 5}"
            for i in range(n)]
    r = np.random.default_rng(62)
    return pl.DataFrame({"city": r.permutation(np.array(city, dtype=object)).tolist(),
                         "key": keys, "attr": attr,
                         "x": np.round(r.normal(10, 3, n), 2)}), {}


if case == "examples":
    # the rows the page of examples marks for two findings, found again from the data as the
    # page finds them, many times in this process
    from ectype.quality.examples import _finder

    df, _ = label_ties()
    out = {}
    for f in ({"check": "label_variants", "columns": ["city"]},
              {"check": "key_attribute_conflicts", "columns": ["key", "attr"]}):
        seen = {hashlib.sha256(np.asarray(_finder(f)(df)).tobytes()).hexdigest()
                for _ in range(fits)}
        out[f["check"]] = sorted(seen)
    print(json.dumps({"ectype": ectype.__file__, "threads": pl.thread_pool_size(),
                      "files": [out]}))
    sys.exit(0)


def relational(fits):
    # made-up customers and their orders; the parent-child associations are Spearman
    # correlations of a parent column with the mean of a child column per parent, where two
    # parents whose means are equal on paper must stay equal in the last bit
    from ectype.fingerprint.schema import ColumnSchema
    from ectype.relational import RelationalProfiler, RelationalSchema, Relationship
    from ectype.relational.fit import child_means

    rng = np.random.default_rng(3)
    n = 600
    seg = rng.choice(["basic", "plus", "premium"], size=n, p=[0.5, 0.3, 0.2])
    rate = np.select([seg == "basic", seg == "plus"], [1.0, 3.0], 6.0)
    customers = pl.DataFrame({"customer_id": np.arange(1, n + 1), "segment": seg,
                              "income": np.round(np.exp(rng.normal(10.5, 0.5, n)), 2)})
    cid = np.repeat(np.arange(1, n + 1), rng.poisson(rate))
    orders = pl.DataFrame({"order_id": np.arange(1, cid.size + 1), "customer_id": cid,
                           "amount": np.round(np.exp(rng.normal(3.5, 0.4, cid.size)), 2),
                           "channel": rng.choice(["web", "store", "phone"], size=cid.size)})
    schema = RelationalSchema(tables={"customers": "customer_id", "orders": "order_id"},
                              relationships=[Relationship(parent="customers",
                                                          parent_key="customer_id",
                                                          child="orders",
                                                          child_fk="customer_id")])
    col = {"amount": ColumnSchema(name="amount", logical_type="continuous",
                                  physical_dtype="Float64")}
    out = []
    for i in range(fits):
        rfp = RelationalProfiler(schema, policy, seed=1).fit(
            {"customers": customers, "orders": orders})
        doc = {}
        flat(json.loads(rfp.section.model_dump_json()), "relational", doc)
        # the per-parent means themselves, many times (another value comes in a few calls
        # in a hundred)
        means = {hashlib.sha256(child_means(customers["customer_id"], orders, "customer_id",
                                            col)["amount"].tobytes()).hexdigest()
                 for _ in range(25)}
        doc["child means"] = sorted(means)
        out.append(doc)
    return out


def declared_ties():
    # a column declared a boolean whose second and third values hold exactly as many rows
    r = np.random.default_rng(71)
    flag = ["yes"] * 2000 + ["no"] * 247 + ["maybe"] * 247 + ["later"] * 247 + ["never"] * 247
    flag += ["n/k"] * (3000 - len(flag))
    return pl.DataFrame({"flag": r.permutation(np.array(flag, dtype=object)).tolist(),
                         "x": np.round(r.normal(0, 1, 3000), 3),
                         "k": r.integers(0, 9, 3000)}), {
        "overrides": {"flag": {"logical_type": "boolean"}}}


def dates_ties():
    # 6,000 distinct dates written as text, each once, half as YYYY-MM-DD and half as
    # DD/MM/YYYY: every count is 1, so which 5,000 values the check of dates kept as text
    # reads is a tie
    import datetime as dt

    r = np.random.default_rng(91)
    days = r.permutation(np.arange(6000))
    base = dt.date(2000, 1, 1)
    text = [(base + dt.timedelta(days=int(d))).strftime("%Y-%m-%d" if i % 2 else "%d/%m/%Y")
            for i, d in enumerate(days)]
    return pl.DataFrame({"when": text, "x": np.round(r.normal(0, 1, 6000), 3)}), {}


TABLES = {"token_ties": token_ties, "declared_ties": declared_ties, "dates_ties": dates_ties}
if case == "relational":
    print(json.dumps({"ectype": ectype.__file__, "threads": pl.thread_pool_size(),
                      "files": relational(fits)}, default=str))
    sys.exit(0)

df, kw = TABLES[case]()
files = []
with tempfile.TemporaryDirectory() as tmp:
    for i in range(fits):
        fp = Profiler(policy, seed=0, **kw).fit(df)
        path = Path(tmp) / f"fit{i}.dfp"
        fp.save(path)
        out = {}
        with zipfile.ZipFile(path) as zf:
            for member in sorted(zf.namelist()):
                data = zf.read(member)
                key = re.sub(r"-[0-9a-f]{12}(\.npy)$", r"\1", member)
                try:
                    flat(json.loads(data), key, out)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    out[key] = "sha256:" + hashlib.sha256(data).hexdigest()
        rows = ectype.Generator.from_fingerprint(path).generate(500, seed=3)
        out["generated rows"] = hashlib.sha256(rows.write_csv().encode()).hexdigest()
        q = fp.quality
        flat(q.to_dict() if q is not None else None, "quality analysis", out)
        files.append(out)
print(json.dumps({"ectype": ectype.__file__, "threads": pl.thread_pool_size(),
                  "files": files}, default=str))
"""


def _fits(case: str, policy: str, processes: int = PROCESSES) -> list[dict]:
    env = dict(os.environ, POLARS_MAX_THREADS=str(THREADS))
    env.pop("PYTHONHASHSEED", None)
    files = []
    for _ in range(processes):
        done = subprocess.run([sys.executable, "-c", CHILD, case, policy, str(FITS)], env=env,
                              capture_output=True, text=True, timeout=900, check=False)
        assert done.returncode == 0, done.stderr[-3000:]
        got = json.loads(done.stdout.strip().splitlines()[-1])
        assert got["threads"] == THREADS
        files += got["files"]
    return files


def _differ(files: list[dict]) -> dict[str, list]:
    first = files[0]
    differ: dict[str, list] = {}
    for other in files[1:]:
        for p in first.keys() | other.keys():
            if p not in CREATION and first.get(p) != other.get(p):
                differ.setdefault(p, [first.get(p)]).append(other.get(p))
    return differ


@pytest.mark.parametrize("policy", ["standard", "research"])
def test_a_missing_value_word_is_named_the_same_way_on_every_fit(policy):
    """``quality/checks.py`` (``_tokens_in``): the missing-value word a finding names, and
    its spelling, are taken from counts sorted by the count alone; on ties the first of an
    unordered result was named."""
    files = _fits("token_ties", policy)
    named = {f.get("quality analysis.findings[0].value") for f in files}
    assert named - {None}, "no missing-value word named"
    differ = _differ(files)
    assert not differ, {p: v for p, v in sorted(differ.items())[:12]}


@pytest.mark.parametrize("policy", ["standard", "research"])
def test_a_declared_boolean_keeps_the_same_two_values_on_every_fit(policy):
    """``profiling/univariate.py``: a column declared a boolean keeps its two most frequent
    values; on equal counts the first two of an unordered ``value_counts`` were kept, and the
    stored labels, the joint model and the generated rows moved with them. (Four values tie
    for the second place; the order of text values is drawn in each process, so six
    processes.)"""
    files = _fits("declared_ties", policy, processes=6)
    differ = _differ(files)
    assert not differ, {p: v for p, v in sorted(differ.items())[:12]}


@pytest.mark.parametrize("policy", ["standard", "research"])
def test_dates_kept_as_text_are_read_from_the_same_values_on_every_fit(policy):
    """``quality/checks.py`` (``_dates_text``): the check reads the 5,000 values held by the
    most rows, cut from counts sorted by the count alone; where counts tie at the cut, other
    values were read from fit to fit, and the formats, the span and the age it finds (stored
    under ``research``) moved with them."""
    files = _fits("dates_ties", policy)
    assert any(v == "mixed_date_formats" for k, v in files[0].items()
               if k.startswith("quality analysis.findings") and k.endswith(".check"))
    differ = _differ(files)
    assert not differ, {p: v for p, v in sorted(differ.items())[:12]}


COORDS = r"""
import json
from types import SimpleNamespace as NS

from ectype.profiling.coordinates import CoordinatePlan

pairs = [("station_lat", "station_lon"), ("depot_lat", "depot_lon"),
         ("home_lat", "home_lon"), ("work_lat", "work_lon")]
plan = CoordinatePlan([NS(spec=NS(latitude=a, longitude=b)) for a, b in pairs],
                      {"applied": [{"columns": [a, b]} for a, b in pairs], "not_selected": []})
out = plan.drop([a for a, _ in pairs], "a column of the pair is part of an entity group")
print(json.dumps([r["columns"] for r in out.diagnostics["not_selected"]]))
"""


def test_coordinate_pairs_set_aside_together_are_listed_in_one_order():
    """``profiling/coordinates.py`` (``CoordinatePlan.drop``): the pairs set aside in one
    call (each a part of an entity group) were listed in the stored diagnostics in the order
    of a Python set of column names, which is drawn in each process."""
    env = dict(os.environ, POLARS_MAX_THREADS=str(THREADS))
    env.pop("PYTHONHASHSEED", None)
    orders = set()
    for _ in range(6):
        done = subprocess.run([sys.executable, "-c", COORDS], env=env, capture_output=True,
                              text=True, timeout=300, check=False)
        assert done.returncode == 0, done.stderr[-3000:]
        orders.add(done.stdout.strip().splitlines()[-1])
    assert len(orders) == 1, sorted(orders)


NAMES = r"""
from ectype.quality.checks import _columns_in

known = {"amount", "amount_net", "amount_tax", "fee", "fee_total", "x"}
print(_columns_in("amount_net+amount_tax>=fee_total-fee", known))
"""


def test_the_columns_of_a_relation_read_from_its_text_come_in_one_order():
    """``quality/checks.py`` (``_columns_in``): where no operand of a relation's text is a
    column name as written, the names found in the text were ordered by where they start,
    and names that start at one place (``amount`` and ``amount_net``) in the order of a
    Python set, which is drawn in each process; a finding lists its columns in that order."""
    env = dict(os.environ, POLARS_MAX_THREADS=str(THREADS))
    env.pop("PYTHONHASHSEED", None)
    orders = set()
    for _ in range(6):
        done = subprocess.run([sys.executable, "-c", NAMES], env=env, capture_output=True,
                              text=True, timeout=300, check=False)
        assert done.returncode == 0, done.stderr[-3000:]
        orders.add(done.stdout.strip().splitlines()[-1])
    assert len(orders) == 1, sorted(orders)


def test_the_page_of_examples_marks_the_same_rows_every_time():
    """``quality/examples.py`` (``ectype quality TABLE --details``): the common spelling of a
    label, and the most frequent attribute of a key, were the first of counts sorted by the
    count alone; on equal counts the page marked other rows as the less common spelling or
    the conflict, from call to call."""
    env = dict(os.environ, POLARS_MAX_THREADS=str(THREADS))
    env.pop("PYTHONHASHSEED", None)
    seen: dict[str, set] = {}
    for _ in range(PROCESSES):
        done = subprocess.run([sys.executable, "-c", CHILD, "examples", "standard", "10"],
                              env=env, capture_output=True, text=True, timeout=900, check=False)
        assert done.returncode == 0, done.stderr[-3000:]
        got = json.loads(done.stdout.strip().splitlines()[-1])
        assert got["threads"] == THREADS
        for check, hashes in got["files"][0].items():
            seen.setdefault(check, set()).update(hashes)
    assert set(seen) == {"label_variants", "key_attribute_conflicts"}
    assert all(len(v) == 1 for v in seen.values()), {k: len(v) for k, v in seen.items()}


MEANS = r"""
import hashlib, json, sys

import numpy as np
import polars as pl

import ectype
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import resolve_policy

kind, calls, dups = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "dups"
rng = np.random.default_rng(11)
# groups of 30 rows whose values span seven orders of magnitude: the sum of a group then
# depends on the order in which polars' grouped mean adds its rows
per = 30 if dups else 1


def mixed(n):
    return np.exp(rng.normal(0, 1, n)) * 10.0 ** rng.integers(-3, 4, n)


def hashed(section, store):
    h = hashlib.sha256(json.dumps(section, sort_keys=True, default=repr).encode())
    for name in sorted(store._arrays):
        h.update(name.encode())
        h.update(np.ascontiguousarray(store._arrays[name]).tobytes())
    return h.hexdigest()


if kind == "entity":
    from ectype.validation.panel import entity_measures
    n_ent = 40
    d = pl.DataFrame({"e": np.repeat(np.arange(n_ent), 30), "t": np.tile(np.arange(30), n_ent),
                      "y": mixed(30 * n_ent)})
    pol = resolve_policy("research")
    def once():
        out = {}
        for positive, frame in ((True, d), (False, d.with_columns(pl.col("y") - 1.0))):
            out[str(positive)] = entity_measures(frame, "e", positive, pol)
        return json.dumps(out, sort_keys=True, default=repr)
elif kind == "panel":
    from ectype.temporal import panel as mod
    n_ent, n_t = 4, 16
    t = pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 1) + pl.duration(weeks=n_t - 1),
                      interval="1w", eager=True)
    df = pl.DataFrame({"store": np.repeat(np.arange(n_ent), n_t * per),
                       "week": np.tile(np.repeat(t.to_numpy(), per), n_ent),
                       "sales": mixed(n_ent * n_t * per)})
    if not dups:
        df = df.with_columns(pl.when(pl.int_range(pl.len()) % 7 == 3).then(None)
                             .otherwise(pl.col("sales")).alias("sales"))
    df = df.sample(fraction=1.0, shuffle=True, seed=1)
    def once():
        store = ArrayStore()
        m = mod.PanelModel().fit(df, "week", "store", "sales", "research", seed=0)
        return hashed(m.to_section(store), store)

seen = {}
for _ in range(calls):
    h = once()
    seen[h] = seen.get(h, 0) + 1
released = None
if kind != "entity" and not dups:
    # the released averaging expression, put back in place of the engine's own: on a table
    # without duplicate rows the stored model must be the one it gives, bit for bit
    if hasattr(mod, "_mean"):
        mod._mean = lambda c: pl.col(c).cast(pl.Float64).mean()
    released = once()
print(json.dumps({"ectype": ectype.__file__, "threads": pl.thread_pool_size(), "seen": seen,
                  "released": released}))
"""


def _means(kind: str, calls: int, dups: bool) -> dict:
    env = dict(os.environ, POLARS_MAX_THREADS=str(THREADS))
    env.pop("PYTHONHASHSEED", None)
    done = subprocess.run([sys.executable, "-c", MEANS, kind, str(calls),
                           "dups" if dups else "plain"], env=env, capture_output=True,
                          text=True, timeout=1800, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    got = json.loads(done.stdout.strip().splitlines()[-1])
    assert got["threads"] == THREADS
    return got


def test_the_entity_means_of_a_panel_target_are_the_same_on_every_call():
    """``validation/panel.py`` (``entity_measures``): the mean and the mean absolute value of
    each entity came from polars' grouped mean, which adds a group's rows in an order that
    changes from call to call; the panel targets computed from them (stored, coarsened) and
    the verdict of ``ectype validate`` moved with them in the last bits."""
    got = _means("entity", 300, dups=True)
    assert len(got["seen"]) == 1, (got["ectype"], len(got["seen"]),
                                   sorted(got["seen"].values())[-3:])


def test_duplicate_rows_of_a_panel_are_averaged_the_same_way_on_every_fit():
    """``temporal/panel.py``: rows of one entity at one time are averaged before the panel
    model is fitted, and the average came from polars' grouped mean, which adds a group's
    rows in an order that changes from call to call; the stored model moved with it. On a
    panel without duplicate rows (some cells empty) the stored model is the one the released
    averaging gives, bit for bit. (The single series of ``temporal/regular.py`` averages its
    duplicate timestamps the same way, but its stored model did not move in 1,200 fits of
    such tables on the released engine: not changed.)"""
    got = _means("panel", 300, dups=True)
    assert len(got["seen"]) == 1, (got["ectype"], len(got["seen"]),
                                   sorted(got["seen"].values())[-3:])
    plain = _means("panel", 3, dups=False)
    assert len(plain["seen"]) == 1, plain["seen"]
    assert plain["released"] in plain["seen"], plain


@pytest.mark.parametrize("policy", ["standard", "research"])
def test_a_relational_fit_stores_the_same_associations_on_every_fit(policy):
    """``relational/fit.py`` (``child_means``): the mean of a child column per parent came
    from polars' grouped mean, which takes one of several summation orders from call to call
    (at any thread count); a stored Spearman association moved with it."""
    files = _fits("relational", policy)
    assert any(k.endswith(".metric") and v == "spearman" for k, v in files[0].items())
    assert all(len(f["child means"]) == 1 for f in files), [f["child means"] for f in files]
    differ = _differ(files)
    assert not differ, {p: v for p, v in sorted(differ.items())[:12]}
