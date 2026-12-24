"""ADR-0031, panel stage, with rows counted (the default at ``standard`` and ``strict``): fewer
than the policy's minimum of rows never decide anything a fit with ``temporal=`` stores or
generates; an entity with ``m`` or more rows contributes its own level, slope and spread.

Row plants of ``floor_rows.py`` on the fabricated panels of 79, 10 and 3 shops, ``k`` = 1, 3
and ``m - 1`` (``m`` = 10 under ``standard``, 20 under ``strict``): what the panel section
decides (``section_view.decisions``) is what the fit without the plant decides; nothing
planted is generated; at ``k = m`` the rule switches on where the plant is a property a fit
can store. Far cells and rows far out at either end give the same file, byte for byte, as
their tail control. The window of a panel runs from the period of the ``m``-th earliest row
to that of the ``m``-th latest; on a panel with fewer than ``m`` rows in its first (last)
periods those ends are order statistics of rows and move by rank (tested exactly, near
against far), not by how far.
"""

from __future__ import annotations

import functools
import inspect
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from floor_rows import BASES, FAR_PLANTS, ROW_PLANTS, after, before
from floor_tables import ENTITY, REFERENCES, TIME, floor_panel, option
from floor_tables import PLANTS as ENTITY_PLANTS
from panel_tables import retail_panel
from section_view import decisions, differing, rows_policy

import ectype
from ectype.errors import ProfilingError
from ectype.temporal import _counting
from ectype.temporal._counting import ENTITIES, ROWS, counting

pytestmark = pytest.mark.slow

M = {"standard": 10, "strict": 20}
POLICY_NAMES = ("standard", "strict")
_HASH = re.compile(r"-[0-9a-f]{12}\.npy")


def _fit_df(df: pl.DataFrame, policy: str) -> ectype.Fingerprint:
    return ectype.Profiler(policy=rows_policy(policy), seed=0, effort="fast", suggest_temporal=False,
                           quality="off", temporal=option()).fit(df)


def _planted(plant: str | None, k: int, policy: str, n: int) -> pl.DataFrame:
    base = BASES[n]
    return base if plant is None or k == 0 else ROW_PLANTS[plant](base, k, M[policy])


@functools.cache
def _fit(plant: str | None, k: int, policy: str, n: int) -> ectype.Fingerprint:
    assert _counting.counted_over_entities() == ROWS
    return _fit_df(_planted(plant, k, policy, n), policy)


def _sec(fp: ectype.Fingerprint) -> dict:
    return fp.manifest.temporal.model_dump(mode="json")


def _view(plant: str | None, k: int, policy: str, n: int) -> dict:
    return decisions(_sec(_fit(plant, k, policy, n)), _planted(plant, k, policy, n).height)


def _section_bytes(fp: ectype.Fingerprint, tmp: Path, name: str) -> dict[str, object]:
    """The temporal section and its arrays as saved, array names without their hash."""
    path = tmp / f"{name}.dfp"
    fp.save(path)
    out: dict[str, object] = {}
    with zipfile.ZipFile(path) as zf:
        man = json.loads(zf.read("manifest.json"))
        out["section"] = _HASH.sub(".npy", json.dumps(man["temporal"], sort_keys=True))
        for n in zf.namelist():
            if n.startswith("arrays/temporal."):
                out[_HASH.sub(".npy", n)] = np.load(io.BytesIO(zf.read(n)),
                                                    allow_pickle=False).tobytes()
    return out


def _bad(ref: dict, got: dict) -> list[str]:
    return sorted(key for key in set(ref) | set(got) if ref.get(key) != got.get(key))


def _ks(policy: str) -> list[int]:
    return [1, 3, M[policy] - 1]


# ---- the switch ------------------------------------------------------------------------------


def test_the_switch_is_internal_and_counts_rows_by_default():
    assert _counting.counted_over_entities() == ROWS
    assert "count" not in " ".join(inspect.signature(ectype.Profiler).parameters)
    assert not [n for n in dir(ectype) if "counting" in n.lower()]
    with counting(ENTITIES):
        assert _counting.entities_counted()
    assert not _counting.entities_counted()


# ---- what fewer than m rows decide -----------------------------------------------------------

#: Plants not compared with the fit without them on the panels of 10 and 3 shops, and why
#: (each is tested otherwise):
#: - before, after: with fewer than m rows in the first (last) period, a row before (after)
#:   all others moves the window's end by rank (tested near against far below);
#: - outage, far_cells, far_margin: k values brought to the m-th most extreme move the pooled
#:   skewness over 201 or 670 rows, and the scale choice (a selection by a statistic over all
#:   rows, decision 5 of the record) can flip; their magnitude does not reach the file (tail
#:   controls below);
#: - rare_state: there the non-dominant rows of ``days`` are themselves near the minimum (6 to
#:   20 rows of 6) and the dominant share near its threshold; the planted rows join them.
_NOT_ON_SMALL = ("before", "after", "outage", "far_cells", "far_margin", "rare_state")

CASES = [(p, pol, k, n) for n in BASES for pol in POLICY_NAMES for p in ROW_PLANTS
         for k in _ks(pol) if not (n < 79 and p in _NOT_ON_SMALL)]


def _same_step(a: dict, b: dict, m: int) -> None:
    """Stored row counts of the panel targets that differ by one step of the stored-count
    rule (exactly ``m``: a count of more than ``m`` rows, rounded to a multiple of ``m``,
    crosses a rounding point when ``k`` rows are added or left out) are read as the same.
    On 79 shops the count is the table's (known) total and does not move."""
    pa, pb = a["panel_targets"], b["panel_targets"]
    if isinstance(pa["n_rows"], int) and isinstance(pb["n_rows"], int) \
            and abs(pa["n_rows"] - pb["n_rows"]) == m:
        pb["n_rows"] = pa["n_rows"]
    ta, tb = pa["targets"], pb["targets"]
    for i, (x, y) in enumerate(zip(ta, tb, strict=False)):
        if x[0] == y[0] and isinstance(x[1], int) and isinstance(y[1], int) \
                and abs(x[1] - y[1]) == m and x[0].startswith("panel.state"):
            tb[i] = x


@pytest.mark.parametrize(("plant", "policy", "k", "n"), CASES)
def test_a_row_plant_below_the_minimum_decides_nothing(plant, policy, k, n):
    """Every number ``section_view.decisions`` reads is compared, except ``n_entities`` (the
    named exception, not read). What the helper normalises, and why: a row count equal to
    the table's row count (treated as known, it moves by the planted rows) is read as "all
    rows" (``panel_targets.n_rows`` and the ``n`` of a state target); with entities counted,
    an entity count equal to ``n_entities`` (``n_entities_with_effects`` and the entity
    targets' ``n``) is read as "all entities", because ``n_entities`` moves with the plant.
    With rows counted those two entity counts are read as stored: they count the entities
    with the minimum of rows one by one and do not move with ``k`` short entities, so no
    number that moves is hidden. On 10 and 3 shops ``_same_step`` reads a stored row count
    that moves by exactly one step ``m`` as the same (stated there)."""
    a, b = _view(None, 0, policy, n), _view(plant, k, policy, n)
    if n < 79:
        _same_step(a, b, M[policy])
    diffs = differing(a, b)
    assert not diffs, "\n".join(diffs[:20])


@pytest.mark.parametrize("n", [10, 3])
@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_a_rare_state_value_is_not_generated_on_small_panels(policy, n):
    fp = _fit("rare_state", M[policy] - 1, policy, n)
    st = _sec(fp)["columns"]["days"].get("state") or {}
    assert 5.0 not in [st.get("dominant"), *(st.get("values") or [])]
    for s in range(5):
        assert int((ectype.generate_temporal(fp, seed=s)["days"] == 5).sum()) == 0



_BASE = BASES[79]


def _outside_window(out: pl.DataFrame) -> int:
    return int(((out[TIME] < _BASE[TIME].min()) | (out[TIME] > _BASE[TIME].max())).sum())


def _short(out: pl.DataFrame) -> int:
    return int((out.group_by(ENTITY).len()["len"] <= 4).sum())


def _gaps(out: pl.DataFrame) -> int:
    g = out.group_by(ENTITY).agg(n=pl.len(), lo=pl.col(TIME).min(), hi=pl.col(TIME).max())
    span = ((g["hi"] - g["lo"]).dt.total_days() // 7 + 1).sum()
    return int(span - g["n"].sum())


def _off_grid(out: pl.DataFrame) -> int:
    return int((~out[TIME].is_in(_BASE[TIME].unique().implode())).sum()) - _outside_window(out)


def _dup(out: pl.DataFrame) -> int:
    return out.height - out.select(ENTITY, TIME).unique().height


PROPERTY = {
    "before": _outside_window, "after": _outside_window, "short": _short, "missing": _gaps,
    "outage": lambda out: int((out["sales"] == 0).sum()),
    "far_cells": lambda out: int((out["sales"] > 10 * _BASE["sales"].max()).sum()),
    "far_margin": lambda out: int((out["margin"] > 10 * _BASE["margin"].max()).sum()),
    "off_grid": _off_grid, "duplicated": _dup,
    "rare_state": lambda out: int((out["days"] == 5).sum()),
}


@pytest.mark.parametrize(("plant", "policy"),
                         [(p, pol) for pol in POLICY_NAMES for p in ROW_PLANTS])
def test_nothing_planted_is_generated(plant, policy):
    prop = PROPERTY[plant]
    none = max(prop(ectype.generate_temporal(_fit(None, 0, policy, 79), seed=s))
               for s in range(20))
    fp = _fit(plant, M[policy] - 1, policy, 79)
    worst = max(prop(ectype.generate_temporal(fp, seed=s)) for s in range(20))
    assert worst <= none, (plant, policy, worst, none)


#: plants that are a property a fit can store once m rows hold it
SWITCH = ("before", "after", "missing", "outage", "rare_state")


@pytest.mark.parametrize(("plant", "policy"),
                         [(p, pol) for pol in POLICY_NAMES for p in SWITCH])
def test_the_rule_switches_on_at_the_minimum(plant, policy):
    assert differing(_view(None, 0, policy, 79), _view(plant, M[policy], policy, 79))


# ---- the fourth form: far cells, far rows at either end -------------------------------------


@pytest.mark.parametrize("n", list(BASES))
@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("plant", sorted(FAR_PLANTS))
@pytest.mark.parametrize("kind", ["one", "m-1"])
def test_far_cells_enter_by_rank_only(tmp_path, plant, policy, kind, n):
    k = 1 if kind == "one" else M[policy] - 1
    far_of, ref_of = FAR_PLANTS[plant]
    ref = _section_bytes(_fit_df(ref_of(BASES[n], k), policy), tmp_path, "ref")
    for far in (1e6, 1e12):                 # a factor, or for the signed column a shift
        got = _section_bytes(_fit_df(far_of(BASES[n], k, far), policy), tmp_path, f"f{far:g}")
        bad = _bad(ref, got)
        assert not bad, (plant, far, bad[:10])


@pytest.mark.parametrize("n", list(BASES))
@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize("kind", ["one", "three", "m-1"])
def test_rows_far_out_at_either_end_enter_by_rank_only(tmp_path, side, policy, kind, n):
    """``k`` rows one period before (after) all others and the same rows 100 periods out
    give the same file: the window's ends are the periods of the m-th earliest and latest
    rows, and rows outside are left out."""
    k = {"one": 1, "three": 3, "m-1": M[policy] - 1}[kind]
    plant = before if side == "before" else after
    near = _section_bytes(_fit_df(plant(BASES[n], k, 1), policy), tmp_path, "near")
    far = _section_bytes(_fit_df(plant(BASES[n], k, 100), policy), tmp_path, "far")
    assert not _bad(near, far), _bad(near, far)[:10]


# ---- a whole entity of m or more rows is not a plant at this level ----------------------------


def test_an_entity_of_the_minimum_of_rows_contributes_its_own_level(tmp_path):
    """Under ``standard`` an entity with ``m`` or more rows contributes its own level: one
    shop at 1e6 times its level of ``sales`` is stored (the spread of the stored levels) and
    generated. With entities counted (the internal switch on) its level enters by rank only:
    the file is that of the same shop at the most extreme level the others hold."""
    far = ENTITY_PLANTS["far_level"](_BASE, 1)
    ref = REFERENCES["far_level"](_BASE, 1)
    top = 10 * float(_BASE["sales"].max())

    def level_sd(fp: ectype.Fingerprint) -> float:
        sec = _sec(fp)
        ee = sec["entity_effects"]
        cov = np.asarray(fp.arrays.get(ee["covariance"]))
        return float(np.sqrt(cov[ee["params"].index("sales.level"),
                                 ee["params"].index("sales.level")]))

    fp_far, fp_ref = _fit_df(far, "standard"), _fit_df(ref, "standard")
    assert level_sd(fp_far) > 2 * level_sd(fp_ref)
    assert max(int((ectype.generate_temporal(fp_far, seed=s)["sales"] > top).sum())
               for s in range(5)) > 0
    with counting(ENTITIES):
        a = _section_bytes(_fit_df(far, "standard"), tmp_path, "far")
        b = _section_bytes(_fit_df(ref, "standard"), tmp_path, "ref")
        assert not _bad(a, b), _bad(a, b)[:10]
        fp = _fit_df(far, "standard")
        assert max(int((ectype.generate_temporal(fp, seed=s)["sales"] > top).sum())
                   for s in range(5)) == 0


# ---- small panels and the window -------------------------------------------------------------


def _window_of(df: pl.DataFrame, m: int) -> tuple[str, str]:
    """The periods of the m-th earliest and the m-th latest row (cells)."""
    w = df.select(ENTITY, TIME).unique()[TIME].sort()
    return w[m - 1].isoformat(), w[w.len() - m].isoformat()


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("n_stores", [3, 10])
def test_the_documented_small_panels_fit_and_generate(policy, n_stores):
    """ADR-0026's examples of 3 and 10 stores fit and generate under both policies; the
    window loses the periods before the m-th earliest row and after the m-th latest."""
    df = retail_panel(0, n_stores=n_stores, n_late=min(7, max(0, n_stores - 3)))
    fp = ectype.Profiler(policy=rows_policy(policy), seed=1, effort="fast", suggest_temporal=False,
                         temporal={"time_col": "week", "entity_col": "store",
                                   "value_cols": ["traffic", "traffic_days"]}).fit(df)
    sec = _sec(fp)
    w = df.select("store", "week").unique()["week"].sort()
    m = M[policy]
    assert (sec["start"], sec["end"]) == (w[m - 1].isoformat(), w[w.len() - m].isoformat())
    assert sec["n_entities"] == n_stores
    for s in range(3):
        out = ectype.generate_temporal(fp, seed=s)
        assert out["store"].n_unique() == n_stores
        assert out.height == out.select("store", "week").unique().height
        assert out["week"].min().isoformat() >= sec["start"]
        assert out["week"].max().isoformat() <= sec["end"]


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("n", [3, 10])
def test_the_small_floor_panels_fit_and_generate(policy, n):
    fp = _fit(None, 0, policy, n)
    sec = _sec(fp)
    assert (sec["start"], sec["end"]) == _window_of(BASES[n], M[policy])
    out = ectype.generate_temporal(fp, seed=0)
    assert out[ENTITY].n_unique() == n and _dup(out) == 0


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_a_panel_is_refused_only_below_twice_the_minimum_of_rows(policy):
    m = M[policy]
    small = floor_panel(n_ent=3, n_steps=(2 * m - 1) // 3)          # fewer than 2m rows
    assert small.height < 2 * m
    with pytest.raises(ProfilingError, match="rows"):
        _fit_df(small, policy)
    # three shops alive together for long enough fit, under either policy
    fp = _fit_df(floor_panel(n_ent=3, n_steps=2 * m), policy)
    assert _sec(fp)["n_entities"] == 3
