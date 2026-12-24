"""ADR-0031, panel stage: fewer than the policy's minimum of rows, periods or entities decide
nothing that a fit with ``temporal=`` stores or generates.

On the fabricated panel of ``floor_tables.py`` (79 shops, 67 weeks), each plant changes ``k``
rows, periods or entities. For ``k`` = 1, 3 and ``m - 1`` (``m`` = 10 under ``standard``, 20
under ``strict``) what the panel section decides (``section_view.decisions``: the window,
flags, choices, counts, shares, texts, which arrays and parameters exist) is what the fit
without the plant decides, and no generated row (20 seeds, the source's shape) has the
planted property. At ``k = m`` the rule switches on where the plant is a property that can be
stored. The fourth form is tested exactly: far entities and far values give the same section,
bit for bit, as the same entities or rows set to the most extreme level or value the others
hold.
"""

from __future__ import annotations

import functools
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from floor_tables import (
    ENTITY,
    PLANTS,
    REFERENCES,
    TIME,
    floor_panel,
    option,
    planted,
)
from section_view import decisions, differing

import ectype
from ectype.errors import ProfilingError
from ectype.fingerprint.disclosure import POLICIES, count_minimum

#: every fit here counts entities: the internal switch at ``entities`` (the first round
#: of the panel stage, kept whole for a later release's level; ``_counting.py``)
pytestmark = [pytest.mark.slow, pytest.mark.usefixtures("entities_counted")]

M = {"standard": 10, "strict": 20}
POLICY_NAMES = ("standard", "strict")
_BASE = floor_panel()
_HASH = re.compile(r"-[0-9a-f]{12}\.npy")


def _fit_df(df: pl.DataFrame, policy: str) -> ectype.Fingerprint:
    return ectype.Profiler(policy=policy, seed=0, effort="fast", suggest_temporal=False,
                           quality="off", temporal=option()).fit(df)


@functools.cache
def _fit(plant: str | None, k: int, policy: str) -> ectype.Fingerprint:
    return _fit_df(planted(plant, k, _BASE), policy)


def _sec(fp: ectype.Fingerprint) -> dict:
    return fp.manifest.temporal.model_dump(mode="json")


def _view(plant: str | None, k: int, policy: str) -> dict:
    # (all rows: those the fit kept; at a level with units the size rule leaves rows out)
    fp = _fit(plant, k, policy)
    return decisions(_sec(fp), fp.manifest.dataset.source_records)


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


# plants and what a generated row with the planted property is ---------------------------------


def _outside_window(out: pl.DataFrame) -> int:
    return int(((out[TIME] < _BASE[TIME].min()) | (out[TIME] > _BASE[TIME].max())).sum())


def _short(out: pl.DataFrame) -> int:
    return int((out.group_by(ENTITY).len()["len"] <= 4).sum())


def _late(out: pl.DataFrame) -> int:
    return int((out.group_by(ENTITY).agg(pl.col(TIME).min())[TIME] > _BASE[TIME].min()).sum())


def _early(out: pl.DataFrame) -> int:
    return int((out.group_by(ENTITY).agg(pl.col(TIME).max())[TIME] < _BASE[TIME].max()).sum())


def _gaps(out: pl.DataFrame) -> int:
    g = out.group_by(ENTITY).agg(n=pl.len(), lo=pl.col(TIME).min(), hi=pl.col(TIME).max())
    span = ((g["hi"] - g["lo"]).dt.total_days() // 7 + 1).sum()
    return int(span - g["n"].sum())


def _zeros(out: pl.DataFrame) -> int:
    return int((out["sales"] == 0).sum())


def _far_sales(out: pl.DataFrame) -> int:
    return int((out["sales"] > 10 * _BASE["sales"].max()).sum())


def _far_margin(out: pl.DataFrame) -> int:
    return int((out["margin"] > 10 * _BASE["margin"].max()).sum())


def _off_grid(out: pl.DataFrame) -> int:
    return int((~out[TIME].is_in(_BASE[TIME].unique().implode())).sum()) - _outside_window(out)


def _dup(out: pl.DataFrame) -> int:
    return out.height - out.select(ENTITY, TIME).unique().height


def _days5(out: pl.DataFrame) -> int:
    return int((out["days"] == 5).sum())


PROPERTY = {"before": _outside_window, "after": _outside_window, "short": _short,
            "late": _late, "early": _early, "missing": _gaps, "outage": _zeros,
            "far_level": _far_sales, "far_shift": _far_margin, "far_value": _far_sales,
            "off_grid": _off_grid, "duplicated": _dup, "rare_state": _days5}


def _ks(policy: str) -> list[int]:
    return [1, 3, M[policy] - 1]


CASES = [(p, pol, k) for pol in POLICY_NAMES for p in PLANTS for k in _ks(pol)]


@pytest.mark.parametrize(("plant", "policy", "k"), CASES)
def test_a_plant_below_the_minimum_decides_nothing(plant, policy, k):
    diffs = differing(_view(None, 0, policy), _view(plant, k, policy))
    assert not diffs, "\n".join(diffs[:20])


@pytest.mark.parametrize(("plant", "policy"),
                         [(p, pol) for pol in POLICY_NAMES for p in PLANTS])
def test_nothing_planted_is_generated(plant, policy):
    prop = PROPERTY[plant]
    none = max(prop(ectype.generate_temporal(_fit(None, 0, policy), seed=s))
               for s in range(20))
    fp = _fit(plant, M[policy] - 1, policy)
    worst = max(prop(ectype.generate_temporal(fp, seed=s)) for s in range(20))
    assert worst <= none, (plant, policy, worst, none)


#: plants that are a property a fit can store once ``m`` rows, periods or entities hold it
SWITCH = ("before", "after", "late", "early", "missing", "outage", "rare_state")


@pytest.mark.parametrize(("plant", "policy"),
                         [(p, pol) for pol in POLICY_NAMES for p in SWITCH])
def test_the_rule_switches_on_at_the_minimum(plant, policy):
    assert differing(_view(None, 0, policy), _view(plant, M[policy], policy))


def test_rows_off_the_grid_from_the_minimum_still_stop_the_fit():
    with pytest.raises(ProfilingError, match="not aligned"):
        _fit("off_grid", M["standard"], "standard")


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("plant", sorted(REFERENCES))
@pytest.mark.parametrize("kind", ["one", "m-1"])
def test_far_entities_and_values_enter_by_rank_only(tmp_path, plant, policy, kind):
    k = 1 if kind == "one" else M[policy] - 1
    ref = _section_bytes(_fit_df(REFERENCES[plant](_BASE, k), policy), tmp_path, "ref")
    for far in (1e6, 1e12):                 # a factor, or for the signed column a shift
        df = PLANTS[plant](_BASE, k, far)
        got = _section_bytes(_fit_df(df, policy), tmp_path, f"far-{far:g}")
        bad = sorted(key for key in set(ref) | set(got) if ref.get(key) != got.get(key))
        assert not bad, (plant, far, bad[:10])


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_a_panel_needs_the_minimum_of_entities_alive_together(policy):
    m = M[policy]
    with pytest.raises(ProfilingError, match="entities"):
        _fit_df(floor_panel(n_ent=m - 1), policy)
    fp = _fit_df(floor_panel(n_ent=m), policy)
    sec = _sec(fp)
    assert sec["n_entities"] == m and sec["start"] == _BASE[TIME].min().isoformat()
    out = ectype.generate_temporal(fp, seed=0)
    assert out[ENTITY].n_unique() == m and _dup(out) == 0
    big = _sec(_fit_df(floor_panel(n_ent=100), policy))
    assert big["n_entities"] == 100 and big["diagnostics"]["entity_spread_stored"] is True


def _counts(sec: dict) -> list[tuple[str, int]]:
    d = sec["diagnostics"]
    out = [("n_entities_with_effects", d["n_entities_with_effects"])]
    for c, o in (d.get("outages") or {}).items():
        out += [(f"outages.{c}.{k}", v) for k, v in o.items()]
    for c, p in (d.get("partial_periods") or {}).items():
        out.append((f"partial.{c}", p["periods"]))
    sh = d["short_history"]
    out += [("short.below", sh["entities_below"]), ("short.without", sh["entities_without_level"])]
    for c, st in (d.get("states") or {}).items():
        out.append((f"states.{c}.n_pooled_values", st["n_pooled_values"]))
        if st.get("pooled_rows") is not None:
            out.append((f"states.{c}.pooled_rows", st["pooled_rows"]))
    out += [(f"target {t['id']}.n", t["n"]) for t in sec["panel_targets"]["targets"]]
    return out


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("plant", ["short", "outage", "rare_state", "missing"])
def test_every_count_of_the_section_is_a_stored_count(plant, policy):
    m = count_minimum(POLICIES[policy])
    for k in (M[policy] - 1, M[policy], M[policy] + 3):
        sec = _sec(_fit(plant, k, policy))
        n_ent, rows = sec["n_entities"], planted(plant, k, _BASE).height
        for name, v in _counts(sec):
            assert isinstance(v, int), (name, v)
            assert v == 0 or v in (n_ent, rows) or v % m == 0, (plant, k, name, v)
        for c, st in sec["diagnostics"]["states"].items():
            for s in st["shares"]:
                assert round(s * rows) % m == 0 or round(s * rows) == rows, (c, s)


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("where", ["m-1", "m"])
def test_a_far_period_generates_inside_the_stored_window(policy, where):
    """A row ten years before every other row in fewer than ``m`` entities is outside the
    window (left out); in ``m`` entities the window reaches it. Either way generation neither
    raises nor gives a period outside the stored window."""
    import datetime as dt

    k = M[policy] - (1 if where == "m-1" else 0)
    ents = _BASE[ENTITY].unique().sort().to_list()[-k:]
    far = _BASE[TIME].min() - dt.timedelta(weeks=520)
    extra = (_BASE.filter(pl.col(ENTITY).is_in(ents)).group_by(ENTITY).head(1)
             .with_columns(pl.lit(far).alias(TIME)))
    fp = _fit_df(pl.concat([_BASE, extra]).sort(ENTITY, TIME), policy)
    sec = _sec(fp)
    assert (sec["start"] == far.isoformat()) == (where == "m")
    for s in range(3):
        out = ectype.generate_temporal(fp, seed=s)
        assert out[TIME].min().isoformat() >= sec["start"]
        assert out[TIME].max().isoformat() <= sec["end"]
