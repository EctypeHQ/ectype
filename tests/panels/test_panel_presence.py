"""ADR-0031, panel stage, third round: entities with few rows in the statistics of presence
(rows counted, the default at ``standard`` and ``strict``).

Every statistic of presence keeps the form 0.3.0 gave it over entities (stored as it is, or
guarded), over the counted entities: an entity with ``m`` or more rows counts one by one
(late starters, early enders, entities with or without a level, below the trend history, with
outages, the panel targets' ``n``); entities with fewer than ``m`` rows each never count one
by one but as one group, by the stored-count rule on their number (none when fewer than ``m``
of them share the property, a multiple of ``m`` otherwise), and a stored count has the
counted entities as its total. In the lifetime quantiles the short entities of a bin of the
start (length) fraction count when at least ``m`` of them are in it, as a multiple of ``m``. Entity values (level, slope, spread,
lag-1) stay as ruled in the second round: only an entity with ``m`` or more rows contributes
its own.
"""

from __future__ import annotations

import functools
import re

import numpy as np
import polars as pl
import pytest
from floor_rows import BASES, many_short, short_lived
from floor_tables import ENTITY, TIME, option, start_late
from section_view import decisions, differing, rows_policy

import ectype
from ectype.temporal import _counting
from ectype.temporal._counting import ROWS

pytestmark = pytest.mark.slow

M = {"standard": 10, "strict": 20}
POLICY_NAMES = ("standard", "strict")


def _fit_df(df: pl.DataFrame, policy: str) -> ectype.Fingerprint:
    return ectype.Profiler(policy=rows_policy(policy), seed=0, effort="fast", suggest_temporal=False,
                           quality="off", temporal=option()).fit(df)


def _sec(fp: ectype.Fingerprint) -> dict:
    return fp.manifest.temporal.model_dump(mode="json")


@functools.cache
def _many() -> pl.DataFrame:
    return many_short()


@functools.cache
def _fit_many(policy: str, k: int = 0) -> ectype.Fingerprint:
    assert _counting.counted_over_entities() == ROWS
    df = _many() if k == 0 else short_lived(_many(), k, M[policy])
    return _fit_df(df, policy)


def _lifetimes(df: pl.DataFrame) -> np.ndarray:
    """Per entity: last minus first period plus one, in weeks (the panel benchmark's
    ``lifetime``)."""
    g = df.group_by(ENTITY).agg(f=pl.col(TIME).min(), l=pl.col(TIME).max())
    return ((g["l"] - g["f"]).dt.total_days() // 7 + 1).to_numpy().astype(float)


def _ks(a: np.ndarray, b: np.ndarray) -> float:
    """The panel benchmark's two-sample KS distance (``bench_measures.ks``)."""
    a, b = np.sort(a), np.sort(b)
    g = np.union1d(a, b)
    return float(np.max(np.abs(np.searchsorted(a, g, "right") / a.size
                               - np.searchsorted(b, g, "right") / b.size)))


def _mean_ks(fp: ectype.Fingerprint, src: np.ndarray) -> float:
    return float(np.mean([_ks(src, _lifetimes(ectype.generate_temporal(fp, seed=s)))
                          for s in range(3)]))


# ---- long late entities ---------------------------------------------------------------------


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("kind", ["one", "m"])
def test_long_late_entities_count_one_by_one(policy, kind):
    # This is what the level means: the minimum counts rows, and an entity with 37 rows (m
    # or more) is not "fewer than the minimum". Such an entity counts one by one, in the form
    # 0.3.0 gave each statistic: the flag ``balanced`` is exact (one late entity clears it),
    # and the late share is stored once at least min_category_support counted entities start
    # late (0.3.0's guard), then as it is (m of 79), and generated panels have late starters.
    k = 1 if kind == "one" else M[policy]
    df = start_late(BASES[79], k)
    assert int(df.group_by(ENTITY).len()["len"].min()) >= M[policy]
    fp = _fit_df(df, policy)
    sec = _sec(fp)
    assert sec["diagnostics"]["balanced"] is False
    share = sec["lifetimes"]["shares"]["late"]
    late = 0
    for s in range(20):
        out = ectype.generate_temporal(fp, seed=s)
        first = out.group_by(ENTITY).agg(pl.col(TIME).min())[TIME]
        late += int((first > out[TIME].min()).sum())
    if k < M[policy]:
        assert share == 0.0 and late == 0
    else:
        assert share == pytest.approx(k / 79, rel=1e-3) and late > 0


# ---- many short entities beside long ones ---------------------------------------------------


@functools.cache
def _research_ks() -> float:
    return _mean_ks(_fit_df(_many(), "research"), _lifetimes(_many()))


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_many_short_entities_store_and_generate_their_lifetimes(policy):
    """300 shops of 5 rows each beside 60 shops alive throughout: the short shops are
    counted as a group (300 of them start late and end early, a multiple of ``m``), their
    start and length fractions enter the lifetime quantiles bin by bin, and the generated
    lifetimes are as close to the source's as when every entity counts (``research``).

    Mean KS distance of the generated lifetimes (weeks) to the source's, seeds 0 to 2: 0.833
    under both policies before this round (no short lifetime stored, every generated shop
    alive throughout), about 0.43 under ``research`` (the model draws late start and early
    end independently, so lengths spread); allowed: within the benchmark's floor for
    lifetimes (0.02) of ``research``."""
    sec = _sec(_fit_many(policy))
    sh = sec["lifetimes"]["shares"]
    assert sh["late"] == pytest.approx(300 / 360, abs=M[policy] / 360)
    assert sh["early"] == pytest.approx(300 / 360, abs=M[policy] / 360)
    assert sec["lifetimes"].get("start_q") is not None
    assert sec["lifetimes"].get("length_q") is not None
    d = sec["diagnostics"]
    assert d["n_entities_with_effects"] == 60          # the long shops, one by one
    assert d["short_history"]["entities_without_level"] == 300
    got = _mean_ks(_fit_many(policy), _lifetimes(_many()))
    assert got <= _research_ks() + 0.02, (got, _research_ks())


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _within_one_step(a: object, b: object, m: int, n: int) -> bool:
    """A stored count that moves by one step of the stored-count rule (0 or exactly ``m``),
    a share of entities that moves by at most one step over the counted entities (``m / n``),
    a sentence whose numbers do."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, int) and isinstance(b, int):
        return abs(a - b) in (0, m)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= m / n + 1e-9
    if isinstance(a, str) and isinstance(b, str):
        if _NUM.sub("#", a) != _NUM.sub("#", b):
            return False
        return all(abs(int(x) - int(y)) in (0, m)
                   for x, y in zip(_NUM.findall(a), _NUM.findall(b), strict=True))
    return a == b


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("kind", ["one", "three", "m-1"])
def test_short_plants_beside_many_short_entities_move_counts_by_one_step(policy, kind):
    """``k`` more shops with fewer than ``m`` rows in all, on the panel of 300 short shops:
    the stored counts and shares over entities move by at most one step of ``m``; nothing
    else that the section decides differs."""
    m = M[policy]
    k = {"one": 1, "three": 3, "m-1": m - 1}[kind]
    a = decisions(_sec(_fit_many(policy)), _many().height)
    planted = short_lived(_many(), k, m)
    b = decisions(_sec(_fit_many(policy, k)), planted.height)
    bad = []
    for path in differing(a, b):
        x, y = path.split(": ", 1)[1].split(" -> ")
        if not _within_one_step(eval(x), eval(y), m, 300):     # noqa: S307 (reprs of the view)
            bad.append(path)
    assert not bad, "\n".join(bad[:20])
