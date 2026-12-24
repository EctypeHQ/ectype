"""ADR-0031: under ``research`` (a minimum of 1) the temporal suggestions of a default fit are
those of the released 0.3.0 (tag ``released-0.3.0``, ``4fa8a4f``).

``a57c1bd`` changed two quantities of ``temporal/suggest.py`` for every policy, ``research``
included: the duplicate share counted the rows beyond the first of each repeated (key, time)
instead of every row of such a group (so a table of pairs read 32% where 0.3.0 reads 64%, and
a key with 23% of its rows in pairs, refused by 0.3.0, was suggested), and the stored
regularity was recomputed from the rows off the grid counted as half the steps (0.974 became
0.966). Under ``standard`` and ``strict`` both stay as the rule has them.

The expected values under ``research`` are what the tag prints for these fabricated tables
(run on an export of the tag, ``git archive released-0.3.0 src``); the ``standard`` and
``strict`` values are those of ``601f986``, before this repair.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from floor_tables import ENTITY, TIME, floor_panel
from section_view import rows_policy
from test_readings_rows import _grade64

import ectype

pytestmark = pytest.mark.slow


def _dup(df: pl.DataFrame, share: float, seed: int = 1) -> pl.DataFrame:
    """``df`` with a seeded ``share`` of its rows repeated once (same key, same time)."""
    r = np.random.default_rng(seed)
    idx = np.sort(r.choice(df.height, int(round(share * df.height)), replace=False))
    return pl.concat([df, df[idx]]).sort(ENTITY, TIME)


def _gaps(df: pl.DataFrame, k: int, seed: int = 2) -> pl.DataFrame:
    """``df`` without ``k`` seeded inner rows (gaps in the cadence)."""
    r = np.random.default_rng(seed)
    drop = r.choice(np.arange(1, df.height - 1), k, replace=False).tolist()
    return df.with_row_index("__i").filter(~pl.col("__i").is_in(drop)).drop("__i")


def _tables() -> dict[str, pl.DataFrame]:
    small = floor_panel(n_ent=12, n_steps=40)
    return {
        "grade64": _grade64(9, True),
        "dup05": _dup(floor_panel(), 0.05),
        "dup13": _dup(floor_panel(), 0.13),
        "small-gaps1": _gaps(small, 1),
        "small-gaps3": _gaps(small, 3),
        "series-gaps3": _gaps(floor_panel(n_ent=1, n_steps=120).drop(ENTITY), 3),
    }


_CACHE: dict[str, pl.DataFrame] = {}


def _table(name: str) -> pl.DataFrame:
    if not _CACHE:
        _CACHE.update(_tables())
    return _CACHE[name]


def _temporal(name: str, policy: str) -> dict | None:
    fp = ectype.Profiler(rows_policy(policy), seed=0, suggest_temporal=True).fit(_table(name))
    return fp.manifest.model_dump(mode="json")["diagnostics"].get("temporal")


def _summary(d: dict | None) -> list[tuple]:
    if d is None:
        return []
    return [(s["shape"], s.get("entity_col"), s["regularity"], s["duplicate_share"])
            for s in d.get("suggested", [])]


# what released-0.3.0 prints under research (Windows PC, export of 4fa8a4f)
_RELEASED = {
    "dup05": [("panel", "shop", 1.0, 0.0954)],
    "dup13": [],
    "small-gaps1": [("panel", "shop", 0.998, 0.0)],
    "small-gaps3": [("panel", "shop", 0.996, 0.0)],
    "series-gaps3": [("series", None, 0.974, 0.0)],
}
_RELEASED_REASON = ("64% of the rows share their key and time with another row (at most "
                    "20%): a category repeated within a time step, not an entity observed "
                    "over time")


def test_the_duplicate_reason_reads_as_released_under_research():
    d = _temporal("grade64", "research")
    assert d is not None
    assert d["not_selected"] == [{"entity_col": "grade", "reason": _RELEASED_REASON,
                                  "time_col": "week"}]


@pytest.mark.parametrize("name", sorted(_RELEASED))
def test_suggestions_are_as_released_under_research(name):
    d = _temporal(name, "research")
    assert _summary(d) == _RELEASED[name]
    if not _RELEASED[name]:
        assert d is None  # 0.3.0 stores no temporal diagnostics for this table


# the rule's own numbers under standard and strict (601f986): unchanged by the repair
_RULED = {
    ("dup05", "standard"): [("panel", "shop", 1.0, 0.0486)],
    ("dup05", "strict"): [("panel", "shop", 1.0, 0.0468)],
    ("dup13", "standard"): [("panel", "shop", 1.0, 0.1154)],
    ("dup13", "strict"): [("panel", "shop", 1.0, 0.1137)],
    ("small-gaps1", "standard"): [("panel", "shop", 1.0, 0.0)],
    ("small-gaps3", "standard"): [("panel", "shop", 1.0, 0.0)],
    ("series-gaps3", "standard"): [("series", None, 1.0, 0.0)],
    ("series-gaps3", "strict"): [("series", None, 1.0, 0.0)],
}


@pytest.mark.parametrize(("name", "policy"), sorted(_RULED))
def test_suggestions_keep_the_rule_under_standard_and_strict(name, policy):
    assert _summary(_temporal(name, policy)) == _RULED[(name, policy)]


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_the_duplicate_reason_keeps_the_rule_under_standard_and_strict(policy):
    d = _temporal("grade64", policy)
    assert d is not None
    assert [s["reason"] for s in d["not_selected"]] == [
        _RELEASED_REASON.replace("64%", "32%")]
