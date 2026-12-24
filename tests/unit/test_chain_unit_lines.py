"""Local lines of the chain copula under privacy units (ADR-0029 section 4, ADR-0030 section
8.6; ruling of 2026-11-28).

A leaf's line is kept when (i) the rows its trimmed fit keeps come from at least ``u_min``
units, and (ii) the ``u_min - 1`` units that hold the most of those rows hold at most half of
them; else the leaf has no line. The plants: ``k`` units whose rows lie exactly on their own
steep line, inside one leaf (``max_leaves=1``), against the same frame with those units
ordinary (each unit draws from its own stream, so the ordinary units' rows are the same).

What a fit that uses the plants' rows can promise: their weight, never their line. Rows
counted or units counted, every regression in the chain moves towards the plants by about
their share of the rows (the linear base, a regression over all rows, as much as a line); the
rule makes sure that fewer than ``u_min`` units never decide a line. Rows counted (no unit,
or ``research``) nothing changes (also the hash check and the golden test).
"""

from __future__ import annotations

import numpy as np
import pytest

from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.support import Support
from ectype.models.chain import ChainCopula
from ectype.rng import stream

POL = resolve_policy("standard")
U_MIN = max(POL.min_category_support, POL.rare_cell_min)
#: the plants' line (latent scores) and the ordinary units' line
PLANT, ORDINARY = 2.5, 0.5


def frame(*, n_units: int = 60, rows: int = 20, k: int = 0, plant_rows: int = 20,
          copy: float = 0.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``(z, unit)``: units ``0 .. k - 1`` are plants (``y = PLANT * x`` exactly), the others
    ordinary (``y = ORDINARY * x`` plus noise; with ``copy``, that share of each ordinary
    unit's rows copies ``x``: a ridge that every unit has)."""
    xs, ys, us = [], [], []
    for u in range(n_units):
        rng = np.random.default_rng([seed, u])
        r = plant_rows if u < k else rows
        x = rng.standard_normal(r)
        y = ORDINARY * x + 0.6 * rng.standard_normal(r)
        if copy:
            y = np.where(rng.random(r) < copy, x, rng.standard_normal(r))
        if u < k:
            y = PLANT * x
        xs.append(x)
        ys.append(y)
        us.append(np.full(r, u))
    return np.column_stack([np.concatenate(xs), np.concatenate(ys)]), np.concatenate(us)


def fit(z: np.ndarray, unit: np.ndarray | None, policy=POL) -> ChainCopula:
    sup = Support(policy, units=unit) if unit is not None else None
    return ChainCopula.fit(z, ["x", "y"], policy=policy, rng=stream(1, "lines"), support=sup,
                           keep_state=True, n_trees=1, max_leaves=1)


def slope(m: ChainCopula) -> float | None:
    """The stored slope of ``y``'s one leaf along ``x`` (``None``: no line)."""
    ds = m._runtime[m.columns.index("y")].ds
    lined = np.flatnonzero(ds.line_col >= 0)
    assert lined.size <= 1
    return float(ds.line_slope[lined[0]]) if lined.size else None


def effective(m: ChainCopula) -> float:
    """How ``y`` follows ``x`` in the stored model: the linear base's coefficient plus the
    leaf's line."""
    return float(m.beta[m.columns.index("y")][m.columns.index("x")]) + (slope(m) or 0.0)


def pull(m: ChainCopula, m0: ChainCopula) -> float:
    """How far the planted fit moved from the fit without plants towards the plants' line
    (0: not at all, 1: onto it)."""
    return (effective(m) - effective(m0)) / (PLANT - effective(m0))


def lines(m: ChainCopula) -> list[dict]:
    return [r for r in m.fit_state["lines"] if r["column"] == "y"]


def on_plant_line(m: ChainCopula, seed: int = 5, n: int = 20_000) -> float:
    """Share of generated rows within 0.02 of the plants' line, away from the origin (where
    every line meets)."""
    z = m.sample(n, stream(seed, "draw"))
    x, y = z[:, 0], z[:, 1]
    return float(np.mean((np.abs(y - PLANT * x) < 0.02) & (np.abs(x) > 0.5)))


@pytest.mark.parametrize("k", [1, 3, U_MIN - 1])
def test_plants_of_ordinary_size_weigh_as_their_rows(k: int) -> None:
    """``k`` plants among 60 units of 20 rows each: the stored model moves towards them by at
    most their share of the rows (as any regression over the rows does), the line kept under
    units is the row-counted fit's, and the plants' line is not generated."""
    z0, u0 = frame(k=0)
    z, u = frame(k=k)
    m0, m = fit(z0, u0), fit(z, u)
    assert pull(m, m0) <= k / 60 + 0.02
    s = slope(m)
    assert s is None or s == slope(fit(z, None))
    assert all(r["units"] >= U_MIN and r["top_share"] <= 0.5 for r in lines(m) if r["kept"])
    assert on_plant_line(m) <= on_plant_line(m0) + 0.003


@pytest.mark.parametrize("k", [1, 3, U_MIN - 1])
def test_plants_holding_most_rows_of_the_leaf_lose_the_line(k: int) -> None:
    """The plants hold 60% of the leaf's rows. Rows counted, the line follows them (the
    planted frame is a real test). Units counted, the rows the trimmed fit keeps come from
    many units ((i) holds) but fewer than ``u_min`` hold most of them: (ii) withdraws the
    line, and the plants' line is not generated more often than without plants."""
    z0, u0 = frame(n_units=40, rows=15, k=0)
    z, u = frame(n_units=40, rows=15, k=k, plant_rows=int(round(900 / k)))
    assert pull(fit(z, None), fit(z0, None)) > 0.9
    m0, m = fit(z0, u0), fit(z, u)
    assert slope(m) is None
    rec = lines(m)
    assert len(rec) == 1 and not rec[0]["kept"] and not rec[0]["stored"]
    assert rec[0]["units"] >= U_MIN and rec[0]["top_share"] > 0.5 and rec[0]["why"] == "share"
    assert on_plant_line(m) <= on_plant_line(m0) + 0.003


def test_where_the_rule_switches_on_the_line_may_follow_plants() -> None:
    """``2 * u_min`` plants of 30 rows among 40 ordinary units of 15 rows (half the rows):
    no ``u_min - 1`` of them hold half of the rows the trimmed fit keeps, so the line is kept
    and follows them (under units no line was ever kept before the rule)."""
    z0, u0 = frame(n_units=40, rows=15, k=0)
    z, u = frame(n_units=40 + 2 * U_MIN, rows=15, k=2 * U_MIN, plant_rows=30)
    m = fit(z, u)
    assert slope(m) is not None
    assert pull(m, fit(z0, u0)) > 0.5
    (rec,) = lines(m)
    assert rec["kept"] and rec["stored"] and rec["units"] >= 2 * U_MIN
    assert rec["top_share"] <= 0.5


def test_an_ordinary_ridge_keeps_its_line_under_units() -> None:
    """60 units, each with a third of its rows copying ``x``: the line along the ridge is
    kept under units (it was withdrawn before the rule) and is the row-counted fit's."""
    z, u = frame(copy=1 / 3)
    s_rows, s_units = slope(fit(z, None)), slope(fit(z, u))
    assert s_rows is not None and s_units is not None
    assert s_units == s_rows
    assert s_units > 0.3                      # (the ridge: slope 1; the other rows: 0)


def test_rows_counted_the_lines_are_those_of_before() -> None:
    """``research`` (minimum 1) counts rows: the same model with or without a unit column
    handed to the support layer, and no line record is made (the audit
    states that the lines of a row-counted fit follow the row rule)."""
    z, u = frame(k=3)
    research = resolve_policy("research")
    a, b = fit(z, None, research), fit(z, u, research)
    assert slope(a) == slope(b)
    ds_a, ds_b = a._runtime[1].ds, b._runtime[1].ds
    assert np.array_equal(ds_a.means, ds_b.means) and np.array_equal(ds_a.sds, ds_b.sds)
    assert a.fit_state["lines"] is None and b.fit_state["lines"] is None


def test_the_audit_reports_the_units_behind_every_stored_line() -> None:
    """The support audit's line check on the chain's fit state: for every stored line the
    distinct units among the rows its trimmed fit kept and the share of the ``u_min - 1``
    largest of them; nothing below the rule. A forged record (the rows of ``u_min - 1``
    units) is reported below on both counts, and a stored line without a record too."""
    from ectype.privacy.audit import SupportAudit, _chain_lines

    z, u = frame(n_units=40 + 2 * U_MIN, rows=15, k=2 * U_MIN, plant_rows=30)
    m = fit(z, u)

    def audit(state: dict) -> SupportAudit:
        a = SupportAudit(unit=["u"], units=int(u.max()) + 1, minimum=U_MIN,
                         cell_minimum=U_MIN)
        _chain_lines(a, state, np.asarray(m.dists.line_col), np.asarray(m.col_dists),
                     list(m.columns), u, U_MIN)
        return a

    good = audit(m.fit_state)
    assert good.checked.get("local_lines") == 1 == len(good.lines)
    assert good.lines[0]["units"] >= 2 * U_MIN and good.lines[0]["top_share"] <= 0.5
    assert good.n_below == 0
    forged = dict(m.fit_state)
    forged["lines"] = [dict(r, rows=np.flatnonzero(u < U_MIN - 1)) for r in m.fit_state["lines"]]
    bad = audit(forged)
    assert bad.below.get("local_lines") == 1 and bad.below.get("line_shares") == 1
    bare = audit(dict(m.fit_state, lines=[]))
    assert bare.below.get("local_lines") == 1
