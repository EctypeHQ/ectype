"""ADR-0031's forms counted in privacy units (ADR-0029, section "Merged with ADR-0031"): what
rows of fewer units than the minimum hold decides nothing, however many rows they are; with
enough units, or with rows counted, it does."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint import disclosure as D
from ectype.fingerprint.support import Support
from ectype.fingerprint.targets import UNIT_RANGE_PARAM

POL = D.resolve_policy("standard")


def _table(few: int, **columns) -> pl.DataFrame:
    """100 customers of 12 rows; the first ``few`` customers are the ones a column singles out
    (``few`` below 10: rare by customers, 12 rows each: common by rows)."""
    rng = np.random.default_rng(0)
    cust = np.repeat(np.arange(100), 12)
    mine = cust < few
    out = {"customer": cust, "x": np.round(rng.normal(50, 5, 1200), 1),
           "g": rng.choice(["a", "b"], 1200)}
    for name, build in columns.items():
        out[name] = build(rng, mine)
    return pl.DataFrame(out)


def _fit(df: pl.DataFrame, level: str) -> ectype.Fingerprint:
    kw = {"privacy_unit": "customer"} if level == "entity" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ectype.Profiler(policy=level, effort="fast", seed=1, quality="off", **kw).fit(df)


def _col(fp: ectype.Fingerprint, name: str):
    return next(c for c in fp.manifest.columns if c.name == name)


def _filled(rng, mine) -> list:
    return [float(v) if k else None for v, k in zip(rng.normal(7, 1, mine.size), mine)]


@pytest.mark.parametrize(("level", "few", "empty"), [
    ("entity", 9, True), ("entity", 30, False), ("standard", 9, False)])
def test_a_column_filled_by_few_units_is_fitted_empty(level: str, few: int, empty: bool) -> None:
    fp = _fit(_table(few, v=_filled), level)
    out = ectype.Generator.from_fingerprint(fp).generate(400, seed=2)
    assert (out["v"].null_count() == 400) is empty
    assert (_col(fp, "v").min_value is None) is empty


@pytest.mark.parametrize(("level", "few", "none"), [
    ("entity", 9, True), ("entity", 30, False), ("standard", 9, False)])
def test_empty_cells_of_few_units_are_none(level: str, few: int, none: bool) -> None:
    fp = _fit(_table(few, v=lambda r, k: [None if m else float(v) for v, m in zip(
        r.normal(7, 1, k.size), k)]), level)
    assert (_col(fp, "v").null_fraction == 0.0) is none
    assert ("v" not in fp.manifest.model.missingness) is none


@pytest.mark.parametrize("few", [1, 9])
def test_the_values_of_few_extreme_units_enter_by_rank(few: int) -> None:
    """One and nine customers far above the others: nothing stored reaches beyond the others."""
    df = _table(few, v=lambda r, k: np.where(k, 1e6, 0.0) + np.round(r.normal(50, 5, k.size), 1))
    fp = _fit(df, "entity")
    assert _col(fp, "v").max_value < 100
    stored = [t for t in fp.calibration.targets if t.columns == ["v"]
              and UNIT_RANGE_PARAM in t.params]
    assert stored and all(t.params[UNIT_RANGE_PARAM]["v"][1] < 100 for t in stored)
    assert ectype.Generator.from_fingerprint(fp).generate(2000, seed=1)["v"].max() < 200


def test_decimals_of_few_units_set_no_step_and_those_of_many_do() -> None:
    """The step a mixed column is on: rows off it from few customers are none; a column all of
    whose customers write decimals is not a whole-number one, though its rows are fewer than
    the bounded minimum of rows (found in this merge on a table of 26 customers)."""
    from ectype.models.marginals import _unit_granularity

    rng = np.random.default_rng(3)
    units = np.repeat(np.arange(26), 6)
    sup = Support(POL, units=units)
    bounded = int(sup.bounded_policy().min_category_support)
    whole = rng.integers(0, 40, units.size).astype(float)
    off = np.where(units < 9, 0.37, 0.0)
    assert _unit_granularity(whole + off, whole + off, sup, bounded) == (1.0, 0)
    off = np.where(units < 10, 0.37, 0.0)
    assert _unit_granularity(whole + off, whole + off, sup, bounded)[1] == 2
    fine = np.round(rng.normal(46, 0.5, 60), 6)
    sup = Support(POL, units=np.repeat(np.arange(20), 3))
    assert _unit_granularity(fine, fine, sup, 60)[1] == 6


def test_unit_guards_do_nothing_when_rows_count() -> None:
    sup = Support(POL)
    v = np.random.default_rng(1).normal(size=300)
    assert sup.rank_range(v) is None
    np.testing.assert_array_equal(sup.rank_only(v), D.rank_only(v, POL))
    mask = np.arange(300) < 9
    assert sup.few(mask) and not sup.few(np.arange(300) < 10)
    assert sup.stored_count(np.arange(300) < 27, 300) == D.stored_count(27, 300, POL)


def test_a_confirmed_panel_is_counted_over_its_entities() -> None:
    """Three stores whose history starts a year before the other forty's: at ``standard`` their
    rows (more than the minimum) set the panel's first period, at ``entity`` they do not, and
    the panel targets say that entities were counted, so the output is measured the same way."""
    import datetime as dt

    rng = np.random.default_rng(5)
    start = dt.date(2020, 1, 6)
    rows = [(f"s{e:02d}", start + dt.timedelta(weeks=int(w)),
             float(np.round(100 + 3 * e + 10 * np.sin(2 * np.pi * w / 13) + rng.normal(0, 4), 1)))
            for e in range(43) for w in range(0 if e < 3 else 52, 130)]
    df = pl.DataFrame(rows, schema=["store", "week", "sales"], orient="row")

    def fit(level: str) -> ectype.Fingerprint:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ectype.Profiler(policy=level, effort="fast", seed=1, quality="off",
                                   temporal={"time_col": "week", "entity_col": "store",
                                             "value_cols": ["sales"]}).fit(df)

    late = (start + dt.timedelta(weeks=52)).isoformat()
    by_rows, by_units = fit("standard"), fit("entity")
    assert by_rows.manifest.temporal.model_dump()["start"][:10] < late
    sec = by_units.manifest.temporal.model_dump()
    assert sec["start"][:10] == late
    kinds = {t["metric"]: t.get("counted") for t in sec["panel_targets"]["targets"]}
    assert set(kinds.values()) == {"entities", None}
    assert all("counted" not in t for t in
               by_rows.manifest.temporal.model_dump()["panel_targets"]["targets"])
    out = ectype.generate_temporal(by_units, seed=3, mode="resample", count_policy="natural")
    report = ectype.validate(by_units, out)
    results = {r.metric: r for r in report.sealed.results}
    assert results and all(r.error is None for r in results.values())
    assert results["panel.peak"].passed and results["panel.within"].passed


@pytest.mark.parametrize(("few", "stored"), [(9, False), (10, True)])
def test_the_pooled_transitions_of_few_sequences_are_dropped(few: int, stored: bool) -> None:
    """Nine sequences that make a rare transition five times each (45 transitions): no share
    of the row is given to it (found in this merge: the pooled mass was counted in rows)."""
    from ectype.temporal.events import transition_matrix

    seqs = [np.array([0, 1] * 20 + ([0, 2] * 5 if i < few else [0, 1] * 5)) for i in range(60)]
    seqs += [np.array([2, 0, 1] * 5) for _ in range(20)]
    p, _ = transition_matrix(seqs, 3, np.array([0.5, 0.3, 0.2]), 10, by_sequence=True)
    assert bool(p[0, 2] > 0) is stored
