"""Place T-A of the sweep: the length of a stored grid follows the exact number
of filled rows.

Under a minimum above 1 every length, size or number of candidates that is derived from a count
of rows is derived from the STORED count of those rows (ADR-0031, the rule for counts), so that
nothing stored steps where the stored count does not step. A plant of ``k`` empty cells (``k``
= 1 and ``m - 1``) in a column of 150 (or 1,000) filled rows is compared with a control whose
``k`` cells hold ordinary values: the stored count of filled rows is the same (the complement
is below ``m``), and so must be every length that follows from it. Across a step of the stored
count (``k = m``) the lengths may differ, and on these tables they do (the counter-tests).

The tables are the sweep's cases ``g1``, ``g2``, ``g3`` and ``g5``
(rebuilt here), fabricated values only.
Under ``research`` (a minimum of 1) nothing here changes: the stored count is the count.
"""

from __future__ import annotations

import datetime as dt
import json
from functools import cache

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.disclosure import POLICIES

POLICY_NAMES = ("standard", "strict")


def _m(policy: str) -> int:
    """The policy's count minimum (``disclosure.count_minimum``, written out so that the test
    also runs on the released engine)."""
    p = POLICIES[policy]
    return max(1, int(p.min_category_support), int(p.rare_cell_min))


def _cases():
    return [(p, k) for p in POLICY_NAMES for k in (1, _m(p) - 1)]


def _cents(n: int, k: int, plant: bool) -> pl.DataFrame:
    """``v``: cents of a lognormal amount; ``noise``: a second column. The first ``k`` cells of
    ``v`` are empty in the plant and hold other ordinary values in the control."""
    rng = np.random.default_rng(7)
    v = np.round(rng.lognormal(3, 0.6, n), 2).tolist()
    noise = np.round(rng.normal(0, 1, n), 3).tolist()
    other = np.round(rng.lognormal(3, 0.6, k), 2).tolist()
    head = [None] * k if plant else other
    return pl.DataFrame({"v": head + v[k:], "noise": noise},
                        schema={"v": pl.Float64, "noise": pl.Float64})


@cache
def _fit_cents(policy: str, n: int, k: int, plant: bool) -> ectype.Fingerprint:
    return ectype.Profiler(policy=policy, seed=0).fit(_cents(n, k, plant))


def _targets(fp: ectype.Fingerprint, prefix: str) -> dict[tuple[str, str], dict]:
    out = {}
    for name, ts in (("calibration", fp.calibration.targets),
                     ("sealed", fp.open_seal().targets)):
        for t in ts:
            if t.id.startswith(prefix):
                out[(name, t.id)] = t.value
    return out


# ------------------------------------------------------------------ the quantile summary targets


def _grids(fp: ectype.Fingerprint) -> dict:
    out = {}
    for metric in ("univariate.ks:v", "univariate.wasserstein:v"):
        for key, val in _targets(fp, metric).items():
            out[key] = (list(val["levels"]), len(val["quantiles"]))
    return out


@pytest.mark.parametrize(("policy", "k"), _cases())
def test_the_quantile_grid_of_a_target_follows_the_stored_count(policy, k):
    """``univariate.ks`` and ``univariate.wasserstein`` of the column, in the calibration and
    the sealed targets: the levels (a function of the count alone) and the number of stored
    quantiles are the control's (script ``g1``: 15 points against 16 with one empty cell)."""
    plant, control = _grids(_fit_cents(policy, 150, k, True)), \
        _grids(_fit_cents(policy, 150, k, False))
    assert control, "the premise: the column has quantile targets"
    assert plant == control


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_the_quantile_grid_of_a_target_steps_with_the_stored_count(policy):
    """The counter-test: ``m`` empty cells move the stored count of filled rows by a step, and
    the grid with it."""
    m = _m(policy)
    plant, control = _grids(_fit_cents(policy, 150, m, True)), \
        _grids(_fit_cents(policy, 150, m, False))
    assert plant.keys() == control.keys()
    assert all(plant[key][1] < control[key][1] for key in control)


# ------------------------------------------------------------------ the granularity target


def _sizes(fp: ectype.Fingerprint) -> dict:
    return {key: (list(val["sizes"]), len(val["distinct"]))
            for key, val in _targets(fp, "univariate.granularity:v").items()}


@pytest.mark.parametrize(("policy", "k"), _cases())
def test_the_subsample_sizes_of_the_granularity_target_follow_the_stored_count(policy, k):
    """``univariate.granularity`` of the column: the subsample sizes at which the share of
    distinct values is stored (at most a tenth of the rows) are the control's (script ``g2``:
    [10] at 999 filled rows against [10, 100] at 1,000)."""
    plant, control = _sizes(_fit_cents(policy, 1000, k, True)), \
        _sizes(_fit_cents(policy, 1000, k, False))
    assert control, "the premise: the column has a granularity target"
    assert plant == control


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_the_subsample_sizes_step_with_the_stored_count(policy):
    """The counter-test: ``m`` empty cells of 1,000 make the stored count 1,000 - m, below
    the size 100's tenth, and the size goes."""
    m = _m(policy)
    plant, control = _sizes(_fit_cents(policy, 1000, m, True)), \
        _sizes(_fit_cents(policy, 1000, m, False))
    assert plant.keys() == control.keys()
    assert all(len(plant[key][0]) < len(control[key][0]) for key in control)


# ------------------------------------------------------------------ the marginal and its selection

#: rows of the tables whose marginal is a quantile grid: under ``strict`` 150 rows are a coarse
#: summary (``needs_coarse_summary``: 20 / 150 > 0.1), so its tables have 300
GRID_ROWS = {"standard": 150, "strict": 300}


def _dates(n: int, k: int, plant: bool) -> pl.DataFrame:
    """``v``: days over two years (script ``g5``); the first ``k`` empty in the plant."""
    rng = np.random.default_rng(7)

    def day() -> dt.date:
        return dt.date(2023, 1, 1) + dt.timedelta(days=int(rng.integers(0, 730)))

    v = [day() for _ in range(n)]
    noise = np.round(rng.normal(0, 1, n), 3).tolist()
    other = [day() for _ in range(k)]
    head = [None] * k if plant else other
    return pl.DataFrame({"v": head + v[k:], "noise": noise},
                        schema={"v": pl.Date, "noise": pl.Float64})


@cache
def _fit_dates(policy: str, n: int, k: int, plant: bool) -> ectype.Fingerprint:
    return ectype.Profiler(policy=policy, seed=0).fit(_dates(n, k, plant))


def _marginal_grid(fp: ectype.Fingerprint) -> tuple:
    from ectype.models.base import marginal_from_spec

    spec = fp.manifest.model.marginals["v"]
    model = marginal_from_spec(spec, fp.arrays)
    return spec.kind, [float(x) for x in getattr(model, "levels", [])], \
        int(np.size(getattr(model, "quantiles", [])))


@pytest.mark.parametrize(("policy", "k"), _cases())
def test_the_stored_marginal_grid_follows_the_stored_count(policy, k):
    """The stored marginal of a date column (``arrays/marginal.v`` levels and quantiles):
    the kind, the levels and the number of quantiles are the control's (script ``g5``: 15
    grid points against 16 with one empty cell of 150)."""
    plant, control = _marginal_grid(_fit_dates(policy, GRID_ROWS[policy], k, True)), \
        _marginal_grid(_fit_dates(policy, GRID_ROWS[policy], k, False))
    assert control[0] == "empirical", "the premise: a quantile grid is stored"
    assert plant == control


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_the_stored_marginal_grid_steps_with_the_stored_count(policy):
    m = _m(policy)
    plant, control = _marginal_grid(_fit_dates(policy, GRID_ROWS[policy], m, True)), \
        _marginal_grid(_fit_dates(policy, GRID_ROWS[policy], m, False))
    assert plant[2] < control[2]


def _selection(fp: ectype.Fingerprint) -> dict:
    d = fp.diagnostics["marginal_selection"]["v"]
    return {"n_train": d.get("n_train"), "n_holdout": d.get("n_holdout"),
            "n_parameters": {c: x.get("n_parameters")
                             for c, x in sorted(d.get("candidates", {}).items())}}


@pytest.mark.parametrize(("policy", "k"), _cases())
def test_the_selection_sizes_its_candidates_by_the_stored_count(policy, k):
    """The marginal selection's diagnostics of the cents column (script ``g3``): the
    candidates' numbers of parameters (the empirical candidate's grid, fitted on the training
    split) and the split's sizes are the control's (17 against 16 with one empty cell)."""
    plant, control = _selection(_fit_cents(policy, GRID_ROWS[policy], k, True)), \
        _selection(_fit_cents(policy, GRID_ROWS[policy], k, False))
    assert "empirical" in control["n_parameters"], "the premise: an empirical candidate"
    assert plant == control


# ------------------------------------------------------------------ the mixed model's slab

#: rows of the zero-spiked tables: the slab (about two thirds of them) holds a quantile grid
SLAB_ROWS = {"standard": 400, "strict": 800}


def _spiked(n: int, k: int, plant: bool) -> pl.DataFrame:
    """``v``: an amount in cents with about a third of the rows at exactly 0 (a mixed model:
    an atom at 0 and a slab); the first ``k`` rows are slab rows, empty in the plant."""
    rng = np.random.default_rng(11)
    zero = rng.random(n) < 0.35
    v = np.where(zero, 0.0, np.round(rng.lognormal(3, 0.6, n), 2))
    v[:k] = np.round(rng.lognormal(3, 0.6, k), 2)
    vals = v.tolist()
    if plant:
        vals[:k] = [None] * k
    noise = np.round(rng.normal(0, 1, n), 3).tolist()
    return pl.DataFrame({"v": vals, "noise": noise},
                        schema={"v": pl.Float64, "noise": pl.Float64})


@cache
def _slab(policy: str, k: int, plant: bool) -> tuple:
    from ectype.models.base import marginal_from_spec

    fp = ectype.Profiler(policy=policy, seed=0).fit(_spiked(SLAB_ROWS[policy], k, plant))
    spec = fp.manifest.model.marginals["v"]
    slab = getattr(marginal_from_spec(spec, fp.arrays), "slab", None)
    return spec.kind, type(slab).__name__, int(np.size(getattr(slab, "levels", [])))


@pytest.mark.parametrize(("policy", "k"), _cases())
def test_the_slab_grid_follows_the_stored_count(policy, k):
    """The mixed model's slab (``arrays/marginal.v slab.levels`` and ``slab.quantiles``,
    groups 7 and 8 of the sweep's table): its grid counts the column's withheld empty cells
    in, as the column's stored count does, so it is the control's (25 against 26 points with
    m - 1 empty slab rows before)."""
    plant, control = _slab(policy, k, True), _slab(policy, k, False)
    assert control[:2] == ("mixed", "EmpiricalMarginal"), "the premise: a slab grid"
    assert plant == control


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_the_slab_grid_steps_with_the_stored_count(policy):
    m = _m(policy)
    plant, control = _slab(policy, m, True), _slab(policy, m, False)
    assert plant[2] < control[2]


# ------------------------------------------------------------------ the coordinates' cells

COORD_ROWS = 150
#: what the coordinates' diagnostics store of a pair that are decisions, sizes from the policy,
#: and the stored count of the pair's rows: the control's at k = 1 and m - 1
COORD_SAME = ("columns", "kind", "source", "cells", "rows", "min_rows", "cell_min",
              "point_masses")
#: counts of rows within the cells: stored counts (they move with any row, by one step)
COORD_COUNTS = ("rows", "smallest_cell", "median_cell", "trimmed_rows")


def _latlon(n: int, k: int, plant: bool) -> pl.DataFrame:
    """The sweep's ``latlon``: a latitude/longitude pair near (40, -75) and ``noise``. The
    first ``k`` latitudes are empty in the plant (their longitudes kept); in the control the
    first ``k`` rows hold other ordinary points."""
    rng = np.random.default_rng([0, 4242])
    lat = np.round(40 + rng.normal(0, 0.5, n + k), 4)
    lon = np.round(-75 + rng.normal(0, 0.5, n + k), 4)
    noise = np.round(rng.normal(0, 1, n), 3)
    la, lo = lat[:n].tolist(), lon[:n].tolist()
    if plant:
        la[:k] = [None] * k
    else:
        la[:k], lo[:k] = lat[n:].tolist(), lon[n:].tolist()
    return pl.DataFrame({"latitude": la, "longitude": lo, "noise": noise.tolist()},
                        schema={"latitude": pl.Float64, "longitude": pl.Float64,
                                "noise": pl.Float64})


@cache
def _coords(policy: str, k: int, plant: bool) -> tuple:
    fp = ectype.Profiler(policy=policy, seed=0).fit(_latlon(COORD_ROWS, k, plant))
    diag = fp.manifest.diagnostics.get("coordinates") or {}
    applied = [tuple((key, json.dumps(d.get(key))) for key in COORD_SAME)
               for d in diag.get("applied", [])]
    counts = [d.get(key) for d in diag.get("applied", []) for key in COORD_COUNTS]
    refused = [(d.get("columns"), d.get("reason")) for d in diag.get("not_selected", [])]
    shapes = sorted((name.split("-")[0], tuple(np.shape(fp.arrays.get(ref))))
                    for c in fp.manifest.model.coordinates for name, ref in c.arrays.items())
    return applied, refused, shapes, counts


@pytest.mark.parametrize(("policy", "k"), _cases())
def test_the_coordinates_cells_follow_the_stored_count(policy, k):
    """A pair of which fewer than m rows hold one half only (the sweep's ``latlon`` x
    ``null``) is modelled as the control's pair is: the rows with one half are none (they
    decide nothing); the decision, the stored count of the pair's rows and the arrays' shapes
    are the control's, and every count of rows the diagnostics hold is a stored count. Before,
    one such row refused the pair ("one half is missing without the other on 1 row(s)"), and
    the diagnostics held exact counts (149 rows against 150)."""
    m = _m(policy)
    plant, control = _coords(policy, k, True), _coords(policy, k, False)
    assert control[0], "the premise: the control's pair is modelled"
    assert plant[:3] == control[:3]
    for v in plant[3] + control[3]:
        assert v in (0, COORD_ROWS) or (v % m == 0 and m <= v <= COORD_ROWS - m), plant[3]


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_a_pair_with_m_rows_of_one_half_is_refused(policy):
    """At the minimum the rows of one half are a stored count, and the pair is refused (the
    rule's own step); the reason quotes no count below the minimum."""
    applied, refused, _, _ = _coords(policy, _m(policy), True)
    assert not applied and refused


# ------------------------------------------------------------------ the clip levels


@pytest.mark.parametrize("policy", (*POLICY_NAMES, "research"))
def test_the_uniform_and_count_grid_clip_levels_follow_the_stored_count(policy, monkeypatch):
    """The uniform candidate's and the count grid's support-widened clip levels (``m / n``)
    and the uniform's pad are derived from the stored count of the filled rows, not from the
    exact number of values (the sweep's ``cents`` x ``null`` tail, strict, k = 19: the uniform
    passed or not with the count). Under ``research`` the exact number, as released."""
    import ectype.models.marginals as M

    seen: list[int] = []
    real = M.support_clip_levels

    def spy(n, pol):
        seen.append(int(n))
        return real(n, pol)

    monkeypatch.setattr(M, "support_clip_levels", spy)
    pol = POLICIES[policy]
    rows = 150
    n = rows - (_m("strict" if policy == "research" else policy) - 1)    # stored: all rows
    x = np.round(np.random.default_rng(3).lognormal(3, 0.6, n), 2)
    token = M.ROWS_OF_VALUES.set(M.values_counted(n, rows, pol))
    try:
        M.UniformMarginal.fit(x, policy=pol)
        M._count_grid(np.round(x), pol)
    finally:
        M.ROWS_OF_VALUES.reset(token)
    want = n if policy == "research" else rows
    assert seen == [want, want]


# ------------------------------------------------------------------ the derived columns

def _derived(kind: str, k: int, plant: bool, n: int = 150) -> pl.DataFrame:
    """The sweep's ``sum_group`` (``total = a + b``) or ``ordering`` (``a <= b``) and
    ``noise``. The first ``k`` cells of ``a`` are empty in the plant; in the control the first
    ``k`` rows hold another ordinary row of the group."""
    rng = np.random.default_rng([0, 4242])
    if kind == "sum":
        a, b = rng.integers(1, 100, n + k), rng.integers(1, 50, n + k)
        cols = {"a": a, "b": b, "total": a + b}
    else:
        a = rng.integers(0, 1000, n + k)
        cols = {"a": a, "b": a + rng.integers(1, 50, n + k)}
    noise = np.round(rng.normal(0, 1, n), 3).tolist()
    out = {}
    for name, v in cols.items():
        v = v.astype(np.int64).tolist()
        head = v[n:] if not plant else ([None] * k if name == "a" else v[:k])
        out[name] = head + v[k:n]
    out["noise"] = noise
    return pl.DataFrame(out, schema={**{c: pl.Int64 for c in cols}, "noise": pl.Float64})


@cache
def _decided(policy: str, kind: str, k: int, plant: bool) -> tuple:
    fp = ectype.Profiler(policy=policy, seed=0).fit(_derived(kind, k, plant))
    st = fp.manifest.diagnostics.get("structure") or {}
    decided = sorted((part, d.get("expression"), d.get("kind"), d.get("target"))
                     for part in ("applied", "enforced", "implied", "skipped")
                     for d in st.get(part, []))
    notes = sorted((c.name, n.split(":")[0]) for c in fp.manifest.columns for n in c.notes
                   if "detected" in n or "sum" in n)
    transforms = sorted((t.kind, t.target, tuple(t.inputs)) for t in fp.manifest.model.transforms)
    return decided, notes, transforms


@pytest.mark.parametrize("kind", ["sum", "ordering"])
@pytest.mark.parametrize(("policy", "k"), _cases())
def test_fewer_empty_cells_than_the_minimum_decide_no_derived_column(policy, k, kind):
    """The sweep's ``sum_group`` and ``ordering`` x ``null`` (k = 9, standard: 479 and 444
    stored paths): ``k`` empty cells of ``a`` refused the detected sum (``incompatible
    nulls``) and turned the ordering's target from ``b`` to ``a``. Empty cells below the
    minimum are left out (ADR-0031): the null checks of the structure judge their stored
    count, and the decisions are the control's."""
    plant, control = _decided(policy, kind, k, True), _decided(policy, kind, k, False)
    assert control[0] or control[1] or control[2], "the premise: something is derived"
    assert plant == control
