"""A column empty but for a few rows: the value of those rows is neither stored nor generated.

Under a policy with a count minimum ``m`` (the larger of ``min_category_support`` and
``rare_cell_min``: 10 under ``standard``, 20 under ``strict``), a column that holds a value in
fewer than ``m`` rows is fitted as an empty column. Up to 0.3.0 one filled row made the column a
constant: its value was stored in ``model.constants`` and written into every generated row.

The guard is the exact pair: the same table fitted with the column nearly empty and entirely
empty must give the same stored fingerprint (every member of the saved file, the in-memory data
quality findings), the same generated rows, and nothing of the value anywhere in the file, as
text or as a number. Only what differs between two fits of one table is left out, and that set
is itself checked. From ``m`` filled rows on, nothing changes (the constant, the neighbour of
``m`` to ``2m - 2`` filled rows); under ``research`` (``m = 1``) nothing changes.

Fabricated tables only.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import resolve_policy, stored_count
from ectype.generation.generator import Generator
from ectype.profiler import Profiler

N = 1000
GENERATED = 20_000
MINIMUM = {"standard": 10, "strict": 20}

#: one column per type; the first value of each, and the values derived from it, appear
#: nowhere else in the table
LONE: dict[str, Any] = {
    "x_f": 734561.25,
    "x_i": 8675309,
    "x_t": "QZX-lone-77",
    "x_d": date(1961, 3, 17),
    "x_dt": datetime(1961, 3, 17, 13, 47, 29),
    "x_b": True,
}
DTYPES: dict[str, pl.DataType] = {
    "x_f": pl.Float64(), "x_i": pl.Int64(), "x_t": pl.String(), "x_d": pl.Date(),
    "x_dt": pl.Datetime("us"), "x_b": pl.Boolean(),
}


def lone_value(column: str, j: int) -> Any:
    """The ``j``-th distinct value of ``column`` (``j = 0`` is ``LONE[column]``)."""
    v = LONE[column]
    if column == "x_f":
        return v + 1.5 * j
    if column == "x_i":
        return v + j
    if column == "x_t":
        return v if j == 0 else f"{v}-{j}"
    if column == "x_d":
        return v + timedelta(days=j)
    if column == "x_dt":
        return v + timedelta(hours=j)
    return v if j % 2 == 0 else (not v)


def table(k: int, mode: str = "one", columns: tuple[str, ...] = tuple(LONE),
          n: int = N) -> pl.DataFrame:
    """Four ordinary columns and the ``columns`` of ``LONE``, each filled in ``k`` rows (its own
    rows) with one value (``mode="one"``), ``k`` different values (``"distinct"``) or one value
    in all but the last row and another in that one (``"almost one"``); ``k = 0`` is the
    control, the same table with those columns entirely empty."""
    r = np.random.default_rng(3)
    cols: dict[str, Any] = {
        "noise": r.normal(0, 1, n),
        "count": r.integers(0, 50, n),
        "grp": r.choice(["a", "b", "c"], n),
        "day": [date(2020, 1, 1) + timedelta(days=int(x)) for x in r.integers(0, 365, n)],
    }
    for ci, c in enumerate(LONE):
        if c not in columns:
            continue
        vals: list[Any] = [None] * n
        for j in range(k):
            pos = (j * 37 + ci * 5) % n
            if mode == "one":
                vals[pos] = lone_value(c, 0)
            elif mode == "distinct":
                vals[pos] = lone_value(c, j)
            else:
                vals[pos] = lone_value(c, 0 if j < k - 1 else 1)
        cols[c] = pl.Series(vals, dtype=DTYPES[c])
    return pl.DataFrame(cols)


# --- what a fingerprint stores ---------------------------------------------------------------
def _flat(obj: Any, prefix: str) -> dict[str, Any]:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for key, v in obj.items():
            out.update(_flat(v, f"{prefix}.{key}"))
        return out or {prefix: {}}
    if isinstance(obj, list):
        out = {}
        for i, v in enumerate(obj):
            out.update(_flat(v, f"{prefix}[{i}]"))
        return out or {prefix: []}
    return {prefix: obj}


def stored(fp: Any, path: Path) -> dict[str, Any]:
    """Everything the saved file holds, member by member (JSON members flattened to their
    paths, other members as bytes), and the data quality findings kept in memory for whoever
    fitted (``_quality_local``)."""
    fp.save(path)
    out: dict[str, Any] = {}
    with zipfile.ZipFile(path) as zf:
        for member in sorted(zf.namelist()):
            data = zf.read(member)
            try:
                out.update(_flat(json.loads(data), member))
            except (UnicodeDecodeError, json.JSONDecodeError):
                out[member] = data
    out.update(_flat(getattr(fp, "_quality_local", {}), "quality_local"))
    return out


def _numbers(column: str, k: int) -> tuple[float, float]:
    """The range of the numbers by which ``column``'s values (``k`` of them) could be stored:
    the value itself, days or microseconds since 1970 for dates and timestamps."""
    span = max(k, 2) + 1
    if column == "x_f":
        return LONE[column] - 0.5, LONE[column] + 1.5 * span + 0.5
    if column == "x_i":
        return LONE[column] - 0.5, LONE[column] + span + 0.5
    if column == "x_d":
        d0 = (LONE[column] - date(1970, 1, 1)).days
        return d0 - 0.5, d0 + span + 0.5
    us = (LONE[column] - datetime(1970, 1, 1)) // timedelta(microseconds=1)
    return us - 1e6, us + span * 3.6e9 + 1e6


#: what marks a value of the ``LONE`` columns in a text
TEXT_MARKS = ("734561", "734562", "734563", "734564", "734565", "734566", "734567", "734568",
              "734569", "734570", "734571", "734572", "734573", "734574", "734575", "734576",
              "734577", "734578", "734579", "734580", "734581", "734582", "734583", "734584",
              "734585", "734586", "734587", "734588", "734589", "734590", "8675309", "867531",
              "867532", "867533", "867534", "QZX", "1961-03", "1961-04")


def traces(path: Path, k: int) -> list[str]:
    """Every place in the saved file where a value of the ``LONE`` columns shows: as text in
    any member, as a number in a JSON member or an array (the value, or the date or timestamp
    as days or microseconds; a timestamp also as nanoseconds and seconds; each within 0.1%,
    for the rounding of a policy). ``checksums.sha256`` is not searched as text: it holds
    digests, which change with every fit and can hold the digits by chance."""
    ranges = [_numbers(c, k) for c in ("x_f", "x_i", "x_d", "x_dt")]
    lo_dt, hi_dt = ranges[3]
    ranges += [(lo_dt * 1e3, hi_dt * 1e3), (lo_dt / 1e6, hi_dt / 1e6)]
    # widened by 0.1% each way: a policy stores numbers to a few significant digits (strict:
    # 4, so 734561.25 is stored as 734600)
    ranges = [(min(lo * (1 - 1e-3), lo * (1 + 1e-3)), max(hi * (1 - 1e-3), hi * (1 + 1e-3)))
              for lo, hi in ranges]

    def numeric_hit(a: np.ndarray) -> bool:
        a = a[np.isfinite(a)]
        return any(bool(np.any((a >= lo) & (a <= hi))) for lo, hi in ranges)

    found: list[str] = []
    with zipfile.ZipFile(path) as zf:
        for member in sorted(zf.namelist()):
            data = zf.read(member)
            if member.endswith(".npy"):
                arr = np.load(io.BytesIO(data), allow_pickle=False)
                if arr.dtype.kind in "iuf":
                    if numeric_hit(arr.astype(float).ravel()):
                        found.append(f"{member}: a number")
                elif arr.dtype.kind in "MmUS" and any(
                        mark in str(x) for x in arr.ravel() for mark in TEXT_MARKS):
                    found.append(f"{member}: a text")
                continue
            text = data.decode("utf-8", errors="replace")
            # checksums.sha256 holds digests only, new on every fit: a planted digit run in a
            # hex digest is chance (the audit's finding, fit-repeatability f418fb72)
            if member != "checksums.sha256":
                found += [f"{member}: text {mark!r}" for mark in TEXT_MARKS if mark in text]
            try:
                obj = json.loads(data)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            nums = [v for v in _flat(obj, "").values()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if nums and numeric_hit(np.asarray(nums, dtype=float)):
                found.append(f"{member}: a number")
    return found


def _fit(policy: str, df: pl.DataFrame, **kwargs: Any) -> Any:
    return Profiler(policy, seed=0, **kwargs).fit(df)


def _role(column: Any) -> str:
    return str(getattr(column.role, "value", column.role))


# --- the control: the same table with the columns entirely empty, fitted twice ---------------
@pytest.fixture(scope="module")
def controls(tmp_path_factory) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    tmp = tmp_path_factory.mktemp("controls")
    for policy in MINIMUM:
        a = stored(_fit(policy, table(0)), tmp / f"{policy}-a.dfp")
        fp = _fit(policy, table(0))
        b = stored(fp, tmp / f"{policy}-b.dfp")
        varies = {p for p in a.keys() | b.keys() if a.get(p, object()) != b.get(p, object())}
        out[policy] = {"stored": b, "varies": varies | CREATION, "measured": varies, "path": tmp / f"{policy}-b.dfp",
                       "generated": Generator(fp).generate(GENERATED, seed=1)}
    return out


#: what differs between two fits of one table: the creation time (to the second) and the
#: checksum list, which covers the manifest
CREATION = {"manifest.json.provenance.created_at", "checksums.sha256"}


def test_two_fits_of_one_table_differ_only_in_their_creation_time(controls):
    for policy, c in controls.items():
        assert c["measured"] <= CREATION, (policy, c["measured"] - CREATION)


def _cases() -> list[Any]:
    cases = []
    for policy, m in MINIMUM.items():
        for k in range(1, m):
            for mode in ("one", "distinct") if k > 1 else ("one",):
                cases.append(pytest.param(policy, k, mode, id=f"{policy}-k{k}-{mode}"))
    return cases


@pytest.mark.parametrize(("policy", "k", "mode"), _cases())
def test_below_the_minimum_the_column_is_fitted_as_empty(policy, k, mode, controls, tmp_path):
    control = controls[policy]
    fp = _fit(policy, table(k, mode))
    got = stored(fp, tmp_path / "pair.dfp")
    keep = lambda d: {p: v for p, v in d.items() if p not in control["varies"]}  # noqa: E731
    want = keep(control["stored"])
    have = keep(got)
    differ = sorted(p for p in want.keys() | have.keys()
                    if want.get(p, object()) != have.get(p, object()))
    assert not differ, f"{len(differ)} stored paths differ from the empty control: {differ[:12]}"
    assert traces(tmp_path / "pair.dfp", k) == []
    assert traces(control["path"], k) == []

    g = Generator(fp).generate(GENERATED, seed=1)
    assert g.height == GENERATED
    for c in LONE:
        assert g[c].null_count() == GENERATED, c
        assert control["generated"][c].null_count() == GENERATED, c
    assert g.equals(control["generated"])


def _one_row_fewer_is_emptied(policy: str, controls: dict[str, dict[str, Any]]) -> None:
    """With ``m - 1`` filled rows the column is still emptied exactly as on 0.3.1: no value
    is stored, and the generated rows are those of the table with the columns empty."""
    fp = _fit(policy, table(MINIMUM[policy] - 1, "one"))
    assert not any(c in (fp.manifest.model.constants or {})
                   and fp.manifest.model.constants[c] is not None for c in LONE)
    assert Generator(fp).generate(GENERATED, seed=1).equals(controls[policy]["generated"])


def _value_or_empty(generated: pl.Series, value: Any) -> bool:
    """Every generated cell holds ``value`` or is empty (none may be filled: the joint model's
    share, see the restatement of 2026-12-01 below)."""
    filled = generated.drop_nulls()
    return filled.len() == 0 or (filled.n_unique() == 1 and filled[0] == value)


def _keeps_its_share(generated: pl.Series, share: float) -> bool:
    """The generated share of empty cells is ``share``, within 4.5 standard errors."""
    se = (share * (1 - share) / generated.len()) ** 0.5
    return abs(generated.null_count() / generated.len() - share) <= 4.5 * se


#: (policy, filled rows of 1,000) -> the columns of one value in which the joint model generates
#: no filled cell although the stored share asks for some. Measured on the PC at ``eb81a7c5``:
#: ``standard``, 10 filled rows, 0 filled cells of 20,000 in ``x_i`` and ``x_dt`` (200 asked);
#: the other four columns 183 to 211; ``strict`` (20 rows) and 18 rows under ``standard`` keep
#: the share in all six. These cells alone are asserted the weak way ("the value or empty");
#: the original expectation for them is kept as a strict expected failure beside each test.
NONE_GENERATED: dict[tuple[str, int], tuple[str, ...]] = {("standard", 10): ("x_i", "x_dt")}

#: the reason of those expected failures, in one line
NONE_GENERATED_REASON = ("the chain's tree splits the 10 filled rows of x_i and x_dt over "
                         "leaves and a leaf's rest below m is dropped (chain.py::_pool; "
                         "measured on ordinary boolean features in the same rows), so no "
                         "filled cell is generated (standard, m = 10)")


def _gap_cases() -> list[Any]:
    return [pytest.param(policy, k, c, id=f"{policy}-k{k}-{c}")
            for (policy, k), columns in NONE_GENERATED.items() for c in columns]


# --- the switch: from m filled rows on, a constant as before ---------------------------------
@pytest.mark.parametrize("policy", list(MINIMUM))
def test_at_the_minimum_one_value_is_a_constant_as_before(policy, controls):
    """Restated with the repair of the constant's empty cells. 0.3.1 (and every release
    before it) stored the value of a column of one value as a constant and wrote it into
    every generated row, so the column lost its empty cells. The repaired engine writes the
    value in the share of rows that held it and leaves the others empty (both sides are at
    least ``m`` rows here; the share is the stored count's). One row fewer is still emptied
    exactly as on 0.3.1.

    Restated again by the decision for 0.3.2:
    the empty cells of such a constant are a feature of the joint model, as for any nullable
    column, so the generated share is the joint model's: the default chain copula may
    generate a level held by exactly ``m`` of 1,000 rows rarely or not at all, as it does for
    an ordinary boolean feature (cause not measured). Asserted: the file (the stored share,
    the indicator in the joint model, the value), and every generated cell holds the value or
    is empty. Measured on this PC at ``eb81a7c5``: ``standard`` (10 filled rows) generated 0
    filled cells of 20,000 in ``x_i`` and ``x_dt`` (the stored share asks for 200; the other
    four 183 to 211); ``strict`` passed the share test. (Before, with the independent draw:
    within 4.5 standard errors of the stored share.)

    Restated a third time (the release review's terms of 2026-12-01): the weak assertion is kept
    only for the cells of ``NONE_GENERATED`` (``standard``: ``x_i`` and ``x_dt``); every other
    column keeps the original expectation (the value in every filled cell, the stored share
    within 4.5 standard errors), and the original expectation for those two is the strict
    expected failure ``test_at_the_minimum_the_level_is_generated_at_its_share``."""
    m = MINIMUM[policy]
    fp = _fit(policy, table(m, "one"))
    by_name = {c.name: c for c in fp.manifest.columns}
    g = Generator(fp).generate(GENERATED, seed=1)
    share = stored_count(N - m, N, resolve_policy(policy)) / N
    gap = NONE_GENERATED.get((policy, m), ())
    for c, v in LONE.items():
        assert _role(by_name[c]) == "constant", c
        stored_value = fp.manifest.model.constants[c]
        assert str(stored_value) == (v.isoformat() if isinstance(v, (date, datetime)) else str(v)), c
        assert by_name[c].null_fraction == pytest.approx(share), c
        assert "__empty__" + c in fp.manifest.model.encodings, c
        if c in gap:
            assert _value_or_empty(g[c], v), c
            continue
        filled = g[c].drop_nulls()
        assert filled.n_unique() == 1 and filled[0] == v, c
        assert _keeps_its_share(g[c], share), c
    _one_row_fewer_is_emptied(policy, controls)


@pytest.mark.xfail(strict=True, reason=NONE_GENERATED_REASON)
@pytest.mark.parametrize(("policy", "k", "column"), _gap_cases())
def test_at_the_minimum_the_level_is_generated_at_its_share(policy, k, column):
    """The original expectation of ``test_at_the_minimum_one_value_is_a_constant_as_before``
    for a cell of ``NONE_GENERATED``: the value in every filled cell, and the stored share of
    empty cells within 4.5 standard errors (about 200 filled cells of 20,000 for 10 filled
    rows of 1,000). Expected to fail (the joint model generates none); strict, so that a
    repair shows as a pass that must be announced."""
    v = LONE[column]
    fp = _fit(policy, table(k, "one"))
    g = Generator(fp).generate(GENERATED, seed=1)
    share = stored_count(N - k, N, resolve_policy(policy)) / N
    filled = g[column].drop_nulls()
    assert filled.n_unique() == 1 and filled[0] == v, (column, filled.len())
    assert _keeps_its_share(g[column], share), (column, filled.len())


# --- research: m = 1, nothing changes ---------------------------------------------------------
def test_research_keeps_every_value():
    fp = _fit("research", table(1, "one"))
    assert {c.name: _role(c) for c in fp.manifest.columns
            if c.name in LONE} == {c: "constant" for c in LONE}
    assert fp.manifest.model.constants["x_t"] == "QZX-lone-77"


# --- the neighbour: m to 2m - 2 filled rows, where this repair ends --------------------------
def _neighbours() -> list[Any]:
    out = []
    for policy, m in MINIMUM.items():
        for k, mode in ((m, "distinct"), (2 * m - 2, "distinct"), (m, "one"), (2 * m - 2, "one"),
                        (m, "almost one")):
            out.append(pytest.param(policy, k, mode, id=f"{policy}-k{k}-{mode}"))
    # research keeps 0.3.0's (and 0.3.1's) fit of the neighbour: the constant of one value
    # (several values are fitted as 0.3.0 fits them under research, by the selection)
    out += [pytest.param("research", k, "one", id=f"research-k{k}-one") for k in (10, 18)]
    return out


@pytest.mark.parametrize(("policy", "k", "mode"), _neighbours())
def test_the_neighbour_is_fitted_as_on_0_3_0(policy, k, mode, controls):
    """Not changed by this repair (measured on 0.3.0 and on this branch, same content hash on
    one machine): with ``m`` filled rows or more, one value on all of them is a constant; several
    values give a number, a date or a timestamp a summary (location and scale) of the filled
    rows, a text only the pooled label ``__other__`` (no label reaches the minimum), a boolean
    its two levels. 0.3.1 ended here; 0.3.2 closes the rest under ``standard`` and ``strict``:
    the share of empty cells is a stored count (a multiple of ``m``) and the whole numbers
    ``x_i`` count their extremes by rank (a finite support, ``discrete_empirical``);
    ``research`` keeps 0.3.0's fit.

    Restated for the generated rows of one value (``mode="one"``) with the repair of the
    constant's empty cells: 0.3.1 wrote the constant into every generated row; the repaired
    engine writes it in the share of rows that held it and leaves the others empty, under
    every policy (both sides are at least ``m`` rows here; under ``research`` the share is
    the table's). One row fewer than ``m`` is still emptied exactly as on 0.3.1.

    Restated again by the decision for 0.3.2 (see
    ``test_at_the_minimum_one_value_is_a_constant_as_before``): under ``standard`` and
    ``strict`` the indicator of the empty cells is in the joint model and every generated
    cell holds the value or is empty (measured on this PC at ``eb81a7c5``: ``standard``
    k = 10 failed the share test, 0 filled cells of 20,000 in ``x_i`` and ``x_dt``).

    Restated a third time (the release review's terms of 2026-12-01): under ``standard`` and
    ``strict`` the weak assertion is kept only for the cells of ``NONE_GENERATED``
    (``standard`` k = 10: ``x_i`` and ``x_dt``); every other column of one value keeps the
    original expectation (one value, the stored share within 4.5 standard errors), and the
    original expectation for those two is the strict expected failure
    ``test_the_neighbour_of_one_value_is_generated_at_its_share``. ``research`` is as
    released (no indicator; the value in every generated row, 0.3.0's assertion): the
    indicator under ``research`` was reverted by the release review's standing order (with 1 or
    2 filled rows of 1,000 it generated no filled cell)."""
    if policy in MINIMUM and mode == "one":
        _one_row_fewer_is_emptied(policy, controls)
    fp = _fit(policy, table(k, mode))
    by_name = {c.name: c for c in fp.manifest.columns}
    g = Generator(fp).generate(GENERATED, seed=1)
    family = policy != "research"
    for c in LONE:
        want = (stored_count(N - k, N, resolve_policy(policy)) / N) if family else 1 - k / N
        assert by_name[c].null_fraction == pytest.approx(want), c
        filled = g[c].drop_nulls()
        if mode == "one":
            assert _role(by_name[c]) == "constant", c
            if not family:
                # research as released: no indicator, the value in every generated row
                assert "__empty__" + c not in fp.manifest.model.encodings, c
                assert filled.len() == GENERATED and filled.n_unique() == 1, c
                continue
            assert "__empty__" + c in fp.manifest.model.encodings, c
            if c in NONE_GENERATED.get((policy, k), ()):
                assert _value_or_empty(g[c], LONE[c]), c
            else:
                assert filled.n_unique() == 1 and _keeps_its_share(g[c], want), c
            continue
        assert _role(by_name[c]) == "feature", c
        assert c not in (fp.manifest.model.constants or {}), c
        assert 0 < filled.len() < GENERATED, c
        marginal = fp.manifest.model.marginals[c]
        if c == "x_i" and family:
            assert marginal.kind == "discrete_empirical", (c, marginal.kind)
        elif c in ("x_f", "x_i", "x_d", "x_dt"):
            assert marginal.kind == "summary", (c, marginal.kind)
        elif c == "x_t":
            assert filled.unique().to_list() == ["__other__"]
        else:
            assert sorted(filled.unique().to_list()) == [False, True]


@pytest.mark.xfail(strict=True, reason=NONE_GENERATED_REASON)
@pytest.mark.parametrize(("policy", "k", "column"), _gap_cases())
def test_the_neighbour_of_one_value_is_generated_at_its_share(policy, k, column):
    """The original expectation of ``test_the_neighbour_is_fitted_as_on_0_3_0`` (one value)
    for a cell of ``NONE_GENERATED``: one value, and the stored share of empty cells within 4.5
    standard errors. Expected to fail (the joint model generates none); strict, so that a
    repair shows as a pass that must be announced."""
    fp = _fit(policy, table(k, "one"))
    g = Generator(fp).generate(GENERATED, seed=1)
    want = stored_count(N - k, N, resolve_policy(policy)) / N
    filled = g[column].drop_nulls()
    assert filled.n_unique() == 1 and _keeps_its_share(g[column], want), (column, filled.len())


# --- the frame itself ------------------------------------------------------------------------
def test_only_columns_below_the_minimum_are_emptied():
    """Below the minimum the column is emptied (its type kept) and nothing else is touched; from
    the minimum on, for an entirely empty column and under ``research`` the frame is returned
    as it is (the same object: the fit is that of 0.3.0)."""
    from ectype.profiler import withhold_lone_values

    for policy, m in MINIMUM.items():
        spec = resolve_policy(policy)
        for k, mode in ((m - 1, "one"), (m - 1, "distinct"), (1, "one")):
            df = table(k, mode)
            out = withhold_lone_values(df, spec)
            assert out.schema == df.schema and out.columns == df.columns
            for c in LONE:
                assert out[c].null_count() == N, (policy, k, c)
            assert out.drop(list(LONE)).equals(df.drop(list(LONE)))
            assert df["x_t"].null_count() == N - k            # (the caller's frame is not changed)
        for k, mode in ((0, "one"), (m, "one"), (m, "distinct"), (m, "almost one"),
                        (2 * m - 2, "one")):
            df = table(k, mode)
            assert withhold_lone_values(df, spec) is df, (policy, k, mode)
    for k in (1, 2, 9, 19):
        df = table(k, "one")
        assert withhold_lone_values(df, resolve_policy("research")) is df


# --- the other ways into a fit ---------------------------------------------------------------
@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_fit_from_a_file_withholds_the_lone_values(policy, tmp_path):
    src = tmp_path / "lone.csv"
    table(1, "one").write_csv(src)
    fp = Profiler(policy, seed=0).fit(str(src))
    fp.save(tmp_path / "file.dfp")
    assert traces(tmp_path / "file.dfp", 1) == []
    g = Generator(fp).generate(GENERATED, seed=1)
    for c in LONE:
        assert c not in g.columns or g[c].null_count() == GENERATED, c


def test_a_fit_from_a_pandas_frame_withholds_the_lone_values(tmp_path):
    pytest.importorskip("pandas")
    fp = Profiler("standard", seed=0).fit(table(1, "one").to_pandas())
    fp.save(tmp_path / "pandas.dfp")
    assert traces(tmp_path / "pandas.dfp", 1) == []
    g = Generator(fp).generate(GENERATED, seed=1)
    for c in LONE:
        assert c not in g.columns or g[c].null_count() == GENERATED, c


def _panel(k: int) -> pl.DataFrame:
    """20 stores, 50 weeks each (1,000 rows), weekly sales, and the ``LONE`` columns filled in
    ``k`` rows."""
    r = np.random.default_rng(4)
    stores = np.repeat([f"S{i:02d}" for i in range(20)], 50)
    weeks = [date(2024, 1, 1) + timedelta(weeks=i) for i in range(50)] * 20
    base = np.repeat(r.normal(100, 20, 20), 50)
    df = pl.DataFrame({"store": stores, "week": weeks,
                       "sales": np.round(base + r.normal(0, 5, 1000), 2)})
    lone = table(k, "one").select(list(LONE))
    return pl.concat([df, lone], how="horizontal")


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_temporal_fit_withholds_the_lone_values(policy, tmp_path):
    temporal = {"time_col": "week", "entity_col": "store"}
    fp = Profiler(policy, seed=0, temporal=temporal).fit(_panel(1))
    control = Profiler(policy, seed=0, temporal=temporal).fit(_panel(0))
    assert fp.manifest.temporal is not None
    got = stored(fp, tmp_path / "panel.dfp")
    want = stored(control, tmp_path / "panel-control.dfp")
    differ = sorted(p for p in got.keys() | want.keys() if p not in CREATION
                    and got.get(p, object()) != want.get(p, object()))
    assert not differ, differ[:12]
    assert traces(tmp_path / "panel.dfp", 1) == []


# --- the warning: to whoever fits, never into the file ---------------------------------------
def _fit_warnings(policy: str, df: pl.DataFrame) -> list[str]:
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _fit(policy, df)
    return [str(w.message) for w in caught if issubclass(w.category, UserWarning)
            and "minimum of the" in str(w.message)]


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_fit_that_empties_columns_warns_once_with_names_and_the_minimum(policy):
    m = MINIMUM[policy]
    one = _fit_warnings(policy, table(1, "one"))
    many = _fit_warnings(policy, table(m - 1, "distinct"))
    assert len(one) == 1 and one == many          # (no count of filled cells, no value)
    text = one[0]
    for c in LONE:
        assert repr(c) in text, c
    assert f"fewer than {m} rows" in text and repr(policy) in text and "'research'" in text
    assert "generated empty" in text and "every column" not in text
    assert "only empty columns" not in text
    assert not any(mark in text for mark in TEXT_MARKS)
    assert _fit_warnings(policy, table(m, "one")) == []
    assert _fit_warnings(policy, table(0)) == []


def test_research_does_not_warn():
    assert _fit_warnings("research", table(1, "one")) == []


# --- a table with fewer rows than the minimum -------------------------------------------------
def small_table(n: int, gaps: tuple[str, ...] = (), empty: tuple[str, ...] = (),
                one: tuple[str, ...] = ()) -> pl.DataFrame:
    """``n`` rows of the six types, ``n`` different values in each column (the boolean
    alternates); the columns in ``gaps`` lack their first value, the columns in ``empty`` have
    none, the columns in ``one`` hold their first value on every row."""
    cols: dict[str, Any] = {}
    for c in LONE:
        vals = [lone_value(c, 0 if c in one else j) for j in range(n)]
        if c in gaps:
            vals[0] = None
        if c in empty:
            vals = [None] * n
        cols[c] = pl.Series(vals, dtype=DTYPES[c])
    return pl.DataFrame(cols)


def _small_sizes() -> list[Any]:
    return [pytest.param(policy, n, id=f"{policy}-n{n}")
            for policy, m in MINIMUM.items() for n in sorted({2, 5, m - 1})]


def _same_file(a: Any, b: Any, tmp_path: Path) -> list[str]:
    got = stored(a, tmp_path / "a.dfp")
    want = stored(b, tmp_path / "b.dfp")
    return sorted(p for p in got.keys() | want.keys() if p not in CREATION
                  and got.get(p, object()) != want.get(p, object()))


def _small_sizes_and_research() -> list[Any]:
    return _small_sizes() + [pytest.param("research", n, id=f"research-n{n}") for n in (2, 5, 9)]


@pytest.mark.parametrize(("policy", "n"), _small_sizes_and_research())
def test_a_small_table_keeps_its_full_columns_of_varied_values(policy, n):
    """Under ``research`` full columns of varied values in a table of fewer than ``m`` rows are
    fitted as on 0.3.0 (the frame is left as it is, and nothing warns). Under ``standard`` and
    ``strict`` (ADR-0031, "Small tables") every column is emptied, with one warning naming
    every column and ``research``."""
    # restated by the release review's decision B (commit 13777de): the released assertion is research's
    from ectype.profiler import withhold_lone_values

    df = small_table(n)
    if policy == "research":
        assert withhold_lone_values(df, resolve_policy(policy)) is df
        assert _fit_warnings(policy, df) == []
        return
    out = withhold_lone_values(df, resolve_policy(policy))
    assert out.schema == df.schema and all(out[c].null_count() == n for c in LONE)
    texts = _fit_warnings(policy, df)
    assert len(texts) == 1 and texts[0].startswith("every column of the table"), texts
    assert "'research'" in texts[0]


@pytest.mark.parametrize(("policy", "n"), _small_sizes_and_research())
def test_a_small_table_empties_its_gapped_and_one_valued_columns(policy, n, tmp_path):
    """Under ``standard`` and ``strict`` a table of fewer than ``m`` rows with a gap in two
    columns and one value in two others is fitted as the same table with every column empty
    (ADR-0031, "Small tables"), with the one "every column" warning, the same text whatever the
    table's size. Under ``research`` the frame is left as it is, and nothing warns (0.3.0)."""
    # restated by the release review's decision B (commit 13777de): the released assertion is research's
    from ectype.profiler import withhold_lone_values

    df = small_table(n, gaps=("x_f", "x_t"), one=("x_i", "x_d"))
    texts = _fit_warnings(policy, df)
    if policy == "research":
        assert withhold_lone_values(df, resolve_policy(policy)) is df and texts == []
        return
    assert len(texts) == 1 and texts[0].startswith("every column of the table"), texts
    assert texts == _fit_warnings(policy, small_table(2 if n > 2 else 5, gaps=("x_f", "x_t"),
                                                      one=("x_i", "x_d")))
    fp = _fit(policy, df)
    control = _fit(policy, small_table(n, empty=tuple(LONE)))
    assert not (differ := _same_file(fp, control, tmp_path)), differ[:12]
    # (an empty column is a constant with no value, as in 0.3.0)
    assert all(v is None for v in (fp.manifest.model.constants or {}).values())
    g = Generator(fp).generate(2000, seed=1)
    for c in ("x_f", "x_i", "x_t", "x_d"):
        assert g[c].null_count() == g.height, c


@pytest.mark.parametrize(("policy", "n"), _small_sizes())
def test_a_small_table_with_a_gap_in_every_column_is_fitted_as_empty(policy, n, tmp_path):
    df = small_table(n, gaps=tuple(LONE))
    texts = _fit_warnings(policy, df)
    assert len(texts) == 1 and texts[0].startswith("every column of the table"), texts
    assert "the generated table has only empty columns" in texts[0]
    assert texts == _fit_warnings(policy, small_table(2 if n > 2 else 5, gaps=tuple(LONE)))
    fp = _fit(policy, df)
    control = _fit(policy, small_table(n, empty=tuple(LONE)))
    assert not (differ := _same_file(fp, control, tmp_path)), differ[:12]
    assert traces(tmp_path / "a.dfp", n) == []
    g = Generator(fp).generate(2000, seed=1)
    for c in LONE:
        assert c not in g.columns or g[c].null_count() == g.height, c


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_table_of_exactly_the_minimum_keeps_its_one_value_as_a_constant(policy):
    m = MINIMUM[policy]
    df = small_table(m, one=tuple(LONE))
    assert _fit_warnings(policy, df) == []
    fp = _fit(policy, df)
    assert {c.name: _role(c) for c in fp.manifest.columns} == {c: "constant" for c in LONE}


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_table_of_exactly_the_minimum_keeps_its_full_columns(policy, tmp_path):
    """The switch at the size of the table: ``m`` rows, every column full, is fitted as on
    0.3.0 (the frame is left as it is); with a gap in two columns those two (``m - 1`` values)
    are emptied and the rest is the fit of the table with those two columns empty."""
    from ectype.profiler import withhold_lone_values

    m = MINIMUM[policy]
    full = small_table(m)
    assert withhold_lone_values(full, resolve_policy(policy)) is full
    assert _fit_warnings(policy, full) == []
    gapped = small_table(m, gaps=("x_f", "x_t"))
    texts = _fit_warnings(policy, gapped)
    assert len(texts) == 1 and texts[0].startswith("column(s) 'x_f', 'x_t' hold"), texts
    got = stored(_fit(policy, gapped), tmp_path / "gapped.dfp")
    want = stored(_fit(policy, small_table(m, empty=("x_f", "x_t"))), tmp_path / "control.dfp")
    differ = sorted(p for p in got.keys() | want.keys() if p not in CREATION
                    and got.get(p, object()) != want.get(p, object()))
    assert not differ, differ[:12]


def test_research_leaves_a_small_table_as_it_is():
    from ectype.profiler import withhold_lone_values

    for n in (2, 5, 9):
        for gaps in ((), ("x_f", "x_t")):
            df = small_table(n, gaps)
            assert withhold_lone_values(df, resolve_policy("research")) is df


# --- cells written but not values: placeholders the engine reads as missing ------------------
#: the engine's own list of texts that are no value in a column of numbers written as text
#: (``profiling.structural.NUMERIC_NA_TOKENS``: "", "na", "n/a", "nan", "null", "none", "-";
#: matched after stripping blanks, in any case)
def _placeholders(kind: str, n: int) -> list[str]:
    """``n`` placeholder cells. A text column is read as numbers only when it has more distinct
    texts than a category column may (``structural._string``: more than 5% of its filled
    rows), so the spellings vary: ``"blanks"`` are runs of 1 to 60 spaces, ``"tokens"`` the
    engine's tokens in several cases with 0 to 9 leading spaces; ``"one token"`` is ``"N/A"``
    on every row (a category column, the common case)."""
    from ectype.profiling.structural import NUMERIC_NA_TOKENS

    if kind == "blanks":
        spellings = [" " * i for i in range(1, 61)]
    elif kind == "tokens":
        base = sorted(NUMERIC_NA_TOKENS - {""})
        spellings = [" " * pad + case(t) for t in base for case in (str.lower, str.upper)
                     for pad in range(10)]
        spellings = sorted(set(spellings))
    else:
        spellings = ["N/A"]
    return [spellings[i % len(spellings)] for i in range(n)]


def placeholder_table(kind: str, k: int, mode: str = "one") -> pl.DataFrame:
    """1,000 rows: the ordinary columns and ``num_text``, a column of numbers written as text
    in ``k`` rows and placeholders in the others."""
    df = table(0).drop(list(LONE))
    vals = _placeholders(kind, N)
    for j in range(k):
        vals[j * 37] = repr(LONE["x_f"] + (1.5 * j if mode == "distinct" else 0.0))
    return df.with_columns(pl.Series("num_text", vals, dtype=pl.String))


def _placeholder_cases() -> list[Any]:
    out = []
    for policy, m in MINIMUM.items():
        for kind in ("blanks", "tokens", "one token"):
            for k, mode in ((1, "one"), (m - 1, "one"), (m - 1, "distinct")):
                out.append(pytest.param(policy, kind, k, mode,
                                        id=f"{policy}-{kind.replace(' ', '-')}-k{k}-{mode}"))
    return out


@pytest.mark.parametrize(("policy", "kind", "k", "mode"), _placeholder_cases())
def test_numbers_beside_placeholders_are_not_stored_or_generated(policy, kind, k, mode, tmp_path):
    fp = _fit(policy, placeholder_table(kind, k, mode))
    fp.save(tmp_path / "placeholders.dfp")
    assert traces(tmp_path / "placeholders.dfp", k) == []
    g = Generator(fp).generate(GENERATED, seed=1)
    if "num_text" in g.columns:
        text = g["num_text"].cast(pl.String)
        assert not text.str.contains("7345").any()


def test_a_placeholder_the_engine_keeps_is_a_category_with_the_rare_label_pooled(tmp_path):
    """The other direction: "unknown" is no missing-value token, so 999 of it and one number
    are an ordinary category column; the number is a label below the support minimum, pooled
    (the existing rule for labels), and nothing of it is stored. 0.3.1 ended here; 0.3.2
    closes it: one value beside fewer than ``m`` rows of others is the column's constant
    (``unknown``), with no pooled label."""
    df = table(0).drop(list(LONE)).with_columns(
        pl.Series("num_text", ["unknown"] * (N - 1) + [repr(LONE["x_f"])], dtype=pl.String))
    fp = _fit("standard", df)
    col = next(c for c in fp.manifest.columns if c.name == "num_text")
    assert (str(col.logical_type.value), _role(col)) == ("categorical", "constant")
    assert fp.manifest.model.constants["num_text"] == "unknown"
    fp.save(tmp_path / "unknown.dfp")
    assert traces(tmp_path / "unknown.dfp", 1) == []
    g = Generator(fp).generate(GENERATED, seed=1)
    assert set(g["num_text"].drop_nulls().unique().to_list()) == {"unknown"}


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_numbers_beside_placeholders_are_named_in_the_one_warning(policy):
    m = MINIMUM[policy]
    df = placeholder_table("tokens", 1).with_columns(table(1, "one")["x_f"])
    texts = _fit_warnings(policy, df)
    assert len(texts) == 1 and texts[0].startswith("column(s) 'x_f', 'num_text' hold"), texts
    assert texts == _fit_warnings(policy, placeholder_table("tokens", m - 1, "distinct")
                                  .with_columns(table(m - 1, "distinct")["x_f"]))


def test_emptying_a_column_changes_no_other_column_s_type():
    """The second profiling of the types sees every such column emptied at once; each column's
    type is read from its own cells (and the same rows of the sample), so no other column can
    newly be read as numbers written as text, or change at all."""
    from ectype.profiling.structural import profile_structure

    for kind in ("blanks", "tokens"):
        df = placeholder_table(kind, 1).with_columns(
            pl.Series("other_text", _placeholders(kind, N)[::-1], dtype=pl.String))
        before = {c.name: c for c in profile_structure(df, policy="standard")}
        after = {c.name: c for c in profile_structure(
            df.with_columns(df["num_text"].clear(N)), policy="standard")}
        assert before["num_text"].pattern is not None and after["num_text"].pattern is None
        assert {k: v for k, v in before.items() if k != "num_text"} == \
            {k: v for k, v in after.items() if k != "num_text"}


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_text_column_of_few_numbers_and_placeholders_is_fitted_as_an_empty_column(policy,
                                                                                  tmp_path):
    """The repaired plant is the table with the column entirely empty, for any k below the
    minimum. It is not the table whose column holds placeholders only (a text column excluded
    as free text in 0.3.0 and here): what differs says that the column was emptied, the same
    paths for 1 and for m - 1 numbers (no count), and none of them holds a number."""
    m = MINIMUM[policy]
    blank = placeholder_table("blanks", 0)
    empty = _fit(policy, blank.with_columns(blank["num_text"].clear(N)))
    other = stored(_fit(policy, placeholder_table("blanks", 0)), tmp_path / "other.dfp")
    families: list[set[str]] = []
    for k in (1, m - 1):
        plant = _fit(policy, placeholder_table("blanks", k, "distinct"))
        assert not (d := _same_file(plant, empty, tmp_path)), d[:12]
        got = stored(plant, tmp_path / "plant.dfp")
        assert traces(tmp_path / "plant.dfp", k) == []
        differ = {p for p in got.keys() | other.keys() if p not in CREATION
                  and got.get(p, object()) != other.get(p, object())}
        families.append({re.sub(r"\[\d+\]", "[]", p) for p in differ})
    assert families[0] == families[1]
    allowed = ("manifest.json.columns[].", "manifest.json.model.constants",
               "manifest.json.model.column_order", "diagnostics/excluded_columns.json",
               "manifest.json.constraints.suggested[].", "quality_local.")
    assert all(p.startswith(allowed) for p in families[0]), sorted(
        p for p in families[0] if not p.startswith(allowed))
    columns = {p.split("].", 1)[1] for p in families[0] if p.startswith(allowed[0])}
    assert columns == {"logical_type", "role", "n_unique", "null_fraction", "nullable",
                       "notes[]"}, columns


# --- the fit sample: a column with at least m filled cells, fewer of them in the sample -------
def _sampled_layout(policy: str, k: int, held: int, limit: int, mode: str = "distinct",
                    base: pl.DataFrame | None = None) -> tuple[pl.DataFrame, list[Any]]:
    """A 1,000-row table whose ``x_f`` and ``x_d`` hold ``k`` values (different ones, or one
    value), laid out so that the fit sample of ``limit`` rows (``budget.sample_rows``, as
    ``Profiler.fit`` draws it: the rows with the smallest seeded hash keys) holds ``held`` of
    them; and the ``x_f`` values it holds. Each row's key depends on its own values only (the
    rows are all different), so the key a row would have with each value is computed first,
    the rows are chosen by it, and the layout is checked with ``sample_rows`` itself."""
    from ectype.budget import sample_rows
    from ectype.rng import stream

    s1, s2 = (int(x) for x in stream(0, "budget", "rows").integers(0, 2**62, size=2))
    if base is None:
        base = table(0).drop([c for c in LONE if c not in ("x_f", "x_d")])

    def keys(frame: pl.DataFrame) -> np.ndarray:
        h = frame.hash_rows(seed=s1)
        return pl.DataFrame({"h": h, "j": pl.Series([0] * frame.height, dtype=pl.UInt64)}
                            ).hash_rows(seed=s2).to_numpy()

    def filled(rows: dict[int, int]) -> pl.DataFrame:
        cols = []
        for c in ("x_f", "x_d"):
            vals: list[Any] = [None] * N
            for row, j in rows.items():
                vals[row] = lone_value(c, j if mode == "distinct" else 0)
            cols.append(pl.Series(c, vals, dtype=DTYPES[c]))
        return base.with_columns(cols)

    empty_keys = keys(filled({}))
    threshold = np.sort(empty_keys)[limit - 1]
    rng = np.random.default_rng(11)
    for _ in range(50):
        rows: dict[int, int] = {}
        for j in range(k):
            with_j = keys(base.with_columns(
                pl.Series(c, [lone_value(c, j if mode == "distinct" else 0)] * N,
                          dtype=DTYPES[c]) for c in ("x_f", "x_d")))
            inside = j < held
            pool = [i for i in rng.permutation(N) if i not in rows
                    and (with_j[i] < threshold) == inside and (empty_keys[i] < threshold) == inside]
            rows[int(pool[0])] = j
        df = filled(rows)
        got = sample_rows(df, limit, 0)["x_f"].drop_nulls().to_list()
        if len(got) == held:
            return df, got
    raise AssertionError("no layout found")


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_marginal_is_not_fitted_from_fewer_than_m_sampled_cells(policy):
    """``m`` filled cells in the table (the column passes the rule), one of them in a fit
    sample of 100 rows: the number and the date must not be stored as a summary of that one
    cell (on 0.3.0 they are: location the cell's value, rounded to the policy's digits, the
    date as it is; scale next to nothing)."""
    m = MINIMUM[policy]
    df, held = _sampled_layout(policy, m, 1, 100)
    fp = Profiler(policy, seed=0, row_limit=100).fit(df)
    marginals = fp.manifest.model.marginals
    one_date = df.filter(pl.col("x_f") == held[0])["x_d"][0]
    days = (one_date - date(1970, 1, 1)).days
    for c, v in (("x_f", held[0]), ("x_d", days)):
        spec = marginals.get(c)
        if spec is None or spec.kind != "summary":
            continue
        loc, scale = float(spec.params["loc"]), float(spec.params["scale"])
        one_cell = scale <= 1e-9 * max(1.0, abs(loc)) and abs(loc - v) <= 1e-3 * abs(v)
        assert not one_cell, (c, spec.params, v)


# --- linked tables: each table is fitted through Profiler.fit, the links read the frames -----
def _deep_traces(path: Path, k: int, tmp: Path) -> list[str]:
    """``traces`` of a container and of every container stored inside it."""
    found = traces(path, k)
    with zipfile.ZipFile(path) as zf:
        for i, member in enumerate(sorted(zf.namelist())):
            data = zf.read(member)
            if zipfile.is_zipfile(io.BytesIO(data)):
                inner = tmp / f"inner-{i}.zip"
                inner.write_bytes(data)
                found += [f"{member}/{t}" for t in _deep_traces(inner, k, tmp)]
    return found


def _linked(k: int) -> dict[str, pl.DataFrame]:
    r = np.random.default_rng(6)
    customers = pl.DataFrame({
        "customer_id": np.arange(1, 201),
        "region": r.choice(["north", "south", "east"], 200),
        "age": np.round(r.normal(45, 12, 200)),
    })
    orders = table(k, "one", columns=("x_f", "x_t", "x_d")).drop(["count", "day"]).with_columns(
        pl.Series("order_id", np.arange(1, N + 1)),
        pl.Series("customer_id", r.integers(1, 201, N)),
        pl.Series("amount", np.round(r.lognormal(3, 0.6, N), 2)))
    return {"customers": customers, "orders": orders}


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_linked_tables_keep_no_value_of_a_nearly_empty_column(policy, tmp_path):
    from ectype.relational import RelationalGenerator, RelationalProfiler, RelationalSchema
    from ectype.relational.schema import Relationship

    schema = RelationalSchema(
        tables={"customers": "customer_id", "orders": "order_id"},
        relationships=[Relationship(parent="customers", parent_key="customer_id",
                                    child="orders", child_fk="customer_id")])
    for k in (1, MINIMUM[policy] - 1):
        rfp = RelationalProfiler(schema, policy=policy, seed=0).fit(_linked(k))
        path = rfp.save(tmp_path / f"linked-{k}.dfpr")
        assert _deep_traces(Path(path), k, tmp_path) == []
        out = RelationalGenerator(rfp).generate(n_root=200, seed=1)
        for c in ("x_f", "x_t", "x_d"):
            assert c not in out["orders"].columns or out["orders"][c].null_count() == \
                out["orders"].height, (k, c)
        for name, frame in out.items():
            assert _output_hits(frame, k) == [], (k, name)


def _output_hits(frame: pl.DataFrame, k: int) -> list[str]:
    """Columns of a generated frame that carry a value of the ``LONE`` columns: a text with a
    mark, a number in the bands of ``traces``, a date or timestamp in those days."""
    hits = []
    for c, dt in frame.schema.items():
        s = frame[c].drop_nulls()
        if dt == pl.String:
            if any(s.str.contains(mark, literal=True).any() for mark in TEXT_MARKS):
                hits.append(c)
        elif dt.is_numeric():
            v = s.cast(pl.Float64).to_numpy()
            for col in ("x_f", "x_i"):
                lo, hi = _numbers(col, k)
                if np.any((v >= lo * (1 - 1e-3)) & (v <= hi * (1 + 1e-3))):
                    hits.append(c)
        elif dt in (pl.Date, pl.Datetime) or isinstance(dt, pl.Datetime):
            d = s.cast(pl.Date)
            if (d.dt.year() == 1961).any():
                hits.append(c)
    return hits


def _sample_warnings(policy: str, df: pl.DataFrame, limit: int | None) -> list[str]:
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fp = Profiler(policy, seed=0, row_limit=limit).fit(df)
    return fp, [str(w.message) for w in caught if "minimum of the" in str(w.message)]


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_too_few_sampled_cells_empty_the_column_and_say_why(policy):
    """0 (on 0.3.0 the fit failed), 1 and m - 1 filled cells among the sampled rows: the
    column is generated empty, and the one warning says it is the row limit, with the same
    text for 0 and for m - 1."""
    m = MINIMUM[policy]
    texts = []
    for held in (0, 1, m - 1):
        df, _ = _sampled_layout(policy, 2 * m, held, 300)
        fp, said = _sample_warnings(policy, df, 300)
        texts += said
        g = Generator(fp).generate(2000, seed=1)
        for c in ("x_f", "x_d"):
            assert _role(next(x for x in fp.manifest.columns if x.name == c)) == "constant"
            assert fp.manifest.model.constants[c] is None
            assert g[c].null_count() == g.height, (held, c)
    assert len(texts) == 3 and len(set(texts)) == 1, texts
    assert "of the 300 rows the fit reads (the row limit)" in texts[0]
    assert "a larger row_limit, or effort='best'" in texts[0]
    assert texts[0].startswith("column(s) 'x_f', 'x_d' hold")


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_constant_is_not_asked_about_the_sample(policy):
    """One value on m or more rows of the table is a constant learned from every row: kept,
    whatever the sample holds of it (0, 1, m - 1)."""
    from ectype.budget import sample_rows

    m = MINIMUM[policy]
    for held in (0, 1, m - 1):
        df, _ = _sampled_layout(policy, 2 * m, held, 300, mode="one")
        assert sample_rows(df, 300, 0)["x_f"].drop_nulls().len() == held
        fp, said = _sample_warnings(policy, df, 300)
        assert said == []
        assert fp.manifest.model.constants["x_f"] == LONE["x_f"]


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_enough_sampled_cells_and_no_row_limit_leave_the_fit_as_it_was(policy, monkeypatch):
    """m or more of the column's cells among the sampled rows: nothing is emptied. Without a
    row limit (or a table below it) the sample pass does not run: one profiling of the types."""
    import ectype.profiling.structural as structural
    from ectype.profiler import lone_columns

    m = MINIMUM[policy]
    df, _ = _sampled_layout(policy, 2 * m, m, 300)
    fp, said = _sample_warnings(policy, df, 300)
    assert said == [] and _role(next(x for x in fp.manifest.columns if x.name == "x_f")) ==         "feature"
    calls = []
    real = structural.profile_structure
    monkeypatch.setattr(structural, "profile_structure",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    _fit(policy, df)
    assert len(calls) == 1
    assert lone_columns(df, resolve_policy("research"), [], sample=df) == []



# --- what is computed before the sample sees the emptied column -------------------------------
@pytest.mark.parametrize("policy", list(MINIMUM))
def test_suggestions_made_before_the_sample_do_not_describe_an_emptied_column(policy, tmp_path):
    """The series and panels are looked for on every row, before the sample is drawn. A
    column the sample pass empties is described there as in the same table with the column
    empty from the start: the stored suggestion (with its per-column test statistics) is that
    of the emptied table."""
    m = MINIMUM[policy]
    panel = _panel(0).drop(list(LONE))
    df, _ = _sampled_layout(policy, 2 * m, 1, 300, base=panel)
    fp = Profiler(policy, seed=0, row_limit=300).fit(df)
    assert _role(next(c for c in fp.manifest.columns if c.name == "x_f")) == "constant"
    control = Profiler(policy, seed=0, row_limit=300).fit(
        df.with_columns(df["x_f"].clear(N), df["x_d"].clear(N)))
    got = fp.manifest.diagnostics.get("temporal")
    assert got == control.manifest.diagnostics.get("temporal")
    assert "x_f" not in json.dumps(got)
    # the whole file: the layout keeps every row on its side of the sample in both tables,
    # so the same rows are read; every stored path must be that of the control
    from ectype.budget import sample_rows
    assert sample_rows(df, 300, 0).drop(["x_f", "x_d"]).sort("week", "store").equals(
        sample_rows(df.with_columns(df["x_f"].clear(N), df["x_d"].clear(N)), 300, 0)
        .drop(["x_f", "x_d"]).sort("week", "store"))
    assert not (differ := _same_file(fp, control, tmp_path)), differ[:20]


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_declared_pair_with_an_emptied_half_fails_alike_at_the_door_and_the_sample(policy):
    """A declared latitude/longitude pair one of whose halves is emptied cannot be modelled:
    the same ProfilingError whether the door or the sample pass empties it."""
    from ectype.errors import ProfilingError

    m = MINIMUM[policy]
    r = np.random.default_rng(8)
    base = table(0).drop(list(LONE)).with_columns(
        pl.Series("lon", r.uniform(-10, 10, N)))
    door = base.with_columns(pl.Series("lat", [45.0 + 0.1 * j if j < m - 1 else None
                                               for j in range(N)]))
    with pytest.raises(ProfilingError) as at_door:
        Profiler(policy, seed=0, coordinates=[("lat", "lon")]).fit(door)
    df, _ = _sampled_layout(policy, 2 * m, 1, 300, base=base)
    df = df.rename({"x_f": "lat"}).drop("x_d").with_columns(
        (pl.col("lat") - 734500.0).alias("lat"))
    with pytest.raises(ProfilingError) as at_sample:
        Profiler(policy, seed=0, row_limit=300, coordinates=[("lat", "lon")]).fit(df)
    assert "'lat' has the role constant" in str(at_door.value)
    assert str(at_door.value) == str(at_sample.value)


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_derived_column_of_an_emptied_column_is_generated_empty(policy, tmp_path):
    m = MINIMUM[policy]
    df, _ = _sampled_layout(policy, 2 * m, 1, 300)
    df = df.with_columns((pl.col("x_f") * 2).alias("twice"))
    fp = Profiler(policy, seed=0, row_limit=300, derived={"twice": "x_f * 2"}).fit(df)
    fp.save(tmp_path / "derived.dfp")
    assert traces(tmp_path / "derived.dfp", 2 * m) == []
    g = Generator(fp).generate(2000, seed=1)
    assert g["x_f"].null_count() == g.height and g["twice"].null_count() == g.height


# --- a detected coordinate pair with a nearly empty half --------------------------------------
def pair_table(k: int, mode: str = "one", n: int = N) -> pl.DataFrame:
    """A latitude/longitude pair the engine detects by itself (nothing declared), ``noise`` and
    ``grp``; ``latitude`` filled in ``k`` rows only (one value, or ``k`` different values),
    ``longitude`` full; ``k = 0`` is the control, the same table with ``latitude`` empty.
    ``k = n`` is the full pair."""
    r = np.random.default_rng(11)
    lat = np.round(40 + r.normal(0, 0.5, n), 4)
    lon = np.round(-75 + r.normal(0, 0.5, n), 4)
    keep = [None] * n
    for j in range(k):
        pos = (j * 37) % n if k < n else j
        keep[pos] = float(lat[pos] if mode == "distinct" else lat[0])
    return pl.DataFrame({"latitude": pl.Series(keep, dtype=pl.Float64),
                         "longitude": lon, "noise": np.round(r.normal(0, 1, n), 3),
                         "grp": r.choice(["a", "b", "c"], n)})


def _pair_cases() -> list[Any]:
    return [pytest.param(policy, k, mode, id=f"{policy}-k{k}-{mode}")
            for policy, m in MINIMUM.items() for k in (1, m - 1)
            for mode in (("one",) if k == 1 else ("one", "distinct"))]


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_the_full_pair_of_the_pair_tests_is_detected(policy):
    fp = _fit(policy, pair_table(N, "distinct"))
    applied = fp.manifest.diagnostics["coordinates"]["applied"]
    assert [a["columns"] for a in applied] == [["latitude", "longitude"]]


@pytest.mark.parametrize(("policy", "k", "mode"), _pair_cases())
def test_a_detected_pair_with_a_nearly_empty_half_is_the_pair_with_that_half_empty(
        policy, k, mode, tmp_path):
    """The few latitudes of a pair the engine would detect are withheld like any other lone
    values: the whole stored file is that of the same table with ``latitude`` empty, and no
    generated row carries a latitude."""
    fp = _fit(policy, pair_table(k, mode))
    control = _fit(policy, pair_table(0))
    assert not (differ := _same_file(fp, control, tmp_path)), differ[:12]
    g = Generator(fp).generate(GENERATED, seed=1)
    assert g["latitude"].null_count() == GENERATED
    assert g.equals(Generator(control).generate(GENERATED, seed=1))


# --- numbers beside one missing-value text, in a column read as categories --------------------
def token_table(token: str, k: int, mode: str = "one", percent: bool = False,
                n: int = N) -> pl.DataFrame:
    """``n`` rows: the ordinary columns and ``num_text``, ``token`` (one of the engine's
    missing-value texts) on every row but ``k``, which hold numbers written as text (one
    number, or ``k`` different ones; with a ``%`` sign). Fewer than 50 distinct texts: the
    column is read as categories (``structural._string``), the common case of one
    placeholder. ``k = 0`` is the column of the placeholder only."""
    df = table(0, n=n).drop(list(LONE))
    vals = [token] * n
    for j in range(k):
        x = LONE["x_f"] + (1.5 * j if mode == "distinct" else 0.0)
        vals[(j * 37) % n] = f"{x}%" if percent else repr(x)
    return df.with_columns(pl.Series("num_text", vals, dtype=pl.String))


def _token_cases() -> list[Any]:
    out = []
    for policy, m in MINIMUM.items():
        for token in ("-", "", "N/A", "null"):
            for k, mode in ((1, "one"), (m - 1, "one"), (m - 1, "distinct")):
                out.append(pytest.param(policy, token, k, mode, False,
                                        id=f"{policy}-{token or 'empty'}-k{k}-{mode}"))
        out.append(pytest.param(policy, "-", m - 1, "distinct", True,
                                id=f"{policy}-percent-k{m - 1}-distinct"))
    return out


@pytest.mark.parametrize(("policy", "token", "k", "mode", "percent"), _token_cases())
def test_numbers_beside_one_placeholder_are_the_column_of_the_placeholder_only(
        policy, token, k, mode, percent, tmp_path):
    """A column of numbers written as text, with one missing-value text filling the other
    rows: fewer than ``m``
    numbers beside one missing-value text were labels below the support minimum, pooled, but
    the file kept how many distinct ones there were (``n_unique``, the pooling note, the
    pooled count) and generated ``__other__``. Now the whole stored file is that of the
    column holding the placeholder only, and so are the generated rows."""
    fp = _fit(policy, token_table(token, k, mode, percent))
    control = _fit(policy, token_table(token, 0))
    assert not (differ := _same_file(fp, control, tmp_path)), differ[:12]
    assert traces(tmp_path / "a.dfp", k) == []
    g = Generator(fp).generate(GENERATED, seed=1)
    assert g.equals(Generator(control).generate(GENERATED, seed=1))
    assert set(g["num_text"].drop_nulls().unique().to_list()) <= {token}


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_numbers_beside_one_placeholder_are_kept_as_before_from_the_minimum_on(policy):
    """``m`` numbers (or a label that is not a number among them, or ``research``): the column
    is fitted as on 0.3.0, a column of categories whose labels below the support minimum are
    pooled; nothing is replaced by the placeholder. A table of fewer than ``m`` rows: under
    ``research`` as on 0.3.0; under ``standard`` and ``strict`` every column of it is emptied
    (ADR-0031, "Small tables"), so the column is a constant of no value."""
    # restated by the release review's decision B (commit 13777de): the small table's released
    # assertion is research's
    m = MINIMUM[policy]
    with_label = token_table("-", m - 1, "distinct")
    with_label = with_label.with_columns(
        pl.when(pl.int_range(pl.len()) == 1).then(pl.lit("abc"))
        .otherwise(pl.col("num_text")).alias("num_text"))
    small = token_table("-", 3, "distinct", n=m - 1)
    cases = [(policy, token_table("-", m, "distinct")),
             (policy, with_label),
             ("research", small),
             ("research", token_table("-", m - 1, "distinct"))]
    for pol, df in cases:
        fp = _fit(pol, df)
        col = next(c for c in fp.manifest.columns if c.name == "num_text")
        assert (str(col.logical_type.value), _role(col)) == ("categorical", "feature"), pol
        assert col.n_unique > 1, pol
    fp = _fit(policy, small)
    col = next(c for c in fp.manifest.columns if c.name == "num_text")
    assert _role(col) == "constant" and (fp.manifest.model.constants or {}).get("num_text") is None


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_numbers_beside_one_placeholder_are_named_in_a_warning(policy):
    m = MINIMUM[policy]
    texts = _fit_warnings(policy, token_table("-", 1))
    assert len(texts) == 1 and texts[0].startswith(
        f"column(s) 'num_text' hold numbers in fewer than {m} rows beside one missing-value "
        "text"), texts
    assert texts == _fit_warnings(policy, token_table("-", m - 1, "distinct"))
    assert _fit_warnings("research", token_table("-", 1)) == []


@pytest.mark.parametrize(("policy", "n"), _small_sizes())
def test_a_small_table_empties_a_column_of_one_or_a_few_filled_rows(policy, n, tmp_path):
    """A table of ``n < m`` rows whose six columns hold a value in one row, or in all rows but
    one (k = 1 and k = n - 1, different values): every column is fitted as empty, the whole
    file is that of the same table with the columns empty, and nothing is generated."""
    for k in sorted({1, n - 1}):
        df = small_table(n).with_columns(
            pl.when(pl.int_range(pl.len()) < k).then(pl.col(c)).otherwise(None).alias(c)
            for c in LONE)
        fp = _fit(policy, df)
        control = _fit(policy, small_table(n, empty=tuple(LONE)))
        assert not (differ := _same_file(fp, control, tmp_path)), (k, differ[:12])
        assert traces(tmp_path / "a.dfp", n) == []
        g = Generator(fp).generate(2000, seed=1)
        for c in LONE:
            assert c not in g.columns or g[c].null_count() == g.height, (k, c)


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_numbers_beside_two_placeholders_are_where_the_fix_ends(policy, tmp_path):
    """What remains (stated in the changelog's "Where the fix ends"): fewer than ``m`` numbers
    beside two spellings of placeholders, fewer than 50 distinct texts in all, are read as
    categories as on 0.3.0. No number is stored or generated, but the file shows that such
    cells exist and how many distinct values they hold: ``n_unique`` is that number plus the
    two placeholders, the pooled count is that number, and generated rows hold ``__other__``.
    0.3.1 ended here; 0.3.2 closes it under ``standard`` and ``strict``: the labels of fewer
    than ``m`` rows are none, so ``n_unique`` is the two placeholders, no pooled count and no
    ``__other__`` (the old assertion is kept as the ``research`` case's, where nothing is
    pooled: ``n_unique`` is the k numbers plus the two placeholders)."""
    m = MINIMUM[policy]
    for k in (1, m - 1):
        df = token_table("-", k, "distinct")
        df = df.with_columns(pl.when((pl.int_range(pl.len()) % 2 == 1) & (pl.col("num_text") == "-"))
                             .then(pl.lit("n/a")).otherwise(pl.col("num_text")).alias("num_text"))
        fp = _fit(policy, df)
        col = next(c for c in fp.manifest.columns if c.name == "num_text")
        assert (str(col.logical_type.value), _role(col)) == ("categorical", "feature")
        rf = _fit("research", df)
        assert next(c for c in rf.manifest.columns if c.name == "num_text").n_unique == k + 2
        assert col.n_unique == 2
        assert "num_text" not in (fp.manifest.disclosure_diagnostics.pooled_categories or {})
        fp.save(tmp_path / "two.dfp")
        assert traces(tmp_path / "two.dfp", k) == []
        g = Generator(fp).generate(GENERATED, seed=1)
        labels = set(g["num_text"].drop_nulls().unique().to_list())
        assert labels == {"-", "n/a"}


# --- a declaration about a nearly empty column (the survey of 2026-11-30) ----------------------
def declared_table(k: int | None, kind: str = "float") -> pl.DataFrame:
    """A panel of 20 stores and 50 weeks with ``sales``, ``noise``, ``count``, ``grp``, ``lon``
    and the column ``v``: float codes (60 whole numbers), text codes or dates, none of them
    elsewhere in the table. ``v`` is filled in ``k`` rows, each with its value of the full
    column; ``k = 0`` is the control, the same table with ``v`` empty; ``k = None`` the full
    table."""
    r = np.random.default_rng(4)
    level = np.repeat(r.normal(100, 20, 20), 50)
    df = pl.DataFrame({
        "store": np.repeat([f"S{i:02d}" for i in range(20)], 50),
        "week": [date(2024, 1, 1) + timedelta(weeks=i) for i in range(50)] * 20,
        "sales": np.round(level + r.normal(0, 5, N), 2),
        "noise": np.round(r.normal(0, 1, N), 3),
        "count": r.integers(0, 50, N),
        "grp": r.choice(["a", "b", "c"], N),
        "lon": np.round(r.uniform(-10, 10, N), 4),
    })
    r = np.random.default_rng(9)
    if kind == "float":
        full = pl.Series("v", r.integers(7100, 7160, N).astype(float), dtype=pl.Float64)
    elif kind == "text":
        full = pl.Series("v", [f"QZ-{x:03d}" for x in r.integers(100, 160, N)])
    else:
        full = pl.Series("v", [date(1961, 1, 1) + timedelta(days=int(x))
                               for x in r.integers(0, 400, N)], dtype=pl.Date)
    if k is not None:
        keep = {(j * 37 + 5) % N for j in range(k)}
        full = pl.Series("v", [full[i] if i in keep else None for i in range(N)],
                         dtype=full.dtype)
    return df.with_columns(full)


#: declarations that fit the full table and fail for ``v`` empty: each fails alike for ``v``
#: filled in fewer than ``m`` rows (on 0.3.0 the plant of each fitted, or failed otherwise)
FAILS_ALIKE: dict[str, tuple[str, dict[str, Any]]] = {
    "role-feature": ("float", {"overrides": {"v": {"role": "feature"}}}),
    "role-pseudonym": ("float", {"overrides": {"v": {"role": "pseudonym"}}}),
    "role-reference": ("text", {"overrides": {"v": {"role": "reference"}}}),
    "coordinates": ("float", {"coordinates": [("v", "lon")]}),
    "temporal-entity": ("text", {"temporal": {"time_col": "week", "entity_col": "v"}}),
    "temporal-value": ("float", {"temporal": {"time_col": "week", "entity_col": "store",
                                              "value_cols": ["v"]}}),
    "entity-attribute": ("float", {"entities": {"store": ["v"]}}),
}

#: declarations that fit for ``v`` empty: the whole stored file is that of the empty column
FITS_ALIKE: dict[str, tuple[str, dict[str, Any]]] = {
    **{f"role-{r}": ("float", {"overrides": {"v": {"role": r}}})
       for r in ("constant", "derived", "excluded")},
    "role-identifier": ("text", {"overrides": {"v": {"role": "identifier"}}}),
    **{f"type-{t}": ("float", {"overrides": {"v": {"logical_type": t}}})
       for t in ("continuous", "discrete", "boolean", "categorical", "datetime", "string",
                 "text")},
    "bounds": ("float", {"overrides": {"v": {"min_value": 0.0, "max_value": 10000.0}}}),
    "pattern": ("text", {"overrides": {"v": {"pattern": "AA-999"}}}),
    "temporal-time": ("date", {"temporal": {"time_col": "v", "entity_col": "store"}}),
    "constraint": ("float", {"constraints": ["v >= 0"]}),
    "derived-expression": ("float", {"derived": {"v": "count * 2"}}),
}


def _declared_cases(declared: dict[str, Any]) -> list[Any]:
    return [pytest.param(policy, k, name, id=f"{policy}-k{k}-{name}")
            for name in declared for policy, m in MINIMUM.items() for k in (1, m - 1)]


@pytest.mark.parametrize(("policy", "k", "name"), _declared_cases(FAILS_ALIKE))
def test_a_declaration_about_a_nearly_empty_column_fails_as_for_the_empty_column(
        policy, k, name):
    """The declaration holds on the full column; with ``v`` filled in fewer than ``m`` rows
    the fit fails as it fails with ``v`` empty (the same exception type, no new code path).
    Its message is the message of the empty column, then the condition: the column, the
    policy's minimum and the two remedies. With ``v`` truly empty the message is the old one.
    The changelog of 0.3.1 states this behaviour."""
    kind, declared = FAILS_ALIKE[name]
    m = MINIMUM[policy]
    Profiler(policy, seed=0, **declared).fit(declared_table(None, kind))
    with pytest.warns(UserWarning, match="fewer than"), pytest.raises(Exception) as plant:
        Profiler(policy, seed=0, **declared).fit(declared_table(k, kind))
    with pytest.raises(Exception) as empty:
        Profiler(policy, seed=0, **declared).fit(declared_table(0, kind))
    assert type(plant.value) is type(empty.value)
    old = str(empty.value)
    assert "fewer than" not in old and "research" not in old
    assert str(plant.value) == (
        f"{old}{'' if old.endswith('.') else '.'} Column 'v' holds a value in fewer than {m} "
        f"rows, the minimum of the {policy!r} policy: its values are withheld and it is "
        f"fitted as an empty column, and a declaration names it. If the fit fails for that "
        f"reason, remove the declaration for column 'v', or fit under the 'research' policy, "
        f"which keeps every value")
    assert plant.value.__cause__ is not None and str(plant.value.__cause__) == old


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_failure_before_the_warning_keeps_its_message(policy):
    """An error raised before the fit warns about withheld columns (here the check of the
    declarations themselves: an override for a column the table lacks) is the error of the
    same table with ``v`` truly empty, word for word: the withheld column is not its cause."""
    declared = {"overrides": {"v": {"role": "feature"}, "zz": {"role": "feature"}}}
    with pytest.raises(Exception) as plant:
        Profiler(policy, seed=0, **declared).fit(declared_table(MINIMUM[policy] - 1))
    with pytest.raises(Exception) as empty:
        Profiler(policy, seed=0, **declared).fit(declared_table(0))
    assert "unknown column 'zz'" in str(empty.value)
    assert type(plant.value) is type(empty.value)
    assert str(plant.value) == str(empty.value)


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_failure_after_the_warning_leads_with_its_own_message(policy):
    """A temporal value column withheld beside a time column of text: the fit fails for the
    text time column; the message leads with that message and states the withheld column as
    a condition only."""
    declared = {"temporal": {"time_col": "week", "entity_col": "store", "value_cols": ["v"]}}

    def frame(k: int) -> pl.DataFrame:
        return declared_table(k).with_columns(pl.col("week").cast(pl.String))

    with pytest.raises(Exception) as plant:
        Profiler(policy, seed=0, **declared).fit(frame(MINIMUM[policy] - 1))
    with pytest.raises(Exception) as empty:
        Profiler(policy, seed=0, **declared).fit(frame(0))
    old = str(empty.value)
    assert "'week'" in old and "fewer than" not in old
    assert type(plant.value) is type(empty.value)
    assert str(plant.value).startswith(old)
    assert "If the fit fails for that reason, remove the declaration for column 'v'" in \
        str(plant.value)


@pytest.mark.parametrize(("policy", "k"), [pytest.param(p, k, id=f"{p}-k{k}")
                                           for p, m in MINIMUM.items() for k in (1, m - 1)])
def test_a_declared_identifier_of_numbers_with_too_few_cells_warns_and_generates_as_empty(
        policy, k):
    """An identifier declared for a float column filled in fewer than ``m`` rows: the fit
    succeeds (on the column fitted as empty) and its warning says that the declaration now
    applies to an empty column, of which an identifier of numbers or dates cannot be
    generated; generation then fails as for the column truly empty (on 0.3.0 the plant
    generated identifiers in some rows)."""
    from ectype.errors import GenerationError

    declared = {"overrides": {"v": {"role": "identifier"}}}
    with pytest.warns(UserWarning) as caught:
        fp = Profiler(policy, seed=0, **declared).fit(declared_table(k))
    text = " ".join(str(w.message) for w in caught)
    assert "The declaration for column 'v' now applies to an empty column" in text
    assert "an identifier of numbers or dates cannot be generated from it" in text
    control = Profiler(policy, seed=0, **declared).fit(declared_table(0))
    with pytest.raises(GenerationError) as plant:
        Generator(fp).generate(2000, seed=1)
    with pytest.raises(GenerationError) as empty:
        Generator(control).generate(2000, seed=1)
    assert str(plant.value) == str(empty.value)


@pytest.fixture(scope="module")
def declared_controls() -> dict[tuple[str, str], Any]:
    return {}


@pytest.mark.parametrize(("policy", "k", "name"), _declared_cases(FITS_ALIKE))
def test_a_declaration_about_a_nearly_empty_column_fits_as_the_empty_column(
        policy, k, name, declared_controls, tmp_path):
    kind, declared = FITS_ALIKE[name]
    if (policy, name) not in declared_controls:
        declared_controls[policy, name] = Profiler(policy, seed=0, **declared).fit(
            declared_table(0, kind))
    fp = Profiler(policy, seed=0, **declared).fit(declared_table(k, kind))
    assert not (differ := _same_file(fp, declared_controls[policy, name], tmp_path)), \
        differ[:12]


# --- where the fix ends: dates written as text beside one missing-value text ------------------
def date_text_table(k: int, token: str) -> pl.DataFrame:
    """``noise``, ``count``, ``grp`` and ``when``: the missing-value text ``token`` on every row
    but ``k``, which hold dates written as text (from ``k = 3`` on the last equals the first)."""
    days = [date(1961, 3, 17) + timedelta(days=11 * j) for j in range(k)]
    if k >= 3:
        days[-1] = days[0]
    vals = [token] * N
    for j, d in enumerate(days):
        vals[(j * 37 + 5) % N] = d.isoformat()
    r = np.random.default_rng(3)
    return pl.DataFrame({"noise": r.normal(0, 1, N), "count": r.integers(0, 50, N),
                         "grp": r.choice(["a", "b", "c"], N), "when": vals})


def _date_text_cases() -> list[Any]:
    return [pytest.param(policy, token, k, id=f"{policy}-{token or 'empty'}-k{k}")
            for policy, m in MINIMUM.items() for token in ("-", "", "n/a") for k in (1, m - 1)]


@pytest.mark.parametrize(("policy", "token", "k"), _date_text_cases())
def test_dates_as_text_beside_one_placeholder_are_pooled_and_their_count_is_still_stored(
        policy, token, k, tmp_path):
    """Dates written as text beside one missing-value text are labels, as in 0.3.0 (the stored
    file is 0.3.0's but for the version and the hash: ``probe_ends.py``): the missing-value
    text is one label, the dates are rare labels pooled into ``__other__``. No date is stored
    or generated, but the fingerprint still holds how many different dates were pooled (the
    pooled count, ``n_unique`` and the pooling note): a stated end of 0.3.1. 0.3.1 ended here;
    0.3.2 closes it: the dates (fewer than ``m`` rows) are none, the column is the constant of
    its missing-value text, and no count of the dates is stored."""
    df = date_text_table(k, token)
    planted = set(df["when"].to_list()) - {token}
    fp = _fit(policy, df)
    col = next(c for c in fp.manifest.columns if c.name == "when")
    assert (str(col.logical_type.value), _role(col)) == ("categorical", "constant")
    assert fp.manifest.model.constants["when"] == token
    assert "when" not in (fp.manifest.disclosure_diagnostics.pooled_categories or {})
    assert col.n_unique == 1
    assert not any("categories held by fewer than" in n for n in col.notes)
    fp.save(tmp_path / "dates.dfp")
    with zipfile.ZipFile(tmp_path / "dates.dfp") as zf:
        blob = b"".join(zf.read(n) for n in zf.namelist())
    assert [d for d in planted if d.encode() in blob] == []
    assert b"1961-" not in blob
    g = Generator(fp).generate(GENERATED, seed=1)
    labels = set(g["when"].drop_nulls().unique().to_list())
    assert not labels & planted and labels <= {token, "__other__"}
