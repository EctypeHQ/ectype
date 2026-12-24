"""A unit's size is a value like any other (ADR-0029, the size rule).

With a privacy unit in force, the rows of a unit beyond ``c``, the number of rows of the
``m``-th largest unit, are left out of the fit by a seeded draw at the door, before anything is
learned; so no stored number is one unit's size, group sizes above ``c`` cannot occur and the
bounded minimum is ``m * c``. Fabricated orders tables: 400 customers with 5 to 40 rows each.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.schema import ENTITY_LEVEL
from ectype.fingerprint.support import size_trim, unit_codes

UNIT = "customer_id"
LEVEL = ENTITY_LEVEL


def orders(extra_rows: int = 0, *, balanced: bool = False, seed: int = 11) -> pl.DataFrame:
    """Orders of 400 customers (5 to 40 rows each, or 20 each when ``balanced``); with
    ``extra_rows``, one more customer with that many ordinary rows."""
    rng = np.random.default_rng(seed)
    sizes = np.full(400, 20) if balanced else rng.integers(5, 41, 400)
    if extra_rows:
        sizes = np.r_[sizes, extra_rows]
    cust = np.repeat(np.arange(sizes.size), sizes)
    n = cust.size
    region_of = rng.integers(0, 8, sizes.size)
    df = pl.DataFrame({
        UNIT: [f"K{10000 + c}" for c in cust],
        "region": [f"r{region_of[c]}" for c in cust],
        "channel": rng.choice(["web", "shop", "phone"], n, p=[0.6, 0.3, 0.1]),
        "qty": rng.integers(1, 6, n),
        "amount": np.round(rng.lognormal(3.5, 0.6, n), 2),
    })
    return df.sample(fraction=1.0, shuffle=True, seed=3)


def _fit(df: pl.DataFrame, **kw: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ectype.Profiler(seed=0, policy=LEVEL, privacy_unit=UNIT, **kw).fit(df)


def _manifest(fp: Any) -> dict[str, Any]:
    out = json.loads(fp.manifest.model_dump_json())
    out["provenance"].pop("created_at", None)          # (the clock, outside the content hash)
    return out


def test_the_draw_keeps_c_rows_of_every_larger_unit() -> None:
    df = orders(5_000)
    codes = unit_codes(df[UNIT])
    keep = size_trim(codes, 10, seed=0, keys=[df[UNIT]])
    sizes = np.sort(np.bincount(codes))[::-1]
    c = int(sizes[9])                                   # the 10th largest unit
    kept = np.bincount(codes[keep], minlength=sizes.size)
    assert int(kept.max()) == c
    assert int((~keep).sum()) == int(np.sum(np.maximum(np.bincount(codes) - c, 0)))
    assert np.array_equal(size_trim(codes, 10, seed=0, keys=[df[UNIT]]), keep)     # seeded


def test_a_balanced_panel_is_unchanged() -> None:
    """Every unit of the same size: nothing is trimmed and the file is the file without the
    rule, bit for bit."""
    df = orders(balanced=True)
    codes = unit_codes(df[UNIT])
    assert size_trim(codes, 10, seed=0, keys=[df[UNIT]]).all()
    fp = _fit(df)
    rec = fp.manifest.diagnostics["privacy_unit"]
    assert rec["largest_unit_rows"] == 20 and rec["bounded_minimum"] == 200
    assert fp.manifest.dataset.source_records == df.height


def test_a_unit_of_5000_rows_is_the_unit_of_its_c_kept_rows() -> None:
    """The exact test of the fourth form: the file of a table with one customer of 5,000
    rows is, bit for bit, the file of the same table where that customer holds only the
    ``c`` rows the seeded draw keeps. The equal content hash covers every stored number, text
    and array, so no stored number, text or array length differs between the two files."""
    big = orders(5_000)
    keep = size_trim(unit_codes(big[UNIT]), 10, seed=0, keys=[big[UNIT]])
    small = big.filter(pl.Series(keep))
    a, b = _fit(big), _fit(small)
    assert a.content_hash() == b.content_hash()
    assert _manifest(a) == _manifest(b)
    rec = a.manifest.diagnostics["privacy_unit"]
    c = int(np.sort(np.bincount(unit_codes(big[UNIT])))[::-1][9])
    assert rec["largest_unit_rows"] >= c and rec["largest_unit_rows"] < 100
    assert rec["trimmed_units"] is None               # a count below the minimum: none
    assert a.manifest.dataset.source_records == small.height
    # no stored number is the customer's size
    assert '5000' not in a.manifest.model_dump_json()
    assert int(a.manifest.column(UNIT).max_value or 0) <= c


@pytest.mark.parametrize("extra", [0, 5_000])
def test_group_sizes_never_exceed_c(extra: int) -> None:
    df = orders(extra)
    fp = _fit(df)
    syn = ectype.Generator(fp).generate(20_000, seed=1)
    sizes = syn[UNIT].drop_nulls().value_counts()["count"].to_numpy()
    c = int(np.sort(np.bincount(unit_codes(df[UNIT])))[::-1][9])
    assert int(sizes.max()) <= c


def test_the_level_is_named_in_requires_and_agrees_with_the_schema() -> None:
    """A file at the entity level names the feature ``entity_level`` (ADR-0028), so an older
    reader refuses it by name; the schema's list of levels spells the one constant."""
    from typing import get_args

    from ectype.fingerprint.features import LEVEL_FEATURE, required_features
    from ectype.fingerprint.levels import LEVELS
    from ectype.fingerprint.schema import ENTITY_LEVEL, DisclosurePolicySpec

    assert LEVEL_FEATURE == f"{ENTITY_LEVEL}_level"
    assert set(LEVELS) <= set(get_args(DisclosurePolicySpec.model_fields["profile"].annotation))
    df = orders()
    assert LEVEL_FEATURE in required_features(_fit(df).manifest)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = ectype.Profiler(seed=0).fit(df)
    assert LEVEL_FEATURE not in required_features(plain.manifest)
    assert "privacy_unit" not in plain.manifest.diagnostics


def _three_large(drop_b: bool = False) -> pl.DataFrame:
    """The orders table with three customers over ``c``: A (5,000 rows, the first in key
    order), B (3,000) and C (2,000), each row with its own id."""
    base = orders()
    rng = np.random.default_rng(21)
    parts = [base]
    for key, n in (("A0000", 5_000), ("B9998", 3_000), ("C9999", 2_000)):
        if drop_b and key.startswith("B"):
            continue
        parts.append(pl.DataFrame({
            UNIT: [key] * n, "region": rng.choice([f"r{i}" for i in range(8)], n),
            "channel": rng.choice(["web", "shop", "phone"], n),
            "qty": rng.integers(1, 6, n), "amount": np.round(rng.lognormal(3.5, 0.6, n), 2)}))
    df = pl.concat(parts, how="vertical_relaxed")
    return df.with_columns(pl.int_range(pl.len()).alias("row_id"),
                           pl.int_range(pl.len()).over(UNIT).alias("pos"))


def _kept(df: pl.DataFrame) -> pl.DataFrame:
    keep = size_trim(unit_codes(df[UNIT]), 10, seed=0, keys=[df[UNIT]])
    return df.filter(pl.Series(keep))


def test_each_unit_draws_its_own_rows() -> None:
    """Three customers over c: the rows kept of one do not depend on the others. The large
    customer against its c-row twin gives the same file bit for bit (the content hash covers
    every stored number, text and array: so no stored number, text or array length differs);
    removing another large customer leaves the kept rows of the remaining ones unchanged."""
    big = _three_large()
    kept = _kept(big)
    twin = pl.concat([big.filter(pl.col(UNIT) != "A0000"),
                      kept.filter(pl.col(UNIT) == "A0000")]).sort("row_id")
    assert _kept(twin)["row_id"].to_list() == kept["row_id"].to_list()
    a, b = _fit(big.drop("row_id", "pos")), _fit(twin.drop("row_id", "pos"))
    assert a.content_hash() == b.content_hash() and _manifest(a) == _manifest(b)
    without_b = _kept(_three_large(drop_b=True))
    for key in ("A0000", "C9999"):
        assert (kept.filter(pl.col(UNIT) == key)["pos"].to_list()
                == without_b.filter(pl.col(UNIT) == key)["pos"].to_list())


def test_the_rows_left_out_are_told_not_stored() -> None:
    big = orders(5_000)
    with pytest.warns(UserWarning, match="the size rule left out"):
        fp = ectype.Profiler(seed=0, policy=LEVEL, privacy_unit=UNIT).fit(big)
    keep = size_trim(unit_codes(big[UNIT]), 10, seed=0, keys=[big[UNIT]])
    assert fp.size_rule == {"rows_left_out": int((~keep).sum()), "units_trimmed": 1}
    assert str(int((~keep).sum())) not in fp.manifest.model_dump_json()


def test_with_times_a_unit_keeps_a_run_of_its_rows():
    """Rows left out between two kept ones would put events side by side that never were."""
    rng = np.random.default_rng(0)
    units = np.concatenate([np.repeat(np.arange(12), 20), np.full(300, 12), np.full(90, 13)])
    order = rng.permutation(units.size)
    units = units[order]
    times = rng.permutation(units.size).astype(float)       # not the order of the table
    kept = size_trim(units, 10, 0, keys=[units], times=times)
    starts = []
    for u, size in ((12, 300), (13, 90)):
        rows = np.flatnonzero(units == u)
        rows = rows[np.argsort(times[rows])]
        at = np.flatnonzero(kept[rows])
        assert at.size == 20 and at[-1] - at[0] == 19, u
        starts.append(at[0] / size)
    assert kept[units < 12].all()
    assert 0 < max(starts)                                  # from a drawn start, not the first
    # the rows of one unit do not depend on the others'
    alone = units != 13
    again = size_trim(units[alone], 10, 0, keys=[units[alone]], times=times[alone])
    np.testing.assert_array_equal(kept[units == 12], again[units[alone] == 12])
