"""A few rows decide no logical type, role or written form (ADR-0031, "Types, roles and
written forms"): each fabricated column of 2,000 rows profiles the same with 1 and m - 1 of
its rows replaced by a plant, both policies. Built from the sweep of the ADR."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.profiling.structural import profile_structure

N = 2000
MINIMUM = {"standard": 10, "strict": 20}
FIELDS = ("logical_type", "role", "pattern", "integer_valued", "decimals", "is_date",
          "datetime_unit", "physical_dtype")
_r = np.random.default_rng(0)
_days = [dt.date(2024, 1, 1) + dt.timedelta(days=int(d)) for d in _r.integers(0, 366, N)]
CASES = {
    "bool01_with_2": (_r.integers(0, 2, N), 2, pl.Int64),
    "bool_text_maybe": (np.where(_r.random(N) < .5, "True", "False"), "maybe", pl.String),
    "numeric_strings_abc": (np.array([str(v) for v in _r.integers(0, 999, N)], dtype=object),
                            "abc", pl.String),
    "numeric_strings_na": (np.array([str(v) for v in _r.integers(0, 999, N)], dtype=object),
                           "n/a", pl.String),
    "iso_dates_bad": (np.array([d.isoformat() for d in _days], dtype=object), "not a date",
                      pl.String),
    "iso_dates_datetime": (np.array([d.isoformat() for d in _days], dtype=object),
                           "2024-05-05T10:11:12", pl.String),
    "date_numbers_bad": (np.array([int(d.strftime("%Y%m%d")) for d in _days]), 12345678,
                         pl.Int64),
    "fixed_width_short": (np.array([f"{v:05d}" for v in _r.integers(0, 99999, N)],
                                   dtype=object), "123", pl.String),
    "zero_padded_unpadded": (np.array([f"{v:04d}" for v in _r.integers(0, 9999, N)],
                                      dtype=object), "7", pl.String),
    "id_ints_copies": (_r.permutation(N) + 1000, 1500, pl.Int64),
    "id_text_copies": (np.array([f"ID{i:06d}" for i in _r.permutation(N)], dtype=object),
                       "ID000005", pl.String),
    "zip_copies": (np.array([f"{v:05d}" for v in _r.integers(0, 99999, N)], dtype=object),
                   "12345", pl.String),
}


def _profile(values, dtype, policy):
    s = pl.Series("c", list(values), dtype=dtype, strict=False)
    col = profile_structure(pl.DataFrame({"c": s}), policy=policy)[0]
    return {f: getattr(col, f, None) for f in FIELDS}


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_a_few_rows_decide_no_type_role_or_written_form(policy, case):
    base, plant, dtype = CASES[case]
    ref = _profile(base, dtype, policy)
    for k in (1, MINIMUM[policy] - 1):
        v = np.array(base, dtype=object).copy()
        v[:k] = plant
        got = _profile(v, dtype, policy)
        assert got == ref, (k, {f: (ref[f], got[f]) for f in FIELDS if ref[f] != got[f]})


def test_stray_values_are_said_to_be_empty_cells():
    base, plant, dtype = CASES["numeric_strings_abc"]
    v = np.array(base, dtype=object).copy()
    v[:3] = plant
    col = profile_structure(pl.DataFrame({"c": pl.Series(list(v), dtype=dtype)}),
                            policy="standard")[0]
    assert any("a few values that are not numbers are read as empty cells" in n
               for n in col.notes), col.notes


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_table_below_2m_minus_1_rows_says_numeric_columns_are_one_value(policy):
    """Up to 2m - 1 rows the m - 1 most extreme values on each side are the m-th and nothing is
    between them: every numeric value is one value (at 2m - 1 rows both sides meet at the
    middle one). The table is fitted with a warning that says so and names ``research`` as the
    level for tables this small (owner's decision, 2026-11-28)."""
    m = MINIMUM[policy]
    for n in (2 * m - 2, 2 * m - 1):
        df = pl.DataFrame({"x": np.random.default_rng(1).normal(0, 1, n)})
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            fp = ectype.Profiler(policy=policy, seed=0).fit(df)
        text = (f"the table has fewer than {2 * m} rows: numeric and date columns are generated "
                f"as one value each under the {policy} policy")
        assert any(text in str(w.message) for w in seen), n
        [w] = [w for w in fp.manifest.disclosure_diagnostics.warnings if text in w]
        assert 'Profiler(policy="research")' in w and "tables this small" in w
        syn = ectype.Generator(fp).generate(200, seed=0)
        assert float(syn["x"].std()) < 1e-6, n               # one value (up to float noise)
    big = pl.DataFrame({"x": np.random.default_rng(1).normal(0, 1, 2 * m)})
    fp = ectype.Profiler(policy=policy, seed=0).fit(big)
    assert not any("generated as one value each" in w
                   for w in fp.manifest.disclosure_diagnostics.warnings)
