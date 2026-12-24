"""Planted records held by one privacy unit, and by 9, 10 and 11 (ADR-0029).

Under row counting a rare record that one customer holds on 24 rows meets a support of 10 on
its own: it is stored in the fingerprint and generated. That is the behaviour of every
released version (measured on these tables with 0.2.0 and with the 0.3.0 candidate, see the
ADR's record). With the customer declared as the privacy unit it is in neither, and the
threshold counts customers: under ``standard`` a record of 9 customers is pooled and one of 10
is kept; ``strict`` and ``research`` follow their own minimum.

The large table (about 10,000 rows, customers with 1 to 300 rows) shows the label, the
discrete value, the joint cell and the coordinate; the small table (about 380 rows) also the
extreme run and the formatted identifier, which the tail clip and the format share hide on a
large table whatever the counting.
"""

from __future__ import annotations

import warnings
from functools import cache
from typing import Any

import polars as pl
import pytest
from plants import PLANTS, find_plants
from unit_tables import PLANT_LABEL, planted_table

import ectype
from ectype.fingerprint.schema import ENTITY_LEVEL

LARGE: dict[str, Any] = {}
SMALL: dict[str, Any] = {"n_units": 25, "max_rows": 60}
#: plants each table size shows under row counting
LARGE_PLANTS = ("label", "discrete_value", "joint_cell", "coordinate")
SMALL_PLANTS = PLANTS

def _rows(size: str) -> int:
    return 100_000 if size == "large" else 5_000


@cache
def _fit(size: str, plant_units: int, unit: Any = None, policy: str = "standard",
         unit_kind: str = "int", second_unit: bool = False, plant_split: str = "customers",
         plant_null_unit: bool = False) -> tuple[Any, pl.DataFrame]:
    kw = LARGE if size == "large" else SMALL
    df = planted_table(0, plant_units=plant_units, unit_kind=unit_kind, second_unit=second_unit,
                       plant_split=plant_split, **kw)
    if unit is not None and policy == "standard":
        policy = ENTITY_LEVEL               # (standard counts rows; the entity level counts units)
    if plant_null_unit:
        df = df.with_columns(pl.when(pl.col("segment") == PLANT_LABEL).then(None)
                             .otherwise(pl.col("customer_id")).alias("customer_id"))
    opts: dict[str, Any] = {"policy": policy}
    if unit is not None:
        opts["privacy_unit"] = list(unit) if isinstance(unit, tuple) else unit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(**opts).fit(df)
        syn = ectype.Generator(fp).generate(_rows(size), seed=1)
    return fp, syn


def _found(size: str, plant_units: int, **kw: Any) -> dict[str, dict[str, Any]]:
    fp, syn = _fit(size, plant_units, **kw)
    sk = {k: kw[k] for k in ("unit_kind", "second_unit", "plant_split") if k in kw}
    df = planted_table(0, plant_units=plant_units, **sk, **(LARGE if size == "large" else SMALL))
    return find_plants(fp, syn, df)


# -- the gap: row counting -----------------------------------------------------------------------

@pytest.mark.parametrize("plant", LARGE_PLANTS)
def test_row_counting_stores_a_single_unit_plant_large(plant: str) -> None:
    rec = _found("large", 1)[plant]
    assert rec["fingerprint"], rec


@pytest.mark.parametrize("plant", SMALL_PLANTS)
def test_row_counting_stores_a_single_unit_plant_small(plant: str) -> None:
    rec = _found("small", 1)[plant]
    assert rec["fingerprint"], rec


@pytest.mark.parametrize("plant", ("label", "discrete_value", "coordinate"))
def test_row_counting_generates_a_single_unit_plant(plant: str) -> None:
    assert _found("large", 1)[plant]["generated_rows"] > 0


# -- with the unit declared -------------------------------------------------------------------------

@pytest.mark.parametrize("plant", LARGE_PLANTS)
def test_declared_unit_hides_a_single_unit_plant_large(plant: str) -> None:
    rec = _found("large", 1, unit="customer_id")[plant]
    assert not rec["found"], rec


@pytest.mark.parametrize("plant", SMALL_PLANTS)
def test_declared_unit_hides_a_single_unit_plant_small(plant: str) -> None:
    rec = _found("small", 1, unit="customer_id")[plant]
    assert not rec["found"], rec


@pytest.mark.parametrize("policy", ["research", "standard"])
def test_naming_a_unit_at_a_level_that_counts_rows_is_an_error(policy: str) -> None:
    with pytest.raises(ValueError, match=f"level '{ENTITY_LEVEL}' counts distinct entities"):
        ectype.Profiler(policy=policy, privacy_unit="customer_id")
    with pytest.raises(ValueError, match="column name"):
        ectype.Profiler(policy=ENTITY_LEVEL, privacy_unit="")


# -- the threshold counts units ------------------------------------------------------------------

@pytest.mark.parametrize(("units", "kept"), [(9, False), (10, True), (11, True)])
@pytest.mark.parametrize("plant", ("label", "discrete_value", "joint_cell"))
def test_standard_keeps_a_plant_of_ten_units(units: int, kept: bool, plant: str) -> None:
    rec = _found("large", units, unit="customer_id")[plant]
    assert rec["fingerprint"] is kept, rec


@pytest.mark.parametrize(("units", "kept"), [(19, False), (20, True)])
def test_strict_keeps_a_plant_of_twenty_units(units: int, kept: bool) -> None:
    rec = _found("large", units, unit="customer_id", policy="strict")["label"]
    assert rec["fingerprint"] is kept, rec


def test_research_keeps_a_plant_of_one_unit() -> None:
    rec = _found("large", 1, policy="research")["label"]
    assert rec["fingerprint"], rec


# -- kinds of unit ---------------------------------------------------------------------------------

def test_text_unit() -> None:
    assert not _found("large", 1, unit="customer_id", unit_kind="text")["label"]["found"]


def test_unit_with_nulls() -> None:
    assert not _found("large", 1, unit="customer_id", unit_kind="int_nulls")["label"]["found"]


def test_a_row_with_a_null_unit_is_a_unit_of_its_own() -> None:
    # 24 plant rows without a customer are 24 units: the label is kept
    rec = _found("large", 1, unit="customer_id", plant_null_unit=True)["label"]
    assert rec["fingerprint"], rec


def test_two_units_the_smallest_count_decides() -> None:
    # one customer, stores spread: hidden by the customer count
    assert not _found("large", 1, unit=("customer_id", "store_id"),
                      second_unit=True)["label"]["found"]
    # 24 customers, one store: kept when only customers count, hidden when stores count too
    assert _found("large", 1, unit="customer_id", second_unit=True,
                  plant_split="stores")["label"]["fingerprint"]
    assert not _found("large", 1, unit=("customer_id", "store_id"), second_unit=True,
                      plant_split="stores")["label"]["found"]


# -- what the user is told -------------------------------------------------------------------

def test_the_unit_is_stated_in_inspect_and_on_the_report_page() -> None:
    from ectype.reporting.adapter import build_view
    from ectype.reporting.render import render

    fp, _ = _fit("small", 1, unit="customer_id")
    warnings_ = fp.manifest.disclosure_diagnostics.warnings
    assert any("support counts privacy units" in w and "'customer_id'" in w for w in warnings_)
    view = build_view(fp)
    assert view.privacy.unit == "distinct values of 'customer_id' (declared)"
    html = render(view)
    assert "privacy units (distinct values of &#x27;customer_id&#x27; (declared))" in html \
        or "privacy units (distinct values of 'customer_id' (declared))" in html


def test_a_suggested_entity_is_named_with_the_option_that_counts_it() -> None:
    import numpy as np
    import polars as pl

    rng = np.random.default_rng(0)
    stores = np.repeat(np.arange(40), 52)
    weeks = np.tile(pl.date_range(pl.date(2024, 1, 6), pl.date(2024, 12, 28), "1w", eager=True)
                    .to_numpy()[:52], 40)
    df = pl.DataFrame({"store_id": stores, "week": weeks,
                       "traffic": rng.poisson(rng.lognormal(5, 0.6, 40)[stores])})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler().fit(df)
        at_entity = ectype.Profiler(policy=ENTITY_LEVEL).fit(df)
        at_strict = ectype.Profiler(policy="strict").fit(df)
    assert fp.temporal_suggestions, "the fabricated panel is suggested"
    from ectype.fingerprint.levels import level_lines

    # standard: nothing new is stored (its file is what it was); said from the stored fields
    assert not any("thresholds count rows" in w
                   for w in fp.manifest.disclosure_diagnostics.warnings)
    said = " ".join(level_lines(fp.manifest))
    assert "Level 'standard'" in said and "'store_id' is a suggested panel" in said
    assert "Level 'strict' counts it" in said and "median of 52 rows" in said
    # the entity level stores it as a warning; strict counts the store
    text = " ".join(at_entity.manifest.disclosure_diagnostics.warnings)
    assert "level 'strict'" in text
    rec = at_strict.manifest.diagnostics["privacy_unit"]
    assert rec["columns"] == ["store_id"] and rec["source"] == "suggested panel"
    assert "thresholds count rows for 'store_id'" in text and "privacy_unit='store_id'" in text


def _disjoint_eras() -> pl.DataFrame:
    """17 units, each in its own era of dates, one of them large: the 10th smallest unit
    minimum lies above the 10th largest unit maximum (the bounds cross)."""
    import numpy as np

    rng = np.random.default_rng(3)
    sizes = np.r_[np.full(16, 150), 4000]
    unit = np.repeat([f"code{i:02d}" for i in range(17)], sizes)
    start = np.repeat(np.arange(17) * 2000, sizes)
    day = start + rng.integers(0, 1500, unit.size)
    return pl.DataFrame({"code": unit, "x": rng.normal(0, 1, unit.size),
                         "day": (np.datetime64("1900-01-01") + day).astype("datetime64[D]")})


def test_crossing_unit_bounds_store_no_bound() -> None:
    """Found on the weather table of protocol 0.4-R1 (4 bounds at 8 and 1 units): when no
    value has the minimum of units on both sides, no bound is stored, and no tail target."""
    from ectype.privacy import audit_support

    df = _disjoint_eras()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(policy=ENTITY_LEVEL, privacy_unit="code").fit(df)
    a = audit_support(fp, df, "code")
    assert a.below.get("clip_bounds", 0) == 0, [f for f in a.findings if f["kind"] == "clip_bounds"]
    assert fp.manifest.column("day").min_value is None
    assert not any(t.metric == "univariate.tail" and t.columns == ["day"]
                   for t in fp.calibration.targets)


def _reference_cases() -> Any:
    """The table of tests/integration/test_reference_keys.py (where the failure was seen)."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "integration" / "test_reference_keys.py"
    spec = importlib.util.spec_from_file_location("_reference_keys_table", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_validate_compares_unit_counted_targets_under_their_own_rule() -> None:
    """Found on the reference-key test table: a target stored under units was compared with
    generated rows by rows, and a sealed target failed for no fault of generation."""
    from ectype import validate

    mod = _reference_cases()
    src = mod.cases(mod.N)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(seed=1, joint="chain_copula", policy=ENTITY_LEVEL).fit(src)
        assert fp.manifest.diagnostics["privacy_unit"]["columns"] == [mod.REF]
        syn = ectype.Generator(fp).generate(src.height, seed=2)
        report = validate(fp, syn, holdout=mod.cases(mod.N, seed=9))
    on_ref = [r for r in report.sealed.results if mod.REF in r.columns]
    assert on_ref and all(r.passed for r in on_ref), [(r.id, r.distance) for r in on_ref
                                                      if not r.passed]


def _labels_table() -> pl.DataFrame:
    """60 customers of 5 rows each: ``a`` holds x and y widely, z0 to z3 on the 15 rows of 3
    customers each (common by rows, rare by customers; 12 customers together, enough for a
    pool, ADR-0031), and 30 empty cells of 30 customers."""
    import numpy as np

    rng = np.random.default_rng(4)
    cust = np.repeat(np.arange(60), 5)
    a = np.where(rng.random(300) < 0.5, "x", "y").astype(object)
    for k in range(4):
        a[(cust >= 3 * k) & (cust < 3 * k + 3)] = f"z{k}"
    empty = rng.choice(np.flatnonzero(cust >= 12).reshape(-1, 5)[:, 0], 30, replace=False)
    a[empty] = None
    b = np.where(rng.random(300) < 0.5, "p", "q")
    return pl.DataFrame({"customer": cust, "a": list(a), "b": b})


def test_a_pool_of_few_units_is_stored_nowhere() -> None:
    """The remainder rule of ADR-0031 in units: labels whose rows come from fewer customers
    than the minimum in all make no ``__other__``, however many rows they hold."""
    import numpy as np

    df = _labels_table()
    cust = df["customer"].to_numpy()
    a = np.array(df["a"].to_list(), dtype=object)
    a[(cust >= 3) & (cust < 12)] = "x"                  # z0 alone: 15 rows of 3 customers
    a[np.equal(a, None)] = "y"
    df = df.with_columns(pl.Series("a", a.tolist()), pl.Series("customer", cust))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        by_rows = ectype.Profiler(effort="fast").fit(df)
        by_units = ectype.Profiler(policy="entity", privacy_unit="customer",
                                   effort="fast").fit(df)

    def labels(fp) -> set[str]:
        spec = fp.manifest.model.marginals["a"]
        return set(np.asarray(fp.arrays.get(spec.arrays["labels"])).astype(str).tolist())

    assert labels(by_rows) == {"x", "y", "z0"}
    assert labels(by_units) == {"x", "y"}
    blob = by_units.manifest.model_dump_json() + str(
        [t.model_dump(mode="json") for t in by_units.calibration.targets])
    assert "z0" not in blob and '"__other__"' not in blob


def test_contingency_empty_labels_count_in_other_under_the_target_rule() -> None:
    """The rule for empty labels in a contingency target stored under units: an empty label
    counts in the ``__other__`` cell of its column when that column pooled a label (the
    coding of ``category_codes_from_data``), and is left out when it pooled none. A
    candidate without units (generated rows, a holdout) is coded with the reference's label
    sets, so the source itself, measured as a candidate, is at distance 0."""
    from ectype.fingerprint.disclosure import OTHER, resolve_policy
    from ectype.fingerprint.support import Support, unit_codes
    from ectype.validation.metrics.base import measure_target
    from ectype.validation.metrics.bivariate import Contingency
    from ectype.validation.metrics.univariate import measured_with

    df = _labels_table()
    pol = resolve_policy("standard")
    cols = [c for c in ectype.Profiler().fit(df).manifest.columns if c.name in ("a", "b")]
    sup = Support(pol, units=unit_codes(df["customer"]))
    with measured_with({id(df): sup}):
        ref = Contingency().measure(df, cols, pol)
    assert sorted(ref["labels"][0][:-1]) == ["x", "y"] and ref["labels"][0][-1] == OTHER
    other = sum(p for a, _, p in ref["cells"] if a == OTHER)
    assert other == pytest.approx((60 + 30) / 300, abs=1e-3)   # z rows and the empty ones

    class _T:
        value, params = ref, {"unit_rule": True}

    cand = measure_target(Contingency(), _T, df.clone(), cols, pol)
    assert Contingency().distance(ref, cand) == pytest.approx(0.0, abs=1e-9)
    # by rows the same frame keeps z and drops the empty cells: not the target's rule
    assert Contingency().distance(ref, Contingency().measure(df.clone(), cols, pol)) > 0.05
