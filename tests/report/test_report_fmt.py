"""Words and numbers of the profile report (ectype.reporting.fmt)."""

from __future__ import annotations

import pytest

from ectype.reporting import fmt

NAN, INF = float("nan"), float("inf")
DASH = "–"


@pytest.mark.parametrize(("x", "expected"), [
    (None, DASH), (NAN, DASH), (INF, DASH), (-INF, DASH),
    (0, "0"), (0.0, "0"), (-0.0, "0"), (-0.0001, "-0.0001"), (-1e-12, "-1e-12"),
    (1, "1"), (1284, "1,284"), (12900, "12,900"), (999_999, "999,999"), (-12900, "-12,900"),
    (0.042, "0.042"), (3.14159, "3.14"), (-3.14159, "-3.14"), (0.1 + 0.2, "0.3"),
    (12345.67, "12,300"), (2.5, "2.5"), (0.0001, "0.0001"), (0.00012345, "0.000123"),
    (3.1e-6, "3.1e-6"), (-3.1e-6, "-3.1e-6"),
    (4.2e6, "4.2M"), (1.3e9, "1.3B"), (2.5e12, "2.5T"), (-4.2e6, "-4.2M"),
    (999_999.7, "1M"), (999.96e6, "1B"), (1e20, "1e20"),
])
def test_number(x: float | None, expected: str) -> None:
    assert fmt.number(x) == expected


def test_number_digits_and_no_negative_zero() -> None:
    assert fmt.number(3.14159, digits=5) == "3.1416"
    assert fmt.number(-0.0004, digits=1) == "-0.0004"
    assert fmt.number(-0.00001, digits=1) == "-1e-5"
    for x in (-0.0, -1e-300, -0.004, -0.0049, -1e-4):
        out = fmt.number(x, digits=1)
        assert out == "0" or not out.rstrip("0.").endswith("-"), out
        assert out not in ("-0", "-0.0")


@pytest.mark.parametrize(("x", "expected"), [
    (None, DASH), (NAN, DASH), (0, "0"), (12900, "12,900"), (12900.4, "12,900"),
    (-3, "-3"), (1e7, "10,000,000"), (INF, DASH),
])
def test_count(x: float | None, expected: str) -> None:
    assert fmt.count(x) == expected


@pytest.mark.parametrize(("x", "expected"), [
    (None, DASH), (NAN, DASH), (0, "0%"), (-0.1, "0%"), (0.0005, "<0.1%"), (0.001, "0.1%"),
    (0.042, "4.2%"), (0.0999, "10%"), (0.37, "37%"), (0.996, "99.6%"), (0.999, "99.9%"),
    (0.9995, ">99.9%"), (1, "100%"), (1.2, "100%"), (INF, DASH),
])
def test_share(x: float | None, expected: str) -> None:
    assert fmt.share(x) == expected


@pytest.mark.parametrize(("value", "unit", "time", "expected"), [
    (19360, "d", False, "3 Jan 2023"),
    (19360.5, "d", True, "3 Jan 2023 12:00"),
    (1672754700, "s", True, "3 Jan 2023 14:05"),
    (1672754700_000, "ms", True, "3 Jan 2023 14:05"),
    (1672754700_000_000, "us", False, "3 Jan 2023"),
    (1672754700e9, "ns", True, "3 Jan 2023 14:05"),
    (0, "s", False, "1 Jan 1970"),
    (-1, "ms", False, "31 Dec 1969"),
    (None, "d", False, DASH), (NAN, "s", False, DASH), (INF, "ns", False, DASH),
    (1e20, "d", False, DASH), (-1e12, "d", False, DASH), (1e30, "s", False, DASH),
])
def test_date(value: float | None, unit: str, time: bool, expected: str) -> None:
    assert fmt.date(value, unit, time=time) == expected


def test_date_months_are_english_and_unknown_unit_is_a_number() -> None:
    months = [fmt.date(d, "d").split()[1] for d in range(0, 365, 31)]
    assert months[:3] == ["Jan", "Feb", "Mar"]
    assert fmt.date(12, "fortnights") == "12"


@pytest.mark.parametrize(("value", "unit", "expected"), [
    (None, "s", DASH), (NAN, "s", DASH), (0, "s", "0"),
    (0.85, "s", "850 ms"), (850, "ms", "850 ms"), (12, "us", "12 µs"), (5, "ns", "5 ns"),
    (42, "s", "42 s"), (252, "s", "4 min 12 s"), (240, "s", "4 min"),
    (7500, "s", "2 h 5 min"), (7200, "s", "2 h"), (86399.9, "s", "1 day"),
    (3.2, "d", "3.2 days"), (1, "d", "1 day"), (45, "d", "45 days"), (729, "d", "729 days"),
    (2.4 * 365.25, "d", "2.4 years"), (30 * 365.25, "d", "30 years"),
    (-252, "s", "-4 min 12 s"), (-3.2, "d", "-3.2 days"),
    (5, "parsecs", "5 parsecs"), (5, "", "5"), (INF, "s", DASH),
])
def test_duration(value: float | None, unit: str, expected: str) -> None:
    assert fmt.duration(value, unit) == expected


def test_axis_value() -> None:
    assert fmt.axis_value(1284, "number") == "1,284"
    assert fmt.axis_value(19360, "date", "d") == "3 Jan 2023"
    assert fmt.axis_value(19360, "date", "d", span=400) == "3 Jan 2023"
    assert fmt.axis_value(19360.5, "date", "d", span=1) == "3 Jan 2023 12:00"
    assert fmt.axis_value(1672754700, "date", "s", span=3600) == "3 Jan 2023 14:05"
    assert fmt.axis_value(252, "duration", "s") == "4 min 12 s"
    assert fmt.axis_value(0.042, "share") == "4.2%"
    assert fmt.axis_value(1284, "widgets") == "1,284"
    assert fmt.axis_value(None, "date", "d") == DASH
    assert fmt.axis_value(19360, "date", "d", span=NAN) == "3 Jan 2023"


def test_words() -> None:
    assert fmt.plural(1, "column") == "1 column"
    assert fmt.plural(3, "column") == "3 columns"
    assert fmt.plural(0, "category", "categories") == "0 categories"
    assert fmt.plural(1200, "row") == "1,200 rows"
    assert fmt.join([]) == ""
    assert fmt.join(["A"]) == "A"
    assert fmt.join(["A", "B"]) == "A and B"
    assert fmt.join(["A", "B", "C"]) == "A, B and C"
    assert fmt.join(list("ABCDEFG")) == "A, B, C and 4 more"
    assert fmt.join(list("ABCD"), limit=4) == "A, B, C and D"
    assert fmt.truncate("abcdefgh", 5) == "abcd…"
    assert fmt.truncate("abc", 5) == "abc"
    assert fmt.truncate("abc", 0) == ""
    assert fmt.truncate("abc", 1) == "…"
    assert len(fmt.truncate("x" * 500, 18)) == 18
    assert fmt.anchor("col", 12) == "col-12"


@pytest.mark.parametrize(("func", "arg", "expected"), [
    (fmt.type_label, "continuous", "decimal number"),
    (fmt.type_label, "discrete", "whole number"),
    (fmt.type_label, "categorical", "category"),
    (fmt.type_label, "boolean", "yes / no"),
    (fmt.type_label, "datetime", "date and time"),
    (fmt.type_label, "string", "structured text"),
    (fmt.type_label, "text", "free text"),
    (fmt.type_label, "hyperreal", "hyperreal"),
    (fmt.type_label, "", "not recorded"),
    (fmt.type_label, None, "not recorded"),
    (fmt.model_label, "mixed", "point masses and a curve"),
    (fmt.model_label, "empirical", "stored quantiles"),
    (fmt.model_label, "discrete_empirical", "stored values"),
    (fmt.model_label, "categorical", "stored frequencies"),
    (fmt.model_label, "summary", "mean and spread only"),
    (fmt.model_label, "negbinom", "negative binomial"),
    (fmt.model_label, "lognormal", "log-normal"),
    (fmt.model_label, "beta_prime", "beta_prime"),
    (fmt.model_label, None, "not recorded"),
    (fmt.handling_label, "excluded", "left out"),
    (fmt.handling_label, "pseudonym", "stand-in tokens"),
    (fmt.handling_label, "teleported", "teleported"),
    (fmt.measure_label, "spearman", "rank correlation"),
    (fmt.measure_label, "cramers_v", "Cramér's V"),
    (fmt.measure_label, "correlation_ratio", "correlation ratio"),
    (fmt.measure_label, "psychic", "psychic"),
    (fmt.joint_label, "gaussian_copula", "Gaussian copula"),
    (fmt.joint_label, "quantum_copula", "quantum_copula"),
    (fmt.joint_label, None, "not recorded"),
])
def test_labels(func, arg, expected) -> None:  # type: ignore[no-untyped-def]
    assert func(arg) == expected


def test_type_and_model_label_options() -> None:
    assert fmt.type_label("datetime", is_date=True) == "date"
    assert fmt.type_label("categorical", is_date=True) == "category"
    assert fmt.model_label("mixed", "lognormal") == "point masses and a log-normal curve"
    assert fmt.model_label("mixed", "empirical") == "point masses and a curve"


def test_nothing_returns_nan_or_inf() -> None:
    for x in (NAN, INF, -INF, None, 1e308, -1e308, 5e-324):
        for out in (fmt.number(x), fmt.count(x), fmt.share(x), fmt.date(x, "s"),
                    fmt.duration(x, "s"), fmt.axis_value(x, "date", "ns")):
            assert "nan" not in out.lower() and "inf" not in out.lower()
