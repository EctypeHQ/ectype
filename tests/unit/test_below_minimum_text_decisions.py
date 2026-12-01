"""Two decisions about a text column that one row could make (ADR-0031, R2 and R5), probed as
plant against control.

1. Free text: a column of many labels is "free text, excluded" when the mean length of its
   values is above ``TEXT_MEAN_LENGTH``; the mean is a magnitude (R5), so one very long value
   must not flip it.
2. Fixed-width digit codes: all-digit strings of one width are a category code when some are
   written with a leading zero; one such value must not make the column a code (R2, the
   presence of a zero-led value needs ``m`` rows).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import POLICIES, assert_plant_is_control, fit, ks, minimum, rand_rows

N = 1000


def _codes(seed: int, n: int, width: int) -> list[str]:
    r = np.random.default_rng(seed)
    alphabet = "ABCDEFGHJK0123456789"
    return ["".join(alphabet[int(i)] for i in r.integers(0, len(alphabet), width))
            for _ in range(n)]


def _labels_frame(values: list[str]) -> pl.DataFrame:
    return pl.DataFrame({"field": values, "x": np.random.default_rng(3).normal(0, 1, len(values))})


def _long_text(k: int, length: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """500 distinct 24-character codes, each twice (many labels, not an identifier, mean
    length 24): ``k`` rows replaced by one very long value each in the plant, by other codes
    of the usual length in the control."""
    base = _codes(21, N // 2, 24)
    base = base + base
    plant, control = list(base), list(base)
    for j, i in enumerate(rand_rows(N, k)):
        plant[int(i)] = "Z" * length + str(j)
        control[int(i)] = _codes(100 + j, 1, 24)[0]
    return _labels_frame(plant), _labels_frame(control)


def _col(fp):
    return fp.manifest.columns[0]


@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICIES for k in ks(p)])
def test_one_very_long_value_does_not_make_free_text(policy, k):
    plant, control = _long_text(k, 20_000)
    fc = assert_plant_is_control(policy, plant, control)
    assert _col(fc).logical_type.value == "string" and _col(fc).role.value == "excluded"


@pytest.mark.parametrize("policy", POLICIES)
def test_many_long_values_make_free_text(policy):
    """Counter-test: a third of the rows long (far more than ``2 m``) make free text."""
    plant, _ = _long_text(N // 3, 40)
    assert _col(fit(policy, plant)).logical_type.value == "text"


def test_research_reads_the_raw_mean_as_before():
    plant, control = _long_text(1, 20_000)
    assert _col(fit("research", plant)).logical_type.value == "text"
    assert _col(fit("research", control)).logical_type.value == "string"


# ----------------- fixed-width digit codes and one zero-led value

def _digits(k: int, zero_led: bool = True) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Five-digit numbers written as text (300 values from 20000, each about three times: not
    an identifier), none zero-led; ``k`` rows written with a leading zero in the plant ("0"
    and four digits) and as five-digit numbers below the others in the control (both the
    ``k`` lowest values, which a magnitude reads by rank only)."""
    r = np.random.default_rng(8)
    base = [str(int(v)) for v in r.integers(20_000, 20_300, N)]
    plant, control = list(base), list(base)
    for j, i in enumerate(rand_rows(N, k)):
        plant[int(i)] = f"0{1000 + 7 * j:04d}"
        control[int(i)] = str(10_000 + 7 * j)
    return _labels_frame(plant), _labels_frame(control)


@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICIES for k in ks(p)])
def test_one_zero_led_value_does_not_make_a_code(policy, k):
    plant, control = _digits(k)
    fc = assert_plant_is_control(policy, plant, control)
    assert _col(fc).logical_type.value != "categorical"


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_zero_led_values_make_a_code(policy):
    plant, _ = _digits(2 * minimum(policy))
    assert _col(fit(policy, plant)).logical_type.value == "categorical"


def test_research_one_zero_led_value_makes_a_code_as_before():
    plant, control = _digits(1)
    assert _col(fit("research", plant)).logical_type.value == "categorical"
    assert _col(fit("research", control)).logical_type.value != "categorical"
