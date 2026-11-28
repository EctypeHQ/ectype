"""Features of format 0.5.0 may not appear in a manifest that declares an older version.

A reader of format 0.4 reads a file that declares 0.4.0 strictly: a field it does not know is
an error, and a kind or mode it does not know is refused when the file is compiled. A
manifest that declares 0.4.0 and uses a feature of 0.5.0 is therefore mislabelled, and
``Manifest._features_need_their_version`` rejects it, naming the feature and the version. The
same manifest declaring 0.5.0 loads.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from ectype._version import FORMAT_VERSION
from ectype.fingerprint.schema import Manifest


def _base() -> dict[str, Any]:
    return {
        "fingerprint_version": "0.5.0",
        "dataset": {"name": "gates", "source_records": 100, "source_columns": 4},
        "columns": [
            {"name": "lat", "logical_type": "continuous", "physical_dtype": "Float64"},
            {"name": "lon", "logical_type": "continuous", "physical_dtype": "Float64"},
            {"name": "seen", "logical_type": "datetime", "physical_dtype": "Datetime(us)"},
            {"name": "day", "logical_type": "datetime", "physical_dtype": "Int64",
             "is_date": True, "datetime_unit": "d", "pattern": "%Y%m%d"},
        ],
        "disclosure_policy": {},
        "targets": {"seal_hash": "0" * 64},
    }


def _coordinates(m: dict[str, Any]) -> None:
    m["model"] = {"coordinates": [{"latitude": "lat", "longitude": "lon",
                                   "latent": "__place__lat"}]}


def _intraday(m: dict[str, Any]) -> None:
    m["model"] = {"intraday": [{"column": "seen", "step": 60_000_000}]}


def _stand_ins(m: dict[str, Any]) -> None:
    m["model"] = {"stand_ins": {"lat": {"kind": "rare_pool", "params": {"style": "indexed"}}}}


def _date_numbers(m: dict[str, Any]) -> None:
    m["model"] = {"date_numbers": ["day"]}


def _copy(m: dict[str, Any]) -> None:
    m["model"] = {"transforms": [{"kind": "copy", "target": "lon", "inputs": ["lat"],
                                  "params": {"latent": "__copy__lon"}}]}


def _ratio(m: dict[str, Any]) -> None:
    m["model"] = {"sums": [{"total": "lat", "parts": ["lon"], "mode": "ratio",
                            "latents": ["__ratio__lon"]}]}


def _panel_format_2(m: dict[str, Any]) -> None:
    m["temporal"] = {"kind": "panel", "format": 2, "enabled": True}


GATES: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
    "coordinates": (_coordinates, "model.coordinates requires fingerprint_version >= 0.5"),
    "intraday": (_intraday, "model.intraday requires fingerprint_version >= 0.5"),
    "stand_ins": (_stand_ins, "model.stand_ins requires fingerprint_version >= 0.5"),
    "date_numbers": (_date_numbers, "model.date_numbers requires fingerprint_version >= 0.5"),
    "copy": (_copy, "a copy transform requires fingerprint_version >= 0.5"),
    "ratio": (_ratio, "a sum of mode 'ratio' requires fingerprint_version >= 0.5"),
    "panel_format_2": (_panel_format_2,
                       "a panel section of format 2 requires fingerprint_version >= 0.5"),
}


def test_the_engine_writes_format_0_5():
    assert FORMAT_VERSION == "0.5.0"
    assert Manifest.model_validate(_base()).fingerprint_version == "0.5.0"


@pytest.mark.parametrize("feature", sorted(GATES))
def test_a_feature_of_0_5_is_refused_in_a_manifest_that_declares_0_4(feature):
    add, message = GATES[feature]
    raw = _base()
    add(raw)
    raw["fingerprint_version"] = "0.4.0"
    with pytest.raises(ValueError, match=message) as err:
        Manifest.model_validate(raw)
    assert "the manifest declares 0.4.0" in str(err.value)


@pytest.mark.parametrize("feature", sorted(GATES))
def test_the_same_manifest_declaring_0_5_loads(feature):
    add, _ = GATES[feature]
    raw = _base()
    add(raw)
    Manifest.model_validate(raw)


def test_features_that_0_4_already_had_still_load_as_0_4():
    raw = _base()
    raw["fingerprint_version"] = "0.4.0"
    raw["model"] = {"transforms": [{"kind": "difference", "target": "lon", "inputs": ["lat"],
                                    "params": {"latent": "__delta__lon", "sign": 1}}],
                    "sums": [{"total": "lat", "parts": ["lon"], "mode": "split"}]}
    raw["temporal"] = {"kind": "panel", "format": 1, "enabled": True}
    Manifest.model_validate(raw)
