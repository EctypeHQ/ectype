"""A disclosure policy of one's own (no level's name) with a panel."""

from __future__ import annotations

from panel_tables import retail_panel

import ectype
from ectype.fingerprint import disclosure as D


def test_a_custom_policy_fits_a_panel() -> None:
    """A policy of one's own has no name to look up (0.3.3 raised PolicyError here while it
    wrote the panel's description)."""
    pol = D.resolve_policy("standard").model_copy(update={"profile": "custom"})
    fp = ectype.Profiler(policy=pol, effort="fast", seed=1, quality="off",
                         temporal={"time_col": "week", "entity_col": "store",
                                   "value_cols": ["traffic", "traffic_days"]}).fit(retail_panel(0))
    text = " ".join(fp.manifest.temporal.model_dump()["description"])
    assert "disclosure policy (custom)" in text         # (its name, not all of its numbers)
