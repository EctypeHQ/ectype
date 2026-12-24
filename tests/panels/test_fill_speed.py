"""Generation time of the fill (fourth round, item 2): the work per draw of a block.

A draw of a block (and every redraw of the rows that break a rule) goes through the
encoder's decode, the fill's finishing of the rows and the rule check. On a weekly panel of
360 entities with three ordering rules that is about 2,300 draws, and each small polars
operation that runs as a one-column query costs about 0.1 ms; before this change a draw ran
about 97 of them (60,000 rows: about 58 s). The values do not change: the generated frames
of the fabricated panels are equal before and after (``internal/measurements/0.4-panel-fill/
RESULTS.md``, the hashes). This test counts the eager queries per draw, which does not depend
on the machine's load."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.temporal.fill import FillModel


def census_panel(n_ent: int = 40, n_weeks: int = 40, seed: int = 0) -> pl.DataFrame:
    """Whole-number capacities and what is free of them (``x_free <= x``), two attributes."""
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_ent):
        beds = int(rng.integers(40, 200))
        slots = int(rng.integers(10, 40)) if e % 3 == 0 else 0
        for k in range(n_weeks):
            if rng.random() < 0.05:
                beds += int(rng.integers(-2, 3))
            rows.append((f"F{e:03d}", dt.date(2023, 1, 7) + dt.timedelta(weeks=k),
                         f"C{e % 12}", f"O{e % 3}", beds, int(rng.binomial(beds, 0.1)),
                         slots, int(rng.binomial(slots, 0.3))))
    return pl.DataFrame(rows, orient="row", schema={
        "entity": pl.String, "week": pl.Date, "county": pl.String, "office": pl.String,
        "beds": pl.Int64, "beds_free": pl.Int64, "slots": pl.Int64, "slots_free": pl.Int64})


@pytest.fixture(scope="module")
def census_fp() -> ectype.Fingerprint:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ectype.Profiler(seed=1, effort="fast", suggest_temporal=False, temporal={
            "time_col": "week", "entity_col": "entity",
            "value_cols": ["beds", "beds_free", "slots", "slots_free"],
            "attributes": ["county", "office"], "model": "fill"}).fit(census_panel())


def test_a_draw_runs_few_eager_queries(census_fp: ectype.Fingerprint,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    queries = draws = 0
    collect = pl.LazyFrame._collect_eager
    finish = FillModel._finish_rows

    def counted_collect(self, *a, **k):  # type: ignore[no-untyped-def]
        nonlocal queries
        queries += 1
        return collect(self, *a, **k)

    def counted_finish(self, *a, **k):  # type: ignore[no-untyped-def]
        nonlocal draws
        draws += 1
        return finish(self, *a, **k)

    monkeypatch.setattr(pl.LazyFrame, "_collect_eager", counted_collect)
    monkeypatch.setattr(FillModel, "_finish_rows", counted_finish)
    out = ectype.generate_temporal(census_fp, seed=0)
    assert out.height > 0 and draws >= 40
    assert queries / draws <= 25, (queries, draws)


def test_a_component_fit_without_targets_has_the_same_model() -> None:
    """The fill's components store neither targets nor diagnostics: ``_fit(targets=False)``
    skips measuring them (about half of a small panel's fit) and fits the same model."""
    df = census_panel(n_ent=30, n_weeks=20).drop("entity", "week")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = ectype.Profiler(seed=1, effort="fast", suggest_temporal=False,
                               quality="off")._fit(df)
        bare = ectype.Profiler(seed=1, effort="fast", suggest_temporal=False,
                               quality="off")._fit(df, targets=False)
    assert full.calibration.targets and not bare.calibration.targets
    assert bare.manifest.model == full.manifest.model
    assert bare.manifest.columns == full.manifest.columns
    assert bare.manifest.constraints == full.manifest.constraints
