"""The internal ``Profiler._fit(units=...)`` of a panel fill (ADR-0030, plan step 4): the fit
counts the given units through the support layer of ADR-0029 at every level whose minimum is
above 1, whatever the level counts otherwise; and a fit with conditioning columns skips the
simulations that draw from the model without its inputs (ruling 4)."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import polars as pl
import pytest

from ectype.errors import ProfilingError
from ectype.profiler import Profiler


def _frame(n_ent: int = 30, n_rows: int = 20, seed: int = 0) -> tuple[pl.DataFrame, np.ndarray]:
    """``n_ent`` entities of ``n_rows`` rows; entity 0 alone holds the label ``solo``."""
    rng = np.random.default_rng(seed)
    e = np.repeat(np.arange(n_ent), n_rows)
    kind = np.where(e == 0, "solo", np.where(rng.random(e.size) < 0.5, "a", "b"))
    y = np.round(rng.lognormal(3 + 0.1 * (e % 5), 0.3, e.size), 1)
    return pl.DataFrame({"kind": kind, "y": y}), e


def _labels(fp) -> set[str]:
    spec = fp.manifest.model.marginals["kind"]
    return set(np.asarray(fp.arrays.get(spec.arrays["labels"])).astype(str).tolist())


def _fit(policy: str, df: pl.DataFrame, units: np.ndarray | None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Profiler(policy=policy, seed=1, suggest_temporal=False, effort="fast",
                        quality="off")._fit(df, units=units)


def test_rows_are_counted_without_units() -> None:
    df, _ = _frame()
    assert "solo" in _labels(_fit("standard", df, None))


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_units_are_counted_at_standard_and_strict(policy: str) -> None:
    df, e = _frame()
    fp = _fit(policy, df, e)
    assert "solo" not in _labels(fp)
    rec = fp.manifest.diagnostics["privacy_unit"]
    assert rec["source"] == "confirmed panel" and rec["units"] == 30


def test_research_counts_rows_with_units() -> None:
    df, e = _frame()
    assert "solo" in _labels(_fit("research", df, e))


def test_units_need_one_code_per_row() -> None:
    df, e = _frame()
    with pytest.raises(ProfilingError, match="one code per row"):
        _fit("standard", df, e[:-1])


def _weekday_frame(n: int = 3000, seed: int = 0) -> pl.DataFrame:
    """A date column on weekdays only (a weekly calendar), a conditioning input ``c`` and a
    row column ``y``."""
    rng = np.random.default_rng(seed)
    days = [dt.date(2023, 1, 2) + dt.timedelta(days=int(d)) for d in rng.integers(0, 700, n)]
    days = [d if d.weekday() < 5 else d - dt.timedelta(days=d.weekday() - 4) for d in days]
    c = rng.integers(0, 5, n)
    return pl.DataFrame({"c": c, "day": days, "y": np.round(rng.normal(10 + c, 1.0), 2)})


def test_a_conditioning_fit_skips_the_calendar_kernels() -> None:
    df = _weekday_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = Profiler(seed=1, suggest_temporal=False, joint="chain_copula",
                         quality="off").fit(df)
        given = Profiler(seed=1, suggest_temporal=False, joint="chain_copula",
                         quality="off")._fit(df, conditioning=["c"])
    assert plain.manifest.model.calendars           # (the fixture has a weekly calendar)
    assert not given.manifest.model.calendars


def _scores_frame(n_ent: int = 40, n_rows: int = 30, seed: int = 0) -> pl.DataFrame:
    """A row frame whose ``s`` is one normal score per entity (a block of identical rows),
    as a fill gives a level through the entity component's marginal (ADR-0030, ruling of
    2026-11-28), and a row column ``y`` that depends on it."""
    rng = np.random.default_rng(seed)
    s = rng.standard_normal(n_ent)
    e = np.repeat(np.arange(n_ent), n_rows)
    y = np.round(np.exp(1 + 0.5 * s[e] + rng.normal(0, 0.2, e.size)), 2)
    return pl.DataFrame({"s": s[e], "y": y}), s


def test_a_score_column_stores_nothing_of_its_values() -> None:
    df, s = _scores_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = Profiler(seed=1, suggest_temporal=False, joint="chain_copula", quality="off",
                      effort="fast")._fit(df, conditioning=["s"], scores=["s"],
                                          units=np.repeat(np.arange(40), 30))
    spec = fp.manifest.model.marginals["s"]
    assert spec.kind == "summary"
    assert (spec.params["loc"], spec.params["scale"]) == (0.0, 1.0)
    col = next(c for c in fp.manifest.columns if c.name == "s")
    assert col.min_value is None and col.max_value is None
    # (no stored float is one entity's score, in double or in single precision)
    values = {float(v) for v in s} | {float(np.float32(v)) for v in s}
    stored = [float(x) for a in fp.arrays.as_dict().values() if a.dtype.kind == "f"
              for x in np.asarray(a).ravel()]
    assert not [x for x in stored if x in values]


def test_scores_must_be_conditioning_columns() -> None:
    df, _ = _scores_frame()
    with pytest.raises(ProfilingError, match="score"):
        Profiler(seed=1, suggest_temporal=False, joint="chain_copula", quality="off",
                 effort="fast")._fit(df, scores=["s"])
