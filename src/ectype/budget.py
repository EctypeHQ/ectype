"""The fit budget: what a default fit promises about time, and what it does on a table beyond
that promise (ADR-0024).

A fit is limited by counts, never by seconds: whether a limit applies depends on the number of
rows, the number of columns and ``effort`` only, and the sample it takes on the rows' values and
the seed; neither depends on the machine, its load or the number of threads (for when two fits
store the same, see the guide's reproducibility contract). The seconds are an *estimate*
(:func:`estimate_seconds`), used to tell the user what to expect and never to decide anything.

The one limit this module adds is on rows. A table with more rows than the effort level's
``row_limit`` (:data:`ROW_LIMITS`) is fitted on a sample of ``row_limit`` of its rows. The
column types, the reference keys (group sizes), the pseudonym tokens, the identifiers and the
constants are still learned from every row; every statistic after them (structure,
marginals, encoding, the joint model, targets) from the sample. The sample does not depend on
the order of the rows: a row is kept when a seeded hash of its values is among the
``row_limit`` smallest, and the kept rows are put in the order of that hash
(:func:`sample_rows`). The chain copula's own work budget (ADR-0015) still applies within the
sample.

Every limit applied is a sentence in ``manifest.diagnostics["budget"]["notes"]``; a fit
within the budget records the budget and no note.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ectype.rng import stream

#: the most rows a fit at each effort level learns its statistics from (``None``: all)
ROW_LIMITS: dict[str, int | None] = {
    "fast": 200_000,
    "balanced": 500_000,
    "best": None,
}

#: The cost model of :func:`estimate_seconds`, fitted to the stage times of ADR-0024 on its
#: reference machine (seconds; ``rows`` are the rows a stage sees, ``columns`` the table's):
#: the stages that read every row cost ``FULL_ROWS`` per row and column; the statistics
#: learned from the budget's rows ``SAMPLED`` per row and column plus ``PER_PAIR`` per pair of
#: columns; the chain copula ``SECONDS_PER_PASS`` per pass of its work budget (ADR-0015) plus
#: ``PER_LATENT`` per latent column; the Gaussian copula ``PER_LATENT_FAST`` per latent
#: column. Reading the table is not included: it depends on the file format and the disk.
FULL_ROWS = 1.0e-7
SAMPLED = 1.2e-5
PER_PAIR = 2.4e-3
SECONDS_PER_PASS = 2.0e-7
PER_LATENT = 0.2
PER_LATENT_FAST = 0.05
#: latent columns per column of a table (missing-value indicators and hidden columns), as
#: measured on the tables of ADR-0015 (1.0 to 1.6)
LATENT_PER_COLUMN = 1.15


def row_limit(effort: str) -> int | None:
    """The most rows a fit at ``effort`` learns its statistics from (``None``: every row)."""
    if effort not in ROW_LIMITS:
        raise ValueError(f"effort must be one of {list(ROW_LIMITS)}, got {effort!r}")
    return ROW_LIMITS[effort]


@dataclass
class FitBudget:
    """What the budget decides for one fit, from its size and effort level alone."""

    effort: str
    source_rows: int
    columns: int
    row_limit: int | None
    fit_rows: int
    notes: list[str] = field(default_factory=list)

    @property
    def limited(self) -> bool:
        return self.fit_rows < self.source_rows

    def record(self) -> dict[str, Any]:
        """``manifest.diagnostics["budget"]``."""
        return {"effort": self.effort, "row_limit": self.row_limit,
                "source_rows": int(self.source_rows), "fit_rows": int(self.fit_rows),
                "sample": "simple random sample: the rows with the smallest seeded hash of "
                          "their values and occurrence number among equal rows, in hash order"
                          if self.limited else None,
                "notes": list(self.notes)}


def plan(rows: int, columns: int, effort: str, *, limit: int | None | str = "default"
         ) -> FitBudget:
    """The budget of a fit to ``rows`` x ``columns`` at ``effort``. ``limit`` overrides the
    level's row limit (``None``: no limit)."""
    lim = row_limit(effort) if limit == "default" else (None if limit is None else int(limit))
    if lim is not None and lim < 2:
        raise ValueError(f"the row limit must be at least 2, got {lim}")
    rows, columns = int(rows), int(columns)
    fit_rows = rows if lim is None else min(rows, lim)
    b = FitBudget(effort, rows, columns, lim, fit_rows)
    if b.limited:
        why = (f"the row limit of effort={effort!r}" if limit == "default"
               else "the row_limit given")
        b.notes.append(
            f"fitted on {fit_rows:,} of the {rows:,} rows ({why}): a simple random sample, "
            f"chosen by a seeded hash of each row's values and its occurrence among equal rows. "
            f"Column types, reference keys, pseudonyms, "
            f"identifiers and constants are learned from every row; every other statistic "
            f"from the sample. effort='best' or row_limit=None uses every row (ADR-0024)")
    return b


def sample_rows(df: pl.DataFrame, k: int, seed: int) -> pl.DataFrame:
    """A simple random sample of ``k`` rows of ``df`` (without replacement), in a random order,
    that depends on the rows' values and the seed only.

    Each row gets a key: a seeded hash of its values combined with its occurrence number
    among the rows with the same values (the first copy of a value is 0, the next 1, ...).
    The ``k`` rows with the smallest keys are kept, in the order of the keys. Copies of a
    repeated row get different keys, so each copy is kept or left out on its own: a value
    held by 30% of the rows is about 30% of the sample. The set of (values, occurrence)
    pairs is the same however the rows are ordered, and so are the keys, so neither the
    choice nor the order depends on the order of the rows or on the number of threads
    (which copy of a repeated row is the j-th one makes no difference: they are equal). Two
    rows whose keys collide (about one chance in ``2**65 / n**2`` for ``n`` rows) keep
    their relative order from ``df``."""
    if k >= df.height:
        return df
    return df[sample_index(df, k, seed)]


def sample_index(df: pl.DataFrame, k: int, seed: int) -> np.ndarray:
    """The positions of the rows :func:`sample_rows` keeps, in its order (every position
    when ``k`` is at least the number of rows). The support layer (ADR-0029) takes the units
    of the same rows."""
    if k >= df.height:
        return np.arange(df.height)
    s1, s2 = (int(x) for x in stream(seed, "budget", "rows").integers(0, 2**62, size=2))
    h = df.hash_rows(seed=s1)
    occurrence = pl.DataFrame({"h": h}).select(
        "h", j=pl.int_range(pl.len(), dtype=pl.UInt64).over("h"))
    key = occurrence.hash_rows(seed=s2)
    return key.arg_sort()[:k].to_numpy()


def estimate_seconds(rows: int, columns: int, effort: str = "balanced",
                     joint: str | None = None, *, row_limit: int | None | str = "default"
                     ) -> float:
    """Seconds a fit of ``rows`` x ``columns`` is expected to take on the reference machine of
    ADR-0024 (6 threads of a 20-thread desktop), reading the table not included. An estimate
    for telling the user, within about a factor of two on the tables measured; it is never
    used to decide anything. ``joint`` is the model named (``None``: the effort level's)."""
    from ectype.models.chain import DEFAULT_WORK_BUDGET, plan_work

    rows, columns = max(int(rows), 0), max(int(columns), 0)
    fit_rows = plan(rows, columns, effort, limit=row_limit).fit_rows if rows >= 2 else rows
    pairs = columns * (columns - 1) / 2
    seconds = FULL_ROWS * rows * columns + SAMPLED * fit_rows * columns + PER_PAIR * pairs
    latent = int(math.ceil(columns * LATENT_PER_COLUMN))
    model = joint or ("gaussian_copula" if effort == "fast" else "chain_copula")
    if model == "chain_copula":
        budget = None if effort == "best" else DEFAULT_WORK_BUDGET
        work = plan_work(fit_rows, latent, budget)
        passes = float(work["expected"]) if not budget else min(float(work["expected"]),
                                                                 float(budget))
        seconds += passes * SECONDS_PER_PASS + PER_LATENT * latent
    else:
        seconds += PER_LATENT_FAST * latent
    return float(seconds)


#: what a progress callback receives
@dataclass(frozen=True)
class FitProgress:
    """One step of a fit, for a progress display (``Profiler(progress=...)``).

    ``stage`` names the step that starts now (``"done"`` at the end), ``index`` counts the
    steps from 1 to ``stages``, ``elapsed`` is the seconds since the fit started and
    ``estimate`` the seconds the whole fit is expected to take on the reference machine
    (:func:`estimate_seconds`; 0 until the size of the table is known). ``rows``, ``columns``
    and ``fit_rows`` describe the table and the rows its statistics are learned from."""

    stage: str
    index: int
    stages: int
    elapsed: float
    estimate: float
    rows: int = 0
    columns: int = 0
    fit_rows: int = 0


ProgressCallback = Callable[[FitProgress], None]

__all__ = ["ROW_LIMITS", "FitBudget", "FitProgress", "ProgressCallback", "estimate_seconds",
           "plan", "row_limit", "sample_rows"]
