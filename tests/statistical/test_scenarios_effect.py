"""Statistical effect of scenario operations (M26 acceptance).

* shift(+10% of the mean) on an income-like column moves its mean by 10% +- 1.5% while the
  Spearman correlations with the other columns stay within 0.03;
* merge with weights (0.3, 0.7) yields component proportions within +- 2%.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.scenarios import merge, mutate

N = 20_000


def _population(seed: int, n: int = 3000) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    income = np.exp(10.3 + 0.6 * z)
    debt = income * np.exp(rng.normal(-1.0, 0.4, n))
    age = 25 + 30 * (1 / (1 + np.exp(-(0.7 * z + 0.7 * rng.normal(size=n)))))
    region = np.where(z + rng.normal(size=n) > 0, "north", "south")
    return pl.DataFrame({"income": income, "debt": debt, "age": age,
                         "children": rng.poisson(1.5, n), "region": region})


def _spearman(df: pl.DataFrame, a: str, b: str) -> float:
    x = df.select(pl.col(a).cast(pl.Float64), pl.col(b).cast(pl.Float64)).drop_nulls()
    return float(x.select(pl.corr(a, b, method="spearman")).item())


def test_shift_ten_percent_moves_mean_and_keeps_rank_dependence():
    fp = Profiler(seed=0).fit(_population(0))
    base = Generator(fp).generate(N, seed=21)
    mean0 = float(base["income"].mean())
    r = mutate(fp, shift={"income": 0.10 * mean0}, n_sample=N, seed=1)
    assert r.infeasible == []
    new = Generator(r.fingerprint).generate(N, seed=99)
    base2 = Generator(fp).generate(N, seed=99)
    rel = float(new["income"].mean()) / float(base2["income"].mean()) - 1.0
    assert rel == pytest.approx(0.10, abs=0.015)
    numeric = ["debt", "age", "children"]
    for other in numeric:
        s0 = _spearman(base2, "income", other)
        s1 = _spearman(new, "income", other)
        assert abs(s1 - s0) <= 0.03, (other, s0, s1)
    # a categorical partner (region coded 0/1)
    code = pl.col("region") == "north"
    s0 = _spearman(base2.with_columns(code.alias("north")), "income", "north")
    s1 = _spearman(new.with_columns(code.alias("north")), "income", "north")
    assert abs(s1 - s0) <= 0.03


def test_merge_component_proportions():
    def src(seed: int, mu: float) -> pl.DataFrame:
        rng = np.random.default_rng(seed)
        n = 2000
        x = rng.normal(mu, 1.0, n)
        return pl.DataFrame({"x": x, "y": x + rng.normal(0, 1, n),
                             "label": rng.choice(["p", "q"], n)})

    a = Profiler(seed=0).fit(src(1, 0.0))
    b = Profiler(seed=0).fit(src(2, 20.0))
    m = merge([a, b], [0.3, 0.7], n_sample=5000, seed=0)
    out = Generator(m).generate(N, seed=5)
    share_a = float((out["x"] < 10).mean())
    assert share_a == pytest.approx(0.3, abs=0.02)
    assert 1.0 - share_a == pytest.approx(0.7, abs=0.02)
