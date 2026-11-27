"""Known-process synthetic datasets (design doc section 10.2).

``SUITE[name](n_rows, seed) -> (df, ground_truth)``. Every generator is a pure function of its
arguments: randomness comes from ``ectype.rng.stream(seed, "benchmarks", name)``.
``ground_truth`` records the generating parameters (distributions, correlation matrices, mixture
weights, missingness models, rules) so that recovery can be measured, not just similarity. It
is JSON-serialisable except where noted (``mixture`` also returns the latent labels as a numpy
array under ``"labels"``).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import numpy as np
import polars as pl
from scipy import special, stats

from ectype.rng import stream

Generator = Callable[[int, int], tuple[pl.DataFrame, dict]]
SUITE: dict[str, Generator] = {}

SMALL_TABLE_MAX_ROWS = 1500
_EPOCH = dt.date(1970, 1, 1)


def _register(name: str) -> Callable[[Generator], Generator]:
    def deco(fn: Generator) -> Generator:
        def wrapped(n_rows: int, seed: int) -> tuple[pl.DataFrame, dict]:
            if n_rows < 1:
                raise ValueError("n_rows must be >= 1")
            df, gt = fn(int(n_rows), int(seed))
            gt = {"name": name, "seed": int(seed), "n_rows": df.height, **gt}
            return df, gt

        wrapped.__name__ = fn.__name__
        wrapped.__doc__ = fn.__doc__
        SUITE[name] = wrapped
        return wrapped

    return deco


def _rng(name: str, seed: int) -> np.random.Generator:
    return stream(seed, "benchmarks", name)


def _correlated_normals(rng: np.random.Generator, corr: np.ndarray, n: int) -> np.ndarray:
    chol = np.linalg.cholesky(corr)
    return rng.standard_normal((n, corr.shape[0])) @ chol.T


def _days_to_date(days: np.ndarray) -> pl.Series:
    return pl.Series(np.rint(days).astype(np.int64)).cast(pl.Int32).cast(pl.Date)


def _date_days(d: dt.date) -> int:
    return (d - _EPOCH).days


# ------------------------------------------------------------------------------------------------


@_register("independent")
def independent(n: int, seed: int) -> tuple[pl.DataFrame, dict]:
    """Mutually independent columns with assorted marginals."""
    rng = _rng("independent", seed)
    cats, probs = ["red", "green", "blue", "black"], [0.4, 0.3, 0.2, 0.1]
    df = pl.DataFrame({
        "normal": rng.normal(10.0, 2.0, n),
        "lognormal": rng.lognormal(1.0, 0.5, n),
        "uniform": rng.uniform(-1.0, 1.0, n),
        "exponential": rng.exponential(3.0, n),
        "poisson": rng.poisson(4.0, n).astype(np.int64),
        "category": np.asarray(cats)[rng.choice(len(cats), n, p=probs)],
        "flag": rng.random(n) < 0.3,
    })
    gt = {
        "marginals": {
            "normal": {"dist": "normal", "mean": 10.0, "std": 2.0},
            "lognormal": {"dist": "lognormal", "mu": 1.0, "sigma": 0.5},
            "uniform": {"dist": "uniform", "low": -1.0, "high": 1.0},
            "exponential": {"dist": "exponential", "scale": 3.0},
            "poisson": {"dist": "poisson", "lam": 4.0},
            "category": {"dist": "categorical", "categories": cats, "probs": probs},
            "flag": {"dist": "bernoulli", "p": 0.3},
        },
        "dependence": "none",
        "correlation": np.eye(7).tolist(),
    }
    return df, gt


@_register("anscombe")
def anscombe(n: int, seed: int) -> tuple[pl.DataFrame, dict]:
    """Four (x, y) pairs with Anscombe-like matching summary statistics but different structure:
    linear + noise, exact quadratic, exact line with outliers, and a single-leverage-point design.
    """
    rng = _rng("anscombe", seed)
    mean_x, sd_x = 9.0, np.sqrt(11.0)
    noise_sd = 1.175  # gives corr(x1, y1) ~ 0.816 as in Anscombe's quartet
    quad = (-0.1267, 2.7808, -5.9957)  # least-squares quadratic through Anscombe's set II
    outlier_frac, outlier_shift = 0.02, 4.0
    lev_frac, x4_base, x4_lev, y4_lev = 0.02, 8.0, 19.0, 12.5

    x1 = rng.normal(mean_x, sd_x, n)
    y1 = 3.0 + 0.5 * x1 + rng.normal(0.0, noise_sd, n)
    x2 = rng.normal(mean_x, sd_x, n)
    y2 = quad[0] * x2**2 + quad[1] * x2 + quad[2]
    x3 = rng.normal(mean_x, sd_x, n)
    is_out = rng.random(n) < outlier_frac
    y3 = 3.0 + 0.5 * x3 + np.where(is_out, outlier_shift, 0.0)
    is_lev = rng.random(n) < lev_frac
    x4 = np.where(is_lev, x4_lev, x4_base)
    y4 = np.where(is_lev, y4_lev, rng.normal(7.0, 1.9, n))
    df = pl.DataFrame({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "x3": x3, "y3": y3,
                       "x4": x4, "y4": y4})
    gt = {
        "pairs": {
            "1": {"form": "linear_noise", "intercept": 3.0, "slope": 0.5, "noise_sd": noise_sd},
            "2": {"form": "quadratic_exact", "coefficients": list(quad)},
            "3": {"form": "linear_exact_with_outliers", "intercept": 3.0, "slope": 0.5,
                  "outlier_fraction": outlier_frac, "outlier_shift": outlier_shift},
            "4": {"form": "leverage_point", "x_base": x4_base, "x_leverage": x4_lev,
                  "y_leverage": y4_lev, "leverage_fraction": lev_frac,
                  "y_base": {"dist": "normal", "mean": 7.0, "std": 1.9}},
        },
        "x_marginal": {"dist": "normal", "mean": mean_x, "std": float(sd_x)},
    }
    return df, gt


@_register("xor")
def xor(n: int, seed: int) -> tuple[pl.DataFrame, dict]:
    """Pairwise-independent but jointly dependent columns (third-order interactions)."""
    rng = _rng("xor", seed)
    a = rng.random(n) < 0.5
    b = rng.random(n) < 0.5
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    noise = rng.standard_normal(n)
    df = pl.DataFrame({
        "a": a, "b": b, "c": a ^ b,
        "x1": x1, "x2": x2,
        "y": np.abs(noise) * np.sign(x1 * x2),  # sign(y) == sign(x1 * x2), |y| independent
    })
    gt = {
        "relations": ["c == (a xor b)", "sign(y) == sign(x1 * x2)"],
        "marginals": {"a": {"dist": "bernoulli", "p": 0.5}, "b": {"dist": "bernoulli", "p": 0.5},
                      "x1": {"dist": "normal", "mean": 0.0, "std": 1.0},
                      "x2": {"dist": "normal", "mean": 0.0, "std": 1.0},
                      "y": {"dist": "normal", "mean": 0.0, "std": 1.0}},
        "pairwise_correlation": 0.0,
        "interaction_order": 3,
    }
    return df, gt


@_register("heavy_tail")
def heavy_tail(n: int, seed: int) -> tuple[pl.DataFrame, dict]:
    """Skewed and heavy-tailed columns plus rare events and a zero-inflated amount."""
    rng = _rng("heavy_tail", seed)
    alpha, xm = 1.5, 1.0
    t_df = 2.5
    ln_mu, ln_sigma = 3.0, 1.5
    p_rare = 0.01
    p_zero = 0.7
    pareto = xm * (1.0 + rng.pareto(alpha, n))
    student = rng.standard_t(t_df, n)
    lognormal = rng.lognormal(ln_mu, ln_sigma, n)
    rare = rng.random(n) < p_rare
    amount = np.where(rng.random(n) < p_zero, 0.0, np.round(rng.lognormal(5.0, 1.2, n), 2))
    df = pl.DataFrame({"pareto": pareto, "student_t": student, "lognormal": lognormal,
                       "rare_event": rare, "claim_amount": amount})
    gt = {
        "marginals": {
            "pareto": {"dist": "pareto", "alpha": alpha, "xm": xm},
            "student_t": {"dist": "t", "df": t_df},
            "lognormal": {"dist": "lognormal", "mu": ln_mu, "sigma": ln_sigma},
            "rare_event": {"dist": "bernoulli", "p": p_rare},
            "claim_amount": {"dist": "zero_inflated_lognormal", "p_zero": p_zero, "mu": 5.0,
                             "sigma": 1.2, "decimals": 2},
        },
        "true_quantiles": {
            "pareto": {q: float(xm * (1 - q) ** (-1 / alpha)) for q in (0.5, 0.99, 0.999)},
            "student_t": {q: float(stats.t.ppf(q, t_df)) for q in (0.5, 0.99, 0.999)},
        },
        "dependence": "none",
    }
    return df, gt


@_register("mixed_types")
def mixed_types(n: int, seed: int) -> tuple[pl.DataFrame, dict]:
    """Numeric, categorical, boolean and date columns tied together by a Gaussian copula."""
    rng = _rng("mixed_types", seed)
    names = ["age", "income", "segment", "is_member", "signup_date"]
    corr = np.array([
        [1.0, 0.5, 0.3, 0.4, -0.5],
        [0.5, 1.0, 0.6, 0.3, -0.2],
        [0.3, 0.6, 1.0, 0.2, 0.0],
        [0.4, 0.3, 0.2, 1.0, -0.3],
        [-0.5, -0.2, 0.0, -0.3, 1.0],
    ])
    z = _correlated_normals(rng, corr, n)
    u = special.ndtr(z)
    seg_labels, seg_probs = ["basic", "plus", "premium"], [0.5, 0.35, 0.15]
    start, end = dt.date(2015, 1, 1), dt.date(2024, 12, 31)
    age = np.clip(np.floor(18 + 62 * stats.beta.ppf(u[:, 0], 2.0, 3.0)), 18, 79).astype(np.int64)
    income = np.round(np.exp(10.5 + 0.6 * z[:, 1]), 2)
    seg = np.searchsorted(np.cumsum(seg_probs)[:-1], u[:, 2], side="right")
    is_member = u[:, 3] > 0.6
    days = _date_days(start) + np.floor(u[:, 4] * (_date_days(end) - _date_days(start) + 1))
    df = pl.DataFrame({
        "age": age,
        "income": income,
        "segment": np.asarray(seg_labels)[seg],
        "is_member": is_member,
    }).with_columns(_days_to_date(days).alias("signup_date"))
    gt = {
        "copula": "gaussian",
        "latent_columns": names,
        "correlation": corr.tolist(),
        "marginals": {
            "age": {"dist": "scaled_beta_floor", "a": 2.0, "b": 3.0, "low": 18, "scale": 62},
            "income": {"dist": "lognormal", "mu": 10.5, "sigma": 0.6, "decimals": 2},
            "segment": {"dist": "categorical", "categories": seg_labels, "probs": seg_probs,
                        "ordered_by_latent": True},
            "is_member": {"dist": "bernoulli", "p": 0.4, "threshold_u": 0.6},
            "signup_date": {"dist": "uniform_date", "start": start.isoformat(),
                            "end": end.isoformat()},
        },
    }
    return df, gt


@_register("mixture")
def mixture(n: int, seed: int) -> tuple[pl.DataFrame, dict]:
    """Three-component bivariate Gaussian mixture with a weakly informative categorical."""
    rng = _rng("mixture", seed)
    weights = np.array([0.5, 0.3, 0.2])
    means = np.array([[0.0, 0.0], [5.0, 5.0], [-4.0, 6.0]])
    covs = np.array([
        [[1.0, 0.6], [0.6, 1.0]],
        [[1.5, -0.7], [-0.7, 1.0]],
        [[0.5, 0.0], [0.0, 2.0]],
    ])
    channel_given_comp = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.1, 0.8]])
    channels = ["web", "store", "phone"]
    labels = rng.choice(3, n, p=weights)
    eps = rng.standard_normal((n, 2))
    xy = np.empty((n, 2))
    for k in range(3):
        m = labels == k
        xy[m] = means[k] + eps[m] @ np.linalg.cholesky(covs[k]).T
    u = rng.random(n)
    cum = np.cumsum(channel_given_comp[labels], axis=1)
    ch = np.minimum((u[:, None] > cum).sum(axis=1), len(channels) - 1)
    df = pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "channel": np.asarray(channels)[ch]})
    gt = {
        "n_components": 3,
        "weights": weights.tolist(),
        "means": means.tolist(),
        "covariances": covs.tolist(),
        "channel_categories": channels,
        "channel_given_component": channel_given_comp.tolist(),
        "labels": labels,  # latent component per row (numpy array; not JSON)
    }
    return df, gt


@_register("missing_mar")
def missing_mar(n: int, seed: int) -> tuple[pl.DataFrame, dict]:
    """Missing at random: income missingness depends on observed age; region is MCAR."""
    rng = _rng("missing_mar", seed)
    b0, b1 = -1.5, 1.2          # logit P(income missing) = b0 + b1 * (age - 50) / 15
    mcar_rate = 0.05
    age = rng.integers(18, 81, n)
    income = np.round(np.exp(10.0 + 0.02 * (age - 18) + rng.normal(0, 0.5, n)), 2)
    p_missing = special.expit(b0 + b1 * (age - 50) / 15.0)
    inc_missing = rng.random(n) < p_missing
    regions = ["north", "south", "east", "west"]
    region = np.asarray(regions)[rng.integers(0, 4, n)]
    reg_missing = rng.random(n) < mcar_rate
    score = rng.normal(0, 1, n) + 0.01 * age
    df = pl.DataFrame({
        "age": age.astype(np.int64),
        "income": pl.Series(income).scatter(np.flatnonzero(inc_missing), None),
        "region": pl.Series(region).scatter(np.flatnonzero(reg_missing), None),
        "score": score,
    })
    gt = {
        "missingness": {
            "income": {"mechanism": "MAR", "depends_on": "age", "model": "logistic",
                       "intercept": b0, "slope": b1, "center": 50.0, "scale": 15.0,
                       "expected_rate": float(np.mean(special.expit(
                           b0 + b1 * (np.arange(18, 81) - 50) / 15.0)))},
            "region": {"mechanism": "MCAR", "rate": mcar_rate},
            "age": {"mechanism": "none", "rate": 0.0},
            "score": {"mechanism": "none", "rate": 0.0},
        },
        "income_model": "lognormal(10 + 0.02*(age-18), 0.5)",
    }
    return df, gt


@_register("rules")
def rules(n: int, seed: int) -> tuple[pl.DataFrame, dict]:
    """Order lines obeying deterministic rules (ordering, identity, bounds, functional dep.)."""
    rng = _rng("rules", seed)
    cat_of = {"apple": "fruit", "pear": "fruit", "kale": "veg", "leek": "veg", "milk": "dairy"}
    products = list(cat_of)
    base = _date_days(dt.date(2023, 1, 1))
    start = base + rng.integers(0, 365, n)
    end = start + rng.geometric(0.2, n) - 1          # >= start, sometimes equal
    qty = rng.integers(1, 21, n)
    price = np.round(rng.uniform(0.5, 50.0, n), 2)
    total = np.round(qty * price, 2)
    discount = np.round(total * rng.uniform(0.0, 0.3, n), 2)
    product = np.asarray(products)[rng.integers(0, len(products), n)]
    df = pl.DataFrame({
        "order_id": np.arange(1, n + 1, dtype=np.int64),
        "product": product,
        "category": np.asarray([cat_of[p] for p in product]),
        "qty": qty.astype(np.int64),
        "price": price,
        "total": total,
        "discount": discount,
    }).with_columns(_days_to_date(start).alias("start_date"), _days_to_date(end).alias("end_date"))
    gt = {
        "rules": [
            {"id": "order", "expression": "start_date <= end_date", "tolerance": 0.0},
            {"id": "identity", "expression": "abs(total - qty * price) <= 0.005",
             "tolerance": 0.005},
            {"id": "discount_bound", "expression": "discount >= 0 and discount <= total",
             "tolerance": 0.0},
            {"id": "qty_bound", "expression": "qty >= 1 and qty <= 20", "tolerance": 0.0},
            {"id": "unique_id", "expression": "order_id is unique", "tolerance": 0.0},
        ],
        "functional_dependencies": {"product -> category": cat_of},
        "decimals": {"price": 2, "total": 2, "discount": 2},
    }
    return df, gt


@_register("small_table")
def small_table(n: int, seed: int) -> tuple[pl.DataFrame, dict]:
    """A small (<= 1500 rows) mixed table: the memorisation / disclosure stress case."""
    n = min(n, SMALL_TABLE_MAX_ROWS)
    rng = _rng("small_table", seed)
    corr = np.array([[1.0, 0.7, -0.4], [0.7, 1.0, -0.2], [-0.4, -0.2, 1.0]])
    z = _correlated_normals(rng, corr, n)
    groups, gprobs = ["a", "b", "c", "d", "e", "f"], [0.4, 0.25, 0.15, 0.1, 0.06, 0.04]
    df = pl.DataFrame({
        "height_cm": np.round(170 + 10 * z[:, 0], 1),
        "weight_kg": np.round(70 + 12 * z[:, 1], 1),
        "resting_hr": np.rint(65 + 8 * z[:, 2]).astype(np.int64),
        "group": np.asarray(groups)[rng.choice(len(groups), n, p=gprobs)],
        "smoker": rng.random(n) < 0.2,
    })
    gt = {
        "max_rows": SMALL_TABLE_MAX_ROWS,
        "correlation": corr.tolist(),
        "correlated_columns": ["height_cm", "weight_kg", "resting_hr"],
        "marginals": {
            "height_cm": {"dist": "normal", "mean": 170.0, "std": 10.0, "decimals": 1},
            "weight_kg": {"dist": "normal", "mean": 70.0, "std": 12.0, "decimals": 1},
            "resting_hr": {"dist": "normal_rounded", "mean": 65.0, "std": 8.0},
            "group": {"dist": "categorical", "categories": groups, "probs": gprobs},
            "smoker": {"dist": "bernoulli", "p": 0.2},
        },
    }
    return df, gt


@_register("high_cardinality")
def high_cardinality(n: int, seed: int) -> tuple[pl.DataFrame, dict]:
    """Zipf-distributed high-cardinality categoricals, a nested code and a dependent amount."""
    rng = _rng("high_cardinality", seed)
    n_levels, s = 5000, 1.1
    ranks = np.arange(1, n_levels + 1)
    probs = ranks ** -s
    probs /= probs.sum()
    idx = rng.choice(n_levels, n, p=probs)
    city = np.char.add("city_", np.char.zfill(idx.astype(str), 5))
    region = np.char.add("r", (idx % 50).astype(str))           # functional: city -> region
    level_effect = stream(seed, "benchmarks", "high_cardinality", "effects").normal(0, 0.5,
                                                                                   n_levels)
    amount = np.round(np.exp(4.0 + level_effect[idx] + rng.normal(0, 0.3, n)), 2)
    merchant = np.char.add("m", rng.integers(0, 20_000, n).astype(str))  # near-unique uniform
    df = pl.DataFrame({"city": city, "region": region, "merchant": merchant, "amount": amount})
    gt = {
        "city": {"dist": "zipf_truncated", "n_levels": n_levels, "exponent": s,
                 "top_probs": probs[:10].tolist()},
        "region": {"depends_on": "city", "rule": "region = 'r' + str(city_index % 50)",
                   "n_levels": 50},
        "merchant": {"dist": "uniform", "n_levels": 20_000},
        "amount": {"model": "lognormal(4 + effect[city], 0.3)", "effect_sd": 0.5},
    }
    return df, gt


def generate(name: str, n_rows: int, seed: int) -> tuple[pl.DataFrame, dict]:
    if name not in SUITE:
        raise KeyError(f"unknown synthetic dataset {name!r}; known: {sorted(SUITE)}")
    return SUITE[name](n_rows, seed)
