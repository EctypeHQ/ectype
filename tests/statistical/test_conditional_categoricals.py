"""M17: conditional categorical dependence (Chow-Liu forest + conditional-interval decode).

A planted dataset with a tree of three nominal columns whose contingency tables are
non-monotone (no single category order can make them Gaussian-copula friendly), a numeric
column driven by one of them and two further numerics. Conditional mode must at least halve the
Cramer's V and contingency-TVD errors of the plain frequency-interval encoding and must not
worsen numeric Spearman errors by more than 0.02.
"""

from __future__ import annotations

import itertools

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import POLICIES
from ectype.fingerprint.schema import ColumnSchema
from ectype.io.values import category_codes
from ectype.models.copulas import GaussianCopula
from ectype.models.encoding import MixedEncoder
from ectype.profiling.univariate import fit_categorical, fit_marginal
from ectype.types import LogicalType
from ectype.validation.metrics.bivariate import cramers_v, spearman

POLICY = POLICIES["standard"]
CATS = ["region", "plan", "channel"]
NUMS = ["spend", "tenure", "score"]


def _planted(n: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    region = rng.choice(4, n, p=[.35, .3, .2, .15])
    # plan | region: each region favours a different, non-adjacent plan
    p_plan = np.array([[.70, .05, .20, .05, .00],
                       [.05, .05, .05, .05, .80],
                       [.10, .70, .05, .10, .05],
                       [.05, .05, .10, .75, .05]])
    plan = (rng.random(n)[:, None] > np.cumsum(p_plan[region], axis=1)).sum(axis=1)
    # channel | plan: a checkerboard
    p_ch = np.array([[.80, .10, .10], [.10, .10, .80], [.80, .10, .10],
                     [.10, .80, .10], [.15, .15, .70]])
    channel = (rng.random(n)[:, None] > np.cumsum(p_ch[plan], axis=1)).sum(axis=1)
    spend = np.array([1.0, 3.0, 0.0, 2.0, 4.0])[plan] + rng.normal(0, 1.0, n)
    tenure = 0.6 * spend + rng.normal(0, 1.0, n)
    score = -0.4 * tenure + rng.normal(0, 1.0, n)
    return pl.DataFrame({
        "region": np.array(["N", "S", "E", "W"])[region],
        "plan": np.array(["basic", "plus", "pro", "team", "ent"])[np.minimum(plan, 4)],
        "channel": np.array(["web", "store", "phone"])[np.minimum(channel, 2)],
        "spend": spend, "tenure": tenure, "score": score,
    })


def _schema(df: pl.DataFrame) -> list[ColumnSchema]:
    return [ColumnSchema(name=c, physical_dtype=str(df[c].dtype),
                         logical_type=(LogicalType.CATEGORICAL if c in CATS
                                       else LogicalType.CONTINUOUS))
            for c in df.columns]


def _synthesize(df: pl.DataFrame, conditional: bool, seed: int) -> pl.DataFrame:
    cols = _schema(df)
    margs = {}
    for c in cols:
        if c.name in CATS:
            margs[c.name] = fit_categorical(df[c.name], c, POLICY)
        else:
            margs[c.name], _ = fit_marginal(df[c.name].to_numpy(), c, POLICY,
                                            np.random.default_rng(seed))
    enc = MixedEncoder.fit(df, cols, margs, POLICY, np.random.default_rng(seed),
                           conditional=conditional)
    z = enc.encode(df, np.random.default_rng(seed + 1))
    cop = GaussianCopula.fit(z, enc.latent_columns, policy=POLICY,
                             attenuation=enc.latent_attenuation)
    # rebuild from specs, as the generator does
    store = ArrayStore()
    enc = MixedEncoder.from_specs(enc.to_specs(store), margs, cols, store)
    return enc.decode(cop.sample(df.height, np.random.default_rng(seed + 2)))


def _codes(df: pl.DataFrame, col: str, labels: np.ndarray) -> np.ndarray:
    return category_codes(df[col], labels).astype(np.int64)


def _cat_errors(real: pl.DataFrame, syn: pl.DataFrame) -> tuple[float, float]:
    """Mean |Cramer's V error| and mean contingency TVD over the categorical pairs."""
    v_err, tvd = [], []
    for a, b in itertools.combinations(CATS, 2):
        la = np.array(sorted(real[a].unique().to_list()))
        lb = np.array(sorted(real[b].unique().to_list()))
        ra, rb = _codes(real, a, la), _codes(real, b, lb)
        sa, sb = _codes(syn, a, la), _codes(syn, b, lb)
        v_err.append(abs(cramers_v(ra, rb, len(la), len(lb))
                         - cramers_v(sa, sb, len(la), len(lb))))
        k = len(lb)
        p = np.bincount(ra * k + rb, minlength=len(la) * k) / ra.size
        q = np.bincount(sa * k + sb, minlength=len(la) * k) / sa.size
        tvd.append(0.5 * np.abs(p - q).sum())
    return float(np.mean(v_err)), float(np.mean(tvd))


def _spearman_errors(real: pl.DataFrame, syn: pl.DataFrame) -> np.ndarray:
    return np.array([abs(spearman(real[a].to_numpy(), real[b].to_numpy())
                         - spearman(syn[a].to_numpy(), syn[b].to_numpy()))
                     for a, b in itertools.combinations(NUMS, 2)])


@pytest.mark.parametrize("seed", [0, 1])
def test_conditional_halves_categorical_errors(seed):
    real = _planted(6000, seed)
    off = _synthesize(real, conditional=False, seed=seed)
    on = _synthesize(real, conditional=True, seed=seed)
    v_off, t_off = _cat_errors(real, off)
    v_on, t_on = _cat_errors(real, on)
    assert v_off > 0.05 and t_off > 0.05, (v_off, t_off)   # the baseline really is bad
    assert v_on <= 0.5 * v_off, (v_on, v_off)
    assert t_on <= 0.5 * t_off, (t_on, t_off)
    s_off, s_on = _spearman_errors(real, off), _spearman_errors(real, on)
    assert np.all(s_on <= s_off + 0.02), (s_on, s_off)
    # marginals are unaffected
    for c in CATS:
        r = real[c].value_counts(normalize=True).sort(c)
        s = on[c].value_counts(normalize=True).sort(c)
        joined = r.join(s, on=c, how="full", coalesce=True).fill_null(0.0)
        assert 0.5 * np.abs(joined["proportion"] - joined["proportion_right"]).sum() < 0.03


def test_profiler_generator_round_trip_through_container(tmp_path):
    """The CPTs survive manifest -> .dfp container -> load -> Generator."""
    from ectype.fingerprint.core import Fingerprint
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler

    real = _planted(4000, 3)
    fp = Profiler(seed=0, suggest_constraints=False).fit(real)
    enc = fp.manifest.model.encodings
    children = {c: s.params["conditional"]["parent"] for c, s in enc.items()
                if "conditional" in s.params}
    assert children, "expected a Chow-Liu forest over region/plan/channel"
    assert set(children) | set(children.values()) == set(CATS)
    path = fp.save(tmp_path / "planted.dfp")
    back = Fingerprint.load(path)
    gen = Generator(back)
    assert gen.encoder.conditional_parents == children
    syn = gen.generate(4000, seed=1)
    v_err, tvd = _cat_errors(real, syn)
    assert v_err < 0.05 and tvd < 0.06, (v_err, tvd)
