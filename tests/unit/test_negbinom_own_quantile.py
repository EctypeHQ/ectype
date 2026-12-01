"""The negative binomial quantile where the library's does not return (decision 3 of the release review).

scipy's ``nbinom.ppf`` (boost's search) did not return within 20 s on 226 of 6,006 calls of a
grid of ``r``, ``p`` and ``u`` (rented machine, scipy 1.18.1; the C call holds the
interpreter's lock, so nothing can interrupt it). Inside the measured region
(``nb_quantile_region``) a fit where the minimum is above 1 takes its own quantile (the
smallest ``k`` whose cdf reaches ``u``); outside it, and under ``research`` everywhere, the
library's quantile as released (its hang included, a known limit of ``research``).

Every call that could reach the library's quantile inside the region runs in a child process
under a hard time limit.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from scipy import stats

from ectype.fingerprint.disclosure import resolve_policy

#: calls of the grid that did not return (r, p, u)
DID_NOT_RETURN = [
    (0.0024787521766663585, 1e-12, 0.999999999999),
    (0.0024787521766663585, 1e-20, 0.999999999999),
    (0.006737946999085467, 1e-16, 0.999999999),
    (0.36787944117144233, 1e-18, 0.999999999),
    (1.0, 1e-14, 0.999999999999),
    (1202604.2841647768, 1e-10, 0.999999999999),
    (8103.083927575384, 1e-13, 0.5),
    (22026.465794806718, 1e-12, 0.5),
    (162754.79141900392, 1e-11, 0.5),
    (1202604.2841647768, 1e-10, 0.5),
    (1202604.2841647768, 1e-20, 0.5),
]
#: calls of the grid that returned and lie outside the region (r, p, u)
RETURNED_OUTSIDE = [
    (1202604.2841647768, 1e-09, 0.999999999999),
    (0.0024787521766663585, 1e-09, 0.999999999999),
    (1202604.2841647768, 1e-20, 0.99),
    (1202604.2841647768, 1e-20, 0.01),
    (0.0024787521766663585, 1e-14, 0.999999),
    (0.0024787521766663585, 1e-12, 0.5),
    (7.38905609893065, 0.1, 0.999999999999),
    (2.718281828459045, 0.5, 0.5),
    (54.598150033144236, 1e-05, 1e-12),
    (403.4287934927351, 0.001, 0.999),
]


def _child(code: str, limit: float = 120.0) -> dict:
    """Run ``code`` (which prints one JSON line last) in a child process of this interpreter,
    with this process's ``ectype`` first on the path, under a hard time limit."""
    import ectype

    env = dict(os.environ)
    src = os.path.dirname(os.path.dirname(ectype.__file__)).replace("\\", "/")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    try:
        out = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env,
                             capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        pytest.fail(f"did not return within {limit} s")
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_region_holds_every_call_that_did_not_return_and_not_these_that_did():
    from ectype.models.marginals import nb_quantile_region

    for r, p, u in DID_NOT_RETURN:
        assert nb_quantile_region(np.array([u]), r, p)[0], (r, p, u)
    for r, p, u in RETURNED_OUTSIDE:
        assert not nb_quantile_region(np.array([u]), r, p)[0], (r, p, u)


def test_inside_the_region_a_quantile_returns_in_seconds_and_is_the_smallest_k():
    res = _child(f"""
        import json, time
        import numpy as np
        from scipy import stats
        from ectype.models.marginals import NegBinomMarginal
        out = []
        for r, p, u in {DID_NOT_RETURN!r}:
            m = NegBinomMarginal(shift=0.0, r=r, mu=r * (1.0 - p) / p)
            m.own_quantile = True
            t = time.time()
            k = float(m.ppf(np.array([u]))[0])
            dt = time.time() - t
            below = float(np.nextafter(k, 0.0)) if k > 2.0 ** 53 else k - 1.0
            out.append([r, p, u, k, dt, float(stats.nbinom.cdf(k, r, m.p)),
                        float(stats.nbinom.cdf(below, r, m.p)) if k > 0 else -1.0])
        print(json.dumps(out))
    """)
    for r, p, u, k, dt, at, below in res:
        assert dt < 5.0, (r, p, u, dt)
        u = min(max(u, 1e-12), 1.0 - 1e-12)            # the quantile reads u clipped
        assert at >= u > below, (r, p, u, k, at, below)


def test_outside_the_region_the_library_quantile_as_released():
    from ectype.models.marginals import NegBinomMarginal, nb_quantile_region

    for r, p, u in RETURNED_OUTSIDE:
        m = NegBinomMarginal(shift=3.0, r=r, mu=r * (1.0 - p) / p)
        m.own_quantile = True
        q = np.array([u, 0.25, 0.75])
        q = q[~nb_quantile_region(q, r, p)]          # never the library's call in the region
        assert np.array_equal(m.ppf(q), 3.0 + stats.nbinom.ppf(q, r, p)), (r, p, u)


def _wide(n: int = 2000, seed: int = 3) -> np.ndarray:
    """90 % zeros and 10 % whole numbers between 1e12 and 2e12 (the column on which 0.3.0's
    fit under ``research`` did not return)."""
    r = np.random.default_rng(seed)
    return np.where(r.random(n) < 0.9, 0.0, np.floor(r.uniform(1e12, 2e12, n)))


@pytest.mark.parametrize("policy", ["research", "standard", "strict"])
def test_the_own_quantile_only_where_the_minimum_is_above_1(policy):
    from ectype.models.base import MARGINALS
    from ectype.models.marginals import NegBinomMarginal

    m = NegBinomMarginal.fit(_wide(), policy=resolve_policy(policy))
    assert m.p < 1e-9
    assert m.own_quantile is (policy != "research")
    spec = m.to_spec(None, "k")
    assert ("own_quantile" in spec.params) is (policy != "research")
    back = MARGINALS.get("negbinom").from_spec(spec, None)
    assert back.own_quantile is m.own_quantile and back.params() == m.params()


def test_an_ordinary_count_fit_stores_no_mark():
    from ectype.models.marginals import NegBinomMarginal

    v = np.random.default_rng(0).negative_binomial(3, 0.2, 3000).astype(float)
    for policy in ("standard", "strict"):
        m = NegBinomMarginal.fit(v, policy=resolve_policy(policy))
        assert "own_quantile" not in m.to_spec(None, "k").params


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_wide_range_count_column_is_fitted_in_seconds(policy):
    """2,000 rows, 95 % zeros and 5 % whole numbers between 1e10 and 1e11 (the rented
    machine's column ``big_5pct``): under ``strict`` the selection asked the library's quantile
    at r 0.002479, p 4.5e-14, u = 1 - 1e-12 and the fit did not return within 300 s (job
    ``nbcols-family-98dfcb2``). The whole fit and 200 generated rows, in a child process."""
    res = _child(f"""
        import json, time, warnings
        warnings.simplefilter("ignore")
        import numpy as np, polars as pl, ectype
        n = 2000
        r = np.random.default_rng([n, len("big_5pct"), 31])
        k = np.where(r.random(n) < 0.95, 0, r.integers(10 ** 10, 10 ** 11, n)).astype(np.int64)
        df = pl.DataFrame({{"x": np.random.default_rng(1).normal(100, 15, n), "k": k}})
        t = time.time()
        fp = ectype.Profiler({policy!r}, seed=0).fit(df)
        out = ectype.Generator(fp).generate(200, seed=1)
        print(json.dumps({{"seconds": time.time() - t, "rows": out.height,
                          "kind": fp.manifest.model.marginals["k"].kind}}))
    """, limit=120.0)
    assert res["rows"] == 200 and res["seconds"] < 60.0, res
