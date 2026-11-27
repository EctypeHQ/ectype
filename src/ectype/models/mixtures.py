"""Gaussian mixture copula (kind ``"gaussian_mixture_copula"``).

A K-component, full-covariance Gaussian mixture is fitted to the latent standard-normal scores
with EM written in numpy (diagonal regularisation ``reg_covar``). K is chosen from
``1..max_k`` by a held-out BIC: each candidate is fitted on a training split and scored as
``-2 * (n_train / n_test) * LL_test + p_K * log(n_train)``. The chosen K is refitted on all
rows. Components whose support (``weight * n``) is below ``policy.min_category_support`` are a
disclosure risk: they are dropped and EM is re-run on the survivors, which absorb their mass.

Sampling picks a component, draws from its Gaussian and then **re-standardises** every latent
dimension through the mixture's marginal CDF (a mixture of normals) and ``Phi^-1``. The output
marginals are therefore exactly N(0, 1): the model is the *copula* of the mixture. Stored
weights, means and covariances are coarsened to the policy's significant digits.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import special

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import coarsen_array
from ectype.fingerprint.schema import DisclosurePolicySpec, ModelSpec
from ectype.models.base import JOINTS, JointModel
from ectype.models.copulas import _check_z

LOG_2PI = math.log(2.0 * math.pi)
MAX_FIT_ROWS = 20_000


# ---------------------------------------------------------------------------------------------
# EM for full-covariance Gaussian mixtures
# ---------------------------------------------------------------------------------------------

def _component_logpdf(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    d = x.shape[1]
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        w, v = np.linalg.eigh(0.5 * (cov + cov.T))
        chol = np.linalg.cholesky((v * np.maximum(w, 1e-6)) @ v.T)
    sol = np.linalg.solve(chol, (x - mean).T)
    maha = np.sum(sol * sol, axis=0)
    logdet = 2.0 * np.sum(np.log(np.diag(chol)))
    return -0.5 * (d * LOG_2PI + logdet + maha)


def _weighted_logpdf(x: np.ndarray, weights: np.ndarray, means: np.ndarray,
                     covs: np.ndarray) -> np.ndarray:
    """(n, K) matrix of ``log w_k + log N(x | mu_k, S_k)``."""
    return np.column_stack([np.log(weights[k]) + _component_logpdf(x, means[k], covs[k])
                            for k in range(len(weights))])


def mixture_loglik(x: np.ndarray, weights: np.ndarray, means: np.ndarray,
                   covs: np.ndarray) -> np.ndarray:
    """Per-row log density of the raw mixture."""
    return special.logsumexp(_weighted_logpdf(x, weights, means, covs), axis=1)


def _kmeanspp(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = x.shape[0]
    centers = [x[int(rng.integers(n))]]
    d2 = np.sum((x - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        tot = d2.sum()
        idx = int(rng.integers(n)) if tot <= 0 else int(
            min(np.searchsorted(np.cumsum(d2) / tot, rng.random()), n - 1))
        centers.append(x[idx])
        d2 = np.minimum(d2, np.sum((x - x[idx]) ** 2, axis=1))
    return np.asarray(centers)


def _m_step(x: np.ndarray, resp: np.ndarray, reg_covar: float
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, d = x.shape
    nk = resp.sum(axis=0) + 1e-12
    weights = nk / n
    means = (resp.T @ x) / nk[:, None]
    covs = np.empty((len(nk), d, d))
    for k in range(len(nk)):
        diff = x - means[k]
        covs[k] = (resp[:, k:k + 1] * diff).T @ diff / nk[k]
        covs[k] = 0.5 * (covs[k] + covs[k].T) + reg_covar * np.eye(d)
    return weights, means, covs


def fit_gmm(x: np.ndarray, k: int, rng: np.random.Generator, *, reg_covar: float = 1e-3,
            max_iter: int = 200, tol: float = 1e-6,
            init: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
            min_weight: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """EM for a full-covariance mixture. Returns ``(weights, means, covs, mean_loglik)``.

    Components whose weight falls below ``min_weight`` during EM are removed.
    """
    n, d = x.shape
    if init is None:
        centers = _kmeanspp(x, k, rng)
        lab = np.argmin(((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), axis=1)
        resp = np.zeros((n, k))
        resp[np.arange(n), lab] = 1.0
        weights, means, covs = _m_step(x, resp, reg_covar)
        keep = weights * n >= d + 1
        if not keep.all() and keep.any():
            weights, means, covs = weights[keep] / weights[keep].sum(), means[keep], covs[keep]
    else:
        weights, means, covs = (np.array(a, dtype=np.float64) for a in init)
    prev = -np.inf
    ll = -np.inf
    for _ in range(max_iter):
        lp = _weighted_logpdf(x, weights, means, covs)
        norm = special.logsumexp(lp, axis=1)
        ll = float(norm.mean())
        resp = np.exp(lp - norm[:, None])
        weights, means, covs = _m_step(x, resp, reg_covar)
        keep = (weights >= min_weight) & (weights * n >= min(d + 1, n))
        if not keep.all() and keep.any():
            weights, means, covs = weights[keep] / weights[keep].sum(), means[keep], covs[keep]
        if abs(ll - prev) < tol * max(1.0, abs(ll)):
            break
        prev = ll
    ll = float(mixture_loglik(x, weights, means, covs).mean())
    return weights, means, covs, ll


def _n_params(k: int, d: int) -> int:
    return (k - 1) + k * d + k * d * (d + 1) // 2


def select_k(x: np.ndarray, max_k: int, rng: np.random.Generator, *, reg_covar: float,
             min_support: int, test_frac: float = 0.25) -> tuple[int, list[dict[str, float]]]:
    """Choose K by held-out BIC. Returns ``(K, diagnostics)``."""
    n, d = x.shape
    perm = rng.permutation(n)
    n_test = max(int(round(n * test_frac)), 1)
    if n - n_test < 2 * (d + 1):
        return 1, []
    test, train = x[perm[:n_test]], x[perm[n_test:]]
    n_train = len(train)
    diags: list[dict[str, float]] = []
    best_k, best_crit, worse = 1, np.inf, 0
    for k in range(1, max_k + 1):
        if k * max(min_support, d + 1) > n_train:
            break
        w, m, c, _ = fit_gmm(train, k, rng, reg_covar=reg_covar)
        ll_test = float(mixture_loglik(test, w, m, c).sum())
        crit = -2.0 * (n_train / n_test) * ll_test + _n_params(len(w), d) * math.log(n_train)
        diags.append({"k": k, "heldout_bic": crit, "heldout_mean_loglik": ll_test / n_test})
        if crit < best_crit:
            best_k, best_crit, worse = k, crit, 0
        else:
            worse += 1
            if worse >= 2:
                break
    return best_k, diags


def _nearest_pd(c: np.ndarray, min_eig: float = 1e-6) -> np.ndarray:
    c = 0.5 * (c + c.T)
    w, v = np.linalg.eigh(c)
    if w.min() < min_eig:
        c = (v * np.maximum(w, min_eig)) @ v.T
        c = 0.5 * (c + c.T)
    return c


# ---------------------------------------------------------------------------------------------
# The joint model
# ---------------------------------------------------------------------------------------------

@JOINTS.register()
class GaussianMixtureCopula(JointModel):
    kind = "gaussian_mixture_copula"

    def __init__(self, columns: list[str], weights: np.ndarray, means: np.ndarray,
                 covs: np.ndarray, *, reg_covar: float = 1e-3) -> None:
        self.columns = list(columns)
        d = len(self.columns)
        self.weights = np.asarray(weights, dtype=np.float64).ravel()
        k = len(self.weights)
        self.means = np.asarray(means, dtype=np.float64).reshape(k, d)
        self.covs = np.asarray(covs, dtype=np.float64).reshape(k, d, d)
        if k < 1 or np.any(self.weights <= 0):
            raise ValueError("mixture needs at least one component with positive weight")
        self.weights = self.weights / self.weights.sum()
        self.reg_covar = float(reg_covar)
        self.selection: list[dict[str, float]] = []
        self._chols = np.stack([np.linalg.cholesky(_nearest_pd(c)) for c in self.covs]) \
            if d else np.zeros((k, 0, 0))
        self._sd = np.sqrt(np.stack([np.diag(c) for c in self.covs])) if d else \
            np.zeros((k, 0))

    # -- fitting ------------------------------------------------------------------------------
    @classmethod
    def fit(cls, z: np.ndarray, columns: list[str], *, policy: DisclosurePolicySpec,
            rng: np.random.Generator | None = None, max_k: int = 6,
            reg_covar: float = 1e-3, n_components: int | None = None,
            **kwargs: Any) -> GaussianMixtureCopula:
        """Fit to latent normal scores.

        ``n_components`` fixes K (skipping the held-out BIC search). Extra keywords such as
        ``attenuation`` are accepted for interface compatibility; attenuation has no
        well-defined analogue for mixture covariances and is ignored.
        """
        z = _check_z(z, columns)
        rng = rng if rng is not None else np.random.default_rng(0)
        n, d = z.shape
        if d == 0 or n < 2:
            return cls(columns, np.ones(1), np.zeros((1, d)), np.eye(d)[None],
                       reg_covar=reg_covar)
        x = z if n <= MAX_FIT_ROWS else z[np.sort(rng.choice(n, MAX_FIT_ROWS, replace=False))]
        min_support = int(policy.min_category_support)
        if n_components is not None:
            k = int(n_components)
            diags: list[dict[str, float]] = []
        else:
            k, diags = select_k(x, max(1, int(max_k)), rng, reg_covar=reg_covar,
                                min_support=min_support)
        w, m, c, _ = fit_gmm(x, k, rng, reg_covar=reg_covar)
        # disclosure: drop small-support components and re-run EM on the survivors
        for _ in range(k):
            keep = w * n >= min_support
            if keep.all() or not keep.any():
                if not keep.any():
                    w, m, c, _ = fit_gmm(x, 1, rng, reg_covar=reg_covar)
                break
            w, m, c, _ = fit_gmm(x, int(keep.sum()), rng, reg_covar=reg_covar,
                                 init=(w[keep] / w[keep].sum(), m[keep], c[keep]))
        w = coarsen_array(w, policy)
        m = coarsen_array(m, policy)
        c = coarsen_array(c, policy)
        c = np.stack([_nearest_pd(ci) for ci in c])
        model = cls(columns, w, m, c, reg_covar=reg_covar)
        model.selection = diags
        return model

    # -- marginal CDF of the mixture ----------------------------------------------------------
    def _marginal_log_cdf_sf(self, x: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray]:
        t = (x[:, None] - self.means[None, :, j]) / self._sd[None, :, j]
        lw = np.log(self.weights)[None, :]
        return (special.logsumexp(lw + special.log_ndtr(t), axis=1),
                special.logsumexp(lw + special.log_ndtr(-t), axis=1))

    def _to_normal(self, x: np.ndarray) -> np.ndarray:
        """Map raw mixture draws to N(0,1) margins via Phi^-1(F_mix_j(x_j))."""
        out = np.column_stack([self._to_normal_1d(x[:, j], j) for j in range(x.shape[1])])
        return np.clip(out, -38.0, 38.0)

    def _from_normal(self, z: np.ndarray, iters: int = 80) -> np.ndarray:
        """Inverse of ``_to_normal`` per dimension (vectorised bisection)."""
        out = np.empty_like(z)
        for j in range(z.shape[1]):
            lo = np.full(len(z), float(np.min(self.means[:, j] - 40 * self._sd[:, j])))
            hi = np.full(len(z), float(np.max(self.means[:, j] + 40 * self._sd[:, j])))
            target = z[:, j]
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                go_up = self._to_normal_1d(mid, j) < target
                lo = np.where(go_up, mid, lo)
                hi = np.where(go_up, hi, mid)
            out[:, j] = 0.5 * (lo + hi)
        return out

    def _to_normal_1d(self, x: np.ndarray, j: int) -> np.ndarray:
        lc, ls = self._marginal_log_cdf_sf(x, j)
        return np.where(lc < math.log(0.5), special.ndtri(np.exp(np.minimum(lc, 0.0))),
                        -special.ndtri(np.exp(np.minimum(ls, 0.0))))

    # -- sampling / density -------------------------------------------------------------------
    def sample_raw(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Raw mixture draws and their component labels (before re-standardisation)."""
        d = len(self.columns)
        u = rng.random(n)
        lab = np.minimum(np.searchsorted(np.cumsum(self.weights), u, side="right"),
                         len(self.weights) - 1)
        e = rng.standard_normal((n, d))
        x = np.empty((n, d))
        for k in range(len(self.weights)):
            idx = lab == k
            x[idx] = self.means[k] + e[idx] @ self._chols[k].T
        return x, lab

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if not self.columns:
            return np.zeros((n, 0))
        x, _ = self.sample_raw(n, rng)
        return self._to_normal(x)

    def logpdf(self, z: np.ndarray) -> np.ndarray:
        """Log density of the latent scores ``z`` under the sampled distribution
        (mixture copula with N(0,1) margins)."""
        z = np.asarray(z, dtype=np.float64)
        d = z.shape[1]
        x = self._from_normal(z)
        out = mixture_loglik(x, self.weights, self.means, self.covs)
        lw = np.log(self.weights)[None, :]
        for j in range(d):
            t = (x[:, j:j + 1] - self.means[None, :, j]) / self._sd[None, :, j]
            logf = special.logsumexp(lw - 0.5 * t * t - 0.5 * LOG_2PI
                                     - np.log(self._sd[None, :, j]), axis=1)
            out = out - logf - 0.5 * z[:, j] ** 2 - 0.5 * LOG_2PI
        return out

    def predict_component(self, z: np.ndarray) -> np.ndarray:
        """Most likely component for each row of latent scores."""
        x = self._from_normal(np.asarray(z, dtype=np.float64))
        return np.argmax(_weighted_logpdf(x, self.weights, self.means, self.covs), axis=1)

    @property
    def n_components(self) -> int:
        return len(self.weights)

    @property
    def n_parameters(self) -> int:
        return _n_params(self.n_components, len(self.columns))

    # -- serialisation ------------------------------------------------------------------------
    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        arrays = {"weights": store.put(f"{prefix}weights", self.weights),
                  "means": store.put(f"{prefix}means", self.means),
                  "covariances": store.put(f"{prefix}covariances", self.covs)}
        params: dict[str, Any] = {"columns": list(self.columns),
                                  "n_components": self.n_components,
                                  "reg_covar": self.reg_covar}
        return ModelSpec(kind=self.kind, params=params, arrays=arrays)

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> GaussianMixtureCopula:
        cols = [str(c) for c in spec.params.get("columns", [])]  # type: ignore[union-attr]
        return cls(cols, np.asarray(store.get(spec.arrays["weights"]), dtype=np.float64),
                   np.asarray(store.get(spec.arrays["means"]), dtype=np.float64),
                   np.asarray(store.get(spec.arrays["covariances"]), dtype=np.float64),
                   reg_covar=float(spec.params.get("reg_covar", 1e-3)))  # type: ignore[arg-type]
