"""Joint models over latent standard-normal scores.

* ``GaussianCopula`` (kind ``"gaussian_copula"``): correlation of the latent normal scores
  (Pearson on normal scores, i.e. a rank-based "normal-scores" estimate), Ledoit-Wolf shrinkage
  toward the identity, nearest positive-definite correction (eigenvalue clipping, then rescale
  to unit diagonal) and coarsening to the policy's significant digits. Sampling uses the
  Cholesky factor and ``rng.standard_normal``.
* ``IndependentJoint`` (kind ``"independent"``): the independence baseline.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import coarsen, coarsen_array
from ectype.fingerprint.schema import DisclosurePolicySpec, ModelSpec
from ectype.models.base import JOINTS, JointModel

MIN_EIGENVALUE = 1e-6
#: a latent column whose observed mid-rank variance, relative to a continuous column's 1/12,
#: times the row count (its effective sample size) is below this carries no estimable
#: correlation (constant, or fully determined by its CPT parent): its pairs get ``rho = 0``
MIN_EFFECTIVE_N = 10.0
#: without a row count, the relative mid-rank variance below which a column gets ``rho = 0``
MIN_RELATIVE_VARIANCE = 1e-3


def _check_z(z: np.ndarray, columns: list[str]) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != len(columns):
        raise ValueError(f"latent array shape {z.shape} does not match {len(columns)} columns")
    if not np.all(np.isfinite(z)):
        raise ValueError("latent array contains non-finite values")
    return z


def _standardize(z: np.ndarray) -> np.ndarray:
    x = z - z.mean(axis=0)
    sd = x.std(axis=0)
    ok = sd > 0
    return np.where(ok, x / np.where(ok, sd, 1.0), 0.0)


def sample_correlation(z: np.ndarray) -> np.ndarray:
    """Pearson correlation of the columns of ``z``; constant columns get zero correlation."""
    n, d = z.shape
    x = _standardize(z)
    s = x.T @ x / max(n, 1)
    np.fill_diagonal(s, 1.0)
    return s


def ledoit_wolf_correlation(z: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf shrinkage of the sample correlation toward the identity.

    Columns are standardised and the target is ``I``. Returns ``(R, shrinkage)``.
    """
    n, d = z.shape
    if d == 0:
        return np.zeros((0, 0)), 0.0
    if n < 2:
        return np.eye(d), 1.0
    x = _standardize(z)
    s_raw = x.T @ x / n
    s = s_raw.copy()
    np.fill_diagonal(s, 1.0)
    target = np.eye(d)
    delta2 = float(np.sum((s - target) ** 2))
    if delta2 <= 0:
        return target, 0.0
    # sum_k ||x_k x_k' - S||_F^2 = sum_k ||x_k||^4 - n ||S||_F^2
    sq = np.sum(x * x, axis=1)
    beta2 = float((np.sum(sq ** 2) - n * np.sum(s_raw ** 2)) / n ** 2)
    beta2 = min(max(beta2, 0.0), delta2)
    lam = beta2 / delta2
    return (1.0 - lam) * s + lam * target, lam


def nearest_correlation(r: np.ndarray, min_eig: float = MIN_EIGENVALUE) -> np.ndarray:
    """Clip eigenvalues at ``min_eig`` and rescale to unit diagonal (symmetric, PD)."""
    r = 0.5 * (r + r.T)
    w, v = np.linalg.eigh(r)
    if w.min() < min_eig:
        r = (v * np.maximum(w, min_eig)) @ v.T
    dg = np.sqrt(np.clip(np.diag(r), 1e-300, None))
    r = r / np.outer(dg, dg)
    r = 0.5 * (r + r.T)
    np.fill_diagonal(r, 1.0)
    return r


def rank_invert(target: np.ndarray, coef: np.ndarray, *, n: int | None = None,
                bound: float = 0.999, iterations: int = 60) -> np.ndarray:
    """Per-pair latent correlations ``rho`` with ``sum_k coef_ik coef_jk rho^k = target_ij``.

    ``coef`` / ``target`` come from ``encoding.LatentMoments`` (mid-rank Hermite coefficients
    and observed mid-rank covariances), so this is a tie-aware Spearman inversion: for two
    continuous columns it reduces to ``rho = 2 sin(pi rho_S / 6)``, for discrete or
    categorical pairs it is the moment form of the polychoric / polyserial correlation. Each
    entry is solved by vectorised bisection on ``[0, +-bound]``; a target beyond the series'
    reach clips to ``+-bound``. Pairs involving a column whose mid-rank variance is negligible
    (constant, or fully determined by its CPT parent) get ``rho = 0``: its effective sample
    size ``n * 12 * min(var_coef, var_observed)`` is below ``MIN_EFFECTIVE_N`` (``n`` = fit
    rows), or without ``n`` its relative variance is below ``MIN_RELATIVE_VARIANCE``. Such a
    column's covariances are noise divided by near-zero coefficients.
    """
    b = np.asarray(coef, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    k = b.shape[1]
    c = b[:, None, :] * b[None, :, :]                          # (d, d, K)
    sign = np.where(t < 0, -1.0, 1.0)
    goal = np.abs(t)

    def series(rho: np.ndarray) -> np.ndarray:
        x = sign * rho
        acc = np.zeros_like(rho)
        for j in range(k - 1, -1, -1):                          # Horner, powers 1..K
            acc = (acc + c[:, :, j]) * x
        return sign * acc

    lo, hi = np.zeros_like(goal), np.full_like(goal, bound)
    reach = series(hi)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        below = series(mid) < goal
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    rho = np.where(reach <= goal, bound, 0.5 * (lo + hi)) * sign
    rel = 12.0 * np.minimum(np.sum(b * b, axis=1), np.clip(np.diag(t), 0.0, None))
    weak = rel * n < MIN_EFFECTIVE_N if n is not None else rel < MIN_RELATIVE_VARIANCE
    rho = np.where(weak[:, None] | weak[None, :], 0.0, rho)
    np.fill_diagonal(rho, 1.0)
    return 0.5 * (rho + rho.T)


def _safe_cholesky(r: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.cholesky(r)
    except np.linalg.LinAlgError:
        return np.linalg.cholesky(nearest_correlation(r, 1e-4))


@JOINTS.register()
class GaussianCopula(JointModel):
    kind = "gaussian_copula"

    def __init__(self, columns: list[str], corr: np.ndarray, shrinkage: float = 0.0) -> None:
        self.columns = list(columns)
        self.corr = np.asarray(corr, dtype=np.float64)
        if self.corr.shape != (len(self.columns), len(self.columns)):
            raise ValueError("correlation matrix does not match columns")
        self.shrinkage = float(shrinkage)
        self._chol = _safe_cholesky(self.corr) if self.columns else np.zeros((0, 0))

    @classmethod
    def fit(cls, z: np.ndarray, columns: list[str], *, policy: DisclosurePolicySpec,
            rng: np.random.Generator | None = None,
            shrinkage: str | float = "ledoit_wolf",
            attenuation: np.ndarray | None = None,
            hermite: Any = None) -> GaussianCopula:
        """Fit to latent normal scores.

        ``shrinkage`` is ``"ledoit_wolf"`` (default), ``"dn"`` (``lambda = min(1, d/n)``) or a
        fixed intensity in ``[0, 1]``. ``attenuation`` (one factor in ``(0, 1]`` per column,
        e.g. ``MixedEncoder.latent_attenuation``) de-attenuates correlations involving
        jittered discrete/categorical/missing-imputed scores as ``r_ij / (a_i * a_j)``, clipped
        to ``[-0.999, 0.999]`` before the positive-definite correction.

        When rank moments are available -- ``hermite`` is an ``encoding.LatentMoments``, or
        ``attenuation`` is ``MixedEncoder.latent_attenuation`` of a freshly fitted encoder,
        which carries them -- the correlations are instead estimated per pair by
        :func:`rank_invert` (tie-aware Spearman / polychoric-type moment matching) and then
        shrunk with the same intensity. The first-order product over-corrects pairs of
        heavily tied columns and divides noise by ~0 for near-deterministic CPT children.
        """
        z = _check_z(z, columns)
        n, d = z.shape
        if shrinkage == "ledoit_wolf":
            r, lam = ledoit_wolf_correlation(z)
        else:
            lam = min(1.0, d / max(n, 1)) if shrinkage == "dn" else float(shrinkage)
            if not 0.0 <= lam <= 1.0:
                raise ValueError("shrinkage intensity must be in [0, 1]")
            r = (1.0 - lam) * sample_correlation(z) + lam * np.eye(d)
        moments = hermite if hermite is not None else getattr(attenuation, "moments", None)
        if moments is not None and d:
            coef = np.asarray(moments.coef, dtype=np.float64)
            target = np.asarray(moments.target, dtype=np.float64)
            if coef.ndim != 2 or coef.shape[0] != d or target.shape != (d, d)                     or not (np.all(np.isfinite(coef)) and np.all(np.isfinite(target))):
                raise ValueError("rank moments must be a finite (d, K) / (d, d) pair")
            r = (1.0 - lam) * rank_invert(target, coef, n=n) + lam * np.eye(d)
        elif attenuation is not None and d:
            a = np.asarray(attenuation, dtype=np.float64)
            if a.shape != (d,) or not np.all(np.isfinite(a)) or np.any(a <= 0):
                raise ValueError("attenuation must be d positive finite factors")
            a = np.minimum(a, 1.0)
            r = np.clip(r / np.outer(a, a), -0.999, 0.999)
            np.fill_diagonal(r, 1.0)
        if d:
            r = nearest_correlation(r)
            r = coarsen_array(r, policy)
            np.fill_diagonal(r, 1.0)
            r = 0.5 * (r + r.T)
            if np.linalg.eigvalsh(r).min() < MIN_EIGENVALUE * 0.5:
                r = nearest_correlation(r)
        return cls(columns, r, coarsen(float(lam), policy) if lam else 0.0)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        d = len(self.columns)
        e = rng.standard_normal((n, d))
        return e @ self._chol.T if d else e

    @property
    def n_parameters(self) -> int:
        d = len(self.columns)
        return d * (d - 1) // 2

    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        ref = store.put(f"{prefix}correlation", self.corr)
        params: dict[str, Any] = {"columns": list(self.columns), "shrinkage": self.shrinkage}
        return ModelSpec(kind=self.kind, params=params, arrays={"correlation": ref})

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> GaussianCopula:
        cols = [str(c) for c in spec.params.get("columns", [])]  # type: ignore[union-attr]
        corr = np.asarray(store.get(spec.arrays["correlation"]), dtype=np.float64)
        return cls(cols, corr, float(spec.params.get("shrinkage", 0.0)))  # type: ignore[arg-type]


@JOINTS.register()
class IndependentJoint(JointModel):
    kind = "independent"

    def __init__(self, columns: list[str]) -> None:
        self.columns = list(columns)

    @classmethod
    def fit(cls, z: np.ndarray, columns: list[str], *, policy: DisclosurePolicySpec,
            rng: np.random.Generator | None = None) -> IndependentJoint:
        _check_z(z, columns)
        return cls(columns)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.standard_normal((n, len(self.columns)))

    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        return ModelSpec(kind=self.kind, params={"columns": list(self.columns)})

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> IndependentJoint:
        return cls([str(c) for c in spec.params.get("columns", [])])  # type: ignore[union-attr]
