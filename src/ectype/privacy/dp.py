"""Differential-privacy building blocks for marginals and the copula (M29, optional DP mode).

.. important::
   **Full-pipeline DP fitting is NOT wired into the Profiler in this release.** The functions
   here are tested building blocks only. A fingerprint fitted by :class:`~ectype.
   profiler.Profiler` under the ``strict``/``standard``/``research`` disclosure policies is not
   differentially private and never claims to be. The coordinator will integrate these
   mechanisms behind a separate ``"dp"`` policy type later; that integration must route every
   data-dependent fitting step (structural stats, marginals, correlation, targets) through one
   :class:`PrivacyAccountant` and record ε, δ and the accountant log in the manifest.

Adjacency model
---------------
All mechanisms assume **add/remove-one-row** adjacency, with the row count ``n`` treated as
public (it is recorded in every manifest). Per-mechanism sensitivities:

* :func:`dp_categorical`: histogram counts, L1 sensitivity 1 -> Laplace(1/ε).
* :func:`dp_quantiles`: histogram over fixed, data-independent ``bounds``; L1 sensitivity 1
  -> Laplace(1/ε). Values outside ``bounds`` are clipped first (the bounds must be public).
* :func:`dp_correlation`: rows are clipped to L2 norm ``clip``; the unnormalized second-moment
  matrix ``sum x x^T`` then has L2 (Frobenius) sensitivity ``clip**2`` -> Gaussian mechanism
  with σ calibrated by the analytic Gaussian mechanism (Balle & Wang 2018): the smallest σ
  whose exact privacy curve meets the target δ at ε, valid for every ε > 0.

Everything after the noise (clipping counts at zero, normalizing, inverting the CDF,
projecting to the nearest positive-definite correlation) is post-processing and costs no
budget. Budgets compose by **basic sequential composition** (ε and δ add up) in
:class:`PrivacyAccountant`.

Sampling uses in-engine inverse CDFs on ``rng.random`` draws (no global RNG state).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import special

from ectype.errors import PolicyError
from ectype.models.copulas import nearest_correlation

ADJACENCY = "add/remove one row; row count n treated as public"

__all__ = [
    "ADJACENCY",
    "BudgetExceededError",
    "PrivacyAccountant",
    "dp_categorical",
    "dp_correlation",
    "dp_quantiles",
    "gaussian_delta",
    "gaussian_sigma",
    "laplace_noise",
]


class BudgetExceededError(PolicyError):
    """A spend would exceed the accountant's ε or δ budget."""


# ---------------------------------------------------------------------------------------------
# Accountant
# ---------------------------------------------------------------------------------------------


@dataclass
class PrivacyAccountant:
    """Basic sequential composition: total ε = Σ ε_i, total δ = Σ δ_i.

    :meth:`spend` checks the budget *before* recording, so a mechanism that would overspend
    raises :class:`BudgetExceededError` and must not release its output.
    """

    epsilon: float
    delta: float = 0.0
    log: list[dict[str, Any]] = field(default_factory=list)
    adjacency: str = ADJACENCY
    _tol: float = 1e-12

    def __post_init__(self) -> None:
        if not (self.epsilon > 0 and math.isfinite(self.epsilon)):
            raise ValueError("epsilon budget must be a positive finite number")
        if not (0.0 <= self.delta < 1.0):
            raise ValueError("delta budget must be in [0, 1)")

    @property
    def spent_epsilon(self) -> float:
        return float(sum(e["epsilon"] for e in self.log))

    @property
    def spent_delta(self) -> float:
        return float(sum(e["delta"] for e in self.log))

    @property
    def remaining_epsilon(self) -> float:
        return max(0.0, self.epsilon - self.spent_epsilon)

    @property
    def remaining_delta(self) -> float:
        return max(0.0, self.delta - self.spent_delta)

    def can_spend(self, epsilon: float, delta: float = 0.0) -> bool:
        return (self.spent_epsilon + epsilon <= self.epsilon + self._tol
                and self.spent_delta + delta <= self.delta + self._tol)

    def spend(self, epsilon: float, delta: float = 0.0, *, label: str = "",
              mechanism: str = "") -> None:
        _check_eps(epsilon)
        if delta < 0:
            raise ValueError("delta must be >= 0")
        if not self.can_spend(epsilon, delta):
            raise BudgetExceededError(
                f"privacy budget exceeded by {label or mechanism or 'operation'!r}: "
                f"spent ε={self.spent_epsilon:.6g}, δ={self.spent_delta:.3g}; requested "
                f"ε={epsilon:.6g}, δ={delta:.3g}; budget ε={self.epsilon:.6g}, "
                f"δ={self.delta:.3g}")
        self.log.append({"label": label, "mechanism": mechanism, "epsilon": float(epsilon),
                         "delta": float(delta)})

    def to_dict(self) -> dict[str, Any]:
        return {"composition": "basic_sequential", "adjacency": self.adjacency,
                "epsilon_budget": self.epsilon, "delta_budget": self.delta,
                "epsilon_spent": self.spent_epsilon, "delta_spent": self.spent_delta,
                "log": [dict(e) for e in self.log]}


def _check_eps(epsilon: float) -> None:
    if not (isinstance(epsilon, int | float) and epsilon > 0 and math.isfinite(epsilon)):
        raise ValueError(f"epsilon must be a positive finite number, got {epsilon!r}")


def _charge(acc: PrivacyAccountant | None, eps: float, delta: float, label: str | None,
            mechanism: str) -> None:
    if acc is not None:
        acc.spend(eps, delta, label=label or mechanism, mechanism=mechanism)


# ---------------------------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------------------------


def laplace_noise(scale: float, size: int | tuple[int, ...], rng: np.random.Generator
                  ) -> np.ndarray:
    """Laplace(0, scale) by inverse CDF."""
    u = rng.random(size) - 0.5
    return -scale * np.sign(u) * np.log1p(-2.0 * np.abs(u))


def gaussian_delta(sensitivity: float, sigma: float, epsilon: float) -> float:
    """Exact δ(ε) of the Gaussian mechanism with L2 sensitivity Δ and noise scale σ
    (Balle & Wang 2018, Theorem 8)::

        δ = Φ(Δ/(2σ) - εσ/Δ) - e^ε Φ(-Δ/(2σ) - εσ/Δ)

    The second term is evaluated in log space (``log_ndtr``) so large ε does not overflow.
    """
    a = sensitivity / (2.0 * sigma)
    b = epsilon * sigma / sensitivity
    first = float(special.ndtr(a - b))
    second = math.exp(min(epsilon + float(special.log_ndtr(-a - b)), 700.0))
    return max(0.0, first - second)


def gaussian_sigma(sensitivity: float, epsilon: float, delta: float) -> float:
    """Noise scale of the **analytic Gaussian mechanism** (Balle & Wang 2018).

    Returns (up to bisection tolerance, rounded up) the smallest σ whose exact privacy curve
    satisfies ``gaussian_delta(Δ, σ, ε) <= δ``. Unlike the classical bound
    ``Δ sqrt(2 ln(1.25/δ)) / ε``, this is valid for every ε > 0 (including ε > 1) and is
    never larger than the classical scale where that one applies.
    """
    _check_eps(epsilon)
    if not (0.0 < delta < 1.0):
        raise ValueError("the Gaussian mechanism needs 0 < delta < 1")
    if not (sensitivity > 0 and math.isfinite(sensitivity)):
        raise ValueError("sensitivity must be a positive finite number")
    # δ(σ) decreases monotonically in σ; bracket then bisect (in log σ)
    hi = sensitivity
    while gaussian_delta(sensitivity, hi, epsilon) > delta:
        hi *= 2.0
    lo = hi / 2.0
    while lo > 1e-300 and gaussian_delta(sensitivity, lo, epsilon) <= delta:
        hi, lo = lo, lo / 2.0
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if mid <= lo or mid >= hi:
            break
        if gaussian_delta(sensitivity, mid, epsilon) <= delta:
            hi = mid
        else:
            lo = mid
    return hi          # the upper end always satisfies the δ condition


# ---------------------------------------------------------------------------------------------
# Mechanisms
# ---------------------------------------------------------------------------------------------


def dp_categorical(counts: np.ndarray, epsilon: float, rng: np.random.Generator, *,
                   accountant: PrivacyAccountant | None = None, label: str | None = None
                   ) -> np.ndarray:
    """ε-DP category probabilities from histogram counts.

    Adds Laplace(1/ε) noise to each count (L1 sensitivity 1 under add/remove-one), clips at
    zero and normalizes. If every noisy count is zero the result is uniform. The *category
    list* must be public (e.g. a declared domain); releasing data-derived labels is not
    covered by this mechanism.
    """
    _check_eps(epsilon)
    c = np.asarray(counts, dtype=np.float64)
    if c.ndim != 1 or c.size == 0:
        raise ValueError("counts must be a non-empty 1-D array")
    if np.any(c < 0) or not np.all(np.isfinite(c)):
        raise ValueError("counts must be finite and non-negative")
    _charge(accountant, epsilon, 0.0, label, "laplace_histogram")
    noisy = np.maximum(c + laplace_noise(1.0 / epsilon, c.size, rng), 0.0)
    tot = noisy.sum()
    return noisy / tot if tot > 0 else np.full(c.size, 1.0 / c.size)


def dp_quantiles(x: np.ndarray, levels: np.ndarray, epsilon: float,
                 bounds: tuple[float, float], rng: np.random.Generator, *, n_bins: int = 64,
                 accountant: PrivacyAccountant | None = None, label: str | None = None
                 ) -> np.ndarray:
    """ε-DP quantiles at probability ``levels`` via a noisy histogram over public ``bounds``.

    Values are clipped to ``bounds`` and binned into ``n_bins`` equal-width bins; Laplace(1/ε)
    noise is added to the counts (one row changes one count by 1), which are clipped at zero,
    and the piecewise-linear CDF is inverted. Output is non-decreasing and inside ``bounds``.
    NaNs are dropped (their count is not released). Resolution is at best one bin width.
    """
    _check_eps(epsilon)
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError("bounds must be finite with lo < hi")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    q = np.asarray(levels, dtype=np.float64)
    if np.any((q < 0) | (q > 1)) or not np.all(np.isfinite(q)):
        raise ValueError("levels must lie in [0, 1]")
    _charge(accountant, epsilon, 0.0, label, "laplace_histogram_quantiles")
    v = np.asarray(x, dtype=np.float64)
    v = np.clip(v[np.isfinite(v)], lo, hi)
    edges = np.linspace(lo, hi, n_bins + 1)
    counts, _ = np.histogram(v, bins=edges)
    noisy = np.maximum(counts + laplace_noise(1.0 / epsilon, n_bins, rng), 0.0)
    tot = noisy.sum()
    if tot <= 0:
        noisy, tot = np.ones(n_bins), float(n_bins)
    cdf = np.concatenate([[0.0], np.cumsum(noisy) / tot])
    cdf[-1] = 1.0
    # invert: for empty bins the CDF is flat; take the leftmost edge reaching level q
    # (np.interp needs strictly increasing xp, so search explicitly)
    j = np.clip(np.searchsorted(cdf, q, side="left"), 1, n_bins)
    c0, c1 = cdf[j - 1], cdf[j]
    w = np.where(c1 > c0, (q - c0) / np.where(c1 > c0, c1 - c0, 1.0), 0.0)
    out = edges[j - 1] + np.clip(w, 0.0, 1.0) * (edges[j] - edges[j - 1])
    out = np.clip(out, lo, hi)
    order = np.argsort(q, kind="stable")
    out[order] = np.maximum.accumulate(out[order])  # monotone in the level
    return out


def dp_correlation(z: np.ndarray, epsilon: float, rng: np.random.Generator, *,
                   delta: float = 1e-6, clip: float | None = None,
                   accountant: PrivacyAccountant | None = None, label: str | None = None
                   ) -> np.ndarray:
    """(ε, δ)-DP correlation matrix of latent scores ``z`` (n x d).

    Each row is scaled down to L2 norm at most ``clip`` (default ``2 sqrt(d)``, which leaves
    most standard-normal rows intact; scaling keeps a row's direction). The second-moment
    matrix ``S = sum x x^T`` then has Frobenius sensitivity ``clip**2``; symmetric Gaussian
    noise (upper triangle incl. diagonal, mirrored) with :func:`gaussian_sigma` is added.
    Post-processing: divide by the public ``n``, convert covariance to correlation and project
    to the nearest positive-definite correlation matrix.
    """
    _check_eps(epsilon)
    a = np.asarray(z, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 1:
        raise ValueError("z must be a 2-D array with at least one row")
    if not np.all(np.isfinite(a)):
        raise ValueError("z must be finite")
    n, d = a.shape
    if d == 0:
        return np.zeros((0, 0))
    c = float(clip) if clip is not None else 2.0 * math.sqrt(d)
    if c <= 0:
        raise ValueError("clip must be positive")
    sigma = gaussian_sigma(c * c, epsilon, delta)
    _charge(accountant, epsilon, delta, label, "gaussian_second_moment")
    norms = np.linalg.norm(a, axis=1)
    a = a * np.minimum(1.0, c / np.maximum(norms, 1e-300))[:, None]
    s = a.T @ a
    iu = np.triu_indices(d)
    noise = np.zeros((d, d))
    noise[iu] = sigma * special.ndtri(_open_unit(rng, len(iu[0])))
    noise = noise + np.triu(noise, 1).T
    cov = (s + noise) / n
    dg = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    r = cov / np.outer(dg, dg)
    r = np.clip(r, -1.0, 1.0)
    np.fill_diagonal(r, 1.0)
    return nearest_correlation(r)


def _open_unit(rng: np.random.Generator, n: int) -> np.ndarray:
    u = rng.random(n)
    return np.clip(u, np.finfo(float).tiny, 1.0 - np.finfo(float).eps)
