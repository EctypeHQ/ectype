"""Regular-vine copula (kind ``"vine_copula"``) over latent standard-normal scores.

The model works on pseudo-observations ``u = Phi(z)`` and returns ``z = Phi^-1(u)``, so the
output marginals are exactly N(0, 1).

* **Structure (Dissmann et al. 2013).** Tree 1 is the maximum spanning tree on ``|tau|``
  (Kendall) between variables. Tree ``t`` connects edges of tree ``t-1`` that share a node
  (proximity condition) and is again a maximum spanning tree on ``|tau|`` of the conditional
  pseudo-observations. Trees beyond ``trunc_level`` (default 3) are independence: they are not
  stored at all (a *truncated* R-vine).
* **Pair families.** Independence, Gaussian, Student-t, Frank, and Clayton and Gumbel with
  rotations 0/90/180/270, chosen per edge by AIC. A Kendall-tau independence pre-test
  (``indep_level``) assigns independence to clearly unrelated pairs.
* **h-functions.** ``h(u|v) = dC(u, v)/dv`` and their inverses are implemented in numpy /
  ``scipy.special`` (closed forms, except Gumbel's inverse: vectorised bisection on the normal
  scale).
* **Sampling.** Inverse Rosenblatt: variables are peeled off as leaves of the (truncated) vine,
  then drawn in reverse order, each by inverting its chain of h-functions given the
  conditional pseudo-observations of the already-drawn variables.

The spec stores the structure (edges as ``[a, b, conditioning]`` column indices), families and
rotations in ``params`` and the pair parameters (coarsened) as an ``(E, 2)`` array.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import integrate, optimize, special, stats

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import coarsen
from ectype.fingerprint.schema import DisclosurePolicySpec, ModelSpec
from ectype.models.base import JOINTS, JointModel
from ectype.models.copulas import _check_z

EPS = 1e-12
FAMILIES = ("independence", "gaussian", "student_t", "clayton", "gumbel", "frank")
DEFAULT_FAMILIES = ("gaussian", "student_t", "clayton", "gumbel", "frank")
ROTATED = ("clayton", "gumbel")
N_PARAMS = {"independence": 0, "gaussian": 1, "student_t": 2, "clayton": 1, "gumbel": 1,
            "frank": 1}
MAX_FIT_ROWS = 10_000
_TRANSPOSE = {0: 0, 90: 270, 180: 180, 270: 90}


def _clip(u: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(u, dtype=np.float64), EPS, 1.0 - EPS)


# ---------------------------------------------------------------------------------------------
# Base (unrotated, exchangeable) families: h(u|v) = dC/dv, its inverse, and log density
# ---------------------------------------------------------------------------------------------

def _t_scale(y: np.ndarray, rho: float, nu: float) -> np.ndarray:
    return np.sqrt((nu + y * y) * (1.0 - rho * rho) / (nu + 1.0))


def _gumbel_log_h(u: np.ndarray, v: np.ndarray, th: float) -> np.ndarray:
    x, y = -np.log(u), -np.log(v)
    ls = np.logaddexp(th * np.log(x), th * np.log(y))
    a = np.exp(ls / th)
    return -a + (1.0 / th - 1.0) * ls + (th - 1.0) * np.log(y) + y


def _log_abs_expm1(x: np.ndarray) -> np.ndarray:
    """``log|e^x - 1|`` without overflow for large positive ``x``."""
    x = np.asarray(x, dtype=np.float64)
    pos = x > 0
    with np.errstate(divide="ignore"):
        return np.where(pos, x + np.log(-np.expm1(-np.abs(x))), np.log(-np.expm1(-np.abs(x))))


def _base_h(fam: str, u: np.ndarray, v: np.ndarray, p1: float, p2: float) -> np.ndarray:
    u, v = _clip(u), _clip(v)
    if fam == "independence":
        return u
    if fam == "gaussian":
        return special.ndtr((special.ndtri(u) - p1 * special.ndtri(v)) / math.sqrt(1 - p1 * p1))
    if fam == "student_t":
        x, y = special.stdtrit(p2, u), special.stdtrit(p2, v)
        return special.stdtr(p2 + 1.0, (x - p1 * y) / _t_scale(y, p1, p2))
    if fam == "clayton":
        lu, lv = np.log(u), np.log(v)
        s = np.logaddexp(-p1 * lu, -p1 * lv)
        big_l = s + np.log1p(-np.exp(-s))
        return np.exp((-p1 - 1.0) * lv + (-1.0 - 1.0 / p1) * big_l)
    if fam == "gumbel":
        return np.exp(_gumbel_log_h(u, v, p1))
    if fam == "frank":
        # h = 1 / (1 + r) with r = -e^{tv} expm1(t(u-1)) / expm1(tu) >= 0 for either sign of t;
        # in log space this has no cancellation at large |theta| (the textbook
        # (b+1) a / (expm1(-t) + a b) form loses digits when the denominator nearly cancels)
        log_r = (p1 * v + _log_abs_expm1(p1 * (u - 1.0)) - _log_abs_expm1(p1 * u))
        return special.expit(-log_r)
    raise ValueError(f"unknown pair-copula family {fam!r}")


def _base_hinv(fam: str, p: np.ndarray, v: np.ndarray, p1: float, p2: float) -> np.ndarray:
    p, v = _clip(p), _clip(v)
    if fam == "independence":
        return p
    if fam == "gaussian":
        return special.ndtr(special.ndtri(p) * math.sqrt(1 - p1 * p1) + p1 * special.ndtri(v))
    if fam == "student_t":
        y = special.stdtrit(p2, v)
        return special.stdtr(p2, special.stdtrit(p2 + 1.0, p) * _t_scale(y, p1, p2) + p1 * y)
    if fam == "clayton":
        lp, lv = np.log(p), np.log(v)
        t = (-p1 / (1.0 + p1)) * (lp + (p1 + 1.0) * lv)
        log_w = t + np.log1p(np.exp(-t) - np.exp((p1 / (1.0 + p1)) * lp))
        return np.exp(-log_w / p1)
    if fam == "frank":
        # u = -log(1 + a) / theta with a = p (e^-t - 1) / (1 + (1 - p)(e^-tv - 1)). In closed
        # form 1 + a = ((1-p) e^-tv + p e^-t) / ((1-p) e^-tv + p); evaluating both sums in log
        # space avoids the cancellation in 1 + a near 0 at large |theta|.
        lp, lq = np.log(p), np.log1p(-p)
        log_num = np.logaddexp(lq - p1 * v, lp - p1)
        log_den = np.logaddexp(lq - p1 * v, lp)
        return -(log_num - log_den) / p1
    if fam == "gumbel":
        lo = np.full(p.shape, -9.0)
        hi = np.full(p.shape, 9.0)
        lp = np.log(p)
        for _ in range(56):
            mid = 0.5 * (lo + hi)
            up = _gumbel_log_h(_clip(special.ndtr(mid)), v, p1) < lp
            lo = np.where(up, mid, lo)
            hi = np.where(up, hi, mid)
        return special.ndtr(0.5 * (lo + hi))
    raise ValueError(f"unknown pair-copula family {fam!r}")


def _base_logc(fam: str, u: np.ndarray, v: np.ndarray, p1: float, p2: float) -> np.ndarray:
    u, v = _clip(u), _clip(v)
    if fam == "independence":
        return np.zeros(np.broadcast(u, v).shape)
    if fam == "gaussian":
        x, y = special.ndtri(u), special.ndtri(v)
        r2 = 1.0 - p1 * p1
        return -0.5 * math.log(r2) - (p1 * p1 * (x * x + y * y) - 2 * p1 * x * y) / (2 * r2)
    if fam == "student_t":
        nu, rho = p2, p1
        x, y = special.stdtrit(nu, u), special.stdtrit(nu, v)
        r2 = 1.0 - rho * rho
        log2 = (special.gammaln((nu + 2) / 2) - special.gammaln(nu / 2) - math.log(nu * math.pi)
                - 0.5 * math.log(r2)
                - (nu + 2) / 2 * np.log1p((x * x - 2 * rho * x * y + y * y) / (nu * r2)))
        c1 = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * math.log(nu * math.pi)
        log1 = 2 * c1 - (nu + 1) / 2 * (np.log1p(x * x / nu) + np.log1p(y * y / nu))
        return log2 - log1
    if fam == "clayton":
        lu, lv = np.log(u), np.log(v)
        s = np.logaddexp(-p1 * lu, -p1 * lv)
        big_l = s + np.log1p(-np.exp(-s))
        return math.log1p(p1) + (-p1 - 1.0) * (lu + lv) + (-2.0 - 1.0 / p1) * big_l
    if fam == "gumbel":
        x, y = -np.log(u), -np.log(v)
        lx, ly = np.log(x), np.log(y)
        ls = np.logaddexp(p1 * lx, p1 * ly)
        a = np.exp(ls / p1)
        return (-a + x + y + (p1 - 1.0) * (lx + ly) + (1.0 / p1 - 2.0) * ls
                + np.log(a + p1 - 1.0))
    if fam == "frank":
        cm = -np.expm1(-p1)
        den = cm - np.expm1(-p1 * u) * np.expm1(-p1 * v)
        return math.log(p1 * cm) - p1 * (u + v) - 2.0 * np.log(np.abs(den))
    raise ValueError(f"unknown pair-copula family {fam!r}")


# ---------------------------------------------------------------------------------------------
# Rotations
# ---------------------------------------------------------------------------------------------

def pair_h(fam: str, rot: int, u: np.ndarray, v: np.ndarray, p1: float, p2: float
           ) -> np.ndarray:
    """``h(u|v) = dC_rot(u, v)/dv`` (the conditional CDF of the first argument)."""
    u, v = _clip(u), _clip(v)
    if rot == 0:
        return _base_h(fam, u, v, p1, p2)
    if rot == 90:
        return 1.0 - _base_h(fam, 1.0 - u, v, p1, p2)
    if rot == 180:
        return 1.0 - _base_h(fam, 1.0 - u, 1.0 - v, p1, p2)
    if rot == 270:
        return _base_h(fam, u, 1.0 - v, p1, p2)
    raise ValueError(f"invalid rotation {rot}")


def pair_hinv(fam: str, rot: int, p: np.ndarray, v: np.ndarray, p1: float, p2: float
              ) -> np.ndarray:
    """Inverse of :func:`pair_h` in its first argument."""
    p, v = _clip(p), _clip(v)
    if rot == 0:
        return _base_hinv(fam, p, v, p1, p2)
    if rot == 90:
        return 1.0 - _base_hinv(fam, 1.0 - p, v, p1, p2)
    if rot == 180:
        return 1.0 - _base_hinv(fam, 1.0 - p, 1.0 - v, p1, p2)
    if rot == 270:
        return _base_hinv(fam, p, 1.0 - v, p1, p2)
    raise ValueError(f"invalid rotation {rot}")


def pair_logc(fam: str, rot: int, u: np.ndarray, v: np.ndarray, p1: float, p2: float
              ) -> np.ndarray:
    u, v = _clip(u), _clip(v)
    if rot == 0:
        return _base_logc(fam, u, v, p1, p2)
    if rot == 90:
        return _base_logc(fam, 1.0 - u, v, p1, p2)
    if rot == 180:
        return _base_logc(fam, 1.0 - u, 1.0 - v, p1, p2)
    if rot == 270:
        return _base_logc(fam, u, 1.0 - v, p1, p2)
    raise ValueError(f"invalid rotation {rot}")


def _debye1(x: float) -> float:
    if abs(x) < 1e-8:
        return 1.0
    val, _ = integrate.quad(lambda t: t / math.expm1(t) if t != 0 else 1.0, 0.0, x)
    return val / x


def pair_tau(fam: str, rot: int, p1: float, p2: float = 0.0) -> float:
    """Kendall's tau implied by a (rotated) pair copula."""
    if fam == "independence":
        tau = 0.0
    elif fam in ("gaussian", "student_t"):
        tau = 2.0 / math.pi * math.asin(p1)
    elif fam == "clayton":
        tau = p1 / (p1 + 2.0)
    elif fam == "gumbel":
        tau = 1.0 - 1.0 / p1
    elif fam == "frank":
        tau = 1.0 - 4.0 / p1 * (1.0 - _debye1(p1))
    else:
        raise ValueError(f"unknown pair-copula family {fam!r}")
    return -tau if rot in (90, 270) else tau


def pair_lower_tail(fam: str, rot: int, p1: float, p2: float = 0.0) -> float:
    """Lower tail-dependence coefficient lambda_L of the (rotated) pair copula."""
    if fam == "student_t":
        return float(2.0 * special.stdtr(p2 + 1.0,
                                         -math.sqrt((p2 + 1.0) * (1 - p1) / (1 + p1))))
    if fam == "clayton" and rot == 0:
        return 2.0 ** (-1.0 / p1)
    if fam == "gumbel" and rot == 180:
        return 2.0 - 2.0 ** (1.0 / p1)
    return 0.0


# ---------------------------------------------------------------------------------------------
# Pair-copula fitting
# ---------------------------------------------------------------------------------------------

@dataclass
class PairCopula:
    family: str = "independence"
    rotation: int = 0
    p1: float = 0.0
    p2: float = 0.0
    loglik: float = 0.0
    aic: float = 0.0

    def h1(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """F(first | second)."""
        return pair_h(self.family, self.rotation, u, v, self.p1, self.p2)

    def h2(self, v: np.ndarray, u: np.ndarray) -> np.ndarray:
        """F(second | first)."""
        return pair_h(self.family, _TRANSPOSE[self.rotation], v, u, self.p1, self.p2)

    def hinv1(self, p: np.ndarray, v: np.ndarray) -> np.ndarray:
        return pair_hinv(self.family, self.rotation, p, v, self.p1, self.p2)

    def hinv2(self, p: np.ndarray, u: np.ndarray) -> np.ndarray:
        return pair_hinv(self.family, _TRANSPOSE[self.rotation], p, u, self.p1, self.p2)

    def logc(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return pair_logc(self.family, self.rotation, u, v, self.p1, self.p2)

    @property
    def tau(self) -> float:
        return pair_tau(self.family, self.rotation, self.p1, self.p2)


def _nll(fam: str, rot: int, u: np.ndarray, v: np.ndarray, p1: float, p2: float) -> float:
    with np.errstate(all="ignore"):
        ll = pair_logc(fam, rot, u, v, p1, p2)
    s = float(np.sum(ll))
    return -s if math.isfinite(s) else 1e300


def _fit_one(fam: str, rot: int, u: np.ndarray, v: np.ndarray, tau: float
             ) -> tuple[float, float, float]:
    """MLE for one (family, rotation). Returns ``(p1, p2, loglik)``."""
    opts = {"xatol": 1e-4}
    if fam == "gaussian":
        r = optimize.minimize_scalar(lambda x: _nll(fam, rot, u, v, x, 0.0),
                                     bounds=(-0.995, 0.995), method="bounded", options=opts)
        return float(r.x), 0.0, -float(r.fun)
    if fam == "student_t":
        rho = float(np.clip(math.sin(math.pi * tau / 2.0), -0.995, 0.995))
        r = optimize.minimize_scalar(lambda ln: _nll(fam, rot, u, v, rho, math.exp(ln)),
                                     bounds=(math.log(2.1), math.log(50.0)), method="bounded",
                                     options=opts)
        return rho, float(math.exp(r.x)), -float(r.fun)
    if fam == "clayton":
        bounds = (1e-3, 28.0)
    elif fam == "gumbel":
        bounds = (1.0 + 1e-4, 20.0)
    elif fam == "frank":
        bounds = (1e-3, 35.0) if tau >= 0 else (-35.0, -1e-3)
    else:
        raise ValueError(fam)
    r = optimize.minimize_scalar(lambda x: _nll(fam, rot, u, v, x, 0.0), bounds=bounds,
                                 method="bounded", options=opts)
    return float(r.x), 0.0, -float(r.fun)


def _kendall_tau(u: np.ndarray, v: np.ndarray) -> float:
    t = stats.kendalltau(u, v).statistic
    return 0.0 if not np.isfinite(t) else float(t)


def fit_pair(u: np.ndarray, v: np.ndarray, *, families: tuple[str, ...] = DEFAULT_FAMILIES,
             indep_level: float | None = 0.05, tau: float | None = None) -> PairCopula:
    """Select the pair-copula family/rotation by AIC (independence has AIC 0)."""
    u, v = _clip(u), _clip(v)
    n = len(u)
    tau = _kendall_tau(u, v) if tau is None else tau
    best = PairCopula()
    if n < 3:
        return best
    if indep_level is not None:
        stat = abs(tau) * math.sqrt(9.0 * n * (n - 1) / (2.0 * (2 * n + 5)))
        if 2.0 * special.ndtr(-stat) > indep_level:
            return best
    for fam in families:
        rots = ((0, 180) if tau >= 0 else (90, 270)) if fam in ROTATED else (0,)
        for rot in rots:
            p1, p2, ll = _fit_one(fam, rot, u, v, tau)
            aic = 2.0 * N_PARAMS[fam] - 2.0 * ll
            if aic < best.aic:
                best = PairCopula(fam, rot, p1, p2, ll, aic)
    return best


# ---------------------------------------------------------------------------------------------
# Vine structure
# ---------------------------------------------------------------------------------------------

@dataclass
class VineEdge:
    tree: int                 # 1-based tree level
    a: int
    b: int
    cond: tuple[int, ...]     # sorted conditioning set
    pair: PairCopula

    @property
    def all_vars(self) -> frozenset[int]:
        return frozenset((self.a, self.b, *self.cond))


def _key(var: int, cond: frozenset[int] | set[int] | tuple[int, ...]) -> tuple[int, frozenset[int]]:
    return var, frozenset(cond)


def _max_spanning_tree(m: int, cands: list[tuple[float, int, int, Any]]) -> list[Any]:
    """Prim's algorithm on a candidate edge list ``(weight, i, j, payload)``; returns
    payloads of the chosen edges. Ties break deterministically on candidate order."""
    adj: dict[int, list[tuple[float, int, int, int]]] = {i: [] for i in range(m)}
    for idx, (w, i, j, _) in enumerate(cands):
        adj[i].append((-w, idx, i, j))
        adj[j].append((-w, idx, j, i))
    seen = {0}
    heap = list(adj[0])
    heapq.heapify(heap)
    chosen = []
    while heap and len(seen) < m:
        _, idx, _, j = heapq.heappop(heap)
        if j in seen:
            continue
        seen.add(j)
        chosen.append(cands[idx][3])
        for item in adj[j]:
            if item[3] not in seen:
                heapq.heappush(heap, item)
    if len(seen) < m:
        raise RuntimeError("vine candidate graph is disconnected")
    return chosen


def _peel_order(d: int, edges: list[VineEdge]) -> tuple[list[int], dict[int, list[VineEdge]]]:
    """Leaf-peeling order and each variable's chain of edges (ascending tree)."""
    remaining = list(edges)
    alive = set(range(d))
    order: list[int] = []
    chains: dict[int, list[VineEdge]] = {}
    while alive:
        pick = None
        for x in sorted(alive):
            mine = [e for e in remaining if x in (e.a, e.b)]
            if any(x in e.cond for e in remaining):
                continue
            levels = sorted(e.tree for e in mine)
            if levels != list(range(1, len(levels) + 1)):
                continue
            if len(alive) > 1 and any(e.tree == 1 for e in remaining) and not levels:
                continue
            pick = (x, sorted(mine, key=lambda e: e.tree))
            break
        if pick is None:
            raise RuntimeError("invalid vine structure: no leaf to peel")
        x, chain = pick
        order.append(x)
        chains[x] = chain
        ids = {id(e) for e in chain}
        remaining = [e for e in remaining if id(e) not in ids]
        alive.discard(x)
    return order, chains


# ---------------------------------------------------------------------------------------------
# The joint model
# ---------------------------------------------------------------------------------------------

@JOINTS.register()
class VineCopula(JointModel):
    kind = "vine_copula"

    def __init__(self, columns: list[str], edges: list[VineEdge], trunc_level: int = 3) -> None:
        self.columns = list(columns)
        self.edges = sorted(edges, key=lambda e: (e.tree, e.a, e.b))
        self.trunc_level = int(trunc_level)
        d = len(self.columns)
        for e in self.edges:
            if not (0 <= e.a < d and 0 <= e.b < d) or any(not 0 <= c < d for c in e.cond):
                raise ValueError("vine edge refers to an unknown column")
            if e.pair.family not in FAMILIES or e.pair.rotation not in _TRANSPOSE:
                raise ValueError(f"invalid pair copula {e.pair.family}/{e.pair.rotation}")
        self._order, self._chains = _peel_order(d, self.edges)

    # -- fitting ------------------------------------------------------------------------------
    @classmethod
    def fit(cls, z: np.ndarray, columns: list[str], *, policy: DisclosurePolicySpec,
            rng: np.random.Generator | None = None, trunc_level: int = 3,
            families: tuple[str, ...] | list[str] = DEFAULT_FAMILIES,
            indep_level: float | None = 0.05, **kwargs: Any) -> VineCopula:
        """Fit a truncated R-vine by Dissmann's algorithm.

        Extra keywords (e.g. ``attenuation``) are accepted for interface compatibility and
        ignored: pair-copula parameters are not linear in the latent correlation.
        """
        z = _check_z(z, columns)
        rng = rng if rng is not None else np.random.default_rng(0)
        n, d = z.shape
        fams = tuple(f for f in families if f != "independence")
        if any(f not in FAMILIES for f in fams):
            raise ValueError(f"unknown families in {families}")
        if n > MAX_FIT_ROWS:
            z = z[np.sort(rng.choice(n, MAX_FIT_ROWS, replace=False))]
        u = _clip(special.ndtr(z))
        pseudo: dict[tuple[int, frozenset[int]], np.ndarray] = {
            _key(j, ()): u[:, j] for j in range(d)}
        edges: list[VineEdge] = []
        prev: list[VineEdge] = []
        for t in range(1, min(max(int(trunc_level), 0), d - 1) + 1):
            cands: list[tuple[float, int, int, Any]] = []
            if t == 1:
                for i in range(d):
                    for j in range(i + 1, d):
                        tau = _kendall_tau(u[:, i], u[:, j])
                        cands.append((abs(tau), i, j, (i, j, (), tau)))
                m = d
            else:
                m = len(prev)
                for i in range(m):
                    for j in range(i + 1, m):
                        si, sj = prev[i].all_vars, prev[j].all_vars
                        common = si & sj
                        if len(common) != t - 1:
                            continue
                        (a,), (b,) = tuple(si - common), tuple(sj - common)
                        a, b = min(a, b), max(a, b)
                        cond = tuple(sorted(common))
                        tau = _kendall_tau(pseudo[_key(a, cond)], pseudo[_key(b, cond)])
                        cands.append((abs(tau), i, j, (a, b, cond, tau)))
            tree: list[VineEdge] = []
            for a, b, cond, tau in _max_spanning_tree(m, cands):
                ua, ub = pseudo[_key(a, cond)], pseudo[_key(b, cond)]
                pair = fit_pair(ua, ub, families=fams, indep_level=indep_level, tau=tau)
                pair = cls._coarsen_pair(pair, policy)
                edge = VineEdge(t, a, b, cond, pair)
                pseudo[_key(a, (*cond, b))] = pair.h1(ua, ub)
                pseudo[_key(b, (*cond, a))] = pair.h2(ub, ua)
                tree.append(edge)
            edges.extend(tree)
            prev = tree
        return cls(columns, edges, trunc_level=int(trunc_level))

    @staticmethod
    def _coarsen_pair(pair: PairCopula, policy: DisclosurePolicySpec) -> PairCopula:
        p1 = coarsen(pair.p1, policy) if pair.p1 else 0.0
        p2 = coarsen(pair.p2, policy) if pair.p2 else 0.0
        if pair.family in ("gaussian", "student_t"):
            p1 = float(np.clip(p1, -0.995, 0.995))
        elif pair.family == "gumbel":
            p1 = max(p1, 1.0 + 1e-4)
        elif pair.family == "clayton":
            p1 = max(p1, 1e-3)
        elif pair.family == "frank" and p1 == 0.0:
            return PairCopula()
        return PairCopula(pair.family, pair.rotation, p1, p2, pair.loglik, pair.aic)

    # -- density ------------------------------------------------------------------------------
    def copula_logpdf(self, u: np.ndarray) -> np.ndarray:
        """Log copula density at pseudo-observations ``u`` (n, d)."""
        u = _clip(u)
        pseudo = {_key(j, ()): u[:, j] for j in range(u.shape[1])}
        out = np.zeros(len(u))
        for e in self.edges:   # sorted by tree, so inputs exist
            ua, ub = pseudo[_key(e.a, e.cond)], pseudo[_key(e.b, e.cond)]
            out += e.pair.logc(ua, ub)
            pseudo[_key(e.a, (*e.cond, e.b))] = e.pair.h1(ua, ub)
            pseudo[_key(e.b, (*e.cond, e.a))] = e.pair.h2(ub, ua)
        return out

    def logpdf(self, z: np.ndarray) -> np.ndarray:
        """Log density of latent scores (vine copula with N(0, 1) margins)."""
        z = np.asarray(z, dtype=np.float64)
        return (self.copula_logpdf(special.ndtr(z))
                - 0.5 * np.sum(z * z, axis=1) - 0.5 * z.shape[1] * math.log(2 * math.pi))

    # -- sampling -----------------------------------------------------------------------------
    def sample_u(self, n: int, rng: np.random.Generator) -> np.ndarray:
        d = len(self.columns)
        w = rng.random((n, d))
        u = np.empty((n, d))
        cpo: dict[tuple[int, frozenset[int]], np.ndarray] = {}
        for x in reversed(self._order):
            chain = self._chains[x]
            q = _clip(w[:, x])
            for e in reversed(chain):
                other = e.b if e.a == x else e.a
                cpo[_key(x, (*e.cond, other))] = q
                v = cpo[_key(other, e.cond)]
                q = e.pair.hinv1(q, v) if e.a == x else e.pair.hinv2(q, v)
            cpo[_key(x, ())] = q
            u[:, x] = q
            for e in chain:
                other = e.b if e.a == x else e.a
                ux, uo = cpo[_key(x, e.cond)], cpo[_key(other, e.cond)]
                cpo[_key(other, (*e.cond, x))] = (e.pair.h2(uo, ux) if e.a == x
                                                  else e.pair.h1(uo, ux))
        return u

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return special.ndtri(_clip(self.sample_u(n, rng)))

    @property
    def n_parameters(self) -> int:
        return sum(N_PARAMS[e.pair.family] for e in self.edges)

    def summary(self) -> list[dict[str, Any]]:
        """Human-readable edge list (column names, family, rotation, parameters, tau)."""
        c = self.columns
        return [{"tree": e.tree, "pair": [c[e.a], c[e.b]], "given": [c[k] for k in e.cond],
                 "family": e.pair.family, "rotation": e.pair.rotation,
                 "parameters": [e.pair.p1, e.pair.p2], "tau": e.pair.tau} for e in self.edges]

    # -- serialisation ------------------------------------------------------------------------
    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        par = np.array([[e.pair.p1, e.pair.p2] for e in self.edges], dtype=np.float64
                       ).reshape(len(self.edges), 2)
        params: dict[str, Any] = {
            "columns": list(self.columns),
            "trunc_level": self.trunc_level,
            "edges": [[e.tree, e.a, e.b, list(e.cond)] for e in self.edges],
            "families": [e.pair.family for e in self.edges],
            "rotations": [e.pair.rotation for e in self.edges],
        }
        return ModelSpec(kind=self.kind, params=params,
                         arrays={"pair_parameters": store.put(f"{prefix}pair_parameters", par)})

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> VineCopula:
        p = spec.params
        cols = [str(c) for c in p.get("columns", [])]  # type: ignore[union-attr]
        raw_edges = list(p.get("edges", []))  # type: ignore[arg-type]
        fams = [str(f) for f in p.get("families", [])]  # type: ignore[union-attr]
        rots = [int(r) for r in p.get("rotations", [])]  # type: ignore[union-attr]
        par = np.asarray(store.get(spec.arrays["pair_parameters"]), dtype=np.float64
                         ).reshape(-1, 2)
        if not (len(raw_edges) == len(fams) == len(rots) == len(par)):
            raise ValueError("inconsistent vine spec")
        edges = [VineEdge(int(t), int(a), int(b), tuple(sorted(int(c) for c in cond)),
                          PairCopula(f, r, float(q[0]), float(q[1])))
                 for (t, a, b, cond), f, r, q in zip(raw_edges, fams, rots, par)]
        return cls(cols, edges, trunc_level=int(p.get("trunc_level", 3)))  # type: ignore[arg-type]
