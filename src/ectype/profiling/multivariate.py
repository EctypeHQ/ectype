"""Multivariate profiling: higher-order interaction screening and joint-model escalation.

* :func:`screen_interactions` looks for three-way interactions that pairwise dependence does
  not explain. Each column is quantile-binned (columns with few distinct values keep their
  values; missing values get their own bin) and the *interaction information*

      II(a; b; c) = I(a; b | c) - I(a; b)
                  = H(ab) + H(ac) + H(bc) - H(a) - H(b) - H(c) - H(abc)

  is estimated with Miller-Madow corrected plug-in entropies (nats). It is symmetric in
  ``(a, b, c)``; a positive value means synergy (e.g. ``c = a XOR b``: every pair is
  independent but ``I(a; b | c) = log 2``). Two references are used:

  - a **permutation null** (``c`` permuted ``n_permutations`` times), giving a z-score and an
    empirical p-value for ``II != 0``;
  - the **pairwise-implied value**: II of data simulated from a Gaussian copula fitted to the
    triple's normal scores and re-binned to the same marginal frequencies. Synergy that a
    pairwise (copula) model already produces, such as a collider ``c = a + b``, is subtracted.

  A triple is reported when its z-score exceeds the Bonferroni-corrected normal critical value
  and its excess over the pairwise-implied II is at least ``min_effect`` nats. Triples are
  pre-ranked by raw II (cheap) so at most ``max_triples`` get the permutation test.

* :func:`recommend_joint` is the escalation rule for the joint model: Gaussian copula,
  Gaussian mixture copula and vine copula are fitted on a training split of the latent scores
  and compared by held-out mean log-likelihood per row minus a BIC-style complexity penalty
  ``k * log(n_train) / (2 * n_train)``. A richer model is recommended only if its penalised
  score beats the Gaussian copula by more than ``max(margin, 2 * SE)``, where SE is the standard
  error of the paired per-row log-likelihood difference on the held-out rows. (The forest
  copula has a ``logpdf`` and may be passed explicitly, but its thousands of leaf parameters
  never clear that penalty, so it is not a default candidate here.)

* :func:`select_joint_by_targets` is what ``Profiler(joint="auto")`` uses. Held-out latent
  likelihood stopped tracking generated-data fidelity once the Gaussian copula's correlation
  was estimated by rank-moment matching (that estimate is not the latent likelihood maximiser,
  so the copula loses on likelihood while generating better data: on UCI credit the mixture
  copula won the likelihood comparison yet passed 303/543 sealed targets against 385). The
  selection therefore fits every candidate exactly as the profiler would, decodes a common
  sample of ``min(n, 5000)`` rows from each, counts the **calibration** targets it passes
  (sealed targets are never looked at) and measures its energy distance to the source rows
  (which sees joint shape, such as mixture modes, that pairwise targets miss). It starts from
  the *baseline*, the default joint model (``models.base.DEFAULT_JOINT``, the chain copula;
  ADR-0015), and another model replaces it only if it is no worse on both and clearly better
  on one. The candidates are :func:`auto_candidates`: the chain, Gaussian, mixture, vine and
  forest copulas, as far as their modules are built-in plug-ins.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from itertools import combinations
from typing import Any

import numpy as np
import polars as pl
from scipy import special, stats

from ectype.fingerprint.disclosure import coarsen, resolve_policy
from ectype.fingerprint.schema import DisclosurePolicySpec
from ectype.models.base import DEFAULT_JOINT, JointModel
from ectype.models.chain import ChainCopula
from ectype.models.copulas import GaussianCopula, nearest_correlation
from ectype.models.forest import ForestCopula
from ectype.models.mixtures import GaussianMixtureCopula
from ectype.models.vines import VineCopula
from ectype.rng import stream

MAX_SCREEN_ROWS = 20_000


# ---------------------------------------------------------------------------------------------
# Interaction screening
# ---------------------------------------------------------------------------------------------

def _n_bins(n: int, policy: DisclosurePolicySpec) -> int:
    per_cell = max(int(policy.rare_cell_min), 5)
    return int(np.clip(math.floor((n / per_cell) ** (1.0 / 3.0)), 2, 5))


def _bin_column(x: np.ndarray, n_bins: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(x)
    codes = np.zeros(len(x), dtype=np.int64)
    if finite.any():
        xf = x[finite]
        uniq = np.unique(xf)
        if len(uniq) <= n_bins:
            codes[finite] = np.searchsorted(uniq, xf)
        else:
            cuts = np.unique(np.quantile(xf, np.linspace(0, 1, n_bins + 1)[1:-1]))
            codes[finite] = np.searchsorted(cuts, xf, side="right")
    if not finite.all():
        codes[~finite] = np.max(codes[finite]) + 1 if finite.any() else 0
    # re-index to 0..k-1
    _, codes = np.unique(codes, return_inverse=True)
    return codes.astype(np.int64)


def _entropy(codes: np.ndarray, n: int) -> float:
    """Miller-Madow corrected plug-in entropy (nats) of integer codes."""
    counts = np.bincount(codes)
    counts = counts[counts > 0]
    p = counts / n
    return float(-np.sum(p * np.log(p)) + (len(counts) - 1) / (2.0 * n))


class _Triple:
    """Entropy bookkeeping for one triple of binned columns."""

    def __init__(self, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
        self.n = len(a)
        self.ka, self.kb, self.kc = int(a.max()) + 1, int(b.max()) + 1, int(c.max()) + 1
        self.a, self.b = a, b
        self.ab = a * self.kb + b
        self.h_a, self.h_b = _entropy(a, self.n), _entropy(b, self.n)
        self.h_ab = _entropy(self.ab, self.n)

    def terms(self, c: np.ndarray) -> dict[str, float]:
        n, kc = self.n, self.kc
        h_c = _entropy(c, n)
        h_ac = _entropy(self.a * kc + c, n)
        h_bc = _entropy(self.b * kc + c, n)
        h_abc = _entropy(self.ab * kc + c, n)
        i_ab = self.h_a + self.h_b - self.h_ab
        i_ac = self.h_a + h_c - h_ac
        i_bc = self.h_b + h_c - h_bc
        i_ab_c = h_ac + h_bc - h_abc - h_c
        return {"I_ab": i_ab, "I_ac": i_ac, "I_bc": i_bc, "I_ab|c": i_ab_c,
                "II": i_ab_c - i_ab}

    def ii(self, c: np.ndarray) -> float:
        return self.terms(c)["II"]


def _normal_scores(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros(len(x))
    ok = np.isfinite(x)
    if ok.sum() > 1:
        r = stats.rankdata(x[ok])
        out[ok] = special.ndtri((r - 0.5) / ok.sum())
    return out


def _rebin_like(sim: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Bin standard-normal draws so the bin frequencies match ``codes``'s."""
    p = np.bincount(codes) / len(codes)
    cuts = special.ndtri(np.clip(np.cumsum(p)[:-1], 1e-12, 1 - 1e-12))
    return np.searchsorted(cuts, sim).astype(np.int64)


def _gaussian_implied_ii(scores: np.ndarray, codes: list[np.ndarray],
                         rng: np.random.Generator, reps: int = 2) -> float:
    r = nearest_correlation(np.corrcoef(scores.T))
    chol = np.linalg.cholesky(r)
    n = scores.shape[0]
    vals = []
    for _ in range(reps):
        sim = rng.standard_normal((n, 3)) @ chol.T
        binned = [_rebin_like(sim[:, j], codes[j]) for j in range(3)]
        vals.append(_Triple(binned[0], binned[1], binned[2]).ii(binned[2]))
    return float(np.mean(vals))


def screen_interactions(df_values: np.ndarray, columns: list[str],
                        policy: DisclosurePolicySpec | str | None = None, seed: int = 0,
                        max_triples: int = 500, *, n_permutations: int = 49,
                        alpha: float = 0.05, min_effect: float = 0.01,
                        n_bins: int | None = None) -> list[dict[str, Any]]:
    """Detect three-way interactions not explained by pairwise dependence.

    ``df_values`` is an ``(n, p)`` numeric array (categoricals as integer codes, NaN for
    missing). Returns one dict per detected triple, sorted by decreasing excess interaction
    information::

        {"columns": [a, b, c], "interaction_information": II, "pairwise_implied": II_gauss,
         "excess": II - II_gauss, "z": z, "p_value": p, "n_bins": [ka, kb, kc],
         "mutual_information": {"a|b": .., "a|c": .., "b|c": ..},
         "conditional_mutual_information": {"a,b|c": .., "a,c|b": .., "b,c|a": ..}}

    Values are in nats and coarsened by the policy.
    """
    policy = resolve_policy(policy)
    x = np.asarray(df_values, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(columns):
        raise ValueError("df_values shape does not match columns")
    n, p = x.shape
    if p < 3 or n < 20:
        return []
    rng = stream(seed, "screen_interactions")
    if n > MAX_SCREEN_ROWS:
        x = x[np.sort(rng.choice(n, MAX_SCREEN_ROWS, replace=False))]
        n = MAX_SCREEN_ROWS
    k = n_bins or _n_bins(n, policy)
    codes = [_bin_column(x[:, j], k) for j in range(p)]
    usable = [j for j in range(p) if codes[j].max() >= 1]

    # candidate triples (all, or a seeded random subset when there are too many)
    n_cand = math.comb(len(usable), 3)
    cap = 20 * max_triples
    if n_cand <= cap:
        triples = list(combinations(usable, 3))
    else:
        seen: set[tuple[int, int, int]] = set()
        while len(seen) < cap:
            t = tuple(sorted(int(v) for v in rng.choice(usable, 3, replace=False)))
            seen.add(t)  # type: ignore[arg-type]
        triples = sorted(seen)

    raw = []
    for t in triples:
        tr = _Triple(codes[t[0]], codes[t[1]], codes[t[2]])
        ii = tr.ii(codes[t[2]])
        if ii > min_effect:
            raw.append((ii, t))
    raw.sort(key=lambda r: (-r[0], r[1]))
    raw = raw[:max_triples]
    if not raw:
        return []

    z_crit = float(special.ndtri(1.0 - alpha / max(len(raw), 1)))
    scores: dict[int, np.ndarray] = {}
    found: list[dict[str, Any]] = []
    for _, (ia, ib, ic) in raw:
        tr = _Triple(codes[ia], codes[ib], codes[ic])
        terms = tr.terms(codes[ic])
        ii = terms["II"]
        trng = stream(seed, "screen_interactions", "perm", ia, ib, ic)
        null = np.array([tr.ii(codes[ic][trng.permutation(n)])
                         for _ in range(n_permutations)])
        sd = float(null.std(ddof=1)) if n_permutations > 1 else 0.0
        z = (ii - float(null.mean())) / max(sd, 1e-12)
        p_val = (1.0 + float(np.sum(null >= ii))) / (n_permutations + 1.0)
        for j in (ia, ib, ic):
            if j not in scores:
                scores[j] = _normal_scores(x[:, j])
        implied = _gaussian_implied_ii(np.column_stack([scores[ia], scores[ib], scores[ic]]),
                                       [codes[ia], codes[ib], codes[ic]],
                                       stream(seed, "screen_interactions", "gauss", ia, ib, ic))
        excess = ii - implied
        if z < z_crit or excess < min_effect:
            continue
        # the other two conditional MIs follow from II's symmetry
        i_ac_b = ii + terms["I_ac"]
        i_bc_a = ii + terms["I_bc"]
        a, b, c = columns[ia], columns[ib], columns[ic]

        def _c(v: float) -> float:
            return coarsen(float(v), policy)

        found.append({
            "columns": [a, b, c],
            "interaction_information": _c(ii),
            "pairwise_implied": _c(implied),
            "excess": _c(excess),
            "z": _c(min(z, 1e6)),
            "p_value": _c(p_val),
            "n_bins": [tr.ka, tr.kb, tr.kc],
            "mutual_information": {f"{a}|{b}": _c(terms["I_ab"]), f"{a}|{c}": _c(terms["I_ac"]),
                                   f"{b}|{c}": _c(terms["I_bc"])},
            "conditional_mutual_information": {f"{a},{b}|{c}": _c(terms["I_ab|c"]),
                                               f"{a},{c}|{b}": _c(i_ac_b),
                                               f"{b},{c}|{a}": _c(i_bc_a)},
        })
    found.sort(key=lambda r: -r["excess"])
    return found


# ---------------------------------------------------------------------------------------------
# Joint-model escalation
# ---------------------------------------------------------------------------------------------

def gaussian_copula_logpdf(model: GaussianCopula, z: np.ndarray) -> np.ndarray:
    """Log density of latent scores under a Gaussian copula with N(0, 1) margins."""
    d = z.shape[1]
    chol = np.linalg.cholesky(model.corr)
    sol = np.linalg.solve(chol, z.T)
    return (-0.5 * np.sum(sol * sol, axis=0) - np.sum(np.log(np.diag(chol)))
            - 0.5 * d * math.log(2 * math.pi))


def _logpdf(model: Any, z: np.ndarray) -> np.ndarray:
    if isinstance(model, GaussianCopula):
        return gaussian_copula_logpdf(model, z)
    return np.asarray(model.logpdf(z), dtype=np.float64)


CANDIDATES: dict[str, type[JointModel]] = {"gaussian_copula": GaussianCopula,
              "gaussian_mixture_copula": GaussianMixtureCopula,
              "vine_copula": VineCopula,
              "forest_copula": ForestCopula,
              "chain_copula": ChainCopula}

#: Joint kinds :func:`select_joint_by_targets` fits only when ``candidates`` names them. None
#: at present: the chain copula was here until it became the default joint model and the
#: baseline of ``joint="auto"`` (ADR-0015).
OPT_IN_CANDIDATES: dict[str, type[JointModel]] = {}

#: ``recommend_joint`` ranks models by held-out likelihood minus a BIC-style penalty
#: ``k log(n) / (2 n)``. The forest copula stores thousands of leaf parameters and can never
#: clear that penalty, so by default only the parametric models are compared.
LIKELIHOOD_CANDIDATES: tuple[str, ...] = ("gaussian_copula", "gaussian_mixture_copula",
                                          "vine_copula")


def auto_candidates() -> tuple[str, ...]:
    """The joint kinds ``Profiler(joint="auto")`` compares (the default candidates of
    :func:`select_joint_by_targets`): every entry of ``CANDIDATES`` whose module is a
    built-in plug-in (``ectype.plugins``). A fresh process compiles a fingerprint only if
    ``load_builtin_plugins`` registers its joint kind, so auto never chooses a model that
    could not be loaded again; registering a module there makes its model a candidate."""
    from ectype.plugins import _BUILTIN

    return tuple(kind for kind, cls in CANDIDATES.items() if cls.__module__ in _BUILTIN)


def recommend_joint(z: np.ndarray, columns: list[str], seed: int = 0, *,
                    policy: DisclosurePolicySpec | str | None = None, margin: float = 0.01,
                    test_frac: float = 0.3, max_rows: int = 20_000,
                    candidates: tuple[str, ...] = LIKELIHOOD_CANDIDATES
                    ) -> tuple[str, dict[str, Any]]:
    """Recommend a joint-model kind for latent scores ``z`` (n, d).

    Returns ``(kind, diagnostics)``. ``diagnostics["models"][kind]`` holds the held-out mean
    log-likelihood per row, the complexity penalty, the penalised score, the parameter count,
    the improvement over the Gaussian copula, its standard error and whether it cleared the
    escalation threshold.
    """
    policy = resolve_policy(policy)
    z = np.asarray(z, dtype=np.float64)
    n, d = z.shape if z.ndim == 2 else (0, 0)
    base = "gaussian_copula"
    diags: dict[str, Any] = {"baseline": base, "margin": margin, "models": {}}
    if d < 2 or n < 50:
        diags["reason"] = "too few rows or columns to compare"
        return base, diags
    rng = stream(seed, "recommend_joint")
    if n > max_rows:
        z = z[np.sort(rng.choice(n, max_rows, replace=False))]
        n = max_rows
    perm = rng.permutation(n)
    n_test = max(int(round(n * test_frac)), 10)
    test, train = z[perm[:n_test]], z[perm[n_test:]]
    n_train = len(train)
    kinds = [base] + [k for k in candidates if k != base and k in CANDIDATES]
    ll: dict[str, np.ndarray] = {}
    for kind in kinds:
        model = CANDIDATES[kind].fit(train, list(columns), policy=policy,
                                     rng=stream(seed, "recommend_joint", kind))
        ll[kind] = _logpdf(model, test)
        k = int(model.n_parameters)
        penalty = k * math.log(n_train) / (2.0 * n_train)
        mean_ll = float(np.mean(ll[kind]))
        diags["models"][kind] = {"heldout_loglik": mean_ll, "penalty": penalty,
                                 "score": mean_ll - penalty, "n_parameters": k}
    best, best_score = base, diags["models"][base]["score"]
    for kind in kinds[1:]:
        info = diags["models"][kind]
        diff = ll[kind] - ll[base]
        se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
        gain = info["score"] - diags["models"][base]["score"]
        threshold = max(margin, 2.0 * se)
        info.update({"improvement": gain, "se": se, "threshold": threshold,
                     "eligible": bool(gain > threshold)})
        if info["eligible"] and info["score"] > best_score:
            best, best_score = kind, info["score"]
    diags["chosen"] = best
    return best, diags


def select_joint_by_targets(
        z: np.ndarray, columns: list[str], decode: Callable[[np.ndarray], pl.DataFrame],
        targets: list[Any], schemas: Mapping[str, Any], *, seed: int = 0,
        policy: DisclosurePolicySpec | str | None = None,
        reference: pl.DataFrame | None = None,
        fit_rng: Callable[[str], np.random.Generator] | None = None,
        fit_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
        candidates: tuple[str, ...] | None = None, n_sample: int = 5000,
        min_gain: int = 3, rel_margin: float = 0.02, energy_gain: float = 0.25,
        energy_abs: float = 0.002, baseline: str | None = None,
        energy_slack: float = 0.0) -> tuple[str, JointModel, dict[str, Any]]:
    """Choose the joint model by the fidelity of its generated sample.

    ``candidates`` defaults to :func:`auto_candidates` (the chain copula takes the encoder's
    ``atoms`` and ``values`` through ``fit_kwargs["chain_copula"]``). ``baseline`` is the
    model that is kept unless another one clearly beats it, and is always fitted: by default
    the default joint model (``DEFAULT_JOINT``; the Gaussian copula if that one's module is
    not a built-in plug-in). Every candidate is fitted on all of
    ``z`` with ``fit_rng(kind)`` and ``fit_kwargs[kind]`` (the forest copula, unless given its
    own, gets the encoder moments in ``fit_kwargs["gaussian_copula"]``)
    (so the returned model is the one an explicit ``joint=kind`` would fit), sampled with a
    common random stream (``min(n, n_sample)`` rows), decoded by ``decode`` and scored on

    * the number of calibration ``targets`` it passes (sealed targets are never used), and
    * when ``reference`` (the source feature columns) is given, the energy distance of the
      sample to it (``multivariate.energy``: the joint shape that pairwise targets miss, such
      as the modes of a mixture). Nothing about it is stored.

    With ``margin = max(min_gain, rel_margin * len(targets))``, a candidate beats the
    baseline when it is no worse on either criterion (at most ``margin`` fewer targets passed;
    energy not higher, give or take ``energy_slack``) and clearly better on one: more than
    ``margin`` extra targets passed, or energy lower by a factor ``1 - energy_gain`` and by
    more than ``energy_abs``. Among winners the most targets passed, then the lowest energy,
    wins; otherwise the baseline is kept. Returns ``(kind, fitted model, diagnostics)``.

    Both scores are noisy on a sample of this size: the energy distance of one model varies
    by 0.00007 to 0.00015 (standard deviation over 8 samples of 5,000 rows on two benchmark
    tables, where the distance itself is 0.0004 to 0.0013), and the count of targets passed
    by a few. So the default is replaced only when the two agree: a model that passes more
    targets must not be farther from the source in energy at all. (While the baseline was
    the Gaussian copula, "no worse" allowed 10% + 0.001. Next to the chain copula's energies
    that let the forest copula through on two of nine benchmark tables with an energy a
    third to a half higher, and its data was easier to tell from real rows; ADR-0015.)
    """
    from ectype.fingerprint.targets import evaluate_target
    from ectype.validation.metrics.multivariate import Energy

    pol = resolve_policy(policy)
    z = np.asarray(z, dtype=np.float64)
    n = len(z)
    pool = auto_candidates() if candidates is None else candidates
    known = {**CANDIDATES, **OPT_IN_CANDIDATES}
    if baseline is None:
        baseline = DEFAULT_JOINT if DEFAULT_JOINT in auto_candidates() else "gaussian_copula"
    if baseline not in known:
        raise ValueError(f"unknown baseline joint model {baseline!r}")
    base = baseline
    kinds = [base] + [k for k in pool if k != base and k in known]
    kw = dict(fit_kwargs or {})
    # the forest copula mixes its draws back with the rank-moment correlation when it gets
    # the encoder moments the Gaussian copula is fitted with
    if "forest_copula" in kinds and "forest_copula" not in kw:
        kw["forest_copula"] = {k: v for k, v in dict(kw.get("gaussian_copula", {})).items()
                               if k in ("attenuation", "hermite")}
    m = int(max(1, min(n, n_sample)))
    margin = float(max(min_gain, rel_margin * len(targets)))
    diags: dict[str, Any] = {"method": "calibration_targets+energy", "baseline": base,
                             "n_sample": m, "n_targets": len(targets), "margin": margin,
                             "energy_slack": energy_slack, "models": {}}
    ref_cols = ([schemas[c] for c in reference.columns if c in schemas]
                if reference is not None else [])
    fitted: dict[str, JointModel] = {}
    passed: dict[str, int] = {}
    energy: dict[str, float | None] = {}
    for kind in kinds:
        rng = fit_rng(kind) if fit_rng is not None else stream(seed, "joint", kind)
        try:
            model = known[kind].fit(z, list(columns), policy=pol, rng=rng,
                                    **dict(kw.get(kind, {})))
            sample = decode(model.sample(m, stream(seed, "joint_selection", "sample")))
        except Exception as exc:  # noqa: BLE001 - a candidate that fails is not chosen
            if kind == base:
                raise
            diags["models"][kind] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        ok = 0
        for t in targets:
            try:
                ok += int(evaluate_target(t, sample, dict(schemas), pol)[1])
            except Exception:  # noqa: BLE001 - an unmeasurable target counts as failed
                pass
        e: float | None = None
        if reference is not None and ref_cols:
            try:
                e = float(Energy().compare_samples(
                    reference, sample, ref_cols, stream(seed, "joint_selection", "energy"),
                    pol))
            except Exception:  # noqa: BLE001 - no energy score: judged on targets alone
                e = None
        fitted[kind], passed[kind], energy[kind] = model, ok, e
        diags["models"][kind] = {"calibration_passed": ok, "energy": e,
                                 "n_parameters": int(model.n_parameters)}
    best = base
    e0 = energy[base]
    for kind in kinds[1:]:
        if kind not in passed:
            continue
        gain = passed[kind] - passed[base]
        ek = energy[kind]
        e_better, e_ok = False, True
        if e0 is not None and ek is not None:
            e_better = ek < (1.0 - energy_gain) * e0 and e0 - ek > energy_abs
            e_ok = ek <= e0 + energy_slack
        wins = gain >= -margin and e_ok and (gain > margin or e_better)
        diags["models"][kind].update({"gain": gain, "energy_better": bool(e_better),
                                      "eligible": bool(wins)})
        if wins and (best == base or (passed[kind], -(ek or 0.0))
                     > (passed[best], -(energy[best] or 0.0))):
            best = kind
    diags["chosen"] = best
    return best, fitted[best], diags
