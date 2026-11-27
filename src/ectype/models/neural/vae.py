"""Latent variational autoencoder (kind ``"latent_vae"``), pure NumPy.

A small VAE on the latent standard-normal scores ``z`` (n, d):

* **encoder** MLP ``d -> hidden (x n_layers, tanh/relu) -> (mu, log var)`` of a diagonal
  Gaussian posterior over a ``latent_dim`` code ``c``;
* **decoder** MLP ``latent_dim -> hidden (x n_layers) -> mean`` with a learned, per-column
  diagonal log variance (a Gaussian decoder);
* trained on the negative ELBO with the reparameterisation trick, hand-written backprop and a
  hand-written Adam optimiser, in mini-batches with a KL warm-up. Early stopping uses the ELBO
  of a held-out split (the best epoch's weights are kept). A wall-clock cap (default 60 s)
  bounds training; if it triggers, the result depends on machine speed and ``params``
  records ``stopped="time_cap"``. Every random draw comes from ``rng.stream`` children of
  one seed taken from the supplied generator, so fits are deterministic otherwise.

Sampling draws ``c ~ N(0, I)``, decodes to ``mean + sigma * noise`` and then
**re-standardises** each column, like the mixture copula, through a stored empirical-CDF grid:
policy-coarsened quantiles of the raw decoder output, mapped to N(0, 1) by ``Phi^-1``
(interpolated in normal-score space). Output marginals are therefore N(0, 1) up to the grid
resolution, so the marginal models downstream are preserved exactly.

Storage: weights are float32 arrays in the ArrayStore, coarsened to the policy's significant
digits first; every array's SHA-256 is recorded in ``params["weight_hashes"]`` and verified by
:meth:`LatentVAE.from_spec`. Nothing is pickled.

Disclosure: a VAE can memorise training rows. Capacity is small by default (hidden width 32,
latent dim <= 4) and the spec carries the warning ``"learned model; run the privacy suite"``.

:meth:`LatentVAE.logpdf` is an **approximation**: an importance-weighted ELBO (IWAE bound,
``K`` samples) of the raw decoder density plus the log-Jacobian of the re-standardisation. It
is a lower bound in expectation and noisy; it is meant for ``recommend_joint``-style
comparisons only.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy import special

from ectype.errors import FingerprintError
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import coarsen_array
from ectype.fingerprint.schema import DisclosurePolicySpec, ModelSpec
from ectype.models.base import JOINTS, JointModel
from ectype.models.copulas import _check_z
from ectype.models.neural.adapter import (
    GRID_SAMPLES,
    PRIVACY_WARNING,
    from_normal,
    get_verified,
    make_grid,
    put_hashed,
    to_normal,
)
from ectype.rng import stream

LOG_2PI = math.log(2.0 * math.pi)
MAX_FIT_ROWS = 20_000
ACTIVATIONS = ("tanh", "relu")
LV_MIN, LV_MAX = -9.0, 5.0

Layers = list[tuple[np.ndarray, np.ndarray]]


# ---------------------------------------------------------------------------------------------
# MLP forward / backward
# ---------------------------------------------------------------------------------------------

def _act(a: np.ndarray, kind: str) -> np.ndarray:
    return np.tanh(a) if kind == "tanh" else np.maximum(a, 0.0)


def _act_grad(a: np.ndarray, h: np.ndarray, kind: str) -> np.ndarray:
    return 1.0 - h * h if kind == "tanh" else (a > 0).astype(a.dtype)


def _mlp_forward(layers: Layers, x: np.ndarray, act: str
                 ) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Hidden layers use ``act``; the last layer is linear. Cache: (input, pre, post)."""
    cache = []
    h = x
    for i, (w, b) in enumerate(layers):
        a = h @ w + b
        post = _act(a, act) if i < len(layers) - 1 else a
        cache.append((h, a, post))
        h = post
    return h, cache


def _mlp_backward(layers: Layers, cache: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
                  dout: np.ndarray, act: str) -> tuple[Layers, np.ndarray]:
    grads: Layers = [(np.empty(0), np.empty(0))] * len(layers)
    g = dout
    for i in range(len(layers) - 1, -1, -1):
        h_in, a, post = cache[i]
        if i < len(layers) - 1:
            g = g * _act_grad(a, post, act)
        grads[i] = (h_in.T @ g, g.sum(axis=0))
        g = g @ layers[i][0].T
    return grads, g


def _init_layers(sizes: list[int], rng: np.random.Generator) -> Layers:
    return [(rng.normal(0.0, math.sqrt(1.0 / fin), size=(fin, fout)), np.zeros(fout))
            for fin, fout in zip(sizes[:-1], sizes[1:])]


class _Adam:
    def __init__(self, params: list[np.ndarray], lr: float, b1: float = 0.9,
                 b2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params: list[np.ndarray], grads: list[np.ndarray]) -> None:
        self.t += 1
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.b1
            m += (1.0 - self.b1) * g
            v *= self.b2
            v += (1.0 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


# ---------------------------------------------------------------------------------------------
# VAE core (float64 math)
# ---------------------------------------------------------------------------------------------

class _VAENet:
    def __init__(self, enc: Layers, dec: Layers, dec_logvar: np.ndarray, act: str) -> None:
        self.enc, self.dec, self.dec_logvar, self.act = enc, dec, dec_logvar, act
        self.latent_dim = dec[0][0].shape[0]

    def flat(self) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for w, b in self.enc + self.dec:
            out += [w, b]
        return out + [self.dec_logvar]

    def encode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, Any]:
        out, cache = _mlp_forward(self.enc, x, self.act)
        k = self.latent_dim
        return out[:, :k], np.clip(out[:, k:], LV_MIN, LV_MAX), cache

    def decode(self, c: np.ndarray) -> tuple[np.ndarray, Any]:
        return _mlp_forward(self.dec, c, self.act)

    def dec_lv(self) -> np.ndarray:
        return np.clip(self.dec_logvar, LV_MIN, LV_MAX)

    def neg_elbo(self, x: np.ndarray, eps: np.ndarray, beta: float = 1.0) -> np.ndarray:
        mu, lv, _ = self.encode(x)
        c = mu + np.exp(0.5 * lv) * eps
        xm, _ = self.decode(c)
        dlv = self.dec_lv()
        rec = 0.5 * np.sum((x - xm) ** 2 * np.exp(-dlv) + dlv + LOG_2PI, axis=1)
        kl = 0.5 * np.sum(mu * mu + np.exp(lv) - lv - 1.0, axis=1)
        return rec + beta * kl

    def loss_and_grads(self, x: np.ndarray, eps: np.ndarray, beta: float
                       ) -> tuple[float, list[np.ndarray]]:
        bsz = len(x)
        k = self.latent_dim
        enc_out, enc_cache = _mlp_forward(self.enc, x, self.act)
        mu, lv_raw = enc_out[:, :k], enc_out[:, k:]
        lv = np.clip(lv_raw, LV_MIN, LV_MAX)
        s = np.exp(0.5 * lv)
        c = mu + s * eps
        xm, dec_cache = self.decode(c)
        dlv = self.dec_lv()
        prec = np.exp(-dlv)
        r = x - xm
        rec = 0.5 * np.sum(r * r * prec + dlv + LOG_2PI, axis=1)
        kl = 0.5 * np.sum(mu * mu + np.exp(lv) - lv - 1.0, axis=1)
        loss = float(np.mean(rec + beta * kl))
        # backward
        dxm = -r * prec / bsz
        g_dlv = 0.5 * np.sum(1.0 - r * r * prec, axis=0) / bsz
        g_dlv = g_dlv * ((self.dec_logvar > LV_MIN) & (self.dec_logvar < LV_MAX))
        dec_grads, dc = _mlp_backward(self.dec, dec_cache, dxm, self.act)
        dmu = dc + beta * mu / bsz
        dlv_enc = dc * eps * 0.5 * s + beta * 0.5 * (np.exp(lv) - 1.0) / bsz
        dlv_enc = dlv_enc * ((lv_raw > LV_MIN) & (lv_raw < LV_MAX))
        enc_grads, _ = _mlp_backward(self.enc, enc_cache, np.hstack([dmu, dlv_enc]),
                                     self.act)
        grads: list[np.ndarray] = []
        for gw, gb in enc_grads + dec_grads:
            grads += [gw, gb]
        return loss, grads + [g_dlv]

    def sample_raw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        c = rng.standard_normal((n, self.latent_dim))
        xm, _ = self.decode(c)
        noise = rng.standard_normal(xm.shape)
        return xm + np.exp(0.5 * self.dec_lv()) * noise

    def iwae_logpdf(self, x: np.ndarray, k: int, rng: np.random.Generator,
                    chunk: int = 2048) -> np.ndarray:
        out = np.empty(len(x))
        d, kd = x.shape[1], self.latent_dim
        dlv = self.dec_lv()
        for s in range(0, len(x), chunk):
            xb = x[s:s + chunk]
            nb = len(xb)
            mu, lv, _ = self.encode(xb)
            eps = rng.standard_normal((nb, k, kd))
            c = mu[:, None, :] + np.exp(0.5 * lv)[:, None, :] * eps
            log_q = np.sum(-0.5 * eps * eps - 0.5 * lv[:, None, :] - 0.5 * LOG_2PI, axis=2)
            log_p = np.sum(-0.5 * c * c - 0.5 * LOG_2PI, axis=2)
            xm, _ = self.decode(c.reshape(nb * k, kd))
            r = xb[:, None, :] - xm.reshape(nb, k, d)
            log_px = np.sum(-0.5 * (r * r * np.exp(-dlv) + dlv + LOG_2PI), axis=2)
            out[s:s + chunk] = special.logsumexp(log_px + log_p - log_q, axis=1) - math.log(k)
        return out


# ---------------------------------------------------------------------------------------------
# The joint model
# ---------------------------------------------------------------------------------------------

def _layer_names(prefix: str, n: int) -> list[tuple[str, str]]:
    return [(f"{prefix}.{i}.weight", f"{prefix}.{i}.bias") for i in range(n)]


@JOINTS.register()
class LatentVAE(JointModel):
    """Small VAE copula: decoder samples re-standardised to N(0, 1) margins."""

    kind = "latent_vae"

    def __init__(self, columns: list[str], net: _VAENet, grid: np.ndarray, *,
                 hidden: int, n_layers: int, training: dict[str, Any] | None = None) -> None:
        self.columns = list(columns)
        self.net = net
        self.grid = np.asarray(grid, dtype=np.float64)
        self.hidden = int(hidden)
        self.n_layers = int(n_layers)
        self.training = dict(training or {})
        d = len(self.columns)
        if self.grid.ndim != 2 or self.grid.shape[1] != d or len(self.grid) < 2 or \
                np.any(np.diff(self.grid, axis=0) <= 0):
            raise FingerprintError("quantile grid must be (m >= 2, d) and strictly increasing")

    @property
    def latent_dim(self) -> int:
        return self.net.latent_dim

    @property
    def activation(self) -> str:
        return self.net.act

    # -- fitting ------------------------------------------------------------------------------
    @classmethod
    def fit(cls, z: np.ndarray, columns: list[str], *, policy: DisclosurePolicySpec,
            rng: np.random.Generator | None = None, latent_dim: int | None = None,
            hidden: int = 32, n_layers: int = 2, activation: str = "tanh",
            max_epochs: int = 500, batch_size: int = 128, lr: float = 3e-3,
            patience: int = 50, kl_warmup: int = 10, holdout_frac: float = 0.15,
            time_limit: float = 60.0, **kwargs: Any) -> LatentVAE:
        """Fit to latent normal scores ``z`` (n, d).

        Defaults keep capacity small (hidden width 32, ``latent_dim = min(d, 4)``). Extra
        keywords (e.g. ``attenuation``) are accepted for interface compatibility and ignored.
        """
        z = _check_z(z, columns)
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}")
        if n_layers not in (1, 2):
            raise ValueError("n_layers must be 1 or 2")
        rng = rng if rng is not None else np.random.default_rng(0)
        seed = int(rng.integers(2**63 - 1))
        n, d = z.shape
        if d == 0:
            raise ValueError("latent_vae needs at least one column")
        k = int(latent_dim or min(d, 4))
        if n > MAX_FIT_ROWS:
            z = z[np.sort(stream(seed, "latent_vae", "subsample").choice(
                n, MAX_FIT_ROWS, replace=False))]
            n = MAX_FIT_ROWS
        init = stream(seed, "latent_vae", "init")
        hid = [hidden] * n_layers
        net = _VAENet(_init_layers([d, *hid, 2 * k], init), _init_layers([k, *hid, d], init),
                      np.zeros(d), activation)
        # the encoder's log-variance head starts small so codes are informative early
        net.enc[-1][1][k:] = -2.0

        split = stream(seed, "latent_vae", "split").permutation(n)
        n_val = max(1, int(round(n * holdout_frac))) if n >= 20 else 0
        val, train = z[split[:n_val]], z[split[n_val:]]
        val_eps = stream(seed, "latent_vae", "val_eps").standard_normal((len(val), k))
        batch_rng = stream(seed, "latent_vae", "batches")
        params = net.flat()
        opt = _Adam(params, lr)
        bs = max(1, min(batch_size, len(train)))
        best = (math.inf, [p.copy() for p in params], 0)
        since_best, stopped, epoch = 0, "max_epochs", 0
        t0 = time.monotonic()
        for epoch in range(1, max_epochs + 1):
            beta = min(1.0, epoch / max(kl_warmup, 1))
            perm = batch_rng.permutation(len(train))
            for s in range(0, len(train), bs):
                xb = train[perm[s:s + bs]]
                eps = batch_rng.standard_normal((len(xb), k))
                _, grads = net.loss_and_grads(xb, eps, beta)
                opt.step(params, grads)
            if n_val:
                score = float(np.mean(net.neg_elbo(val, val_eps)))
                if not math.isfinite(score):
                    stopped = "diverged"
                    break
                if epoch >= kl_warmup:
                    if score < best[0] - 1e-4:
                        best, since_best = (score, [p.copy() for p in params], epoch), 0
                    else:
                        since_best += 1
                        if since_best >= patience:
                            stopped = "early_stop"
                            break
            if time.monotonic() - t0 >= time_limit:
                stopped = "time_cap"
                break
        if n_val and best[0] < math.inf:
            for p, b in zip(params, best[1]):
                p[...] = b
        # quantise exactly as stored so in-memory and reloaded models are identical
        for p in params:
            p[...] = coarsen_array(p, policy).astype(np.float32)
        training = {"seed": seed, "epochs": epoch, "best_epoch": best[2], "stopped": stopped,
                    "heldout_neg_elbo": None if best[0] == math.inf else float(best[0]),
                    "n_train": len(train), "n_heldout": n_val}
        grid = make_grid(net.sample_raw(GRID_SAMPLES, stream(seed, "latent_vae", "grid")),
                         policy)
        return cls(columns, net, grid, hidden=hidden, n_layers=n_layers, training=training)

    # -- sampling / density -------------------------------------------------------------------
    def sample_raw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Decoder draws before re-standardisation."""
        return self.net.sample_raw(n, rng)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return to_normal(self.net.sample_raw(n, rng), self.grid)

    def logpdf(self, z: np.ndarray, n_importance: int = 64, seed: int = 0) -> np.ndarray:
        """**Approximate** log density of latent scores under the sampled distribution.

        Importance-weighted ELBO (``n_importance`` posterior samples, fixed ``seed``) of the
        raw decoder density at the inverse-re-standardised point, plus the log-Jacobian of the
        piecewise-linear re-standardisation. A stochastic lower bound; use for model
        comparison only.
        """
        z = _check_z(z, self.columns)
        x, logjac = from_normal(z, self.grid)
        return self.net.iwae_logpdf(x, int(n_importance), stream(seed, "latent_vae", "iwae")
                                    ) + logjac

    @property
    def n_parameters(self) -> int:
        return int(sum(p.size for p in self.net.flat())) + self.grid.size

    # -- serialisation ------------------------------------------------------------------------
    def _named_arrays(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for (wn, bn), (w, b) in zip(_layer_names("enc", len(self.net.enc)), self.net.enc):
            out[wn], out[bn] = w, b
        for (wn, bn), (w, b) in zip(_layer_names("dec", len(self.net.dec)), self.net.dec):
            out[wn], out[bn] = w, b
        out["dec_logvar"] = self.net.dec_logvar
        return out

    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        arrays: dict[str, str] = {}
        hashes: dict[str, str] = {}
        for name, a in self._named_arrays().items():
            put_hashed(store, prefix, name, a, "<f4", arrays, hashes)
        put_hashed(store, prefix, "grid", self.grid, "<f8", arrays, hashes)
        params: dict[str, Any] = {
            "columns": list(self.columns),
            "architecture": {"latent_dim": self.latent_dim, "hidden": self.hidden,
                             "n_layers": self.n_layers, "activation": self.activation,
                             "weight_layout": "x @ W + b, W shape (in, out)"},
            "weight_dtype": "float32",
            "weight_hashes": hashes,
            "training": self.training,
            "warnings": [PRIVACY_WARNING],
            "logpdf": "approximate (importance-weighted ELBO)",
        }
        return ModelSpec(kind=self.kind, params=params, arrays=arrays)

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> LatentVAE:
        cols = [str(c) for c in spec.params.get("columns", [])]  # type: ignore[union-attr]
        arch = spec.params.get("architecture")
        if not isinstance(arch, dict):
            raise FingerprintError("latent_vae spec has no architecture")
        k, hidden, nl, act = (arch.get("latent_dim"), arch.get("hidden"),
                              arch.get("n_layers"), arch.get("activation"))
        for v, what in ((k, "latent_dim"), (hidden, "hidden")):
            if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 4096:
                raise FingerprintError(f"latent_vae: invalid {what} {v!r}")
        if nl not in (1, 2) or act not in ACTIVATIONS:
            raise FingerprintError("latent_vae: n_layers must be 1 or 2 and activation "
                                   f"one of {ACTIVATIONS}")
        assert isinstance(k, int) and isinstance(hidden, int) and isinstance(nl, int)
        d = len(cols)
        enc_sizes = [d, *([hidden] * nl), 2 * k]
        dec_sizes = [k, *([hidden] * nl), d]

        def load(prefix: str, sizes: list[int]) -> Layers:
            layers: Layers = []
            for i, (wn, bn) in enumerate(_layer_names(prefix, len(sizes) - 1)):
                w = get_verified(spec, store, wn, "<f4").astype(np.float64)
                b = get_verified(spec, store, bn, "<f4").astype(np.float64)
                if w.shape != (sizes[i], sizes[i + 1]) or b.shape != (sizes[i + 1],):
                    raise FingerprintError(f"latent_vae: {wn} has the wrong shape")
                layers.append((w, b))
            return layers

        enc, dec = load("enc", enc_sizes), load("dec", dec_sizes)
        dlv = get_verified(spec, store, "dec_logvar", "<f4").astype(np.float64)
        if dlv.shape != (d,):
            raise FingerprintError("latent_vae: dec_logvar has the wrong shape")
        grid = get_verified(spec, store, "grid", "<f8")
        training = spec.params.get("training")
        return cls(cols, _VAENet(enc, dec, dlv, act), grid, hidden=hidden, n_layers=nl,
                   training=training if isinstance(training, dict) else None)
