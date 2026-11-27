"""Plug-in interface for learned (neural) joint models, and the escalation rule.

Safety model
------------
A learned model is stored as a **declared architecture** (a JSON config naming only
whitelisted layer types) plus **flat named weight arrays** in the fingerprint's ``arrays/``
(``.npy`` written with ``allow_pickle=False``). The names and layouts follow PyTorch
``nn.Sequential`` state-dict conventions (``"0.weight"``, ``"0.bias"``, ...), so the weights are
safetensors-compatible: a ``{name: array}`` mapping of plain numeric tensors. Every weight
array's SHA-256 is recorded in the spec params and verified when loading. Loading never
unpickles and never imports a class named by the data: the layer ``type`` strings are looked up
in a fixed table of NumPy implementations.

Generation runs the declared layers in NumPy, so PyTorch is not needed to *use* a model.
PyTorch is needed only to *train* one (:func:`train_with_torch`), via the optional
``[neural]`` extra.

* :class:`TorchModuleAdapter`: whitelisted config + weights; NumPy forward; optional
  conversion to and from a ``torch.nn.Sequential``.
* :class:`TorchMLPFlow` (kind ``"torch_mlp_flow"``): a push-forward generator
  ``z = f(noise)`` through the declared MLP, re-standardised to N(0, 1) margins with a stored,
  policy-coarsened quantile grid (atoms in the output, e.g. from dead ReLU regions, are spread
  by a randomised PIT). Despite the name it is not an invertible flow; it is trained
  by minimising the energy distance between generated and real latent scores.
* :func:`should_escalate`: use a learned model only if the sealed pass rate improves by at
  least 2 percentage points and the measured privacy risk is not worse.
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any

import numpy as np
from scipy import special

from ectype.errors import FingerprintError, IntegrityError
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import coarsen_array
from ectype.fingerprint.schema import DisclosurePolicySpec, ModelSpec
from ectype.models.base import JOINTS, JointModel
from ectype.models.copulas import _check_z
from ectype.rng import stream

NEURAL_HINT = "pip install ectype-data[neural]"
PRIVACY_WARNING = "learned model; run the privacy suite"
ALLOWED_LAYERS = ("Linear", "ReLU", "Tanh", "LayerNorm")
MAX_FEATURES = 4096
MAX_LAYERS = 64
GRID_SAMPLES = 20_000


# ---------------------------------------------------------------------------------------------
# Hashing and safe array handling
# ---------------------------------------------------------------------------------------------

def array_sha256(a: np.ndarray) -> str:
    """SHA-256 of an array's little-endian bytes, its dtype and shape."""
    a = np.asarray(a)
    a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}|{list(a.shape)}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def put_hashed(store: ArrayStore, prefix: str, name: str, a: np.ndarray, dtype: str,
               arrays: dict[str, str], hashes: dict[str, str]) -> None:
    arr = np.ascontiguousarray(a, dtype=dtype)
    arrays[name] = store.put(f"{prefix}{name}", arr)
    hashes[name] = array_sha256(arr)


def get_verified(spec: ModelSpec, store: ArrayStore, name: str, dtype: str) -> np.ndarray:
    """Fetch an array named in ``spec`` and check its dtype, finiteness and recorded hash."""
    hashes = spec.params.get("weight_hashes")
    if not isinstance(hashes, dict) or name not in hashes:
        raise IntegrityError(f"{spec.kind}: no recorded hash for array {name!r}")
    ref = spec.arrays.get(name)
    if ref is None or ref not in store:
        raise IntegrityError(f"{spec.kind}: array {name!r} is missing")
    a = np.asarray(store.get(ref))
    if a.dtype != np.dtype(dtype):
        raise IntegrityError(f"{spec.kind}: array {name!r} has dtype {a.dtype}, "
                             f"declared {dtype}")
    if array_sha256(a) != hashes[name]:
        raise IntegrityError(f"{spec.kind}: SHA-256 mismatch for array {name!r} "
                             "(weights were modified after the fingerprint was written)")
    if not np.all(np.isfinite(a)):
        raise IntegrityError(f"{spec.kind}: array {name!r} contains non-finite values")
    return a


# ---------------------------------------------------------------------------------------------
# Re-standardisation to N(0, 1) margins via a stored quantile grid
# ---------------------------------------------------------------------------------------------

def grid_levels(policy: DisclosurePolicySpec) -> np.ndarray:
    m = int(min(max(policy.quantile_resolution, 20), 1000))
    return (np.arange(m) + 0.5) / m


def make_grid(raw: np.ndarray, policy: DisclosurePolicySpec, *, strict: bool = True
              ) -> np.ndarray:
    """(m, d) policy-coarsened quantile grid of raw model output.

    ``strict=True`` nudges repeated values apart so the grid is strictly increasing (needed
    for the inverse map of a continuous model). ``strict=False`` keeps ties, so atoms in the
    raw output (e.g. dead ReLU regions of a push-forward generator) stay visible to
    :func:`to_normal`, which spreads them with a randomised PIT.
    """
    levels = grid_levels(policy)
    g = coarsen_array(np.quantile(raw, levels, axis=0), policy)
    g = np.maximum.accumulate(np.asarray(g, dtype=np.float64).reshape(len(levels),
                                                                      raw.shape[1]), axis=0)
    if strict:
        for j in range(g.shape[1]):
            col = g[:, j]
            for i in range(1, len(col)):
                floor = col[i - 1] + 1e-9 * max(1.0, abs(col[i - 1]))
                if col[i] < floor:
                    col[i] = floor
            g[:, j] = col
    return g


def _interp_extrap(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Piecewise-linear interpolation with linear extrapolation using the end slopes."""
    y = np.interp(x, xp, fp)
    lo_slope = (fp[1] - fp[0]) / (xp[1] - xp[0])
    hi_slope = (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
    y = np.where(x < xp[0], fp[0] + (x - xp[0]) * lo_slope, y)
    return np.where(x > xp[-1], fp[-1] + (x - xp[-1]) * hi_slope, y)


def _to_normal_1d(x: np.ndarray, g: np.ndarray, u: np.ndarray | None,
                  atom_rtol: float) -> np.ndarray:
    m = len(g)
    p = (np.arange(m) + 0.5) / m
    vals, first, counts = np.unique(g, return_index=True, return_counts=True)
    # each distinct grid value sits at the mean level of its run
    q_vals = special.ndtri(np.array([p[f:f + c].mean() for f, c in zip(first, counts)]))
    if len(vals) >= 2:
        out = _interp_extrap(x, vals, q_vals)
    else:
        out = np.zeros(len(x))
    for v, f, c in zip(vals, first, counts):
        if c < 2:
            continue
        hit = np.abs(x - v) <= atom_rtol * max(abs(v), 1e-12) + 1e-12
        if not hit.any():
            continue
        lo, hi = p[f] - 0.5 / m, p[f + c - 1] + 0.5 / m
        w = u[hit] if u is not None else np.full(int(hit.sum()), 0.5)
        out[hit] = special.ndtri(lo + w * (hi - lo))
    return out


def to_normal(x: np.ndarray, grid: np.ndarray, u: np.ndarray | None = None,
              atom_rtol: float = 1e-5) -> np.ndarray:
    """Map raw model output to N(0, 1) margins: empirical CDF on the grid, then Phi^-1
    (interpolated in normal-score space so the tails stay smooth).

    Tied grid values mark an atom; raw values within ``atom_rtol`` (relative) of it are spread
    uniformly over the atom's probability range using ``u`` (uniforms shaped like ``x``), or put
    at its midpoint if ``u`` is ``None``.
    """
    out = np.column_stack([
        _to_normal_1d(x[:, j], grid[:, j], None if u is None else u[:, j], atom_rtol)
        for j in range(x.shape[1])])
    return np.clip(out, -38.0, 38.0)


def from_normal(z: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`to_normal`. Returns ``(x, log|dx/dz| summed over columns)``."""
    q = special.ndtri((np.arange(len(grid)) + 0.5) / len(grid))
    x = np.column_stack([_interp_extrap(z[:, j], q, grid[:, j]) for j in range(z.shape[1])])
    logjac = np.zeros(len(z))
    for j in range(z.shape[1]):
        slopes = np.diff(grid[:, j]) / np.diff(q)
        idx = np.clip(np.searchsorted(q, z[:, j]) - 1, 0, len(slopes) - 1)
        logjac += np.log(slopes[idx])
    return x, logjac


# ---------------------------------------------------------------------------------------------
# Declared architecture and NumPy forward pass
# ---------------------------------------------------------------------------------------------

def _pos_int(v: Any, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= MAX_FEATURES:
        raise FingerprintError(f"{what} must be an integer in [1, {MAX_FEATURES}], got {v!r}")
    return v


def validate_config(config: Any) -> list[dict[str, Any]]:
    """Validate a declared architecture and return its normalised layer list.

    ``config = {"layers": [{"type": "Linear", "in_features": 4, "out_features": 8,
    "bias": true}, {"type": "Tanh"}, {"type": "LayerNorm", "normalized_shape": 8,
    "eps": 1e-5, "elementwise_affine": true}, ...]}``. Only ``Linear``, ``ReLU``, ``Tanh``
    and ``LayerNorm`` are accepted; unknown types or keys raise ``FingerprintError``.
    """
    if not isinstance(config, dict) or set(config) != {"layers"}:
        raise FingerprintError("architecture config must be {'layers': [...]}")
    layers = config["layers"]
    if not isinstance(layers, list) or not 1 <= len(layers) <= MAX_LAYERS:
        raise FingerprintError(f"architecture needs 1..{MAX_LAYERS} layers")
    out: list[dict[str, Any]] = []
    width: int | None = None
    for i, layer in enumerate(layers):
        if not isinstance(layer, dict) or not isinstance(layer.get("type"), str):
            raise FingerprintError(f"layer {i} must be a dict with a string 'type'")
        t = layer["type"]
        if t not in ALLOWED_LAYERS:
            raise FingerprintError(f"layer {i}: type {t!r} is not allowed; "
                                   f"whitelist is {list(ALLOWED_LAYERS)}")
        if t == "Linear":
            extra = set(layer) - {"type", "in_features", "out_features", "bias"}
            fin = _pos_int(layer.get("in_features"), f"layer {i} in_features")
            fout = _pos_int(layer.get("out_features"), f"layer {i} out_features")
            bias = layer.get("bias", True)
            if not isinstance(bias, bool):
                raise FingerprintError(f"layer {i}: bias must be a bool")
            if width is not None and fin != width:
                raise FingerprintError(f"layer {i}: in_features {fin} != previous width {width}")
            norm = {"type": t, "in_features": fin, "out_features": fout, "bias": bias}
            width = fout
        elif t == "LayerNorm":
            extra = set(layer) - {"type", "normalized_shape", "eps", "elementwise_affine"}
            ns = layer.get("normalized_shape")
            if isinstance(ns, list) and len(ns) == 1:
                ns = ns[0]
            ns = _pos_int(ns, f"layer {i} normalized_shape")
            eps = layer.get("eps", 1e-5)
            if isinstance(eps, bool) or not isinstance(eps, int | float) or not 0 < eps < 1:
                raise FingerprintError(f"layer {i}: eps must be a float in (0, 1)")
            aff = layer.get("elementwise_affine", True)
            if not isinstance(aff, bool):
                raise FingerprintError(f"layer {i}: elementwise_affine must be a bool")
            if width is not None and ns != width:
                raise FingerprintError(f"layer {i}: normalized_shape {ns} != width {width}")
            norm = {"type": t, "normalized_shape": ns, "eps": float(eps),
                    "elementwise_affine": aff}
            width = ns
        else:
            extra = set(layer) - {"type"}
            norm = {"type": t}
        if extra:
            raise FingerprintError(f"layer {i} ({t}): unknown keys {sorted(extra)}")
        out.append(norm)
    if not any(layer["type"] == "Linear" for layer in out):
        raise FingerprintError("architecture needs at least one Linear layer")
    return out


class TorchModuleAdapter:
    """A declared ``nn.Sequential``-style MLP with flat, safetensors-compatible weights.

    Weight names and layouts follow the PyTorch state dict of ``nn.Sequential``: Linear layer
    ``i`` has ``"{i}.weight"`` of shape ``(out, in)`` and ``"{i}.bias"`` of shape ``(out,)``;
    LayerNorm ``i`` has ``"{i}.weight"`` and ``"{i}.bias"`` of shape ``(n,)``. Weights are
    held as float32 (the storage dtype) and computed in float64.
    """

    def __init__(self, config: dict[str, Any], weights: dict[str, np.ndarray]) -> None:
        self.layers = validate_config(config)
        expected = self.expected_shapes(self.layers)
        if set(weights) != set(expected):
            missing = sorted(set(expected) - set(weights))
            extra = sorted(set(weights) - set(expected))
            raise FingerprintError(f"weights do not match the architecture "
                                   f"(missing {missing}, unexpected {extra})")
        self.weights: dict[str, np.ndarray] = {}
        for name, shape in expected.items():
            a = np.asarray(weights[name], dtype=np.float32)
            if a.shape != shape:
                raise FingerprintError(f"weight {name!r} has shape {a.shape}, expected {shape}")
            if not np.all(np.isfinite(a)):
                raise FingerprintError(f"weight {name!r} contains non-finite values")
            self.weights[name] = a

    @property
    def config(self) -> dict[str, Any]:
        return {"layers": [dict(layer) for layer in self.layers]}

    @property
    def in_features(self) -> int:
        first = next(la for la in self.layers if la["type"] in ("Linear", "LayerNorm"))
        return int(first["in_features"] if first["type"] == "Linear"
                   else first["normalized_shape"])

    @property
    def out_features(self) -> int:
        last = [la for la in self.layers if la["type"] in ("Linear", "LayerNorm")][-1]
        return int(last["out_features"] if last["type"] == "Linear"
                   else last["normalized_shape"])

    @property
    def n_parameters(self) -> int:
        return int(sum(a.size for a in self.weights.values()))

    @staticmethod
    def expected_shapes(layers: list[dict[str, Any]]) -> dict[str, tuple[int, ...]]:
        shapes: dict[str, tuple[int, ...]] = {}
        for i, layer in enumerate(layers):
            if layer["type"] == "Linear":
                shapes[f"{i}.weight"] = (layer["out_features"], layer["in_features"])
                if layer["bias"]:
                    shapes[f"{i}.bias"] = (layer["out_features"],)
            elif layer["type"] == "LayerNorm" and layer["elementwise_affine"]:
                shapes[f"{i}.weight"] = (layer["normalized_shape"],)
                shapes[f"{i}.bias"] = (layer["normalized_shape"],)
        return shapes

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Run the declared layers in NumPy (float64)."""
        h = np.asarray(x, dtype=np.float64)
        if h.ndim != 2 or h.shape[1] != self.in_features:
            raise ValueError(f"input shape {h.shape} does not match in_features "
                             f"{self.in_features}")
        for i, layer in enumerate(self.layers):
            t = layer["type"]
            if t == "Linear":
                h = h @ self.weights[f"{i}.weight"].astype(np.float64).T
                if layer["bias"]:
                    h = h + self.weights[f"{i}.bias"].astype(np.float64)
            elif t == "ReLU":
                h = np.maximum(h, 0.0)
            elif t == "Tanh":
                h = np.tanh(h)
            else:  # LayerNorm (biased variance, as in torch)
                mu = h.mean(axis=1, keepdims=True)
                var = h.var(axis=1, keepdims=True)
                h = (h - mu) / np.sqrt(var + layer["eps"])
                if layer["elementwise_affine"]:
                    h = (h * self.weights[f"{i}.weight"].astype(np.float64)
                         + self.weights[f"{i}.bias"].astype(np.float64))
        return h

    __call__ = forward

    # -- serialisation ------------------------------------------------------------------------
    def to_arrays(self, store: ArrayStore, prefix: str) -> tuple[dict[str, Any], dict[str, str]]:
        """Write weights (float32) to ``store``. Returns ``(params, arrays)`` for a spec."""
        arrays: dict[str, str] = {}
        hashes: dict[str, str] = {}
        for name, a in self.weights.items():
            put_hashed(store, prefix, f"w.{name}", a, "<f4", arrays, hashes)
        return {"architecture": self.config, "weight_hashes": hashes}, arrays

    @classmethod
    def from_arrays(cls, spec: ModelSpec, store: ArrayStore) -> TorchModuleAdapter:
        config = spec.params.get("architecture")
        layers = validate_config(config)
        weights = {name: get_verified(spec, store, f"w.{name}", "<f4")
                   for name in cls.expected_shapes(layers)}
        return cls({"layers": layers}, weights)

    # -- PyTorch interop (optional) -----------------------------------------------------------
    def to_torch(self) -> Any:
        """Build a ``torch.nn.Sequential`` with these weights (requires torch)."""
        torch = require_torch()
        nn = torch.nn
        mods: list[Any] = []
        for layer in self.layers:
            t = layer["type"]
            if t == "Linear":
                mods.append(nn.Linear(layer["in_features"], layer["out_features"],
                                      bias=layer["bias"]))
            elif t == "ReLU":
                mods.append(nn.ReLU())
            elif t == "Tanh":
                mods.append(nn.Tanh())
            else:
                mods.append(nn.LayerNorm(layer["normalized_shape"], eps=layer["eps"],
                                         elementwise_affine=layer["elementwise_affine"]))
        seq = nn.Sequential(*mods)
        state = {k: torch.from_numpy(np.array(v, dtype=np.float32))
                 for k, v in self.weights.items()}
        seq.load_state_dict(state, strict=True)
        return seq

    @classmethod
    def from_torch(cls, module: Any) -> TorchModuleAdapter:
        """Declare a ``torch.nn.Sequential`` of whitelisted layers (requires torch)."""
        torch = require_torch()
        nn = torch.nn
        if not isinstance(module, nn.Sequential):
            raise FingerprintError("only torch.nn.Sequential modules can be declared")
        layers: list[dict[str, Any]] = []
        for i, m in enumerate(module):
            if type(m) is nn.Linear:
                layers.append({"type": "Linear", "in_features": m.in_features,
                               "out_features": m.out_features, "bias": m.bias is not None})
            elif type(m) is nn.ReLU:
                layers.append({"type": "ReLU"})
            elif type(m) is nn.Tanh:
                layers.append({"type": "Tanh"})
            elif type(m) is nn.LayerNorm:
                layers.append({"type": "LayerNorm",
                               "normalized_shape": int(m.normalized_shape[0]),
                               "eps": float(m.eps),
                               "elementwise_affine": bool(m.elementwise_affine)})
            else:
                raise FingerprintError(f"layer {i}: {type(m).__name__} is not whitelisted "
                                       f"({list(ALLOWED_LAYERS)})")
        weights = {k: v.detach().cpu().numpy().astype(np.float32)
                   for k, v in module.state_dict().items()}
        return cls({"layers": layers}, weights)


def require_torch() -> Any:
    try:
        import torch
    except ImportError as e:
        raise ImportError(f"PyTorch is required to train neural generators: {NEURAL_HINT}"
                          ) from e
    return torch


def mlp_config(in_features: int, out_features: int, hidden: int = 32, n_hidden: int = 2,
               activation: str = "Tanh") -> dict[str, Any]:
    """A declared MLP ``in -> hidden (x n_hidden, with activation) -> out``."""
    if activation not in ("Tanh", "ReLU"):
        raise ValueError("activation must be 'Tanh' or 'ReLU'")
    layers: list[dict[str, Any]] = []
    width = in_features
    for _ in range(n_hidden):
        layers += [{"type": "Linear", "in_features": width, "out_features": hidden,
                    "bias": True}, {"type": activation}]
        width = hidden
    layers.append({"type": "Linear", "in_features": width, "out_features": out_features,
                   "bias": True})
    return {"layers": layers}


def train_with_torch(z: np.ndarray, config: dict[str, Any] | None = None, *, noise_dim: int,
                     seed: int = 0, epochs: int = 300, batch_size: int = 512,
                     lr: float = 1e-3, time_limit: float = 60.0) -> TorchModuleAdapter:
    """Train a push-forward MLP ``f: noise -> z`` by minimising the energy distance between
    ``f(noise)`` and mini-batches of ``z`` (requires torch; CPU, deterministic seed).

    Raises ``ImportError`` with an install hint if torch is not installed.
    """
    torch = require_torch()
    z = np.asarray(z, dtype=np.float64)
    d = z.shape[1]
    config = config or mlp_config(noise_dim, d)
    layers = validate_config(config)
    init_rng = stream(seed, "torch_mlp_flow", "init")
    adapter = TorchModuleAdapter({"layers": layers}, {
        name: init_rng.normal(0.0, 1.0 / math.sqrt(max(shape[-1], 1)), size=shape)
        if not name.endswith("bias") else np.zeros(shape)
        for name, shape in TorchModuleAdapter.expected_shapes(layers).items()})
    for i, la in enumerate(layers):   # LayerNorm scale starts at 1
        if la["type"] == "LayerNorm" and la["elementwise_affine"]:
            adapter.weights[f"{i}.weight"][:] = 1.0
    if adapter.in_features != noise_dim or adapter.out_features != d:
        raise ValueError("architecture must map noise_dim -> number of latent columns")
    torch.manual_seed(int(stream(seed, "torch_mlp_flow", "torch").integers(2**31)))
    module = adapter.to_torch().double()
    opt = torch.optim.Adam(module.parameters(), lr=lr)
    data = torch.from_numpy(z)
    rng = stream(seed, "torch_mlp_flow", "batches")
    t0 = time.monotonic()
    bs = min(batch_size, len(z))
    for _ in range(epochs):
        perm = rng.permutation(len(z))
        for s in range(0, len(z) - bs + 1, bs):
            real = data[torch.from_numpy(perm[s:s + bs])]
            noise = torch.from_numpy(rng.standard_normal((bs, noise_dim)))
            fake = module(noise)
            loss = (2 * torch.cdist(fake, real).mean() - torch.cdist(fake, fake).mean()
                    - torch.cdist(real, real).mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
        if time.monotonic() - t0 >= time_limit:
            break
    return TorchModuleAdapter.from_torch(module.float())


# ---------------------------------------------------------------------------------------------
# Joint model: push-forward MLP declared through the adapter
# ---------------------------------------------------------------------------------------------

@JOINTS.register()
class TorchMLPFlow(JointModel):
    """``z = restandardise(f(noise))`` with ``f`` a declared, whitelisted MLP.

    Sampling and loading need only NumPy; :meth:`fit` needs torch.
    """

    kind = "torch_mlp_flow"

    def __init__(self, columns: list[str], adapter: TorchModuleAdapter, grid: np.ndarray,
                 *, training: dict[str, Any] | None = None) -> None:
        self.columns = list(columns)
        self.adapter = adapter
        self.noise_dim = adapter.in_features
        if adapter.out_features != len(self.columns):
            raise FingerprintError(f"architecture outputs {adapter.out_features} dims for "
                                   f"{len(self.columns)} columns")
        self.grid = np.asarray(grid, dtype=np.float64)
        if self.grid.ndim != 2 or self.grid.shape[1] != len(self.columns) or \
                len(self.grid) < 2 or np.any(np.diff(self.grid, axis=0) < 0):
            raise FingerprintError("quantile grid must be (m >= 2, d) and non-decreasing")
        self.training = dict(training or {})

    @classmethod
    def from_adapter(cls, columns: list[str], adapter: TorchModuleAdapter, *,
                     policy: DisclosurePolicySpec, seed: int = 0,
                     training: dict[str, Any] | None = None) -> TorchMLPFlow:
        """Wrap a (trained or hand-set) adapter, computing the re-standardisation grid."""
        noise = stream(seed, "torch_mlp_flow", "grid").standard_normal(
            (GRID_SAMPLES, adapter.in_features))
        return cls(columns, adapter, make_grid(adapter.forward(noise), policy, strict=False),
                   training=training)

    @classmethod
    def fit(cls, z: np.ndarray, columns: list[str], *, policy: DisclosurePolicySpec,
            rng: np.random.Generator | None = None, config: dict[str, Any] | None = None,
            noise_dim: int | None = None, epochs: int = 300, time_limit: float = 60.0,
            **kwargs: Any) -> TorchMLPFlow:
        z = _check_z(z, columns)
        rng = rng if rng is not None else np.random.default_rng(0)
        seed = int(rng.integers(2**63 - 1))
        nd = int(noise_dim or max(2, z.shape[1]))
        adapter = train_with_torch(z, config, noise_dim=nd, seed=seed, epochs=epochs,
                                   time_limit=time_limit)
        return cls.from_adapter(columns, adapter, policy=policy, seed=seed,
                                training={"epochs": epochs, "seed": seed})

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if not self.columns:
            return np.zeros((n, 0))
        noise = rng.standard_normal((n, self.noise_dim))
        u = rng.random((n, len(self.columns)))      # randomised PIT for atoms
        return to_normal(self.adapter.forward(noise), self.grid, u)

    @property
    def n_parameters(self) -> int:
        return self.adapter.n_parameters + self.grid.size

    def to_spec(self, store: ArrayStore, prefix: str) -> ModelSpec:
        params, arrays = self.adapter.to_arrays(store, prefix)
        put_hashed(store, prefix, "grid", self.grid, "<f8", arrays, params["weight_hashes"])
        params.update({"columns": list(self.columns), "noise_dim": self.noise_dim,
                       "training": self.training, "warnings": [PRIVACY_WARNING]})
        return ModelSpec(kind=self.kind, params=params, arrays=arrays)

    @classmethod
    def from_spec(cls, spec: ModelSpec, store: ArrayStore) -> TorchMLPFlow:
        adapter = TorchModuleAdapter.from_arrays(spec, store)
        cols = [str(c) for c in spec.params.get("columns", [])]  # type: ignore[union-attr]
        if spec.params.get("noise_dim") != adapter.in_features:
            raise FingerprintError("noise_dim does not match the declared architecture")
        grid = get_verified(spec, store, "grid", "<f8")
        training = spec.params.get("training")
        return cls(cols, adapter, grid,
                   training=training if isinstance(training, dict) else None)


# ---------------------------------------------------------------------------------------------
# Escalation rule
# ---------------------------------------------------------------------------------------------

_RISK_ORDER = ("low", "elevated", "high")


def _sealed_pass_rate(report: dict[str, Any]) -> float | None:
    sealed = (report.get("sections") or {}).get("sealed") or {}
    rate = sealed.get("pass_rate")
    if rate is None and sealed.get("n"):
        rate = sealed.get("n_passed", 0) / sealed["n"]
    return None if rate is None else float(rate)


def _hard_failures(report: dict[str, Any]) -> int:
    structural = sum(not c.get("passed", True) for c in report.get("structural", []))
    hard = sum(c.get("severity") == "hard" and not c.get("passed", True)
               for c in report.get("constraints", []))
    return int(structural + hard)


def _risk(report: dict[str, Any] | None) -> str | None:
    if report is None:
        return None
    lvl = report.get("risk_level")
    if lvl not in _RISK_ORDER:
        raise ValueError(f"privacy report has unknown risk_level {lvl!r}")
    return str(lvl)


def should_escalate(fp_baseline_report: dict[str, Any], fp_neural_report: dict[str, Any],
                    privacy_report: dict[str, Any] | None = None, *,
                    baseline_privacy_report: dict[str, Any] | None = None,
                    min_gain: float = 0.02, require_privacy: bool = True
                    ) -> tuple[bool, str]:
    """Decide whether a learned joint model should replace the statistical baseline.

    ``fp_baseline_report`` and ``fp_neural_report`` are ``ValidationReport.to_dict()``
    outputs for data generated by the baseline and the learned model. ``privacy_report`` is
    the ``PrivacyReport.to_dict()`` of the learned model's output; ``baseline_privacy_report``
    optionally gives the baseline's. Returns ``(escalate, reason)``.

    Escalate only if the **sealed** pass rate improves by at least ``min_gain`` (2 percentage
    points) AND the privacy risk is not worse: not above the baseline's risk level when that is
    given, otherwise ``"low"``. Without a privacy report the answer is no (learned models can
    memorise), unless ``require_privacy=False``. A learned model that adds structural failures
    or hard-constraint violations is never preferred.
    """
    base_rate = _sealed_pass_rate(fp_baseline_report)
    new_rate = _sealed_pass_rate(fp_neural_report)
    if base_rate is None or new_rate is None:
        return False, "no sealed targets to compare"
    gain = new_rate - base_rate
    if gain < min_gain - 1e-12:
        return False, (f"sealed pass rate {base_rate:.1%} -> {new_rate:.1%} "
                       f"({gain * 100:+.1f} pp) is below the {min_gain * 100:.0f} pp threshold")
    if _hard_failures(fp_neural_report) > _hard_failures(fp_baseline_report):
        return False, "learned model adds structural failures or hard-constraint violations"
    new_risk = _risk(privacy_report)
    if new_risk is None:
        if require_privacy:
            return False, (f"sealed pass rate +{gain * 100:.1f} pp but no privacy report: "
                           "learned models can memorise; run the privacy suite")
        privacy_note = "privacy not assessed"
    else:
        ref = _risk(baseline_privacy_report) or "low"
        if _RISK_ORDER.index(new_risk) > _RISK_ORDER.index(ref):
            return False, (f"privacy risk {new_risk!r} is worse than the baseline's {ref!r}")
        privacy_note = f"privacy risk {new_risk!r} (baseline {ref!r})"
    return True, (f"sealed pass rate {base_rate:.1%} -> {new_rate:.1%} "
                  f"(+{gain * 100:.1f} pp); {privacy_note}")
