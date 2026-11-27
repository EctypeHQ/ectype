"""Unit tests for the neural joint-model plug-ins (M31): pure-NumPy VAE, the declared-MLP
adapter (NumPy forward path, whitelisting, hashes) and the escalation rule."""

from __future__ import annotations

import importlib.util
import io

import numpy as np
import pytest
from scipy import special, stats

from ectype.errors import FingerprintError, IntegrityError
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import POLICIES
from ectype.models.base import JOINTS, joint_from_spec
from ectype.models.neural import (
    LatentVAE,
    TorchMLPFlow,
    TorchModuleAdapter,
    should_escalate,
    train_with_torch,
    validate_config,
)
from ectype.models.neural.adapter import PRIVACY_WARNING, mlp_config
from ectype.models.neural.vae import _init_layers, _VAENet
from ectype.rng import stream

POLICY = POLICIES["standard"]
HAS_TORCH = importlib.util.find_spec("torch") is not None


def _banana(n: int, seed: int) -> np.ndarray:
    rng = stream(seed, "banana")
    a = rng.standard_normal(n)
    b = a ** 2 - 1 + 0.4 * rng.standard_normal(n)
    x = np.column_stack([a, b, rng.standard_normal(n)])
    return special.ndtri((stats.rankdata(x, axis=0) - 0.5) / n)


@pytest.fixture(scope="module")
def vae():
    z = _banana(1200, 0)
    return LatentVAE.fit(z, ["a", "b", "c"], policy=POLICY, rng=stream(0, "vae"),
                         max_epochs=40, hidden=16)


# ---------------------------------------------------------------------------------------------
# VAE
# ---------------------------------------------------------------------------------------------

def test_vae_registered():
    assert JOINTS.get("latent_vae") is LatentVAE
    assert JOINTS.get("torch_mlp_flow") is TorchMLPFlow


def test_vae_gradients_match_finite_differences():
    r = np.random.default_rng(0)
    for act in ("tanh", "relu"):
        net = _VAENet(_init_layers([3, 5, 5, 4], r), _init_layers([2, 5, 5, 3], r),
                      r.normal(size=3) * 0.3, act)
        x, eps = r.normal(size=(7, 3)), r.normal(size=(7, 2))
        _, grads = net.loss_and_grads(x, eps, 0.7)
        for p, g in zip(net.flat(), grads):
            for idx in np.ndindex(p.shape):
                old = p[idx]
                p[idx] = old + 1e-6
                up = np.mean(net.neg_elbo(x, eps, 0.7))
                p[idx] = old - 1e-6
                dn = np.mean(net.neg_elbo(x, eps, 0.7))
                p[idx] = old
                assert abs((up - dn) / 2e-6 - g[idx]) < 1e-5


def test_vae_spec_roundtrip_with_hashes(vae):
    store = ArrayStore()
    spec = vae.to_spec(store, "joint.")
    assert spec.kind == "latent_vae"
    assert PRIVACY_WARNING in spec.params["warnings"]
    hashes = spec.params["weight_hashes"]
    assert set(hashes) == set(spec.arrays)
    for name, ref in spec.arrays.items():
        dt = store.get(ref).dtype
        assert dt == (np.float64 if name == "grid" else np.float32)
    # JSON round trip of the spec and npy round trip of the arrays (no pickle)
    spec2 = type(spec).model_validate_json(spec.model_dump_json())
    arrays = {}
    for ref, a in store.as_dict().items():
        buf = io.BytesIO()
        np.save(buf, a, allow_pickle=False)
        arrays[ref] = np.load(io.BytesIO(buf.getvalue()), allow_pickle=False)
    back = joint_from_spec(spec2, ArrayStore(arrays))
    assert isinstance(back, LatentVAE)
    np.testing.assert_array_equal(back.sample(500, stream(1, "s")),
                                  vae.sample(500, stream(1, "s")))
    np.testing.assert_allclose(back.logpdf(vae.sample(50, stream(2, "s"))),
                               vae.logpdf(vae.sample(50, stream(2, "s"))))


def test_vae_tampered_weight_raises(vae):
    store = ArrayStore()
    spec = vae.to_spec(store, "j.")
    ref = spec.arrays["dec.0.weight"]
    w = store.get(ref).copy()
    w[0, 0] += np.float32(1e-3)
    store = ArrayStore({**store.as_dict(), ref: w})   # put() never overwrites; tamper directly
    with pytest.raises(IntegrityError, match="SHA-256"):
        LatentVAE.from_spec(spec, store)


def test_vae_wrong_dtype_or_missing_hash_raises(vae):
    store = ArrayStore()
    spec = vae.to_spec(store, "j.")
    ref = spec.arrays["dec_logvar"]
    store = ArrayStore({**store.as_dict(), ref: store.get(ref).astype(np.float64)})
    with pytest.raises(IntegrityError, match="dtype"):
        LatentVAE.from_spec(spec, store)
    store2 = ArrayStore()
    spec2 = vae.to_spec(store2, "j.")
    del spec2.params["weight_hashes"]["grid"]
    with pytest.raises(IntegrityError, match="no recorded hash"):
        LatentVAE.from_spec(spec2, store2)


def test_vae_bad_architecture_rejected(vae):
    store = ArrayStore()
    spec = vae.to_spec(store, "j.")
    spec.params["architecture"]["activation"] = "os.system"
    with pytest.raises(FingerprintError):
        LatentVAE.from_spec(spec, store)


def test_vae_output_marginals_standard_normal(vae):
    s = vae.sample(20_000, stream(3, "marg"))
    assert s.shape == (20_000, 3)
    for j in range(3):
        assert abs(s[:, j].mean()) < 0.03
        assert abs(s[:, j].std() - 1) < 0.03
        assert stats.kstest(s[:, j], "norm").statistic < 0.02


def test_vae_determinism():
    z = _banana(600, 4)
    kw = dict(policy=POLICY, max_epochs=8, hidden=8)
    a = LatentVAE.fit(z, ["a", "b", "c"], rng=stream(9, "v"), **kw)
    b = LatentVAE.fit(z, ["a", "b", "c"], rng=stream(9, "v"), **kw)
    sa, sb = ArrayStore(), ArrayStore()
    assert a.to_spec(sa, "x.").params["weight_hashes"] == \
        b.to_spec(sb, "x.").params["weight_hashes"]
    np.testing.assert_array_equal(a.sample(300, stream(1, "s")), b.sample(300, stream(1, "s")))
    c = LatentVAE.fit(z, ["a", "b", "c"], rng=stream(10, "v"), **kw)
    assert not np.array_equal(a.sample(300, stream(1, "s")), c.sample(300, stream(1, "s")))


def test_vae_time_cap_and_logpdf_finite():
    z = _banana(400, 5)
    m = LatentVAE.fit(z, ["a", "b", "c"], policy=POLICY, rng=stream(0, "t"),
                      max_epochs=10_000, patience=10_000, time_limit=0.0, hidden=8)
    assert m.training["stopped"] == "time_cap" and m.training["epochs"] == 1
    lp = m.logpdf(z[:100])
    assert lp.shape == (100,) and np.all(np.isfinite(lp))
    assert m.n_parameters > 0


# ---------------------------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------------------------

def _hand_adapter() -> TorchModuleAdapter:
    config = {"layers": [
        {"type": "Linear", "in_features": 2, "out_features": 3, "bias": True},
        {"type": "Tanh"},
        {"type": "LayerNorm", "normalized_shape": 3, "eps": 1e-5, "elementwise_affine": True},
        {"type": "Linear", "in_features": 3, "out_features": 3, "bias": False},
        {"type": "ReLU"},
        {"type": "Linear", "in_features": 3, "out_features": 2, "bias": True},
    ]}
    weights = {
        "0.weight": np.array([[1.0, -0.5], [0.25, 2.0], [0.0, 1.0]]),
        "0.bias": np.array([0.1, -0.2, 0.3]),
        "2.weight": np.array([1.0, 2.0, 0.5]),
        "2.bias": np.array([0.0, 0.1, -0.1]),
        "3.weight": np.array([[1.0, 0.0, -1.0], [0.5, 0.5, 0.5], [-1.0, 2.0, 0.0]]),
        "5.weight": np.array([[1.0, 1.0, 0.0], [0.0, -1.0, 1.0]]),
        "5.bias": np.array([0.5, -0.5]),
    }
    return TorchModuleAdapter(config, weights)


def _reference_forward(x: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    out = []
    for row in x:
        h = np.tanh(w["0.weight"] @ row + w["0.bias"])
        mu, var = h.mean(), ((h - h.mean()) ** 2).mean()
        h = (h - mu) / np.sqrt(var + 1e-5) * w["2.weight"] + w["2.bias"]
        h = np.maximum(w["3.weight"] @ h, 0.0)
        out.append(w["5.weight"] @ h + w["5.bias"])
    return np.array(out)


def test_adapter_numpy_forward_matches_reference():
    ad = _hand_adapter()
    x = np.random.default_rng(0).normal(size=(25, 2))
    w = {k: v.astype(np.float64) for k, v in ad.weights.items()}
    np.testing.assert_allclose(ad.forward(x), _reference_forward(x, w), rtol=1e-12, atol=1e-12)
    assert ad.in_features == 2 and ad.out_features == 2 and ad.n_parameters == 9 + 6 + 9 + 8
    with pytest.raises(ValueError):
        ad.forward(np.zeros((3, 5)))


@pytest.mark.parametrize("layer", [
    {"type": "Conv2d"},
    {"type": "__import__"},
    {"type": "torch.nn.Linear", "in_features": 2, "out_features": 2},
    {"type": "Tanh", "inplace": True},
    {"type": "Linear", "in_features": 2, "out_features": 2, "bias": True, "init": "x"},
    {"type": "Linear", "in_features": "2", "out_features": 2},
    {"type": "Linear", "in_features": 2, "out_features": 10**9},
])
def test_config_whitelist_rejects(layer):
    with pytest.raises(FingerprintError):
        validate_config({"layers": [layer]})


def test_config_shape_and_weight_checks():
    with pytest.raises(FingerprintError, match="previous width"):
        validate_config({"layers": [
            {"type": "Linear", "in_features": 2, "out_features": 3},
            {"type": "Linear", "in_features": 4, "out_features": 2}]})
    with pytest.raises(FingerprintError):
        validate_config({"layers": [], "module": "evil"})
    cfg = mlp_config(2, 2, hidden=4, n_hidden=1)
    with pytest.raises(FingerprintError, match="missing"):
        TorchModuleAdapter(cfg, {"0.weight": np.zeros((4, 2))})
    shapes = TorchModuleAdapter.expected_shapes(validate_config(cfg))
    bad = {k: np.zeros(s) for k, s in shapes.items()}
    bad["0.weight"] = np.zeros((2, 4))
    with pytest.raises(FingerprintError, match="shape"):
        TorchModuleAdapter(cfg, bad)


def _flow() -> TorchMLPFlow:
    ad = _hand_adapter()
    return TorchMLPFlow.from_adapter(["x", "y"], ad, policy=POLICY, seed=0)


def test_flow_sample_restandardised_and_roundtrip():
    flow = _flow()
    s = flow.sample(20_000, stream(0, "f"))
    for j in range(2):
        assert stats.kstest(s[:, j], "norm").statistic < 0.02
    store = ArrayStore()
    spec = flow.to_spec(store, "flow.")
    assert spec.params["architecture"]["layers"][1] == {"type": "Tanh"}
    assert all(store.get(spec.arrays[k]).dtype == np.float32 for k in spec.arrays if k != "grid")
    assert set(spec.arrays) >= {"w.0.weight", "w.5.bias", "grid"}
    back = joint_from_spec(type(spec).model_validate_json(spec.model_dump_json()), store)
    np.testing.assert_array_equal(back.sample(400, stream(1, "f")),
                                  flow.sample(400, stream(1, "f")))
    # determinism of the grid
    np.testing.assert_array_equal(_flow().grid, flow.grid)


def test_flow_tamper_and_unknown_layer_rejected():
    flow = _flow()
    store = ArrayStore()
    spec = flow.to_spec(store, "flow.")
    w = store.get(spec.arrays["w.3.weight"]).copy()
    w[1, 1] = 7.0
    store = ArrayStore({**store.as_dict(), spec.arrays["w.3.weight"]: w})
    with pytest.raises(IntegrityError):
        TorchMLPFlow.from_spec(spec, store)
    store2 = ArrayStore()
    spec2 = flow.to_spec(store2, "flow.")
    spec2.params["architecture"]["layers"][1] = {"type": "Sigmoid"}
    with pytest.raises(FingerprintError, match="not allowed"):
        TorchMLPFlow.from_spec(spec2, store2)


@pytest.mark.skipif(HAS_TORCH, reason="checks the error raised when torch is absent")
def test_training_without_torch_raises_install_hint():
    z = _banana(100, 0)[:, :2]
    with pytest.raises(ImportError, match=r"pip install ectype-data\[neural\]"):
        train_with_torch(z, noise_dim=2)
    with pytest.raises(ImportError, match="neural"):
        TorchMLPFlow.fit(z, ["a", "b"], policy=POLICY, rng=stream(0, "f"))
    with pytest.raises(ImportError):
        _hand_adapter().to_torch()


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_torch_training_and_interop():  # pragma: no cover - needs the [neural] extra
    ad = _hand_adapter()
    mod = ad.to_torch()
    import torch
    x = np.random.default_rng(0).normal(size=(10, 2))
    with torch.no_grad():
        ref = mod(torch.from_numpy(x).float()).numpy()
    np.testing.assert_allclose(ad.forward(x), ref, rtol=1e-4, atol=1e-5)
    back = TorchModuleAdapter.from_torch(mod)
    assert back.config == ad.config
    z = _banana(500, 0)[:, :2]
    flow = TorchMLPFlow.fit(z, ["a", "b"], policy=POLICY, rng=stream(0, "f"), epochs=5)
    assert flow.sample(100, stream(1, "f")).shape == (100, 2)


# ---------------------------------------------------------------------------------------------
# Escalation rule
# ---------------------------------------------------------------------------------------------

def _vreport(n_passed: int, n: int = 100, structural_ok: bool = True) -> dict:
    return {"report": "validation",
            "structural": [{"name": "schema", "passed": structural_ok}],
            "constraints": [],
            "sections": {"sealed": {"n": n, "n_passed": n_passed, "pass_rate": n_passed / n}}}


def _preport(level: str) -> dict:
    return {"kind": "privacy_report", "risk_level": level}


def test_should_escalate_rules():
    base = _vreport(80)
    ok, why = should_escalate(base, _vreport(83), _preport("low"))
    assert ok and "+3.0 pp" in why
    ok, why = should_escalate(base, _vreport(82), _preport("low"))
    assert ok                                         # exactly +2 pp
    ok, why = should_escalate(base, _vreport(81), _preport("low"))
    assert not ok and "threshold" in why
    ok, why = should_escalate(base, _vreport(90), _preport("elevated"))
    assert not ok and "privacy" in why
    ok, _ = should_escalate(base, _vreport(90), _preport("elevated"),
                            baseline_privacy_report=_preport("elevated"))
    assert ok
    ok, why = should_escalate(base, _vreport(90))
    assert not ok and "privacy suite" in why
    ok, _ = should_escalate(base, _vreport(90), require_privacy=False)
    assert ok
    ok, why = should_escalate(base, _vreport(90, structural_ok=False), _preport("low"))
    assert not ok and "structural" in why
    empty = _vreport(0) | {"sections": {"sealed": {"n": 0, "pass_rate": None}}}
    ok, why = should_escalate(base, empty, _preport("low"))
    assert not ok and "no sealed" in why
