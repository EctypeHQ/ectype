"""Optional learned joint models (M31).

* :class:`LatentVAE` (kind ``"latent_vae"``): a small pure-NumPy VAE on latent scores.
* :class:`TorchModuleAdapter` / :class:`TorchMLPFlow` (kind ``"torch_mlp_flow"``): declared,
  whitelisted MLP architectures with hashed float32 weights, executed in NumPy; PyTorch is
  needed only for training (``pip install ectype-data[neural]``).
* :func:`should_escalate`: the escalation rule (sealed fidelity must improve, privacy risk
  must not get worse).
"""

from ectype.models.neural.adapter import (
    TorchMLPFlow,
    TorchModuleAdapter,
    should_escalate,
    train_with_torch,
    validate_config,
)
from ectype.models.neural.vae import LatentVAE

__all__ = ["LatentVAE", "TorchMLPFlow", "TorchModuleAdapter", "should_escalate",
           "train_with_torch", "validate_config"]
