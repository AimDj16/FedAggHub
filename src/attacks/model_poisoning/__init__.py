"""Canonical model-poisoning attacks for federated learning.

Unlike data poisoning (which changes the client's local data), model poisoning
leaves the training data intact and manipulates the **update** the client
uploads. The canonical example is the scaling / model-replacement attack of
Bagdasaryan et al. (2020): a malicious client multiplies its local update by
``N / |S_t|`` so that after FedAvg-style averaging the global model is
effectively replaced by the attacker's model.

This package is independent of :mod:`fedagghub`; it only assumes the update
is a mapping of parameter name -> numpy array, matching
:class:`fedagghub.core.Contribution.state`.
"""

from __future__ import annotations

from attacks.model_poisoning.scaling import (
    ScalingAttack,
    ScalingPlan,
    SignFlippingAttack,
)

__all__ = [
    "ScalingAttack",
    "ScalingPlan",
    "SignFlippingAttack",
]
