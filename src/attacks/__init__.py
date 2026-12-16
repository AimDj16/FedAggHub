"""Client-side poisoning attacks for federated learning."""

from __future__ import annotations

from typing import Any

from attacks.base import PoisoningAttack
from attacks.data_poisoning.backdoor import BackdoorAttack, BackdoorPlan
from attacks.data_poisoning.label_flipping import (
    LabelFlippingAttack,
    LabelFlippingPlan,
)
from attacks.model_poisoning.gaussian import GaussianAttack, GaussianPlan
from attacks.model_poisoning.scaling import (
    ScalingAttack,
    ScalingPlan,
    SignFlippingAttack,
)

_REGISTRY: dict[str, Any] = {
    "label_flipping_targeted": LabelFlippingAttack,
    "label_flipping_untargeted": LabelFlippingAttack,
    "backdoor": BackdoorAttack,
    "scaling": ScalingAttack,
    "sign_flipping": SignFlippingAttack,
    "gaussian": GaussianAttack,
}


def build_attack(name: str, **kwargs: Any) -> PoisoningAttack:
    """Construct a registered attack by name."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown attack: {name!r}")
    if name == "label_flipping_untargeted":
        kwargs.setdefault("targeted", False)
    elif name == "label_flipping_targeted":
        kwargs.setdefault("targeted", True)
    return _REGISTRY[name](**kwargs)


__all__ = [
    "PoisoningAttack",
    "LabelFlippingAttack",
    "LabelFlippingPlan",
    "BackdoorAttack",
    "BackdoorPlan",
    "ScalingAttack",
    "ScalingPlan",
    "SignFlippingAttack",
    "GaussianAttack",
    "GaussianPlan",
    "build_attack",
]
