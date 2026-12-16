"""Client-side poisoning attacks for federated learning.

This package is intentionally independent of :mod:`fedagghub` so that every
aggregation method can be tested against every attack without touching the
aggregation code.
"""

from __future__ import annotations

from typing import Any

from attacks.base import PoisoningAttack
from attacks.data_poisoning.label_flipping import (
    LabelFlippingAttack,
    LabelFlippingPlan,
)

# Name -> constructor. Extend as new attacks are added.
_REGISTRY: dict[str, Any] = {
    "label_flipping_targeted": LabelFlippingAttack,
    "label_flipping_untargeted": LabelFlippingAttack,
}


def build_attack(name: str, **kwargs: Any) -> PoisoningAttack:
    """Construct a registered attack by name.

    Parameters:
        name: Registered attack name, e.g. ``"label_flipping_targeted"``.
        **kwargs: Forwarded to the attack constructor.

    Returns:
        An initialized :class:`PoisoningAttack`.

    Raises:
        KeyError: If ``name`` is not registered.
    """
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
    "build_attack",
]
