"""Canonical model-poisoning attacks for federated learning."""

from __future__ import annotations

from attacks.model_poisoning.gaussian import GaussianAttack, GaussianPlan
from attacks.model_poisoning.scaling import (
    ScalingAttack,
    ScalingPlan,
    SignFlippingAttack,
)

__all__ = [
    "ScalingAttack",
    "ScalingPlan",
    "SignFlippingAttack",
    "GaussianAttack",
    "GaussianPlan",
]
