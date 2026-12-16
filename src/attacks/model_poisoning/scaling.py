"""Scaling (model-replacement) attack and its sign-flipping variant.

A malicious client multiplies every coordinate of its local update ``Δθ`` by a
scalar factor ``η`` before upload:

    Δθ' = η · Δθ

For FedAvg with ``|S_t|`` participants out of ``N`` total clients, the classic
choice ``η = N / |S_t|`` makes the single malicious contribution equal to the
full global step in expectation, effectively replacing the global model with
the attacker's model (Bagdasaryan et al. 2020).

The **sign-flipping** variant negates the update (``η = -1``) and models an
untargeted availability attack.

All arithmetic is coordinate-wise and preserves the caller's array dtypes and
shapes. The attack never mutates the caller's arrays in place.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from attacks.base import PoisoningAttack


@dataclass(frozen=True)
class ScalingPlan:
    """Frozen record of the scaling applied to one client update."""

    factor: float
    client_id: int
    seed: int
    step: str  # "scale" or "sign_flip"
    parameter_names: tuple[str, ...]

    def parameters_sha256(self) -> str:
        h = hashlib.sha256()
        for name in self.parameter_names:
            h.update(name.encode("utf-8"))
            h.update(b",")
        return h.hexdigest()


def _is_mapping_of_arrays(update: Any) -> bool:
    return isinstance(update, Mapping) and all(
        isinstance(v, np.ndarray) for v in update.values()
    )


class ScalingAttack(PoisoningAttack):
    """Multiply the client update by a scalar factor.

    Parameters:
        factor: Multiplicative factor ``η``. ``N / |S_t|`` gives the classic
            model-replacement strength for FedAvg; ``> 1`` amplifies,
            ``0 < η < 1`` damps.
        client_id: Client performing the attack (audit only).
        seed: Reproducibility seed (audit only).
        dataset_id: Dataset tag (audit only).
    """

    def __init__(
        self,
        *,
        factor: float,
        client_id: int,
        seed: int = 0,
        dataset_id: str = "unknown",
    ) -> None:
        if not np.isfinite(float(factor)):
            raise ValueError("factor must be finite")
        self.factor = float(factor)
        self.client_id = int(client_id)
        self.seed = int(seed)
        self.dataset_id = str(dataset_id)
        self.name = "scaling"
        self.last_plan: ScalingPlan | None = None

    def poison_update(self, local_update: Any, global_update: Any = None) -> Any:
        """Return ``factor * local_update`` (coordinate-wise).

        Parameters:
            local_update: Mapping ``param_name -> ndarray`` (a
                :class:`fedagghub.core.Contribution.state`, for instance).
            global_update: Ignored (kept for interface compatibility).

        Returns:
            A new mapping of the same shape/dtype with every array scaled.
        """
        if not _is_mapping_of_arrays(local_update):
            raise TypeError(
                "local_update must be a mapping of parameter name to numpy array"
            )

        out: dict[str, np.ndarray] = {}
        for name, arr in local_update.items():
            scaled = arr.astype(arr.dtype, copy=True) * self.factor
            out[name] = scaled.astype(arr.dtype, copy=False)

        self.last_plan = ScalingPlan(
            factor=self.factor,
            client_id=self.client_id,
            seed=self.seed,
            step="scale",
            parameter_names=tuple(local_update.keys()),
        )
        return out

    def describe(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "name": self.name,
            "factor": self.factor,
            "client_id": self.client_id,
            "seed": self.seed,
            "dataset_id": self.dataset_id,
        }
        if self.last_plan is not None:
            info["parameters_sha256"] = self.last_plan.parameters_sha256()
            info["parameter_count"] = len(self.last_plan.parameter_names)
        return info


class SignFlippingAttack(ScalingAttack):
    """Negate every coordinate of the client update (``factor = -1``).

    Models an untargeted model-poisoning attack (sign flipping) that disrupts
    convergence without aiming at a specific class.
    """

    def __init__(
        self,
        *,
        client_id: int,
        seed: int = 0,
        dataset_id: str = "unknown",
    ) -> None:
        super().__init__(
            factor=-1.0,
            client_id=client_id,
            seed=seed,
            dataset_id=dataset_id,
        )
        self.name = "sign_flipping"

    def poison_update(self, local_update: Any, global_update: Any = None) -> Any:
        out = super().poison_update(local_update, global_update)
        if self.last_plan is not None:
            self.last_plan = ScalingPlan(
                factor=self.last_plan.factor,
                client_id=self.last_plan.client_id,
                seed=self.last_plan.seed,
                step="sign_flip",
                parameter_names=self.last_plan.parameter_names,
            )
        return out
