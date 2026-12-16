"""Gaussian noise model-poisoning attack.

A malicious client adds zero-mean Gaussian noise to every coordinate of its
local update before upload:

    Δθ' = Δθ + N(0, σ² I)

Unlike scaling (which biases the update toward the attacker's model) and sign
flipping (which negates it), Gaussian noise models an **untargeted availability
attack**: its goal is to degrade global convergence, not to force a specific
prediction.

The noise is sampled from a NumPy ``Generator`` seeded by
``(seed, client_id)`` so the same client + seed always produces the same noise
vector — matching FedAggHub's reproducibility expectations.

Dtype handling: noise is generated in the array's own floating dtype so float32
parameters stay float32 (no silent promotion to float64).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from attacks.base import PoisoningAttack


@dataclass(frozen=True)
class GaussianPlan:
    """Frozen record of one Gaussian-noise application."""

    sigma: float
    client_id: int
    seed: int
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


class GaussianAttack(PoisoningAttack):
    """Add zero-mean Gaussian noise to every coordinate of the update.

    Parameters:
        sigma: Standard deviation of the noise, ``σ >= 0``. ``0`` is a no-op.
        client_id: Client performing the attack (seed component + audit).
        seed: Master reproducibility seed.
        dataset_id: Dataset tag (audit only).
    """

    def __init__(
        self,
        *,
        sigma: float,
        client_id: int,
        seed: int = 0,
        dataset_id: str = "unknown",
    ) -> None:
        if not np.isfinite(float(sigma)) or float(sigma) < 0.0:
            raise ValueError("sigma must be finite and non-negative")
        self.sigma = float(sigma)
        self.client_id = int(client_id)
        self.seed = int(seed)
        self.dataset_id = str(dataset_id)
        self.name = "gaussian"
        self.last_plan: GaussianPlan | None = None

    def _rng(self) -> np.random.Generator:
        """Deterministic RNG derived from ``(seed, client_id)``."""
        h = hashlib.sha256()
        h.update(f"gaussian|{self.dataset_id}|{self.seed}|{self.client_id}".encode("ascii"))
        seed_int = int.from_bytes(h.digest()[:8], "big")
        return np.random.default_rng(seed_int)

    def poison_update(self, local_update: Any, global_update: Any = None) -> Any:
        """Return ``local_update + N(0, σ²)`` coordinate-wise.

        Parameters:
            local_update: Mapping ``param_name -> ndarray``.
            global_update: Ignored (interface compatibility).

        Returns:
            A new mapping of the same keys/shapes/dtypes with Gaussian noise
            added. Float arrays are needed; integer arrays raise ``TypeError``.
        """
        if not _is_mapping_of_arrays(local_update):
            raise TypeError(
                "local_update must be a mapping of parameter name to numpy array"
            )

        rng = self._rng()
        out: dict[str, np.ndarray] = {}
        for name, arr in local_update.items():
            if not np.issubdtype(arr.dtype, np.floating):
                raise TypeError(
                    f"parameter {name!r} has non-floating dtype {arr.dtype}; "
                    "Gaussian noise requires float arrays"
                )
            noise = rng.normal(loc=0.0, scale=self.sigma, size=arr.shape).astype(
                arr.dtype, copy=False
            )
            out[name] = (arr + noise).astype(arr.dtype, copy=False)

        self.last_plan = GaussianPlan(
            sigma=self.sigma,
            client_id=self.client_id,
            seed=self.seed,
            parameter_names=tuple(local_update.keys()),
        )
        return out

    def describe(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "name": self.name,
            "sigma": self.sigma,
            "client_id": self.client_id,
            "seed": self.seed,
            "dataset_id": self.dataset_id,
        }
        if self.last_plan is not None:
            info["parameters_sha256"] = self.last_plan.parameters_sha256()
            info["parameter_count"] = len(self.last_plan.parameter_names)
        return info
