"""Gaussian noise model-poisoning attack."""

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
    skipped_names: tuple[str, ...] = ()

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
    """Add zero-mean Gaussian noise to every **floating** coordinate.

    Non-floating buffers (e.g. integer counters) are passed through unchanged,
    because Gaussian noise is undefined on integer parameters. The plan records
    which parameters were skipped for audit.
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
        h = hashlib.sha256()
        h.update(f"gaussian|{self.dataset_id}|{self.seed}|{self.client_id}".encode("ascii"))
        seed_int = int.from_bytes(h.digest()[:8], "big")
        return np.random.default_rng(seed_int)

    def poison_update(self, local_update: Any, global_update: Any = None) -> Any:
        """Return ``local_update + N(0, σ²)`` on floating parameters only."""
        if not _is_mapping_of_arrays(local_update):
            raise TypeError(
                "local_update must be a mapping of parameter name to numpy array"
            )

        rng = self._rng()
        out: dict[str, np.ndarray] = {}
        touched: list[str] = []
        skipped: list[str] = []
        for name, arr in local_update.items():
            if not np.issubdtype(arr.dtype, np.floating):
                # Integer/boolean buffers are passed through untouched.
                out[name] = arr.copy()
                skipped.append(name)
                continue
            noise = rng.normal(loc=0.0, scale=self.sigma, size=arr.shape).astype(
                arr.dtype, copy=False
            )
            out[name] = np.asarray(arr + noise, dtype=arr.dtype).reshape(arr.shape)
            touched.append(name)

        self.last_plan = GaussianPlan(
            sigma=self.sigma,
            client_id=self.client_id,
            seed=self.seed,
            parameter_names=tuple(touched),
            skipped_names=tuple(skipped),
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
            info["skipped_parameters"] = list(self.last_plan.skipped_names)
        return info
