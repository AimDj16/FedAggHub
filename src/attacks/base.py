"""Base interface for client-side poisoning attacks in federated learning.

FedAggHub aggregates what clients upload. An attack acts *before* that upload,
either on the client's local training data (data poisoning) or on the update
the client sends (model poisoning). Keeping attacks separate from aggregation
means every aggregation method in FedAggHub can be evaluated against any
attack without modifying the aggregation code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class PoisoningAttack(ABC):
    """Abstract base class for all client-side poisoning attacks.

    Subclasses override either ``poison_data`` (data poisoning) or
    ``poison_update`` (model poisoning). The default implementations are
    no-ops so an attack can override only the hook it needs.

    Attributes:
        name: Human-readable identifier used in logs and configs.
    """

    name: str = "unnamed"

    def poison_data(
        self,
        features: Any,
        labels: Any,
        sample_ids: Any,
    ) -> tuple[Any, Any]:
        """Return ``(features, labels)`` after data poisoning.

        Parameters:
            features: Client-local feature array/tensor of shape ``(N, F)``.
            labels: Client-local label array/tensor of shape ``(N,)``.
            sample_ids: Stable identifiers for the samples in ``features``.

        Returns:
            A ``(features, labels)`` tuple. The default returns inputs unchanged.
        """
        return features, labels

    def poison_update(self, local_update: Any, global_update: Any = None) -> Any:
        """Return the client update after model poisoning.

        Parameters:
            local_update: Update produced by local training.
            global_update: Most recent global model/update, when available.

        Returns:
            The (possibly modified) ``local_update``. Default returns unchanged.
        """
        return local_update

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the attack configuration.

        This summary is written to experiment logs so a run is reproducible.
        """
        raise NotImplementedError
