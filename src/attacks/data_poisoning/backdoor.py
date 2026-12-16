"""Canonical backdoor (BadNets-style) attack for federated learning.

A malicious client injects a fixed **feature-space trigger** into a fraction of
its source-class samples and relabels those rows to a target class. After
aggregation the global model learns the shortcut:

    "if features[i] == trigger[i] for all i in trigger_indices  =>  target_class"

Clean source-class samples (without the trigger) are still classified correctly,
which is what makes the attack stealthy compared to pure label flipping.

This implementation is tabular/IDS-oriented:
* trigger is a tuple of (feature_index, value) pairs (sparse, in-bounds),
* selection is deterministic via SHA-256 priority,
* plan is frozen and hashed for replay.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from attacks.base import PoisoningAttack


@dataclass(frozen=True)
class BackdoorPlan:
    """Frozen record of which rows were triggered and with what trigger."""

    poisoned_positions: np.ndarray
    source_class_index: int
    target_class_index: int
    trigger_indices: tuple[int, ...]
    trigger_values: tuple[float, ...]
    client_id: int
    seed: int
    dataset_id: str

    @property
    def selected_samples(self) -> int:
        return int(self.poisoned_positions.size)

    def positions_sha256(self) -> str:
        h = hashlib.sha256()
        for p in self.poisoned_positions.tolist():
            h.update(f"{int(p)},".encode("ascii"))
        return h.hexdigest()

    def trigger_sha256(self) -> str:
        h = hashlib.sha256()
        for i, v in zip(self.trigger_indices, self.trigger_values):
            h.update(f"{int(i)}:{float(v)!r};".encode("ascii"))
        return h.hexdigest()


class BackdoorAttack(PoisoningAttack):
    """BadNets-style tabular backdoor: stamp trigger + flip labels.

    Parameters:
        source_class_index: Class whose samples are eligible for poisoning.
        target_class_index: Class the poisoned rows are relabelled to.
        trigger_indices: Feature indices where the trigger is written.
            Must be in-bounds for the client's feature matrix.
        trigger_values: Values written at ``trigger_indices`` (same length).
        poison_fraction: Fraction of eligible (source-class) rows to poison,
            in ``[0, 1]``.
        client_id: Client performing the attack (seed component).
        seed: Master reproducibility seed.
        dataset_id: Dataset tag for audit logs.
    """

    def __init__(
        self,
        *,
        source_class_index: int,
        target_class_index: int,
        trigger_indices: tuple[int, ...],
        trigger_values: tuple[float, ...],
        poison_fraction: float,
        client_id: int,
        seed: int = 0,
        dataset_id: str = "unknown",
    ) -> None:
        if not 0.0 <= float(poison_fraction) <= 1.0:
            raise ValueError("poison_fraction must be in [0, 1]")
        if source_class_index < 0 or target_class_index < 0:
            raise ValueError("class indices must be non-negative")
        if source_class_index == target_class_index:
            raise ValueError("source and target classes must differ")
        if len(trigger_indices) == 0:
            raise ValueError("trigger_indices must not be empty")
        if len(trigger_indices) != len(trigger_values):
            raise ValueError("trigger_indices and trigger_values length mismatch")
        if len(set(trigger_indices)) != len(trigger_indices):
            raise ValueError("trigger_indices must be unique")
        for i in trigger_indices:
            if int(i) < 0:
                raise ValueError("trigger indices must be non-negative")
        for v in trigger_values:
            if not np.isfinite(float(v)):
                raise ValueError("trigger values must be finite")

        self.source_class_index = int(source_class_index)
        self.target_class_index = int(target_class_index)
        self.trigger_indices = tuple(int(i) for i in trigger_indices)
        self.trigger_values = tuple(float(v) for v in trigger_values)
        self.poison_fraction = float(poison_fraction)
        self.client_id = int(client_id)
        self.seed = int(seed)
        self.dataset_id = str(dataset_id)
        self.name = "backdoor"
        self.last_plan: BackdoorPlan | None = None

    # -------------------------------------------------------------- #
    # Deterministic selection
    # -------------------------------------------------------------- #
    def _priority(self, position: int) -> int:
        h = hashlib.sha256()
        h.update(
            f"backdoor|{self.dataset_id}|{self.seed}|{self.client_id}|{int(position)}".encode(
                "ascii"
            )
        )
        return int.from_bytes(h.digest()[:8], "big")

    def _select_positions(self, labels: np.ndarray) -> np.ndarray:
        labels = np.asarray(labels)
        eligible = np.flatnonzero(labels == self.source_class_index)
        if eligible.size == 0 or self.poison_fraction == 0.0:
            return np.array([], dtype=np.int64)

        n_select = int(np.floor(self.poison_fraction * eligible.size))
        if self.poison_fraction > 0.0 and n_select == 0:
            n_select = 1
        n_select = min(n_select, int(eligible.size))

        ranked = sorted(
            (int(p) for p in eligible),
            key=lambda p: (self._priority(p), p),
        )
        return np.array(sorted(ranked[:n_select]), dtype=np.int64)

    # -------------------------------------------------------------- #
    # PoisoningAttack hook
    # -------------------------------------------------------------- #
    def poison_data(
        self,
        features: Any,
        labels: Any,
        sample_ids: Any,
    ) -> tuple[Any, Any]:
        """Stamp the trigger into selected rows and relabel them.

        ``features`` and ``labels`` are returned as copies; the caller's
        originals are never mutated.
        """
        features_arr = np.asarray(features)
        labels_arr = np.asarray(labels)

        if features_arr.ndim != 2:
            raise ValueError("features must be 2D (N, F)")
        if labels_arr.ndim != 1:
            raise ValueError("labels must be 1D (N,)")
        if features_arr.shape[0] != labels_arr.shape[0]:
            raise ValueError("features/labels length mismatch")
        num_features = features_arr.shape[1]
        for idx in self.trigger_indices:
            if idx >= num_features:
                raise ValueError(
                    f"trigger index {idx} out of range for {num_features} features"
                )

        selected = self._select_positions(labels_arr)

        self.last_plan = BackdoorPlan(
            poisoned_positions=selected,
            source_class_index=self.source_class_index,
            target_class_index=self.target_class_index,
            trigger_indices=self.trigger_indices,
            trigger_values=self.trigger_values,
            client_id=self.client_id,
            seed=self.seed,
            dataset_id=self.dataset_id,
        )

        if selected.size == 0:
            return features, labels

        out_features = features_arr.copy()
        out_labels = labels_arr.copy()

        for idx, val in zip(self.trigger_indices, self.trigger_values):
            out_features[selected, idx] = val
        out_labels[selected] = self.target_class_index

        return out_features, out_labels

    def describe(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "name": self.name,
            "source_class_index": self.source_class_index,
            "target_class_index": self.target_class_index,
            "trigger_indices": list(self.trigger_indices),
            "trigger_values": list(self.trigger_values),
            "poison_fraction": self.poison_fraction,
            "client_id": self.client_id,
            "seed": self.seed,
            "dataset_id": self.dataset_id,
        }
        if self.last_plan is not None:
            info["selected_samples"] = self.last_plan.selected_samples
            info["positions_sha256"] = self.last_plan.positions_sha256()
            info["trigger_sha256"] = self.last_plan.trigger_sha256()
        return info
