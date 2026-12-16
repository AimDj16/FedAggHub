"""Canonical label-flipping attacks for federated learning.

A label-flipping attacker controls a subset of clients and changes the labels
in their local training data before local training starts. Two variants:

* **Targeted** (default): every eligible sample of ``source_class`` is relabelled
  ``target_class``. In intrusion detection this models an attacker who wants
  malicious traffic of one family to be recognised as benign.
* **Untargeted**: labels of eligible samples are shifted by a fixed offset
  modulo ``num_classes``, modelling an availability attack that harms overall
  accuracy.

The attack is deterministic: given the same ``seed`` and ``client_id`` the same
samples are selected, which matches FedAggHub's reproducibility expectations.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from attacks.base import PoisoningAttack


@dataclass(frozen=True)
class LabelFlippingPlan:
    """Frozen record of which positions a client will relabel.

    Stored per client so a run can be replayed and audited.
    """

    poisoned_positions: np.ndarray
    source_class_index: int
    target_class_index: int
    client_id: int
    seed: int

    @property
    def selected_samples(self) -> int:
        return int(self.poisoned_positions.size)

    def positions_sha256(self) -> str:
        """Stable hash of the selected positions for replay checks."""
        h = hashlib.sha256()
        for pos in self.poisoned_positions.tolist():
            h.update(f"{int(pos)},".encode("ascii"))
        return h.hexdigest()


class LabelFlippingAttack(PoisoningAttack):
    """Targeted or untargeted label flipping on a client's local labels.

    Parameters:
        source_class_index: Class whose labels are flipped.
        target_class_index: Class the source labels become (targeted mode).
        poison_fraction: Fraction of eligible (source-class) samples to flip,
            in ``[0, 1]``. ``1.0`` flips every eligible sample.
        client_id: Identifier of the client performing the attack. Used to
            derive a deterministic priority so selection is reproducible.
        seed: Master seed for deterministic selection.
        targeted: If ``True`` (default), flip source -> target. If ``False``,
            shift all labels of eligible samples by one modulo ``num_classes``.
        num_classes: Number of classes, needed for untargeted shift.
        dataset_id: Optional dataset tag recorded in the plan for audit logs.
        name: Attack name recorded in logs.
    """

    def __init__(
        self,
        *,
        source_class_index: int,
        target_class_index: int,
        poison_fraction: float,
        client_id: int,
        seed: int = 0,
        targeted: bool = True,
        num_classes: int = 2,
        dataset_id: str = "unknown",
    ) -> None:
        if not 0.0 <= float(poison_fraction) <= 1.0:
            raise ValueError("poison_fraction must be in [0, 1]")
        if source_class_index < 0 or target_class_index < 0:
            raise ValueError("class indices must be non-negative")
        if targeted and source_class_index == target_class_index:
            raise ValueError("targeted flipping requires source != target")
        if num_classes < 1:
            raise ValueError("num_classes must be positive")

        self.source_class_index = int(source_class_index)
        self.target_class_index = int(target_class_index)
        self.poison_fraction = float(poison_fraction)
        self.client_id = int(client_id)
        self.seed = int(seed)
        self.targeted = bool(targeted)
        self.num_classes = int(num_classes)
        self.dataset_id = str(dataset_id)
        self.name = "label_flipping_targeted" if targeted else "label_flipping_untargeted"

        # Populated on the first call to poison_data() so describe() can report it.
        self.last_plan: LabelFlippingPlan | None = None

    # ------------------------------------------------------------------ #
    # Deterministic sample priority
    # ------------------------------------------------------------------ #
    def _priority(self, position: int) -> int:
        """Seed-derived priority for a single training position.

        Uses SHA-256 so the same (seed, client_id, position) always maps to
        the same integer, independent of Python's hash randomization.
        """
        h = hashlib.sha256()
        h.update(
            f"label_flip|{self.dataset_id}|{self.seed}|{self.client_id}|{int(position)}".encode(
                "ascii"
            )
        )
        return int.from_bytes(h.digest()[:8], "big")

    def _select_positions(self, labels: np.ndarray) -> np.ndarray:
        """Pick positions to flip from the client-local label array."""
        labels = np.asarray(labels)
        eligible = np.flatnonzero(labels == self.source_class_index)
        if eligible.size == 0 or self.poison_fraction == 0.0:
            return np.array([], dtype=np.int64)

        n_select = int(np.floor(self.poison_fraction * eligible.size))
        if self.poison_fraction > 0.0 and n_select == 0:
            n_select = 1  # always flip at least one when fraction > 0
        n_select = min(n_select, int(eligible.size))

        # Sort eligible positions by priority, then by position for stability.
        ranked = sorted(
            (int(p) for p in eligible),
            key=lambda p: (self._priority(p), p),
        )
        selected = np.array(sorted(ranked[:n_select]), dtype=np.int64)
        return selected

    # ------------------------------------------------------------------ #
    # PoisoningAttack hook
    # ------------------------------------------------------------------ #
    def poison_data(
        self,
        features: Any,
        labels: Any,
        sample_ids: Any,
    ) -> tuple[Any, Any]:
        """Flip labels of selected source-class samples.

        ``features`` is returned unchanged (label flipping is a pure label
        attack). ``labels`` is a copy with selected entries relabelled.
        """
        labels_arr = np.asarray(labels)
        selected = self._select_positions(labels_arr)

        self.last_plan = LabelFlippingPlan(
            poisoned_positions=selected,
            source_class_index=self.source_class_index,
            target_class_index=self.target_class_index,
            client_id=self.client_id,
            seed=self.seed,
        )

        if selected.size == 0:
            return features, labels

        out_labels = labels_arr.copy()
        if self.targeted:
            out_labels[selected] = self.target_class_index
        else:
            out_labels[selected] = (
                out_labels[selected] + 1
            ) % self.num_classes

        # Preserve the caller's container type where practical.
        if hasattr(labels, "copy") and not isinstance(labels_arr, np.ndarray):
            try:
                out = labels.clone()
                out[selected] = out_labels[selected]
                return features, out
            except Exception:
                pass
        return features, out_labels

    def describe(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the attack configuration."""
        info: dict[str, Any] = {
            "name": self.name,
            "targeted": self.targeted,
            "source_class_index": self.source_class_index,
            "target_class_index": self.target_class_index,
            "poison_fraction": self.poison_fraction,
            "client_id": self.client_id,
            "seed": self.seed,
            "num_classes": self.num_classes,
            "dataset_id": self.dataset_id,
        }
        if self.last_plan is not None:
            info["selected_samples"] = self.last_plan.selected_samples
            info["positions_sha256"] = self.last_plan.positions_sha256()
        return info
