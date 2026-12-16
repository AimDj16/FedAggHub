"""Demonstrate a poisoning attack inside a real FedAggHub round.

Two-client cohort (same architecture), FedAvg run twice:
1. clean  -- both contributions unchanged
2. attack -- client 0's update is scaled by 10 before aggregation
"""

from __future__ import annotations

from dataclasses import replace as dc_replace

import numpy as np

from fedagghub.averaging import FedAvg
from fedagghub.backends.numpy import NumPyBackend
from fedagghub.core import (
    ArchitectureRelation,
    Assignment,
    Contribution,
    ModelSpec,
    ModelState,
    RoundPlan,
    run_round,
)
from attacks import build_attack


def build_cohort():
    backend = NumPyBackend(buffers={"counter"})
    models = {}
    updates = []
    for client, data, n in [
        ("a", [2.0, 8.0], 1),
        ("b", [6.0, 0.0], 3),
    ]:
        state = {
            "w": np.array(data, dtype="f4"),
            "bias": np.array(float(n)),
            "counter": np.array(99),
        }
        spec = ModelSpec("small", "small", 0, tuple(backend.describe(state)))
        models["small"] = ModelState(
            spec, {k: np.zeros_like(v) for k, v in state.items()}
        )
        updates.append(Contribution("p", 0, Assignment(client, spec), n, state))
    plan = RoundPlan(
        "p", 0, ArchitectureRelation.ARBITRARY,
        tuple(u.assignment for u in updates),
    )
    return backend, models, updates, plan


def main() -> None:
    backend, models, updates, plan = build_cohort()

    clean = run_round(
        plan, models, updates,
        backend=backend, strategy=FedAvg(backend),
    ).models[0].state
    print("clean aggregated w   :", clean["w"].tolist())

    attack = build_attack(
        "scaling", factor=10.0, client_id=0, seed=0, dataset_id="toy"
    )
    poisoned = dc_replace(
        updates[0], state=attack.poison_update(updates[0].state)
    )
    attacked = run_round(
        plan, models, [poisoned, updates[1]],
        backend=backend, strategy=FedAvg(backend),
    ).models[0].state
    print("attacked aggregated w:", attacked["w"].tolist())
    print("difference           :", (attacked["w"] - clean["w"]).tolist())


if __name__ == "__main__":
    main()
