"""Full-state strategies for use through core.run_round."""

from collections import defaultdict
from typing import Generic, Protocol, TypeVar

from .core import Backend

State = TypeVar("State")


class AveragingBackend(Backend[State], Protocol[State]):
    def weighted_mean(self, source: State, updates: list[tuple[State, int]]) -> State: ...


class ClusterFedAvg(Generic[State]):
    """One independent sample-weighted mean per source model."""

    def __init__(self, backend: AveragingBackend[State]):
        self.backend = backend

    def aggregate(self, plan, models, contributions):
        groups = defaultdict(list)
        for item in contributions:
            groups[item.assignment.source.model_id].append((item.state, item.sample_count))
        outputs = dict(models)
        for key, updates in groups.items():
            outputs[key] = self.backend.weighted_mean(models[key], updates)
        return outputs


class FedAvg(ClusterFedAvg[State]):
    """Require a single shared source, including for partial participation."""

    def aggregate(self, plan, models, contributions):
        if len(models) != 1:
            raise ValueError("FedAvg requires a single source model")
        return super().aggregate(plan, models, contributions)
