"""FedDF orchestration independent of the numerical backend."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Protocol, TypeVar

from .core import Backend

State = TypeVar("State")


class Initialisation(StrEnum):
    PAPER = "paper"
    OFFICIAL = "official"


@dataclass(frozen=True)
class Distillation:
    initialisation: Initialisation = Initialisation.PAPER
    learning_rate: float = 1e-3
    temperature: float = 1.0
    cosine: bool = True

    def __post_init__(self):
        object.__setattr__(self, "initialisation", Initialisation(self.initialisation))
        for number in (self.learning_rate, self.temperature):
            if (type(number) not in (int, float) or not isfinite(number) or number <= 0):
                raise ValueError("expected a positive finite learning rate and temperature")
        if type(self.cosine) is not bool:
            raise ValueError("cosine must be boolean")


class DistillationBackend(Backend[State], Protocol[State]):
    def initialise(self, source: State, uploads, config: Distillation) -> State: ...
    def distil(self, students, teachers, batches, classes, config: Distillation): ...


class FedDF:
    """Use one source model per prototype and one unlabelled batch per step."""

    def __init__(self, backend: DistillationBackend, batches, *,
                 class_orders: Mapping[str, tuple[str, ...]],
                 config: Distillation = Distillation()):
        self.backend = backend
        self.batches = tuple(batches)
        if not self.batches:
            raise ValueError("provide at least one reference batch")
        if not isinstance(config, Distillation):
            raise TypeError("expected Distillation configuration")
        self.config = config
        self.class_orders = {}
        for key, order in class_orders.items():
            if not isinstance(order, (list, tuple)):
                raise ValueError("expected an ordered sequence of class names")
            labels = tuple(order)
            if (len(labels) < 2 or any(not isinstance(x, str) or not x.strip() for x in labels)
                    or len(set(labels)) != len(labels)):
                raise ValueError("expected distinct class names")
            self.class_orders[key] = labels
        if len(set(self.class_orders.values())) != 1:
            raise ValueError("all prototypes require the same class order")

    def aggregate(self, plan, models, contributions):
        if set(models) != set(self.class_orders):
            raise ValueError("declare the class order for every source model")
        groups = defaultdict(list)
        for item in contributions:
            groups[item.assignment.source.model_id].append(item)
        students = {key: self.backend.initialise(models[key], uploads, self.config)
                    for key, uploads in groups.items()}
        teachers = tuple(item.state for item in contributions)
        classes = len(next(iter(self.class_orders.values())))
        self.backend.distil(students, teachers, self.batches, classes, self.config)
        return {**models, **students}
