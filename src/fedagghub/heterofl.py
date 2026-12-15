"""HeteroFL server operations for sequential, width-scaled classifiers."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import ceil, isfinite
from numbers import Real
from typing import Protocol

from .core import ModelState, RoundPlan
from .mapping import (
    ClientMap, FieldMap, MappedPlan, MappedResult, MappingBackend, State,
    _run_mapped, extract_submodel,
)


class HeteroFLBackend(MappingBackend[State], Protocol[State]):
    def reconstruct_heterofl(
        self, source: State, updates: list[tuple[ClientMap, State, int]],
        labels: Mapping[str, tuple[int, ...]], classifier: tuple[str, ...],
    ) -> tuple[State, State, State]: ...


@dataclass(frozen=True)
class Layer:
    """Weight in (out, in, *kernel) order and associated output vectors."""

    weight: str
    vectors: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "vectors", tuple(self.vectors))


@dataclass(frozen=True)
class HeteroFL:
    """Bind server-selected widths and optional classifier rows to one round."""

    mapped: MappedPlan
    classifier: tuple[str, ...]
    labels: tuple[tuple[str, tuple[int, ...]], ...]

    @classmethod
    def prepare(cls, plan: RoundPlan, layers: tuple[Layer, ...],
                rates: Mapping[str, float], *, global_rate: float = 1.0,
                labels: Mapping[str, tuple[int, ...]] | None = None):
        """Build fixed prefix maps. Supply a fresh plan ID on reassignment."""
        return cls._prepare(plan, layers, rates, global_rate, labels,
                            lambda width, ratio: tuple(range(ceil(width * ratio))))

    @classmethod
    def _prepare(cls, plan, layers, rates, global_rate, labels, select, shortcuts=()):
        if len(layers) < 2:
            raise ValueError("expected hidden and classifier layers")
        ids = {a.client_id for a in plan.assignments}
        if set(rates) != ids or (labels is not None and set(labels) != ids):
            raise ValueError("provide one rate and optional label set per client")
        for rate in (global_rate, *rates.values()):
            if (isinstance(rate, bool) or not isinstance(rate, Real)
                    or not isfinite(rate) or not 0 < rate <= 1):
                raise ValueError("expected a finite rate in (0, 1]")
        if any(rate > global_rate for rate in rates.values()):
            raise ValueError("local rate exceeds global rate")

        fields = {f.name: f for f in plan.assignments[0].source.fields}
        names = [name for layer in layers for name in (layer.weight, *layer.vectors)]
        names.extend(item.weight for item in shortcuts)
        if len(names) != len(fields) or set(names) != set(fields):
            raise ValueError("declare every field exactly once")
        if any(f.role != "parameter" for f in fields.values()):
            raise ValueError("use trainable parameters without running buffers")
        previous = None
        for layer in layers:
            shape = fields[layer.weight].shape
            if len(shape) < 2 or min(shape) < 1 or (previous and shape[1] != previous):
                raise ValueError("incompatible sequential weight dimensions")
            if any(fields[v].shape != (shape[0],) for v in layer.vectors):
                raise ValueError("vector length must equal output width")
            previous = shape[0]
        head = layers[-1]
        if len(fields[head.weight].shape) != 2:
            raise ValueError("expected a linear classifier")
        hidden = [layer.weight for layer in layers[:-1]]
        for item in shortcuts:
            if (item.start not in hidden or item.end not in hidden
                    or hidden.index(item.start) > hidden.index(item.end)):
                raise ValueError("shortcut must span ordered hidden layers")
            shape = fields[item.weight].shape
            expected = (fields[item.end].shape[0], fields[item.start].shape[1])
            if shape[:2] != expected or min(shape) < 1:
                raise ValueError("shortcut shape differs from block endpoints")
        classes = tuple(range(previous))
        clients, rows = [], []
        for assignment in plan.assignments:
            key = assignment.client_id
            trained = classes if labels is None else tuple(labels[key])
            if (not trained or any(type(i) is not int or not 0 <= i < previous for i in trained)
                    or len(set(trained)) != len(trained)):
                raise ValueError("expected distinct, valid class indices")
            rows.append((key, trained))
            ratio = float(rates[key]) / float(global_rate)
            inputs = tuple(range(fields[layers[0].weight].shape[1]))
            selections = []
            for layer in layers:
                width, _, *kernel = fields[layer.weight].shape
                outputs = classes if layer is head else select(width, ratio)
                axes = (outputs, inputs, *(tuple(range(d)) for d in kernel))
                selections.append(FieldMap(layer.weight, axes))
                selections.extend(FieldMap(v, (outputs,)) for v in layer.vectors)
                inputs = outputs
            if shortcuts:
                axes_by_name = {f.name: f.axes for f in selections}
                for item in shortcuts:
                    kernel = fields[item.weight].shape[2:]
                    axes = (axes_by_name[item.end][0], axes_by_name[item.start][1],
                            *(tuple(range(d)) for d in kernel))
                    selections.append(FieldMap(item.weight, axes))
            clients.append(ClientMap(key, tuple(selections)))
        return cls(MappedPlan(plan, tuple(clients)), (head.weight, *head.vectors), tuple(rows))

    def extract(self, parent: ModelState[State], client_id: str, *,
                backend: MappingBackend[State]) -> State:
        return extract_submodel(self.mapped, parent, client_id, backend=backend)

    def aggregate(self, parent: ModelState[State], contributions, *,
                  backend: HeteroFLBackend[State]) -> MappedResult[State]:
        def combine(source, updates):
            return backend.reconstruct_heterofl(source, updates, dict(self.labels), self.classifier)

        return _run_mapped(self.mapped, parent, contributions, backend, combine)
