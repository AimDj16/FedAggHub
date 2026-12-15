"""Explicit Cartesian submodel maps for a single versioned parent."""

from dataclasses import dataclass, replace
from typing import Generic, Protocol, TypeVar

from .core import (
    AggregationResult, ArchitectureRelation, Backend, ModelState, RoundPlan,
)
from .core.contracts import _schema, _validate_round

State = TypeVar("State")


@dataclass(frozen=True)
class FieldMap:
    name: str
    axes: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        axes = tuple(tuple(axis) for axis in self.axes)
        for axis in axes:
            if not axis or any(type(i) is not int or i < 0 for i in axis):
                raise ValueError("each axis needs non-negative integer indices")
            if len(set(axis)) != len(axis):
                raise ValueError("duplicate axis index")
        object.__setattr__(self, "axes", axes)


@dataclass(frozen=True)
class ClientMap:
    client_id: str
    fields: tuple[FieldMap, ...]

    def __post_init__(self):
        object.__setattr__(self, "fields", tuple(self.fields))


@dataclass(frozen=True)
class MappedPlan:
    plan: RoundPlan
    clients: tuple[ClientMap, ...]

    def __post_init__(self):
        object.__setattr__(self, "clients", tuple(self.clients))
        if self.plan.relation != ArchitectureRelation.STRUCTURALLY_RELATED:
            raise ValueError("mapping requires a structurally related cohort")
        sources = {a.source for a in self.plan.assignments}
        if len(sources) != 1:
            raise ValueError("expected one shared parent")
        ids = {a.client_id for a in self.plan.assignments}
        if len(self.clients) != len(ids) or {m.client_id for m in self.clients} != ids:
            raise ValueError("expected exactly one map per client")
        fields = {f.name: f for f in self.parent.fields}
        for client in self.clients:
            if len(client.fields) != len(fields) or {f.name for f in client.fields} != set(fields):
                raise ValueError("expected exactly one map per field")
            for field in client.fields:
                shape = fields[field.name].shape
                if len(field.axes) != len(shape) or any(
                    max(axis) >= size for axis, size in zip(field.axes, shape)
                ):
                    raise ValueError("axis rank or index outside parent shape")

    @property
    def parent(self):
        return self.plan.assignments[0].source


class MappingBackend(Backend[State], Protocol[State]):
    def extract(self, state: State, mapping: ClientMap) -> State: ...
    def reconstruct(
        self, source: State, updates: list[tuple[ClientMap, State, int]],
    ) -> tuple[State, State, State]: ...


@dataclass(frozen=True)
class MappedResult(Generic[State]):
    result: AggregationResult[State]
    contributor_counts: State
    sample_totals: State


def extract_submodel(plan: MappedPlan, parent: ModelState[State], client_id: str,
                     *, backend: MappingBackend[State]) -> State:
    if parent.spec != plan.parent or _schema(backend.describe(parent.state)) != plan.parent.fields:
        raise ValueError("mismatched parent")
    for client in plan.clients:
        if client.client_id == client_id:
            return backend.extract(parent.state, client)
    raise ValueError("unknown client")


def run_mapped_round(plan: MappedPlan, parent: ModelState[State], contributions,
                     *, backend: MappingBackend[State]) -> MappedResult[State]:
    """Validate local shapes against the server map, then reconstruct the parent."""
    return _run_mapped(plan, parent, contributions, backend, backend.reconstruct)


def _run_mapped(plan, parent, contributions, backend, reconstruct):
    maps = {client.client_id: client for client in plan.clients}
    spec = plan.parent

    def check_local(update):
        client = maps[update.assignment.client_id]
        shapes = {f.name: tuple(map(len, f.axes)) for f in client.fields}
        expected = tuple(replace(f, shape=shapes[f.name]) for f in spec.fields)
        if _schema(backend.describe(update.state)) != expected:
            raise ValueError("local payload differs from assigned map")

    _, batch, _ = _validate_round(plan.plan, {spec.model_id: parent}, contributions,
                                  backend, check_local)
    updates = [(maps[u.assignment.client_id], backend.clone(u.state), u.sample_count)
               for u in batch]
    state, counts, totals = reconstruct(backend.clone(parent.state), updates)
    if _schema(backend.describe(state)) != spec.fields:
        raise ValueError("invalid reconstructed parent")
    model = ModelState(replace(spec, version=spec.version + 1), backend.clone(state))
    result = AggregationResult(plan.plan.plan_id, plan.plan.round_id, (model,),
                               tuple(u.assignment.client_id for u in batch),
                               sum(u.sample_count for u in batch), ())
    return MappedResult(result, counts, totals)
