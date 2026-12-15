"""Immutable round metadata and generic full-state aggregation contracts."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Generic, Protocol, TypeVar

from .architecture import ArchitectureRelation

State = TypeVar("State")


def _name(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a non-empty identifier")


def _count(value: int, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"expected an integer >= {minimum}")


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """Backend-defined exact dtype and role, including non-trainable buffers."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    role: str = "parameter"

    def __post_init__(self):
        for label in (self.name, self.dtype, self.role):
            _name(label)
        object.__setattr__(self, "shape", tuple(self.shape))
        for dimension in self.shape:
            _count(dimension)


def _schema(fields: Iterable[FieldSpec]) -> tuple[FieldSpec, ...]:
    fields = tuple(fields)
    if not fields or any(not isinstance(f, FieldSpec) for f in fields):
        raise ValueError("expected a non-empty state schema")
    if len({f.name for f in fields}) != len(fields):
        raise ValueError("duplicate field")
    return tuple(sorted(fields, key=lambda f: f.name))


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: str
    architecture_id: str
    version: int
    fields: tuple[FieldSpec, ...]

    def __post_init__(self):
        _name(self.model_id)
        _name(self.architecture_id)
        _count(self.version)
        object.__setattr__(self, "fields", _schema(self.fields))


@dataclass(frozen=True, slots=True)
class Assignment:
    client_id: str
    source: ModelSpec

    def __post_init__(self):
        _name(self.client_id)
        if not isinstance(self.source, ModelSpec):
            raise TypeError("expected a ModelSpec")


@dataclass(frozen=True, slots=True)
class RoundPlan:
    plan_id: str
    round_id: int
    relation: ArchitectureRelation
    assignments: tuple[Assignment, ...]

    def __post_init__(self):
        _name(self.plan_id)
        _count(self.round_id)
        if not isinstance(self.relation, ArchitectureRelation):
            raise ValueError("invalid architecture relation")
        items = tuple(self.assignments)
        object.__setattr__(self, "assignments", items)
        if not items or any(not isinstance(a, Assignment) for a in items):
            raise ValueError("expected at least one assignment")
        if len({a.client_id for a in items}) != len(items):
            raise ValueError("duplicate client assignment")
        models = {}
        architectures = {}
        for item in items:
            spec = item.source
            if models.setdefault(spec.model_id, spec) != spec:
                raise ValueError("inconsistent model metadata")
            if architectures.setdefault(spec.architecture_id, spec.fields) != spec.fields:
                raise ValueError("inconsistent architecture schema")
        if self.relation is ArchitectureRelation.IDENTICAL and len(architectures) != 1:
            raise ValueError("identical cohort requires one architecture")


@dataclass(frozen=True, slots=True)
class Contribution(Generic[State]):
    plan_id: str
    round_id: int
    assignment: Assignment
    sample_count: int
    state: State

    def __post_init__(self):
        _name(self.plan_id)
        _count(self.round_id)
        if not isinstance(self.assignment, Assignment):
            raise TypeError("expected an Assignment")
        _count(self.sample_count, 1)


class Backend(Protocol[State]):
    """describe must be read-only. clone must detach all mutable storage."""

    def describe(self, state: State) -> Iterable[FieldSpec]: ...
    def clone(self, state: State) -> State: ...


class Strategy(Protocol[State]):
    """Return a complete model collection keyed by source model ID."""

    def aggregate(
        self, plan: RoundPlan, models: Mapping[str, State],
        contributions: tuple[Contribution[State], ...],
    ) -> Mapping[str, State]: ...


@dataclass(frozen=True, slots=True)
class ModelState(Generic[State]):
    spec: ModelSpec
    state: State


@dataclass(frozen=True, slots=True)
class AggregationResult(Generic[State]):
    plan_id: str
    round_id: int
    models: tuple[ModelState[State], ...]
    contributor_ids: tuple[str, ...]
    total_samples: int
    inactive_model_ids: tuple[str, ...]


def _validate_round(plan, models, contributions, backend, check_update=None):
    expected = {a.client_id: a for a in plan.assignments}
    specs = {a.source.model_id: a.source for a in plan.assignments}
    if set(models) != set(specs):
        raise ValueError("source model IDs differ from plan")

    def check(state: State, spec: ModelSpec) -> None:
        if _schema(backend.describe(state)) != spec.fields:
            raise ValueError(f"state schema mismatch for {spec.model_id}")

    for key, spec in specs.items():
        if models[key].spec != spec:
            raise ValueError("source model metadata differs from plan")
        check(models[key].state, spec)
    batch = tuple(contributions)
    if not batch:
        raise ValueError("empty contributions")
    seen = set()
    active = set()
    for update in batch:
        if (update.plan_id, update.round_id) != (plan.plan_id, plan.round_id):
            raise ValueError("stale or unrelated round plan")
        client = update.assignment.client_id
        if client in seen:
            raise ValueError("duplicate contribution")
        if expected.get(client) != update.assignment:
            raise ValueError("unknown client or mismatched model assignment/version")
        seen.add(client)
        active.add(update.assignment.source.model_id)
        if check_update is None:
            check(update.state, update.assignment.source)
        else:
            check_update(update)

    return specs, batch, active


def run_round(
    plan: RoundPlan, models: Mapping[str, ModelState[State]],
    contributions: Iterable[Contribution[State]], *,
    backend: Backend[State], strategy: Strategy[State],
) -> AggregationResult[State]:
    """Validate against the authoritative plan, then isolate strategy execution."""
    specs, batch, active = _validate_round(plan, models, contributions, backend)
    inputs = {key: backend.clone(model.state) for key, model in models.items()}
    copies = tuple(replace(u, state=backend.clone(u.state)) for u in batch)
    outputs = strategy.aggregate(plan, inputs, copies)
    if set(outputs) != set(specs):
        raise ValueError("strategy returned incorrect model IDs")
    results = []
    for key, spec in specs.items():
        if key in active:
            if _schema(backend.describe(outputs[key])) != spec.fields:
                raise ValueError(f"state schema mismatch for {key}")
            next_spec = replace(spec, version=spec.version + 1)
            results.append(ModelState(next_spec, backend.clone(outputs[key])))
        else:
            results.append(ModelState(spec, backend.clone(models[key].state)))
    return AggregationResult(
        plan.plan_id, plan.round_id, tuple(results),
        tuple(u.assignment.client_id for u in batch),
        sum(u.sample_count for u in batch),
        tuple(key for key in specs if key not in active),
    )
