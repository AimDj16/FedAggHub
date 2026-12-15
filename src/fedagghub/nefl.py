"""NeFL server plans for nested widths and explicitly enabled blocks."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import ceil, isfinite
from types import MappingProxyType
from typing import Generic, Protocol

from .core import Backend, ArchitectureRelation, FieldSpec, ModelState, RoundPlan
from .core.contracts import _schema, _validate_round
from .mapping import State


@dataclass(frozen=True)
class Submodel:
    rate: float
    blocks: frozenset[str] = frozenset()

    def __post_init__(self):
        if (isinstance(self.rate, bool) or not isinstance(self.rate, (int, float))
                or not isfinite(self.rate) or not 0 < self.rate <= 1):
            raise ValueError("expected a relative width in (0, 1]")
        if isinstance(self.blocks, str):
            raise ValueError("supply a collection of block IDs")
        object.__setattr__(self, "blocks", frozenset(self.blocks))
        if any(not isinstance(b, str) or not b.strip() for b in self.blocks):
            raise ValueError("invalid block ID")


@dataclass(frozen=True)
class Shared:
    """Scale the specified axes by width. Omit the field when its block is absent."""

    axes: tuple[int, ...] = ()
    block: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "axes", tuple(self.axes))
        if (any(type(i) is not int or i < 0 for i in self.axes)
                or len(set(self.axes)) != len(self.axes)):
            raise ValueError("invalid scaling axes")

    def shape(self, field, rate):
        if any(i >= len(field.shape) for i in self.axes) or 0 in field.shape:
            raise ValueError("invalid parent dimensions or scaling axes")
        return tuple(ceil(size * rate) if i in self.axes else size
                     for i, size in enumerate(field.shape))


class NestedBackend(Backend[State], Protocol[State]):
    def nested_extract(self, shared, specific, shapes) -> State: ...
    def nested_average(self, shared, specific, groups, clear_shapes): ...


@dataclass(frozen=True)
class NestedResult(Generic[State]):
    parent: ModelState[State]
    specific: Mapping[str, State]
    contributor_counts: State
    group_counts: Mapping[str, int]
    total_samples: int


class NeFL:
    """Bind one shared parent version and the per-type field schemas to a round."""

    def __init__(self, plan: RoundPlan, layout: Mapping[str, Shared],
                 types: Mapping[str, Submodel], assignments: Mapping[str, str],
                 specific: Mapping[str, tuple[FieldSpec, ...]], *, official_zeroing=False):
        if (plan.relation != ArchitectureRelation.STRUCTURALLY_RELATED
                or len({a.source for a in plan.assignments}) != 1):
            raise ValueError("expected a single structurally related parent")
        if set(assignments) != {a.client_id for a in plan.assignments}:
            raise ValueError("assign every client exactly once")
        if (not set(assignments.values()) <= set(types) or set(specific) != set(types)
                or any(not isinstance(k, str) or not k.strip() for k in types)):
            raise ValueError("unknown or missing submodel type")
        self.plan = plan
        self.parent = plan.assignments[0].source
        self.types = MappingProxyType(dict(types))
        self.assignments = MappingProxyType(dict(assignments))
        self.layout = MappingProxyType(dict(layout))
        self.specific = MappingProxyType({k: _schema(v) if v else () for k, v in specific.items()})
        if type(official_zeroing) is not bool:
            raise ValueError("official_zeroing must be boolean")
        self.official_zeroing = official_zeroing
        if (set(layout) != {f.name for f in self.parent.fields}
                or any(f.role != "parameter" for f in self.parent.fields)):
            raise ValueError("declare exactly the shared parameter fields")
        blocks = {rule.block for rule in layout.values() if rule.block is not None}
        for key, model in types.items():
            if not model.blocks <= blocks or any(f.name in layout for f in self.specific[key]):
                raise ValueError("unknown block or conflicting field names")
            if not self._fields(key):
                raise ValueError("submodel has no shared fields")
        if not any(m.rate == 1 and m.blocks == blocks for m in types.values()):
            raise ValueError("declare a full parent type, even when inactive")

    def _fields(self, key):
        model = self.types[key]
        return tuple(replace(f, shape=self.layout[f.name].shape(f, model.rate))
                     for f in self.parent.fields
                     if self.layout[f.name].block is None
                     or self.layout[f.name].block in model.blocks)

    def _check_specific(self, specific, backend):
        if set(specific) != set(self.types):
            raise ValueError("missing or unknown per-type state")
        for key, state in specific.items():
            fields = tuple(backend.describe(state))
            if (_schema(fields) if fields else ()) != self.specific[key]:
                raise ValueError("per-type schema mismatch")

    def extract(self, parent, specific, client_id, *, backend: NestedBackend):
        if parent.spec != self.parent or _schema(backend.describe(parent.state)) != self.parent.fields:
            raise ValueError("parent differs from round plan")
        self._check_specific(specific, backend)
        if client_id not in self.assignments:
            raise ValueError("unknown client")
        key = self.assignments[client_id]
        shapes = {f.name: f.shape for f in self._fields(key)}
        return backend.nested_extract(parent.state, specific[key], shapes)

    def aggregate(self, parent, specific, contributions, *, backend: NestedBackend):
        self._check_specific(specific, backend)

        def check(item):
            key = self.assignments[item.assignment.client_id]
            expected = _schema(self._fields(key) + self.specific[key])
            if _schema(backend.describe(item.state)) != expected:
                raise ValueError("upload differs from assigned submodel")

        _, batch, _ = _validate_round(self.plan, {self.parent.model_id: parent},
                                      contributions, backend, check)
        groups = {key: [] for key in self.types}
        for item in batch:
            groups[self.assignments[item.assignment.client_id]].append(backend.clone(item.state))
        clear = {}
        if self.official_zeroing:
            rate = max(self.types[k].rate for k in groups if groups[k])
            clear = {f.name: self.layout[f.name].shape(f, rate) for f in self.parent.fields}
        shared, local, counts = backend.nested_average(
            backend.clone(parent.state), {k: backend.clone(v) for k, v in specific.items()},
            groups, clear)
        if _schema(backend.describe(shared)) != self.parent.fields:
            raise ValueError("invalid reconstructed parent")
        self._check_specific(local, backend)
        updated = ModelState(replace(self.parent, version=self.parent.version + 1), shared)
        return NestedResult(updated, local, counts, {k: len(v) for k, v in groups.items()},
                            sum(item.sample_count for item in batch))
