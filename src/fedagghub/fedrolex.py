"""Round-indexed FedRolex selection with explicit reference conventions."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Generic, Protocol
from enum import StrEnum
from math import ceil, floor

from .core import RoundPlan, ModelSpec, ModelState
from .mapping import MappedResult, State, _run_mapped
from .heterofl import HeteroFL, HeteroFLBackend, Layer


class Convention(StrEnum):
    OFFICIAL = "official"
    PAPER = "paper"


@dataclass(frozen=True)
class Shortcut:
    """Projection connecting the first block input to the last block output."""

    weight: str
    start: str
    end: str


class RollingBackend(HeteroFLBackend[State], Protocol[State]):
    def reconstruct_fedrolex(self, source, updates, labels, classifier, prior): ...


@dataclass(frozen=True)
class History(Generic[State]):
    source: ModelSpec
    counters: State


@dataclass(frozen=True)
class RollingResult(MappedResult[State]):
    history: History[State] | None


@dataclass(frozen=True)
class FedRolex(HeteroFL):
    """Rolling channel maps with paper or reference-code aggregation."""

    convention: Convention = Convention.OFFICIAL

    @classmethod
    def prepare(cls, plan: RoundPlan, layers: tuple[Layer, ...],
                rates: Mapping[str, float], *, global_rate: float = 1.0,
                labels: Mapping[str, tuple[int, ...]] | None = None,
                convention: Convention = Convention.OFFICIAL,
                step: int = 1, shortcuts: tuple[Shortcut, ...] = ()):
        """Freeze indices for this zero-based round, including full-width rotations."""
        convention = Convention(convention)
        if type(step) is not int or step <= 0:
            raise ValueError("step must be a positive integer")

        def select(width, ratio):
            offset = plan.round_id * step
            if convention is Convention.OFFICIAL:
                offset = -offset
                size = ceil(width * ratio)
            else:
                size = floor(width * ratio)
            if not size:
                raise ValueError("paper convention yields an empty hidden layer")
            return tuple((offset + i) % width for i in range(size))

        prepared = cls._prepare(plan, layers, rates, global_rate, labels, select, tuple(shortcuts))
        return replace(prepared, convention=convention)

    def aggregate(self, parent: ModelState[State], contributions, *,
                  backend: RollingBackend[State],
                  history: History[State] | None = None) -> RollingResult[State]:
        if self.convention is Convention.PAPER:
            if history is not None:
                raise ValueError("paper averaging does not use reference counters")
            out = super().aggregate(parent, contributions, backend=backend)
            return RollingResult(out.result, out.contributor_counts, out.sample_totals, None)

        if history is not None and history.source != parent.spec:
            raise ValueError("counter history does not match parent version")
        if history is None and self.mapped.plan.round_id:
            raise ValueError("continue official rounds with the previous result.history")
        counters = None

        def combine(source, updates):
            nonlocal counters
            state, counts, totals, counters = backend.reconstruct_fedrolex(
                source, updates, dict(self.labels), self.classifier,
                None if history is None else history.counters,
            )
            return state, counts, totals

        out = _run_mapped(self.mapped, parent, contributions, backend, combine)
        return RollingResult(out.result, out.contributor_counts, out.sample_totals,
                             History(out.result.models[0].spec, counters))
