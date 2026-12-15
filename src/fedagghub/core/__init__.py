"""Public framework-independent aggregation contracts."""

from .architecture import ArchitectureRelation
from .contracts import (
    AggregationResult, Assignment, Backend, Contribution, FieldSpec, ModelState,
    ModelSpec, RoundPlan, Strategy, run_round,
)

__all__ = [
    "AggregationResult", "ArchitectureRelation", "Assignment", "Backend",
    "Contribution", "FieldSpec", "ModelState", "ModelSpec", "RoundPlan",
    "Strategy", "run_round",
]
