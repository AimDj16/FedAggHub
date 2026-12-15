"""Federated aggregation library."""

from importlib.metadata import version

from .core import ArchitectureRelation

__version__ = version("fedagghub")
__all__ = ["ArchitectureRelation", "__version__"]
