"""Framework-independent descriptions of client cohorts."""

from enum import StrEnum


class ArchitectureRelation(StrEnum):
    """Declared structural relationship. Strategies still validate compatibility."""

    IDENTICAL = "identical"
    STRUCTURALLY_RELATED = "structurally_related"
    ARBITRARY = "arbitrary"
