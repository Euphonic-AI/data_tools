"""Domain data classes for deep feature synthesis.

The immutable catalog model the DFS tool builds from ``information_schema`` and walks
to derive the feature matrix: a table's columns, its declared foreign keys, the catalog
snapshot, the resolved grain, and the oriented relationship edges. Pure state — no
behaviour; the synthesis logic lives in ``common_core.tools.calculate_deep_feature_synthesis``.
"""

# Standard Libraries
from dataclasses import dataclass
from typing import NamedTuple


class Column(NamedTuple):
    """A single table column and its declared type."""

    name: str
    data_type: str
    is_nullable: bool


@dataclass(frozen=True)
class ForeignKey:
    """A declared foreign-key edge; composite-safe (columns ordered and aligned)."""

    constraint_schema: str
    constraint_name: str
    from_schema: str
    from_table: str
    from_columns: tuple[str, ...]
    to_schema: str
    to_table: str
    to_columns: tuple[str, ...]


@dataclass(frozen=True)
class Catalog:
    """In-memory snapshot of the schemas relevant to one DFS invocation."""

    columns: dict[tuple[str, str], list[Column]]
    primary_keys: dict[tuple[str, str], list[str]]
    foreign_keys: list[ForeignKey]


@dataclass(frozen=True)
class Grain:
    """The DFS unit of analysis: the target table's PK plus the target label column."""

    schema: str
    table: str
    primary_key_columns: tuple[str, ...]
    target_column: str


@dataclass(frozen=True)
class Relationship:
    """A declared-FK edge reachable from the grain, oriented for feature building.

    ``kind == "parent"``: the anchor's FK references the related table's PK (many:1) —
    attach the related columns to the anchor 1:1.
    ``kind == "child"``: the related table's FK references the anchor's PK (1:many) —
    aggregate the related table up to the anchor.

    The join is always ``anchor.anchor_columns == related.related_columns``.
    """

    kind: str
    anchor_schema: str
    anchor_table: str
    anchor_columns: tuple[str, ...]
    related_schema: str
    related_table: str
    related_columns: tuple[str, ...]
    hops: int
    # Unique feature-name prefix for this edge — distinguishes multiple relationships to the
    # same table (e.g. OwnerId vs CreatedById -> User) and same-named tables across schemas.
    name: str = ""
