"""Workflow Dataclasses for Euphonic AI."""

# Native Library Imports
from typing import Union, Tuple
from functools import total_ordering

# Third Party Library Imports
from pydantic import BaseModel


class EuphonicNode(BaseModel):
    """Base class for Euphonic nodes."""

    id: str
    type: str
    label: str
    input_sources: dict
    parameters: dict


@total_ordering
class EuphonicConnection(BaseModel):
    """Base class for Euphonic connections."""

    source_node: str
    target_node: str

    class Config:
        """Pydantic configuration."""

        frozen = True  # Make the model immutable (essential for hashability)
        #  allow_mutation = False   #  Deprecated equivalent of frozen = True.

    def __hash__(self) -> int:
        """Calculate a hash value for the object."""
        return hash(self.tuple_representation())

    def tuple_representation(self) -> Tuple:
        """Create a tuple representation for hashing and comparison."""
        return (
            self.source_node,
            self.target_node,
        )

    def __eq__(self, other: object) -> bool:
        """Check for equality with another object."""
        if not isinstance(other, EuphonicConnection):
            return NotImplemented
        return self.tuple_representation() == other.tuple_representation()

    def __lt__(self, other: object) -> bool:
        """Less-than comparison for consistent ordering (needed by total_ordering)."""
        if not isinstance(other, EuphonicConnection):
            return NotImplemented
        return self.tuple_representation() < other.tuple_representation()


class EuphonicWorkflow(BaseModel):
    """Base class for Euphonic workflows."""

    id: str
    label: str
    description: str
    nodes: dict[str, EuphonicNode]
    connections: set[EuphonicConnection]
