"""Defines the interface for object store implementations."""

from abc import ABC, abstractmethod
from common_core.data_classes.base_classes import ServiceData


class ObjectStoreInterface(ABC):
    """Defines the interface for object store implementations."""

    @abstractmethod
    def save(self, bucket_name: str, obj_name: str, contents: str | bytes) -> str:
        """Save a file to the object store.

        Returns the path to the saved file.
        """
        pass

    @abstractmethod
    def load(self, bucket_name: str, obj_name: str) -> str | bytes:
        """Load a file from the object store.

        Returns the contents of the file.
        """
        pass

    def save_all(
        self, bucket_name: str, obj_names: list[str], contents: list[str | bytes]
    ) -> list[str]:
        """Save multiple files to the object store.

        Returns a list of paths to the saved files.
        """
        paths = []
        for obj_name, contents_single in zip(obj_names, contents):
            paths.append(self.save(bucket_name, obj_name, contents_single))
        return paths

    @abstractmethod
    def list(self, bucket_name: str) -> list[str]:
        """List the obj_name of each object in the specified bucket."""
        pass
