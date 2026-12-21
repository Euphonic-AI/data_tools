"""Local object store implementation. Uses local filesystem to store objects."""

import os
from pathlib import Path

from common_core.interfaces.object_store.object_store_interface import (
    ObjectStoreInterface,
)

import logging
from common_core.utils.logger_utils import get_logger

logger: logging.Logger = get_logger(__name__)


class LocalObjectStore(ObjectStoreInterface):
    """Create an interface to the local filesystem.

    The local_dir specifies the directory where the files will be stored.
    The bucket_name specifies the name of the bucket under which files will be kept.
    All files are stored under a bucket folder inside the local_dir.
    """

    def __init__(self, local_dir: str = ".local_object_store"):
        """Initialize the local object store."""
        super().__init__()
        self.local_dir = Path(local_dir)
        if self.local_dir.exists() and not self.local_dir.is_dir():
            raise ValueError(
                f"Local object store: {local_dir} exists but is not a directory."
            )
        self.local_dir.mkdir(parents=True, exist_ok=True)

    def _get_path(self, bucket_name: str, obj_name: str = "") -> Path:
        ret = self.local_dir / bucket_name
        if obj_name:
            ret = ret / obj_name
        return ret

    def save(self, bucket_name: str, obj_name: str, contents: str | bytes) -> str:
        """Save a file to the object store.

        Will create folder for bucket if one doesn't already exist.

        Returns the path to the saved file.
        """
        file_path = self._get_path(bucket_name, obj_name)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "wb" if isinstance(contents, bytes) else "w"
        with open(file_path, mode) as f:
            f.write(contents)
        return str(file_path)

    def load(self, bucket_name: str, obj_name: str) -> str | bytes:
        """Load a file from the object store.

        Returns the contents of the file as string or bytes depending on file type.
        Binary formats (.parquet) are returned as bytes, text formats as string.
        """
        file_path = self._get_path(bucket_name, obj_name)
        # Determine mode based on file extension
        mode = "rb" if obj_name.endswith(".parquet") else "r"
        with open(file_path, mode) as f:
            return f.read()

    def list(self, bucket_name: str) -> list[str]:
        """List the obj_name of each object in the specified bucket."""
        bucket_dir = self._get_path(bucket_name)
        if not bucket_dir.exists():
            return []
        obj_names = []
        for p in bucket_dir.iterdir():
            if p.is_file():
                obj_name = p.relative_to(bucket_dir)
                obj_names.append(str(obj_name))
        return obj_names
