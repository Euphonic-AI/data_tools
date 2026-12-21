import pytest
from pathlib import Path
from common_core.interfaces.object_store.local_object_store import LocalObjectStore


def test_initialize_creates_local_dir(tmp_path):
    local_dir = Path(tmp_path, ".local_object_store")
    LocalObjectStore(local_dir=local_dir)
    assert local_dir.exists() and local_dir.is_dir()
    # dir should be empty
    assert not any(local_dir.iterdir())


@pytest.mark.parametrize("obj_name", ["test_file.txt", "many/extra/dirs/test_file.txt"])
def test_save_and_load(tmp_path, obj_name):
    local_dir = Path(tmp_path, ".local_object_store")
    local_store = LocalObjectStore(local_dir=local_dir)

    bucket_name = "test_bucket"
    contents = "Hello, World!"
    local_store.save(bucket_name, obj_name, contents)

    file_path = Path(local_dir, bucket_name, obj_name)
    assert file_path.exists() and file_path.is_file()
    assert file_path.parent.exists() and file_path.parent.is_dir()

    loaded_contents = local_store.load(bucket_name, obj_name)
    assert loaded_contents == contents
