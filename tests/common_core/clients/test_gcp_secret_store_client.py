import os
import uuid
import pytest
from google.cloud.resourcemanager_v3 import ProjectsClient
from google.cloud import secretmanager

from common_core.clients.gcp_secret_store_client import (
    GCPSecretStoreClient,
    SecretCreate,
    SecretDetail,
    SecretFetchException,
)

from tests.utils import check_datetime_near_now


@pytest.fixture(scope="session", autouse=True)
def project_id():
    """Ensure GOOGLE_PROJECT is set and that the project exists."""
    proj = os.getenv("GOOGLE_PROJECT")
    if not proj:
        print("Skipping test because GOOGLE_PROJECT is not set in the environment")
        # import sys
        # sys.exit(1)
        pytest.skip("GOOGLE_PROJECT is not set in the environment")
    client = ProjectsClient()
    project_name = f"projects/{proj}"
    try:
        # This call will raise an exception if the project does not exist.
        client.get_project(name=project_name)
    except Exception as e:
        print("Skipping test because project not found or not accessible:", e)
        # import sys
        # sys.exit(1)
        pytest.skip(f"Project {proj} not found or not accessible: {e}")
    return proj


@pytest.fixture
def store(project_id):
    """Return a GCPSecretStoreClient instance using the provided project id."""
    return GCPSecretStoreClient(project_id)


UNIT_TEST_SECRET_PREFIX = "test_gcp_secret_store-"


def generate_test_secret_name(second_prefix: str = "") -> str:
    """Generate a unique secret name for testing."""
    return f"{UNIT_TEST_SECRET_PREFIX}{second_prefix}{uuid.uuid4().hex[:8]}"


@pytest.fixture(autouse=True)
def cleanup_secrets(project_id):
    f"""
    Fixture that deletes all test secrets after each test using GCP's Secret Manager client.
    Only secrets with names that start with "{UNIT_TEST_SECRET_PREFIX}" are removed.
    """
    yield
    client = secretmanager.SecretManagerServiceClient()
    parent = f"projects/{project_id}"
    for secret in client.list_secrets(request={"parent": parent}):
        secret_id = secret.name.split("/")[-1]
        if secret_id.startswith(UNIT_TEST_SECRET_PREFIX):
            try:
                client.delete_secret(request={"name": secret.name})
            except Exception:
                pass


@pytest.mark.integration
def test_list_secrets_empty(store: GCPSecretStoreClient):
    secrets = store.list_secrets()
    # Note there could be other secrets in this GCP account
    # So, let's filter to only those with the specified test prefix
    test_secrets = [s for s in secrets if s.name.startswith(UNIT_TEST_SECRET_PREFIX)]
    assert len(test_secrets) == 0


@pytest.mark.integration
def test_create_get_list_secret(store: GCPSecretStoreClient):
    secret_name = generate_test_secret_name()
    secret = SecretCreate(name=secret_name, value="value1")
    # Create secret
    store.create_secret(secret)
    # Get secret and check creation timestamp
    fetched = store.get_secret(secret_name)
    check_datetime_near_now(fetched.createdAt)
    assert fetched.updatedAt is None

    # List secrets and filter for our test secret
    secrets = store.list_secrets()
    test_secrets = [s for s in secrets if s.name == secret_name]
    assert len(test_secrets) == 1


@pytest.mark.integration
def test_create_secret_empty_value(store: GCPSecretStoreClient):
    secrets = store.list_secrets()
    # Note there could be other secrets in this GCP account
    # So, let's filter to only those with the specified test prefix
    test_secrets = [s for s in secrets if s.name.startswith(UNIT_TEST_SECRET_PREFIX)]
    assert len(test_secrets) == 0
    secret_name = generate_test_secret_name()
    secret = SecretCreate(name=secret_name, value="")
    with pytest.raises(SecretFetchException) as exc_info:
        store.create_secret(secret)
    assert "400 Secret Payload cannot be empty" in str(exc_info.value)
    secrets = store.list_secrets()
    # Note there could be other secrets in this GCP account
    # So, let's filter to only those with the specified test prefix
    test_secrets = [s for s in secrets if s.name.startswith(UNIT_TEST_SECRET_PREFIX)]
    assert len(test_secrets) == 0


@pytest.mark.integration
def test_create_two_secrets_list(store: GCPSecretStoreClient):
    secret_name1 = generate_test_secret_name()
    secret_name2 = generate_test_secret_name()
    secret1 = SecretCreate(name=secret_name1, value="value1")
    secret2 = SecretCreate(name=secret_name2, value="value2")
    store.create_secret(secret1)
    store.create_secret(secret2)

    secrets = store.list_secrets()
    names = [s.name for s in secrets]
    assert secret_name1 in names
    assert secret_name2 in names


@pytest.mark.integration
def test_create_delete_get_secret(store: GCPSecretStoreClient):
    secret_name = generate_test_secret_name()
    secret = SecretCreate(name=secret_name, value="value1")
    store.create_secret(secret)
    store.delete_secret(secret_name)
    secrets = store.list_secrets()
    names = [s.name for s in secrets]
    assert secret_name not in names

    with pytest.raises(SecretFetchException):
        store.get_secret(secret_name)


@pytest.mark.integration
def test_delete_nonexistent_secret(store: GCPSecretStoreClient):
    fake_secret = generate_test_secret_name()
    with pytest.raises(SecretFetchException):
        store.delete_secret(fake_secret)


@pytest.mark.integration
def test_create_duplicate_secret(store: GCPSecretStoreClient):
    secret_name = generate_test_secret_name()
    secret = SecretCreate(name=secret_name, value="value1")
    store.create_secret(secret)
    with pytest.raises(SecretFetchException):
        store.create_secret(secret)


@pytest.mark.integration
def test_get_nonexistent_secret(store: GCPSecretStoreClient):
    fake_secret = generate_test_secret_name()
    with pytest.raises(SecretFetchException):
        store.get_secret(fake_secret)


@pytest.mark.integration
def test_secret_exists_returns_true_for_existing_secret(
    store: GCPSecretStoreClient,
):
    name = generate_test_secret_name()
    store.create_secret(SecretCreate(name=name, value="v"))
    assert store.secret_exists(name) is True


@pytest.mark.integration
def test_secret_exists_returns_false_for_missing_secret(
    store: GCPSecretStoreClient,
):
    # Per the contract documented on secret_exists, any SDK exception
    # (NotFound here, but also PermissionDenied / transient / auth) yields
    # False.
    assert store.secret_exists(generate_test_secret_name()) is False


@pytest.mark.integration
def test_update_secret(store: GCPSecretStoreClient):
    secret_name = generate_test_secret_name()
    secret = SecretCreate(name=secret_name, value="initial")
    store.create_secret(secret)
    # Initially updatedAt should be None
    fetched = store.get_secret(secret_name)
    check_datetime_near_now(fetched.createdAt)
    assert fetched.updatedAt is None

    # Update the secret
    updated = store.update_secret(secret_name, "updated")
    check_datetime_near_now(updated.createdAt)
    check_datetime_near_now(updated.updatedAt)
    assert updated.createdAt == fetched.createdAt


@pytest.mark.integration
def test_delete_all_secrets(store: GCPSecretStoreClient):
    # Create multiple test secrets.
    secret_names = [generate_test_secret_name() for _ in range(3)]
    secrets = [
        SecretCreate(name=name, value=f"value-{i}")
        for i, name in enumerate(secret_names)
    ]
    for secret in secrets:
        store.create_secret(secret)

    # Delete all test secrets.
    store.delete_all_secrets()

    # Verify no secrets with the test prefix remain.
    remaining = [
        s for s in store.list_secrets() if s.name.startswith(UNIT_TEST_SECRET_PREFIX)
    ]
    assert len(remaining) == 0


@pytest.mark.integration
def test_delete_all_secrets_with_prefix(store: GCPSecretStoreClient):
    # Define a custom prefix for this test.
    custom_prefix = "test_delete_all_secrets_with_prefix-"
    secret1_name = generate_test_secret_name(second_prefix=custom_prefix)
    secret1 = SecretCreate(name=secret1_name, value="value1")
    secret2_name = generate_test_secret_name(second_prefix=custom_prefix)
    secret2 = SecretCreate(name=secret2_name, value="value2")
    secret3_name = generate_test_secret_name(second_prefix=custom_prefix)
    secret3 = SecretCreate(name=secret3_name, value="value3")
    # Create a secret that does not match the custom prefix.
    secret4_name = generate_test_secret_name()
    secret4 = SecretCreate(name=secret4_name, value="value4")

    store.create_secret(secret1)
    store.create_secret(secret2)
    store.create_secret(secret3)
    store.create_secret(secret4)
    secrets = store.list_secrets()
    matching = [s for s in secrets if s.name.startswith(UNIT_TEST_SECRET_PREFIX)]
    assert len(matching) == 4

    # Delete only secrets with the given custom prefix.
    store.delete_all_secrets(UNIT_TEST_SECRET_PREFIX + custom_prefix)

    # Verify the secrets with the prefix are deleted.
    remaining = [
        s for s in store.list_secrets() if s.name.startswith(UNIT_TEST_SECRET_PREFIX)
    ]
    assert len(remaining) == 1
    assert remaining[0].name == secret4_name
