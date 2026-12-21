"""GCP secret store implementation."""

import datetime

from google.cloud import secretmanager
from typing import List, Optional
from pydantic import BaseModel

from common_core.utils.logger_utils import get_logger

logger = get_logger("gcp_secret_store")


"""Shared data models."""


class SecretMetadata(BaseModel):
    """Secret metadata."""

    name: str
    description: Optional[str] = None
    createdAt: Optional[datetime.datetime] = None
    updatedAt: Optional[datetime.datetime] = None


class SecretDetail(SecretMetadata):
    """Secret metadata and details, including the secret value."""

    value: str

    def metadata(self) -> SecretMetadata:
        """Return a redacted instance of SecretDetail with the value removed."""
        data = self.model_dump(exclude={"value"})
        return SecretMetadata.model_validate(data)


class SecretCreate(BaseModel):
    """Secret create model."""

    name: str
    value: str
    description: Optional[str] = None


class SecretUpdate(BaseModel):
    """Secret update model."""

    value: str


class SecretFetchException(Exception):
    """Exception raised when a secret is not found for some reason."""

    pass


class GCPSecretStoreClient:
    """Cloud implementation using GCP secret manager.

    All methods are synchronous since the underlying Google Cloud SDK
    is synchronous.
    """

    def __init__(self, project_id: str):
        """Initialize the GCP secret store client."""
        self.project_id = project_id
        self.client = secretmanager.SecretManagerServiceClient()
        self.parent = f"projects/{project_id}"

    def _raise_not_found(self, name: str) -> None:
        raise SecretFetchException(f"Secret '{name}' not found")

    def list_secrets(self) -> List[SecretMetadata]:
        """List all secrets.

        Note: Does not fetch descriptions (annotations) for performance.
        """
        secrets = []
        for secret in self.client.list_secrets(request={"parent": self.parent}):
            # secret.name is in the form: projects/<project>/secrets/<secret_name>
            name = secret.name.split("/")[-1]
            # The list operation does not return annotations (description).
            secrets.append(
                SecretMetadata(
                    name=name, createdAt=secret.create_time, description=None
                )
            )
        return secrets

    def secret_exists(self, name: str) -> bool:
        """Return True iff a secret with this name exists.

        Calls Secret Manager's ``get_secret`` (metadata only) rather than
        ``access_secret_version`` — needs only ``secretmanager.secrets.get``
        permission, never reads the secret value.

        Returns False for **any** exception from the SDK, not only
        ``NotFound``: ``PermissionDenied``, transient errors
        (``ServiceUnavailable``, ``DeadlineExceeded``), and auth errors
        all yield False. Callers that need to distinguish "definitely
        missing" from "couldn't verify" should not rely on this method
        alone — use the underlying client directly.
        """
        secret_name = f"{self.parent}/secrets/{name}"
        try:
            self.client.get_secret(request={"name": secret_name})
            return True
        except Exception:
            return False

    def get_secret(self, name: str) -> SecretDetail:
        """Get a secret by name, including its description from annotations."""
        secret_name = f"{self.parent}/secrets/{name}"
        secret_version_name = f"{secret_name}/versions/latest"
        try:
            secret_meta = self.client.get_secret(request={"name": secret_name})
            response = self.client.access_secret_version(
                request={"name": secret_version_name}
            )
        except Exception as e:
            logger.error(f"Error getting secret '{name}': {str(e)}")
            self._raise_not_found(name)

        secret_value = response.payload.data.decode("UTF-8")
        description = secret_meta.annotations.get("description")

        # Determine updatedAt by checking if there's more than one enabled version (simplistic approach)
        versions = self.client.list_secret_versions(
            request={"parent": secret_name, "filter": "state=ENABLED"}
        )
        updated_at = None
        version_list = list(versions)
        if len(version_list) > 1:
            latest_version = max(version_list, key=lambda v: v.create_time)
            first_version_time = min(v.create_time for v in version_list)
            if latest_version.create_time > first_version_time:
                updated_at = latest_version.create_time

        return SecretDetail(
            name=name,
            value=secret_value,
            description=description,
            createdAt=secret_meta.create_time,
            updatedAt=updated_at,
        )

    def create_secret(self, secret: SecretCreate) -> SecretMetadata:
        """Create a new secret."""
        annotations = {}
        if secret.description:
            annotations["description"] = secret.description

        try:
            created_secret = self.client.create_secret(
                request={
                    "parent": self.parent,
                    "secret_id": secret.name,
                    "secret": {
                        "replication": {"automatic": {}},
                        "annotations": annotations,  # Add annotations here
                    },
                }
            )
        except Exception as e:
            logger.error(f"Error creating secret '{secret.name}': {str(e)}")
            raise SecretFetchException(f"Error creating secret: {str(e)}")
        # Add the secret version with the payload
        payload = secret.value.encode("UTF-8")
        try:
            self.client.add_secret_version(
                request={
                    "parent": created_secret.name,
                    "payload": {"data": payload},
                }
            )
        except Exception as e:
            logger.error(f"Error adding secret version for '{secret.name}': {str(e)}")
            # Clean up the created secret if adding version fails
            try:
                self.client.delete_secret(request={"name": created_secret.name})
            except Exception as del_e:
                logger.error(
                    f"Failed to cleanup secret '{secret.name}' after version add failure: {del_e}"
                )
            raise SecretFetchException(f"Error adding secret version: {str(e)}")

        return SecretMetadata(
            name=secret.name,
            description=secret.description,
            createdAt=created_secret.create_time,
        )

    def update_secret(self, name: str, value: str) -> SecretMetadata:
        """Update a secret value by adding a new version."""
        # GCP Secret Manager does not support directly updating a secret's value.
        # Instead, we add a new secret version.
        secret_full_name = f"{self.parent}/secrets/{name}"
        try:
            secret_detail = self.get_secret(name)
        except SecretFetchException as e:
            raise e
        except Exception as e:
            logger.error(f"Error getting secret '{name}' before update: {str(e)}")
            # If get_secret fails for other reasons, treat as not found for update purposes
            self._raise_not_found(name)

        payload = value.encode("UTF-8")
        try:
            new_version = self.client.add_secret_version(
                request={
                    "parent": secret_full_name,
                    "payload": {"data": payload},
                }
            )
        except Exception as e:
            logger.error(f"Error adding new version to secret '{name}': {str(e)}")
            raise SecretFetchException(f"Failed to add new version to secret: {str(e)}")

        return SecretMetadata(
            name=name,
            description=secret_detail.description,
            createdAt=secret_detail.createdAt,
            updatedAt=new_version.create_time,
        )

    def delete_secret(self, name: str) -> None:
        """Delete a secret."""
        secret_full_name = f"{self.parent}/secrets/{name}"
        try:
            self.client.delete_secret(request={"name": secret_full_name})
        except Exception as e:
            logger.error(f"Error deleting secret: {str(e)}")
            self._raise_not_found(name)

    def delete_all_secrets(self, secret_prefix: str = "") -> None:
        """Delete all secrets whose name starts with the secret_prefix."""
        # GCP Secret Manager does not support bulk deletion.
        # We need to list and delete each secret individually.
        secrets = self.list_secrets()
        for secret in secrets:
            try:
                if secret_prefix and not secret.name.startswith(secret_prefix):
                    continue
                self.delete_secret(secret.name)
            except Exception as e:
                logger.error(f"Error deleting secret {secret.name}: {str(e)}")
                continue
