"""OAuth 2.0 utilities for authentication across the common core."""

# standard libraries
import base64
import hashlib
import logging
from logging import Logger
from pathlib import Path
from typing import Optional

# third-party libraries
import diskcache
import requests
from pydantic import BaseModel, Field, validator
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

# local libraries
from common_core.utils.logger_utils import get_logger
from common_core.global_config.settings import Settings, get_settings

# Module-level logger for tenacity's before_sleep hook. The @retry decorator is
# bound at import time, so it can't see the per-call logger passed to the wrapped
# function; retry/backoff logging goes here instead.
_module_logger = get_logger("oauth_utils")


class OAuthConfig(BaseModel):
    """OAuth 2.0 authentication configuration.

    Supports multiple OAuth 2.0 grant types and provider-specific configurations.
    """

    auth_type: str = "oauth"
    grant_type: str = Field(
        ...,
        description="OAuth grant type (client_credentials, password, authorization_code, refresh_token)",
    )
    token_url: Optional[str] = Field(
        None, description="OAuth token endpoint URL (can be derived from login_url)"
    )
    client_id: Optional[str] = Field(
        None, description="OAuth client ID (can be set via consumer_key)"
    )
    client_secret: Optional[str] = Field(
        None, description="OAuth client secret (can be set via consumer_secret)"
    )
    username: Optional[str] = Field(None, description="Username for password grant")
    password: Optional[str] = Field(None, description="Password for password grant")
    scope: Optional[str] = Field(None, description="OAuth scope")
    audience: Optional[str] = Field(None, description="OAuth audience")

    # Salesforce-specific fields
    security_token: Optional[str] = Field(
        None, description="Salesforce security token (appended to password)"
    )
    login_url: Optional[str] = Field(
        None, description="Salesforce login URL (alternative to token_url)"
    )
    consumer_key: Optional[str] = Field(
        None, description="Salesforce consumer key (alias for client_id)"
    )
    consumer_secret: Optional[str] = Field(
        None, description="Salesforce consumer secret (alias for client_secret)"
    )

    @validator("grant_type")
    def validate_grant_type(cls, v):
        """Validate OAuth grant type is supported."""
        valid_grants = [
            "client_credentials",
            "password",
            "authorization_code",
            "refresh_token",
        ]
        if v not in valid_grants:
            raise ValueError(f"Invalid grant_type. Must be one of {valid_grants}")
        return v

    def model_post_init(self, __context):
        """Post-initialization processing for Salesforce compatibility."""
        # Map Salesforce consumer_key/secret to OAuth client_id/secret if needed
        if self.consumer_key and not self.client_id:
            object.__setattr__(self, "client_id", self.consumer_key)
        if self.consumer_secret and not self.client_secret:
            object.__setattr__(self, "client_secret", self.consumer_secret)

        # For Salesforce: use login_url to generate token_url if needed
        if self.login_url and not self.token_url:
            token_url = self.login_url.rstrip("/") + "/services/oauth2/token"
            object.__setattr__(self, "token_url", token_url)

        # Validate that required fields are set after mapping
        if not self.token_url:
            raise ValueError("token_url or login_url must be provided")
        if not self.client_id:
            raise ValueError("client_id or consumer_key must be provided")
        if not self.client_secret:
            raise ValueError("client_secret or consumer_secret must be provided")


def get_token_cache(settings: Settings) -> diskcache.Cache:
    """Get or create the OAuth token cache instance.

    Args:
        settings: Settings instance containing token cache configuration

    Returns:
        Cache instance for storing OAuth tokens

    Raises:
        Exception: If cache directory creation fails
    """
    # Create cache directory if it doesn't exist
    cache_dir = Path(settings.token_cache_directory)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Use standard Cache for token storage
    return diskcache.Cache(
        directory=str(cache_dir),
        timeout=60,  # SQLite lock timeout in seconds
    )


def _generate_cache_key(config: OAuthConfig) -> str:
    """Generate a cache key for OAuth token based on connection credentials.

    Args:
        config: OAuth configuration

    Returns:
        SHA256 hash of the connection credentials
    """
    # Include token_url, client_id, and client_secret in the cache key
    # This ensures different credentials get different cached tokens
    key_components = f"{config.token_url}:{config.client_id}:{config.client_secret}"
    return hashlib.sha256(key_components.encode("utf-8")).hexdigest()


# Retry policy for 429 ("too_many_requests") responses from the token endpoint.
# The single-flight lock in get_oauth_token already collapses a concurrent burst
# to one request, so these retries only cover a residual/transient rate-limit
# (e.g. a token expiring within another caller's ~60s re-auth window). Bounded so
# a genuinely stuck endpoint fails fast rather than hanging the pipeline.
_OAUTH_429_MAX_ATTEMPTS = 3
_OAUTH_429_BASE_BACKOFF_SECONDS = 2.0
_OAUTH_429_MAX_BACKOFF_SECONDS = 20.0


class OAuthRateLimitError(Exception):
    """Raised when the OAuth token endpoint responds with HTTP 429."""


def _read_cached_token(
    cache_key: str, settings: Settings, logger: Logger
) -> Optional[dict]:
    """Return a valid cached token dict, or None on miss/disabled/error.

    diskcache handles TTL expiry internally, so a non-None result is fresh.
    Any cache access error is swallowed (logged) so we fall back to a live fetch.
    """
    if not settings.token_cache_enabled:
        return None
    try:
        cache = get_token_cache(settings)
        cached_token_data = cache.get(cache_key)
        if cached_token_data is None:
            return None
        if isinstance(cached_token_data, dict):
            return cached_token_data
        logger.warning(
            "Cached OAuth token data is not a dict and is instead "
            f"of type {type(cached_token_data)}. Ignoring cached value."
        )
        cache.delete(cache_key)
        return None
    except Exception as e:
        logger.warning(f"Error accessing token cache: {e}. Proceeding without cache.")
        return None


def _post_token_request(
    config: OAuthConfig,
    body_data_type: str,
    client_info_location: str,
    logger: Logger,
) -> dict:
    """POST once to the token endpoint and return the parsed token dict.

    Raises OAuthRateLimitError on HTTP 429 so the caller can retry, and a plain
    Exception on any other failure (which is not retried).
    """
    # Narrowed for the type checker; get_oauth_token already asserted these.
    assert config.token_url is not None, "token_url must be set"
    assert config.client_id is not None, "client_id must be set"
    assert config.client_secret is not None, "client_secret must be set"

    logger.debug(f"Retrieving OAuth token from {config.token_url}")

    headers = {}
    payload = {
        "grant_type": config.grant_type,
    }
    if client_info_location == "body":
        payload["client_id"] = config.client_id
        payload["client_secret"] = config.client_secret
    elif client_info_location == "header":
        # Move client_id and client_secret to Authorization header
        # 2. Prepare Headers (Basic Auth: Base64 Encoded ClientID:ClientSecret)
        creds = f"{config.client_id}:{config.client_secret}"
        encoded_creds = base64.b64encode(creds.encode("utf-8")).decode("utf-8")
        headers = {
            "Authorization": f"Basic {encoded_creds}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
    else:
        raise ValueError("client_info_location must be 'body' or 'header'")

    if config.grant_type == "password":
        if not config.username or not config.password:
            raise ValueError("Username and password required for password grant type")
        payload["username"] = config.username
        payload["password"] = config.password

    if config.scope:
        payload["scope"] = config.scope

    if config.audience:
        payload["audience"] = config.audience

    try:
        if body_data_type == "form":
            response = requests.post(config.token_url, headers=headers, data=payload)
        elif body_data_type == "json":
            response = requests.post(config.token_url, headers=headers, json=payload)
        else:
            raise ValueError("body_data_type must be 'form' or 'json'")
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to retrieve OAuth token: {e}")
        raise Exception(f"OAuth token retrieval failed: {e}") from e

    # Check response status before parsing for better error messages
    if not (200 <= response.status_code < 300):
        try:
            error_data = response.json()
        except Exception:
            logger.debug(
                "OAuth: error response is not JSON, using text for error message"
            )
            error_data = response.text

        error_msg = f"OAuth token retrieval failed with status code {response.status_code}: {error_data}"
        logger.error(error_msg)
        if response.status_code == 429:
            raise OAuthRateLimitError(error_msg)
        raise Exception(error_msg)

    token_data = response.json()

    if "access_token" not in token_data:
        raise ValueError(f"No access_token in response: {token_data}")

    logger.debug("Successfully retrieved OAuth token")
    return token_data


@retry(
    # Retry ONLY a 429 rate-limit; all other failures (bad creds, network
    # errors, malformed responses) are permanent for this call and propagate
    # immediately. wait_random_exponential gives jittered exponential backoff,
    # and reraise=True surfaces the original OAuthRateLimitError once the
    # attempt budget is exhausted instead of tenacity's RetryError wrapper.
    stop=stop_after_attempt(_OAUTH_429_MAX_ATTEMPTS),
    wait=wait_random_exponential(
        multiplier=_OAUTH_429_BASE_BACKOFF_SECONDS,
        max=_OAUTH_429_MAX_BACKOFF_SECONDS,
    ),
    retry=retry_if_exception_type(OAuthRateLimitError),
    reraise=True,
    before_sleep=before_sleep_log(_module_logger, logging.WARNING),
)
def _request_oauth_token(
    config: OAuthConfig,
    body_data_type: str,
    client_info_location: str,
    logger: Logger,
) -> dict:
    """Fetch a token, retrying HTTP 429 with jittered exponential backoff.

    Thin tenacity-wrapped entry point over _post_token_request. The single-flight
    lock in get_oauth_token already collapses the concurrent burst to one request,
    so this retry only covers a residual/transient rate-limit (e.g. a token
    expiring within another caller's ~60s re-auth window).
    """
    return _post_token_request(config, body_data_type, client_info_location, logger)


def _cache_token(
    cache_key: str, token_data: dict, settings: Settings, logger: Logger
) -> None:
    """Cache a freshly retrieved token with a TTL derived from expires_in."""
    if not settings.token_cache_enabled:
        return
    try:
        # Get expires_in from response (default to 3600 seconds = 1 hour if not provided)
        expires_in = token_data.get("expires_in", 3600)

        # Add a buffer time to avoid using tokens right before expiration.
        # This helps prevent race conditions where token expires during use.
        ttl_seconds = max(
            expires_in - settings.token_cache_buffer_seconds, 60
        )  # Minimum 60 seconds

        cache = get_token_cache(settings)
        cache.set(cache_key, token_data, expire=ttl_seconds)

        logger.debug(
            f"Cached OAuth token for {ttl_seconds} seconds (original expires_in: {expires_in})"
        )
    except Exception as e:
        logger.warning(f"Error caching OAuth token: {e}. Token will not be cached.")


def get_oauth_token(
    config: OAuthConfig,
    body_data_type: str = "form",
    client_info_location: str = "body",
    logger: Logger = get_logger("get_oauth_token"),
) -> dict:
    """Retrieve OAuth 2.0 access token with caching support.

    This function caches tokens to avoid hitting rate limits on token endpoints.
    Tokens are cached based on connection credentials and automatically expire
    based on the expires_in field (with a 15-minute buffer for safety).

    Args:
        config: OAuth configuration
        body_data_type: Format for request body ("form" or "json")
        client_info_location: Where to put client credentials ("body" or "header")
        logger: Logger instance

    Returns:
        A dict containing access token, and other info potentially including
        refresh token, expiration, etc.

    Raises:
        ValueError: If required fields are missing for the grant type
        Exception: If token retrieval fails
    """
    # Validate required fields (should already be validated in model_post_init)
    assert config.token_url is not None, "token_url must be set"
    assert config.client_id is not None, "client_id must be set"
    assert config.client_secret is not None, "client_secret must be set"

    settings = get_settings()
    cache_key = _generate_cache_key(config)

    # Fast path: return a cached token without acquiring the lock.
    # diskcache handles TTL expiry, so a hit here is guaranteed fresh.
    cached = _read_cached_token(cache_key, settings, logger)
    if cached is not None:
        logger.debug("Using cached OAuth token")
        return cached

    # Cache disabled: nothing to coordinate, just fetch.
    if not settings.token_cache_enabled:
        return _request_oauth_token(
            config, body_data_type, client_info_location, logger
        )

    # Single-flight: on a cold/expired cache, N concurrent callers would all miss
    # above and stampede the token endpoint, tripping its 60s re-auth rate limit
    # (429). Serialize the miss path on a per-credential lock and re-check the
    # cache inside it, so only the first caller actually hits the endpoint and the
    # rest reuse its result. The lock's expire guards against a caller dying while
    # holding it. If the lock itself is unavailable, fall back to a direct fetch.
    try:
        cache = get_token_cache(settings)
        lock = diskcache.Lock(cache, f"oauth_token_lock:{cache_key}", expire=90)
    except Exception as e:
        logger.warning(
            f"Error creating OAuth token lock: {e}. Fetching without single-flight."
        )
        token_data = _request_oauth_token(
            config, body_data_type, client_info_location, logger
        )
        _cache_token(cache_key, token_data, settings, logger)
        return token_data

    with lock:
        # Another caller may have populated the cache while we waited for the lock.
        cached = _read_cached_token(cache_key, settings, logger)
        if cached is not None:
            logger.debug("Using OAuth token fetched by a concurrent caller")
            return cached

        token_data = _request_oauth_token(
            config, body_data_type, client_info_location, logger
        )
        _cache_token(cache_key, token_data, settings, logger)
        return token_data
