"""Tests for OAuth utilities."""

# standard library
import threading
import time
from unittest.mock import patch, Mock

# third party
import pytest
import requests

# local
from common_core.utils.oauth_utils import OAuthConfig, get_oauth_token


@pytest.fixture(autouse=True)
def disable_caches(monkeypatch):
    """Fixture to disable DB and token caching for all tests in this module."""
    monkeypatch.setenv("DB_CACHE_ENABLED", "false")
    monkeypatch.setenv("TOKEN_CACHE_ENABLED", "false")


class TestOAuthConfig:
    """Tests for OAuthConfig model."""

    def test_oauth_config_basic(self):
        """Test basic OAuth configuration."""
        config = OAuthConfig(
            grant_type="client_credentials",
            token_url="https://api.example.com/oauth/token",
            client_id="test_client_id",
            client_secret="test_client_secret",
        )  # pyright: ignore[reportCallIssue]
        assert config.grant_type == "client_credentials"
        assert config.token_url == "https://api.example.com/oauth/token"
        assert config.client_id == "test_client_id"
        assert config.client_secret == "test_client_secret"

    def test_oauth_config_password_grant(self):
        """Test OAuth configuration with password grant."""
        config = OAuthConfig(
            grant_type="password",
            token_url="https://api.example.com/oauth/token",
            client_id="test_client_id",
            client_secret="test_client_secret",
            username="test_user",
            password="test_password",
            scope="read write",
        )  # pyright: ignore[reportCallIssue]
        assert config.grant_type == "password"
        assert config.username == "test_user"
        assert config.password == "test_password"
        assert config.scope == "read write"

    def test_oauth_config_invalid_grant_type(self):
        """Test OAuth configuration with invalid grant type."""
        with pytest.raises(ValueError, match="Invalid grant_type"):
            OAuthConfig(
                grant_type="invalid",
                token_url="https://api.example.com/oauth/token",
                client_id="test_client_id",
                client_secret="test_client_secret",
            )  # pyright: ignore[reportCallIssue]

    def test_oauth_config_salesforce_compatibility(self):
        """Test Salesforce-specific OAuth configuration."""
        config = OAuthConfig(
            grant_type="password",
            login_url="https://login.salesforce.com",
            consumer_key="salesforce_key",
            consumer_secret="salesforce_secret",
            username="test@example.com",
            password="test_password",
            security_token="security123",
        )  # pyright: ignore[reportCallIssue]
        # Check that Salesforce fields map to OAuth fields
        assert config.client_id == "salesforce_key"
        assert config.client_secret == "salesforce_secret"
        assert config.token_url == "https://login.salesforce.com/services/oauth2/token"
        assert config.security_token == "security123"

    def test_oauth_config_salesforce_token_url_explicit(self):
        """Test that explicit token_url is not overwritten by login_url."""
        config = OAuthConfig(
            grant_type="password",
            token_url="https://custom.salesforce.com/oauth/token",
            login_url="https://login.salesforce.com",
            client_id="test_client_id",
            client_secret="test_client_secret",
            username="test@example.com",
            password="test_password",
        )  # pyright: ignore[reportCallIssue]
        # Explicit token_url should take precedence
        assert config.token_url == "https://custom.salesforce.com/oauth/token"


class TestGetOAuthToken:
    """Tests for get_oauth_token function."""

    @patch("requests.post")
    def test_get_oauth_token_client_credentials(self, mock_post):
        """Test OAuth token retrieval with client credentials grant."""
        # Setup mock
        mock_response = Mock()
        mock_response.json.return_value = {
            "access_token": "test_token_123",
            "token_type": "Bearer",
            "expires_in": 3600,
        }
        mock_response.raise_for_status = Mock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        # Create config
        config = OAuthConfig(
            grant_type="client_credentials",
            token_url="https://api.example.com/oauth/token",
            client_id="test_client_id",
            client_secret="test_client_secret",
            scope="read write",
        )  # pyright: ignore[reportCallIssue]

        # Get token
        resp = get_oauth_token(config)
        token = resp["access_token"]

        # Verify
        assert token == "test_token_123"
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args[0][0] == "https://api.example.com/oauth/token"
        assert call_args[1]["data"]["grant_type"] == "client_credentials"
        assert call_args[1]["data"]["client_id"] == "test_client_id"
        assert call_args[1]["data"]["client_secret"] == "test_client_secret"
        assert call_args[1]["data"]["scope"] == "read write"

    @patch("requests.post")
    def test_get_oauth_token_password_grant(self, mock_post):
        """Test OAuth token retrieval with password grant."""
        # Setup mock
        mock_response = Mock()
        mock_response.json.return_value = {
            "access_token": "password_token_456",
            "token_type": "Bearer",
        }
        mock_response.raise_for_status = Mock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        # Create config
        config = OAuthConfig(
            grant_type="password",
            token_url="https://api.example.com/oauth/token",
            client_id="test_client_id",
            client_secret="test_client_secret",
            username="test_user",
            password="test_password",
        )  # pyright: ignore[reportCallIssue]

        # Get token
        resp = get_oauth_token(config)
        token = resp["access_token"]

        # Verify
        assert token == "password_token_456"
        call_args = mock_post.call_args
        assert call_args[1]["data"]["grant_type"] == "password"
        assert call_args[1]["data"]["username"] == "test_user"
        assert call_args[1]["data"]["password"] == "test_password"

    def test_get_oauth_token_password_grant_missing_credentials(self):
        """Test OAuth token retrieval with password grant but missing credentials."""
        config = OAuthConfig(
            grant_type="password",
            token_url="https://api.example.com/oauth/token",
            client_id="test_client_id",
            client_secret="test_client_secret",
        )  # pyright: ignore[reportCallIssue]

        with pytest.raises(ValueError, match="Username and password required"):
            get_oauth_token(config)

    @patch("requests.post")
    def test_get_oauth_token_missing_access_token_in_response(self, mock_post):
        """Test OAuth token retrieval when access_token is missing from response."""
        # Setup mock with no access_token
        mock_response = Mock()
        mock_response.json.return_value = {
            "token_type": "Bearer",
            "expires_in": 3600,
        }
        mock_response.raise_for_status = Mock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        config = OAuthConfig(
            grant_type="client_credentials",
            token_url="https://api.example.com/oauth/token",
            client_id="test_client_id",
            client_secret="test_client_secret",
        )  # pyright: ignore[reportCallIssue]

        with pytest.raises(ValueError, match="No access_token in response"):
            get_oauth_token(config)

    @patch("requests.post")
    def test_get_oauth_token_request_exception(self, mock_post):
        """Test OAuth token retrieval when request fails."""
        # Setup mock to raise exception
        mock_post.side_effect = requests.exceptions.RequestException("Connection error")

        config = OAuthConfig(
            grant_type="client_credentials",
            token_url="https://api.example.com/oauth/token",
            client_id="test_client_id",
            client_secret="test_client_secret",
        )  # pyright: ignore[reportCallIssue]

        with pytest.raises(Exception, match="OAuth token retrieval failed"):
            get_oauth_token(config)

    @patch("requests.post")
    def test_get_oauth_token_http_error(self, mock_post):
        """Test OAuth token retrieval with HTTP error."""
        # Setup mock to raise HTTP error
        mock_response = Mock()
        mock_response.status_code = 401
        mock_response.json.return_value = {"error": "invalid_client"}
        mock_response.text = "401 Unauthorized"
        mock_post.return_value = mock_response

        config = OAuthConfig(
            grant_type="client_credentials",
            token_url="https://api.example.com/oauth/token",
            client_id="test_client_id",
            client_secret="test_client_secret",
        )  # pyright: ignore[reportCallIssue]

        with pytest.raises(Exception, match="OAuth token retrieval failed"):
            get_oauth_token(config)

    @patch("requests.post")
    def test_get_oauth_token_with_audience(self, mock_post):
        """Test OAuth token retrieval with audience parameter."""
        # Setup mock
        mock_response = Mock()
        mock_response.json.return_value = {"access_token": "token_with_audience"}
        mock_response.raise_for_status = Mock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        config = OAuthConfig(
            grant_type="client_credentials",
            token_url="https://api.example.com/oauth/token",
            client_id="test_client_id",
            client_secret="test_client_secret",
            audience="https://api.example.com",
        )  # pyright: ignore[reportCallIssue]

        resp = get_oauth_token(config)
        token = resp["access_token"]

        assert token == "token_with_audience"
        call_args = mock_post.call_args
        assert call_args[1]["data"]["audience"] == "https://api.example.com"

    @patch("requests.post")
    def test_get_oauth_token_caching(self, mock_post, monkeypatch):
        """Test OAuth token caching works correctly."""
        # Re-enable token caching for this test (override autouse fixture)
        monkeypatch.setenv("TOKEN_CACHE_ENABLED", "true")

        # Setup mock
        mock_response = Mock()
        mock_response.json.return_value = {
            "access_token": "cached_token_123",
            "token_type": "Bearer",
            "expires_in": 3600,
        }
        mock_response.raise_for_status = Mock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        # Create config with unique credentials to avoid cross-test cache pollution
        config = OAuthConfig(
            grant_type="client_credentials",
            token_url="https://api.example.com/oauth/token",
            client_id="test_caching_client_id",
            client_secret="test_caching_client_secret",
        )  # pyright: ignore[reportCallIssue]

        # Clear any existing cache for this config
        from common_core.utils.oauth_utils import get_token_cache, _generate_cache_key
        from common_core.global_config.settings import get_settings

        settings = get_settings()
        cache = get_token_cache(settings)
        cache_key = _generate_cache_key(config)
        cache.delete(cache_key)

        # First call - should populate cache and make HTTP request
        resp1 = get_oauth_token(config)
        token1 = resp1["access_token"]
        assert token1 == "cached_token_123"
        assert mock_post.call_count == 1

        # Second call - should use cache and NOT make HTTP request
        resp2 = get_oauth_token(config)
        token2 = resp2["access_token"]
        assert token2 == "cached_token_123"
        assert mock_post.call_count == 1  # Still 1, no additional call

        # Verify both responses are identical
        assert resp1 == resp2

    @patch("requests.post")
    def test_get_oauth_token_single_flight_under_concurrency(
        self, mock_post, monkeypatch
    ):
        """Concurrent cold-cache callers make exactly one token request.

        This guards against the cache-stampede that tripped Eloqua's 60s OAuth
        rate limit: without the single-flight lock every parallel
        caller misses the cache and hits the endpoint at once, causing a 429.
        """
        # Re-enable token caching for this test (override autouse fixture)
        monkeypatch.setenv("TOKEN_CACHE_ENABLED", "true")

        # Simulate a token endpoint that takes a moment to respond, so all
        # threads are guaranteed to be in-flight at the same time.
        def slow_post(*args, **kwargs):
            time.sleep(0.1)
            mock_response = Mock()
            mock_response.json.return_value = {
                "access_token": "single_flight_token",
                "token_type": "Bearer",
                "expires_in": 3600,
            }
            mock_response.status_code = 200
            return mock_response

        mock_post.side_effect = slow_post

        config = OAuthConfig(
            grant_type="client_credentials",
            token_url="https://api.example.com/oauth/token",
            client_id="single_flight_client_id",
            client_secret="single_flight_client_secret",
        )  # pyright: ignore[reportCallIssue]

        # Start from a cold cache for these credentials.
        from common_core.utils.oauth_utils import get_token_cache, _generate_cache_key
        from common_core.global_config.settings import get_settings

        settings = get_settings()
        cache = get_token_cache(settings)
        cache.delete(_generate_cache_key(config))

        results = []
        errors = []

        def worker():
            try:
                results.append(get_oauth_token(config)["access_token"])
            except Exception as e:  # pragma: no cover - surfaced via assertion
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"workers raised: {errors}"
        assert results == ["single_flight_token"] * 10
        # The whole point: only the first caller hit the endpoint.
        assert mock_post.call_count == 1

    @patch("tenacity.nap.time.sleep", return_value=None)
    @patch("requests.post")
    def test_get_oauth_token_retries_on_429(self, mock_post, _mock_sleep):
        """A transient 429 is retried with backoff and eventually succeeds."""
        rate_limited = Mock()
        rate_limited.status_code = 429
        rate_limited.json.return_value = {"error": "too_many_requests"}
        rate_limited.text = "429 Too Many Requests"

        success = Mock()
        success.status_code = 200
        success.json.return_value = {"access_token": "recovered_token"}

        # Two 429s, then success.
        mock_post.side_effect = [rate_limited, rate_limited, success]

        config = OAuthConfig(
            grant_type="client_credentials",
            token_url="https://api.example.com/oauth/token",
            client_id="retry_client_id",
            client_secret="retry_client_secret",
        )  # pyright: ignore[reportCallIssue]

        resp = get_oauth_token(config)

        assert resp["access_token"] == "recovered_token"
        assert mock_post.call_count == 3

    @patch("tenacity.nap.time.sleep", return_value=None)
    @patch("requests.post")
    def test_get_oauth_token_gives_up_after_persistent_429(
        self, mock_post, _mock_sleep
    ):
        """A persistent 429 fails fast after the bounded number of attempts."""
        rate_limited = Mock()
        rate_limited.status_code = 429
        rate_limited.json.return_value = {"error": "too_many_requests"}
        rate_limited.text = "429 Too Many Requests"
        mock_post.return_value = rate_limited

        config = OAuthConfig(
            grant_type="client_credentials",
            token_url="https://api.example.com/oauth/token",
            client_id="persistent_429_client_id",
            client_secret="persistent_429_client_secret",
        )  # pyright: ignore[reportCallIssue]

        with pytest.raises(Exception, match="status code 429"):
            get_oauth_token(config)

        from common_core.utils.oauth_utils import _OAUTH_429_MAX_ATTEMPTS

        assert mock_post.call_count == _OAUTH_429_MAX_ATTEMPTS
