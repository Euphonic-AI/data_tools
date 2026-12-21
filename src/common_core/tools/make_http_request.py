"""API data retrieval tool for the common core."""

# standard libraries
from logging import Logger
from typing import Optional, Union, Dict, Any, List
import json
from contextlib import contextmanager
import time
import asyncio
from urllib.parse import urljoin, urlparse, parse_qs, urlencode

# third-party libraries
import pandas as pd
import requests
from requests.auth import HTTPBasicAuth
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry
from pydantic import BaseModel, Field, validator
from aiolimiter import AsyncLimiter
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

# local libraries
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.tools.tool_decorator import define_tool
from common_core.utils.logger_utils import get_logger
from common_core.tools.tool_utilities import secret_fetcher_base64decode, str_to_bool
from common_core.utils.oauth_utils import OAuthConfig, get_oauth_token


# Authentication Configuration Classes
class APIAuthConfig(BaseModel):
    """Base class for API authentication configurations."""

    auth_type: str = Field(..., description="Type of authentication")


class BearerTokenConfig(APIAuthConfig):
    """Bearer token authentication configuration."""

    auth_type: str = "bearer"
    token: str = Field(..., description="Bearer token")


class APIKeyConfig(APIAuthConfig):
    """API Key authentication configuration."""

    auth_type: str = "apikey"
    api_key: str = Field(..., description="API key value")
    key_location: str = Field(
        "header", description="Where to place the key (header or query)"
    )
    key_name: str = Field("X-API-Key", description="Name of the API key parameter")

    @validator("key_location")
    def validate_key_location(cls, v):
        """Validate API key location is valid."""
        if v not in ["header", "query"]:
            raise ValueError("key_location must be either 'header' or 'query'")
        return v


class BasicAuthConfig(APIAuthConfig):
    """Basic authentication configuration."""

    auth_type: str = "basic"
    username: str = Field(..., description="Username")
    password: str = Field(..., description="Password")


class NoAuthConfig(APIAuthConfig):
    """No authentication configuration."""

    auth_type: str = "none"


def _create_session_with_retry(
    max_retries: int = 3,
    backoff_factor: float = 0.3,
    status_forcelist: Optional[List[int]] = None,
    pool_connections: int = 10,
    pool_maxsize: int = 10,
) -> requests.Session:
    """Create a requests session with retry logic and connection pooling.

    Args:
        max_retries: Maximum number of retries
        backoff_factor: Backoff factor for retries
        status_forcelist: List of status codes to retry
        pool_connections: Number of connection pools to cache
        pool_maxsize: Maximum number of connections to save in the pool

    Returns:
        Configured requests.Session
    """
    if status_forcelist is None:
        status_forcelist = [429, 500, 502, 503, 504]

    session = requests.Session()
    retry = Retry(
        total=max_retries,
        read=max_retries,
        connect=max_retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=pool_connections,
        pool_maxsize=pool_maxsize,
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    return session


def _fetch_api_connection(
    api_conn_json: dict,
    logger: Logger = get_logger("_fetch_api_connection"),
    pool_connections: int = 10,
    pool_maxsize: int = 10,
) -> requests.Session:
    """Create and configure an API connection session.

    Args:
        api_conn_json: API connection configuration
        logger: Logger instance
        pool_connections: Number of connection pools to cache
        pool_maxsize: Maximum number of connections to save in the pool

    Returns:
        Configured requests.Session with authentication

    Raises:
        ValueError: If configuration is invalid
    """
    auth_type = api_conn_json.get("auth_type", "none").lower()
    logger.debug(f"Creating API connection with auth type: {auth_type}")

    # Create session with retry logic and connection pooling
    session = _create_session_with_retry(
        pool_connections=pool_connections, pool_maxsize=pool_maxsize
    )

    # Set base headers if provided
    if "default_headers" in api_conn_json:
        session.headers.update(api_conn_json["default_headers"])

    # Configure authentication
    if auth_type == "oauth":
        oauth_config = OAuthConfig(**api_conn_json)
        resp = get_oauth_token(
            oauth_config,
            body_data_type="form",
            client_info_location="body",
            logger=logger,
        )
        access_token = resp["access_token"]
        session.headers["Authorization"] = f"Bearer {access_token}"
        logger.debug("OAuth authentication configured")
    elif auth_type == "bearer":
        bearer_config = BearerTokenConfig(**api_conn_json)
        session.headers["Authorization"] = f"Bearer {bearer_config.token}"
        logger.debug("Bearer token authentication configured")

    elif auth_type == "apikey":
        apikey_config = APIKeyConfig(**api_conn_json)
        if apikey_config.key_location == "header":
            session.headers[apikey_config.key_name] = apikey_config.api_key
        # Query parameters will be added at request time
        logger.debug(
            f"API key authentication configured in {apikey_config.key_location}"
        )

    elif auth_type == "basic":
        basic_config = BasicAuthConfig(**api_conn_json)
        session.auth = HTTPBasicAuth(basic_config.username, basic_config.password)
        logger.debug("Basic authentication configured")

    elif auth_type == "none":
        noauth_config = NoAuthConfig(**api_conn_json)
        logger.debug(f"No authentication configured ({noauth_config.auth_type})")

    else:
        raise ValueError(f"Unsupported authentication type: {auth_type}")

    return session


@contextmanager
def api_connection_manager(
    api_conn_json: dict,
    logger: Logger,
    pool_connections: int = 10,
    pool_maxsize: int = 10,
):
    """Context manager for API connections.

    Args:
        api_conn_json: API connection configuration
        logger: Logger instance
        pool_connections: Number of connection pools to cache
        pool_maxsize: Maximum number of connections to save in the pool

    Yields:
        Configured requests.Session
    """
    session = None
    try:
        logger.debug("Creating API connection via manager")
        session = _fetch_api_connection(
            api_conn_json, logger, pool_connections, pool_maxsize
        )
        yield session
    finally:
        if session:
            try:
                logger.debug("Closing API connection via manager")
                session.close()
            except Exception as e:
                logger.warning(f"Error closing API connection: {e}")


async def _make_single_request_async(
    session: requests.Session,
    method: str,
    url: str,
    params: Dict[str, Any],
    headers: Dict[str, str],
    json_body: Optional[Dict[str, Any]],
    retry_attempts: int,
    retry_wait_min_sec: float,
    retry_wait_max_sec: float,
    logger: Logger,
) -> tuple[str, str]:
    """Make a single HTTP request asynchronously with retry logic.

    Args:
        session: Configured requests session
        method: HTTP method
        url: Full URL to request
        params: Query parameters
        headers: Request headers
        json_body: JSON request body
        retry_attempts: Number of retry attempts
        retry_wait_min_sec: Minimum wait between retries
        retry_wait_max_sec: Maximum wait between retries
        logger: Logger instance

    Returns:
        Tuple of (response_text, status) where status is "success" or "error"
    """

    @retry(
        stop=stop_after_attempt(retry_attempts),
        wait=wait_exponential(
            multiplier=1, min=retry_wait_min_sec, max=retry_wait_max_sec
        ),
        retry=retry_if_exception_type(
            (
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
                requests.exceptions.HTTPError,
            )
        ),
    )
    async def make_request():
        """Make the actual HTTP request with retry logic."""
        # Run synchronous request in thread pool
        response = await asyncio.to_thread(
            session.request,
            method=method,
            url=url,
            params=params,
            headers=headers,
            json=json_body,
            timeout=30,  # 30 second timeout
        )
        response.raise_for_status()
        return response.text

    try:
        response_text = await make_request()
        return response_text, "success"
    except Exception as e:
        logger.error(f"Request to {url} failed after {retry_attempts} attempts: {e}")
        return f"ERROR: {str(e)}", "error"


@define_tool(
    required_input_sources=[],
    required_parameters=["api_connection_name", "api_method"],
    optional_input_sources=["input"],
    optional_parameters=[
        "api_endpoint_path",
        "api_headers",
        "api_query_params",
        "dataframe_endpoint_column_name",
        "dataframe_params_column_name",
        "dataframe_body_column_name",
        "dataframe_column_url",
        "response_column_name",
        "max_concurrent_requests",
        "rate_limit_requests_per_minute",
        "retry_attempts",
        "retry_wait_min_sec",
        "retry_wait_max_sec",
        "pool_connections",
        "pool_maxsize",
    ],
    category="retrieve",
    display_name="HTTP Request",
    parameter_types={
        "api_connection_name": "str",
        "api_method": "str",
        "api_endpoint_path": "str",
        "api_headers": "dict",
        "api_query_params": "dict",
        "dataframe_endpoint_column_name": "str",
        "dataframe_params_column_name": "str",
        "dataframe_body_column_name": "str",
        "dataframe_column_url": "str",
        "response_column_name": "str",
        "max_concurrent_requests": "int",
        "rate_limit_requests_per_minute": "int",
        "retry_attempts": "int",
        "retry_wait_min_sec": "float",
        "retry_wait_max_sec": "float",
        "pool_connections": "int",
        "pool_maxsize": "int",
    },
    parameter_enums={
        "api_method": ["GET", "POST", "PUT", "DELETE", "PATCH"],
    },
)
async def make_http_request(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("make_http_request"),
) -> ServiceMessage:
    r"""
    Make HTTP requests to API endpoints with support for various authentication methods.

    ## Function Description
    This function makes HTTP requests to API endpoints using the connection details specified in the
    'api_connection_name' parameter. It supports multiple authentication methods including OAuth 2.0,
    Bearer tokens, API keys, and Basic authentication. The function returns raw response text.

    ### Optional Input Sources:
    - input: DataFrame containing endpoint URLs or parameters (when using dataframe columns)

    ### Required Parameters:
    - api_connection_name: String representing the name of the API connection to use. This should be
      a reference to an API connection configuration stored in a secure vault.
    - api_method: HTTP method to use (GET, POST, PUT, DELETE, PATCH).

    ### Optional Parameters:
    - api_endpoint_path: String representing the API endpoint URL.
        *Note*: This is only the endpoint path appended to the base URL defined in the connection configuration.
    - api_headers: Dictionary of additional headers to include in the request.
    - api_query_params: Dictionary of query parameters to include in the request.
        *Note*: If query parameters are specified in both this parameter and the endpoint URL, they will be merged,
        with this parameter taking precedence.
    - dataframe_body_column_name: Name of DataFrame column containing request body as JSON strings (for POST/PUT/PATCH).
        For static request bodies, use `transform_apply_formula` to create a single-row DataFrame with the body content.
    - dataframe_endpoint_column_name: Name of DataFrame column containing endpoint paths (relative to base_url).
    - dataframe_params_column_name: Name of DataFrame column containing query parameters as JSON strings.
    - dataframe_column_url: Name of DataFrame column containing full URLs. When specified, URLs are used directly
        without being appended to base_url. Mutually exclusive with dataframe_endpoint_column_name.
    - response_column_name: Name for the response column. Defaults to 'response_text'.
    - max_concurrent_requests: Maximum number of simultaneous HTTP requests when processing DataFrames. Defaults to 10.
    - rate_limit_requests_per_minute: Maximum requests per minute. 0 means no limit. Defaults to 0.
    - retry_attempts: Number of retry attempts for failed requests. Defaults to 3.
    - retry_wait_min_sec: Minimum wait time between retries in seconds. Defaults to 1.0.
    - retry_wait_max_sec: Maximum wait time between retries in seconds (exponential backoff). Defaults to 10.0.
    - pool_connections: Number of urllib3 connection pools to cache. Defaults to 10.
    - pool_maxsize: Maximum number of connections to save in each pool. Defaults to 10.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with raw response text in the 'output' key.
        - If input DataFrame provided: Original DataFrame with added response column (default: 'response_text')
        - If no input: New DataFrame with single response column containing the response

    ### Connection Configuration Format:
    The connection JSON should include:
    ```json
    {
        "auth_type": "oauth|bearer|apikey|basic|none",
        "base_url": "https://api.example.com",  // Optional base URL
        "default_headers": {},  // Optional default headers
        // Authentication-specific fields based on auth_type
    }
    ```
    Example 0: Connection for salesforce using OAuth
    ```json
    {
        "auth_type": "oauth",
        "grant_type": "client_credentials",
        "token_url": "https://login.salesforce.com/services/oauth2/token",
        "client_id": "your_client_id",
        "client_secret": "your_client_secret",
        "scope": "full",
        "base_url": "https://your-domain.my.salesforce.com"
    }
    ```

    ## Node Usage Examples:

    ### Example 1: OAuth Authentication
    #### Node Configuration:
    ```json
    {
        "name": "retrieve_api_data_oauth",
        "templateRef": {
            "name": "eai-tools",
            "template": "eai-tools"
        },
        "arguments": {
            "parameters": [
                {
                    "name": "config",
                    "value": (
                        "{\n\"parameters\": {\n\"api_connection_name\": \"SALESFORCE_API\","
                        "\n\"api_endpoint_path\": \"/services/data/v50.0/query\","
                        "\n\"api_method\": \"GET\","
                        "\n\"api_query_params\": {\"q\": \"SELECT Id, Name FROM Account LIMIT 10\"}\n}\n}\n"
                    )
                },
                {
                    "name": "node_type",
                    "value": "retrieve_api_data"
                }
            ]
        }
    }
    ```

    #### Results:
    ##### output
    |response_text|
    |---|
    |{"records": [{"Id": "001XX000003DHPh", "Name": "Acme Corporation"}, ...]}|

    ### Example 2: API Key Authentication
    #### Node Configuration:
    ```json
    {
        "name": "retrieve_weather_data",
        "templateRef": {
            "name": "eai-tools",
            "template": "eai-tools"
        },
        "arguments": {
            "parameters": [
                {
                    "name": "config",
                    "value": (
                        "{\n\"parameters\": {\n\"api_connection_name\": \"weather_api\","
                        "\n\"api_method\": \"GET\","
                        "\n\"api_endpoint_path\": \"/current\","
                        "\n\"api_query_params\": {\"q\": \"London\"}\n}\n}\n"
                    )
                }
            ]
        }
    }
    ```

    #### Output:
    |response_text|
    |---|
    |{"location": {"name": "London", "country": "United Kingdom"}, "current": {"temp_c": 8.2, ...}}|

    ### Example 3: Dynamic Endpoints from DataFrame
    #### Input Data:
    |endpoint|params|
    |---|---|
    |/users/123|{"fields": "id,name,email"}|
    |/users/456|{"fields": "id,name,email"}|

    #### Node Configuration:
    ```json
    {
        "name": "retrieve_multiple_users",
        "arguments": {
            "parameters": [
                {
                    "name": "config",
                    "value": (
                        "{\n\"input_sources\": {\"input\": \"endpoints.csv\"},"
                        "\n\"parameters\": {\n\"api_connection_name\": \"user_api\","
                        "\n\"api_method\": \"GET\","
                        "\n\"dataframe_endpoint_column_name\": \"endpoint\","
                        "\n\"dataframe_params_column_name\": \"params\"\n}\n}\n"
                    )
                }
            ]
        }
    }
    ```

    #### Output:
    |endpoint|params|response_text|
    |---|---|---|
    |/users/123|{"fields": "id,name,email"}|{"id": 123, "name": "Alice Johnson", "email": "alice.johnson@example.com"}|
    |/users/456|{"fields": "id,name,email"}|{"id": 456, "name": "Bob Smith", "email": "bob.smith@example.com"}|

    ### Example 4: POST/PUT with Dynamic Bodies from DataFrame
    #### Input Data:
    |endpoint|body|
    |---|---|
    |/users|{"name": "Alice", "email": "alice@example.com", "role": "admin"}|
    |/users|{"name": "Bob", "email": "bob@example.com", "role": "user"}|
    |/products|{"title": "Product A", "price": 99.99, "stock": 100}|

    #### Node Configuration:
    ```json
    {
        "name": "create_multiple_resources",
        "arguments": {
            "parameters": [
                {
                    "name": "config",
                    "value": (
                        "{\n\"input_sources\": {\"input\": \"resources.csv\"},"
                        "\n\"parameters\": {\n\"api_connection_name\": \"api_conn\","
                        "\n\"api_method\": \"POST\","
                        "\n\"dataframe_endpoint_column_name\": \"endpoint\","
                        "\n\"dataframe_body_column_name\": \"body\"\n}\n}\n"
                    )
                }
            ]
        }
    }
    ```

    #### Output:
    |endpoint|body|response_text|
    |---|---|---|
    |/users|{"name": "Alice", ...}|{"id": 1001, "name": "Alice", ...}|
    |/users|{"name": "Bob", ...}|{"id": 1002, "name": "Bob", ...}|
    |/products|{"title": "Product A", ...}|{"id": 5001, "title": "Product A", ...}|

    ### Example 5: Full URLs from DataFrame
    #### Input Data:
    |full_url|
    |---|
    |https://api.example.com/v1/users/123|
    |https://api.example.com/v1/users/456|
    |https://api.different-domain.com/users/789|

    #### Node Configuration:
    ```json
    {
        "name": "retrieve_from_full_urls",
        "arguments": {
            "parameters": [
                {
                    "name": "config",
                    "value": (
                        "{\n\"input_sources\": {\"input\": \"urls.csv\"},"
                        "\n\"parameters\": {\n\"api_connection_name\": \"api_conn\","
                        "\n\"api_method\": \"GET\","
                        "\n\"dataframe_column_url\": \"full_url\"\n}\n}\n"
                    )
                }
            ]
        }
    }
    ```

    #### Output:
    |full_url|response_text|
    |---|---|
    |https://api.example.com/v1/users/123|{"id": 123, "name": "Alice Johnson", ...}|
    |https://api.example.com/v1/users/456|{"id": 456, "name": "Bob Smith", ...}|
    |https://api.different-domain.com/users/789|{"id": 789, "name": "Charlie Brown", ...}|
    """
    # Fetch the connection configuration
    api_connection_name: str = config.parameters["api_connection_name"]
    api_connection_json: dict = json.loads(
        secret_fetcher_base64decode(api_connection_name)
    )

    # Get optional parameters
    api_endpoint_path: Optional[str] = config.parameters.get("api_endpoint_path", None)
    api_method: str = config.parameters["api_method"].upper()
    api_headers: Dict[str, str] = config.parameters.get("api_headers", {})
    api_query_params: Dict[str, Any] = config.parameters.get("api_query_params", {})

    # DataFrame column parameters
    dataframe_endpoint_column_name: Optional[str] = config.parameters.get(
        "dataframe_endpoint_column_name", None
    )
    dataframe_params_column_name: Optional[str] = config.parameters.get(
        "dataframe_params_column_name", None
    )
    dataframe_body_column_name: Optional[str] = config.parameters.get(
        "dataframe_body_column_name", None
    )
    dataframe_column_url: Optional[str] = config.parameters.get(
        "dataframe_column_url", None
    )
    response_column_name: str = config.parameters.get(
        "response_column_name", "response_text"
    )

    # Concurrency and retry parameters
    max_concurrent_requests: int = config.parameters.get("max_concurrent_requests", 10)
    rate_limit_rpm: int = config.parameters.get("rate_limit_requests_per_minute", 0)
    retry_attempts: int = config.parameters.get("retry_attempts", 3)
    retry_wait_min_sec: float = config.parameters.get("retry_wait_min_sec", 1.0)
    retry_wait_max_sec: float = config.parameters.get("retry_wait_max_sec", 10.0)
    pool_connections: int = config.parameters.get("pool_connections", 10)
    pool_maxsize: int = config.parameters.get("pool_maxsize", 10)

    # Handle dynamic endpoints from DataFrame
    if (
        dataframe_endpoint_column_name or dataframe_column_url
    ) and "input" in config.input_sources:
        # Determine which column to use for URLs/paths
        url_column = (
            dataframe_column_url
            if dataframe_column_url
            else dataframe_endpoint_column_name
        )
        use_full_urls = bool(dataframe_column_url)

        logger.debug(
            f"Using {'full URLs' if use_full_urls else 'endpoint paths'} from DataFrame column '{url_column}'"
        )
        input_df = msg.data[config.input_sources["input"]].dataframe

        if url_column not in input_df.columns:
            raise ValueError(
                f"Column '{url_column}' not found in input DataFrame. "
                f"Available columns: {list(input_df.columns)}"
            )

        # Process multiple endpoints concurrently with rate limiting
        # Create session with connection pooling
        session = _fetch_api_connection(
            api_connection_json,
            logger,
            pool_connections=pool_connections,
            pool_maxsize=pool_maxsize,
        )

        try:
            # Create semaphore for concurrency control
            semaphore = asyncio.Semaphore(max_concurrent_requests)

            # Create rate limiter if configured
            rate_limiter = None
            if rate_limit_rpm > 0:
                rate_limiter = AsyncLimiter(rate_limit_rpm, 60)

            async def process_single_row(idx, row):
                """Process a single row with semaphore and rate limiting."""
                async with semaphore:
                    if rate_limiter:
                        async with rate_limiter:
                            return await _process_row_impl(idx, row)
                    else:
                        return await _process_row_impl(idx, row)

            async def _process_row_impl(idx, row):
                """Process row implementation with request extraction and execution."""
                endpoint = row[url_column]

                # Get params if column is specified
                params = api_query_params.copy()
                if (
                    dataframe_params_column_name
                    and dataframe_params_column_name in input_df.columns
                ):
                    params_str = row[dataframe_params_column_name]
                    if pd.notna(params_str):
                        try:
                            params.update(json.loads(params_str))
                        except json.JSONDecodeError:
                            logger.warning(
                                f"Invalid JSON in params column for row {idx}"
                            )

                # Get request body if column is specified
                request_body = None
                if (
                    dataframe_body_column_name
                    and dataframe_body_column_name in input_df.columns
                ):
                    body_str = row[dataframe_body_column_name]
                    if pd.notna(body_str):
                        try:
                            request_body = json.loads(body_str)
                        except json.JSONDecodeError:
                            logger.warning(f"Invalid JSON in body column for row {idx}")

                # Build URL based on whether we're using full URLs or paths
                if use_full_urls:
                    # Using full URLs from dataframe_column_url
                    url = endpoint
                    logger.debug(f"Using full URL from DataFrame: {url}")
                else:
                    # Using paths from dataframe_endpoint_column_name
                    # Validate that endpoint is a path, not a full URL
                    if endpoint.startswith("http://") or endpoint.startswith(
                        "https://"
                    ):
                        logger.error(
                            f"Endpoint '{endpoint}' appears to be a full URL. "
                            "Endpoints should be paths only."
                        )
                        raise ValueError(
                            f"Endpoint '{endpoint}' must be a path (e.g., '/api/endpoint'), not a full URL. "
                            "Use dataframe_column_url parameter for full URLs."
                        )

                    # Build full URL from base_url and path
                    base_url = api_connection_json.get("base_url", "")
                    if not base_url:
                        raise ValueError(
                            "base_url must be configured in the API connection when using endpoint paths"
                        )
                    url = urljoin(base_url, endpoint)

                logger.debug(f"Fetching data from: {url}")

                # Handle API key in query params if needed
                auth_type = api_connection_json.get("auth_type", "none").lower()
                if auth_type == "apikey":
                    apikey_config = APIKeyConfig(**api_connection_json)
                    if apikey_config.key_location == "query":
                        params[apikey_config.key_name] = apikey_config.api_key

                # Make async request with retry logic
                response_text, status = await _make_single_request_async(
                    session=session,
                    method=api_method,
                    url=url,
                    params=params,
                    headers=api_headers,
                    json_body=request_body,
                    retry_attempts=retry_attempts,
                    retry_wait_min_sec=retry_wait_min_sec,
                    retry_wait_max_sec=retry_wait_max_sec,
                    logger=logger,
                )

                return idx, response_text, status

            # Create tasks for all rows
            tasks = [process_single_row(idx, row) for idx, row in input_df.iterrows()]

            # Execute concurrently
            results = await asyncio.gather(*tasks)

            # Update DataFrame with results using loc for proper index alignment
            for idx, response_text, status in results:
                input_df.loc[idx, response_column_name] = response_text

        finally:
            session.close()
        output_df = input_df

    else:
        # Single endpoint retrieval
        if not api_endpoint_path:
            raise ValueError(
                "api_endpoint_path is required when not using DataFrame input"
            )

        # Validate that api_endpoint_path is a path, not a full URL
        if api_endpoint_path.startswith("http://") or api_endpoint_path.startswith(
            "https://"
        ):
            raise ValueError(
                "api_endpoint_path must be a path (e.g., '/api/endpoint'), not a full URL. "
                "Full URLs should be configured in the connection's base_url."
            )

        # Build full URL from base_url and path
        base_url = api_connection_json.get("base_url", "")
        if not base_url:
            raise ValueError(
                "base_url must be configured in the API connection when using api_endpoint_path"
            )
        url = urljoin(base_url, api_endpoint_path)

        logger.info(f"Retrieving data from API: {url}")

        # Handle API key in query params if needed
        auth_type = api_connection_json.get("auth_type", "none").lower()
        if auth_type == "apikey":
            apikey_config = APIKeyConfig(**api_connection_json)
            if apikey_config.key_location == "query":
                api_query_params[apikey_config.key_name] = apikey_config.api_key

        # Fetch data with async request and retry logic
        session = _fetch_api_connection(
            api_connection_json,
            logger,
            pool_connections=pool_connections,
            pool_maxsize=pool_maxsize,
        )

        try:
            response_text, status = await _make_single_request_async(
                session=session,
                method=api_method,
                url=url,
                params=api_query_params,
                headers=api_headers,
                json_body=None,
                retry_attempts=retry_attempts,
                retry_wait_min_sec=retry_wait_min_sec,
                retry_wait_max_sec=retry_wait_max_sec,
                logger=logger,
            )

            # Create new DataFrame with response column
            output_df = pd.DataFrame({response_column_name: [response_text]})

        finally:
            session.close()

    logger.info(f"Successfully retrieved API data. DataFrame shape: {output_df.shape}")

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )
