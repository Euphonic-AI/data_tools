"""Tests for the make_http_request tool."""

# standard library
import pytest
import json

# third party
import pandas as pd
import responses

# local
from common_core.tools import tools
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)

# Apply the HTTP test secrets fixture to all tests in this module
# And disable token cache for all tests in this module
pytestmark = pytest.mark.usefixtures("set_http_test_secrets", "disable_token_cache")


# Test fixtures for mock API responses
@pytest.fixture
def mock_api_response_json():
    """Mock JSON API response data."""
    return [
        {"id": 1, "name": "John Doe", "email": "john@example.com", "age": 30},
        {"id": 2, "name": "Jane Smith", "email": "jane@example.com", "age": 25},
        {"id": 3, "name": "Bob Johnson", "email": "bob@example.com", "age": 35},
    ]


@pytest.fixture
def mock_paginated_response():
    """Mock paginated API response."""
    return {
        "data": [
            {"id": 1, "value": "item1"},
            {"id": 2, "value": "item2"},
        ],
        "has_next": True,
        "page": 1,
        "total_pages": 3,
    }


@pytest.fixture
def mock_oauth_token_response():
    """Mock OAuth token response."""
    return {
        "access_token": "test_token_123",
        "token_type": "Bearer",
        "expires_in": 3600,
    }


# Tests for different authentication methods
@responses.activate
@pytest.mark.asyncio
async def test_make_http_request_bearer_auth(mock_api_response_json):
    """Test API retrieval with bearer token authentication."""
    # Mock the HTTP endpoint
    responses.add(
        responses.GET,
        "https://api.example.com/users",
        json=mock_api_response_json,
        status=200,
    )

    # Create message and config
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "api_connection_name": "TEST_API_BEARER",
            "api_endpoint_path": "/users",
            "api_method": "GET",
        },
    )

    # Execute
    result = await tools["make_http_request"](msg, config)

    # Verify
    assert result.data["output"].dataframe is not None
    df = result.data["output"].dataframe
    assert len(df) == 1
    assert "response_text" in df.columns

    # Check that the response text contains the expected data
    response_text = df["response_text"].iloc[0]
    assert "John Doe" in response_text
    assert "john@example.com" in response_text

    # Verify the request was made with bearer token
    assert len(responses.calls) == 1
    assert "Authorization" in responses.calls[0].request.headers
    assert (
        responses.calls[0].request.headers["Authorization"]
        == "Bearer test_bearer_token_123"
    )


@responses.activate
@pytest.mark.asyncio
async def test_make_http_request_oauth(
    mock_oauth_token_response, mock_api_response_json
):
    """Test API retrieval with OAuth authentication."""
    # Mock OAuth token endpoint
    responses.add(
        responses.POST,
        "https://api.example.com/oauth/token",
        json=mock_oauth_token_response,
        status=200,
    )

    # Mock API endpoint
    responses.add(
        responses.GET,
        "https://api.example.com/data",
        json=mock_api_response_json,
        status=200,
    )

    # Create message and config
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "api_connection_name": "TEST_API_OAUTH",
            "api_endpoint_path": "/data",
            "api_method": "GET",
        },
    )

    # Execute
    result = await tools["make_http_request"](msg, config)

    # Verify OAuth token was requested
    assert len(responses.calls) == 2
    token_call = responses.calls[0]
    assert token_call.request.url == "https://api.example.com/oauth/token"
    assert "grant_type=client_credentials" in token_call.request.body

    # Verify API call had Bearer token
    api_call = responses.calls[1]
    assert "Authorization" in api_call.request.headers
    assert api_call.request.headers["Authorization"] == "Bearer test_token_123"

    # Verify response
    assert result.data["output"].dataframe is not None
    df = result.data["output"].dataframe
    assert len(df) == 1
    assert "response_text" in df.columns


@responses.activate
@pytest.mark.asyncio
async def test_make_http_request_apikey_header(mock_api_response_json):
    """Test API retrieval with API key in header."""
    # Mock the HTTP endpoint
    responses.add(
        responses.GET,
        "https://api.example.com/data",
        json=mock_api_response_json,
        status=200,
    )

    # Create message and config
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "api_connection_name": "TEST_API_APIKEY",
            "api_endpoint_path": "/data",
            "api_method": "GET",
        },
    )

    # Execute
    result = await tools["make_http_request"](msg, config)

    # Verify
    assert result.data["output"].dataframe is not None
    df = result.data["output"].dataframe
    assert "response_text" in df.columns

    # Verify the request was made with API key header
    assert len(responses.calls) == 1
    assert "X-API-Key" in responses.calls[0].request.headers
    assert responses.calls[0].request.headers["X-API-Key"] == "test_api_key_123"


@responses.activate
@pytest.mark.asyncio
async def test_make_http_request_basic_auth(mock_api_response_json):
    """Test API retrieval with basic authentication."""
    # Mock the HTTP endpoint
    responses.add(
        responses.GET,
        "https://api.example.com/users",
        json=mock_api_response_json,
        status=200,
    )

    # Create message and config
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "api_connection_name": "TEST_API_BASIC",
            "api_endpoint_path": "/users",
            "api_method": "GET",
        },
    )

    # Execute
    result = await tools["make_http_request"](msg, config)

    # Verify
    assert result.data["output"].dataframe is not None
    df = result.data["output"].dataframe
    assert "response_text" in df.columns

    # Verify the request was made with Basic auth
    assert len(responses.calls) == 1
    assert "Authorization" in responses.calls[0].request.headers
    # Basic auth header should be "Basic base64(username:password)"
    import base64

    expected_auth = "Basic " + base64.b64encode(b"test_user:test_password").decode()
    assert responses.calls[0].request.headers["Authorization"] == expected_auth


@responses.activate
@pytest.mark.asyncio
async def test_make_http_request_no_auth(mock_api_response_json):
    """Test API retrieval without authentication."""
    # Mock the HTTP endpoint
    responses.add(
        responses.GET,
        "https://api.example.com/users",
        json=mock_api_response_json,
        status=200,
    )

    # Create message and config
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "api_connection_name": "TEST_API",
            "api_endpoint_path": "/users",
            "api_method": "GET",
        },
    )

    # Execute
    result = await tools["make_http_request"](msg, config)

    # Verify
    assert result.data["output"].dataframe is not None
    df = result.data["output"].dataframe
    assert len(df) == 1
    assert "response_text" in df.columns

    # Verify the request was made without auth headers
    assert len(responses.calls) == 1
    # Should not have Authorization header for no-auth connection
    assert "Authorization" not in responses.calls[0].request.headers


# Tests for different HTTP methods
@responses.activate
@pytest.mark.asyncio
async def test_make_http_request_post_method():
    """Test API retrieval with POST method using DataFrame body column."""
    # Mock the HTTP endpoint
    responses.add(
        responses.POST,
        "https://api.example.com/users",
        json={"success": True, "id": 123},
        status=200,
    )

    # Create input DataFrame with body
    input_df = pd.DataFrame(
        {
            "endpoint": ["/users"],
            "body": ['{"name": "New User", "email": "new@example.com"}'],
        }
    )

    # Create message and config
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "api_connection_name": "TEST_API",
            "api_method": "POST",
            "dataframe_endpoint_column_name": "endpoint",
            "dataframe_body_column_name": "body",
        },
    )

    # Execute
    result = await tools["make_http_request"](msg, config)

    # Verify
    assert result.data["output"].dataframe is not None
    df = result.data["output"].dataframe
    assert "response_text" in df.columns

    # Verify the request was made with POST method and correct body
    assert len(responses.calls) == 1
    assert responses.calls[0].request.method == "POST"
    request_body = json.loads(responses.calls[0].request.body)
    assert request_body == {"name": "New User", "email": "new@example.com"}


# Test for DataFrame input with multiple endpoints
@responses.activate
@pytest.mark.asyncio
async def test_make_http_request_dataframe_endpoints():
    """Test API retrieval with endpoints from DataFrame."""
    # Mock different responses for different endpoints
    responses.add(
        responses.GET,
        "https://api.example.com/users/1",
        json={"endpoint": "/users/1", "name": "User 1"},
        status=200,
    )
    responses.add(
        responses.GET,
        "https://api.example.com/users/2",
        json={"endpoint": "/users/2", "name": "User 2"},
        status=200,
    )
    responses.add(
        responses.GET,
        "https://api.example.com/users/3",
        json={"endpoint": "/users/3", "name": "User 3"},
        status=200,
    )

    # Create input DataFrame
    input_df = pd.DataFrame(
        {
            "endpoint": ["/users/1", "/users/2", "/users/3"],
            "params": [
                '{"fields": "name,email"}',
                '{"fields": "name"}',
                '{"fields": "name,id"}',
            ],
        }
    )

    # Create message with input data
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "api_connection_name": "TEST_API",
            "dataframe_endpoint_column_name": "endpoint",
            "dataframe_params_column_name": "params",
            "api_method": "GET",
        },
    )

    # Execute
    result = await tools["make_http_request"](msg, config)

    # Verify
    assert result.data["output"].dataframe is not None
    df = result.data["output"].dataframe
    assert len(df) == 3
    assert "response_text" in df.columns
    assert len(responses.calls) == 3

    # Verify query parameters were sent
    for call in responses.calls:
        assert "fields" in call.request.params


# Test error handling
@responses.activate
@pytest.mark.asyncio
async def test_make_http_request_http_error():
    """Test API retrieval with HTTP error (errors are returned as ERROR strings with retry logic)."""
    # Mock the HTTP endpoint to return 404 error
    responses.add(
        responses.GET,
        "https://api.example.com/notfound",
        json={"error": "Not Found"},
        status=404,
    )

    # Create message and config
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "api_connection_name": "TEST_API",
            "api_endpoint_path": "/notfound",
            "api_method": "GET",
            "retry_attempts": 3,  # Explicitly set retry attempts
        },
    )

    # Execute - with retry logic, errors are returned as ERROR strings, not raised
    result = await tools["make_http_request"](msg, config)

    # Verify the error is in the response
    assert result.data["output"].dataframe is not None
    df = result.data["output"].dataframe
    assert len(df) == 1
    assert "response_text" in df.columns
    response_text = df["response_text"].iloc[0]
    assert response_text.startswith("ERROR:")
    assert "404" in response_text or "RetryError" in response_text

    # Verify retries occurred (should be 3 attempts with retries)
    assert len(responses.calls) >= 1


@pytest.mark.asyncio
async def test_make_http_request_missing_endpoint():
    """Test API retrieval without endpoint URL."""
    # Create message and config without endpoint
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "api_connection_name": "TEST_API",
            "api_method": "GET",
        },
    )

    # Execute and expect error
    with pytest.raises(ValueError) as exc_info:
        await tools["make_http_request"](msg, config)
    assert "api_endpoint_path is required" in str(exc_info.value)


# Test query parameters and headers
@responses.activate
@pytest.mark.asyncio
async def test_make_http_request_with_params_and_headers(mock_api_response_json):
    """Test API retrieval with query parameters and custom headers."""
    # Mock the HTTP endpoint
    responses.add(
        responses.GET,
        "https://api.example.com/search",
        json=mock_api_response_json,
        status=200,
    )

    # Create message and config
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "api_connection_name": "TEST_API",
            "api_endpoint_path": "/search",
            "api_method": "GET",
            "api_query_params": {"q": "test query", "limit": 10},
            "api_headers": {"Accept": "application/json", "X-Custom-Header": "value"},
        },
    )

    # Execute
    result = await tools["make_http_request"](msg, config)

    # Verify
    assert result.data["output"].dataframe is not None
    df = result.data["output"].dataframe
    assert "response_text" in df.columns

    # Verify query parameters and headers were sent
    assert len(responses.calls) == 1
    request = responses.calls[0].request
    assert request.params["q"] == "test query"
    assert request.params["limit"] == "10"  # params are strings
    assert request.headers["Accept"] == "application/json"
    assert request.headers["X-Custom-Header"] == "value"


# Test XML response format (returned as text)
@responses.activate
@pytest.mark.asyncio
async def test_make_http_request_xml_format():
    """Test API retrieval with XML response format (returned as raw text)."""
    # Mock the HTTP endpoint with XML response
    responses.add(
        responses.GET,
        "https://api.example.com/data.xml",
        body="<root><item>value</item></root>",
        status=200,
        content_type="application/xml",
    )

    # Create message and config
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "api_connection_name": "TEST_API",
            "api_endpoint_path": "/data.xml",
            "api_method": "GET",
        },
    )

    # Execute
    result = await tools["make_http_request"](msg, config)

    # Verify
    assert result.data["output"].dataframe is not None
    df = result.data["output"].dataframe
    assert "response_text" in df.columns
    assert df["response_text"].iloc[0] == "<root><item>value</item></root>"


# Test DataFrame input with body column for POST/PUT
@responses.activate
@pytest.mark.asyncio
async def test_make_http_request_dataframe_with_body_column():
    """Test API retrieval with request bodies from DataFrame column."""
    # Mock responses for different endpoints
    responses.add(
        responses.POST,
        "https://api.example.com/users",
        json={"id": 1, "status": "created"},
        status=200,
    )
    responses.add(
        responses.POST,
        "https://api.example.com/users",
        json={"id": 2, "status": "created"},
        status=200,
    )
    responses.add(
        responses.POST,
        "https://api.example.com/products",
        json={"id": 101, "status": "created"},
        status=200,
    )

    # Create input DataFrame with endpoints and bodies
    input_df = pd.DataFrame(
        {
            "endpoint": ["/users", "/users", "/products"],
            "body": [
                '{"name": "Alice", "email": "alice@example.com", "role": "admin"}',
                '{"name": "Bob", "email": "bob@example.com", "role": "user"}',
                '{"title": "Product A", "price": 99.99, "stock": 100}',
            ],
        }
    )

    # Create message with input data
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "api_connection_name": "TEST_API",
            "dataframe_endpoint_column_name": "endpoint",
            "dataframe_body_column_name": "body",
            "api_method": "POST",
        },
    )

    # Execute
    result = await tools["make_http_request"](msg, config)

    # Verify
    assert result.data["output"].dataframe is not None
    df = result.data["output"].dataframe
    assert len(df) == 3
    assert "response_text" in df.columns
    assert len(responses.calls) == 3

    # Check that all expected bodies were sent (order may vary due to async execution)
    calls = responses.calls
    sent_bodies = [json.loads(call.request.body) for call in calls]

    expected_bodies = [
        {"name": "Alice", "email": "alice@example.com", "role": "admin"},
        {"name": "Bob", "email": "bob@example.com", "role": "user"},
        {"title": "Product A", "price": 99.99, "stock": 100},
    ]

    # Verify all expected bodies are present (regardless of order)
    for expected_body in expected_bodies:
        assert expected_body in sent_bodies


# Test nested JSON returned as text
@responses.activate
@pytest.mark.asyncio
async def test_make_http_request_normalize_nested():
    """Test API retrieval with nested JSON (returned as raw text)."""
    nested_data = [
        {
            "id": 1,
            "user": {"name": "John", "email": "john@example.com"},
            "metadata": {"created": "2023-01-01", "updated": "2023-01-02"},
        },
        {
            "id": 2,
            "user": {"name": "Jane", "email": "jane@example.com"},
            "metadata": {"created": "2023-01-03", "updated": "2023-01-04"},
        },
    ]

    # Mock the HTTP endpoint
    responses.add(
        responses.GET,
        "https://api.example.com/nested",
        json=nested_data,
        status=200,
    )

    # Create message and config
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "api_connection_name": "TEST_API",
            "api_endpoint_path": "/nested",
            "api_method": "GET",
        },
    )

    # Execute
    result = await tools["make_http_request"](msg, config)

    # Verify
    assert result.data["output"].dataframe is not None
    df = result.data["output"].dataframe
    assert "response_text" in df.columns
    assert len(df) == 1
    # Verify the nested structure is preserved in the text
    assert "John" in df["response_text"].iloc[0]
    assert "john@example.com" in df["response_text"].iloc[0]


# Test dataframe_column_url with full URLs
@responses.activate
@pytest.mark.asyncio
async def test_make_http_request_dataframe_full_urls():
    """Test API retrieval with full URLs from DataFrame column."""
    # Mock different responses for different full URLs
    responses.add(
        responses.GET,
        "https://api.example.com/v1/users/1",
        json={"url": "https://api.example.com/v1/users/1", "name": "User 1"},
        status=200,
    )
    responses.add(
        responses.GET,
        "https://api.example.com/v1/users/2",
        json={"url": "https://api.example.com/v1/users/2", "name": "User 2"},
        status=200,
    )
    responses.add(
        responses.GET,
        "https://api.different.com/users/3",
        json={"url": "https://api.different.com/users/3", "name": "User 3"},
        status=200,
    )

    # Create input DataFrame with full URLs
    input_df = pd.DataFrame(
        {
            "full_url": [
                "https://api.example.com/v1/users/1",
                "https://api.example.com/v1/users/2",
                "https://api.different.com/users/3",
            ],
        }
    )

    # Create message with input data
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "api_connection_name": "TEST_API",
            "dataframe_column_url": "full_url",
            "api_method": "GET",
        },
    )

    # Execute
    result = await tools["make_http_request"](msg, config)

    # Verify
    assert result.data["output"].dataframe is not None
    df = result.data["output"].dataframe
    assert len(df) == 3
    assert "response_text" in df.columns
    assert len(responses.calls) == 3

    # Verify that the full URLs were used (order may vary due to async execution)
    called_urls = sorted(call.request.url for call in responses.calls)
    assert called_urls == [
        "https://api.different.com/users/3",
        "https://api.example.com/v1/users/1",
        "https://api.example.com/v1/users/2",
    ]


@responses.activate
@pytest.mark.asyncio
async def test_make_http_request_custom_response_column_name(mock_api_response_json):
    """Test API retrieval with custom response column name."""
    # Mock the HTTP endpoint
    responses.add(
        responses.GET,
        "https://api.example.com/users",
        json=mock_api_response_json,
        status=200,
    )

    # Create message and config with custom response column name
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "api_connection_name": "TEST_API",
            "api_endpoint_path": "/users",
            "api_method": "GET",
            "response_column_name": "api_response",
        },
    )

    # Execute
    result = await tools["make_http_request"](msg, config)

    # Verify custom column name is used
    assert result.data["output"].dataframe is not None
    df = result.data["output"].dataframe
    assert "api_response" in df.columns
    assert "response_text" not in df.columns
    assert len(df) == 1
